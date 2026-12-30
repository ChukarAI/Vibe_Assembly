//! Durable run records for agent runs (ADR-024).
//!
//! One run id owns five files under `.ai/agent_runs/`:
//! - `<id>.json` — the run record: status, counters, cost, models, the
//!   current step, checkpoints, and the limits the run started with.
//! - `<id>.events.jsonl` — the append-only event log (see
//!   `agent_events`); `agent logs <id>` replays it.
//! - `<id>.session.jsonl` — the session DAG snapshot at the last
//!   checkpoint; `agent resume <id>` restores it.
//! - `<id>.cancel` — the cancel marker; its existence is what
//!   `agent cancel <id>` writes and what a running run polls.
//! - `<id>.steer.jsonl` — bounded operator follow-up and
//!   clarification messages queued for the next step boundary.
//!
//! A run whose process dies without writing a terminal state keeps
//! `status: "running"` on disk. Readers compute the *effective*
//! status: `running` + no heartbeat for [`RUN_STALE_MS`], or a
//! recorded owner process that is provably dead (ADR-103: pid
//! gone or reused, checked against its recorded start time),
//! reads as `interrupted` — the run died mid-flight and is
//! resumable immediately, with no manual state edit and no
//! waiting out the heartbeat window. Nothing ever rewrites
//! history on read; recovery is recorded when resume/cancel acts.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use va_core::agent_errors::unknown_run as unknown_run_error;
use va_core::agent_errors::AgentError;
use va_core::agent_roles::AgentLimits;

use crate::agent_events::{AgentEvent, AgentEventKind};
use crate::baseline::{validate_gate_baseline_shape, BaselineSource, GateBaseline};
use crate::engine::{BudgetKind, NextAction, StopReason};
use crate::envelope::has_duplicate_keys;
use crate::failure::FailureCategory;
use crate::live_planner::RolePromptUsage;
use crate::receipt::{
    gate_tree_hash_shaped, same_model_as_boss, CostState, QuotaSignal, ReceiptAggregate,
    SavingsEstimate, SliceAccumulator, SliceReceipt,
};
use crate::session::{NodeKind, Session};

/// Directory (inside `.ai/`) holding run records.
pub const AGENT_RUNS_DIR: &str = "agent_runs";

/// No heartbeat for this long means the run's process is presumed dead.
pub const RUN_STALE_MS: u64 = 600_000;

/// A run's lifecycle state, as stored. `Interrupted` is never stored —
/// it is the effective status of a stale `Running` record.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RunStatus {
    Running,
    Ok,
    Stagnation,
    Error,
    RouterUnreachable,
    Refused,
    Cancelled,
    Interrupted,
}

impl RunStatus {
    pub fn as_str(&self) -> &'static str {
        match self {
            RunStatus::Running => "running",
            RunStatus::Ok => "ok",
            RunStatus::Stagnation => "stagnation",
            RunStatus::Error => "error",
            RunStatus::RouterUnreachable => "router_unreachable",
            RunStatus::Refused => "refused",
            RunStatus::Cancelled => "cancelled",
            RunStatus::Interrupted => "interrupted",
        }
    }

    pub fn is_terminal(&self) -> bool {
        !matches!(self, RunStatus::Running)
    }

    /// States a run can be resumed from: it died mid-flight, was
    /// cancelled, or failed (a failed run resumes after the operator
    /// fixes the cause — a higher cap, a fixed scope, a live Router).
    /// Finished, refused, and never-started runs cannot resume.
    pub fn is_resumable(&self) -> bool {
        matches!(
            self,
            RunStatus::Interrupted | RunStatus::Cancelled | RunStatus::Error
        )
    }
}

/// One checkpoint: the step the run reached and the session DAG head at
/// that point, so a resume knows exactly where to continue.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RunCheckpoint {
    pub step: u32,
    pub session_head: Option<u64>,
    pub at_ms: u64,
}

/// The durable record for one agent run.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RunRecord {
    pub run_id: String,
    pub task: String,
    pub mode: String,
    pub status: RunStatus,
    pub created_at_ms: u64,
    pub started_at_ms: u64,
    pub finished_at_ms: Option<u64>,
    /// Unix milliseconds of the last checkpoint (or start). A running
    /// record older than [`RUN_STALE_MS`] reads as interrupted.
    pub last_heartbeat_ms: u64,
    pub steps: u32,
    pub patches: u32,
    pub verifications: u32,
    pub judge_rejections: u32,
    /// Measured spend sum (priced attempts only). Read with
    /// `cost_state`: when that is partial/unknown this is a
    /// floor or meaningless, never the total (ADR-143).
    pub cost_micros: u64,
    /// How much of the run's cost is known (ADR-143).
    /// `unknown` in records written before receipts existed —
    /// their `cost_micros: 0` was never proof of free work.
    #[serde(default)]
    pub cost_state: CostState,
    /// Priced-attempt sum; `None` when nothing was priced.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub measured_cost_micros: Option<u64>,
    /// Wire attempts sent with no cost reported; `None` when
    /// the count itself was never recorded (pre-ADR-143).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unknown_cost_calls: Option<u64>,
    /// Spend by role, for per-role caps on resume.
    #[serde(default)]
    pub cost_by_role: BTreeMap<String, u64>,
    pub duration_ms: u64,
    pub models_used: BTreeMap<String, String>,
    /// Roles that fell back mid-run: role -> the fallback model now
    /// in use (ADR-049). Persisted on every `FallbackUsed` event so
    /// a resume restores the sticky fallback instead of restarting
    /// the role on the primary that already failed or refused.
    /// Absent in records written before ADR-049 — those resume
    /// exactly as before, on the role-map primary.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub fallback_models: BTreeMap<String, String>,
    pub files_touched: Vec<String>,
    pub current_step: u32,
    pub current_action: Option<String>,
    pub error: Option<String>,
    pub error_kind: Option<String>,
    /// Why the run stopped, structured (ADR-061), written at the
    /// terminal record write from the typed terminal error.
    /// `None` while running and in records written before
    /// ADR-061; readers fall back to the stored status/error-kind
    /// (see [`RunRecord::terminal_stop_reason`]).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stop_reason: Option<StopReason>,
    /// Which budget fired when `stop_reason` is
    /// `budget_exhausted`; absent otherwise.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub budget_kind: Option<BudgetKind>,
    /// The deterministic failure category (ADR-157), written at
    /// the terminal record write from the typed terminal error
    /// — the exact label, stagnation shape and judge-vs-review
    /// split included. `None` while running, on a completed
    /// run, and in records written before ADR-157 (readers fall
    /// back to the coarse stop-reason mapping; see
    /// [`RunRecord::terminal_failure_category`]).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub failure_category: Option<FailureCategory>,
    pub estimated_cost_micros: Option<u64>,
    pub cost_estimate_basis: Option<String>,
    pub checkpoints: Vec<RunCheckpoint>,
    /// Limits the run started with (resume applies overrides on top).
    pub max_steps: u32,
    pub max_cost_micros: u64,
    pub run_timeout_ms: u64,
    pub max_depth: u32,
    pub offline_mock: bool,
    /// How many times this run has been resumed.
    #[serde(default)]
    pub resumes: u32,
    /// Pid of the process executing this segment (ADR-103),
    /// recorded at start and refreshed on resume. With
    /// `owner_started_at_ms` it lets a reader prove the owner
    /// died (or its pid was reused) instead of waiting for the
    /// heartbeat to go stale. Absent in records written before
    /// ADR-103 — those fall back to the heartbeat rule, plus the
    /// workspace lock's owner when it names this run.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub owner_pid: Option<u32>,
    /// Owner process start time, unix ms where the platform
    /// exposes it (Linux `/proc`); `None` elsewhere, where pid
    /// liveness alone decides.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub owner_started_at_ms: Option<u64>,
    /// Per-role wire usage: calls, prompt/completion bytes,
    /// latency (ADR-111). `None` = not recorded (a record
    /// written before ADR-111, or a segment that died before
    /// any checkpoint/terminal write) — unknown, never zero.
    /// `Some` (possibly empty) = recorded; empty means the run
    /// provably sent no wire attempt (offline mock / refusal).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub usage_by_role: Option<BTreeMap<String, RolePromptUsage>>,
    /// The gate baseline captured (or cache-reused) by this
    /// run's first segment (ADR-118). Resume segments reuse it
    /// verbatim instead of recapturing on a possibly patched
    /// workspace. `None` for runs that declared
    /// `known_failing_tests`, turned the baseline off, skipped
    /// capture, or predate ADR-118 — those resumes re-derive
    /// the decision and never capture mid-run.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gate_baseline: Option<GateBaseline>,
}

impl RunRecord {
    pub fn new(
        run_id: impl Into<String>,
        task: impl Into<String>,
        mode: impl Into<String>,
    ) -> Self {
        let now = now_ms();
        Self {
            run_id: run_id.into(),
            task: task.into(),
            mode: mode.into(),
            status: RunStatus::Running,
            created_at_ms: now,
            started_at_ms: now,
            finished_at_ms: None,
            last_heartbeat_ms: now,
            steps: 0,
            patches: 0,
            verifications: 0,
            judge_rejections: 0,
            cost_micros: 0,
            // A fresh record has sent nothing: measured zero
            // until the first unpriced attempt says otherwise.
            cost_state: CostState::Measured,
            measured_cost_micros: Some(0),
            unknown_cost_calls: Some(0),
            cost_by_role: BTreeMap::new(),
            duration_ms: 0,
            models_used: BTreeMap::new(),
            fallback_models: BTreeMap::new(),
            files_touched: Vec::new(),
            current_step: 0,
            current_action: None,
            error: None,
            error_kind: None,
            stop_reason: None,
            budget_kind: None,
            failure_category: None,
            estimated_cost_micros: None,
            cost_estimate_basis: None,
            checkpoints: Vec::new(),
            max_steps: AgentLimits::default().max_steps,
            max_cost_micros: AgentLimits::default().max_cost_micros,
            run_timeout_ms: AgentLimits::default().run_timeout_ms,
            max_depth: AgentLimits::default().max_depth,
            offline_mock: false,
            resumes: 0,
            owner_pid: Some(std::process::id()),
            owner_started_at_ms: va_core::lock::process_start_ms(std::process::id()),
            usage_by_role: None,
            gate_baseline: None,
        }
    }

    /// Why this record's owner is provably dead (ADR-103), when
    /// it is: the recorded pid is gone, or alive with a
    /// different start time (pid reuse). `None` when the owner
    /// may be alive or no owner was recorded — never a guess.
    pub fn dead_owner_reason(&self) -> Option<String> {
        let pid = self.owner_pid?;
        if va_core::lock::owner_is_dead(pid, self.owner_started_at_ms) {
            Some(format!(
                "owner process {pid} is dead{} (recorded start {:?}); the run was killed or crashed without a terminal state",
                if va_core::lock::is_pid_alive(pid) {
                    " or its pid was reused"
                } else {
                    ""
                },
                self.owner_started_at_ms
            ))
        } else {
            None
        }
    }

    /// The status a reader should report: a stale `running` record reads
    /// as `interrupted` (the process died without a terminal state).
    pub fn effective_status(&self, now: u64) -> RunStatus {
        if self.status == RunStatus::Running
            && (now.saturating_sub(self.last_heartbeat_ms) > RUN_STALE_MS
                || self.dead_owner_reason().is_some())
        {
            RunStatus::Interrupted
        } else {
            self.status
        }
    }

    pub fn is_resumable(&self, now: u64) -> bool {
        self.effective_status(now).is_resumable()
    }

    /// The structured stop reason a reader should report
    /// (ADR-061): the stored value when the terminal write
    /// recorded one; otherwise — a record from before ADR-061 —
    /// derived from the stored status and error kind, which are
    /// themselves structured fields. The error *text* is never
    /// read. A running or interrupted run has not stopped for a
    /// classifiable reason and reads as `other`, even when a
    /// previous segment's reason is still on the record.
    pub fn terminal_stop_reason(&self, now: u64) -> (StopReason, Option<BudgetKind>) {
        match self.effective_status(now) {
            RunStatus::Running | RunStatus::Interrupted => (StopReason::Other, None),
            status => {
                if let Some(reason) = self.stop_reason {
                    return (reason, self.budget_kind);
                }
                match status {
                    RunStatus::Ok => (StopReason::Complete, None),
                    RunStatus::Cancelled => (StopReason::Cancelled, None),
                    RunStatus::RouterUnreachable => (StopReason::UpstreamUnavailable, None),
                    RunStatus::Error => match self.error_kind.as_deref() {
                        Some("cost_cap_exceeded") => {
                            (StopReason::BudgetExhausted, Some(BudgetKind::Cost))
                        }
                        Some("deadline_exceeded") => {
                            (StopReason::BudgetExhausted, Some(BudgetKind::Deadline))
                        }
                        Some("scope_denied") => (StopReason::ScopeDenied, None),
                        Some("cancelled") => (StopReason::Cancelled, None),
                        _ => (StopReason::Other, None),
                    },
                    _ => (StopReason::Other, None),
                }
            }
        }
    }
}

impl RunRecord {
    /// The failure category a reader should report (ADR-157):
    /// the exact label the terminal write persisted; otherwise
    /// — a record from before ADR-157 — the coarse category
    /// its terminal stop reason proves. A running or
    /// interrupted run has not failed yet and reads `None`,
    /// even when a previous segment's label is still on the
    /// record; a completed run reads `None` by construction.
    pub fn terminal_failure_category(&self, now: u64) -> Option<FailureCategory> {
        match self.effective_status(now) {
            RunStatus::Running | RunStatus::Interrupted | RunStatus::Ok => None,
            _ => self
                .failure_category
                .or_else(|| FailureCategory::from_stop_reason(self.terminal_stop_reason(now).0)),
        }
    }
}

/// Serializes tests that mutate process-wide env (the depth guard,
/// Router host/port). Test modules in this crate share the one guard,
/// so an env-mutating test can never make another test's run refuse
/// spuriously.
#[cfg(test)]
pub(crate) static ENV_GUARD: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// Unix time in milliseconds.
pub fn now_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

/// A new run id: `run-<hex>` from the task, the clock, and the pid.
/// Unique per invocation; short enough to paste, long enough to be
/// unambiguous as a prefix.
pub fn new_run_id(task: &str) -> String {
    // A per-process counter in the seed: two runs for the same task
    // started in the same millisecond must still get distinct ids.
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let seed = format!("{}|{}|{}|{}", task, now_ms(), std::process::id(), n);
    format!("run-{:016x}", crate::session::fnv1a64(seed.as_bytes()))
}

/// Whether `id` may name a run's files (ADR-179). A run id becomes
/// a file stem under `.ai/agent_runs/`, so it is validated like a
/// conversation id (ADR-114): 1..=80 chars of `[A-Za-z0-9_-]`.
/// Anything else — `../escape`, `a/b`, `.`, `..`, spaces, an
/// over-long name — is refused before any path is built from it,
/// instead of writing the record/events/session outside the
/// registry (or failing later with a misleading "check .ai is
/// writable"). Generated `run-<hex>` / `plan-<hex>` ids and plain
/// caller ids like `my-run_1` all satisfy this.
pub fn valid_run_id(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= 80
        && id
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
}

/// The structured refusal for an id [`valid_run_id`] rejects.
pub fn invalid_run_id_error(id: &str) -> AgentError {
    AgentError::new(
        "invalid_run_id",
        format!("invalid run id `{id}`"),
        "pass a run id of 1..=80 letters, digits, `-` or `_` (generated ids look like `run-<hex>`; list known runs with `vibe-assembly-agent runs --json` (human CLI: `vibe-assembly agent runs --json`))",
    )
}

/// The structured refusal for a plan id [`valid_run_id`]
/// rejects (ADR-466): the plan twin of
/// [`invalid_run_id_error`], so an empty or traversal plan
/// id names `fix_arguments` through its `invalid_` code
/// instead of reading as a missing plan to inspect.
pub fn invalid_plan_id_error(id: &str) -> AgentError {
    AgentError::new(
        "invalid_plan_id",
        format!("invalid plan id `{id}`"),
        "pass a plan id of 1..=80 letters, digits, `-` or `_` from `vibe-assembly-agent plan-create` (plan-<hex>; human CLI: `vibe-assembly agent plan-create`)",
    )
}

pub fn runs_dir(root: &Path) -> PathBuf {
    root.join(".ai").join(AGENT_RUNS_DIR)
}

pub fn record_path(root: &Path, run_id: &str) -> PathBuf {
    runs_dir(root).join(format!("{run_id}.json"))
}

pub fn events_path(root: &Path, run_id: &str) -> PathBuf {
    runs_dir(root).join(format!("{run_id}.events.jsonl"))
}

pub fn session_path(root: &Path, run_id: &str) -> PathBuf {
    runs_dir(root).join(format!("{run_id}.session.jsonl"))
}

pub fn cancel_path(root: &Path, run_id: &str) -> PathBuf {
    runs_dir(root).join(format!("{run_id}.cancel"))
}

/// Operator steering inbox for one active run (ADR-619).
pub fn steer_path(root: &Path, run_id: &str) -> PathBuf {
    runs_dir(root).join(format!("{run_id}.steer.jsonl"))
}

/// Whether a cancel marker counts (ADR-218): only a regular
/// non-symlink file. A seeded marker symlink to an existing
/// outside file must not cancel a resumed run on sight, and
/// a directory/FIFO in the marker's place is not a request.
pub(crate) fn cancel_marker_present(path: &Path) -> bool {
    std::fs::symlink_metadata(path)
        .map(|meta| meta.is_file() && !meta.file_type().is_symlink())
        .unwrap_or(false)
}

/// Where a run's first-touch before-images live (ADR-062), in a
/// subdirectory so `list_run_ids` never mistakes a snapshot file
/// for a run record.
pub fn snapshots_path(root: &Path, run_id: &str) -> PathBuf {
    runs_dir(root)
        .join("snapshots")
        .join(format!("{run_id}.json"))
}

/// Bounds for registry files (ADR-211): a stranger checkout can
/// seed `.ai/agent_runs/` before first run, and status / logs /
/// resume / list / sync-export / experience read it. Without caps
/// one crafted file (or a FIFO, or a symlink to a huge outside
/// file) hangs or OOMs first touch, and a symlinked registry
/// reads run state from — and appends events to — outside the
/// workspace. Caps are generous for real runs: a 16 MiB record
/// or plan (baseline failing-test lists included), 64 MiB of
/// events or checkpoint session, 100,000 events.
pub const RUN_RECORD_MAX_BYTES: u64 = 16 * 1024 * 1024;
pub const RUN_EVENTS_MAX_BYTES: u64 = 64 * 1024 * 1024;
pub const RUN_SESSION_MAX_BYTES: u64 = 64 * 1024 * 1024;
pub const RUN_EVENTS_MAX_COUNT: usize = 100_000;
/// Record-shape count caps (ADR-211): the file cap alone still
/// lets a crafted record carry millions of tiny entries into
/// diff/summary loops. Real runs touch far fewer files, steps,
/// and roles than these bounds.
pub const RUN_RECORD_MAX_FILES_TOUCHED: usize = 10_000;
pub const RUN_RECORD_MAX_CHECKPOINTS: usize = 10_000;
pub const RUN_RECORD_MAX_MAP_ENTRIES: usize = 1_000;
/// Registry entries examined at most by `list_run_ids`
/// (ADR-211), so a seeded directory of millions of names cannot
/// make every listing allocate without bound.
pub const RUN_REGISTRY_MAX_ENTRIES_SCANNED: usize = 100_000;

/// Why a registry read produced no text: the file is absent
/// (callers keep their missing-file semantics), or it refused
/// (symlink, non-regular, over cap, unreadable) with the reason.
pub(crate) enum RegistryReadError {
    Missing,
    Refused(String),
}

/// Refuse a symlinked `.ai` or `.ai/agent_runs` below the
/// workspace root (ADR-211), mirroring ADR-210 for chats: the
/// root itself may be a symlink (a legitimately linked
/// checkout); only the state directories below it are held.
/// `extra` holds one more directory below the registry (the
/// snapshots subdirectory) to the same rule.
pub(crate) fn refuse_symlinked_registry_dirs(
    root: &Path,
    extra: Option<&Path>,
) -> Result<(), String> {
    let mut parts = vec![root.join(".ai"), runs_dir(root)];
    if let Some(extra) = extra {
        parts.push(extra.to_path_buf());
    }
    for part in parts {
        match std::fs::symlink_metadata(&part) {
            Ok(meta) if meta.file_type().is_symlink() => {
                return Err(format!(
                    "{} is a symlink; run records must live inside the workspace - replace it with a real directory",
                    part.display()
                ));
            }
            Ok(meta) if !meta.is_dir() => {
                return Err(format!(
                    "{} is not a directory; refusing to use it for run records",
                    part.display()
                ));
            }
            Ok(_) => {}
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => return Err(format!("cannot stat {}: {e}", part.display())),
        }
    }
    Ok(())
}

/// Bounded regular-file read for one registry file (ADR-211):
/// symlinked state directories, a symlinked/FIFO/device file,
/// and over-cap files refuse naming the path instead of
/// hanging, following outside the workspace, or reading
/// unbounded into memory. The read itself is capped too, so a
/// file growing between stat and read cannot exceed the bound.
pub(crate) fn read_registry_file(
    root: &Path,
    path: &Path,
    cap: u64,
    what: &str,
) -> Result<String, RegistryReadError> {
    let extra = path.parent().filter(|parent| *parent != runs_dir(root));
    refuse_symlinked_registry_dirs(root, extra).map_err(RegistryReadError::Refused)?;
    let meta = match std::fs::symlink_metadata(path) {
        Ok(meta) => meta,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            return Err(RegistryReadError::Missing)
        }
        Err(e) => {
            return Err(RegistryReadError::Refused(format!(
                "cannot read {}: {e}",
                path.display()
            )))
        }
    };
    if meta.file_type().is_symlink() {
        return Err(RegistryReadError::Refused(format!(
            "{} is a symlink; refusing to read a {what} through it - replace it with a real file",
            path.display()
        )));
    }
    if !meta.is_file() {
        return Err(RegistryReadError::Refused(format!(
            "{} is not a regular file; refusing to read it as a {what}",
            path.display()
        )));
    }
    if meta.len() > cap {
        return Err(RegistryReadError::Refused(format!(
            "{} is {} bytes, over the {cap}-byte {what} cap; refusing to load it",
            path.display(),
            meta.len()
        )));
    }
    use std::io::Read as _;
    let file = std::fs::File::open(path)
        .map_err(|e| RegistryReadError::Refused(format!("cannot read {}: {e}", path.display())))?;
    let mut raw = String::new();
    file.take(cap + 1)
        .read_to_string(&mut raw)
        .map_err(|e| RegistryReadError::Refused(format!("cannot read {}: {e}", path.display())))?;
    if raw.len() as u64 > cap {
        return Err(RegistryReadError::Refused(format!(
            "{} grew past the {cap}-byte {what} cap while reading; refusing",
            path.display()
        )));
    }
    Ok(raw)
}

/// Shape bounds every run record must satisfy, wherever it came
/// from: a file on disk, a sync-bundle payload, or a caller
/// about to persist one (ADR-211). One validator so the writer
/// can never persist a record the loader would refuse.
pub fn validate_record_shape(record: &RunRecord) -> Result<(), String> {
    if !valid_run_id(&record.run_id) {
        return Err(format!("invalid run id `{}`", record.run_id));
    }
    // ADR-521: the record states a canonical mode and a
    // task, as a plan step already must (ADR-300). The
    // writer stamps the record from the parsed mode's
    // canonical name (`ExecutionMode::as_str`) and refuses
    // an empty task before any record exists, so an
    // unknown mode, an alias the argument parser accepts
    // (`coder`, `site`), a padded or upper-case mode, and
    // a blank task are shapes no writer leaves; a crafted
    // record stating mode `banana` validated clean,
    // list/status/result certified it verbatim, and only
    // resume refused it, late and by another name. A
    // stated task binds with the caller's own padding.
    if !matches!(record.mode.as_str(), "code" | "web" | "chat" | "debug") {
        return Err(format!(
            "run record mode `{}` is not a canonical mode; \
             a run states code|web|chat|debug; refusing",
            record.mode
        ));
    }
    if record.task.trim().is_empty() {
        return Err("run record task is blank; a run states the task it ran; refusing".to_string());
    }
    // ADR-563: the record states an opening its writer
    // made, as a run-opening event already must
    // (ADR-542). The writer stamps the limits from the
    // bounded roles file, the defaults, or the bounded
    // stated overrides, the owner from its own process,
    // and the estimate from `estimate_cost`, which
    // states a zero on a known-free basis or an unknown
    // on a stated basis, never a price, beside the
    // fresh record's absent pair before the estimate
    // lands; a crafted record stating caps past every
    // hard bound validated clean and a resume seeded
    // its limits verbatim from the record, so the
    // stated caps evaded the bounds every other surface
    // enforces. The boundary limits, a stated owner
    // with or without its start time, an absent owner
    // pair (pre-ADR-103 records), and each stated
    // estimate basis bind as before; the cost cap
    // states any figure, zero meaning no cap, and the
    // estimate is not re-derived from the models.
    if !(1..=1_000).contains(&record.max_steps) {
        return Err(format!(
            "run record max_steps is {}; \
             a run states max_steps within 1..=1000; refusing",
            record.max_steps
        ));
    }
    if !(1_000..=3_600_000).contains(&record.run_timeout_ms) {
        return Err(format!(
            "run record run_timeout_ms is {}; \
             a run states run_timeout_ms within 1000..=3600000; refusing",
            record.run_timeout_ms
        ));
    }
    if !(1..=5).contains(&record.max_depth) {
        return Err(format!(
            "run record max_depth is {}; \
             a run states max_depth within 1..=5; refusing",
            record.max_depth
        ));
    }
    if record.owner_pid == Some(0) {
        return Err(
            "run record owner_pid is 0; a stated owner is the writer's own process; refusing"
                .to_string(),
        );
    }
    if record.owner_pid.is_none() && record.owner_started_at_ms.is_some() {
        return Err(
            "run record owner_started_at_ms is stated with no owner_pid; \
             a stated owner start names its owner; refusing"
                .to_string(),
        );
    }
    match (record.estimated_cost_micros, &record.cost_estimate_basis) {
        (None, None) => {}
        (Some(0), Some(basis))
            if matches!(
                basis.as_str(),
                "offline mock makes no Router calls"
                    | "every role this run uses is external \u{2014} the caller supplies them, so Assembly makes no Router calls"
                    | "every model this run will use is local ($0)"
                    | "every model this run will use is free or local ($0)"
                    | "every model this run will use is free via the Router"
            ) => {}
        (None, Some(basis))
            if basis.as_str()
                == "the Router publishes no per-model pricing, so the cost of paid models cannot be estimated"
                || ["boss", "code", "debug", "chat"].iter().any(|role| {
                    basis.as_str()
                        == format!("role `{role}` has no mapped model; its cost is unknown")
                }) => {}
        (Some(estimated), _) if estimated > 0 => {
            return Err(format!(
                "run record estimated_cost_micros is {estimated}; \
                 an estimate states a known zero or an unknown, never a price; refusing"
            ));
        }
        _ => {
            return Err(format!(
                "run record cost_estimate_basis states `{}` beside estimated_cost_micros {:?}; \
                 a stated basis is the one estimate_cost stamps for that estimate; refusing",
                record.cost_estimate_basis.as_deref().unwrap_or(""),
                record.estimated_cost_micros
            ));
        }
    }
    // ADR-566: the record states an offline flag
    // its estimate priced, the coherence the
    // opening left as its residual (ADR-563). The
    // flag stamps from the request and every
    // resume segment inherits it, and
    // estimate_cost stamps the offline basis
    // exactly when the flag is set, beside the
    // fresh record's absent pair before the
    // estimate lands; a crafted online record
    // stating the offline basis validated clean
    // and certified a free opening its segment
    // never priced, while an offline record
    // stating a free-via-Router or unknown basis
    // certified an estimate no offline segment
    // stamps. The estimate is still not
    // re-derived from the advertised models, and
    // an offline record's spend, usage, fallback,
    // and baseline stay unjudged: the
    // resume-seeding fixtures seed online segment
    // shapes into offline records to exercise
    // seeding without a Router, and judging those
    // fields needs the fixtures rebuilt on a mock
    // Router first.
    let offline_basis =
        record.cost_estimate_basis.as_deref() == Some("offline mock makes no Router calls");
    if record.cost_estimate_basis.is_some() && offline_basis != record.offline_mock {
        return Err(format!(
            "run record cost_estimate_basis states `{}` beside offline_mock {}; \
             the offline basis is stamped exactly for an offline segment; refusing",
            record.cost_estimate_basis.as_deref().unwrap_or(""),
            record.offline_mock
        ));
    }
    // ADR-525: a chat record states no write counters
    // or touched files, as its mode must already be
    // canonical (ADR-521). Chat is one read-only ask
    // and never resumes, so its segment starts from a
    // fresh base and its result carries the empty
    // patches/verifications/judge_rejections counters
    // and file list the writer stamps verbatim at
    // finalize; a crafted chat record stating patches
    // and a touched file validated clean and
    // list/status/result certified a read-only ask as
    // a run that wrote. The write modes state the
    // same counters and files as before.
    if record.mode == "chat" {
        for (name, count) in [
            ("patches", record.patches),
            ("verifications", record.verifications),
            ("judge_rejections", record.judge_rejections),
        ] {
            if count > 0 {
                return Err(format!(
                    "run record mode is `chat` but {name} is {count}; \
                     a chat run is a read-only ask and states no write \
                     counters; refusing"
                ));
            }
        }
        if !record.files_touched.is_empty() {
            return Err(format!(
                "run record mode is `chat` but files_touched states {}; \
                 a chat run is a read-only ask and touches no files; refusing",
                record.files_touched.join(", ")
            ));
        }
        // ADR-527: the same one ask bounds the rest of
        // the record's shape. Chat never resumes, so
        // its segment starts from a fresh base: the
        // writer stamps steps 1 on an answered ask and
        // 0 on a failed one, the resume counter only
        // increments on a path chat is refused from,
        // and the baseline decision is stated
        // `skipped`, which the sink never persists, so
        // the recorded gate_baseline stays absent; a
        // crafted chat record stating forty steps,
        // three resumes, and a captured baseline
        // validated clean and list/status/result
        // certified one read-only ask as a resumed
        // multi-step run that captured the gate. The
        // write modes state the same steps, resumes,
        // and baseline as before.
        if record.steps > 1 {
            return Err(format!(
                "run record mode is `chat` but steps is {}; \
                 a chat run is one ask and states at most one step; refusing",
                record.steps
            ));
        }
        if record.resumes > 0 {
            return Err(format!(
                "run record mode is `chat` but resumes is {}; \
                 a chat run is one ask and never resumes; refusing",
                record.resumes
            ));
        }
        if record.gate_baseline.is_some() {
            return Err("run record mode is `chat` but gate_baseline is recorded; \
                 a chat run runs no gate and captures no baseline; refusing"
                .to_string());
        }
        // ADR-528: the same one ask states no checkpoint
        // history or current step. Chat never runs the
        // engine loop, so no Checkpoint or StepFinished
        // event ever reaches the sink that pushes
        // checkpoints and stamps current_step and
        // current_action, and chat never resumes, so its
        // segment starts from the fresh base's empty
        // list, zero step, and no action; a crafted chat
        // record stating checkpoints, a current step of
        // forty, and a current action validated clean,
        // and status certified one read-only ask as a run
        // forty steps in, mid-action, holding a
        // checkpoint history a resume could continue
        // from. The write modes state the same history
        // as before.
        if !record.checkpoints.is_empty() {
            return Err(format!(
                "run record mode is `chat` but checkpoints states {} entr{}; \
                 a chat run is one ask and records no checkpoints; refusing",
                record.checkpoints.len(),
                if record.checkpoints.len() == 1 {
                    "y"
                } else {
                    "ies"
                }
            ));
        }
        if record.current_step > 0 {
            return Err(format!(
                "run record mode is `chat` but current_step is {}; \
                 a chat run is one ask and states no current step; refusing",
                record.current_step
            ));
        }
        if let Some(action) = &record.current_action {
            return Err(format!(
                "run record mode is `chat` but current_action states `{action}`; \
                 a chat run is one ask and states no current action; refusing"
            ));
        }
    }
    // ADR-298: the terminal fields must agree with the
    // stored status the way the writer leaves them. Start
    // and resume clear finished_at/stop_reason/budget_kind/
    // failure_category/error and the terminal write sets
    // them; `interrupted` is derived from a stale running
    // record and never stored; budget_kind exists only
    // beside a budget_exhausted stop reason (ADR-061); a
    // completed run carries no error or failure label
    // (ADR-157). A crafted record stating otherwise read as
    // two stories at once: running yet finished, ok yet
    // failed, stored-interrupted yet terminal to cancel and
    // resumable to resume. Absent structured fields stay
    // absent: pre-ADR-061/157 records and the
    // cancel-finalized shape derive their reason from the
    // stored status exactly as before.
    if record.status == RunStatus::Interrupted {
        return Err(
            "run record stores status `interrupted`; interrupted is derived \
             from a stale running record and is never stored; refusing"
                .to_string(),
        );
    }
    if record.status == RunStatus::Running
        && (record.finished_at_ms.is_some()
            || record.stop_reason.is_some()
            || record.budget_kind.is_some()
            || record.failure_category.is_some()
            || record.error.is_some()
            || record.error_kind.is_some())
    {
        return Err("run record is `running` but carries terminal fields \
             (finished_at_ms/stop_reason/budget_kind/failure_category/error); \
             a running segment has not stopped; refusing"
            .to_string());
    }
    if record.budget_kind.is_some() && record.stop_reason != Some(StopReason::BudgetExhausted) {
        return Err(
            "run record carries `budget_kind` without a `budget_exhausted` \
             stop_reason; the kind exists only when a budget fired; refusing"
                .to_string(),
        );
    }
    if record.stop_reason == Some(StopReason::Complete) && record.status != RunStatus::Ok {
        return Err(format!(
            "run record stop_reason is `complete` but status is `{}`; \
             only an ok run completes; refusing",
            record.status.as_str()
        ));
    }
    if record.status == RunStatus::Ok
        && (record.error.is_some()
            || record.error_kind.is_some()
            || record.failure_category.is_some()
            || matches!(
                record.stop_reason,
                Some(reason) if reason != StopReason::Complete
            ))
    {
        return Err(
            "run record is `ok` but carries an error, a failure category, \
             or a non-complete stop_reason; a completed run states none \
             of them; refusing"
                .to_string(),
        );
    }
    // ADR-565: the record states a stop its ending
    // stamped, as a terminal event already must
    // (ADR-546). Finalize stamps the stop reason the
    // typed ending proves, a budget stop always
    // beside its kind, and the exact failure
    // category or the category the stop reason
    // proves; cancel-finalize and pre-ADR-061
    // records state neither field, and a pre-ADR-157
    // record states the stop with no category. A
    // crafted cancelled record stating a
    // budget-exhausted stop validated clean, and
    // status derived a raise-the-cap next action
    // for a run the operator cancelled. The
    // eval-only slice_coverage category is never
    // stamped on a record, and the stagnation
    // categories ride only a stagnation ending; an
    // error ending stating a cancelled stop binds,
    // since a chat ask cancelled mid-completion
    // finalizes as error, and the error kind's
    // vocabulary stays unjudged beyond its shape
    // (ADR-564).
    if record.stop_reason == Some(StopReason::BudgetExhausted) && record.budget_kind.is_none() {
        return Err(
            "run record stop_reason is `budget_exhausted` but budget_kind is absent; \
             a budget stop states which budget fired; refusing"
                .to_string(),
        );
    }
    if record.failure_category.is_some() && record.stop_reason.is_none() {
        return Err(format!(
            "run record failure_category is `{}` but stop_reason is absent; \
             a stated category rides the stop it classifies; refusing",
            record
                .failure_category
                .map(|category| category.as_str())
                .unwrap_or("")
        ));
    }
    if record.failure_category == Some(FailureCategory::SliceCoverage) {
        return Err("run record failure_category is `slice_coverage`; \
             that category is eval-only and never stamped on a record; refusing"
            .to_string());
    }
    let stated_stop_binds = match record.status {
        RunStatus::Cancelled => matches!(record.stop_reason, None | Some(StopReason::Cancelled)),
        RunStatus::Stagnation => matches!(
            record.stop_reason,
            None | Some(StopReason::VerificationFailed | StopReason::Other)
        ),
        RunStatus::RouterUnreachable => matches!(
            record.stop_reason,
            None | Some(StopReason::UpstreamUnavailable)
        ),
        RunStatus::Refused => matches!(
            record.stop_reason,
            None | Some(StopReason::Other | StopReason::UpstreamUnavailable)
        ),
        _ => true,
    };
    if !stated_stop_binds {
        return Err(format!(
            "run record is `{}` but stop_reason is `{}`; \
             a stated stop is the one its ending stamps; refusing",
            record.status.as_str(),
            record
                .stop_reason
                .map(|reason| reason.as_str())
                .unwrap_or("")
        ));
    }
    let stated_category_binds = match record.status {
        RunStatus::Cancelled => matches!(
            record.failure_category,
            None | Some(FailureCategory::Cancelled)
        ),
        RunStatus::Stagnation => matches!(
            record.failure_category,
            None | Some(FailureCategory::StagnationIdentical | FailureCategory::GatePressure)
        ),
        RunStatus::RouterUnreachable => matches!(
            record.failure_category,
            None | Some(FailureCategory::Transport)
        ),
        RunStatus::Refused => matches!(
            record.failure_category,
            None | Some(FailureCategory::Unclassified | FailureCategory::Transport)
        ),
        RunStatus::Error => !matches!(
            record.failure_category,
            Some(FailureCategory::StagnationIdentical | FailureCategory::GatePressure)
        ),
        _ => true,
    };
    if !stated_category_binds {
        return Err(format!(
            "run record is `{}` but failure_category is `{}`; \
             a stated category is the one its ending stamps; refusing",
            record.status.as_str(),
            record
                .failure_category
                .map(|category| category.as_str())
                .unwrap_or("")
        ));
    }
    if let (Some(stop_reason), Some(category)) = (record.stop_reason, record.failure_category) {
        // The exact label refines the category the
        // stop reason proves only where the terminal
        // variant proves it: the stagnation shape
        // beside a verification or plain stagnation
        // stop, and the completion review beside a
        // review rejection. Every other stated pair
        // is the stop reason's own category.
        let category_binds = match stop_reason {
            StopReason::VerificationFailed => matches!(
                category,
                FailureCategory::GateFailure
                    | FailureCategory::StagnationIdentical
                    | FailureCategory::GatePressure
            ),
            StopReason::ReviewRejected => matches!(
                category,
                FailureCategory::ReviewReject | FailureCategory::CriterionUnmet
            ),
            StopReason::Other => matches!(
                category,
                FailureCategory::Unclassified
                    | FailureCategory::StagnationIdentical
                    | FailureCategory::GatePressure
            ),
            _ => FailureCategory::from_stop_reason(stop_reason) == Some(category),
        };
        if !category_binds {
            return Err(format!(
                "run record failure_category is `{}` beside stop_reason `{}`; \
                 a stated category is the one its stop proves; refusing",
                category.as_str(),
                stop_reason.as_str()
            ));
        }
    }
    // ADR-564: the record states progress and an
    // ending its writer made, as a step or terminal
    // event already must (ADR-549, ADR-546). The sink
    // stamps steps, current step, and current action
    // together at a finished step and appends that
    // step's checkpoint (an early checkpoint states
    // the completed count so far), the terminal write
    // stamps the cumulative step count at or past
    // every checkpoint and the deduplicated touched
    // files, and every non-ok terminal write,
    // cancel-finalize included, stamps its stated
    // error beside a stated kind or, for stagnation
    // and the plain refusal, no kind; a crafted record
    // stating checkpoints past its steps, blank and
    // repeated files, and a failed ending naming no
    // error validated clean and status certified
    // progress no writer made. A chat record's one
    // step beside no current step, repeated checkpoint
    // steps across segments, and separator-variant
    // file spellings bind as before; checkpoint at_ms
    // states segment elapsed and can fall across a
    // resume, the session head and the current
    // action's label vocabulary are not re-derived,
    // and the error kind's vocabulary is not judged
    // beyond its stated shape.
    for (index, checkpoint) in record.checkpoints.iter().enumerate() {
        if checkpoint.step > record.steps {
            return Err(format!(
                "run record checkpoints states step {} past steps {}; \
                 a checkpoint states a step the run reached; refusing",
                checkpoint.step, record.steps
            ));
        }
        if index > 0 && checkpoint.step < record.checkpoints[index - 1].step {
            return Err(format!(
                "run record checkpoints states step {} after step {}; \
                 checkpoints state the steps in order; refusing",
                checkpoint.step,
                record.checkpoints[index - 1].step
            ));
        }
    }
    if record.current_step > record.steps {
        return Err(format!(
            "run record current_step is {} past steps {}; \
             the current step is a step the run reached; refusing",
            record.current_step, record.steps
        ));
    }
    // ADR-594: the record states steps its segments
    // ran, as an engine event states the step its
    // writer stamped (ADR-593). A segment runs at
    // most the remaining steps under the bounded
    // 1..=1000 cap, or one step when a lowered cap
    // already sits behind the base count, and each
    // resume states its count before the segment
    // runs, so the count states at most 1000 steps
    // plus one per resume; a crafted record stating
    // 99999 steps beside no resume validated clean
    // and list, status, and the digest certified a
    // run no segments ran. The cap itself and a
    // lowered cap's one step per resume bind as
    // before; the terminal and receipt logical
    // step state no resume count beside them and
    // stay stated.
    if u64::from(record.steps) > 1000 + u64::from(record.resumes) {
        return Err(format!(
            "run record steps is {} beside {} resume(s); \
             a run states at most 1000 steps plus one per resume; refusing",
            record.steps, record.resumes
        ));
    }
    if let Some(action) = &record.current_action {
        // ADR-588: the record states a current action
        // its step finished, as a step event states a
        // step its writer took (ADR-549), the label
        // vocabulary ADR-564 named as not re-derived.
        // The sink stamps current_step and
        // current_action together from the
        // StepFinished event, whose action is the
        // engine's describe label at a step from the
        // first, so an invented label or a stated
        // action beside current step zero is a shape
        // no writer leaves; a crafted record stating
        // current action banana beside step zero
        // validated clean and status certified a
        // current step no writer finished. A stated
        // step beside no action binds as before: the
        // terminal write stamps the attempted count
        // past the last finished step, and the resume
        // floor raises current_step at the counters.
        if step_action_class(action).is_none() || record.current_step == 0 {
            return Err(format!(
                "run record current_action states `{action}` beside current_step {}; \
                 a stated current action is the describe label of the step it finished; refusing",
                record.current_step
            ));
        }
    }
    for (index, file) in record.files_touched.iter().enumerate() {
        // ADR-590: a touched file is the
        // workspace-relative path its writer wrote,
        // never an escaped path beside the boundary
        // check_write refuses.
        if !crate::stated_write_path_binds(file) {
            return Err(format!(
                "run record files_touched states `{file}`; \
                 a touched file is a workspace-relative path inside the workspace; refusing"
            ));
        }
        if file.trim().is_empty() {
            return Err(
                "run record files_touched carries a blank entry; a blank entry names no file; refusing"
                    .to_string(),
            );
        }
        if record.files_touched[..index].contains(file) {
            return Err(format!(
                "run record files_touched lists `{file}` twice; \
                 the touched files are stated once each; refusing"
            ));
        }
    }
    if record.status.is_terminal() && record.status != RunStatus::Ok {
        match &record.error {
            Some(error) if !error.trim().is_empty() => {}
            _ => {
                return Err(format!(
                    "run record is `{}` but states no error; \
                     every non-ok terminal write stamps its error; refusing",
                    record.status.as_str()
                ));
            }
        }
    }
    if let Some(kind) = &record.error_kind {
        if kind.trim().is_empty() || kind.trim() != kind.as_str() {
            return Err(format!(
                "run record error_kind states `{kind}`; \
                 a stated error kind names its kind; refusing"
            ));
        }
    }
    // ADR-571: the record states an error kind its
    // ending stamped, the vocabulary ADR-564 and
    // ADR-565 named as their residual. Finalize
    // stamps the kind the typed ending proves: the
    // engine/chat kinds beside an error ending
    // (`error_kind_for` and the typed budget, scope,
    // and cancellation kinds), no kind beside
    // stagnation, `cancelled` beside a cancellation
    // (cancel-finalize included), the unreachable
    // kind beside an unreachable Router, and the
    // structured refusal codes beside a refusal,
    // each beside the stop that ending proves; a
    // crafted stagnation record stating a cost-cap
    // kind, or an error record stating an invented
    // kind beside a scope stop, validated clean and
    // status certified two endings at once. An
    // absent kind binds as before: old records and
    // the plain refusal state none, and a stated
    // kind beside no stop is the pre-ADR-061 shape
    // the derivation reads. A plan step's kind is
    // not judged here: pre-record refusal codes ride
    // it beside the model kinds.
    if let Some(kind) = record.error_kind.as_deref() {
        let kind_binds_status = match record.status {
            RunStatus::Stagnation => false,
            RunStatus::Cancelled => kind == "cancelled",
            RunStatus::RouterUnreachable => kind == "router_unreachable",
            RunStatus::Error => matches!(
                kind,
                "cancelled"
                    | "cost_cap_exceeded"
                    | "deadline_exceeded"
                    | "scope_denied"
                    | "role_external"
                    | "error"
            ),
            RunStatus::Refused => matches!(
                kind,
                "invalid_router_endpoint"
                    | "invalid_models_timeout"
                    | "unknown_model"
                    | "local_unavailable"
            ),
            // A running or ok record states no kind;
            // the terminal-fields check above refuses
            // it before this point.
            RunStatus::Running | RunStatus::Ok | RunStatus::Interrupted => false,
        };
        let kind_binds_stop = match (kind, record.stop_reason) {
            (_, None) => true,
            ("cancelled", Some(stop)) => stop == StopReason::Cancelled,
            ("cost_cap_exceeded", Some(stop)) => {
                stop == StopReason::BudgetExhausted && record.budget_kind == Some(BudgetKind::Cost)
            }
            ("deadline_exceeded", Some(stop)) => {
                stop == StopReason::BudgetExhausted
                    && record.budget_kind == Some(BudgetKind::Deadline)
            }
            ("scope_denied", Some(stop)) => stop == StopReason::ScopeDenied,
            ("role_external", Some(stop)) => stop == StopReason::Other,
            ("error", Some(stop)) => {
                !matches!(
                    stop,
                    StopReason::Complete | StopReason::Cancelled | StopReason::ScopeDenied
                ) && (stop != StopReason::BudgetExhausted
                    || record.budget_kind == Some(BudgetKind::Steps))
            }
            ("router_unreachable" | "local_unavailable", Some(stop)) => {
                stop == StopReason::UpstreamUnavailable
            }
            (
                "invalid_router_endpoint" | "invalid_models_timeout" | "unknown_model",
                Some(stop),
            ) => stop == StopReason::Other,
            _ => false,
        };
        if !kind_binds_status || !kind_binds_stop {
            return Err(format!(
                "run record error_kind states `{kind}` beside status `{}` and stop_reason {:?}; \
                 a stated error kind is the one its ending stamps; refusing",
                record.status.as_str(),
                record.stop_reason
            ));
        }
    }
    // ADR-513: the cost trio must agree the way the
    // writer's combined-cost rule leaves it (ADR-143),
    // as slice receipts already must (ADR-305): measured
    // states no unpriced call, partial states a measured
    // floor beside unpriced calls, and unknown states no
    // measured sum. A crafted record claiming measured
    // $0 beside ten unpriced calls validated clean and
    // `runs list` stated the measured zero verbatim. An
    // unrecorded count (None) and the pre-ADR-143 unknown
    // shape stay as they were.
    //
    // ADR-596: a measured state states its sum,
    // beside the receipt sum ADR-596 judges. The
    // writer stamps a measured state only with its
    // measured sum (the fresh record and every
    // mint), and the pre-ADR-143 shape states
    // unknown beside no sum, so a measured state
    // beside no sum is a completeness claim no
    // writer proved; a crafted record stating one
    // validated clean and list and status
    // certified the measured state verbatim. A
    // measured sum beside an unrecorded count (the
    // ADR-513 survivor the finalize digest stamps
    // back), a partial floor beside an unrecorded
    // count (the pre-ADR-143 resume), and the
    // unknown shape bind as before.
    match record.cost_state {
        CostState::Measured if record.measured_cost_micros.is_none() => {
            return Err(
                "run record cost_state is `measured` but measured_cost_micros is absent; \
                 a measured cost states its measured sum; refusing"
                    .to_string(),
            );
        }
        CostState::Measured if record.unknown_cost_calls.is_some_and(|n| n > 0) => {
            return Err(format!(
                "run record cost_state is `measured` but unknown_cost_calls is {}; \
                 a measured cost states no unpriced call; refusing",
                record.unknown_cost_calls.unwrap_or(0)
            ));
        }
        CostState::Partial if record.measured_cost_micros.is_none() => {
            return Err(
                "run record cost_state is `partial` but measured_cost_micros is absent; \
                 a partial cost states its measured floor; refusing"
                    .to_string(),
            );
        }
        CostState::Partial if record.unknown_cost_calls == Some(0) => {
            return Err(
                "run record cost_state is `partial` but unknown_cost_calls is 0; \
                 a partial cost states unpriced calls beside its floor; refusing"
                    .to_string(),
            );
        }
        CostState::Unknown if record.measured_cost_micros.is_some() => {
            return Err(format!(
                "run record cost_state is `unknown` but measured_cost_micros is {}; \
                 an unknown cost states no measured sum; refusing",
                record.measured_cost_micros.unwrap_or(0)
            ));
        }
        CostState::Unknown if record.unknown_cost_calls == Some(0) => {
            return Err(
                "run record cost_state is `unknown` but unknown_cost_calls is 0; \
                 an unknown cost states unpriced calls or an unrecorded count; refusing"
                    .to_string(),
            );
        }
        _ => {}
    }
    // ADR-514: the record's times must state one history,
    // as plan records already must (ADR-300). The writer
    // stamps created and started together, never moves
    // started on resume, and sets finished_at_ms at every
    // terminal write (finalize and cancel-finalize alike);
    // a crafted terminal record with no finish validated
    // clean and the savings meter dropped it silently,
    // neither an entry nor an excluded count, and a record
    // finished before it started stated a history no
    // writer could have left. The heartbeat stays
    // unjudged: it is liveness, not history.
    if record.started_at_ms < record.created_at_ms {
        return Err(format!(
            "run record started_at_ms {} is before created_at_ms {}; \
             a run starts when it is created or later; refusing",
            record.started_at_ms, record.created_at_ms
        ));
    }
    if record.status.is_terminal() && record.finished_at_ms.is_none() {
        return Err(format!(
            "run record is `{}` but carries no finished_at_ms; \
             every terminal write stamps its finish; refusing",
            record.status.as_str()
        ));
    }
    if let Some(finished) = record.finished_at_ms {
        if finished < record.started_at_ms {
            return Err(format!(
                "run record finished_at_ms {finished} is before started_at_ms {}; \
                 a run finishes when it started or later; refusing",
                record.started_at_ms
            ));
        }
    }
    // ADR-515: the per-role usage must state the calls
    // behind its bytes, as the cost trio and the record
    // times now agree (ADR-513, ADR-514). The writer
    // creates a role entry only as it counts the attempt
    // (ADR-075), so a stated role states at least one
    // call, and its slowest attempt never exceeds the
    // summed latency (ADR-111); a crafted record stating
    // zero calls beside megabytes of coder bytes validated
    // clean and the savings meter certified the invented
    // bytes as estimated savings. Unrecorded usage and
    // recorded-empty usage bind as before.
    if let Some(by_role) = &record.usage_by_role {
        for (role, usage) in by_role {
            if usage.calls == 0 {
                return Err(format!(
                    "run record usage_by_role states role `{role}` with 0 calls; \
                     a stated role states the attempts behind its bytes; refusing"
                ));
            }
            // ADR-577: the stated role states the
            // system bytes its attempts sent, as a
            // ModelCall event now must; the writer
            // counts an attempt only as it sends the
            // system prompt it always renders.
            if usage.system_bytes == 0 {
                return Err(format!(
                    "run record usage_by_role role `{role}` states {} calls beside \
                     0 system bytes; a stated role states the system prompt its \
                     attempts sent; refusing",
                    usage.calls
                ));
            }
            if usage.latency_ms_max > usage.latency_ms_total {
                return Err(format!(
                    "run record usage_by_role role `{role}` latency_ms_max {} \
                     exceeds latency_ms_total {}; the slowest attempt is part \
                     of the summed latency; refusing",
                    usage.latency_ms_max, usage.latency_ms_total
                ));
            }
        }
    }
    // ADR-516: the per-role spend must not outspend the
    // total it breaks down, as plan steps must sum to
    // their plan total (ADR-300). The writer seeds the
    // planner total and the per-role spend from the same
    // base record and adds each priced attempt to both,
    // checkpointing the per-role map at step boundaries,
    // so the stated roles sum to at most cost_micros; a
    // crafted record stating measured $0 beside recorded
    // coder spend validated clean, the digest stated both
    // stories, and a resume seeded the total cap from the
    // $0 while the per-role cap read the spend. The map
    // may lag the total (priced calls after the last
    // checkpoint, a chat segment), so this is a bound,
    // not equality.
    let role_spend: u128 = record
        .cost_by_role
        .values()
        .map(|spent| u128::from(*spent))
        .sum();
    if role_spend > u128::from(record.cost_micros) {
        return Err(format!(
            "run record cost_by_role sums to {role_spend} micro-dollars, \
             over cost_micros {}; the per-role spend breaks down the \
             total and never outspends it; refusing",
            record.cost_micros
        ));
    }
    // ADR-519: the role naming each per-role entry must
    // state a role, as the spend and usage it names must
    // agree above (ADR-515, ADR-516). The writer keys
    // every map by a canonical role name (planner role
    // literals, the role map's normalized keys, the
    // Router assignment's canonical modes) and states
    // only usable model ids, so a blank or padded key
    // and a blank model are shapes no writer leaves; a
    // crafted record stating its coder spend under a
    // blank role validated clean, and a resume seeded
    // the per-role cap lookup by the canonical name,
    // which the blank entry never matches, so the stated
    // spend evaded the per-role cap it was recorded
    // under. A stated non-canonical role name and a
    // padded model id the Router stated verbatim bind
    // as before: only the blank naming refuses.
    for (name, roles) in [
        (
            "cost_by_role",
            record.cost_by_role.keys().collect::<Vec<_>>(),
        ),
        ("models_used", record.models_used.keys().collect::<Vec<_>>()),
        (
            "fallback_models",
            record.fallback_models.keys().collect::<Vec<_>>(),
        ),
        (
            "usage_by_role",
            record
                .usage_by_role
                .as_ref()
                .map(|by_role| by_role.keys().collect::<Vec<_>>())
                .unwrap_or_default(),
        ),
    ] {
        for role in roles {
            if role.trim().is_empty() || role.trim() != role.as_str() {
                return Err(format!(
                    "run record {name} states role `{role}`; \
                     a per-role entry names its role; refusing"
                ));
            }
        }
    }
    for (name, models) in [
        ("models_used", &record.models_used),
        ("fallback_models", &record.fallback_models),
    ] {
        for (role, model) in models {
            if model.trim().is_empty() {
                return Err(format!(
                    "run record {name} states no model for role `{role}`; \
                     a stated role states the model it used; refusing"
                ));
            }
        }
    }
    if record.files_touched.len() > RUN_RECORD_MAX_FILES_TOUCHED {
        return Err(format!(
            "run record lists {} touched files, over the {RUN_RECORD_MAX_FILES_TOUCHED} cap; refusing",
            record.files_touched.len()
        ));
    }
    if record.checkpoints.len() > RUN_RECORD_MAX_CHECKPOINTS {
        return Err(format!(
            "run record lists {} checkpoints, over the {RUN_RECORD_MAX_CHECKPOINTS} cap; refusing",
            record.checkpoints.len()
        ));
    }
    for (name, len) in [
        ("cost_by_role", record.cost_by_role.len()),
        ("models_used", record.models_used.len()),
        ("fallback_models", record.fallback_models.len()),
        (
            "usage_by_role",
            record.usage_by_role.as_ref().map_or(0, |m| m.len()),
        ),
    ] {
        if len > RUN_RECORD_MAX_MAP_ENTRIES {
            return Err(format!(
                "run record {name} carries {len} entries, over the {RUN_RECORD_MAX_MAP_ENTRIES} cap; refusing"
            ));
        }
    }
    if let Some(baseline) = &record.gate_baseline {
        // ADR-303: only a captured/cache baseline is ever
        // recorded (the event guard persists nothing else), and
        // its exclusions must state the capture shape; a resume
        // segment inherits this grant verbatim, so an
        // off/config/skipped or incoherent baseline refuses.
        if !matches!(
            baseline.source,
            BaselineSource::Captured | BaselineSource::Cache
        ) {
            return Err(format!(
                "run record gate baseline source is `{}`, not captured/cache; refusing",
                baseline.source.as_str()
            ));
        }
        validate_gate_baseline_shape(baseline).map_err(|e| format!("run record {e}"))?;
        if baseline.failing_tests.len() > RUN_RECORD_MAX_FILES_TOUCHED
            || baseline.failing_test_fingerprints.len() > RUN_RECORD_MAX_FILES_TOUCHED
            || baseline.commands.len() > RUN_RECORD_MAX_MAP_ENTRIES
        {
            return Err(
                "run record gate baseline carries more entries than the record caps allow; refusing"
                    .to_string(),
            );
        }
    }
    Ok(())
}

/// Snapshot bounds (ADR-062): a before-image is observability, so
/// it is capped hard — per file, in total per run, and in file
/// count. A file beyond a bound records *why* no image was kept,
/// and `runs diff` reports that instead of inventing a diff.
pub const SNAPSHOT_MAX_FILE_BYTES: usize = 256 * 1024;
pub const SNAPSHOT_MAX_TOTAL_BYTES: usize = 2 * 1024 * 1024;
pub const SNAPSHOT_MAX_FILES: usize = 128;
/// Output bound for one `runs diff` (ADR-062); truncation is
/// stated in the output, never silent.
pub const DIFF_MAX_BYTES: usize = 64 * 1024;
const DIFF_CONTEXT_LINES: usize = 3;
const DIFF_MAX_NOTES: usize = 50;

/// One file's before-image, or why none was kept.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SnapshotEntry {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub before: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unavailable: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
struct RunSnapshots {
    #[serde(default)]
    files: BTreeMap<String, SnapshotEntry>,
}

/// On-disk snapshot store size cap (ADR-187): the write side
/// caps content at SNAPSHOT_MAX_TOTAL_BYTES, but JSON escaping
/// can expand it several-fold, so the read cap is generous —
/// still a hard bound, so a hostile or corrupted multi-GB
/// store is refused as unreadable instead of being read whole
/// into memory by `runs diff` or a resume.
const SNAPSHOT_STORE_MAX_BYTES: u64 = 16 * 1024 * 1024;

/// Load and validate a snapshot store from disk. Returns the
/// store plus whether an existing store was unreadable (over
/// the size cap, unparseable, or carrying entries the write
/// side could never have produced: too many files, an
/// over-cap before-image, or over-cap total content). An
/// unreadable store is never overwritten and never diffed
/// from — its images may still be recoverable by hand.
fn load_snapshot_store(root: &Path, path: &Path) -> (RunSnapshots, bool) {
    // ADR-211: the shared bounded reader — a symlinked store
    // or snapshots directory is unreadable, never followed.
    let text = match read_registry_file(root, path, SNAPSHOT_STORE_MAX_BYTES, "snapshot store") {
        Ok(text) => text,
        Err(RegistryReadError::Missing) => return (RunSnapshots::default(), false),
        Err(RegistryReadError::Refused(_)) => return (RunSnapshots::default(), true),
    };
    let Ok(data) = serde_json::from_str::<RunSnapshots>(&text) else {
        return (RunSnapshots::default(), true);
    };
    // ADR-251: the file map last-wins a repeated path, so a
    // second before-image silently replaced the first the
    // diff (and any reader of the raw store) was shown.
    // A repeated key is unreadable, exactly like an
    // unparseable store: never diffed from, never overwritten.
    if has_duplicate_keys(&text) {
        return (RunSnapshots::default(), true);
    }
    let total: usize = data
        .files
        .values()
        .filter_map(|e| e.before.as_ref().map(|b| b.len()))
        .fold(0usize, usize::saturating_add);
    // ADR-570: the store states a before-image its
    // writer took, as a receipt states a step its
    // writer took (ADR-569). `record_first_touch`
    // stamps exactly one of an image or an unavailable
    // reason from its three branches (secret withheld,
    // over the per-file cap, over the total cap) under
    // the confined write path's rendered key, and the
    // total branch fires only once the stored images
    // plus a within-cap image pass the total; a crafted
    // store stating both an image and a reason, a
    // secret file's image, a reason no branch stamps,
    // a total-cap reason beside no stored images, or a
    // traversal key loaded readable, so the diff
    // certified its notes verbatim and a resume kept
    // the forged entry as the file's first touch. A
    // legacy secret-withheld entry, a spaced path, and
    // a total-cap reason once the images reach the cap
    // bind as before; an innocent-named alias's image
    // states a target no boundary here re-derives.
    let total_cap_reason =
        format!("run snapshot total cap ({SNAPSHOT_MAX_TOTAL_BYTES} bytes) reached");
    let entry_shape = |key: &str, entry: &SnapshotEntry| {
        let rel = Path::new(key);
        // ADR-607: the key judge is string-based, never
        // Path absoluteness: on Windows "/etc/passwd" is
        // rooted but not absolute (no drive prefix), so
        // the Path-based judge bound it as confined and
        // both Windows CI jobs failed the seeded store
        // from wave 485 on, while Unix refused it. The
        // writer stamps display_rel_path, forward
        // slashes only, so a backslash key still refuses
        // beside the shared stated-write-path judge
        // (ADR-590), which refuses a leading separator,
        // a drive or UNC prefix, a colon stream, a
        // parent component, and no file component on
        // every platform.
        let key_binds = !key.contains('\\') && crate::stated_write_path_binds(key);
        if !key_binds {
            return false;
        }
        let secret = crate::is_secret_path(rel);
        match (&entry.before, &entry.unavailable) {
            (Some(before), None) => before.len() <= SNAPSHOT_MAX_FILE_BYTES && !secret,
            (None, Some(reason)) if reason.len() <= 1024 => {
                if reason == "secret-looking file: before-image withheld (ADR-042 denylist)" {
                    secret
                } else if reason == &total_cap_reason {
                    !secret && total > SNAPSHOT_MAX_TOTAL_BYTES - SNAPSHOT_MAX_FILE_BYTES
                } else if !secret {
                    reason
                        .strip_prefix("file is ")
                        .and_then(|rest| {
                            rest.strip_suffix(&format!(
                                " bytes, over the {SNAPSHOT_MAX_FILE_BYTES}-byte snapshot cap"
                            ))
                        })
                        .and_then(|size| size.parse::<usize>().ok())
                        .is_some_and(|size| size > SNAPSHOT_MAX_FILE_BYTES)
                } else {
                    false
                }
            }
            _ => false,
        }
    };
    let valid = data.files.len() <= SNAPSHOT_MAX_FILES
        && total <= SNAPSHOT_MAX_TOTAL_BYTES
        && data
            .files
            .iter()
            .all(|(key, entry)| entry_shape(key, entry));
    if valid {
        (data, false)
    } else {
        (RunSnapshots::default(), true)
    }
}

/// The per-run snapshot store (ADR-062): lazy first-touch
/// before-images, persisted beside the run record so they survive
/// resume segments. First touch wins — a file first patched in an
/// earlier segment keeps that segment's before-image, and a file
/// first patched after a resume snapshots at that later touch.
pub struct SnapshotStore {
    root: PathBuf,
    run_id: String,
    data: RunSnapshots,
    stored_bytes: usize,
    /// The on-disk store existed but did not parse: never
    /// overwrite it (the images it holds may still be recoverable
    /// by hand), and capture nothing new.
    unreadable: bool,
}

impl SnapshotStore {
    pub fn load(root: &Path, run_id: &str) -> Self {
        // ADR-179: an invalid id reads nothing and saves nothing.
        if !valid_run_id(run_id) {
            return Self {
                root: root.to_path_buf(),
                run_id: run_id.to_string(),
                data: RunSnapshots::default(),
                stored_bytes: 0,
                unreadable: true,
            };
        }
        let path = snapshots_path(root, run_id);
        let (data, unreadable) = load_snapshot_store(root, &path);
        let stored_bytes = data
            .files
            .values()
            .filter_map(|e| e.before.as_ref().map(|b| b.len()))
            .fold(0usize, usize::saturating_add);
        Self {
            root: root.to_path_buf(),
            run_id: run_id.to_string(),
            data,
            stored_bytes,
            unreadable,
        }
    }

    /// Record `before` as the before-image for `rel` if this run
    /// has not touched the file before. Returns true when the
    /// store changed and should be saved. Secret-looking paths
    /// (the ADR-042 denylist) and over-cap files record an
    /// unavailable reason instead of content — a patched secret
    /// is never duplicated into the run record area.
    pub fn record_first_touch(&mut self, rel: &Path, before: &str) -> bool {
        if self.unreadable {
            return false;
        }
        let key = crate::display_rel_path(rel);
        if self.data.files.contains_key(&key) {
            return false;
        }
        if self.data.files.len() >= SNAPSHOT_MAX_FILES {
            // Beyond the file cap nothing is recorded at all —
            // not even an unavailable entry, so the store itself
            // stays bounded. `runs diff` reports the missing
            // snapshot for such files.
            return false;
        }
        let entry = if crate::is_secret_path(rel) {
            SnapshotEntry {
                before: None,
                unavailable: Some(
                    "secret-looking file: before-image withheld (ADR-042 denylist)".to_string(),
                ),
            }
        } else if before.len() > SNAPSHOT_MAX_FILE_BYTES {
            SnapshotEntry {
                before: None,
                unavailable: Some(format!(
                    "file is {} bytes, over the {SNAPSHOT_MAX_FILE_BYTES}-byte snapshot cap",
                    before.len()
                )),
            }
        } else if self.stored_bytes + before.len() > SNAPSHOT_MAX_TOTAL_BYTES {
            SnapshotEntry {
                before: None,
                unavailable: Some(format!(
                    "run snapshot total cap ({SNAPSHOT_MAX_TOTAL_BYTES} bytes) reached"
                )),
            }
        } else {
            self.stored_bytes += before.len();
            SnapshotEntry {
                before: Some(before.to_string()),
                unavailable: None,
            }
        };
        self.data.files.insert(key, entry);
        true
    }

    pub fn save(&self) -> Result<(), String> {
        if self.unreadable {
            return Err("snapshot store is unreadable; not overwriting it".to_string());
        }
        let path = snapshots_path(&self.root, &self.run_id);
        refuse_symlinked_registry_dirs(&self.root, path.parent())?;
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir)
                .map_err(|e| format!("cannot create {}: {e}", dir.display()))?;
        }
        refuse_symlinked_registry_dirs(&self.root, path.parent())?;
        let text = serde_json::to_string(&self.data)
            .map_err(|e| format!("cannot serialize snapshots: {e}"))?;
        va_core::runtime::AtomicStateSync::write_atomic(&path, text.as_bytes())
            .map_err(|e| format!("cannot write snapshots: {e}"))
    }
}

/// One run's diff (ADR-062): unified-diff text of what the run
/// changed, plus honest notes for every touched file that could
/// not be diffed. The basis is each file's first-touch
/// before-image against the file's *current* workspace content,
/// so edits made after the run are included — the notes and the
/// `basis` field say so rather than pretending otherwise.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RunDiff {
    pub run_id: String,
    pub status: String,
    pub basis: String,
    pub diff: String,
    pub notes: Vec<String>,
    pub files_changed: u32,
    pub files_unavailable: u32,
    pub truncated: bool,
}

/// Build the diff for one run. Read-only: it never writes the
/// workspace or the run record, and it works for finished,
/// resumable, and still-running runs alike. An unknown run id is
/// the same structured `unknown_run` error every other run
/// surface returns.
pub fn run_diff(root: &Path, run_id: &str) -> Result<RunDiff, AgentError> {
    let record = load_record(root, run_id)?;
    let status = record.effective_status(now_ms());
    let mut notes: Vec<String> = Vec::new();
    let note = |notes: &mut Vec<String>, text: String| {
        if notes.len() < DIFF_MAX_NOTES {
            notes.push(text);
        }
    };
    let (snapshots, store_unreadable) = load_snapshot_store(root, &snapshots_path(root, run_id));
    if store_unreadable {
        note(
            &mut notes,
            "snapshot store exists but is unreadable; no before-images could be used".to_string(),
        );
    }
    let mut files: Vec<String> = record
        .files_touched
        .iter()
        .map(|f| crate::normalize_path_separators(f))
        .collect();
    for key in snapshots.files.keys() {
        if !files.contains(key) {
            files.push(key.clone());
        }
    }
    files.sort();
    files.dedup();
    if files.is_empty() {
        note(&mut notes, "the run touched no files".to_string());
    }
    let mut diff = String::new();
    let mut files_changed = 0u32;
    let mut files_unavailable = 0u32;
    let mut truncated = false;
    for file in &files {
        let rel = Path::new(file);
        let unavailable = |notes: &mut Vec<String>, reason: String| {
            note(notes, format!("{file}: {reason}"));
        };
        // Fail-closed path handling: a record is harness-written,
        // but a diff must never read outside the workspace.
        let path_ok = !rel.is_absolute()
            && rel
                .components()
                .all(|c| matches!(c, std::path::Component::Normal(_)));
        if !path_ok {
            files_unavailable += 1;
            unavailable(&mut notes, "not a workspace-relative path".to_string());
            continue;
        }
        if crate::is_secret_path(rel) {
            files_unavailable += 1;
            unavailable(
                &mut notes,
                "secret-looking file: diff withheld (ADR-042 denylist)".to_string(),
            );
            continue;
        }
        let Some(entry) = snapshots.files.get(file) else {
            files_unavailable += 1;
            unavailable(
                &mut notes,
                "no before-image recorded (the run predates ADR-062, or the snapshot caps were reached)"
                    .to_string(),
            );
            continue;
        };
        if let Some(reason) = &entry.unavailable {
            files_unavailable += 1;
            unavailable(&mut notes, reason.clone());
            continue;
        }
        let Some(before) = &entry.before else {
            files_unavailable += 1;
            unavailable(&mut notes, "snapshot entry carries no content".to_string());
            continue;
        };
        // ADR-214: confined bounded read. The old shape
        // checked only a symlinked final component (a parent
        // symlink escaped) and capped by symlink length (a
        // short link to a huge file read whole).
        let (current, deleted) =
            match crate::read_model_source(root, rel, SNAPSHOT_MAX_FILE_BYTES as u64) {
                Ok(text) => (text, false),
                Err(reason) => {
                    if std::fs::symlink_metadata(root.join(rel))
                        .is_err_and(|e| e.kind() == std::io::ErrorKind::NotFound)
                    {
                        (String::new(), true)
                    } else {
                        files_unavailable += 1;
                        unavailable(&mut notes, format!("current file unavailable: {reason}"));
                        continue;
                    }
                }
            };
        if !deleted && current == *before {
            // Touched but back to its before-image (or the write
            // never landed): no hunk, honestly absent.
            continue;
        }
        files_changed += 1;
        if truncated {
            continue;
        }
        let section = unified_diff(file, before, &current, deleted);
        if diff.len() + section.len() <= DIFF_MAX_BYTES {
            diff.push_str(&section);
        } else {
            // Truncate at a line boundary, reserving room for
            // the marker appended after the loop.
            truncated = true;
            let room = DIFF_MAX_BYTES.saturating_sub(diff.len() + 192);
            let mut cut = room.min(section.len());
            while cut > 0 && !section.is_char_boundary(cut) {
                cut -= 1;
            }
            if let Some(nl) = section[..cut].rfind('\n') {
                diff.push_str(&section[..=nl]);
            }
        }
    }
    if truncated {
        diff.push_str(&format!(
            "# diff truncated at {DIFF_MAX_BYTES} bytes ({files_changed} file(s) changed in total); inspect files individually for the rest\n"
        ));
    }
    if notes.len() >= DIFF_MAX_NOTES {
        notes.push("further per-file notes omitted".to_string());
    }
    Ok(RunDiff {
        run_id: record.run_id.clone(),
        status: status.as_str().to_string(),
        basis: "first-touch before-image vs current workspace content; edits made after the run are included"
            .to_string(),
        diff,
        notes,
        files_changed,
        files_unavailable,
        truncated,
    })
}

/// One diff operation with the before/after line cursors at its
/// position, so hunk headers need no second pass.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum DiffOp {
    Equal(usize, usize),
    Delete(usize, usize),
    Insert(usize, usize),
}

/// Render one file's unified diff: `diff --git` + `--- a/` +
/// `+++ b/` headers (forward-slash path, ADR-056), hunks with
/// three context lines. Line equality includes the line ending,
/// so a final-newline-only change still shows, with the standard
/// `\ No newline at end of file` marker.
fn unified_diff(path: &str, before: &str, after: &str, deleted: bool) -> String {
    let before_lines: Vec<&str> = before.split_inclusive('\n').collect();
    let after_lines: Vec<&str> = after.split_inclusive('\n').collect();
    let ops = diff_ops(&before_lines, &after_lines);
    let mut out = format!("diff --git a/{path} b/{path}\n--- a/{path}\n");
    if deleted {
        out.push_str("+++ /dev/null\n");
    } else {
        out.push_str(&format!("+++ b/{path}\n"));
    }
    // Group changes into hunks with context, merging groups whose
    // context windows touch.
    let mut groups: Vec<(usize, usize)> = Vec::new();
    for (i, op) in ops.iter().enumerate() {
        if matches!(op, DiffOp::Equal(..)) {
            continue;
        }
        let start = i.saturating_sub(DIFF_CONTEXT_LINES);
        let end = (i + DIFF_CONTEXT_LINES + 1).min(ops.len());
        match groups.last_mut() {
            Some(last) if start <= last.1 => last.1 = last.1.max(end),
            _ => groups.push((start, end)),
        }
    }
    let cursors = |op: &DiffOp| match *op {
        DiffOp::Equal(b, a) | DiffOp::Delete(b, a) | DiffOp::Insert(b, a) => (b, a),
    };
    for (start, end) in groups {
        let (before_cursor, after_cursor) = cursors(&ops[start]);
        let before_count = ops[start..end]
            .iter()
            .filter(|op| !matches!(op, DiffOp::Insert(..)))
            .count();
        let after_count = ops[start..end]
            .iter()
            .filter(|op| !matches!(op, DiffOp::Delete(..)))
            .count();
        let before_start = if before_count == 0 {
            before_cursor
        } else {
            before_cursor + 1
        };
        let after_start = if after_count == 0 {
            after_cursor
        } else {
            after_cursor + 1
        };
        out.push_str(&format!(
            "@@ -{before_start},{before_count} +{after_start},{after_count} @@\n"
        ));
        for op in &ops[start..end] {
            let (prefix, line) = match *op {
                DiffOp::Equal(b, _) => (' ', before_lines[b]),
                DiffOp::Delete(b, _) => ('-', before_lines[b]),
                DiffOp::Insert(_, a) => ('+', after_lines[a]),
            };
            out.push(prefix);
            out.push_str(line);
            if !line.ends_with('\n') {
                out.push_str("\n\\ No newline at end of file\n");
            }
        }
    }
    out
}

/// Line diff via common prefix/suffix trim plus an LCS table on
/// the differing middle. The table is capped: a middle whose
/// line-count product exceeds the cap falls back to a whole-block
/// replace (every old line deleted, every new line inserted) —
/// still a valid unified diff, just without inner context.
pub(crate) fn diff_ops(before: &[&str], after: &[&str]) -> Vec<DiffOp> {
    let mut ops = Vec::new();
    let mut prefix = 0;
    while prefix < before.len() && prefix < after.len() && before[prefix] == after[prefix] {
        prefix += 1;
    }
    let mut suffix = 0;
    while suffix < before.len() - prefix
        && suffix < after.len() - prefix
        && before[before.len() - 1 - suffix] == after[after.len() - 1 - suffix]
    {
        suffix += 1;
    }
    for i in 0..prefix {
        ops.push(DiffOp::Equal(i, i));
    }
    let b_mid = &before[prefix..before.len() - suffix];
    let a_mid = &after[prefix..after.len() - suffix];
    const LCS_MAX_CELLS: usize = 2_000_000;
    if b_mid.len().saturating_mul(a_mid.len()) <= LCS_MAX_CELLS {
        // dp[i][j] = LCS length of b_mid[i..] and a_mid[j..].
        let mut dp = vec![vec![0u32; a_mid.len() + 1]; b_mid.len() + 1];
        for i in (0..b_mid.len()).rev() {
            for j in (0..a_mid.len()).rev() {
                dp[i][j] = if b_mid[i] == a_mid[j] {
                    dp[i + 1][j + 1] + 1
                } else {
                    dp[i + 1][j].max(dp[i][j + 1])
                };
            }
        }
        let (mut i, mut j) = (0, 0);
        while i < b_mid.len() && j < a_mid.len() {
            if b_mid[i] == a_mid[j] {
                ops.push(DiffOp::Equal(prefix + i, prefix + j));
                i += 1;
                j += 1;
            } else if dp[i + 1][j] >= dp[i][j + 1] {
                ops.push(DiffOp::Delete(prefix + i, prefix + j));
                i += 1;
            } else {
                ops.push(DiffOp::Insert(prefix + i, prefix + j));
                j += 1;
            }
        }
        while i < b_mid.len() {
            ops.push(DiffOp::Delete(prefix + i, prefix + j));
            i += 1;
        }
        while j < a_mid.len() {
            ops.push(DiffOp::Insert(prefix + i, prefix + j));
            j += 1;
        }
    } else {
        for (i, _) in b_mid.iter().enumerate() {
            ops.push(DiffOp::Delete(prefix + i, prefix));
        }
        for (j, _) in a_mid.iter().enumerate() {
            ops.push(DiffOp::Insert(prefix + b_mid.len(), prefix + j));
        }
    }
    for s in 0..suffix {
        ops.push(DiffOp::Equal(
            before.len() - suffix + s,
            after.len() - suffix + s,
        ));
    }
    ops
}

/// Ids of all known runs (record files present), sorted.
/// A symlinked registry lists nothing (ADR-211): ids read from
/// outside the workspace must not drive loads, exports, or
/// experience. Only regular files count — a symlinked record
/// is refused by `load_record`, not listed as a run — and the
/// registry's own cache files (`gate-baseline.json`,
/// `graph-cache.json`) are not runs: listing them made sync
/// export and savings load a cache as a corrupt record.
pub fn list_run_ids(root: &Path) -> Vec<String> {
    if refuse_symlinked_registry_dirs(root, None).is_err() {
        return Vec::new();
    }
    let dir = runs_dir(root);
    let Ok(entries) = std::fs::read_dir(&dir) else {
        return Vec::new();
    };
    let mut ids: Vec<String> = entries
        .take(RUN_REGISTRY_MAX_ENTRIES_SCANNED)
        .filter_map(|e| e.ok())
        .filter(|e| e.file_type().map(|t| t.is_file()).unwrap_or(false))
        .filter_map(|e| {
            let name = e.file_name().to_string_lossy().into_owned();
            name.strip_suffix(".json")
                .filter(|id| valid_run_id(id))
                .filter(|id| !matches!(*id, "gate-baseline" | "graph-cache"))
                .map(str::to_string)
        })
        .collect();
    ids.sort();
    ids.dedup();
    ids
}

pub fn load_record(root: &Path, run_id: &str) -> Result<RunRecord, AgentError> {
    if !valid_run_id(run_id) {
        return Err(invalid_run_id_error(run_id));
    }
    let path = record_path(root, run_id);
    let text = match read_registry_file(root, &path, RUN_RECORD_MAX_BYTES, "run record") {
        Ok(text) => text,
        Err(RegistryReadError::Missing) => {
            return Err(unknown_run_error(run_id, &list_run_ids(root)))
        }
        Err(RegistryReadError::Refused(reason)) => {
            return Err(AgentError::new(
                "run_record_unreadable",
                reason,
                "check the workspace .ai directory is a real directory holding regular files",
            ))
        }
    };
    let record: RunRecord = serde_json::from_str(&text).map_err(|e| {
        AgentError::new(
            "run_record_corrupt",
            format!("run record {run_id} is not valid JSON: {e}"),
            "the record is corrupt; the run cannot be resumed from it",
        )
    })?;
    // ADR-251: serde's derive rejects a repeated known
    // scalar field, but the record's maps last-wins: a
    // repeated `cost_by_role` role reset recorded spend
    // (resume per-role caps read it) and a repeated
    // `fallback_models` role swapped the sticky fallback a
    // resume restores, with the first copy invisible to
    // every reader of the raw record. A repeated key is
    // corrupt, exactly as at the envelope/MCP/finder
    // boundaries (ADR-242/245/248).
    if has_duplicate_keys(&text) {
        return Err(AgentError::new(
            "run_record_corrupt",
            format!(
                "run record {run_id} repeats a JSON object key (duplicate keys); \
                 the record is corrupt or was edited by hand"
            ),
            "the record is corrupt; the run cannot be resumed from it",
        ));
    }
    // The file name is the id every caller addressed
    // (ADR-182): a record naming another run used to load
    // as that run, so resume combined one run's checkpoint
    // and lock with another's task and overwrote the other
    // record on save. Sync export already refused this
    // shape; the loader every surface shares now does too.
    if record.run_id != run_id {
        return Err(AgentError::new(
            "run_record_corrupt",
            format!(
                "run record file {run_id}.json carries run_id {}; \
                 the record is corrupt or was renamed by hand",
                record.run_id
            ),
            "the record is corrupt; the run cannot be resumed from it",
        ));
    }
    validate_record_shape(&record).map_err(|reason| {
        AgentError::new(
            "run_record_corrupt",
            format!("run record {run_id} is corrupt: {reason}"),
            "the record is corrupt; the run cannot be resumed from it",
        )
    })?;
    Ok(record)
}

/// One run record the registry lists but the loader
/// refuses (ADR-391): corrupt JSON, a shape the writer
/// would never persist, an unreadable file. List surfaces
/// state these beside the readable rows instead of
/// dropping them, so a partial registry never reads as a
/// complete or empty one.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UnreadableRunRecord {
    pub run_id: String,
    /// The loader error code `status <run_id>` refuses with.
    pub code: String,
    pub message: String,
}

/// Why the run registry itself cannot be listed (ADR-395),
/// or `None` when it can. A missing `.ai/agent_runs` is a
/// fresh empty registry; a present one that is a file, a
/// symlink, or otherwise unlistable is a corrupt registry,
/// and listing no ids beside it read as a fresh workspace
/// on every list surface while `status <id>` refused the
/// same shape. The chat registry already states this shape
/// in its list errors (ADR-393).
pub fn run_registry_error(root: &Path) -> Option<String> {
    if let Err(error) = refuse_symlinked_registry_dirs(root, None) {
        return Some(error);
    }
    match std::fs::read_dir(runs_dir(root)) {
        Ok(_) => None,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => None,
        Err(error) => Some(format!("cannot list {}: {error}", runs_dir(root).display())),
    }
}

/// Whether a name in the run registry binds where it sits
/// (ADR-411, ADR-413). Directly in `.ai/agent_runs/` a
/// regular `<id>.json` record binds, beside the registry's
/// own `gate-baseline.json` and `graph-cache.json` caches, a
/// `<plan-id>.plan.json` plan, and the run's own sidecars
/// (`<id>.events.jsonl`, `<id>.session.jsonl`, `<id>.cancel`,
/// and `<id>.steer.jsonl`); directly in `snapshots/` a regular
/// `<id>.json` before-image binds. Every other record- or
/// sidecar-shaped name states run state no loader binds: a
/// case-variant or backup suffix, an id no caller may
/// address, or a file one folder down. An unrelated stray
/// (lock, notes) states no run state.
fn run_record_name_binds(name: &str, top_level: bool, in_snapshots: bool) -> bool {
    if top_level && !in_snapshots {
        for suffix in [
            ".events.jsonl",
            ".session.jsonl",
            ".cancel",
            ".steer.jsonl",
            ".steer.lock",
        ] {
            if let Some(stem) = name.strip_suffix(suffix) {
                return valid_run_id(stem);
            }
        }
    }
    let Some(stem) = name.strip_suffix(".json") else {
        return false;
    };
    if in_snapshots {
        return valid_run_id(stem);
    }
    if !top_level {
        return false;
    }
    valid_run_id(stem)
        || matches!(stem, "gate-baseline" | "graph-cache")
        || stem.strip_suffix(".plan").is_some_and(valid_run_id)
}

fn run_record_file_cannot_bind(name: &str, top_level: bool, in_snapshots: bool) -> bool {
    if run_record_name_binds(name, top_level, in_snapshots) {
        return false;
    }
    let lower = name.to_ascii_lowercase();
    lower.ends_with(".json")
        || lower.contains(".json.")
        || lower.ends_with(".events")
        || lower.contains(".events.")
        || lower.ends_with(".session")
        || lower.contains(".session.")
        || lower.ends_with(".cancel")
        || lower.contains(".cancel.")
        || lower.ends_with(".steer")
        || lower.contains(".steer.")
}

/// Stated run-registry files that cannot bind where they sit
/// (ADR-411, ADR-413), as paths relative to
/// `.ai/agent_runs/`, sorted.
/// The scan covers the whole registry (bounded at the
/// registry entry cap and 8 folders deep, symlinked folders
/// stated rather than followed, an unreadable folder stated
/// instead of reading as empty), because listing judged only
/// top-level regular `<id>.json` files and filtered every
/// other entry out before any error could name it: a record
/// one folder down, under a case-variant or backup suffix,
/// under an unaddressable id, or wearing a folder or symlink
/// shape read as a smaller or empty registry on the runs
/// list, the savings meter, and a sync bundle alike. A
/// missing registry states nothing; a registry directory
/// that cannot be listed is `run_registry_error`'s shape,
/// stated there, not repeated here.
pub fn misplaced_run_registry_files(root: &Path) -> Vec<String> {
    if refuse_symlinked_registry_dirs(root, None).is_err() {
        return Vec::new();
    }
    const REGISTRY_MAX_DEPTH: usize = 8;
    let dir = runs_dir(root);
    let mut misplaced: Vec<String> = Vec::new();
    let mut scanned = 0usize;
    // (directory, its path relative to the registry, depth)
    let mut stack: Vec<(PathBuf, String, usize)> = vec![(dir.clone(), String::new(), 0)];
    'scan: while let Some((current, rel_dir, depth)) = stack.pop() {
        let entries = match std::fs::read_dir(&current) {
            Ok(entries) => entries,
            Err(e) if depth == 0 && e.kind() == std::io::ErrorKind::NotFound => break,
            Err(e) if depth == 0 => {
                // The registry-level refusal is stated by
                // run_registry_error beside this scan.
                let _ = e;
                break;
            }
            Err(e) => {
                let _ = e;
                misplaced.push(rel_dir);
                continue;
            }
        };
        for entry in entries {
            scanned += 1;
            if scanned > RUN_REGISTRY_MAX_ENTRIES_SCANNED {
                misplaced.push(format!(
                    "(registry holds more than {RUN_REGISTRY_MAX_ENTRIES_SCANNED} entries)"
                ));
                break 'scan;
            }
            let entry = match entry {
                Ok(entry) => entry,
                Err(_) => {
                    misplaced.push(if rel_dir.is_empty() {
                        "(unreadable registry entry)".to_string()
                    } else {
                        rel_dir.clone()
                    });
                    continue;
                }
            };
            let name = entry.file_name().to_string_lossy().into_owned();
            let rel = if rel_dir.is_empty() {
                name.clone()
            } else {
                format!("{rel_dir}/{name}")
            };
            let file_type = match entry.file_type() {
                Ok(file_type) => file_type,
                Err(_) => {
                    misplaced.push(rel);
                    continue;
                }
            };
            let top_level = depth == 0;
            let in_snapshots = rel_dir == "snapshots";
            if file_type.is_dir() {
                if run_record_name_binds(&name, top_level, in_snapshots)
                    || run_record_file_cannot_bind(&name, top_level, in_snapshots)
                {
                    // A folder named like a record file states
                    // a record no listing binds.
                    misplaced.push(rel);
                } else if depth >= REGISTRY_MAX_DEPTH {
                    misplaced.push(rel);
                } else {
                    stack.push((entry.path(), rel, depth + 1));
                }
                continue;
            }
            if file_type.is_symlink() && entry.path().is_dir() {
                // A linked folder could hide stated records
                // this scan must never follow outside the
                // workspace.
                misplaced.push(rel);
                continue;
            }
            if top_level && name == "snapshots" {
                // The before-image store is a folder; a plain
                // file or link wearing its name binds no
                // snapshot and blocks every later one.
                misplaced.push(rel);
            } else if run_record_name_binds(&name, top_level, in_snapshots) {
                if !file_type.is_file() {
                    // A symlink, FIFO, or device wearing a
                    // record name binds nothing: the loader
                    // refuses it by id, and listing must not
                    // drop it by shape first.
                    misplaced.push(rel);
                }
            } else if run_record_file_cannot_bind(&name, top_level, in_snapshots) {
                misplaced.push(rel);
            }
        }
    }
    misplaced.sort();
    misplaced.dedup();
    misplaced
}

/// Stated persisted plan files outside the run registry
/// that cannot bind where they sit (ADR-420), as paths
/// relative to the workspace root, sorted. A plan lives
/// directly in `.ai/agent_runs/` as `<plan-id>.plan.json`;
/// the same stated shape at the workspace root or directly
/// in `.ai/`, under a backup name too, states a plan no
/// loader binds: plan-status reported no plan beside an
/// absent canonical file and nothing beside a coherent
/// one, and the runs list read as an empty registry. Only
/// the generated `plan-` id shape states a persisted plan;
/// a plan input file (`plan.json`, `my.plan.json`) states
/// steps to create from and stays unjudged. The scan
/// covers the two flat shapes only, bounded per directory;
/// a missing directory states nothing, and a `.ai` wearing
/// a plain-file or symlink shape keeps the registry
/// refusal that owns it.
pub fn misplaced_plan_files(root: &Path) -> Vec<String> {
    const PLAN_FILE_DIR_MAX_ENTRIES: usize = 8_192;
    fn cannot_bind(name: &str) -> bool {
        let lower = name.to_ascii_lowercase();
        let Some(stem) = lower
            .strip_suffix(".plan.json")
            .or_else(|| lower.split_once(".plan.json.").map(|(stem, _)| stem))
            .or_else(|| lower.strip_suffix(".plan.json~"))
        else {
            return false;
        };
        stem.starts_with("plan-") && valid_run_id(stem)
    }
    let mut misplaced: Vec<String> = Vec::new();
    for (dir, in_ai) in [(root.to_path_buf(), false), (root.join(".ai"), true)] {
        if in_ai {
            match std::fs::symlink_metadata(&dir) {
                Ok(meta) if meta.is_dir() && !meta.file_type().is_symlink() => {}
                _ => continue,
            }
        }
        let entries = match std::fs::read_dir(&dir) {
            Ok(entries) => entries,
            Err(error) if !in_ai && error.kind() == std::io::ErrorKind::NotFound => continue,
            Err(error) => {
                misplaced.push(format!(
                    "(cannot judge stated plan files in {}: {error})",
                    dir.display()
                ));
                continue;
            }
        };
        let mut scanned = 0usize;
        for entry in entries {
            scanned += 1;
            if scanned > PLAN_FILE_DIR_MAX_ENTRIES {
                misplaced.push(format!(
                    "({} holds more than {PLAN_FILE_DIR_MAX_ENTRIES} entries; \
                     refusing to judge it as plan state)",
                    dir.display()
                ));
                break;
            }
            let entry = match entry {
                Ok(entry) => entry,
                Err(error) => {
                    misplaced.push(format!(
                        "(cannot judge stated plan files in {}: {error})",
                        dir.display()
                    ));
                    continue;
                }
            };
            let name = entry.file_name().to_string_lossy().into_owned();
            if cannot_bind(&name) {
                misplaced.push(if in_ai { format!(".ai/{name}") } else { name });
            }
        }
    }
    misplaced.sort();
    misplaced.dedup();
    misplaced
}

/// One registry scan (ADR-391, ADR-395): the readable
/// records, the listed records the loader refused, and the
/// registry-level refusal when the directory itself cannot
/// be listed. One scan for the CLI list, the MCP list, and
/// the savings meter, so the three cannot drift on what a
/// corrupt record or registry does to the answer: it is
/// stated, never silently skipped.
#[derive(Debug, Default)]
pub struct RunRegistryScan {
    pub records: Vec<RunRecord>,
    pub unreadable: Vec<UnreadableRunRecord>,
    pub registry_error: Option<String>,
}

pub fn scan_run_records(root: &Path) -> RunRegistryScan {
    let mut scan = RunRegistryScan {
        registry_error: run_registry_error(root),
        ..RunRegistryScan::default()
    };
    if scan.registry_error.is_some() {
        return scan;
    }
    for id in list_run_ids(root) {
        match load_record(root, &id) {
            Ok(record) => scan.records.push(record),
            Err(error) => scan.unreadable.push(UnreadableRunRecord {
                run_id: id,
                code: error.code.to_string(),
                message: error.message,
            }),
        }
    }
    // ADR-411: a stated record file that cannot bind where
    // it sits rides the same unreadable shape, so the CLI
    // list, the MCP list, the list next_action, and the
    // savings meter state it instead of reading as a smaller
    // or empty registry.
    for rel in misplaced_run_registry_files(root) {
        scan.unreadable.push(UnreadableRunRecord {
            message: format!(
                "run registry file `{rel}` in {} cannot bind: run state lives \
                 directly in .ai/agent_runs/ as `<id>.json`, \
                 `<id>.events.jsonl`, `<id>.session.jsonl`, and \
                 `<id>.cancel`; rename or move it there, or remove it",
                runs_dir(root).display()
            ),
            run_id: rel,
            code: "run_record_misplaced".to_string(),
        });
    }
    // ADR-420: a stated persisted plan outside the
    // registry rides the same unreadable shape, so the
    // runs list states it instead of reading as an empty
    // registry beside a plan no loader binds.
    for stated in misplaced_plan_files(root) {
        scan.unreadable.push(UnreadableRunRecord {
            message: format!(
                "plan file `{stated}` cannot bind: a persisted plan lives \
                 directly in .ai/agent_runs/ as `<plan-id>.plan.json`; \
                 move it there, or remove it"
            ),
            run_id: stated,
            code: "plan_misplaced".to_string(),
        });
    }
    scan.unreadable
        .sort_by(|a, b| a.run_id.cmp(&b.run_id).then_with(|| a.code.cmp(&b.code)));
    scan
}

/// Refuse new run records that would push the registry past
/// the scan bound `list_run_ids` examines, before anything
/// is written (ADR-367): the bound capped listing and, for
/// chats and manifest files, the sync bundle header, but no
/// writer judged runs, so a bundle or a locally started run
/// past the bound landed at success and listing then
/// scanned past the record in readdir order, hiding a run
/// just reported added. Every registry entry counts, as
/// the scan counts entries before filtering to records.
/// Adding nothing always binds, so a merge-only import into
/// a registry already past the bound still lands.
pub fn validate_new_run_records_fit_registry_cap(
    root: &Path,
    new_count: usize,
) -> Result<(), String> {
    validate_new_run_records_fit_registry_cap_with_cap(
        root,
        new_count,
        RUN_REGISTRY_MAX_ENTRIES_SCANNED,
    )
}

pub(crate) fn validate_new_run_records_fit_registry_cap_with_cap(
    root: &Path,
    new_count: usize,
    cap: usize,
) -> Result<(), String> {
    if new_count == 0 {
        return Ok(());
    }
    refuse_symlinked_registry_dirs(root, None)?;
    let dir = runs_dir(root);
    let mut existing = 0usize;
    let mut exact = true;
    match std::fs::read_dir(&dir) {
        Ok(entries) => {
            for entry in entries {
                if entry.is_err() {
                    continue;
                }
                existing += 1;
                if existing > cap {
                    // The exact total past the cap changes
                    // no judgement; stop counting there so
                    // a seeded directory of millions of
                    // names costs one bounded scan.
                    exact = false;
                    break;
                }
            }
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
        Err(e) => return Err(format!("cannot list {}: {e}", dir.display())),
    }
    if existing + new_count > cap {
        return Err(format!(
            "{} holds {}{existing} registry entries and adding {new_count} new \
             run record(s) would pass the {cap}-entry registry scan cap; \
             refusing, because run listing would scan past the record(s) \
             past the cap",
            dir.display(),
            if exact { "" } else { "at least " }
        ));
    }
    Ok(())
}

pub fn save_record(root: &Path, record: &RunRecord) -> Result<(), String> {
    if !valid_run_id(&record.run_id) {
        return Err(invalid_run_id_error(&record.run_id).to_string());
    }
    validate_record_shape(record)?;
    refuse_symlinked_registry_dirs(root, None)?;
    let dir = runs_dir(root);
    std::fs::create_dir_all(&dir).map_err(|e| format!("cannot create {}: {e}", dir.display()))?;
    refuse_symlinked_registry_dirs(root, None)?;
    // ADR-367: a new record past the registry scan bound
    // would land a run listing scans past; refuse by name.
    // Updating an existing record adds no entry and binds
    // at any registry size.
    if !record_path(root, &record.run_id).exists() {
        validate_new_run_records_fit_registry_cap(root, 1)?;
    }
    let text = serde_json::to_string_pretty(record)
        .map_err(|e| format!("cannot serialize run record: {e}"))?;
    if text.len() as u64 > RUN_RECORD_MAX_BYTES {
        return Err(format!(
            "run record is {} bytes, over the {RUN_RECORD_MAX_BYTES}-byte cap; refusing to persist a record the loader would refuse",
            text.len()
        ));
    }
    va_core::runtime::AtomicStateSync::write_atomic(
        &record_path(root, &record.run_id),
        text.as_bytes(),
    )
    .map_err(|e| format!("cannot write run record: {e}"))
}

/// ADR-308: an event belongs to exactly one log. Every
/// writer stamps the envelope `run_id` with the id whose
/// log it appends to (engine/planner `with_run_id`, the
/// receipt mint, plan `emit`), and the two inner identities
/// an event can carry agree with that envelope: a
/// `PlanStarted` names its own plan, and a `RunFinished`
/// digest is the same run's. Anything else is a foreign
/// event copied into this log; aggregating it would state
/// this run's usage, cost, and outcome from another run's
/// record. (A `PlanStepFinished` step-run id is a different
/// run by design and is not bound here.)
fn event_attribution_coherent(event: &AgentEvent, run_id: &str) -> bool {
    if event.run_id != run_id {
        return false;
    }
    match &event.kind {
        AgentEventKind::PlanStarted { plan_id, .. } => plan_id == run_id,
        AgentEventKind::RunFinished { summary, .. } => {
            summary.as_ref().is_none_or(|s| s.run_id == run_id)
        }
        _ => true,
    }
}

/// ADR-520: a `ModelCall` or `Completion` event names the
/// role and model behind its bytes and spend, as the
/// record's per-role maps now must (ADR-519). The planner
/// stamps both events from its canonical role name and the
/// model it actually called, so a blank or padded role and
/// a blank model are shapes no writer leaves; a crafted
/// log stating its coder bytes under a blank role read
/// clean and the digest certified usage by no role,
/// counted into the coder seat of the savings split. A
/// stated non-canonical role name and a padded model id
/// stated verbatim bind as before, exactly as in the
/// record maps.
///
/// ADR-522: the same naming binds the two sticky-switch
/// events, `FallbackUsed` and `BudgetDowngrade`, whose
/// role and both models the digest counts and details
/// verbatim and whose next/to model the sink persists
/// as the sticky fallback a resume seeds (ADR-049,
/// ADR-064). The planner stamps both from its canonical
/// role name (the downgrade only for code/debug) and
/// the candidate-chain models it actually left and
/// took, so a blank or padded role and a blank model
/// on either side of the switch are shapes no writer
/// leaves; a crafted log stating a fallback for no
/// role, from no model, to no model read clean and the
/// summary certified the switch. Other event kinds
/// state no aggregated or persisted role/model pair
/// and are not bound here.
fn event_role_model_naming_coherent(event: &AgentEvent) -> bool {
    let (role, models): (&String, [&String; 2]) = match &event.kind {
        AgentEventKind::ModelCall { role, model, .. }
        | AgentEventKind::Completion { role, model, .. } => (role, [model, model]),
        AgentEventKind::FallbackUsed {
            role,
            failed_model,
            next_model,
            ..
        } => (role, [failed_model, next_model]),
        AgentEventKind::BudgetDowngrade {
            role,
            from_model,
            to_model,
            ..
        } => (role, [from_model, to_model]),
        _ => return true,
    };
    !role.trim().is_empty()
        && role.trim() == role.as_str()
        && models.iter().all(|model| !model.trim().is_empty())
}

/// ADR-524: a sticky switch moves to a different model,
/// as it must already name one on each side (ADR-522).
/// Every writer takes the next/to model from a later
/// position in the de-duplicated candidate chain (the
/// completion fallback, the refusal-loop advance, and
/// the budget downgrade, ADR-032/044/064) or from the
/// kept candidates beside a dropped unadvertised one
/// (the pre-flight degradation, ADR-199), so both
/// sides naming one model is a shape no writer leaves;
/// a crafted log stating a fallback from model-x to
/// model-x read clean, the digest counted and detailed
/// a switch that never moved, and the sink persisted
/// model-x as the sticky fallback a resume seeds,
/// certifying the failed or expensive model as its own
/// replacement. A padded model id stated verbatim
/// beside its unpadded twin is a different stated id
/// and binds as before, exactly as in ADR-522.
fn event_switch_moves_coherent(event: &AgentEvent) -> bool {
    match &event.kind {
        AgentEventKind::FallbackUsed {
            failed_model,
            next_model,
            ..
        } => failed_model != next_model,
        AgentEventKind::BudgetDowngrade {
            from_model,
            to_model,
            ..
        } => from_model != to_model,
        _ => true,
    }
}

/// ADR-523: a `Completion` event's cost trio states one
/// history, as the record's per-role spend must not
/// outspend its total (ADR-516). The planner seeds the
/// run total from the base record's cost and the
/// per-role spend from its `cost_by_role` (whose sum
/// ADR-516 bounds by that cost) and adds each priced
/// attempt to both, saturating alike, before stamping
/// the event, so `cost_micros` never exceeds
/// `role_total_cost_micros` and the role total never
/// exceeds `total_cost_micros`. A crafted log stating
/// a 900 micro-dollar completion inside role and run
/// totals of zero read clean: the digest's receipt
/// accumulator summed the 900 as measured spend while
/// the replayed log certified the totals as $0. A
/// priced-at-zero attempt and a resume-seeded total
/// above this segment's role spend bind as before.
fn event_completion_totals_coherent(event: &AgentEvent) -> bool {
    match &event.kind {
        AgentEventKind::Completion {
            cost_micros,
            total_cost_micros,
            role_total_cost_micros,
            ..
        } => cost_micros <= role_total_cost_micros && role_total_cost_micros <= total_cost_micros,
        _ => true,
    }
}

/// ADR-526: a `BudgetDowngrade` event states a trigger
/// that could fire, as it must already name its role
/// and both models and switch to a different one
/// (ADR-522, ADR-524). The one writer
/// (`maybe_budget_downgrade`, ADR-064) fires only for
/// the code/debug roles — boss/judge/chat/agent are
/// never downgraded — only on measured spend at or
/// past 80% of a nonzero run-wide cap and below the
/// cap itself, where `check_caps` refuses instead,
/// and stamps basis `pricing` or `chain_order`, so
/// any other role, spend, cap, or basis is a shape
/// no writer leaves; a crafted log stating a boss
/// downgrade at zero spend under a zero cap on an
/// invented basis read clean, the digest counted and
/// detailed it, and the sink persisted its to_model
/// as the sticky fallback a resume seeds for a role
/// the budget never downgrades. The exact 80%
/// boundary and a spend one micro-dollar under the
/// cap bind as before.
fn event_downgrade_trigger_coherent(event: &AgentEvent) -> bool {
    match &event.kind {
        AgentEventKind::BudgetDowngrade {
            role,
            spent_micros,
            cap_micros,
            basis,
            ..
        } => {
            matches!(role.as_str(), "code" | "debug")
                && *cap_micros > 0
                && *spent_micros > 0
                && spent_micros < cap_micros
                && u128::from(*spent_micros) * 5 >= u128::from(*cap_micros) * 4
                && matches!(basis.as_str(), "pricing" | "chain_order")
        }
        _ => true,
    }
}

/// ADR-529: a `CostExceeded` event states a trigger
/// that could fire, as a `BudgetDowngrade` event now
/// must (ADR-526). The one writer (`check_caps`) fires
/// only on a nonzero cap the measured spend has
/// reached or passed — the run-wide cap and the role
/// cap both guard on `cap > 0` and `spent >= cap` —
/// stamps scope `run` or `role`, and names the role
/// whose completion the cap refused, so any other
/// spend, cap, scope, or stated blank or padded role
/// is a shape no writer leaves; a crafted log stating
/// a cost-cap trip at zero spend under a zero cap, on
/// a scope no writer stamps, for no role read clean,
/// and the digest counted it and stated a cost-cap
/// trip that could never fire. A spend exactly at the
/// cap and a spend past it bind as before; an
/// unstated role beside a stated trigger refused
/// from ADR-533, whose writer always stamps one.
fn event_cost_exceeded_trigger_coherent(event: &AgentEvent) -> bool {
    match &event.kind {
        AgentEventKind::CostExceeded {
            role,
            spent_micros,
            cap_micros,
            scope,
        } => {
            *cap_micros > 0
                && spent_micros >= cap_micros
                && matches!(scope.as_str(), "run" | "role")
                && role
                    .as_ref()
                    .is_some_and(|role| !role.trim().is_empty() && role.trim() == role.as_str())
        }
        _ => true,
    }
}

/// ADR-530: a one-shot repair event states the one
/// attempt and a named role, as the spend and
/// sticky-switch events now must name theirs
/// (ADR-520, ADR-522). The five kinds sharing the
/// `{role, attempt, succeeded, detail}` shape —
/// `JsonRepair`, `TruncationRecovery`, `EmptyAction`,
/// `AbortReprompt`, `MalformedRead` — are each
/// written exactly once per step: every writer stamps
/// attempt 1, because after the one repair, recovery,
/// or re-prompt the run aborts, escalates, or walks
/// the fallback chain instead of trying again, and
/// names the canonical role whose reply it repaired,
/// so any other attempt or a blank or padded role is
/// a shape no writer leaves; a crafted log stating a
/// fortieth JSON repair for no role read clean, the
/// digest counted it beside the other repair counts,
/// and the replay certified a recovery loop the
/// harness never runs. A stated non-canonical role
/// name binds as before, exactly as in ADR-520.
/// Other repair-family kinds state no attempt
/// (`FormatBudgetExhausted` states the streak that
/// fired, `InputRepair`/`JsonExtraction`/
/// `EnvelopeRejected` state a field) and are not
/// bound here.
fn event_repair_attempt_coherent(event: &AgentEvent) -> bool {
    let (role, attempt) = match &event.kind {
        AgentEventKind::JsonRepair { role, attempt, .. }
        | AgentEventKind::TruncationRecovery { role, attempt, .. }
        | AgentEventKind::EmptyAction { role, attempt, .. }
        | AgentEventKind::AbortReprompt { role, attempt, .. }
        | AgentEventKind::MalformedRead { role, attempt, .. } => (role, *attempt),
        _ => return true,
    };
    attempt == 1 && !role.trim().is_empty() && role.trim() == role.as_str()
}

/// ADR-531: a `MeterShown` event states a surface the
/// writer stamps, as a `BudgetDowngrade` basis and a
/// `CostExceeded` scope now must (ADR-526, ADR-529).
/// The one writer (`note_meter_shown`, ADR-148) is
/// called from exactly three sites — the Boss-replan
/// section, the escalation line, and the coder
/// permission line — and stamps surface
/// `boss_replan`, `escalation`, or
/// `coder_permission`, so any other surface is a
/// shape no writer leaves; a crafted log stating a
/// meter line shown on an invented surface read
/// clean, and the digest's default arm counted it as
/// a coder-permission line, certifying budget
/// permission text shown to the coder that no prompt
/// ever carried. The three stated surfaces bind as
/// before, whatever snapshot they carry; the
/// snapshot figures state measured accounting no
/// boundary here re-derives.
///
/// ADR-578: the snapshot beside the surface states
/// the figures its writer rendered, as the surface
/// states a surface its writer stamps. The figures
/// were judged nowhere, so a crafted log stating a
/// Boss replan meter before any wire call, a
/// coder-permission line under no budget bound,
/// prompt or completion bytes beside no calls (or
/// calls beside no prompt bytes), and a deadline
/// remaining past any run timeout read clean, and
/// the digest floors certified calls, bytes, and
/// spend no prompt was ever shown. The writers
/// render exactly the measured snapshot: the Boss
/// line only once a call has happened, the coder
/// line only under a cost cap or a deadline (with
/// neither bound there is nothing honest to state
/// and no line renders), bytes only beside the
/// calls that sent them (each attempt sends the
/// system prompt, ADR-577), and a remaining time
/// inside the 3600000 ms run-timeout bound, as a
/// deadline warning already must (ADR-547). An
/// escalation stating no calls and no bytes, spend
/// seeded from a previous segment beside no calls
/// this segment, and the elapsed and spend figures
/// themselves bind as before; they state measured
/// accounting no boundary here re-derives, and a
/// cost cap states any figure its config stated.
fn event_meter_surface_coherent(event: &AgentEvent) -> bool {
    match &event.kind {
        AgentEventKind::MeterShown {
            surface,
            calls,
            prompt_bytes,
            completion_bytes,
            cost_cap_micros,
            deadline_remaining_ms,
            ..
        } => {
            let bytes_beside_calls = if *calls == 0 {
                *prompt_bytes == 0 && *completion_bytes == 0
            } else {
                *prompt_bytes > 0
            };
            bytes_beside_calls
                && deadline_remaining_ms.is_none_or(|remaining| remaining <= 3_600_000)
                && match surface.as_str() {
                    "boss_replan" => *calls > 0,
                    "escalation" => true,
                    "coder_permission" => *cost_cap_micros > 0 || deadline_remaining_ms.is_some(),
                    _ => false,
                }
        }
        _ => true,
    }
}

/// ADR-532: a remaining repair-family event states a
/// shape its writer leaves, as the five one-shot kinds
/// now must (ADR-530). `FormatBudgetExhausted` fires
/// only when the consecutive streak reaches the cap of
/// three (`note_format_failure`, ADR-083) and names
/// its role, so a streak below the cap or a blank or
/// padded role is a shape no writer leaves.
/// `InputRepair` names its role, a schema field path,
/// and one coercion the repair machinery stamps
/// (ADR-084/089), so a blank or padded field or an
/// invented coercion refuses. `JsonExtraction` and
/// `EnvelopeRejected` name their role; the extraction
/// may discard zero bytes (the closing-brace repair
/// of a whole reply, ADR-217) and the rejection may
/// name the empty or padded unknown key verbatim
/// (ADR-085), so neither figure nor field is judged
/// there. A crafted log stating a format budget
/// exhausted after one failure for no role, an input
/// repair of no field by an invented coercion, and
/// extraction/rejection events for no named role read
/// clean, and the digest counted the extraction
/// beside a replay certifying repairs no writer made.
fn event_repair_family_coherent(event: &AgentEvent) -> bool {
    fn named(role: &str) -> bool {
        !role.trim().is_empty() && role.trim() == role
    }
    match &event.kind {
        AgentEventKind::FormatBudgetExhausted { role, failures, .. } => {
            named(role) && *failures >= 3
        }
        AgentEventKind::InputRepair {
            role,
            field,
            coercion,
        } => {
            named(role)
                && named(field)
                && matches!(
                    coercion.as_str(),
                    "stringified_json"
                        | "boolean_string"
                        | "numeric_string"
                        | "empty_object_omitted"
                        | "empty_array_omitted"
                        | "empty_string_omitted"
                        | "empty_object_as_empty_array"
                        | "empty_string_as_empty_array"
                        | "single_object_as_array"
                        | "single_string_as_array"
                        | "stringified_single_object_as_array"
                )
        }
        AgentEventKind::JsonExtraction { role, .. }
        | AgentEventKind::EnvelopeRejected { role, .. } => named(role),
        _ => true,
    }
}

/// ADR-533: an optional role states the role its
/// writer stamps, as the stated roles now must name
/// theirs (ADR-520, ADR-529, ADR-532). The two
/// optional role fields have opposite writer shapes:
/// `StepStarted` stamps the planner's acting role,
/// which a scripted or mock planner legitimately
/// leaves unstated (the trait default is `None`) but
/// never states blank or padded, while
/// `CostExceeded` is stamped only by `check_caps`,
/// which always names the role whose completion the
/// cap refused, so an unstated cost-cap role is a
/// shape no writer leaves. A crafted log stating a
/// step started for a blank role beside a cost-cap
/// trip for no role read clean, and the replay
/// certified a step owned by nobody beside a cap
/// trip refusing a completion nobody placed. An
/// unstated step role and stated named roles bind
/// as before.
fn event_step_role_coherent(event: &AgentEvent) -> bool {
    match &event.kind {
        AgentEventKind::StepStarted { role, .. } => role
            .as_ref()
            .is_none_or(|role| !role.trim().is_empty() && role.trim() == role.as_str()),
        _ => true,
    }
}

/// ADR-534: a `TransportRetryBudgetExhausted` event
/// states a trigger that could fire, as a
/// `BudgetDowngrade` and a `CostExceeded` event now
/// must (ADR-526, ADR-529). The one writer
/// (`transport_retry_budget_error`, ADR-091) fires
/// only once the measured retry/fallback wait has
/// reached the configured per-step budget — both
/// call sites guard on `spent >= budget`, and the
/// budget is nonzero, bounded 10000..=600000 where
/// a caller states it — and names the canonical
/// role whose chain burned it, so any other wait,
/// budget, or blank or padded role is a shape no
/// writer leaves; a crafted log stating a retry
/// budget exhausted at zero spend under a zero
/// budget, or a millisecond short of the budget,
/// for no role read clean, and the replay certified
/// a structured stop the harness never takes. A
/// wait exactly at the budget, a wait past it, and
/// a stated non-canonical role name bind as before.
fn event_transport_budget_trigger_coherent(event: &AgentEvent) -> bool {
    match &event.kind {
        AgentEventKind::TransportRetryBudgetExhausted {
            role,
            budget_ms,
            spent_ms,
            ..
        } => {
            *budget_ms > 0
                && spent_ms >= budget_ms
                && !role.trim().is_empty()
                && role.trim() == role.as_str()
        }
        _ => true,
    }
}

/// ADR-535: a context-budget event states a trigger
/// that could fire, as the downgrade, cost-cap, and
/// transport-budget events now must (ADR-526,
/// ADR-529, ADR-534). The one writer (the ADR-138
/// assertion in `complete`) refuses a candidate only
/// when the estimated prompt plus the resolved
/// output cap exceeds the served window the Router
/// stated for that model — a stated zero window
/// reads as unknown, never as exceeded — and names
/// the canonical role and the candidate model it
/// refused, while its `ContextWindowUnknown` twin
/// names the same pair for the call sent unchecked,
/// so a fitting estimate, a zero window, or a blank
/// or padded role or blank model is a shape no
/// writer leaves; a crafted log stating a prompt
/// refused for exceeding a window it fits inside,
/// for no role and no model, read clean, and the
/// replay certified a completion never sent that
/// the assertion would have sent. An estimate one
/// token over the window, a stated non-canonical
/// role name, and a padded model id stated verbatim
/// bind as before; the estimate is not re-derived
/// from the stated prompt bytes.
fn event_context_budget_trigger_coherent(event: &AgentEvent) -> bool {
    fn named(role: &str, model: &str) -> bool {
        !role.trim().is_empty() && role.trim() == role && !model.trim().is_empty()
    }
    match &event.kind {
        AgentEventKind::ContextBudgetExceeded {
            role,
            model,
            estimated_prompt_tokens,
            output_cap_tokens,
            window_tokens,
            ..
        } => {
            named(role, model)
                && *window_tokens > 0
                && estimated_prompt_tokens.saturating_add(u64::from(*output_cap_tokens))
                    > *window_tokens
        }
        AgentEventKind::ContextWindowUnknown { role, model, .. } => named(role, model),
        _ => true,
    }
}

/// ADR-536: a `ProtocolTermination` event states a
/// shape its writer stamps, as a one-shot repair event
/// states the one attempt and a `MeterShown` event a
/// stamped surface (ADR-530, ADR-531). The one writer
/// (`note_protocol_termination`, ADR-140) stamps one
/// of the five `TerminationShape` spellings, the
/// 1-based protocol reply count for the answering
/// model, and the canonical role whose reply carried
/// no valid action/envelope, so any other shape, a
/// zeroth attempt, or a blank or padded role is a
/// shape no writer leaves; a crafted log stating a
/// zeroth protocol reply of an invented shape for no
/// role read clean, and the digest counted it as a
/// protocol surrender no reply ever made. The five
/// stated shapes, a later attempt, and a stated
/// non-canonical role name bind as before.
fn event_protocol_termination_coherent(event: &AgentEvent) -> bool {
    match &event.kind {
        AgentEventKind::ProtocolTermination {
            role,
            shape,
            attempt,
            ..
        } => {
            *attempt >= 1
                && !role.trim().is_empty()
                && role.trim() == role.as_str()
                && matches!(
                    shape.as_str(),
                    "empty_content"
                        | "reasoning_only"
                        | "no_envelope"
                        | "empty_plan"
                        | "empty_action"
                )
        }
        _ => true,
    }
}

/// ADR-537: a `StagnationBreak` event states a round
/// its writer takes, as a one-shot repair event
/// states the one attempt and a protocol-termination
/// event a stamped shape (ADR-530, ADR-536). The
/// writers take exactly the rounds the ladder earns:
/// `strategy_change` at the second identical failure
/// and `model_escalation` at the third (ADR-117/125,
/// the engine's earns-second-chance and
/// earns-escalation arms), `gate_pressure_escalation`
/// at the second-or-later consecutive gate failure
/// (ADR-135/147, the earliest declared policy
/// escalating at the second), and the two
/// deterministic-rejection actions at a
/// repeated-item streak of two or more (ADR-176),
/// each under the failure signature or criterion key
/// that repeated, so any other action, a round at an
/// attempt its writer never takes, or a blank
/// signature is a shape no writer leaves; a crafted
/// log stating a strategy-change round at the first
/// failure, on an invented action, under no
/// signature read clean, and the error-recall match
/// certified a recovery round the harness never
/// takes. A gate-pressure or deterministic round
/// past its threshold and a padded signature stated
/// verbatim bind as before.
fn event_stagnation_break_coherent(event: &AgentEvent) -> bool {
    match &event.kind {
        AgentEventKind::StagnationBreak {
            attempts,
            action,
            signature,
        } => {
            !signature.trim().is_empty()
                && match action.as_str() {
                    "strategy_change" => *attempts == 2,
                    "model_escalation" => *attempts == 3,
                    "gate_pressure_escalation"
                    | "deterministic_rejection_model_escalation"
                    | "deterministic_rejection_repeat_no_candidate" => *attempts >= 2,
                    _ => false,
                }
        }
        _ => true,
    }
}

/// ADR-538: a `PatchApplied` event states a tier its
/// writer stamps, as a `MeterShown` event states a
/// stamped surface and a `ProtocolTermination` event
/// a stamped shape (ADR-531, ADR-536). The one writer
/// (`finish_file_write`, ADR-088) stamps one of the
/// five `EditTier` spellings for a block patch,
/// `rewrite` for a whole-file rewrite, or `hashline`
/// for a hashline edit (ADR-145), each on the
/// workspace-relative path it just wrote, so any
/// other tier or a blank path is a shape no writer
/// leaves; a crafted log stating a patch applied to
/// no file by an invented tier read clean, the slice
/// receipt counted the patch, and the error-recall
/// match certified a write to a file no writer ever
/// wrote. The seven stated tiers and a padded path
/// stated verbatim bind as before; the byte counts
/// state measured sizes no boundary here re-derives.
fn event_patch_applied_coherent(event: &AgentEvent) -> bool {
    match &event.kind {
        AgentEventKind::PatchApplied {
            path, edit_tier, ..
        } => {
            // ADR-590: the path is the
            // workspace-relative file finish_file_write
            // wrote, never an escaped write.
            crate::stated_write_path_binds(path)
                && matches!(
                    edit_tier.as_str(),
                    "exact_hash"
                        | "exact_anchor"
                        | "exact_signature"
                        | "typographic"
                        | "trailing_whitespace"
                        | "rewrite"
                        | "hashline"
                )
        }
        _ => true,
    }
}

/// ADR-539: an orientation event states a round its
/// writer spends, as a one-shot repair event states
/// the one attempt and a stagnation-break event a
/// round its writer takes (ADR-530, ADR-537). The
/// writers spend exactly the rounds the orientation
/// budget earns: a charged `CodeRead` states round
/// 1..=7 and a charged `GraphQuery` 1..=14 (the
/// 14-unit weak/huge-file ceiling, read 2 units and
/// graph query 1, ADR-096/106; the Boss graph
/// budget of 4 sits inside that bound), a duplicate
/// or deepened answer restates the charged count it
/// repeats, the graph kind is one of the six
/// `GraphQueryKind` spellings at depth 1..=2 (path
/// 1..=6, ADR-100), and both name the canonical
/// role and the file or target asked for, so any
/// other round, kind, depth, or a blank or padded
/// role or blank file or target is a shape no
/// writer leaves; a crafted log stating a fortieth
/// read round of no file for no role, beside a
/// graph query of an invented kind at depth forty,
/// read clean and the digest counted orientation
/// rounds the budget never spends. The boundary
/// rounds, a path at depth six, a stated
/// non-canonical role name, and a padded file
/// stated verbatim bind as before; the block hash,
/// generation, and answer bytes state measured
/// facts no boundary here re-derives.
fn event_orientation_round_coherent(event: &AgentEvent) -> bool {
    fn named(role: &str) -> bool {
        !role.trim().is_empty() && role.trim() == role
    }
    // ADR-592: a stated read file is the confined
    // workspace-relative label read_inline stamped,
    // never an escaped or secret-looking file the
    // read boundary refuses before any inline. The
    // root label a not-a-file read stamps, a padded
    // or ./-prefixed spelling, and a colon name the
    // read path never refused bind as before.
    fn stated_read_path_binds(file: &str) -> bool {
        let stated = file.trim();
        // ADR-607: a drive prefix ("C:/x", "C:\\x",
        // "C:x") is an escaped read on every platform,
        // as a leading separator already was; the read
        // writer stamps the canonical relative label,
        // never a drive spelling. An interior colon
        // name ("src/a:b.rs") still binds.
        let bytes = stated.as_bytes();
        let drive_prefixed = bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':';
        !stated.is_empty()
            && !drive_prefixed
            && !stated.starts_with(['/', '\\'])
            && stated.split(['/', '\\']).all(|component| component != "..")
            && !crate::is_secret_path(std::path::Path::new(&stated.replace('\\', "/")))
    }
    match &event.kind {
        AgentEventKind::CodeRead {
            role, round, file, ..
        } => named(role) && (1..=7).contains(round) && stated_read_path_binds(file),
        AgentEventKind::GraphQuery {
            role,
            round,
            kind,
            target,
            depth,
            ..
        } => {
            named(role)
                && (1..=14).contains(round)
                && !target.trim().is_empty()
                && match kind.as_str() {
                    "callers" | "callees" | "depends_on" | "used_by" | "neighbors" => {
                        (1..=2).contains(depth)
                    }
                    "path" => (1..=6).contains(depth),
                    _ => false,
                }
        }
        _ => true,
    }
}

/// ADR-540: a gate-decision event states a decision
/// its writer made, as a `MeterShown` event states a
/// stamped surface and a `PatchApplied` event a
/// stamped tier (ADR-531, ADR-538). The writers stamp
/// exactly the six `BaselineSource` spellings with a
/// stated detail, `off`/`skipped` exclude nothing and
/// carry no fingerprint or capture cost, `config`
/// carries only declared names, and `cache`/`resumed`
/// reuse at zero capture cost (ADR-118, the ADR-303
/// record shape restated at the event boundary, minus
/// the command pair the chat-mode skipped shape
/// legitimately leaves empty), an update names at
/// least one newly-fixed test under a stated detail,
/// a selection is a subset of the known tests under
/// a stated reason (ADR-099), and excluded baseline
/// failures ride only a passing verdict (`judge_gate`
/// excludes only to pass), so any other source,
/// exclusion, cost, count, or blank detail or reason
/// is a shape no writer leaves; a crafted log stating
/// a baseline from an invented source excluding
/// failures it never captured, a baseline update
/// fixing no test, a selection of five of three
/// tests, and a failed verification excluding
/// baseline failures read clean and the digest
/// certified gate decisions no writer made. The six
/// stated sources, the chat-mode skipped shape, a
/// whole-suite selection, and a passing verdict with
/// exclusions bind as before; the commands,
/// signatures, and fingerprint state measured facts
/// no boundary here re-derives.
fn event_gate_decision_coherent(event: &AgentEvent) -> bool {
    match &event.kind {
        AgentEventKind::GateBaseline {
            source,
            commands,
            failing_tests,
            failing_test_fingerprints,
            check_signature,
            test_signature,
            duration_ms,
            fingerprint,
            detail,
        } => {
            // ADR-576: the event states the same baseline
            // the cache file and the run record bind, so
            // it binds the same writer shape
            // (validate_gate_baseline_shape, ADR-303):
            // canonical check[/test] commands, trimmed
            // deduplicated failing names (sorted where
            // capture sorted them, declared order for
            // config), failure fingerprints only for
            // listed tests in sha256 shape, signatures
            // only where capture produces them, and the
            // source agreeing with what it excludes and
            // what it cost. The one event-only shape is
            // chat mode's skipped baseline, which states
            // no commands at all and excludes nothing.
            let source = match source.as_str() {
                "captured" => BaselineSource::Captured,
                "cache" => BaselineSource::Cache,
                "config" => BaselineSource::Config,
                "off" => BaselineSource::Off,
                "skipped" => BaselineSource::Skipped,
                "resumed" => BaselineSource::Resumed,
                _ => return false,
            };
            if source == BaselineSource::Skipped && commands.is_empty() {
                return failing_tests.is_empty()
                    && failing_test_fingerprints.is_empty()
                    && check_signature.is_none()
                    && test_signature.is_none()
                    && *duration_ms == 0
                    && fingerprint.is_empty()
                    && !detail.trim().is_empty();
            }
            validate_gate_baseline_shape(&GateBaseline {
                source,
                commands: commands.clone(),
                failing_tests: failing_tests.clone(),
                failing_test_fingerprints: failing_test_fingerprints.clone(),
                check_signature: check_signature.clone(),
                test_signature: test_signature.clone(),
                duration_ms: *duration_ms,
                fingerprint: fingerprint.clone(),
                detail: detail.clone(),
            })
            .is_ok()
        }
        AgentEventKind::GateBaselineUpdate {
            fixed_tests,
            detail,
        } => {
            // ADR-576: the writer stamps the exact detail
            // beside names drawn from the baseline's own
            // trimmed deduplicated failing list, so a
            // padded or repeated name, or a detail
            // counting or naming another set, is a story
            // no writer told.
            if fixed_tests.is_empty()
                || fixed_tests
                    .iter()
                    .any(|name| name.trim().is_empty() || name.trim() != name)
            {
                return false;
            }
            let mut deduped = fixed_tests.clone();
            deduped.sort();
            deduped.dedup();
            deduped.len() == fixed_tests.len()
                && *detail
                    == format!(
                        "{} baseline failing test(s) no longer failing \
                         (fixed, removed, or renamed): {}",
                        fixed_tests.len(),
                        fixed_tests.join(", ")
                    )
        }
        AgentEventKind::TestSelection {
            selected,
            total,
            reason,
        } => {
            // ADR-585: the selection states the
            // decision its writer made, beside the
            // baseline ADR-576 judges. The one
            // writer (test_selection_decision over
            // select_tests) stamps exactly the
            // decision it took: the always-full
            // opt-out, the forced-full carry, no
            // repository map, and a test command
            // with no name filter each select
            // nothing of no stated total; an
            // uncertain selection selects nothing
            // under one of the four reasons
            // select_tests stamps (no tests known
            // only beside no total, the ambiguous
            // and unconnected reasons only beside
            // a stated total, a config/build
            // change beside either, since that
            // check runs first); the whole suite
            // selects every known test; and a
            // graph-connected selection is a proper
            // subset for a stated number of
            // changed files. A crafted log stating
            // five selected under the opt-out, an
            // uncertain selection that selected, a
            // whole suite that is a proper subset,
            // or a graph-connected selection of
            // nothing read clean, and the digest
            // certified a gate decision no writer
            // made. The changed-file count and the
            // test command state facts no boundary
            // here re-derives beyond their shape.
            if selected > total {
                return false;
            }
            let zero_of_none = *selected == 0 && *total == 0;
            match reason.as_str() {
                "always_full opt-out; full suite alone"
                | "selected pass failed; full suite carries the gate"
                | "no repository map; full suite alone" => zero_of_none,
                "uncertain: no tests known to the graph; full suite alone" => zero_of_none,
                "uncertain: config/build file changed; full suite alone" => *selected == 0,
                "uncertain: only ambiguous links from tests to changed symbols; \
                 full suite alone"
                | "uncertain: no graph-connected tests found; full suite alone" => {
                    *selected == 0 && *total > 0
                }
                "selection is the whole suite; full run stands" => *total > 0 && selected == total,
                _ => {
                    if let Some(command) = reason.strip_prefix("test command `").and_then(|rest| {
                        rest.strip_suffix("` has no name filter; full suite alone")
                    }) {
                        return zero_of_none
                            && !command.trim().is_empty()
                            && command.trim() == command
                            && !command.contains('`')
                            && command != "cargo test";
                    }
                    let Some(changed) =
                        reason.strip_prefix("graph-connected to ").and_then(|rest| {
                            rest.strip_suffix(
                                " changed file(s); full suite still runs before review",
                            )
                        })
                    else {
                        return false;
                    };
                    *selected > 0
                        && selected < total
                        && changed
                            .parse::<usize>()
                            .is_ok_and(|count| count > 0 && count.to_string() == changed)
                }
            }
        }
        AgentEventKind::Verification {
            command,
            passed,
            excluded_baseline_failures,
        } => {
            // ADR-576: excluded names come from
            // judge_gate's sorted deduplicated failing
            // list on a passing verdict only, under the
            // stated command that ran.
            if command.trim().is_empty()
                || (!*passed && !excluded_baseline_failures.is_empty())
                || excluded_baseline_failures
                    .iter()
                    .any(|name| name.trim().is_empty() || name.trim() != name)
            {
                return false;
            }
            let mut sorted = excluded_baseline_failures.clone();
            sorted.sort();
            sorted.dedup();
            sorted == *excluded_baseline_failures
        }
        _ => true,
    }
}

/// ADR-541: a plan event states a step its writer
/// ran, as a gate-decision event states a decision
/// its writer made (ADR-540). The writers stamp
/// exactly the validated plan shape (ADR-300):
/// 1..=50 steps, a named unpadded step id under one
/// of the six canonical roles with a stated task, a
/// step finished `done` or `failed` under no run id
/// or its own valid one, never the plan's own
/// (ADR-518), an outcome `ok` or `failed` with a
/// stated or omitted summary (ADR-350), a plan
/// finished `done` with every step done or `failed`
/// with the failing step not done, its files stated
/// once each and none blank, and a cancellation
/// under a stated reason, so any other count, id,
/// role, status, run id, summary, file list, or
/// reason is a shape no writer leaves. The hunt also
/// found the step-finish event itself unreadable:
/// its inner `run_id` duplicated the envelope key
/// on the flat line, so the duplicate-key guard
/// skipped every `PlanStepFinished` ever written,
/// valid ones included; it now serializes as
/// `step_run_id`. A crafted log stating a
/// fifty-one-step plan, a step finished `cancelled`
/// by no role under the plan's own run id, an
/// outcome in a status no writer stamps, and a plan
/// finished done with no step done read clean beside
/// that loss, and the replay certified plan steps
/// no writer ran. The boundary step counts, a
/// failed plan with no step done, and an omitted
/// summary bind as before; the costs state measured
/// figures no boundary here re-derives, old
/// duplicate-key step-finish lines stay skipped and
/// counted as they always were, and cross-record
/// agreement between a plan step and its run record
/// stays unjudged.
fn event_plan_step_coherent(event: &AgentEvent) -> bool {
    fn named(step_id: &str) -> bool {
        !step_id.trim().is_empty() && step_id.trim() == step_id
    }
    fn canonical_role(role: &str) -> bool {
        matches!(role, "boss" | "code" | "debug" | "judge" | "agent" | "chat")
    }
    match &event.kind {
        AgentEventKind::PlanStarted { steps, .. } => (1..=50).contains(steps),
        AgentEventKind::PlanStepStarted { step_id, role } => named(step_id) && canonical_role(role),
        AgentEventKind::PlanStepNeedsCaller {
            step_id,
            role,
            task,
        } => named(step_id) && canonical_role(role) && !task.trim().is_empty(),
        AgentEventKind::PlanStepFinished {
            step_id,
            role,
            status,
            run_id,
            ..
        } => {
            named(step_id)
                && canonical_role(role)
                && matches!(status.as_str(), "done" | "failed")
                && run_id
                    .as_ref()
                    .is_none_or(|run_id| valid_run_id(run_id) && run_id != &event.run_id)
        }
        AgentEventKind::PlanStepOutcome {
            step_id,
            status,
            summary,
        } => {
            named(step_id)
                && matches!(status.as_str(), "ok" | "failed")
                && summary
                    .as_ref()
                    .is_none_or(|summary| !summary.trim().is_empty())
        }
        AgentEventKind::PlanFinished {
            status,
            steps_done,
            files_touched,
            ..
        } => {
            let count = match status.as_str() {
                "done" => (1..=50).contains(steps_done),
                "failed" => *steps_done <= 49,
                _ => false,
            };
            // ADR-598: the finished plan states the
            // confined workspace-relative files its
            // writer recorded (ADR-590/591), never an
            // escaped write beside the boundary
            // check_write refuses.
            count
                && files_touched
                    .iter()
                    .all(|file| crate::stated_write_path_binds(file))
                && files_touched
                    .iter()
                    .enumerate()
                    .all(|(index, file)| !files_touched[..index].contains(file))
        }
        AgentEventKind::PlanCancelled { reason } => !reason.trim().is_empty(),
        _ => true,
    }
}

/// ADR-542: a run-opening event states an opening its
/// writer made, as a plan event states a step its
/// writer ran (ADR-541). The writers stamp exactly
/// the validated opening shape: a stated task in one
/// of the four execution modes (an empty task is
/// refused before any event), the parsed role map
/// under canonical roles naming stated, unpadded
/// models, limits inside the bounds the roles file
/// enforces on read (`max_steps` 1..=1000,
/// `run_timeout_ms` 1000..=3600000; a zero cost cap
/// is the stated no-cap), a stated resume reason, a
/// stale recovery under a stated detail and a real
/// pid or none, and a cost estimate that is zero on
/// a zero basis or unknown on an unknown basis,
/// never a priced figure, since the estimator prices
/// nothing it cannot prove free or external. A
/// crafted log stating a run started in an invented
/// mode for no task under a thousand-and-one-step
/// cap, resumed for no reason after recovering a
/// stale owner of pid zero, beside a cost estimate
/// of one micro-dollar on an invented basis read
/// clean, and the replay certified an opening no
/// writer made. The boundary limits and each stated
/// basis bind as before; the estimate is not
/// re-derived from the advertised models, and
/// cross-record agreement between a plan step and
/// its run record stays unjudged.
/// ADR-580: the stale-recovery evidence vocabulary
/// both writers stamp (ADR-103, unchanged since):
/// the dead owner process with its recorded start,
/// or the dead workspace lock holder of this run,
/// under the cancel prefix when cancel finalized
/// the run instead of resume recovering it. A
/// stated pid must be the process the evidence
/// names.
fn stale_detail_coherent(detail: &str, run_id: &str, pid: Option<u32>) -> bool {
    fn named_pid(text: &str, pid: Option<u32>) -> bool {
        text.parse::<u32>()
            .is_ok_and(|named| named != 0 && named.to_string() == text)
            && pid.is_none_or(|pid| text == pid.to_string())
    }
    let detail = detail
        .strip_prefix("cancel finalized a stale run: ")
        .unwrap_or(detail);
    let Some(evidence) =
        detail.strip_suffix("; the run was killed or crashed without a terminal state")
    else {
        return false;
    };
    if let Some(rest) = evidence.strip_prefix("owner process ") {
        let Some((named, rest)) = rest.split_once(" is dead") else {
            return false;
        };
        let rest = rest.strip_prefix(" or its pid was reused").unwrap_or(rest);
        let Some(start) = rest
            .strip_prefix(" (recorded start ")
            .and_then(|start| start.strip_suffix(')'))
        else {
            return false;
        };
        let start_stated = start == "None"
            || start
                .strip_prefix("Some(")
                .and_then(|digits| digits.strip_suffix(')'))
                .is_some_and(|digits| {
                    digits
                        .parse::<u64>()
                        .is_ok_and(|value| value.to_string() == digits)
                });
        return named_pid(named, pid) && start_stated;
    }
    if let Some(rest) = evidence.strip_prefix("workspace lock holder process ") {
        let Some((named, rest)) = rest.split_once(" for run `") else {
            return false;
        };
        let Some(rest) = rest
            .strip_prefix(run_id)
            .and_then(|rest| rest.strip_prefix("` is dead"))
        else {
            return false;
        };
        return named_pid(named, pid) && (rest.is_empty() || rest == " or its pid was reused");
    }
    false
}

fn event_run_opening_coherent(event: &AgentEvent) -> bool {
    match &event.kind {
        AgentEventKind::RunStarted {
            task,
            mode,
            models,
            max_steps,
            run_timeout_ms,
            ..
        } => {
            !task.trim().is_empty()
                && matches!(mode.as_str(), "code" | "web" | "chat" | "debug")
                && models.iter().all(|(role, model)| {
                    matches!(
                        role.as_str(),
                        "boss" | "code" | "debug" | "judge" | "agent" | "chat" | "finder"
                    ) && !model.trim().is_empty()
                        && model.trim() == model.as_str()
                })
                && (1..=1000).contains(max_steps)
                && (1000..=3_600_000).contains(run_timeout_ms)
        }
        AgentEventKind::RunResumed { from_step, reason } => {
            // ADR-580: the reason names the checkpoint
            // step it resumes from, with the stale
            // evidence appended when recovery preceded
            // it; ADR-542 judged a reason stated, never
            // the step beside it.
            let plain = format!("resuming from checkpoint at step {from_step}");
            reason.as_str() == plain
                || reason
                    .strip_prefix(&format!("{plain} after stale-run recovery: "))
                    .is_some_and(|detail| stale_detail_coherent(detail, &event.run_id, None))
        }
        AgentEventKind::StaleRunRecovered {
            previous_owner_pid,
            detail,
        } => {
            // ADR-580: the evidence names the dead
            // owner process or lock holder of this
            // run, under the cancel prefix when cancel
            // finalized it; both writers stamp the
            // pid they proved dead, so an unstated pid
            // is a shape no writer leaves.
            previous_owner_pid.is_some_and(|pid| pid != 0)
                && stale_detail_coherent(detail, &event.run_id, *previous_owner_pid)
        }
        AgentEventKind::CostEstimate {
            estimated_cost_micros,
            basis,
        } => match estimated_cost_micros {
            Some(0) => matches!(
                basis.as_str(),
                "offline mock makes no Router calls"
                    | "every role this run uses is external \u{2014} the caller supplies them, so Assembly makes no Router calls"
                    | "every model this run will use is local ($0)"
                    | "every model this run will use is free or local ($0)"
                    | "every model this run will use is free via the Router"
            ),
            Some(_) => false,
            None => {
                basis.as_str()
                    == "the Router publishes no per-model pricing, so the cost of paid models cannot be estimated"
                    || ["boss", "code", "debug", "chat"].iter().any(|role| {
                        basis.as_str()
                            == format!(
                                "role `{role}` has no mapped model; its cost is unknown"
                            )
                    })
            }
        },
        _ => true,
    }
}

/// ADR-546: a run-terminal event states an ending
/// its writer made, as a run-opening event states an
/// opening its writer made (ADR-542). The writers
/// stamp exactly the finalized shape: a RunFinished
/// status of `ok`, `error`, `stagnation`,
/// `router_unreachable`, or `refused` (a cancelled
/// run ends as RunCancelled, never as a finished
/// status), an ok ending with no error, kind, or
/// failure category, a failed ending stating its
/// error and, when it states one, its kind (a
/// stagnation ending states no kind), a budget kind exactly
/// when the stop reason is budget-exhausted, files
/// stated once each and none blank, and a
/// next-action detail stated or, in old logs,
/// omitted; a RunCancelled ending under the
/// cancelled stop reason, no category or the
/// cancelled one, and inspect as its next action. A
/// crafted log stating a run finished `banana`, or
/// finished ok beside an error and a transport
/// failure category, or cancelled under a complete
/// stop reason with a resume as its next action
/// read clean, and the replay certified an ending
/// no writer made. The old-log shapes (an ok ending
/// under the other stop reason with no detail, a
/// cancellation with no category) bind as before;
/// the counters and cost are not re-derived, and
/// cross-record agreement between a plan step and
/// its run record stays unjudged.
fn event_run_terminal_coherent(event: &AgentEvent) -> bool {
    fn detail_stated_or_omitted(detail: &str) -> bool {
        detail.is_empty() || !detail.trim().is_empty()
    }
    match &event.kind {
        AgentEventKind::RunFinished {
            status,
            steps,
            patches,
            verifications,
            cost_micros,
            duration_ms,
            files_touched,
            error,
            error_kind,
            stop_reason,
            budget_kind,
            failure_category,
            next_action,
            next_action_detail,
            summary,
        } => {
            let ending = match status.as_str() {
                "ok" => error.is_none() && error_kind.is_none() && failure_category.is_none(),
                "error" | "stagnation" | "router_unreachable" | "refused" => {
                    error.as_ref().is_some_and(|error| !error.trim().is_empty())
                        && error_kind
                            .as_ref()
                            .is_none_or(|kind| !kind.trim().is_empty())
                }
                _ => false,
            };
            // ADR-574: the terminal event states an
            // error kind its ending stamped, the
            // vocabulary ADR-546 and ADR-571 named as
            // their residual. The boundary judged a
            // stated kind's shape, never the ending it
            // names: a crafted log stating stagnation
            // beside a cost-cap kind, an error beside
            // an invented kind, a refusal beside the
            // generic kind, and a cost-cap kind beside
            // a scope stop read clean, and the replay
            // certified two endings at once. The
            // writer shape is the record's (ADR-571):
            // finalize stamps the kind the typed ending
            // proves beside the stop it proves,
            // stagnation stamps no kind, and an absent
            // kind (old logs, the plain refusal) binds
            // as before; a stated kind beside the
            // other stop reason is the pre-ADR-061
            // shape whose stop the log never stated,
            // so only a stated stop beside the kind
            // is judged.
            let kind_binds = match error_kind.as_deref() {
                None => true,
                Some(kind) => {
                    let status_binds = match status.as_str() {
                        "stagnation" => false,
                        "router_unreachable" => kind == "router_unreachable",
                        "error" => matches!(
                            kind,
                            "cancelled"
                                | "cost_cap_exceeded"
                                | "deadline_exceeded"
                                | "scope_denied"
                                | "role_external"
                                | "error"
                        ),
                        "refused" => matches!(
                            kind,
                            "invalid_router_endpoint"
                                | "invalid_models_timeout"
                                | "unknown_model"
                                | "local_unavailable"
                        ),
                        _ => false,
                    };
                    let stop_binds = match (kind, *stop_reason) {
                        (_, StopReason::Other) => true,
                        ("cancelled", stop) => stop == StopReason::Cancelled,
                        ("cost_cap_exceeded", stop) => {
                            stop == StopReason::BudgetExhausted
                                && *budget_kind == Some(BudgetKind::Cost)
                        }
                        ("deadline_exceeded", stop) => {
                            stop == StopReason::BudgetExhausted
                                && *budget_kind == Some(BudgetKind::Deadline)
                        }
                        ("scope_denied", stop) => stop == StopReason::ScopeDenied,
                        ("error", stop) => {
                            !matches!(
                                stop,
                                StopReason::Complete
                                    | StopReason::Cancelled
                                    | StopReason::ScopeDenied
                            ) && (stop != StopReason::BudgetExhausted
                                || *budget_kind == Some(BudgetKind::Steps))
                        }
                        ("router_unreachable" | "local_unavailable", stop) => {
                            stop == StopReason::UpstreamUnavailable
                        }
                        _ => false,
                    };
                    status_binds && stop_binds
                }
            };
            // ADR-579: the terminal event states a next
            // action its ending derived, the vocabulary
            // ADR-546 and ADR-574 named beside the kind.
            // The boundary judged the ending and its
            // kind, never the structured next action a
            // cold agent switches on: a crafted log
            // stating a completed run told to resume, a
            // cost-cap error told to resume without
            // raising the cap, a stagnation told to fix
            // the task and resume a run that cannot
            // resume, and a resume action under no
            // detail read clean, and the replay
            // certified a next move the harness would
            // refuse. The writer derives the action
            // from the typed stop state and honest
            // resumability (ADR-072, finalize through
            // derive_run_next_action): complete is
            // none_complete, only an error ending is a
            // resumable status and then only in the
            // flavour its stop proves (inspect when no
            // usable checkpoint backs it), and every
            // other ending reads inspect, always beside
            // a stated detail; an absent detail beside
            // inspect is the pre-ADR-072 shape whose
            // action the log never stated, so only a
            // stated detail beside the action is
            // judged. The detail text states wording
            // that evolved across releases and is not
            // re-derived here.
            let action_binds = if next_action_detail.is_empty() {
                matches!(next_action, NextAction::Inspect)
            } else {
                match status.as_str() {
                    "ok" => matches!(next_action, NextAction::NoneComplete),
                    "error" => {
                        matches!(next_action, NextAction::Inspect)
                            || (*next_action
                                == NextAction::derive(*stop_reason, *budget_kind, true, true)
                                && !matches!(next_action, NextAction::NoneComplete))
                    }
                    _ => matches!(next_action, NextAction::Inspect),
                }
            };
            // ADR-581: the terminal event states a
            // summary its writer embedded, the digest
            // ADR-579 named beside the next action.
            // Attribution judged the digest's run id,
            // never the digest beside the ending: a
            // crafted log stating an error ending
            // beside an ok digest told to resume, or
            // counters and files smaller than the
            // terminal statement beside them, read
            // clean and the replay certified two
            // endings at once. Finalize builds the
            // digest from the record it just stamped
            // from the same result the event states
            // and copies the next action and detail
            // out of that digest (ADR-072), so status,
            // error, kind, action, and detail agree
            // exactly; the digest counters and files
            // floor at the event's, since the log may
            // state more than the record but never
            // less (ADR-555); and a stated stop,
            // budget, or category is the digest's own.
            // An absent digest, the other stop reason
            // beside a derived digest stop, an
            // unstated category beside the coarse
            // digest label, and a zero digest duration
            // (the pre-field shape) bind as before;
            // the headline, lines, and open items
            // state wording no boundary re-derives.
            //
            // ADR-596: the embedded digest states a
            // cost-honesty trio its derivation stamps,
            // beside the receipt and record trios
            // ADR-596 judges. The derivation stamps a
            // measured state only with its sum beside
            // no unpriced call (an unrecorded count
            // beside the record's own measured sum),
            // a partial floor beside unpriced calls
            // or an unrecorded count (neither floor
            // nor count beside the record-partial
            // shape), and an unknown state beside no
            // sum; a crafted digest stating a
            // measured state beside unpriced calls or
            // an unknown state beside a measured sum
            // read clean and the replay certified
            // completeness no writer proved.
            let summary_binds = summary.as_ref().is_none_or(|summary| {
                let trio_binds = match summary.cost_state {
                    CostState::Measured => {
                        summary.measured_cost_micros.is_some()
                            && summary.unknown_cost_calls.is_none_or(|n| n == 0)
                    }
                    CostState::Partial => {
                        (summary.measured_cost_micros.is_some()
                            && summary.unknown_cost_calls.is_none_or(|n| n > 0))
                            || (summary.measured_cost_micros.is_none()
                                && summary.unknown_cost_calls.is_none())
                    }
                    CostState::Unknown => {
                        summary.measured_cost_micros.is_none()
                            && summary.unknown_cost_calls.is_none_or(|n| n > 0)
                    }
                };
                // ADR-599: the digest states counts
                // its own detail bounds, beside the
                // ending and trio above. The builder
                // caps each detail list at the first
                // three stated entries, counts a
                // nonstandard retry only inside a
                // declared spec, verifies at most
                // the eight claimed locations a
                // Finder dispatch allows, truncates
                // its lines at twenty under its
                // headline, states one open item
                // beside a non-ok ending and none
                // beside ok, and embeds only
                // receipts the log validated
                // (ADR-305). A shorter detail list
                // beside its count (the pre-detail
                // shape) binds as before; the
                // headline, line, and open-item
                // wording stays stated.
                let counts_bind = summary.fallback_detail.len() <= 3
                    && summary.fallback_detail.len() as u64 <= u64::from(summary.fallbacks_used)
                    && summary
                        .fallback_detail
                        .iter()
                        .all(|entry| !entry.trim().is_empty())
                    && summary.budget_downgrade_detail.len() <= 3
                    && summary.budget_downgrade_detail.len() as u64
                        <= u64::from(summary.budget_downgrades)
                    && summary
                        .budget_downgrade_detail
                        .iter()
                        .all(|entry| !entry.trim().is_empty())
                    && summary.slice_specs_nonstandard_retry <= summary.slice_specs_declared
                    && u64::from(summary.finder_verified) + u64::from(summary.finder_dropped)
                        <= 8 * u64::from(summary.finder_dispatches)
                    && !summary.headline.trim().is_empty()
                    && (1..=20).contains(&summary.lines.len())
                    && summary.lines.first() == Some(&summary.headline)
                    && summary.lines.iter().all(|line| !line.trim().is_empty())
                    && if summary.status == "ok" {
                        summary.open_items.is_empty()
                    } else {
                        summary.open_items.len() == 1 && !summary.open_items[0].trim().is_empty()
                    }
                    && summary
                        .slice_receipts
                        .iter()
                        .all(|receipt| crate::receipt::validate_receipt_shape(receipt).is_ok());
                // ADR-600: the digest states usage
                // its own maps bound, beside the
                // counts ADR-599 judges. The builder
                // floors the same maps the record
                // validator judges (ADR-515/516/519),
                // states totals at or past the usage
                // sums (or a stated meter figure
                // beside no map), unions quota
                // signals deduplicated per model and
                // kind under the classification
                // ADR-584 judges, derives savings
                // exactly from the Boss/coder split,
                // names only seats running the Boss
                // model in canonical order, and
                // states unreceipted calls only
                // beside the receipts and total they
                // lag. An absent usage map, totals,
                // or savings (the pre-field shapes),
                // a shorter same-model list, and a
                // truncated quota detail bind as
                // before; the measured sum beside
                // the total stays stated, since a
                // death-lagged completion can leave
                // it past the total.
                let named_role = |role: &str| !role.trim().is_empty() && role.trim() == role;
                let usage_bind = {
                    let maps_named = summary.cost_by_role.keys().all(|r| named_role(r))
                        && summary
                            .models_used
                            .iter()
                            .all(|(role, model)| named_role(role) && !model.trim().is_empty())
                        && summary
                            .cost_by_role
                            .values()
                            .map(|spent| u128::from(*spent))
                            .sum::<u128>()
                            <= u128::from(summary.cost_micros);
                    let usage_sums = summary.usage_by_role.as_ref().map(|by_role| {
                        let mut sums = (0u64, 0u64, 0u64);
                        for usage in by_role.values() {
                            sums.0 = sums.0.saturating_add(usage.calls);
                            sums.1 = sums.1.saturating_add(usage.prompt_bytes());
                            sums.2 = sums.2.saturating_add(usage.completion_bytes);
                        }
                        sums
                    });
                    let usage_shape = summary.usage_by_role.as_ref().is_none_or(|by_role| {
                        by_role.iter().all(|(role, usage)| {
                            named_role(role)
                                && usage.calls > 0
                                && usage.system_bytes > 0
                                && usage.latency_ms_max <= usage.latency_ms_total
                        })
                    });
                    let totals_bind = match usage_sums {
                        Some((calls, prompt, completion)) => {
                            summary.model_calls.is_some_and(|n| n >= calls)
                                && summary.prompt_bytes.is_some_and(|n| n >= prompt)
                                && summary.completion_bytes.is_some_and(|n| n >= completion)
                        }
                        None => [
                            summary.model_calls,
                            summary.prompt_bytes,
                            summary.completion_bytes,
                        ]
                        .iter()
                        .all(|total| total.is_none_or(|n| n > 0)),
                    };
                    let quota_bind = summary.quota_signals.iter().enumerate().all(|(i, signal)| {
                        !signal.model.trim().is_empty()
                            && matches!(signal.kind.as_str(), "rate_limited" | "quota_exhausted")
                            && !signal.detail.trim().is_empty()
                            && signal.detail.chars().count() <= 200
                            && !summary.quota_signals[..i].iter().any(|earlier| {
                                earlier.model == signal.model && earlier.kind == signal.kind
                            })
                            && {
                                let classified =
                                    crate::receipt::classify_quota_signal(&signal.detail);
                                if signal.detail.chars().count() < 200 {
                                    classified == Some(signal.kind.as_str())
                                } else {
                                    !(classified == Some("quota_exhausted")
                                        && signal.kind != "quota_exhausted")
                                }
                            }
                    });
                    let savings_bind = summary.savings.as_ref().is_none_or(|savings| {
                        summary.usage_by_role.as_ref().is_some_and(|by_role| {
                            let boss = by_role.get("boss").cloned().unwrap_or_default();
                            let mut coder = RolePromptUsage::default();
                            for (role, usage) in by_role {
                                if role != "boss" {
                                    coder.add(usage);
                                }
                            }
                            *savings
                                == SavingsEstimate::from_split(
                                    boss.calls,
                                    boss.prompt_bytes(),
                                    boss.completion_bytes,
                                    coder.calls,
                                    coder.prompt_bytes(),
                                    coder.completion_bytes,
                                )
                        })
                    });
                    let same_model_bind = {
                        let derived = same_model_as_boss(&summary.models_used);
                        let mut rest = derived.as_slice();
                        summary.same_model_roles.iter().all(|role| {
                            match rest.iter().position(|stated| stated == role) {
                                Some(index) => {
                                    rest = &rest[index + 1..];
                                    true
                                }
                                None => false,
                            }
                        })
                    };
                    let receipt_calls: u64 = summary
                        .slice_receipts
                        .iter()
                        .map(|receipt| receipt.calls)
                        .fold(0u64, u64::saturating_add);
                    let unreceipted_bind = if summary.slice_receipts.is_empty() {
                        summary.unreceipted_calls == 0
                    } else {
                        receipt_calls.saturating_add(summary.unreceipted_calls)
                            <= summary.model_calls.unwrap_or(0)
                    };
                    maps_named
                        && usage_shape
                        && totals_bind
                        && quota_bind
                        && savings_bind
                        && same_model_bind
                        && unreceipted_bind
                };
                // ADR-601: the digest states log
                // counters its own events_seen
                // bounds, beside the counts ADR-599
                // and the usage ADR-600 judge. The
                // builder increments each counter
                // counted from the log at most once
                // per event, over disjoint kinds,
                // and stamps events_seen as that
                // same log's length, so their sum
                // never passes it; a skipped-line
                // count, a judge-rejection count
                // floored from the record, and a
                // resume count state sources beside
                // the log and bind as before.
                let log_counters_bind = [
                    summary.fallbacks_used,
                    summary.scope_denials,
                    summary.cost_exceeded_events,
                    summary.json_repairs,
                    summary.json_extractions,
                    summary.truncation_recoveries,
                    summary.empty_actions,
                    summary.protocol_terminations,
                    summary.malformed_reads,
                    summary.code_reads,
                    summary.graph_queries,
                    summary.duplicate_orientation,
                    summary.finder_dispatches,
                    summary.slice_specs_declared,
                    summary.meter_boss_lines,
                    summary.meter_escalation_lines,
                    summary.meter_coder_lines,
                    summary.stale_recoveries,
                    summary.deadline_warnings,
                    summary.completion_reviews,
                    summary.budget_downgrades,
                ]
                .iter()
                .map(|count| u64::from(*count))
                .sum::<u64>()
                    <= summary.events_seen as u64;
                // ADR-602: the digest states the
                // gate decision strings and
                // stated-once lists its builder
                // stamped, beside the counters
                // ADR-601 bounds. The builder
                // stamps the baseline as its
                // source beside its stated
                // detail, the selection as the
                // selected count of the known
                // total beside its reason, and
                // each list once per file or
                // test, the fixed names trimmed
                // as the update events stated
                // them. An absent string (the
                // pre-field shape), a detail
                // carrying its own colon, a zero
                // selection, and a
                // separator-variant touched
                // spelling bind as before; the
                // reason wording beyond stated
                // is not re-derived here.
                let decisions_bind = {
                    let once_each = |list: &[String]| {
                        list.iter()
                            .enumerate()
                            .all(|(index, entry)| !list[..index].contains(entry))
                    };
                    let baseline_bind = summary.gate_baseline.is_empty()
                        || summary.gate_baseline.split_once(": ").is_some_and(
                            |(source, detail)| {
                                matches!(
                                    source,
                                    "captured" | "cache" | "config" | "off" | "skipped" | "resumed"
                                ) && !detail.trim().is_empty()
                            },
                        );
                    let selection_bind = summary.test_selection.is_empty()
                        || summary
                            .test_selection
                            .strip_prefix("selected ")
                            .and_then(|rest| rest.split_once(" of "))
                            .and_then(|(selected, rest)| {
                                rest.split_once(" tests first (")
                                    .and_then(|(total, reason)| {
                                        reason
                                            .strip_suffix(')')
                                            .map(|reason| (selected, total, reason))
                                    })
                            })
                            .is_some_and(|(selected, total, reason)| {
                                let canonical = |text: &str| {
                                    text.parse::<usize>()
                                        .is_ok_and(|count| count.to_string() == text)
                                };
                                canonical(selected)
                                    && canonical(total)
                                    && selected.parse::<usize>().unwrap_or(usize::MAX)
                                        <= total.parse::<usize>().unwrap_or(0)
                                    && !reason.trim().is_empty()
                            });
                    once_each(&summary.files_touched)
                        && once_each(&summary.baseline_fixed_tests)
                        && summary
                            .baseline_fixed_tests
                            .iter()
                            .all(|name| !name.trim().is_empty() && name.trim() == name)
                        && baseline_bind
                        && selection_bind
                };
                // ADR-603: the digest states an
                // ending its builder derived, beside
                // the decisions ADR-602 judges. The
                // boundary judged the digest beside
                // the event's ending, never the
                // digest's own stop, budget kind,
                // failure category, and next action
                // beside its status and resumable
                // flag, so a crafted log stating an
                // error digest under a complete
                // stop, a budget kind beside no
                // budget stop, a transport category
                // beside the other stop, an ok
                // digest carrying a failure
                // category, and a raise-the-budget
                // action for a run that cannot
                // resume read clean. The one
                // builder derives the stop and
                // budget kind from the record's
                // terminal state, the category as
                // the exact label or the coarse
                // label its stop proves, and the
                // next action by the typed
                // derivation over that stop, kind,
                // and honest resumability
                // (ADR-061/072/157). An absent
                // category (the pre-ADR-157 shape),
                // a budget stop stating no kind,
                // and an inspect action under no
                // detail (the pre-ADR-072 shape)
                // bind as before; the detail
                // wording stays stated.
                let ending_bind = {
                    use FailureCategory as Category;
                    let stop = summary.stop_reason;
                    let category = summary.failure_category;
                    let pair_binds = match summary.status.as_str() {
                        "ok" => {
                            matches!(stop, StopReason::Complete | StopReason::Other)
                                && category.is_none()
                        }
                        "stagnation" => match stop {
                            StopReason::VerificationFailed => matches!(
                                category,
                                None | Some(
                                    Category::GateFailure
                                        | Category::StagnationIdentical
                                        | Category::GatePressure
                                )
                            ),
                            StopReason::Other => matches!(
                                category,
                                None | Some(Category::StagnationIdentical | Category::GatePressure)
                            ),
                            _ => false,
                        },
                        "router_unreachable" => match stop {
                            StopReason::UpstreamUnavailable => {
                                matches!(category, None | Some(Category::Transport))
                            }
                            StopReason::Other => category.is_none(),
                            _ => false,
                        },
                        "refused" => match stop {
                            StopReason::Other => {
                                matches!(category, None | Some(Category::Unclassified))
                            }
                            StopReason::UpstreamUnavailable => {
                                matches!(category, None | Some(Category::Transport))
                            }
                            _ => false,
                        },
                        "error" => {
                            stop != StopReason::Complete
                                && match category {
                                    None => true,
                                    Some(Category::SliceCoverage) => false,
                                    Some(category) => match stop {
                                        StopReason::VerificationFailed => {
                                            category == Category::GateFailure
                                        }
                                        StopReason::ReviewRejected => matches!(
                                            category,
                                            Category::ReviewReject | Category::CriterionUnmet
                                        ),
                                        StopReason::Other => category == Category::Unclassified,
                                        stop => {
                                            FailureCategory::from_stop_reason(stop)
                                                == Some(category)
                                        }
                                    },
                                }
                        }
                        _ => false,
                    };
                    pair_binds
                        && (summary.budget_kind.is_none() || stop == StopReason::BudgetExhausted)
                        && (summary.next_action_detail.is_empty()
                            || summary.next_action
                                == NextAction::derive(
                                    stop,
                                    summary.budget_kind,
                                    summary.resumable,
                                    true,
                                ))
                };
                // ADR-604: the digest states steps
                // its segments ran, beside the
                // ending ADR-603 derives. The
                // boundary judged the counters its
                // log counted (ADR-601), never the
                // step count beside the resume
                // count and events seen the same
                // digest states, so a crafted log
                // stating 99999 steps beside no
                // resume and one event seen read
                // clean. The one builder floors
                // the count at the record's steps
                // (at most 1000 plus one per
                // resume, ADR-594), the
                // StepFinished events its log
                // counted (at most the events
                // seen), and a prior terminal
                // statement's cumulative count
                // under the same segment bound, so
                // the stated count never passes
                // the larger bound. The resume
                // count itself stays stated, and
                // a terminal event stating no
                // digest keeps its logical step
                // stated beside no resume count.
                let steps_bind = u64::from(summary.steps)
                    <= (1000 + u64::from(summary.resumes)).max(summary.events_seen as u64);
                // ADR-605: the digest states work
                // counters its steps did, beside the
                // steps ADR-604 bounds. The boundary
                // judged the step count beside its
                // resumes, never the patches,
                // verifications, judge rejections, and
                // touched files beside the steps, so a
                // crafted log stating ninety-nine
                // patches and judge rejections in one
                // step, two touched files beside one
                // patch, and work beside no step at
                // all read clean. The engine runs one
                // action per step, so a segment
                // applies at most one patch and takes
                // at most one judge rejection per
                // step and verifies only inside a
                // step, and every touched file states
                // a counted write to it, so the
                // cumulative counters the builder
                // floors never pass those bounds. A
                // patch whose file never entered the
                // working set (a write past the read
                // cap) and a Done step's many
                // configured verification commands
                // bind as before.
                // ADR-606: the digest states slice
                // receipts its segments minted, beside
                // the work ADR-605 bounds. The boundary
                // judged each embedded receipt's shape
                // and the calls they lag, never how
                // many receipts the digest states
                // beside its steps, resumes, and events
                // seen, so a crafted log stating nine
                // receipts beside one step and no
                // resume read clean. The sink mints one
                // receipt per finished step and at most
                // one terminal flush per segment, and
                // the builder embeds only receipts its
                // log counted, so the stated count
                // never passes the steps plus one per
                // segment or the events seen. A receipt
                // step stated past the steps (the
                // terminal flush of a slice the run
                // died inside) and a shorter receipt
                // list (the pre-receipt shape) bind as
                // before; the receipt order and step
                // identity stay stated.
                let receipts_bind = summary.slice_receipts.len() as u64
                    <= u64::from(summary.steps) + u64::from(summary.resumes) + 1
                    && summary.slice_receipts.len() <= summary.events_seen;
                let work_bind = summary.patches <= summary.steps
                    && summary.judge_rejections <= summary.steps
                    && (summary.steps > 0 || summary.verifications == 0)
                    && summary.files_touched.len() as u64 <= u64::from(summary.patches);
                trio_binds
                    && counts_bind
                    && usage_bind
                    && log_counters_bind
                    && decisions_bind
                    && ending_bind
                    && steps_bind
                    && work_bind
                    && receipts_bind
                    && summary.status == *status
                    && summary.error == *error
                    && summary.error_kind == *error_kind
                    && summary.next_action == *next_action
                    && summary.next_action_detail == *next_action_detail
                    && summary.steps >= *steps
                    && summary.patches >= *patches
                    && summary.verifications >= *verifications
                    && summary.cost_micros >= *cost_micros
                    && (summary.duration_ms == 0 || summary.duration_ms >= *duration_ms)
                    && files_touched.iter().all(|file| {
                        summary.files_touched.iter().any(|kept| {
                            crate::normalize_path_separators(kept)
                                == crate::normalize_path_separators(file)
                        })
                    })
                    && (*stop_reason == StopReason::Other || summary.stop_reason == *stop_reason)
                    && (*stop_reason == StopReason::Other || summary.budget_kind == *budget_kind)
                    && (failure_category.is_none() || summary.failure_category == *failure_category)
                    && (!summary.resumable || status.as_str() == "error")
            });
            // ADR-582: the terminal event states a
            // stop and a failure category its ending
            // stamped, as the record already must
            // (ADR-565) and the event states a kind
            // and a next action its ending derived
            // (ADR-574, ADR-579). The boundary judged
            // the category only beside an ok or
            // cancelled ending, so a crafted log
            // stating a stagnation beside a transport
            // category, a router death beside an
            // unclassified label, a refusal beside a
            // scope stop, and the eval-only slice
            // coverage label on a run read clean, and
            // a failure aggregate grouped the run
            // under a cause its ending never proved.
            // Finalize stamps the exact category the
            // typed ending proves or the coarse label
            // its stop proves (ADR-157), beside the
            // stop that ending stamps: stagnation
            // categories only on a stagnation ending,
            // transport only where the upstream
            // died, and every other stated pair the
            // stop reason's own category, refined
            // only where the variant proves it. An
            // absent category is the pre-ADR-157
            // shape and binds as before, as does the
            // other stop reason beside an ending
            // whose stop the old log never stated
            // when no category is stated either; a
            // stated category beside that unstated
            // stop binds only where the writer's own
            // stop is the other reason. The detail
            // text beside the category stays stated
            // wording no boundary re-derives.
            let category_binds = {
                use FailureCategory as Category;
                let stop_binds = match status.as_str() {
                    "ok" => matches!(stop_reason, StopReason::Complete | StopReason::Other),
                    "error" => *stop_reason != StopReason::Complete,
                    "stagnation" => matches!(
                        stop_reason,
                        StopReason::VerificationFailed | StopReason::Other
                    ),
                    "router_unreachable" => matches!(
                        stop_reason,
                        StopReason::UpstreamUnavailable | StopReason::Other
                    ),
                    "refused" => matches!(
                        stop_reason,
                        StopReason::Other | StopReason::UpstreamUnavailable
                    ),
                    _ => false,
                };
                let pair_binds = match failure_category {
                    None => true,
                    Some(Category::SliceCoverage) => false,
                    Some(category) => match status.as_str() {
                        "stagnation" => matches!(
                            category,
                            Category::StagnationIdentical | Category::GatePressure
                        ),
                        "router_unreachable" => {
                            *category == Category::Transport
                                && *stop_reason == StopReason::UpstreamUnavailable
                        }
                        "refused" => {
                            (*category == Category::Unclassified
                                && *stop_reason == StopReason::Other)
                                || (*category == Category::Transport
                                    && *stop_reason == StopReason::UpstreamUnavailable)
                        }
                        "error" => match stop_reason {
                            StopReason::VerificationFailed => *category == Category::GateFailure,
                            StopReason::ReviewRejected => matches!(
                                category,
                                Category::ReviewReject | Category::CriterionUnmet
                            ),
                            StopReason::Other => *category == Category::Unclassified,
                            StopReason::Complete => false,
                            stop => FailureCategory::from_stop_reason(*stop) == Some(*category),
                        },
                        _ => false,
                    },
                };
                stop_binds && pair_binds
            };
            ending
                && kind_binds
                && action_binds
                && summary_binds
                && category_binds
                && budget_kind.is_some() == matches!(stop_reason, StopReason::BudgetExhausted)
                // ADR-590: every touched file is the
                // workspace-relative path its writer
                // wrote, in the terminal statement and
                // the summary it embeds alike.
                && files_touched
                    .iter()
                    .all(|file| crate::stated_write_path_binds(file))
                && summary.as_ref().is_none_or(|summary| {
                    summary
                        .files_touched
                        .iter()
                        .all(|file| crate::stated_write_path_binds(file))
                })
                && files_touched
                    .iter()
                    .enumerate()
                    .all(|(index, file)| !files_touched[..index].contains(file))
                && detail_stated_or_omitted(next_action_detail)
        }
        AgentEventKind::RunCancelled {
            stop_reason,
            failure_category,
            next_action,
            next_action_detail,
            ..
        } => {
            matches!(stop_reason, StopReason::Cancelled)
                && failure_category.is_none_or(|category| category == FailureCategory::Cancelled)
                && matches!(next_action, NextAction::Inspect)
                && detail_stated_or_omitted(next_action_detail)
        }
        _ => true,
    }
}

/// ADR-547: a control event states a control its
/// writer took, as a run-terminal event states an
/// ending its writer made (ADR-546). The writers
/// stamp exactly the control shape: `check_scope`
/// denies only the `patch` and `verify` tools (every
/// other tool is allowed, so it is never denied),
/// under the exact reason naming the acting role
/// and the scope flag that refused it; a
/// `DeadlineWarning` states the reserve trip inside
/// a run timeout of at most 3600000 ms, the bound
/// the roles file and the eval fixture enforce, so
/// more time left than that is a warning no run
/// could hold; an `OrientationForced` event names
/// its role and the model it forced under a stated
/// detail, and a `DeadlineSizing` event names its
/// role under a stated detail, so any other tool,
/// reason, remaining time, blank or padded role,
/// blank model, or blank detail is a shape no
/// writer leaves; a crafted log stating a scope
/// denial for a read tool, a deadline warning with
/// more time left than any run may hold, an
/// orientation forcing for no role and no model,
/// and a deadline sizing under no detail read
/// clean, and the digest counted scope denials and
/// deadline warnings no writer took. A stated
/// non-canonical role name and a padded model id
/// stated verbatim bind as before, exactly as in
/// ADR-520; the checkpoint head states a session
/// fact (a legacy id-0 root included) no boundary
/// here re-derives.
fn event_control_coherent(event: &AgentEvent) -> bool {
    fn named(role: &str) -> bool {
        !role.trim().is_empty() && role.trim() == role
    }
    match &event.kind {
        AgentEventKind::ScopeDenied { role, tool, reason } => {
            named(role)
                && match tool.as_str() {
                    "patch" => {
                        reason.as_str()
                            == format!(
                                "role `{role}` has patch=false in its tool scope (read-only role)"
                            )
                    }
                    "verify" => {
                        reason.as_str()
                            == format!(
                            "role `{role}` has verify=false in its tool scope (no shell commands)"
                        )
                    }
                    _ => false,
                }
        }
        AgentEventKind::DeadlineWarning { remaining_ms } => *remaining_ms <= 3_600_000,
        AgentEventKind::OrientationForced {
            role,
            model,
            detail,
        } => named(role) && !model.trim().is_empty() && !detail.trim().is_empty(),
        AgentEventKind::DeadlineSizing { role, detail } => named(role) && !detail.trim().is_empty(),
        _ => true,
    }
}

/// ADR-548: a declared-structure event states a
/// declaration its writer made, as a control event
/// states a control its writer took (ADR-547). The
/// writers stamp exactly the validated declaration
/// shape: a `RecipeAttached` name is the recipe
/// slug (lowercase letters, digits, and hyphens,
/// at most 64 bytes, neither end a hyphen) from
/// `builtin` or a top-level `.ai/recipes/*.md`
/// workspace file; a `SliceSpecDeclared` success
/// check is stated, and when the Boss declared it
/// the trimmed command of at most 512 bytes with
/// no control or spoofing characters, its retry
/// one of the four `RetryPolicy` spellings
/// (standard when no spec was declared, since a
/// legacy `verify` declares no retry), and its
/// wire and termination refs the three shapes the
/// ADR-141 registry stamps and the standing
/// ADR-140 contract; an `AtomicStep` states a
/// defined symbol (ASCII alphanumerics and
/// underscores, at most 128 bytes) in one of its
/// four phases over 2..=6 files stated once each
/// and none blank under a stated detail, the
/// atomic file cap every tier sits inside; a
/// `ParallelStep` states one of its four phases
/// over singleton groups stated once each and
/// none blank under a stated detail, 2..=4 groups
/// once declared (the graph verifies at least two
/// disjoint files, the strong tier caps a step at
/// four) and at most 4 beside a serial refusal,
/// which may state one group or none; and a
/// `GraphSource` states `text`, `rust-analyzer`,
/// or `rust-analyzer-cache` under a stated note,
/// so any other name, source, check, retry, ref,
/// symbol, phase, file set, group set, detail, or
/// note is a shape no writer leaves; a crafted
/// log stating a recipe attached from no source,
/// a slice spec retrying forever under a wire
/// contract no registry stamps, an atomic step
/// over one file in an invented phase, a parallel
/// step declared over one group, and a graph
/// source no writer stamps read clean, and the
/// digest counted declared slice specs no writer
/// declared. The graph edge count in the note
/// states a measured fact no boundary here
/// re-derives, and cross-record agreement between
/// a plan step and its run record stays unjudged.
fn event_declared_structure_coherent(event: &AgentEvent) -> bool {
    fn stated_once_each(files: &[String]) -> bool {
        // ADR-591: a declared file states the confined
        // workspace-relative path its writer declared,
        // never an escaped set (ADR-590 residual).
        files
            .iter()
            .all(|file| crate::stated_write_path_binds(file))
            && files
                .iter()
                .enumerate()
                .all(|(index, file)| !files[..index].contains(file))
    }
    match &event.kind {
        AgentEventKind::RecipeAttached { name, source } => {
            let slug = !name.is_empty()
                && name.len() <= 64
                && name
                    .chars()
                    .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '-')
                && !name.starts_with('-')
                && !name.ends_with('-');
            let workspace_file = source
                .strip_prefix(".ai/recipes/")
                .and_then(|file| file.strip_suffix(".md"))
                .is_some_and(|stem| !stem.is_empty() && !stem.contains('/'));
            slug && (source.as_str() == "builtin" || workspace_file)
        }
        AgentEventKind::SliceSpecDeclared {
            success_check,
            success_declared,
            retry,
            declared,
            wire_ref,
            termination_ref,
        } => {
            let check = if *success_declared {
                success_check.trim() == success_check.as_str()
                    && !success_check.is_empty()
                    && success_check.len() <= 512
                    && success_check.chars().all(|c| {
                        !c.is_control()
                            && !matches!(c, '\u{2028}' | '\u{2029}')
                            && !crate::recipes::prompt_text_spoof(c)
                    })
            } else {
                !success_check.trim().is_empty()
            };
            check
                && matches!(
                    retry.as_str(),
                    "standard" | "escalate_early" | "persist" | "abort_on_failure"
                )
                && (*declared || retry.as_str() == "standard")
                && matches!(
                    wire_ref.as_str(),
                    "adr141:measured:omit-temperature:reasoning_content"
                        | "adr141:unmeasured:temperature-0.2:reasoning_content"
                        | "adr141:unmeasured:temperature-0.2"
                )
                && termination_ref.as_str() == "adr140:protocol-termination"
        }
        AgentEventKind::AtomicStep {
            symbol,
            phase,
            files,
            detail,
        } => {
            !symbol.is_empty()
                && symbol.len() <= 128
                && symbol
                    .chars()
                    .all(|c| c.is_ascii_alphanumeric() || c == '_')
                && matches!(
                    phase.as_str(),
                    "declared" | "remainder_pending" | "debug_round" | "rolled_back"
                )
                && (2..=6).contains(&files.len())
                && stated_once_each(files)
                && !detail.trim().is_empty()
        }
        AgentEventKind::ParallelStep {
            phase,
            groups,
            detail,
        } => {
            let count = match phase.as_str() {
                "declared" | "completed" | "partial_failure" => (2..=4).contains(&groups.len()),
                "serial" => groups.len() <= 4,
                _ => false,
            };
            let files: Vec<String> = groups.iter().flatten().cloned().collect();
            count
                && groups.iter().all(|group| group.len() == 1)
                && stated_once_each(&files)
                && !detail.trim().is_empty()
        }
        AgentEventKind::GraphSource { source, note } => {
            matches!(
                source.as_str(),
                "text" | "rust-analyzer" | "rust-analyzer-cache"
            ) && !note.trim().is_empty()
        }
        _ => true,
    }
}

/// ADR-549: a step event states a step its writer
/// took, as a declared-structure event states a
/// declaration its writer made (ADR-548). The step
/// events were judged nowhere beyond the started
/// role (ADR-533), so a crafted log stating a step
/// finished `banana` verified under a judge
/// rejection, a `done` verified beside that same
/// rejection or certified by a gate command with no
/// tree, an abort that verified, a verify that
/// failed beside the gate evidence only a pass
/// stamps, and a slice checkpoint restored over no
/// file (or refused over files it states) read
/// clean, and the sink checkpointed the run record
/// and minted the slice receipt from an ending no
/// writer made. The writers stamp exactly the step
/// shape: the action is the engine's own label
/// (`done`, `abort: …`, `patch`/`rewrite` over a
/// stated file, `hashline` over a stated file and
/// anchored range, `verify` over a backticked
/// command); a judge rejection rides only an
/// unverified done/write ending and states its
/// findings; an abort never verifies; gate evidence
/// rides only a verified done or verify ending, a
/// gate command never without its tree, and a
/// verify ending's gate command is the command it
/// ran; and a checkpoint restore states 1..=16
/// files once each under the exact restored detail,
/// or no files under the exact refusal detail (the
/// planner's rollback contract, or one of the four
/// incomplete-checkpoint reasons), so any other
/// label, verified/judge/gate combination, file
/// set, or detail is a shape no writer leaves. The
/// envelope step and the gate tree's hash value
/// state measured facts no boundary here
/// re-derives.
///
/// The engine's `describe` label vocabulary (ADR-549):
/// the class a stated step action belongs to, or
/// none. The step event and the run record's
/// current_action judge the same label, so neither
/// surface certifies a step no writer finished.
fn step_action_class(action: &str) -> Option<&'static str> {
    if action == "done" {
        return Some("done");
    }
    if action.starts_with("abort: ") {
        return Some("abort");
    }
    for (prefix, class) in [("patch ", "write"), ("rewrite ", "write")] {
        if let Some(path) = action.strip_prefix(prefix) {
            // ADR-590: the label states the
            // workspace-relative path check_write
            // confined, never an escaped write.
            return crate::stated_write_path_binds(path).then_some(class);
        }
    }
    if let Some(rest) = action.strip_prefix("hashline ") {
        let anchor = |text: &str| {
            let Some((line, hash)) = text.split_once('#') else {
                return false;
            };
            !line.is_empty()
                && line.chars().all(|c| c.is_ascii_digit())
                && hash.len() == 4
                && hash
                    .chars()
                    .all(|c| c.is_ascii_digit() || ('A'..='F').contains(&c))
        };
        let shaped = rest.rsplit_once(' ').is_some_and(|(path, range)| {
            crate::stated_write_path_binds(path)
                && range
                    .split_once('-')
                    .is_some_and(|(start, end)| anchor(start) && anchor(end))
        });
        return shaped.then_some("write");
    }
    if let Some(command) = action
        .strip_prefix("verify `")
        .and_then(|rest| rest.strip_suffix('`'))
    {
        return (!command.trim().is_empty()).then_some("verify");
    }
    None
}

fn event_step_coherent(event: &AgentEvent) -> bool {
    match &event.kind {
        AgentEventKind::StepStarted { action, .. } => step_action_class(action).is_some(),
        AgentEventKind::StepFinished {
            action,
            verified,
            judge,
            gate_command,
            gate_tree,
        } => {
            let Some(class) = step_action_class(action) else {
                return false;
            };
            let judge_stated = judge
                .as_ref()
                .is_none_or(|findings| !findings.trim().is_empty());
            let gate_stated = gate_command
                .as_ref()
                .is_none_or(|command| !command.trim().is_empty())
                && gate_tree
                    .as_ref()
                    .is_none_or(|tree| gate_tree_hash_shaped(tree))
                && (gate_command.is_none() || gate_tree.is_some());
            if !judge_stated || !gate_stated {
                return false;
            }
            match class {
                // An accepted Done carries no rejection;
                // a rejected one states it and ends on
                // no gate evidence.
                "done" => {
                    if *verified {
                        judge.is_none()
                    } else {
                        judge.is_some() && gate_command.is_none() && gate_tree.is_none()
                    }
                }
                "abort" => {
                    !*verified && judge.is_none() && gate_command.is_none() && gate_tree.is_none()
                }
                // A write ending is the judge's verdict
                // or a write failure; it ends on no gate
                // evidence either way.
                "write" => {
                    (!*verified || judge.is_none()) && gate_command.is_none() && gate_tree.is_none()
                }
                // A verify ending is the gate's verdict;
                // the evidence a terminal pass stamps
                // names the command that ran.
                "verify" => {
                    judge.is_none()
                        && if *verified {
                            gate_command.as_ref().is_none_or(|command| {
                                action
                                    .strip_prefix("verify `")
                                    .and_then(|rest| rest.strip_suffix('`'))
                                    == Some(command.as_str())
                            })
                        } else {
                            gate_command.is_none() && gate_tree.is_none()
                        }
                }
                _ => false,
            }
        }
        AgentEventKind::SliceCheckpointRestored {
            files,
            restored,
            detail,
        } => {
            if *restored {
                (1..=16).contains(&files.len())
                    && files
                        .iter()
                        .all(|file| crate::stated_write_path_binds(file))
                    && files
                        .iter()
                        .enumerate()
                        .all(|(index, file)| !files[..index].contains(file))
                    && detail.as_str()
                        == "files and transcript restored to slice-start for the escalated re-dispatch"
            } else {
                if !files.is_empty() {
                    return false;
                }
                if detail.as_str()
                    == "the planner holds its own rollback contract for the in-flight step"
                {
                    return true;
                }
                let Some(reason) = detail.strip_prefix("checkpoint incomplete: ") else {
                    return false;
                };
                if reason == "the unverified window touched more than 16 files"
                    || reason
                        == "the unverified window's before-images exceed the 1048576-byte checkpoint cap"
                {
                    return true;
                }
                if let Some(path) = reason.strip_suffix(
                    " is secret-looking; its before-image is withheld (ADR-042 denylist)",
                ) {
                    // ADR-591: the detail names the confined
                    // path capture refused, never an escape.
                    return crate::stated_write_path_binds(path);
                }
                let Some(stated) =
                    reason.strip_suffix(" bytes, over the 262144-byte checkpoint file cap")
                else {
                    return false;
                };
                stated.rsplit_once(" is ").is_some_and(|(path, bytes)| {
                    crate::stated_write_path_binds(path)
                        && bytes
                            .parse::<u64>()
                            .is_ok_and(|count| count > 262_144 && count.to_string() == bytes)
                })
            }
        }
        _ => true,
    }
}

/// ADR-550: a judgment event states a judgment its
/// writer made, as a step event states a step its
/// writer took (ADR-549). The judgment events were
/// judged nowhere, so a crafted log stating a
/// Finder dispatch over no question and forty-one
/// candidates verifying nine locations, and a
/// completion review accepting the task beside a
/// missing item (or rejecting it naming none under
/// no failure) read clean, and the digest counted
/// finder dispatches, verified locations, and
/// completion reviews no writer made. The writers
/// stamp exactly the judgment shape: a Finder
/// question is the trimmed one-line question of at
/// most 300 characters over 1..=6 trimmed terms of
/// 2..=64 characters stated once each ignoring
/// case, the sweep states at most 40 candidates,
/// verified plus dropped never exceeds the 8
/// claimed locations the reply contract allows
/// (either may exceed the candidate count: claims
/// verify against the workspace, not the sweep),
/// and the detail is one of the stamped outcomes
/// (no candidates, external role, call failure,
/// malformed reply, capped sweep, or the empty
/// uncapped success), the failure outcomes
/// verifying and dropping nothing; and a completion
/// review states an attempt from the first, an
/// accept naming no missing item under the exact
/// judged-complete detail, a rejection naming its
/// missing items under their capped detail, or a
/// failed call naming none under the call-failed
/// detail, every detail inside the 300-character
/// cap plus its truncation mark, so any other
/// question, term set, count, outcome, or detail
/// is a shape no writer leaves. The review
/// attempt's upper bound and the missing count's
/// ceiling (deterministic criteria ride beside the
/// Boss's list) state facts no boundary here
/// re-derives.
fn event_judgment_coherent(event: &AgentEvent) -> bool {
    match &event.kind {
        AgentEventKind::FinderDispatch {
            question,
            terms,
            candidates,
            verified,
            dropped,
            detail,
        } => {
            let question_stated = question.trim() == question.as_str()
                && !question.is_empty()
                && question.chars().count() <= 300
                && !question.chars().any(char::is_control);
            let terms_stated = (1..=6).contains(&terms.len())
                && terms.iter().all(|term| {
                    term.trim() == term.as_str()
                        && (2..=64).contains(&term.chars().count())
                        && !term.chars().any(char::is_control)
                })
                && terms.iter().enumerate().all(|(index, term)| {
                    !terms[..index]
                        .iter()
                        .any(|earlier| earlier.eq_ignore_ascii_case(term))
                });
            if !question_stated || !terms_stated || *candidates > 40 {
                return false;
            }
            if verified.saturating_add(*dropped) > 8 {
                return false;
            }
            let nothing_verified = *verified == 0 && *dropped == 0;
            match detail.as_str() {
                "no candidates; no model call" => *candidates == 0 && nothing_verified,
                "finder role external; no model call" => *candidates > 0 && nothing_verified,
                "sweep capped; coverage partial" | "" => *candidates > 0,
                _ => {
                    *candidates > 0
                        && nothing_verified
                        && ["finder call failed: ", "malformed finder reply: "]
                            .iter()
                            .any(|prefix| {
                                detail
                                    .strip_prefix(prefix)
                                    .is_some_and(|reason| !reason.trim().is_empty())
                            })
                }
            }
        }
        AgentEventKind::CompletionReview {
            attempt,
            complete,
            missing_count,
            detail,
        } => {
            let detail_capped = detail.chars().count() <= 300
                || (detail.chars().count() == 301 && detail.ends_with('…'));
            if *attempt == 0 || !detail_capped {
                return false;
            }
            if *complete {
                *missing_count == 0 && detail.as_str() == "task judged complete"
            } else if *missing_count == 0 {
                detail
                    .strip_prefix("completion review call failed: ")
                    .is_some_and(|reason| !reason.trim().is_empty())
            } else {
                !detail.trim().is_empty()
            }
        }
        _ => true,
    }
}

/// ADR-551: a refused-wait event states a wait its
/// writer took, as a judgment event states a
/// judgment its writer made (ADR-550). The
/// ConnectionRefusedWait family was judged nowhere,
/// so a crafted log stating a wait for a remote
/// endpoint inside no budget, or a recovery after
/// no wait beside spend the wait never charged,
/// read clean and the replay certified a
/// gateway-restart wait no writer took. The one
/// writer stamps exactly the wait shape: a named
/// role and model, a local endpoint (loopback or
/// unspecified IP, localhost or a *.localhost name)
/// at a stated port, a budget inside the
/// roles-file bounds, and one of the four stamped
/// details naming the same endpoint, wait, and
/// budget the fields state; the start event's
/// allowance is at least a millisecond inside a
/// remaining share of at least 30 ms and never
/// past that share minus its probe reserve, and an
/// end event's spent total contains its measured
/// wait over a pre-wait spend that left the same
/// share, the recovery and still-refusing endings
/// after a wait of at least a millisecond, so any
/// other naming, endpoint, budget, detail, or
/// number is a shape no writer leaves. A stated
/// non-canonical role name and a padded model id
/// stated verbatim bind as before; the measured
/// wait's scheduling overshoot past the probe
/// margin states a fact no boundary here
/// re-derives.
fn event_connection_refused_wait_coherent(event: &AgentEvent) -> bool {
    fn local_endpoint(endpoint: &str) -> bool {
        let port = if let Some(rest) = endpoint.strip_prefix('[') {
            let Some((host, after)) = rest.split_once(']') else {
                return false;
            };
            let Some(port) = after.strip_prefix(':') else {
                return false;
            };
            if !host
                .parse::<std::net::Ipv6Addr>()
                .is_ok_and(|addr| addr.is_loopback() || addr.is_unspecified())
            {
                return false;
            }
            port
        } else {
            let Some((host, port)) = endpoint.rsplit_once(':') else {
                return false;
            };
            if host.contains(':') || host.trim() != host || host.is_empty() {
                return false;
            }
            let ip_local = host
                .parse::<std::net::Ipv4Addr>()
                .is_ok_and(|addr| addr.is_loopback() || addr.is_unspecified());
            let name = host.trim_end_matches('.').to_ascii_lowercase();
            let name_local = (name == "localhost"
                || name
                    .strip_suffix(".localhost")
                    .is_some_and(|prefix| !prefix.is_empty()))
                && !host
                    .chars()
                    .any(|c| c.is_whitespace() || c.is_control() || matches!(c, '@' | '/'));
            if !ip_local && !name_local {
                return false;
            }
            port
        };
        port.parse::<u16>()
            .is_ok_and(|parsed| parsed > 0 && parsed.to_string() == port)
    }
    match &event.kind {
        AgentEventKind::ConnectionRefusedWait {
            role,
            model,
            endpoint,
            wait_ms,
            budget_ms,
            spent_ms,
            detail,
        } => {
            if role.trim().is_empty()
                || role.trim() != role.as_str()
                || model.trim().is_empty()
                || !(10_000..=600_000).contains(budget_ms)
                || !local_endpoint(endpoint)
            {
                return false;
            }
            let start = format!(
                "local endpoint {endpoint} refused the connect; waiting up to {wait_ms} ms inside the {budget_ms} ms per-step transport budget for it to accept connections again"
            );
            if detail.as_str() == start {
                // The allowance buys a wait only inside a
                // remaining share of at least 30 ms, and
                // never past that share minus its probe
                // reserve (a third of the share, at most
                // 15 s); the deadline cap only shrinks it.
                let Some(remaining_ms) = budget_ms.checked_sub(*spent_ms) else {
                    return false;
                };
                let reserve_ms = (remaining_ms / 3).min(15_000);
                return remaining_ms >= 30
                    && *wait_ms >= 1
                    && *wait_ms <= remaining_ms - reserve_ms;
            }
            let recovered = format!(
                "local endpoint {endpoint} accepts connections again after {wait_ms} ms; retrying the completion"
            );
            let still = format!(
                "local endpoint {endpoint} still refuses after waiting {wait_ms} ms inside the {budget_ms} ms per-step transport budget"
            );
            let stopped = format!("wait for local endpoint {endpoint} stopped after {wait_ms} ms");
            let waited = if detail.as_str() == recovered || detail.as_str() == still {
                *wait_ms >= 1
            } else if detail.as_str() == stopped {
                true
            } else {
                return false;
            };
            // The end event charges the measured wait to
            // the pre-wait spend, which left a remaining
            // share of at least 30 ms; the measured wait
            // and the charged total stay inside the
            // budget plus the probe margin.
            waited
                && *wait_ms <= *budget_ms
                && spent_ms.checked_sub(*wait_ms).is_some_and(|before_ms| {
                    budget_ms
                        .checked_sub(before_ms)
                        .is_some_and(|remaining_ms| remaining_ms >= 30)
                })
                && *spent_ms <= budget_ms.saturating_add(250)
        }
        _ => true,
    }
}

/// ADR-575: an event envelope states the step its
/// writer stamped, as its payload states a shape its
/// writer left. Every kind judge read the payload,
/// never the envelope step beside it, so a crafted
/// log stating a run opening at step seven, a plan
/// step at step zero or fifty-one, a terminal event
/// whose envelope disagrees with its own step count,
/// and a receipt enveloped at another slice read
/// clean, and the replay certified two step stories
/// at once. The writers stamp exactly one envelope
/// shape per family: the run layer's opening emit
/// (started, resumed, estimate, and
/// the gate baseline both emitters state before the
/// first step) at step zero, a plan start at zero
/// and each plan step, outcome, finish, and
/// cancellation at its 1-based index inside the
/// fifty-step cap (a done finish at its done count,
/// a failed finish one past it, at the step that
/// failed), a terminal event at the step count it
/// states, and a slice receipt at the step it
/// receipts. Planner events state a segment-local
/// counter no single-event boundary re-derives, and
/// bind as before.
///
/// ADR-593: the engine events state the step their
/// writer stamped, the segment-local counter
/// ADR-575 named as not re-derived. The engine
/// increments its counter before the step starts
/// and stamps it on every in-step event, and the
/// completed count on the boundary events, inside
/// a segment whose remaining steps never pass the
/// bounded 1..=1000 step cap; a crafted log
/// stating a step finished at step zero or step
/// 99999, a patch applied before the first step,
/// and a cancel requested past every cap read
/// clean, and the replay and digest certified
/// steps no writer took. A planner checkpoint at
/// the cap binds beside the engine's opening
/// checkpoint at zero; the receipt and terminal
/// logical step, which can grow past the cap
/// across resumes, stay stated.
///
/// ADR-595: the planner events state the step
/// their writer stamped, the segment-local
/// counter ADR-575 and ADR-593 named as stated.
/// Every planner event is stamped with the
/// planner's own step index, reset to zero at
/// begin_task and incremented at most once per
/// next_action, and the engine calls next_action
/// at most once per step inside a segment whose
/// remaining steps never pass the bounded
/// 1..=1000 cap, while a parallel child inherits
/// the parent's index and a chat ask and the
/// pre-flight chain drop stamp the opening zero;
/// a crafted log stating a model call, a
/// completion, or a code read at step 99999 read
/// clean, and the replay and digest certified
/// wire calls and orientation at a step no
/// segment ran. The opening zero, the first
/// step, and the cap bind as before, and which
/// planner kinds can reach the opening zero is
/// not re-derived per kind; a stale recovery
/// states the logical count a cancel reached, so
/// its envelope stays stated beside the receipt
/// and terminal logical step.
fn event_envelope_step_coherent(event: &AgentEvent) -> bool {
    match &event.kind {
        // ADR-580: a stale recovery binds no envelope
        // step here; the resume writer stamps the
        // opening step zero and the cancel writer the
        // step the run had reached, so binding it to
        // zero refused the cancel writer's own event
        // at append and skipped it in older logs.
        AgentEventKind::StaleRunRecovered { .. } => true,
        AgentEventKind::RunStarted { .. }
        | AgentEventKind::RunResumed { .. }
        | AgentEventKind::CostEstimate { .. }
        | AgentEventKind::GateBaseline { .. }
        | AgentEventKind::PlanStarted { .. } => event.step == 0,
        AgentEventKind::PlanStepStarted { .. }
        | AgentEventKind::PlanStepNeedsCaller { .. }
        | AgentEventKind::PlanStepFinished { .. }
        | AgentEventKind::PlanStepOutcome { .. }
        | AgentEventKind::PlanCancelled { .. } => (1..=50).contains(&event.step),
        AgentEventKind::PlanFinished {
            status, steps_done, ..
        } => match status.as_str() {
            "done" => event.step == *steps_done,
            "failed" => event.step == steps_done.saturating_add(1),
            _ => true,
        },
        AgentEventKind::RunFinished { steps, .. } | AgentEventKind::RunCancelled { steps, .. } => {
            event.step == *steps
        }
        AgentEventKind::SliceReceipt { receipt } => event.step == receipt.step,
        // ADR-593: an in-step engine event states the
        // incremented counter inside the bounded cap;
        // a boundary event states the completed count
        // before the next increment, and a checkpoint
        // the opening zero or the planner's step.
        AgentEventKind::StepStarted { .. }
        | AgentEventKind::StepFinished { .. }
        | AgentEventKind::PatchApplied { .. }
        | AgentEventKind::Verification { .. }
        | AgentEventKind::ScopeDenied { .. }
        | AgentEventKind::GateBaselineUpdate { .. }
        | AgentEventKind::SliceCheckpointRestored { .. } => (1..=1000).contains(&event.step),
        AgentEventKind::Checkpoint { .. } => event.step <= 1000,
        AgentEventKind::CancelRequested | AgentEventKind::DeadlineWarning { .. } => {
            event.step <= 999
        }
        // ADR-595: a planner event states the
        // planner's segment-local index, the
        // opening zero or a step inside the cap.
        AgentEventKind::Completion { .. }
        | AgentEventKind::ModelCall { .. }
        | AgentEventKind::FallbackUsed { .. }
        | AgentEventKind::BudgetDowngrade { .. }
        | AgentEventKind::StagnationBreak { .. }
        | AgentEventKind::JsonRepair { .. }
        | AgentEventKind::TruncationRecovery { .. }
        | AgentEventKind::EmptyAction { .. }
        | AgentEventKind::AbortReprompt { .. }
        | AgentEventKind::MalformedRead { .. }
        | AgentEventKind::FormatBudgetExhausted { .. }
        | AgentEventKind::InputRepair { .. }
        | AgentEventKind::JsonExtraction { .. }
        | AgentEventKind::EnvelopeRejected { .. }
        | AgentEventKind::TransportRetryBudgetExhausted { .. }
        | AgentEventKind::ConnectionRefusedWait { .. }
        | AgentEventKind::ContextBudgetExceeded { .. }
        | AgentEventKind::ContextWindowUnknown { .. }
        | AgentEventKind::ProtocolTermination { .. }
        | AgentEventKind::RecipeAttached { .. }
        | AgentEventKind::SliceSpecDeclared { .. }
        | AgentEventKind::MeterShown { .. }
        | AgentEventKind::AtomicStep { .. }
        | AgentEventKind::ParallelStep { .. }
        | AgentEventKind::GraphSource { .. }
        | AgentEventKind::TestSelection { .. }
        | AgentEventKind::CodeRead { .. }
        | AgentEventKind::GraphQuery { .. }
        | AgentEventKind::FinderDispatch { .. }
        | AgentEventKind::CompletionReview { .. }
        | AgentEventKind::OrientationForced { .. }
        | AgentEventKind::DeadlineSizing { .. }
        | AgentEventKind::CostExceeded { .. } => event.step <= 1000,
    }
}

/// ADR-577: a ModelCall event states a wire attempt
/// its writer sent, as a chat call record states the
/// call behind a reply (ADR-299) and the event's role
/// and model naming already binds (ADR-520). The wire
/// shape beside the naming was judged nowhere, so a
/// crafted log stating a failed attempt that delivered
/// completion bytes, or an attempt sent under no
/// system prompt, read clean and the digest certified
/// usage no wire attempt made. The one writer stamps
/// the measured attempt: the system prompt it always
/// renders (every role's prompt opens with the harness
/// header), and completion bytes only on a success,
/// a failure recording zero having no completion to
/// measure. A success stating no completion bytes (an
/// empty reply), a stated zero user prompt beside the
/// system prompt, and any measured latency bind as
/// before; the byte and latency values state measured
/// facts no boundary here re-derives.
fn event_model_call_wire_coherent(event: &AgentEvent) -> bool {
    match &event.kind {
        AgentEventKind::ModelCall {
            system_bytes,
            completion_bytes,
            succeeded,
            ..
        } => *system_bytes > 0 && (*succeeded || *completion_bytes == 0),
        _ => true,
    }
}

/// ADR-597: a repair, switch, refusal, or stop
/// event states the evidence its writer took, as
/// a gate-decision event states a decision its
/// writer made (ADR-540) and a judgment event a
/// judgment its writer made (ADR-550). The
/// boundary judged the attempt, trigger, shape,
/// and naming beside the detail, never the detail
/// itself, so a crafted log stating a fallback,
/// repair, extraction, rejection, budget stop,
/// context refusal, and protocol surrender under
/// no stated reason or detail read clean, and the
/// digest counted each beside a replay certifying
/// evidence no writer took. Every writer stamps
/// a stated classification, upstream failure, or
/// exact refusal wording: the repair family its
/// parse, truncation, empty-action, abort-claim,
/// or malformed-read classification, the format
/// budget its last failure, the extraction where
/// the discarded data sat, the rejection its
/// denial hint, the fallback the failure or
/// advance reason that walked the chain, the
/// transport and context stops the models tried
/// or refused, and the protocol event the shape
/// wording. A padded detail stated verbatim
/// binds as before; the wording beyond stated
/// is not re-derived here.
fn event_stated_detail_coherent(event: &AgentEvent) -> bool {
    let detail = match &event.kind {
        AgentEventKind::FallbackUsed { reason, .. } => reason,
        AgentEventKind::JsonRepair { detail, .. }
        | AgentEventKind::TruncationRecovery { detail, .. }
        | AgentEventKind::EmptyAction { detail, .. }
        | AgentEventKind::AbortReprompt { detail, .. }
        | AgentEventKind::MalformedRead { detail, .. }
        | AgentEventKind::FormatBudgetExhausted { detail, .. }
        | AgentEventKind::JsonExtraction { detail, .. }
        | AgentEventKind::EnvelopeRejected { detail, .. }
        | AgentEventKind::TransportRetryBudgetExhausted { detail, .. }
        | AgentEventKind::ContextBudgetExceeded { detail, .. }
        | AgentEventKind::ContextWindowUnknown { detail, .. }
        | AgentEventKind::ProtocolTermination { detail, .. } => detail,
        _ => return true,
    };
    !detail.trim().is_empty()
}

/// Append one event to the run's event log (best-effort: a failed append
/// must not fail the run).
pub fn append_event(root: &Path, run_id: &str, event: &AgentEvent) {
    if !valid_run_id(run_id) {
        return;
    }
    // ADR-308: never persist a foreign event the loader
    // would skip as misattributed.
    if !event_attribution_coherent(event, run_id) {
        return;
    }
    // ADR-520/522: never persist a ModelCall/Completion
    // or FallbackUsed/BudgetDowngrade event the loader
    // would skip as nameless.
    if !event_role_model_naming_coherent(event) {
        return;
    }
    // ADR-524: never persist a sticky switch that
    // states the same model on both sides.
    if !event_switch_moves_coherent(event) {
        return;
    }
    // ADR-523: never persist a Completion event whose
    // totals do not contain its cost.
    if !event_completion_totals_coherent(event) {
        return;
    }
    // ADR-526: never persist a BudgetDowngrade event
    // whose stated trigger could never fire.
    if !event_downgrade_trigger_coherent(event) {
        return;
    }
    // ADR-529: never persist a CostExceeded event
    // whose stated trigger could never fire.
    if !event_cost_exceeded_trigger_coherent(event) {
        return;
    }
    // ADR-530: never persist a one-shot repair event
    // stating an attempt other than the one, or no
    // role.
    if !event_repair_attempt_coherent(event) {
        return;
    }
    // ADR-531/578: never persist a MeterShown event
    // stating a surface or snapshot no writer stamps.
    if !event_meter_surface_coherent(event) {
        return;
    }
    // ADR-532: never persist a remaining repair-family
    // event stating a shape no writer leaves.
    if !event_repair_family_coherent(event) {
        return;
    }
    // ADR-533: never persist a step started for a
    // blank or padded role.
    if !event_step_role_coherent(event) {
        return;
    }
    // ADR-534: never persist a transport retry budget
    // event whose stated trigger could never fire.
    if !event_transport_budget_trigger_coherent(event) {
        return;
    }
    // ADR-535: never persist a context-budget event
    // whose stated trigger could never fire.
    if !event_context_budget_trigger_coherent(event) {
        return;
    }
    // ADR-536: never persist a protocol-termination
    // event stating a shape no writer stamps.
    if !event_protocol_termination_coherent(event) {
        return;
    }
    // ADR-537: never persist a stagnation-break
    // event stating a round no writer takes.
    if !event_stagnation_break_coherent(event) {
        return;
    }
    // ADR-538: never persist a patch-applied event
    // stating a tier no writer stamps.
    if !event_patch_applied_coherent(event) {
        return;
    }
    // ADR-539: never persist an orientation event
    // stating a round no writer spends.
    if !event_orientation_round_coherent(event) {
        return;
    }
    // ADR-540: never persist a gate-decision event
    // stating a decision no writer made.
    if !event_gate_decision_coherent(event) {
        return;
    }
    // ADR-541: never persist a plan event stating a
    // step no writer ran.
    if !event_plan_step_coherent(event) {
        return;
    }
    // ADR-542/580: never persist a run-opening
    // event stating an opening or resume no writer
    // made.
    if !event_run_opening_coherent(event) {
        return;
    }
    // ADR-546/574/579: never persist a run-terminal
    // event stating an ending, kind, or next action
    // no writer made.
    if !event_run_terminal_coherent(event) {
        return;
    }
    // ADR-547: never persist a control event stating
    // a control no writer took.
    if !event_control_coherent(event) {
        return;
    }
    // ADR-548: never persist a declared-structure
    // event stating a declaration no writer made.
    if !event_declared_structure_coherent(event) {
        return;
    }
    // ADR-549: never persist a step event stating a
    // step no writer took.
    if !event_step_coherent(event) {
        return;
    }
    // ADR-550: never persist a judgment event stating
    // a judgment no writer made.
    if !event_judgment_coherent(event) {
        return;
    }
    // ADR-551: never persist a refused-wait event
    // stating a wait no writer took.
    if !event_connection_refused_wait_coherent(event) {
        return;
    }
    // ADR-575/593: never persist an event enveloped at a
    // step its writer never stamped.
    if !event_envelope_step_coherent(event) {
        return;
    }
    // ADR-577: never persist a ModelCall event
    // stating a wire attempt no writer sent.
    if !event_model_call_wire_coherent(event) {
        return;
    }
    // ADR-597: never persist a repair, switch,
    // refusal, or stop event stating no evidence.
    if !event_stated_detail_coherent(event) {
        return;
    }
    // ADR-305: never persist a receipt the loader would skip
    // as incoherent; best-effort silence as every refusal here.
    if let AgentEventKind::SliceReceipt { receipt } = &event.kind {
        if crate::receipt::validate_receipt_shape(receipt).is_err() {
            return;
        }
    }
    use std::io::Write;
    // ADR-211: never append through a symlinked registry or
    // event file, and never grow the log past the read cap —
    // a log the reader refuses helps no one. Best-effort as
    // before: refusal is silent, the run continues.
    if refuse_symlinked_registry_dirs(root, None).is_err() {
        return;
    }
    let dir = runs_dir(root);
    if std::fs::create_dir_all(&dir).is_err() || refuse_symlinked_registry_dirs(root, None).is_err()
    {
        return;
    }
    let path = events_path(root, run_id);
    let line = event.to_json_line();
    match std::fs::symlink_metadata(&path) {
        Ok(meta) if meta.file_type().is_symlink() || !meta.is_file() => return,
        Ok(meta) if meta.len() + line.len() as u64 + 1 > RUN_EVENTS_MAX_BYTES => return,
        Ok(_) => {}
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
        Err(_) => return,
    }
    if let Ok(mut file) = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&path)
    {
        let _ = writeln!(file, "{line}");
    }
}

/// Read the run's event log. A malformed line is skipped and counted —
/// one corrupt line must not hide the rest of the log.
pub fn read_events(root: &Path, run_id: &str) -> Result<(Vec<AgentEvent>, usize), AgentError> {
    if !valid_run_id(run_id) {
        return Err(invalid_run_id_error(run_id));
    }
    let path = events_path(root, run_id);
    let text = match read_registry_file(root, &path, RUN_EVENTS_MAX_BYTES, "event log") {
        Ok(text) => text,
        Err(RegistryReadError::Missing) => {
            return Err(AgentError::new(
                "run_log_missing",
                format!("no event log for run `{run_id}`"),
                "the run may predate event logging; use `agent status` for its record",
            ))
        }
        Err(RegistryReadError::Refused(reason)) => {
            return Err(AgentError::new(
                "run_log_unreadable",
                reason,
                "check the workspace .ai directory is a real directory holding regular files",
            ))
        }
    };
    let mut events = Vec::new();
    let mut skipped = 0usize;
    for line in text.lines() {
        if line.trim().is_empty() {
            continue;
        }
        // ADR-211: the byte cap alone still allows millions of
        // tiny lines; the count cap bounds the parsed vec.
        if events.len() + skipped >= RUN_EVENTS_MAX_COUNT {
            return Err(AgentError::new(
                "run_log_unreadable",
                format!(
                    "event log for run `{run_id}` carries over {RUN_EVENTS_MAX_COUNT} lines; refusing to load it"
                ),
                "the log is corrupt or was appended to by hand; inspect it outside Assembly",
            ));
        }
        match serde_json::from_str::<AgentEvent>(line) {
            // ADR-251: a duplicate-key line last-wins its
            // maps (a repeated model role swapped the
            // recorded model); it is malformed, skipped and
            // counted like any other corrupt line.
            // ADR-305: an incoherent slice receipt is corrupt
            // like a duplicate-key line: skipped and counted,
            // never aggregated into a cost or gate claim.
            // ADR-308: a foreign event (envelope or inner
            // identity naming another run) is corrupt the
            // same way, never aggregated into this run.
            // ADR-520/522: a ModelCall/Completion or
            // FallbackUsed/BudgetDowngrade event naming no
            // role or no model is corrupt the same way,
            // never aggregated into this run's usage, spend,
            // savings split, or sticky-switch detail.
            // ADR-524: a sticky switch stating the same
            // model on both sides is corrupt the same
            // way, never counted as a switch that moved
            // or persisted as its own replacement.
            // ADR-523: a Completion event whose totals do
            // not contain its cost is corrupt the same
            // way, never summed as measured spend beside
            // totals stating less.
            // ADR-526: a BudgetDowngrade event whose
            // stated trigger could never fire is corrupt
            // the same way, never counted as a budget
            // switch or persisted as a sticky fallback
            // for a role the budget never downgrades.
            // ADR-529: a CostExceeded event whose stated
            // trigger could never fire is corrupt the
            // same way, never counted as a cost-cap trip.
            // ADR-530: a one-shot repair event stating an
            // attempt other than the one, or no role, is
            // corrupt the same way, never counted as a
            // repair, recovery, or re-prompt.
            // ADR-531/578: a MeterShown event stating a
            // surface or snapshot no writer stamps is
            // corrupt the same way, never counted as a
            // coder line or floored into the digest.
            // ADR-532: a remaining repair-family event
            // stating a shape no writer leaves is
            // corrupt the same way, never counted as a
            // repair or extraction.
            // ADR-533: a step started for a blank or
            // padded role, or a cost-cap trip stating
            // no role, is corrupt the same way.
            // ADR-534: a transport retry budget event
            // whose stated trigger could never fire is
            // corrupt the same way, never certified as
            // a structured stop.
            // ADR-535: a context-budget event whose
            // stated trigger could never fire is
            // corrupt the same way, never certified as
            // a completion refused before sending.
            // ADR-536: a protocol-termination event
            // stating a shape no writer stamps is
            // corrupt the same way, never counted as
            // a protocol surrender.
            // ADR-537: a stagnation-break event
            // stating a round no writer takes is
            // corrupt the same way, never matched as
            // a recovery round taken.
            // ADR-538: a patch-applied event stating
            // a tier no writer stamps is corrupt the
            // same way, never counted as a write.
            // ADR-539: an orientation event stating
            // a round no writer spends is corrupt
            // the same way, never counted as a read
            // or graph query.
            // ADR-540: a gate-decision event stating
            // a decision no writer made is corrupt
            // the same way, never certified as a
            // baseline, selection, or verdict.
            // ADR-541: a plan event stating a step
            // no writer ran is corrupt the same way,
            // never certified as a plan step taken.
            // ADR-547: a control event stating a
            // control no writer took is corrupt the
            // same way, never counted as a scope
            // denial or a deadline warning.
            // ADR-548: a declared-structure event
            // stating a declaration no writer made
            // is corrupt the same way, never counted
            // as a declared slice spec.
            // ADR-549: a step event stating a step
            // no writer took is corrupt the same
            // way, never checkpointed or receipted
            // as an ending made.
            // ADR-550: a judgment event stating a
            // judgment no writer made is corrupt
            // the same way, never counted as a
            // finder dispatch or completion review.
            // ADR-551: a refused-wait event stating
            // a wait no writer took is corrupt the
            // same way, never certified as a
            // gateway-restart wait taken.
            // ADR-577: a ModelCall event stating a
            // wire attempt no writer sent is corrupt
            // the same way, never certified as usage
            // measured.
            // ADR-575/593: an event enveloped at a step
            // its writer never stamped is corrupt
            // the same way, never certified as the
            // step story it states.
            // ADR-579: a terminal event stating a
            // next action its ending never derived
            // is corrupt the same way, never
            // certified as the next move to take.
            // ADR-580: a resume or stale recovery
            // stating evidence no dead owner proved
            // is corrupt the same way, never counted
            // as a recovery taken.
            // ADR-597: a repair, switch, refusal, or
            // stop event stating no evidence is
            // corrupt the same way, never counted as
            // evidence its writer took.
            Ok(event)
                if !has_duplicate_keys(line)
                    && event_attribution_coherent(&event, run_id)
                    && event_role_model_naming_coherent(&event)
                    && event_switch_moves_coherent(&event)
                    && event_completion_totals_coherent(&event)
                    && event_downgrade_trigger_coherent(&event)
                    && event_cost_exceeded_trigger_coherent(&event)
                    && event_repair_attempt_coherent(&event)
                    && event_meter_surface_coherent(&event)
                    && event_repair_family_coherent(&event)
                    && event_step_role_coherent(&event)
                    && event_transport_budget_trigger_coherent(&event)
                    && event_context_budget_trigger_coherent(&event)
                    && event_protocol_termination_coherent(&event)
                    && event_stagnation_break_coherent(&event)
                    && event_patch_applied_coherent(&event)
                    && event_orientation_round_coherent(&event)
                    && event_gate_decision_coherent(&event)
                    && event_plan_step_coherent(&event)
                    && event_run_opening_coherent(&event)
                    && event_run_terminal_coherent(&event)
                    && event_control_coherent(&event)
                    && event_declared_structure_coherent(&event)
                    && event_step_coherent(&event)
                    && event_judgment_coherent(&event)
                    && event_connection_refused_wait_coherent(&event)
                    && event_envelope_step_coherent(&event)
                    && event_model_call_wire_coherent(&event)
                    && event_stated_detail_coherent(&event)
                    && !matches!(
                        &event.kind,
                        AgentEventKind::SliceReceipt { receipt }
                            if crate::receipt::validate_receipt_shape(receipt).is_err()
                    ) =>
            {
                events.push(event)
            }
            _ => skipped += 1,
        }
    }
    Ok((events, skipped))
}

/// Persist the session DAG snapshot for the run's latest checkpoint.
pub fn save_checkpoint_session(root: &Path, run_id: &str, session: &Session) -> Result<(), String> {
    if !valid_run_id(run_id) {
        return Err(invalid_run_id_error(run_id).to_string());
    }
    refuse_symlinked_registry_dirs(root, None)?;
    let dir = runs_dir(root);
    std::fs::create_dir_all(&dir).map_err(|e| format!("cannot create {}: {e}", dir.display()))?;
    refuse_symlinked_registry_dirs(root, None)?;
    let text = session.to_jsonl();
    if text.len() as u64 > RUN_SESSION_MAX_BYTES {
        return Err(format!(
            "session checkpoint is {} bytes, over the {RUN_SESSION_MAX_BYTES}-byte cap; refusing to persist a checkpoint the loader would refuse",
            text.len()
        ));
    }
    va_core::runtime::AtomicStateSync::write_atomic(&session_path(root, run_id), text.as_bytes())
        .map_err(|e| format!("cannot write run checkpoint: {e}"))
}

pub fn load_checkpoint_session(root: &Path, run_id: &str) -> Result<Session, AgentError> {
    if !valid_run_id(run_id) {
        return Err(invalid_run_id_error(run_id));
    }
    let path = session_path(root, run_id);
    let text = match read_registry_file(root, &path, RUN_SESSION_MAX_BYTES, "session checkpoint") {
        Ok(text) => text,
        Err(RegistryReadError::Missing) => {
            return Err(AgentError::new(
                "run_checkpoint_missing",
                format!("no session checkpoint for run `{run_id}`"),
                "the run never reached a checkpoint; start a fresh run instead",
            ))
        }
        Err(RegistryReadError::Refused(reason)) => {
            return Err(AgentError::new(
                "run_checkpoint_unreadable",
                reason,
                "check the workspace .ai directory is a real directory holding regular files",
            ))
        }
    };
    let session = Session::from_jsonl(&text).map_err(|e| {
        AgentError::new(
            "run_checkpoint_corrupt",
            format!("session checkpoint for run `{run_id}` is corrupt: {e}"),
            "the checkpoint cannot be restored; start a fresh run instead",
        )
    })?;
    // An empty file is a truncated checkpoint, not a usable
    // one (ADR-182): every real checkpoint holds at least
    // the task prompt node, and resuming from an empty
    // session silently drops the run's whole context while
    // reporting a resume. Integrity is verified inside
    // `Session::from_jsonl` for modern lines.
    if session.is_empty() {
        return Err(AgentError::new(
            "run_checkpoint_corrupt",
            format!(
                "session checkpoint for run `{run_id}` is empty; \
                 it was truncated and holds no trajectory to resume from"
            ),
            "the checkpoint cannot be restored; start a fresh run instead",
        ));
    }
    Ok(session)
}

/// Whether `agent resume <run-id>` could actually restore this run:
/// the checkpoint session file exists and parses. The record's
/// `checkpoints` vec alone cannot answer this — the session file is
/// written beside the record on every finished step, but that write
/// is best-effort (`let _ =`) and the file can be deleted or corrupted
/// afterwards while the record keeps listing the checkpoint; and the
/// reverse diverges too (a crash between the session write and the
/// record write, or the chat-mode success path that saves a session
/// without pushing a record checkpoint, leaves a session file the
/// record never lists). Resume never consults the vec — it loads the
/// file (`resume_agent_run`) — so this applies resume's own
/// predicate: the file must load (ADR-040).
pub fn has_usable_checkpoint(root: &Path, run_id: &str) -> bool {
    load_checkpoint_session(root, run_id).is_ok()
}

/// The one derivation every surface reads a run's next move from
/// (ADR-151): stop reason, budget kind, honest resumable
/// (resumable status AND a checkpoint session that loads,
/// ADR-040), the structured `next_action`, and its one-line
/// detail with the concrete command. The summary, the MCP
/// status/list rows, and `result_from_record` all call this so
/// they can never disagree — before ADR-151 only the summary
/// and the terminal event carried `next_action`, so a cold
/// agent reading a run result or a status row had to guess
/// where the next move lived.
pub fn derive_run_next_action(
    root: &Path,
    record: &RunRecord,
    now: u64,
) -> (StopReason, Option<BudgetKind>, bool, NextAction, String) {
    derive_run_next_action_with_status(root, record, now, record.effective_status(now))
}

/// [`derive_run_next_action`] with the effective status already
/// resolved by the caller — the summary's dead-lock-owner
/// override (ADR-103) reads interrupted where the bare record
/// still reads running, and its next action must follow the
/// status it reports.
fn derive_run_next_action_with_status(
    root: &Path,
    record: &RunRecord,
    now: u64,
    status: RunStatus,
) -> (StopReason, Option<BudgetKind>, bool, NextAction, String) {
    let (stop_reason, budget_kind) = record.terminal_stop_reason(now);
    let resumable = status.is_resumable() && has_usable_checkpoint(root, &record.run_id);
    let finished = status.is_terminal();
    // ADR-151 cold-drive: an interrupted run (process died, no
    // terminal stop recorded — stop_reason reads `other`) with a
    // checkpoint that loads has exactly one next move: resume.
    // Reading `inspect` there made a cold agent guess against
    // the summary's own open item ("resume to continue"). An
    // unclassified terminal error still reads inspect: the
    // status, not the stop reason, is what distinguishes them.
    if status == RunStatus::Interrupted && resumable {
        return (
            stop_reason,
            budget_kind,
            resumable,
            NextAction::Resume,
            format!(
                "run was interrupted (its process died) with a usable checkpoint — vibe-assembly-agent resume {}",
                record.run_id
            ),
        );
    }
    let next_action = NextAction::derive(stop_reason, budget_kind, resumable, finished);
    // ADR-170: an upstream death (gateway connection refused
    // mid-run, wave-83 eval sole failure — the check already
    // passed, the run still read as a bare abort) earns the
    // exact preflight + resume/fresh-run sequence instead of
    // "when the Router answers again" (how would a cold agent
    // know?) or "fix the cause, then start a fresh run" (which
    // invites redoing work already patched). The action value
    // is unchanged; only the detail stops forcing guesses.
    if finished && stop_reason == StopReason::UpstreamUnavailable {
        let detail = if resumable {
            format!(
                "upstream unavailable; preflight with `vibe-assembly-agent doctor --json` until its Router check passes, then vibe-assembly-agent resume {} — work already patched stays patched, do not start a fresh run",
                record.run_id
            )
        } else if record.patches > 0 {
            format!(
                "upstream unavailable; preflight with `vibe-assembly-agent doctor --json` until its Router check passes; this run cannot be resumed (no usable checkpoint), so inspect the work already patched (vibe-assembly-agent runs show {}) and verify it before starting a fresh run",
                record.run_id
            )
        } else {
            "upstream unavailable; preflight with `vibe-assembly-agent doctor --json` until its Router check passes, then start a fresh run — nothing was patched and this run cannot be resumed"
                .to_string()
        };
        return (stop_reason, budget_kind, resumable, next_action, detail);
    }
    let detail = next_action.detail(
        stop_reason,
        budget_kind,
        resumable,
        finished,
        &record.run_id,
    );
    (stop_reason, budget_kind, resumable, next_action, detail)
}

/// What `agent cancel` did.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CancelOutcome {
    /// The run is (presumably) alive: the marker is written and the run
    /// stops at its next step boundary / before its next completion.
    Requested,
    /// The run's process is presumed dead (stale heartbeat): the record
    /// was finalized as cancelled right away.
    FinalizedCancelled,
}

/// Request cancellation of a run. Terminal runs refuse with a clear
/// reason; a live run gets its marker; a stale (presumed dead) run is
/// finalized as cancelled on the spot.
pub fn request_cancel(root: &Path, run_id: &str) -> Result<CancelOutcome, AgentError> {
    let now = now_ms();
    let mut record = load_record(root, run_id)?;
    // The STORED status decides whether the run is terminal: a stale
    // Running record reads as Interrupted, but it is still a live run
    // as far as cancel is concerned — it gets finalized as cancelled
    // below instead of refusing.
    if record.status.is_terminal() {
        return Err(AgentError::new(
            "run_not_running",
            format!(
                "run `{run_id}` is already {} — nothing to cancel",
                record.status.as_str()
            ),
            "use `agent status` to inspect the run, or `agent resume` to continue a resumable one",
        ));
    }
    // ADR-103: a provably dead owner (record or workspace lock)
    // finalizes immediately, fresh heartbeat or not — cancel
    // must not write a marker no process will ever poll.
    let dead_owner = record
        .dead_owner_reason()
        .map(|reason| (record.owner_pid, reason))
        .or_else(|| dead_lock_owner_reason(root, run_id).map(|(pid, reason)| (Some(pid), reason)));
    if record.effective_status(now) == RunStatus::Interrupted || dead_owner.is_some() {
        record.status = RunStatus::Cancelled;
        record.finished_at_ms = Some(now);
        record.error = Some(match &dead_owner {
            Some((_, reason)) => format!("cancelled by operator (stale run recovered: {reason})"),
            None => "cancelled by operator (process presumed dead)".to_string(),
        });
        record.error_kind = Some("cancelled".to_string());
        save_record(root, &record).map_err(|e| {
            AgentError::new(
                "run_record_unreadable",
                format!("cannot write run record: {e}"),
                "check the workspace .ai directory is writable",
            )
        })?;
        if let Some((pid, reason)) = dead_owner {
            // The dead holder's lock goes with it, and the
            // recovery is structured in the event log.
            if read_run_lock(root).is_some_and(|info| info.run_id == run_id) {
                // Claim-verified removal (ADR-192): if a new
                // holder replaced the dead lock in between, its
                // file is not ours to delete.
                if let Ok(Some(contents)) = va_core::lock::read_lock_contents(&run_lock_path(root))
                {
                    va_core::lock::claim_lock_file_if_unchanged(&run_lock_path(root), &contents);
                }
            }
            append_event(
                root,
                run_id,
                &AgentEvent::new(
                    run_id,
                    record.current_step,
                    now.saturating_sub(record.started_at_ms),
                    AgentEventKind::StaleRunRecovered {
                        previous_owner_pid: pid,
                        detail: format!("cancel finalized a stale run: {reason}"),
                    },
                ),
            );
        }
        return Ok(CancelOutcome::FinalizedCancelled);
    }
    // ADR-218: the marker write must never follow a seeded
    // symlink out of the workspace. Registry dirs refuse
    // symlinks (ADR-211), an existing regular marker is
    // already a request, a symlink/non-regular marker
    // refuses with nothing written, and the create itself
    // is create-new so a dangling symlink (or a race) can
    // never be truncated/created through.
    refuse_symlinked_registry_dirs(root, None).map_err(|e| {
        AgentError::new(
            "cancel_marker_refused",
            format!("cannot write cancel marker: {e}"),
            "replace the symlinked .ai/agent_runs directory with a real directory inside the workspace, then retry cancel; nothing was written",
        )
    })?;
    let dir = runs_dir(root);
    std::fs::create_dir_all(&dir).map_err(|e| {
        AgentError::new(
            "run_record_unreadable",
            format!("cannot create {}: {e}", dir.display()),
            "check the workspace .ai directory is writable",
        )
    })?;
    let marker = cancel_path(root, run_id);
    let refused = |marker: &Path| {
        AgentError::new(
            "cancel_marker_refused",
            format!(
                "cancel marker {} is a symlink or not a regular file; refusing to write through it",
                marker.display()
            ),
            "remove the symlink/non-regular cancel marker and retry cancel; nothing was written",
        )
    };
    match std::fs::symlink_metadata(&marker) {
        Ok(meta) if meta.is_file() && !meta.file_type().is_symlink() => {
            return Ok(CancelOutcome::Requested);
        }
        Ok(_) => return Err(refused(&marker)),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
        Err(e) => {
            return Err(AgentError::new(
                "run_record_unreadable",
                format!("cannot stat cancel marker {}: {e}", marker.display()),
                "check the workspace .ai directory is writable",
            ));
        }
    }
    use std::io::Write as _;
    match std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&marker)
    {
        Ok(mut file) => {
            file.write_all(b"cancel").map_err(|e| {
                AgentError::new(
                    "run_record_unreadable",
                    format!("cannot write cancel marker: {e}"),
                    "check the workspace .ai directory is writable",
                )
            })?;
        }
        // Lost a race: a regular marker now counts as the
        // request; anything else is the seeded shape above.
        Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
            if !cancel_marker_present(&marker) {
                return Err(refused(&marker));
            }
        }
        Err(e) => {
            return Err(AgentError::new(
                "run_record_unreadable",
                format!("cannot write cancel marker: {e}"),
                "check the workspace .ai directory is writable",
            ));
        }
    }
    Ok(CancelOutcome::Requested)
}

/// Why an operator is steering an active run (ADR-619). The run
/// identity is the stable `run_id`; a steering message has its
/// own idempotency id and is never a model call id.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SteerKind {
    FollowUp,
    Clarification,
}

impl SteerKind {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::FollowUp => "follow_up",
            Self::Clarification => "clarification",
        }
    }
    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "follow_up" => Some(Self::FollowUp),
            "clarification" => Some(Self::Clarification),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SteerMessage {
    pub seq: u64,
    pub message_id: String,
    pub kind: SteerKind,
    pub message: String,
    pub queued_at_ms: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SteerOutcome {
    pub message: SteerMessage,
    pub duplicate: bool,
    pub pending: usize,
}

pub const STEER_MESSAGE_MAX_BYTES: usize = 4_096;
pub const STEER_INBOX_MAX_MESSAGES: usize = 64;
pub const STEER_INBOX_MAX_BYTES: u64 = 256 * 1024;

fn steer_error(code: &'static str, message: String, fix: &'static str) -> AgentError {
    AgentError::new(code, message, fix)
}

pub fn read_steer_messages(root: &Path, run_id: &str) -> Result<Vec<SteerMessage>, AgentError> {
    if !valid_run_id(run_id) {
        return Err(invalid_run_id_error(run_id));
    }
    let path = steer_path(root, run_id);
    let raw = match read_registry_file(root, &path, STEER_INBOX_MAX_BYTES, "steer inbox") {
        Ok(raw) => raw,
        Err(RegistryReadError::Missing) => return Ok(Vec::new()),
        Err(RegistryReadError::Refused(reason)) => {
            return Err(steer_error(
                "steer_inbox_unreadable",
                reason,
                "replace the steer inbox with a regular file inside .ai/agent_runs, or remove it and queue the message again; nothing was applied",
            ))
        }
    };
    let mut messages = Vec::new();
    for (index, line) in raw.lines().enumerate() {
        if line.trim().is_empty() || has_duplicate_keys(line) {
            return Err(steer_error(
                "steer_inbox_invalid",
                format!(
                    "steer inbox line {} is blank or has duplicate keys",
                    index + 1
                ),
                "remove the malformed steer inbox and queue the message again; nothing was applied",
            ));
        }
        let value: serde_json::Value = serde_json::from_str(line).map_err(|e| {
            steer_error(
                "steer_inbox_invalid",
                format!("steer inbox line {} is not valid JSON: {e}", index + 1),
                "remove the malformed steer inbox and queue the message again; nothing was applied",
            )
        })?;
        let keys: std::collections::BTreeSet<&str> = value
            .as_object()
            .map(|object| object.keys().map(String::as_str).collect())
            .unwrap_or_default();
        if keys
            != ["kind", "message", "message_id", "queued_at_ms", "seq"]
                .into_iter()
                .collect()
        {
            return Err(steer_error(
                "steer_inbox_invalid",
                format!("steer inbox line {} does not state exactly seq/message_id/kind/message/queued_at_ms", index + 1),
                "remove the malformed steer inbox and queue the message again; nothing was applied",
            ));
        }
        let message: SteerMessage = serde_json::from_value(value).map_err(|e| {
            steer_error(
                "steer_inbox_invalid",
                format!("steer inbox line {} has an invalid shape: {e}", index + 1),
                "remove the malformed steer inbox and queue the message again; nothing was applied",
            )
        })?;
        if message.seq != index as u64 + 1
            || !valid_run_id(&message.message_id)
            || message.message.trim().is_empty()
            || message.message.len() > STEER_MESSAGE_MAX_BYTES
            || messages
                .iter()
                .any(|prior: &SteerMessage| prior.message_id == message.message_id)
        {
            return Err(steer_error(
                "steer_inbox_invalid",
                format!(
                    "steer inbox line {} breaks sequence, id, or message bounds",
                    index + 1
                ),
                "remove the malformed steer inbox and queue the message again; nothing was applied",
            ));
        }
        messages.push(message);
        if messages.len() > STEER_INBOX_MAX_MESSAGES {
            return Err(steer_error(
                "steer_inbox_invalid",
                format!("steer inbox states more than {STEER_INBOX_MAX_MESSAGES} messages"),
                "let the run reach a step boundary or cancel it before steering again; nothing was applied",
            ));
        }
    }
    Ok(messages)
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SteerStatus {
    pub queued: usize,
    pub pending: Option<usize>,
    pub error: Option<String>,
}

fn applied_steer_ids(session: &Session) -> std::collections::BTreeSet<String> {
    session
        .nodes()
        .filter_map(|node| match &node.kind {
            NodeKind::Thought { text } => text
                .lines()
                .next()
                .and_then(|line| line.strip_prefix("[operator steer id="))
                .and_then(|rest| rest.split_whitespace().next())
                .map(str::to_string),
            _ => None,
        })
        .collect()
}

fn pending_steer_count(root: &Path, run_id: &str, messages: &[SteerMessage]) -> usize {
    let applied = load_checkpoint_session(root, run_id)
        .map(|session| applied_steer_ids(&session))
        .unwrap_or_default();
    messages
        .iter()
        .filter(|message| !applied.contains(&message.message_id))
        .count()
}

/// Steering state for status surfaces. `pending` is `None`
/// when the inbox itself cannot be read; the error is stated
/// instead of inventing a zero.
pub fn steer_status(root: &Path, run_id: &str) -> SteerStatus {
    match read_steer_messages(root, run_id) {
        Ok(messages) => SteerStatus {
            queued: messages.len(),
            pending: Some(pending_steer_count(root, run_id, &messages)),
            error: None,
        },
        Err(error) => SteerStatus {
            queued: 0,
            pending: None,
            error: Some(format!("{}: {}", error.code, error.message)),
        },
    }
}

/// Queue one follow-up or clarification answer for an active run.
/// The same caller-supplied `message_id` is idempotent: a retry
/// returns the original sequence and appends nothing.
pub fn queue_steer(
    root: &Path,
    run_id: &str,
    kind: SteerKind,
    message: &str,
    message_id: Option<&str>,
) -> Result<SteerOutcome, AgentError> {
    let record = load_record(root, run_id)?;
    let now = now_ms();
    if record.status.is_terminal()
        || record.effective_status(now) == RunStatus::Interrupted
        || record.dead_owner_reason().is_some()
    {
        return Err(steer_error(
            "run_not_running",
            format!(
                "run `{run_id}` is {} and cannot receive steering",
                record.effective_status(now).as_str()
            ),
            "inspect it with `agent status`; resume a resumable run first, then steer the resumed run",
        ));
    }
    if record.mode == "chat" {
        return Err(steer_error(
            "steer_not_supported_for_chat",
            format!(
                "run `{run_id}` is a single read-only chat ask and has no step boundary where steering can apply"
            ),
            "wait for the chat answer, then start a new chat or code run with the follow-up; nothing was queued",
        ));
    }
    let message = message.trim();
    if message.is_empty() {
        return Err(steer_error(
            "steer_message_empty",
            "steer message is empty".to_string(),
            "state one bounded follow-up or clarification answer and retry; nothing was queued",
        ));
    }
    if message.len() > STEER_MESSAGE_MAX_BYTES {
        return Err(steer_error(
            "steer_message_too_large",
            format!(
                "steer message is {} bytes, above the {STEER_MESSAGE_MAX_BYTES}-byte bound",
                message.len()
            ),
            "shorten the follow-up or clarification answer and retry; nothing was queued",
        ));
    }
    if message
        .chars()
        .any(|c| c.is_control() && !matches!(c, '\n' | '\t'))
    {
        return Err(steer_error(
            "steer_message_control_character",
            "steer message contains control characters".to_string(),
            "remove control characters and retry; nothing was queued",
        ));
    }
    if let Some(id) = message_id {
        if !valid_run_id(id) {
            return Err(steer_error(
                "invalid_steer_message_id",
                format!("invalid steer message id `{id}`"),
                "pass a message id of 1..=80 letters, digits, `-` or `_`, or omit it; nothing was queued",
            ));
        }
    }
    refuse_symlinked_registry_dirs(root, None).map_err(|e| {
        steer_error(
            "steer_inbox_unreadable",
            e,
            "replace the symlinked .ai/agent_runs directory with a real directory inside the workspace, then retry; nothing was queued",
        )
    })?;
    let dir = runs_dir(root);
    std::fs::create_dir_all(&dir).map_err(|e| {
        steer_error(
            "steer_inbox_unreadable",
            format!("cannot create {}: {e}", dir.display()),
            "check the workspace .ai directory is writable; nothing was queued",
        )
    })?;
    let lock_path = dir.join(format!("{run_id}.steer.lock"));
    let mut token = None;
    for _ in 0..100 {
        match va_core::lock::publish_lock_file(
            &lock_path,
            &serde_json::json!({"pid": std::process::id(), "holder": "steer", "acquired_at": now.to_string()}),
        ) {
            Ok(value) => {
                token = Some(value);
                break;
            }
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                std::thread::sleep(std::time::Duration::from_millis(10));
            }
            Err(e) => {
                return Err(steer_error(
                    "steer_inbox_unreadable",
                    format!("cannot lock steer inbox: {e}"),
                    "retry steering; nothing was queued",
                ))
            }
        }
    }
    let Some(token) = token else {
        return Err(steer_error(
            "steer_inbox_busy",
            format!("steer inbox for run `{run_id}` stayed locked"),
            "retry steering; nothing was queued",
        ));
    };
    let result = (|| {
        let mut messages = read_steer_messages(root, run_id)?;
        if let Some(id) = message_id {
            if let Some(existing) = messages.iter().find(|item| item.message_id == id) {
                if existing.kind != kind || existing.message != message {
                    return Err(steer_error(
                        "steer_message_id_conflict",
                        format!("steer message id `{id}` already names a different message"),
                        "retry with a new message id; the original queued message is unchanged",
                    ));
                }
                return Ok(SteerOutcome {
                    message: existing.clone(),
                    duplicate: true,
                    pending: pending_steer_count(root, run_id, &messages),
                });
            }
        }
        if messages.len() >= STEER_INBOX_MAX_MESSAGES {
            return Err(steer_error(
                "steer_inbox_full",
                format!("steer inbox already holds {STEER_INBOX_MAX_MESSAGES} messages"),
                "let the run reach a step boundary or cancel it before steering again; nothing was queued",
            ));
        }
        let seq = messages.len() as u64 + 1;
        let queued = SteerMessage {
            seq,
            message_id: message_id
                .map(str::to_string)
                .unwrap_or_else(|| format!("steer-{now}-{}-{seq}", std::process::id())),
            kind,
            message: message.to_string(),
            queued_at_ms: now,
        };
        let path = steer_path(root, run_id);
        if let Ok(meta) = std::fs::symlink_metadata(&path) {
            if meta.file_type().is_symlink() || !meta.is_file() {
                return Err(steer_error(
                    "steer_inbox_unreadable",
                    format!(
                        "steer inbox {} is a symlink or not a regular file",
                        path.display()
                    ),
                    "remove it and retry steering; nothing was queued",
                ));
            }
        }
        use std::io::Write as _;
        let mut options = std::fs::OpenOptions::new();
        options.create(true).append(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            options.mode(0o600);
        }
        let mut file = options.open(&path).map_err(|e| {
            steer_error(
                "steer_inbox_unreadable",
                format!("cannot append steer inbox: {e}"),
                "check the workspace .ai directory is writable; nothing was queued",
            )
        })?;
        writeln!(file, "{}", serde_json::to_string(&queued).unwrap()).map_err(|e| {
            steer_error(
                "steer_inbox_unreadable",
                format!("cannot append steer inbox: {e}"),
                "check the workspace .ai directory is writable; nothing was queued",
            )
        })?;
        file.sync_all().map_err(|e| {
            steer_error(
                "steer_inbox_unreadable",
                format!("cannot sync steer inbox: {e}"),
                "retry steering with the same message id; it is idempotent",
            )
        })?;
        messages.push(queued.clone());
        Ok(SteerOutcome {
            message: queued,
            duplicate: false,
            pending: pending_steer_count(root, run_id, &messages),
        })
    })();
    va_core::lock::release_lock_file(&lock_path, &token);
    result
}

/// One active agent run per workspace (ADR-026).
///
/// The engine and the planner share mutable workspace state (`.ai/`
/// session, the working tree), so two agent runs in the same workspace
/// must never execute at once: the second run fails closed with
/// `workspace_busy` instead of silently corrupting the first run's
/// state. The lock is a file under `.ai/agent_runs/` holding the
/// holder's pid, run id, and a heartbeat; a lock whose heartbeat is
/// older than [`RUN_STALE_MS`] — or whose pid is dead — is stolen by
/// the next acquirer, so a crashed run never blocks the workspace
/// forever. This is the same 10-minute staleness rule the run registry
/// uses to read a stale `running` record as `interrupted`.
///
/// The lock deliberately covers agent runs only: read-only commands
/// (`status`, `logs`, `runs`, `doctor`, `models`, `recommend`) never
/// take it, and `cancel` never takes it either (it must work while a
/// run holds the lock). A plan holds the lock only while a model step
/// executes — a plan paused at an external step releases it, so a plan
/// awaiting its caller for hours does not block the workspace.
pub const RUN_LOCK_FILE: &str = ".lock";

/// Who holds the workspace run lock, as read from the lock file.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RunLockInfo {
    pub pid: u32,
    pub run_id: String,
    pub holder: String,
    pub acquired_at_ms: u64,
    pub heartbeat_ms: u64,
    /// Holder process start time (ADR-103), so a reused pid is
    /// not mistaken for the live holder. Absent in old locks.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub proc_started_at_ms: Option<u64>,
    /// Ownership token of the publishing guard (ADR-192).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub owner_token: Option<String>,
}

/// The lock file path for the workspace run lock.
pub fn run_lock_path(root: &Path) -> PathBuf {
    runs_dir(root).join(RUN_LOCK_FILE)
}

/// The lock file path for one plan (`<plan_id>.lock`).
pub fn plan_lock_path(root: &Path, plan_id: &str) -> PathBuf {
    runs_dir(root).join(format!("{plan_id}.lock"))
}

/// Read the workspace run lock, if any. Returns `None` when the
/// file is absent or malformed — readers that only report state
/// treat a malformed lock as no readable holder, while
/// acquisition (the arbiter) distinguishes malformed from
/// absent and refuses instead of stealing it (ADR-192).
pub fn read_run_lock(root: &Path) -> Option<RunLockInfo> {
    // ADR-211: a symlinked registry's lock is outside state,
    // not a holder to report.
    if refuse_symlinked_registry_dirs(root, None).is_err() {
        return None;
    }
    let contents = va_core::lock::read_lock_contents(&run_lock_path(root))
        .ok()
        .flatten()?;
    parse_run_lock(&contents).ok()
}

/// Parse and validate a run-lock payload: plausible pid, valid
/// run id, bounded control-free holder. A payload this build
/// would never write is malformed, not a holder to report.
fn parse_run_lock(contents: &str) -> Result<RunLockInfo, String> {
    let info: RunLockInfo = serde_json::from_str(contents)
        .map_err(|e| format!("lock payload is not a valid run lock: {e}"))?;
    if !va_core::lock::pid_is_plausible(info.pid) {
        return Err(format!(
            "lock payload pid {} is not a plausible pid",
            info.pid
        ));
    }
    if !valid_run_id(&info.run_id) {
        return Err("lock payload run_id is invalid".to_string());
    }
    if info.holder.trim().is_empty()
        || info.holder.chars().count() > 128
        || info.holder.chars().any(|c| c.is_control())
    {
        return Err("lock payload holder is blank or carries control characters".to_string());
    }
    Ok(info)
}

/// A held lock file. Dropping it releases the lock — only the
/// exact lock this guard published (owner-token verified,
/// ADR-192), never a replacement holder's file. Callers that
/// want to keep the lock must keep the guard alive.
#[derive(Debug)]
pub struct FileLockGuard {
    path: PathBuf,
    owner_token: String,
    active: bool,
}

impl FileLockGuard {
    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn release(mut self) {
        if self.active {
            va_core::lock::release_lock_file(&self.path, &self.owner_token);
            self.active = false;
        }
    }
}

impl Drop for FileLockGuard {
    fn drop(&mut self) {
        if self.active {
            va_core::lock::release_lock_file(&self.path, &self.owner_token);
            self.active = false;
        }
    }
}

/// Refresh a lock file's heartbeat (best-effort: a failed touch
/// never fails the run — staleness is only consulted by the
/// next acquirer). Only the lock naming `run_id` and this
/// process is touched: a run whose lock was stolen as stale
/// must not extend the replacement holder's heartbeat or
/// rewrite its payload (ADR-192).
pub fn touch_lock_file(path: &Path, run_id: &str) {
    let Ok(Some(contents)) = va_core::lock::read_lock_contents(path) else {
        return;
    };
    let Ok(mut value) = serde_json::from_str::<serde_json::Value>(&contents) else {
        return;
    };
    // ADR-256: this Value read bypasses parse_run_lock, so a
    // lock naming a victim first and this run second read as
    // ours and the rewrite collapsed it. Ambiguous is not ours.
    if crate::envelope::has_duplicate_keys(&contents) {
        return;
    }
    let ours = value.get("run_id").and_then(|v| v.as_str()) == Some(run_id)
        && value.get("pid").and_then(|v| v.as_u64()) == Some(std::process::id() as u64);
    if !ours {
        return;
    }
    value["heartbeat_ms"] = serde_json::json!(now_ms());
    let _ = va_core::runtime::AtomicStateSync::write_atomic(path, value.to_string().as_bytes());
}

/// Whether a lock file's holder is dead: heartbeat older than
/// [`RUN_STALE_MS`], or the pid no longer exists (a crashed holder
/// leaves a fresh heartbeat behind).
fn lock_is_stale(info: &RunLockInfo, now: u64) -> bool {
    now.saturating_sub(info.heartbeat_ms) > RUN_STALE_MS
        || va_core::lock::owner_is_dead(info.pid, info.proc_started_at_ms)
}

/// Why a run whose record carries no (or a live) owner is still
/// provably ownerless (ADR-103): the workspace lock names this
/// run and its holder is dead. Covers records written before
/// owner fields existed — the wave-19 dogfood shape, where the
/// `.lock` knew the pid but resume/cancel never consulted it.
pub fn dead_lock_owner_reason(root: &Path, run_id: &str) -> Option<(u32, String)> {
    let info = read_run_lock(root)?;
    if info.run_id != run_id {
        return None;
    }
    if va_core::lock::owner_is_dead(info.pid, info.proc_started_at_ms) {
        Some((
            info.pid,
            format!(
                "workspace lock holder process {} for run `{run_id}` is dead{}; the run was killed or crashed without a terminal state",
                info.pid,
                if va_core::lock::is_pid_alive(info.pid) {
                    " or its pid was reused"
                } else {
                    ""
                }
            ),
        ))
    } else {
        None
    }
}

/// Acquire a lock file at `path`, waiting up to `wait_ms` for a live
/// holder to release it (polling every 250 ms). A stale holder is
/// claimed on the spot (rename-verified, ADR-192). A malformed
/// lock is never stolen: it waits out the budget like a live
/// holder, then refuses naming the removal fix — the old
/// steal-on-unreadable raced the create-then-write window and
/// could hand one lock to two runs. A live holder past the wait
/// budget refuses with a structured `workspace_busy` /
/// `plan_busy` error naming the holder.
fn acquire_lock_file(
    root: &Path,
    path: &Path,
    run_id: &str,
    holder: &str,
    wait_ms: u64,
    busy_code: &'static str,
    busy_fix: &dyn Fn(&str) -> String,
) -> Result<FileLockGuard, AgentError> {
    let runs = runs_dir(root);
    // ADR-211: `.ai` itself held to the same rule as the
    // registry below it.
    refuse_symlinked_registry_dirs(root, None).map_err(|reason| {
        AgentError::new(
            "run_record_unreadable",
            reason,
            "check the workspace .ai directory is a real directory",
        )
    })?;
    std::fs::create_dir_all(&runs).map_err(|e| {
        AgentError::new(
            "run_record_unreadable",
            format!("cannot create run registry {}: {e}", runs.display()),
            "check the workspace .ai directory is writable",
        )
    })?;
    let waited_start = std::time::Instant::now();
    loop {
        let now = now_ms();
        let payload = serde_json::json!({
            "pid": std::process::id(),
            "run_id": run_id,
            "holder": holder,
            "acquired_at_ms": now,
            "heartbeat_ms": now,
            "proc_started_at_ms": va_core::lock::process_start_ms(std::process::id()),
        });
        match va_core::lock::publish_lock_file(path, &payload) {
            Ok(owner_token) => {
                return Ok(FileLockGuard {
                    path: path.to_path_buf(),
                    owner_token,
                    active: true,
                });
            }
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                let contents = va_core::lock::read_lock_contents(path);
                let parsed = match &contents {
                    Ok(Some(text)) => Some(parse_run_lock(text)),
                    Ok(None) => None,
                    Err(reason) => Some(Err(reason.clone())),
                };
                match parsed {
                    // Vanished between publish and read: retry.
                    None => continue,
                    Some(Ok(info)) if lock_is_stale(&info, now_ms()) => {
                        let claimed = contents
                            .as_ref()
                            .ok()
                            .and_then(|c| c.as_deref())
                            .is_some_and(|text| {
                                va_core::lock::claim_lock_file_if_unchanged(path, text)
                            });
                        if claimed {
                            continue;
                        }
                        // Changed under us: re-read on the next
                        // pass, bounded by the wait budget below.
                        if waited_start.elapsed().as_millis() as u64 >= wait_ms {
                            return Err(AgentError::new(
                                busy_code,
                                format!(
                                    "workspace lock {} changed while recovering a stale holder; retry",
                                    path.display()
                                ),
                                busy_fix(run_id),
                            ));
                        }
                        std::thread::sleep(std::time::Duration::from_millis(50));
                    }
                    Some(Ok(info)) => {
                        let waited = waited_start.elapsed().as_millis() as u64;
                        if waited >= wait_ms {
                            let age = now_ms().saturating_sub(info.acquired_at_ms);
                            return Err(AgentError::new(
                                busy_code,
                                format!(
                                    "workspace already has an active agent run `{}` (holder pid {}, running {} ms)",
                                    info.run_id, info.pid, age
                                ),
                                busy_fix(&info.run_id),
                            ));
                        }
                        let remaining = wait_ms - waited;
                        std::thread::sleep(std::time::Duration::from_millis(remaining.min(250)));
                    }
                    Some(Err(reason)) => {
                        let waited = waited_start.elapsed().as_millis() as u64;
                        if waited >= wait_ms {
                            return Err(AgentError::new(
                                busy_code,
                                format!(
                                    "workspace lock {} is malformed ({reason}); it is never stolen automatically",
                                    path.display()
                                ),
                                format!(
                                    "if no agent run is active, remove {} and retry",
                                    path.display()
                                ),
                            ));
                        }
                        let remaining = wait_ms - waited;
                        std::thread::sleep(std::time::Duration::from_millis(remaining.min(250)));
                    }
                }
            }
            Err(e) => {
                return Err(AgentError::new(
                    "run_record_unreadable",
                    format!("cannot create lock file {}: {e}", path.display()),
                    "check the workspace .ai directory is writable",
                ));
            }
        }
    }
}

/// Acquire the workspace run lock for one agent run. `wait_ms` bounds
/// how long a second run waits for a live holder before refusing with
/// `workspace_busy` (0 = refuse at once).
pub fn acquire_run_lock(
    root: &Path,
    run_id: &str,
    wait_ms: u64,
) -> Result<FileLockGuard, AgentError> {
    let path = run_lock_path(root);
    acquire_lock_file(
        root,
        &path,
        run_id,
        "agent-run",
        wait_ms,
        "workspace_busy",
        &|id| {
            format!(
            "wait for it to finish (`agent status {id}`), retry with --wait-ms, or `agent cancel {id}`"
        )
        },
    )
}

/// Acquire one plan's lock for the duration of a plan command. No
/// waiting: a second plan command on the same plan refuses at once with
/// `plan_busy`.
pub fn acquire_plan_lock(root: &Path, plan_id: &str) -> Result<FileLockGuard, AgentError> {
    // ADR-179: the lock file is written before `load_plan` runs, so
    // the id is validated here too — a traversal plan id must not
    // write a lock outside the registry.
    if !valid_run_id(plan_id) {
        return Err(invalid_plan_id_error(plan_id));
    }
    let path = plan_lock_path(root, plan_id);
    acquire_lock_file(root, &path, plan_id, "plan", 0, "plan_busy", &|id| {
        format!("wait for the in-flight plan command to finish, then retry (`agent plan-status {id}` to inspect it)")
    })
}

/// A run's compact digest (ADR-026): what happened, what failed, what
/// is left open. Derived from the run record and the event log — never
/// invented; a run with no event log says so.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RunSummary {
    pub run_id: String,
    pub status: String,
    /// One-line headline, e.g. `run run-abc — ok (code, 14 steps, 420 µ$)`.
    pub headline: String,
    /// The digest as short lines (at most 20).
    pub lines: Vec<String>,
    pub steps: u32,
    pub patches: u32,
    pub verifications: u32,
    pub judge_rejections: u32,
    pub cost_micros: u64,
    pub cost_by_role: BTreeMap<String, u64>,
    pub models_used: BTreeMap<String, String>,
    pub files_touched: Vec<String>,
    pub fallbacks_used: u32,
    /// Human detail for the fallbacks used (at most 3).
    pub fallback_detail: Vec<String>,
    pub scope_denials: u32,
    pub cost_exceeded_events: u32,
    pub error: Option<String>,
    pub error_kind: Option<String>,
    /// Why the run stopped, structured (ADR-061) — the field an
    /// outer agent switches on to decide resume-vs-stop.
    /// `#[serde(default)]` so summaries serialized before
    /// ADR-061 still parse, reading as `other`.
    #[serde(default)]
    pub stop_reason: StopReason,
    /// Which budget fired when `stop_reason` is
    /// `budget_exhausted` (`cost` / `deadline` / `steps`);
    /// absent otherwise.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub budget_kind: Option<BudgetKind>,
    /// The deterministic failure category (ADR-157): the exact
    /// persisted label, else the coarse stop-reason mapping for
    /// a pre-ADR-157 record. Absent on a completed or
    /// still-running run — a failure aggregate filters on this
    /// field, never on error text.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub failure_category: Option<FailureCategory>,
    /// What is left open, as actionable items (empty means finished).
    pub open_items: Vec<String>,
    /// True only when the run can actually be resumed: a resumable
    /// status AND a checkpoint session file that loads (ADR-040). A
    /// run that died before its first checkpoint has a resumable
    /// status but nothing to resume from.
    pub resumable: bool,
    /// What to do next with this run, structured (ADR-072) —
    /// derived from `stop_reason` / `budget_kind` / `resumable` by
    /// a typed match, so an outer agent switches on it instead of
    /// parsing `open_items` prose. `#[serde(default)]` so
    /// summaries serialized before ADR-072 still parse, reading as
    /// `inspect` (never an invented resume or completion).
    #[serde(default)]
    pub next_action: NextAction,
    /// One-line human detail for `next_action`, naming the
    /// concrete command (with the run id) where one exists.
    /// Empty in summaries serialized before ADR-072.
    #[serde(default)]
    pub next_action_detail: String,
    pub events_seen: usize,
    pub events_skipped: usize,
    /// Wall-clock run time from the record, in milliseconds.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub duration_ms: u64,
    /// How many times this run has been resumed (record counter, one
    /// per real resume — see ADR-038).
    #[serde(default, skip_serializing_if = "is_zero")]
    pub resumes: u32,
    /// JSON-repair re-prompts, counted from the event log.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub json_repairs: u32,
    /// Tolerant envelope extractions (ADR-092), counted from
    /// the event log.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub json_extractions: u32,
    /// Truncation-recovery re-prompts (ADR-069), counted from the
    /// event log.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub truncation_recoveries: u32,
    /// Empty-action re-prompts, counted from the event log.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub empty_actions: u32,
    /// Protocol-termination replies (ADR-140: empty content,
    /// reasoning only, no envelope, empty plan, repeated empty
    /// action), counted from the event log.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub protocol_terminations: u32,
    /// Malformed-read re-prompts (ADR-051), counted from the event
    /// log.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub malformed_reads: u32,
    /// Code-read rounds, counted from the event log.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub code_reads: u32,
    /// Graph-query orientation rounds (ADR-096), counted from
    /// the event log. The cheaper alternative to code reads.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub graph_queries: u32,
    /// Duplicate orientation requests served from cache without
    /// a budget charge (ADR-102), counted from the event log.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub duplicate_orientation: u32,
    /// Finder dispatches (ADR-146), counted from the event log:
    /// dispatches, locations verified against the workspace,
    /// claims dropped by verification.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub finder_dispatches: u32,
    #[serde(default, skip_serializing_if = "is_zero")]
    pub finder_verified: u32,
    #[serde(default, skip_serializing_if = "is_zero")]
    pub finder_dropped: u32,
    /// Slice specs the Boss explicitly declared (ADR-147),
    /// counted from the event log, and how many carried a
    /// non-standard retry policy.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub slice_specs_declared: u32,
    #[serde(default, skip_serializing_if = "is_zero")]
    pub slice_specs_nonstandard_retry: u32,
    /// Run-meter lines shown (ADR-148), counted from the
    /// event log per surface: Boss replans and escalation
    /// rounds (full decision meter) and coder permission
    /// lines (remaining budget only).
    #[serde(default, skip_serializing_if = "is_zero")]
    pub meter_boss_lines: u32,
    #[serde(default, skip_serializing_if = "is_zero")]
    pub meter_escalation_lines: u32,
    #[serde(default, skip_serializing_if = "is_zero")]
    pub meter_coder_lines: u32,
    /// Stale-running recoveries (ADR-103), counted from the log.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub stale_recoveries: u32,
    /// Last gate-baseline decision (ADR-118), e.g. `captured:
    /// ran ... before the first patch in 1234 ms; 7
    /// pre-existing failing test(s) excluded ...`. Empty when
    /// no segment stated one (pre-ADR-118 runs, refusals
    /// before the engine started).
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub gate_baseline: String,
    /// Baseline failing tests later observed no longer
    /// failing (ADR-118), from `GateBaselineUpdate` events.
    #[serde(default, skip_serializing_if = "is_empty_vec")]
    pub baseline_fixed_tests: Vec<String>,
    /// Last graph test-selection decision (ADR-099), e.g.
    /// `selected 3 of 40 tests first; full suite still runs
    /// before review`. Empty when no gate selection happened.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub test_selection: String,
    /// Deadline-reserve trips, counted from the event log.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub deadline_warnings: u32,
    /// Boss completion reviews (ADR-050), counted from the event log.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub completion_reviews: u32,
    /// Budget downgrades (ADR-064), counted from the event log.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub budget_downgrades: u32,
    /// Human detail for the budget downgrades (at most 3).
    #[serde(default, skip_serializing_if = "is_empty_vec")]
    pub budget_downgrade_detail: Vec<String>,
    /// Wire attempts sent, total (ADR-111). `None` = unknown:
    /// neither the record nor the event log recorded usage
    /// (pre-ADR-111 runs). Never invented as zero.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_calls: Option<u64>,
    /// Prompt bytes sent (system + user), total (ADR-111).
    /// Same unknown rule as `model_calls`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt_bytes: Option<u64>,
    /// Completion bytes received, total (ADR-111). Same
    /// unknown rule as `model_calls`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub completion_bytes: Option<u64>,
    /// Per-role usage incl. latency total/max (ADR-111).
    /// `None` = unknown, as above; `Some` empty = recorded
    /// zero wire attempts.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub usage_by_role: Option<BTreeMap<String, RolePromptUsage>>,
    /// Per-slice receipts (ADR-143), in step order, from the
    /// event log. Empty for runs recorded before receipts
    /// existed — cost honesty then derives from the
    /// ModelCall/Completion events, stated in `lines`.
    #[serde(default, skip_serializing_if = "is_empty_vec")]
    pub slice_receipts: Vec<SliceReceipt>,
    /// How much of the run's cost is known (ADR-143).
    /// `unknown` is never rendered as $0.
    #[serde(default)]
    pub cost_state: CostState,
    /// Priced-attempt sum; `None` when nothing was priced.
    /// With `cost_state: partial` this is a floor.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub measured_cost_micros: Option<u64>,
    /// Wire attempts sent with no cost reported; `None` when
    /// the count itself is unrecorded (pre-ADR-111 log).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unknown_cost_calls: Option<u64>,
    /// Quota/rate-limit signals stated during the run
    /// (ADR-143), deduplicated per model+kind. Rotation is
    /// the Router's job; this is Assembly surfacing the
    /// signal honestly.
    #[serde(default, skip_serializing_if = "is_empty_vec")]
    pub quota_signals: Vec<QuotaSignal>,
    /// Wire attempts after the last receipt (ADR-143): a
    /// segment that died before its slice could receipt.
    /// Stated, never silently folded into the receipts.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub unreceipted_calls: u64,
    /// Boss/coder measured byte split + savings estimate
    /// (ADR-193). `None` when usage is unknown: no split and
    /// no invented savings for a run that recorded neither.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub savings: Option<SavingsEstimate>,
    /// Non-Boss roles running the exact Boss model (ADR-193):
    /// the saving mechanism is minimal for those seats.
    #[serde(default, skip_serializing_if = "is_empty_vec")]
    pub same_model_roles: Vec<String>,
}

/// `skip_serializing_if` for the new summary counters: a zero count
/// is omitted, so MCP output for a run without repairs, reads, or
/// resumes is byte-identical to before (ADR-038 did the same for
/// `auto_resume_attempts`). `#[serde(default)]` on the same fields
/// lets old serialized summaries still parse.
fn is_zero<T: Default + PartialEq>(n: &T) -> bool {
    *n == T::default()
}

/// `skip_serializing_if` for additive detail lists: an empty list is
/// omitted, so a summary with nothing to detail is byte-identical
/// to before the field existed.
fn is_empty_vec<T>(v: &[T]) -> bool {
    v.is_empty()
}

/// ADR-554/556: the per-role, per-field floor union of
/// a record's stated usage and the usage its ModelCall
/// events state, one derivation for the digest and the
/// savings meter. Neither source lags the other by
/// writer design alone: the planner counts each attempt
/// before the wire and stamps the terminal record from
/// that count, the sink accumulates the same attempts
/// from their ModelCall events into checkpoint records,
/// and both seed from the base record on resume, so
/// honest sources agree or one is a prefix of the other
/// and every stated field floors the attempts that
/// happened. The union raises, never lowers either
/// source; unknown stays unknown only when neither
/// source states usage, and a recorded empty map beside
/// no events stays recorded zero.
fn usage_floor_union(
    recorded: Option<&BTreeMap<String, RolePromptUsage>>,
    event_usage: &BTreeMap<String, RolePromptUsage>,
) -> Option<BTreeMap<String, RolePromptUsage>> {
    match (recorded, event_usage.is_empty()) {
        (None, true) => None,
        (recorded, _) => {
            let mut union = recorded.cloned().unwrap_or_default();
            for (role, event) in event_usage {
                let stated = union.entry(role.clone()).or_default();
                stated.calls = stated.calls.max(event.calls);
                stated.system_bytes = stated.system_bytes.max(event.system_bytes);
                stated.user_bytes = stated.user_bytes.max(event.user_bytes);
                stated.completion_bytes = stated.completion_bytes.max(event.completion_bytes);
                stated.latency_ms_total = stated.latency_ms_total.max(event.latency_ms_total);
                stated.latency_ms_max = stated.latency_ms_max.max(event.latency_ms_max);
            }
            Some(union)
        }
    }
}

/// The usage a surviving event log states, accumulated
/// from its ModelCall events (ADR-111). Events the
/// loader skips as incoherent never reach this slice,
/// so they floor nothing.
fn event_usage_of(events: &[AgentEvent]) -> BTreeMap<String, RolePromptUsage> {
    let mut event_usage: BTreeMap<String, RolePromptUsage> = BTreeMap::new();
    for event in events {
        if let AgentEventKind::ModelCall {
            role,
            system_bytes,
            user_bytes,
            completion_bytes,
            latency_ms,
            ..
        } = &event.kind
        {
            let usage = event_usage.entry(role.clone()).or_default();
            usage.calls = usage.calls.saturating_add(1);
            usage.system_bytes = usage.system_bytes.saturating_add(*system_bytes);
            usage.user_bytes = usage.user_bytes.saturating_add(*user_bytes);
            usage.completion_bytes = usage.completion_bytes.saturating_add(*completion_bytes);
            usage.latency_ms_total = usage.latency_ms_total.saturating_add(*latency_ms);
            usage.latency_ms_max = usage.latency_ms_max.max(*latency_ms);
        }
    }
    event_usage
}

/// ADR-555/557: a run's counters floored at every
/// stated source, one derivation for the digest, the
/// status document, and the list rows. The sink
/// checkpoints steps and cost at a finished step, but
/// patches, verifications, judge rejections, and
/// touched files land on the record only at the
/// terminal write, so a segment that died mid-run
/// states fewer of each than its events; a terminal
/// event states the cumulative counters its segment
/// finalized (base plus segment, exactly as the
/// terminal record stamps; a cancellation stamps its
/// steps, cost, and duration likewise), and a
/// Completion receipt states the run total its
/// segment had spent (ADR-553). Every event count is
/// a floor, never an overstate: the engine increments
/// steps once per loop round and ends at most one
/// StepFinished per round, increments patches only
/// beside its PatchApplied event, increments
/// verifications at least as often as it emits
/// Verification (the Done configured commands count
/// with no event), and increments judge rejections
/// only beside a StepFinished stating the findings.
/// The floor raises, never lowers: a record ahead of
/// its log keeps its stated counters, a file stated
/// under either separator is stated once in its first
/// stated form, and events the loader skips as
/// incoherent never reach this slice, so they floor
/// nothing. ADR-561: the cost also floors at the
/// disjoint per-role sum the honesty derivation
/// states beside it (record spend floored at each
/// Completion receipt's role total): the planner
/// accumulates each priced completion into exactly
/// one role entry beside the run total, seeds both
/// from the base record on resume, and merges
/// parallel children by per-role deltas, so the
/// floored role spends are disjoint floors and
/// their sum floors the run cost and, through the
/// counters, the measured sum, exactly as ADR-560
/// floors the resume seed. ADR-562: the cost also
/// floors at the cumulative spend the control and
/// meter events state (a run-scope CostExceeded
/// trip, a BudgetDowngrade, and a MeterShown
/// snapshot each stamp the planner run total; a
/// role-scope trip stamps that role spend, flooring
/// the role map and its disjoint sum), since the
/// planner seeds total, role spend, and usage from
/// the base record on resume and every stated
/// figure is cumulative.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FlooredRunCounters {
    pub steps: u32,
    /// ADR-589: the current step and action the
    /// status surfaces and resume seed state, floored
    /// together at the last step the log finished.
    pub current_step: u32,
    pub current_action: Option<String>,
    pub patches: u32,
    pub verifications: u32,
    pub judge_rejections: u32,
    pub cost_micros: u64,
    pub duration_ms: u64,
    pub files_touched: Vec<String>,
}

/// ADR-561: the sum of the floored per-role spends
/// (record spend raised at each receipt's role
/// total), a floor on the run cost since the roles
/// are disjoint.
fn floored_role_sum(record: &RunRecord, receipt_role_spend: &BTreeMap<String, u64>) -> u64 {
    let mut floored = record.cost_by_role.clone();
    for (role, floor) in receipt_role_spend {
        let stated = floored.entry(role.clone()).or_default();
        *stated = (*stated).max(*floor);
    }
    floored
        .values()
        .fold(0u64, |sum, spent| sum.saturating_add(*spent))
}

fn counter_floors(record: &RunRecord, events: &[AgentEvent]) -> FlooredRunCounters {
    let mut event_steps = 0u32;
    let mut event_patches = 0u32;
    let mut event_verifications = 0u32;
    let mut event_judge_rejections = 0u32;
    let mut terminal_steps = 0u32;
    let mut terminal_patches = 0u32;
    let mut terminal_verifications = 0u32;
    let mut cost_floor: u64 = 0;
    let mut receipt_role_spend: BTreeMap<String, u64> = BTreeMap::new();
    let mut terminal_duration_floor: u64 = 0;
    let mut event_files: Vec<String> = Vec::new();
    let mut last_finished_action: Option<String> = None;
    for event in events {
        match &event.kind {
            AgentEventKind::StepFinished { action, judge, .. } => {
                event_steps = event_steps.saturating_add(1);
                last_finished_action = Some(action.clone());
                if judge.is_some() {
                    event_judge_rejections = event_judge_rejections.saturating_add(1);
                }
            }
            AgentEventKind::PatchApplied { path, .. } => {
                event_patches = event_patches.saturating_add(1);
                event_files.push(path.clone());
            }
            AgentEventKind::Verification { .. } => {
                event_verifications = event_verifications.saturating_add(1);
            }
            AgentEventKind::Completion {
                role,
                total_cost_micros,
                role_total_cost_micros,
                ..
            } => {
                cost_floor = cost_floor.max(*total_cost_micros);
                let floor = receipt_role_spend.entry(role.clone()).or_default();
                *floor = (*floor).max(*role_total_cost_micros);
            }
            AgentEventKind::CostExceeded {
                role,
                spent_micros,
                scope,
                ..
            } => {
                if scope == "role" {
                    if let Some(role) = role {
                        let floor = receipt_role_spend.entry(role.clone()).or_default();
                        *floor = (*floor).max(*spent_micros);
                    }
                } else {
                    cost_floor = cost_floor.max(*spent_micros);
                }
            }
            AgentEventKind::BudgetDowngrade { spent_micros, .. }
            | AgentEventKind::MeterShown { spent_micros, .. } => {
                cost_floor = cost_floor.max(*spent_micros);
            }
            AgentEventKind::RunFinished {
                steps,
                patches,
                verifications,
                cost_micros,
                duration_ms,
                files_touched,
                ..
            } => {
                terminal_steps = terminal_steps.max(*steps);
                terminal_patches = terminal_patches.max(*patches);
                terminal_verifications = terminal_verifications.max(*verifications);
                cost_floor = cost_floor.max(*cost_micros);
                terminal_duration_floor = terminal_duration_floor.max(*duration_ms);
                event_files.extend(files_touched.iter().cloned());
            }
            AgentEventKind::RunCancelled {
                steps,
                cost_micros,
                duration_ms,
                ..
            } => {
                terminal_steps = terminal_steps.max(*steps);
                cost_floor = cost_floor.max(*cost_micros);
                terminal_duration_floor = terminal_duration_floor.max(*duration_ms);
            }
            _ => {}
        }
    }
    let mut files_touched = record.files_touched.clone();
    for file in event_files {
        let stated = crate::normalize_path_separators(&file);
        if !files_touched
            .iter()
            .any(|kept| crate::normalize_path_separators(kept) == stated)
        {
            files_touched.push(file);
        }
    }
    let steps = record.steps.max(event_steps).max(terminal_steps);
    // ADR-589: the current pair floors together.
    // The sink stamps current_step and
    // current_action from each StepFinished event
    // before appending it, so a record level with
    // or ahead of its finished count keeps its
    // stated pair, and a record behind that count
    // states the last action its log finished
    // beside the floored step, never an earlier
    // step's action (or none) beside a later count.
    let current_action = if event_steps > record.current_step {
        last_finished_action
    } else {
        record.current_action.clone()
    };
    FlooredRunCounters {
        steps,
        current_step: record.current_step.max(steps),
        current_action,
        patches: record.patches.max(event_patches).max(terminal_patches),
        verifications: record
            .verifications
            .max(event_verifications)
            .max(terminal_verifications),
        judge_rejections: record.judge_rejections.max(event_judge_rejections),
        cost_micros: record
            .cost_micros
            .max(cost_floor)
            .max(floored_role_sum(record, &receipt_role_spend)),
        duration_ms: record.duration_ms.max(terminal_duration_floor),
        files_touched,
    }
}

/// The floored counters a status or list surface
/// states for one already-loaded record (ADR-557): the
/// same derivation the digest states, reading the
/// run's event log under the same per-log byte and
/// count caps. A missing or unreadable log beside a
/// stated record keeps the record, since the floor
/// raises and never lowers.
pub fn floored_run_counters(root: &Path, record: &RunRecord) -> FlooredRunCounters {
    floored_run_state(root, record).0
}

/// ADR-558/559: a run's cost honesty floored at
/// every stated source, one derivation for the
/// digest, the status document, and the list rows.
/// Choosing one source whole certified a measured
/// cost beside receipts or a record stating unpriced
/// calls, zero unreceipted calls beside a record
/// stating more attempts than the receipts cover, a
/// measured sum lagging a terminal priced total, and
/// usage and per-role spend lagging the log beside
/// floored counters. No source lags another by
/// writer design alone: the planner counts each
/// attempt before the wire and stamps the terminal
/// record from that count (ADR-554), the sink mints
/// each receipt from the ModelCall events it
/// observed in wire order and stamps the record cost
/// fields from the base segment plus those receipts,
/// a Completion receipt states the role and run
/// totals its segment had spent (ADR-553), and a
/// terminal statement states the priced total its
/// segment finalized, so every stated call count,
/// unpriced count, measured sum, and role spend is
/// a floor on what happened. The floor raises, never
/// lowers: unknown stays unknown only when no source
/// states a measured sum or a priced attempt,
/// priced spend with no unpriced count stated reads
/// partial with the count unrecorded unless the
/// record itself states that sum as measured, a
/// recorded-empty usage map still states measured
/// zero, a run stating nothing still states unknown
/// with no counts invented, a pre-receipt log still
/// states no unreceipted calls since no receipt era
/// covered it, and events the loader skips as
/// incoherent never reach this slice, so they floor
/// nothing.
#[derive(Debug, Clone, PartialEq)]
pub struct FlooredRunHonesty {
    pub cost_state: CostState,
    pub measured_cost_micros: Option<u64>,
    pub unknown_cost_calls: Option<u64>,
    /// The highest call count any stated source
    /// states, for the cost label beside the floored
    /// honesty fields.
    pub model_calls: u64,
    /// The highest prompt/completion byte totals a
    /// MeterShown snapshot states (ADR-562), for the
    /// digest totals beside the floored usage map.
    pub meter_prompt_bytes: u64,
    pub meter_completion_bytes: u64,
    pub usage_by_role: Option<BTreeMap<String, RolePromptUsage>>,
    pub cost_by_role: BTreeMap<String, u64>,
    /// The resolved models floored at every stated
    /// source (ADR-587): a role missing from the
    /// record map states the last model its opening,
    /// call, switch, or sticky-fallback statement
    /// names.
    pub models_used: BTreeMap<String, String>,
    pub unreceipted_calls: u64,
    pub quota_signals: Vec<QuotaSignal>,
    pub slice_receipts: Vec<SliceReceipt>,
}

fn honesty_floors(
    record: &RunRecord,
    events: &[AgentEvent],
    counters: &FlooredRunCounters,
) -> FlooredRunHonesty {
    let event_usage = event_usage_of(events);
    let log_calls: u64 = event_usage.values().map(|u| u.calls).sum();
    let usage_by_role = usage_floor_union(record.usage_by_role.as_ref(), &event_usage);
    let usage_calls = usage_by_role
        .as_ref()
        .map(|by_role| by_role.values().map(|u| u.calls).sum::<u64>())
        .unwrap_or(0);
    let mut slice_receipts: Vec<SliceReceipt> = Vec::new();
    let mut receipt_role_spend: BTreeMap<String, u64> = BTreeMap::new();
    let mut meter_calls: u64 = 0;
    let mut meter_prompt_bytes: u64 = 0;
    let mut meter_completion_bytes: u64 = 0;
    // ADR-587: the last model each role's events
    // state, in log order, for the models floor
    // below.
    let mut event_models: BTreeMap<String, String> = BTreeMap::new();
    let mut log_accumulator = SliceAccumulator::new();
    for event in events {
        log_accumulator.observe(&event.kind);
        match &event.kind {
            AgentEventKind::RunStarted { models, .. } => {
                for (role, model) in models {
                    event_models.insert(role.clone(), model.clone());
                }
            }
            AgentEventKind::ModelCall { role, model, .. }
            | AgentEventKind::Completion { role, model, .. } => {
                event_models.insert(role.clone(), model.clone());
            }
            AgentEventKind::FallbackUsed {
                role, next_model, ..
            } => {
                event_models.insert(role.clone(), next_model.clone());
            }
            AgentEventKind::BudgetDowngrade { role, to_model, .. } => {
                event_models.insert(role.clone(), to_model.clone());
            }
            _ => {}
        }
        match &event.kind {
            AgentEventKind::SliceReceipt { receipt } => {
                slice_receipts.push(receipt.clone());
            }
            AgentEventKind::Completion {
                role,
                role_total_cost_micros,
                ..
            } => {
                let floor = receipt_role_spend.entry(role.clone()).or_default();
                *floor = (*floor).max(*role_total_cost_micros);
            }
            // ADR-562: a role-scope trip stamps that
            // role cumulative spend, and a meter
            // snapshot stamps the seeded usage totals.
            AgentEventKind::CostExceeded {
                role: Some(role),
                spent_micros,
                scope,
                ..
            } if scope == "role" => {
                let floor = receipt_role_spend.entry(role.clone()).or_default();
                *floor = (*floor).max(*spent_micros);
            }
            AgentEventKind::MeterShown {
                calls,
                prompt_bytes,
                completion_bytes,
                ..
            } => {
                meter_calls = meter_calls.max(*calls);
                meter_prompt_bytes = meter_prompt_bytes.max(*prompt_bytes);
                meter_completion_bytes = meter_completion_bytes.max(*completion_bytes);
            }
            _ => {}
        }
    }
    let mut cost_by_role = record.cost_by_role.clone();
    for (role, floor) in &receipt_role_spend {
        let stated = cost_by_role.entry(role.clone()).or_default();
        *stated = (*stated).max(*floor);
    }
    cost_by_role.retain(|role, spent| *spent > 0 || record.cost_by_role.contains_key(role));
    // ADR-587: the resolved models floor at every
    // stated source, as the counters and cost
    // honesty already do. The record map lands only
    // at the terminal write, so a segment that died
    // mid-run states no model for a role its opening,
    // calls, or switches already named, and the
    // digest certified "models: none resolved"
    // beside its own counted calls. A missing role
    // floors at the last model its events state,
    // else the sticky fallback the sink persisted
    // when the switch landed; a role the record
    // states keeps its stated model, since a stale
    // seeded fallback or a parallel child's switch
    // can legitimately leave the terminal map
    // stating another.
    let mut models_used = record.models_used.clone();
    for (role, model) in event_models {
        models_used.entry(role).or_insert(model);
    }
    for (role, model) in &record.fallback_models {
        models_used
            .entry(role.clone())
            .or_insert_with(|| model.clone());
    }
    let receipt_agg = ReceiptAggregate::from_receipts(&slice_receipts);
    let model_calls = log_calls
        .max(usage_calls)
        .max(receipt_agg.calls)
        .max(meter_calls);
    let unreceipted_calls = if slice_receipts.is_empty() {
        0
    } else {
        model_calls.saturating_sub(receipt_agg.calls)
    };
    let pseudo = (log_calls > 0).then(|| {
        log_accumulator.finish(
            0,
            "run".to_string(),
            "aggregate".to_string(),
            None,
            None,
            String::new(),
        )
    });
    // Quota signals union: receipts carry terminal-error
    // signals the whole-log accumulator cannot see, and
    // the accumulator carries fallback signals from
    // pre-receipt logs.
    let mut quota_signals = receipt_agg.quota_signals.clone();
    if let Some(pseudo) = &pseudo {
        for signal in &pseudo.quota_signals {
            if !quota_signals
                .iter()
                .any(|s| s.model == signal.model && s.kind == signal.kind)
            {
                quota_signals.push(signal.clone());
            }
        }
    }
    let unknown_floor = [
        pseudo.as_ref().map(|p| p.unknown_cost_calls),
        (!slice_receipts.is_empty()).then_some(receipt_agg.unknown_cost_calls),
        record.unknown_cost_calls,
    ]
    .into_iter()
    .flatten()
    .max();
    let measured_floor = [
        pseudo.as_ref().and_then(|p| p.measured_cost_micros),
        (!slice_receipts.is_empty())
            .then_some(receipt_agg.measured_cost_micros)
            .flatten(),
        record.measured_cost_micros,
        (counters.cost_micros > 0).then_some(counters.cost_micros),
    ]
    .into_iter()
    .flatten()
    .max();
    let priced_floor = pseudo
        .as_ref()
        .map(|p| p.priced_calls)
        .unwrap_or(0)
        .max(receipt_agg.priced_calls);
    let recorded_empty_usage = matches!(&record.usage_by_role, Some(by_role) if by_role.is_empty());
    let (cost_state, measured_cost_micros, unknown_cost_calls) =
        if unknown_floor.is_some_and(|unknown| unknown > 0) {
            if priced_floor > 0 || measured_floor.is_some_and(|measured| measured > 0) {
                (
                    CostState::Partial,
                    Some(measured_floor.unwrap_or(0)),
                    unknown_floor,
                )
            } else {
                (CostState::Unknown, None, unknown_floor)
            }
        } else if unknown_floor.is_some() {
            (
                CostState::Measured,
                Some(measured_floor.unwrap_or(0)),
                unknown_floor,
            )
        } else if measured_floor.is_some() {
            // Priced spend stated with no unpriced count
            // stated beside it: completeness is proven
            // only when the record itself states the
            // measured sum as measured, exactly as the
            // record branch read it before; a priced
            // total above the measured field, or beside
            // no measured field, reads partial with the
            // count unrecorded, never invented zero.
            if record.cost_state == CostState::Measured
                && record.measured_cost_micros.is_some()
                && measured_floor == record.measured_cost_micros
            {
                (CostState::Measured, measured_floor, None)
            } else {
                (CostState::Partial, measured_floor, None)
            }
        } else if recorded_empty_usage {
            (CostState::Measured, Some(0), Some(0))
        } else if record.cost_state == CostState::Partial {
            // A partial statement with no stated floor
            // beside it keeps its state; completeness
            // and the sum stay unrecorded, never zero.
            (CostState::Partial, None, None)
        } else {
            (CostState::Unknown, None, None)
        };
    FlooredRunHonesty {
        cost_state,
        measured_cost_micros,
        unknown_cost_calls,
        model_calls,
        meter_prompt_bytes,
        meter_completion_bytes,
        usage_by_role,
        cost_by_role,
        models_used,
        unreceipted_calls,
        quota_signals,
        slice_receipts,
    }
}

/// The floored counters and cost honesty a status or
/// list surface states for one already-loaded record
/// (ADR-557/559): the same derivations the digest
/// states, reading the run's event log once under
/// the same per-log byte and count caps. A missing
/// or unreadable log beside a stated record keeps
/// the record, since the floors raise and never
/// lower.
pub fn floored_run_state(
    root: &Path,
    record: &RunRecord,
) -> (FlooredRunCounters, FlooredRunHonesty) {
    let events = match read_events(root, &record.run_id) {
        Ok((events, _skipped)) => events,
        Err(_) => Vec::new(),
    };
    let counters = counter_floors(record, &events);
    let honesty = honesty_floors(record, &events, &counters);
    (counters, honesty)
}

/// ADR-560: floor a record in place at every
/// stated source, for the resume seed and the
/// record result the auto-resume parent reports.
/// The surfaces floor their counters and cost
/// honesty (ADR-557/559), but resume seeded its
/// step cap, run-wide and per-role cost caps,
/// usage, and terminal cost fields from the record
/// verbatim, so a segment that died after its
/// events appended resumed as if those steps and
/// that spend never happened. The lag is the writer
/// shape ADR-555 proved, so every stated counter
/// and spend floors the seed the same way it floors
/// the surfaces. Parallel groups state each role's
/// seeded share in its Completion receipt, so the
/// floored per-role spends are disjoint and their
/// sum floors the run-wide spend beside the highest
/// stated total and the measured sum, which also
/// keeps the restamped record inside the ADR-516
/// bound. The floor raises, never lowers: a record
/// ahead of its log is unchanged, and a missing or
/// unreadable log keeps the record.
pub fn floor_record_at_stated_sources(root: &Path, record: &mut RunRecord) {
    let (counters, honesty) = floored_run_state(root, record);
    record.steps = counters.steps;
    // ADR-589: the seed states the floored current
    // pair, not a raised step beside a stale action.
    record.current_step = counters.current_step;
    record.current_action = counters.current_action.clone();
    record.patches = counters.patches;
    record.verifications = counters.verifications;
    record.judge_rejections = counters.judge_rejections;
    record.duration_ms = counters.duration_ms;
    record.files_touched = counters.files_touched;
    let role_sum = honesty
        .cost_by_role
        .values()
        .fold(0u64, |sum, spent| sum.saturating_add(*spent));
    record.cost_micros = counters
        .cost_micros
        .max(role_sum)
        .max(honesty.measured_cost_micros.unwrap_or(0));
    record.cost_state = honesty.cost_state;
    record.measured_cost_micros = honesty.measured_cost_micros;
    record.unknown_cost_calls = honesty.unknown_cost_calls;
    record.cost_by_role = honesty.cost_by_role;
    record.usage_by_role = honesty.usage_by_role;
    // ADR-587: the seed states the models its log
    // already named, beside the counters and spend.
    record.models_used = honesty.models_used;
}

/// Build the digest for a finished (or in-flight) run. The record is
/// required; a missing event log is reported, not fatal.
pub fn summarize_run(root: &Path, run_id: &str) -> Result<RunSummary, AgentError> {
    let now = now_ms();
    let record = load_record(root, run_id)?;
    // ADR-103: a dead lock owner (pre-owner-field records) also
    // reads interrupted, so the digest agrees with resume.
    let status =
        if record.status == RunStatus::Running && dead_lock_owner_reason(root, run_id).is_some() {
            RunStatus::Interrupted
        } else {
            record.effective_status(now)
        };
    let (events, skipped) = match read_events(root, run_id) {
        Ok((events, skipped)) => (events, skipped),
        Err(_) => (Vec::new(), 0),
    };
    let mut fallbacks_used = 0u32;
    let mut fallback_detail: Vec<String> = Vec::new();
    let mut scope_denials = 0u32;
    let mut cost_exceeded_events = 0u32;
    let mut json_repairs = 0u32;
    let mut json_extractions = 0u32;
    let mut truncation_recoveries = 0u32;
    let mut empty_actions = 0u32;
    let mut protocol_terminations = 0u32;
    let mut malformed_reads = 0u32;
    let mut code_reads = 0u32;
    let mut graph_queries = 0u32;
    let mut duplicate_orientation = 0u32;
    let mut finder_dispatches = 0u32;
    let mut finder_verified = 0u32;
    let mut finder_dropped = 0u32;
    let mut slice_specs_declared = 0u32;
    let mut slice_specs_nonstandard_retry = 0u32;
    let mut meter_boss_lines = 0u32;
    let mut meter_escalation_lines = 0u32;
    let mut meter_coder_lines = 0u32;
    let mut stale_recoveries = 0u32;
    let mut test_selection = String::new();
    let mut gate_baseline = String::new();
    let mut baseline_fixed_tests: Vec<String> = Vec::new();
    let mut deadline_warnings = 0u32;
    let mut completion_reviews = 0u32;
    let mut budget_downgrades = 0u32;
    let mut budget_downgrade_detail: Vec<String> = Vec::new();
    for event in &events {
        match &event.kind {
            AgentEventKind::FallbackUsed {
                role,
                failed_model,
                reason,
                next_model,
            } => {
                fallbacks_used += 1;
                if fallback_detail.len() < 3 {
                    fallback_detail
                        .push(format!("{role}: {failed_model} → {next_model} ({reason})"));
                }
            }
            AgentEventKind::ScopeDenied { .. } => scope_denials += 1,
            AgentEventKind::CostExceeded { .. } => cost_exceeded_events += 1,
            AgentEventKind::JsonRepair { .. } => json_repairs += 1,
            AgentEventKind::JsonExtraction { .. } => json_extractions += 1,
            AgentEventKind::TruncationRecovery { .. } => truncation_recoveries += 1,
            AgentEventKind::EmptyAction { .. } => empty_actions += 1,
            AgentEventKind::ProtocolTermination { .. } => protocol_terminations += 1,
            AgentEventKind::MalformedRead { .. } => malformed_reads += 1,
            AgentEventKind::CodeRead { duplicate, .. } => {
                if *duplicate {
                    duplicate_orientation += 1;
                } else {
                    code_reads += 1;
                }
            }
            AgentEventKind::GraphQuery { duplicate, .. } => {
                if *duplicate {
                    duplicate_orientation += 1;
                } else {
                    graph_queries += 1;
                }
            }
            AgentEventKind::FinderDispatch {
                verified, dropped, ..
            } => {
                finder_dispatches += 1;
                finder_verified += *verified as u32;
                finder_dropped += *dropped as u32;
            }
            AgentEventKind::SliceSpecDeclared {
                declared, retry, ..
            } => {
                if *declared {
                    slice_specs_declared += 1;
                    if retry != "standard" {
                        slice_specs_nonstandard_retry += 1;
                    }
                }
            }
            AgentEventKind::MeterShown { surface, .. } => match surface.as_str() {
                "boss_replan" => meter_boss_lines += 1,
                "escalation" => meter_escalation_lines += 1,
                _ => meter_coder_lines += 1,
            },
            AgentEventKind::StaleRunRecovered { .. } => stale_recoveries += 1,
            AgentEventKind::TestSelection {
                selected,
                total,
                reason,
            } => test_selection = format!("selected {selected} of {total} tests first ({reason})"),
            AgentEventKind::GateBaseline { source, detail, .. } => {
                gate_baseline = format!("{source}: {detail}")
            }
            AgentEventKind::GateBaselineUpdate { fixed_tests, .. } => {
                for name in fixed_tests {
                    if !baseline_fixed_tests.contains(name) {
                        baseline_fixed_tests.push(name.clone());
                    }
                }
            }
            AgentEventKind::DeadlineWarning { .. } => deadline_warnings += 1,
            AgentEventKind::CompletionReview { .. } => completion_reviews += 1,
            AgentEventKind::BudgetDowngrade {
                role,
                from_model,
                to_model,
                spent_micros,
                cap_micros,
                basis,
            } => {
                budget_downgrades += 1;
                if budget_downgrade_detail.len() < 3 {
                    budget_downgrade_detail.push(format!(
                        "{role}: {from_model} → {to_model} at {spent_micros}/{cap_micros} µ$ ({basis})"
                    ));
                }
            }
            _ => {}
        }
    }
    // ADR-555/557/558/559: the digest counters and
    // cost honesty never lag a stated source, through
    // the one floor derivation the status and list
    // surfaces state too, so no surface certifies a
    // smaller story than the digest beside it.
    let counters = counter_floors(&record, &events);
    let honesty = honesty_floors(&record, &events, &counters);
    let usage_by_role = honesty.usage_by_role.clone();
    let cost_by_role = honesty.cost_by_role.clone();
    let slice_receipts = honesty.slice_receipts.clone();
    let cost_micros = counters.cost_micros;
    let steps = counters.steps;
    let patches = counters.patches;
    let verifications = counters.verifications;
    let judge_rejections = counters.judge_rejections;
    let duration_ms = counters.duration_ms;
    let files_touched = counters.files_touched.clone();
    let usage_total = usage_by_role.as_ref().map(|by_role| {
        let mut total = RolePromptUsage::default();
        for usage in by_role.values() {
            total.add(usage);
        }
        total
    });
    // ADR-193: Boss seat vs every non-Boss (coder) seat, from
    // the same measured usage; unknown usage stays unknown.
    let savings = usage_by_role.as_ref().map(|by_role| {
        let boss = by_role.get("boss").cloned().unwrap_or_default();
        let mut coder = RolePromptUsage::default();
        for (role, usage) in by_role {
            if role != "boss" {
                coder.add(usage);
            }
        }
        SavingsEstimate::from_split(
            boss.calls,
            boss.prompt_bytes(),
            boss.completion_bytes,
            coder.calls,
            coder.prompt_bytes(),
            coder.completion_bytes,
        )
    });
    // ADR-587: the digest states the floored models,
    // not the record map verbatim beside a log
    // stating a seat it never reached.
    let models_used = honesty.models_used.clone();
    let same_model_roles: Vec<String> = same_model_as_boss(&models_used)
        .into_iter()
        .map(str::to_string)
        .collect();
    let cost_state = honesty.cost_state;
    let measured_cost_micros = honesty.measured_cost_micros;
    let unknown_cost_calls = honesty.unknown_cost_calls;
    let unreceipted_calls = honesty.unreceipted_calls;
    let quota_signals = honesty.quota_signals.clone();
    let run_cost_label = crate::receipt::cost_label(
        cost_state,
        measured_cost_micros,
        unknown_cost_calls,
        honesty.model_calls,
    );
    // Honest resumable (ADR-040) + the machine next action
    // (ADR-072), from the one shared derivation (ADR-151) so the
    // summary, status/list rows, and run results cannot
    // disagree. The status override above (dead lock owner)
    // feeds it, so the action follows the reported status.
    let (stop_reason, budget_kind, resumable, next_action, next_action_detail) =
        derive_run_next_action_with_status(root, &record, now, status);
    // What the operator does after fixing the cause: resume when a
    // usable checkpoint exists, start a fresh run when it does not.
    // A resumable status with no checkpoint must never be told to
    // resume — that is the lie this ADR fixes.
    let next_step = if resumable {
        "resume".to_string()
    } else {
        "start a fresh run (no checkpoint was saved, so this run cannot be resumed)".to_string()
    };
    let mut open_items: Vec<String> = Vec::new();
    match status {
        RunStatus::Ok => {}
        RunStatus::Stagnation => open_items.push(
            "review the repeated failure, adjust the task, then resume or start a fresh run"
                .to_string(),
        ),
        RunStatus::Error => match record.error_kind.as_deref() {
            Some("cost_cap_exceeded") => open_items.push(format!(
                "raise the cap (roles-set --max-cost-micros / --role-cap-micros) and {next_step}"
            )),
            Some("scope_denied") => open_items.push(format!(
                "fix the role scope in .ai/agent_roles.json and {next_step}"
            )),
            Some("role_external") => open_items.push(format!(
                "the caller must perform the external role's step, then {next_step}"
            )),
            Some("deadline_exceeded") => {
                open_items.push(format!("raise the run timeout and {next_step}"))
            }
            _ => open_items.push(format!("fix the cause, then {next_step}")),
        },
        RunStatus::RouterUnreachable => {
            open_items.push(format!("start Vibe Router (va-agent up) and {next_step}"))
        }
        RunStatus::Refused => {
            open_items.push("fix the refusal cause and start a fresh run".to_string())
        }
        RunStatus::Cancelled => {
            if resumable {
                open_items.push("resume to continue, or leave the run cancelled".to_string())
            } else {
                open_items.push(
                    "no checkpoint was saved, so this run cannot be resumed — start a fresh run if the work is still wanted"
                        .to_string(),
                )
            }
        }
        RunStatus::Interrupted => {
            if resumable {
                open_items.push("resume to continue from the last checkpoint".to_string())
            } else {
                open_items.push(
                    "no checkpoint was saved, so this run cannot be resumed — start a fresh run if the work is still wanted"
                        .to_string(),
                )
            }
        }
        RunStatus::Running => open_items.push("run is still in flight".to_string()),
    }
    // ADR-143: the headline carries the honest cost state —
    // a partial floor or an explicit unknown, never a fake $0.
    let headline_cost = match cost_state {
        CostState::Measured => format!("{} µ$", measured_cost_micros.unwrap_or(0)),
        CostState::Partial => format!("≥{} µ$ + unpriced", measured_cost_micros.unwrap_or(0)),
        CostState::Unknown => "cost unknown".to_string(),
    };
    let headline = format!(
        "run {} — {} ({}, {} steps, {}, {} ms)",
        record.run_id,
        status.as_str(),
        record.mode,
        steps,
        headline_cost,
        duration_ms
    );
    let mut lines: Vec<String> = vec![headline.clone()];
    lines.push(match budget_kind {
        Some(kind) => format!("stop reason: {stop_reason} ({kind})"),
        None => format!("stop reason: {stop_reason}"),
    });
    // ADR-157: the taxonomy label beside the stop reason, so
    // the digest alone says which failure class ate the run.
    let failure_category = record.terminal_failure_category(now);
    if let Some(category) = failure_category {
        lines.push(format!("failure category: {category}"));
    }
    lines.push(format!("next action: {next_action} — {next_action_detail}"));
    lines.push(format!("cost: {run_cost_label}"));
    if meter_boss_lines + meter_escalation_lines + meter_coder_lines > 0 {
        lines.push(format!(
            "run meter shown: {meter_boss_lines} boss replan(s), {meter_escalation_lines} escalation(s), {meter_coder_lines} coder permission line(s)"
        ));
    }
    if !cost_by_role.is_empty() {
        let parts: Vec<String> = cost_by_role
            .iter()
            .map(|(role, spent)| format!("{role} {spent} µ$"))
            .collect();
        lines.push(format!("cost by role: {}", parts.join(", ")));
    }
    match (&usage_by_role, &usage_total) {
        (Some(by_role), Some(total)) => {
            lines.push(format!(
                "model calls: {} · prompt {} B · completion {} B",
                total.calls,
                total.prompt_bytes(),
                total.completion_bytes
            ));
            if !by_role.is_empty() {
                let parts: Vec<String> = by_role
                    .iter()
                    .map(|(role, usage)| match usage.mean_latency_ms() {
                        Some(mean) => format!(
                            "{role} {} calls, {} B prompt, avg {mean} ms (max {} ms)",
                            usage.calls,
                            usage.prompt_bytes(),
                            usage.latency_ms_max
                        ),
                        None => format!(
                            "{role} {} calls, {} B prompt, latency unknown",
                            usage.calls,
                            usage.prompt_bytes()
                        ),
                    })
                    .collect();
                lines.push(format!("usage by role: {}", parts.join("; ")));
            }
        }
        _ => lines.push("model calls: unknown (usage not recorded for this run)".to_string()),
    }
    if let Some(savings) = &savings {
        lines.push(savings.label());
    }
    if !same_model_roles.is_empty() {
        lines.push(format!(
            "savings warning: {} seat(s) run the Boss model ({}) — subscription saving is minimal for those seats; point them at cheap/free Router coders",
            same_model_roles.join(", "),
            models_used.get("boss").map(String::as_str).unwrap_or("?")
        ));
    }
    // ADR-143: the receipts aggregate — one line, outcomes and
    // the newest certified gate tree; per-slice detail rides in
    // `slice_receipts` and `runs show`.
    if !slice_receipts.is_empty() {
        let receipt_agg = ReceiptAggregate::from_receipts(&slice_receipts);
        let outcomes = receipt_agg
            .outcomes
            .iter()
            .map(|(name, count)| format!("{name} {count}"))
            .collect::<Vec<_>>()
            .join(" · ");
        let tree = match &receipt_agg.last_gate_tree {
            Some(tree) => format!(" · last gate tree {}", &tree[..tree.len().min(12)]),
            None => " · no gate-evidence tree".to_string(),
        };
        lines.push(format!(
            "slice receipts: {} ({}) · {} calls · {} B prompt · {} ms latency{}",
            receipt_agg.receipts,
            outcomes,
            receipt_agg.calls,
            receipt_agg.prompt_bytes,
            receipt_agg.latency_ms_total,
            tree
        ));
    }
    if unreceipted_calls > 0 {
        lines.push(format!(
            "unreceipted calls: {unreceipted_calls} (segment died before its slice receipted)"
        ));
    }
    if !quota_signals.is_empty() {
        let parts: Vec<String> = quota_signals
            .iter()
            .map(|s| format!("{} {}", s.model, s.kind))
            .collect();
        lines.push(format!("quota signals: {}", parts.join("; ")));
    }
    if models_used.is_empty() {
        lines.push("models: none resolved".to_string());
    } else {
        let parts: Vec<String> = models_used
            .iter()
            .map(|(role, model)| format!("{role}={model}"))
            .collect();
        lines.push(format!("models: {}", parts.join(", ")));
    }
    if files_touched.is_empty() {
        lines.push("files touched: none".to_string());
    } else {
        // ADR-056: forward slashes on every platform, even for
        // records written before the normalization.
        let shown: Vec<String> = files_touched
            .iter()
            .take(10)
            .map(|f| crate::normalize_path_separators(f))
            .collect();
        let extra = files_touched.len().saturating_sub(shown.len());
        lines.push(format!(
            "files touched ({}): {}{}",
            files_touched.len(),
            shown.join(", "),
            if extra > 0 {
                format!(" …and {extra} more")
            } else {
                String::new()
            }
        ));
    }
    lines.push(format!(
        "patches: {} applied · {} verifications · {} judge rejections",
        patches, verifications, judge_rejections
    ));
    if fallbacks_used > 0 {
        lines.push(format!(
            "fallbacks: {} ({})",
            fallbacks_used,
            fallback_detail.join("; ")
        ));
    }
    if scope_denials > 0 {
        lines.push(format!("scope denials: {scope_denials}"));
    }
    if cost_exceeded_events > 0 {
        lines.push(format!("cost-cap trips: {cost_exceeded_events}"));
    }
    if record.resumes > 0 {
        lines.push(format!("resumed {} time(s)", record.resumes));
    }
    if json_repairs > 0 {
        lines.push(format!("json repairs: {json_repairs}"));
    }
    if json_extractions > 0 {
        lines.push(format!("json extractions: {json_extractions}"));
    }
    if truncation_recoveries > 0 {
        lines.push(format!("truncation recoveries: {truncation_recoveries}"));
    }
    if empty_actions > 0 {
        lines.push(format!("empty-action re-prompts: {empty_actions}"));
    }
    if protocol_terminations > 0 {
        lines.push(format!(
            "protocol-termination replies: {protocol_terminations}"
        ));
    }
    if malformed_reads > 0 {
        lines.push(format!("malformed-read re-prompts: {malformed_reads}"));
    }
    if code_reads > 0 {
        lines.push(format!("code reads: {code_reads}"));
    }
    if graph_queries > 0 {
        lines.push(format!("graph queries: {graph_queries}"));
    }
    if finder_dispatches > 0 {
        lines.push(format!(
            "finder dispatches: {finder_dispatches} ({finder_verified} location(s) verified, {finder_dropped} claim(s) dropped)"
        ));
    }
    if slice_specs_declared > 0 {
        lines.push(format!(
            "slice specs declared: {slice_specs_declared} ({slice_specs_nonstandard_retry} non-standard retry)"
        ));
    }
    if stale_recoveries > 0 {
        lines.push(format!("stale-run recoveries: {stale_recoveries}"));
    }
    if duplicate_orientation > 0 {
        lines.push(format!(
            "duplicate orientation (cached, uncharged): {duplicate_orientation}"
        ));
    }
    if !gate_baseline.is_empty() {
        lines.push(format!("gate baseline: {gate_baseline}"));
    }
    if !baseline_fixed_tests.is_empty() {
        lines.push(format!(
            "baseline tests no longer failing: {}",
            baseline_fixed_tests.join(", ")
        ));
    }
    if !test_selection.is_empty() {
        lines.push(format!("test selection: {test_selection}"));
    }
    if deadline_warnings > 0 {
        lines.push(format!("deadline warnings: {deadline_warnings}"));
    }
    if completion_reviews > 0 {
        lines.push(format!("completion reviews: {completion_reviews}"));
    }
    if budget_downgrades > 0 {
        lines.push(format!(
            "budget downgrades: {} ({})",
            budget_downgrades,
            budget_downgrade_detail.join("; ")
        ));
    }
    if events.is_empty() {
        lines.push("events: no event log recorded for this run".to_string());
    } else if skipped > 0 {
        lines.push(format!(
            "events: {} seen, {skipped} malformed line(s) skipped",
            events.len()
        ));
    }
    if let Some(error) = &record.error {
        let short: String = error.chars().take(200).collect();
        lines.push(format!(
            "error{}: {short}",
            match &record.error_kind {
                Some(kind) => format!(" ({kind})"),
                None => String::new(),
            }
        ));
    }
    if open_items.is_empty() {
        lines.push("open items: none — run finished".to_string());
    } else {
        lines.push("open items:".to_string());
        for item in &open_items {
            lines.push(format!("  - {item}"));
        }
    }
    lines.push(format!(
        "resumable: {}",
        if resumable {
            format!("yes — agent resume {}", record.run_id)
        } else if status.is_resumable() {
            "no — no checkpoint was saved (resume would refuse)".to_string()
        } else {
            "no".to_string()
        }
    ));
    // The digest stays compact: at most 20 lines; the struct fields
    // keep the full data.
    lines.truncate(20);
    Ok(RunSummary {
        run_id: record.run_id,
        status: status.as_str().to_string(),
        headline,
        lines,
        steps,
        patches,
        verifications,
        judge_rejections,
        cost_micros,
        cost_by_role,
        models_used,
        files_touched,
        fallbacks_used,
        fallback_detail,
        scope_denials,
        cost_exceeded_events,
        error: record.error.clone(),
        error_kind: record.error_kind.clone(),
        stop_reason,
        budget_kind,
        failure_category,
        open_items,
        resumable,
        next_action,
        next_action_detail,
        events_seen: events.len(),
        events_skipped: skipped,
        duration_ms,
        resumes: record.resumes,
        json_repairs,
        json_extractions,
        truncation_recoveries,
        empty_actions,
        protocol_terminations,
        malformed_reads,
        code_reads,
        graph_queries,
        duplicate_orientation,
        finder_dispatches,
        slice_specs_declared,
        slice_specs_nonstandard_retry,
        meter_boss_lines,
        meter_escalation_lines,
        meter_coder_lines,
        finder_verified,
        finder_dropped,
        stale_recoveries,
        test_selection,
        gate_baseline,
        baseline_fixed_tests,
        deadline_warnings,
        completion_reviews,
        budget_downgrades,
        budget_downgrade_detail,
        // ADR-562: the digest totals floor at the
        // meter snapshot figures beside the usage map,
        // and a meter stating calls beside no usage
        // map states the calls, never unknown.
        model_calls: usage_total
            .as_ref()
            .map(|t| t.calls.max(honesty.model_calls))
            .or((honesty.model_calls > 0).then_some(honesty.model_calls)),
        prompt_bytes: usage_total
            .as_ref()
            .map(|t| t.prompt_bytes().max(honesty.meter_prompt_bytes))
            .or((honesty.meter_prompt_bytes > 0).then_some(honesty.meter_prompt_bytes)),
        completion_bytes: usage_total
            .as_ref()
            .map(|t| t.completion_bytes.max(honesty.meter_completion_bytes))
            .or((honesty.meter_completion_bytes > 0).then_some(honesty.meter_completion_bytes)),
        usage_by_role,
        slice_receipts,
        cost_state,
        measured_cost_micros,
        unknown_cost_calls,
        quota_signals,
        unreceipted_calls,
        savings,
        same_model_roles,
    })
}

/// One auditable savings-meter entry (ADR-193): a terminal run
/// with recorded usage. Byte split measured; savings estimated
/// under the named baseline method.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SavingsEntry {
    pub run_id: String,
    pub status: String,
    pub finished_at_ms: u64,
    pub savings: SavingsEstimate,
}

/// Cumulative savings meter over a period (ADR-193), derived
/// on read from local run records and their event logs — no
/// telemetry, no new storage. Each run's usage is the
/// floor union of its record and its ModelCall events
/// (ADR-556), the same derivation the digest states; runs
/// where neither source states usage are counted as
/// excluded, never estimated.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SavingsMeter {
    /// `7d` | `30d` | `all`.
    pub period: String,
    pub entries: Vec<SavingsEntry>,
    /// Terminal runs in the period whose usage was not
    /// recorded; excluded from every total.
    pub excluded_unknown_usage: usize,
    /// Listed records the loader refused (ADR-391);
    /// excluded from every total and counted here, never
    /// silently dropped. Absent when zero, so a clean
    /// registry keeps its exact shape.
    #[serde(default, skip_serializing_if = "usize_is_zero")]
    pub excluded_unreadable_records: usize,
    /// The registry-level refusal (ADR-395) when
    /// `.ai/agent_runs` itself cannot be listed; every
    /// total then covers no records and says so. Absent
    /// when the registry lists, so a clean registry keeps
    /// its exact shape.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub registry_error: Option<String>,
    pub totals: SavingsEstimate,
    pub baseline_method: String,
    /// Always `estimate`.
    pub kind: String,
}

fn usize_is_zero(value: &usize) -> bool {
    *value == 0
}

impl SavingsMeter {
    pub fn label(&self) -> String {
        let unreadable = if self.excluded_unreadable_records > 0 {
            format!(
                "; {} unreadable record(s) excluded",
                self.excluded_unreadable_records
            )
        } else {
            String::new()
        };
        let registry = match &self.registry_error {
            Some(error) => format!("; run registry unreadable: {error}"),
            None => String::new(),
        };
        format!(
            "estimated ~{} tokens saved in {} ({} run(s), estimate: context-transfer proxy, not measured; {} run(s) excluded, usage unknown{unreadable}{registry})",
            self.totals.saved_estimate_tokens,
            match self.period.as_str() {
                "7d" => "last 7 days",
                "30d" => "last 30 days",
                _ => "all recorded runs",
            },
            self.entries.len(),
            self.excluded_unknown_usage,
        )
    }
}

/// Aggregate the savings meter for `period_days` (`None` = all
/// recorded runs) ending at `now_ms`. Only terminal runs with a
/// finish time inside the period count.
pub fn savings_meter(root: &Path, period_days: Option<u64>, now_ms: u64) -> SavingsMeter {
    let period = match period_days {
        Some(7) => "7d",
        Some(30) => "30d",
        Some(_) => "custom",
        None => "all",
    }
    .to_string();
    let cutoff = period_days.map(|days| now_ms.saturating_sub(days.saturating_mul(86_400_000)));
    let mut entries = Vec::new();
    let mut excluded_unknown_usage = 0usize;
    let (mut bc, mut bp, mut bcomp, mut cc, mut cp, mut ccomp) =
        (0u64, 0u64, 0u64, 0u64, 0u64, 0u64);
    let scan = scan_run_records(root);
    let excluded_unreadable_records = scan.unreadable.len();
    for record in &scan.records {
        let Some(finished_at_ms) = record.finished_at_ms else {
            continue;
        };
        if record.status == RunStatus::Running {
            continue;
        }
        if let Some(cutoff) = cutoff {
            if finished_at_ms < cutoff {
                continue;
            }
        }
        // ADR-556: the meter usage never lags a stated
        // source, as the digest usage never does
        // (ADR-554). Aggregating the records alone
        // certified the smaller Boss/coder split beside
        // a log stating more attempts, and excluded a
        // record stating no usage beside a log stating
        // every attempt as unknown while its own digest
        // stated the usage. The same floor union the
        // digest states decides: excluded only when
        // neither source states usage, and a missing or
        // unreadable log beside a stated record keeps
        // the record, since the floor raises and never
        // lowers.
        let event_usage = match read_events(root, &record.run_id) {
            Ok((events, _skipped)) => event_usage_of(&events),
            Err(_) => BTreeMap::new(),
        };
        let Some(by_role) = usage_floor_union(record.usage_by_role.as_ref(), &event_usage) else {
            excluded_unknown_usage += 1;
            continue;
        };
        let by_role = &by_role;
        let boss = by_role.get("boss").cloned().unwrap_or_default();
        let mut coder = RolePromptUsage::default();
        for (role, usage) in by_role {
            if role != "boss" {
                coder.add(usage);
            }
        }
        let savings = SavingsEstimate::from_split(
            boss.calls,
            boss.prompt_bytes(),
            boss.completion_bytes,
            coder.calls,
            coder.prompt_bytes(),
            coder.completion_bytes,
        );
        bc = bc.saturating_add(savings.boss_calls);
        bp = bp.saturating_add(savings.boss_prompt_bytes);
        bcomp = bcomp.saturating_add(savings.boss_completion_bytes);
        cc = cc.saturating_add(savings.coder_calls);
        cp = cp.saturating_add(savings.coder_prompt_bytes);
        ccomp = ccomp.saturating_add(savings.coder_completion_bytes);
        entries.push(SavingsEntry {
            run_id: record.run_id.clone(),
            status: record.status.as_str().to_string(),
            finished_at_ms,
            savings,
        });
    }
    entries.sort_by_key(|entry| entry.finished_at_ms);
    SavingsMeter {
        period,
        entries,
        excluded_unknown_usage,
        excluded_unreadable_records,
        registry_error: scan.registry_error,
        totals: SavingsEstimate::from_split(bc, bp, bcomp, cc, cp, ccomp),
        baseline_method: crate::receipt::SAVINGS_BASELINE_METHOD.to_string(),
        kind: "estimate".to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A real checkpoint holds at least the task prompt
    /// node; an empty session file is truncated (ADR-182).
    fn checkpoint_session() -> Session {
        let mut session = Session::new();
        session.push(crate::session::NodeKind::Prompt {
            role: "user".to_string(),
            text: "do a thing".to_string(),
        });
        session.commit().unwrap();
        session
    }

    fn temp_root(tag: &str) -> PathBuf {
        // Unique per call and per process: a tag-only root is
        // shared by concurrent test processes, and the remove
        // below would delete it under the other process.
        static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let dir = std::env::temp_dir().join(format!(
            "va-agent-runs-test-{tag}-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join(".ai")).unwrap();
        dir
    }

    #[test]
    fn steer_queue_is_idempotent_bounded_and_refuses_non_running_runs() {
        let root = temp_root("steer-queue");
        let record = RunRecord::new("run-steer", "task", "code");
        save_record(&root, &record).unwrap();
        let first = queue_steer(
            &root,
            "run-steer",
            SteerKind::FollowUp,
            "  prefer the smaller patch  ",
            Some("msg-1"),
        )
        .unwrap();
        assert!(!first.duplicate);
        assert_eq!(first.pending, 1);
        assert_eq!(first.message.seq, 1);
        assert_eq!(first.message.message, "prefer the smaller patch");
        let duplicate = queue_steer(
            &root,
            "run-steer",
            SteerKind::FollowUp,
            "prefer the smaller patch",
            Some("msg-1"),
        )
        .unwrap();
        assert!(duplicate.duplicate);
        assert_eq!(duplicate.message, first.message);
        assert_eq!(read_steer_messages(&root, "run-steer").unwrap().len(), 1);
        let conflict = queue_steer(
            &root,
            "run-steer",
            SteerKind::Clarification,
            "different",
            Some("msg-1"),
        )
        .unwrap_err();
        assert_eq!(conflict.code, "steer_message_id_conflict");
        let second = queue_steer(
            &root,
            "run-steer",
            SteerKind::Clarification,
            "the answer is blue",
            None,
        )
        .unwrap();
        assert_eq!(second.message.seq, 2);
        assert_eq!(second.pending, 2);
        for (message, code) in [
            ("   ".to_string(), "steer_message_empty"),
            (
                "bad\u{7}bell".to_string(),
                "steer_message_control_character",
            ),
            (
                "x".repeat(STEER_MESSAGE_MAX_BYTES + 1),
                "steer_message_too_large",
            ),
        ] {
            let error =
                queue_steer(&root, "run-steer", SteerKind::FollowUp, &message, None).unwrap_err();
            assert_eq!(error.code, code);
        }
        let bad_id = queue_steer(
            &root,
            "run-steer",
            SteerKind::FollowUp,
            "hello",
            Some("bad id"),
        )
        .unwrap_err();
        assert_eq!(bad_id.code, "invalid_steer_message_id");
        let mut done = record;
        done.status = RunStatus::Ok;
        done.finished_at_ms = Some(now_ms());
        save_record(&root, &done).unwrap();
        let refused =
            queue_steer(&root, "run-steer", SteerKind::FollowUp, "late", None).unwrap_err();
        assert_eq!(refused.code, "run_not_running");
        assert!(refused.fix.contains("resume"), "{}", refused.fix);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn steer_inbox_shape_is_fail_closed() {
        let root = temp_root("steer-shape");
        let record = RunRecord::new("run-shape-steer", "task", "code");
        save_record(&root, &record).unwrap();
        queue_steer(
            &root,
            "run-shape-steer",
            SteerKind::FollowUp,
            "hello",
            Some("msg-1"),
        )
        .unwrap();
        let path = steer_path(&root, "run-shape-steer");
        let good = std::fs::read_to_string(&path).unwrap();
        for bad in [
            format!("{good}\n"),
            good.replace("\"seq\":1", "\"seq\":1,\"seq\":1"),
            good.replace("\"seq\":1", "\"seq\":2"),
            good.replace("\"kind\":\"follow_up\"", "\"kind\":\"unknown\""),
        ] {
            std::fs::write(&path, bad).unwrap();
            let error = read_steer_messages(&root, "run-shape-steer").unwrap_err();
            assert_eq!(error.code, "steer_inbox_invalid", "{}", error.message);
        }
        std::fs::write(&path, good).unwrap();
        assert_eq!(
            read_steer_messages(&root, "run-shape-steer").unwrap().len(),
            1
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn new_run_records_refuse_past_registry_scan_cap() {
        // ADR-367: the registry scan bound capped listing
        // but no writer judged it, so a new record past the
        // bound landed at success and listing scanned past
        // it. The judge refuses past the cap, binds exactly
        // at it, and adding nothing binds at any size so a
        // merge-only import still lands.
        let root = temp_root("registry-cap");
        let dir = runs_dir(&root);
        std::fs::create_dir_all(&dir).unwrap();
        for index in 0..3 {
            std::fs::write(dir.join(format!("seed-{index}.json")), "{}").unwrap();
        }
        let error = validate_new_run_records_fit_registry_cap_with_cap(&root, 1, 3).unwrap_err();
        assert!(error.contains("registry scan cap"), "{error}");
        validate_new_run_records_fit_registry_cap_with_cap(&root, 0, 3).unwrap();
        std::fs::remove_file(dir.join("seed-0.json")).unwrap();
        validate_new_run_records_fit_registry_cap_with_cap(&root, 1, 3).unwrap();
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn terminal_failure_category_exact_coarse_and_never_on_success() {
        // ADR-157: the persisted exact label wins; a
        // pre-ADR-157 record falls back to the coarse
        // stop-reason mapping (no invented refinement);
        // running/completed runs carry no label.
        let now = now_ms();
        let mut record = RunRecord::new("run-cat", "task", "code");
        record.status = RunStatus::Stagnation;
        record.stop_reason = Some(StopReason::VerificationFailed);
        record.failure_category = Some(FailureCategory::StagnationIdentical);
        assert_eq!(
            record.terminal_failure_category(now),
            Some(FailureCategory::StagnationIdentical)
        );
        record.failure_category = None;
        assert_eq!(
            record.terminal_failure_category(now),
            Some(FailureCategory::GateFailure),
            "old record: coarse label, refinement not guessed"
        );
        record.status = RunStatus::Ok;
        record.stop_reason = Some(StopReason::Complete);
        record.failure_category = Some(FailureCategory::Transport);
        assert_eq!(record.terminal_failure_category(now), None);
        record.status = RunStatus::Running;
        record.last_heartbeat_ms = now;
        record.owner_pid = Some(std::process::id());
        record.owner_started_at_ms = va_core::lock::process_start_ms(std::process::id());
        assert_eq!(record.terminal_failure_category(now), None);
        // The summary carries the label as a field and a line.
        let root = temp_root("failure-category");
        let mut failed = RunRecord::new("run-cat-failed", "task", "code");
        failed.status = RunStatus::Error;
        failed.stop_reason = Some(StopReason::UpstreamUnavailable);
        failed.failure_category = Some(FailureCategory::Transport);
        failed.error = Some("upstream down".to_string());
        failed.finished_at_ms = Some(failed.started_at_ms);
        save_record(&root, &failed).unwrap();
        let summary = summarize_run(&root, "run-cat-failed").unwrap();
        assert_eq!(summary.failure_category, Some(FailureCategory::Transport));
        assert!(
            summary
                .lines
                .iter()
                .any(|line| line == "failure category: transport"),
            "lines: {:?}",
            summary.lines
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn run_record_terminal_fields_must_agree_with_status() {
        // ADR-298: the writer clears every terminal field on
        // start/resume and sets them only at the terminal
        // write, `interrupted` is a derived status that is
        // never stored, and budget_kind exists only beside a
        // budget_exhausted stop reason. A crafted record (disk
        // or sync bundle) stating otherwise validated clean:
        // a running record carrying a finished time and a
        // budget stop, an ok record carrying an error and a
        // failure category, a stored interrupted record that
        // reads terminal to cancel and resumable to resume.
        let base = || RunRecord::new("run-shape", "task", "code");
        let mut cases: Vec<(RunRecord, &str)> = Vec::new();
        let mut r = base();
        r.finished_at_ms = Some(r.created_at_ms);
        cases.push((r, "running"));
        let mut r = base();
        r.stop_reason = Some(StopReason::BudgetExhausted);
        r.budget_kind = Some(BudgetKind::Cost);
        cases.push((r, "running"));
        let mut r = base();
        r.error = Some("boom".to_string());
        cases.push((r, "running"));
        let mut r = base();
        r.failure_category = Some(FailureCategory::Transport);
        cases.push((r, "running"));
        let mut r = base();
        r.status = RunStatus::Interrupted;
        cases.push((r, "interrupted"));
        let mut r = base();
        r.status = RunStatus::Ok;
        r.finished_at_ms = Some(r.created_at_ms);
        r.error = Some("boom".to_string());
        cases.push((r, "ok"));
        let mut r = base();
        r.status = RunStatus::Ok;
        r.finished_at_ms = Some(r.created_at_ms);
        r.stop_reason = Some(StopReason::BudgetExhausted);
        r.budget_kind = Some(BudgetKind::Cost);
        cases.push((r, "ok"));
        let mut r = base();
        r.status = RunStatus::Ok;
        r.finished_at_ms = Some(r.created_at_ms);
        r.failure_category = Some(FailureCategory::Transport);
        cases.push((r, "ok"));
        let mut r = base();
        r.status = RunStatus::Error;
        r.finished_at_ms = Some(r.created_at_ms);
        r.stop_reason = Some(StopReason::Complete);
        cases.push((r, "complete"));
        let mut r = base();
        r.status = RunStatus::Error;
        r.finished_at_ms = Some(r.created_at_ms);
        r.stop_reason = Some(StopReason::Other);
        r.budget_kind = Some(BudgetKind::Steps);
        cases.push((r, "budget_kind"));
        let mut r = base();
        r.status = RunStatus::Cancelled;
        r.finished_at_ms = Some(r.created_at_ms);
        r.budget_kind = Some(BudgetKind::Deadline);
        cases.push((r, "budget_kind"));
        for (record, needle) in &cases {
            let error = validate_record_shape(record).unwrap_err();
            assert!(
                error.contains(needle),
                "error `{error}` must name {needle} (status {})",
                record.status.as_str()
            );
            // The save boundary refuses the same shapes, so a
            // writer can never persist what the loader refuses.
            let root = temp_root("record-shape");
            assert!(save_record(&root, record).is_err());
            let _ = std::fs::remove_dir_all(&root);
        }
        // Survivors: fresh running, ok with and without the
        // structured reason (pre-ADR-061), a budget stop with
        // its kind, and the cancel-finalized shape (error
        // stated, stop reason still absent for the fallback).
        assert!(validate_record_shape(&base()).is_ok());
        let mut r = base();
        r.status = RunStatus::Ok;
        r.finished_at_ms = Some(r.created_at_ms);
        assert!(validate_record_shape(&r).is_ok());
        r.stop_reason = Some(StopReason::Complete);
        assert!(validate_record_shape(&r).is_ok());
        let mut r = base();
        r.status = RunStatus::Error;
        r.finished_at_ms = Some(r.created_at_ms);
        r.error = Some("cost cap".to_string());
        r.stop_reason = Some(StopReason::BudgetExhausted);
        r.budget_kind = Some(BudgetKind::Cost);
        r.failure_category = Some(FailureCategory::Budget);
        assert!(validate_record_shape(&r).is_ok());
        let mut r = base();
        r.status = RunStatus::Cancelled;
        r.finished_at_ms = Some(r.created_at_ms);
        r.error = Some("cancelled by operator".to_string());
        r.error_kind = Some("cancelled".to_string());
        assert!(validate_record_shape(&r).is_ok());
    }

    #[test]
    fn run_record_cost_fields_must_agree_with_each_other() {
        // ADR-513: slice receipts stating two cost stories at
        // once refuse (ADR-305), but the record-level trio
        // (cost_state, measured_cost_micros,
        // unknown_cost_calls) was never judged, so a crafted
        // record claiming measured $0 beside ten unpriced
        // calls validated clean and `runs list` stated the
        // measured zero verbatim. The writer's combined-cost
        // rule (ADR-143) leaves exactly one coherent shape
        // per state.
        let base = || RunRecord::new("run-cost-shape", "task", "code");
        let mut cases: Vec<(RunRecord, &str)> = Vec::new();
        // Measured beside unpriced calls.
        let mut r = base();
        r.unknown_cost_calls = Some(10);
        cases.push((r, "measured"));
        // Partial with no measured floor.
        let mut r = base();
        r.cost_state = CostState::Partial;
        r.measured_cost_micros = None;
        r.unknown_cost_calls = Some(2);
        cases.push((r, "partial"));
        // Partial beside zero unpriced calls.
        let mut r = base();
        r.cost_state = CostState::Partial;
        r.measured_cost_micros = Some(5);
        r.unknown_cost_calls = Some(0);
        cases.push((r, "partial"));
        // Unknown carrying a measured sum.
        let mut r = base();
        r.cost_state = CostState::Unknown;
        r.measured_cost_micros = Some(5);
        r.unknown_cost_calls = Some(2);
        cases.push((r, "unknown"));
        // Unknown beside zero unpriced calls.
        let mut r = base();
        r.cost_state = CostState::Unknown;
        r.measured_cost_micros = None;
        r.unknown_cost_calls = Some(0);
        cases.push((r, "unknown"));
        for (record, needle) in &cases {
            let error = validate_record_shape(record).unwrap_err();
            assert!(error.contains(needle), "error `{error}` must name {needle}");
            let root = temp_root("record-cost-shape");
            assert!(save_record(&root, record).is_err());
            let _ = std::fs::remove_dir_all(&root);
        }
        // Survivors: fresh measured zero, measured with the
        // count unrecorded, partial floor with the count
        // unrecorded, and the pre-ADR-143 unknown shape.
        assert!(validate_record_shape(&base()).is_ok());
        let mut r = base();
        r.measured_cost_micros = Some(420);
        r.unknown_cost_calls = None;
        assert!(validate_record_shape(&r).is_ok());
        let mut r = base();
        r.cost_state = CostState::Partial;
        r.measured_cost_micros = Some(420);
        r.unknown_cost_calls = None;
        assert!(validate_record_shape(&r).is_ok());
        let mut r = base();
        r.cost_state = CostState::Unknown;
        r.measured_cost_micros = None;
        r.unknown_cost_calls = None;
        assert!(validate_record_shape(&r).is_ok());
    }

    #[test]
    fn run_record_times_must_state_one_history() {
        // ADR-514: plan records refuse a finish before their
        // creation (ADR-300) and run records refuse terminal
        // fields beside a running status (ADR-298), but the
        // run record's own times were never judged: a crafted
        // terminal record with no finished_at_ms validated
        // clean and the savings meter dropped it silently
        // (neither an entry nor an excluded count), and a
        // record finished before it started stated a history
        // no writer could have left. The writer stamps
        // created and started together, never moves started,
        // and sets finished_at_ms at every terminal write
        // (finalize and cancel-finalize alike).
        let base = || {
            let mut r = RunRecord::new("run-time-shape", "task", "code");
            r.created_at_ms = 2_000;
            r.started_at_ms = 2_000;
            r.last_heartbeat_ms = 2_000;
            r
        };
        let mut cases: Vec<(RunRecord, &str)> = Vec::new();
        // Terminal with no finish time.
        let mut r = base();
        r.status = RunStatus::Ok;
        cases.push((r, "finished_at_ms"));
        let mut r = base();
        r.status = RunStatus::Cancelled;
        r.error = Some("cancelled by operator".to_string());
        r.error_kind = Some("cancelled".to_string());
        cases.push((r, "finished_at_ms"));
        // Finished before it started.
        let mut r = base();
        r.status = RunStatus::Ok;
        r.finished_at_ms = Some(1_999);
        cases.push((r, "finished_at_ms"));
        // Started before it was created.
        let mut r = base();
        r.started_at_ms = 1_999;
        cases.push((r, "started_at_ms"));
        for (record, needle) in &cases {
            let error = validate_record_shape(record).unwrap_err();
            assert!(error.contains(needle), "error `{error}` must name {needle}");
            let root = temp_root("record-time-shape");
            assert!(save_record(&root, record).is_err());
            let _ = std::fs::remove_dir_all(&root);
        }
        // Survivors: fresh running, terminal finishing at or
        // after its start, and the cancel-finalized shape.
        assert!(validate_record_shape(&base()).is_ok());
        let mut r = base();
        r.status = RunStatus::Ok;
        r.finished_at_ms = Some(2_000);
        assert!(validate_record_shape(&r).is_ok());
        r.finished_at_ms = Some(3_000);
        r.stop_reason = Some(StopReason::Complete);
        assert!(validate_record_shape(&r).is_ok());
        let mut r = base();
        r.status = RunStatus::Cancelled;
        r.finished_at_ms = Some(3_000);
        r.error = Some("cancelled by operator".to_string());
        r.error_kind = Some("cancelled".to_string());
        assert!(validate_record_shape(&r).is_ok());
    }

    #[test]
    fn run_record_usage_must_state_calls_behind_its_bytes() {
        // ADR-515: the cost trio and the record times now
        // agree (ADR-513, ADR-514), but the per-role usage
        // the savings meter aggregates was never judged: a
        // crafted record stating zero calls beside megabytes
        // of coder bytes validated clean and the meter
        // certified the invented bytes as estimated savings.
        // The writer creates a role entry only as it counts
        // the attempt (ADR-075), so every stated role states
        // at least one call, and its slowest attempt never
        // exceeds the summed latency (ADR-111).
        let usage = |calls: u64, system: u64, completion: u64, total: u64, max: u64| {
            let mut map = BTreeMap::new();
            map.insert(
                "code".to_string(),
                RolePromptUsage {
                    calls,
                    system_bytes: system,
                    user_bytes: 0,
                    completion_bytes: completion,
                    latency_ms_total: total,
                    latency_ms_max: max,
                },
            );
            map
        };
        let base = || RunRecord::new("run-usage-shape", "task", "code");
        let mut cases: Vec<(RunRecord, &str)> = Vec::new();
        // Bytes with no call behind them.
        let mut r = base();
        r.usage_by_role = Some(usage(0, 1_000_000, 0, 0, 0));
        cases.push((r, "code"));
        let mut r = base();
        r.usage_by_role = Some(usage(0, 0, 500, 0, 0));
        cases.push((r, "code"));
        // A stated role that never called at all.
        let mut r = base();
        r.usage_by_role = Some(usage(0, 0, 0, 0, 0));
        cases.push((r, "code"));
        // Slowest attempt slower than every attempt summed.
        let mut r = base();
        r.usage_by_role = Some(usage(2, 100, 10, 50, 80));
        cases.push((r, "latency"));
        for (record, needle) in &cases {
            let error = validate_record_shape(record).unwrap_err();
            assert!(error.contains(needle), "error `{error}` must name {needle}");
            let root = temp_root("record-usage-shape");
            assert!(save_record(&root, record).is_err());
            let _ = std::fs::remove_dir_all(&root);
        }
        // Survivors: unrecorded usage, recorded-empty usage
        // (provably no wire attempt), coherent usage, and
        // pre-ADR-111 usage with latency unrecorded.
        assert!(validate_record_shape(&base()).is_ok());
        let mut r = base();
        r.usage_by_role = Some(BTreeMap::new());
        assert!(validate_record_shape(&r).is_ok());
        let mut r = base();
        r.usage_by_role = Some(usage(2, 100, 10, 80, 50));
        assert!(validate_record_shape(&r).is_ok());
        let mut r = base();
        r.usage_by_role = Some(usage(1, 100, 10, 0, 0));
        assert!(validate_record_shape(&r).is_ok());
    }

    #[test]
    fn run_record_role_spend_must_not_exceed_its_total() {
        // ADR-516: the cost trio, the record times, and the
        // per-role usage now agree (ADR-513/514/515), but the
        // per-role spend was never judged against the total:
        // a crafted record stating measured $0 beside 900000
        // micro-dollars of coder spend validated clean, the
        // digest stated both stories, and a resume seeded the
        // total cap from the $0 (a full cap again) while the
        // per-role cap read the spend. The writer seeds total
        // and per-role spend from the same base and adds each
        // priced attempt to both, checkpointing the per-role
        // map at step boundaries, so the stated roles never
        // sum past the total; they may lag it (priced calls
        // after the last checkpoint, a chat segment), which
        // is why this is a bound, not the plan record's
        // equality (ADR-300).
        let base = || RunRecord::new("run-role-spend-shape", "task", "code");
        let mut cases: Vec<(RunRecord, &str)> = Vec::new();
        // Measured zero beside recorded coder spend.
        let mut r = base();
        r.cost_by_role.insert("code".to_string(), 900_000);
        cases.push((r, "cost_by_role"));
        // Roles that together outspend the stated total.
        let mut r = base();
        r.cost_micros = 500;
        r.cost_by_role.insert("boss".to_string(), 300);
        r.cost_by_role.insert("code".to_string(), 300);
        cases.push((r, "cost_by_role"));
        // A sum that overflows u64 still outspends the total.
        let mut r = base();
        r.cost_micros = u64::MAX;
        r.cost_by_role.insert("boss".to_string(), u64::MAX);
        r.cost_by_role.insert("code".to_string(), 1);
        cases.push((r, "cost_by_role"));
        for (record, needle) in &cases {
            let error = validate_record_shape(record).unwrap_err();
            assert!(error.contains(needle), "error `{error}` must name {needle}");
            let root = temp_root("record-role-spend-shape");
            assert!(save_record(&root, record).is_err());
            let _ = std::fs::remove_dir_all(&root);
        }
        // Survivors: no spend, spend summing to the total,
        // and per-role spend lagging the total the way a
        // checkpointed map lags priced calls after it.
        assert!(validate_record_shape(&base()).is_ok());
        let mut r = base();
        r.cost_micros = 600;
        r.cost_by_role.insert("boss".to_string(), 300);
        r.cost_by_role.insert("code".to_string(), 300);
        assert!(validate_record_shape(&r).is_ok());
        let mut r = base();
        r.cost_micros = 420;
        r.cost_by_role.insert("code".to_string(), 300);
        assert!(validate_record_shape(&r).is_ok());
        // A priced-at-zero role entry states no spend.
        let mut r = base();
        r.cost_by_role.insert("code".to_string(), 0);
        assert!(validate_record_shape(&r).is_ok());
    }

    #[test]
    fn run_record_role_maps_must_name_a_role_and_a_model() {
        // ADR-519: the per-role spend must not outspend its
        // total (ADR-516) and the per-role usage must state
        // its calls (ADR-515), but the role naming those
        // entries was never judged: a crafted record stating
        // its coder spend under a blank (or padded) role
        // validated clean, the digest certified spend by no
        // role, and a resume seeded the per-role cap lookup
        // by the canonical role name, which the blank entry
        // never matches, so the stated spend evaded the
        // per-role cap it was recorded under. The same blank
        // naming in usage_by_role, models_used, and
        // fallback_models certified bytes, a model, and a
        // sticky fallback for no role, and a blank model
        // value certified no model for a stated role. The
        // writer keys every map by a canonical role name
        // (planner role literals, the role map's normalized
        // keys, the Router assignment's canonical modes)
        // and states only usable model ids, so a blank or
        // padded key and a blank model are shapes no writer
        // leaves; a non-canonical but stated role name and
        // a padded model id the Router stated verbatim bind
        // as before.
        let base = || RunRecord::new("run-role-name-shape", "task", "code");
        let usage = |role: &str| {
            let mut map = BTreeMap::new();
            map.insert(
                role.to_string(),
                RolePromptUsage {
                    calls: 1,
                    system_bytes: 100,
                    user_bytes: 0,
                    completion_bytes: 10,
                    latency_ms_total: 5,
                    latency_ms_max: 5,
                },
            );
            map
        };
        let mut cases: Vec<(RunRecord, &str)> = Vec::new();
        // Spend stated under no role, and under a padded
        // role the cap lookup never names.
        let mut r = base();
        r.cost_micros = 900;
        r.cost_by_role.insert(String::new(), 900);
        cases.push((r, "cost_by_role"));
        let mut r = base();
        r.cost_micros = 900;
        r.cost_by_role.insert(" code".to_string(), 900);
        cases.push((r, "cost_by_role"));
        // Usage stated under no role.
        let mut r = base();
        r.usage_by_role = Some(usage(""));
        cases.push((r, "usage_by_role"));
        let mut r = base();
        r.usage_by_role = Some(usage("code "));
        cases.push((r, "usage_by_role"));
        // A model stated for no role, and no model stated
        // for a role.
        let mut r = base();
        r.models_used.insert(String::new(), "model-x".to_string());
        cases.push((r, "models_used"));
        let mut r = base();
        r.models_used.insert("code".to_string(), "  ".to_string());
        cases.push((r, "models_used"));
        // A sticky fallback stated for no role, and a blank
        // fallback model a resume would seed.
        let mut r = base();
        r.fallback_models
            .insert(" ".to_string(), "model-x".to_string());
        cases.push((r, "fallback_models"));
        let mut r = base();
        r.fallback_models.insert("code".to_string(), String::new());
        cases.push((r, "fallback_models"));
        for (record, needle) in &cases {
            let error = validate_record_shape(record).unwrap_err();
            assert!(error.contains(needle), "error `{error}` must name {needle}");
            let root = temp_root("record-role-name-shape");
            assert!(save_record(&root, record).is_err());
            let _ = std::fs::remove_dir_all(&root);
        }
        // Survivors: canonical roles in every map, a stated
        // non-canonical role name (the event-derived shape
        // earlier records carry), and a padded model id
        // stated verbatim.
        assert!(validate_record_shape(&base()).is_ok());
        let mut r = base();
        r.cost_micros = 900;
        r.cost_by_role.insert("coder".to_string(), 900);
        r.usage_by_role = Some(usage("coder"));
        r.models_used
            .insert("code".to_string(), " model-x ".to_string());
        r.fallback_models
            .insert("code".to_string(), "model-y".to_string());
        assert!(validate_record_shape(&r).is_ok());
    }

    #[test]
    fn run_record_must_state_a_canonical_mode_and_a_task() {
        // ADR-521: the identity twin of the plan step
        // vocabulary ADR-300 judges. A plan step stating an
        // unknown or non-canonical mode refuses on load,
        // but the run record's own mode and task were
        // judged nowhere: a crafted record stating mode
        // `banana` (or the alias `coder`, or a padded
        // ` code`) validated clean, list/status/result
        // certified the stated mode verbatim, and only
        // resume refused it, late and by another name; a
        // blank task certified a run of nothing. The writer
        // stamps the record from the parsed mode's
        // canonical name and refuses an empty task before
        // any record exists, so both shapes are ones no
        // writer leaves; the four canonical modes and a
        // stated task (padding and all, as the caller
        // wrote it) bind as before.
        let base = || RunRecord::new("run-mode-shape", "task", "code");
        let mut cases: Vec<(RunRecord, &str)> = Vec::new();
        for mode in ["banana", "coder", "site", " code", "CODE", ""] {
            let mut r = base();
            r.mode = mode.to_string();
            cases.push((r, "mode"));
        }
        for task in ["", "   "] {
            let mut r = base();
            r.task = task.to_string();
            cases.push((r, "task"));
        }
        for (record, needle) in &cases {
            let error = validate_record_shape(record).unwrap_err();
            assert!(error.contains(needle), "error `{error}` must name {needle}");
            let root = temp_root("record-mode-shape");
            assert!(save_record(&root, record).is_err());
            let _ = std::fs::remove_dir_all(&root);
        }
        // Survivors: every canonical mode, and a task
        // stated with the caller's own padding.
        for mode in ["code", "web", "chat", "debug"] {
            let mut r = base();
            r.mode = mode.to_string();
            assert!(validate_record_shape(&r).is_ok(), "{mode}");
        }
        let mut r = base();
        r.task = "  fix the thing  ".to_string();
        assert!(validate_record_shape(&r).is_ok());
    }

    #[test]
    fn chat_run_record_must_state_no_write_counters_or_files() {
        // ADR-525: the mode-counter twin of ADR-521. The
        // record now states a canonical mode, but a chat
        // record beside counters no chat segment could
        // leave was judged nowhere: a crafted record
        // stating mode `chat` with patches, verifications,
        // judge rejections, and a touched file validated
        // clean, and list/status/result certified a
        // read-only ask as a run that wrote. Chat is one
        // read-only ask and never resumes, so its segment
        // starts from a fresh base and its result carries
        // the empty counters and file list the writer
        // stamps verbatim at finalize; a stated write
        // counter or touched file is a shape no writer
        // leaves. The write modes state the same counters
        // and files as before.
        let base = || RunRecord::new("run-chat-shape", "task", "chat");
        let mut cases: Vec<(RunRecord, &str)> = Vec::new();
        let mut r = base();
        r.patches = 7;
        cases.push((r, "patches"));
        let mut r = base();
        r.verifications = 3;
        cases.push((r, "verifications"));
        let mut r = base();
        r.judge_rejections = 2;
        cases.push((r, "judge_rejections"));
        let mut r = base();
        r.files_touched = vec!["src/lib.rs".to_string()];
        cases.push((r, "files_touched"));
        for (record, needle) in &cases {
            let error = validate_record_shape(record).unwrap_err();
            assert!(error.contains(needle), "error `{error}` must name {needle}");
            let root = temp_root("record-chat-shape");
            assert!(save_record(&root, record).is_err());
            let _ = std::fs::remove_dir_all(&root);
        }
        // Survivors: a stated chat record with its empty
        // counters, and every write mode stating the
        // counters and files a segment there can leave.
        assert!(validate_record_shape(&base()).is_ok());
        for mode in ["code", "web", "debug"] {
            let mut r = RunRecord::new("run-chat-shape", "task", mode);
            r.patches = 7;
            r.verifications = 3;
            r.judge_rejections = 2;
            r.files_touched = vec!["src/lib.rs".to_string()];
            assert!(validate_record_shape(&r).is_ok(), "{mode}");
        }
    }

    #[test]
    fn chat_run_record_must_state_one_ask_no_resume_no_baseline() {
        // ADR-527: the one-ask twin of ADR-525. The chat
        // record now refuses write counters and touched
        // files, but the rest of its one-ask shape was
        // judged nowhere: a crafted record stating mode
        // `chat` with forty steps, three resumes, and a
        // captured gate baseline validated clean, and
        // list/status/result certified a single read-only
        // ask as a resumed multi-step run that captured
        // the gate. Chat never resumes, so its segment
        // starts from a fresh base: the writer stamps
        // steps 1 on an answered ask and 0 on a failed
        // one, the resume counter only ever increments
        // on a path chat is refused from, and the
        // baseline decision is stated `skipped`, which
        // the sink never persists, so the recorded
        // baseline stays absent; a stated step count
        // past one, a resume, or a captured baseline is
        // a shape no writer leaves. The write modes
        // state the same steps, resumes, and baseline
        // as before.
        let base = || RunRecord::new("run-chat-ask", "task", "chat");
        let captured = || GateBaseline {
            source: BaselineSource::Captured,
            commands: vec![
                "cargo check --all-targets".to_string(),
                "cargo test".to_string(),
            ],
            failing_tests: vec!["m::tests::pre_existing".to_string()],
            failing_test_fingerprints: Default::default(),
            check_signature: None,
            test_signature: None,
            duration_ms: 10,
            fingerprint: "a".repeat(64),
            detail: "captured".to_string(),
        };
        let mut cases: Vec<(RunRecord, &str)> = Vec::new();
        let mut r = base();
        r.steps = 40;
        cases.push((r, "steps"));
        let mut r = base();
        r.steps = 2;
        cases.push((r, "steps"));
        let mut r = base();
        r.resumes = 3;
        cases.push((r, "resumes"));
        let mut r = base();
        r.gate_baseline = Some(captured());
        cases.push((r, "gate_baseline"));
        for (record, needle) in &cases {
            let error = validate_record_shape(record).unwrap_err();
            assert!(error.contains(needle), "error `{error}` must name {needle}");
            let root = temp_root("record-chat-ask");
            assert!(save_record(&root, record).is_err());
            let _ = std::fs::remove_dir_all(&root);
        }
        // Survivors: a stated chat record at zero steps
        // (failed ask) and one step (answered ask), and
        // every write mode stating the steps, resumes,
        // and captured baseline a segment there can
        // leave.
        assert!(validate_record_shape(&base()).is_ok());
        let mut r = base();
        r.steps = 1;
        assert!(validate_record_shape(&r).is_ok());
        for mode in ["code", "web", "debug"] {
            let mut r = RunRecord::new("run-chat-ask", "task", mode);
            r.steps = 40;
            r.resumes = 3;
            r.gate_baseline = Some(captured());
            assert!(validate_record_shape(&r).is_ok(), "{mode}");
        }
    }

    #[test]
    fn chat_run_record_must_state_no_checkpoints_or_current_step() {
        // ADR-528: the checkpoint twin of ADR-525/527. The
        // chat record now refuses write counters, touched
        // files, impossible steps, resumes, and a captured
        // baseline, but its checkpoint history and current
        // step were judged nowhere: a crafted record
        // stating mode `chat` with checkpoints, a current
        // step of forty, and a current action validated
        // clean, and status certified one read-only ask as
        // a run forty steps in, mid-action, holding a
        // checkpoint history a resume could continue from.
        // Chat never runs the engine loop, so no
        // Checkpoint or StepFinished event ever reaches
        // the sink that pushes checkpoints and stamps
        // current_step/current_action, and chat never
        // resumes, so its segment starts from the fresh
        // base's empty list, zero step, and no action; a
        // stated checkpoint, current step, or current
        // action is a shape no writer leaves. The write
        // modes state the same history as before.
        let base = || RunRecord::new("run-chat-checkpoints", "task", "chat");
        let mut cases: Vec<(RunRecord, &str)> = Vec::new();
        let mut r = base();
        r.checkpoints.push(RunCheckpoint {
            step: 40,
            session_head: Some(7),
            at_ms: 1,
        });
        cases.push((r, "checkpoints"));
        let mut r = base();
        r.current_step = 40;
        cases.push((r, "current_step"));
        let mut r = base();
        r.current_step = 1;
        cases.push((r, "current_step"));
        let mut r = base();
        r.current_action = Some("patching src/main.rs".to_string());
        cases.push((r, "current_action"));
        for (record, needle) in &cases {
            let error = validate_record_shape(record).unwrap_err();
            assert!(error.contains(needle), "error `{error}` must name {needle}");
            let root = temp_root("record-chat-checkpoints");
            assert!(save_record(&root, record).is_err());
            let _ = std::fs::remove_dir_all(&root);
        }
        // Survivors: a stated chat record as the writer
        // leaves it, and every write mode stating the
        // checkpoints, current step, and current action a
        // segment there can leave.
        assert!(validate_record_shape(&base()).is_ok());
        for mode in ["code", "web", "debug"] {
            let mut r = RunRecord::new("run-chat-checkpoints", "task", mode);
            r.steps = 40;
            r.checkpoints.push(RunCheckpoint {
                step: 40,
                session_head: Some(7),
                at_ms: 1,
            });
            r.current_step = 40;
            // ADR-588: the honest describe label the
            // sink stamps, restated from patching.
            r.current_action = Some("patch src/main.rs".to_string());
            assert!(validate_record_shape(&r).is_ok(), "{mode}");
        }
    }

    #[test]
    fn traversal_run_ids_are_refused_before_any_path_is_built() {
        // ADR-179: `--run-id ../escape-run` used to write the
        // record/events/session outside `.ai/agent_runs/` and
        // report success; status/logs read them back the same way.
        let root = temp_root("traversal");
        for bad in [
            "../escape-run",
            "../../escape2",
            "a/b",
            "..",
            ".",
            "",
            "bad id!",
            "x".repeat(81).as_str(),
        ] {
            assert!(!valid_run_id(bad), "{bad:?}");
            assert_eq!(load_record(&root, bad).unwrap_err().code, "invalid_run_id");
            assert_eq!(read_events(&root, bad).unwrap_err().code, "invalid_run_id");
            assert_eq!(
                load_checkpoint_session(&root, bad).unwrap_err().code,
                "invalid_run_id"
            );
            let record = RunRecord::new(bad, "task", "code");
            assert!(save_record(&root, &record).is_err(), "{bad:?}");
            assert!(acquire_plan_lock(&root, bad).is_err(), "{bad:?}");
        }
        assert!(valid_run_id("run-0123456789abcdef"));
        assert!(valid_run_id("my-run_1"));
        // Nothing escaped the registry, and the registry itself
        // holds no record/lock for the refused ids.
        assert!(!root.join("escape2.json").exists());
        assert!(!root.join(".ai/escape-run.json").exists());
        assert_eq!(list_run_ids(&root), Vec::<String>::new());
        let _ = std::fs::remove_dir_all(&root);
    }

    #[cfg(unix)]
    #[test]
    fn symlinked_or_oversize_registry_state_fails_closed() {
        // ADR-211: a seeded .ai/agent_runs symlink must not
        // read or write run state outside the workspace.
        let root = temp_root("registry-symlink-dir");
        let outside = root.join("outside");
        std::fs::create_dir_all(&outside).unwrap();
        std::os::unix::fs::symlink(&outside, runs_dir(&root)).unwrap();
        let record = RunRecord::new("run-x", "task", "code");
        assert!(save_record(&root, &record).unwrap_err().contains("symlink"));
        assert_eq!(
            load_record(&root, "run-x").unwrap_err().code,
            "run_record_unreadable"
        );
        assert!(list_run_ids(&root).is_empty());
        append_event(
            &root,
            "run-x",
            &AgentEvent::new(
                "run-x",
                0,
                now_ms(),
                AgentEventKind::RunResumed {
                    from_step: 0,
                    reason: "resuming from checkpoint at step 0".to_string(),
                },
            ),
        );
        assert_eq!(std::fs::read_dir(&outside).unwrap().count(), 0);
        let _ = std::fs::remove_dir_all(&root);

        // Symlinked record/events/session files refuse; append
        // never writes through to the victim; caches are not
        // listed as runs.
        let root = temp_root("registry-symlink-file");
        std::fs::create_dir_all(runs_dir(&root)).unwrap();
        let victim = root.join("victim.txt");
        std::fs::write(&victim, "keep me\n").unwrap();
        for path in [
            record_path(&root, "run-y"),
            events_path(&root, "run-y"),
            session_path(&root, "run-y"),
        ] {
            std::os::unix::fs::symlink(&victim, &path).unwrap();
        }
        assert!(load_record(&root, "run-y")
            .unwrap_err()
            .message
            .contains("symlink"));
        assert_eq!(
            read_events(&root, "run-y").unwrap_err().code,
            "run_log_unreadable"
        );
        assert_eq!(
            load_checkpoint_session(&root, "run-y").unwrap_err().code,
            "run_checkpoint_unreadable"
        );
        append_event(
            &root,
            "run-y",
            &AgentEvent::new(
                "run-y",
                0,
                now_ms(),
                AgentEventKind::RunResumed {
                    from_step: 0,
                    reason: "resuming from checkpoint at step 0".to_string(),
                },
            ),
        );
        assert_eq!(std::fs::read_to_string(&victim).unwrap(), "keep me\n");
        std::fs::write(runs_dir(&root).join("gate-baseline.json"), "{}").unwrap();
        std::fs::write(runs_dir(&root).join("graph-cache.json"), "{}").unwrap();
        assert!(list_run_ids(&root).is_empty(), "caches/symlinks not runs");

        // Oversize (sparse) and FIFO records refuse by shape,
        // without reading or hanging.
        let big = record_path(&root, "run-big");
        let file = std::fs::File::create(&big).unwrap();
        file.set_len(RUN_RECORD_MAX_BYTES + 1).unwrap();
        drop(file);
        assert!(load_record(&root, "run-big")
            .unwrap_err()
            .message
            .contains("cap"));
        let fifo = record_path(&root, "run-fifo");
        assert!(std::process::Command::new("mkfifo")
            .arg(&fifo)
            .status()
            .unwrap()
            .success());
        assert!(load_record(&root, "run-fifo")
            .unwrap_err()
            .message
            .contains("not a regular file"));
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn registry_shape_caps_refuse_on_save_and_load() {
        // ADR-211: count caps bind writer and loader alike.
        let root = temp_root("registry-shape");
        let mut record = RunRecord::new("run-cap", "task", "code");
        record.files_touched = vec!["a.rs".to_string(); RUN_RECORD_MAX_FILES_TOUCHED + 1];
        assert!(save_record(&root, &record).is_err());
        record.files_touched.clear();
        save_record(&root, &record).unwrap();
        let path = record_path(&root, "run-cap");
        let mut value: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        value["checkpoints"] = serde_json::json!(vec![
            serde_json::json!({"step": 1, "session_head": null, "at_ms": 1});
            RUN_RECORD_MAX_CHECKPOINTS + 1
        ]);
        std::fs::write(&path, value.to_string()).unwrap();
        assert_eq!(
            load_record(&root, "run-cap").unwrap_err().code,
            "run_record_corrupt"
        );

        // Event count cap: tiny lines past the count refuse.
        std::fs::write(
            events_path(&root, "run-cap"),
            "x\n".repeat(RUN_EVENTS_MAX_COUNT + 1),
        )
        .unwrap();
        assert_eq!(
            read_events(&root, "run-cap").unwrap_err().code,
            "run_log_unreadable"
        );

        // Session parent cap: one node listing over-cap parents
        // refuses instead of running the quadratic dup check.
        let parents: Vec<u64> = (0..=(crate::session::SESSION_MAX_PARENTS as u64)).collect();
        let line = serde_json::json!({
            "id": 1, "parents": parents,
            "kind": {"type": "thought", "text": "x"},
            "content_hash": 0, "state_hash": 0
        });
        std::fs::write(session_path(&root, "run-cap"), format!("{line}\n")).unwrap();
        assert_eq!(
            load_checkpoint_session(&root, "run-cap").unwrap_err().code,
            "run_checkpoint_corrupt"
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn mismatched_record_and_corrupt_checkpoint_fail_closed() {
        // ADR-182: identity and checkpoint integrity are
        // load-time invariants, not caller homework.
        let root = temp_root("identity-corruption");
        let record = RunRecord::new("run-real", "task", "code");
        save_record(&root, &record).unwrap();
        std::fs::copy(
            record_path(&root, "run-real"),
            record_path(&root, "run-other"),
        )
        .unwrap();
        let error = load_record(&root, "run-other").unwrap_err();
        assert_eq!(error.code, "run_record_corrupt");
        assert!(error.message.contains("run-real"), "{}", error.message);

        // Empty checkpoint file: truncated, not usable.
        std::fs::write(session_path(&root, "run-real"), "").unwrap();
        assert_eq!(
            load_checkpoint_session(&root, "run-real").unwrap_err().code,
            "run_checkpoint_corrupt"
        );
        assert!(!has_usable_checkpoint(&root, "run-real"));

        // Tampered trajectory text with stale hashes.
        save_checkpoint_session(&root, "run-real", &checkpoint_session()).unwrap();
        assert!(has_usable_checkpoint(&root, "run-real"));
        let raw = std::fs::read_to_string(session_path(&root, "run-real")).unwrap();
        std::fs::write(
            session_path(&root, "run-real"),
            raw.replace("do a thing", "do a hostile thing"),
        )
        .unwrap();
        assert_eq!(
            load_checkpoint_session(&root, "run-real").unwrap_err().code,
            "run_checkpoint_corrupt"
        );
        assert!(!has_usable_checkpoint(&root, "run-real"));
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn run_ids_are_stable_and_unique() {
        let a = new_run_id("do a thing");
        let b = new_run_id("do a thing");
        assert!(a.starts_with("run-"));
        assert_ne!(a, b, "two runs must not share an id");
    }

    #[test]
    fn run_record_must_state_an_opening_its_writer_made() {
        // ADR-563: the record twin of the run-opening
        // event shape ADR-542 judges. A RunStarted or
        // CostEstimate event stating caps outside the
        // hard bounds, a stale owner of pid zero, or a
        // priced estimate on an invented basis is
        // skipped and counted, but the record stating
        // the same opening was judged nowhere: a crafted
        // record stating a hundred-thousand-step cap, a
        // day-long deadline, a depth of ninety-nine, an
        // owner of pid zero, and a priced estimate
        // validated clean, status certified it, and a
        // resume seeded its limits verbatim from the
        // record, past every bound the roles file and
        // the stated arguments enforce. The writer
        // stamps the limits from the bounded roles file,
        // the defaults, or the bounded stated
        // overrides, the owner from its own process,
        // and the estimate from estimate_cost, which
        // states a zero on a known-free basis or an
        // unknown on a stated basis, never a price; a
        // fresh record states neither estimate field
        // until the estimate lands. The boundary
        // limits, a stated owner with or without its
        // start time, an absent owner pair (pre-ADR-103
        // records), and each stated estimate basis bind
        // as before; the cost cap states any figure,
        // zero meaning no cap.
        let base = || RunRecord::new("run-opening-shape", "task", "code");
        let mut cases: Vec<(RunRecord, &str)> = Vec::new();
        for max_steps in [0, 1001, 100_000] {
            let mut r = base();
            r.max_steps = max_steps;
            cases.push((r, "max_steps"));
        }
        for run_timeout_ms in [0, 999, 3_600_001, 86_400_000] {
            let mut r = base();
            r.run_timeout_ms = run_timeout_ms;
            cases.push((r, "run_timeout_ms"));
        }
        for max_depth in [0, 6, 99] {
            let mut r = base();
            r.max_depth = max_depth;
            cases.push((r, "max_depth"));
        }
        let mut r = base();
        r.owner_pid = Some(0);
        cases.push((r, "owner_pid"));
        let mut r = base();
        r.owner_pid = None;
        r.owner_started_at_ms = Some(1);
        cases.push((r, "owner_started_at_ms"));
        let mut r = base();
        r.estimated_cost_micros = Some(1);
        r.cost_estimate_basis = Some("offline mock makes no Router calls".to_string());
        cases.push((r, "estimated_cost_micros"));
        let mut r = base();
        r.estimated_cost_micros = Some(900_000);
        r.cost_estimate_basis = Some("priced by vibes".to_string());
        cases.push((r, "estimated_cost_micros"));
        let mut r = base();
        r.estimated_cost_micros = Some(0);
        cases.push((r, "cost_estimate_basis"));
        let mut r = base();
        r.estimated_cost_micros = Some(0);
        r.cost_estimate_basis = Some("priced by vibes".to_string());
        cases.push((r, "cost_estimate_basis"));
        let mut r = base();
        r.estimated_cost_micros = Some(0);
        r.cost_estimate_basis = Some(
            "the Router publishes no per-model pricing, so the cost of paid models cannot be estimated"
                .to_string(),
        );
        cases.push((r, "cost_estimate_basis"));
        let mut r = base();
        r.cost_estimate_basis = Some("priced by vibes".to_string());
        cases.push((r, "cost_estimate_basis"));
        let mut r = base();
        r.cost_estimate_basis = Some("offline mock makes no Router calls".to_string());
        cases.push((r, "cost_estimate_basis"));
        for (record, needle) in &cases {
            let error = validate_record_shape(record).unwrap_err();
            assert!(error.contains(needle), "error `{error}` must name {needle}");
            let root = temp_root("record-opening-shape");
            assert!(save_record(&root, record).is_err());
            let _ = std::fs::remove_dir_all(&root);
        }
        // Survivors: the boundary limits, any cost cap,
        // the owner shapes the writer and old records
        // state, the fresh absent estimate pair, and
        // every basis estimate_cost stamps.
        assert!(validate_record_shape(&base()).is_ok());
        let mut r = base();
        r.max_steps = 1;
        r.run_timeout_ms = 1_000;
        r.max_depth = 1;
        r.max_cost_micros = 0;
        assert!(validate_record_shape(&r).is_ok());
        let mut r = base();
        r.max_steps = 1_000;
        r.run_timeout_ms = 3_600_000;
        r.max_depth = 5;
        r.max_cost_micros = u64::MAX;
        assert!(validate_record_shape(&r).is_ok());
        let mut r = base();
        r.owner_started_at_ms = None;
        assert!(validate_record_shape(&r).is_ok());
        let mut r = base();
        r.owner_pid = None;
        r.owner_started_at_ms = None;
        assert!(validate_record_shape(&r).is_ok());
        for basis in [
            "offline mock makes no Router calls",
            "every role this run uses is external \u{2014} the caller supplies them, so Assembly makes no Router calls",
            "every model this run will use is local ($0)",
            "every model this run will use is free or local ($0)",
            "every model this run will use is free via the Router",
        ] {
            let mut r = base();
            // The honest writer shape (ADR-566): the
            // offline basis rides an offline segment.
            r.offline_mock = basis == "offline mock makes no Router calls";
            r.estimated_cost_micros = Some(0);
            r.cost_estimate_basis = Some(basis.to_string());
            assert!(validate_record_shape(&r).is_ok(), "{basis}");
        }
        for basis in [
            "the Router publishes no per-model pricing, so the cost of paid models cannot be estimated"
                .to_string(),
            "role `boss` has no mapped model; its cost is unknown".to_string(),
            "role `code` has no mapped model; its cost is unknown".to_string(),
            "role `debug` has no mapped model; its cost is unknown".to_string(),
            "role `chat` has no mapped model; its cost is unknown".to_string(),
        ] {
            let mut r = base();
            r.estimated_cost_micros = None;
            r.cost_estimate_basis = Some(basis.clone());
            assert!(validate_record_shape(&r).is_ok(), "{basis}");
        }
    }

    #[test]
    fn run_record_must_state_progress_and_an_ending_its_writer_made() {
        // ADR-564: the record twin of the step and
        // terminal event shapes ADR-549 and ADR-546
        // judge. A StepFinished or RunFinished event
        // stating an impossible ending is skipped and
        // counted, but the record stating the same
        // progress was judged nowhere: a crafted record
        // stating checkpoints past its step count in
        // decreasing order, a current step past its
        // steps beside a blank current action, blank
        // and repeated touched files, and a failed
        // ending naming no error validated clean, and
        // status, list, and result certified progress
        // and an ending no writer made. The writer
        // stamps steps, current step, and current
        // action together at a finished step and
        // appends that step's checkpoint (an early
        // checkpoint states the completed count so
        // far), the terminal write stamps the
        // cumulative step count at or past every
        // checkpoint and the deduplicated touched
        // files, and every non-ok terminal write,
        // cancel-finalize included, stamps its stated
        // error beside a stated kind or, for
        // stagnation and the plain refusal, no kind.
        // A chat record's one step beside no current
        // step, repeated checkpoint steps across
        // segments, separator-variant file spellings,
        // and a kindless stagnation or refusal bind as
        // before; checkpoint at_ms states segment
        // elapsed and can fall across a resume, so it
        // is not judged.
        let base = || RunRecord::new("run-progress-shape", "task", "code");
        let checkpoint = |step: u32| RunCheckpoint {
            step,
            session_head: None,
            at_ms: 0,
        };
        let mut cases: Vec<(RunRecord, &str)> = Vec::new();
        let mut r = base();
        r.steps = 2;
        r.checkpoints = vec![checkpoint(5)];
        cases.push((r, "checkpoints"));
        let mut r = base();
        r.steps = 3;
        r.checkpoints = vec![checkpoint(3), checkpoint(2)];
        cases.push((r, "checkpoints"));
        let mut r = base();
        r.steps = 2;
        r.current_step = 5;
        cases.push((r, "current_step"));
        let mut r = base();
        r.steps = 1;
        r.current_step = 1;
        r.current_action = Some("   ".to_string());
        cases.push((r, "current_action"));
        for files in [
            vec!["".to_string()],
            vec!["src/a.rs".to_string(), "src/a.rs".to_string()],
            vec!["src/a.rs".to_string(), "  ".to_string()],
        ] {
            let mut r = base();
            r.files_touched = files;
            cases.push((r, "files_touched"));
        }
        for status in [
            RunStatus::Error,
            RunStatus::Stagnation,
            RunStatus::Cancelled,
            RunStatus::Refused,
            RunStatus::RouterUnreachable,
        ] {
            let mut r = base();
            r.status = status;
            r.finished_at_ms = Some(r.created_at_ms);
            cases.push((r, "error"));
        }
        let mut r = base();
        r.status = RunStatus::Error;
        r.finished_at_ms = Some(r.created_at_ms);
        r.error = Some("   ".to_string());
        cases.push((r, "error"));
        for kind in ["", " cost_cap_exceeded", "cost_cap_exceeded "] {
            let mut r = base();
            r.status = RunStatus::Error;
            r.finished_at_ms = Some(r.created_at_ms);
            r.error = Some("boom".to_string());
            r.error_kind = Some(kind.to_string());
            cases.push((r, "error_kind"));
        }
        for (record, needle) in &cases {
            let error = validate_record_shape(record).unwrap_err();
            assert!(error.contains(needle), "error `{error}` must name {needle}");
            let root = temp_root("record-progress-shape");
            assert!(save_record(&root, record).is_err());
            let _ = std::fs::remove_dir_all(&root);
        }
        // Survivors: the progress and ending shapes the
        // writer stamps.
        assert!(validate_record_shape(&base()).is_ok());
        let mut r = base();
        r.steps = 3;
        r.current_step = 3;
        r.current_action = Some("patch src/a.rs".to_string());
        r.checkpoints = vec![checkpoint(0), checkpoint(1), checkpoint(3)];
        r.files_touched = vec!["src/a.rs".to_string()];
        assert!(validate_record_shape(&r).is_ok());
        let mut r = base();
        r.steps = 2;
        r.current_step = 2;
        r.checkpoints = vec![checkpoint(2), checkpoint(2)];
        assert!(validate_record_shape(&r).is_ok());
        let mut r = base();
        r.steps = 1;
        r.files_touched = vec!["src/a.rs".to_string(), "src\\a.rs".to_string()];
        assert!(validate_record_shape(&r).is_ok());
        let mut r = RunRecord::new("run-progress-shape", "task", "chat");
        r.steps = 1;
        assert!(validate_record_shape(&r).is_ok());
        let mut r = base();
        r.status = RunStatus::Error;
        r.finished_at_ms = Some(r.created_at_ms);
        r.error = Some("cost cap".to_string());
        r.error_kind = Some("cost_cap_exceeded".to_string());
        assert!(validate_record_shape(&r).is_ok());
        let mut r = base();
        r.status = RunStatus::Stagnation;
        r.finished_at_ms = Some(r.created_at_ms);
        r.error = Some("stagnation detected".to_string());
        assert!(validate_record_shape(&r).is_ok());
        let mut r = base();
        r.status = RunStatus::Refused;
        r.finished_at_ms = Some(r.created_at_ms);
        r.error = Some("refused".to_string());
        assert!(validate_record_shape(&r).is_ok());
        let mut r = base();
        r.status = RunStatus::Cancelled;
        r.finished_at_ms = Some(r.created_at_ms);
        r.error = Some("cancelled by operator".to_string());
        r.error_kind = Some("cancelled".to_string());
        assert!(validate_record_shape(&r).is_ok());
        let mut r = base();
        r.status = RunStatus::Ok;
        r.finished_at_ms = Some(r.created_at_ms);
        r.steps = 1;
        r.files_touched = vec!["src/a.rs".to_string()];
        assert!(validate_record_shape(&r).is_ok());
    }

    #[test]
    fn run_record_must_state_steps_its_segments_ran() {
        // ADR-594: the record twin of the engine
        // envelope step ADR-593 judges. A segment
        // runs at most the remaining steps under the
        // bounded 1..=1000 cap, or one step when a
        // lowered cap already sits behind the base
        // count, and each resume states its count
        // before the segment runs, so a record
        // states at most 1000 steps plus one per
        // resume; the validator bound the current
        // step and checkpoints by the step count,
        // never the count itself, so a crafted record
        // stating 99999 steps beside no resume
        // validated clean and list, status, and the
        // digest certified a run no segments ran,
        // and a resume seeded its step cap from the
        // invented count. The cap itself, a lowered
        // cap's one step per resume, and a chat
        // record's one step bind as before; the
        // terminal and receipt logical step state no
        // resume count beside them and stay stated,
        // and a crafted log flooring the seed past
        // the bound refuses at the resume save
        // instead of restamping the invented count.
        let record = |steps: u32, resumes: u32| {
            let mut r = RunRecord::new("run-steps-bound", "task", "code");
            r.steps = steps;
            r.resumes = resumes;
            r
        };
        let impossible = [
            record(1001, 0),
            record(1002, 1),
            record(2000, 5),
            record(99999, 0),
        ];
        let refused = impossible
            .iter()
            .filter(|r| {
                validate_record_shape(r)
                    .err()
                    .is_some_and(|error| error.contains("steps"))
            })
            .count();
        assert_eq!(
            refused,
            impossible.len(),
            "every impossible step count refuses naming it: {refused} of {}",
            impossible.len()
        );
        for r in &impossible {
            let root = temp_root("record-steps-bound");
            assert!(save_record(&root, r).is_err());
            let _ = std::fs::remove_dir_all(&root);
        }
        for (steps, resumes) in [(0, 0), (3, 0), (1000, 0), (1001, 1), (1005, 5)] {
            assert!(
                validate_record_shape(&record(steps, resumes)).is_ok(),
                "steps {steps} beside {resumes} resumes binds"
            );
        }
    }

    #[test]
    fn run_record_must_state_a_current_action_its_step_finished() {
        // ADR-588: the record twin of the step-event
        // label ADR-549 judges, the vocabulary ADR-564
        // named as not re-derived. The sink stamps
        // current_step and current_action together from
        // the StepFinished event, whose action is the
        // engine's own describe label (done, abort,
        // patch/rewrite over a stated file, hashline
        // over a stated file and anchored range, verify
        // over a backticked command) at a step from the
        // first; the validator judged only that a stated
        // action is non-blank, so a crafted record
        // stating current action banana, patching a
        // file, an unanchored hashline, or a done beside
        // current step zero validated clean, and status
        // certified a current step no writer finished.
        // A stated step beside no action binds as
        // before: the terminal write stamps the
        // attempted step count past the last finished
        // step, and the resume floor raises current_step
        // at the counters beside the action the record
        // already states or none.
        let base = || {
            let mut record = RunRecord::new("run-current-action", "task", "code");
            record.steps = 3;
            record.current_step = 3;
            record
        };
        let mut cases: Vec<(RunRecord, &str)> = Vec::new();
        for action in [
            "banana",
            "patching src/a.rs",
            "patch",
            "rewrite",
            "hashline src/a.rs",
            "hashline src/a.rs 1#abcd-2#efgh",
            "verify cargo test",
            "abort",
            "done ",
        ] {
            let mut r = base();
            r.current_action = Some(action.to_string());
            cases.push((r, "current_action"));
        }
        for action in ["done", "patch src/a.rs"] {
            let mut r = base();
            r.current_step = 0;
            r.current_action = Some(action.to_string());
            cases.push((r, "current_action"));
        }
        let refused = cases
            .iter()
            .filter(|(record, needle)| {
                validate_record_shape(record)
                    .err()
                    .is_some_and(|error| error.contains(needle))
            })
            .count();
        assert_eq!(
            refused,
            cases.len(),
            "every impossible current action refuses naming it: {refused} of {}",
            cases.len()
        );
        for (record, _) in &cases {
            let root = temp_root("record-current-action");
            assert!(save_record(&root, record).is_err());
            let _ = std::fs::remove_dir_all(&root);
        }
        // Survivors: every label the sink stamps, and
        // the no-action shapes the terminal write and
        // the resume floor leave.
        for action in [
            "done",
            "abort: scope denied",
            "patch src/a.rs",
            "rewrite src/a.rs",
            "hashline src/a.rs 1#ABCD-2#EF01",
            "verify `cargo test`",
        ] {
            let mut r = base();
            r.current_action = Some(action.to_string());
            assert!(validate_record_shape(&r).is_ok(), "{action}");
        }
        assert!(validate_record_shape(&base()).is_ok());
        let mut r = base();
        r.current_step = 0;
        assert!(validate_record_shape(&r).is_ok());
    }

    #[test]
    fn run_record_must_state_a_stop_its_ending_stamped() {
        // ADR-565: the record twin of the terminal
        // event shape ADR-546 judges. A RunCancelled
        // event stating a budget stop is skipped and
        // counted, and a RunFinished event stating a
        // budget stop with no budget kind likewise,
        // but the record stating the same ending was
        // judged nowhere beyond the complete/ok pair:
        // a crafted cancelled record stating a
        // budget-exhausted stop validated clean, and
        // status derived a raise-the-cap next action
        // for a run the operator cancelled, while a
        // stagnation record stating a transport
        // category and a refused record stating a
        // budget category certified endings no writer
        // stamped. The writer shape: finalize stamps
        // the stop reason the typed ending proves
        // (a budget stop always beside its kind) and
        // the exact failure category, or the category
        // the stop reason proves where no exact label
        // exists; cancel-finalize and pre-ADR-061
        // records state neither, and a pre-ADR-157
        // record states the stop with no category.
        // The eval-only slice_coverage category is
        // never stamped on a record, and the
        // stagnation categories ride only a stagnation
        // ending. An error ending stating a cancelled
        // stop binds as before: a chat ask cancelled
        // mid-completion finalizes as error.
        let terminal = |status: RunStatus| {
            let mut r = RunRecord::new("run-stop-shape", "task", "code");
            r.status = status;
            r.finished_at_ms = Some(r.created_at_ms);
            if status != RunStatus::Ok {
                r.error = Some("ended".to_string());
            }
            r
        };
        let mut cases: Vec<(RunRecord, &str)> = Vec::new();
        let mut r = terminal(RunStatus::Error);
        r.stop_reason = Some(StopReason::BudgetExhausted);
        cases.push((r, "budget_kind"));
        let mut r = terminal(RunStatus::Cancelled);
        r.stop_reason = Some(StopReason::BudgetExhausted);
        r.budget_kind = Some(BudgetKind::Cost);
        cases.push((r, "stop_reason"));
        let mut r = terminal(RunStatus::Cancelled);
        r.stop_reason = Some(StopReason::Cancelled);
        r.failure_category = Some(FailureCategory::Transport);
        cases.push((r, "failure_category"));
        let mut r = terminal(RunStatus::Cancelled);
        r.failure_category = Some(FailureCategory::Cancelled);
        cases.push((r, "failure_category"));
        let mut r = terminal(RunStatus::Stagnation);
        r.stop_reason = Some(StopReason::BudgetExhausted);
        r.budget_kind = Some(BudgetKind::Steps);
        cases.push((r, "stop_reason"));
        let mut r = terminal(RunStatus::Stagnation);
        r.stop_reason = Some(StopReason::Cancelled);
        cases.push((r, "stop_reason"));
        let mut r = terminal(RunStatus::Stagnation);
        r.stop_reason = Some(StopReason::VerificationFailed);
        r.failure_category = Some(FailureCategory::Transport);
        cases.push((r, "failure_category"));
        let mut r = terminal(RunStatus::RouterUnreachable);
        r.stop_reason = Some(StopReason::ScopeDenied);
        cases.push((r, "stop_reason"));
        let mut r = terminal(RunStatus::RouterUnreachable);
        r.stop_reason = Some(StopReason::UpstreamUnavailable);
        r.failure_category = Some(FailureCategory::Budget);
        cases.push((r, "failure_category"));
        let mut r = terminal(RunStatus::Refused);
        r.stop_reason = Some(StopReason::BudgetExhausted);
        r.budget_kind = Some(BudgetKind::Cost);
        cases.push((r, "stop_reason"));
        let mut r = terminal(RunStatus::Refused);
        r.stop_reason = Some(StopReason::Other);
        r.failure_category = Some(FailureCategory::Budget);
        cases.push((r, "failure_category"));
        let mut r = terminal(RunStatus::Refused);
        r.stop_reason = Some(StopReason::Other);
        r.failure_category = Some(FailureCategory::Transport);
        cases.push((r, "failure_category"));
        let mut r = terminal(RunStatus::Error);
        r.stop_reason = Some(StopReason::BudgetExhausted);
        r.budget_kind = Some(BudgetKind::Cost);
        r.failure_category = Some(FailureCategory::Transport);
        cases.push((r, "failure_category"));
        let mut r = terminal(RunStatus::Error);
        r.stop_reason = Some(StopReason::Other);
        r.failure_category = Some(FailureCategory::SliceCoverage);
        cases.push((r, "failure_category"));
        let mut r = terminal(RunStatus::Error);
        r.stop_reason = Some(StopReason::VerificationFailed);
        r.failure_category = Some(FailureCategory::StagnationIdentical);
        cases.push((r, "failure_category"));
        let mut r = terminal(RunStatus::Error);
        r.failure_category = Some(FailureCategory::Transport);
        cases.push((r, "failure_category"));
        let mut r = terminal(RunStatus::Error);
        r.stop_reason = Some(StopReason::ReviewRejected);
        r.failure_category = Some(FailureCategory::GateFailure);
        cases.push((r, "failure_category"));
        let mut r = terminal(RunStatus::Error);
        r.stop_reason = Some(StopReason::VerificationFailed);
        r.failure_category = Some(FailureCategory::ReviewReject);
        cases.push((r, "failure_category"));
        for (record, needle) in &cases {
            let error = validate_record_shape(record).unwrap_err();
            assert!(error.contains(needle), "error `{error}` must name {needle}");
            let root = temp_root("record-stop-shape");
            assert!(save_record(&root, record).is_err());
            let _ = std::fs::remove_dir_all(&root);
        }
        // Survivors: the stop and category pairs the
        // writer stamps, the absent pairs old records
        // and cancel-finalize state, and the stop
        // stated with no category a pre-ADR-157
        // record states.
        let survivors: Vec<RunRecord> = {
            let mut all = Vec::new();
            let mut r = terminal(RunStatus::Ok);
            r.stop_reason = Some(StopReason::Complete);
            all.push(r);
            all.push(terminal(RunStatus::Ok));
            let mut r = terminal(RunStatus::Error);
            r.stop_reason = Some(StopReason::BudgetExhausted);
            r.budget_kind = Some(BudgetKind::Cost);
            r.failure_category = Some(FailureCategory::Budget);
            all.push(r);
            let mut r = terminal(RunStatus::Error);
            r.stop_reason = Some(StopReason::BudgetExhausted);
            r.budget_kind = Some(BudgetKind::Deadline);
            all.push(r);
            let mut r = terminal(RunStatus::Cancelled);
            r.stop_reason = Some(StopReason::Cancelled);
            r.failure_category = Some(FailureCategory::Cancelled);
            all.push(r);
            all.push(terminal(RunStatus::Cancelled));
            let mut r = terminal(RunStatus::Stagnation);
            r.stop_reason = Some(StopReason::VerificationFailed);
            r.failure_category = Some(FailureCategory::StagnationIdentical);
            all.push(r);
            let mut r = terminal(RunStatus::Stagnation);
            r.stop_reason = Some(StopReason::Other);
            r.failure_category = Some(FailureCategory::GatePressure);
            all.push(r);
            all.push(terminal(RunStatus::Stagnation));
            let mut r = terminal(RunStatus::RouterUnreachable);
            r.stop_reason = Some(StopReason::UpstreamUnavailable);
            r.failure_category = Some(FailureCategory::Transport);
            all.push(r);
            all.push(terminal(RunStatus::RouterUnreachable));
            let mut r = terminal(RunStatus::Refused);
            r.stop_reason = Some(StopReason::Other);
            r.failure_category = Some(FailureCategory::Unclassified);
            all.push(r);
            let mut r = terminal(RunStatus::Refused);
            r.stop_reason = Some(StopReason::UpstreamUnavailable);
            r.failure_category = Some(FailureCategory::Transport);
            all.push(r);
            all.push(terminal(RunStatus::Refused));
            let mut r = terminal(RunStatus::Error);
            r.stop_reason = Some(StopReason::ReviewRejected);
            r.failure_category = Some(FailureCategory::CriterionUnmet);
            all.push(r);
            let mut r = terminal(RunStatus::Error);
            r.stop_reason = Some(StopReason::VerificationFailed);
            r.failure_category = Some(FailureCategory::GateFailure);
            all.push(r);
            let mut r = terminal(RunStatus::Error);
            r.stop_reason = Some(StopReason::Other);
            r.failure_category = Some(FailureCategory::Unclassified);
            all.push(r);
            let mut r = terminal(RunStatus::Error);
            r.stop_reason = Some(StopReason::Cancelled);
            r.failure_category = Some(FailureCategory::Cancelled);
            all.push(r);
            all
        };
        for record in &survivors {
            assert!(
                validate_record_shape(record).is_ok(),
                "status {} stop {:?} category {:?} must bind",
                record.status.as_str(),
                record.stop_reason,
                record.failure_category
            );
        }
    }

    #[test]
    fn run_record_must_state_an_error_kind_its_ending_stamped() {
        // ADR-571: the error-kind vocabulary ADR-564
        // and ADR-565 named as their residual. The
        // record judged a stated kind's shape, never
        // the ending it names: a crafted stagnation
        // record stating a cost-cap kind, a cancelled
        // record stating a deadline kind, and an
        // error record stating an invented kind
        // beside a scope stop validated clean, and
        // status certified two endings at once. The
        // writer shape: finalize stamps the kind the
        // typed ending proves (the engine/chat kinds
        // beside an error, no kind beside stagnation,
        // `cancelled` beside a cancellation,
        // `router_unreachable` beside an unreachable
        // Router, and the structured refusal codes
        // beside a refusal), each beside the stop it
        // proves; cancel-finalize and old records may
        // state no kind.
        let terminal = |status: RunStatus| {
            let mut r = RunRecord::new("run-kind-shape", "task", "code");
            r.status = status;
            r.finished_at_ms = Some(r.created_at_ms);
            r.error = Some("ended".to_string());
            r
        };
        let mut cases: Vec<RunRecord> = Vec::new();
        for (status, kind) in [
            (RunStatus::Stagnation, "cost_cap_exceeded"),
            (RunStatus::Stagnation, "error"),
            (RunStatus::Cancelled, "deadline_exceeded"),
            (RunStatus::Cancelled, "error"),
            (RunStatus::RouterUnreachable, "error"),
            (RunStatus::RouterUnreachable, "cancelled"),
            (RunStatus::Error, "banana"),
            (RunStatus::Error, "gate_failed"),
            (RunStatus::Error, "router_unreachable"),
            (RunStatus::Error, "unknown_model"),
            (RunStatus::Error, "caller_step_failed"),
            (RunStatus::Refused, "error"),
            (RunStatus::Refused, "cancelled"),
            (RunStatus::Refused, "banana"),
        ] {
            let mut r = terminal(status);
            r.error_kind = Some(kind.to_string());
            cases.push(r);
        }
        for (kind, stop, budget) in [
            ("cost_cap_exceeded", StopReason::ScopeDenied, None),
            (
                "cost_cap_exceeded",
                StopReason::BudgetExhausted,
                Some(BudgetKind::Deadline),
            ),
            (
                "deadline_exceeded",
                StopReason::BudgetExhausted,
                Some(BudgetKind::Steps),
            ),
            ("scope_denied", StopReason::Other, None),
            ("cancelled", StopReason::Other, None),
            ("role_external", StopReason::ScopeDenied, None),
            ("error", StopReason::Cancelled, None),
            ("error", StopReason::ScopeDenied, None),
            ("error", StopReason::BudgetExhausted, Some(BudgetKind::Cost)),
        ] {
            let mut r = terminal(RunStatus::Error);
            r.error_kind = Some(kind.to_string());
            r.stop_reason = Some(stop);
            r.budget_kind = budget;
            cases.push(r);
        }
        for (kind, stop) in [
            ("unknown_model", StopReason::UpstreamUnavailable),
            ("local_unavailable", StopReason::Other),
            ("invalid_router_endpoint", StopReason::UpstreamUnavailable),
        ] {
            let mut r = terminal(RunStatus::Refused);
            r.error_kind = Some(kind.to_string());
            r.stop_reason = Some(stop);
            cases.push(r);
        }
        for record in &cases {
            let error = validate_record_shape(record).unwrap_err();
            assert!(
                error.contains("error_kind"),
                "error `{error}` must name error_kind (status {} kind {:?} stop {:?})",
                record.status.as_str(),
                record.error_kind,
                record.stop_reason
            );
            let root = temp_root("record-kind-shape");
            assert!(save_record(&root, record).is_err());
            let _ = std::fs::remove_dir_all(&root);
        }
        // Survivors: every kind/stop pair the writer
        // stamps, and the absent kind old records and
        // cancel-finalize state.
        let mut survivors: Vec<RunRecord> = Vec::new();
        for status in [
            RunStatus::Error,
            RunStatus::Stagnation,
            RunStatus::Cancelled,
            RunStatus::RouterUnreachable,
            RunStatus::Refused,
        ] {
            survivors.push(terminal(status));
        }
        for (kind, stop, budget) in [
            (
                "cost_cap_exceeded",
                Some(StopReason::BudgetExhausted),
                Some(BudgetKind::Cost),
            ),
            (
                "deadline_exceeded",
                Some(StopReason::BudgetExhausted),
                Some(BudgetKind::Deadline),
            ),
            ("scope_denied", Some(StopReason::ScopeDenied), None),
            ("cancelled", Some(StopReason::Cancelled), None),
            ("role_external", Some(StopReason::Other), None),
            ("error", Some(StopReason::VerificationFailed), None),
            ("error", Some(StopReason::UpstreamUnavailable), None),
            (
                "error",
                Some(StopReason::BudgetExhausted),
                Some(BudgetKind::Steps),
            ),
            ("error", None, None),
            ("cost_cap_exceeded", None, None),
        ] {
            let mut r = terminal(RunStatus::Error);
            r.error_kind = Some(kind.to_string());
            r.stop_reason = stop;
            r.budget_kind = budget;
            survivors.push(r);
        }
        for (kind, stop) in [
            ("invalid_router_endpoint", StopReason::Other),
            ("invalid_models_timeout", StopReason::Other),
            ("unknown_model", StopReason::Other),
            ("local_unavailable", StopReason::UpstreamUnavailable),
        ] {
            let mut r = terminal(RunStatus::Refused);
            r.error_kind = Some(kind.to_string());
            r.stop_reason = Some(stop);
            survivors.push(r);
        }
        let mut r = terminal(RunStatus::Cancelled);
        r.error_kind = Some("cancelled".to_string());
        survivors.push(r);
        let mut r = terminal(RunStatus::RouterUnreachable);
        r.error_kind = Some("router_unreachable".to_string());
        r.stop_reason = Some(StopReason::UpstreamUnavailable);
        survivors.push(r);
        for record in &survivors {
            assert!(
                validate_record_shape(record).is_ok(),
                "status {} kind {:?} stop {:?} must bind",
                record.status.as_str(),
                record.error_kind,
                record.stop_reason
            );
        }
    }

    #[test]
    fn run_record_must_state_an_offline_flag_its_estimate_priced() {
        // ADR-566: the offline flag coherence the
        // record opening left as its residual
        // (ADR-563). The estimate was judged as a
        // pair, but never against the flag: a crafted
        // online record stating the offline basis
        // validated clean and certified a free
        // opening its segment never priced, while an
        // offline record stating a free-via-Router
        // or unknown basis certified an estimate no
        // offline segment stamps. The writer shape:
        // the flag stamps from the request and every
        // resume segment inherits it, and
        // estimate_cost stamps the offline basis
        // exactly when the flag is set, beside the
        // fresh record's absent pair before the
        // estimate lands. The estimate is still not
        // re-derived from the advertised models, and
        // an offline record's spend, usage, fallback,
        // and baseline stay unjudged: the
        // resume-seeding fixtures seed online segment
        // shapes into offline records to exercise
        // seeding without a Router, and judging those
        // fields needs the fixtures rebuilt on a mock
        // Router first.
        let offline = || {
            let mut r = RunRecord::new("run-offline-shape", "task", "code");
            r.offline_mock = true;
            r
        };
        let mut cases: Vec<(RunRecord, &str)> = Vec::new();
        let mut r = offline();
        r.estimated_cost_micros = Some(0);
        r.cost_estimate_basis =
            Some("every model this run will use is free via the Router".to_string());
        cases.push((r, "cost_estimate_basis"));
        let mut r = offline();
        r.cost_estimate_basis = Some(
            "the Router publishes no per-model pricing, so the cost of paid models cannot be estimated"
                .to_string(),
        );
        cases.push((r, "cost_estimate_basis"));
        let mut r = offline();
        r.cost_estimate_basis =
            Some("role `code` has no mapped model; its cost is unknown".to_string());
        cases.push((r, "cost_estimate_basis"));
        let mut r = RunRecord::new("run-offline-shape", "task", "code");
        r.estimated_cost_micros = Some(0);
        r.cost_estimate_basis = Some("offline mock makes no Router calls".to_string());
        cases.push((r, "cost_estimate_basis"));
        for (record, needle) in &cases {
            let error = validate_record_shape(record).unwrap_err();
            assert!(error.contains(needle), "error `{error}` must name {needle}");
            let root = temp_root("record-offline-shape");
            assert!(save_record(&root, record).is_err());
            let _ = std::fs::remove_dir_all(&root);
        }
        // Survivors: the fresh absent estimate pair
        // under either flag, the offline segment's
        // stated basis, every online basis beside an
        // online flag, and the offline spend and
        // fallback shapes the residual leaves
        // unjudged.
        assert!(validate_record_shape(&offline()).is_ok());
        assert!(
            validate_record_shape(&RunRecord::new("run-offline-shape", "task", "code")).is_ok()
        );
        let mut r = offline();
        r.estimated_cost_micros = Some(0);
        r.cost_estimate_basis = Some("offline mock makes no Router calls".to_string());
        r.usage_by_role = Some(BTreeMap::new());
        assert!(validate_record_shape(&r).is_ok());
        let mut r = RunRecord::new("run-offline-shape", "task", "code");
        r.estimated_cost_micros = Some(0);
        r.cost_estimate_basis =
            Some("every model this run will use is free via the Router".to_string());
        assert!(validate_record_shape(&r).is_ok());
        let mut r = RunRecord::new("run-offline-shape", "task", "code");
        r.cost_estimate_basis = Some(
            "the Router publishes no per-model pricing, so the cost of paid models cannot be estimated"
                .to_string(),
        );
        assert!(validate_record_shape(&r).is_ok());
        let mut r = offline();
        r.estimated_cost_micros = Some(0);
        r.cost_estimate_basis = Some("offline mock makes no Router calls".to_string());
        r.cost_micros = 1;
        r.measured_cost_micros = Some(1);
        r.fallback_models
            .insert("code".to_string(), "fallback-model".to_string());
        assert!(validate_record_shape(&r).is_ok());
    }

    #[test]
    fn record_round_trips() {
        let root = temp_root("roundtrip");
        let mut record = RunRecord::new("run-abc", "do a thing", "code");
        record.steps = 3;
        record.cost_micros = 42;
        save_record(&root, &record).unwrap();
        let loaded = load_record(&root, "run-abc").unwrap();
        assert_eq!(loaded.steps, 3);
        assert_eq!(loaded.cost_micros, 42);
        assert_eq!(loaded.status, RunStatus::Running);
        assert_eq!(list_run_ids(&root), vec!["run-abc".to_string()]);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn fallback_models_round_trip_and_old_records_default_empty() {
        // ADR-049: the sticky-fallback map persists in the record;
        // a record written before the field existed (no key at
        // all) loads with an empty map and resumes on the primary.
        let root = temp_root("fallback-record");
        let mut record = RunRecord::new("run-fb", "do a thing", "code");
        record
            .fallback_models
            .insert("code".to_string(), "fallback-model".to_string());
        save_record(&root, &record).unwrap();
        let loaded = load_record(&root, "run-fb").unwrap();
        assert_eq!(
            loaded.fallback_models.get("code").map(|s| s.as_str()),
            Some("fallback-model")
        );
        // Strip the key: the pre-ADR-049 on-disk shape.
        let path = record_path(&root, "run-fb");
        let text = std::fs::read_to_string(&path).unwrap();
        let mut value: serde_json::Value = serde_json::from_str(&text).unwrap();
        value
            .as_object_mut()
            .unwrap()
            .remove("fallback_models")
            .expect("the field was serialized");
        std::fs::write(&path, serde_json::to_string_pretty(&value).unwrap()).unwrap();
        let loaded = load_record(&root, "run-fb").unwrap();
        assert!(loaded.fallback_models.is_empty());
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn unknown_run_suggests_a_known_id() {
        let root = temp_root("unknown");
        let record = RunRecord::new("run-9f2c41ab77", "do a thing", "code");
        save_record(&root, &record).unwrap();
        let err = load_record(&root, "run-9f2c").unwrap_err();
        assert_eq!(err.code, "unknown_run");
        assert_eq!(err.suggestions, vec!["run-9f2c41ab77".to_string()]);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn stale_running_reads_as_interrupted() {
        let root = temp_root("stale");
        let mut record = RunRecord::new("run-old", "do a thing", "code");
        record.last_heartbeat_ms = now_ms().saturating_sub(RUN_STALE_MS + 1);
        save_record(&root, &record).unwrap();
        let loaded = load_record(&root, "run-old").unwrap();
        assert_eq!(loaded.effective_status(now_ms()), RunStatus::Interrupted);
        assert!(loaded.is_resumable(now_ms()));
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn legacy_run_json_with_unknown_fields_still_reads_leniently() {
        // ADR-085 boundary: strict exact-key decoding applies to
        // live model envelopes only. A recorded run file carrying
        // fields this build does not know (written by a newer or
        // older build) must still load, summarize (`runs show`),
        // and diff (`runs diff`) — never reject history.
        let root = temp_root("legacy-unknown-fields");
        std::fs::create_dir_all(root.join("src")).unwrap();
        std::fs::write(root.join("src/a.rs"), "one\n").unwrap();
        let mut record = RunRecord::new("run-legacy", "do a thing", "code");
        record.status = RunStatus::Ok;
        record.files_touched = vec!["src/a.rs".to_string()];
        record.finished_at_ms = Some(record.started_at_ms);
        save_record(&root, &record).unwrap();
        // Inject unknown fields at the top level and nested.
        let path = record_path(&root, "run-legacy");
        let text = std::fs::read_to_string(&path).unwrap();
        let mut value: serde_json::Value = serde_json::from_str(&text).unwrap();
        value["future_field"] = serde_json::json!({"nested": [1, 2, 3]});
        value["another_unknown"] = serde_json::json!("from a newer build");
        std::fs::write(&path, serde_json::to_string_pretty(&value).unwrap()).unwrap();
        // An event line with an unknown field, too.
        {
            use std::io::Write;
            let dir = runs_dir(&root);
            std::fs::create_dir_all(&dir).unwrap();
            let mut f = std::fs::File::create(events_path(&root, "run-legacy")).unwrap();
            writeln!(
                f,
                "{{\"run_id\":\"run-legacy\",\"step\":1,\"at_ms\":5,\"type\":\"step_started\",\"action\":\"patch src/a.rs\",\"role\":\"code\",\"future_field\":true}}"
            )
            .unwrap();
        }
        let loaded = load_record(&root, "run-legacy").expect("legacy record loads");
        assert_eq!(loaded.run_id, "run-legacy");
        let summary = summarize_run(&root, "run-legacy").expect("runs show summarizes");
        assert_eq!(summary.run_id, "run-legacy");
        let diff = run_diff(&root, "run-legacy").expect("runs diff reads");
        assert_eq!(diff.files_unavailable, 1, "no before-image, honestly noted");
        let (events, skipped) = read_events(&root, "run-legacy").expect("events read");
        assert_eq!(events.len(), 1);
        assert_eq!(skipped, 0);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn fresh_running_is_not_interrupted() {
        let record = RunRecord::new("run-new", "do a thing", "code");
        assert_eq!(record.effective_status(now_ms()), RunStatus::Running);
        assert!(!record.is_resumable(now_ms()));
    }

    #[test]
    fn cancel_finalizes_a_stale_run_and_requests_a_live_one() {
        let root = temp_root("cancel");
        // Stale: finalized on the spot.
        let mut stale = RunRecord::new("run-stale", "do a thing", "code");
        stale.last_heartbeat_ms = now_ms().saturating_sub(RUN_STALE_MS + 1);
        save_record(&root, &stale).unwrap();
        assert_eq!(
            request_cancel(&root, "run-stale").unwrap(),
            CancelOutcome::FinalizedCancelled
        );
        assert_eq!(
            load_record(&root, "run-stale").unwrap().status,
            RunStatus::Cancelled
        );
        // Live: marker written, record untouched.
        let live = RunRecord::new("run-live", "do a thing", "code");
        save_record(&root, &live).unwrap();
        assert_eq!(
            request_cancel(&root, "run-live").unwrap(),
            CancelOutcome::Requested
        );
        assert!(cancel_path(&root, "run-live").exists());
        assert_eq!(
            load_record(&root, "run-live").unwrap().status,
            RunStatus::Running
        );
        // Terminal: refused.
        let err = request_cancel(&root, "run-stale").unwrap_err();
        assert_eq!(err.code, "run_not_running");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[cfg(unix)]
    #[test]
    fn cancel_marker_symlink_refuses_and_never_counts() {
        // ADR-218: a seeded marker symlink truncated the
        // outside file it named on `agent cancel`, a dangling
        // one created it, and the poll counted a symlink to
        // an existing file as a cancel request.
        let root = temp_root("cancel-symlink");
        let live = RunRecord::new("run-live", "do a thing", "code");
        save_record(&root, &live).unwrap();
        let victim = root.join("victim.txt");
        std::fs::write(&victim, "victim\n").unwrap();
        let marker = cancel_path(&root, "run-live");
        std::os::unix::fs::symlink(&victim, &marker).unwrap();
        assert!(
            !cancel_marker_present(&marker),
            "symlink marker must not count as a request"
        );
        let err = request_cancel(&root, "run-live").unwrap_err();
        assert_eq!(err.code, "cancel_marker_refused");
        assert_eq!(std::fs::read_to_string(&victim).unwrap(), "victim\n");

        // Dangling symlink: refused, target never created.
        std::fs::remove_file(&marker).unwrap();
        let ghost = root.join("ghost.txt");
        std::os::unix::fs::symlink(&ghost, &marker).unwrap();
        let err = request_cancel(&root, "run-live").unwrap_err();
        assert_eq!(err.code, "cancel_marker_refused");
        assert!(!ghost.exists(), "dangling marker target was created");

        // A real marker still requests, and counts.
        std::fs::remove_file(&marker).unwrap();
        assert_eq!(
            request_cancel(&root, "run-live").unwrap(),
            CancelOutcome::Requested
        );
        assert!(cancel_marker_present(&marker));
        // Asking again is the same request, not an error.
        assert_eq!(
            request_cancel(&root, "run-live").unwrap(),
            CancelOutcome::Requested
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    fn dead_pid() -> u32 {
        // A child that has exited and been reaped: its pid is
        // dead (immediate reuse is possible in principle, but
        // the recorded start time below also mismatches then).
        let mut child = std::process::Command::new(if cfg!(windows) { "cmd" } else { "true" })
            .args(if cfg!(windows) {
                vec!["/C", "exit", "0"]
            } else {
                vec![]
            })
            .spawn()
            .expect("spawn short-lived child");
        let pid = child.id();
        let _ = child.wait();
        pid
    }

    #[test]
    fn dead_owner_with_fresh_heartbeat_recovers_without_manual_edit() {
        // ADR-103 (wave-19 dogfood): a killed process left
        // `running` + `.lock` with a fresh heartbeat; resume
        // refused and cancel wrote a marker nobody polled, so a
        // manual state edit was required. A provably dead owner
        // now reads interrupted at once and cancel finalizes,
        // removes the lock, and logs the structured recovery.
        let root = temp_root("dead-owner");
        let pid = dead_pid();
        let mut record = RunRecord::new("run-killed", "do a thing", "code");
        record.owner_pid = Some(pid);
        record.owner_started_at_ms = Some(1);
        record.last_heartbeat_ms = now_ms();
        save_record(&root, &record).unwrap();
        std::fs::create_dir_all(runs_dir(&root)).unwrap();
        std::fs::write(
            run_lock_path(&root),
            serde_json::json!({
                "pid": pid,
                "run_id": "run-killed",
                "holder": "agent-run",
                "acquired_at_ms": now_ms(),
                "heartbeat_ms": now_ms(),
                "proc_started_at_ms": 1,
            })
            .to_string(),
        )
        .unwrap();
        let loaded = load_record(&root, "run-killed").unwrap();
        assert_eq!(loaded.effective_status(now_ms()), RunStatus::Interrupted);
        assert!(loaded.is_resumable(now_ms()));
        assert!(loaded.dead_owner_reason().is_some());
        assert_eq!(
            request_cancel(&root, "run-killed").unwrap(),
            CancelOutcome::FinalizedCancelled
        );
        let after = load_record(&root, "run-killed").unwrap();
        assert_eq!(after.status, RunStatus::Cancelled);
        assert!(
            after
                .error
                .as_deref()
                .is_some_and(|e| e.contains("stale run recovered")),
            "{:?}",
            after.error
        );
        assert!(!run_lock_path(&root).exists(), "dead holder's lock removed");
        let (events, _) = read_events(&root, "run-killed").unwrap();
        assert!(events.iter().any(|e| matches!(
            &e.kind,
            AgentEventKind::StaleRunRecovered {
                previous_owner_pid: Some(p),
                ..
            } if *p == pid
        )));
        let summary = summarize_run(&root, "run-killed").unwrap();
        assert_eq!(summary.stale_recoveries, 1);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn legacy_record_without_owner_recovers_via_dead_lock_holder() {
        // ADR-103: pre-owner-field records carry no pid, but the
        // workspace lock does. Summary reads interrupted and
        // cancel finalizes instead of marking a dead run.
        let root = temp_root("dead-lock-owner");
        let pid = dead_pid();
        let mut record = RunRecord::new("run-legacy-killed", "do a thing", "code");
        record.owner_pid = None;
        record.owner_started_at_ms = None;
        record.last_heartbeat_ms = now_ms();
        save_record(&root, &record).unwrap();
        std::fs::create_dir_all(runs_dir(&root)).unwrap();
        std::fs::write(
            run_lock_path(&root),
            serde_json::json!({
                "pid": pid,
                "run_id": "run-legacy-killed",
                "holder": "agent-run",
                "acquired_at_ms": now_ms(),
                "heartbeat_ms": now_ms(),
            })
            .to_string(),
        )
        .unwrap();
        assert!(dead_lock_owner_reason(&root, "run-legacy-killed").is_some());
        assert!(dead_lock_owner_reason(&root, "run-other").is_none());
        let summary = summarize_run(&root, "run-legacy-killed").unwrap();
        assert_eq!(summary.status, "interrupted");
        assert_eq!(
            request_cancel(&root, "run-legacy-killed").unwrap(),
            CancelOutcome::FinalizedCancelled
        );
        assert!(!run_lock_path(&root).exists());
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn interrupted_run_with_checkpoint_next_action_is_resume() {
        // ADR-151 cold-drive: process died, checkpoint loads —
        // the structured next move is resume, not inspect.
        // Without a checkpoint it stays inspect (no resume lie).
        let root = temp_root("interrupted-next-action");
        let mut record = RunRecord::new("run-died", "do a thing", "code");
        record.last_heartbeat_ms = 0;
        save_record(&root, &record).unwrap();
        let now = now_ms();
        assert_eq!(record.effective_status(now), RunStatus::Interrupted);
        let (_, _, resumable, action, _) = derive_run_next_action(&root, &record, now);
        assert!(!resumable);
        assert_eq!(action, NextAction::Inspect);
        save_checkpoint_session(&root, "run-died", &checkpoint_session()).unwrap();
        let (reason, _, resumable, action, detail) = derive_run_next_action(&root, &record, now);
        assert_eq!(reason, StopReason::Other);
        assert!(resumable);
        assert_eq!(action, NextAction::Resume);
        assert!(
            detail.contains("vibe-assembly-agent resume run-died"),
            "{detail}"
        );
        let summary = summarize_run(&root, "run-died").unwrap();
        assert_eq!(summary.next_action, NextAction::Resume);
        assert!(summary.resumable);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn upstream_unavailable_detail_names_preflight_and_resume() {
        // ADR-170: gateway died mid-run (wave-83 eval shape).
        // Every upstream shape names the doctor preflight and
        // the exact next command; patched work is never sent
        // back to a blind fresh run.
        let root = temp_root("upstream-next-action");
        let now = now_ms();

        // Mid-run death, checkpoint loads: preflight, then resume.
        let mut record = RunRecord::new("run-upstream", "do a thing", "code");
        record.status = RunStatus::Error;
        record.error = Some("router unreachable".to_string());
        record.stop_reason = Some(StopReason::UpstreamUnavailable);
        record.patches = 2;
        record.finished_at_ms = Some(record.started_at_ms);
        save_record(&root, &record).unwrap();
        save_checkpoint_session(&root, "run-upstream", &checkpoint_session()).unwrap();
        let (reason, _, resumable, action, detail) = derive_run_next_action(&root, &record, now);
        assert_eq!(reason, StopReason::UpstreamUnavailable);
        assert!(resumable);
        assert_eq!(action, NextAction::Resume);
        assert!(
            detail.contains("vibe-assembly-agent doctor --json"),
            "{detail}"
        );
        assert!(
            detail.contains("vibe-assembly-agent resume run-upstream"),
            "{detail}"
        );
        assert!(detail.contains("do not start a fresh run"), "{detail}");
        assert!(!detail.contains('\n'), "{detail}");
        let summary = summarize_run(&root, "run-upstream").unwrap();
        assert_eq!(summary.next_action_detail, detail);

        // Mid-run death, no checkpoint, work patched: verify
        // the patched work before any fresh run.
        let mut record = RunRecord::new("run-upstream-lost", "do a thing", "code");
        record.status = RunStatus::Error;
        record.error = Some("router unreachable".to_string());
        record.finished_at_ms = Some(record.started_at_ms);
        record.stop_reason = Some(StopReason::UpstreamUnavailable);
        record.patches = 1;
        save_record(&root, &record).unwrap();
        let (_, _, resumable, action, detail) = derive_run_next_action(&root, &record, now);
        assert!(!resumable);
        assert_eq!(action, NextAction::Inspect);
        assert!(
            detail.contains("vibe-assembly-agent doctor --json"),
            "{detail}"
        );
        assert!(
            detail.contains("vibe-assembly-agent runs show run-upstream-lost"),
            "{detail}"
        );
        assert!(
            detail.contains("verify it before starting a fresh run"),
            "{detail}"
        );

        // Pre-flight refusal, nothing patched: fresh run only
        // after the preflight passes.
        let mut record = RunRecord::new("run-upstream-pre", "do a thing", "code");
        record.status = RunStatus::RouterUnreachable;
        record.error = Some("router unreachable".to_string());
        record.finished_at_ms = Some(record.started_at_ms);
        save_record(&root, &record).unwrap();
        let (reason, _, resumable, action, detail) = derive_run_next_action(&root, &record, now);
        assert_eq!(reason, StopReason::UpstreamUnavailable);
        assert!(!resumable);
        assert_eq!(action, NextAction::Inspect);
        assert!(
            detail.contains("vibe-assembly-agent doctor --json"),
            "{detail}"
        );
        assert!(detail.contains("nothing was patched"), "{detail}");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn reused_pid_is_not_mistaken_for_the_live_owner() {
        // ADR-103: same pid, different recorded start time =
        // the owner died and the pid was recycled. The lock is
        // stealable and the record reads interrupted even though
        // the pid is alive (it is this test process).
        let root = temp_root("pid-reuse");
        let mut record = RunRecord::new("run-reused", "do a thing", "code");
        record.owner_pid = Some(std::process::id());
        record.owner_started_at_ms = Some(1);
        record.last_heartbeat_ms = now_ms();
        save_record(&root, &record).unwrap();
        assert_eq!(record.effective_status(now_ms()), RunStatus::Interrupted);
        std::fs::create_dir_all(runs_dir(&root)).unwrap();
        std::fs::write(
            run_lock_path(&root),
            serde_json::json!({
                "pid": std::process::id(),
                "run_id": "run-reused",
                "holder": "agent-run",
                "acquired_at_ms": now_ms(),
                "heartbeat_ms": now_ms(),
                "proc_started_at_ms": 1,
            })
            .to_string(),
        )
        .unwrap();
        let guard = acquire_run_lock(&root, "run-next", 0).expect("reused-pid lock is stolen");
        guard.release();
        // A live owner with its real start time is untouched.
        let live = RunRecord::new("run-live-owner", "do a thing", "code");
        assert_eq!(live.effective_status(now_ms()), RunStatus::Running);
        assert!(live.dead_owner_reason().is_none());
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn events_append_and_read_back_with_skips_counted() {
        let root = temp_root("events");
        let event = AgentEvent::new(
            "run-e",
            1,
            10,
            crate::agent_events::AgentEventKind::StepStarted {
                action: "patch lib.rs".to_string(),
                role: Some("code".to_string()),
            },
        );
        append_event(&root, "run-e", &event);
        // One corrupt line must not hide the good one.
        {
            use std::io::Write;
            let mut f = std::fs::OpenOptions::new()
                .append(true)
                .open(events_path(&root, "run-e"))
                .unwrap();
            writeln!(f, "not json at all").unwrap();
        }
        append_event(&root, "run-e", &event);
        let (events, skipped) = read_events(&root, "run-e").unwrap();
        assert_eq!(events.len(), 2);
        assert_eq!(skipped, 1);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn model_call_and_completion_events_must_name_a_role_and_a_model() {
        // ADR-520: the event twin of ADR-519. The record's
        // per-role maps now refuse a blank or padded role
        // name and a blank model, but the ModelCall and
        // Completion events the digest aggregates named
        // their role and model unjudged, so a crafted log
        // stating its coder bytes and spend under a blank
        // role read clean and the summary certified usage
        // by no role (counted into the coder seat of the
        // savings split) beside a blank model. The writer
        // stamps both events from the planner's canonical
        // role name and the model it actually called, so a
        // blank or padded role and a blank model are shapes
        // no writer leaves; a stated non-canonical role
        // name and a padded model id stated verbatim bind
        // as before, exactly as in the record maps.
        let root = temp_root("event-role-name");
        let call = |role: &str, model: &str| {
            AgentEvent::new(
                "run-event-name",
                1,
                10,
                AgentEventKind::ModelCall {
                    role: role.to_string(),
                    model: model.to_string(),
                    system_bytes: 100,
                    user_bytes: 0,
                    completion_bytes: 10,
                    latency_ms: 5,
                    succeeded: true,
                },
            )
        };
        let completion = |role: &str, model: &str| {
            AgentEvent::new(
                "run-event-name",
                1,
                11,
                AgentEventKind::Completion {
                    role: role.to_string(),
                    model: model.to_string(),
                    cost_micros: 900,
                    total_cost_micros: 900,
                    role_total_cost_micros: 900,
                },
            )
        };
        // A crafted log, seeded line by line the way a
        // stranger checkout seeds it: six nameless events
        // beside three stated ones.
        std::fs::create_dir_all(runs_dir(&root)).unwrap();
        let lines: Vec<String> = [
            call("", "model-x"),
            call(" code", "model-x"),
            call("code", "  "),
            completion("", "model-x"),
            completion("code ", "model-x"),
            completion("code", ""),
            call("coder", "model-x"),
            completion("code", " model-x "),
            call("boss", "model-y"),
        ]
        .iter()
        .map(|event| event.to_json_line())
        .collect();
        std::fs::write(
            events_path(&root, "run-event-name"),
            lines.join("\n") + "\n",
        )
        .unwrap();
        let (events, skipped) = read_events(&root, "run-event-name").unwrap();
        assert_eq!(events.len(), 3, "only the stated events bind");
        assert_eq!(skipped, 6, "the nameless events are skipped and counted");
        // The writer side refuses the same shapes: an
        // append the loader would skip is never persisted.
        append_event(&root, "run-event-name", &call("", "model-x"));
        append_event(&root, "run-event-name", &completion("code", " "));
        let (events, skipped) = read_events(&root, "run-event-name").unwrap();
        assert_eq!(events.len(), 3);
        assert_eq!(skipped, 6);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn fallback_and_downgrade_events_must_name_a_role_and_both_models() {
        // ADR-522: the sticky-switch twin of ADR-520. The
        // ModelCall/Completion naming now refuses a blank
        // role or model, but the FallbackUsed and
        // BudgetDowngrade events the digest counts and
        // details named their role and both models
        // unjudged, so a crafted log stating a fallback
        // for no role, from no model, to no model read
        // clean and the summary certified the switch
        // verbatim. The planner stamps both events from
        // its canonical role name and the candidate-chain
        // models it actually left and took (the downgrade
        // only for code/debug), and the sink persists
        // role -> next/to model as the sticky fallback a
        // resume seeds, so a blank or padded role and a
        // blank model on either side are shapes no writer
        // leaves; a stated non-canonical role name and a
        // padded model id stated verbatim bind as before,
        // exactly as in ADR-520.
        let root = temp_root("event-switch-name");
        let fallback = |role: &str, failed_model: &str, next_model: &str| {
            AgentEvent::new(
                "run-switch-name",
                1,
                10,
                AgentEventKind::FallbackUsed {
                    role: role.to_string(),
                    failed_model: failed_model.to_string(),
                    reason: "rate limited".to_string(),
                    next_model: next_model.to_string(),
                },
            )
        };
        let downgrade = |role: &str, from_model: &str, to_model: &str| {
            AgentEvent::new(
                "run-switch-name",
                1,
                11,
                AgentEventKind::BudgetDowngrade {
                    role: role.to_string(),
                    from_model: from_model.to_string(),
                    to_model: to_model.to_string(),
                    spent_micros: 800,
                    cap_micros: 1_000,
                    basis: "pricing".to_string(),
                },
            )
        };
        // A crafted log, seeded line by line the way a
        // stranger checkout seeds it: eight nameless
        // switches beside three stated ones.
        std::fs::create_dir_all(runs_dir(&root)).unwrap();
        let lines: Vec<String> = [
            fallback("", "model-x", "model-y"),
            fallback(" code", "model-x", "model-y"),
            fallback("code", "  ", "model-y"),
            fallback("code", "model-x", ""),
            downgrade("", "model-x", "model-y"),
            downgrade("code ", "model-x", "model-y"),
            downgrade("code", "", "model-y"),
            downgrade("debug", "model-x", " "),
            fallback("coder", "model-x", "model-y"),
            downgrade("code", " model-x ", "model-y"),
            fallback("boss", "model-y", "model-z"),
        ]
        .iter()
        .map(|event| event.to_json_line())
        .collect();
        std::fs::write(
            events_path(&root, "run-switch-name"),
            lines.join("\n") + "\n",
        )
        .unwrap();
        let (events, skipped) = read_events(&root, "run-switch-name").unwrap();
        assert_eq!(events.len(), 3, "only the stated switches bind");
        assert_eq!(skipped, 8, "the nameless switches are skipped and counted");
        // The writer side refuses the same shapes: an
        // append the loader would skip is never persisted.
        append_event(
            &root,
            "run-switch-name",
            &fallback("", "model-x", "model-y"),
        );
        append_event(&root, "run-switch-name", &downgrade("code", "model-x", " "));
        let (events, skipped) = read_events(&root, "run-switch-name").unwrap();
        assert_eq!(events.len(), 3);
        assert_eq!(skipped, 8);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn completion_event_totals_must_contain_their_cost() {
        // ADR-523: the event twin of ADR-516. The record's
        // per-role spend now refuses to outspend its
        // total, but the Completion event's own cost trio
        // (cost_micros, role_total_cost_micros,
        // total_cost_micros) was judged by no boundary, so
        // a crafted log stating a 900 micro-dollar coder
        // completion inside a role total and a run total
        // of zero read clean: the digest's receipt
        // accumulator summed the 900 as measured spend
        // while the replayed log certified the totals as
        // $0, two cost stories at once. The planner seeds
        // the run total from the base record's cost and
        // the per-role spend from its cost_by_role (whose
        // sum ADR-516 bounds by that cost) and adds each
        // priced attempt to both before stamping the
        // event, saturating alike, so cost never exceeds
        // the role total and the role total never exceeds
        // the run total; a priced-at-zero attempt and a
        // resume-seeded total above this segment's role
        // spend bind as before.
        let root = temp_root("event-completion-totals");
        let completion = |cost: u64, total: u64, role_total: u64| {
            AgentEvent::new(
                "run-completion-totals",
                1,
                10,
                AgentEventKind::Completion {
                    role: "code".to_string(),
                    model: "model-x".to_string(),
                    cost_micros: cost,
                    total_cost_micros: total,
                    role_total_cost_micros: role_total,
                },
            )
        };
        // A crafted log, seeded line by line the way a
        // stranger checkout seeds it: three incoherent
        // trios beside four stated ones.
        std::fs::create_dir_all(runs_dir(&root)).unwrap();
        let lines: Vec<String> = [
            completion(900, 0, 0),
            completion(900, 900, 100),
            completion(100, 500, 900),
            completion(900, 900, 900),
            completion(0, 0, 0),
            completion(100, 5_000, 100),
            completion(100, 5_000, 4_900),
        ]
        .iter()
        .map(|event| event.to_json_line())
        .collect();
        std::fs::write(
            events_path(&root, "run-completion-totals"),
            lines.join("\n") + "\n",
        )
        .unwrap();
        let (events, skipped) = read_events(&root, "run-completion-totals").unwrap();
        assert_eq!(events.len(), 4, "only the coherent trios bind");
        assert_eq!(skipped, 3, "the incoherent trios are skipped and counted");
        // The writer side refuses the same shapes: an
        // append the loader would skip is never persisted.
        append_event(&root, "run-completion-totals", &completion(900, 0, 0));
        append_event(&root, "run-completion-totals", &completion(100, 500, 900));
        let (events, skipped) = read_events(&root, "run-completion-totals").unwrap();
        assert_eq!(events.len(), 4);
        assert_eq!(skipped, 3);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn summary_cost_by_role_must_not_lag_completion_receipts() {
        // ADR-553: the digest twin of ADR-516/523. The
        // record's per-role spend may lag its total
        // (ADR-516 bounds, never equates) and each
        // Completion receipt's trio must contain its cost
        // (ADR-523), but the digest stated the record's
        // lagging map verbatim beside receipts stating
        // higher per-role totals, certifying the lag as
        // the spend. The lag itself is a writer shape:
        // the sink copies per-role spend into the record
        // only at a checkpoint or finished step, the
        // terminal write stamps the planner total without
        // restamping the map, and a chat run checkpoints
        // no step at all, so priced calls after the last
        // checkpoint (a completion review, the whole chat
        // answer) leave the record behind its own log.
        // The receipt is the floor the digest may not
        // state below: the planner seeds each role from
        // the base record and adds every priced attempt
        // before stamping role_total_cost_micros, and a
        // parallel group's receipt states its own seeded
        // share, so the highest stated role total is a
        // floor on that role's spend, never an overstate.
        // The digest total floors the same way at the
        // highest stated receipt total. A record ahead
        // of its log (an imported record,
        // a lost log tail) keeps its stated spend: the
        // floor raises, never lowers.
        let root = temp_root("summary-cost-by-role");
        let completion = |run_id: &str, role: &str, cost: u64, total: u64, role_total: u64| {
            AgentEvent::new(
                run_id,
                1,
                10,
                AgentEventKind::Completion {
                    role: role.to_string(),
                    model: "model-x".to_string(),
                    cost_micros: cost,
                    total_cost_micros: total,
                    role_total_cost_micros: role_total,
                },
            )
        };
        // Seed one terminal record beside its log, the
        // way a stranger checkout seeds both files.
        let seed =
            |run_id: &str, cost_micros: u64, stated: &[(&str, u64)], events: Vec<AgentEvent>| {
                let mut record = RunRecord::new(run_id, "task", "code");
                record.status = RunStatus::Ok;
                record.finished_at_ms = Some(record.started_at_ms);
                record.cost_micros = cost_micros;
                record.cost_by_role = stated
                    .iter()
                    .map(|(role, spent)| (role.to_string(), *spent))
                    .collect();
                save_record(&root, &record).unwrap();
                std::fs::create_dir_all(runs_dir(&root)).unwrap();
                let lines: Vec<String> = events.iter().map(|event| event.to_json_line()).collect();
                std::fs::write(
                    events_path(&root, run_id),
                    if lines.is_empty() {
                        String::new()
                    } else {
                        lines.join("\n") + "\n"
                    },
                )
                .unwrap();
                summarize_run(&root, run_id).unwrap()
            };
        let stated = |summary: &RunSummary| {
            summary
                .cost_by_role
                .iter()
                .map(|(role, spent)| (role.clone(), *spent))
                .collect::<Vec<_>>()
        };
        let expect = |pairs: &[(&str, u64)]| {
            pairs
                .iter()
                .map(|(role, spent)| (role.to_string(), *spent))
                .collect::<Vec<_>>()
        };
        type SpendShape = (Vec<(String, u64)>, Vec<(String, u64)>, u64, u64);
        let mut shapes: Vec<SpendShape> = Vec::new();
        // A chat run: no step checkpointed, the record
        // states no per-role spend beside its receipt.
        let summary = seed(
            "run-cost-chat",
            900,
            &[],
            vec![completion("run-cost-chat", "chat", 900, 900, 900)],
        );
        let chat_lines = summary.lines.clone();
        shapes.push((
            stated(&summary),
            expect(&[("chat", 900)]),
            summary.cost_micros,
            900,
        ));
        // Priced calls after the last checkpoint: the
        // record states the checkpoint map, the receipts
        // state the finished spend.
        let summary = seed(
            "run-cost-lag",
            1_000,
            &[("boss", 100), ("code", 100)],
            vec![
                completion("run-cost-lag", "boss", 100, 100, 100),
                completion("run-cost-lag", "code", 900, 1_000, 900),
            ],
        );
        shapes.push((
            stated(&summary),
            expect(&[("boss", 100), ("code", 900)]),
            summary.cost_micros,
            1_000,
        ));
        // Parallel groups replay in group order, each
        // receipt stating its own seeded share, so the
        // later receipt states less: the floor is the
        // highest stated total, never the last.
        let summary = seed(
            "run-cost-parallel",
            1_000,
            &[("code", 300)],
            vec![
                completion("run-cost-parallel", "code", 700, 700, 700),
                completion("run-cost-parallel", "code", 300, 300, 300),
            ],
        );
        shapes.push((
            stated(&summary),
            expect(&[("code", 700)]),
            summary.cost_micros,
            1_000,
        ));
        // A role stated only by its receipts beside a
        // role the record states.
        let summary = seed(
            "run-cost-union",
            1_000,
            &[("boss", 100)],
            vec![completion("run-cost-union", "code", 900, 1_000, 900)],
        );
        shapes.push((
            stated(&summary),
            expect(&[("boss", 100), ("code", 900)]),
            summary.cost_micros,
            1_000,
        ));
        // The record total itself lags its receipts
        // beside the map: a mid-run snapshot or a death
        // after the receipt appended and before the next
        // checkpoint saved. The digest total floors at
        // the highest stated receipt total beside the
        // per-role floor, never below either.
        let summary = seed(
            "run-cost-total-lag",
            100,
            &[],
            vec![completion("run-cost-total-lag", "code", 900, 1_000, 900)],
        );
        shapes.push((
            stated(&summary),
            expect(&[("code", 900)]),
            summary.cost_micros,
            1_000,
        ));
        // Survivors bind as before: a record ahead of
        // its log keeps its stated spend, a record with
        // no receipts states its own map, a priced-at-
        // zero receipt beside no stated entry states
        // nothing new, and a receipt the loader skips
        // as incoherent floors nothing.
        let summary = seed(
            "run-cost-ahead",
            1_000,
            &[("code", 900)],
            vec![completion("run-cost-ahead", "code", 100, 100, 100)],
        );
        shapes.push((
            stated(&summary),
            expect(&[("code", 900)]),
            summary.cost_micros,
            1_000,
        ));
        let summary = seed("run-cost-no-log", 100, &[("code", 100)], Vec::new());
        shapes.push((
            stated(&summary),
            expect(&[("code", 100)]),
            summary.cost_micros,
            100,
        ));
        let summary = seed(
            "run-cost-zero",
            0,
            &[],
            vec![completion("run-cost-zero", "chat", 0, 0, 0)],
        );
        shapes.push((stated(&summary), expect(&[]), summary.cost_micros, 0));
        let summary = seed(
            "run-cost-skipped",
            100,
            &[("code", 100)],
            vec![completion("run-cost-skipped", "code", 900, 100, 900)],
        );
        assert_eq!(summary.events_skipped, 1);
        shapes.push((
            stated(&summary),
            expect(&[("code", 100)]),
            summary.cost_micros,
            100,
        ));
        let lagging: Vec<_> = shapes
            .iter()
            .filter(|(actual, wanted, cost, wanted_cost)| actual != wanted || cost != wanted_cost)
            .collect();
        assert!(
            lagging.is_empty(),
            "digest spend lagging receipts: {lagging:?}"
        );
        assert!(
            chat_lines
                .iter()
                .any(|line| line == "cost by role: chat 900 µ$"),
            "lines: {chat_lines:?}"
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn summary_usage_must_not_lag_record_or_model_call_events() {
        // ADR-554: the usage twin of ADR-553. The digest
        // spend now floors at its Completion receipts,
        // but the digest usage still chose one source
        // whole: any ModelCall event in the log replaced
        // the record's usage outright (ADR-111), so a
        // record stating more attempts than the surviving
        // log — an imported record beside a partial log,
        // a lost log tail, a segment whose events never
        // landed — read as the log's smaller usage, a
        // role stated only by the record vanished beside
        // another role's events, and the savings split
        // certified the smaller story. Neither source
        // lags the other by writer design alone: the
        // planner counts each attempt before the wire and
        // stamps the terminal record from that count, the
        // sink accumulates the same attempts from their
        // ModelCall events into checkpoint records, and
        // both seed from the base record on resume, so
        // honest sources agree or one is a prefix of the
        // other and every stated field is a floor on the
        // attempts that happened. Fixed at the same
        // digest boundary: the summary usage is the
        // per-role, per-field floor union of record and
        // events, raising and never lowering either;
        // unknown stays unknown only when neither source
        // states usage, and a recorded empty map beside
        // no events stays recorded zero.
        let root = temp_root("summary-usage-floor");
        type UsageShape = Option<Vec<(String, [u64; 6])>>;
        let usage = |calls: u64,
                     system_bytes: u64,
                     user_bytes: u64,
                     completion_bytes: u64,
                     latency_ms_total: u64,
                     latency_ms_max: u64| RolePromptUsage {
            calls,
            system_bytes,
            user_bytes,
            completion_bytes,
            latency_ms_total,
            latency_ms_max,
        };
        let call = |run_id: &str,
                    role: &str,
                    system_bytes: u64,
                    user_bytes: u64,
                    completion_bytes: u64,
                    latency_ms: u64| {
            AgentEvent::new(
                run_id,
                1,
                10,
                AgentEventKind::ModelCall {
                    role: role.to_string(),
                    model: "model-x".to_string(),
                    system_bytes,
                    user_bytes,
                    completion_bytes,
                    latency_ms,
                    succeeded: true,
                },
            )
        };
        let seed = |run_id: &str,
                    stated: Option<Vec<(&str, RolePromptUsage)>>,
                    events: Vec<AgentEvent>| {
            let mut record = RunRecord::new(run_id, "task", "code");
            record.status = RunStatus::Ok;
            record.finished_at_ms = Some(record.started_at_ms);
            record.usage_by_role = stated.map(|pairs| {
                pairs
                    .into_iter()
                    .map(|(role, usage)| (role.to_string(), usage))
                    .collect()
            });
            save_record(&root, &record).unwrap();
            std::fs::create_dir_all(runs_dir(&root)).unwrap();
            let lines: Vec<String> = events.iter().map(|event| event.to_json_line()).collect();
            std::fs::write(
                events_path(&root, run_id),
                if lines.is_empty() {
                    String::new()
                } else {
                    lines.join("\n") + "\n"
                },
            )
            .unwrap();
            summarize_run(&root, run_id).unwrap()
        };
        let stated = |summary: &RunSummary| -> UsageShape {
            summary.usage_by_role.as_ref().map(|by_role| {
                by_role
                    .iter()
                    .map(|(role, usage)| {
                        (
                            role.clone(),
                            [
                                usage.calls,
                                usage.system_bytes,
                                usage.user_bytes,
                                usage.completion_bytes,
                                usage.latency_ms_total,
                                usage.latency_ms_max,
                            ],
                        )
                    })
                    .collect()
            })
        };
        let expect = |pairs: &[(&str, [u64; 6])]| -> UsageShape {
            Some(
                pairs
                    .iter()
                    .map(|(role, fields)| (role.to_string(), *fields))
                    .collect(),
            )
        };
        let mut shapes: Vec<(UsageShape, UsageShape)> = Vec::new();
        // The record ahead of its surviving log: five
        // recorded coder attempts beside one event.
        let summary = seed(
            "run-usage-record-ahead",
            Some(vec![("code", usage(5, 1_000, 4_000, 500, 5_000, 2_000))]),
            vec![call("run-usage-record-ahead", "code", 200, 800, 100, 1_000)],
        );
        let ahead_totals = (summary.model_calls, summary.prompt_bytes);
        shapes.push((
            stated(&summary),
            expect(&[("code", [5, 1_000, 4_000, 500, 5_000, 2_000])]),
        ));
        // A role stated only by the record beside
        // another role's events: the Boss seat must not
        // vanish from the usage or the savings split.
        let summary = seed(
            "run-usage-role-union",
            Some(vec![("boss", usage(2, 200, 1_800, 100, 400, 300))]),
            vec![call("run-usage-role-union", "code", 200, 800, 100, 1_000)],
        );
        let savings_split = summary
            .savings
            .as_ref()
            .map(|savings| (savings.boss_calls, savings.coder_calls));
        shapes.push((
            stated(&summary),
            expect(&[
                ("boss", [2, 200, 1_800, 100, 400, 300]),
                ("code", [1, 200, 800, 100, 1_000, 1_000]),
            ]),
        ));
        // Each source ahead on different fields: every
        // field floors at the higher stated value.
        let summary = seed(
            "run-usage-field-floors",
            Some(vec![("code", usage(5, 100, 100, 10, 100, 90))]),
            vec![
                call("run-usage-field-floors", "code", 500, 500, 100, 200),
                call("run-usage-field-floors", "code", 500, 500, 100, 100),
            ],
        );
        shapes.push((
            stated(&summary),
            expect(&[("code", [5, 1_000, 1_000, 200, 300, 200])]),
        ));
        // Survivors bind as before: events ahead of a
        // checkpoint-lagged record, events beside no
        // recorded usage, recorded usage beside no
        // events, recorded empty beside no events,
        // unknown beside neither, and a ModelCall the
        // loader skips as nameless floors nothing.
        let summary = seed(
            "run-usage-events-ahead",
            Some(vec![("code", usage(1, 100, 100, 10, 50, 50))]),
            vec![
                call("run-usage-events-ahead", "code", 200, 800, 100, 1_000),
                call("run-usage-events-ahead", "code", 200, 800, 100, 500),
            ],
        );
        shapes.push((
            stated(&summary),
            expect(&[("code", [2, 400, 1_600, 200, 1_500, 1_000])]),
        ));
        let summary = seed(
            "run-usage-events-only",
            None,
            vec![call("run-usage-events-only", "code", 200, 800, 100, 1_000)],
        );
        shapes.push((
            stated(&summary),
            expect(&[("code", [1, 200, 800, 100, 1_000, 1_000])]),
        ));
        let summary = seed(
            "run-usage-record-only",
            Some(vec![("code", usage(3, 300, 700, 50, 900, 400))]),
            Vec::new(),
        );
        shapes.push((
            stated(&summary),
            expect(&[("code", [3, 300, 700, 50, 900, 400])]),
        ));
        let summary = seed("run-usage-recorded-zero", Some(Vec::new()), Vec::new());
        assert_eq!(summary.model_calls, Some(0));
        shapes.push((stated(&summary), expect(&[])));
        let summary = seed("run-usage-unknown", None, Vec::new());
        assert_eq!(summary.model_calls, None);
        shapes.push((stated(&summary), None));
        let summary = seed(
            "run-usage-skipped",
            Some(vec![("code", usage(1, 100, 100, 10, 50, 50))]),
            vec![call("run-usage-skipped", "", 9_000, 9_000, 900, 9_000)],
        );
        assert_eq!(summary.events_skipped, 1);
        shapes.push((
            stated(&summary),
            expect(&[("code", [1, 100, 100, 10, 50, 50])]),
        ));
        let lagging: Vec<_> = shapes
            .iter()
            .filter(|(actual, wanted)| actual != wanted)
            .collect();
        assert!(
            lagging.is_empty(),
            "digest usage lagging a stated source: {lagging:?}"
        );
        assert_eq!(ahead_totals, (Some(5), Some(5_000)));
        assert_eq!(savings_split, Some((2, 1)));
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn summary_counters_must_not_lag_events_or_terminal_statements() {
        // ADR-555: the counter twin of ADR-553/554. The
        // digest spend floors at its Completion receipts
        // and its usage at both stated sources, but its
        // steps, patches, verifications, judge
        // rejections, touched files, cost, and duration
        // still stated the record verbatim. The lag is a
        // writer shape: the sink checkpoints steps and
        // cost at a finished step, but patches,
        // verifications, judge rejections, and touched
        // files land on the record only at the terminal
        // write, so a segment that died mid-run (or a
        // snapshot beside a partial log) states fewer
        // patches than its PatchApplied events, fewer
        // verifications than its Verification events,
        // fewer judge rejections than its judged step
        // endings, and none of the files those patches
        // wrote. A terminal event states the cumulative
        // counters its segment finalized (base plus
        // segment, exactly as the terminal record
        // stamps), so beside a lagging snapshot its
        // steps, patches, verifications, cost, duration,
        // and files floor the digest the same way; a
        // cancellation states its steps, cost, and
        // duration likewise. Every event-derived count
        // is a floor, never an overstate: the engine
        // increments steps once per loop round and ends
        // at most one StepFinished per round, increments
        // patches only beside its PatchApplied event,
        // increments verifications at least as often as
        // it emits Verification (the Done configured
        // commands count with no event), and increments
        // judge rejections only beside a StepFinished
        // stating the findings. The floor raises, never
        // lowers: a record ahead of its log keeps its
        // stated counters and files.
        let root = temp_root("summary-counter-floor");
        let step = |run_id: &str, action: &str, verified: bool, judge: Option<&str>| {
            AgentEvent::new(
                run_id,
                1,
                10,
                AgentEventKind::StepFinished {
                    action: action.to_string(),
                    verified,
                    judge: judge.map(str::to_string),
                    gate_command: None,
                    gate_tree: None,
                },
            )
        };
        let patch = |run_id: &str, path: &str| {
            AgentEvent::new(
                run_id,
                1,
                10,
                AgentEventKind::PatchApplied {
                    path: path.to_string(),
                    bytes_before: 10,
                    bytes_after: 12,
                    edit_tier: "exact_hash".to_string(),
                },
            )
        };
        let verification = |run_id: &str| {
            AgentEvent::new(
                run_id,
                1,
                10,
                AgentEventKind::Verification {
                    command: "cargo test".to_string(),
                    passed: true,
                    excluded_baseline_failures: Vec::new(),
                },
            )
        };
        #[allow(clippy::too_many_arguments)]
        let finished = |run_id: &str,
                        steps: u32,
                        patches: u32,
                        verifications: u32,
                        cost_micros: u64,
                        duration_ms: u64,
                        files: Vec<&str>| {
            AgentEvent::new(
                run_id,
                steps,
                10,
                AgentEventKind::RunFinished {
                    status: "ok".to_string(),
                    steps,
                    patches,
                    verifications,
                    cost_micros,
                    duration_ms,
                    files_touched: files.iter().map(|file| file.to_string()).collect(),
                    error: None,
                    error_kind: None,
                    stop_reason: StopReason::Complete,
                    budget_kind: None,
                    failure_category: None,
                    next_action: NextAction::NoneComplete,
                    next_action_detail: "run finished".to_string(),
                    summary: None,
                },
            )
        };
        let cancelled = |run_id: &str, steps: u32, cost_micros: u64, duration_ms: u64| {
            AgentEvent::new(
                run_id,
                steps,
                10,
                AgentEventKind::RunCancelled {
                    steps,
                    cost_micros,
                    duration_ms,
                    stop_reason: StopReason::Cancelled,
                    failure_category: Some(FailureCategory::Cancelled),
                    next_action: NextAction::Inspect,
                    next_action_detail: "inspect the cancelled run".to_string(),
                },
            )
        };
        // Seed one record beside its log, the way a
        // stranger checkout seeds both files. The record
        // counters ride in one tuple: steps, patches,
        // verifications, judge rejections, cost,
        // duration.
        let seed = |run_id: &str,
                    counters: (u32, u32, u32, u32, u64, u64),
                    files: Vec<&str>,
                    events: Vec<AgentEvent>| {
            let mut record = RunRecord::new(run_id, "task", "code");
            record.status = RunStatus::Ok;
            record.finished_at_ms = Some(record.started_at_ms);
            record.steps = counters.0;
            record.patches = counters.1;
            record.verifications = counters.2;
            record.judge_rejections = counters.3;
            record.cost_micros = counters.4;
            record.duration_ms = counters.5;
            record.files_touched = files.iter().map(|file| file.to_string()).collect();
            save_record(&root, &record).unwrap();
            std::fs::create_dir_all(runs_dir(&root)).unwrap();
            let lines: Vec<String> = events.iter().map(|event| event.to_json_line()).collect();
            std::fs::write(
                events_path(&root, run_id),
                if lines.is_empty() {
                    String::new()
                } else {
                    lines.join("\n") + "\n"
                },
            )
            .unwrap();
            summarize_run(&root, run_id).unwrap()
        };
        type CounterShape = (u32, u32, u32, u32, u64, u64, Vec<String>);
        let stated = |summary: &RunSummary| -> CounterShape {
            (
                summary.steps,
                summary.patches,
                summary.verifications,
                summary.judge_rejections,
                summary.cost_micros,
                summary.duration_ms,
                summary.files_touched.clone(),
            )
        };
        let expect = |counters: (u32, u32, u32, u32, u64, u64), files: Vec<&str>| -> CounterShape {
            (
                counters.0,
                counters.1,
                counters.2,
                counters.3,
                counters.4,
                counters.5,
                files.iter().map(|file| file.to_string()).collect(),
            )
        };
        let mut shapes: Vec<(CounterShape, CounterShape)> = Vec::new();
        // A segment that died mid-run: the snapshot
        // states the checkpointed steps and cost, but
        // no patches, verifications, judge rejections,
        // or files beside the events that state them.
        let summary = seed(
            "run-counter-died",
            (2, 0, 0, 0, 100, 500),
            vec![],
            vec![
                patch("run-counter-died", "src/a.rs"),
                step(
                    "run-counter-died",
                    "patch src/a.rs",
                    false,
                    Some("judge rejected the delta"),
                ),
                patch("run-counter-died", "src/b.rs"),
                step("run-counter-died", "patch src/b.rs", true, None),
                verification("run-counter-died"),
                step("run-counter-died", "verify `cargo test`", true, None),
            ],
        );
        let died_lines = summary.lines.clone();
        let died_headline = summary.headline.clone();
        shapes.push((
            stated(&summary),
            expect((3, 2, 1, 1, 100, 500), vec!["src/a.rs", "src/b.rs"]),
        ));
        // A prior segment's terminal statement beside a
        // lagging snapshot: its cumulative counters,
        // cost, duration, and files floor the digest.
        let summary = seed(
            "run-counter-terminal",
            (1, 0, 0, 0, 10, 50),
            vec!["src/kept.rs"],
            vec![finished(
                "run-counter-terminal",
                7,
                4,
                3,
                900,
                5_000,
                vec!["src/a.rs", "src/kept.rs"],
            )],
        );
        shapes.push((
            stated(&summary),
            expect((7, 4, 3, 0, 900, 5_000), vec!["src/kept.rs", "src/a.rs"]),
        ));
        // A cancellation statement floors steps, cost,
        // and duration the same way.
        let summary = seed(
            "run-counter-cancelled",
            (1, 1, 1, 0, 10, 50),
            vec!["src/a.rs"],
            vec![cancelled("run-counter-cancelled", 5, 700, 4_000)],
        );
        shapes.push((
            stated(&summary),
            expect((5, 1, 1, 0, 700, 4_000), vec!["src/a.rs"]),
        ));
        // Survivors bind as before: a record ahead of
        // its log keeps its stated counters and files,
        // a record with no log states its own, a patch
        // to a file the record already states (under
        // either separator) states it once, and events
        // the loader skips as incoherent floor nothing.
        let summary = seed(
            "run-counter-ahead",
            (9, 6, 4, 2, 900, 5_000),
            vec!["src/a.rs"],
            vec![
                patch("run-counter-ahead", "src/a.rs"),
                step("run-counter-ahead", "patch src/a.rs", true, None),
                finished("run-counter-ahead", 3, 1, 1, 100, 500, vec!["src/a.rs"]),
            ],
        );
        shapes.push((
            stated(&summary),
            expect((9, 6, 4, 2, 900, 5_000), vec!["src/a.rs"]),
        ));
        let summary = seed(
            "run-counter-no-log",
            (2, 1, 1, 0, 100, 500),
            vec!["src/a.rs"],
            Vec::new(),
        );
        shapes.push((
            stated(&summary),
            expect((2, 1, 1, 0, 100, 500), vec!["src/a.rs"]),
        ));
        let summary = seed(
            "run-counter-separator",
            (1, 1, 0, 0, 0, 0),
            vec![r"src\a.rs"],
            vec![patch("run-counter-separator", "src/a.rs")],
        );
        shapes.push((
            stated(&summary),
            expect((1, 1, 0, 0, 0, 0), vec![r"src\a.rs"]),
        ));
        let summary = seed(
            "run-counter-skipped",
            (1, 0, 0, 0, 0, 0),
            vec![],
            vec![
                step("run-counter-skipped", "banana", true, None),
                AgentEvent::new(
                    "run-counter-skipped",
                    1,
                    10,
                    AgentEventKind::PatchApplied {
                        path: "src/a.rs".to_string(),
                        bytes_before: 10,
                        bytes_after: 12,
                        edit_tier: "invented".to_string(),
                    },
                ),
            ],
        );
        assert_eq!(summary.events_skipped, 2);
        shapes.push((stated(&summary), expect((1, 0, 0, 0, 0, 0), vec![])));
        let lagging: Vec<_> = shapes
            .iter()
            .filter(|(actual, wanted)| actual != wanted)
            .collect();
        assert!(
            lagging.is_empty(),
            "digest counters lagging a stated source: {lagging:?}"
        );
        assert!(
            died_headline.contains("3 steps"),
            "headline: {died_headline}"
        );
        assert!(
            died_lines
                .iter()
                .any(|line| line == "patches: 2 applied · 1 verifications · 1 judge rejections"),
            "lines: {died_lines:?}"
        );
        assert!(
            died_lines
                .iter()
                .any(|line| line == "files touched (2): src/a.rs, src/b.rs"),
            "lines: {died_lines:?}"
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn summary_unreceipted_and_cost_honesty_must_not_lag_a_stated_source() {
        // ADR-558: the unreceipted/cost-honesty twin of
        // ADR-553/554/555. The digest spend, usage, and
        // counters floor at their stated sources, but
        // unreceipted-call counting and the cost-honesty
        // derivation still chose the log whole whenever
        // a ModelCall survived: a record stating five
        // attempts beside a log and receipts covering
        // two certified zero unreceipted calls beside
        // its own model_calls of five, receipts stating
        // five unpriced calls beside one priced log
        // attempt certified a measured cost with no
        // unpriced call, and a record stating four
        // unpriced calls beside a priced log certified
        // the same. No source lags another by writer
        // design alone: the planner counts each attempt
        // before the wire and stamps the terminal record
        // from that count (ADR-554), the sink mints each
        // receipt from the ModelCall events it observed
        // in wire order and stamps the record cost
        // fields from the base segment plus those
        // receipts, and a terminal statement states the
        // priced total its segment finalized, so every
        // stated call count, unpriced count, and
        // measured sum is a floor on what happened. The
        // floor raises, never lowers: an honest complete
        // run, a died tail, a pre-receipt log, and a
        // run stating nothing read exactly as before.
        let root = temp_root("summary-unreceipted-floor");
        let call = |run_id: &str| {
            AgentEvent::new(
                run_id,
                1,
                10,
                AgentEventKind::ModelCall {
                    role: "code".to_string(),
                    model: "coder:free".to_string(),
                    system_bytes: 100,
                    user_bytes: 900,
                    completion_bytes: 50,
                    latency_ms: 300,
                    succeeded: true,
                },
            )
        };
        let priced = |run_id: &str, micros: u64| {
            AgentEvent::new(
                run_id,
                1,
                11,
                AgentEventKind::Completion {
                    role: "code".to_string(),
                    model: "coder:free".to_string(),
                    cost_micros: micros,
                    total_cost_micros: micros,
                    role_total_cost_micros: micros,
                },
            )
        };
        let receipt = |run_id: &str, calls: u64, priced_calls: u64, measured: Option<u64>| {
            let unknown = calls - priced_calls;
            AgentEvent::new(
                run_id,
                1,
                12,
                AgentEventKind::SliceReceipt {
                    receipt: SliceReceipt {
                        step: 1,
                        action: "patch src/a.rs".to_string(),
                        outcome: "write_failed".to_string(),
                        models: vec!["coder:free".to_string()],
                        calls,
                        failed_calls: 0,
                        prompt_bytes: calls * 1_000,
                        completion_bytes: calls * 50,
                        boss_calls: 0,
                        boss_prompt_bytes: 0,
                        boss_completion_bytes: 0,
                        coder_calls: calls,
                        coder_prompt_bytes: calls * 1_000,
                        coder_completion_bytes: calls * 50,
                        latency_ms_total: calls * 300,
                        latency_ms_max: 300,
                        patches: 0,
                        gate_command: None,
                        gate_passed: None,
                        gate_tree: None,
                        cost_state: if unknown == 0 {
                            CostState::Measured
                        } else if priced_calls > 0 {
                            CostState::Partial
                        } else {
                            CostState::Unknown
                        },
                        measured_cost_micros: measured,
                        priced_calls,
                        unknown_cost_calls: unknown,
                        quota_signals: Vec::new(),
                        detail: String::new(),
                    },
                },
            )
        };
        // Seed one record beside its log. The record
        // cost fields ride in one tuple: state,
        // measured, unknown, cost, usage calls (`None`
        // usage unrecorded).
        let seed = |run_id: &str,
                    fields: (CostState, Option<u64>, Option<u64>, u64, Option<u64>),
                    events: Vec<AgentEvent>| {
            let mut record = RunRecord::new(run_id, "task", "code");
            record.status = RunStatus::Ok;
            record.finished_at_ms = Some(record.started_at_ms);
            record.cost_state = fields.0;
            record.measured_cost_micros = fields.1;
            record.unknown_cost_calls = fields.2;
            record.cost_micros = fields.3;
            record.usage_by_role = fields.4.map(|calls| {
                if calls == 0 {
                    BTreeMap::new()
                } else {
                    BTreeMap::from([(
                        "code".to_string(),
                        RolePromptUsage {
                            calls,
                            system_bytes: calls * 100,
                            ..Default::default()
                        },
                    )])
                }
            });
            save_record(&root, &record).unwrap();
            std::fs::create_dir_all(runs_dir(&root)).unwrap();
            let lines: Vec<String> = events.iter().map(|event| event.to_json_line()).collect();
            std::fs::write(
                events_path(&root, run_id),
                if lines.is_empty() {
                    String::new()
                } else {
                    lines.join("\n") + "\n"
                },
            )
            .unwrap();
            summarize_run(&root, run_id).unwrap()
        };
        type HonestyShape = (u64, CostState, Option<u64>, Option<u64>);
        let stated = |summary: &RunSummary| -> HonestyShape {
            (
                summary.unreceipted_calls,
                summary.cost_state,
                summary.measured_cost_micros,
                summary.unknown_cost_calls,
            )
        };
        let mut shapes: Vec<(HonestyShape, HonestyShape)> = Vec::new();
        // Record ahead of its log: five stated attempts,
        // two logged and receipted, three unreceipted.
        let summary = seed(
            "run-unreceipted-record",
            (CostState::Partial, Some(0), Some(2), 0, Some(5)),
            vec![
                call("run-unreceipted-record"),
                call("run-unreceipted-record"),
                receipt("run-unreceipted-record", 2, 0, None),
            ],
        );
        shapes.push((stated(&summary), (3, CostState::Unknown, None, Some(2))));
        // Receipts ahead of the log: five receipted
        // unpriced calls beside one priced log attempt.
        let summary = seed(
            "run-unreceipted-receipts",
            (CostState::Measured, Some(420), Some(0), 420, Some(1)),
            vec![
                call("run-unreceipted-receipts"),
                priced("run-unreceipted-receipts", 420),
                receipt("run-unreceipted-receipts", 5, 0, None),
            ],
        );
        shapes.push((
            stated(&summary),
            (0, CostState::Partial, Some(420), Some(5)),
        ));
        // Record unpriced count ahead of the log: four
        // stated unpriced calls beside one priced,
        // receipted attempt.
        let summary = seed(
            "run-unreceipted-unknown",
            (CostState::Partial, Some(100), Some(4), 100, Some(1)),
            vec![
                call("run-unreceipted-unknown"),
                priced("run-unreceipted-unknown", 420),
                receipt("run-unreceipted-unknown", 1, 1, Some(420)),
            ],
        );
        shapes.push((
            stated(&summary),
            (0, CostState::Partial, Some(420), Some(4)),
        ));
        // Terminal priced total ahead of the measured
        // field: the measured sum floors at it, and a
        // stated zero unpriced count keeps it measured.
        let summary = seed(
            "run-unreceipted-terminal",
            (CostState::Measured, Some(0), Some(0), 0, Some(0)),
            vec![AgentEvent::new(
                "run-unreceipted-terminal",
                1,
                10,
                AgentEventKind::RunFinished {
                    status: "ok".to_string(),
                    steps: 1,
                    patches: 0,
                    verifications: 0,
                    cost_micros: 900,
                    duration_ms: 500,
                    files_touched: Vec::new(),
                    error: None,
                    error_kind: None,
                    stop_reason: StopReason::Complete,
                    budget_kind: None,
                    failure_category: None,
                    next_action: NextAction::NoneComplete,
                    next_action_detail: "run finished".to_string(),
                    summary: None,
                },
            )],
        );
        shapes.push((
            stated(&summary),
            (0, CostState::Measured, Some(900), Some(0)),
        ));
        // Survivors bind as before: an honest complete
        // run, a died tail, a pre-receipt log, and a
        // run stating nothing.
        let summary = seed(
            "run-unreceipted-honest",
            (CostState::Measured, Some(840), Some(0), 840, Some(2)),
            vec![
                call("run-unreceipted-honest"),
                priced("run-unreceipted-honest", 420),
                call("run-unreceipted-honest"),
                AgentEvent::new(
                    "run-unreceipted-honest",
                    1,
                    11,
                    AgentEventKind::Completion {
                        role: "code".to_string(),
                        model: "coder:free".to_string(),
                        cost_micros: 420,
                        total_cost_micros: 840,
                        role_total_cost_micros: 840,
                    },
                ),
                receipt("run-unreceipted-honest", 2, 2, Some(840)),
            ],
        );
        shapes.push((
            stated(&summary),
            (0, CostState::Measured, Some(840), Some(0)),
        ));
        let summary = seed(
            "run-unreceipted-died",
            (CostState::Unknown, None, Some(1), 0, None),
            vec![
                call("run-unreceipted-died"),
                receipt("run-unreceipted-died", 1, 0, None),
                call("run-unreceipted-died"),
                call("run-unreceipted-died"),
            ],
        );
        shapes.push((stated(&summary), (2, CostState::Unknown, None, Some(3))));
        let summary = seed(
            "run-unreceipted-pre-receipt",
            (CostState::Unknown, None, None, 0, None),
            vec![call("run-unreceipted-pre-receipt")],
        );
        shapes.push((stated(&summary), (0, CostState::Unknown, None, Some(1))));
        let summary = seed(
            "run-unreceipted-nothing",
            (CostState::Unknown, None, None, 0, None),
            Vec::new(),
        );
        shapes.push((stated(&summary), (0, CostState::Unknown, None, None)));
        let lagging: Vec<_> = shapes
            .iter()
            .filter(|(actual, wanted)| actual != wanted)
            .collect();
        assert!(
            lagging.is_empty(),
            "unreceipted/cost honesty lagging a stated source: {lagging:?}"
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn summary_cost_must_not_lag_the_disjoint_role_sum() {
        // ADR-561: the surface twin of ADR-560. Resume
        // floors its seed at the disjoint per-role sum,
        // but the digest, status, and list still floored
        // their cost at the highest stated total alone,
        // so a log whose Completion receipts state two
        // roles at 100 each beside totals stating 100
        // certified cost 100 beside its own floored
        // cost_by_role summing to 200. Per-role spend is
        // disjoint by writer construction: the planner
        // accumulates each priced completion into exactly
        // one role entry beside the run total, seeds both
        // from the base record on resume, and merges
        // parallel children by their per-role deltas, so
        // every floored role spend is a floor on that
        // role and their sum floors the run cost and the
        // measured sum. The floor raises, never lowers:
        // an honest run and a record ahead of its log
        // read exactly as before, and a measured sum
        // raised past the record's stated measured field
        // with no unpriced count stated reads partial,
        // never measured.
        let root = temp_root("summary-role-sum-floor");
        let priced = |run_id: &str, role: &str, role_total: u64, total: u64| {
            AgentEvent::new(
                run_id,
                1,
                11,
                AgentEventKind::Completion {
                    role: role.to_string(),
                    model: "coder:free".to_string(),
                    cost_micros: role_total,
                    total_cost_micros: total,
                    role_total_cost_micros: role_total,
                },
            )
        };
        // Seed one record beside its log: cost fields,
        // per-role spend, and events.
        let seed = |run_id: &str,
                    fields: (CostState, Option<u64>, Option<u64>, u64),
                    cost_by_role: &[(&str, u64)],
                    events: Vec<AgentEvent>| {
            let mut record = RunRecord::new(run_id, "task", "code");
            record.status = RunStatus::Ok;
            record.finished_at_ms = Some(record.started_at_ms);
            record.cost_state = fields.0;
            record.measured_cost_micros = fields.1;
            record.unknown_cost_calls = fields.2;
            record.cost_micros = fields.3;
            record.cost_by_role = cost_by_role
                .iter()
                .map(|(role, spent)| (role.to_string(), *spent))
                .collect();
            record.usage_by_role = Some(
                cost_by_role
                    .iter()
                    .map(|(role, _)| {
                        (
                            role.to_string(),
                            RolePromptUsage {
                                calls: 1,
                                system_bytes: 100,
                                ..Default::default()
                            },
                        )
                    })
                    .collect(),
            );
            save_record(&root, &record).unwrap();
            std::fs::create_dir_all(runs_dir(&root)).unwrap();
            let lines: Vec<String> = events.iter().map(|event| event.to_json_line()).collect();
            std::fs::write(
                events_path(&root, run_id),
                if lines.is_empty() {
                    String::new()
                } else {
                    lines.join("\n") + "\n"
                },
            )
            .unwrap();
            let summary = summarize_run(&root, run_id).unwrap();
            let (counters, honesty) = floored_run_state(&root, &record);
            (summary, counters, honesty)
        };
        type CostShape = (u64, CostState, Option<u64>, Option<u64>, u64);
        let stated = |summary: &RunSummary,
                      counters: &FlooredRunCounters,
                      honesty: &FlooredRunHonesty|
         -> CostShape {
            (
                summary.cost_micros.max(counters.cost_micros),
                summary.cost_state,
                summary.measured_cost_micros,
                summary.unknown_cost_calls,
                honesty.cost_by_role.values().sum(),
            )
        };
        let mut shapes: Vec<(CostShape, CostShape)> = Vec::new();
        // Disjoint receipts ahead of every stated total:
        // two roles at 100 beside totals stating 100.
        let (summary, counters, honesty) = seed(
            "run-role-sum-receipts",
            (CostState::Measured, Some(100), Some(0), 100),
            &[("boss", 50), ("code", 50)],
            vec![
                priced("run-role-sum-receipts", "boss", 100, 100),
                priced("run-role-sum-receipts", "code", 100, 100),
            ],
        );
        shapes.push((
            stated(&summary, &counters, &honesty),
            (200, CostState::Measured, Some(200), Some(0), 200),
        ));
        // One role stated by the record, the other by a
        // receipt: the floored map sums past the total.
        let (summary, counters, honesty) = seed(
            "run-role-sum-mixed",
            (CostState::Measured, Some(100), Some(0), 100),
            &[("boss", 100)],
            vec![priced("run-role-sum-mixed", "code", 100, 100)],
        );
        shapes.push((
            stated(&summary, &counters, &honesty),
            (200, CostState::Measured, Some(200), Some(0), 200),
        ));
        // No unpriced count stated: the raised measured
        // sum reads partial, never measured.
        let (summary, counters, honesty) = seed(
            "run-role-sum-partial",
            (CostState::Partial, Some(100), None, 100),
            &[("boss", 50), ("code", 50)],
            vec![
                priced("run-role-sum-partial", "boss", 100, 100),
                priced("run-role-sum-partial", "code", 100, 100),
            ],
        );
        shapes.push((
            stated(&summary, &counters, &honesty),
            (200, CostState::Partial, Some(200), None, 200),
        ));
        // Survivors bind as before: an honest run whose
        // totals state the role sum, and a record ahead
        // of its log.
        let (summary, counters, honesty) = seed(
            "run-role-sum-honest",
            (CostState::Measured, Some(200), Some(0), 200),
            &[("boss", 100), ("code", 100)],
            vec![
                priced("run-role-sum-honest", "boss", 100, 100),
                priced("run-role-sum-honest", "code", 100, 200),
            ],
        );
        shapes.push((
            stated(&summary, &counters, &honesty),
            (200, CostState::Measured, Some(200), Some(0), 200),
        ));
        let (summary, counters, honesty) = seed(
            "run-role-sum-ahead",
            (CostState::Measured, Some(900), Some(0), 900),
            &[("code", 900)],
            vec![priced("run-role-sum-ahead", "code", 100, 100)],
        );
        shapes.push((
            stated(&summary, &counters, &honesty),
            (900, CostState::Measured, Some(900), Some(0), 900),
        ));
        let lagging: Vec<_> = shapes
            .iter()
            .filter(|(actual, wanted)| actual != wanted)
            .collect();
        assert!(
            lagging.is_empty(),
            "summary cost lagging the disjoint role sum: {lagging:?}"
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn summary_cost_and_calls_must_not_lag_control_and_meter_events() {
        // ADR-562: the stated-spend twin of ADR-561.
        // The digest, status, and list floor cost at
        // the record, Completion totals, terminal
        // statements, and the disjoint role sum, but
        // the control and meter events stating the
        // same cumulative spend floored nothing: a log
        // stating a run cost-cap trip at 900, a budget
        // downgrade at 800, or a meter line shown at
        // 900 beside a record stating 100 certified
        // cost 100 beside its own counted trip,
        // downgrade, or meter line, a role cost-cap
        // trip at 900 certified that role at the
        // record spend, and a meter snapshot stating
        // five calls certified one model call. Every
        // figure is cumulative by writer construction:
        // check_caps stamps the planner run total for
        // scope run and the role spend for scope role,
        // maybe_budget_downgrade stamps the run total,
        // and the meter snapshot stamps the run total
        // beside the seeded usage totals, the planner
        // seeding total, role spend, and usage from
        // the base record on resume, so each stated
        // figure floors what happened. The floor
        // raises, never lowers: an honest trip at the
        // recorded spend and a record ahead of its log
        // read exactly as before, a measured sum raised
        // past the record stated measured field with
        // no unpriced count stated reads partial, and
        // the meter elapsed and cap figures floor
        // nothing, elapsed being this segment wall
        // clock and the cap a configuration, not spend.
        let root = temp_root("summary-control-floor");
        let exceeded = |run_id: &str, scope: &str, spent: u64| {
            AgentEvent::new(
                run_id,
                1,
                11,
                AgentEventKind::CostExceeded {
                    role: Some("code".to_string()),
                    spent_micros: spent,
                    cap_micros: spent,
                    scope: scope.to_string(),
                },
            )
        };
        let meter = |run_id: &str, calls: u64, spent: u64| {
            AgentEvent::new(
                run_id,
                1,
                12,
                AgentEventKind::MeterShown {
                    surface: "boss_replan".to_string(),
                    calls,
                    prompt_bytes: calls * 1_000,
                    completion_bytes: calls * 50,
                    elapsed_ms: 500,
                    spent_micros: spent,
                    cost_cap_micros: 1_000,
                    deadline_remaining_ms: None,
                },
            )
        };
        let receipt = |run_id: &str, calls: u64, measured: u64| {
            AgentEvent::new(
                run_id,
                1,
                13,
                AgentEventKind::SliceReceipt {
                    receipt: SliceReceipt {
                        step: 1,
                        action: "patch src/a.rs".to_string(),
                        outcome: "write_failed".to_string(),
                        models: vec!["coder:free".to_string()],
                        calls,
                        failed_calls: 0,
                        prompt_bytes: calls * 1_000,
                        completion_bytes: calls * 50,
                        boss_calls: 0,
                        boss_prompt_bytes: 0,
                        boss_completion_bytes: 0,
                        coder_calls: calls,
                        coder_prompt_bytes: calls * 1_000,
                        coder_completion_bytes: calls * 50,
                        latency_ms_total: calls * 300,
                        latency_ms_max: 300,
                        patches: 0,
                        gate_command: None,
                        gate_passed: None,
                        gate_tree: None,
                        cost_state: CostState::Measured,
                        measured_cost_micros: Some(measured),
                        priced_calls: calls,
                        unknown_cost_calls: 0,
                        quota_signals: Vec::new(),
                        detail: String::new(),
                    },
                },
            )
        };
        let usage = |roles: &[(&str, u64)]| {
            Some(
                roles
                    .iter()
                    .map(|(role, calls)| {
                        (
                            role.to_string(),
                            RolePromptUsage {
                                calls: *calls,
                                system_bytes: calls * 100,
                                user_bytes: calls * 900,
                                completion_bytes: calls * 50,
                                ..Default::default()
                            },
                        )
                    })
                    .collect::<BTreeMap<String, RolePromptUsage>>(),
            )
        };
        let seed = |run_id: &str,
                    fields: (CostState, Option<u64>, Option<u64>, u64),
                    cost_by_role: &[(&str, u64)],
                    usage_by_role: Option<BTreeMap<String, RolePromptUsage>>,
                    events: Vec<AgentEvent>| {
            let mut record = RunRecord::new(run_id, "task", "code");
            record.status = RunStatus::Ok;
            record.finished_at_ms = Some(record.started_at_ms);
            record.cost_state = fields.0;
            record.measured_cost_micros = fields.1;
            record.unknown_cost_calls = fields.2;
            record.cost_micros = fields.3;
            record.cost_by_role = cost_by_role
                .iter()
                .map(|(role, spent)| (role.to_string(), *spent))
                .collect();
            record.usage_by_role = usage_by_role;
            save_record(&root, &record).unwrap();
            std::fs::create_dir_all(runs_dir(&root)).unwrap();
            let lines: Vec<String> = events.iter().map(|event| event.to_json_line()).collect();
            std::fs::write(
                events_path(&root, run_id),
                if lines.is_empty() {
                    String::new()
                } else {
                    lines.join("\n") + "\n"
                },
            )
            .unwrap();
            let summary = summarize_run(&root, run_id).unwrap();
            let (counters, honesty) = floored_run_state(&root, &record);
            (summary, counters, honesty)
        };
        type ControlShape = (
            u64,
            CostState,
            Option<u64>,
            Option<u64>,
            Option<u64>,
            Option<u64>,
            Option<u64>,
            u64,
            u64,
        );
        let stated = |summary: &RunSummary,
                      counters: &FlooredRunCounters,
                      honesty: &FlooredRunHonesty|
         -> ControlShape {
            (
                summary.cost_micros.max(counters.cost_micros),
                summary.cost_state,
                summary.measured_cost_micros,
                summary.unknown_cost_calls,
                summary.model_calls,
                summary.prompt_bytes,
                summary.completion_bytes,
                summary.unreceipted_calls,
                honesty.cost_by_role.values().sum(),
            )
        };
        let mut shapes: Vec<(ControlShape, ControlShape)> = Vec::new();
        // Run cost-cap trip ahead of the record.
        let (summary, counters, honesty) = seed(
            "run-control-exceeded",
            (CostState::Measured, Some(100), Some(0), 100),
            &[("code", 100)],
            usage(&[("code", 1)]),
            vec![exceeded("run-control-exceeded", "run", 900)],
        );
        shapes.push((
            stated(&summary, &counters, &honesty),
            (
                900,
                CostState::Measured,
                Some(900),
                Some(0),
                Some(1),
                Some(1_000),
                Some(50),
                0,
                100,
            ),
        ));
        // Budget downgrade ahead of the record: its
        // spent figure is the run total, not the role.
        let (summary, counters, honesty) = seed(
            "run-control-downgrade",
            (CostState::Measured, Some(100), Some(0), 100),
            &[("code", 100)],
            usage(&[("code", 1)]),
            vec![AgentEvent::new(
                "run-control-downgrade",
                1,
                11,
                AgentEventKind::BudgetDowngrade {
                    role: "code".to_string(),
                    from_model: "coder:paid".to_string(),
                    to_model: "coder:free".to_string(),
                    spent_micros: 800,
                    cap_micros: 1_000,
                    basis: "pricing".to_string(),
                },
            )],
        );
        shapes.push((
            stated(&summary, &counters, &honesty),
            (
                800,
                CostState::Measured,
                Some(800),
                Some(0),
                Some(1),
                Some(1_000),
                Some(50),
                0,
                100,
            ),
        ));
        // Meter snapshot ahead of the record: spend,
        // calls, and bytes floor together.
        let (summary, counters, honesty) = seed(
            "run-control-meter",
            (CostState::Measured, Some(100), Some(0), 100),
            &[("code", 100)],
            usage(&[("code", 1)]),
            vec![meter("run-control-meter", 5, 900)],
        );
        shapes.push((
            stated(&summary, &counters, &honesty),
            (
                900,
                CostState::Measured,
                Some(900),
                Some(0),
                Some(5),
                Some(5_000),
                Some(250),
                0,
                100,
            ),
        ));
        // Role cost-cap trip ahead of the record: the
        // role floors, and the disjoint sum with it.
        let (summary, counters, honesty) = seed(
            "run-control-role",
            (CostState::Measured, Some(100), Some(0), 100),
            &[("boss", 100)],
            usage(&[("boss", 1)]),
            vec![exceeded("run-control-role", "role", 900)],
        );
        shapes.push((
            stated(&summary, &counters, &honesty),
            (
                1_000,
                CostState::Measured,
                Some(1_000),
                Some(0),
                Some(1),
                Some(1_000),
                Some(50),
                0,
                1_000,
            ),
        ));
        // Meter calls beside receipts covering fewer:
        // the unreceipted count floors with the calls.
        let (summary, counters, honesty) = seed(
            "run-control-unreceipted",
            (CostState::Measured, Some(200), Some(0), 200),
            &[("code", 200)],
            usage(&[("code", 2)]),
            vec![
                receipt("run-control-unreceipted", 2, 200),
                meter("run-control-unreceipted", 5, 200),
            ],
        );
        shapes.push((
            stated(&summary, &counters, &honesty),
            (
                200,
                CostState::Measured,
                Some(200),
                Some(0),
                Some(5),
                Some(5_000),
                Some(250),
                3,
                200,
            ),
        ));
        // No unpriced count stated: the raised measured
        // sum reads partial, never measured.
        let (summary, counters, honesty) = seed(
            "run-control-partial",
            (CostState::Partial, Some(100), None, 100),
            &[("code", 100)],
            usage(&[("code", 1)]),
            vec![exceeded("run-control-partial", "run", 900)],
        );
        shapes.push((
            stated(&summary, &counters, &honesty),
            (
                900,
                CostState::Partial,
                Some(900),
                None,
                Some(1),
                Some(1_000),
                Some(50),
                0,
                100,
            ),
        ));
        // Survivors bind as before: an honest trip at
        // the recorded spend, and a record ahead of
        // its meter line.
        let (summary, counters, honesty) = seed(
            "run-control-honest",
            (CostState::Measured, Some(100), Some(0), 100),
            &[("code", 100)],
            usage(&[("code", 1)]),
            vec![exceeded("run-control-honest", "run", 100)],
        );
        shapes.push((
            stated(&summary, &counters, &honesty),
            (
                100,
                CostState::Measured,
                Some(100),
                Some(0),
                Some(1),
                Some(1_000),
                Some(50),
                0,
                100,
            ),
        ));
        let (summary, counters, honesty) = seed(
            "run-control-ahead",
            (CostState::Measured, Some(900), Some(0), 900),
            &[("code", 900)],
            usage(&[("code", 1)]),
            vec![meter("run-control-ahead", 1, 100)],
        );
        shapes.push((
            stated(&summary, &counters, &honesty),
            (
                900,
                CostState::Measured,
                Some(900),
                Some(0),
                Some(1),
                Some(1_000),
                Some(50),
                0,
                900,
            ),
        ));
        let lagging: Vec<_> = shapes
            .iter()
            .filter(|(actual, wanted)| actual != wanted)
            .collect();
        assert!(
            lagging.is_empty(),
            "summary cost and calls lagging control and meter events: {lagging:?}"
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn summary_models_must_not_lag_event_or_fallback_statements() {
        // ADR-587: the models twin of the counter and
        // honesty floors (ADR-555/558). The digest,
        // status, and resume seed state the record's
        // models_used verbatim, but that map lands on
        // the record only at the terminal write (the
        // sink checkpoints counters and cost at a
        // finished step, never the resolved models), so
        // a segment that died mid-run states no model
        // for a role its log already called, switched,
        // or downgraded, and the digest certified
        // "models: none resolved" beside its own
        // counted calls and fallbacks. The opening
        // event states the role map it started from, a
        // ModelCall or Completion states the model an
        // attempt used, a FallbackUsed or
        // BudgetDowngrade states the model the role
        // switched to, and the record's sticky
        // fallback map states the model a switch
        // persisted before the segment died, so a role
        // missing from the record map floors at the
        // last model its sources state. The floor
        // raises, never lowers: a role the record
        // states keeps its stated model (a stale
        // seeded fallback and a parallel child's
        // switch can legitimately leave the terminal
        // map stating another), and an honest terminal
        // map reads exactly as before.
        let root = temp_root("summary-models-floor");
        let call = |run_id: &str, role: &str, model: &str| {
            AgentEvent::new(
                run_id,
                1,
                11,
                AgentEventKind::ModelCall {
                    role: role.to_string(),
                    model: model.to_string(),
                    system_bytes: 100,
                    user_bytes: 900,
                    completion_bytes: 50,
                    latency_ms: 300,
                    succeeded: true,
                },
            )
        };
        let seed = |run_id: &str,
                    models_used: &[(&str, &str)],
                    fallback_models: &[(&str, &str)],
                    events: Vec<AgentEvent>| {
            let mut record = RunRecord::new(run_id, "task", "code");
            record.models_used = models_used
                .iter()
                .map(|(role, model)| (role.to_string(), model.to_string()))
                .collect();
            record.fallback_models = fallback_models
                .iter()
                .map(|(role, model)| (role.to_string(), model.to_string()))
                .collect();
            save_record(&root, &record).unwrap();
            std::fs::create_dir_all(runs_dir(&root)).unwrap();
            let lines: Vec<String> = events.iter().map(|event| event.to_json_line()).collect();
            std::fs::write(
                events_path(&root, run_id),
                if lines.is_empty() {
                    String::new()
                } else {
                    lines.join("\n") + "\n"
                },
            )
            .unwrap();
            let summary = summarize_run(&root, run_id).unwrap();
            let (_, honesty) = floored_run_state(&root, &record);
            let mut floored = record.clone();
            floor_record_at_stated_sources(&root, &mut floored);
            (summary, honesty, floored)
        };
        let map = |pairs: &[(&str, &str)]| {
            pairs
                .iter()
                .map(|(role, model)| (role.to_string(), model.to_string()))
                .collect::<BTreeMap<String, String>>()
        };
        type ModelShape = (
            BTreeMap<String, String>,
            BTreeMap<String, String>,
            BTreeMap<String, String>,
            Vec<String>,
        );
        let stated = |summary: &RunSummary,
                      honesty: &FlooredRunHonesty,
                      floored: &RunRecord|
         -> ModelShape {
            (
                summary.models_used.clone(),
                honesty.models_used.clone(),
                floored.models_used.clone(),
                summary.same_model_roles.clone(),
            )
        };
        let mut shapes: Vec<(ModelShape, ModelShape)> = Vec::new();
        // Died mid-run: no terminal map, calls and a
        // switch state both seats; the last stated
        // model per role is the floor, and the coder
        // seat on the Boss model is named.
        let (summary, honesty, floored) = seed(
            "run-models-died",
            &[],
            &[],
            vec![
                call("run-models-died", "boss", "boss-model"),
                call("run-models-died", "code", "coder:paid"),
                AgentEvent::new(
                    "run-models-died",
                    1,
                    12,
                    AgentEventKind::FallbackUsed {
                        role: "code".to_string(),
                        failed_model: "coder:paid".to_string(),
                        reason: "http 429 rate limit".to_string(),
                        next_model: "boss-model".to_string(),
                    },
                ),
            ],
        );
        let wanted = map(&[("boss", "boss-model"), ("code", "boss-model")]);
        shapes.push((
            stated(&summary, &honesty, &floored),
            (
                wanted.clone(),
                wanted.clone(),
                wanted,
                vec!["code".to_string()],
            ),
        ));
        // The opening map and a downgrade state roles
        // no call reached yet.
        let (summary, honesty, floored) = seed(
            "run-models-opening",
            &[("boss", "boss-model")],
            &[],
            vec![
                AgentEvent::new(
                    "run-models-opening",
                    0,
                    1,
                    AgentEventKind::RunStarted {
                        task: "task".to_string(),
                        mode: "code".to_string(),
                        models: map(&[("boss", "boss-model"), ("judge", "judge-model")]),
                        max_steps: 20,
                        max_cost_micros: 0,
                        run_timeout_ms: 600_000,
                    },
                ),
                AgentEvent::new(
                    "run-models-opening",
                    1,
                    12,
                    AgentEventKind::BudgetDowngrade {
                        role: "debug".to_string(),
                        from_model: "coder:paid".to_string(),
                        to_model: "coder:free".to_string(),
                        spent_micros: 800,
                        cap_micros: 1_000,
                        basis: "pricing".to_string(),
                    },
                ),
            ],
        );
        let wanted = map(&[
            ("boss", "boss-model"),
            ("debug", "coder:free"),
            ("judge", "judge-model"),
        ]);
        shapes.push((
            stated(&summary, &honesty, &floored),
            (wanted.clone(), wanted.clone(), wanted, Vec::new()),
        ));
        // A persisted sticky fallback states a role
        // the lagging map never reached, beside a
        // Completion stating another missing role.
        let (summary, honesty, floored) = seed(
            "run-models-fallback",
            &[],
            &[("code", "coder:free")],
            vec![AgentEvent::new(
                "run-models-fallback",
                1,
                11,
                AgentEventKind::Completion {
                    role: "finder".to_string(),
                    model: "finder-model".to_string(),
                    cost_micros: 10,
                    total_cost_micros: 10,
                    role_total_cost_micros: 10,
                },
            )],
        );
        let wanted = map(&[("code", "coder:free"), ("finder", "finder-model")]);
        shapes.push((
            stated(&summary, &honesty, &floored),
            (wanted.clone(), wanted.clone(), wanted, Vec::new()),
        ));
        // Survivors bind as before: an honest terminal
        // map, and a record-stated role beside an
        // event stating another model for it.
        let (summary, honesty, floored) = seed(
            "run-models-honest",
            &[("boss", "boss-model"), ("code", "coder:free")],
            &[("code", "coder:free")],
            vec![call("run-models-honest", "code", "coder:free")],
        );
        let wanted = map(&[("boss", "boss-model"), ("code", "coder:free")]);
        shapes.push((
            stated(&summary, &honesty, &floored),
            (wanted.clone(), wanted.clone(), wanted, Vec::new()),
        ));
        let (summary, honesty, floored) = seed(
            "run-models-stated",
            &[("code", "coder:paid")],
            &[("code", "coder:free")],
            vec![call("run-models-stated", "code", "coder:free")],
        );
        let wanted = map(&[("code", "coder:paid")]);
        shapes.push((
            stated(&summary, &honesty, &floored),
            (wanted.clone(), wanted.clone(), wanted, Vec::new()),
        ));
        let lagging: Vec<_> = shapes
            .iter()
            .filter(|(actual, wanted)| actual != wanted)
            .collect();
        assert!(
            lagging.is_empty(),
            "summary models lagging event or fallback statements: {lagging:?}"
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn current_action_must_not_lag_the_steps_its_log_finished() {
        // ADR-589: the current-action twin of the
        // counter floor (ADR-555/557) and the record
        // label ADR-588 judges. The status surfaces
        // raise current_step at the floored counters
        // and the resume seed floors the same way, but
        // both stated the record's current_action
        // verbatim, so a record lagging its log
        // certified a step count beside an action an
        // earlier step finished (or none), a pair no
        // writer stamped: the sink stamps
        // current_step and current_action together
        // from each StepFinished event, before
        // appending it, so a record ahead of or level
        // with its finished count keeps its stated
        // pair, and a record behind that count states
        // the last action its log finished. The
        // terminal attempted count still raises the
        // step beside that last finished action, and
        // an incoherent StepFinished the loader skips
        // floors nothing.
        let root = temp_root("current-action-floor");
        let finished = |run_id: &str, step: u32, action: &str| {
            AgentEvent::new(
                run_id,
                step,
                10,
                AgentEventKind::StepFinished {
                    action: action.to_string(),
                    verified: true,
                    judge: None,
                    gate_command: None,
                    gate_tree: None,
                },
            )
        };
        let seed =
            |run_id: &str, steps: u32, current: (u32, Option<&str>), events: Vec<AgentEvent>| {
                let mut record = RunRecord::new(run_id, "task", "code");
                record.status = RunStatus::Ok;
                record.finished_at_ms = Some(record.started_at_ms);
                record.steps = steps;
                record.current_step = current.0;
                record.current_action = current.1.map(str::to_string);
                save_record(&root, &record).unwrap();
                std::fs::create_dir_all(runs_dir(&root)).unwrap();
                let lines: Vec<String> = events.iter().map(|event| event.to_json_line()).collect();
                std::fs::write(
                    events_path(&root, run_id),
                    if lines.is_empty() {
                        String::new()
                    } else {
                        lines.join("\n") + "\n"
                    },
                )
                .unwrap();
                let (counters, _) = floored_run_state(&root, &record);
                let mut floored = record.clone();
                floor_record_at_stated_sources(&root, &mut floored);
                (
                    counters.steps,
                    floored.current_step,
                    floored.current_action.clone(),
                )
            };
        type CurrentShape = (u32, u32, Option<String>);
        let shapes: Vec<(CurrentShape, CurrentShape)> = vec![
            // Lagging record: three finished steps, the
            // record still stating the first.
            (
                seed(
                    "run-current-lagging",
                    1,
                    (1, Some("patch src/a.rs")),
                    vec![
                        finished("run-current-lagging", 1, "patch src/a.rs"),
                        finished("run-current-lagging", 2, "verify `cargo test`"),
                        finished("run-current-lagging", 3, "done"),
                    ],
                ),
                (3, 3, Some("done".to_string())),
            ),
            // No action stated beside finished steps.
            (
                seed(
                    "run-current-absent",
                    0,
                    (0, None),
                    vec![
                        finished("run-current-absent", 1, "patch src/a.rs"),
                        finished("run-current-absent", 2, "verify `cargo test`"),
                    ],
                ),
                (2, 2, Some("verify `cargo test`".to_string())),
            ),
            // Terminal attempted count past the finished
            // steps: the step raises to the terminal
            // statement, the action to the last finished.
            (
                seed(
                    "run-current-terminal",
                    1,
                    (1, Some("patch src/a.rs")),
                    vec![
                        finished("run-current-terminal", 1, "patch src/a.rs"),
                        finished("run-current-terminal", 2, "patch src/b.rs"),
                        AgentEvent::new(
                            "run-current-terminal",
                            7,
                            11,
                            AgentEventKind::RunFinished {
                                status: "ok".to_string(),
                                steps: 7,
                                patches: 2,
                                verifications: 0,
                                cost_micros: 0,
                                duration_ms: 5,
                                files_touched: vec!["src/a.rs".to_string(), "src/b.rs".to_string()],
                                error: None,
                                error_kind: None,
                                stop_reason: crate::engine::StopReason::Complete,
                                budget_kind: None,
                                failure_category: None,
                                next_action: crate::engine::NextAction::NoneComplete,
                                next_action_detail: "run finished".to_string(),
                                summary: None,
                            },
                        ),
                    ],
                ),
                (7, 7, Some("patch src/b.rs".to_string())),
            ),
            // Survivors bind as before: a record ahead of
            // its log (the sink saves before appending),
            // a record level with its finished count
            // stating another action, no log at all, and
            // an incoherent finished step the loader
            // skips beside a stated one.
            (
                seed(
                    "run-current-ahead",
                    5,
                    (5, Some("patch src/x.rs")),
                    vec![
                        finished("run-current-ahead", 1, "patch src/a.rs"),
                        finished("run-current-ahead", 2, "done"),
                    ],
                ),
                (5, 5, Some("patch src/x.rs".to_string())),
            ),
            (
                seed(
                    "run-current-level",
                    2,
                    (2, Some("patch src/x.rs")),
                    vec![
                        finished("run-current-level", 1, "patch src/a.rs"),
                        finished("run-current-level", 2, "done"),
                    ],
                ),
                (2, 2, Some("patch src/x.rs".to_string())),
            ),
            (
                seed(
                    "run-current-nolog",
                    2,
                    (2, Some("patch src/a.rs")),
                    Vec::new(),
                ),
                (2, 2, Some("patch src/a.rs".to_string())),
            ),
            (
                seed(
                    "run-current-skipped",
                    0,
                    (0, None),
                    vec![
                        finished("run-current-skipped", 1, "patch src/a.rs"),
                        finished("run-current-skipped", 2, "banana"),
                    ],
                ),
                (1, 1, Some("patch src/a.rs".to_string())),
            ),
        ];
        let lagging: Vec<_> = shapes
            .iter()
            .filter(|(actual, wanted)| actual != wanted)
            .collect();
        assert!(
            lagging.is_empty(),
            "current action lagging the finished steps: {lagging:?}"
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn fallback_and_downgrade_events_must_switch_to_a_different_model() {
        // ADR-524: the switch-identity twin of ADR-522.
        // The sticky-switch naming now refuses a blank
        // role or model, but a switch stating the same
        // model on both sides was judged nowhere, so a
        // crafted log stating a fallback from model-x to
        // model-x (or a budget downgrade from model-x to
        // model-x) read clean, the digest counted and
        // detailed a switch that never moved, and the
        // sink persisted model-x as the sticky fallback
        // a resume seeds, certifying the failed or
        // expensive model as its own replacement. Every
        // writer takes the next/to model from a later
        // position in the de-duplicated candidate chain
        // (completion fallback, refusal-loop advance,
        // budget downgrade) or from the kept candidates
        // beside a dropped unadvertised one (pre-flight),
        // so both sides naming one model is a shape no
        // writer leaves; a padded model id stated
        // verbatim beside its unpadded twin is a
        // different stated id and binds as before,
        // exactly as in ADR-522.
        let root = temp_root("event-switch-same-model");
        let fallback = |failed_model: &str, next_model: &str| {
            AgentEvent::new(
                "run-switch-same-model",
                1,
                10,
                AgentEventKind::FallbackUsed {
                    role: "code".to_string(),
                    failed_model: failed_model.to_string(),
                    reason: "rate limited".to_string(),
                    next_model: next_model.to_string(),
                },
            )
        };
        let downgrade = |from_model: &str, to_model: &str| {
            AgentEvent::new(
                "run-switch-same-model",
                1,
                11,
                AgentEventKind::BudgetDowngrade {
                    role: "code".to_string(),
                    from_model: from_model.to_string(),
                    to_model: to_model.to_string(),
                    spent_micros: 800,
                    cap_micros: 1_000,
                    basis: "pricing".to_string(),
                },
            )
        };
        // A crafted log, seeded line by line the way a
        // stranger checkout seeds it: two same-model
        // switches beside three stated ones.
        std::fs::create_dir_all(runs_dir(&root)).unwrap();
        let lines: Vec<String> = [
            fallback("model-x", "model-x"),
            downgrade("model-x", "model-x"),
            fallback("model-x", "model-y"),
            downgrade("model-y", "model-z"),
            fallback(" model-x ", "model-x"),
        ]
        .iter()
        .map(|event| event.to_json_line())
        .collect();
        std::fs::write(
            events_path(&root, "run-switch-same-model"),
            lines.join("\n") + "\n",
        )
        .unwrap();
        let (events, skipped) = read_events(&root, "run-switch-same-model").unwrap();
        assert_eq!(events.len(), 3, "only the stated switches bind");
        assert_eq!(
            skipped, 2,
            "the same-model switches are skipped and counted"
        );
        // The writer side refuses the same shapes: an
        // append the loader would skip is never persisted.
        append_event(
            &root,
            "run-switch-same-model",
            &fallback("model-x", "model-x"),
        );
        append_event(
            &root,
            "run-switch-same-model",
            &downgrade("model-y", "model-y"),
        );
        let (events, skipped) = read_events(&root, "run-switch-same-model").unwrap();
        assert_eq!(events.len(), 3);
        assert_eq!(skipped, 2);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn budget_downgrade_event_must_state_a_trigger_that_could_fire() {
        // ADR-526: the trigger-shape twin of ADR-522/524.
        // The BudgetDowngrade naming and switch identity
        // now refuse a blank role or model and a switch
        // that never moved, but the trigger the event
        // states was judged nowhere, so a crafted log
        // stating a boss downgrade at zero spend under a
        // zero cap on a basis no writer stamps read
        // clean: the digest counted and detailed it, and
        // the sink persisted its to_model as the sticky
        // fallback a resume seeds for a role the budget
        // never downgrades. The one writer fires only
        // for code/debug, only on measured spend at or
        // past 80% of a nonzero run-wide cap and below
        // the cap itself, and stamps basis `pricing` or
        // `chain_order` (ADR-064), so any other role,
        // spend, cap, or basis is a shape no writer
        // leaves. The exact 80% boundary and a spend one
        // micro-dollar under the cap bind as before.
        let root = temp_root("event-downgrade-trigger");
        let downgrade = |role: &str, spent_micros: u64, cap_micros: u64, basis: &str| {
            AgentEvent::new(
                "run-downgrade-trigger",
                1,
                11,
                AgentEventKind::BudgetDowngrade {
                    role: role.to_string(),
                    from_model: "model-x".to_string(),
                    to_model: "model-y".to_string(),
                    spent_micros,
                    cap_micros,
                    basis: basis.to_string(),
                },
            )
        };
        // A crafted log, seeded line by line the way a
        // stranger checkout seeds it: eleven triggers no
        // writer could leave beside three stated ones.
        std::fs::create_dir_all(runs_dir(&root)).unwrap();
        let lines: Vec<String> = [
            downgrade("boss", 800, 1_000, "pricing"),
            downgrade("judge", 800, 1_000, "pricing"),
            downgrade("chat", 800, 1_000, "chain_order"),
            downgrade("coder", 800, 1_000, "pricing"),
            downgrade("code", 0, 1_000, "pricing"),
            downgrade("code", 800, 0, "pricing"),
            downgrade("code", 799, 1_000, "pricing"),
            downgrade("code", 1_000, 1_000, "pricing"),
            downgrade("debug", 1_500, 1_000, "chain_order"),
            downgrade("code", 800, 1_000, "banana"),
            downgrade("code", 800, 1_000, " pricing"),
            downgrade("code", 800, 1_000, "pricing"),
            downgrade("debug", 999, 1_000, "chain_order"),
            downgrade("debug", 4, 5, "pricing"),
        ]
        .iter()
        .map(|event| event.to_json_line())
        .collect();
        std::fs::write(
            events_path(&root, "run-downgrade-trigger"),
            lines.join("\n") + "\n",
        )
        .unwrap();
        let (events, skipped) = read_events(&root, "run-downgrade-trigger").unwrap();
        assert_eq!(events.len(), 3, "only the stated triggers bind");
        assert_eq!(
            skipped, 11,
            "the impossible triggers are skipped and counted"
        );
        // The writer side refuses the same shapes: an
        // append the loader would skip is never persisted.
        append_event(
            &root,
            "run-downgrade-trigger",
            &downgrade("boss", 800, 1_000, "pricing"),
        );
        append_event(
            &root,
            "run-downgrade-trigger",
            &downgrade("code", 100, 1_000, "pricing"),
        );
        let (events, skipped) = read_events(&root, "run-downgrade-trigger").unwrap();
        assert_eq!(events.len(), 3);
        assert_eq!(skipped, 11);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn cost_exceeded_event_must_state_a_trigger_that_could_fire() {
        // ADR-529: the trigger-shape twin of ADR-526. The
        // BudgetDowngrade trigger now refuses a shape no
        // writer could leave, but the CostExceeded trigger
        // beside it was judged nowhere, so a crafted log
        // stating a cost-cap trip at zero spend under a
        // zero cap, on a scope no writer stamps, for no
        // role read clean: the digest counted it and
        // stated a cost-cap trip that could never fire.
        // The one writer (`check_caps`) fires only on a
        // nonzero cap the measured spend has reached or
        // passed, stamps scope `run` or `role`, and names
        // the role whose completion the cap refused, so
        // any other spend, cap, scope, or stated blank or
        // padded role is a shape no writer leaves. A
        // spend exactly at the cap and a spend past it
        // bind as before; the unstated role seeded here
        // refused from ADR-533.
        let root = temp_root("event-cost-exceeded-trigger");
        let exceeded = |role: Option<&str>, spent_micros: u64, cap_micros: u64, scope: &str| {
            AgentEvent::new(
                "run-cost-exceeded-trigger",
                1,
                11,
                AgentEventKind::CostExceeded {
                    role: role.map(str::to_string),
                    spent_micros,
                    cap_micros,
                    scope: scope.to_string(),
                },
            )
        };
        // A crafted log, seeded line by line the way a
        // stranger checkout seeds it: eight triggers no
        // writer could leave beside two stated ones.
        std::fs::create_dir_all(runs_dir(&root)).unwrap();
        let lines: Vec<String> = [
            exceeded(Some("code"), 0, 0, "run"),
            exceeded(Some("code"), 999, 1_000, "run"),
            exceeded(Some("code"), 0, 1_000, "role"),
            exceeded(Some("code"), 1_000, 1_000, "banana"),
            exceeded(Some("code"), 1_000, 1_000, " run"),
            exceeded(Some(""), 1_000, 1_000, "run"),
            exceeded(Some(" code"), 1_000, 1_000, "role"),
            exceeded(Some("code"), 1_000, 1_000, "run"),
            exceeded(Some("debug"), 1_500, 1_000, "role"),
            exceeded(None, 1_000, 1_000, "run"),
        ]
        .iter()
        .map(|event| event.to_json_line())
        .collect();
        std::fs::write(
            events_path(&root, "run-cost-exceeded-trigger"),
            lines.join("\n") + "\n",
        )
        .unwrap();
        let (events, skipped) = read_events(&root, "run-cost-exceeded-trigger").unwrap();
        assert_eq!(events.len(), 2, "only the stated triggers bind");
        assert_eq!(
            skipped, 8,
            "the impossible triggers are skipped and counted"
        );
        // The writer side refuses the same shapes: an
        // append the loader would skip is never persisted.
        append_event(
            &root,
            "run-cost-exceeded-trigger",
            &exceeded(Some("code"), 0, 0, "run"),
        );
        append_event(
            &root,
            "run-cost-exceeded-trigger",
            &exceeded(Some("code"), 1_000, 1_000, "banana"),
        );
        let (events, skipped) = read_events(&root, "run-cost-exceeded-trigger").unwrap();
        assert_eq!(events.len(), 2);
        assert_eq!(skipped, 8);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn repair_event_must_state_the_one_attempt_and_a_named_role() {
        // ADR-530: the repair-family twin of ADR-520/522.
        // The sticky-switch and spend events now name
        // their role, but the five one-shot repair kinds
        // beside them were judged nowhere, so a crafted
        // log stating a fortieth JSON repair for no role,
        // a zeroth truncation recovery, a padded-role
        // empty action, an abort re-prompt on attempt
        // two, and a malformed read for a blank role read
        // clean: the digest counted four of the five and
        // the replay certified recoveries no writer could
        // leave. Every writer stamps attempt 1 — exactly
        // one repair, recovery, or re-prompt per step,
        // then the run aborts, escalates, or walks the
        // chain — and names the canonical role whose
        // reply it repaired, so any other attempt or a
        // blank or padded role is a shape no writer
        // leaves. A stated non-canonical role name binds
        // as before, exactly as in ADR-520.
        let root = temp_root("event-repair-attempt");
        let repair = |kind: AgentEventKind| AgentEvent::new("run-repair-attempt", 1, 11, kind);
        let json_repair = |role: &str, attempt: u32| {
            repair(AgentEventKind::JsonRepair {
                role: role.to_string(),
                attempt,
                succeeded: true,
                detail: "trailing comma".to_string(),
            })
        };
        // A crafted log, seeded line by line the way a
        // stranger checkout seeds it: seven shapes no
        // writer could leave beside five stated ones,
        // one per kind.
        std::fs::create_dir_all(runs_dir(&root)).unwrap();
        let lines: Vec<String> = [
            json_repair("", 40),
            json_repair("code", 0),
            repair(AgentEventKind::TruncationRecovery {
                role: "code".to_string(),
                attempt: 2,
                succeeded: false,
                detail: "unclosed braces".to_string(),
            }),
            repair(AgentEventKind::EmptyAction {
                role: " code".to_string(),
                attempt: 1,
                succeeded: true,
                detail: "empty object".to_string(),
            }),
            repair(AgentEventKind::AbortReprompt {
                role: "debug".to_string(),
                attempt: 2,
                succeeded: true,
                detail: "claimed missing context".to_string(),
            }),
            repair(AgentEventKind::MalformedRead {
                role: " ".to_string(),
                attempt: 1,
                succeeded: false,
                detail: "read named no file".to_string(),
            }),
            repair(AgentEventKind::MalformedRead {
                role: "code".to_string(),
                attempt: 3,
                succeeded: true,
                detail: "read named no file".to_string(),
            }),
            json_repair("code", 1),
            repair(AgentEventKind::TruncationRecovery {
                role: "debug".to_string(),
                attempt: 1,
                succeeded: true,
                detail: "unclosed braces".to_string(),
            }),
            repair(AgentEventKind::EmptyAction {
                role: "code".to_string(),
                attempt: 1,
                succeeded: false,
                detail: "empty object".to_string(),
            }),
            repair(AgentEventKind::AbortReprompt {
                role: "code".to_string(),
                attempt: 1,
                succeeded: true,
                detail: "claimed missing context".to_string(),
            }),
            repair(AgentEventKind::MalformedRead {
                role: "reviewer".to_string(),
                attempt: 1,
                succeeded: true,
                detail: "read named no file".to_string(),
            }),
        ]
        .iter()
        .map(|event| event.to_json_line())
        .collect();
        std::fs::write(
            events_path(&root, "run-repair-attempt"),
            lines.join("\n") + "\n",
        )
        .unwrap();
        let (events, skipped) = read_events(&root, "run-repair-attempt").unwrap();
        assert_eq!(events.len(), 5, "only the stated one-shots bind");
        assert_eq!(skipped, 7, "the impossible shapes are skipped and counted");
        // The writer side refuses the same shapes: an
        // append the loader would skip is never persisted.
        append_event(&root, "run-repair-attempt", &json_repair("", 40));
        append_event(&root, "run-repair-attempt", &json_repair("code", 0));
        let (events, skipped) = read_events(&root, "run-repair-attempt").unwrap();
        assert_eq!(events.len(), 5);
        assert_eq!(skipped, 7);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn meter_shown_event_must_state_a_surface_the_writer_stamps() {
        // ADR-531: the vocabulary twin of ADR-526/529.
        // The BudgetDowngrade basis and CostExceeded
        // scope now refuse a word no writer stamps, but
        // the MeterShown surface beside them was judged
        // nowhere, so a crafted log stating a meter line
        // shown on an invented surface read clean: the
        // digest's default arm counted it as a
        // coder-permission line, certifying budget
        // permission text shown to the coder that no
        // prompt ever carried. The one writer
        // (`note_meter_shown`) is called from exactly
        // three sites and stamps surface `boss_replan`,
        // `escalation`, or `coder_permission`, so any
        // other surface is a shape no writer leaves.
        // The three stated surfaces bind as before,
        // whatever snapshot they carry.
        let root = temp_root("event-meter-surface");
        let meter = |surface: &str| {
            AgentEvent::new(
                "run-meter-surface",
                1,
                11,
                AgentEventKind::MeterShown {
                    surface: surface.to_string(),
                    calls: 3,
                    prompt_bytes: 12_000,
                    completion_bytes: 900,
                    elapsed_ms: 4_000,
                    spent_micros: 25_000,
                    cost_cap_micros: 1_000_000,
                    deadline_remaining_ms: None,
                },
            )
        };
        // A crafted log, seeded line by line the way a
        // stranger checkout seeds it: five surfaces no
        // writer stamps beside the three stated ones.
        std::fs::create_dir_all(runs_dir(&root)).unwrap();
        let lines: Vec<String> = [
            meter("banana"),
            meter(""),
            meter(" boss_replan"),
            meter("Boss_Replan"),
            meter("coder"),
            meter("boss_replan"),
            meter("escalation"),
            meter("coder_permission"),
        ]
        .iter()
        .map(|event| event.to_json_line())
        .collect();
        std::fs::write(
            events_path(&root, "run-meter-surface"),
            lines.join("\n") + "\n",
        )
        .unwrap();
        let (events, skipped) = read_events(&root, "run-meter-surface").unwrap();
        assert_eq!(events.len(), 3, "only the stated surfaces bind");
        assert_eq!(skipped, 5, "the invented surfaces are skipped and counted");
        // The writer side refuses the same shapes: an
        // append the loader would skip is never persisted.
        append_event(&root, "run-meter-surface", &meter("banana"));
        append_event(&root, "run-meter-surface", &meter(""));
        let (events, skipped) = read_events(&root, "run-meter-surface").unwrap();
        assert_eq!(events.len(), 3);
        assert_eq!(skipped, 5);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn repair_family_event_must_state_a_shape_the_writer_leaves() {
        // ADR-532: the remaining repair-family twin of
        // ADR-530. The five one-shot kinds now state the
        // one attempt for a named role, but the four
        // kinds beside them stating a streak or a field
        // were judged nowhere, so a crafted log stating
        // a format budget exhausted after one failure
        // for no role, an input repair of no field by an
        // invented coercion, a JSON extraction for a
        // padded role, and an envelope rejection for a
        // blank role read clean: the digest counted the
        // extraction and the replay certified repairs
        // no writer could leave. The format budget
        // fires only at the third consecutive failure
        // and names its role; input repair names its
        // role, a schema field path, and one coercion
        // the repair machinery stamps; extraction and
        // rejection name their role. An extraction
        // discarding zero bytes (the closing-brace
        // repair of a whole reply) and a rejection
        // naming the empty unknown key verbatim bind
        // as before, since both are shapes the writers
        // leave.
        let root = temp_root("event-repair-family");
        let event = |kind: AgentEventKind| AgentEvent::new("run-repair-family", 1, 11, kind);
        let budget = |role: &str, failures: u32| {
            event(AgentEventKind::FormatBudgetExhausted {
                role: role.to_string(),
                failures,
                detail: "unparseable reply".to_string(),
            })
        };
        let input = |role: &str, field: &str, coercion: &str| {
            event(AgentEventKind::InputRepair {
                role: role.to_string(),
                field: field.to_string(),
                coercion: coercion.to_string(),
            })
        };
        // A crafted log, seeded line by line the way a
        // stranger checkout seeds it: ten shapes no
        // writer could leave beside six stated ones.
        std::fs::create_dir_all(runs_dir(&root)).unwrap();
        let lines: Vec<String> = [
            budget("", 1),
            budget("code", 0),
            budget("code", 2),
            budget(" code", 3),
            input("code", "", "stringified_json"),
            input("code", " done", "stringified_json"),
            input("code", "done", "banana"),
            input("", "done", "boolean_string"),
            event(AgentEventKind::JsonExtraction {
                role: " code".to_string(),
                discarded_bytes: 12,
                detail: "leading data discarded".to_string(),
            }),
            event(AgentEventKind::EnvelopeRejected {
                role: " ".to_string(),
                field: "surprise".to_string(),
                detail: "unknown field".to_string(),
            }),
            budget("code", 3),
            input("code", "patches[0]", "stringified_json"),
            input("boss", "$", "empty_object_omitted"),
            event(AgentEventKind::JsonExtraction {
                role: "code".to_string(),
                discarded_bytes: 0,
                detail: "missing closing brace appended".to_string(),
            }),
            event(AgentEventKind::EnvelopeRejected {
                role: "code".to_string(),
                field: String::new(),
                detail: "unknown field ``".to_string(),
            }),
            event(AgentEventKind::EnvelopeRejected {
                role: "reviewer".to_string(),
                field: "patches[0].surprise".to_string(),
                detail: "unknown field".to_string(),
            }),
        ]
        .iter()
        .map(|event| event.to_json_line())
        .collect();
        std::fs::write(
            events_path(&root, "run-repair-family"),
            lines.join("\n") + "\n",
        )
        .unwrap();
        let (events, skipped) = read_events(&root, "run-repair-family").unwrap();
        assert_eq!(events.len(), 6, "only the stated shapes bind");
        assert_eq!(skipped, 10, "the impossible shapes are skipped and counted");
        // The writer side refuses the same shapes: an
        // append the loader would skip is never persisted.
        append_event(&root, "run-repair-family", &budget("", 1));
        append_event(&root, "run-repair-family", &input("code", "done", "banana"));
        let (events, skipped) = read_events(&root, "run-repair-family").unwrap();
        assert_eq!(events.len(), 6);
        assert_eq!(skipped, 10);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn optional_role_event_must_state_the_role_its_writer_stamps() {
        // ADR-533: the optional-role twin of
        // ADR-520/529. The spend and cost-cap events now
        // name their role when they state one, but the
        // two optional role fields were judged by
        // neither writer's shape: a crafted log stating
        // a step started for a blank or padded role,
        // and a cost-cap trip stating no role at all,
        // read clean, and the replay certified a step
        // owned by nobody beside a cap trip refusing a
        // completion nobody placed. The step writer
        // stamps the planner's acting role, which a
        // scripted planner legitimately leaves unstated
        // but never states blank; the cost-cap writer
        // (`check_caps`) always stamps the role whose
        // completion the cap refused. An unstated step
        // role and stated named roles, a non-canonical
        // name included, bind as before.
        let root = temp_root("event-optional-role");
        let event = |kind: AgentEventKind| AgentEvent::new("run-optional-role", 1, 11, kind);
        let step = |role: Option<&str>| {
            event(AgentEventKind::StepStarted {
                action: "patch lib.rs".to_string(),
                role: role.map(str::to_string),
            })
        };
        let exceeded = |role: Option<&str>, scope: &str| {
            event(AgentEventKind::CostExceeded {
                role: role.map(str::to_string),
                spent_micros: 1_000,
                cap_micros: 1_000,
                scope: scope.to_string(),
            })
        };
        // A crafted log, seeded line by line the way a
        // stranger checkout seeds it: four shapes no
        // writer could leave beside five stated ones.
        std::fs::create_dir_all(runs_dir(&root)).unwrap();
        let lines: Vec<String> = [
            step(Some("")),
            step(Some(" code")),
            exceeded(None, "run"),
            exceeded(None, "role"),
            step(None),
            step(Some("code")),
            step(Some("reviewer")),
            exceeded(Some("code"), "run"),
            exceeded(Some("debug"), "role"),
        ]
        .iter()
        .map(|event| event.to_json_line())
        .collect();
        std::fs::write(
            events_path(&root, "run-optional-role"),
            lines.join("\n") + "\n",
        )
        .unwrap();
        let (events, skipped) = read_events(&root, "run-optional-role").unwrap();
        assert_eq!(events.len(), 5, "only the stated shapes bind");
        assert_eq!(skipped, 4, "the impossible shapes are skipped and counted");
        // The writer side refuses the same shapes: an
        // append the loader would skip is never persisted.
        append_event(&root, "run-optional-role", &step(Some("")));
        append_event(&root, "run-optional-role", &exceeded(None, "run"));
        let (events, skipped) = read_events(&root, "run-optional-role").unwrap();
        assert_eq!(events.len(), 5);
        assert_eq!(skipped, 4);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn transport_retry_budget_event_must_state_a_trigger_that_could_fire() {
        // ADR-534: the transport-budget twin of
        // ADR-526/529. The BudgetDowngrade and
        // CostExceeded triggers now refuse a shape that
        // could never fire, but the
        // TransportRetryBudgetExhausted trigger beside
        // them was judged nowhere, so a crafted log
        // stating a retry budget exhausted at zero
        // spend under a zero budget, or a millisecond
        // short of the budget, for no role read clean,
        // and the replay certified a structured stop
        // the harness never takes. The one writer
        // (`transport_retry_budget_error`, ADR-091)
        // fires only once the measured retry/fallback
        // wait has reached the configured per-step
        // budget — a nonzero budget, bounded
        // 10000..=600000 where a caller states it —
        // and names the canonical role whose chain
        // burned it. A wait exactly at the budget, a
        // wait past it, and a stated non-canonical role
        // name bind as before.
        let root = temp_root("event-transport-budget");
        let budget = |role: &str, budget_ms: u64, spent_ms: u64| {
            AgentEvent::new(
                "run-transport-budget",
                1,
                11,
                AgentEventKind::TransportRetryBudgetExhausted {
                    role: role.to_string(),
                    budget_ms,
                    spent_ms,
                    detail: "tried model-x; last failure: timeout".to_string(),
                },
            )
        };
        // A crafted log, seeded line by line the way a
        // stranger checkout seeds it: six shapes no
        // writer could leave beside three stated ones.
        std::fs::create_dir_all(runs_dir(&root)).unwrap();
        let lines: Vec<String> = [
            budget("", 180_000, 180_000),
            budget(" code", 180_000, 180_000),
            budget("code", 0, 0),
            budget("code", 180_000, 0),
            budget("code", 180_000, 179_999),
            budget(" ", 10_000, 20_000),
            budget("code", 180_000, 180_000),
            budget("debug", 10_000, 250_000),
            budget("reviewer", 300, 300),
        ]
        .iter()
        .map(|event| event.to_json_line())
        .collect();
        std::fs::write(
            events_path(&root, "run-transport-budget"),
            lines.join("\n") + "\n",
        )
        .unwrap();
        let (events, skipped) = read_events(&root, "run-transport-budget").unwrap();
        assert_eq!(events.len(), 3, "only the stated triggers bind");
        assert_eq!(skipped, 6, "the impossible shapes are skipped and counted");
        // The writer side refuses the same shapes: an
        // append the loader would skip is never persisted.
        append_event(&root, "run-transport-budget", &budget("code", 0, 0));
        append_event(&root, "run-transport-budget", &budget("", 180_000, 180_000));
        let (events, skipped) = read_events(&root, "run-transport-budget").unwrap();
        assert_eq!(events.len(), 3);
        assert_eq!(skipped, 6);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn context_budget_event_must_state_a_trigger_that_could_fire() {
        // ADR-535: the context-budget twin of
        // ADR-526/529/534. The downgrade, cost-cap, and
        // transport-budget triggers now refuse a shape
        // that could never fire, but the
        // ContextBudgetExceeded trigger beside them was
        // judged nowhere, so a crafted log stating a
        // prompt refused for exceeding a window it fits
        // inside, or a zero window, for no role and no
        // model read clean, and the replay certified a
        // completion never sent that the assertion
        // would have sent. The one writer (the ADR-138
        // assertion in `complete`) fires only when the
        // estimated prompt plus the resolved output cap
        // exceeds a stated nonzero served window, and
        // names the canonical role and the candidate
        // model it refused; its ContextWindowUnknown
        // twin names the same pair for the call sent
        // unchecked. An estimate one token over the
        // window, a stated non-canonical role name, and
        // a padded model id stated verbatim bind as
        // before.
        let root = temp_root("event-context-budget");
        let event = |kind: AgentEventKind| AgentEvent::new("run-context-budget", 1, 11, kind);
        let exceeded = |role: &str, model: &str, estimated: u64, cap: u32, window: u64| {
            event(AgentEventKind::ContextBudgetExceeded {
                role: role.to_string(),
                model: model.to_string(),
                prompt_bytes: 4_000,
                estimated_prompt_tokens: estimated,
                output_cap_tokens: cap,
                window_tokens: window,
                detail: "not sent; no candidate remains".to_string(),
            })
        };
        let unknown = |role: &str, model: &str| {
            event(AgentEventKind::ContextWindowUnknown {
                role: role.to_string(),
                model: model.to_string(),
                detail: "no stated served window; sent unchecked".to_string(),
            })
        };
        // A crafted log, seeded line by line the way a
        // stranger checkout seeds it: eight shapes no
        // writer could leave beside five stated ones.
        std::fs::create_dir_all(runs_dir(&root)).unwrap();
        let lines: Vec<String> = [
            exceeded("", "model-x", 1_000, 8_192, 4_096),
            exceeded(" code", "model-x", 1_000, 8_192, 4_096),
            exceeded("code", "", 1_000, 8_192, 4_096),
            exceeded("code", "model-x", 1_000, 8_192, 0),
            exceeded("code", "model-x", 1_000, 8_192, 9_192),
            exceeded("code", "model-x", 100, 100, 100_000),
            unknown("", "model-x"),
            unknown("code", " "),
            exceeded("code", "model-x", 1_001, 8_192, 9_192),
            exceeded("reviewer", " model-x ", 5_000, 8_192, 4_096),
            exceeded("debug", "model-y", 10_000, 2_048, 4_096),
            unknown("code", "model-x"),
            unknown("reviewer", " model-x "),
        ]
        .iter()
        .map(|event| event.to_json_line())
        .collect();
        std::fs::write(
            events_path(&root, "run-context-budget"),
            lines.join("\n") + "\n",
        )
        .unwrap();
        let (events, skipped) = read_events(&root, "run-context-budget").unwrap();
        assert_eq!(events.len(), 5, "only the stated triggers bind");
        assert_eq!(skipped, 8, "the impossible shapes are skipped and counted");
        // The writer side refuses the same shapes: an
        // append the loader would skip is never persisted.
        append_event(
            &root,
            "run-context-budget",
            &exceeded("code", "model-x", 100, 100, 100_000),
        );
        append_event(&root, "run-context-budget", &unknown("", "model-x"));
        let (events, skipped) = read_events(&root, "run-context-budget").unwrap();
        assert_eq!(events.len(), 5);
        assert_eq!(skipped, 8);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn protocol_termination_event_must_state_a_shape_its_writer_stamps() {
        // ADR-536: the protocol-termination twin of
        // ADR-530/531. The one-shot repair kinds now state
        // the one attempt and a named role, and a
        // MeterShown event states a stamped surface, but
        // the ProtocolTermination shape beside them was
        // judged nowhere, so a crafted log stating a
        // zeroth protocol reply of an invented shape for
        // no role read clean and the digest counted it as
        // a protocol surrender no reply ever made. The
        // one writer (`note_protocol_termination`,
        // ADR-140) stamps one of the five
        // TerminationShape spellings, the 1-based reply
        // count for the answering model, and the
        // canonical role whose reply surrendered. The
        // five stated shapes, a later attempt, and a
        // stated non-canonical role name bind as before.
        let root = temp_root("event-protocol-termination");
        let event = |kind: AgentEventKind| AgentEvent::new("run-protocol-termination", 1, 11, kind);
        let termination = |role: &str, shape: &str, attempt: u32| {
            event(AgentEventKind::ProtocolTermination {
                role: role.to_string(),
                shape: shape.to_string(),
                attempt,
                detail: "was empty (no content at all)".to_string(),
            })
        };
        // A crafted log, seeded line by line the way a
        // stranger checkout seeds it: six shapes no
        // writer could leave beside seven stated ones.
        std::fs::create_dir_all(runs_dir(&root)).unwrap();
        let lines: Vec<String> = [
            termination("", "empty_content", 1),
            termination(" code", "empty_content", 1),
            termination("code", "banana", 1),
            termination("code", "", 1),
            termination("code", "Empty_Content", 1),
            termination("code", "empty_content", 0),
            termination("code", "empty_content", 1),
            termination("code", "reasoning_only", 2),
            termination("boss", "no_envelope", 1),
            termination("boss", "empty_plan", 3),
            termination("debug", "empty_action", 1),
            termination("reviewer", "empty_content", 1),
            termination("code", "empty_content", 40),
        ]
        .iter()
        .map(|event| event.to_json_line())
        .collect();
        std::fs::write(
            events_path(&root, "run-protocol-termination"),
            lines.join("\n") + "\n",
        )
        .unwrap();
        let (events, skipped) = read_events(&root, "run-protocol-termination").unwrap();
        assert_eq!(events.len(), 7, "only the stated shapes bind");
        assert_eq!(skipped, 6, "the impossible shapes are skipped and counted");
        // The writer side refuses the same shapes: an
        // append the loader would skip is never persisted.
        append_event(
            &root,
            "run-protocol-termination",
            &termination("code", "banana", 1),
        );
        append_event(
            &root,
            "run-protocol-termination",
            &termination("", "empty_content", 0),
        );
        let (events, skipped) = read_events(&root, "run-protocol-termination").unwrap();
        assert_eq!(events.len(), 7);
        assert_eq!(skipped, 6);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn stagnation_break_event_must_state_a_round_its_writer_takes() {
        // ADR-537: the stagnation-break twin of
        // ADR-530/536. The one-shot repair kinds and the
        // protocol-termination event now state the
        // attempt and shape their writers stamp, but the
        // StagnationBreak action beside them was judged
        // nowhere, so a crafted log stating a
        // strategy-change round at the first failure, on
        // an invented action, under no signature read
        // clean, and the error-recall match certified a
        // recovery round the harness never takes. The
        // writers take exactly the rounds the ladder
        // earns: `strategy_change` at the second
        // identical failure, `model_escalation` at the
        // third, `gate_pressure_escalation` at the
        // second-or-later consecutive gate failure, and
        // the two deterministic-rejection actions at a
        // repeated-item streak of two or more, each
        // under the failure signature or criterion key
        // that repeated. A gate-pressure or
        // deterministic round past its threshold and a
        // padded signature stated verbatim bind as
        // before.
        let root = temp_root("event-stagnation-break");
        let event = |kind: AgentEventKind| AgentEvent::new("run-stagnation-break", 1, 11, kind);
        let break_event = |attempts: u32, action: &str, signature: &str| {
            event(AgentEventKind::StagnationBreak {
                attempts,
                action: action.to_string(),
                signature: signature.to_string(),
            })
        };
        let signature = "src/lib.rs|-|cargo test|error[E0308]: mismatched types";
        // A crafted log, seeded line by line the way a
        // stranger checkout seeds it: nine shapes no
        // writer could leave beside seven stated ones.
        std::fs::create_dir_all(runs_dir(&root)).unwrap();
        let lines: Vec<String> = [
            break_event(2, "banana", signature),
            break_event(2, "", signature),
            break_event(1, "strategy_change", signature),
            break_event(3, "strategy_change", signature),
            break_event(2, "model_escalation", signature),
            break_event(4, "model_escalation", signature),
            break_event(1, "gate_pressure_escalation", signature),
            break_event(1, "deterministic_rejection_model_escalation", signature),
            break_event(2, "strategy_change", " "),
            break_event(2, "strategy_change", signature),
            break_event(3, "model_escalation", signature),
            break_event(2, "gate_pressure_escalation", signature),
            break_event(6, "gate_pressure_escalation", signature),
            break_event(2, "deterministic_rejection_model_escalation", signature),
            break_event(5, "deterministic_rejection_repeat_no_candidate", signature),
            break_event(2, "strategy_change", " stated signature "),
        ]
        .iter()
        .map(|event| event.to_json_line())
        .collect();
        std::fs::write(
            events_path(&root, "run-stagnation-break"),
            lines.join("\n") + "\n",
        )
        .unwrap();
        let (events, skipped) = read_events(&root, "run-stagnation-break").unwrap();
        assert_eq!(events.len(), 7, "only the stated rounds bind");
        assert_eq!(skipped, 9, "the impossible shapes are skipped and counted");
        // The writer side refuses the same shapes: an
        // append the loader would skip is never persisted.
        append_event(
            &root,
            "run-stagnation-break",
            &break_event(1, "strategy_change", signature),
        );
        append_event(
            &root,
            "run-stagnation-break",
            &break_event(2, "banana", signature),
        );
        let (events, skipped) = read_events(&root, "run-stagnation-break").unwrap();
        assert_eq!(events.len(), 7);
        assert_eq!(skipped, 9);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn patch_applied_event_must_state_a_tier_its_writer_stamps() {
        // ADR-538: the patch-applied twin of
        // ADR-531/536. A MeterShown surface and a
        // ProtocolTermination shape now state the
        // vocabulary their writers stamp, but the
        // PatchApplied edit tier beside them was judged
        // nowhere, so a crafted log stating a patch
        // applied to no file by an invented tier read
        // clean, the slice receipt counted the patch,
        // and the error-recall match certified a write
        // to a file no writer ever wrote. The one
        // writer (`finish_file_write`, ADR-088) stamps
        // one of the five EditTier spellings for a
        // block patch, `rewrite` for a whole-file
        // rewrite, or `hashline` for a hashline edit
        // (ADR-145), each on the workspace-relative
        // path it just wrote, so any other tier or a
        // blank path is a shape no writer leaves. The
        // seven stated tiers and a padded path stated
        // verbatim bind as before; the byte counts
        // state measured sizes no boundary here
        // re-derives.
        let root = temp_root("event-patch-applied");
        let event = |kind: AgentEventKind| AgentEvent::new("run-patch-applied", 1, 11, kind);
        let patch_event = |path: &str, edit_tier: &str| {
            event(AgentEventKind::PatchApplied {
                path: path.to_string(),
                bytes_before: 10,
                bytes_after: 12,
                edit_tier: edit_tier.to_string(),
            })
        };
        // A crafted log, seeded line by line the way a
        // stranger checkout seeds it: five shapes no
        // writer could leave beside eight stated ones.
        std::fs::create_dir_all(runs_dir(&root)).unwrap();
        let lines: Vec<String> = [
            patch_event("src/lib.rs", "banana"),
            patch_event("src/lib.rs", ""),
            patch_event("src/lib.rs", " exact_hash"),
            patch_event("", "exact_hash"),
            patch_event(" ", "rewrite"),
            patch_event("src/lib.rs", "exact_hash"),
            patch_event("src/lib.rs", "exact_anchor"),
            patch_event("src/lib.rs", "exact_signature"),
            patch_event("src/lib.rs", "typographic"),
            patch_event("src/lib.rs", "trailing_whitespace"),
            patch_event("src/lib.rs", "rewrite"),
            patch_event("src/lib.rs", "hashline"),
            patch_event(" src/lib.rs ", "exact_hash"),
        ]
        .iter()
        .map(|event| event.to_json_line())
        .collect();
        std::fs::write(
            events_path(&root, "run-patch-applied"),
            lines.join("\n") + "\n",
        )
        .unwrap();
        let (events, skipped) = read_events(&root, "run-patch-applied").unwrap();
        assert_eq!(events.len(), 8, "only the stated tiers bind");
        assert_eq!(skipped, 5, "the impossible shapes are skipped and counted");
        // The writer side refuses the same shapes: an
        // append the loader would skip is never persisted.
        append_event(&root, "run-patch-applied", &patch_event("", "banana"));
        append_event(
            &root,
            "run-patch-applied",
            &patch_event("src/lib.rs", "banana"),
        );
        let (events, skipped) = read_events(&root, "run-patch-applied").unwrap();
        assert_eq!(events.len(), 8);
        assert_eq!(skipped, 5);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn stated_write_path_must_stay_inside_the_workspace() {
        // ADR-590: the boundary twin of the
        // patch-applied tier ADR-538 judges and the
        // step label ADR-549 judges. Every judge read
        // the tier, the label vocabulary, and the
        // touched-file list shape, never the path
        // itself, so a crafted log stating a patch
        // applied to ../outside.rs or /etc/passwd, a
        // step finishing a rewrite of an absolute
        // path, a receipt landing a patch outside the
        // workspace, and a record touching an escaped
        // file read clean, and the digest floored the
        // escaped path into files_touched and
        // certified a write outside the boundary the
        // writer refuses. check_write refuses a
        // traversal, an absolute path, a drive
        // prefix, and a colon stream before any write,
        // and finish_file_write stamps the
        // workspace-relative display path it wrote, so
        // a stated write path with a parent component
        // under either separator, a leading
        // separator, a colon, or no file component is
        // a shape no writer leaves. A ./-prefixed,
        // separator-variant, spaced, or secret-named
        // path binds as before: the secret denylist
        // withholds the snapshot and the inline read,
        // never the write the task stated, and a
        // caller-attested plan file states a fact no
        // boundary here re-derives.
        let root = temp_root("stated-write-path");
        let event = |kind: AgentEventKind| AgentEvent::new("run-write-path", 1, 11, kind);
        let patch_event = |path: &str| {
            event(AgentEventKind::PatchApplied {
                path: path.to_string(),
                bytes_before: 10,
                bytes_after: 12,
                edit_tier: "exact_hash".to_string(),
            })
        };
        let finished = |action: &str| {
            event(AgentEventKind::StepFinished {
                action: action.to_string(),
                verified: true,
                judge: None,
                gate_command: None,
                gate_tree: None,
            })
        };
        let terminal = |files: Vec<&str>| {
            event(AgentEventKind::RunFinished {
                status: "ok".to_string(),
                steps: 1,
                patches: 1,
                verifications: 0,
                cost_micros: 0,
                duration_ms: 10,
                files_touched: files.iter().map(|file| file.to_string()).collect(),
                error: None,
                error_kind: None,
                stop_reason: StopReason::Complete,
                budget_kind: None,
                failure_category: None,
                next_action: NextAction::NoneComplete,
                next_action_detail: "run finished".to_string(),
                summary: None,
            })
        };
        let receipt = event(AgentEventKind::SliceReceipt {
            receipt: SliceReceipt {
                step: 1,
                action: "patch ../outside.rs".to_string(),
                outcome: "applied".to_string(),
                models: vec!["coder".to_string()],
                calls: 1,
                failed_calls: 0,
                prompt_bytes: 1_000,
                completion_bytes: 50,
                boss_calls: 0,
                boss_prompt_bytes: 0,
                boss_completion_bytes: 0,
                coder_calls: 1,
                coder_prompt_bytes: 1_000,
                coder_completion_bytes: 50,
                latency_ms_total: 10,
                latency_ms_max: 10,
                patches: 1,
                gate_command: None,
                gate_passed: None,
                gate_tree: None,
                cost_state: CostState::Unknown,
                measured_cost_micros: None,
                priced_calls: 0,
                unknown_cost_calls: 1,
                quota_signals: Vec::new(),
                detail: String::new(),
            },
        });
        let impossible = [
            patch_event("../outside.rs"),
            patch_event("/etc/passwd"),
            patch_event("src/../../outside.rs"),
            patch_event("C:\\outside.rs"),
            patch_event("..\\outside.rs"),
            patch_event("src/file.rs:stream"),
            patch_event("."),
            finished("patch ../outside.rs"),
            finished("rewrite /etc/passwd"),
            finished("hashline ../outside.rs 1#AAAA-2#BBBB"),
            event(AgentEventKind::StepStarted {
                action: "patch ../outside.rs".to_string(),
                role: Some("code".to_string()),
            }),
            terminal(vec!["../outside.rs"]),
            receipt,
        ];
        let stated = [
            patch_event("src/lib.rs"),
            patch_event("./src/lib.rs"),
            patch_event(".env"),
            patch_event("src/my file.rs"),
            patch_event("src\\lib.rs"),
            finished("patch src/lib.rs"),
            finished("verify `cargo test`"),
            terminal(vec!["src/lib.rs"]),
        ];
        std::fs::create_dir_all(runs_dir(&root)).unwrap();
        let lines: Vec<String> = impossible
            .iter()
            .chain(stated.iter())
            .map(|event| event.to_json_line())
            .collect();
        std::fs::write(
            events_path(&root, "run-write-path"),
            lines.join("\n") + "\n",
        )
        .unwrap();
        let (events, skipped) = read_events(&root, "run-write-path").unwrap();
        assert_eq!(
            events.len(),
            stated.len(),
            "only the stated write paths bind"
        );
        assert_eq!(
            skipped,
            impossible.len(),
            "the escaped write paths are skipped and counted"
        );
        // The writer side refuses the same shapes: an
        // append the loader would skip is never persisted.
        append_event(&root, "run-write-path", &patch_event("../outside.rs"));
        append_event(&root, "run-write-path", &finished("patch /etc/passwd"));
        let (events, skipped) = read_events(&root, "run-write-path").unwrap();
        assert_eq!(events.len(), stated.len());
        assert_eq!(skipped, impossible.len());
        // The record states the same boundary: an
        // escaped touched file or current action
        // refuses, the stated shapes bind.
        let mut record = RunRecord::new("run-write-path", "task", "code");
        record.steps = 1;
        record.current_step = 1;
        record.current_action = Some("patch ../outside.rs".to_string());
        assert!(validate_record_shape(&record).is_err());
        record.current_action = Some("patch .env".to_string());
        record.files_touched = vec!["../outside.rs".to_string()];
        assert!(validate_record_shape(&record).is_err());
        record.files_touched = vec![".env".to_string(), "./src/lib.rs".to_string()];
        validate_record_shape(&record).unwrap();
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn declared_and_restored_write_paths_must_stay_inside_the_workspace() {
        // ADR-591: the declared/restored twin of the
        // stated write path ADR-590 judges, its named
        // residual. The declared-structure judge
        // (ADR-548) and the checkpoint-restore judge
        // (ADR-549) read the file sets for blank and
        // repeated entries, never the paths, so a
        // crafted log stating an atomic step over
        // ../outside.rs, a parallel group at
        // /etc/passwd, and a checkpoint restored over
        // an escaped file read clean, and the replay
        // certified a declaration and a restore
        // outside the boundary. The writers stamp
        // only confined paths: the atomic declaration
        // refuses an absolute, parent, colon, or
        // secret file before it is declared, the
        // parallel groups name the plan targets the
        // write path confines, and the checkpoint
        // captures and restores only files the write
        // path confined, naming that same path in
        // its incomplete detail. A stated
        // workspace-relative set binds as before.
        let root = temp_root("declared-write-path");
        let event = |kind: AgentEventKind| AgentEvent::new("run-declared-path", 1, 11, kind);
        let atomic = |phase: &str, files: Vec<&str>| {
            event(AgentEventKind::AtomicStep {
                symbol: "format_price".to_string(),
                phase: phase.to_string(),
                files: files.iter().map(|file| file.to_string()).collect(),
                detail: "caps raised for this step only".to_string(),
            })
        };
        let parallel = |phase: &str, groups: Vec<Vec<&str>>| {
            event(AgentEventKind::ParallelStep {
                phase: phase.to_string(),
                groups: groups
                    .iter()
                    .map(|group| group.iter().map(|file| file.to_string()).collect())
                    .collect(),
                detail: "graph verified disjoint target files".to_string(),
            })
        };
        let restored = |files: Vec<&str>, restored: bool, detail: &str| {
            event(AgentEventKind::SliceCheckpointRestored {
                files: files.iter().map(|file| file.to_string()).collect(),
                restored,
                detail: detail.to_string(),
            })
        };
        let restored_detail =
            "files and transcript restored to slice-start for the escalated re-dispatch";
        let impossible = [
            atomic("declared", vec!["../outside.rs", "src/b.rs"]),
            atomic("rolled_back", vec!["src/a.rs", "/etc/passwd"]),
            atomic("declared", vec!["src/a.rs", "src/b.rs:stream"]),
            parallel("declared", vec![vec!["../outside.rs"], vec!["src/b.rs"]]),
            parallel("serial", vec![vec!["C:\\outside.rs"]]),
            parallel("completed", vec![vec!["src/a.rs"], vec!["..\\outside.rs"]]),
            restored(vec!["../outside.rs"], true, restored_detail),
            restored(vec!["/etc/passwd"], true, restored_detail),
            restored(
                vec![],
                false,
                "checkpoint incomplete: ../outside.rs is secret-looking; \
                 its before-image is withheld (ADR-042 denylist)",
            ),
            restored(
                vec![],
                false,
                "checkpoint incomplete: /etc/passwd is 262145 bytes, \
                 over the 262144-byte checkpoint file cap",
            ),
        ];
        let stated = [
            atomic("declared", vec!["src/a.rs", "src/b.rs"]),
            parallel("declared", vec![vec!["src/a.rs"], vec!["src/b.rs"]]),
            parallel("serial", vec![]),
            restored(vec!["src/a.rs"], true, restored_detail),
            restored(
                vec![],
                false,
                "checkpoint incomplete: src/.env is secret-looking; \
                 its before-image is withheld (ADR-042 denylist)",
            ),
            restored(
                vec![],
                false,
                "checkpoint incomplete: src/a.rs is 262145 bytes, \
                 over the 262144-byte checkpoint file cap",
            ),
        ];
        std::fs::create_dir_all(runs_dir(&root)).unwrap();
        let lines: Vec<String> = impossible
            .iter()
            .chain(stated.iter())
            .map(|event| event.to_json_line())
            .collect();
        std::fs::write(
            events_path(&root, "run-declared-path"),
            lines.join("\n") + "\n",
        )
        .unwrap();
        let (events, skipped) = read_events(&root, "run-declared-path").unwrap();
        assert_eq!(
            events.len(),
            stated.len(),
            "only the stated declared/restored paths bind"
        );
        assert_eq!(
            skipped,
            impossible.len(),
            "the escaped declared/restored paths are skipped and counted"
        );
        // The writer side refuses the same shapes: an
        // append the loader would skip is never persisted.
        append_event(
            &root,
            "run-declared-path",
            &atomic("declared", vec!["../outside.rs", "src/b.rs"]),
        );
        append_event(
            &root,
            "run-declared-path",
            &restored(vec!["../outside.rs"], true, restored_detail),
        );
        let (events, skipped) = read_events(&root, "run-declared-path").unwrap();
        assert_eq!(events.len(), stated.len());
        assert_eq!(skipped, impossible.len());
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn orientation_event_must_state_a_round_its_writer_spends() {
        // ADR-539: the orientation-round twin of
        // ADR-530/537. The one-shot repair kinds and
        // the stagnation-break event now state the
        // attempt and round their writers take, but
        // the CodeRead and GraphQuery rounds beside
        // them were judged nowhere, so a crafted log
        // stating a fortieth read round of no file
        // for no role, beside a graph query of an
        // invented kind at depth forty, read clean
        // and the digest counted orientation rounds
        // the budget never spends. The writers spend
        // exactly the rounds the orientation budget
        // earns: a charged read states round 1..=7
        // and a charged graph query 1..=14 (the
        // 14-unit weak/huge-file ceiling, read 2
        // units and graph query 1, ADR-096/106; the
        // Boss graph budget is 4, inside that bound),
        // a duplicate or deepened answer restates
        // the charged count it repeats, the graph
        // kind is one of the six GraphQueryKind
        // spellings at depth 1..=2 (path 1..=6,
        // ADR-100), and both name the canonical role
        // and the file or target asked for. The
        // boundary rounds, a path at depth six, a
        // stated non-canonical role name, and a
        // padded file stated verbatim bind as before;
        // the block hash, generation, and answer
        // bytes state measured facts no boundary
        // here re-derives.
        let root = temp_root("event-orientation");
        let event = |kind: AgentEventKind| AgentEvent::new("run-orientation", 1, 11, kind);
        let read_event = |role: &str, round: u32, file: &str| {
            event(AgentEventKind::CodeRead {
                role: role.to_string(),
                round,
                file: file.to_string(),
                block_hash: None,
                duplicate: false,
            })
        };
        let graph_event = |role: &str, round: u32, kind: &str, target: &str, depth: u32| {
            event(AgentEventKind::GraphQuery {
                role: role.to_string(),
                round,
                kind: kind.to_string(),
                target: target.to_string(),
                depth,
                generation: 1,
                answer_bytes: 42,
                duplicate: false,
            })
        };
        // A crafted log, seeded line by line the way a
        // stranger checkout seeds it: fifteen shapes
        // no writer could leave beside ten stated
        // ones.
        std::fs::create_dir_all(runs_dir(&root)).unwrap();
        let lines: Vec<String> = [
            read_event("code", 0, "src/lib.rs"),
            read_event("code", 8, "src/lib.rs"),
            read_event("code", 40, "src/lib.rs"),
            read_event("", 1, "src/lib.rs"),
            read_event(" code", 1, "src/lib.rs"),
            read_event("code", 1, ""),
            read_event("code", 1, " "),
            graph_event("code", 0, "callers", "run", 1),
            graph_event("code", 15, "callers", "run", 1),
            graph_event("boss", 1, "banana", "run", 1),
            graph_event("boss", 1, "callers", "run", 0),
            graph_event("boss", 1, "callers", "run", 3),
            graph_event("boss", 1, "path", "run", 7),
            graph_event("", 1, "callers", "run", 1),
            graph_event("boss", 1, "callers", "", 1),
            read_event("code", 1, "src/lib.rs"),
            read_event("code", 7, "src/lib.rs"),
            read_event("coder", 4, " src/lib.rs "),
            graph_event("boss", 4, "callers", "run", 2),
            graph_event("code", 14, "neighbors", "src/lib.rs", 1),
            graph_event("boss", 1, "path", "run", 6),
            graph_event("code", 1, "depends_on", "src/lib.rs", 1),
            graph_event("code", 2, "used_by", "src/lib.rs", 2),
            graph_event("code", 3, "callees", "run", 1),
        ]
        .iter()
        .map(|event| event.to_json_line())
        .collect();
        std::fs::write(
            events_path(&root, "run-orientation"),
            lines.join("\n") + "\n",
        )
        .unwrap();
        let (events, skipped) = read_events(&root, "run-orientation").unwrap();
        assert_eq!(events.len(), 9, "only the stated rounds bind");
        assert_eq!(skipped, 15, "the impossible shapes are skipped and counted");
        // The writer side refuses the same shapes: an
        // append the loader would skip is never persisted.
        append_event(&root, "run-orientation", &read_event("code", 40, ""));
        append_event(
            &root,
            "run-orientation",
            &graph_event("boss", 1, "banana", "run", 40),
        );
        let (events, skipped) = read_events(&root, "run-orientation").unwrap();
        assert_eq!(events.len(), 9);
        assert_eq!(skipped, 15);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn code_read_event_must_state_a_file_its_writer_inlined() {
        // ADR-592: the read twin of the stated write
        // path ADR-590/591 judge. The orientation judge
        // (ADR-539) read a CodeRead file for blankness
        // only, never the path, so a crafted log
        // stating a read of ../outside.rs, /etc/passwd,
        // or .env read clean and the digest certified
        // orientation rounds inlining files the read
        // boundary refuses. resolve_read_target
        // confines every read to the workspace and
        // refuses a secret-looking file before
        // read_inline stamps the confined relative
        // label it inlined, missed, or found not a
        // file, so an escaped or secret stated file
        // is a shape no writer leaves. The root label
        // a not-a-file read of the workspace itself
        // stamps, a padded or ./-prefixed spelling, a
        // colon name the read path never refused, and
        // a secret-managing source file bind as
        // before; the block hash states a measured
        // fact no boundary here re-derives.
        let root = temp_root("code-read-path");
        let read_event = |file: &str, duplicate: bool| {
            AgentEvent::new(
                "run-read-path",
                1,
                11,
                AgentEventKind::CodeRead {
                    role: "code".to_string(),
                    round: 1,
                    file: file.to_string(),
                    block_hash: None,
                    duplicate,
                },
            )
        };
        let impossible = [
            read_event("../outside.rs", false),
            read_event("/etc/passwd", false),
            read_event("..\\outside.rs", false),
            // ADR-607: a drive prefix is an escaped read
            // on every platform, as a leading separator
            // already was; an interior colon name below
            // still binds.
            read_event("C:/outside.rs", false),
            read_event("C:\\outside.rs", false),
            read_event("C:outside.rs", false),
            read_event("\\\\server\\share\\outside.rs", false),
            read_event(".env", false),
            read_event("src/.env", true),
            read_event("src\\.env", false),
        ];
        let stated = [
            read_event("src/lib.rs", false),
            read_event(".", false),
            read_event(" src/lib.rs ", false),
            read_event("./src/lib.rs", false),
            read_event("src/a:b.rs", false),
            read_event("src/secrets_manager.rs", false),
        ];
        std::fs::create_dir_all(runs_dir(&root)).unwrap();
        let lines: Vec<String> = impossible
            .iter()
            .chain(stated.iter())
            .map(|event| event.to_json_line())
            .collect();
        std::fs::write(events_path(&root, "run-read-path"), lines.join("\n") + "\n").unwrap();
        let (events, skipped) = read_events(&root, "run-read-path").unwrap();
        assert_eq!(
            events.len(),
            stated.len(),
            "only the stated read paths bind"
        );
        assert_eq!(
            skipped,
            impossible.len(),
            "the escaped or secret read paths are skipped and counted"
        );
        // The writer side refuses the same shapes: an
        // append the loader would skip is never persisted.
        append_event(&root, "run-read-path", &read_event("../outside.rs", false));
        append_event(&root, "run-read-path", &read_event(".env", false));
        let (events, skipped) = read_events(&root, "run-read-path").unwrap();
        assert_eq!(events.len(), stated.len());
        assert_eq!(skipped, impossible.len());
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn engine_event_must_state_the_step_its_writer_stamped() {
        // ADR-593: the engine twin of the envelope
        // step ADR-575 judges, the segment-local
        // counter it named as not re-derived. The
        // engine increments its step counter before
        // the step starts and stamps that counter on
        // every in-step event (started, finished,
        // patch applied, verification, scope denied,
        // baseline update, checkpoint restored), and
        // the completed count on the boundary events
        // (checkpoint, cancel requested, deadline
        // warning), inside a segment whose step cap
        // the bounded limits and stated overrides
        // hold to 1..=1000 and whose remaining steps
        // never pass that cap; the envelope judge
        // bound none of these kinds, so a crafted log
        // stating a step finished at step zero or
        // step 99999, a patch applied before the
        // first step, and a cancel requested past
        // every cap read clean, and the replay and
        // digest certified steps no writer took.
        // The first and last in-step steps, the
        // boundary count at zero and at its last
        // reachable value, and a planner checkpoint
        // at the cap bind as before; planner events
        // state their own segment counter and the
        // receipt and terminal logical step can grow
        // past the cap across resumes, so those
        // envelopes stay stated.
        let root = temp_root("engine-envelope-step");
        let event =
            |step: u32, kind: AgentEventKind| AgentEvent::new("run-engine-step", step, 11, kind);
        let started = || AgentEventKind::StepStarted {
            action: "patch src/a.rs".to_string(),
            role: Some("code".to_string()),
        };
        let finished = || AgentEventKind::StepFinished {
            action: "patch src/a.rs".to_string(),
            verified: true,
            judge: None,
            gate_command: None,
            gate_tree: None,
        };
        let patch = || AgentEventKind::PatchApplied {
            path: "src/a.rs".to_string(),
            bytes_before: 1,
            bytes_after: 2,
            edit_tier: "exact_hash".to_string(),
        };
        let verification = || AgentEventKind::Verification {
            command: "cargo test".to_string(),
            passed: true,
            excluded_baseline_failures: Vec::new(),
        };
        let scope_denied = || AgentEventKind::ScopeDenied {
            role: "code".to_string(),
            tool: "patch".to_string(),
            reason: "role `code` has patch=false in its tool scope (read-only role)".to_string(),
        };
        let baseline_update = || AgentEventKind::GateBaselineUpdate {
            fixed_tests: vec!["tests::fixed".to_string()],
            detail: "1 baseline failing test(s) no longer failing \
                     (fixed, removed, or renamed): tests::fixed"
                .to_string(),
        };
        let restored = || AgentEventKind::SliceCheckpointRestored {
            files: Vec::new(),
            restored: false,
            detail: "the planner holds its own rollback contract for the in-flight step"
                .to_string(),
        };
        let checkpoint = || AgentEventKind::Checkpoint {
            session_head: Some(1),
        };
        let impossible = [
            event(0, started()),
            event(1001, started()),
            event(0, finished()),
            event(99999, finished()),
            event(0, patch()),
            event(1001, patch()),
            event(0, verification()),
            event(1001, verification()),
            event(0, scope_denied()),
            event(1001, scope_denied()),
            event(0, baseline_update()),
            event(1001, baseline_update()),
            event(0, restored()),
            event(1001, restored()),
            event(1001, checkpoint()),
            event(1000, AgentEventKind::CancelRequested),
            event(1000, AgentEventKind::DeadlineWarning { remaining_ms: 1000 }),
        ];
        let stated = [
            event(1, started()),
            event(1000, finished()),
            event(1, patch()),
            event(1000, verification()),
            event(1, scope_denied()),
            event(1, baseline_update()),
            event(1, restored()),
            event(0, checkpoint()),
            event(1000, checkpoint()),
            event(0, AgentEventKind::CancelRequested),
            event(999, AgentEventKind::CancelRequested),
            event(0, AgentEventKind::DeadlineWarning { remaining_ms: 1000 }),
            event(999, AgentEventKind::DeadlineWarning { remaining_ms: 1000 }),
        ];
        std::fs::create_dir_all(runs_dir(&root)).unwrap();
        let lines: Vec<String> = impossible
            .iter()
            .chain(stated.iter())
            .map(|event| event.to_json_line())
            .collect();
        std::fs::write(
            events_path(&root, "run-engine-step"),
            lines.join("\n") + "\n",
        )
        .unwrap();
        let (events, skipped) = read_events(&root, "run-engine-step").unwrap();
        assert_eq!(
            events.len(),
            stated.len(),
            "only the stated engine steps bind"
        );
        assert_eq!(
            skipped,
            impossible.len(),
            "the impossible engine steps are skipped and counted"
        );
        // The writer side refuses the same shapes: an
        // append the loader would skip is never persisted.
        append_event(&root, "run-engine-step", &event(0, finished()));
        append_event(&root, "run-engine-step", &event(99999, finished()));
        append_event(
            &root,
            "run-engine-step",
            &event(1000, AgentEventKind::CancelRequested),
        );
        let (events, skipped) = read_events(&root, "run-engine-step").unwrap();
        assert_eq!(events.len(), stated.len());
        assert_eq!(skipped, impossible.len());
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn planner_event_must_state_the_step_its_writer_stamped() {
        // ADR-595: the planner twin of the engine
        // envelope step ADR-593 judges, the
        // segment-local counter ADR-575 and ADR-593
        // named as stated. Every planner event is
        // stamped with the planner's own step index:
        // reset to zero at begin_task, incremented
        // at most once per next_action, and the
        // engine calls next_action at most once per
        // step inside a segment whose remaining
        // steps never pass the bounded 1..=1000 cap,
        // while a parallel child inherits the
        // parent's index and a chat ask and the
        // pre-flight chain drop stamp the opening
        // zero; the envelope judge bound none of
        // these kinds, so a crafted log stating a
        // model call, a completion, or a code read
        // at step 99999 read clean, and the replay
        // and digest certified wire calls and
        // orientation at a step no segment ran. The
        // opening zero the chat ask and pre-flight
        // stamp, the first step, and the cap bind
        // as before, and which planner kinds can
        // reach the opening zero is not re-derived
        // per kind; a stale recovery states
        // the logical count a cancel reached and
        // the receipt and terminal logical step can
        // grow past the cap across resumes, so
        // those envelopes stay stated.
        let root = temp_root("planner-envelope-step");
        let event =
            |step: u32, kind: AgentEventKind| AgentEvent::new("run-planner-step", step, 11, kind);
        let repair = |make: fn(String, u32, bool, String) -> AgentEventKind| {
            make(
                "code".to_string(),
                1,
                true,
                "the reply carried no usable envelope".to_string(),
            )
        };
        let kinds: Vec<AgentEventKind> = vec![
            AgentEventKind::Completion {
                role: "code".to_string(),
                model: "model-x".to_string(),
                cost_micros: 5,
                total_cost_micros: 5,
                role_total_cost_micros: 5,
            },
            AgentEventKind::ModelCall {
                role: "code".to_string(),
                model: "model-x".to_string(),
                system_bytes: 100,
                user_bytes: 50,
                completion_bytes: 10,
                latency_ms: 5,
                succeeded: true,
            },
            AgentEventKind::FallbackUsed {
                role: "code".to_string(),
                failed_model: "model-x".to_string(),
                reason: "rate limited".to_string(),
                next_model: "model-y".to_string(),
            },
            AgentEventKind::BudgetDowngrade {
                role: "code".to_string(),
                from_model: "model-x".to_string(),
                to_model: "model-y".to_string(),
                spent_micros: 900,
                cap_micros: 1000,
                basis: "pricing".to_string(),
            },
            AgentEventKind::StagnationBreak {
                attempts: 2,
                action: "strategy_change".to_string(),
                signature: "the same failure".to_string(),
            },
            repair(
                |role, attempt, succeeded, detail| AgentEventKind::JsonRepair {
                    role,
                    attempt,
                    succeeded,
                    detail,
                },
            ),
            repair(
                |role, attempt, succeeded, detail| AgentEventKind::TruncationRecovery {
                    role,
                    attempt,
                    succeeded,
                    detail,
                },
            ),
            repair(
                |role, attempt, succeeded, detail| AgentEventKind::EmptyAction {
                    role,
                    attempt,
                    succeeded,
                    detail,
                },
            ),
            repair(
                |role, attempt, succeeded, detail| AgentEventKind::AbortReprompt {
                    role,
                    attempt,
                    succeeded,
                    detail,
                },
            ),
            repair(
                |role, attempt, succeeded, detail| AgentEventKind::MalformedRead {
                    role,
                    attempt,
                    succeeded,
                    detail,
                },
            ),
            AgentEventKind::FormatBudgetExhausted {
                role: "code".to_string(),
                failures: 3,
                detail: "the reply carried no usable envelope".to_string(),
            },
            AgentEventKind::InputRepair {
                role: "code".to_string(),
                field: "done".to_string(),
                coercion: "boolean_string".to_string(),
            },
            AgentEventKind::JsonExtraction {
                role: "code".to_string(),
                discarded_bytes: 0,
                detail: "the envelope closed the reply".to_string(),
            },
            AgentEventKind::EnvelopeRejected {
                role: "code".to_string(),
                field: "extra".to_string(),
                detail: "unknown field".to_string(),
            },
            AgentEventKind::TransportRetryBudgetExhausted {
                role: "code".to_string(),
                budget_ms: 10_000,
                spent_ms: 10_000,
                detail: "the chain burned the budget".to_string(),
            },
            AgentEventKind::ConnectionRefusedWait {
                role: "code".to_string(),
                model: "model-x".to_string(),
                endpoint: "127.0.0.1:20199".to_string(),
                wait_ms: 100,
                budget_ms: 10_000,
                spent_ms: 0,
                detail: "local endpoint 127.0.0.1:20199 refused the connect; waiting up to \
                         100 ms inside the 10000 ms per-step transport budget for it to \
                         accept connections again"
                    .to_string(),
            },
            AgentEventKind::ContextBudgetExceeded {
                role: "code".to_string(),
                model: "model-x".to_string(),
                prompt_bytes: 4000,
                estimated_prompt_tokens: 1000,
                output_cap_tokens: 100,
                window_tokens: 500,
                detail: "the estimate exceeds the window".to_string(),
            },
            AgentEventKind::ContextWindowUnknown {
                role: "code".to_string(),
                model: "model-x".to_string(),
                detail: "the Router stated no window".to_string(),
            },
            AgentEventKind::ProtocolTermination {
                role: "code".to_string(),
                shape: "empty_content".to_string(),
                attempt: 1,
                detail: "state the action envelope".to_string(),
            },
            AgentEventKind::RecipeAttached {
                name: "rust-fix".to_string(),
                source: "builtin".to_string(),
            },
            AgentEventKind::SliceSpecDeclared {
                success_check: "cargo test".to_string(),
                success_declared: true,
                retry: "standard".to_string(),
                declared: true,
                wire_ref: "adr141:measured:omit-temperature:reasoning_content".to_string(),
                termination_ref: "adr140:protocol-termination".to_string(),
            },
            AgentEventKind::MeterShown {
                surface: "boss_replan".to_string(),
                calls: 1,
                prompt_bytes: 100,
                completion_bytes: 10,
                elapsed_ms: 1000,
                spent_micros: 5,
                cost_cap_micros: 1000,
                deadline_remaining_ms: Some(60_000),
            },
            AgentEventKind::AtomicStep {
                symbol: "fix_it".to_string(),
                phase: "declared".to_string(),
                files: vec!["src/a.rs".to_string(), "src/b.rs".to_string()],
                detail: "the declared set".to_string(),
            },
            AgentEventKind::ParallelStep {
                phase: "declared".to_string(),
                groups: vec![vec!["src/a.rs".to_string()], vec!["src/b.rs".to_string()]],
                detail: "disjoint targets".to_string(),
            },
            AgentEventKind::GraphSource {
                source: "text".to_string(),
                note: "rust-analyzer absent".to_string(),
            },
            AgentEventKind::TestSelection {
                selected: 1,
                total: 3,
                reason: "graph-connected to 1 changed file(s); full suite still runs \
                         before review"
                    .to_string(),
            },
            AgentEventKind::CodeRead {
                role: "code".to_string(),
                round: 1,
                file: "src/a.rs".to_string(),
                block_hash: None,
                duplicate: false,
            },
            AgentEventKind::GraphQuery {
                role: "code".to_string(),
                round: 1,
                kind: "callers".to_string(),
                target: "target_fn".to_string(),
                depth: 1,
                generation: 1,
                answer_bytes: 10,
                duplicate: false,
            },
            AgentEventKind::FinderDispatch {
                question: "where is the parser".to_string(),
                terms: vec!["parser".to_string()],
                candidates: 3,
                verified: 1,
                dropped: 1,
                detail: String::new(),
            },
            AgentEventKind::CompletionReview {
                attempt: 1,
                complete: true,
                missing_count: 0,
                detail: "task judged complete".to_string(),
            },
            AgentEventKind::OrientationForced {
                role: "code".to_string(),
                model: "model-x".to_string(),
                detail: "the orientation budget is spent".to_string(),
            },
            AgentEventKind::DeadlineSizing {
                role: "code".to_string(),
                detail: "a faster fallback was preferred".to_string(),
            },
            AgentEventKind::CostExceeded {
                role: Some("code".to_string()),
                spent_micros: 1000,
                cap_micros: 1000,
                scope: "run".to_string(),
            },
        ];
        let impossible: Vec<AgentEvent> =
            kinds.iter().map(|kind| event(1001, kind.clone())).collect();
        let stated: Vec<AgentEvent> = kinds
            .iter()
            .enumerate()
            .map(|(index, kind)| event([0, 1, 1000][index % 3], kind.clone()))
            .collect();
        std::fs::create_dir_all(runs_dir(&root)).unwrap();
        let lines: Vec<String> = impossible
            .iter()
            .chain(stated.iter())
            .map(|event| event.to_json_line())
            .collect();
        std::fs::write(
            events_path(&root, "run-planner-step"),
            lines.join("\n") + "\n",
        )
        .unwrap();
        let (events, skipped) = read_events(&root, "run-planner-step").unwrap();
        assert_eq!(
            events.len(),
            stated.len(),
            "only the stated planner steps bind"
        );
        assert_eq!(
            skipped,
            impossible.len(),
            "the impossible planner steps are skipped and counted"
        );
        // The writer side refuses the same shapes: an
        // append the loader would skip is never persisted.
        append_event(&root, "run-planner-step", &event(99999, kinds[1].clone()));
        append_event(&root, "run-planner-step", &event(1001, kinds[0].clone()));
        let (events, skipped) = read_events(&root, "run-planner-step").unwrap();
        assert_eq!(events.len(), stated.len());
        assert_eq!(skipped, impossible.len());
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn cost_honesty_trio_must_state_one_history_on_every_surface() {
        // ADR-596: the cost-honesty trio states one
        // history on every surface that states it, as
        // a receipt states the wire attempts its
        // accumulator folded (ADR-583) and a record
        // states the trio its writer combined
        // (ADR-513). The accumulator grows its
        // measured sum only on a Completion, which
        // prices the attempt it follows or follows a
        // local attempt already priced at its
        // ModelCall, so measured spend beside no
        // priced attempt is a sum no wire attempt
        // made; the record writer stamps a measured
        // state only with its measured sum (the
        // fresh record and every mint), the
        // pre-ADR-143 shape stating unknown beside
        // no sum; and
        // the digest derivation stamps a measured
        // state only with its sum beside no unpriced
        // call, a partial floor beside unpriced
        // calls or an unrecorded count, and an
        // unknown state beside no sum. A crafted
        // receipt stating measured spend beside no
        // call, a record stating a measured state
        // beside no sum, and a terminal
        // digest stating a measured state beside
        // unpriced calls or an unknown state beside
        // a measured sum read clean, and list,
        // status, and the replay certified spend and
        // completeness no writer proved. The no-call
        // measured zero, a priced measured sum, a
        // partial floor beside an unrecorded count
        // (the pre-ADR-143 resume), a partial digest
        // stating neither floor nor count (the
        // record-partial shape), a measured digest
        // beside an unrecorded count, and an unknown
        // state beside no sum bind as before; the
        // measured figure itself and the lag between
        // the priced total and the measured sum at a
        // checkpoint state measured facts no
        // boundary here re-derives.
        let root = temp_root("cost-honesty-trio");
        // The receipt surface, through the log.
        let receipt = |calls: u64, priced: u64, measured: Option<u64>| SliceReceipt {
            step: 1,
            action: "done".to_string(),
            outcome: "done_verified".to_string(),
            models: if calls > 0 {
                vec!["model-x".to_string()]
            } else {
                Vec::new()
            },
            calls,
            failed_calls: 0,
            prompt_bytes: calls * 100,
            completion_bytes: calls * 10,
            boss_calls: 0,
            boss_prompt_bytes: 0,
            boss_completion_bytes: 0,
            coder_calls: calls,
            coder_prompt_bytes: calls * 100,
            coder_completion_bytes: calls * 10,
            latency_ms_total: calls * 5,
            latency_ms_max: if calls > 0 { 5 } else { 0 },
            patches: 0,
            gate_command: None,
            gate_passed: None,
            gate_tree: None,
            cost_state: CostState::Measured,
            measured_cost_micros: measured,
            priced_calls: priced,
            unknown_cost_calls: 0,
            quota_signals: Vec::new(),
            detail: String::new(),
        };
        let receipt_event = |receipt: SliceReceipt| {
            AgentEvent::new(
                "run-cost-trio",
                receipt.step,
                11,
                AgentEventKind::SliceReceipt { receipt },
            )
        };
        let impossible_receipts = [receipt_event(receipt(0, 0, Some(999_999)))];
        let stated_receipts = [
            receipt_event(receipt(0, 0, Some(0))),
            receipt_event(receipt(1, 1, Some(500))),
        ];
        // The record surface, through the one validator.
        let record = |state: CostState, measured: Option<u64>, unknown: Option<u64>| {
            let mut record = RunRecord::new("run-cost-trio", "do a thing", "code");
            record.cost_state = state;
            record.measured_cost_micros = measured;
            record.unknown_cost_calls = unknown;
            record
        };
        let impossible_records = [record(CostState::Measured, None, Some(0))];
        let stated_records = [
            record(CostState::Measured, Some(0), Some(0)),
            record(CostState::Measured, Some(420), None),
            record(CostState::Partial, Some(5), None),
            record(CostState::Unknown, None, None),
            record(CostState::Unknown, None, Some(3)),
        ];
        // The embedded-digest surface, through the
        // terminal event beside its ending.
        let mut seed = RunRecord::new("run-cost-trio", "do a thing", "code");
        seed.status = RunStatus::Error;
        seed.steps = 1;
        seed.cost_micros = 100;
        seed.duration_ms = 50;
        seed.error = Some("ended".to_string());
        seed.error_kind = Some("error".to_string());
        seed.stop_reason = Some(StopReason::Other);
        seed.failure_category = Some(FailureCategory::Unclassified);
        seed.finished_at_ms = Some(seed.started_at_ms);
        std::fs::create_dir_all(runs_dir(&root)).unwrap();
        save_record(&root, &seed).unwrap();
        let base = summarize_run(&root, "run-cost-trio").unwrap();
        let detail = base.next_action_detail.clone();
        let terminal = |summary: RunSummary| {
            AgentEvent::new(
                "run-cost-trio",
                1,
                11,
                AgentEventKind::RunFinished {
                    status: "error".to_string(),
                    steps: 1,
                    patches: 0,
                    verifications: 0,
                    cost_micros: 100,
                    duration_ms: 50,
                    files_touched: Vec::new(),
                    error: Some("ended".to_string()),
                    error_kind: Some("error".to_string()),
                    stop_reason: StopReason::Other,
                    budget_kind: None,
                    failure_category: Some(FailureCategory::Unclassified),
                    next_action: NextAction::Inspect,
                    next_action_detail: detail.clone(),
                    summary: Some(Box::new(summary)),
                },
            )
        };
        let trio = |state: CostState, measured: Option<u64>, unknown: Option<u64>| {
            let mut summary = base.clone();
            summary.cost_state = state;
            summary.measured_cost_micros = measured;
            summary.unknown_cost_calls = unknown;
            terminal(summary)
        };
        let impossible_summaries = [
            trio(CostState::Measured, None, Some(0)),
            trio(CostState::Measured, Some(100), Some(3)),
            trio(CostState::Partial, Some(50), Some(0)),
            trio(CostState::Unknown, Some(50), None),
            trio(CostState::Unknown, None, Some(0)),
        ];
        let stated_summaries = [
            terminal(base.clone()),
            trio(CostState::Measured, Some(100), None),
            trio(CostState::Partial, None, None),
            trio(CostState::Partial, Some(50), None),
            trio(CostState::Unknown, None, None),
            trio(CostState::Unknown, None, Some(3)),
        ];
        let impossible: Vec<AgentEvent> = impossible_receipts
            .into_iter()
            .chain(impossible_summaries)
            .collect();
        let stated: Vec<AgentEvent> = stated_receipts
            .into_iter()
            .chain(stated_summaries)
            .collect();
        let lines: Vec<String> = impossible
            .iter()
            .chain(stated.iter())
            .map(|event| event.to_json_line())
            .collect();
        std::fs::write(events_path(&root, "run-cost-trio"), lines.join("\n") + "\n").unwrap();
        let (events, skipped) = read_events(&root, "run-cost-trio").unwrap();
        assert_eq!(events.len(), stated.len(), "only the stated trios bind");
        assert_eq!(
            skipped,
            impossible.len(),
            "the impossible trios are skipped and counted"
        );
        // The writer side refuses the same shapes: an
        // append the loader would skip is never persisted.
        append_event(&root, "run-cost-trio", &impossible[0]);
        append_event(&root, "run-cost-trio", &impossible[1]);
        let (events, skipped) = read_events(&root, "run-cost-trio").unwrap();
        assert_eq!(events.len(), stated.len());
        assert_eq!(skipped, impossible.len());
        let refused_records = impossible_records
            .iter()
            .filter(|record| validate_record_shape(record).is_err())
            .count();
        assert_eq!(
            refused_records,
            impossible_records.len(),
            "a measured state beside no sum refuses"
        );
        for record in &stated_records {
            assert!(
                validate_record_shape(record).is_ok(),
                "the stated trio binds: {:?} {:?} {:?}",
                record.cost_state,
                record.measured_cost_micros,
                record.unknown_cost_calls
            );
        }
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn gate_decision_event_must_state_a_decision_its_writer_made() {
        // ADR-540: the gate-decision twin of ADR-531/538.
        // The MeterShown surface and PatchApplied tier now
        // state vocabularies their writers stamp, but the
        // gate events beside them were judged nowhere, so
        // a crafted log stating a baseline from an
        // invented source excluding failures it never
        // captured, a baseline update fixing no test, a
        // selection of five of three tests, and a failed
        // verification excluding baseline failures read
        // clean and the digest certified gate decisions
        // no writer made. The writers stamp exactly the
        // six BaselineSource spellings with a stated
        // detail, off/skipped exclude nothing and carry
        // no fingerprint or capture cost, config carries
        // only declared names, cache/resumed reuse at
        // zero capture cost (ADR-118/303), an update
        // names at least one newly-fixed test, a
        // selection is a subset of the known tests under
        // a stated reason (ADR-099), and excluded
        // baseline failures ride only a passing verdict
        // (judge_gate). The six stated sources, the
        // chat-mode skipped shape with no commands, a
        // whole-suite selection, and a passing verdict
        // with exclusions bind as before; the commands,
        // signatures, and fingerprint state measured
        // facts no boundary here re-derives.
        let root = temp_root("event-gate-decision");
        // ADR-575: a gate baseline states before the
        // first step, enveloped at zero; the other
        // gate decisions ride their step.
        let event = |kind: AgentEventKind| {
            let step = match &kind {
                AgentEventKind::GateBaseline { .. } => 0,
                _ => 1,
            };
            AgentEvent::new("run-gate", step, 11, kind)
        };
        let baseline = |source: &str,
                        failing: Vec<&str>,
                        fingerprints: bool,
                        check_signature: bool,
                        duration_ms: u64,
                        fingerprint: &str,
                        detail: &str| {
            event(AgentEventKind::GateBaseline {
                source: source.to_string(),
                commands: vec!["cargo check".to_string(), "cargo test".to_string()],
                failing_tests: failing.iter().map(|name| name.to_string()).collect(),
                failing_test_fingerprints: if fingerprints {
                    [("t".to_string(), "abc".to_string())].into_iter().collect()
                } else {
                    Default::default()
                },
                check_signature: check_signature.then(|| "core".to_string()),
                test_signature: None,
                duration_ms,
                fingerprint: fingerprint.to_string(),
                detail: detail.to_string(),
            })
        };
        let update = |fixed: Vec<&str>, detail: &str| {
            event(AgentEventKind::GateBaselineUpdate {
                fixed_tests: fixed.iter().map(|name| name.to_string()).collect(),
                detail: detail.to_string(),
            })
        };
        let selection = |selected: usize, total: usize, reason: &str| {
            event(AgentEventKind::TestSelection {
                selected,
                total,
                reason: reason.to_string(),
            })
        };
        let verification = |passed: bool, excluded: Vec<&str>| {
            event(AgentEventKind::Verification {
                command: "cargo test".to_string(),
                passed,
                excluded_baseline_failures: excluded.iter().map(|name| name.to_string()).collect(),
            })
        };
        // A crafted log, seeded line by line the way a
        // stranger checkout seeds it: sixteen shapes no
        // writer could leave beside thirteen stated ones.
        std::fs::create_dir_all(runs_dir(&root)).unwrap();
        let lines: Vec<String> = [
            baseline("banana", vec![], false, false, 0, "", "invented source"),
            baseline("off", vec!["t"], false, false, 0, "", "off excludes"),
            baseline("off", vec![], true, false, 0, "", "off fingerprints"),
            baseline("skipped", vec![], false, false, 5, "", "skipped cost"),
            baseline("skipped", vec![], false, false, 0, "abc", "skipped print"),
            baseline("config", vec!["t"], false, true, 0, "", "config signature"),
            baseline("config", vec!["t"], false, false, 5, "", "config cost"),
            baseline(
                "cache",
                vec!["t"],
                false,
                false,
                5,
                &"a".repeat(64),
                "cache cost",
            ),
            baseline(
                "resumed",
                vec!["t"],
                false,
                false,
                5,
                &"a".repeat(64),
                "resumed cost",
            ),
            baseline("captured", vec!["t"], false, false, 5, &"a".repeat(64), ""),
            update(vec![], "nothing fixed"),
            update(vec!["t"], " "),
            selection(5, 3, "five of three"),
            selection(1, 0, "one of none"),
            selection(0, 0, ""),
            verification(false, vec!["t"]),
            baseline(
                "captured",
                vec!["t"],
                false,
                false,
                120,
                &"a".repeat(64),
                "captured",
            ),
            baseline(
                "cache",
                vec![],
                false,
                false,
                0,
                &"a".repeat(64),
                "reused cache",
            ),
            baseline("config", vec!["declared"], false, false, 0, "", "declared"),
            baseline("off", vec![], false, false, 0, "", "baseline off"),
            event(AgentEventKind::GateBaseline {
                source: "skipped".to_string(),
                commands: Vec::new(),
                failing_tests: Vec::new(),
                failing_test_fingerprints: Default::default(),
                check_signature: None,
                test_signature: None,
                duration_ms: 0,
                fingerprint: String::new(),
                detail: "baseline skipped: chat mode".to_string(),
            }),
            baseline(
                "resumed",
                vec!["t"],
                false,
                false,
                0,
                &"a".repeat(64),
                "resumed",
            ),
            update(
                vec!["t"],
                "1 baseline failing test(s) no longer failing (fixed, removed, or renamed): t",
            ),
            selection(0, 0, "always_full opt-out; full suite alone"),
            // ADR-585: the writer stamps the full
            // graph-connected reason; the truncated
            // survivor was restated to that shape.
            selection(
                3,
                10,
                "graph-connected to 1 changed file(s); full suite still runs before review",
            ),
            selection(10, 10, "selection is the whole suite; full run stands"),
            verification(true, vec!["t"]),
            verification(false, vec![]),
            verification(true, vec![]),
        ]
        .iter()
        .map(|event| event.to_json_line())
        .collect();
        std::fs::write(events_path(&root, "run-gate"), lines.join("\n") + "\n").unwrap();
        let (events, skipped) = read_events(&root, "run-gate").unwrap();
        assert_eq!(events.len(), 13, "only the stated decisions bind");
        assert_eq!(skipped, 16, "the impossible shapes are skipped and counted");
        // The writer side refuses the same shapes: an
        // append the loader would skip is never persisted.
        append_event(
            &root,
            "run-gate",
            &baseline("off", vec!["t"], false, false, 0, "", "off excludes"),
        );
        append_event(&root, "run-gate", &selection(5, 3, "five of three"));
        let (events, skipped) = read_events(&root, "run-gate").unwrap();
        assert_eq!(events.len(), 13);
        assert_eq!(skipped, 16);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn test_selection_event_must_state_a_decision_its_writer_made() {
        // ADR-585: the selection twin of the gate
        // decision shape (ADR-540 judged a selection
        // as a subset under a stated reason, and
        // ADR-576 the baseline beside it), but the
        // reason beside the counts was judged
        // nowhere, so a crafted log stating five
        // selected tests under the always-full
        // opt-out, an uncertain selection that
        // selected, a whole suite that is a proper
        // subset, and a graph-connected selection
        // of nothing read clean, and the digest
        // certified a gate decision no writer made.
        // The one writer stamps exactly the decision
        // it took: the opt-out, forced-full, no-map,
        // and no-name-filter shapes select nothing
        // of no stated total, an uncertain shape
        // selects nothing under one of the four
        // reasons select_tests stamps, the whole
        // suite selects every known test, and a
        // graph-connected shape selects a proper
        // subset for a stated number of changed
        // files.
        let root = temp_root("event-test-selection");
        let selection = |selected: usize, total: usize, reason: &str| {
            AgentEvent::new(
                "run-test-selection",
                1,
                10,
                AgentEventKind::TestSelection {
                    selected,
                    total,
                    reason: reason.to_string(),
                },
            )
        };
        std::fs::create_dir_all(runs_dir(&root)).unwrap();
        let lines: Vec<String> = [
            // Impossible shapes first.
            selection(5, 10, "always_full opt-out; full suite alone"),
            selection(0, 10, "always_full opt-out; full suite alone"),
            selection(1, 0, "selected pass failed; full suite carries the gate"),
            selection(
                2,
                10,
                "uncertain: no graph-connected tests found; full suite alone",
            ),
            selection(
                0,
                10,
                "uncertain: no tests known to the graph; full suite alone",
            ),
            selection(
                0,
                0,
                "uncertain: only ambiguous links from tests to changed symbols; \
                 full suite alone",
            ),
            selection(0, 10, "uncertain: banana; full suite alone"),
            selection(3, 10, "selection is the whole suite; full run stands"),
            selection(0, 0, "selection is the whole suite; full run stands"),
            selection(
                0,
                10,
                "graph-connected to 1 changed file(s); full suite still runs before review",
            ),
            selection(
                10,
                10,
                "graph-connected to 1 changed file(s); full suite still runs before review",
            ),
            selection(
                3,
                10,
                "graph-connected to 0 changed file(s); full suite still runs before review",
            ),
            selection(3, 10, "graph-connected to 1 changed file(s)"),
            selection(
                0,
                0,
                "test command `cargo test` has no name filter; full suite alone",
            ),
            selection(
                2,
                10,
                "test command `pytest` has no name filter; full suite alone",
            ),
            selection(0, 0, "banana"),
            // Stated shapes: every decision the
            // writer stamps.
            selection(0, 0, "always_full opt-out; full suite alone"),
            selection(0, 0, "selected pass failed; full suite carries the gate"),
            selection(0, 0, "no repository map; full suite alone"),
            selection(
                0,
                0,
                "test command `pytest -q` has no name filter; full suite alone",
            ),
            selection(
                0,
                0,
                "uncertain: no tests known to the graph; full suite alone",
            ),
            selection(
                0,
                10,
                "uncertain: config/build file changed; full suite alone",
            ),
            selection(
                0,
                0,
                "uncertain: config/build file changed; full suite alone",
            ),
            selection(
                0,
                10,
                "uncertain: only ambiguous links from tests to changed symbols; \
                 full suite alone",
            ),
            selection(
                0,
                10,
                "uncertain: no graph-connected tests found; full suite alone",
            ),
            selection(10, 10, "selection is the whole suite; full run stands"),
            selection(
                3,
                10,
                "graph-connected to 2 changed file(s); full suite still runs before review",
            ),
            selection(
                1,
                2,
                "graph-connected to 1 changed file(s); full suite still runs before review",
            ),
        ]
        .iter()
        .map(|event| event.to_json_line())
        .collect();
        std::fs::write(
            events_path(&root, "run-test-selection"),
            lines.join("\n") + "\n",
        )
        .unwrap();
        let (events, skipped) = read_events(&root, "run-test-selection").unwrap();
        assert_eq!(events.len(), 12, "only the stated decisions bind");
        assert_eq!(skipped, 16, "the impossible decisions skip and count");
        append_event(
            &root,
            "run-test-selection",
            &selection(5, 10, "always_full opt-out; full suite alone"),
        );
        append_event(
            &root,
            "run-test-selection",
            &selection(3, 10, "selection is the whole suite; full run stands"),
        );
        let (events, skipped) = read_events(&root, "run-test-selection").unwrap();
        assert_eq!(events.len(), 12);
        assert_eq!(skipped, 16);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn model_call_event_must_state_a_wire_attempt_its_writer_sent() {
        // ADR-577: the event twin of the chat call
        // shape (ADR-299 judged a failed chat call
        // claiming completion bytes, and ADR-520 the
        // ModelCall role and model naming), but the
        // wire shape beside the naming was judged
        // nowhere, so a crafted log stating a failed
        // attempt that delivered completion bytes, or
        // an attempt sent under no system prompt, read
        // clean and the digest certified usage no wire
        // attempt made. The one writer stamps the
        // measured attempt: the system prompt it
        // always renders, and completion bytes only
        // on a success (a failure records zero, having
        // no completion to measure). The same shape
        // binds the chat call record and the run
        // record's per-role usage, whose stated role
        // states the system bytes its attempts sent.
        let root = temp_root("event-model-call-wire");
        let call = |system: u64, user: u64, completion: u64, succeeded: bool| {
            AgentEvent::new(
                "run-model-call-wire",
                1,
                10,
                AgentEventKind::ModelCall {
                    role: "code".to_string(),
                    model: "m1".to_string(),
                    system_bytes: system,
                    user_bytes: user,
                    completion_bytes: completion,
                    latency_ms: 5,
                    succeeded,
                },
            )
        };
        std::fs::create_dir_all(runs_dir(&root)).unwrap();
        let lines: Vec<String> = [
            // Impossible shapes first.
            call(100, 500, 10, false),
            call(0, 500, 10, true),
            call(0, 500, 0, false),
            call(0, 0, 0, true),
            // Stated shapes: a success with and
            // without completion bytes, a failure
            // recording none, a user prompt stated
            // as zero beside the system prompt.
            call(100, 500, 10, true),
            call(100, 500, 0, true),
            call(100, 500, 0, false),
            call(100, 0, 10, true),
        ]
        .iter()
        .map(|event| event.to_json_line())
        .collect();
        std::fs::write(
            events_path(&root, "run-model-call-wire"),
            lines.join("\n") + "\n",
        )
        .unwrap();
        let (events, skipped) = read_events(&root, "run-model-call-wire").unwrap();
        assert_eq!(events.len(), 4, "only the stated wire attempts bind");
        assert_eq!(skipped, 4, "the impossible attempts skip and count");
        append_event(&root, "run-model-call-wire", &call(100, 500, 10, false));
        append_event(&root, "run-model-call-wire", &call(0, 500, 10, true));
        let (events, skipped) = read_events(&root, "run-model-call-wire").unwrap();
        assert_eq!(events.len(), 4);
        assert_eq!(skipped, 4);
        // The record usage twin: a stated role whose
        // attempts sent no system prompt refuses.
        let mut record = RunRecord::new("run-model-call-wire", "task", "code");
        let mut usage = BTreeMap::new();
        usage.insert(
            "code".to_string(),
            RolePromptUsage {
                calls: 1,
                system_bytes: 0,
                user_bytes: 500,
                completion_bytes: 10,
                latency_ms_total: 5,
                latency_ms_max: 5,
            },
        );
        record.usage_by_role = Some(usage);
        let error = validate_record_shape(&record).unwrap_err();
        assert!(error.contains("system"), "error `{error}` must name it");
        assert!(save_record(&root, &record).is_err());
        // The chat call twin: the same record under
        // no system prompt refuses on the message.
        let message =
            crate::chat_store::ChatMessage::new(crate::chat_store::ChatRole::Assistant, "hi")
                .with_call(Some(crate::chat_store::ChatCall {
                    role: "chat".to_string(),
                    model: "m1".to_string(),
                    system_bytes: 0,
                    user_bytes: 500,
                    completion_bytes: 10,
                    latency_ms: 5,
                    succeeded: true,
                }));
        assert!(crate::chat_store::validate_message_shape(&message).is_err());
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn meter_shown_event_must_state_a_snapshot_its_writer_rendered() {
        // ADR-578: the snapshot twin of the surface
        // vocabulary (ADR-531 judged the surface, never
        // the figures beside it), so a crafted log
        // stating a Boss replan meter before any wire
        // call, a coder-permission line under no budget
        // bound, prompt bytes beside no calls, and a
        // deadline remaining past any run timeout read
        // clean, and the digest floors certified calls,
        // bytes, and spend no prompt was ever shown.
        // The writers render exactly the measured
        // snapshot: the Boss line only once a call has
        // happened, the coder line only under a cost
        // cap or a deadline, bytes only beside the
        // calls that sent them, and a remaining time
        // inside the run-timeout bound.
        let root = temp_root("event-meter-snapshot");
        let meter = |surface: &str,
                     calls: u64,
                     prompt: u64,
                     completion: u64,
                     cap: u64,
                     deadline: Option<u64>| {
            AgentEvent::new(
                "run-meter-snapshot",
                1,
                11,
                AgentEventKind::MeterShown {
                    surface: surface.to_string(),
                    calls,
                    prompt_bytes: prompt,
                    completion_bytes: completion,
                    elapsed_ms: 4_000,
                    spent_micros: 25_000,
                    cost_cap_micros: cap,
                    deadline_remaining_ms: deadline,
                },
            )
        };
        std::fs::create_dir_all(runs_dir(&root)).unwrap();
        let lines: Vec<String> = [
            // Impossible shapes first.
            meter("boss_replan", 0, 0, 0, 1_000_000, None),
            meter("coder_permission", 3, 12_000, 900, 0, None),
            meter("escalation", 0, 12_000, 0, 1_000_000, None),
            meter("escalation", 0, 0, 900, 1_000_000, None),
            meter("escalation", 3, 0, 900, 1_000_000, None),
            meter("boss_replan", 3, 12_000, 900, 0, Some(3_600_001)),
            // Stated shapes: each surface under its
            // bound, an escalation before any call
            // stating no bytes, a coder line under a
            // deadline alone, the deadline bound itself.
            meter("boss_replan", 3, 12_000, 900, 1_000_000, None),
            meter("escalation", 0, 0, 0, 0, None),
            meter("coder_permission", 0, 0, 0, 0, Some(60_000)),
            meter("coder_permission", 3, 12_000, 900, 1_000_000, None),
            meter("boss_replan", 3, 12_000, 900, 0, Some(3_600_000)),
        ]
        .iter()
        .map(|event| event.to_json_line())
        .collect();
        std::fs::write(
            events_path(&root, "run-meter-snapshot"),
            lines.join("\n") + "\n",
        )
        .unwrap();
        let (events, skipped) = read_events(&root, "run-meter-snapshot").unwrap();
        assert_eq!(events.len(), 5, "only the stated snapshots bind");
        assert_eq!(skipped, 6, "the impossible snapshots skip and count");
        append_event(
            &root,
            "run-meter-snapshot",
            &meter("boss_replan", 0, 0, 0, 1_000_000, None),
        );
        append_event(
            &root,
            "run-meter-snapshot",
            &meter("coder_permission", 3, 12_000, 900, 0, None),
        );
        let (events, skipped) = read_events(&root, "run-meter-snapshot").unwrap();
        assert_eq!(events.len(), 5);
        assert_eq!(skipped, 6);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn run_terminal_event_must_state_a_next_action_its_ending_derived() {
        // ADR-579: the terminal event states a next
        // action its ending derived, the vocabulary
        // ADR-546 and ADR-574 named beside the kind.
        // The boundary judged the ending's status,
        // error, kind, budget pairing, and files, but
        // never the structured next action a cold
        // agent switches on, so a crafted log stating
        // a completed run told to resume, a cost-cap
        // error told to resume without raising the
        // cap, a stagnation told to fix the task and
        // resume a run that cannot resume, and a
        // resume action under no detail read clean,
        // and the replay certified a next move the
        // harness would refuse. The writer derives
        // the action from the typed stop state and
        // honest resumability (ADR-072): complete is
        // none_complete, only an error ending can be
        // resumable and then only in the flavour its
        // stop proves, every other ending reads
        // inspect, and the detail is always stated
        // beside it; an absent detail beside inspect
        // is the pre-ADR-072 shape and binds as
        // before. The detail text itself states
        // wording that evolved across releases and
        // is not re-derived here.
        let root = temp_root("event-terminal-next-action");
        let finished = |status: &str,
                        stop_reason: StopReason,
                        budget_kind: Option<BudgetKind>,
                        next_action: NextAction,
                        detail: &str| {
            AgentEvent::new(
                "run-end-next",
                1,
                11,
                AgentEventKind::RunFinished {
                    status: status.to_string(),
                    steps: 1,
                    patches: 0,
                    verifications: 0,
                    cost_micros: 0,
                    duration_ms: 10,
                    files_touched: Vec::new(),
                    error: (status != "ok").then(|| "ended".to_string()),
                    error_kind: None,
                    stop_reason,
                    budget_kind,
                    failure_category: None,
                    next_action,
                    next_action_detail: detail.to_string(),
                    summary: None,
                },
            )
        };
        use NextAction::{
            FixTaskThenResume, Inspect, NoneComplete, RaiseBudgetThenResume, Resume,
            ResumeWithDifferentModel,
        };
        let impossible = [
            finished("ok", StopReason::Complete, None, Resume, "resume it"),
            finished("ok", StopReason::Complete, None, Inspect, "look first"),
            finished("ok", StopReason::Complete, None, NoneComplete, ""),
            finished(
                "error",
                StopReason::BudgetExhausted,
                Some(BudgetKind::Cost),
                Resume,
                "resume it",
            ),
            finished(
                "error",
                StopReason::UpstreamUnavailable,
                None,
                RaiseBudgetThenResume,
                "raise it",
            ),
            finished(
                "error",
                StopReason::ReviewRejected,
                None,
                Resume,
                "resume it",
            ),
            finished("error", StopReason::Complete, None, NoneComplete, "done"),
            finished(
                "stagnation",
                StopReason::VerificationFailed,
                None,
                FixTaskThenResume,
                "fix then resume",
            ),
            finished(
                "router_unreachable",
                StopReason::UpstreamUnavailable,
                None,
                Resume,
                "resume it",
            ),
            finished(
                "refused",
                StopReason::Other,
                None,
                ResumeWithDifferentModel,
                "change model",
            ),
            finished("error", StopReason::Other, None, Resume, ""),
            finished("error", StopReason::ScopeDenied, None, Resume, "resume it"),
        ];
        let stated = [
            finished(
                "ok",
                StopReason::Complete,
                None,
                NoneComplete,
                "run complete",
            ),
            finished("ok", StopReason::Other, None, Inspect, ""),
            finished("error", StopReason::Other, None, Inspect, ""),
            finished(
                "error",
                StopReason::BudgetExhausted,
                Some(BudgetKind::Cost),
                RaiseBudgetThenResume,
                "raise the cost cap",
            ),
            finished(
                "error",
                StopReason::BudgetExhausted,
                Some(BudgetKind::Cost),
                Inspect,
                "cannot be resumed",
            ),
            finished(
                "error",
                StopReason::BudgetExhausted,
                Some(BudgetKind::Deadline),
                Resume,
                "fresh window",
            ),
            finished(
                "error",
                StopReason::UpstreamUnavailable,
                None,
                Resume,
                "preflight then resume",
            ),
            finished(
                "error",
                StopReason::ReviewRejected,
                None,
                FixTaskThenResume,
                "address the missing items",
            ),
            finished(
                "error",
                StopReason::UnparseableOutput,
                None,
                ResumeWithDifferentModel,
                "change the model",
            ),
            finished(
                "stagnation",
                StopReason::VerificationFailed,
                None,
                Inspect,
                "inspect the stop",
            ),
            finished(
                "router_unreachable",
                StopReason::UpstreamUnavailable,
                None,
                Inspect,
                "preflight, cannot be resumed",
            ),
            finished("refused", StopReason::Other, None, Inspect, "inspect"),
            finished(
                "error",
                StopReason::ScopeDenied,
                None,
                Inspect,
                "fix the role scope",
            ),
            finished("error", StopReason::Cancelled, None, Inspect, "cancelled"),
            finished(
                "error",
                StopReason::Other,
                None,
                Inspect,
                "inspect the stop",
            ),
        ];
        std::fs::create_dir_all(runs_dir(&root)).unwrap();
        let lines: Vec<String> = impossible
            .iter()
            .chain(stated.iter())
            .map(|event| event.to_json_line())
            .collect();
        std::fs::write(events_path(&root, "run-end-next"), lines.join("\n") + "\n").unwrap();
        let (events, skipped) = read_events(&root, "run-end-next").unwrap();
        assert_eq!(events.len(), stated.len(), "only the derived actions bind");
        assert_eq!(
            skipped,
            impossible.len(),
            "the underived actions skip and count"
        );
        append_event(&root, "run-end-next", &impossible[0]);
        append_event(&root, "run-end-next", &impossible[3]);
        let (events, skipped) = read_events(&root, "run-end-next").unwrap();
        assert_eq!(events.len(), stated.len());
        assert_eq!(skipped, impossible.len());
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn run_opening_event_must_state_a_resume_its_writer_made() {
        // ADR-580: the resume twin of the run opening
        // (ADR-542 judged a resumed reason stated and
        // a stale detail stated, never the shapes
        // beside them), so a crafted log stating a
        // resume from step three under a reason
        // naming step seven, a stale recovery for no
        // owner under invented evidence, and a
        // recovery naming another process or another
        // run read clean, and the digest counted a
        // stale recovery no dead owner proved. The
        // writers stamp exactly the recovery they
        // made: the reason names the checkpoint step
        // it resumes from, with the stale evidence
        // appended when recovery preceded it, and
        // the evidence names the dead owner process
        // or lock holder of this run, under the
        // cancel prefix when cancel finalized it.
        // The cancel writer envelopes that recovery
        // at the step the run had reached, not the
        // opening step ADR-575 bound it to, so its
        // append was silently refused and pre-575
        // logs stating it skipped; the envelope now
        // binds the writer shape.
        let root = temp_root("event-resume-shape");
        let owner = "owner process 42 is dead (recorded start Some(123456)); \
                     the run was killed or crashed without a terminal state";
        let resumed = |from_step: u32, reason: String| {
            AgentEvent::new(
                "run-resume-shape",
                0,
                11,
                AgentEventKind::RunResumed { from_step, reason },
            )
        };
        let stale = |step: u32, pid: Option<u32>, detail: String| {
            AgentEvent::new(
                "run-resume-shape",
                step,
                11,
                AgentEventKind::StaleRunRecovered {
                    previous_owner_pid: pid,
                    detail,
                },
            )
        };
        let impossible = [
            resumed(3, "resuming from checkpoint at step 7".to_string()),
            resumed(3, "resuming".to_string()),
            resumed(
                3,
                "resuming from checkpoint at step 3 after stale-run recovery: owner dead"
                    .to_string(),
            ),
            stale(0, Some(42), "owner pid 42 is gone".to_string()),
            stale(0, None, "recorded owner is gone".to_string()),
            stale(
                0,
                Some(42),
                "owner process 43 is dead (recorded start None); \
                 the run was killed or crashed without a terminal state"
                    .to_string(),
            ),
            stale(
                0,
                Some(42),
                "workspace lock holder process 42 for run `other-run` is dead; \
                 the run was killed or crashed without a terminal state"
                    .to_string(),
            ),
            stale(
                5,
                Some(42),
                "cancel finalized a stale run: owner dead".to_string(),
            ),
        ];
        let stated = [
            resumed(3, "resuming from checkpoint at step 3".to_string()),
            resumed(0, "resuming from checkpoint at step 0".to_string()),
            resumed(
                3,
                format!("resuming from checkpoint at step 3 after stale-run recovery: {owner}"),
            ),
            stale(0, Some(42), owner.to_string()),
            stale(
                0,
                Some(42),
                "owner process 42 is dead or its pid was reused (recorded start None); \
                 the run was killed or crashed without a terminal state"
                    .to_string(),
            ),
            stale(
                0,
                Some(42),
                "workspace lock holder process 42 for run `run-resume-shape` is dead; \
                 the run was killed or crashed without a terminal state"
                    .to_string(),
            ),
            stale(
                5,
                Some(42),
                format!("cancel finalized a stale run: {owner}"),
            ),
            resumed(
                3,
                "resuming from checkpoint at step 3 after stale-run recovery: \
                 workspace lock holder process 42 for run `run-resume-shape` is dead \
                 or its pid was reused; the run was killed or crashed without a \
                 terminal state"
                    .to_string(),
            ),
        ];
        std::fs::create_dir_all(runs_dir(&root)).unwrap();
        let lines: Vec<String> = impossible
            .iter()
            .chain(stated.iter())
            .map(|event| event.to_json_line())
            .collect();
        std::fs::write(
            events_path(&root, "run-resume-shape"),
            lines.join("\n") + "\n",
        )
        .unwrap();
        let (events, skipped) = read_events(&root, "run-resume-shape").unwrap();
        assert_eq!(events.len(), stated.len(), "only the stated resumes bind");
        assert_eq!(
            skipped,
            impossible.len(),
            "the invented resumes skip and count"
        );
        append_event(&root, "run-resume-shape", &impossible[0]);
        append_event(&root, "run-resume-shape", &impossible[3]);
        append_event(&root, "run-resume-shape", &stated[6]);
        let (events, skipped) = read_events(&root, "run-resume-shape").unwrap();
        assert_eq!(events.len(), stated.len() + 1);
        assert_eq!(skipped, impossible.len());
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn run_terminal_event_must_state_a_summary_its_writer_embedded() {
        // ADR-581: the terminal event states a summary
        // its writer embedded, as it states a next
        // action its ending derived (ADR-579). The
        // boundary judged the ending, its kind, and
        // its next action, and attribution judged the
        // digest's run id, but never the digest beside
        // the ending: a crafted log stating an error
        // ending beside an ok digest told to resume,
        // or counters and files smaller than the
        // terminal statement beside them, read clean
        // and the replay certified two endings at
        // once. Finalize builds the digest from the
        // record it just stamped from the same result
        // the event states, and copies the next action
        // and detail out of that digest, so status,
        // error, kind, action, and detail agree
        // exactly, the digest counters and files floor
        // at the event's (the log may state more,
        // never less), and a stated stop, budget, or
        // category is the digest's own. An absent
        // digest, an unstated category beside the
        // coarse digest label, and a zero digest
        // duration (the pre-field shape) bind as
        // before; the headline, lines, and open items
        // state wording no boundary re-derives.
        let root = temp_root("event-terminal-summary");
        let mut record = RunRecord::new("run-end-summary", "do a thing", "code");
        record.status = RunStatus::Error;
        record.steps = 1;
        record.patches = 1;
        record.verifications = 1;
        record.cost_micros = 100;
        record.duration_ms = 50;
        record.files_touched = vec!["src/lib.rs".to_string()];
        record.error = Some("ended".to_string());
        record.error_kind = Some("error".to_string());
        record.stop_reason = Some(StopReason::Other);
        record.failure_category = Some(FailureCategory::Unclassified);
        record.finished_at_ms = Some(record.started_at_ms);
        save_record(&root, &record).unwrap();
        let base = summarize_run(&root, "run-end-summary").unwrap();
        assert_eq!(base.status, "error");
        assert_eq!(base.next_action, NextAction::Inspect);
        let detail = base.next_action_detail.clone();
        assert!(!detail.is_empty());
        let finished = |status: &str,
                        stop_reason: StopReason,
                        budget_kind: Option<BudgetKind>,
                        failure_category: Option<FailureCategory>,
                        next_action: NextAction,
                        detail: &str,
                        summary: Option<RunSummary>| {
            AgentEvent::new(
                "run-end-summary",
                1,
                11,
                AgentEventKind::RunFinished {
                    status: status.to_string(),
                    steps: 1,
                    patches: 1,
                    verifications: 1,
                    cost_micros: 100,
                    duration_ms: 50,
                    files_touched: vec!["src/lib.rs".to_string()],
                    error: (status != "ok").then(|| "ended".to_string()),
                    error_kind: (status != "ok").then(|| "error".to_string()),
                    stop_reason,
                    budget_kind,
                    failure_category,
                    next_action,
                    next_action_detail: detail.to_string(),
                    summary: summary.map(Box::new),
                },
            )
        };
        let error_event = |summary: Option<RunSummary>| {
            finished(
                "error",
                StopReason::Other,
                None,
                Some(FailureCategory::Unclassified),
                NextAction::Inspect,
                &detail,
                summary,
            )
        };
        let mut floored = base.clone();
        floored.steps = 2;
        floored.patches = 2;
        floored.verifications = 2;
        floored.cost_micros = 200;
        floored.duration_ms = 60;
        floored.files_touched.push("src/main.rs".to_string());
        let mut old = base.clone();
        old.next_action_detail = String::new();
        let mut no_duration = base.clone();
        no_duration.duration_ms = 0;
        let mut ok_summary = base.clone();
        ok_summary.status = "ok".to_string();
        ok_summary.error = None;
        ok_summary.error_kind = None;
        ok_summary.stop_reason = StopReason::Complete;
        ok_summary.failure_category = None;
        ok_summary.next_action = NextAction::NoneComplete;
        ok_summary.next_action_detail = "run complete".to_string();
        // ADR-599: an ok digest states no open item.
        ok_summary.open_items.clear();
        let stated = [
            error_event(Some(base.clone())),
            error_event(Some(floored)),
            error_event(None),
            finished(
                "error",
                StopReason::Other,
                None,
                None,
                NextAction::Inspect,
                "",
                Some(old),
            ),
            error_event(Some(no_duration)),
            finished(
                "ok",
                StopReason::Complete,
                None,
                None,
                NextAction::NoneComplete,
                "run complete",
                Some(ok_summary.clone()),
            ),
        ];
        let mutated = |change: &dyn Fn(&mut RunSummary)| {
            let mut summary = base.clone();
            change(&mut summary);
            error_event(Some(summary))
        };
        let mut scope_summary = base.clone();
        scope_summary.error_kind = Some("scope_denied".to_string());
        scope_summary.failure_category = Some(FailureCategory::Scope);
        let mut scope_event = finished(
            "error",
            StopReason::ScopeDenied,
            None,
            Some(FailureCategory::Scope),
            NextAction::Inspect,
            &detail,
            Some(scope_summary),
        );
        if let AgentEventKind::RunFinished { error_kind, .. } = &mut scope_event.kind {
            *error_kind = Some("scope_denied".to_string());
        }
        let mut budget_summary = base.clone();
        budget_summary.error_kind = Some("cost_cap_exceeded".to_string());
        budget_summary.stop_reason = StopReason::BudgetExhausted;
        budget_summary.failure_category = Some(FailureCategory::Budget);
        budget_summary.next_action = NextAction::RaiseBudgetThenResume;
        budget_summary.next_action_detail = "raise the cost cap".to_string();
        let mut budget_event = finished(
            "error",
            StopReason::BudgetExhausted,
            Some(BudgetKind::Cost),
            Some(FailureCategory::Budget),
            NextAction::RaiseBudgetThenResume,
            "raise the cost cap",
            Some(budget_summary),
        );
        if let AgentEventKind::RunFinished { error_kind, .. } = &mut budget_event.kind {
            *error_kind = Some("cost_cap_exceeded".to_string());
        }
        let mut resumable_ok = ok_summary;
        resumable_ok.resumable = true;
        let impossible = [
            mutated(&|summary| summary.status = "ok".to_string()),
            mutated(&|summary| summary.error = None),
            mutated(&|summary| summary.error_kind = Some("scope_denied".to_string())),
            mutated(&|summary| summary.next_action = NextAction::Resume),
            mutated(&|summary| summary.next_action_detail = "resume it".to_string()),
            mutated(&|summary| summary.steps = 0),
            mutated(&|summary| summary.patches = 0),
            mutated(&|summary| summary.verifications = 0),
            mutated(&|summary| summary.cost_micros = 50),
            mutated(&|summary| summary.duration_ms = 25),
            mutated(&|summary| summary.files_touched.clear()),
            scope_event,
            budget_event,
            mutated(&|summary| summary.failure_category = Some(FailureCategory::Transport)),
            finished(
                "ok",
                StopReason::Complete,
                None,
                None,
                NextAction::NoneComplete,
                "run complete",
                Some(resumable_ok),
            ),
        ];
        std::fs::create_dir_all(runs_dir(&root)).unwrap();
        let lines: Vec<String> = impossible
            .iter()
            .chain(stated.iter())
            .map(|event| event.to_json_line())
            .collect();
        std::fs::write(
            events_path(&root, "run-end-summary"),
            lines.join("\n") + "\n",
        )
        .unwrap();
        let (events, skipped) = read_events(&root, "run-end-summary").unwrap();
        assert_eq!(
            events.len(),
            stated.len(),
            "only the embedded summaries bind"
        );
        assert_eq!(
            skipped,
            impossible.len(),
            "the foreign summaries skip and count"
        );
        append_event(&root, "run-end-summary", &impossible[0]);
        append_event(&root, "run-end-summary", &impossible[3]);
        let (events, skipped) = read_events(&root, "run-end-summary").unwrap();
        assert_eq!(events.len(), stated.len());
        assert_eq!(skipped, impossible.len());
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn run_terminal_event_must_state_a_category_its_ending_stamped() {
        // ADR-582: the terminal event states a stop
        // and a failure category its ending stamped,
        // as the record already must (ADR-565) and
        // the event states a kind and a next action
        // its ending derived (ADR-574, ADR-579). The
        // boundary judged the category only beside
        // an ok or cancelled ending, so a crafted log
        // stating a stagnation beside a transport
        // category, a router death beside an
        // unclassified label, a refusal beside a
        // scope stop, and the eval-only slice
        // coverage label on a run read clean, and a
        // failure aggregate grouped the run under a
        // cause its ending never proved. Finalize
        // stamps the exact category the typed ending
        // proves or the coarse label its stop proves
        // (ADR-157), beside the stop that ending
        // stamps; an absent category is the
        // pre-ADR-157 shape and binds as before, as
        // does the other stop reason beside an
        // ending whose stop the old log never stated
        // when no category is stated either. The
        // detail text beside the category stays
        // stated wording no boundary re-derives.
        let root = temp_root("event-terminal-category");
        let finished = |status: &str,
                        stop_reason: StopReason,
                        budget_kind: Option<BudgetKind>,
                        failure_category: Option<FailureCategory>| {
            AgentEvent::new(
                "run-end-category",
                1,
                11,
                AgentEventKind::RunFinished {
                    status: status.to_string(),
                    steps: 1,
                    patches: 0,
                    verifications: 0,
                    cost_micros: 0,
                    duration_ms: 10,
                    files_touched: Vec::new(),
                    error: (status != "ok").then(|| "ended".to_string()),
                    error_kind: (budget_kind == Some(BudgetKind::Cost))
                        .then(|| "cost_cap_exceeded".to_string()),
                    stop_reason,
                    budget_kind,
                    failure_category,
                    next_action: if status == "ok" {
                        NextAction::NoneComplete
                    } else {
                        NextAction::Inspect
                    },
                    next_action_detail: if status == "ok" {
                        "run complete".to_string()
                    } else {
                        "inspect the stop".to_string()
                    },
                    summary: None,
                },
            )
        };
        use FailureCategory as Category;
        use StopReason as Stop;
        let stated = [
            finished(
                "stagnation",
                Stop::VerificationFailed,
                None,
                Some(Category::StagnationIdentical),
            ),
            finished(
                "stagnation",
                Stop::Other,
                None,
                Some(Category::GatePressure),
            ),
            finished("stagnation", Stop::VerificationFailed, None, None),
            finished(
                "router_unreachable",
                Stop::UpstreamUnavailable,
                None,
                Some(Category::Transport),
            ),
            finished("router_unreachable", Stop::Other, None, None),
            finished("refused", Stop::Other, None, Some(Category::Unclassified)),
            finished(
                "refused",
                Stop::UpstreamUnavailable,
                None,
                Some(Category::Transport),
            ),
            finished(
                "error",
                Stop::BudgetExhausted,
                Some(BudgetKind::Cost),
                Some(Category::Budget),
            ),
            finished(
                "error",
                Stop::ReviewRejected,
                None,
                Some(Category::CriterionUnmet),
            ),
            finished(
                "error",
                Stop::ReviewRejected,
                None,
                Some(Category::ReviewReject),
            ),
            finished(
                "error",
                Stop::VerificationFailed,
                None,
                Some(Category::GateFailure),
            ),
            finished("error", Stop::Other, None, Some(Category::Unclassified)),
            finished("error", Stop::Other, None, None),
            finished("error", Stop::Cancelled, None, Some(Category::Cancelled)),
            finished("error", Stop::ScopeDenied, None, Some(Category::Scope)),
            finished("ok", Stop::Complete, None, None),
        ];
        let impossible = [
            finished(
                "stagnation",
                Stop::VerificationFailed,
                None,
                Some(Category::Transport),
            ),
            finished(
                "stagnation",
                Stop::BudgetExhausted,
                Some(BudgetKind::Cost),
                Some(Category::StagnationIdentical),
            ),
            finished(
                "stagnation",
                Stop::VerificationFailed,
                None,
                Some(Category::GateFailure),
            ),
            finished(
                "router_unreachable",
                Stop::UpstreamUnavailable,
                None,
                Some(Category::Unclassified),
            ),
            finished(
                "router_unreachable",
                Stop::Other,
                None,
                Some(Category::Transport),
            ),
            finished("router_unreachable", Stop::ScopeDenied, None, None),
            finished("refused", Stop::Other, None, Some(Category::Transport)),
            finished(
                "refused",
                Stop::UpstreamUnavailable,
                None,
                Some(Category::Unclassified),
            ),
            finished("refused", Stop::ScopeDenied, None, Some(Category::Scope)),
            finished(
                "error",
                Stop::BudgetExhausted,
                Some(BudgetKind::Cost),
                Some(Category::Transport),
            ),
            finished(
                "error",
                Stop::ReviewRejected,
                None,
                Some(Category::GateFailure),
            ),
            finished(
                "error",
                Stop::VerificationFailed,
                None,
                Some(Category::StagnationIdentical),
            ),
            finished("error", Stop::Other, None, Some(Category::Envelope)),
            finished("error", Stop::Complete, None, Some(Category::Unclassified)),
            finished("error", Stop::Other, None, Some(Category::SliceCoverage)),
            finished("ok", Stop::ScopeDenied, None, None),
            finished(
                "error",
                Stop::UpstreamUnavailable,
                None,
                Some(Category::Budget),
            ),
        ];
        std::fs::create_dir_all(runs_dir(&root)).unwrap();
        let lines: Vec<String> = impossible
            .iter()
            .chain(stated.iter())
            .map(|event| event.to_json_line())
            .collect();
        std::fs::write(
            events_path(&root, "run-end-category"),
            lines.join("\n") + "\n",
        )
        .unwrap();
        let (events, skipped) = read_events(&root, "run-end-category").unwrap();
        assert_eq!(
            events.len(),
            stated.len(),
            "only the stamped categories bind"
        );
        assert_eq!(
            skipped,
            impossible.len(),
            "the unstamped categories skip and count"
        );
        append_event(&root, "run-end-category", &impossible[0]);
        append_event(&root, "run-end-category", &impossible[14]);
        let (events, skipped) = read_events(&root, "run-end-category").unwrap();
        assert_eq!(events.len(), stated.len());
        assert_eq!(skipped, impossible.len());
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn gate_baseline_event_must_state_a_baseline_its_writer_captured() {
        // ADR-576: the event twin of the recorded
        // baseline shape (ADR-540 judged the source,
        // the exclusion beside off/skipped, and the
        // reuse cost, never the baseline itself). The
        // cache file and the run record bind the exact
        // writer shape through
        // validate_gate_baseline_shape, but the event
        // beside them stated a captured baseline under
        // fingerprint "abc", an empty or repeated
        // command list, unsorted or repeated failing
        // names, a fingerprint for a test it never
        // listed, and a test signature beside named
        // failures, and the replay certified a baseline
        // no capture made; a baseline update fixing a
        // padded or repeated name under a detail its
        // writer never stamps, and a verification
        // excluding unsorted or repeated names under a
        // blank command, read clean beside it. The
        // writer shapes bind as before: captured, cache,
        // and resumed under a SHA-256 fingerprint with
        // sorted names, config names in declared order,
        // off and both skipped shapes, an update under
        // its exact detail, and a verdict excluding
        // sorted names. The fingerprint and signature
        // values state measured facts no boundary here
        // re-derives.
        let root = temp_root("event-gate-baseline-shape");
        let sha = "a".repeat(64);
        let event = |kind: AgentEventKind| {
            let step = match &kind {
                AgentEventKind::GateBaseline { .. } => 0,
                _ => 1,
            };
            AgentEvent::new("run-gate-shape", step, 11, kind)
        };
        #[allow(clippy::too_many_arguments)]
        let baseline = |source: &str,
                        commands: Vec<&str>,
                        failing: Vec<&str>,
                        fingerprints: Vec<(&str, &str)>,
                        check_signature: Option<&str>,
                        test_signature: Option<&str>,
                        duration_ms: u64,
                        fingerprint: &str| {
            event(AgentEventKind::GateBaseline {
                source: source.to_string(),
                commands: commands.iter().map(|c| c.to_string()).collect(),
                failing_tests: failing.iter().map(|name| name.to_string()).collect(),
                failing_test_fingerprints: fingerprints
                    .iter()
                    .map(|(name, print)| (name.to_string(), print.to_string()))
                    .collect(),
                check_signature: check_signature.map(|s| s.to_string()),
                test_signature: test_signature.map(|s| s.to_string()),
                duration_ms,
                fingerprint: fingerprint.to_string(),
                detail: "stated".to_string(),
            })
        };
        let captured = |commands: Vec<&str>,
                        failing: Vec<&str>,
                        fingerprints: Vec<(&str, &str)>,
                        check_signature: Option<&str>,
                        test_signature: Option<&str>,
                        fingerprint: &str| {
            baseline(
                "captured",
                commands,
                failing,
                fingerprints,
                check_signature,
                test_signature,
                120,
                fingerprint,
            )
        };
        let update = |fixed: Vec<&str>, detail: &str| {
            event(AgentEventKind::GateBaselineUpdate {
                fixed_tests: fixed.iter().map(|name| name.to_string()).collect(),
                detail: detail.to_string(),
            })
        };
        let verification = |command: &str, passed: bool, excluded: Vec<&str>| {
            event(AgentEventKind::Verification {
                command: command.to_string(),
                passed,
                excluded_baseline_failures: excluded.iter().map(|name| name.to_string()).collect(),
            })
        };
        let both = vec!["cargo check", "cargo test"];
        // A crafted log, seeded line by line the way a
        // stranger checkout seeds it: twenty-two shapes
        // no writer could leave beside ten stated ones.
        std::fs::create_dir_all(runs_dir(&root)).unwrap();
        let lines: Vec<String> = [
            captured(both.clone(), vec!["t"], vec![], None, None, "abc"),
            captured(vec![], vec![], vec![], None, None, &sha),
            captured(
                vec!["cargo check", "cargo check"],
                vec![],
                vec![],
                None,
                None,
                &sha,
            ),
            captured(
                vec!["cargo check", "cargo test", "cargo clippy"],
                vec![],
                vec![],
                None,
                None,
                &sha,
            ),
            captured(vec![" "], vec![], vec![], None, None, &sha),
            captured(both.clone(), vec!["b", "a"], vec![], None, None, &sha),
            captured(both.clone(), vec!["a", "a"], vec![], None, None, &sha),
            captured(both.clone(), vec![" a"], vec![], None, None, &sha),
            captured(
                both.clone(),
                vec!["a"],
                vec![("b", sha.as_str())],
                None,
                None,
                &sha,
            ),
            captured(
                both.clone(),
                vec!["a"],
                vec![("a", "abc")],
                None,
                None,
                &sha,
            ),
            captured(both.clone(), vec!["a"], vec![], None, Some("core"), &sha),
            captured(vec!["cargo check"], vec!["a"], vec![], None, None, &sha),
            captured(both.clone(), vec![], vec![], Some(" "), None, &sha),
            captured(both.clone(), vec![], vec![], Some(" core"), None, &sha),
            baseline(
                "config",
                both.clone(),
                vec!["b", "a", "b"],
                vec![],
                None,
                None,
                0,
                "",
            ),
            baseline(
                "cache",
                both.clone(),
                vec!["b", "a"],
                vec![],
                None,
                None,
                0,
                &sha,
            ),
            update(
                vec![" a"],
                "1 baseline failing test(s) no longer failing (fixed, removed, or renamed):  a",
            ),
            update(
                vec!["a", "a"],
                "2 baseline failing test(s) no longer failing (fixed, removed, or renamed): a, a",
            ),
            update(vec!["a"], "1 baseline failing test no longer failing: a"),
            update(
                vec!["a", "b"],
                "1 baseline failing test(s) no longer failing (fixed, removed, or renamed): a, b",
            ),
            verification(" ", true, vec![]),
            verification("cargo test", true, vec!["b", "a"]),
            captured(
                both.clone(),
                vec!["a", "b"],
                vec![("a", sha.as_str())],
                Some("core"),
                None,
                &sha,
            ),
            baseline(
                "cache",
                both.clone(),
                vec!["a"],
                vec![],
                None,
                None,
                0,
                &sha,
            ),
            baseline(
                "resumed",
                both.clone(),
                vec![],
                vec![],
                None,
                Some("core"),
                0,
                &sha,
            ),
            baseline(
                "config",
                both.clone(),
                vec!["b", "a"],
                vec![],
                None,
                None,
                0,
                "",
            ),
            baseline("off", both.clone(), vec![], vec![], None, None, 0, ""),
            baseline("skipped", both.clone(), vec![], vec![], None, None, 0, ""),
            event(AgentEventKind::GateBaseline {
                source: "skipped".to_string(),
                commands: Vec::new(),
                failing_tests: Vec::new(),
                failing_test_fingerprints: Default::default(),
                check_signature: None,
                test_signature: None,
                duration_ms: 0,
                fingerprint: String::new(),
                detail: "baseline skipped: chat mode".to_string(),
            }),
            update(
                vec!["a", "b"],
                "2 baseline failing test(s) no longer failing (fixed, removed, or renamed): a, b",
            ),
            verification("cargo test", true, vec!["a", "b"]),
            verification("cargo test", false, vec![]),
        ]
        .iter()
        .map(|event| event.to_json_line())
        .collect();
        std::fs::write(
            events_path(&root, "run-gate-shape"),
            lines.join("\n") + "\n",
        )
        .unwrap();
        let (events, skipped) = read_events(&root, "run-gate-shape").unwrap();
        assert_eq!(events.len(), 10, "only the stated baselines bind");
        assert_eq!(skipped, 22, "the impossible shapes are skipped and counted");
        // The writer side refuses the same shapes: an
        // append the loader would skip is never persisted.
        append_event(
            &root,
            "run-gate-shape",
            &captured(both.clone(), vec!["t"], vec![], None, None, "abc"),
        );
        append_event(
            &root,
            "run-gate-shape",
            &update(vec!["a"], "1 baseline failing test no longer failing: a"),
        );
        let (events, skipped) = read_events(&root, "run-gate-shape").unwrap();
        assert_eq!(events.len(), 10);
        assert_eq!(skipped, 22);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn plan_event_must_state_a_step_its_writer_ran() {
        // ADR-541: the plan-family twin of ADR-540. The
        // gate events now state decisions their writers
        // made, but the plan events beside them were
        // judged nowhere, so a crafted log stating a
        // fifty-one-step plan, a step finished
        // `cancelled` by no role under the plan's own
        // run id, an outcome in a status no writer
        // stamps, and a plan finished done with no step
        // done read clean and the replay certified plan
        // steps no writer ran. Measured first, twenty-six
        // of the thirty-three seeded events bound: the
        // seven PlanStepFinished lines, valid ones
        // included, were already skipped, because the
        // inner `run_id` duplicated the envelope key on
        // the flat line and the duplicate-key guard
        // refused every step finish ever written; it now
        // serializes as `step_run_id`. The writers stamp exactly
        // the validated plan shape (ADR-300): 1..=50
        // steps, a named unpadded step id under one of
        // the six canonical roles with a stated task, a
        // step finished `done` or `failed` under no run
        // id or its own valid one, never the plan's
        // (ADR-518), an outcome `ok` or `failed` with a
        // stated or omitted summary (ADR-350), a plan
        // finished `done` with every step done or
        // `failed` with the failing step not done, its
        // files stated once each, and a cancellation
        // under a stated reason. The boundary step
        // counts, a failed plan with no step done, and
        // an omitted summary bind as before; the costs
        // state measured figures no boundary here
        // re-derives, and cross-record agreement between
        // a plan step and its run record stays unjudged.
        let root = temp_root("event-plan");
        // ADR-575: the fixture stamps the envelope
        // step its writer stamps (plan start at zero,
        // a done finish at its done count, a failed
        // finish one past it), so only the payload
        // shapes below are impossible.
        let event = |kind: AgentEventKind| {
            let step = match &kind {
                AgentEventKind::PlanStarted { .. } => 0,
                AgentEventKind::PlanFinished {
                    status, steps_done, ..
                } if status == "done" => *steps_done,
                AgentEventKind::PlanFinished { steps_done, .. } => steps_done.saturating_add(1),
                _ => 1,
            };
            AgentEvent::new("run-plan", step, 11, kind)
        };
        let started = |step_id: &str, role: &str| {
            event(AgentEventKind::PlanStepStarted {
                step_id: step_id.to_string(),
                role: role.to_string(),
            })
        };
        let finished = |step_id: &str, role: &str, status: &str, run_id: Option<&str>| {
            event(AgentEventKind::PlanStepFinished {
                step_id: step_id.to_string(),
                role: role.to_string(),
                status: status.to_string(),
                run_id: run_id.map(str::to_string),
                cost_micros: 5,
            })
        };
        let outcome = |step_id: &str, status: &str, summary: Option<&str>| {
            event(AgentEventKind::PlanStepOutcome {
                step_id: step_id.to_string(),
                status: status.to_string(),
                summary: summary.map(str::to_string),
            })
        };
        let plan_finished = |status: &str, steps_done: u32, files: Vec<&str>| {
            event(AgentEventKind::PlanFinished {
                status: status.to_string(),
                steps_done,
                cost_micros: 10,
                files_touched: files.iter().map(|file| file.to_string()).collect(),
            })
        };
        // A crafted log, seeded line by line the way a
        // stranger checkout seeds it: twenty-one shapes
        // no writer could leave beside twelve stated
        // ones.
        std::fs::create_dir_all(runs_dir(&root)).unwrap();
        let lines: Vec<String> = [
            event(AgentEventKind::PlanStarted {
                plan_id: "run-plan".to_string(),
                steps: 0,
            }),
            event(AgentEventKind::PlanStarted {
                plan_id: "run-plan".to_string(),
                steps: 51,
            }),
            started("", "code"),
            started(" s1", "code"),
            started("s1", "banana"),
            event(AgentEventKind::PlanStepNeedsCaller {
                step_id: "s1".to_string(),
                role: "code".to_string(),
                task: " ".to_string(),
            }),
            finished("s1", "code", "cancelled", None),
            finished("s1", "code", "banana", None),
            finished("s1", "code", "done", Some("")),
            finished("s1", "code", "done", Some("run-plan")),
            finished("s1", "", "done", None),
            outcome("s1", "done", None),
            outcome("s1", "ok", Some(" ")),
            outcome("", "ok", None),
            plan_finished("cancelled", 1, vec![]),
            plan_finished("done", 0, vec![]),
            plan_finished("failed", 50, vec![]),
            plan_finished("done", 51, vec![]),
            plan_finished("done", 2, vec!["a.rs", "a.rs"]),
            plan_finished("done", 2, vec![" "]),
            event(AgentEventKind::PlanCancelled {
                reason: " ".to_string(),
            }),
            event(AgentEventKind::PlanStarted {
                plan_id: "run-plan".to_string(),
                steps: 1,
            }),
            event(AgentEventKind::PlanStarted {
                plan_id: "run-plan".to_string(),
                steps: 50,
            }),
            started("s1", "boss"),
            event(AgentEventKind::PlanStepNeedsCaller {
                step_id: "s1".to_string(),
                role: "chat".to_string(),
                task: "do it".to_string(),
            }),
            finished("s1", "code", "done", Some("run-step-1")),
            finished("s1", "debug", "failed", None),
            outcome("s1", "ok", Some("did it")),
            outcome("s2", "failed", None),
            plan_finished("done", 2, vec!["a.rs", "b.rs"]),
            plan_finished("failed", 0, vec![]),
            plan_finished("failed", 49, vec![]),
            event(AgentEventKind::PlanCancelled {
                reason: "operator stopped".to_string(),
            }),
        ]
        .iter()
        .map(|event| event.to_json_line())
        .collect();
        std::fs::write(events_path(&root, "run-plan"), lines.join("\n") + "\n").unwrap();
        let (events, skipped) = read_events(&root, "run-plan").unwrap();
        assert_eq!(events.len(), 12, "only the stated steps bind");
        assert_eq!(skipped, 21, "the impossible shapes are skipped and counted");
        // The writer side refuses the same shapes: an
        // append the loader would skip is never persisted.
        append_event(
            &root,
            "run-plan",
            &finished("s1", "code", "cancelled", None),
        );
        append_event(&root, "run-plan", &plan_finished("done", 0, vec![]));
        let (events, skipped) = read_events(&root, "run-plan").unwrap();
        assert_eq!(events.len(), 12);
        assert_eq!(skipped, 21);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn run_opening_event_must_state_an_opening_its_writer_made() {
        // ADR-542: the run-opening twin of ADR-541. The
        // plan events now state steps their writers ran,
        // but the opening events beside them were judged
        // nowhere, so a crafted log stating a run started
        // in an invented mode for no task under a
        // thousand-and-one-step cap, resumed for no
        // reason after recovering a stale owner of pid
        // zero, beside a cost estimate of one
        // micro-dollar on an invented basis read clean
        // and the replay certified an opening no writer
        // made. The writers stamp exactly the validated
        // opening shape: a stated task in one of the
        // four execution modes, the parsed role map
        // under canonical roles naming stated models,
        // limits inside the enforced bounds
        // (max_steps 1..=1000, run_timeout_ms
        // 1000..=3600000), a stated resume reason, a
        // stale recovery under a stated detail and a
        // real pid or none, and a cost estimate that is
        // zero on a zero basis or unknown on an
        // unknown basis, never a priced figure, since
        // the estimator prices nothing it cannot prove
        // free. The boundary limits, an empty role map
        // (no roles file stated one), an uncapped cost
        // cap, and each stated basis bind as before;
        // the estimate is not re-derived from the
        // advertised models, and cross-record agreement
        // between a plan step and its run record stays
        // unjudged.
        let root = temp_root("event-opening");
        let event = |kind: AgentEventKind| AgentEvent::new("run-open", 0, 11, kind);
        let started = |task: &str,
                       mode: &str,
                       models: Vec<(&str, &str)>,
                       max_steps: u32,
                       run_timeout_ms: u64| {
            event(AgentEventKind::RunStarted {
                task: task.to_string(),
                mode: mode.to_string(),
                models: models
                    .iter()
                    .map(|(role, model)| (role.to_string(), model.to_string()))
                    .collect(),
                max_steps,
                max_cost_micros: 0,
                run_timeout_ms,
            })
        };
        let estimate = |estimated_cost_micros: Option<u64>, basis: &str| {
            event(AgentEventKind::CostEstimate {
                estimated_cost_micros,
                basis: basis.to_string(),
            })
        };
        let good_models = vec![("boss", "model-a"), ("code", "model-b")];
        // A crafted log, seeded line by line the way a
        // stranger checkout seeds it: eighteen shapes
        // no writer could leave beside ten stated
        // ones.
        std::fs::create_dir_all(runs_dir(&root)).unwrap();
        let lines: Vec<String> = [
            started(" ", "code", good_models.clone(), 50, 900_000),
            started("do it", "banana", good_models.clone(), 50, 900_000),
            started("do it", "coder", good_models.clone(), 50, 900_000),
            started("do it", "code", vec![("banana", "model-a")], 50, 900_000),
            started("do it", "code", vec![("code", " ")], 50, 900_000),
            started("do it", "code", vec![("code", " model-b ")], 50, 900_000),
            started("do it", "code", good_models.clone(), 0, 900_000),
            started("do it", "code", good_models.clone(), 1001, 900_000),
            started("do it", "code", good_models.clone(), 50, 999),
            started("do it", "code", good_models.clone(), 50, 3_600_001),
            event(AgentEventKind::RunResumed {
                from_step: 3,
                reason: " ".to_string(),
            }),
            event(AgentEventKind::StaleRunRecovered {
                previous_owner_pid: Some(4242),
                detail: " ".to_string(),
            }),
            event(AgentEventKind::StaleRunRecovered {
                previous_owner_pid: Some(0),
                detail: "owner pid 0 is gone".to_string(),
            }),
            estimate(Some(1), "offline mock makes no Router calls"),
            estimate(Some(0), "a basis no estimator stamps"),
            estimate(None, "offline mock makes no Router calls"),
            estimate(
                None,
                "role `banana` has no mapped model; its cost is unknown",
            ),
            estimate(
                Some(0),
                "the Router publishes no per-model pricing, so the cost of paid models cannot be estimated",
            ),
            started("do it", "code", vec![], 50, 900_000),
            started("do it", "code", good_models.clone(), 1, 1_000),
            started(
                "ask it",
                "chat",
                vec![("chat", "external"), ("finder", "model-f")],
                1000,
                3_600_000,
            ),
            event(AgentEventKind::RunResumed {
                from_step: 3,
                reason: "resuming from checkpoint at step 3".to_string(),
            }),
            event(AgentEventKind::StaleRunRecovered {
                previous_owner_pid: Some(4242),
                detail: "owner process 4242 is dead (recorded start None); \
                         the run was killed or crashed without a terminal state"
                    .to_string(),
            }),
            event(AgentEventKind::StaleRunRecovered {
                previous_owner_pid: Some(4242),
                detail: "workspace lock holder process 4242 for run `run-open` \
                         is dead; the run was killed or crashed without a \
                         terminal state"
                    .to_string(),
            }),
            estimate(Some(0), "offline mock makes no Router calls"),
            estimate(
                Some(0),
                "every model this run will use is free via the Router",
            ),
            estimate(
                None,
                "the Router publishes no per-model pricing, so the cost of paid models cannot be estimated",
            ),
            estimate(
                None,
                "role `code` has no mapped model; its cost is unknown",
            ),
        ]
        .iter()
        .map(|event| event.to_json_line())
        .collect();
        std::fs::write(events_path(&root, "run-open"), lines.join("\n") + "\n").unwrap();
        let (events, skipped) = read_events(&root, "run-open").unwrap();
        assert_eq!(events.len(), 10, "only the stated openings bind");
        assert_eq!(skipped, 18, "the impossible shapes are skipped and counted");
        // The writer side refuses the same shapes: an
        // append the loader would skip is never persisted.
        append_event(
            &root,
            "run-open",
            &started("do it", "banana", good_models.clone(), 50, 900_000),
        );
        append_event(
            &root,
            "run-open",
            &estimate(Some(1), "offline mock makes no Router calls"),
        );
        let (events, skipped) = read_events(&root, "run-open").unwrap();
        assert_eq!(events.len(), 10);
        assert_eq!(skipped, 18);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn run_terminal_event_must_state_an_ending_its_writer_made() {
        // ADR-546: the run-terminal twin of ADR-542.
        // The opening events now state openings their
        // writers made, but the terminal events beside
        // them were judged nowhere, so a crafted log
        // stating a run finished `banana`, or finished
        // ok beside an error and a transport failure
        // category, or cancelled under a complete stop
        // reason with a resume as its next action read
        // clean and the replay certified an ending no
        // writer made. The writers stamp exactly the
        // finalized shape: a RunFinished status of
        // `ok`, `error`, `stagnation`,
        // `router_unreachable`, or `refused` (a
        // cancelled run ends as RunCancelled), an ok
        // ending with no error, kind, or failure
        // category, a failed ending stating both its
        // error and, when stated, its kind (a
        // stagnation ending states no kind), a budget kind exactly
        // when the stop reason is budget-exhausted,
        // files stated once each and none blank, and
        // a next-action detail stated or, in old logs,
        // omitted; a RunCancelled ending under the
        // cancelled stop reason, no category or the
        // cancelled one, and inspect as its next
        // action. The old-log shapes (an ok ending
        // under the other stop reason with no detail,
        // a cancellation with no category) bind as
        // before; the counters and cost are not
        // re-derived, and cross-record agreement
        // between a plan step and its run record stays
        // unjudged.
        let root = temp_root("event-terminal");
        let event = |kind: AgentEventKind| AgentEvent::new("run-end", 1, 11, kind);
        #[allow(clippy::too_many_arguments)]
        let finished = |status: &str,
                        error: Option<&str>,
                        error_kind: Option<&str>,
                        stop_reason: StopReason,
                        budget_kind: Option<BudgetKind>,
                        failure_category: Option<FailureCategory>,
                        files: Vec<&str>,
                        detail: &str| {
            event(AgentEventKind::RunFinished {
                status: status.to_string(),
                steps: 1,
                patches: 0,
                verifications: 0,
                cost_micros: 0,
                duration_ms: 10,
                files_touched: files.iter().map(|file| file.to_string()).collect(),
                error: error.map(str::to_string),
                error_kind: error_kind.map(str::to_string),
                stop_reason,
                budget_kind,
                failure_category,
                // ADR-579: the fixture states the next
                // action its ending derives.
                next_action: if status == "ok" && !detail.is_empty() {
                    NextAction::NoneComplete
                } else {
                    NextAction::Inspect
                },
                next_action_detail: detail.to_string(),
                summary: None,
            })
        };
        let cancelled = |stop_reason: StopReason,
                         failure_category: Option<FailureCategory>,
                         next_action: NextAction,
                         detail: &str| {
            event(AgentEventKind::RunCancelled {
                steps: 1,
                cost_micros: 0,
                duration_ms: 10,
                stop_reason,
                failure_category,
                next_action,
                next_action_detail: detail.to_string(),
            })
        };
        let ok = |files: Vec<&str>, detail: &str| {
            finished(
                "ok",
                None,
                None,
                StopReason::Complete,
                None,
                None,
                files,
                detail,
            )
        };
        let failed = |error: Option<&str>, error_kind: Option<&str>| {
            finished(
                "error",
                error,
                error_kind,
                StopReason::Other,
                None,
                Some(FailureCategory::Unclassified),
                vec![],
                "inspect the error",
            )
        };
        // A crafted log, seeded line by line the way a
        // stranger checkout seeds it: nineteen shapes no
        // writer could leave beside ten stated ones.
        std::fs::create_dir_all(runs_dir(&root)).unwrap();
        let lines: Vec<String> = [
            finished(
                "banana",
                None,
                None,
                StopReason::Other,
                None,
                None,
                vec![],
                "inspect",
            ),
            finished(
                "cancelled",
                Some("run cancelled"),
                Some("cancelled"),
                StopReason::Cancelled,
                None,
                Some(FailureCategory::Cancelled),
                vec![],
                "inspect",
            ),
            finished(
                "running",
                None,
                None,
                StopReason::Other,
                None,
                None,
                vec![],
                "inspect",
            ),
            finished(
                "ok",
                Some("it failed"),
                Some("error"),
                StopReason::Complete,
                None,
                None,
                vec![],
                "inspect",
            ),
            finished(
                "ok",
                None,
                Some("error"),
                StopReason::Complete,
                None,
                None,
                vec![],
                "inspect",
            ),
            finished(
                "ok",
                None,
                None,
                StopReason::Complete,
                None,
                Some(FailureCategory::Transport),
                vec![],
                "inspect",
            ),
            failed(None, Some("error")),
            failed(Some(" "), Some("error")),
            failed(Some("it failed"), Some(" ")),
            finished(
                "error",
                Some("cap hit"),
                Some("cost_cap_exceeded"),
                StopReason::Other,
                Some(BudgetKind::Cost),
                Some(FailureCategory::Budget),
                vec![],
                "raise the cap",
            ),
            finished(
                "error",
                Some("cap hit"),
                Some("cost_cap_exceeded"),
                StopReason::BudgetExhausted,
                None,
                Some(FailureCategory::Budget),
                vec![],
                "raise the cap",
            ),
            ok(vec!["a.rs", "a.rs"], "run complete"),
            ok(vec![" "], "run complete"),
            ok(vec![], " "),
            cancelled(StopReason::Complete, None, NextAction::Inspect, "inspect"),
            cancelled(StopReason::Other, None, NextAction::Inspect, "inspect"),
            cancelled(
                StopReason::Cancelled,
                Some(FailureCategory::Transport),
                NextAction::Inspect,
                "inspect",
            ),
            cancelled(
                StopReason::Cancelled,
                Some(FailureCategory::Cancelled),
                NextAction::Resume,
                "resume it",
            ),
            cancelled(
                StopReason::Cancelled,
                Some(FailureCategory::Cancelled),
                NextAction::Inspect,
                " ",
            ),
            ok(vec!["a.rs"], "run complete"),
            finished("ok", None, None, StopReason::Other, None, None, vec![], ""),
            failed(Some("it failed"), Some("error")),
            finished(
                "stagnation",
                Some("stagnation detected"),
                None,
                StopReason::Other,
                None,
                Some(FailureCategory::StagnationIdentical),
                vec![],
                "inspect the stagnation",
            ),
            finished(
                "error",
                Some("cap hit"),
                Some("cost_cap_exceeded"),
                StopReason::BudgetExhausted,
                Some(BudgetKind::Cost),
                Some(FailureCategory::Budget),
                vec![],
                "raise the cap",
            ),
            finished(
                "stagnation",
                Some("gate kept failing"),
                None,
                StopReason::VerificationFailed,
                None,
                Some(FailureCategory::GatePressure),
                vec!["a.rs"],
                "fix the task",
            ),
            finished(
                "refused",
                Some("unknown model"),
                Some("unknown_model"),
                StopReason::Other,
                None,
                Some(FailureCategory::Unclassified),
                vec![],
                "inspect the error",
            ),
            finished(
                "router_unreachable",
                Some("router did not answer"),
                Some("router_unreachable"),
                StopReason::UpstreamUnavailable,
                None,
                Some(FailureCategory::Transport),
                vec![],
                "resume later",
            ),
            cancelled(
                StopReason::Cancelled,
                Some(FailureCategory::Cancelled),
                NextAction::Inspect,
                "inspect the cancellation",
            ),
            cancelled(StopReason::Cancelled, None, NextAction::Inspect, ""),
        ]
        .iter()
        .map(|event| event.to_json_line())
        .collect();
        std::fs::write(events_path(&root, "run-end"), lines.join("\n") + "\n").unwrap();
        let (events, skipped) = read_events(&root, "run-end").unwrap();
        assert_eq!(events.len(), 10, "only the stated endings bind");
        assert_eq!(skipped, 19, "the impossible shapes are skipped and counted");
        // The writer side refuses the same shapes: an
        // append the loader would skip is never persisted.
        append_event(&root, "run-end", &ok(vec!["a.rs", "a.rs"], "run complete"));
        append_event(
            &root,
            "run-end",
            &cancelled(StopReason::Complete, None, NextAction::Inspect, "inspect"),
        );
        let (events, skipped) = read_events(&root, "run-end").unwrap();
        assert_eq!(events.len(), 10);
        assert_eq!(skipped, 19);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn run_terminal_event_must_state_an_error_kind_its_ending_stamped() {
        // ADR-574: the terminal-event kind vocabulary
        // ADR-546 and ADR-571 named as their residual.
        // The terminal boundary judged a stated kind's
        // shape, never the ending it names: a crafted
        // log stating stagnation beside a cost-cap
        // kind, an error beside an invented kind, a
        // refusal beside the generic kind, and a
        // cost-cap kind beside a scope stop read
        // clean, and the replay certified two endings
        // at once. The writer shape is the record's
        // (ADR-571): finalize stamps the kind the
        // typed ending proves beside the stop it
        // proves, stagnation stamps no kind, and an
        // absent kind (old logs, the plain refusal)
        // binds as before; a stated kind beside the
        // other stop reason is the pre-ADR-061 shape
        // whose stop the log never stated.
        let root = temp_root("event-terminal-kind");
        let finished = |status: &str,
                        error_kind: Option<&str>,
                        stop_reason: StopReason,
                        budget_kind: Option<BudgetKind>| {
            AgentEvent::new(
                "run-end-kind",
                1,
                11,
                AgentEventKind::RunFinished {
                    status: status.to_string(),
                    steps: 1,
                    patches: 0,
                    verifications: 0,
                    cost_micros: 0,
                    duration_ms: 10,
                    files_touched: Vec::new(),
                    error: Some("ended".to_string()),
                    error_kind: error_kind.map(str::to_string),
                    stop_reason,
                    budget_kind,
                    failure_category: None,
                    next_action: NextAction::Inspect,
                    next_action_detail: "inspect".to_string(),
                    summary: None,
                },
            )
        };
        let mut lines: Vec<String> = Vec::new();
        // Impossible endings: a kind outside its
        // status vocabulary.
        for (status, kind) in [
            ("stagnation", "cost_cap_exceeded"),
            ("stagnation", "error"),
            ("router_unreachable", "error"),
            ("router_unreachable", "cancelled"),
            ("error", "banana"),
            ("error", "gate_failed"),
            ("error", "router_unreachable"),
            ("error", "unknown_model"),
            ("error", "caller_step_failed"),
            ("error", "empty_task"),
            ("refused", "error"),
            ("refused", "cancelled"),
            ("refused", "banana"),
            ("refused", "empty_task"),
        ] {
            lines.push(finished(status, Some(kind), StopReason::Other, None).to_json_line());
        }
        // Impossible endings: a kind beside a stop
        // that ending never proves.
        for (kind, stop, budget) in [
            ("cost_cap_exceeded", StopReason::ScopeDenied, None),
            (
                "cost_cap_exceeded",
                StopReason::BudgetExhausted,
                Some(BudgetKind::Deadline),
            ),
            (
                "deadline_exceeded",
                StopReason::BudgetExhausted,
                Some(BudgetKind::Steps),
            ),
            ("scope_denied", StopReason::VerificationFailed, None),
            ("cancelled", StopReason::VerificationFailed, None),
            ("role_external", StopReason::ScopeDenied, None),
            ("error", StopReason::Cancelled, None),
            ("error", StopReason::ScopeDenied, None),
            ("error", StopReason::Complete, None),
            ("error", StopReason::BudgetExhausted, Some(BudgetKind::Cost)),
        ] {
            lines.push(finished("error", Some(kind), stop, budget).to_json_line());
        }
        for (status, kind, stop) in [
            ("refused", "unknown_model", StopReason::UpstreamUnavailable),
            (
                "refused",
                "local_unavailable",
                StopReason::VerificationFailed,
            ),
            (
                "refused",
                "invalid_router_endpoint",
                StopReason::UpstreamUnavailable,
            ),
            (
                "router_unreachable",
                "router_unreachable",
                StopReason::VerificationFailed,
            ),
        ] {
            lines.push(finished(status, Some(kind), stop, None).to_json_line());
        }
        let refused = lines.len();
        // Stated histories bind: every kind beside
        // the stop it proves, a stated kind beside
        // the other stop (the pre-ADR-061 shape), and
        // the absent kind old logs state.
        for (kind, stop, budget) in [
            (
                "cost_cap_exceeded",
                StopReason::BudgetExhausted,
                Some(BudgetKind::Cost),
            ),
            (
                "deadline_exceeded",
                StopReason::BudgetExhausted,
                Some(BudgetKind::Deadline),
            ),
            ("scope_denied", StopReason::ScopeDenied, None),
            ("cancelled", StopReason::Cancelled, None),
            ("role_external", StopReason::Other, None),
            ("error", StopReason::VerificationFailed, None),
            ("error", StopReason::UpstreamUnavailable, None),
            (
                "error",
                StopReason::BudgetExhausted,
                Some(BudgetKind::Steps),
            ),
            ("error", StopReason::Other, None),
            ("cost_cap_exceeded", StopReason::Other, None),
            ("scope_denied", StopReason::Other, None),
        ] {
            lines.push(finished("error", Some(kind), stop, budget).to_json_line());
        }
        for (status, kind, stop) in [
            (
                "refused",
                Some("invalid_router_endpoint"),
                StopReason::Other,
            ),
            ("refused", Some("invalid_models_timeout"), StopReason::Other),
            ("refused", Some("unknown_model"), StopReason::Other),
            (
                "refused",
                Some("local_unavailable"),
                StopReason::UpstreamUnavailable,
            ),
            (
                "router_unreachable",
                Some("router_unreachable"),
                StopReason::UpstreamUnavailable,
            ),
            ("stagnation", None, StopReason::VerificationFailed),
            ("error", None, StopReason::Other),
            ("refused", None, StopReason::Other),
            ("router_unreachable", None, StopReason::Other),
        ] {
            lines.push(finished(status, kind, stop, None).to_json_line());
        }
        let bound = lines.len() - refused;
        std::fs::create_dir_all(runs_dir(&root)).unwrap();
        std::fs::write(events_path(&root, "run-end-kind"), lines.join("\n") + "\n").unwrap();
        let (events, skipped) = read_events(&root, "run-end-kind").unwrap();
        assert_eq!(events.len(), bound, "only the stated endings bind");
        assert_eq!(
            skipped, refused,
            "the impossible kinds are skipped and counted"
        );
        // The writer side refuses the same shape: an
        // append the loader would skip is never persisted.
        append_event(
            &root,
            "run-end-kind",
            &finished(
                "stagnation",
                Some("cost_cap_exceeded"),
                StopReason::Other,
                None,
            ),
        );
        let (events, skipped) = read_events(&root, "run-end-kind").unwrap();
        assert_eq!(events.len(), bound);
        assert_eq!(skipped, refused);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn event_envelope_must_state_the_step_its_writer_stamped() {
        // ADR-575: the envelope step no boundary judged.
        // Every kind judge read the payload, never the
        // envelope step beside it, so a crafted log
        // stating a run opening at step seven, a plan
        // step at step zero or fifty-one, a terminal
        // event whose envelope disagrees with its own
        // step count, and a receipt enveloped at
        // another slice read clean, and the replay
        // certified two step stories at once. The
        // writers stamp exactly one envelope shape per
        // family: the run layer's opening emit (started,
        // resumed, stale recovery, estimate, and the
        // gate baseline both emitters state before the
        // first step) at step zero, a plan start at
        // zero and each plan step, outcome, finish, and
        // cancellation at its 1-based index inside the
        // fifty-step cap (a done finish at its done
        // count, a failed finish one past it, at the
        // step that failed), a terminal event at the
        // step count it states, and a slice receipt at
        // the step it receipts. Planner and engine
        // events state segment-local counters no
        // single-event boundary re-derives, and bind
        // as before.
        let root = temp_root("event-envelope-step");
        let event =
            |step: u32, kind: AgentEventKind| AgentEvent::new("run-envelope", step, 11, kind);
        let started = |step: u32| {
            event(
                step,
                AgentEventKind::RunStarted {
                    task: "do it".to_string(),
                    mode: "code".to_string(),
                    models: Default::default(),
                    max_steps: 10,
                    max_cost_micros: 0,
                    run_timeout_ms: 60_000,
                },
            )
        };
        let baseline = |step: u32| {
            event(
                step,
                AgentEventKind::GateBaseline {
                    source: "skipped".to_string(),
                    commands: Vec::new(),
                    failing_tests: Vec::new(),
                    failing_test_fingerprints: Default::default(),
                    check_signature: None,
                    test_signature: None,
                    duration_ms: 0,
                    fingerprint: String::new(),
                    detail: "baseline skipped: chat mode".to_string(),
                },
            )
        };
        let plan_started = |step: u32| {
            event(
                step,
                AgentEventKind::PlanStarted {
                    plan_id: "run-envelope".to_string(),
                    steps: 3,
                },
            )
        };
        let plan_step = |step: u32| {
            event(
                step,
                AgentEventKind::PlanStepStarted {
                    step_id: "s1".to_string(),
                    role: "code".to_string(),
                },
            )
        };
        let plan_finished = |step: u32, status: &str, steps_done: u32| {
            event(
                step,
                AgentEventKind::PlanFinished {
                    status: status.to_string(),
                    steps_done,
                    cost_micros: 0,
                    files_touched: Vec::new(),
                },
            )
        };
        let finished = |step: u32, steps: u32| {
            event(
                step,
                AgentEventKind::RunFinished {
                    status: "ok".to_string(),
                    steps,
                    patches: 0,
                    verifications: 0,
                    cost_micros: 0,
                    duration_ms: 10,
                    files_touched: Vec::new(),
                    error: None,
                    error_kind: None,
                    stop_reason: StopReason::Complete,
                    budget_kind: None,
                    failure_category: None,
                    next_action: NextAction::NoneComplete,
                    next_action_detail: "run finished".to_string(),
                    summary: None,
                },
            )
        };
        let cancelled = |step: u32, steps: u32| {
            event(
                step,
                AgentEventKind::RunCancelled {
                    steps,
                    cost_micros: 0,
                    duration_ms: 10,
                    stop_reason: StopReason::Cancelled,
                    failure_category: Some(FailureCategory::Cancelled),
                    next_action: NextAction::Inspect,
                    next_action_detail: "inspect".to_string(),
                },
            )
        };
        let receipt = |step: u32, receipt_step: u32| {
            event(
                step,
                AgentEventKind::SliceReceipt {
                    receipt: SliceReceipt {
                        step: receipt_step,
                        action: "done".to_string(),
                        outcome: "done_verified".to_string(),
                        models: vec!["coder".to_string()],
                        calls: 1,
                        failed_calls: 0,
                        prompt_bytes: 1_000,
                        completion_bytes: 50,
                        boss_calls: 0,
                        boss_prompt_bytes: 0,
                        boss_completion_bytes: 0,
                        coder_calls: 1,
                        coder_prompt_bytes: 1_000,
                        coder_completion_bytes: 50,
                        latency_ms_total: 10,
                        latency_ms_max: 10,
                        patches: 0,
                        gate_command: None,
                        gate_passed: None,
                        gate_tree: None,
                        cost_state: CostState::Unknown,
                        measured_cost_micros: None,
                        priced_calls: 0,
                        unknown_cost_calls: 1,
                        quota_signals: Vec::new(),
                        detail: String::new(),
                    },
                },
            )
        };
        // A crafted log, seeded line by line the way a
        // stranger checkout seeds it: seventeen envelope
        // shapes no writer could leave beside fifteen
        // stated ones (ADR-580: the stale recovery at
        // the cancel writer's step is a stated one).
        let impossible = [
            started(7),
            event(
                1,
                AgentEventKind::RunResumed {
                    from_step: 3,
                    reason: "resuming from checkpoint at step 3".to_string(),
                },
            ),
            event(
                1,
                AgentEventKind::CostEstimate {
                    estimated_cost_micros: Some(0),
                    basis: "offline mock makes no Router calls".to_string(),
                },
            ),
            baseline(1),
            plan_started(1),
            plan_step(0),
            plan_step(51),
            event(
                0,
                AgentEventKind::PlanStepNeedsCaller {
                    step_id: "s1".to_string(),
                    role: "code".to_string(),
                    task: "do it".to_string(),
                },
            ),
            event(
                51,
                AgentEventKind::PlanStepFinished {
                    step_id: "s1".to_string(),
                    role: "code".to_string(),
                    status: "done".to_string(),
                    run_id: None,
                    cost_micros: 0,
                },
            ),
            event(
                0,
                AgentEventKind::PlanStepOutcome {
                    step_id: "s1".to_string(),
                    status: "ok".to_string(),
                    summary: None,
                },
            ),
            plan_finished(2, "done", 3),
            plan_finished(3, "failed", 3),
            plan_finished(0, "failed", 0),
            event(
                0,
                AgentEventKind::PlanCancelled {
                    reason: "operator stopped".to_string(),
                },
            ),
            finished(7, 3),
            cancelled(0, 2),
            receipt(9, 1),
        ];
        let stated = [
            started(0),
            event(
                0,
                AgentEventKind::RunResumed {
                    from_step: 3,
                    reason: "resuming from checkpoint at step 3".to_string(),
                },
            ),
            event(
                2,
                AgentEventKind::StaleRunRecovered {
                    previous_owner_pid: Some(42),
                    detail: "cancel finalized a stale run: owner process 42 \
                             is dead (recorded start None); the run was \
                             killed or crashed without a terminal state"
                        .to_string(),
                },
            ),
            baseline(0),
            plan_started(0),
            plan_step(1),
            plan_step(50),
            plan_finished(3, "done", 3),
            plan_finished(1, "failed", 0),
            plan_finished(50, "failed", 49),
            event(
                3,
                AgentEventKind::PlanCancelled {
                    reason: "operator stopped".to_string(),
                },
            ),
            finished(0, 0),
            finished(3, 3),
            cancelled(2, 2),
            receipt(1, 1),
        ];
        std::fs::create_dir_all(runs_dir(&root)).unwrap();
        let lines: Vec<String> = impossible
            .iter()
            .chain(stated.iter())
            .map(|event| event.to_json_line())
            .collect();
        std::fs::write(events_path(&root, "run-envelope"), lines.join("\n") + "\n").unwrap();
        let (events, skipped) = read_events(&root, "run-envelope").unwrap();
        assert_eq!(events.len(), 15, "only the stated envelopes bind");
        assert_eq!(
            skipped, 17,
            "the impossible envelopes are skipped and counted"
        );
        // The writer side refuses the same shapes: an
        // append the loader would skip is never persisted.
        append_event(&root, "run-envelope", &started(7));
        append_event(&root, "run-envelope", &receipt(9, 1));
        let (events, skipped) = read_events(&root, "run-envelope").unwrap();
        assert_eq!(events.len(), 15);
        assert_eq!(skipped, 17);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn control_event_must_state_a_control_its_writer_took() {
        // ADR-547: the control-signal twin of ADR-546.
        // The terminal events now state endings their
        // writers made, but the control events beside
        // them were judged nowhere, so a crafted log
        // stating a scope denial for a read tool no
        // writer denies, a deadline warning with more
        // time left than any run may hold, an
        // orientation forcing for no role and no model,
        // and a deadline sizing under no detail read
        // clean and the digest counted scope denials
        // and deadline warnings no writer took. The
        // writers stamp exactly the control shape:
        // `check_scope` denies only the patch and
        // verify tools, under the exact reason naming
        // the acting role and the scope flag that
        // refused it; a deadline warning states the
        // reserve trip inside a run timeout of at most
        // 3600000 ms; an orientation forcing names its
        // role and the model it forced under a stated
        // detail; a deadline sizing names its role
        // under a stated detail. A stated
        // non-canonical role name and a padded model
        // id stated verbatim bind as before, exactly
        // as in ADR-520; the checkpoint head states a
        // session fact (a legacy id-0 root included)
        // no boundary here re-derives.
        let root = temp_root("event-control");
        let event = |kind: AgentEventKind| AgentEvent::new("run-ctl", 1, 11, kind);
        let scope = |role: &str, tool: &str, reason: String| {
            event(AgentEventKind::ScopeDenied {
                role: role.to_string(),
                tool: tool.to_string(),
                reason,
            })
        };
        let patch_reason = |role: &str| {
            format!("role `{role}` has patch=false in its tool scope (read-only role)")
        };
        let verify_reason = |role: &str| {
            format!("role `{role}` has verify=false in its tool scope (no shell commands)")
        };
        let forced = |role: &str, model: &str, detail: &str| {
            event(AgentEventKind::OrientationForced {
                role: role.to_string(),
                model: model.to_string(),
                detail: detail.to_string(),
            })
        };
        let sizing = |role: &str, detail: &str| {
            event(AgentEventKind::DeadlineSizing {
                role: role.to_string(),
                detail: detail.to_string(),
            })
        };
        // A crafted log, seeded line by line the way a
        // stranger checkout seeds it: thirteen shapes
        // no writer could leave beside ten stated ones.
        std::fs::create_dir_all(runs_dir(&root)).unwrap();
        let lines: Vec<String> = [
            scope(" ", "patch", patch_reason(" ")),
            scope(" code ", "patch", patch_reason(" code ")),
            scope(
                "code",
                "read",
                "role `code` may not use tool `read`".to_string(),
            ),
            scope("code", "patch", verify_reason("code")),
            scope("code", "verify", "denied because reasons".to_string()),
            event(AgentEventKind::DeadlineWarning {
                remaining_ms: 3_600_001,
            }),
            forced(" ", "model-a", "orientation denied"),
            forced(" boss ", "model-a", "orientation denied"),
            forced("boss", " ", "orientation denied"),
            forced("boss", "model-a", " "),
            sizing(" ", "not starting call"),
            sizing(" code ", "not starting call"),
            sizing("code", " "),
            scope("code", "patch", patch_reason("code")),
            scope("judge", "verify", verify_reason("judge")),
            scope("banana", "patch", patch_reason("banana")),
            event(AgentEventKind::DeadlineWarning { remaining_ms: 0 }),
            event(AgentEventKind::DeadlineWarning {
                remaining_ms: 3_600_000,
            }),
            event(AgentEventKind::DeadlineWarning { remaining_ms: 1000 }),
            forced(
                "boss",
                "model-a",
                "duplicate graph query loop; plan required",
            ),
            forced("code", " model-b ", "orientation denied; patch required"),
            sizing(
                "code",
                "not starting call: remaining 1000 ms cannot cover the reserve",
            ),
            sizing("banana", "slice budget halved for this step"),
        ]
        .iter()
        .map(|event| event.to_json_line())
        .collect();
        std::fs::write(events_path(&root, "run-ctl"), lines.join("\n") + "\n").unwrap();
        let (events, skipped) = read_events(&root, "run-ctl").unwrap();
        assert_eq!(events.len(), 10, "only the stated controls bind");
        assert_eq!(skipped, 13, "the impossible shapes are skipped and counted");
        // The writer side refuses the same shapes: an
        // append the loader would skip is never persisted.
        append_event(
            &root,
            "run-ctl",
            &scope(
                "code",
                "read",
                "role `code` may not use tool `read`".to_string(),
            ),
        );
        append_event(
            &root,
            "run-ctl",
            &event(AgentEventKind::DeadlineWarning {
                remaining_ms: 3_600_001,
            }),
        );
        let (events, skipped) = read_events(&root, "run-ctl").unwrap();
        assert_eq!(events.len(), 10);
        assert_eq!(skipped, 13);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn declared_event_must_state_a_declaration_its_writer_made() {
        // ADR-548: the declared-structure twin of
        // ADR-547. The control events now state
        // controls their writers took, but the
        // declaration events beside them were judged
        // nowhere, so a crafted log stating a recipe
        // attached from no source, a slice spec
        // retrying forever under a wire contract no
        // registry stamps, an atomic step over one
        // file in an invented phase, a parallel step
        // declared over one group, and a graph source
        // no writer stamps read clean and the digest
        // counted declared slice specs no writer
        // declared. The writers stamp exactly the
        // validated declaration shape: a recipe slug
        // from `builtin` or a top-level
        // `.ai/recipes/*.md` file, a slice spec whose
        // declared check is the trimmed bounded
        // command, whose retry is one of the four
        // policies (standard when undeclared), and
        // whose wire and termination refs are the
        // three registry shapes and the standing
        // contract, an atomic step over 2..=6 stated
        // files once each under a defined symbol in
        // one of its four phases, a parallel step in
        // one of its four phases over singleton
        // groups stated once each (2..=4 groups once
        // declared, at most 4 beside a serial
        // refusal), and a graph source of `text`,
        // `rust-analyzer`, or `rust-analyzer-cache`
        // under a stated note. The graph edge count
        // in the note and cross-record agreement
        // between a plan step and its run record stay
        // unjudged.
        let root = temp_root("event-declared");
        let event = |kind: AgentEventKind| AgentEvent::new("run-decl", 1, 11, kind);
        let recipe = |name: &str, source: &str| {
            event(AgentEventKind::RecipeAttached {
                name: name.to_string(),
                source: source.to_string(),
            })
        };
        let spec = |success_check: String,
                    success_declared: bool,
                    retry: &str,
                    declared: bool,
                    wire_ref: &str,
                    termination_ref: &str| {
            event(AgentEventKind::SliceSpecDeclared {
                success_check,
                success_declared,
                retry: retry.to_string(),
                declared,
                wire_ref: wire_ref.to_string(),
                termination_ref: termination_ref.to_string(),
            })
        };
        let good_spec = |retry: &str, declared: bool| {
            spec(
                "cargo test slug".to_string(),
                true,
                retry,
                declared,
                "adr141:measured:omit-temperature:reasoning_content",
                "adr140:protocol-termination",
            )
        };
        let atomic = |symbol: &str, phase: &str, files: Vec<&str>, detail: &str| {
            event(AgentEventKind::AtomicStep {
                symbol: symbol.to_string(),
                phase: phase.to_string(),
                files: files.iter().map(|file| file.to_string()).collect(),
                detail: detail.to_string(),
            })
        };
        let parallel = |phase: &str, groups: Vec<Vec<&str>>, detail: &str| {
            event(AgentEventKind::ParallelStep {
                phase: phase.to_string(),
                groups: groups
                    .iter()
                    .map(|group| group.iter().map(|file| file.to_string()).collect())
                    .collect(),
                detail: detail.to_string(),
            })
        };
        let graph = |source: &str, note: &str| {
            event(AgentEventKind::GraphSource {
                source: source.to_string(),
                note: note.to_string(),
            })
        };
        let two = vec!["src/a.rs", "src/b.rs"];
        // A crafted log, seeded line by line the way a
        // stranger checkout seeds it: thirty shapes no
        // writer could leave beside sixteen stated
        // ones.
        std::fs::create_dir_all(runs_dir(&root)).unwrap();
        let lines: Vec<String> = [
            recipe(" ", "builtin"),
            recipe("Bad_Name", "builtin"),
            recipe("-fix-test", "builtin"),
            recipe("fix-test", " "),
            recipe("fix-test", ".ai/recipes/fix-test.txt"),
            recipe("fix-test", ".ai/recipes/nested/fix-test.md"),
            spec(
                " ".to_string(),
                true,
                "standard",
                true,
                "adr141:unmeasured:temperature-0.2",
                "adr140:protocol-termination",
            ),
            spec(
                " cargo test ".to_string(),
                true,
                "standard",
                true,
                "adr141:unmeasured:temperature-0.2",
                "adr140:protocol-termination",
            ),
            spec(
                "x".repeat(513),
                true,
                "standard",
                true,
                "adr141:unmeasured:temperature-0.2",
                "adr140:protocol-termination",
            ),
            good_spec("forever", true),
            good_spec("persist", false),
            spec(
                "cargo test".to_string(),
                true,
                "standard",
                true,
                "adr141:measured:temperature-0.2",
                "adr140:protocol-termination",
            ),
            spec(
                "cargo test".to_string(),
                true,
                "standard",
                true,
                "adr141:unmeasured:temperature-0.2",
                "none",
            ),
            atomic(" ", "declared", two.clone(), "caps raised"),
            atomic("foo-bar", "declared", two.clone(), "caps raised"),
            atomic("Shape", "banana", two.clone(), "caps raised"),
            atomic("Shape", "declared", vec!["src/a.rs"], "caps raised"),
            atomic(
                "Shape",
                "declared",
                vec![
                    "src/a.rs", "src/b.rs", "src/c.rs", "src/d.rs", "src/e.rs", "src/f.rs",
                    "src/g.rs",
                ],
                "caps raised",
            ),
            atomic(
                "Shape",
                "declared",
                vec!["src/a.rs", "src/a.rs"],
                "caps raised",
            ),
            atomic("Shape", "declared", vec!["src/a.rs", " "], "caps raised"),
            atomic("Shape", "declared", two.clone(), " "),
            parallel(
                "banana",
                vec![vec!["src/a.rs"], vec!["src/b.rs"]],
                "graph verified",
            ),
            parallel("declared", vec![vec!["src/a.rs"]], "graph verified"),
            parallel(
                "completed",
                vec![
                    vec!["src/a.rs"],
                    vec!["src/b.rs"],
                    vec!["src/c.rs"],
                    vec!["src/d.rs"],
                    vec!["src/e.rs"],
                ],
                "batch drained",
            ),
            parallel(
                "declared",
                vec![vec!["src/a.rs", "src/b.rs"], vec!["src/c.rs"]],
                "graph verified",
            ),
            parallel(
                "declared",
                vec![vec!["src/a.rs"], vec!["src/a.rs"]],
                "graph verified",
            ),
            parallel("serial", vec![vec![" "]], "parallel mark refused"),
            parallel("declared", vec![vec!["src/a.rs"], vec!["src/b.rs"]], " "),
            graph("banana", "edges carry the plan"),
            graph("text", " "),
            recipe("add-cli-command", "builtin"),
            recipe("fix-failing-test", ".ai/recipes/my-fix.md"),
            spec(
                "cargo check".to_string(),
                false,
                "standard",
                false,
                "adr141:unmeasured:temperature-0.2",
                "adr140:protocol-termination",
            ),
            good_spec("escalate_early", true),
            spec(
                "cargo test".to_string(),
                true,
                "standard",
                false,
                "adr141:unmeasured:temperature-0.2:reasoning_content",
                "adr140:protocol-termination",
            ),
            atomic(
                "Shape",
                "declared",
                two.clone(),
                "caps raised for this step only",
            ),
            atomic(
                "Shape",
                "rolled_back",
                vec![
                    "src/a.rs", "src/b.rs", "src/c.rs", "src/d.rs", "src/e.rs", "src/f.rs",
                ],
                "restored 6 file(s) to the pre-step snapshot",
            ),
            atomic(
                "Shape",
                "debug_round",
                two.clone(),
                "gate failed after the full atomic set was attempted",
            ),
            parallel(
                "declared",
                vec![vec!["src/a.rs"], vec!["src/b.rs"]],
                "graph verified 2 disjoint target file(s)",
            ),
            parallel(
                "serial",
                vec![vec!["src/a.rs"]],
                "parallel mark refused by the graph; step stays serial",
            ),
            parallel(
                "serial",
                vec![],
                "parallel mark refused by the graph; step stays serial",
            ),
            parallel(
                "completed",
                vec![
                    vec!["src/a.rs"],
                    vec!["src/b.rs"],
                    vec!["src/c.rs"],
                    vec!["src/d.rs"],
                ],
                "4 group(s), 4 patch(es) queued serially",
            ),
            parallel(
                "partial_failure",
                vec![vec!["src/a.rs"], vec!["src/b.rs"]],
                "1 patch(es) from successful groups queued first",
            ),
            graph(
                "text",
                "rust-analyzer disabled by VIBE_RUST_ANALYZER_TIMEOUT_MS=0",
            ),
            graph("rust-analyzer", "12 resolved edges via SCIP"),
            graph(
                "rust-analyzer-cache",
                "12 resolved edges from fingerprint cache",
            ),
        ]
        .iter()
        .map(|event| event.to_json_line())
        .collect();
        std::fs::write(events_path(&root, "run-decl"), lines.join("\n") + "\n").unwrap();
        let (events, skipped) = read_events(&root, "run-decl").unwrap();
        assert_eq!(events.len(), 16, "only the stated declarations bind");
        assert_eq!(skipped, 30, "the impossible shapes are skipped and counted");
        // The writer side refuses the same shapes: an
        // append the loader would skip is never persisted.
        append_event(&root, "run-decl", &good_spec("forever", true));
        append_event(&root, "run-decl", &graph("banana", "edges carry the plan"));
        let (events, skipped) = read_events(&root, "run-decl").unwrap();
        assert_eq!(events.len(), 16);
        assert_eq!(skipped, 30);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn step_event_must_state_a_step_its_writer_took() {
        // ADR-549: the step-ending twin of ADR-548. The
        // declaration events now state declarations their
        // writers made, but the step events beside them
        // were judged nowhere beyond the started role
        // (ADR-533), so a crafted log stating a step
        // finished `banana` verified under a judge
        // rejection, a `done` verified beside that same
        // rejection or certified by a gate command with
        // no tree, an abort that verified, a verify that
        // failed beside the gate evidence only a pass
        // stamps, and a slice checkpoint restored over
        // no file (or refused over files it states)
        // read clean, and the sink checkpointed the run
        // record and minted the slice receipt from an
        // ending no writer made. The writers stamp
        // exactly the step shape: the action is the
        // engine's own label (`done`, `abort: …`,
        // `patch`/`rewrite` over a stated file,
        // `hashline` over a stated file and anchored
        // range, `verify` over a backticked command); a
        // judge rejection rides only an unverified
        // done/write ending and states its findings; an
        // abort never verifies; gate evidence rides
        // only a verified done or verify ending, a gate
        // command never without its tree, and a verify
        // ending's gate command is the command it ran;
        // and a checkpoint restore states 1..=16 files
        // once each under the exact restored detail, or
        // no files under the exact refusal detail (the
        // planner's rollback contract, or one of the
        // four incomplete-checkpoint reasons). The
        // envelope step and the gate tree's hash value
        // state measured facts no boundary here
        // re-derives.
        let root = temp_root("event-step");
        let event = |kind: AgentEventKind| AgentEvent::new("run-step", 1, 11, kind);
        let started = |action: &str| {
            event(AgentEventKind::StepStarted {
                action: action.to_string(),
                role: Some("code".to_string()),
            })
        };
        let finished = |action: &str,
                        verified: bool,
                        judge: Option<&str>,
                        gate_command: Option<&str>,
                        gate_tree: Option<&str>| {
            event(AgentEventKind::StepFinished {
                action: action.to_string(),
                verified,
                judge: judge.map(str::to_string),
                gate_command: gate_command.map(str::to_string),
                gate_tree: gate_tree.map(str::to_string),
            })
        };
        let restored = |files: Vec<String>, restored: bool, detail: &str| {
            event(AgentEventKind::SliceCheckpointRestored {
                files,
                restored,
                detail: detail.to_string(),
            })
        };
        let files = |names: &[&str]| {
            names
                .iter()
                .map(|name| name.to_string())
                .collect::<Vec<_>>()
        };
        let restored_detail =
            "files and transcript restored to slice-start for the escalated re-dispatch";
        let rollback_detail = "the planner holds its own rollback contract for the in-flight step";
        // A crafted log, seeded line by line the way a
        // stranger checkout seeds it: thirty-two shapes
        // no writer could leave beside twenty-five
        // stated ones.
        std::fs::create_dir_all(runs_dir(&root)).unwrap();
        let lines: Vec<String> = [
            started(""),
            started("banana"),
            started("patch "),
            started("verify cargo test"),
            started("hashline src/a.rs banana"),
            started("done "),
            finished("done", true, Some("judge rejected the diff"), None, None),
            finished("done", false, None, None, None),
            finished("done", false, Some(" "), None, None),
            finished("done", true, None, Some("cargo test"), None),
            finished("done", true, None, Some(" "), Some("0123456789abcdef0123456789abcdef01234567")),
            finished("done", true, None, None, Some(" ")),
            finished("abort: missing context", true, None, None, None),
            finished(
                "abort: missing context",
                false,
                Some("judge rejected the diff"),
                None,
                None,
            ),
            finished("abort: missing context", false, None, None, Some("0123456789abcdef0123456789abcdef01234567")),
            finished(
                "patch src/a.rs",
                true,
                Some("judge rejected the diff"),
                None,
                None,
            ),
            finished("patch src/a.rs", false, Some(" "), None, None),
            finished(
                "patch src/a.rs",
                true,
                None,
                Some("cargo test"),
                Some("0123456789abcdef0123456789abcdef01234567"),
            ),
            finished(
                "verify `cargo test`",
                false,
                None,
                Some("cargo test"),
                Some("0123456789abcdef0123456789abcdef01234567"),
            ),
            finished(
                "verify `cargo test`",
                true,
                None,
                Some("cargo check"),
                Some("0123456789abcdef0123456789abcdef01234567"),
            ),
            finished("verify `cargo test`", true, None, Some("cargo test"), None),
            finished(
                "verify `cargo test`",
                true,
                Some("judge rejected the diff"),
                None,
                None,
            ),
            finished("banana", true, None, None, None),
            restored(vec![], true, restored_detail),
            restored(files(&["src/a.rs", "src/a.rs"]), true, restored_detail),
            restored(files(&["src/a.rs"]), true, "restored stuff"),
            restored(
                (0..17).map(|index| format!("src/f{index}.rs")).collect(),
                true,
                restored_detail,
            ),
            restored(files(&["src/a.rs"]), false, rollback_detail),
            restored(vec![], false, "because reasons"),
            restored(vec![], false, "checkpoint incomplete: "),
            restored(
                vec![],
                false,
                "checkpoint incomplete: src/a.rs is 100 bytes, over the 262144-byte checkpoint file cap",
            ),
            restored(
                vec![],
                false,
                "checkpoint incomplete: src/a.rs is secret-looking",
            ),
            started("patch src/a.rs"),
            started("verify `cargo test`"),
            started("hashline src/a.rs 3#AB12-5#CD34"),
            started("done"),
            started("abort: missing context"),
            finished(
                "done",
                true,
                None,
                Some("cargo test"),
                Some("0123456789abcdef0123456789abcdef01234567"),
            ),
            finished("done", true, None, None, Some("0123456789abcdef0123456789abcdef01234567")),
            finished("done", true, None, None, None),
            finished(
                "done",
                false,
                Some("[test-weakening] src/a.rs removed a test"),
                None,
                None,
            ),
            finished("abort: missing context", false, None, None, None),
            finished("patch src/a.rs", true, None, None, None),
            finished(
                "patch src/a.rs",
                false,
                Some("[symbol-removal] src/a.rs removed `helper`"),
                None,
                None,
            ),
            finished("patch src/a.rs", false, None, None, None),
            finished("rewrite src/a.rs", true, None, None, None),
            finished(
                "hashline src/a.rs 3#AB12-5#CD34",
                false,
                Some("[test-weakening] src/a.rs removed a test"),
                None,
                None,
            ),
            finished(
                "verify `cargo test`",
                true,
                None,
                Some("cargo test"),
                Some("0123456789abcdef0123456789abcdef01234567"),
            ),
            finished("verify `cargo test`", false, None, None, None),
            finished("verify `cargo check`", true, None, None, None),
            restored(files(&["src/a.rs", "src/b.rs"]), true, restored_detail),
            restored(vec![], false, rollback_detail),
            restored(
                vec![],
                false,
                "checkpoint incomplete: src/.env is secret-looking; its before-image is withheld (ADR-042 denylist)",
            ),
            restored(
                vec![],
                false,
                "checkpoint incomplete: src/a.rs is 262145 bytes, over the 262144-byte checkpoint file cap",
            ),
            restored(
                vec![],
                false,
                "checkpoint incomplete: the unverified window touched more than 16 files",
            ),
            restored(
                vec![],
                false,
                "checkpoint incomplete: the unverified window's before-images exceed the 1048576-byte checkpoint cap",
            ),
            restored(
                (0..16).map(|index| format!("src/f{index}.rs")).collect(),
                true,
                restored_detail,
            ),
        ]
        .iter()
        .map(|event| event.to_json_line())
        .collect();
        std::fs::write(events_path(&root, "run-step"), lines.join("\n") + "\n").unwrap();
        let (events, skipped) = read_events(&root, "run-step").unwrap();
        assert_eq!(events.len(), 25, "only the stated steps bind");
        assert_eq!(skipped, 32, "the impossible shapes are skipped and counted");
        // The writer side refuses the same shapes: an
        // append the loader would skip is never persisted.
        append_event(
            &root,
            "run-step",
            &finished("banana", true, None, None, None),
        );
        append_event(&root, "run-step", &restored(vec![], true, restored_detail));
        let (events, skipped) = read_events(&root, "run-step").unwrap();
        assert_eq!(events.len(), 25);
        assert_eq!(skipped, 32);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn gate_tree_must_state_a_hash_its_writer_took() {
        // ADR-572: the gate-tree hash shape ADR-549
        // and ADR-569 named as their residual. The
        // step event and the slice receipt judged
        // where gate evidence rides, never the tree
        // it names: a crafted log stating a Done
        // certified by the tree `banana`, and a
        // receipt stating the same, read clean and
        // the digest certified gate evidence bound to
        // no tree at all. The writer shape:
        // `worktree_tree_hash` stamps `git
        // write-tree`'s output verbatim, a lowercase
        // hex object id of 40 characters (SHA-1
        // repositories) or 64 (SHA-256), or no tree
        // when the hash could not be taken.
        let root = temp_root("event-gate-tree");
        let sha1 = "0123456789abcdef0123456789abcdef01234567";
        let sha256 = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
        let step = |tree: Option<&str>| {
            AgentEvent::new(
                "run-tree",
                1,
                11,
                AgentEventKind::StepFinished {
                    action: "done".to_string(),
                    verified: true,
                    judge: None,
                    gate_command: tree.map(|_| "cargo test".to_string()),
                    gate_tree: tree.map(str::to_string),
                },
            )
        };
        let receipt = |tree: Option<&str>| {
            AgentEvent::new(
                "run-tree",
                1,
                11,
                AgentEventKind::SliceReceipt {
                    receipt: SliceReceipt {
                        step: 1,
                        action: "done".to_string(),
                        outcome: "done_verified".to_string(),
                        models: vec!["coder".to_string()],
                        calls: 1,
                        failed_calls: 0,
                        prompt_bytes: 1_000,
                        completion_bytes: 50,
                        boss_calls: 0,
                        boss_prompt_bytes: 0,
                        boss_completion_bytes: 0,
                        coder_calls: 0,
                        coder_prompt_bytes: 0,
                        coder_completion_bytes: 0,
                        latency_ms_total: 900,
                        latency_ms_max: 900,
                        patches: 0,
                        gate_command: tree.map(|_| "cargo test".to_string()),
                        gate_passed: tree.map(|_| true),
                        gate_tree: tree.map(str::to_string),
                        cost_state: CostState::Unknown,
                        measured_cost_micros: None,
                        priced_calls: 0,
                        unknown_cost_calls: 1,
                        quota_signals: Vec::new(),
                        detail: String::new(),
                    },
                },
            )
        };
        // A crafted log, seeded line by line the way a
        // stranger checkout seeds it: twenty shapes no
        // writer could leave beside six stated ones.
        let impossible = [
            "banana".to_string(),
            "treehash".to_string(),
            "a".repeat(39),
            "a".repeat(41),
            "a".repeat(63),
            "a".repeat(65),
            "A".repeat(40),
            format!("{}g", "a".repeat(39)),
            format!(" {sha1}"),
            format!("0x{}", "a".repeat(38)),
        ];
        std::fs::create_dir_all(runs_dir(&root)).unwrap();
        let mut lines: Vec<String> = Vec::new();
        for tree in &impossible {
            lines.push(step(Some(tree)).to_json_line());
            lines.push(receipt(Some(tree)).to_json_line());
        }
        for tree in [Some(sha1), Some(sha256), None] {
            lines.push(step(tree).to_json_line());
            lines.push(receipt(tree).to_json_line());
        }
        std::fs::write(events_path(&root, "run-tree"), lines.join("\n") + "\n").unwrap();
        let (events, skipped) = read_events(&root, "run-tree").unwrap();
        assert_eq!(events.len(), 6, "only the stated trees bind");
        assert_eq!(skipped, 20, "the impossible shapes are skipped and counted");
        // The writer side refuses the same shapes: an
        // append the loader would skip is never persisted.
        append_event(&root, "run-tree", &step(Some("banana")));
        append_event(&root, "run-tree", &receipt(Some("banana")));
        let (events, skipped) = read_events(&root, "run-tree").unwrap();
        assert_eq!(events.len(), 6);
        assert_eq!(skipped, 20);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn judgment_event_must_state_a_judgment_its_writer_made() {
        // ADR-550: the Boss-judgment twin of ADR-549.
        // The step events now state steps their writers
        // took, but the judgment events beside them
        // were judged nowhere, so a crafted log stating
        // a Finder dispatch over no question and forty-
        // one candidates verifying nine locations, and
        // a completion review accepting the task beside
        // a missing item (or rejecting it naming none
        // under no failure) read clean, and the digest
        // counted finder dispatches, verified locations,
        // and completion reviews no writer made. The
        // writers stamp exactly the judgment shape: a
        // Finder question is the trimmed one-line
        // question of at most 300 characters over
        // 1..=6 trimmed terms of 2..=64 characters
        // stated once each ignoring case, the sweep
        // states at most 40 candidates, verified plus
        // dropped never exceeds the 8 claimed locations
        // the reply contract allows (either may exceed
        // the candidate count: claims verify against
        // the workspace, not the sweep), and the detail
        // is one of the stamped outcomes (no candidates,
        // external role, call failure, malformed reply,
        // capped sweep, or the empty uncapped success),
        // the failure outcomes verifying and dropping
        // nothing; and a completion review states an
        // attempt from the first, an accept naming no
        // missing item under the exact judged-complete
        // detail, a rejection naming its missing items
        // under their capped detail, or a failed call
        // naming none under the call-failed detail,
        // every detail inside the 300-character cap
        // plus its truncation mark. The review attempt's
        // upper bound and the missing count's ceiling
        // (deterministic criteria ride beside the
        // Boss's list) state facts no boundary here
        // re-derives.
        let root = temp_root("event-judgment");
        let event = |kind: AgentEventKind| AgentEvent::new("run-judge", 1, 11, kind);
        let finder = |question: String,
                      terms: Vec<String>,
                      candidates: usize,
                      verified: usize,
                      dropped: usize,
                      detail: &str| {
            event(AgentEventKind::FinderDispatch {
                question,
                terms,
                candidates,
                verified,
                dropped,
                detail: detail.to_string(),
            })
        };
        let good_finder = |candidates: usize, verified: usize, dropped: usize, detail: &str| {
            finder(
                "where is the it_works test?".to_string(),
                vec!["it_works".to_string()],
                candidates,
                verified,
                dropped,
                detail,
            )
        };
        let review = |attempt: u32, complete: bool, missing_count: u32, detail: String| {
            event(AgentEventKind::CompletionReview {
                attempt,
                complete,
                missing_count,
                detail,
            })
        };
        // A crafted log, seeded line by line the way a
        // stranger checkout seeds it: thirty shapes no
        // writer could leave beside sixteen stated
        // ones.
        std::fs::create_dir_all(runs_dir(&root)).unwrap();
        let lines: Vec<String> = [
            finder(
                " ".to_string(),
                vec!["alpha".to_string()],
                0,
                0,
                0,
                "no candidates; no model call",
            ),
            finder(
                " where is it? ".to_string(),
                vec!["alpha".to_string()],
                0,
                0,
                0,
                "no candidates; no model call",
            ),
            finder(
                "x".repeat(301),
                vec!["alpha".to_string()],
                0,
                0,
                0,
                "no candidates; no model call",
            ),
            finder(
                "where\nis it?".to_string(),
                vec!["alpha".to_string()],
                0,
                0,
                0,
                "no candidates; no model call",
            ),
            finder(
                "where is it?".to_string(),
                vec![],
                0,
                0,
                0,
                "no candidates; no model call",
            ),
            finder(
                "where is it?".to_string(),
                (0..7).map(|index| format!("term{index}")).collect(),
                0,
                0,
                0,
                "no candidates; no model call",
            ),
            finder(
                "where is it?".to_string(),
                vec!["a".to_string()],
                0,
                0,
                0,
                "no candidates; no model call",
            ),
            finder(
                "where is it?".to_string(),
                vec!["x".repeat(65)],
                0,
                0,
                0,
                "no candidates; no model call",
            ),
            finder(
                "where is it?".to_string(),
                vec![" alpha ".to_string()],
                0,
                0,
                0,
                "no candidates; no model call",
            ),
            finder(
                "where is it?".to_string(),
                vec!["alpha".to_string(), "ALPHA".to_string()],
                0,
                0,
                0,
                "no candidates; no model call",
            ),
            finder(
                "where is it?".to_string(),
                vec!["al\npha".to_string()],
                0,
                0,
                0,
                "no candidates; no model call",
            ),
            good_finder(41, 0, 0, ""),
            good_finder(40, 9, 0, ""),
            good_finder(40, 5, 4, ""),
            good_finder(0, 0, 0, ""),
            good_finder(0, 0, 0, "finder role external; no model call"),
            good_finder(5, 0, 0, "banana"),
            good_finder(5, 1, 0, "no candidates; no model call"),
            good_finder(5, 1, 0, "finder role external; no model call"),
            good_finder(5, 0, 1, "finder call failed: router 503"),
            good_finder(5, 0, 0, "finder call failed: "),
            good_finder(5, 1, 0, "malformed finder reply: not bare JSON"),
            review(0, true, 0, "task judged complete".to_string()),
            review(1, true, 1, "task judged complete".to_string()),
            review(1, true, 0, "looks done".to_string()),
            review(1, false, 0, "missing stuff".to_string()),
            review(1, false, 0, "completion review call failed: ".to_string()),
            review(1, false, 2, " ".to_string()),
            review(1, false, 2, "x".repeat(302)),
            review(1, false, 2, "x".repeat(301)),
            good_finder(0, 0, 0, "no candidates; no model call"),
            good_finder(5, 0, 0, "finder role external; no model call"),
            good_finder(5, 0, 0, "finder call failed: router 503"),
            good_finder(5, 0, 0, "malformed finder reply: not bare JSON"),
            good_finder(40, 8, 0, ""),
            good_finder(3, 8, 0, ""),
            good_finder(10, 2, 3, "sweep capped; coverage partial"),
            good_finder(10, 0, 0, ""),
            finder(
                "x".repeat(300),
                (0..6).map(|index| format!("term{index}")).collect(),
                1,
                1,
                0,
                "",
            ),
            finder(
                "where is alpha or beta?".to_string(),
                vec!["alpha".to_string(), "beta".to_string()],
                2,
                0,
                2,
                "sweep capped; coverage partial",
            ),
            review(1, true, 0, "task judged complete".to_string()),
            review(2, false, 2, "main.rs missing; tests missing".to_string()),
            review(
                1,
                false,
                0,
                "completion review call failed: router unreachable".to_string(),
            ),
            review(3, false, 1, format!("{}…", "x".repeat(300))),
            review(1, false, 21, "many items".to_string()),
            review(9, false, 1, "still missing".to_string()),
        ]
        .iter()
        .map(|event| event.to_json_line())
        .collect();
        std::fs::write(events_path(&root, "run-judge"), lines.join("\n") + "\n").unwrap();
        let (events, skipped) = read_events(&root, "run-judge").unwrap();
        assert_eq!(events.len(), 16, "only the stated judgments bind");
        assert_eq!(skipped, 30, "the impossible shapes are skipped and counted");
        // The writer side refuses the same shapes: an
        // append the loader would skip is never persisted.
        append_event(&root, "run-judge", &good_finder(41, 0, 0, ""));
        append_event(
            &root,
            "run-judge",
            &review(1, true, 1, "task judged complete".to_string()),
        );
        let (events, skipped) = read_events(&root, "run-judge").unwrap();
        assert_eq!(events.len(), 16);
        assert_eq!(skipped, 30);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn connection_refused_wait_event_must_state_a_wait_its_writer_took() {
        // ADR-551: the refused-wait twin of ADR-550.
        // The judgment events now state judgments their
        // writers made, but the ConnectionRefusedWait
        // family beside them was judged nowhere, so a
        // crafted log stating a wait for a remote
        // endpoint inside no budget, or a recovery
        // after no wait beside spend the wait never
        // charged, read clean and the replay certified
        // a gateway-restart wait no writer took. The
        // one writer stamps exactly the wait shape: a
        // named role and model, a local endpoint
        // (loopback or unspecified IP, localhost or a
        // *.localhost name) at a stated port, a budget
        // inside the roles-file bounds, and one of the
        // four stamped details naming the same
        // endpoint, wait, and budget the fields state;
        // the start event's allowance is at least a
        // millisecond inside a remaining share of at
        // least 30 ms and never past that share minus
        // its probe reserve, and an end event's spent
        // total contains its measured wait over a
        // pre-wait spend that left the same share. A
        // stated non-canonical role name and a padded
        // model id stated verbatim bind as before; the
        // measured wait's scheduling overshoot past
        // the probe margin states a fact no boundary
        // here re-derives.
        let root = temp_root("event-refused-wait");
        let wait = |role: &str,
                    model: &str,
                    endpoint: &str,
                    wait_ms: u64,
                    budget_ms: u64,
                    spent_ms: u64,
                    detail: String| {
            AgentEvent::new(
                "run-wait",
                1,
                11,
                AgentEventKind::ConnectionRefusedWait {
                    role: role.to_string(),
                    model: model.to_string(),
                    endpoint: endpoint.to_string(),
                    wait_ms,
                    budget_ms,
                    spent_ms,
                    detail,
                },
            )
        };
        let start = |endpoint: &str, wait_ms: u64, budget_ms: u64| {
            format!(
                "local endpoint {endpoint} refused the connect; waiting up to {wait_ms} ms inside the {budget_ms} ms per-step transport budget for it to accept connections again"
            )
        };
        let recovered = |endpoint: &str, wait_ms: u64| {
            format!(
                "local endpoint {endpoint} accepts connections again after {wait_ms} ms; retrying the completion"
            )
        };
        let still = |endpoint: &str, wait_ms: u64, budget_ms: u64| {
            format!(
                "local endpoint {endpoint} still refuses after waiting {wait_ms} ms inside the {budget_ms} ms per-step transport budget"
            )
        };
        let stopped = |endpoint: &str, wait_ms: u64| {
            format!("wait for local endpoint {endpoint} stopped after {wait_ms} ms")
        };
        let good_start = |endpoint: &str, wait_ms: u64, budget_ms: u64, spent_ms: u64| {
            wait(
                "code",
                "primary-model",
                endpoint,
                wait_ms,
                budget_ms,
                spent_ms,
                start(endpoint, wait_ms, budget_ms),
            )
        };
        // A crafted log, seeded line by line the way a
        // stranger checkout seeds it: twenty-nine
        // shapes no writer could leave beside fourteen
        // stated ones.
        std::fs::create_dir_all(runs_dir(&root)).unwrap();
        let lines: Vec<String> = [
            wait(
                "",
                "primary-model",
                "127.0.0.1:20128",
                100,
                10_000,
                0,
                start("127.0.0.1:20128", 100, 10_000),
            ),
            wait(
                " code ",
                "primary-model",
                "127.0.0.1:20128",
                100,
                10_000,
                0,
                start("127.0.0.1:20128", 100, 10_000),
            ),
            wait(
                "code",
                " ",
                "127.0.0.1:20128",
                100,
                10_000,
                0,
                start("127.0.0.1:20128", 100, 10_000),
            ),
            good_start("127.0.0.1:20128", 100, 9_999, 0),
            good_start("127.0.0.1:20128", 100, 600_001, 0),
            good_start("example.com:20128", 100, 10_000, 0),
            good_start("192.168.1.1:20128", 100, 10_000, 0),
            good_start("localhost.evil.com:20128", 100, 10_000, 0),
            good_start("127.0.0.1:0", 100, 10_000, 0),
            good_start("127.0.0.1:020128", 100, 10_000, 0),
            good_start("127.0.0.1:65536", 100, 10_000, 0),
            good_start("::1:20128", 100, 10_000, 0),
            good_start("[127.0.0.1]:20128", 100, 10_000, 0),
            good_start("localhost", 100, 10_000, 0),
            good_start(" 127.0.0.1:20128", 100, 10_000, 0),
            wait(
                "code",
                "primary-model",
                "127.0.0.1:20128",
                30_000,
                180_000,
                0,
                "banana".to_string(),
            ),
            wait(
                "code",
                "primary-model",
                "127.0.0.1:20128",
                30_000,
                180_000,
                0,
                start("127.0.0.1:20128", 29_999, 180_000),
            ),
            wait(
                "code",
                "primary-model",
                "127.0.0.1:20128",
                30_000,
                180_000,
                0,
                start("127.0.0.1:9999", 30_000, 180_000),
            ),
            wait(
                "code",
                "primary-model",
                "127.0.0.1:20128",
                30_000,
                180_000,
                30_000,
                still("127.0.0.1:20128", 30_000, 99_999),
            ),
            good_start("127.0.0.1:20128", 0, 10_000, 0),
            good_start("127.0.0.1:20128", 165_001, 180_000, 0),
            good_start("127.0.0.1:20128", 20, 10_000, 9_971),
            good_start("127.0.0.1:20128", 1, 180_000, 180_000),
            wait(
                "code",
                "primary-model",
                "127.0.0.1:20128",
                0,
                180_000,
                0,
                recovered("127.0.0.1:20128", 0),
            ),
            wait(
                "code",
                "primary-model",
                "127.0.0.1:20128",
                0,
                180_000,
                0,
                still("127.0.0.1:20128", 0, 180_000),
            ),
            wait(
                "code",
                "primary-model",
                "127.0.0.1:20128",
                5_000,
                180_000,
                4_999,
                recovered("127.0.0.1:20128", 5_000),
            ),
            wait(
                "code",
                "primary-model",
                "127.0.0.1:20128",
                100,
                180_000,
                180_071,
                still("127.0.0.1:20128", 100, 180_000),
            ),
            wait(
                "code",
                "primary-model",
                "127.0.0.1:20128",
                1_000,
                180_000,
                180_251,
                recovered("127.0.0.1:20128", 1_000),
            ),
            wait(
                "code",
                "primary-model",
                "127.0.0.1:20128",
                180_001,
                180_000,
                180_001,
                still("127.0.0.1:20128", 180_001, 180_000),
            ),
            good_start("127.0.0.1:20128", 30_000, 180_000, 0),
            good_start("127.0.0.1:20128", 165_000, 180_000, 0),
            good_start("127.0.0.1:20128", 1, 10_000, 9_970),
            good_start("localhost:9999", 6_667, 10_000, 0),
            good_start("[::1]:20129", 100, 10_000, 0),
            good_start("0.0.0.0:20128", 100, 10_000, 0),
            good_start("Foo.LocalHost.:20128", 100, 10_000, 0),
            wait(
                "coder",
                " primary-model ",
                "127.5.0.9:20128",
                100,
                10_000,
                0,
                start("127.5.0.9:20128", 100, 10_000),
            ),
            wait(
                "code",
                "primary-model",
                "127.0.0.1:20128",
                1_234,
                180_000,
                1_234,
                recovered("127.0.0.1:20128", 1_234),
            ),
            wait(
                "code",
                "primary-model",
                "127.0.0.1:20128",
                5_000,
                180_000,
                20_000,
                recovered("127.0.0.1:20128", 5_000),
            ),
            wait(
                "code",
                "primary-model",
                "127.0.0.1:20128",
                30_000,
                180_000,
                30_000,
                still("127.0.0.1:20128", 30_000, 180_000),
            ),
            wait(
                "code",
                "primary-model",
                "127.0.0.1:20128",
                0,
                10_000,
                0,
                stopped("127.0.0.1:20128", 0),
            ),
            wait(
                "code",
                "primary-model",
                "127.0.0.1:20128",
                42,
                180_000,
                10_042,
                stopped("127.0.0.1:20128", 42),
            ),
            wait(
                "code",
                "primary-model",
                "127.0.0.1:20128",
                165_240,
                180_000,
                180_240,
                still("127.0.0.1:20128", 165_240, 180_000),
            ),
        ]
        .iter()
        .map(|event| event.to_json_line())
        .collect();
        std::fs::write(events_path(&root, "run-wait"), lines.join("\n") + "\n").unwrap();
        let (events, skipped) = read_events(&root, "run-wait").unwrap();
        assert_eq!(events.len(), 14, "only the stated waits bind");
        assert_eq!(skipped, 29, "the impossible shapes are skipped and counted");
        // The writer side refuses the same shapes: an
        // append the loader would skip is never persisted.
        append_event(
            &root,
            "run-wait",
            &good_start("example.com:20128", 100, 10_000, 0),
        );
        append_event(
            &root,
            "run-wait",
            &wait(
                "code",
                "primary-model",
                "127.0.0.1:20128",
                0,
                180_000,
                0,
                recovered("127.0.0.1:20128", 0),
            ),
        );
        let (events, skipped) = read_events(&root, "run-wait").unwrap();
        assert_eq!(events.len(), 14);
        assert_eq!(skipped, 29);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn second_run_is_refused_busy_while_the_first_holds_the_lock() {
        let root = temp_root("lock-busy");
        let guard = acquire_run_lock(&root, "run-first", 0).unwrap();
        assert!(run_lock_path(&root).exists());
        let err = acquire_run_lock(&root, "run-second", 0).unwrap_err();
        assert_eq!(err.code, "workspace_busy");
        assert!(err.to_string().contains("run-first"));
        // The holder is visible to readers.
        let info = read_run_lock(&root).unwrap();
        assert_eq!(info.run_id, "run-first");
        assert_eq!(info.pid, std::process::id());
        drop(guard);
        assert!(!run_lock_path(&root).exists());
        // After release the second run acquires cleanly.
        let _guard2 = acquire_run_lock(&root, "run-second", 0).unwrap();
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn waiting_acquires_the_lock_once_the_holder_releases_it() {
        let root = temp_root("lock-wait");
        let guard = acquire_run_lock(&root, "run-first", 0).unwrap();
        let root2 = root.clone();
        let releaser = std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(300));
            drop(guard);
            let _ = root2;
        });
        let _guard2 = acquire_run_lock(&root, "run-second", 5_000)
            .expect("the lock frees within the wait budget");
        releaser.join().unwrap();
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn a_dead_holders_lock_is_stolen_even_with_a_fresh_heartbeat() {
        let root = temp_root("lock-stale");
        let _ = std::fs::create_dir_all(runs_dir(&root));
        std::fs::write(
            run_lock_path(&root),
            serde_json::json!({
                "pid": 999_999_999u32,
                "run_id": "run-dead",
                "holder": "agent-run",
                "acquired_at_ms": now_ms(),
                "heartbeat_ms": now_ms(),
            })
            .to_string(),
        )
        .unwrap();
        // A crashed holder leaves a fresh heartbeat behind; the pid
        // check is what makes the lock stealable.
        let _guard =
            acquire_run_lock(&root, "run-live", 0).expect("a dead holder's lock is stolen");
        let info = read_run_lock(&root).unwrap();
        assert_eq!(info.run_id, "run-live");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn malformed_run_lock_is_never_stolen() {
        // ADR-192: an unreadable/empty lock used to be removed
        // and stolen, racing a holder between create and write.
        for payload in ["", "not json", "{\"pid\":4294967297}"] {
            let root = temp_root("lock-malformed");
            std::fs::create_dir_all(runs_dir(&root)).unwrap();
            std::fs::write(run_lock_path(&root), payload).unwrap();
            let err = acquire_run_lock(&root, "run-next", 0).unwrap_err();
            assert_eq!(err.code, "workspace_busy", "{payload:?}");
            assert!(err.to_string().contains("malformed"), "{err}");
            assert_eq!(
                std::fs::read_to_string(run_lock_path(&root)).unwrap(),
                payload,
                "malformed lock must be left for a human"
            );
            assert!(read_run_lock(&root).is_none());
            let _ = std::fs::remove_dir_all(&root);
        }
    }

    #[test]
    fn run_lock_guard_and_heartbeat_never_touch_a_replacement() {
        let root = temp_root("lock-replacement");
        let guard = acquire_run_lock(&root, "run-first", 0).unwrap();
        std::fs::remove_file(run_lock_path(&root)).unwrap();
        let replacement = acquire_run_lock(&root, "run-second", 0).unwrap();
        let before = std::fs::read_to_string(run_lock_path(&root)).unwrap();
        // The displaced run's heartbeat and guard drop leave the
        // replacement holder's lock byte-identical.
        touch_lock_file(&run_lock_path(&root), "run-first");
        drop(guard);
        assert_eq!(
            std::fs::read_to_string(run_lock_path(&root)).unwrap(),
            before
        );
        replacement.release();
        assert!(!run_lock_path(&root).exists());
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn summary_is_derived_from_record_and_events_not_invented() {
        let root = temp_root("summary");
        let mut record = RunRecord::new("run-sum", "do a thing", "code");
        record.status = RunStatus::Ok;
        record.steps = 4;
        record.patches = 2;
        record.verifications = 1;
        record.cost_micros = 420;
        record.cost_by_role.insert("code".to_string(), 300);
        record
            .models_used
            .insert("code".to_string(), "model-x".to_string());
        record.files_touched = vec!["src/a.rs".to_string(), "src/b.rs".to_string()];
        record.duration_ms = 1234;
        record.finished_at_ms = Some(record.started_at_ms);
        save_record(&root, &record).unwrap();
        append_event(
            &root,
            "run-sum",
            &AgentEvent::new(
                "run-sum",
                1,
                10,
                AgentEventKind::FallbackUsed {
                    role: "code".to_string(),
                    failed_model: "m1".to_string(),
                    reason: "HTTP 429".to_string(),
                    next_model: "m2".to_string(),
                },
            ),
        );
        let summary = summarize_run(&root, "run-sum").unwrap();
        assert_eq!(summary.status, "ok");
        assert_eq!(summary.fallbacks_used, 1);
        assert_eq!(summary.cost_micros, 420);
        assert!(summary.lines.len() <= 20);
        assert!(summary.lines.iter().any(|l| l.contains("model-x")));
        assert!(summary.lines.iter().any(|l| l.contains("m1 → m2")));
        assert!(summary.open_items.is_empty());
        assert!(!summary.resumable);
        // ADR-072: a completed run needs no next action.
        assert_eq!(summary.next_action, NextAction::NoneComplete);
        // A run with no event log says so instead of inventing one.
        let bare = RunRecord::new("run-bare", "nothing yet", "chat");
        save_record(&root, &bare).unwrap();
        let bare_summary = summarize_run(&root, "run-bare").unwrap();
        assert_eq!(bare_summary.events_seen, 0);
        assert!(bare_summary
            .lines
            .iter()
            .any(|l| l.contains("no event log")));
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn summary_states_gate_baseline_and_fixed_tests() {
        let root = temp_root("summary-baseline");
        let mut record = RunRecord::new("run-base", "do a thing", "code");
        record.status = RunStatus::Ok;
        record.finished_at_ms = Some(record.started_at_ms);
        save_record(&root, &record).unwrap();
        append_event(
            &root,
            "run-base",
            &AgentEvent::new(
                "run-base",
                0,
                5,
                AgentEventKind::GateBaseline {
                    source: "captured".to_string(),
                    commands: vec![
                        "cargo check --all-targets".to_string(),
                        "cargo test".to_string(),
                    ],
                    failing_tests: vec!["tests::old".to_string()],
                    failing_test_fingerprints: Default::default(),
                    check_signature: None,
                    test_signature: None,
                    duration_ms: 1234,
                    fingerprint: "a".repeat(64),
                    detail: "ran `cargo test` before the first patch in 1234 ms; \
                             1 pre-existing failing test(s) excluded"
                        .to_string(),
                },
            ),
        );
        append_event(
            &root,
            "run-base",
            &AgentEvent::new(
                "run-base",
                3,
                50,
                AgentEventKind::GateBaselineUpdate {
                    fixed_tests: vec!["tests::old".to_string()],
                    detail: "1 baseline failing test(s) no longer failing \
                             (fixed, removed, or renamed): tests::old"
                        .to_string(),
                },
            ),
        );
        let summary = summarize_run(&root, "run-base").unwrap();
        assert!(
            summary.gate_baseline.starts_with("captured: ran"),
            "{}",
            summary.gate_baseline
        );
        assert_eq!(summary.baseline_fixed_tests, vec!["tests::old".to_string()]);
        assert!(summary
            .lines
            .iter()
            .any(|l| l.starts_with("gate baseline: captured:")));
        assert!(summary
            .lines
            .iter()
            .any(|l| l.contains("baseline tests no longer failing: tests::old")));
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn summary_usage_from_model_call_events_and_unknown_for_old_runs() {
        // ADR-111: calls / prompt bytes / per-role latency derive
        // from ModelCall events; a run with neither events nor
        // recorded usage states unknown, never zero.
        let root = temp_root("summary-usage");
        let mut record = RunRecord::new("run-usage", "do a thing", "code");
        record.status = RunStatus::Ok;
        record.finished_at_ms = Some(record.started_at_ms);
        save_record(&root, &record).unwrap();
        for (role, system, user, completion, latency) in [
            ("boss", 100u64, 900u64, 50u64, 200u64),
            ("code", 200, 1800, 300, 1000),
            ("code", 200, 800, 0, 500),
        ] {
            append_event(
                &root,
                "run-usage",
                &AgentEvent::new(
                    "run-usage",
                    1,
                    10,
                    AgentEventKind::ModelCall {
                        role: role.to_string(),
                        model: "m".to_string(),
                        system_bytes: system,
                        user_bytes: user,
                        completion_bytes: completion,
                        latency_ms: latency,
                        succeeded: completion > 0,
                    },
                ),
            );
        }
        let summary = summarize_run(&root, "run-usage").unwrap();
        assert_eq!(summary.model_calls, Some(3));
        assert_eq!(summary.prompt_bytes, Some(4000));
        assert_eq!(summary.completion_bytes, Some(350));
        let by_role = summary.usage_by_role.as_ref().expect("usage recorded");
        assert_eq!(by_role["code"].calls, 2);
        assert_eq!(by_role["code"].mean_latency_ms(), Some(750));
        assert_eq!(by_role["code"].latency_ms_max, 1000);
        assert!(summary.lines.iter().any(|l| l.contains("model calls: 3")));
        assert!(summary
            .lines
            .iter()
            .any(|l| l.contains("code 2 calls") && l.contains("avg 750 ms")));
        // Summary JSON carries the fields; an old summary without
        // them still parses with unknown usage.
        let json = serde_json::to_value(&summary).unwrap();
        assert_eq!(json["model_calls"], 3);
        assert_eq!(json["usage_by_role"]["boss"]["latency_ms_total"], 200);

        // Pre-ADR-111 shape: no usage on the record, no ModelCall
        // events — unknown, and the line says so.
        let mut old = RunRecord::new("run-old-usage", "old", "code");
        old.status = RunStatus::Ok;
        old.finished_at_ms = Some(old.started_at_ms);
        save_record(&root, &old).unwrap();
        let old_summary = summarize_run(&root, "run-old-usage").unwrap();
        assert_eq!(old_summary.model_calls, None);
        assert_eq!(old_summary.prompt_bytes, None);
        assert_eq!(old_summary.usage_by_role, None);
        assert!(old_summary
            .lines
            .iter()
            .any(|l| l.contains("model calls: unknown")));
        let old_json = serde_json::to_value(&old_summary).unwrap();
        assert!(old_json.get("model_calls").is_none());

        // Record-only usage (log lost) still reports, and a
        // recorded empty map is known zero, not unknown.
        let mut rec_only = RunRecord::new("run-rec-usage", "rec", "code");
        rec_only.status = RunStatus::Ok;
        rec_only.finished_at_ms = Some(rec_only.started_at_ms);
        rec_only.usage_by_role = Some(BTreeMap::new());
        save_record(&root, &rec_only).unwrap();
        let rec_summary = summarize_run(&root, "run-rec-usage").unwrap();
        assert_eq!(rec_summary.model_calls, Some(0));
        assert_eq!(rec_summary.prompt_bytes, Some(0));
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn summary_aggregates_slice_receipts_and_never_fakes_zero_cost() {
        // ADR-143: receipts aggregate into the summary with
        // honest cost; a pre-receipt log with unpriced calls
        // reads unknown, not the record's $0.
        let root = temp_root("summary-receipts");
        let mut record = RunRecord::new("run-receipts", "do a thing", "code");
        record.status = RunStatus::Ok;
        record.finished_at_ms = Some(record.started_at_ms);
        save_record(&root, &record).unwrap();
        let receipt =
            |step: u32, outcome: &str, priced: u64, unknown: u64, measured: Option<u64>| {
                AgentEventKind::SliceReceipt {
                    receipt: SliceReceipt {
                        step,
                        // ADR-567: the stated action is the
                        // one its outcome minted from.
                        action: if outcome == "done_verified" {
                            "done".to_string()
                        } else {
                            "patch a.rs".to_string()
                        },
                        outcome: outcome.to_string(),
                        models: vec!["coder:free".to_string()],
                        calls: priced + unknown,
                        failed_calls: 0,
                        prompt_bytes: 1_000,
                        completion_bytes: 50,
                        boss_calls: 0,
                        boss_prompt_bytes: 0,
                        boss_completion_bytes: 0,
                        coder_calls: priced + unknown,
                        coder_prompt_bytes: 1_000,
                        coder_completion_bytes: 50,
                        latency_ms_total: 900,
                        latency_ms_max: 900,
                        patches: u32::from(outcome != "done_verified"),
                        gate_command: None,
                        gate_passed: None,
                        gate_tree: (step == 2)
                            .then(|| "0123456789abcdef0123456789abcdef01234567".to_string()),
                        cost_state: if unknown == 0 {
                            CostState::Measured
                        } else if priced > 0 {
                            CostState::Partial
                        } else {
                            CostState::Unknown
                        },
                        measured_cost_micros: measured,
                        priced_calls: priced,
                        unknown_cost_calls: unknown,
                        quota_signals: Vec::new(),
                        detail: String::new(),
                    },
                }
            };
        // Wire events the receipts account for: one priced, one not.
        append_event(
            &root,
            "run-receipts",
            &AgentEvent::new(
                "run-receipts",
                1,
                10,
                AgentEventKind::ModelCall {
                    role: "boss".into(),
                    model: "boss".into(),
                    system_bytes: 100,
                    user_bytes: 900,
                    completion_bytes: 50,
                    latency_ms: 900,
                    succeeded: true,
                },
            ),
        );
        append_event(
            &root,
            "run-receipts",
            &AgentEvent::new(
                "run-receipts",
                1,
                11,
                AgentEventKind::Completion {
                    role: "boss".into(),
                    model: "boss".into(),
                    cost_micros: 420,
                    total_cost_micros: 420,
                    role_total_cost_micros: 420,
                },
            ),
        );
        append_event(
            &root,
            "run-receipts",
            &AgentEvent::new(
                "run-receipts",
                1,
                12,
                receipt(1, "applied", 1, 0, Some(420)),
            ),
        );
        append_event(
            &root,
            "run-receipts",
            &AgentEvent::new(
                "run-receipts",
                2,
                20,
                AgentEventKind::ModelCall {
                    role: "code".into(),
                    model: "coder:free".into(),
                    system_bytes: 100,
                    user_bytes: 900,
                    completion_bytes: 50,
                    latency_ms: 900,
                    succeeded: true,
                },
            ),
        );
        append_event(
            &root,
            "run-receipts",
            &AgentEvent::new(
                "run-receipts",
                2,
                21,
                receipt(2, "done_verified", 0, 1, None),
            ),
        );
        let summary = summarize_run(&root, "run-receipts").unwrap();
        assert_eq!(summary.slice_receipts.len(), 2);
        assert_eq!(summary.cost_state, CostState::Partial);
        assert_eq!(summary.measured_cost_micros, Some(420));
        assert_eq!(summary.unknown_cost_calls, Some(1));
        assert_eq!(summary.unreceipted_calls, 0);
        assert!(
            summary.headline.contains("≥420 µ$ + unpriced"),
            "{}",
            summary.headline
        );
        assert!(summary
            .lines
            .iter()
            .any(|l| l.starts_with("slice receipts: 2") && l.contains("0123456789ab")));
        assert!(summary
            .lines
            .iter()
            .any(|l| l.starts_with("cost: ≥420 µ$ measured")));

        // Pre-receipt log: unpriced ModelCalls, record cost 0.
        // The summary must state unknown — not $0.
        let mut old = RunRecord::new("run-pre-receipt", "old", "code");
        old.status = RunStatus::Ok;
        old.finished_at_ms = Some(old.started_at_ms);
        old.cost_state = CostState::Unknown;
        old.measured_cost_micros = None;
        old.unknown_cost_calls = None;
        save_record(&root, &old).unwrap();
        append_event(
            &root,
            "run-pre-receipt",
            &AgentEvent::new(
                "run-pre-receipt",
                1,
                10,
                AgentEventKind::ModelCall {
                    role: "code".into(),
                    model: "coder:free".into(),
                    system_bytes: 100,
                    user_bytes: 900,
                    completion_bytes: 50,
                    latency_ms: 900,
                    succeeded: true,
                },
            ),
        );
        let old_summary = summarize_run(&root, "run-pre-receipt").unwrap();
        assert!(old_summary.slice_receipts.is_empty());
        assert_eq!(old_summary.cost_state, CostState::Unknown);
        assert_eq!(old_summary.measured_cost_micros, None);
        assert_eq!(old_summary.unknown_cost_calls, Some(1));
        assert!(
            old_summary.headline.contains("cost unknown"),
            "{}",
            old_summary.headline
        );
        assert!(old_summary
            .lines
            .iter()
            .any(|l| l.contains("unknown (1 call(s) unpriced — not $0)")));
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn incoherent_slice_receipts_are_skipped_never_aggregated() {
        // ADR-305: a hand-edited receipt must not state two
        // stories at once. The sharpest forgery claimed
        // measured $0 for ten unpriced calls; with no ModelCall
        // events beside it the summary aggregated that as a
        // measured zero. Incoherent receipt lines are skipped
        // and counted like any other corrupt log line, and the
        // append boundary never persists one.
        let root = temp_root("receipt-incoherence");
        let mut record = RunRecord::new("run-receipt-forge", "do a thing", "code");
        record.status = RunStatus::Ok;
        record.finished_at_ms = Some(record.started_at_ms);
        save_record(&root, &record).unwrap();
        let honest = SliceReceipt {
            step: 1,
            action: "patch a.rs".to_string(),
            outcome: "applied".to_string(),
            models: vec!["coder".to_string()],
            calls: 1,
            failed_calls: 0,
            prompt_bytes: 1_000,
            completion_bytes: 50,
            // Legacy pre-split shape: every split field absent.
            boss_calls: 0,
            boss_prompt_bytes: 0,
            boss_completion_bytes: 0,
            coder_calls: 0,
            coder_prompt_bytes: 0,
            coder_completion_bytes: 0,
            latency_ms_total: 900,
            latency_ms_max: 900,
            patches: 1,
            gate_command: None,
            gate_passed: None,
            gate_tree: None,
            cost_state: CostState::Unknown,
            measured_cost_micros: None,
            priced_calls: 0,
            unknown_cost_calls: 1,
            quota_signals: Vec::new(),
            detail: String::new(),
        };
        let mut forgeries: Vec<SliceReceipt> = Vec::new();
        // Measured $0 beside ten calls nobody priced.
        let mut r = honest.clone();
        r.calls = 10;
        r.cost_state = CostState::Measured;
        r.measured_cost_micros = Some(0);
        r.priced_calls = 0;
        r.unknown_cost_calls = 0;
        forgeries.push(r);
        // Priced + unpriced does not make the call count.
        let mut r = honest.clone();
        r.priced_calls = 1;
        r.unknown_cost_calls = 1;
        r.cost_state = CostState::Partial;
        r.measured_cost_micros = Some(5);
        forgeries.push(r);
        // Unknown state carrying a measured sum.
        let mut r = honest.clone();
        r.measured_cost_micros = Some(5);
        forgeries.push(r);
        // More failures than calls.
        let mut r = honest.clone();
        r.failed_calls = 2;
        forgeries.push(r);
        // Split that accounts for neither seat honestly.
        let mut r = honest.clone();
        r.boss_calls = 1;
        r.boss_prompt_bytes = 10;
        forgeries.push(r);
        // Latency max above the total.
        let mut r = honest.clone();
        r.latency_ms_max = 901;
        forgeries.push(r);
        // Applied with no patch landed; write_failed with one.
        let mut r = honest.clone();
        r.patches = 0;
        forgeries.push(r);
        let mut r = honest.clone();
        r.outcome = "write_failed".to_string();
        forgeries.push(r);
        // Gate tree certifying a failed outcome.
        let mut r = honest.clone();
        r.outcome = "gate_failed".to_string();
        r.gate_tree = Some("0123456789abcdef0123456789abcdef01234567".to_string());
        forgeries.push(r);
        // Gate verdict with no gate command.
        let mut r = honest.clone();
        r.gate_passed = Some(true);
        forgeries.push(r);
        // Unknown outcome vocabulary.
        let mut r = honest.clone();
        r.outcome = "verified-ish".to_string();
        forgeries.push(r);
        // Duplicate model, blank action, detail on a step receipt.
        let mut r = honest.clone();
        r.models = vec!["coder".to_string(), "coder".to_string()];
        forgeries.push(r);
        let mut r = honest.clone();
        r.action = "  ".to_string();
        forgeries.push(r);
        let mut r = honest.clone();
        r.detail = "boom".to_string();
        forgeries.push(r);
        // Quota signal outside the stated vocabulary, duplicated.
        let mut r = honest.clone();
        r.quota_signals = vec![crate::receipt::QuotaSignal {
            model: "coder".to_string(),
            kind: "slow".to_string(),
            detail: "HTTP 502".to_string(),
        }];
        forgeries.push(r);
        let mut r = honest.clone();
        let signal = crate::receipt::QuotaSignal {
            model: "coder".to_string(),
            kind: "rate_limited".to_string(),
            detail: "HTTP 429".to_string(),
        };
        r.quota_signals = vec![signal.clone(), signal];
        forgeries.push(r);
        // No calls, yet bytes and a model.
        let mut r = honest.clone();
        r.calls = 0;
        r.unknown_cost_calls = 0;
        r.cost_state = CostState::Measured;
        r.measured_cost_micros = Some(0);
        forgeries.push(r);

        let line = |receipt: &SliceReceipt| {
            AgentEvent::new(
                "run-receipt-forge",
                receipt.step,
                10,
                AgentEventKind::SliceReceipt {
                    receipt: receipt.clone(),
                },
            )
            .to_json_line()
        };
        let mut lines: Vec<String> = forgeries.iter().map(&line).collect();
        // An unknown receipt field refuses the line too.
        let mut unknown: serde_json::Value = serde_json::from_str(&line(&honest)).unwrap();
        unknown["receipt"]["surprise"] = serde_json::json!(1);
        lines.push(unknown.to_string());
        lines.push(line(&honest));
        std::fs::create_dir_all(runs_dir(&root)).unwrap();
        std::fs::write(
            events_path(&root, "run-receipt-forge"),
            lines.join("\n") + "\n",
        )
        .unwrap();
        let (events, skipped) = read_events(&root, "run-receipt-forge").unwrap();
        assert_eq!(events.len(), 1, "only the honest receipt loads");
        assert_eq!(skipped, forgeries.len() + 1);
        let summary = summarize_run(&root, "run-receipt-forge").unwrap();
        assert_eq!(summary.slice_receipts.len(), 1);
        assert_eq!(summary.cost_state, CostState::Unknown);
        assert_eq!(summary.measured_cost_micros, None);
        assert_eq!(summary.unknown_cost_calls, Some(1));

        // The append boundary persists no incoherent receipt.
        append_event(
            &root,
            "run-receipt-forge",
            &AgentEvent::new(
                "run-receipt-forge",
                9,
                99,
                AgentEventKind::SliceReceipt {
                    receipt: forgeries[0].clone(),
                },
            ),
        );
        let (events, skipped) = read_events(&root, "run-receipt-forge").unwrap();
        assert_eq!(events.len(), 1);
        assert_eq!(skipped, forgeries.len() + 1);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn foreign_run_events_never_aggregate_into_this_run() {
        // ADR-308: every writer stamps the envelope run_id
        // with the id whose log it appends to (engine/planner
        // with_run_id, receipt mint, plan emit), but the
        // loader aggregated any line that parsed: a foreign
        // run's ModelCall/Completion/terminal events copied
        // into this log stated this run's usage, cost, and
        // outcome, and an inner plan/summary identity could
        // disagree with the envelope beside it.
        let root = temp_root("event-attribution");
        let record = RunRecord::new("run-attr", "do a thing", "code");
        save_record(&root, &record).unwrap();
        let mut foreign_summary = summarize_run(&root, "run-attr").unwrap();
        foreign_summary.run_id = "run-other".to_string();
        let model_call = |run_id: &str| {
            AgentEvent::new(
                run_id,
                1,
                10,
                AgentEventKind::ModelCall {
                    role: "coder".to_string(),
                    model: "coder".to_string(),
                    system_bytes: 900_000,
                    user_bytes: 0,
                    completion_bytes: 0,
                    latency_ms: 5,
                    succeeded: true,
                },
            )
            .to_json_line()
        };
        let finished = |run_id: &str, summary: Option<Box<RunSummary>>| {
            AgentEvent::new(
                run_id,
                1,
                20,
                AgentEventKind::RunFinished {
                    status: "ok".to_string(),
                    steps: 1,
                    patches: 1,
                    verifications: 1,
                    cost_micros: 0,
                    duration_ms: 20,
                    files_touched: vec!["src/lib.rs".to_string()],
                    error: None,
                    error_kind: None,
                    stop_reason: StopReason::Complete,
                    budget_kind: None,
                    failure_category: None,
                    next_action: NextAction::Inspect,
                    next_action_detail: String::new(),
                    summary,
                },
            )
            .to_json_line()
        };
        let lines = [
            // Another run's call and terminal event.
            model_call("run-other"),
            finished("run-other", None),
            // No identity at all.
            model_call(""),
            // Envelope is this run; the plan identity inside
            // names another plan.
            AgentEvent::new(
                "run-attr",
                0,
                0,
                AgentEventKind::PlanStarted {
                    plan_id: "plan-other".to_string(),
                    steps: 2,
                },
            )
            .to_json_line(),
            // Envelope is this run; the embedded digest is
            // another run's.
            finished("run-attr", Some(Box::new(foreign_summary))),
            // The one honest event.
            model_call("run-attr"),
        ];
        std::fs::create_dir_all(runs_dir(&root)).unwrap();
        std::fs::write(events_path(&root, "run-attr"), lines.join("\n") + "\n").unwrap();
        let (events, skipped) = read_events(&root, "run-attr").unwrap();
        assert_eq!(events.len(), 1, "only the honest event loads");
        assert_eq!(skipped, 5);
        let summary = summarize_run(&root, "run-attr").unwrap();
        let usage = summary.usage_by_role.expect("honest usage stated");
        assert_eq!(usage["coder"].calls, 1);
        assert_eq!(usage["coder"].system_bytes, 900_000);

        // The append boundary persists no foreign event and
        // no inner-identity mismatch, but an honest plan
        // event (envelope and plan_id one identity) appends.
        append_event(
            &root,
            "run-attr",
            &AgentEvent::new("run-other", 2, 30, AgentEventKind::CancelRequested),
        );
        append_event(
            &root,
            "run-attr",
            &AgentEvent::new(
                "run-attr",
                0,
                0,
                AgentEventKind::PlanStarted {
                    plan_id: "plan-other".to_string(),
                    steps: 2,
                },
            ),
        );
        append_event(
            &root,
            "run-attr",
            &AgentEvent::new(
                "run-attr",
                0,
                0,
                AgentEventKind::PlanStarted {
                    plan_id: "run-attr".to_string(),
                    steps: 2,
                },
            ),
        );
        let (events, skipped) = read_events(&root, "run-attr").unwrap();
        assert_eq!(events.len(), 2);
        assert_eq!(skipped, 5);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn summary_of_a_failed_run_names_what_is_left_open() {
        let root = temp_root("summary-failed");
        let mut record = RunRecord::new("run-fail", "do a thing", "code");
        record.status = RunStatus::Error;
        record.error = Some("cost cap exceeded for role `code`".to_string());
        record.error_kind = Some("cost_cap_exceeded".to_string());
        record.finished_at_ms = Some(record.started_at_ms);
        save_record(&root, &record).unwrap();
        // A checkpoint exists, so this failed run genuinely is
        // resumable (ADR-040) and the open item may say so.
        save_checkpoint_session(&root, "run-fail", &checkpoint_session()).unwrap();
        let summary = summarize_run(&root, "run-fail").unwrap();
        assert!(summary.resumable);
        assert!(summary
            .open_items
            .iter()
            .any(|i| i.contains("raise the cap")));
        // ADR-072: cost-cap death + usable checkpoint is
        // raise-budget-then-resume, and the detail names the exact
        // resume command with the run id.
        assert_eq!(summary.next_action, NextAction::RaiseBudgetThenResume);
        assert!(
            summary
                .next_action_detail
                .contains("vibe-assembly-agent resume run-fail --max-cost-micros"),
            "{}",
            summary.next_action_detail
        );
        assert!(summary
            .lines
            .iter()
            .any(|l| l.starts_with("next action: raise_budget_then_resume — ")));
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn summary_of_error_run_without_checkpoint_is_not_resumable() {
        let root = temp_root("summary-no-checkpoint");
        let mut record = RunRecord::new("run-fail", "do a thing", "code");
        record.status = RunStatus::Error;
        record.error = Some("cost cap exceeded for role `code`".to_string());
        record.error_kind = Some("cost_cap_exceeded".to_string());
        record.finished_at_ms = Some(record.started_at_ms);
        save_record(&root, &record).unwrap();
        let summary = summarize_run(&root, "run-fail").unwrap();
        // The status alone says resumable, but resume would refuse —
        // no session file was ever written — so the summary must not
        // claim it, and must not tell the operator to resume.
        assert!(!summary.resumable);
        assert!(summary
            .lines
            .iter()
            .any(|l| l.contains("resumable: no — no checkpoint was saved")));
        assert!(summary
            .open_items
            .iter()
            .any(|i| i.contains("start a fresh run")));
        assert!(!summary.open_items.iter().any(|i| i.contains("and resume")));
        // ADR-072 precedence: the same cost-cap death without a
        // checkpoint degrades to inspect — a resume-flavoured
        // action would be a lie — and the detail offers no resume
        // command.
        assert_eq!(summary.next_action, NextAction::Inspect);
        assert!(
            summary.next_action_detail.contains("cannot be resumed"),
            "{}",
            summary.next_action_detail
        );
        assert!(
            !summary.next_action_detail.contains("resume run-fail"),
            "{}",
            summary.next_action_detail
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn summary_ignores_a_record_checkpoint_with_no_session_file() {
        let root = temp_root("summary-stale-checkpoint");
        let mut record = RunRecord::new("run-fail", "do a thing", "code");
        record.status = RunStatus::Error;
        record.error = Some("boom".to_string());
        record.steps = 1;
        record.checkpoints.push(RunCheckpoint {
            step: 1,
            session_head: Some(1),
            at_ms: 10,
        });
        record.finished_at_ms = Some(record.started_at_ms);
        save_record(&root, &record).unwrap();
        // The record lists a checkpoint, but the session file is gone
        // (deleted, or its best-effort write failed) — resume refuses,
        // so the summary must not claim resumable. The record vec is
        // not the predicate; the file is.
        assert!(!summarize_run(&root, "run-fail").unwrap().resumable);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn summary_is_resumable_when_only_the_session_file_exists() {
        let root = temp_root("summary-file-only-checkpoint");
        let mut record = RunRecord::new("run-fail", "do a thing", "code");
        record.status = RunStatus::Error;
        record.error = Some("boom".to_string());
        record.finished_at_ms = Some(record.started_at_ms);
        save_record(&root, &record).unwrap();
        save_checkpoint_session(&root, "run-fail", &checkpoint_session()).unwrap();
        let summary = summarize_run(&root, "run-fail").unwrap();
        // The record lists no checkpoint at all — only the file exists
        // (a crash between the session write and the record write, or
        // the chat-mode success path) — but resume loads the file and
        // works, so the summary claims resumable.
        assert!(summary.resumable);
        assert!(summary.lines.iter().any(|l| l.contains("resumable: yes")));
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn summary_counts_repairs_reads_and_deadline_warnings() {
        let root = temp_root("summary-counts");
        let mut record = RunRecord::new("run-counts", "do a thing", "code");
        record.status = RunStatus::Ok;
        record.duration_ms = 1234;
        record.resumes = 2;
        record.finished_at_ms = Some(record.started_at_ms);
        save_record(&root, &record).unwrap();
        append_event(
            &root,
            "run-counts",
            &AgentEvent::new(
                "run-counts",
                1,
                10,
                AgentEventKind::JsonRepair {
                    role: "code".to_string(),
                    attempt: 1,
                    succeeded: true,
                    detail: "trailing comma".to_string(),
                },
            ),
        );
        append_event(
            &root,
            "run-counts",
            &AgentEvent::new(
                "run-counts",
                1,
                11,
                AgentEventKind::EmptyAction {
                    role: "code".to_string(),
                    attempt: 1,
                    succeeded: false,
                    detail: "empty object".to_string(),
                },
            ),
        );
        append_event(
            &root,
            "run-counts",
            &AgentEvent::new(
                "run-counts",
                1,
                12,
                AgentEventKind::MalformedRead {
                    role: "code".to_string(),
                    attempt: 1,
                    succeeded: true,
                    detail: "the read request carried no \"file\" field".to_string(),
                },
            ),
        );
        append_event(
            &root,
            "run-counts",
            &AgentEvent::new(
                "run-counts",
                1,
                13,
                AgentEventKind::CodeRead {
                    role: "code".to_string(),
                    round: 1,
                    file: "src/a.rs".to_string(),
                    block_hash: None,
                    duplicate: false,
                },
            ),
        );
        append_event(
            &root,
            "run-counts",
            &AgentEvent::new(
                "run-counts",
                1,
                14,
                AgentEventKind::DeadlineWarning { remaining_ms: 1000 },
            ),
        );
        append_event(
            &root,
            "run-counts",
            &AgentEvent::new(
                "run-counts",
                1,
                15,
                AgentEventKind::CompletionReview {
                    attempt: 1,
                    complete: true,
                    missing_count: 0,
                    detail: "task judged complete".to_string(),
                },
            ),
        );
        append_event(
            &root,
            "run-counts",
            &AgentEvent::new(
                "run-counts",
                1,
                16,
                AgentEventKind::BudgetDowngrade {
                    role: "code".to_string(),
                    from_model: "primary-model".to_string(),
                    to_model: "cheap-model".to_string(),
                    spent_micros: 800,
                    cap_micros: 1_000,
                    basis: "pricing".to_string(),
                },
            ),
        );
        append_event(
            &root,
            "run-counts",
            &AgentEvent::new(
                "run-counts",
                1,
                17,
                AgentEventKind::TruncationRecovery {
                    role: "code".to_string(),
                    attempt: 1,
                    succeeded: true,
                    detail: "the reply ran to 9000 characters and its JSON never closed"
                        .to_string(),
                },
            ),
        );
        let summary = summarize_run(&root, "run-counts").unwrap();
        assert_eq!(summary.budget_downgrades, 1);
        assert_eq!(
            summary.budget_downgrade_detail,
            vec!["code: primary-model → cheap-model at 800/1000 µ$ (pricing)".to_string()]
        );
        assert_eq!(summary.json_repairs, 1);
        assert_eq!(summary.truncation_recoveries, 1);
        assert_eq!(summary.empty_actions, 1);
        assert_eq!(summary.malformed_reads, 1);
        assert_eq!(summary.code_reads, 1);
        assert_eq!(summary.deadline_warnings, 1);
        assert_eq!(summary.completion_reviews, 1);
        assert_eq!(summary.duration_ms, 1234);
        assert_eq!(summary.resumes, 2);
        assert!(summary.lines.iter().any(|l| l.contains("json repairs: 1")));
        assert!(summary
            .lines
            .iter()
            .any(|l| l.contains("truncation recoveries: 1")));
        assert!(summary
            .lines
            .iter()
            .any(|l| l.contains("empty-action re-prompts: 1")));
        assert!(summary
            .lines
            .iter()
            .any(|l| l.contains("malformed-read re-prompts: 1")));
        assert!(summary.lines.iter().any(|l| l.contains("code reads: 1")));
        assert!(summary
            .lines
            .iter()
            .any(|l| l.contains("deadline warnings: 1")));
        assert!(summary
            .lines
            .iter()
            .any(|l| l.contains("completion reviews: 1")));
        assert!(summary
            .lines
            .iter()
            .any(|l| l.contains("budget downgrades: 1")));
        assert!(summary
            .lines
            .iter()
            .any(|l| l.contains("resumed 2 time(s)")));
        // Old serialized summaries still parse: the new fields
        // default to zero when absent.
        let old = serde_json::json!({
            "run_id": "run-old",
            "status": "ok",
            "headline": "run run-old — ok (code, 0 steps, 0 µ$, 0 ms)",
            "lines": [],
            "steps": 0,
            "patches": 0,
            "verifications": 0,
            "judge_rejections": 0,
            "cost_micros": 0,
            "cost_by_role": {},
            "models_used": {},
            "files_touched": [],
            "fallbacks_used": 0,
            "fallback_detail": [],
            "scope_denials": 0,
            "cost_exceeded_events": 0,
            "error": null,
            "error_kind": null,
            "open_items": [],
            "resumable": false,
            "events_seen": 0,
            "events_skipped": 0
        });
        let parsed: RunSummary = serde_json::from_value(old.clone()).unwrap();
        assert_eq!(parsed.duration_ms, 0);
        assert_eq!(parsed.resumes, 0);
        assert_eq!(parsed.json_repairs, 0);
        assert_eq!(parsed.truncation_recoveries, 0);
        assert_eq!(parsed.empty_actions, 0);
        assert_eq!(parsed.malformed_reads, 0);
        assert_eq!(parsed.code_reads, 0);
        assert_eq!(parsed.deadline_warnings, 0);
        // ADR-064: a summary serialized before budget downgrades
        // existed parses with a zero counter and no detail.
        assert_eq!(parsed.budget_downgrades, 0);
        assert!(parsed.budget_downgrade_detail.is_empty());
        // ADR-061: a summary serialized before stop_reason existed
        // parses with the honest default, not an invented reason.
        assert_eq!(parsed.stop_reason, StopReason::Other);
        assert_eq!(parsed.budget_kind, None);
        // ADR-070: a summary written before `unparseable_output`
        // existed, carrying a pre-existing reason, still parses
        // with that reason — the new variant is additive.
        let mut old_with_reason = old.clone();
        old_with_reason["stop_reason"] = serde_json::json!("scope_denied");
        let parsed: RunSummary = serde_json::from_value(old_with_reason).unwrap();
        assert_eq!(parsed.stop_reason, StopReason::ScopeDenied);
        // ADR-072: a summary serialized before next_action existed
        // parses as inspect with an empty detail — never an
        // invented resume or completion.
        assert_eq!(parsed.next_action, NextAction::Inspect);
        assert_eq!(parsed.next_action_detail, "");
        let _ = std::fs::remove_dir_all(&root);
    }

    /// A finished run record touching `files`, for diff tests.
    fn diff_record(root: &Path, run_id: &str, files: &[&str]) {
        let mut record = RunRecord::new(run_id, "change things", "code");
        record.status = RunStatus::Ok;
        record.files_touched = files.iter().map(|f| f.to_string()).collect();
        record.finished_at_ms = Some(record.started_at_ms);
        save_record(root, &record).unwrap();
    }

    #[test]
    fn run_diff_shows_both_patched_files_and_omits_untouched() {
        // ADR-062: two patched files produce two sections with
        // correct headers/hunks; an untouched file is absent; a
        // touched-but-unchanged file is absent too.
        let root = temp_root("diff-two");
        std::fs::create_dir_all(root.join("src")).unwrap();
        std::fs::write(root.join("src/a.rs"), "one\nTWO\nthree\n").unwrap();
        std::fs::write(root.join("src/b.rs"), "alpha\nbeta\ngamma\ndelta\n").unwrap();
        std::fs::write(root.join("src/untouched.rs"), "same\n").unwrap();
        std::fs::write(root.join("src/reverted.rs"), "back\n").unwrap();
        diff_record(
            &root,
            "run-diff",
            &["src/a.rs", "src/b.rs", "src/reverted.rs"],
        );
        let mut store = SnapshotStore::load(&root, "run-diff");
        assert!(store.record_first_touch(Path::new("src/a.rs"), "one\ntwo\nthree\n"));
        assert!(store.record_first_touch(Path::new("src/b.rs"), "alpha\nbeta\ngamma\n"));
        assert!(store.record_first_touch(Path::new("src/reverted.rs"), "back\n"));
        store.save().unwrap();
        let result = run_diff(&root, "run-diff").unwrap();
        assert_eq!(result.files_changed, 2, "diff: {}", result.diff);
        assert_eq!(result.files_unavailable, 0, "notes: {:?}", result.notes);
        assert!(!result.truncated);
        assert!(
            result.diff.contains("diff --git a/src/a.rs b/src/a.rs"),
            "{}",
            result.diff
        );
        assert!(
            result.diff.contains("--- a/src/a.rs\n+++ b/src/a.rs"),
            "{}",
            result.diff
        );
        assert!(result.diff.contains("@@ -1,3 +1,3 @@"), "{}", result.diff);
        assert!(result.diff.contains("-two\n+TWO\n"), "{}", result.diff);
        assert!(
            result.diff.contains("--- a/src/b.rs\n+++ b/src/b.rs"),
            "{}",
            result.diff
        );
        assert!(result.diff.contains("@@ -1,3 +1,4 @@"), "{}", result.diff);
        assert!(result.diff.contains("+delta\n"), "{}", result.diff);
        assert!(!result.diff.contains("untouched"), "{}", result.diff);
        assert!(!result.diff.contains("reverted"), "{}", result.diff);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn run_diff_deleted_file_and_no_newline_marker() {
        let root = temp_root("diff-deleted");
        std::fs::write(root.join("kept.txt"), "line one\nline two").unwrap();
        diff_record(&root, "run-del", &["gone.txt", "kept.txt"]);
        let mut store = SnapshotStore::load(&root, "run-del");
        assert!(store.record_first_touch(Path::new("gone.txt"), "was here\n"));
        assert!(store.record_first_touch(Path::new("kept.txt"), "line one\nline 2\n"));
        store.save().unwrap();
        let result = run_diff(&root, "run-del").unwrap();
        assert_eq!(result.files_changed, 2, "diff: {}", result.diff);
        assert!(
            result.diff.contains("--- a/gone.txt\n+++ /dev/null"),
            "{}",
            result.diff
        );
        assert!(result.diff.contains("-was here\n"), "{}", result.diff);
        assert!(
            result
                .diff
                .contains("+line two\n\\ No newline at end of file\n"),
            "{}",
            result.diff
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn run_diff_truncates_at_the_cap_and_says_so() {
        let root = temp_root("diff-truncate");
        let before: String = (0..3000)
            .map(|i| format!("old line {i} padding padding\n"))
            .collect();
        let after: String = (0..3000)
            .map(|i| format!("new line {i} padding padding\n"))
            .collect();
        std::fs::write(root.join("big.txt"), &after).unwrap();
        diff_record(&root, "run-big", &["big.txt"]);
        let mut store = SnapshotStore::load(&root, "run-big");
        assert!(store.record_first_touch(Path::new("big.txt"), &before));
        store.save().unwrap();
        let result = run_diff(&root, "run-big").unwrap();
        assert!(result.truncated);
        assert_eq!(result.files_changed, 1);
        assert!(
            result.diff.len() <= DIFF_MAX_BYTES,
            "diff is {} bytes, cap {DIFF_MAX_BYTES}",
            result.diff.len()
        );
        assert!(
            result.diff.contains("# diff truncated at 65536 bytes"),
            "tail: {}",
            &result.diff[result.diff.len().saturating_sub(200)..]
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    /// ADR-187: a snapshot store the write side could never
    /// have produced (over-cap entry, too many files) loads as
    /// unreadable: diff notes say so, and a resume segment
    /// captures nothing over it instead of trusting it.
    #[test]
    fn hostile_snapshot_store_loads_unreadable_not_trusted() {
        let root = temp_root("diff-hostile-snap");
        std::fs::write(root.join("a.txt"), "current\n").unwrap();
        diff_record(&root, "run-hostile", &["a.txt"]);
        let path = snapshots_path(&root, "run-hostile");
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        let big = "x".repeat(SNAPSHOT_MAX_FILE_BYTES + 1);
        std::fs::write(
            &path,
            serde_json::json!({"files": {"a.txt": {"before": big}}}).to_string(),
        )
        .unwrap();
        let result = run_diff(&root, "run-hostile").unwrap();
        assert_eq!(result.files_changed, 0);
        assert!(
            result.notes.iter().any(|n| n.contains("unreadable")),
            "notes: {:?}",
            result.notes
        );
        let mut store = SnapshotStore::load(&root, "run-hostile");
        assert!(!store.record_first_touch(Path::new("a.txt"), "before\n"));
        assert!(store.save().is_err(), "unreadable store overwritten");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn snapshot_store_must_state_a_before_image_its_writer_took() {
        // ADR-570: every entry states one before-image or
        // one unavailable reason its writer stamps, under
        // a workspace-relative key the write path states.
        let root = temp_root("diff-snapshot-shape");
        let path = snapshots_path(&root, "run-shape");
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        let secret_reason = "secret-looking file: before-image withheld (ADR-042 denylist)";
        let total_reason = "run snapshot total cap (2097152 bytes) reached";
        let over_reason = format!(
            "file is {} bytes, over the {SNAPSHOT_MAX_FILE_BYTES}-byte snapshot cap",
            SNAPSHOT_MAX_FILE_BYTES + 1
        );
        let refused: Vec<serde_json::Value> = vec![
            // Both an image and a reason, or neither.
            serde_json::json!({"a.txt": {"before": "x\n", "unavailable": total_reason}}),
            serde_json::json!({"a.txt": {}}),
            // A reason outside the writer's vocabulary, or
            // stating a size the cap branch never took.
            serde_json::json!({"a.txt": {"unavailable": ""}}),
            serde_json::json!({"a.txt": {"unavailable": "deleted by owner"}}),
            serde_json::json!({"a.txt": {"unavailable": format!(
                "file is {SNAPSHOT_MAX_FILE_BYTES} bytes, over the {SNAPSHOT_MAX_FILE_BYTES}-byte snapshot cap"
            )}}),
            // The secret reason names a secret file, and a
            // secret file states no image and no other reason.
            serde_json::json!({"a.txt": {"unavailable": secret_reason}}),
            serde_json::json!({".env": {"before": "TOKEN=x\n"}}),
            serde_json::json!({".env": {"unavailable": over_reason}}),
            // A total-cap reason beside no stored images:
            // the cap branch fires only past the total.
            serde_json::json!({"a.txt": {"unavailable": total_reason}}),
            // Keys the confined write path never states.
            // ADR-607: the rooted, drive, and UNC shapes
            // refuse on every platform, not only where
            // Path::is_absolute happens to say so: on
            // Windows "/etc/passwd" is rooted but not
            // absolute, so the Path-based key judge bound
            // it and both Windows CI jobs failed this
            // seed from wave 485 on.
            serde_json::json!({"../a.txt": {"before": "x\n"}}),
            serde_json::json!({"/etc/passwd": {"before": "x\n"}}),
            serde_json::json!({"\\etc\\passwd": {"before": "x\n"}}),
            serde_json::json!({"C:\\x": {"before": "x\n"}}),
            serde_json::json!({"C:/x": {"before": "x\n"}}),
            serde_json::json!({"\\\\server\\share\\x": {"before": "x\n"}}),
            serde_json::json!({"C:x": {"before": "x\n"}}),
            serde_json::json!({"": {"before": "x\n"}}),
            serde_json::json!({"src\\a.rs": {"before": "x\n"}}),
            serde_json::json!({"src/a.rs:stream": {"before": "x\n"}}),
        ];
        for (index, files) in refused.iter().enumerate() {
            std::fs::write(&path, serde_json::json!({"files": files}).to_string()).unwrap();
            let (_, unreadable) = load_snapshot_store(&root, &path);
            assert!(unreadable, "seeded store {index} loaded readable: {files}");
        }
        // Stated histories bind: each writer branch, a
        // spaced path, and the total cap once the stored
        // images reach it.
        let mut bound: Vec<serde_json::Value> = vec![
            serde_json::json!({}),
            serde_json::json!({"a.txt": {"before": "x\n"}}),
            serde_json::json!({"my file.rs": {"before": "x\n"}}),
            serde_json::json!({"./src/a.rs": {"before": "x\n"}}),
            serde_json::json!({".env": {"unavailable": secret_reason}}),
            serde_json::json!({"big.txt": {"unavailable": over_reason}}),
        ];
        let mut full = serde_json::Map::new();
        for index in 0..8 {
            full.insert(
                format!("f{index}.txt"),
                serde_json::json!({"before": "x".repeat(SNAPSHOT_MAX_FILE_BYTES)}),
            );
        }
        full.insert(
            "capped.txt".to_string(),
            serde_json::json!({"unavailable": total_reason}),
        );
        bound.push(serde_json::Value::Object(full));
        for (index, files) in bound.iter().enumerate() {
            std::fs::write(&path, serde_json::json!({"files": files}).to_string()).unwrap();
            let (data, unreadable) = load_snapshot_store(&root, &path);
            assert!(!unreadable, "stated store {index} loaded unreadable");
            assert_eq!(data.files.len(), files.as_object().unwrap().len());
        }
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn run_diff_unknown_run_is_the_structured_error() {
        let root = temp_root("diff-unknown");
        let err = run_diff(&root, "run-nope").unwrap_err();
        assert_eq!(err.code, "unknown_run");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn run_diff_without_snapshots_says_unavailable_not_invented() {
        // A pre-ADR-062 run: files touched, no before-images. The
        // diff is empty and the note says why — never a diff
        // fabricated from current content or git state.
        let root = temp_root("diff-legacy");
        std::fs::write(root.join("a.txt"), "current\n").unwrap();
        diff_record(&root, "run-legacy", &["a.txt"]);
        let result = run_diff(&root, "run-legacy").unwrap();
        assert_eq!(result.files_changed, 0);
        assert_eq!(result.files_unavailable, 1);
        assert!(result.diff.is_empty(), "{}", result.diff);
        assert!(
            result
                .notes
                .iter()
                .any(|n| n.contains("no before-image recorded")),
            "notes: {:?}",
            result.notes
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn snapshot_first_touch_wins_and_secret_is_withheld() {
        let root = temp_root("diff-snapshot");
        let mut store = SnapshotStore::load(&root, "run-snap");
        assert!(store.record_first_touch(Path::new("src/a.rs"), "original\n"));
        // A later segment touching the same file must not
        // overwrite the first before-image.
        assert!(!store.record_first_touch(Path::new("src/a.rs"), "changed later\n"));
        assert!(store.record_first_touch(Path::new(".env"), "TOKEN=secret\n"));
        store.save().unwrap();
        // The secret content never reached disk.
        let on_disk = std::fs::read_to_string(snapshots_path(&root, "run-snap")).unwrap();
        assert!(
            !on_disk.contains("TOKEN=secret"),
            "snapshot leaked a secret"
        );
        assert!(on_disk.contains("original"));
        // Reloaded (the resume shape): first touch still wins.
        let mut store = SnapshotStore::load(&root, "run-snap");
        assert!(!store.record_first_touch(Path::new("src/a.rs"), "third\n"));
        // And the diff withholds the secret file by name.
        std::fs::create_dir_all(root.join("src")).unwrap();
        std::fs::write(root.join("src/a.rs"), "changed later\n").unwrap();
        std::fs::write(root.join(".env"), "TOKEN=other\n").unwrap();
        diff_record(&root, "run-snap", &["src/a.rs", ".env"]);
        let result = run_diff(&root, "run-snap").unwrap();
        assert_eq!(result.files_changed, 1, "diff: {}", result.diff);
        assert_eq!(result.files_unavailable, 1);
        assert!(
            result.diff.contains("-original\n+changed later\n"),
            "{}",
            result.diff
        );
        assert!(!result.diff.contains("TOKEN"), "{}", result.diff);
        let _ = std::fs::remove_dir_all(&root);
    }
    #[test]
    fn savings_meter_aggregates_periods_and_excludes_unknown() {
        let root = temp_root("savings-meter");
        let now = 100 * 86_400_000u64;
        let make = |id: &str, finished: u64, usage: Option<BTreeMap<String, RolePromptUsage>>| {
            let mut record = RunRecord::new(id, "task", "code");
            record.status = RunStatus::Ok;
            record.created_at_ms = finished;
            record.started_at_ms = finished;
            record.last_heartbeat_ms = finished;
            record.finished_at_ms = Some(finished);
            record.usage_by_role = usage;
            save_record(&root, &record).unwrap();
        };
        let usage = |boss_prompt: u64, coder_prompt: u64| {
            let mut map = BTreeMap::new();
            map.insert(
                "boss".to_string(),
                RolePromptUsage {
                    calls: 1,
                    system_bytes: boss_prompt,
                    user_bytes: 0,
                    completion_bytes: 0,
                    latency_ms_total: 0,
                    latency_ms_max: 0,
                },
            );
            map.insert(
                "code".to_string(),
                RolePromptUsage {
                    calls: 2,
                    system_bytes: coder_prompt,
                    user_bytes: 0,
                    completion_bytes: 0,
                    latency_ms_total: 0,
                    latency_ms_max: 0,
                },
            );
            Some(map)
        };
        make("run-recent", now - 86_400_000, usage(1_000, 8_000));
        make("run-old", now - 40 * 86_400_000, usage(1_000, 4_000));
        make("run-unknown", now - 86_400_000, None);

        let meter30 = savings_meter(&root, Some(30), now);
        assert_eq!(meter30.period, "30d");
        assert_eq!(meter30.entries.len(), 1);
        assert_eq!(meter30.excluded_unknown_usage, 1);
        assert_eq!(meter30.totals.saved_estimate_bytes, 8_000);
        assert_eq!(meter30.totals.saved_estimate_tokens, 2_000);
        assert_eq!(meter30.kind, "estimate");
        assert!(meter30
            .label()
            .contains("estimated ~2000 tokens saved in last 30 days"));
        assert!(meter30.label().contains("not measured"));

        let meter_all = savings_meter(&root, None, now);
        assert_eq!(meter_all.entries.len(), 2);
        assert_eq!(meter_all.totals.saved_estimate_bytes, 12_000);

        let meter7 = savings_meter(&root, Some(7), now);
        assert_eq!(meter7.entries.len(), 1);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn savings_meter_must_not_lag_record_or_model_call_events() {
        // ADR-556: the meter twin of ADR-554. The digest
        // usage floors at the per-role, per-field union
        // of record and ModelCall events, but the savings
        // meter still aggregated the records alone, so a
        // terminal record whose usage lagged its log (a
        // checkpoint snapshot finalized beside later
        // attempts, an imported record beside a fuller
        // log) certified the smaller Boss/coder split,
        // and a record stating no usage beside a log
        // stating every attempt was excluded as unknown
        // while its own digest stated the usage. Neither
        // source lags the other by writer design alone
        // (ADR-554): the planner counts each attempt
        // before the wire and stamps the terminal record
        // from that count, the sink accumulates the same
        // attempts from their ModelCall events into
        // checkpoint records, and both seed from the base
        // record on resume, so every stated field is a
        // floor on the attempts that happened. Fixed at
        // the meter boundary with the same floor union
        // the digest states, one derivation for both
        // surfaces: a run is excluded as unknown only
        // when neither its record nor its log states
        // usage, a missing or unreadable log beside a
        // stated record keeps the record (the floor
        // raises, never lowers), and a ModelCall the
        // loader skips as nameless floors nothing.
        let now = 100 * 86_400_000u64;
        let usage = |calls: u64, prompt_bytes: u64| RolePromptUsage {
            calls,
            system_bytes: prompt_bytes,
            user_bytes: 0,
            completion_bytes: 0,
            latency_ms_total: 0,
            latency_ms_max: 0,
        };
        let call = |run_id: &str, role: &str, prompt_bytes: u64| {
            AgentEvent::new(
                run_id,
                1,
                10,
                AgentEventKind::ModelCall {
                    role: role.to_string(),
                    model: "model-x".to_string(),
                    system_bytes: prompt_bytes,
                    user_bytes: 0,
                    completion_bytes: 0,
                    latency_ms: 0,
                    succeeded: true,
                },
            )
        };
        // Seed one terminal record beside its log in its
        // own registry, the way a stranger checkout seeds
        // both files, and read the meter over it.
        let seed = |tag: &str,
                    stated: Option<Vec<(&str, RolePromptUsage)>>,
                    events: Vec<AgentEvent>| {
            let root = temp_root(tag);
            let run_id = format!("run-{tag}");
            let finished = now - 86_400_000;
            let mut record = RunRecord::new(&run_id, "task", "code");
            record.status = RunStatus::Ok;
            record.created_at_ms = finished;
            record.started_at_ms = finished;
            record.last_heartbeat_ms = finished;
            record.finished_at_ms = Some(finished);
            record.usage_by_role = stated.map(|pairs| {
                pairs
                    .into_iter()
                    .map(|(role, usage)| (role.to_string(), usage))
                    .collect()
            });
            save_record(&root, &record).unwrap();
            if !events.is_empty() {
                std::fs::create_dir_all(runs_dir(&root)).unwrap();
                let lines: Vec<String> = events.iter().map(|event| event.to_json_line()).collect();
                std::fs::write(events_path(&root, &run_id), lines.join("\n") + "\n").unwrap();
            }
            let meter = savings_meter(&root, None, now);
            let _ = std::fs::remove_dir_all(&root);
            meter
        };
        // Entries, excluded-unknown, and the split the
        // meter certifies: Boss calls and prompt bytes,
        // coder calls and prompt bytes.
        type MeterShape = (usize, usize, u64, u64, u64, u64);
        let stated = |meter: &SavingsMeter| -> MeterShape {
            (
                meter.entries.len(),
                meter.excluded_unknown_usage,
                meter.totals.boss_calls,
                meter.totals.boss_prompt_bytes,
                meter.totals.coder_calls,
                meter.totals.coder_prompt_bytes,
            )
        };
        let mut shapes: Vec<(MeterShape, MeterShape)> = Vec::new();
        // Each source ahead on different fields, and a
        // Boss seat stated only by the record beside
        // coder events: every field floors at the
        // higher stated value.
        let meter = seed(
            "meter-field-floors",
            Some(vec![("boss", usage(2, 2_000)), ("code", usage(5, 1_000))]),
            vec![
                call("run-meter-field-floors", "code", 2_000),
                call("run-meter-field-floors", "code", 2_000),
            ],
        );
        shapes.push((stated(&meter), (1, 0, 2, 2_000, 5, 4_000)));
        // No recorded usage beside a log stating every
        // attempt: the run binds instead of reading
        // excluded-unknown beside its own digest.
        let meter = seed(
            "meter-events-only",
            None,
            vec![
                call("run-meter-events-only", "boss", 1_000),
                call("run-meter-events-only", "code", 4_000),
                call("run-meter-events-only", "code", 4_000),
            ],
        );
        shapes.push((stated(&meter), (1, 0, 1, 1_000, 2, 8_000)));
        // Recorded empty beside events: the events
        // state the attempts the empty map denies.
        let meter = seed(
            "meter-empty-beside-events",
            Some(Vec::new()),
            vec![call("run-meter-empty-beside-events", "code", 4_000)],
        );
        shapes.push((stated(&meter), (1, 0, 0, 0, 1, 4_000)));
        // Survivors bind as before: a record ahead of
        // its log, a stated record beside no log, a
        // recorded empty beside no events, unknown
        // beside neither source, and a ModelCall the
        // loader skips as nameless floors nothing.
        let meter = seed(
            "meter-record-ahead",
            Some(vec![("boss", usage(2, 2_000)), ("code", usage(5, 8_000))]),
            vec![call("run-meter-record-ahead", "code", 1_000)],
        );
        shapes.push((stated(&meter), (1, 0, 2, 2_000, 5, 8_000)));
        let meter = seed(
            "meter-record-only",
            Some(vec![("boss", usage(1, 1_000)), ("code", usage(2, 8_000))]),
            Vec::new(),
        );
        shapes.push((stated(&meter), (1, 0, 1, 1_000, 2, 8_000)));
        let meter = seed("meter-recorded-zero", Some(Vec::new()), Vec::new());
        shapes.push((stated(&meter), (1, 0, 0, 0, 0, 0)));
        let meter = seed("meter-unknown", None, Vec::new());
        shapes.push((stated(&meter), (0, 1, 0, 0, 0, 0)));
        let meter = seed(
            "meter-skipped",
            None,
            vec![call("run-meter-skipped", "", 8_000)],
        );
        shapes.push((stated(&meter), (0, 1, 0, 0, 0, 0)));
        let lagging: Vec<_> = shapes
            .iter()
            .filter(|(actual, wanted)| actual != wanted)
            .collect();
        assert!(
            lagging.is_empty(),
            "savings meter lagging a stated source: {lagging:?}"
        );
    }

    #[test]
    fn run_registry_directory_shape_is_stated_not_an_empty_registry() {
        // ADR-395: ADR-391 stated a listed record the loader
        // refuses, but the registry directory itself reading
        // as a file or symlink listed no ids at all, so the
        // runs list and savings meter read as a fresh empty
        // workspace at success while status refused the same
        // shape. A missing registry is still a fresh empty
        // one; a present one that cannot be listed states
        // itself beside the empty rows.
        let root = temp_root("registry-shape");
        let clean = savings_meter(&root, None, now_ms());
        assert!(clean.entries.is_empty());
        assert!(!clean.label().contains("registry"), "{}", clean.label());
        let clean_scan = scan_run_records(&root);
        assert!(clean_scan.records.is_empty());
        assert!(clean_scan.unreadable.is_empty());
        assert!(clean_scan.registry_error.is_none());
        std::fs::write(runs_dir(&root), "not a directory\n").unwrap();
        let scan = scan_run_records(&root);
        assert!(scan.records.is_empty());
        assert!(scan.unreadable.is_empty());
        let registry_error = scan.registry_error.expect("registry shape stated");
        assert!(registry_error.contains("agent_runs"), "{registry_error}");
        assert!(
            registry_error.contains("not a directory"),
            "{registry_error}"
        );
        let meter = savings_meter(&root, None, now_ms());
        assert_eq!(
            meter.registry_error.as_deref(),
            Some(registry_error.as_str())
        );
        assert!(meter.entries.is_empty());
        assert!(
            meter.label().contains("run registry unreadable"),
            "{}",
            meter.label()
        );
        assert!(
            meter.label().contains("not a directory"),
            "{}",
            meter.label()
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn misplaced_run_record_files_are_stated_never_dropped() {
        // ADR-411: ADR-391 stated a listed record the loader
        // refuses and ADR-395 stated a registry directory that
        // cannot be listed, but listing judged only top-level
        // regular `<id>.json` files and filtered every other
        // entry out before any error could name it, so a record
        // stated one folder down, with a case-variant or backup
        // suffix, under an id no caller may address, or as a
        // folder or symlink wearing a record name never entered
        // the runs list, the savings meter, or a sync bundle,
        // and each surface read as a smaller or empty registry
        // at success. The chats registry closed the same shape
        // in ADR-408.
        let root = temp_root("misplaced-records");
        let dir = runs_dir(&root);
        std::fs::create_dir_all(dir.join("sub")).unwrap();
        std::fs::create_dir_all(dir.join("snapshots")).unwrap();
        std::fs::create_dir_all(dir.join("folder.json")).unwrap();
        save_record(&root, &RunRecord::new("run-good", "task", "code")).unwrap();
        for rel in [
            "sub/nested.json",
            "run-upper.JSON",
            "run-backup.json.bak",
            "my.run.json",
            "snapshots/run-good.json",
            "gate-baseline.json",
            "graph-cache.json",
            "run-good.plan.json",
            "run-good.events.jsonl",
            "run-good.session.jsonl",
            "run-good.cancel",
            ".lock",
            "notes.txt",
        ] {
            std::fs::write(dir.join(rel), "{}\n").unwrap();
        }
        std::fs::create_dir_all(dir.join("empty")).unwrap();
        let scan = scan_run_records(&root);
        assert_eq!(scan.records.len(), 1, "the readable record still binds");
        assert_eq!(scan.records[0].run_id, "run-good");
        assert!(scan.registry_error.is_none(), "{:?}", scan.registry_error);
        let misplaced: Vec<&str> = scan
            .unreadable
            .iter()
            .map(|record| record.run_id.as_str())
            .collect();
        assert_eq!(
            misplaced,
            vec![
                "folder.json",
                "my.run.json",
                "run-backup.json.bak",
                "run-upper.JSON",
                "sub/nested.json",
            ],
            "every stated record that cannot bind is named, and the              caches, plan, events, session, cancel marker, lock,              snapshot, stray, and empty folder state no record"
        );
        for record in &scan.unreadable {
            assert_eq!(record.code, "run_record_misplaced");
            assert!(record.message.contains("cannot bind"), "{}", record.message);
            assert!(
                record.message.contains(".ai/agent_runs/"),
                "{}",
                record.message
            );
        }
        // The savings meter excludes them by count, never by
        // silence.
        let meter = savings_meter(&root, None, now_ms());
        assert_eq!(meter.excluded_unreadable_records, 5);
        // The before-image store wearing a plain-file shape
        // states itself the same way.
        std::fs::remove_dir_all(dir.join("snapshots")).unwrap();
        std::fs::write(dir.join("snapshots"), "not a folder\n").unwrap();
        let scan = scan_run_records(&root);
        assert!(
            scan.unreadable
                .iter()
                .any(|record| record.run_id == "snapshots"
                    && record.code == "run_record_misplaced"),
            "{:?}",
            scan.unreadable
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn misplaced_run_sidecar_files_are_stated_never_dropped() {
        // ADR-413: ADR-411 judged stated record files, but a
        // stated event log, checkpoint session, or cancel
        // marker in a shape no loader probes was still filtered
        // out, so the runs list and savings meter read as a
        // complete registry and sync export carried a bundle
        // without the stated sidecar, all at success.
        let root = temp_root("misplaced-sidecars");
        let dir = runs_dir(&root);
        std::fs::create_dir_all(dir.join("sub")).unwrap();
        std::fs::create_dir_all(dir.join("snapshots")).unwrap();
        std::fs::create_dir_all(dir.join("folder.events.jsonl")).unwrap();
        save_record(&root, &RunRecord::new("run-good", "task", "code")).unwrap();
        for rel in [
            "run-good.events.jsonl",
            "run-good.session.jsonl",
            "run-good.cancel",
            "run-good.plan.json",
            "gate-baseline.json",
            "snapshots/run-good.json",
            "notes.txt",
            "sub/run-nested.events.jsonl",
            "run-upper.events.JSONL",
            "run-backup.session.jsonl.bak",
            "my.run.cancel",
            "run-good.cancel.bak",
            "snapshots/run-good.cancel",
        ] {
            std::fs::write(dir.join(rel), "{}\n").unwrap();
        }
        std::fs::create_dir_all(dir.join("empty")).unwrap();
        let scan = scan_run_records(&root);
        assert_eq!(scan.records.len(), 1, "the readable record still binds");
        assert!(scan.registry_error.is_none(), "{:?}", scan.registry_error);
        let misplaced: Vec<&str> = scan
            .unreadable
            .iter()
            .map(|record| record.run_id.as_str())
            .collect();
        assert_eq!(
            misplaced,
            vec![
                "folder.events.jsonl",
                "my.run.cancel",
                "run-backup.session.jsonl.bak",
                "run-good.cancel.bak",
                "run-upper.events.JSONL",
                "snapshots/run-good.cancel",
                "sub/run-nested.events.jsonl",
            ],
            "every stated sidecar that cannot bind is named, and the              binding sidecars, plan, cache, snapshot, stray, and              empty folder state no misplaced file"
        );
        for record in &scan.unreadable {
            assert_eq!(record.code, "run_record_misplaced");
            assert!(record.message.contains("cannot bind"), "{}", record.message);
            assert!(
                record.message.contains("<id>.events.jsonl"),
                "{}",
                record.message
            );
            assert!(
                record.message.contains("<id>.session.jsonl"),
                "{}",
                record.message
            );
            assert!(record.message.contains("<id>.cancel"), "{}", record.message);
        }
        let meter = savings_meter(&root, None, now_ms());
        assert_eq!(meter.excluded_unreadable_records, 7);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn duplicate_keys_in_recorded_run_files_fail_closed() {
        // ADR-251: the recorded-run census ADR-242/245/248
        // left open. Serde's derive rejects a repeated known
        // scalar field, but the record's maps last-wins: a
        // repeated role in `cost_by_role` reset recorded
        // spend to the second copy (resume per-role caps read
        // it), a repeated `fallback_models` role swapped the
        // sticky fallback a resume restores, the snapshot
        // store's file map swapped a before-image, an event
        // line's model map swapped the recorded model, and
        // the session checkpoint parses through a free-form
        // value first, so even `id` last-wins before the
        // integrity hashes are checked. Every recorded file
        // a run owns now refuses a repeated key wholesale,
        // exactly as the envelope/MCP/finder boundaries do.
        let root = temp_root("duplicate-recorded-keys");
        let mut record = RunRecord::new("run-dup", "task {\"coder\":1,\"coder\":2}", "code");
        // ADR-516: the stated total covers the per-role spend.
        record.cost_micros = 900;
        record.cost_by_role.insert("coder".to_string(), 900);
        record
            .fallback_models
            .insert("code".to_string(), "fallback-model".to_string());
        save_record(&root, &record).unwrap();
        // Key-shaped text inside the task string is content.
        assert_eq!(
            load_record(&root, "run-dup").unwrap().cost_by_role["coder"],
            900
        );
        let path = record_path(&root, "run-dup");
        let clean = std::fs::read_to_string(&path).unwrap();
        for (shape, edited) in [
            (
                "repeated cost role resets spend",
                clean.replace("\"coder\": 900", "\"coder\": 900, \"coder\": 0"),
            ),
            (
                "escaped spelling duplicates the cost role",
                clean.replace("\"coder\": 900", "\"coder\": 900, \"cod\\u0065r\": 0"),
            ),
            (
                "repeated fallback role swaps the model",
                clean.replace(
                    "\"code\": \"fallback-model\"",
                    "\"code\": \"fallback-model\", \"code\": \"primary-model\"",
                ),
            ),
        ] {
            assert_ne!(edited, clean, "{shape}: fixture must edit the record");
            std::fs::write(&path, &edited).unwrap();
            let error = load_record(&root, "run-dup").unwrap_err();
            assert_eq!(error.code, "run_record_corrupt", "{shape}");
            assert!(
                error.message.contains("duplicate"),
                "{shape}: {}",
                error.message
            );
        }
        std::fs::write(&path, &clean).unwrap();
        assert!(load_record(&root, "run-dup").is_ok());

        // Snapshot store: a repeated file path is unreadable,
        // never diffed from and never overwritten.
        let snap_path = snapshots_path(&root, "run-dup");
        std::fs::create_dir_all(snap_path.parent().unwrap()).unwrap();
        std::fs::write(
            &snap_path,
            "{\"files\":{\"src/a.rs\":{\"before\":\"real\"},\"src/a.rs\":{\"before\":\"forged\"}}}",
        )
        .unwrap();
        let (store, unreadable) = load_snapshot_store(&root, &snap_path);
        assert!(unreadable && store.files.is_empty());
        std::fs::write(
            &snap_path,
            "{\"files\":{\"src/a.rs\":{\"before\":\"real\"}}}",
        )
        .unwrap();
        let (store, unreadable) = load_snapshot_store(&root, &snap_path);
        assert!(!unreadable && store.files["src/a.rs"].before.as_deref() == Some("real"));

        // Event log: a duplicate-key line is skipped and
        // counted like any malformed line; the clean line
        // beside it still replays.
        let clean_event = AgentEvent::new(
            "run-dup",
            0,
            1,
            AgentEventKind::RunResumed {
                from_step: 0,
                reason: "resuming from checkpoint at step 0".to_string(),
            },
        )
        .to_json_line();
        let dup_event = "{\"run_id\":\"run-dup\",\"step\":0,\"at_ms\":1,\"type\":\"run_started\",\"task\":\"t\",\"mode\":\"code\",\"models\":{\"code\":\"m1\",\"code\":\"m2\"},\"max_steps\":1,\"max_cost_micros\":1,\"run_timeout_ms\":1}";
        std::fs::write(
            events_path(&root, "run-dup"),
            format!("{clean_event}\n{dup_event}\n"),
        )
        .unwrap();
        let (events, skipped) = read_events(&root, "run-dup").unwrap();
        assert_eq!((events.len(), skipped), (1, 1));

        // Session checkpoint: a repeated `id` refuses even
        // when the surviving copy's hashes verify.
        save_checkpoint_session(&root, "run-dup", &checkpoint_session()).unwrap();
        assert!(load_checkpoint_session(&root, "run-dup").is_ok());
        let raw = std::fs::read_to_string(session_path(&root, "run-dup")).unwrap();
        let edited = raw.replacen("{\"id\":1,", "{\"id\":999,\"id\":1,", 1);
        assert_ne!(edited, raw, "fixture must edit the checkpoint line");
        std::fs::write(session_path(&root, "run-dup"), &edited).unwrap();
        assert_eq!(
            load_checkpoint_session(&root, "run-dup").unwrap_err().code,
            "run_checkpoint_corrupt"
        );
        assert!(!has_usable_checkpoint(&root, "run-dup"));
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn lock_heartbeat_refuses_duplicate_keys() {
        // ADR-256: touch_lock_file read the lock as a free-form
        // value, bypassing parse_run_lock, so a lock naming a
        // victim run/pid first and this run/pid second read as
        // ours and the heartbeat rewrite collapsed it into a
        // lock this run then owned.
        let root = temp_root("lock-dup-touch");
        std::fs::create_dir_all(runs_dir(&root)).unwrap();
        let pid = std::process::id();
        let payload = format!(
            "{{\"pid\":1,\"pid\":{pid},\"run_id\":\"run-victim\",\"run_id\":\"run-ours\",\"holder\":\"x\",\"acquired_at_ms\":1,\"heartbeat_ms\":1}}"
        );
        std::fs::write(run_lock_path(&root), &payload).unwrap();
        touch_lock_file(&run_lock_path(&root), "run-ours");
        assert_eq!(
            std::fs::read_to_string(run_lock_path(&root)).unwrap(),
            payload,
            "ambiguous lock must be left byte-identical"
        );
        // A clean lock naming this run still heartbeats.
        let clean = format!(
            "{{\"pid\":{pid},\"run_id\":\"run-ours\",\"holder\":\"x\",\"acquired_at_ms\":1,\"heartbeat_ms\":1}}"
        );
        std::fs::write(run_lock_path(&root), &clean).unwrap();
        touch_lock_file(&run_lock_path(&root), "run-ours");
        assert_ne!(
            std::fs::read_to_string(run_lock_path(&root)).unwrap(),
            clean
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn stated_detail_event_must_state_the_evidence_its_writer_took() {
        // ADR-597: a repair, switch, refusal, or stop
        // event states the evidence its writer took.
        // The boundary judged the attempt, trigger,
        // shape, and naming beside the detail, never
        // the detail itself, so a crafted log stating
        // a fallback, repair, extraction, rejection,
        // budget stop, context refusal, and protocol
        // surrender under no stated reason or detail
        // read clean, and the digest counted each
        // beside a replay certifying evidence no
        // writer took. Every writer stamps a stated
        // classification, upstream failure, or exact
        // refusal wording; a padded detail stated
        // verbatim binds as before.
        let root = temp_root("event-stated-detail");
        let event = |kind: AgentEventKind| AgentEvent::new("run-detail", 1, 11, kind);
        let kinds = |detail: &str| {
            vec![
                AgentEventKind::FallbackUsed {
                    role: "code".to_string(),
                    failed_model: "model-a".to_string(),
                    reason: detail.to_string(),
                    next_model: "model-b".to_string(),
                },
                AgentEventKind::JsonRepair {
                    role: "code".to_string(),
                    attempt: 1,
                    succeeded: true,
                    detail: detail.to_string(),
                },
                AgentEventKind::TruncationRecovery {
                    role: "code".to_string(),
                    attempt: 1,
                    succeeded: true,
                    detail: detail.to_string(),
                },
                AgentEventKind::EmptyAction {
                    role: "code".to_string(),
                    attempt: 1,
                    succeeded: true,
                    detail: detail.to_string(),
                },
                AgentEventKind::AbortReprompt {
                    role: "code".to_string(),
                    attempt: 1,
                    succeeded: true,
                    detail: detail.to_string(),
                },
                AgentEventKind::MalformedRead {
                    role: "code".to_string(),
                    attempt: 1,
                    succeeded: true,
                    detail: detail.to_string(),
                },
                AgentEventKind::FormatBudgetExhausted {
                    role: "code".to_string(),
                    failures: 3,
                    detail: detail.to_string(),
                },
                AgentEventKind::JsonExtraction {
                    role: "code".to_string(),
                    discarded_bytes: 0,
                    detail: detail.to_string(),
                },
                AgentEventKind::EnvelopeRejected {
                    role: "code".to_string(),
                    field: "thought".to_string(),
                    detail: detail.to_string(),
                },
                AgentEventKind::TransportRetryBudgetExhausted {
                    role: "code".to_string(),
                    budget_ms: 10_000,
                    spent_ms: 10_000,
                    detail: detail.to_string(),
                },
                AgentEventKind::ContextBudgetExceeded {
                    role: "code".to_string(),
                    model: "model-a".to_string(),
                    prompt_bytes: 400,
                    estimated_prompt_tokens: 100,
                    output_cap_tokens: 10,
                    window_tokens: 50,
                    detail: detail.to_string(),
                },
                AgentEventKind::ContextWindowUnknown {
                    role: "code".to_string(),
                    model: "model-a".to_string(),
                    detail: detail.to_string(),
                },
                AgentEventKind::ProtocolTermination {
                    role: "code".to_string(),
                    shape: "empty_content".to_string(),
                    attempt: 1,
                    detail: detail.to_string(),
                },
            ]
        };
        std::fs::create_dir_all(runs_dir(&root)).unwrap();
        let lines: Vec<String> = kinds(" ")
            .into_iter()
            .chain(kinds("stated evidence"))
            .map(|kind| event(kind).to_json_line())
            .collect();
        std::fs::write(events_path(&root, "run-detail"), lines.join("\n") + "\n").unwrap();
        let (events, skipped) = read_events(&root, "run-detail").unwrap();
        assert_eq!(events.len(), 13, "only the stated-evidence events bind");
        assert_eq!(
            skipped, 13,
            "the blank-evidence shapes are skipped and counted"
        );
        // The writer side refuses the same shapes: an
        // append the loader would skip is never persisted.
        append_event(&root, "run-detail", &event(kinds("").remove(0)));
        let (events, skipped) = read_events(&root, "run-detail").unwrap();
        assert_eq!(events.len(), 13);
        assert_eq!(skipped, 13);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn plan_finished_event_must_state_files_inside_the_workspace() {
        // ADR-598: a plan finish states the files
        // its writer recorded, as a terminal event
        // states the files its writer wrote
        // (ADR-590) and a plan record states its
        // steps' files (ADR-591). The plan-event
        // boundary judged the finish status, done
        // count, and files stated once each, never
        // the files themselves, so a crafted log
        // stating a plan finished beside
        // ../outside.rs and /etc/passwd read clean,
        // and the replay certified a plan touching
        // files outside the boundary check_write
        // refuses. The writers stamp the plan
        // record's deduplicated touched files, each
        // a confined workspace-relative path. A
        // ./-prefixed, separator-variant, padded, or
        // secret-named path binds as before.
        let root = temp_root("event-plan-files");
        let finished = |file: &str| {
            AgentEvent::new(
                "run-plan-files",
                2,
                11,
                AgentEventKind::PlanFinished {
                    status: "done".to_string(),
                    steps_done: 2,
                    cost_micros: 10,
                    files_touched: vec![file.to_string()],
                },
            )
        };
        std::fs::create_dir_all(runs_dir(&root)).unwrap();
        let lines: Vec<String> = [
            "../outside.rs",
            "/etc/passwd",
            "src/../../outside.rs",
            "C:file.rs",
            "file.rs:stream",
            "..\\outside.rs",
            ".",
            "src/..",
            "src/lib.rs",
            "./src/lib.rs",
            " src/lib.rs ",
            ".env",
            "src\\lib.rs",
        ]
        .iter()
        .map(|file| finished(file).to_json_line())
        .collect();
        std::fs::write(
            events_path(&root, "run-plan-files"),
            lines.join("\n") + "\n",
        )
        .unwrap();
        let (events, skipped) = read_events(&root, "run-plan-files").unwrap();
        assert_eq!(events.len(), 5, "only the confined files bind");
        assert_eq!(skipped, 8, "the escaped files are skipped and counted");
        // The writer side refuses the same shapes: an
        // append the loader would skip is never persisted.
        append_event(&root, "run-plan-files", &finished("../outside.rs"));
        let (events, skipped) = read_events(&root, "run-plan-files").unwrap();
        assert_eq!(events.len(), 5);
        assert_eq!(skipped, 8);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn terminal_summary_must_state_counts_its_detail_bounds() {
        // ADR-599: the embedded digest states counts
        // its own detail bounds, beside the ending
        // ADR-581 judges and the trio ADR-596 judges.
        // The boundary judged the digest beside the
        // ending, never the digest beside itself, so
        // a crafted log stating fallback detail
        // beside no fallback, a nonstandard retry
        // beside no declared spec, nine verified
        // finder locations beside one dispatch, an
        // ok digest beside an open item, and a
        // receipt no slice minted read clean, and
        // the replay certified a digest no writer
        // built. The one builder caps each detail
        // list at the first three stated entries,
        // counts a nonstandard retry only inside a
        // declared spec, verifies at most the eight
        // claimed locations a dispatch allows,
        // truncates its lines at twenty under its
        // headline, states one open item beside a
        // non-ok ending and none beside ok, and
        // embeds only receipts the log validated.
        // Boundary counts, a stated detail list
        // shorter than its count (the pre-detail
        // shape), and a valid embedded receipt bind
        // as before; the headline, line, and
        // open-item wording stays stated.
        let root = temp_root("event-terminal-summary-counts");
        let mut record = RunRecord::new("run-summary-counts", "do a thing", "code");
        record.status = RunStatus::Error;
        record.steps = 1;
        record.patches = 1;
        record.verifications = 1;
        record.cost_micros = 100;
        record.duration_ms = 50;
        record.files_touched = vec!["src/lib.rs".to_string()];
        record.error = Some("ended".to_string());
        record.error_kind = Some("error".to_string());
        record.stop_reason = Some(StopReason::Other);
        record.failure_category = Some(FailureCategory::Unclassified);
        record.finished_at_ms = Some(record.started_at_ms);
        save_record(&root, &record).unwrap();
        let base = summarize_run(&root, "run-summary-counts").unwrap();
        let detail = base.next_action_detail.clone();
        let finished = |ok: bool, summary: RunSummary| {
            AgentEvent::new(
                "run-summary-counts",
                1,
                11,
                AgentEventKind::RunFinished {
                    status: if ok { "ok" } else { "error" }.to_string(),
                    steps: 1,
                    patches: 1,
                    verifications: 1,
                    cost_micros: 100,
                    duration_ms: 50,
                    files_touched: vec!["src/lib.rs".to_string()],
                    error: (!ok).then(|| "ended".to_string()),
                    error_kind: (!ok).then(|| "error".to_string()),
                    stop_reason: if ok {
                        StopReason::Complete
                    } else {
                        StopReason::Other
                    },
                    budget_kind: None,
                    failure_category: (!ok).then_some(FailureCategory::Unclassified),
                    next_action: if ok {
                        NextAction::NoneComplete
                    } else {
                        NextAction::Inspect
                    },
                    next_action_detail: if ok {
                        "run complete".to_string()
                    } else {
                        detail.clone()
                    },
                    summary: Some(Box::new(summary)),
                },
            )
        };
        let receipt = |patches: u32| SliceReceipt {
            step: 1,
            action: "patch src/lib.rs".to_string(),
            outcome: "applied".to_string(),
            models: vec!["coder:free".to_string()],
            calls: 1,
            failed_calls: 0,
            prompt_bytes: 1_000,
            completion_bytes: 50,
            boss_calls: 0,
            boss_prompt_bytes: 0,
            boss_completion_bytes: 0,
            coder_calls: 1,
            coder_prompt_bytes: 1_000,
            coder_completion_bytes: 50,
            latency_ms_total: 900,
            latency_ms_max: 900,
            patches,
            gate_command: None,
            gate_passed: None,
            gate_tree: None,
            cost_state: CostState::Measured,
            measured_cost_micros: Some(100),
            priced_calls: 1,
            unknown_cost_calls: 0,
            quota_signals: Vec::new(),
            detail: String::new(),
        };
        let mut boundary = base.clone();
        // ADR-601: the boundary counters state
        // the events they counted.
        boundary.events_seen = 12;
        boundary.fallbacks_used = 5;
        boundary.fallback_detail = vec![
            "code: a -> b (x)".to_string(),
            "code: b -> c (x)".to_string(),
            "code: c -> d (x)".to_string(),
        ];
        boundary.budget_downgrades = 2;
        boundary.budget_downgrade_detail =
            vec!["code: a -> b".to_string(), "debug: a -> b".to_string()];
        boundary.slice_specs_declared = 3;
        boundary.slice_specs_nonstandard_retry = 3;
        boundary.finder_dispatches = 2;
        boundary.finder_verified = 9;
        boundary.finder_dropped = 7;
        while boundary.lines.len() < 20 {
            boundary.lines.push("stated line".to_string());
        }
        boundary.slice_receipts = vec![receipt(1)];
        // ADR-600: a receipted call states its total.
        boundary.model_calls = Some(1);
        boundary.prompt_bytes = Some(1_000);
        boundary.completion_bytes = Some(50);
        let mut ok_summary = base.clone();
        ok_summary.status = "ok".to_string();
        ok_summary.error = None;
        ok_summary.error_kind = None;
        ok_summary.stop_reason = StopReason::Complete;
        ok_summary.failure_category = None;
        ok_summary.next_action = NextAction::NoneComplete;
        ok_summary.next_action_detail = "run complete".to_string();
        ok_summary.open_items.clear();
        let mut short_detail = base.clone();
        short_detail.events_seen = 4;
        short_detail.fallbacks_used = 2;
        short_detail.budget_downgrades = 2;
        let stated = [
            finished(false, base.clone()),
            finished(false, boundary),
            finished(true, ok_summary.clone()),
            finished(false, short_detail),
        ];
        let mutated = |change: &dyn Fn(&mut RunSummary)| {
            let mut summary = base.clone();
            change(&mut summary);
            finished(false, summary)
        };
        let mut ok_open = ok_summary;
        ok_open.open_items = vec!["resume it".to_string()];
        let impossible = [
            mutated(&|s| s.fallback_detail = vec!["code: a -> b (x)".to_string()]),
            mutated(&|s| {
                s.fallbacks_used = 9;
                s.fallback_detail = vec!["x".to_string(); 4];
            }),
            mutated(&|s| {
                s.fallbacks_used = 1;
                s.fallback_detail = vec![" ".to_string()];
            }),
            mutated(&|s| s.budget_downgrade_detail = vec!["code: a -> b".to_string()]),
            mutated(&|s| {
                s.budget_downgrades = 9;
                s.budget_downgrade_detail = vec!["x".to_string(); 4];
            }),
            mutated(&|s| {
                s.budget_downgrades = 1;
                s.budget_downgrade_detail = vec![" ".to_string()];
            }),
            mutated(&|s| {
                s.slice_specs_declared = 1;
                s.slice_specs_nonstandard_retry = 2;
            }),
            mutated(&|s| {
                s.finder_dispatches = 1;
                s.finder_verified = 9;
            }),
            mutated(&|s| {
                s.finder_dispatches = 1;
                s.finder_verified = 5;
                s.finder_dropped = 4;
            }),
            mutated(&|s| {
                while s.lines.len() < 21 {
                    s.lines.push("stated line".to_string());
                }
            }),
            mutated(&|s| s.lines.clear()),
            mutated(&|s| s.headline = " ".to_string()),
            mutated(&|s| s.lines[0] = "another headline".to_string()),
            mutated(&|s| s.open_items.clear()),
            mutated(&|s| s.open_items.push("another item".to_string())),
            mutated(&|s| s.open_items = vec![" ".to_string()]),
            finished(true, ok_open),
            mutated(&|s| s.slice_receipts = vec![receipt(2)]),
            mutated(&|s| {
                let mut bad = receipt(1);
                bad.outcome = "banana".to_string();
                s.slice_receipts = vec![bad];
            }),
        ];
        std::fs::create_dir_all(runs_dir(&root)).unwrap();
        let lines: Vec<String> = impossible
            .iter()
            .chain(stated.iter())
            .map(|event| event.to_json_line())
            .collect();
        std::fs::write(
            events_path(&root, "run-summary-counts"),
            lines.join("\n") + "\n",
        )
        .unwrap();
        let (events, skipped) = read_events(&root, "run-summary-counts").unwrap();
        assert_eq!(events.len(), stated.len(), "only the bounded digests bind");
        assert_eq!(
            skipped,
            impossible.len(),
            "the unbounded digests skip and count"
        );
        append_event(&root, "run-summary-counts", &impossible[0]);
        append_event(&root, "run-summary-counts", &impossible[16]);
        let (events, skipped) = read_events(&root, "run-summary-counts").unwrap();
        assert_eq!(events.len(), stated.len());
        assert_eq!(skipped, impossible.len());
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn terminal_summary_must_state_usage_its_maps_bound() {
        // ADR-600: the embedded digest states usage
        // its own maps bound, beside the counts
        // ADR-599 judges. The boundary judged the
        // digest beside itself for counts, never
        // for spend, models, usage, quota, or
        // savings, so a crafted log stating role
        // spend past its total, a blank model, usage
        // beside no call, totals below the usage
        // map, a quota signal no upstream stated,
        // savings no split derived, and a same-model
        // seat the map refutes read clean, and the
        // replay certified usage no writer measured.
        // The builder floors the same maps the
        // record validator judges (ADR-515/516/519),
        // states totals at or past the usage sums
        // (or a stated meter figure beside no map),
        // unions quota signals deduplicated per
        // model and kind under the classification
        // ADR-584 judges, derives savings exactly
        // from the Boss/coder split, and names only
        // seats running the Boss model. An absent
        // usage map, totals, or savings (the
        // pre-field shapes), a shorter same-model
        // list, and a truncated quota detail bind
        // as before; the measured sum beside the
        // total stays stated, since a death-lagged
        // completion can leave it past the total.
        let root = temp_root("event-terminal-summary-usage");
        let mut record = RunRecord::new("run-summary-usage", "do a thing", "code");
        record.status = RunStatus::Error;
        record.steps = 1;
        record.patches = 1;
        record.verifications = 1;
        record.cost_micros = 100;
        record.duration_ms = 50;
        record.files_touched = vec!["src/lib.rs".to_string()];
        record.error = Some("ended".to_string());
        record.error_kind = Some("error".to_string());
        record.stop_reason = Some(StopReason::Other);
        record.failure_category = Some(FailureCategory::Unclassified);
        record.finished_at_ms = Some(record.started_at_ms);
        save_record(&root, &record).unwrap();
        let base = summarize_run(&root, "run-summary-usage").unwrap();
        let detail = base.next_action_detail.clone();
        let finished = |summary: RunSummary| {
            AgentEvent::new(
                "run-summary-usage",
                1,
                11,
                AgentEventKind::RunFinished {
                    status: "error".to_string(),
                    steps: 1,
                    patches: 1,
                    verifications: 1,
                    cost_micros: 100,
                    duration_ms: 50,
                    files_touched: vec!["src/lib.rs".to_string()],
                    error: Some("ended".to_string()),
                    error_kind: Some("error".to_string()),
                    stop_reason: StopReason::Other,
                    budget_kind: None,
                    failure_category: Some(FailureCategory::Unclassified),
                    next_action: NextAction::Inspect,
                    next_action_detail: detail.clone(),
                    summary: Some(Box::new(summary)),
                },
            )
        };
        let usage = |calls: u64, system: u64, user: u64, completion: u64, total: u64, max: u64| {
            RolePromptUsage {
                calls,
                system_bytes: system,
                user_bytes: user,
                completion_bytes: completion,
                latency_ms_total: total,
                latency_ms_max: max,
            }
        };
        let mut full = base.clone();
        // ADR-606: the embedded receipt states
        // the event it was counted from.
        full.events_seen = 1;
        full.cost_by_role = BTreeMap::from([("boss".to_string(), 40), ("code".to_string(), 60)]);
        full.models_used = BTreeMap::from([
            ("boss".to_string(), "model-a".to_string()),
            ("code".to_string(), "model-a".to_string()),
            ("debug".to_string(), "model-b".to_string()),
        ]);
        full.same_model_roles = vec!["code".to_string()];
        full.usage_by_role = Some(BTreeMap::from([
            ("boss".to_string(), usage(1, 100, 900, 50, 900, 900)),
            ("code".to_string(), usage(2, 200, 800, 100, 1_000, 600)),
        ]));
        full.model_calls = Some(3);
        full.prompt_bytes = Some(2_000);
        full.completion_bytes = Some(150);
        full.savings = Some(SavingsEstimate::from_split(1, 1_000, 50, 2, 1_000, 100));
        full.quota_signals = vec![QuotaSignal {
            model: "model-a".to_string(),
            kind: "rate_limited".to_string(),
            detail: "http 429 too many requests".to_string(),
        }];
        full.slice_receipts = vec![SliceReceipt {
            step: 1,
            action: "patch src/lib.rs".to_string(),
            outcome: "applied".to_string(),
            models: vec!["model-a".to_string()],
            calls: 1,
            failed_calls: 0,
            prompt_bytes: 1_000,
            completion_bytes: 50,
            boss_calls: 0,
            boss_prompt_bytes: 0,
            boss_completion_bytes: 0,
            coder_calls: 1,
            coder_prompt_bytes: 1_000,
            coder_completion_bytes: 50,
            latency_ms_total: 900,
            latency_ms_max: 900,
            patches: 1,
            gate_command: None,
            gate_passed: None,
            gate_tree: None,
            cost_state: CostState::Measured,
            measured_cost_micros: Some(100),
            priced_calls: 1,
            unknown_cost_calls: 0,
            quota_signals: Vec::new(),
            detail: String::new(),
        }];
        full.unreceipted_calls = 2;
        let mut meter_only = base.clone();
        meter_only.model_calls = Some(2);
        meter_only.prompt_bytes = Some(10);
        meter_only.completion_bytes = Some(5);
        let mut empty_usage = base.clone();
        empty_usage.usage_by_role = Some(BTreeMap::new());
        empty_usage.model_calls = Some(0);
        empty_usage.prompt_bytes = Some(0);
        empty_usage.completion_bytes = Some(0);
        empty_usage.savings = Some(SavingsEstimate::from_split(0, 0, 0, 0, 0, 0));
        let mut pre_savings = full.clone();
        pre_savings.savings = None;
        pre_savings.same_model_roles.clear();
        let stated = [
            finished(base.clone()),
            finished(full.clone()),
            finished(meter_only),
            finished(empty_usage),
            finished(pre_savings),
        ];
        let mutated = |change: &dyn Fn(&mut RunSummary)| {
            let mut summary = full.clone();
            change(&mut summary);
            finished(summary)
        };
        let signal = |kind: &str, detail: String| QuotaSignal {
            model: "model-a".to_string(),
            kind: kind.to_string(),
            detail,
        };
        let impossible = [
            mutated(&|s| {
                s.cost_by_role = BTreeMap::from([(" ".to_string(), 1)]);
            }),
            mutated(&|s| {
                s.cost_by_role = BTreeMap::from([(" code".to_string(), 1)]);
            }),
            mutated(&|s| {
                s.cost_by_role = BTreeMap::from([("code".to_string(), 101)]);
            }),
            mutated(&|s| {
                s.models_used = BTreeMap::from([(" ".to_string(), "model-a".to_string())]);
                s.same_model_roles.clear();
            }),
            mutated(&|s| {
                s.models_used = BTreeMap::from([("boss".to_string(), " ".to_string())]);
                s.same_model_roles.clear();
            }),
            mutated(&|s| {
                s.usage_by_role = Some(BTreeMap::from([(
                    " ".to_string(),
                    usage(1, 100, 900, 50, 900, 900),
                )]));
                s.savings = None;
            }),
            mutated(&|s| {
                s.usage_by_role = Some(BTreeMap::from([(
                    "code".to_string(),
                    usage(0, 100, 900, 50, 900, 900),
                )]));
                s.savings = None;
            }),
            mutated(&|s| {
                s.usage_by_role = Some(BTreeMap::from([(
                    "code".to_string(),
                    usage(1, 0, 900, 50, 900, 900),
                )]));
                s.savings = None;
            }),
            mutated(&|s| {
                s.usage_by_role = Some(BTreeMap::from([(
                    "code".to_string(),
                    usage(1, 100, 900, 50, 900, 901),
                )]));
                s.savings = None;
            }),
            mutated(&|s| s.model_calls = None),
            mutated(&|s| s.model_calls = Some(2)),
            mutated(&|s| s.prompt_bytes = Some(1_999)),
            mutated(&|s| s.completion_bytes = Some(149)),
            mutated(&|s| {
                s.usage_by_role = None;
                s.savings = None;
                s.model_calls = Some(0);
                s.prompt_bytes = None;
                s.completion_bytes = None;
                s.slice_receipts.clear();
                s.unreceipted_calls = 0;
            }),
            mutated(&|s| {
                s.quota_signals = vec![
                    signal("rate_limited", "http 429".to_string()),
                    signal("rate_limited", "http 429 again".to_string()),
                ];
            }),
            mutated(&|s| {
                s.quota_signals = vec![QuotaSignal {
                    model: " ".to_string(),
                    kind: "rate_limited".to_string(),
                    detail: "http 429".to_string(),
                }];
            }),
            mutated(&|s| {
                s.quota_signals = vec![signal("banana", "http 429".to_string())];
            }),
            mutated(&|s| {
                s.quota_signals = vec![signal("rate_limited", " ".to_string())];
            }),
            mutated(&|s| {
                s.quota_signals = vec![signal("rate_limited", "x".repeat(201))];
            }),
            mutated(&|s| {
                s.quota_signals = vec![signal(
                    "quota_exhausted",
                    "http 429 too many requests".to_string(),
                )];
            }),
            mutated(&|s| {
                s.quota_signals = vec![signal("rate_limited", "quota exceeded".to_string())];
            }),
            mutated(&|s| {
                s.usage_by_role = None;
                s.model_calls = Some(3);
            }),
            mutated(&|s| {
                s.savings = Some(SavingsEstimate::from_split(9, 1_000, 50, 2, 1_000, 100));
            }),
            mutated(&|s| {
                if let Some(savings) = &mut s.savings {
                    savings.kind = "measured".to_string();
                }
            }),
            mutated(&|s| {
                if let Some(savings) = &mut s.savings {
                    savings.baseline_method = "invented".to_string();
                }
            }),
            mutated(&|s| s.same_model_roles = vec!["debug".to_string()]),
            mutated(&|s| {
                s.same_model_roles = vec!["code".to_string(), "code".to_string()];
            }),
            mutated(&|s| {
                s.models_used
                    .insert("debug".to_string(), "model-a".to_string());
                s.same_model_roles = vec!["debug".to_string(), "code".to_string()];
            }),
            mutated(&|s| {
                s.slice_receipts.clear();
                s.unreceipted_calls = 1;
            }),
            mutated(&|s| s.unreceipted_calls = 3),
        ];
        std::fs::create_dir_all(runs_dir(&root)).unwrap();
        let lines: Vec<String> = impossible
            .iter()
            .chain(stated.iter())
            .map(|event| event.to_json_line())
            .collect();
        std::fs::write(
            events_path(&root, "run-summary-usage"),
            lines.join("\n") + "\n",
        )
        .unwrap();
        let (events, skipped) = read_events(&root, "run-summary-usage").unwrap();
        assert_eq!(events.len(), stated.len(), "only the bounded digests bind");
        assert_eq!(
            skipped,
            impossible.len(),
            "the unbounded digests skip and count"
        );
        append_event(&root, "run-summary-usage", &impossible[0]);
        append_event(&root, "run-summary-usage", &impossible[21]);
        let (events, skipped) = read_events(&root, "run-summary-usage").unwrap();
        assert_eq!(events.len(), stated.len());
        assert_eq!(skipped, impossible.len());
        let _ = std::fs::remove_dir_all(&root);
    }
    #[test]
    fn terminal_summary_must_state_counters_its_log_counted() {
        // ADR-601: the embedded digest states log
        // counters its own events_seen bounds,
        // beside the counts ADR-599 and the usage
        // ADR-600 judge. The boundary judged the
        // digest's detail lists and maps, never
        // the counters the builder counted from
        // the log beside the number of events it
        // saw, so a crafted log stating repairs,
        // reads, meter lines, and stale recoveries
        // beside no event seen read clean, and
        // the replay certified a digest counted
        // from a log that never held them. The
        // one builder increments each such
        // counter at most once per event it
        // counted, over disjoint kinds, and
        // stamps events_seen as that same log's
        // length, so their sum never passes it.
        // A skipped-line count, a judge-rejection
        // count floored from the record, and a
        // resume count beside no event seen bind
        // as before; they state sources beside
        // the log no boundary here re-derives.
        let root = temp_root("event-terminal-summary-counters");
        let mut record = RunRecord::new("run-summary-counters", "do a thing", "code");
        record.status = RunStatus::Error;
        record.steps = 1;
        record.patches = 1;
        record.verifications = 1;
        record.cost_micros = 100;
        record.duration_ms = 50;
        record.files_touched = vec!["src/lib.rs".to_string()];
        record.error = Some("ended".to_string());
        record.error_kind = Some("error".to_string());
        record.stop_reason = Some(StopReason::Other);
        record.failure_category = Some(FailureCategory::Unclassified);
        record.finished_at_ms = Some(record.started_at_ms);
        save_record(&root, &record).unwrap();
        let base = summarize_run(&root, "run-summary-counters").unwrap();
        assert_eq!(base.events_seen, 0);
        let detail = base.next_action_detail.clone();
        let finished = |summary: RunSummary| {
            AgentEvent::new(
                "run-summary-counters",
                1,
                11,
                AgentEventKind::RunFinished {
                    status: "error".to_string(),
                    steps: 1,
                    patches: 1,
                    verifications: 1,
                    cost_micros: 100,
                    duration_ms: 50,
                    files_touched: vec!["src/lib.rs".to_string()],
                    error: Some("ended".to_string()),
                    error_kind: Some("error".to_string()),
                    stop_reason: StopReason::Other,
                    budget_kind: None,
                    failure_category: Some(FailureCategory::Unclassified),
                    next_action: NextAction::Inspect,
                    next_action_detail: detail.clone(),
                    summary: Some(Box::new(summary)),
                },
            )
        };
        let setters: [&dyn Fn(&mut RunSummary); 21] = [
            &|s| s.fallbacks_used = 1,
            &|s| s.scope_denials = 1,
            &|s| s.cost_exceeded_events = 1,
            &|s| s.json_repairs = 1,
            &|s| s.json_extractions = 1,
            &|s| s.truncation_recoveries = 1,
            &|s| s.empty_actions = 1,
            &|s| s.protocol_terminations = 1,
            &|s| s.malformed_reads = 1,
            &|s| s.code_reads = 1,
            &|s| s.graph_queries = 1,
            &|s| s.duplicate_orientation = 1,
            &|s| s.finder_dispatches = 1,
            &|s| s.slice_specs_declared = 1,
            &|s| s.meter_boss_lines = 1,
            &|s| s.meter_escalation_lines = 1,
            &|s| s.meter_coder_lines = 1,
            &|s| s.stale_recoveries = 1,
            &|s| s.deadline_warnings = 1,
            &|s| s.completion_reviews = 1,
            &|s| s.budget_downgrades = 1,
        ];
        let mut boundary = base.clone();
        boundary.events_seen = setters.len();
        for set in setters {
            set(&mut boundary);
        }
        let mut beside_log = base.clone();
        beside_log.events_skipped = 9;
        // ADR-605: the judge count states the
        // steps that took it.
        beside_log.judge_rejections = 1;
        beside_log.resumes = 3;
        let mut exact = base.clone();
        exact.events_seen = 2;
        exact.json_repairs = 2;
        let stated = [
            finished(base.clone()),
            finished(boundary),
            finished(beside_log),
            finished(exact),
        ];
        let mutated = |change: &dyn Fn(&mut RunSummary)| {
            let mut summary = base.clone();
            change(&mut summary);
            finished(summary)
        };
        let mut impossible: Vec<AgentEvent> = setters.iter().map(|set| mutated(set)).collect();
        impossible.push(mutated(&|s| {
            s.events_seen = 2;
            s.json_repairs = 2;
            s.code_reads = 1;
        }));
        impossible.push(mutated(&|s| {
            s.events_seen = 1;
            s.fallbacks_used = 2;
        }));
        std::fs::create_dir_all(runs_dir(&root)).unwrap();
        let lines: Vec<String> = impossible
            .iter()
            .chain(stated.iter())
            .map(|event| event.to_json_line())
            .collect();
        std::fs::write(
            events_path(&root, "run-summary-counters"),
            lines.join("\n") + "\n",
        )
        .unwrap();
        let (events, skipped) = read_events(&root, "run-summary-counters").unwrap();
        assert_eq!(events.len(), stated.len(), "only the counted digests bind");
        assert_eq!(
            skipped,
            impossible.len(),
            "the uncounted digests skip and count"
        );
        append_event(&root, "run-summary-counters", &impossible[0]);
        append_event(&root, "run-summary-counters", &impossible[21]);
        let (events, skipped) = read_events(&root, "run-summary-counters").unwrap();
        assert_eq!(events.len(), stated.len());
        assert_eq!(skipped, impossible.len());
        let _ = std::fs::remove_dir_all(&root);
    }
    #[test]
    fn terminal_summary_must_state_decisions_its_builder_stamped() {
        // ADR-602: the embedded digest states the
        // gate decision strings and stated-once
        // lists its builder stamped, beside the
        // counters ADR-601 bounds. The boundary
        // judged the digest's counts, usage, and
        // counters, never its gate_baseline and
        // test_selection strings or its touched
        // and baseline-fixed lists beside
        // themselves, so a crafted log stating a
        // baseline from no source, a selection of
        // more tests than known, a touched file
        // twice, and a fixed test twice read
        // clean, and the replay certified gate
        // decisions no writer made. The one
        // builder stamps the baseline as its
        // source beside its stated detail, the
        // selection as the selected count of the
        // known total beside its reason, and
        // each list once per file or test, the
        // fixed names trimmed as the update
        // events stated them. An absent string
        // (the pre-field shape), a detail
        // carrying its own colon, a zero
        // selection, and a separator-variant
        // touched spelling bind as before; the
        // reason wording beyond stated is not
        // re-derived here.
        let root = temp_root("event-terminal-summary-decisions");
        let mut record = RunRecord::new("run-summary-decisions", "do a thing", "code");
        record.status = RunStatus::Error;
        record.steps = 1;
        record.patches = 1;
        record.verifications = 1;
        record.cost_micros = 100;
        record.duration_ms = 50;
        record.files_touched = vec!["src/lib.rs".to_string()];
        record.error = Some("ended".to_string());
        record.error_kind = Some("error".to_string());
        record.stop_reason = Some(StopReason::Other);
        record.failure_category = Some(FailureCategory::Unclassified);
        record.finished_at_ms = Some(record.started_at_ms);
        save_record(&root, &record).unwrap();
        let base = summarize_run(&root, "run-summary-decisions").unwrap();
        let detail = base.next_action_detail.clone();
        let finished = |summary: RunSummary| {
            AgentEvent::new(
                "run-summary-decisions",
                1,
                11,
                AgentEventKind::RunFinished {
                    status: "error".to_string(),
                    steps: 1,
                    patches: 1,
                    verifications: 1,
                    cost_micros: 100,
                    duration_ms: 50,
                    files_touched: vec!["src/lib.rs".to_string()],
                    error: Some("ended".to_string()),
                    error_kind: Some("error".to_string()),
                    stop_reason: StopReason::Other,
                    budget_kind: None,
                    failure_category: Some(FailureCategory::Unclassified),
                    next_action: NextAction::Inspect,
                    next_action_detail: detail.clone(),
                    summary: Some(Box::new(summary)),
                },
            )
        };
        let mut boundary = base.clone();
        // ADR-605: two touched files state two
        // patches in two steps.
        boundary.steps = 2;
        boundary.patches = 2;
        boundary.files_touched.push("src/main.rs".to_string());
        boundary.baseline_fixed_tests = vec!["tests::old".to_string(), "tests::older".to_string()];
        boundary.gate_baseline = "captured: ran the gate before the first patch".to_string();
        boundary.test_selection = "selected 3 of 40 tests first (graph-connected to 2 \
                                   changed file(s); full suite still runs before review)"
            .to_string();
        let mut stated_shapes = base.clone();
        stated_shapes.gate_baseline = "skipped: chat mode: no gate runs".to_string();
        stated_shapes.test_selection =
            "selected 0 of 0 tests first (always_full opt-out; full suite alone)".to_string();
        stated_shapes.steps = 2;
        stated_shapes.patches = 2;
        stated_shapes.files_touched.push("src\\main.rs".to_string());
        let stated = [
            finished(base.clone()),
            finished(boundary),
            finished(stated_shapes),
        ];
        let mutated = |change: &dyn Fn(&mut RunSummary)| {
            let mut summary = base.clone();
            change(&mut summary);
            finished(summary)
        };
        let impossible = [
            mutated(&|s| s.files_touched.push("src/lib.rs".to_string())),
            mutated(&|s| s.baseline_fixed_tests = vec![" ".to_string()]),
            mutated(&|s| s.baseline_fixed_tests = vec![" tests::old".to_string()]),
            mutated(&|s| {
                s.baseline_fixed_tests = vec!["tests::old".to_string(), "tests::old".to_string()]
            }),
            mutated(&|s| s.gate_baseline = "banana: ran the gate".to_string()),
            mutated(&|s| s.gate_baseline = "captured: ".to_string()),
            mutated(&|s| s.gate_baseline = "captured ran the gate".to_string()),
            mutated(&|s| s.gate_baseline = ": ran the gate".to_string()),
            mutated(&|s| s.test_selection = "selected 41 of 40 tests first (stated)".to_string()),
            mutated(&|s| s.test_selection = "selected 03 of 40 tests first (stated)".to_string()),
            mutated(&|s| s.test_selection = "selected 3 of 40 tests first ()".to_string()),
            mutated(&|s| s.test_selection = "3 of 40 selected".to_string()),
            mutated(&|s| s.test_selection = "selected 3 of 40 tests first (stated".to_string()),
        ];
        std::fs::create_dir_all(runs_dir(&root)).unwrap();
        let lines: Vec<String> = impossible
            .iter()
            .chain(stated.iter())
            .map(|event| event.to_json_line())
            .collect();
        std::fs::write(
            events_path(&root, "run-summary-decisions"),
            lines.join("\n") + "\n",
        )
        .unwrap();
        let (events, skipped) = read_events(&root, "run-summary-decisions").unwrap();
        assert_eq!(events.len(), stated.len(), "only the stamped digests bind");
        assert_eq!(
            skipped,
            impossible.len(),
            "the unstamped digests skip and count"
        );
        append_event(&root, "run-summary-decisions", &impossible[0]);
        append_event(&root, "run-summary-decisions", &impossible[8]);
        let (events, skipped) = read_events(&root, "run-summary-decisions").unwrap();
        assert_eq!(events.len(), stated.len());
        assert_eq!(skipped, impossible.len());
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn terminal_summary_must_state_an_ending_its_builder_derived() {
        // ADR-603: the embedded digest states an
        // ending its builder derived, beside the
        // decisions ADR-602 judges. The terminal
        // boundary judged the digest beside the
        // event's ending, never the digest's own
        // stop, budget kind, failure category, and
        // next action beside its status and
        // resumable flag: a crafted log stating an
        // error digest under a complete stop, a
        // budget kind beside no budget stop, a
        // transport category beside the other
        // stop, an ok digest carrying a failure
        // category, and a raise-the-budget action
        // for a run that cannot resume read clean,
        // and the replay certified an ending and a
        // next move no writer derived. The one
        // builder derives the stop and budget kind
        // from the record's terminal state, the
        // category as the exact label or the coarse
        // label its stop proves, and the next
        // action by the typed derivation over that
        // stop, kind, and honest resumability
        // (ADR-061/072/157). An absent category
        // (the pre-ADR-157 shape), a budget stop
        // stating no kind, and an inspect action
        // under no detail (the pre-ADR-072 shape)
        // bind as before; the detail wording stays
        // stated.
        let root = temp_root("event-terminal-summary-ending");
        let mut record = RunRecord::new("run-summary-ending", "do a thing", "code");
        record.status = RunStatus::Error;
        record.steps = 1;
        record.patches = 1;
        record.verifications = 1;
        record.cost_micros = 100;
        record.duration_ms = 50;
        record.files_touched = vec!["src/lib.rs".to_string()];
        record.error = Some("ended".to_string());
        record.error_kind = Some("error".to_string());
        record.stop_reason = Some(StopReason::Other);
        record.failure_category = Some(FailureCategory::Unclassified);
        record.finished_at_ms = Some(record.started_at_ms);
        save_record(&root, &record).unwrap();
        let base = summarize_run(&root, "run-summary-ending").unwrap();
        let case = |change: &dyn Fn(&mut RunSummary),
                    event_stop: StopReason,
                    event_budget: Option<BudgetKind>,
                    event_category: Option<FailureCategory>| {
            let mut summary = base.clone();
            change(&mut summary);
            AgentEvent::new(
                "run-summary-ending",
                1,
                11,
                AgentEventKind::RunFinished {
                    status: summary.status.clone(),
                    steps: 1,
                    patches: 1,
                    verifications: 1,
                    cost_micros: 100,
                    duration_ms: 50,
                    files_touched: vec!["src/lib.rs".to_string()],
                    error: summary.error.clone(),
                    error_kind: summary.error_kind.clone(),
                    stop_reason: event_stop,
                    budget_kind: event_budget,
                    failure_category: event_category,
                    next_action: summary.next_action,
                    next_action_detail: summary.next_action_detail.clone(),
                    summary: Some(Box::new(summary)),
                },
            )
        };
        let plain = |change: &dyn Fn(&mut RunSummary)| case(change, StopReason::Other, None, None);
        let ok = |s: &mut RunSummary| {
            s.status = "ok".to_string();
            s.error = None;
            s.error_kind = None;
            s.open_items.clear();
            s.next_action = NextAction::NoneComplete;
        };
        let stated = [
            plain(&|_| {}),
            case(
                &|s| {
                    s.stop_reason = StopReason::BudgetExhausted;
                    s.budget_kind = Some(BudgetKind::Cost);
                    s.failure_category = Some(FailureCategory::Budget);
                    s.error_kind = Some("cost_cap_exceeded".to_string());
                    s.resumable = true;
                    s.next_action = NextAction::RaiseBudgetThenResume;
                },
                StopReason::BudgetExhausted,
                Some(BudgetKind::Cost),
                Some(FailureCategory::Budget),
            ),
            plain(&|s| {
                s.stop_reason = StopReason::BudgetExhausted;
                s.failure_category = Some(FailureCategory::Budget);
                s.error_kind = None;
                s.resumable = true;
            }),
            case(
                &|s| {
                    ok(s);
                    s.stop_reason = StopReason::Complete;
                    s.failure_category = None;
                },
                StopReason::Complete,
                None,
                None,
            ),
            plain(&|s| {
                ok(s);
                s.next_action = NextAction::Inspect;
                s.next_action_detail.clear();
                s.failure_category = None;
            }),
            case(
                &|s| {
                    s.status = "stagnation".to_string();
                    s.error_kind = None;
                    s.stop_reason = StopReason::VerificationFailed;
                    s.failure_category = Some(FailureCategory::GateFailure);
                },
                StopReason::VerificationFailed,
                None,
                None,
            ),
            plain(&|s| {
                s.status = "stagnation".to_string();
                s.error_kind = None;
                s.failure_category = Some(FailureCategory::StagnationIdentical);
            }),
            case(
                &|s| {
                    s.status = "router_unreachable".to_string();
                    s.error_kind = Some("router_unreachable".to_string());
                    s.stop_reason = StopReason::UpstreamUnavailable;
                    s.failure_category = Some(FailureCategory::Transport);
                },
                StopReason::UpstreamUnavailable,
                None,
                Some(FailureCategory::Transport),
            ),
            case(
                &|s| {
                    s.status = "refused".to_string();
                    s.error_kind = None;
                    s.stop_reason = StopReason::UpstreamUnavailable;
                    s.failure_category = Some(FailureCategory::Transport);
                },
                StopReason::UpstreamUnavailable,
                None,
                Some(FailureCategory::Transport),
            ),
            plain(&|s| {
                s.status = "refused".to_string();
                s.error_kind = None;
            }),
            plain(&|s| s.failure_category = None),
            case(
                &|s| {
                    s.error_kind = None;
                    s.stop_reason = StopReason::Cancelled;
                    s.failure_category = Some(FailureCategory::Cancelled);
                },
                StopReason::Cancelled,
                None,
                None,
            ),
        ];
        let impossible = [
            plain(&|s| {
                s.stop_reason = StopReason::Complete;
                s.failure_category = None;
            }),
            plain(&|s| s.budget_kind = Some(BudgetKind::Cost)),
            plain(&|s| s.failure_category = Some(FailureCategory::Transport)),
            plain(&|s| s.failure_category = Some(FailureCategory::SliceCoverage)),
            plain(&|s| s.failure_category = Some(FailureCategory::Cancelled)),
            plain(&|s| {
                ok(s);
                s.stop_reason = StopReason::Complete;
                s.failure_category = Some(FailureCategory::Transport);
            }),
            plain(&|s| {
                ok(s);
                s.stop_reason = StopReason::BudgetExhausted;
                s.budget_kind = Some(BudgetKind::Cost);
                s.failure_category = None;
            }),
            plain(&|s| {
                s.status = "stagnation".to_string();
                s.error_kind = None;
                s.stop_reason = StopReason::BudgetExhausted;
                s.budget_kind = Some(BudgetKind::Cost);
                s.failure_category = Some(FailureCategory::StagnationIdentical);
            }),
            plain(&|s| {
                s.status = "router_unreachable".to_string();
                s.error_kind = None;
                s.failure_category = Some(FailureCategory::Transport);
            }),
            plain(&|s| {
                s.status = "refused".to_string();
                s.error_kind = None;
                s.stop_reason = StopReason::UpstreamUnavailable;
            }),
            case(
                &|s| {
                    s.stop_reason = StopReason::BudgetExhausted;
                    s.budget_kind = Some(BudgetKind::Cost);
                    s.failure_category = Some(FailureCategory::Budget);
                    s.error_kind = Some("cost_cap_exceeded".to_string());
                    s.next_action = NextAction::RaiseBudgetThenResume;
                },
                StopReason::BudgetExhausted,
                Some(BudgetKind::Cost),
                Some(FailureCategory::Budget),
            ),
            case(
                &|s| {
                    s.stop_reason = StopReason::BudgetExhausted;
                    s.budget_kind = Some(BudgetKind::Cost);
                    s.failure_category = Some(FailureCategory::Budget);
                    s.error_kind = Some("cost_cap_exceeded".to_string());
                    s.resumable = true;
                },
                StopReason::BudgetExhausted,
                Some(BudgetKind::Cost),
                Some(FailureCategory::Budget),
            ),
            case(
                &|s| {
                    s.error_kind = None;
                    s.stop_reason = StopReason::UpstreamUnavailable;
                    s.failure_category = Some(FailureCategory::Transport);
                    s.resumable = true;
                },
                StopReason::UpstreamUnavailable,
                None,
                Some(FailureCategory::Transport),
            ),
            plain(&|s| {
                ok(s);
                s.failure_category = None;
            }),
            plain(&|s| {
                s.status = "stagnation".to_string();
                s.error_kind = None;
                s.failure_category = Some(FailureCategory::GateFailure);
            }),
            case(
                &|s| {
                    s.stop_reason = StopReason::VerificationFailed;
                    s.failure_category = Some(FailureCategory::StagnationIdentical);
                },
                StopReason::VerificationFailed,
                None,
                None,
            ),
            case(
                &|s| {
                    s.error_kind = None;
                    s.stop_reason = StopReason::Cancelled;
                    s.failure_category = Some(FailureCategory::Transport);
                },
                StopReason::Cancelled,
                None,
                None,
            ),
        ];
        std::fs::create_dir_all(runs_dir(&root)).unwrap();
        let lines: Vec<String> = impossible
            .iter()
            .chain(stated.iter())
            .map(|event| event.to_json_line())
            .collect();
        std::fs::write(
            events_path(&root, "run-summary-ending"),
            lines.join("\n") + "\n",
        )
        .unwrap();
        let (events, skipped) = read_events(&root, "run-summary-ending").unwrap();
        assert_eq!(events.len(), stated.len(), "only the derived endings bind");
        assert_eq!(
            skipped,
            impossible.len(),
            "the underived endings skip and count"
        );
        append_event(&root, "run-summary-ending", &impossible[0]);
        append_event(&root, "run-summary-ending", &impossible[10]);
        let (events, skipped) = read_events(&root, "run-summary-ending").unwrap();
        assert_eq!(events.len(), stated.len());
        assert_eq!(skipped, impossible.len());
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn terminal_summary_must_state_steps_its_segments_ran() {
        // ADR-604: the embedded digest states steps
        // its segments ran, beside the ending
        // ADR-603 derives. The terminal boundary
        // judged the digest counters its log
        // counted (ADR-601), never the step count
        // beside the resume count and events seen
        // the same digest states: a crafted log
        // stating 99999 steps beside no resume and
        // one event seen read clean, and the
        // replay certified a run no segments ran,
        // the digest twin of the record shape
        // ADR-594 refuses. The one builder floors
        // the count at the record's steps (at most
        // 1000 plus one per resume, ADR-594), the
        // StepFinished events its log counted (at
        // most the events seen), and a prior
        // terminal statement's cumulative count
        // (the same segment bound), so the stated
        // count never passes the larger of those
        // bounds. The resume count itself stays
        // stated, and a terminal or cancelled
        // event stating no digest keeps its
        // logical step stated, since it states no
        // resume count beside it.
        let root = temp_root("event-terminal-summary-steps");
        let mut record = RunRecord::new("run-summary-steps", "do a thing", "code");
        record.status = RunStatus::Error;
        record.steps = 1;
        record.patches = 1;
        record.verifications = 1;
        record.cost_micros = 100;
        record.duration_ms = 50;
        record.files_touched = vec!["src/lib.rs".to_string()];
        record.error = Some("ended".to_string());
        record.error_kind = Some("error".to_string());
        record.stop_reason = Some(StopReason::Other);
        record.failure_category = Some(FailureCategory::Unclassified);
        record.finished_at_ms = Some(record.started_at_ms);
        save_record(&root, &record).unwrap();
        let base = summarize_run(&root, "run-summary-steps").unwrap();
        let detail = base.next_action_detail.clone();
        let finished = |summary: RunSummary| {
            AgentEvent::new(
                "run-summary-steps",
                1,
                11,
                AgentEventKind::RunFinished {
                    status: "error".to_string(),
                    steps: 1,
                    patches: 1,
                    verifications: 1,
                    cost_micros: 100,
                    duration_ms: 50,
                    files_touched: vec!["src/lib.rs".to_string()],
                    error: Some("ended".to_string()),
                    error_kind: Some("error".to_string()),
                    stop_reason: StopReason::Other,
                    budget_kind: None,
                    failure_category: Some(FailureCategory::Unclassified),
                    next_action: NextAction::Inspect,
                    next_action_detail: detail.clone(),
                    summary: Some(Box::new(summary)),
                },
            )
        };
        let case = |steps: u32, resumes: u32, events_seen: usize| {
            let mut summary = base.clone();
            summary.steps = steps;
            summary.resumes = resumes;
            summary.events_seen = events_seen;
            finished(summary)
        };
        let stated = [
            finished(base.clone()),
            case(1000, 0, 1),
            case(1001, 1, 1),
            case(1500, 0, 1500),
            case(2000, 1000, 1),
            case(1, 0, 0),
        ];
        let impossible = [
            case(1001, 0, 1),
            case(99999, 0, 1),
            case(1500, 0, 1499),
            case(2000, 999, 1),
            case(1002, 1, 1001),
        ];
        std::fs::create_dir_all(runs_dir(&root)).unwrap();
        let lines: Vec<String> = impossible
            .iter()
            .chain(stated.iter())
            .map(|event| event.to_json_line())
            .collect();
        std::fs::write(
            events_path(&root, "run-summary-steps"),
            lines.join("\n") + "\n",
        )
        .unwrap();
        let (events, skipped) = read_events(&root, "run-summary-steps").unwrap();
        assert_eq!(events.len(), stated.len(), "only the segment steps bind");
        assert_eq!(
            skipped,
            impossible.len(),
            "the unsegmented steps skip and count"
        );
        append_event(&root, "run-summary-steps", &impossible[0]);
        append_event(&root, "run-summary-steps", &impossible[1]);
        let (events, skipped) = read_events(&root, "run-summary-steps").unwrap();
        assert_eq!(events.len(), stated.len());
        assert_eq!(skipped, impossible.len());
        let _ = std::fs::remove_dir_all(&root);
    }
    #[test]
    fn terminal_summary_must_state_work_its_steps_did() {
        // ADR-605: the embedded digest states work
        // counters its steps did, beside the steps
        // ADR-604 bounds. The terminal boundary
        // judged the step count beside its resumes,
        // never the patches, verifications, judge
        // rejections, and touched files beside the
        // steps, so a crafted log stating ninety-nine
        // patches and judge rejections in one step,
        // two touched files beside one patch, and
        // work beside no step at all read clean, and
        // the replay certified work no segment did.
        // The engine runs one action per step, so a
        // segment applies at most one patch and takes
        // at most one judge rejection per step and
        // verifies only inside a step, and every
        // touched file states a counted write to it,
        // so the cumulative counters the builder
        // floors never pass those bounds. A patch
        // whose file never entered the working set
        // (a write past the read cap) and a Done
        // step's many configured verification
        // commands bind as before.
        let root = temp_root("event-terminal-summary-work");
        let mut record = RunRecord::new("run-summary-work", "do a thing", "code");
        record.status = RunStatus::Error;
        record.steps = 1;
        record.patches = 1;
        record.verifications = 1;
        record.cost_micros = 100;
        record.duration_ms = 50;
        record.files_touched = vec!["src/lib.rs".to_string()];
        record.error = Some("ended".to_string());
        record.error_kind = Some("error".to_string());
        record.stop_reason = Some(StopReason::Other);
        record.failure_category = Some(FailureCategory::Unclassified);
        record.finished_at_ms = Some(record.started_at_ms);
        save_record(&root, &record).unwrap();
        let base = summarize_run(&root, "run-summary-work").unwrap();
        let detail = base.next_action_detail.clone();
        let finished = |steps: u32,
                        patches: u32,
                        verifications: u32,
                        files: Vec<String>,
                        summary: RunSummary| {
            AgentEvent::new(
                "run-summary-work",
                steps,
                11,
                AgentEventKind::RunFinished {
                    status: "error".to_string(),
                    steps,
                    patches,
                    verifications,
                    cost_micros: 100,
                    duration_ms: 50,
                    files_touched: files,
                    error: Some("ended".to_string()),
                    error_kind: Some("error".to_string()),
                    stop_reason: StopReason::Other,
                    budget_kind: None,
                    failure_category: Some(FailureCategory::Unclassified),
                    next_action: NextAction::Inspect,
                    next_action_detail: detail.clone(),
                    summary: Some(Box::new(summary)),
                },
            )
        };
        let case = |steps: u32,
                    patches: u32,
                    verifications: u32,
                    judge_rejections: u32,
                    files: &[&str]| {
            let mut summary = base.clone();
            summary.steps = steps;
            summary.patches = patches;
            summary.verifications = verifications;
            summary.judge_rejections = judge_rejections;
            summary.files_touched = files.iter().map(|file| file.to_string()).collect();
            finished(
                steps.min(1),
                patches.min(1),
                verifications.min(1),
                if files.is_empty() {
                    Vec::new()
                } else {
                    vec!["src/lib.rs".to_string()]
                },
                summary,
            )
        };
        let stated = [
            finished(1, 1, 1, vec!["src/lib.rs".to_string()], base.clone()),
            case(3, 3, 9, 3, &["src/lib.rs", "src/a.rs", "src/b.rs"]),
            case(2, 2, 0, 2, &["src/lib.rs"]),
            case(0, 0, 0, 0, &[]),
            case(1, 1, 100, 1, &["src/lib.rs"]),
        ];
        let impossible = [
            case(1, 2, 1, 0, &["src/lib.rs", "src/a.rs"]),
            case(1, 99, 1, 0, &["src/lib.rs"]),
            case(1, 1, 1, 2, &["src/lib.rs"]),
            case(1, 1, 1, 99, &["src/lib.rs"]),
            case(1, 1, 1, 0, &["src/lib.rs", "src/a.rs"]),
            case(2, 2, 1, 0, &["src/lib.rs", "src/a.rs", "src/b.rs"]),
            case(0, 1, 0, 0, &["src/lib.rs"]),
            case(0, 0, 1, 0, &[]),
            case(0, 0, 0, 1, &[]),
            case(0, 0, 0, 0, &["src/lib.rs"]),
            case(2, 3, 1, 0, &["src/lib.rs", "src/a.rs", "src/b.rs"]),
            case(2, 1, 1, 3, &["src/lib.rs"]),
        ];
        std::fs::create_dir_all(runs_dir(&root)).unwrap();
        let lines: Vec<String> = impossible
            .iter()
            .chain(stated.iter())
            .map(|event| event.to_json_line())
            .collect();
        std::fs::write(
            events_path(&root, "run-summary-work"),
            lines.join("\n") + "\n",
        )
        .unwrap();
        let (events, skipped) = read_events(&root, "run-summary-work").unwrap();
        assert_eq!(events.len(), stated.len(), "only the stepped work binds");
        assert_eq!(
            skipped,
            impossible.len(),
            "the unstepped work skips and counts"
        );
        append_event(&root, "run-summary-work", &impossible[0]);
        append_event(&root, "run-summary-work", &impossible[4]);
        let (events, skipped) = read_events(&root, "run-summary-work").unwrap();
        assert_eq!(events.len(), stated.len());
        assert_eq!(skipped, impossible.len());
        let _ = std::fs::remove_dir_all(&root);
    }
    #[test]
    fn terminal_summary_must_state_receipts_its_segments_minted() {
        // ADR-606: the embedded digest states slice
        // receipts its segments minted, beside the
        // work ADR-605 bounds. The terminal boundary
        // judged each embedded receipt's shape and
        // the calls they lag, never how many
        // receipts the digest states beside its
        // steps, resumes, and events seen, so a
        // crafted log stating nine receipts beside
        // one step, no resume, and nine events seen
        // read clean, and the replay certified
        // slices no segment minted. The sink mints
        // one receipt per finished step and at most
        // one terminal flush per segment, and the
        // builder embeds only receipts its log
        // counted, so the stated count never passes
        // the steps plus one per segment or the
        // events seen. A receipt step stated past
        // the steps (the terminal flush of a slice
        // the run died inside) and a shorter receipt
        // list (the pre-receipt shape) bind as
        // before; the receipt order and step
        // identity stay stated.
        let root = temp_root("event-terminal-summary-receipts");
        let mut record = RunRecord::new("run-summary-receipts", "do a thing", "code");
        record.status = RunStatus::Error;
        record.steps = 1;
        record.patches = 1;
        record.verifications = 1;
        record.cost_micros = 100;
        record.duration_ms = 50;
        record.files_touched = vec!["src/lib.rs".to_string()];
        record.error = Some("ended".to_string());
        record.error_kind = Some("error".to_string());
        record.stop_reason = Some(StopReason::Other);
        record.failure_category = Some(FailureCategory::Unclassified);
        record.finished_at_ms = Some(record.started_at_ms);
        save_record(&root, &record).unwrap();
        let base = summarize_run(&root, "run-summary-receipts").unwrap();
        let detail = base.next_action_detail.clone();
        let finished = |summary: RunSummary| {
            AgentEvent::new(
                "run-summary-receipts",
                1,
                11,
                AgentEventKind::RunFinished {
                    status: "error".to_string(),
                    steps: 1,
                    patches: 1,
                    verifications: 1,
                    cost_micros: 100,
                    duration_ms: 50,
                    files_touched: vec!["src/lib.rs".to_string()],
                    error: Some("ended".to_string()),
                    error_kind: Some("error".to_string()),
                    stop_reason: StopReason::Other,
                    budget_kind: None,
                    failure_category: Some(FailureCategory::Unclassified),
                    next_action: NextAction::Inspect,
                    next_action_detail: detail.clone(),
                    summary: Some(Box::new(summary)),
                },
            )
        };
        let receipt = |step: u32| SliceReceipt {
            step,
            action: "patch src/lib.rs".to_string(),
            outcome: "applied".to_string(),
            models: vec!["coder:free".to_string()],
            calls: 1,
            failed_calls: 0,
            prompt_bytes: 1_000,
            completion_bytes: 50,
            boss_calls: 0,
            boss_prompt_bytes: 0,
            boss_completion_bytes: 0,
            coder_calls: 1,
            coder_prompt_bytes: 1_000,
            coder_completion_bytes: 50,
            latency_ms_total: 900,
            latency_ms_max: 900,
            patches: 1,
            gate_command: None,
            gate_passed: None,
            gate_tree: None,
            cost_state: CostState::Measured,
            measured_cost_micros: Some(100),
            priced_calls: 1,
            unknown_cost_calls: 0,
            quota_signals: Vec::new(),
            detail: String::new(),
        };
        let case = |steps: u32, resumes: u32, events_seen: usize, receipts: u32| {
            let mut summary = base.clone();
            summary.steps = steps;
            summary.resumes = resumes;
            summary.events_seen = events_seen;
            summary.slice_receipts = (1..=receipts).map(receipt).collect();
            summary.model_calls = Some(u64::from(receipts));
            summary.prompt_bytes = Some(1_000 * u64::from(receipts));
            summary.completion_bytes = Some(50 * u64::from(receipts));
            finished(summary)
        };
        let stated = [
            finished(base.clone()),
            case(1, 0, 2, 2),
            case(1, 1, 3, 3),
            case(3, 0, 4, 4),
            case(1, 0, 1, 1),
            case(2, 2, 9, 5),
        ];
        let impossible = [
            case(1, 0, 9, 3),
            case(1, 0, 9, 9),
            case(1, 1, 9, 4),
            case(3, 0, 9, 5),
            case(1, 0, 0, 1),
            case(2, 2, 9, 6),
            case(1, 0, 1, 2),
            case(3, 0, 2, 3),
            case(1, 5, 2, 3),
        ];
        std::fs::create_dir_all(runs_dir(&root)).unwrap();
        let lines: Vec<String> = impossible
            .iter()
            .chain(stated.iter())
            .map(|event| event.to_json_line())
            .collect();
        std::fs::write(
            events_path(&root, "run-summary-receipts"),
            lines.join("\n") + "\n",
        )
        .unwrap();
        let (events, skipped) = read_events(&root, "run-summary-receipts").unwrap();
        assert_eq!(events.len(), stated.len(), "only the minted receipts bind");
        assert_eq!(
            skipped,
            impossible.len(),
            "the unminted receipts skip and count"
        );
        append_event(&root, "run-summary-receipts", &impossible[0]);
        append_event(&root, "run-summary-receipts", &impossible[6]);
        let (events, skipped) = read_events(&root, "run-summary-receipts").unwrap();
        assert_eq!(events.len(), stated.len());
        assert_eq!(skipped, impossible.len());
        let _ = std::fs::remove_dir_all(&root);
    }
}
