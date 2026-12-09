//! Durable run records for agent runs (ADR-024).
//!
//! One run id owns four files under `.ai/agent_runs/`:
//! - `<id>.json` — the run record: status, counters, cost, models, the
//!   current step, checkpoints, and the limits the run started with.
//! - `<id>.events.jsonl` — the append-only event log (see
//!   `agent_events`); `agent logs <id>` replays it.
//! - `<id>.session.jsonl` — the session DAG snapshot at the last
//!   checkpoint; `agent resume <id>` restores it.
//! - `<id>.cancel` — the cancel marker; its existence is what
//!   `agent cancel <id>` writes and what a running run polls.
//!
//! A run whose process dies without writing a terminal state keeps
//! `status: "running"` on disk with a stale heartbeat. Readers compute
//! the *effective* status: `running` + no heartbeat for
//! [`RUN_STALE_MS`] reads as `interrupted` — the run died mid-flight
//! and is resumable. Nothing ever rewrites history on read.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use va_core::agent_errors::unknown_run as unknown_run_error;
use va_core::agent_errors::AgentError;
use va_core::agent_roles::AgentLimits;

use crate::agent_events::AgentEvent;
use crate::session::Session;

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
    pub cost_micros: u64,
    /// Spend by role, for per-role caps on resume.
    #[serde(default)]
    pub cost_by_role: BTreeMap<String, u64>,
    pub duration_ms: u64,
    pub models_used: BTreeMap<String, String>,
    pub files_touched: Vec<String>,
    pub current_step: u32,
    pub current_action: Option<String>,
    pub error: Option<String>,
    pub error_kind: Option<String>,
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
            cost_by_role: BTreeMap::new(),
            duration_ms: 0,
            models_used: BTreeMap::new(),
            files_touched: Vec::new(),
            current_step: 0,
            current_action: None,
            error: None,
            error_kind: None,
            estimated_cost_micros: None,
            cost_estimate_basis: None,
            checkpoints: Vec::new(),
            max_steps: AgentLimits::default().max_steps,
            max_cost_micros: AgentLimits::default().max_cost_micros,
            run_timeout_ms: AgentLimits::default().run_timeout_ms,
            max_depth: AgentLimits::default().max_depth,
            offline_mock: false,
            resumes: 0,
        }
    }

    /// The status a reader should report: a stale `running` record reads
    /// as `interrupted` (the process died without a terminal state).
    pub fn effective_status(&self, now: u64) -> RunStatus {
        if self.status == RunStatus::Running
            && now.saturating_sub(self.last_heartbeat_ms) > RUN_STALE_MS
        {
            RunStatus::Interrupted
        } else {
            self.status
        }
    }

    pub fn is_resumable(&self, now: u64) -> bool {
        self.effective_status(now).is_resumable()
    }
}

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

/// Ids of all known runs (record files present), sorted.
pub fn list_run_ids(root: &Path) -> Vec<String> {
    let dir = runs_dir(root);
    let Ok(entries) = std::fs::read_dir(&dir) else {
        return Vec::new();
    };
    let mut ids: Vec<String> = entries
        .filter_map(|e| e.ok())
        .filter_map(|e| {
            let name = e.file_name().to_string_lossy().into_owned();
            name.strip_suffix(".json").map(str::to_string)
        })
        .collect();
    ids.sort();
    ids
}

pub fn load_record(root: &Path, run_id: &str) -> Result<RunRecord, AgentError> {
    let path = record_path(root, run_id);
    let text = std::fs::read_to_string(&path).map_err(|e| {
        if e.kind() == std::io::ErrorKind::NotFound {
            unknown_run_error(run_id, &list_run_ids(root))
        } else {
            AgentError::new(
                "run_record_unreadable",
                format!("cannot read {}: {e}", path.display()),
                "check the workspace .ai directory is readable",
            )
        }
    })?;
    serde_json::from_str(&text).map_err(|e| {
        AgentError::new(
            "run_record_corrupt",
            format!("run record {run_id} is not valid JSON: {e}"),
            "the record is corrupt; the run cannot be resumed from it",
        )
    })
}

pub fn save_record(root: &Path, record: &RunRecord) -> Result<(), String> {
    let dir = runs_dir(root);
    std::fs::create_dir_all(&dir).map_err(|e| format!("cannot create {}: {e}", dir.display()))?;
    let text = serde_json::to_string_pretty(record)
        .map_err(|e| format!("cannot serialize run record: {e}"))?;
    va_core::runtime::AtomicStateSync::write_atomic(
        &record_path(root, &record.run_id),
        text.as_bytes(),
    )
    .map_err(|e| format!("cannot write run record: {e}"))
}

/// Append one event to the run's event log (best-effort: a failed append
/// must not fail the run).
pub fn append_event(root: &Path, run_id: &str, event: &AgentEvent) {
    use std::io::Write;
    let dir = runs_dir(root);
    if std::fs::create_dir_all(&dir).is_err() {
        return;
    }
    if let Ok(mut file) = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(events_path(root, run_id))
    {
        let _ = writeln!(file, "{}", event.to_json_line());
    }
}

/// Read the run's event log. A malformed line is skipped and counted —
/// one corrupt line must not hide the rest of the log.
pub fn read_events(root: &Path, run_id: &str) -> Result<(Vec<AgentEvent>, usize), AgentError> {
    let path = events_path(root, run_id);
    let text = std::fs::read_to_string(&path).map_err(|e| {
        if e.kind() == std::io::ErrorKind::NotFound {
            AgentError::new(
                "run_log_missing",
                format!("no event log for run `{run_id}`"),
                "the run may predate event logging; use `agent status` for its record",
            )
        } else {
            AgentError::new(
                "run_log_unreadable",
                format!("cannot read {}: {e}", path.display()),
                "check the workspace .ai directory is readable",
            )
        }
    })?;
    let mut events = Vec::new();
    let mut skipped = 0;
    for line in text.lines() {
        if line.trim().is_empty() {
            continue;
        }
        match serde_json::from_str::<AgentEvent>(line) {
            Ok(event) => events.push(event),
            Err(_) => skipped += 1,
        }
    }
    Ok((events, skipped))
}

/// Persist the session DAG snapshot for the run's latest checkpoint.
pub fn save_checkpoint_session(root: &Path, run_id: &str, session: &Session) -> Result<(), String> {
    let dir = runs_dir(root);
    std::fs::create_dir_all(&dir).map_err(|e| format!("cannot create {}: {e}", dir.display()))?;
    va_core::runtime::AtomicStateSync::write_atomic(
        &session_path(root, run_id),
        session.to_jsonl().as_bytes(),
    )
    .map_err(|e| format!("cannot write run checkpoint: {e}"))
}

pub fn load_checkpoint_session(root: &Path, run_id: &str) -> Result<Session, AgentError> {
    let path = session_path(root, run_id);
    let text = std::fs::read_to_string(&path).map_err(|e| {
        if e.kind() == std::io::ErrorKind::NotFound {
            AgentError::new(
                "run_checkpoint_missing",
                format!("no session checkpoint for run `{run_id}`"),
                "the run never reached a checkpoint; start a fresh run instead",
            )
        } else {
            AgentError::new(
                "run_checkpoint_unreadable",
                format!("cannot read {}: {e}", path.display()),
                "check the workspace .ai directory is readable",
            )
        }
    })?;
    Session::from_jsonl(&text).map_err(|e| {
        AgentError::new(
            "run_checkpoint_corrupt",
            format!("session checkpoint for run `{run_id}` is corrupt: {e}"),
            "the checkpoint cannot be restored; start a fresh run instead",
        )
    })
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
    if record.effective_status(now) == RunStatus::Interrupted {
        record.status = RunStatus::Cancelled;
        record.finished_at_ms = Some(now);
        record.error = Some("cancelled by operator (process presumed dead)".to_string());
        record.error_kind = Some("cancelled".to_string());
        save_record(root, &record).map_err(|e| {
            AgentError::new(
                "run_record_unreadable",
                format!("cannot write run record: {e}"),
                "check the workspace .ai directory is writable",
            )
        })?;
        return Ok(CancelOutcome::FinalizedCancelled);
    }
    let dir = runs_dir(root);
    std::fs::create_dir_all(&dir).map_err(|e| {
        AgentError::new(
            "run_record_unreadable",
            format!("cannot create {}: {e}", dir.display()),
            "check the workspace .ai directory is writable",
        )
    })?;
    std::fs::write(cancel_path(root, run_id), b"cancel").map_err(|e| {
        AgentError::new(
            "run_record_unreadable",
            format!("cannot write cancel marker: {e}"),
            "check the workspace .ai directory is writable",
        )
    })?;
    Ok(CancelOutcome::Requested)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_root(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("va-agent-runs-test-{tag}"));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join(".ai")).unwrap();
        dir
    }

    #[test]
    fn run_ids_are_stable_and_unique() {
        let a = new_run_id("do a thing");
        let b = new_run_id("do a thing");
        assert!(a.starts_with("run-"));
        assert_ne!(a, b, "two runs must not share an id");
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
}
