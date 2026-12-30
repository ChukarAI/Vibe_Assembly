//! One agent-driven task run: the shared implementation behind the MCP
//! `vibe_assembly_run_task` tool and the CLI `agent run` command.
//!
//! Contract, in order:
//! 1. The caller supplies a task and a mode; `.ai/agent_roles.json`
//!    supplies the per-role models and the limits (a per-call override map
//!    may replace individual roles for this run only).
//! 2. Recursion guard: a run refuses when `VIBE_ASSEMBLY_DEPTH` already
//!    reached `max_depth` (see `va_core::agent_roles::check_depth`).
//! 3. Pre-flight (skipped for `--offline-mock`): the Router must answer
//!    `GET /v1/models`; otherwise the run refuses with
//!    `router_unreachable` before any engine work, and every mapped model
//!    is checked against the advertised list. A chain candidate this
//!    Router does not advertise is dropped from the effective chain
//!    (ADR-199, stated as a `FallbackUsed` event) when a later candidate
//!    is advertised; a role with no advertised candidate still refuses. A run whose used roles are
//!    all external or `local:` targets (ADR-113) skips the Router
//!    pre-flight entirely — it never calls the Router — and local
//!    targets validate against the accepted node's live catalogue.
//! 4. Chat mode is a single read-only ask; every other mode runs the full
//!    Observe → Think → Patch → Verify → Debug → Judge loop with the
//!    engine's step cap, a wall-clock deadline, and the planner's cost cap.
//! 5. The result is a plain struct, serialized identically by both
//!    surfaces — status, models actually used, counters, cost, duration,
//!    and files touched. Nothing about a run is reported as success when
//!    it was not.

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};

use va_core::agent_errors::{
    invalid_models_timeout, invalid_router_endpoint, router_unreachable,
    unknown_role as unknown_role_error, AgentError,
};
use va_core::agent_roles::{
    check_depth, is_free_model, load_agent_roles, local_role_targets, validate_against_router,
    AgentRoles, RoleModel, AGENT_DEPTH_ENV,
};
use va_core::knowledge::context_window_tokens;
use va_core::local_node::{
    accepted_local_node, is_local_model, load_local_offer, local_model_id, LocalNodeStatus,
    LocalOfferState,
};
use va_core::model_profile::ModelSignals;
use va_core::modes::{ExecutionMode, LanguageLens, ReasoningEffort};
use va_core::router_client::{
    fetch_assignment_with_context, fetch_v1_models_detailed_with_auth, resolve_models_timeout_ms,
    resolve_router_endpoint, validate_call_timeout_ms, validate_max_tokens, GatewayModel,
    RequestContext, RouterAuth, RouterEndpoint, DEFAULT_CHAT_TIMEOUT_MS, DEFAULT_MODELS_TIMEOUT_MS,
};

use crate::agent_events::{AgentEvent, AgentEventKind, EventSink};
use crate::agent_runs::{
    acquire_run_lock, append_event, cancel_path, dead_lock_owner_reason, load_record, new_run_id,
    now_ms, record_path, save_checkpoint_session, save_record, steer_path, summarize_run,
    touch_lock_file, FileLockGuard, RunCheckpoint, RunRecord, RunStatus, SnapshotStore,
};
use crate::baseline::{BaselineSource, GateBaseline, GateBaselineSetting};
use crate::engine::{
    BudgetKind, Engine, EngineError, NextAction, SnapshotSink, StagnationPolicy, StopReason,
};
use crate::failure::FailureCategory;
use crate::live_planner::{LivePlannerConfig, LiveRouterPlanner, RolePromptUsage};
use crate::receipt::{outcome_for_step, CostState, SliceAccumulator};
use crate::session::{ContextWindowConfig, NodeKind, Session};

/// What an agent asks Assembly to do.
#[derive(Debug, Clone)]
pub struct AgentRunRequest {
    /// Task text. Empty tasks are refused.
    pub task: String,
    pub mode: ExecutionMode,
    /// Ephemeral per-role overrides for this run only (canonical role slug
    /// -> model + effort). They win over the file map and are never saved.
    pub role_overrides: BTreeMap<String, RoleModel>,
    pub max_steps: Option<u32>,
    pub run_timeout_ms: Option<u64>,
    pub max_cost_micros: Option<u64>,
    /// Per-call output cap (`max_tokens`) for every model call in this
    /// run (ADR-027): the highest-precedence override — it wins over
    /// the role map's per-role value, which wins over the 16384 default.
    /// `None` means "no per-call override". Validated 1..=131072 in
    /// `merge_roles` before any model call; out-of-range input is an
    /// `invalid_limit` refusal, never a silent clamp.
    pub max_tokens: Option<u32>,
    /// Per-call completion timeout (`call_timeout_ms`) for every model
    /// call in this run (ADR-065): the highest-precedence override,
    /// run-wide — it wins over the role map's per-role value, which
    /// wins over the 180000 ms default. `None` means "no per-call
    /// override". Validated 10000..=600000 in `merge_roles` before any
    /// model call; out-of-range input is an `invalid_limit` refusal,
    /// never a silent clamp.
    pub call_timeout_ms: Option<u64>,
    pub offline_mock: bool,
    /// Run-wide reasoning effort; a role map entry wins for its role.
    pub effort: ReasoningEffort,
    /// Caller-supplied run id for correlation / idempotency. `None` means
    /// "generate one". A supplied id that already has a record refuses
    /// the run as a duplicate.
    pub run_id: Option<String>,
    /// Per-call Router credentials for this run only (ADR-026): passed
    /// via CLI flag / MCP param, used for this run's model calls, never
    /// written to disk, logs, or the run record. `None` means "use the
    /// environment-discovered auth" (`VIBE_ROUTER_TOKEN` / workspace
    /// token file).
    pub router_auth: Option<RouterAuth>,
    /// How long to wait (ms) for another run's workspace lock before
    /// refusing with `workspace_busy`. 0 = refuse at once.
    pub wait_ms: u64,
}

impl Default for AgentRunRequest {
    fn default() -> Self {
        Self {
            task: String::new(),
            mode: ExecutionMode::Code,
            role_overrides: BTreeMap::new(),
            max_steps: None,
            run_timeout_ms: None,
            max_cost_micros: None,
            max_tokens: None,
            call_timeout_ms: None,
            offline_mock: false,
            effort: ReasoningEffort::Auto,
            run_id: None,
            router_auth: None,
            wait_ms: 0,
        }
    }
}

/// Overrides for `resume_agent_run`: new limits for the resumed segment.
/// Everything else (task, mode, role map) comes from the stored record
/// and the current role map file.
#[derive(Debug, Clone, Default)]
pub struct ResumeRequest {
    pub max_steps: Option<u32>,
    pub run_timeout_ms: Option<u64>,
    pub max_cost_micros: Option<u64>,
    /// Per-call output cap for the resumed segment (same handling as
    /// `AgentRunRequest::max_tokens`).
    pub max_tokens: Option<u32>,
    /// Per-call completion timeout for the resumed segment (same
    /// handling as `AgentRunRequest::call_timeout_ms`).
    pub call_timeout_ms: Option<u64>,
    /// Per-call Router credentials for the resumed segment (ADR-026).
    pub router_auth: Option<RouterAuth>,
    /// How long to wait (ms) for the workspace run lock.
    pub wait_ms: u64,
}

/// The run result, serialized identically by the MCP tool and the CLI.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AgentRunResult {
    /// `ok` | `stagnation` | `error` | `router_unreachable` | `refused` |
    /// `cancelled`.
    pub status: String,
    pub mode: String,
    /// The run id. Empty when no run was started (a pre-start refusal).
    #[serde(default)]
    pub run_id: String,
    /// Models assigned to each role for this run: the models the run
    /// resolved live where it called them, plus the role map's assignment
    /// for roles the run never resolved (in an offline-mock run nothing
    /// is resolved live, so the map is the assignment).
    pub models_used: BTreeMap<String, String>,
    pub steps: u32,
    pub patches: u32,
    pub verifications: u32,
    pub judge_rejections: u32,
    /// Cumulative Router spend, micro-dollars (0 when offline/mock).
    pub cost_micros: u64,
    /// Wall-clock milliseconds for the run.
    pub duration_ms: u64,
    /// Workspace-relative files the run patched.
    pub files_touched: Vec<String>,
    /// Chat-mode answer, when present.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub answer: Option<String>,
    /// Human-readable failure detail, when the status is not `ok`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    /// Machine-readable failure kind, when the status is not `ok`:
    /// `cost_cap_exceeded` | `scope_denied` | `deadline_exceeded` |
    /// `cancelled` | the `AgentError` code for pre-start refusals.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error_kind: Option<String>,
    /// Why the run stopped, structured (ADR-061): `complete` |
    /// `refusal_exhausted` | `upstream_unavailable` |
    /// `budget_exhausted` | `verification_failed` |
    /// `review_rejected` | `cancelled` | `scope_denied` |
    /// `unparseable_output` | `other`.
    /// Derived from the typed terminal error where the run ends,
    /// never from the error text — this is the field an outer
    /// agent switches on to decide resume-vs-stop.
    /// `#[serde(default)]` so results serialized before ADR-061
    /// still parse, reading as `other`.
    #[serde(default)]
    pub stop_reason: StopReason,
    /// Which budget fired when `stop_reason` is
    /// `budget_exhausted`: `cost` | `deadline` | `steps`.
    /// Absent otherwise.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub budget_kind: Option<BudgetKind>,
    /// The deterministic failure category (ADR-157): the coarse
    /// taxonomy label for a failed run (`transport`, `envelope`,
    /// `stagnation_identical`, …), derived from the typed
    /// terminal error, never the error text. Absent on
    /// completion and in results serialized before ADR-157.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub failure_category: Option<FailureCategory>,
    /// True only when this run can actually be resumed right now
    /// (resumable status AND a checkpoint session that loads,
    /// ADR-040). Stamped at finalization from the same shared
    /// derivation as the summary (ADR-151); `false` for a
    /// pre-start refusal, which has nothing to resume.
    #[serde(default)]
    pub resumable: bool,
    /// What to do next with this run, structured (ADR-072/151) —
    /// the field a cold outer agent switches on instead of
    /// guessing from `status`/`stop_reason` or knowing to call
    /// the summary action. `inspect` is the fail-closed default
    /// for results serialized before ADR-151.
    #[serde(default)]
    pub next_action: NextAction,
    /// One-line human detail for `next_action`, naming the
    /// concrete command (with the run id) where one exists.
    #[serde(default)]
    pub next_action_detail: String,
    /// Pre-run cost estimate in micro-dollars, when it could be computed
    /// (0 when every model the run uses is free, or the run is an
    /// offline mock). `None` means unknown — the Router publishes no
    /// per-model pricing.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub estimated_cost_micros: Option<u64>,
    /// What the estimate is based on (`None` when there is no estimate).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cost_estimate_basis: Option<String>,
    /// Stagnation asked for a speculative-tournament escalation.
    pub escalate_tournament: bool,
    /// How many CLI auto-resume attempts (ADR-038) produced this result:
    /// 0 for a plain run/resume and for every MCP result (the MCP resume
    /// action has no auto-resume). Omitted from JSON when 0, so MCP
    /// output is byte-identical to before this field existed.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub auto_resume_attempts: u32,
    /// Wire attempts sent, total (ADR-111). `None` = unknown
    /// (pre-start refusal, or a record written before ADR-111);
    /// `Some(0)` = recorded zero (offline mock).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_calls: Option<u64>,
    /// Prompt bytes sent (system + user), total (ADR-111).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt_bytes: Option<u64>,
    /// Per-role usage incl. latency (ADR-111). Same unknown
    /// rule as `model_calls`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub usage_by_role: Option<BTreeMap<String, RolePromptUsage>>,
    /// How much of the run's cost is known (ADR-143), from the
    /// slice receipts. `unknown`/`partial` mean `cost_micros`
    /// is not the total — unknown cost is never $0.
    #[serde(default)]
    pub cost_state: CostState,
    /// Priced-attempt sum; `None` when nothing was priced.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub measured_cost_micros: Option<u64>,
    /// Wire attempts sent with no cost reported.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unknown_cost_calls: Option<u64>,
}

/// `skip_serializing_if` for [`AgentRunResult::auto_resume_attempts`].
fn is_zero(n: &u32) -> bool {
    *n == 0
}

/// Decide whether a finished resume is worth retrying automatically
/// (ADR-038). `error_kind` alone cannot decide: every
/// transport/timeout/5xx/null-content failure and every genuine
/// non-retryable failure carries the same generic `"error"` kind
/// (ADR-326: the kind comes from the typed variant, never the text),
/// so retryability is decided from the final error TEXT against the
/// fallback-eligible classes — the same classifier the planner's
/// fallback chain uses
/// (`live_planner::completion_failure_is_fallback_eligible`, the
/// single source of truth; no second list is kept here).
///
/// The kind gate is belt-and-braces on top of the text match: a
/// failure whose kind is already known non-retryable — cost cap,
/// deadline (including the ADR-036 reserve wording, which maps to
/// `deadline_exceeded`), scope denial, cancellation, an external role
/// — is never retried even if its text happens to contain a
/// retryable-looking substring, and neither is a pre-start refusal
/// (its kind is an `AgentError` code such as `run_not_resumable` or
/// `router_unreachable`, never `"error"`). Only a generic-`"error"`
/// (or absent) kind with a retryable text retries.
///
/// The `aborted:` prefix is NOT the signal, in either direction. An
/// explicit model abort (`CodeOutcome::Abort`) surfaces as
/// `"aborted: <the model's own reason>"` — no retryable substring,
/// so it is not retried. But the planner also wraps a failed
/// completion chain as a typed upstream error
/// (`"aborted: Vibe Router chat completion failed (tried …): …"`),
/// and when the inner failure is a transport/timeout/5xx/null-content
/// one that text DOES match the classifier, so it is retried: the
/// inner failure class decides, never the prefix.
pub fn should_auto_resume(error: Option<&str>, error_kind: Option<&str>) -> bool {
    should_auto_resume_with_stop_reason(error, error_kind, StopReason::Other)
}

/// [`should_auto_resume`] with the structured stop reason
/// (ADR-061) deciding first: `upstream_unavailable` is exactly
/// the retryable class, and every other classified reason —
/// refusal exhausted, review rejected, verification failed, a
/// budget, cancellation, scope, and `unparseable_output`
/// (ADR-070: the same model re-asked the same prompt truncates
/// or garbles the same way; an operator resume after changing
/// the model or the task is the honest retry) — is never retried,
/// whatever retryable-looking substring its message carries (a completion
/// review's missing item can legitimately mention an HTTP 500).
/// Only `other` (an unclassified abort, or a record from before
/// ADR-061) falls through to the ADR-038 text classifier. The
/// error-kind gate still applies on top, so a pre-flight
/// `router_unreachable` — upstream-flavoured but not resumable —
/// is never retried either.
pub fn should_auto_resume_with_stop_reason(
    error: Option<&str>,
    error_kind: Option<&str>,
    stop_reason: StopReason,
) -> bool {
    match error_kind {
        Some(kind) if kind != "error" => return false,
        _ => {}
    }
    match stop_reason {
        StopReason::UpstreamUnavailable => true,
        StopReason::Other => match error {
            Some(text) => crate::live_planner::completion_failure_is_fallback_eligible(text),
            None => false,
        },
        _ => false,
    }
}

/// Rebuild the terminal result for a run from its persisted record —
/// what the CLI auto-resume parent (ADR-038) reports after a child
/// resume process exits, since it must not parse the child's stdout.
/// The status is the record's *effective* status, so a child killed
/// mid-run (stale `running` record, no terminal error) reads as
/// `interrupted` with no error, which `should_auto_resume` refuses
/// to retry. Chat answers are not carried: chat runs cannot resume,
/// so a resumed record never has one to report.
pub fn result_from_record(root: &Path, record: &RunRecord) -> AgentRunResult {
    // ADR-560: the rebuilt result states the floored
    // counters and cost honesty the digest states,
    // not the record verbatim beside a log stating
    // more; the record file is untouched.
    let mut floored = record.clone();
    crate::agent_runs::floor_record_at_stated_sources(root, &mut floored);
    let record = &floored;
    let now = now_ms();
    let status = record.effective_status(now);
    // ADR-151: resumable/next_action from the shared derivation
    // (the root is needed for the honest checkpoint predicate).
    let (stop_reason, budget_kind, resumable, next_action, next_action_detail) =
        crate::agent_runs::derive_run_next_action(root, record, now);
    AgentRunResult {
        status: status.as_str().to_string(),
        mode: record.mode.clone(),
        run_id: record.run_id.clone(),
        models_used: record.models_used.clone(),
        steps: record.steps,
        patches: record.patches,
        verifications: record.verifications,
        judge_rejections: record.judge_rejections,
        cost_micros: record.cost_micros,
        duration_ms: record.duration_ms,
        files_touched: record.files_touched.clone(),
        answer: None,
        error: record.error.clone(),
        error_kind: record.error_kind.clone(),
        stop_reason,
        budget_kind,
        failure_category: record.terminal_failure_category(now),
        resumable,
        next_action,
        next_action_detail,
        estimated_cost_micros: record.estimated_cost_micros,
        cost_estimate_basis: record.cost_estimate_basis.clone(),
        escalate_tournament: false,
        auto_resume_attempts: 0,
        model_calls: record
            .usage_by_role
            .as_ref()
            .map(|by_role| by_role.values().map(|u| u.calls).sum()),
        prompt_bytes: record
            .usage_by_role
            .as_ref()
            .map(|by_role| by_role.values().map(|u| u.prompt_bytes()).sum()),
        usage_by_role: record.usage_by_role.clone(),
        cost_state: record.cost_state,
        measured_cost_micros: record.measured_cost_micros,
        unknown_cost_calls: record.unknown_cost_calls,
    }
}

impl AgentRunResult {
    fn refused(mode: &str, error: impl Into<String>) -> Self {
        Self {
            status: "refused".to_string(),
            mode: mode.to_string(),
            run_id: String::new(),
            models_used: BTreeMap::new(),
            steps: 0,
            patches: 0,
            verifications: 0,
            judge_rejections: 0,
            cost_micros: 0,
            duration_ms: 0,
            files_touched: Vec::new(),
            answer: None,
            error: Some(error.into()),
            error_kind: None,
            stop_reason: StopReason::Other,
            budget_kind: None,
            failure_category: None,
            resumable: false,
            next_action: NextAction::Inspect,
            next_action_detail: "inspect the error, fix the cause, then start a fresh run"
                .to_string(),
            estimated_cost_micros: None,
            cost_estimate_basis: None,
            escalate_tournament: false,
            auto_resume_attempts: 0,
            model_calls: None,
            prompt_bytes: None,
            usage_by_role: None,
            cost_state: CostState::Unknown,
            measured_cost_micros: None,
            unknown_cost_calls: None,
        }
    }

    /// A refusal from a structured [`AgentError`]: the code lands in
    /// `error_kind` so a caller can switch on it.
    fn refused_err(mode: &str, run_id: &str, err: AgentError) -> Self {
        let mut r = Self::refused(mode, err.to_string());
        r.run_id = run_id.to_string();
        r.error_kind = Some(err.code.to_string());
        r
    }
}

/// Restores `VIBE_ASSEMBLY_DEPTH` to its previous value when dropped, so
/// a run never leaks a raised depth into the calling process.
struct EnvDepthGuard {
    previous: Option<String>,
}

impl EnvDepthGuard {
    fn raise(child_depth: u32) -> Self {
        let previous = std::env::var(AGENT_DEPTH_ENV).ok();
        std::env::set_var(AGENT_DEPTH_ENV, child_depth.to_string());
        Self { previous }
    }
}

impl Drop for EnvDepthGuard {
    fn drop(&mut self) {
        match &self.previous {
            Some(value) => std::env::set_var(AGENT_DEPTH_ENV, value),
            None => std::env::remove_var(AGENT_DEPTH_ENV),
        }
    }
}

/// Load the role map and merge per-call overrides + limit overrides
/// (fail-closed). Shared by runs and dry-run previews: a preview must
/// resolve exactly the roles a run would resolve, or its preview is a
/// lie. An invalid file refuses the run: silently ignoring an
/// operator's explicit map would be the opposite of fail-closed.
pub(crate) fn merge_roles(root: &Path, req: &AgentRunRequest) -> Result<AgentRoles, AgentError> {
    let file_roles = load_agent_roles(root)
        .map_err(|e| {
            AgentError::new(
                "invalid_role_file",
                e,
                "edit .ai/agent_roles.json (see `agent roles` for the schema) or delete it to use defaults",
            )
        })?
        .unwrap_or_default();
    let mut roles = AgentRoles {
        roles: file_roles.roles,
        limits: file_roles.limits,
    };
    for (key, entry) in &req.role_overrides {
        let Some(role) = va_core::knowledge::Role::parse(key) else {
            return Err(unknown_role_error(key));
        };
        // Effort-only override (empty model): keep the file map's model
        // for the role; refuse when the map has none either.
        let model = if entry.model.trim().is_empty() {
            match roles.roles.get(role.as_str()) {
                Some(m) => m.model.clone(),
                None => {
                    return Err(AgentError::new(
                        "role_without_model",
                        format!("role `{key}` has an effort override but no model in the role map"),
                        "add a model for the role in .ai/agent_roles.json or pass role=model for this run",
                    ));
                }
            }
        } else {
            entry.model.clone()
        };
        roles.set_role(role, model, entry.effort);
    }
    if let Some(n) = req.max_steps {
        if n == 0 || n > 1_000 {
            return Err(AgentError::new(
                "invalid_limit",
                "max_steps must be 1..=1000",
                "pass --max-steps within 1..=1000, or set it in .ai/agent_roles.json limits",
            ));
        }
        roles.limits.max_steps = n;
    }
    if let Some(ms) = req.run_timeout_ms {
        if !(1_000..=3_600_000).contains(&ms) {
            return Err(AgentError::new(
                "invalid_limit",
                "run_timeout_ms must be 1000..=3600000",
                "pass --run-timeout-ms within 1000..=3600000, or set it in .ai/agent_roles.json limits",
            ));
        }
        roles.limits.run_timeout_ms = ms;
    }
    if let Some(cap) = req.max_cost_micros {
        roles.limits.max_cost_micros = cap;
    }
    if let Some(n) = req.max_tokens {
        if let Err(e) = validate_max_tokens(n) {
            return Err(AgentError::new(
                "invalid_limit",
                e,
                "pass --max-tokens within 1..=131072, or set it per role in .ai/agent_roles.json",
            ));
        }
    }
    if let Some(n) = req.call_timeout_ms {
        if let Err(e) = validate_call_timeout_ms(n) {
            return Err(AgentError::new(
                "invalid_limit",
                e,
                "pass --call-timeout-ms within 10000..=600000, or set it per role in .ai/agent_roles.json",
            ));
        }
    }
    Ok(roles)
}

/// Run one agent task. Never panics on bad input: every refusal is a
/// structured result with `status` != `ok`.
pub fn run_agent_task(root: &Path, req: AgentRunRequest) -> AgentRunResult {
    run_agent_task_with_sink(root, req, None)
}

/// The same run, with a live event sink: every event the run emits is
/// forwarded to `sink` as it happens (the run layer also persists a
/// checkpoint on each step and appends every event to the run's log).
pub fn run_agent_task_with_sink(
    root: &Path,
    req: AgentRunRequest,
    caller_sink: Option<EventSink>,
) -> AgentRunResult {
    let started = Instant::now();
    let mode = req.mode;
    if req.task.trim().is_empty() {
        let mut r = AgentRunResult::refused(mode.as_str(), "empty task");
        r.error_kind = Some("empty_task".to_string());
        r.duration_ms = started.elapsed().as_millis() as u64;
        return r;
    }

    // Resolve the run id. A caller-supplied id is validated as a
    // file stem first (ADR-179): a traversal/blank/over-long id
    // refuses as `invalid_run_id` before anything is written,
    // instead of escaping `.ai/agent_runs/` or silently generating
    // a different id than the caller asked for. An id that already
    // has a record refuses as a duplicate — the caller can inspect
    // or resume it.
    let run_id = match req.run_id.as_deref() {
        Some(id) => {
            if !crate::agent_runs::valid_run_id(id) {
                let mut r = AgentRunResult::refused_err(
                    mode.as_str(),
                    id,
                    crate::agent_runs::invalid_run_id_error(id),
                );
                r.duration_ms = started.elapsed().as_millis() as u64;
                return r;
            }
            let id = id.to_string();
            if record_path(root, &id).exists() {
                let status = load_record(root, &id)
                    .map(|r| r.status.as_str().to_string())
                    .unwrap_or_else(|_| "unknown".to_string());
                let mut r = AgentRunResult::refused_err(
                    mode.as_str(),
                    &id,
                    AgentError::new(
                        "duplicate_run_id",
                        format!("run `{id}` already exists (status {status})"),
                        "use `agent status <run-id>` to inspect it, or `agent resume <run-id>` to continue it",
                    ),
                );
                r.duration_ms = started.elapsed().as_millis() as u64;
                return r;
            }
            id
        }
        _ => new_run_id(&req.task),
    };
    // ADR-478: until the run record exists (step 3), a
    // generated id binds nothing, so a pre-record refusal
    // must not state it: `agent status <generated id>`
    // called the refused run unknown. A caller-stated id
    // echoes, as the invalid-id and duplicate-id refusals
    // above already do; the empty-task refusal states no
    // id either.
    let pre_record_id: &str = if req.run_id.is_some() { &run_id } else { "" };

    // 1. Role map (file) + per-call overrides + limit overrides.
    let roles = match merge_roles(root, &req) {
        Ok(r) => r,
        Err(e) => {
            let mut r = AgentRunResult::refused_err(mode.as_str(), pre_record_id, e);
            r.duration_ms = started.elapsed().as_millis() as u64;
            return r;
        }
    };

    // 2. Recursion guard. On success the depth is raised for this
    // process, so verification commands and tools spawned by the run
    // inherit it (the sandbox env whitelist passes the variable through).
    let child_depth = match check_depth(roles.limits.max_depth) {
        Ok(d) => d,
        Err(e) => {
            let mut r = AgentRunResult::refused_err(
                mode.as_str(),
                pre_record_id,
                AgentError::new(
                    "depth_exceeded",
                    e,
                    "a run is already active in this call chain; raise max_depth in the role map (1..=5) or run outside the nested call",
                ),
            );
            r.duration_ms = started.elapsed().as_millis() as u64;
            return r;
        }
    };
    // ADR-207: a malformed edit-format opt-in refuses before
    // the run exists, never silently dispatching the
    // registry format under the operator's intended arm.
    if let Err(e) = crate::edit_format::validate_edit_format_env() {
        let mut r = AgentRunResult::refused_err(
            mode.as_str(),
            pre_record_id,
            AgentError::new(
                "invalid_configuration",
                e,
                "unset VIBE_ASSEMBLY_EDIT_FORMAT or set block|whole_file|hashline, then re-run",
            ),
        );
        r.duration_ms = started.elapsed().as_millis() as u64;
        return r;
    }
    // The raised depth lives only for this run: the guard restores the
    // previous value on every return path. Without it, a long-lived MCP
    // server process would refuse every run after the first as "nested".
    let depth_guard = EnvDepthGuard::raise(child_depth);

    // 2b. Workspace run lock (ADR-026): one agent run per workspace.
    // A live holder refuses the run with `workspace_busy` (after the
    // wait budget, if any); the guard is held until the run finalizes,
    // so a second run can never write over the first run's state.
    if req.wait_ms > 3_600_000 {
        let mut r = AgentRunResult::refused_err(
            mode.as_str(),
            pre_record_id,
            AgentError::new(
                "invalid_limit",
                "wait_ms must be 0..=3600000",
                "pass --wait-ms within 0..=3600000",
            ),
        );
        r.duration_ms = started.elapsed().as_millis() as u64;
        return r;
    }
    let lock_guard = match acquire_run_lock(root, &run_id, req.wait_ms) {
        Ok(g) => g,
        Err(e) => {
            let mut r = AgentRunResult::refused_err(mode.as_str(), pre_record_id, e);
            r.duration_ms = started.elapsed().as_millis() as u64;
            return r;
        }
    };

    // 3. Create the run record, then execute. From here on the run
    // exists and is inspectable (`agent status <run-id>`).
    let mut record = RunRecord::new(&run_id, &req.task, mode.as_str());
    record.max_steps = roles.limits.max_steps;
    record.max_cost_micros = roles.limits.max_cost_micros;
    record.run_timeout_ms = roles.limits.run_timeout_ms;
    record.max_depth = roles.limits.max_depth;
    record.offline_mock = req.offline_mock;
    if let Err(e) = save_record(root, &record) {
        let mut r = AgentRunResult::refused_err(
            mode.as_str(),
            pre_record_id,
            AgentError::new(
                "run_record_unreadable",
                format!("cannot write run record: {e}"),
                "check the workspace .ai directory is writable",
            ),
        );
        r.duration_ms = started.elapsed().as_millis() as u64;
        return r;
    }
    let mut session = Session::new();
    session.push(NodeKind::Prompt {
        role: "user".to_string(),
        text: req.task.clone(),
    });
    let _ = session.commit();
    execute_run(
        root,
        req,
        roles,
        record,
        session,
        RunBase::default(),
        started,
        caller_sink,
        depth_guard,
        Some(lock_guard),
        false,
        None,
    )
}

/// Resume a run from its last checkpoint instead of restarting it
/// (ADR-024). Only interrupted, cancelled, or failed runs resume; chat
/// runs are single asks and have nothing to resume. The resumed run
/// continues the same record and run id, with the current role map (the
/// operator may have fixed a scope or raised a cap since the run died).
pub fn resume_agent_run(
    root: &Path,
    run_id: &str,
    resume: ResumeRequest,
    caller_sink: Option<EventSink>,
) -> AgentRunResult {
    let started = Instant::now();
    let mut record = match load_record(root, run_id) {
        Ok(r) => r,
        Err(e) => {
            let mut r = AgentRunResult::refused("", e.to_string());
            r.run_id = run_id.to_string();
            r.error_kind = Some(e.code.to_string());
            r.duration_ms = started.elapsed().as_millis() as u64;
            return r;
        }
    };
    let mode = match record.mode.parse::<ExecutionMode>() {
        Ok(m) => m,
        Err(e) => {
            let mut r = AgentRunResult::refused_err(
                "",
                run_id,
                AgentError::new(
                    "run_record_corrupt",
                    format!("run record {run_id} has an unknown mode: {e}"),
                    "the record is corrupt; start a fresh run instead",
                ),
            );
            r.duration_ms = started.elapsed().as_millis() as u64;
            return r;
        }
    };
    if mode == ExecutionMode::Chat {
        let mut r = AgentRunResult::refused_err(
            mode.as_str(),
            run_id,
            AgentError::new(
                "run_not_resumable",
                "chat runs are a single ask and cannot be resumed",
                "start a fresh run with the same task",
            ),
        );
        r.duration_ms = started.elapsed().as_millis() as u64;
        return r;
    }
    let now = now_ms();
    // ADR-103: a provably dead owner makes a `running` record
    // resumable immediately — via the record's owner fields, or
    // (pre-ADR-103 records) via the workspace lock naming this
    // run. No heartbeat wait, no manual state edit.
    let stale_recovery: Option<(Option<u32>, String)> = if record.status == RunStatus::Running {
        record
            .dead_owner_reason()
            .map(|reason| (record.owner_pid, reason))
            .or_else(|| {
                dead_lock_owner_reason(root, run_id).map(|(pid, reason)| (Some(pid), reason))
            })
    } else {
        None
    };
    if !record.is_resumable(now) && stale_recovery.is_none() {
        let status = record.effective_status(now);
        let mut r = AgentRunResult::refused_err(
            mode.as_str(),
            run_id,
            AgentError::new(
                "run_not_resumable",
                format!(
                    "run `{run_id}` is {} and cannot be resumed",
                    status.as_str()
                ),
                "only interrupted, cancelled, or failed runs resume; finished runs are done, refused runs never started",
            ),
        );
        r.duration_ms = started.elapsed().as_millis() as u64;
        return r;
    }
    // ADR-560: seed the resumed segment at every
    // stated source, not the record verbatim beside
    // a log stating more steps and spend than the
    // checkpoint recorded. In memory only here: a
    // refused resume leaves the record file
    // untouched, and the Running write below stamps
    // the floored seed the caps then bound.
    crate::agent_runs::floor_record_at_stated_sources(root, &mut record);
    let session = match crate::agent_runs::load_checkpoint_session(root, run_id) {
        Ok(s) => s,
        Err(e) => {
            let mut r = AgentRunResult::refused("", e.to_string());
            r.run_id = run_id.to_string();
            r.error_kind = Some(e.code.to_string());
            r.duration_ms = started.elapsed().as_millis() as u64;
            return r;
        }
    };
    // Current role map: the operator may have fixed a scope or a cap.
    let mut roles = match load_agent_roles(root) {
        Ok(r) => r.unwrap_or_default(),
        Err(e) => {
            let mut r = AgentRunResult::refused_err(
                mode.as_str(),
                run_id,
                AgentError::new(
                    "invalid_role_file",
                    e,
                    "edit .ai/agent_roles.json or delete it to use defaults",
                ),
            );
            r.duration_ms = started.elapsed().as_millis() as u64;
            return r;
        }
    };
    // Limits: the record's, with the resume overrides.
    roles.limits.max_steps = record.max_steps;
    roles.limits.max_cost_micros = record.max_cost_micros;
    roles.limits.run_timeout_ms = record.run_timeout_ms;
    roles.limits.max_depth = record.max_depth;
    if let Some(n) = resume.max_steps {
        if n == 0 || n > 1_000 {
            let mut r = AgentRunResult::refused_err(
                mode.as_str(),
                run_id,
                AgentError::new(
                    "invalid_limit",
                    "max_steps must be 1..=1000",
                    "pass --max-steps within 1..=1000",
                ),
            );
            r.duration_ms = started.elapsed().as_millis() as u64;
            return r;
        }
        roles.limits.max_steps = n;
    }
    if let Some(ms) = resume.run_timeout_ms {
        if !(1_000..=3_600_000).contains(&ms) {
            let mut r = AgentRunResult::refused_err(
                mode.as_str(),
                run_id,
                AgentError::new(
                    "invalid_limit",
                    "run_timeout_ms must be 1000..=3600000",
                    "pass --run-timeout-ms within 1000..=3600000",
                ),
            );
            r.duration_ms = started.elapsed().as_millis() as u64;
            return r;
        }
        roles.limits.run_timeout_ms = ms;
    }
    if let Some(cap) = resume.max_cost_micros {
        roles.limits.max_cost_micros = cap;
    }
    if let Some(n) = resume.max_tokens {
        if let Err(e) = validate_max_tokens(n) {
            let mut r = AgentRunResult::refused_err(
                mode.as_str(),
                run_id,
                AgentError::new("invalid_limit", e, "pass --max-tokens within 1..=131072"),
            );
            r.duration_ms = started.elapsed().as_millis() as u64;
            return r;
        }
    }
    if let Some(n) = resume.call_timeout_ms {
        if let Err(e) = validate_call_timeout_ms(n) {
            let mut r = AgentRunResult::refused_err(
                mode.as_str(),
                run_id,
                AgentError::new(
                    "invalid_limit",
                    e,
                    "pass --call-timeout-ms within 10000..=600000",
                ),
            );
            r.duration_ms = started.elapsed().as_millis() as u64;
            return r;
        }
    }
    if record.steps >= roles.limits.max_steps {
        let mut r = AgentRunResult::refused_err(
            mode.as_str(),
            run_id,
            AgentError::new(
                "run_not_resumable",
                format!(
                    "run `{run_id}` already used its step cap ({} steps); raise max_steps to continue",
                    record.steps
                ),
                "resume with --max-steps above the steps already done",
            ),
        );
        r.duration_ms = started.elapsed().as_millis() as u64;
        return r;
    }
    let child_depth = match check_depth(roles.limits.max_depth) {
        Ok(d) => d,
        Err(e) => {
            let mut r = AgentRunResult::refused_err(
                mode.as_str(),
                run_id,
                AgentError::new(
                    "depth_exceeded",
                    e,
                    "a run is already active in this call chain; run outside the nested call",
                ),
            );
            r.duration_ms = started.elapsed().as_millis() as u64;
            return r;
        }
    };
    if let Err(e) = crate::edit_format::validate_edit_format_env() {
        let mut r = AgentRunResult::refused_err(
            mode.as_str(),
            run_id,
            AgentError::new(
                "invalid_configuration",
                e,
                "unset VIBE_ASSEMBLY_EDIT_FORMAT or set block|whole_file|hashline, then resume",
            ),
        );
        r.duration_ms = started.elapsed().as_millis() as u64;
        return r;
    }
    let depth_guard = EnvDepthGuard::raise(child_depth);
    // Workspace run lock (ADR-026), acquired before the record flips
    // back to Running so a refused resume leaves the record untouched.
    if resume.wait_ms > 3_600_000 {
        let mut r = AgentRunResult::refused_err(
            mode.as_str(),
            run_id,
            AgentError::new(
                "invalid_limit",
                "wait_ms must be 0..=3600000",
                "pass --wait-ms within 0..=3600000",
            ),
        );
        r.duration_ms = started.elapsed().as_millis() as u64;
        return r;
    }
    let lock_guard = match acquire_run_lock(root, run_id, resume.wait_ms) {
        Ok(g) => g,
        Err(e) => {
            let mut r = AgentRunResult::refused_err(mode.as_str(), run_id, e);
            r.duration_ms = started.elapsed().as_millis() as u64;
            return r;
        }
    };
    record.status = RunStatus::Running;
    record.resumes += 1;
    record.last_heartbeat_ms = now;
    // This segment's owner is this process (ADR-103).
    record.owner_pid = Some(std::process::id());
    record.owner_started_at_ms = va_core::lock::process_start_ms(std::process::id());
    record.finished_at_ms = None;
    record.error = None;
    record.error_kind = None;
    // The previous segment's stop reason described why *it*
    // stopped; the resumed segment has not stopped yet (ADR-061).
    record.stop_reason = None;
    record.budget_kind = None;
    record.failure_category = None;
    if let Err(e) = save_record(root, &record) {
        let mut r = AgentRunResult::refused_err(
            mode.as_str(),
            run_id,
            AgentError::new(
                "run_record_unreadable",
                format!("cannot write run record: {e}"),
                "check the workspace .ai directory is writable",
            ),
        );
        r.duration_ms = started.elapsed().as_millis() as u64;
        return r;
    }
    let base = RunBase {
        steps: record.steps,
        patches: record.patches,
        verifications: record.verifications,
        judge_rejections: record.judge_rejections,
        cost_micros: record.cost_micros,
        cost_by_role: record.cost_by_role.clone(),
        files_touched: record.files_touched.clone(),
        duration_ms: record.duration_ms,
        usage_by_role: record.usage_by_role.clone(),
    };
    let req = AgentRunRequest {
        task: record.task.clone(),
        mode,
        role_overrides: BTreeMap::new(),
        max_steps: Some(roles.limits.max_steps),
        run_timeout_ms: Some(roles.limits.run_timeout_ms),
        max_cost_micros: Some(roles.limits.max_cost_micros),
        max_tokens: resume.max_tokens,
        call_timeout_ms: resume.call_timeout_ms,
        offline_mock: record.offline_mock,
        effort: ReasoningEffort::Auto,
        run_id: Some(run_id.to_string()),
        router_auth: resume.router_auth.clone(),
        wait_ms: resume.wait_ms,
    };
    execute_run(
        root,
        req,
        roles,
        record,
        session,
        base,
        started,
        caller_sink,
        depth_guard,
        Some(lock_guard),
        true,
        stale_recovery,
    )
}

/// Totals a resumed run carries in, so results and caps bound the whole
/// logical run rather than just the new segment.
#[derive(Debug, Clone, Default)]
struct RunBase {
    steps: u32,
    patches: u32,
    verifications: u32,
    judge_rejections: u32,
    cost_micros: u64,
    cost_by_role: BTreeMap<String, u64>,
    files_touched: Vec<String>,
    duration_ms: u64,
    /// Usage recorded by previous segments (ADR-111); `None`
    /// for a fresh run or a pre-ADR-111 record (unknown).
    usage_by_role: Option<BTreeMap<String, RolePromptUsage>>,
}

/// Mutable state shared by a run's event sinks: the record being built,
/// the latest known spend, and the caller's sink.
struct SinkState {
    root: PathBuf,
    record: RunRecord,
    step_offset: u32,
    last_engine_step: u32,
    last_cost_micros: u64,
    last_cost_by_role: BTreeMap<String, u64>,
    caller_sink: Option<EventSink>,
    /// The workspace run lock's path, when this run holds it: the
    /// heartbeat is refreshed on every finished step so a long run is
    /// never mistaken for a dead one.
    lock_path: Option<PathBuf>,
    /// First-touch before-images for `runs diff` (ADR-062),
    /// loaded lazily on the segment's first write so a chat or
    /// read-only segment never touches the store. The store
    /// itself enforces first-touch across segments.
    snapshots: Option<SnapshotStore>,
    /// The open slice's receipt accumulator (ADR-143): fed
    /// every event, minted into a `SliceReceipt` at each
    /// `StepFinished` and flushed before the terminal event
    /// for a slice the run died inside.
    receipt_acc: SliceAccumulator,
    /// Cost aggregate carried in from previous segments
    /// (ADR-143), captured from the record at segment start.
    base_cost_state: CostState,
    base_measured_cost_micros: Option<u64>,
    base_unknown_cost_calls: Option<u64>,
    /// This segment's receipted cost totals (ADR-143).
    seg_priced_calls: u64,
    seg_unknown_cost_calls: u64,
    seg_measured_cost_micros: u64,
    /// Logical step of the slice currently open (ADR-143),
    /// set at `StepStarted`; `None` between slices, when the
    /// next slice's planner calls are already accumulating.
    open_slice_step: Option<u32>,
}

impl SinkState {
    /// Combined run cost honesty (ADR-143): previous segments'
    /// recorded state plus this segment's receipted totals.
    fn combined_cost(&self) -> (CostState, Option<u64>, Option<u64>) {
        let unknown_positive = self.seg_unknown_cost_calls > 0
            || match self.base_unknown_cost_calls {
                Some(n) => n > 0,
                None => self.base_cost_state != CostState::Measured,
            };
        let priced_positive = self.seg_priced_calls > 0
            || self.base_measured_cost_micros.is_some_and(|m| m > 0)
            || self.base_cost_state == CostState::Partial;
        let unknown_calls = self
            .base_unknown_cost_calls
            .map(|n| n.saturating_add(self.seg_unknown_cost_calls));
        if !unknown_positive {
            (
                CostState::Measured,
                self.base_measured_cost_micros
                    .map(|m| m.saturating_add(self.seg_measured_cost_micros)),
                unknown_calls,
            )
        } else if priced_positive {
            (
                CostState::Partial,
                Some(
                    self.base_measured_cost_micros
                        .unwrap_or(0)
                        .saturating_add(self.seg_measured_cost_micros),
                ),
                unknown_calls,
            )
        } else {
            (CostState::Unknown, None, unknown_calls)
        }
    }

    /// Mint the open slice's receipt (ADR-143), fold it into
    /// the segment totals, and stamp the record's cost fields
    /// so `runs list`/`status` mid-run read honestly too.
    #[allow(clippy::too_many_arguments)]
    fn mint_receipt(
        &mut self,
        step: u32,
        action: String,
        outcome: String,
        gate_command: Option<String>,
        gate_tree: Option<String>,
        detail: String,
        at_ms: u64,
    ) -> AgentEvent {
        let receipt =
            self.receipt_acc
                .finish(step, action, outcome, gate_command, gate_tree, detail);
        self.seg_priced_calls = self.seg_priced_calls.saturating_add(receipt.priced_calls);
        self.seg_unknown_cost_calls = self
            .seg_unknown_cost_calls
            .saturating_add(receipt.unknown_cost_calls);
        self.seg_measured_cost_micros = self
            .seg_measured_cost_micros
            .saturating_add(receipt.measured_cost_micros.unwrap_or(0));
        self.open_slice_step = None;
        let (state, measured, unknown) = self.combined_cost();
        self.record.cost_state = state;
        self.record.measured_cost_micros = measured;
        self.record.unknown_cost_calls = unknown;
        AgentEvent::new(
            self.record.run_id.clone(),
            step,
            at_ms,
            AgentEventKind::SliceReceipt { receipt },
        )
    }

    /// Append a minted receipt to the log, forward it to the
    /// caller, and persist the record's updated cost fields.
    fn emit_receipt(&mut self, receipt_event: &AgentEvent, session: &Session) {
        append_event(&self.root, &self.record.run_id, receipt_event);
        if let Some(caller) = self.caller_sink.as_mut() {
            caller(receipt_event, session);
        }
        let record = self.record.clone();
        let _ = save_record(&self.root, &record);
    }
}

/// The single funnel for a run's events: normalizes the step number
/// (planner completion events carry the planner's counter; the log uses
/// the engine's), tracks the latest spend, persists a checkpoint on
/// every finished step and on every plan (ADR-070, before the code
/// call the plan leads to), appends the event to the run's log, and
/// forwards it to the caller's sink. Never panics and never fails the run: a
/// persistence failure here is best-effort (the terminal record write
/// at the end of the run is authoritative).
fn forward_event(state: &Rc<RefCell<SinkState>>, event: &AgentEvent, session: &Session) {
    let mut event = event.clone();
    {
        let mut s = state.borrow_mut();
        // ADR-143: every event feeds the open slice's receipt
        // accumulator; a terminal event first flushes a slice
        // the run died inside, so its receipt precedes the
        // terminal event in the log (finalize_run flushes
        // earlier still, so the embedded summary includes it;
        // this is the backstop for any other terminal path).
        s.receipt_acc.observe(&event.kind);
        if let AgentEventKind::StepStarted { .. } = &event.kind {
            s.open_slice_step = Some(s.step_offset + event.step);
        }
        let terminal_flush = match &event.kind {
            AgentEventKind::RunFinished { status, error, .. } => Some((
                if status == "ok" {
                    "completed"
                } else {
                    "failed"
                },
                error.clone().unwrap_or_default(),
            )),
            AgentEventKind::RunCancelled { .. } => Some(("cancelled", String::new())),
            _ => None,
        };
        if let Some((outcome, detail)) = terminal_flush {
            flush_pending_receipt(&mut s, session, event.at_ms, outcome, &detail);
        }
        match &event.kind {
            AgentEventKind::StepStarted { .. } | AgentEventKind::StepFinished { .. } => {
                s.last_engine_step = event.step;
            }
            AgentEventKind::Completion {
                role,
                total_cost_micros,
                role_total_cost_micros,
                ..
            } => {
                event.step = s.last_engine_step;
                s.last_cost_micros = *total_cost_micros;
                s.last_cost_by_role
                    .insert(role.clone(), *role_total_cost_micros);
            }
            AgentEventKind::ModelCall {
                role,
                system_bytes,
                user_bytes,
                completion_bytes,
                latency_ms,
                ..
            } => {
                // ADR-111: accumulate into the record being built
                // so checkpoint writes carry usage too; a segment
                // that dies mid-step still leaves the event log,
                // which the summary prefers. The record starts
                // from the previous segment's recorded usage on
                // resume, so this bounds the whole logical run.
                let by_role = s.record.usage_by_role.get_or_insert_with(BTreeMap::new);
                let usage = by_role.entry(role.clone()).or_default();
                usage.calls = usage.calls.saturating_add(1);
                usage.system_bytes = usage.system_bytes.saturating_add(*system_bytes);
                usage.user_bytes = usage.user_bytes.saturating_add(*user_bytes);
                usage.completion_bytes = usage.completion_bytes.saturating_add(*completion_bytes);
                usage.latency_ms_total = usage.latency_ms_total.saturating_add(*latency_ms);
                usage.latency_ms_max = usage.latency_ms_max.max(*latency_ms);
            }
            AgentEventKind::FallbackUsed {
                role, next_model, ..
            } => {
                // Persist the sticky fallback immediately (ADR-049),
                // not at the next checkpoint: the segment may die in
                // this same step, and the resume must not restart
                // the role on the model that just failed or refused.
                s.record
                    .fallback_models
                    .insert(role.clone(), next_model.clone());
                let record = s.record.clone();
                let _ = save_record(&s.root, &record);
            }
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
            } if source == "captured" || source == "cache" => {
                // Persist the baseline on the record the moment
                // it is decided (ADR-118), not at the next
                // checkpoint: a segment that dies in its first
                // model call still resumes with the same
                // exclusions instead of recapturing on a
                // possibly patched workspace.
                s.record.gate_baseline = Some(GateBaseline {
                    source: if source == "captured" {
                        BaselineSource::Captured
                    } else {
                        BaselineSource::Cache
                    },
                    commands: commands.clone(),
                    failing_tests: failing_tests.clone(),
                    failing_test_fingerprints: failing_test_fingerprints.clone(),
                    check_signature: check_signature.clone(),
                    test_signature: test_signature.clone(),
                    duration_ms: *duration_ms,
                    fingerprint: fingerprint.clone(),
                    detail: detail.clone(),
                });
                let record = s.record.clone();
                let _ = save_record(&s.root, &record);
            }
            AgentEventKind::BudgetDowngrade { role, to_model, .. } => {
                // Same persistence as a fallback (ADR-064): the
                // downgraded model is the role's sticky head, so a
                // resumed segment seeds it instead of returning to
                // the expensive model the budget already left. The
                // seeded spend is already past 80%, so the resumed
                // segment may downgrade once more from there if a
                // cheaper candidate remains after it.
                s.record
                    .fallback_models
                    .insert(role.clone(), to_model.clone());
                let record = s.record.clone();
                let _ = save_record(&s.root, &record);
            }
            _ => {}
        }
        if let AgentEventKind::Checkpoint { .. } = &event.kind {
            // Early checkpoint (ADR-070): a plan exists and the
            // code call it leads to has not happened yet. Persist
            // the session now, so a death in that call — step 1,
            // before any StepFinished checkpoint — resumes instead
            // of refusing with `run_checkpoint_missing`. The
            // checkpoint's step is the completed-step count so
            // far (0 for the first plan): no step has finished,
            // and claiming one would inflate the record. Cost and
            // heartbeat ride along exactly as on StepFinished, so
            // a resumed segment seeds spend honestly and the run
            // is not mistaken for stale while the code call runs.
            s.record.cost_micros = s.last_cost_micros;
            s.record.cost_by_role = s.last_cost_by_role.clone();
            s.record.last_heartbeat_ms = now_ms();
            let completed_steps = s.record.steps;
            s.record.checkpoints.push(RunCheckpoint {
                step: completed_steps,
                session_head: session.head(),
                at_ms: event.at_ms,
            });
            let _ = save_checkpoint_session(&s.root, &s.record.run_id, session);
            let record = s.record.clone();
            let _ = save_record(&s.root, &record);
            if let Some(lock_path) = &s.lock_path {
                touch_lock_file(lock_path, &s.record.run_id);
            }
        }
        if let AgentEventKind::StepFinished { action, .. } = &event.kind {
            let step = s.step_offset + event.step;
            s.record.steps = step;
            s.record.current_step = step;
            s.record.current_action = Some(action.clone());
            s.record.cost_micros = s.last_cost_micros;
            s.record.cost_by_role = s.last_cost_by_role.clone();
            s.record.last_heartbeat_ms = now_ms();
            s.record.checkpoints.push(RunCheckpoint {
                step,
                session_head: session.head(),
                at_ms: event.at_ms,
            });
            let _ = save_checkpoint_session(&s.root, &s.record.run_id, session);
            let record = s.record.clone();
            let _ = save_record(&s.root, &record);
            if let Some(lock_path) = &s.lock_path {
                touch_lock_file(lock_path, &s.record.run_id);
            }
        }
        append_event(&s.root, &s.record.run_id, &event);
        if let Some(caller) = s.caller_sink.as_mut() {
            caller(&event, session);
        }
        // ADR-143: a finished step receipts immediately after
        // its StepFinished, binding the slice's calls, cost
        // state, quota signals, and gate evidence tree.
        if let AgentEventKind::StepFinished {
            action,
            verified,
            judge,
            gate_command,
            gate_tree,
        } = &event.kind
        {
            let step = s.step_offset + event.step;
            let outcome =
                outcome_for_step(action, *verified, judge.as_deref(), s.receipt_acc.patches());
            let receipt_event = s.mint_receipt(
                step,
                action.clone(),
                outcome,
                gate_command.clone(),
                gate_tree.clone(),
                String::new(),
                event.at_ms,
            );
            s.emit_receipt(&receipt_event, session);
        }
    }
}

/// Flush the open slice's receipt at run end (ADR-143): a
/// slice the run died inside (transport exhaustion, abort
/// before an action, chat completion) still receipts, with
/// the terminal outcome and any quota signal the terminal
/// error states. No pending slice, no receipt.
fn flush_pending_receipt(
    s: &mut SinkState,
    session: &Session,
    at_ms: u64,
    outcome: &str,
    detail: &str,
) {
    if !s.receipt_acc.pending() {
        return;
    }
    if !detail.is_empty() {
        let model = s.receipt_acc.last_model().unwrap_or("unknown").to_string();
        s.receipt_acc.note_quota_signal(&model, detail);
    }
    let step = s
        .open_slice_step
        .unwrap_or_else(|| s.step_offset + s.last_engine_step + 1);
    let action = s
        .receipt_acc
        .started_action()
        .map(str::to_string)
        .unwrap_or_else(|| {
            if outcome == "completed" {
                "chat".to_string()
            } else {
                "unfinished".to_string()
            }
        });
    let receipt_event = s.mint_receipt(
        step,
        action,
        outcome.to_string(),
        None,
        None,
        detail.to_string(),
        at_ms,
    );
    s.emit_receipt(&receipt_event, session);
}

fn make_sink(state: Rc<RefCell<SinkState>>) -> EventSink {
    Box::new(move |event, session| forward_event(&state, event, session))
}

/// The engine's first-touch snapshot sink (ADR-062): persists the
/// before-image of every file this run writes, first touch only,
/// so `agent runs diff` can show what the run changed. Best
/// effort by design — a snapshot that cannot be saved leaves the
/// diff honestly unavailable for that file; it never blocks or
/// fails the write it describes.
fn make_snapshot_sink(state: Rc<RefCell<SinkState>>) -> SnapshotSink {
    Box::new(move |rel, before| {
        let mut s = state.borrow_mut();
        if s.snapshots.is_none() {
            s.snapshots = Some(SnapshotStore::load(
                &s.root.clone(),
                &s.record.run_id.clone(),
            ));
        }
        if let Some(store) = s.snapshots.as_mut() {
            if store.record_first_touch(rel, before) {
                let _ = store.save();
            }
        }
    })
}

/// Whether every role this run will use is external (map or override).
/// An unmapped role counts as NOT external: the allocator may still pick
/// a model for it, so the run may still need the Router.
fn roles_all_external(req: &AgentRunRequest, roles: &AgentRoles) -> bool {
    let used_roles: &[&str] = if req.mode == ExecutionMode::Chat {
        &["chat"]
    } else {
        &["boss", "code", "debug"]
    };
    used_roles
        .iter()
        .all(|role| match req.role_overrides.get(*role) {
            Some(o) if !o.model.trim().is_empty() => {
                o.model.trim() == va_core::agent_roles::EXTERNAL_MODEL
            }
            _ => roles.roles.get(*role).is_some_and(|m| m.is_external()),
        })
}

/// The roles a run in this mode will actually call.
fn used_roles_for(mode: ExecutionMode) -> &'static [&'static str] {
    if mode == ExecutionMode::Chat {
        &["chat"]
    } else {
        &["boss", "code", "debug"]
    }
}

/// One used role's candidate models in chain order (primary, then
/// fallbacks), honouring per-call overrides exactly as the run merge
/// does: an override replaces the primary and keeps the map's chain,
/// an external override drops the chain. `None` when the role is
/// unmapped — the allocator may still pick a Router model for it.
fn used_role_candidates(
    req: &AgentRunRequest,
    roles: &AgentRoles,
    role: &str,
) -> Option<Vec<String>> {
    let entry = roles.roles.get(role);
    let primary = match req.role_overrides.get(role) {
        Some(o) if !o.model.trim().is_empty() => o.model.trim().to_string(),
        _ => entry?.model.clone(),
    };
    let mut candidates = vec![primary.clone()];
    if primary != va_core::agent_roles::EXTERNAL_MODEL {
        if let Some(entry) = entry {
            candidates.extend(entry.fallbacks.iter().cloned());
        }
    }
    Some(candidates)
}

/// Whether every role this run will use is external or targets only
/// the local endpoint (ADR-113): such a run never calls the Router,
/// so the Router pre-flight (and a malformed Router override) must
/// not refuse it. An unmapped role counts as NOT local-only, and a
/// single Router candidate anywhere in a used chain makes the run
/// Router-touching.
fn roles_all_local_or_external(req: &AgentRunRequest, roles: &AgentRoles) -> bool {
    used_roles_for(req.mode).iter().all(|role| {
        used_role_candidates(req, roles, role).is_some_and(|candidates| {
            candidates
                .iter()
                .all(|model| model == va_core::agent_roles::EXTERNAL_MODEL || is_local_model(model))
        })
    })
}

/// Pre-flight chain degradation (ADR-199): split every role's
/// candidate chain into the candidates this Router advertises (plus
/// `local:` candidates, judged against the local catalogue instead)
/// and the Router candidates it does not. A role keeps its advertised
/// candidates in chain order — a promo model present on one Router
/// and absent on another (the wave-114 `nararouter/mistral-5-0-nano`
/// shape) no longer refuses a run whose fallbacks are healthy here.
/// The dropped candidates are returned so the run states each drop as
/// a `FallbackUsed` event, never silently. A role with NO kept
/// candidate is a refusal problem naming every unknown model, exactly
/// as the pre-ADR-199 all-or-nothing validation did: a typo'd chain
/// still fails closed before spend.
struct ChainDegradation {
    /// Effective chain per role (kept candidates, chain order). A
    /// refused role keeps its original chain; the run never starts.
    effective: BTreeMap<String, Vec<String>>,
    /// `(role, dropped_model, next_model)` per dropped candidate of a
    /// surviving role, in role/chain order.
    dropped: Vec<(String, String, String)>,
    /// Refusal problems for roles with no kept candidate.
    problems: Vec<String>,
}

fn degrade_unadvertised_chains(
    roles: &AgentRoles,
    advertised: &[GatewayModel],
) -> ChainDegradation {
    let ids: std::collections::HashSet<&str> = advertised.iter().map(|m| m.id.as_str()).collect();
    let mut out = ChainDegradation {
        effective: BTreeMap::new(),
        dropped: Vec::new(),
        problems: Vec::new(),
    };
    for (role, entry) in &roles.roles {
        if entry.is_external() {
            out.effective
                .insert(role.clone(), vec![entry.model.clone()]);
            continue;
        }
        let chain: Vec<String> = std::iter::once(entry.model.clone())
            .chain(entry.fallbacks.iter().cloned())
            .collect();
        let (kept, dropped): (Vec<String>, Vec<String>) = chain
            .iter()
            .cloned()
            .partition(|model| is_local_model(model) || ids.contains(model.as_str()));
        if kept.is_empty() {
            for (index, model) in chain.iter().enumerate() {
                out.problems.push(if index == 0 {
                    format!("role `{role}` maps to `{model}`, which the Router does not advertise")
                } else {
                    format!("role `{role}` fallback `{model}` is not advertised by the Router")
                });
            }
            out.effective.insert(role.clone(), chain);
            continue;
        }
        for model in dropped {
            out.dropped.push((role.clone(), model, kept[0].clone()));
        }
        out.effective.insert(role.clone(), kept);
    }
    out
}

/// Validate the used roles' local targets against the accepted node
/// (ADR-113), probing it once. Returns the live node (for the planner
/// config) and every problem that must refuse the run before spend:
///
/// - a local model the accepted node does not advertise — refused
///   before spend with the exact fix, even though a model-shaped
///   404 would now walk a Router fallback (ADR-199): pre-flight
///   naming the unadvertised model beats discovering it mid-run;
/// - a used role whose candidates are all local while no accepted
///   node answers — there is nothing to call.
///
/// A local primary with a Router fallback and the node down is NOT a
/// problem: the planner's local candidate fails fallback-eligible and
/// the chain walks, exactly as a dead Router primary would.
fn local_target_problems(
    root: &Path,
    req: &AgentRunRequest,
    roles: &AgentRoles,
) -> (Option<LocalNodeStatus>, Vec<String>) {
    let used = used_roles_for(req.mode);
    let targets: Vec<(String, String, bool)> = local_role_targets(roles)
        .into_iter()
        .filter(|(role, _, _)| used.contains(&role.as_str()))
        .collect();
    // Per-call overrides can name a local target the map does not.
    let mut override_targets: Vec<(String, String)> = Vec::new();
    for role in used {
        if let Some(o) = req.role_overrides.get(*role) {
            if let Some(inner) = local_model_id(o.model.trim()) {
                override_targets.push((role.to_string(), inner.to_string()));
            }
        }
    }
    if targets.is_empty() && override_targets.is_empty() {
        return (None, Vec::new());
    }
    let node = accepted_local_node(root, 400);
    let mut problems = Vec::new();
    match &node {
        Some(node) => {
            for (role, inner, fallback) in &targets {
                if !node.models.iter().any(|m| m == inner) {
                    problems.push(format!(
                        "role `{role}`{} targets `local:{inner}`, which the accepted Vibe Local node does not advertise (it serves: {})",
                        if *fallback { " fallback" } else { "" },
                        if node.models.is_empty() {
                            "no models".to_string()
                        } else {
                            node.models.join(", ")
                        }
                    ));
                }
            }
            for (role, inner) in &override_targets {
                if !node.models.iter().any(|m| m == inner) {
                    problems.push(format!(
                        "role `{role}` override targets `local:{inner}`, which the accepted Vibe Local node does not advertise"
                    ));
                }
            }
        }
        None => {
            // Why is there no accepted node? Name the exact state so
            // the fix is one step, not a guess.
            let reason = match load_local_offer(root) {
                Ok(Some(record)) if record.state == LocalOfferState::Declined => {
                    "the local-node offer was declined for this workspace (reset it with `vibe-assembly-agent doctor --reset-local-offer`, then accept)".to_string()
                }
                Ok(Some(record)) => format!(
                    "the accepted Vibe Local node at {} is not answering",
                    record.endpoint()
                ),
                Ok(None) => {
                    "Vibe Local has not been accepted as a provider for this workspace (run `vibe-assembly-agent doctor --accept-local` with Vibe Local running)".to_string()
                }
                Err(e) => format!("the local-node offer record is unreadable: {e}"),
            };
            for role in used {
                let Some(candidates) = used_role_candidates(req, roles, role) else {
                    continue;
                };
                let all_local = candidates.iter().all(|model| {
                    model == va_core::agent_roles::EXTERNAL_MODEL || is_local_model(model)
                });
                let has_local = candidates.iter().any(|model| is_local_model(model));
                if all_local && has_local {
                    problems.push(format!(
                        "role `{role}` targets only local models but {reason}"
                    ));
                }
            }
        }
    }
    (node, problems)
}

/// Pre-run cost estimate. Honest by construction:
/// - offline mock: 0 (no Router calls are made);
/// - every model the run will use is free: 0;
/// - otherwise: unknown — the Router publishes no per-model pricing, so
///   no number is invented.
fn estimate_cost(
    req: &AgentRunRequest,
    roles: &AgentRoles,
    advertised: &[GatewayModel],
) -> (Option<u64>, String) {
    if req.offline_mock {
        return (Some(0), "offline mock makes no Router calls".to_string());
    }
    let used_roles: &[&str] = if req.mode == ExecutionMode::Chat {
        &["chat"]
    } else {
        &["boss", "code", "debug"]
    };
    let mut models = Vec::new();
    for role in used_roles {
        let model = match req.role_overrides.get(*role) {
            Some(o) if !o.model.trim().is_empty() => Some(o.model.clone()),
            _ => roles.roles.get(*role).map(|m| m.model.clone()),
        };
        match model {
            // An external role costs nothing: the caller supplies it, so
            // Assembly places no Router call for it.
            Some(m) if m == va_core::agent_roles::EXTERNAL_MODEL => {}
            Some(m) => models.push(m),
            None => {
                return (
                    None,
                    format!("role `{role}` has no mapped model; its cost is unknown"),
                );
            }
        }
    }
    if models.is_empty() {
        return (
            Some(0),
            "every role this run uses is external — the caller supplies them, so Assembly makes no Router calls".to_string(),
        );
    }
    if models.iter().all(|m| is_free_model(m, advertised)) {
        (
            Some(0),
            if models.iter().all(|m| is_local_model(m)) {
                "every model this run will use is local ($0)".to_string()
            } else if models.iter().any(|m| is_local_model(m)) {
                "every model this run will use is free or local ($0)".to_string()
            } else {
                "every model this run will use is free via the Router".to_string()
            },
        )
    } else {
        (
            None,
            "the Router publishes no per-model pricing, so the cost of paid models cannot be estimated"
                .to_string(),
        )
    }
}

/// What a dry-run preview reports for one role.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PreviewRole {
    pub role: String,
    pub model: String,
    pub external: bool,
    /// The model targets the accepted Vibe Local endpoint
    /// (`local:<model-id>`, ADR-113) instead of the Router.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub local: bool,
    /// The local model's stated tier with its basis (ADR-113), e.g.
    /// `weak · 1.7B in model id`. Present only for local targets.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub local_tier: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub fallbacks: Vec<String>,
    pub tools: PreviewTools,
    pub role_cap_micros: Option<u64>,
    /// The output cap (`max_tokens`) this role's model calls would
    /// carry: per-call override > the role's map value > the 16384
    /// default (ADR-027). Always concrete — a preview that reports a
    /// cap must report the one the run would actually send.
    pub max_tokens: u32,
    /// The per-call completion timeout (`call_timeout_ms`) this
    /// role's model calls would carry, before the deadline clamp:
    /// per-call override > the role's map value > the 180000 ms
    /// default (ADR-065). Always concrete, like `max_tokens`.
    /// `#[serde(default)]` (the 180 s default) so previews serialized
    /// before ADR-065 still parse.
    #[serde(default = "default_preview_call_timeout_ms")]
    pub call_timeout_ms: u64,
}

/// Serde default for `PreviewRole::call_timeout_ms` on pre-ADR-065
/// preview documents.
fn default_preview_call_timeout_ms() -> u64 {
    DEFAULT_CHAT_TIMEOUT_MS
}

/// A role's tool scope, as the preview reports it.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PreviewTools {
    pub patch: bool,
    pub verify: bool,
}

/// Per-role model validation in a preview.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PreviewValidation {
    pub role: String,
    pub model: String,
    /// `ok` | `unknown` | `external` | `local` | `assignment` |
    /// `unvalidated` | `mock`. `assignment` (ADR-123): the role had
    /// no mapped model and the preview resolved it from the live
    /// Router assignment, exactly as a run would.
    pub status: String,
}

/// The files a preview can (and cannot) promise.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PreviewFiles {
    /// False whenever the engine loop discovers its targets
    /// adaptively: a dry-run makes no model calls, so the file list
    /// cannot be known in advance — and is reported unknown, never
    /// invented. True only for modes that deterministically touch no
    /// files (chat).
    pub known: bool,
    pub files: Vec<String>,
    pub note: String,
}

/// Why a previewed run would not run.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PreviewRefusal {
    pub code: String,
    pub message: String,
    pub fix: String,
}

/// A dry-run preview (ADR-026): everything a run WOULD do, computed
/// without executing anything, writing anything, or calling any model.
/// The only network calls a preview may make are the read-only
/// `GET /v1/models` metadata fetch for validation and, when a used
/// role has no mapped model, the read-only `GET /v1/assignment`
/// fetch that resolves it the way a run would (ADR-123) — never a
/// chat completion. No run record is created, no lock is taken, no session
/// is written.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AgentRunPreview {
    pub dry_run: bool,
    pub would_run: bool,
    pub mode: String,
    /// The task, truncated to 500 chars (with `task_truncated` set).
    pub task_preview: String,
    pub task_truncated: bool,
    pub roles: Vec<PreviewRole>,
    pub max_steps: u32,
    pub max_cost_micros: u64,
    pub run_timeout_ms: u64,
    pub max_depth: u32,
    pub estimated_cost_micros: Option<u64>,
    pub cost_estimate_basis: String,
    pub models_validated: Vec<PreviewValidation>,
    pub files: PreviewFiles,
    pub would_call_models: bool,
    pub refusal: Option<PreviewRefusal>,
}

/// Fill preview roles that have no mapped model from the live Router
/// assignment (ADR-123): a run with no role map resolves each role
/// from the assignment in `resolve_model`, so a preview that left
/// those rows empty reported `would_run` with no model, no
/// validation, and unknown cost for exactly the Router-path shape.
/// Only empty, non-external rows fill, only from an assignment entry
/// naming that role; anything else stays empty and is reported
/// `unvalidated` as before. Returns how many rows filled.
fn fill_preview_from_assignment(
    preview_roles: &mut [PreviewRole],
    assignment_roles: &[(String, String)],
) -> usize {
    let mut filled = 0;
    for row in preview_roles.iter_mut() {
        if row.external || !row.model.is_empty() {
            continue;
        }
        if let Some((_, model)) = assignment_roles
            .iter()
            .find(|(mode, model)| mode == &row.role && !model.trim().is_empty())
        {
            row.model = model.clone();
            filled += 1;
        }
    }
    filled
}

/// ADR-374: a preview creates no run and takes no lock,
/// so a stated run id or lock wait beside it cannot bind
/// and refuses by name instead of dropping at success.
/// The zero wait is the default and still previews.
/// Shared by the run preview and the plan preview, whose
/// all-external steps never reach the run preview.
pub(crate) fn refuse_preview_run_controls(req: &AgentRunRequest) -> Result<(), AgentError> {
    if req.run_id.is_some() {
        return Err(AgentError::new(
            "invalid_combination",
            "`run_id` would be ignored beside a dry-run preview (a preview creates no run); drop `run_id` or run for real",
            "drop `run_id`, or omit the preview to create the run under that id",
        ));
    }
    if req.wait_ms > 0 {
        return Err(AgentError::new(
            "invalid_combination",
            "`wait_ms` would be ignored beside a dry-run preview (a preview takes no workspace run lock); drop `wait_ms` or run for real",
            "drop `wait_ms`, or omit the preview to wait for the lock",
        ));
    }
    Ok(())
}

/// Build a dry-run preview for a run request. Hard input errors (bad
/// role file, unknown override role, out-of-range limit) are returned
/// as `Err`; a run that would be refused at pre-flight (unknown model,
/// unreachable Router) is returned as a preview with `would_run: false`
/// and a `refusal` — the preview itself is the answer.
pub fn preview_agent_run(
    root: &Path,
    req: &AgentRunRequest,
) -> Result<AgentRunPreview, AgentError> {
    if req.task.trim().is_empty() {
        return Err(AgentError::new(
            "empty_task",
            "empty task",
            "pass a non-empty task to preview",
        ));
    }
    if req.wait_ms > 3_600_000 {
        return Err(AgentError::new(
            "invalid_limit",
            "wait_ms must be 0..=3600000",
            "pass --wait-ms within 0..=3600000",
        ));
    }
    refuse_preview_run_controls(req)?;
    let roles = merge_roles(root, req)?;
    let mode = req.mode;
    let auth = req
        .router_auth
        .clone()
        .unwrap_or_else(|| RouterAuth::discover(Some(root)));
    let used_roles: &[&str] = if mode == ExecutionMode::Chat {
        &["chat"]
    } else {
        &["boss", "code", "debug"]
    };
    // Per-role preview rows: the model the run would resolve (override
    // wins over the map, exactly as a run resolves it).
    let mut preview_roles: Vec<PreviewRole> = Vec::new();
    for role in used_roles {
        let (model, external) = match req.role_overrides.get(*role) {
            Some(o) if !o.model.trim().is_empty() => (
                o.model.clone(),
                o.model.trim() == va_core::agent_roles::EXTERNAL_MODEL,
            ),
            _ => match roles.roles.get(*role) {
                Some(e) => (e.model.clone(), e.is_external()),
                None => (String::new(), false),
            },
        };
        // Fallbacks follow the run's merge exactly (set_role keeps the
        // map's chain for a non-external override, drops it for an
        // external override).
        let fallbacks = if external {
            Vec::new()
        } else {
            roles
                .roles
                .get(*role)
                .map(|e| e.fallbacks.clone())
                .unwrap_or_default()
        };
        let scope = roles.role_scope(role);
        // The cap the run would actually send for this role (ADR-027):
        // the per-call override first, then the role's map value, then
        // the default. `merge_roles` already validated the per-call
        // value, and the map parser validated the role value.
        let max_tokens = req
            .max_tokens
            .or_else(|| roles.role_max_tokens(role))
            .unwrap_or_else(|| crate::live_planner::role_default_max_tokens(role));
        // The configured per-call timeout the run would use for this
        // role (ADR-065), same precedence; the deadline clamp applies
        // per attempt at run time and is not previewed.
        let call_timeout_ms = req
            .call_timeout_ms
            .or_else(|| roles.role_call_timeout_ms(role))
            .unwrap_or(DEFAULT_CHAT_TIMEOUT_MS);
        let local_tier = local_model_id(&model).map(va_core::local_node::local_tier_statement);
        preview_roles.push(PreviewRole {
            role: role.to_string(),
            local: local_tier.is_some(),
            local_tier,
            model,
            external,
            fallbacks,
            tools: PreviewTools {
                patch: scope.patch,
                verify: scope.verify,
            },
            role_cap_micros: roles.role_cap(role),
            max_tokens,
            call_timeout_ms,
        });
    }
    // Validation against the live Router list — skipped exactly when a
    // run skips its pre-flight (offline mock, or every used role
    // external). A fetch failure is a refusal, mirroring the run.
    let mut validated: Vec<PreviewValidation> = Vec::new();
    let mut refusal: Option<PreviewRefusal> = None;
    let mut advertised: Vec<GatewayModel> = Vec::new();
    // Models-fetch timeout (ADR-073), resolved once: environment,
    // else the 900 ms default (preview has no flag). Resolving is a
    // pure environment read — the offline/external branches below
    // never consult it, so a malformed value cannot refuse a
    // preview that makes no Router call.
    let models_timeout_ms = resolve_models_timeout_ms(None);
    if req.offline_mock {
        for row in &preview_roles {
            validated.push(PreviewValidation {
                role: row.role.clone(),
                model: row.model.clone(),
                status: if row.external {
                    "external".to_string()
                } else {
                    "mock".to_string()
                },
            });
        }
    } else if roles_all_external(req, &roles) {
        for row in &preview_roles {
            validated.push(PreviewValidation {
                role: row.role.clone(),
                model: row.model.clone(),
                status: "external".to_string(),
            });
        }
    } else if roles_all_local_or_external(req, &roles) {
        // ADR-113: an all-local run never calls the Router, so the
        // preview validates against the accepted node's catalogue
        // exactly as the run's pre-flight does — no Router fetch, and
        // a malformed Router override cannot refuse it.
        let (_node, problems) = local_target_problems(root, req, &roles);
        for row in &preview_roles {
            validated.push(PreviewValidation {
                role: row.role.clone(),
                model: row.model.clone(),
                status: if row.external {
                    "external".to_string()
                } else if problems.is_empty() {
                    "local".to_string()
                } else {
                    "unknown".to_string()
                },
            });
        }
        if !problems.is_empty() {
            refusal = Some(PreviewRefusal {
                code: "local_unavailable".to_string(),
                message: problems.join("; "),
                fix: "start Vibe Local and accept it (`vibe-assembly-agent doctor --accept-local`), or map the role to a Router model".to_string(),
            });
        }
    } else if let Err(e) = resolve_router_endpoint() {
        // Malformed endpoint override (ADR-057): the preview refuses
        // with the same code the run would, before any call.
        let err = invalid_router_endpoint(&e);
        refusal = Some(PreviewRefusal {
            code: err.code.to_string(),
            message: err.message.clone(),
            fix: err.fix.clone(),
        });
    } else if let Err(e) = &models_timeout_ms {
        // Malformed models-fetch timeout (ADR-073): same refusal
        // shape, before any call — never a silent 900 ms fallback
        // that would preview as router_unreachable against a slow
        // Router.
        let err = invalid_models_timeout(e);
        refusal = Some(PreviewRefusal {
            code: err.code.to_string(),
            message: err.message.clone(),
            fix: err.fix.clone(),
        });
    } else {
        // The branch above refused on Err, so this is the resolved
        // value; unwrap_or keeps the branch total.
        let models_timeout_ms = models_timeout_ms.unwrap_or(DEFAULT_MODELS_TIMEOUT_MS);
        match fetch_v1_models_detailed_with_auth(&auth, models_timeout_ms) {
            Ok(list) => {
                advertised = list;
                // ADR-123: roles with no mapped model resolve from
                // the live assignment at run time; resolve them here
                // too (read-only fetch, best-effort — an offline or
                // malformed assignment leaves the rows empty and
                // `unvalidated`, exactly as before).
                let mut assignment_filled: Vec<String> = Vec::new();
                if preview_roles
                    .iter()
                    .any(|r| !r.external && r.model.is_empty())
                {
                    if let Ok(endpoint) = resolve_router_endpoint() {
                        let ctx = RequestContext {
                            role: None,
                            node_id: None,
                            call_id: None,
                            profile: Some(mode.as_str().to_string()),
                            is_retry: false,
                            reasoning_effort: ReasoningEffort::Auto,
                        };
                        let assignment = fetch_assignment_with_context(
                            &endpoint.host,
                            endpoint.port,
                            &endpoint.assignment_path,
                            &auth,
                            &ctx,
                            DEFAULT_CHAT_TIMEOUT_MS.min(2_000),
                        );
                        // ADR-544: catalogue-only auto-combo roles resolve
                        // models too, labelled by their source; only
                        // readiness claims require a live assignment.
                        if assignment.has_usable_roles() {
                            let pairs: Vec<(String, String)> = assignment
                                .roles
                                .iter()
                                .map(|r| (r.mode.clone(), r.model.clone()))
                                .collect();
                            let before: Vec<bool> =
                                preview_roles.iter().map(|r| r.model.is_empty()).collect();
                            fill_preview_from_assignment(&mut preview_roles, &pairs);
                            for (row, was_empty) in preview_roles.iter().zip(before.iter()) {
                                if *was_empty && !row.model.is_empty() {
                                    assignment_filled.push(row.role.clone());
                                }
                            }
                        }
                    }
                }
                for outcome in validate_against_router(&roles, &advertised) {
                    let (role, model, status) = match outcome {
                        va_core::agent_roles::RoleValidation::Ok { role, model } => {
                            (role, model, "ok")
                        }
                        va_core::agent_roles::RoleValidation::OkFallback { role, model } => {
                            (role, model, "ok")
                        }
                        va_core::agent_roles::RoleValidation::UnknownModel { role, model } => {
                            (role, model, "unknown")
                        }
                        va_core::agent_roles::RoleValidation::UnknownFallback { role, model } => {
                            (role, model, "unknown")
                        }
                    };
                    // Only the roles this run uses belong in the preview.
                    if used_roles.contains(&role.as_str()) {
                        validated.push(PreviewValidation {
                            role,
                            model,
                            status: status.to_string(),
                        });
                    }
                }
                // Roles the map walk skipped need an explicit row: an
                // external role is "external" (the caller supplies it,
                // there is nothing to validate), and a role the map
                // never assigned is "unvalidated" (the allocator may
                // still pick a model for it at run time).
                for row in &preview_roles {
                    if row.external && !validated.iter().any(|v| v.role == row.role) {
                        validated.push(PreviewValidation {
                            role: row.role.clone(),
                            model: row.model.clone(),
                            status: "external".to_string(),
                        });
                    } else if assignment_filled.contains(&row.role) {
                        // ADR-123: resolved from the live assignment,
                        // stated as such — not `ok` (the map never
                        // named it) and not a refusal (a run would
                        // call exactly this model).
                        validated.push(PreviewValidation {
                            role: row.role.clone(),
                            model: row.model.clone(),
                            status: "assignment".to_string(),
                        });
                    } else if row.model.is_empty() {
                        validated.push(PreviewValidation {
                            role: row.role.clone(),
                            model: String::new(),
                            status: "unvalidated".to_string(),
                        });
                    }
                }
                // ADR-113 mixed shape: local targets validate against
                // the accepted node's catalogue, never the Router list.
                let (local_node, local_problems) = local_target_problems(root, req, &roles);
                for (role, inner, _fallback) in local_role_targets(&roles)
                    .into_iter()
                    .filter(|(role, _, _)| used_roles.contains(&role.as_str()))
                {
                    let known = local_node
                        .as_ref()
                        .is_some_and(|node| node.models.iter().any(|m| m == &inner));
                    validated.push(PreviewValidation {
                        role,
                        model: format!("local:{inner}"),
                        status: if known { "local" } else { "unknown" }.to_string(),
                    });
                }
                let mut bad: Vec<String> = validated
                    .iter()
                    .filter(|v| v.status == "unknown" && !is_local_model(&v.model))
                    .map(|v| {
                        format!(
                            "role `{}` maps to `{}`, which the Router does not advertise",
                            v.role, v.model
                        )
                    })
                    .collect();
                bad.extend(local_problems);
                if !bad.is_empty() {
                    refusal = Some(PreviewRefusal {
                        code: "unknown_model".to_string(),
                        message: bad.join("; "),
                        fix:
                            "pick an advertised model (`agent models`) or fix .ai/agent_roles.json"
                                .to_string(),
                    });
                }
            }
            Err(e) => {
                // ADR-616: one constructor classifies the
                // detail, so an answered-but-refused Router
                // names its own fix here exactly as on the
                // human and MCP surfaces.
                let err = router_unreachable(&e);
                refusal = Some(PreviewRefusal {
                    code: err.code.to_string(),
                    message: err.message,
                    fix: err.fix,
                });
            }
        }
    }
    // ADR-627: a write-mode run whose debug scope states
    // verify=false is refused by the engine before any model
    // spend (the terminal gate runs as debug); the preview
    // states that refusal instead of would_run over a doomed
    // config. An earlier refusal keeps its place.
    if refusal.is_none() && mode.allows_writes() && !roles.role_scope("debug").verify {
        refusal = Some(PreviewRefusal {
            code: "scope_denied".to_string(),
            message: crate::agent_events::DEBUG_VERIFY_FALSE_REASON.to_string(),
            fix: "set debug tools.verify=true in .ai/agent_roles.json (or remove the restriction), then preview again".to_string(),
        });
    }
    let (mut estimate, mut basis) = estimate_cost(req, &roles, &advertised);
    // ADR-123: when the map named no model but the preview resolved
    // every used role from the assignment and each resolved model is
    // free or external, the cost is known ($0) — say so with its
    // basis instead of the map-only "unknown".
    if estimate.is_none()
        && !preview_roles.is_empty()
        && preview_roles
            .iter()
            .all(|r| r.external || (!r.model.is_empty() && is_free_model(&r.model, &advertised)))
        && preview_roles.iter().any(|r| !r.external)
    {
        estimate = Some(0);
        basis =
            "every model this run will use is free via the Router (assignment-resolved in preview)"
                .to_string();
    }
    let would_call_models = !req.offline_mock
        && preview_roles
            .iter()
            .any(|r| !r.external && !r.model.is_empty());
    let files = if mode == ExecutionMode::Chat {
        PreviewFiles {
            known: true,
            files: Vec::new(),
            note: "chat mode is read-only and touches no files".to_string(),
        }
    } else {
        PreviewFiles {
            known: false,
            files: Vec::new(),
            note: "the engine loop discovers its target files adaptively from the Boss's first plan; a dry-run makes no model calls, so the file list cannot be known in advance".to_string(),
        }
    };
    let task_preview: String = req.task.chars().take(500).collect();
    let task_truncated = req.task.chars().count() > 500;
    Ok(AgentRunPreview {
        dry_run: true,
        would_run: refusal.is_none(),
        mode: mode.as_str().to_string(),
        task_preview,
        task_truncated,
        roles: preview_roles,
        max_steps: roles.limits.max_steps,
        max_cost_micros: roles.limits.max_cost_micros,
        run_timeout_ms: roles.limits.run_timeout_ms,
        max_depth: roles.limits.max_depth,
        estimated_cost_micros: estimate,
        cost_estimate_basis: basis,
        models_validated: validated,
        files,
        would_call_models,
        refusal,
    })
}

/// Resolve how this segment obtains its gate baseline
/// (ADR-118) from the role-map limits and the segment shape.
/// Order is deliberate: a declared `known_failing_tests` list
/// always wins (no capture gate runs, even with
/// `baseline: "off"` — off disables auto-detection, not the
/// operator's explicit list); `baseline: "off"` next; a resume
/// reuses the recorded baseline and never captures on a
/// possibly patched workspace — unless the run provably
/// landed no patch and touched no file (ADR-129: the first
/// segment died inside the capture itself, before any work,
/// so the workspace is as untouched as a fresh run's and
/// capture/cache is safe); an offline-mock fresh run
/// skips the capture cost, stated; otherwise capture/cache.
fn gate_baseline_setting(
    roles: &AgentRoles,
    resumed: bool,
    recorded: Option<&GateBaseline>,
    offline_mock: bool,
    unpatched_resume: bool,
) -> GateBaselineSetting {
    if !roles.limits.known_failing_tests.is_empty() {
        return GateBaselineSetting::Config;
    }
    if roles.limits.baseline_off {
        return GateBaselineSetting::Off;
    }
    if resumed {
        return match recorded {
            Some(baseline) => GateBaselineSetting::Resumed(Box::new(baseline.clone())),
            None if unpatched_resume && !offline_mock => GateBaselineSetting::Auto,
            None => GateBaselineSetting::Skipped(
                "resume segment without a recorded baseline; not capturing on a                  workspace that may already carry this run's patches"
                    .to_string(),
            ),
        };
    }
    if offline_mock {
        return GateBaselineSetting::Skipped(
            "offline mock run; the baseline gate is not run for a scripted              plumbing check"
                .to_string(),
        );
    }
    GateBaselineSetting::Auto
}

/// The shared execution core behind fresh runs and resumes: pre-flight,
/// estimate, planner + engine with the run's sinks, result assembly, and
/// the terminal record write. `base` carries the previous segment's
/// totals for a resume (zero for a fresh run).
#[allow(clippy::too_many_arguments)]
fn execute_run(
    root: &Path,
    req: AgentRunRequest,
    roles: AgentRoles,
    record: RunRecord,
    mut session: Session,
    base: RunBase,
    started: Instant,
    caller_sink: Option<EventSink>,
    _depth_guard: EnvDepthGuard,
    lock_guard: Option<FileLockGuard>,
    resumed: bool,
    stale_recovery: Option<(Option<u32>, String)>,
) -> AgentRunResult {
    let mode = req.mode;
    let run_id = record.run_id.clone();
    // The run's Router credentials: per-call when supplied (ADR-026),
    // otherwise the environment-discovered auth. Resolved once here so
    // the pre-flight and the planner use the same credentials.
    let auth = req
        .router_auth
        .clone()
        .unwrap_or_else(|| RouterAuth::discover(Some(root)));
    let lock_path = lock_guard.as_ref().map(|g| g.path().to_path_buf());
    let state = Rc::new(RefCell::new(SinkState {
        root: root.to_path_buf(),
        base_cost_state: record.cost_state,
        base_measured_cost_micros: record.measured_cost_micros,
        base_unknown_cost_calls: record.unknown_cost_calls,
        record,
        step_offset: base.steps,
        last_engine_step: base.steps,
        last_cost_micros: base.cost_micros,
        last_cost_by_role: base.cost_by_role.clone(),
        caller_sink,
        lock_path,
        snapshots: None,
        receipt_acc: SliceAccumulator::new(),
        seg_priced_calls: 0,
        seg_unknown_cost_calls: 0,
        seg_measured_cost_micros: 0,
        open_slice_step: None,
    }));
    let emit_state = state.clone();
    let emit = |kind: AgentEventKind, session: &Session| {
        let event = AgentEvent::new(
            run_id.clone(),
            0,
            started.elapsed().as_millis() as u64,
            kind,
        );
        forward_event(&emit_state, &event, session);
    };
    if resumed {
        if let Some((previous_owner_pid, detail)) = &stale_recovery {
            emit(
                AgentEventKind::StaleRunRecovered {
                    previous_owner_pid: *previous_owner_pid,
                    detail: detail.clone(),
                },
                &session,
            );
        }
        emit(
            AgentEventKind::RunResumed {
                from_step: base.steps,
                reason: match &stale_recovery {
                    Some((_, detail)) => format!(
                        "resuming from checkpoint at step {} after stale-run recovery: {detail}",
                        base.steps
                    ),
                    None => format!("resuming from checkpoint at step {}", base.steps),
                },
            },
            &session,
        );
    } else {
        emit(
            AgentEventKind::RunStarted {
                task: req.task.clone(),
                mode: mode.as_str().to_string(),
                models: roles
                    .roles
                    .iter()
                    .map(|(r, e)| (r.clone(), e.model.clone()))
                    .collect(),
                max_steps: roles.limits.max_steps,
                max_cost_micros: roles.limits.max_cost_micros,
                run_timeout_ms: roles.limits.run_timeout_ms,
            },
            &session,
        );
    }

    // The one resolved Router endpoint (ADR-057), resolved once so
    // the pre-flight and the planner's completions provably target
    // the same Router. A malformed `VIBE_ROUTER_*` override refuses
    // the run before any call — never a silent fallback to the
    // default Router. Skipped exactly when the pre-flight is
    // (offline mock, or every used role external/local, ADR-113):
    // those runs never call the Router, so a broken override must
    // not refuse them.
    let mut router_endpoint: Option<RouterEndpoint> = None;
    // Models-fetch timeout for the pre-flight below (ADR-073):
    // environment, else the 900 ms default. Resolved in the same
    // gate as the endpoint, so a malformed value refuses before
    // any call and never refuses an offline/external run.
    let mut models_timeout_ms = DEFAULT_MODELS_TIMEOUT_MS;
    if !req.offline_mock && !roles_all_local_or_external(&req, &roles) {
        match resolve_router_endpoint() {
            Ok(endpoint) => router_endpoint = Some(endpoint),
            Err(e) => {
                let err = invalid_router_endpoint(&e);
                let result = AgentRunResult {
                    status: "refused".to_string(),
                    mode: mode.as_str().to_string(),
                    run_id: run_id.clone(),
                    models_used: BTreeMap::new(),
                    steps: base.steps,
                    patches: base.patches,
                    verifications: base.verifications,
                    judge_rejections: base.judge_rejections,
                    cost_micros: base.cost_micros,
                    duration_ms: base.duration_ms + started.elapsed().as_millis() as u64,
                    files_touched: base.files_touched.clone(),
                    answer: None,
                    error: Some(err.to_string()),
                    error_kind: Some(err.code.to_string()),
                    stop_reason: StopReason::Other,
                    budget_kind: None,
                    failure_category: None,
                    resumable: false,
                    next_action: NextAction::Inspect,
                    next_action_detail: "inspect the error, fix the cause, then start a fresh run"
                        .to_string(),
                    estimated_cost_micros: None,
                    cost_estimate_basis: None,
                    escalate_tournament: false,
                    auto_resume_attempts: 0,
                    model_calls: base
                        .usage_by_role
                        .as_ref()
                        .map(|by_role| by_role.values().map(|u| u.calls).sum()),
                    prompt_bytes: base
                        .usage_by_role
                        .as_ref()
                        .map(|by_role| by_role.values().map(|u| u.prompt_bytes()).sum()),
                    usage_by_role: base.usage_by_role.clone(),
                    cost_state: CostState::Unknown,
                    measured_cost_micros: None,
                    unknown_cost_calls: None,
                };
                return finalize_run(&state, &session, started, result);
            }
        }
        match resolve_models_timeout_ms(None) {
            Ok(timeout_ms) => models_timeout_ms = timeout_ms,
            Err(e) => {
                let err = invalid_models_timeout(&e);
                let result = AgentRunResult {
                    status: "refused".to_string(),
                    mode: mode.as_str().to_string(),
                    run_id: run_id.clone(),
                    models_used: BTreeMap::new(),
                    steps: base.steps,
                    patches: base.patches,
                    verifications: base.verifications,
                    judge_rejections: base.judge_rejections,
                    cost_micros: base.cost_micros,
                    duration_ms: base.duration_ms + started.elapsed().as_millis() as u64,
                    files_touched: base.files_touched.clone(),
                    answer: None,
                    error: Some(err.to_string()),
                    error_kind: Some(err.code.to_string()),
                    stop_reason: StopReason::Other,
                    budget_kind: None,
                    failure_category: None,
                    resumable: false,
                    next_action: NextAction::Inspect,
                    next_action_detail: "inspect the error, fix the cause, then start a fresh run"
                        .to_string(),
                    estimated_cost_micros: None,
                    cost_estimate_basis: None,
                    escalate_tournament: false,
                    auto_resume_attempts: 0,
                    model_calls: base
                        .usage_by_role
                        .as_ref()
                        .map(|by_role| by_role.values().map(|u| u.calls).sum()),
                    prompt_bytes: base
                        .usage_by_role
                        .as_ref()
                        .map(|by_role| by_role.values().map(|u| u.prompt_bytes()).sum()),
                    usage_by_role: base.usage_by_role.clone(),
                    cost_state: CostState::Unknown,
                    measured_cost_micros: None,
                    unknown_cost_calls: None,
                };
                return finalize_run(&state, &session, started, result);
            }
        }
    }

    // Pre-flight + model validation against the live Router list.
    // Skipped when every role this run will use is external or local
    // (ADR-113): the run will never call the Router, so demanding it
    // answer first would refuse a run that needs nothing from it.
    // Local targets validate against the accepted node's catalogue
    // instead, in both the mixed and the all-local shapes.
    let mut advertised: Vec<GatewayModel> = Vec::new();
    // ADR-199 effective chains after pre-flight degradation; empty
    // when the pre-flight is skipped (offline mock / all-local), in
    // which case the planner config keeps the mapped chains verbatim.
    let mut effective_chains: BTreeMap<String, Vec<String>> = BTreeMap::new();
    let mut local_node: Option<LocalNodeStatus> = None;
    let mut local_problems: Vec<String> = Vec::new();
    let mut dropped_candidates: Vec<(String, String, String)> = Vec::new();
    if !req.offline_mock && !roles_all_local_or_external(&req, &roles) {
        match fetch_v1_models_detailed_with_auth(&auth, models_timeout_ms) {
            Ok(list) => {
                advertised = list;
                // ADR-199: degrade each chain to the candidates this
                // Router advertises; refuse only a role left with
                // none. Every drop is stated as a FallbackUsed event
                // once the run is known to start (below), so a chain
                // that prioritises a model this Router lacks is
                // visible in the log, never a silent substitution.
                let degradation = degrade_unadvertised_chains(&roles, &advertised);
                let mut bad = degradation.problems;
                dropped_candidates = degradation.dropped;
                effective_chains = degradation.effective;
                let (node, problems) = local_target_problems(root, &req, &roles);
                local_node = node;
                bad.extend(problems);
                if !bad.is_empty() {
                    let result = AgentRunResult {
                        status: "refused".to_string(),
                        mode: mode.as_str().to_string(),
                        run_id: run_id.clone(),
                        models_used: BTreeMap::new(),
                        steps: base.steps,
                        patches: base.patches,
                        verifications: base.verifications,
                        judge_rejections: base.judge_rejections,
                        cost_micros: base.cost_micros,
                        duration_ms: base.duration_ms + started.elapsed().as_millis() as u64,
                        files_touched: base.files_touched.clone(),
                        answer: None,
                        error: Some(bad.join("; ")),
                        error_kind: Some("unknown_model".to_string()),
                        stop_reason: StopReason::Other,
                        budget_kind: None,
                        failure_category: None,
                        resumable: false,
                        next_action: NextAction::Inspect,
                        next_action_detail:
                            "inspect the error, fix the cause, then start a fresh run".to_string(),
                        estimated_cost_micros: None,
                        cost_estimate_basis: None,
                        escalate_tournament: false,
                        auto_resume_attempts: 0,
                        model_calls: base
                            .usage_by_role
                            .as_ref()
                            .map(|b| b.values().map(|u| u.calls).sum()),
                        prompt_bytes: base
                            .usage_by_role
                            .as_ref()
                            .map(|b| b.values().map(|u| u.prompt_bytes()).sum()),
                        usage_by_role: base.usage_by_role.clone(),
                        cost_state: CostState::Unknown,
                        measured_cost_micros: None,
                        unknown_cost_calls: None,
                    };
                    return finalize_run(&state, &session, started, result);
                }
            }
            Err(e) => {
                let result = AgentRunResult {
                    status: "router_unreachable".to_string(),
                    mode: mode.as_str().to_string(),
                    run_id: run_id.clone(),
                    models_used: BTreeMap::new(),
                    steps: base.steps,
                    patches: base.patches,
                    verifications: base.verifications,
                    judge_rejections: base.judge_rejections,
                    cost_micros: base.cost_micros,
                    duration_ms: base.duration_ms + started.elapsed().as_millis() as u64,
                    files_touched: base.files_touched.clone(),
                    answer: None,
                    // ADR-616: the shared constructor states
                    // whether anything answered and the fix
                    // that binds; the timeout hint stays for
                    // the slow-Router shape.
                    error: Some({
                        let err = router_unreachable(&e);
                        format!(
                            "{} ({}; for a slow or non-local Router raise VIBE_ROUTER_MODELS_TIMEOUT_MS, 100..=30000, default 900)",
                            err.message, err.fix
                        )
                    }),
                    error_kind: Some("router_unreachable".to_string()),
                    stop_reason: StopReason::UpstreamUnavailable,
                    budget_kind: None,
                    failure_category: None,
                    resumable: false,
                    next_action: NextAction::Inspect,
                    next_action_detail: "inspect the error, fix the cause, then start a fresh run"
                        .to_string(),
                    estimated_cost_micros: None,
                    cost_estimate_basis: None,
                    escalate_tournament: false,
                    auto_resume_attempts: 0,
                    model_calls: base
                        .usage_by_role
                        .as_ref()
                        .map(|by_role| by_role.values().map(|u| u.calls).sum()),
                    prompt_bytes: base
                        .usage_by_role
                        .as_ref()
                        .map(|by_role| by_role.values().map(|u| u.prompt_bytes()).sum()),
                    usage_by_role: base.usage_by_role.clone(),
                    cost_state: CostState::Unknown,
                    measured_cost_micros: None,
                    unknown_cost_calls: None,
                };
                return finalize_run(&state, &session, started, result);
            }
        }
    }

    // All-local shape (ADR-113): no Router pre-flight ran, so the
    // local validation is the pre-flight. A problem here refuses
    // before any spend, naming the exact accept/catalogue fix.
    if !req.offline_mock
        && roles_all_local_or_external(&req, &roles)
        && !roles_all_external(&req, &roles)
    {
        let (node, problems) = local_target_problems(root, &req, &roles);
        local_node = node;
        local_problems = problems;
    }
    if !local_problems.is_empty() {
        let result = AgentRunResult {
            status: "refused".to_string(),
            mode: mode.as_str().to_string(),
            run_id: run_id.clone(),
            models_used: BTreeMap::new(),
            steps: base.steps,
            patches: base.patches,
            verifications: base.verifications,
            judge_rejections: base.judge_rejections,
            cost_micros: base.cost_micros,
            duration_ms: base.duration_ms + started.elapsed().as_millis() as u64,
            files_touched: base.files_touched.clone(),
            answer: None,
            error: Some(local_problems.join("; ")),
            error_kind: Some("local_unavailable".to_string()),
            stop_reason: StopReason::UpstreamUnavailable,
            budget_kind: None,
            failure_category: None,
            resumable: false,
            next_action: NextAction::Inspect,
            next_action_detail: "inspect the error, fix the cause, then start a fresh run"
                .to_string(),
            estimated_cost_micros: None,
            cost_estimate_basis: None,
            escalate_tournament: false,
            auto_resume_attempts: 0,
            model_calls: base
                .usage_by_role
                .as_ref()
                .map(|b| b.values().map(|u| u.calls).sum()),
            prompt_bytes: base
                .usage_by_role
                .as_ref()
                .map(|b| b.values().map(|u| u.prompt_bytes()).sum()),
            usage_by_role: base.usage_by_role.clone(),
            cost_state: CostState::Unknown,
            measured_cost_micros: None,
            unknown_cost_calls: None,
        };
        return finalize_run(&state, &session, started, result);
    }

    // ADR-199: state every pre-flight chain drop before any spend.
    for (role, dropped_model, next_model) in &dropped_candidates {
        emit(
            AgentEventKind::FallbackUsed {
                role: role.clone(),
                failed_model: dropped_model.clone(),
                reason: "not advertised by this Router; dropped at pre-flight, chain degraded to the advertised candidates (ADR-199)"
                    .to_string(),
                next_model: next_model.clone(),
            },
            &session,
        );
    }

    // Cost estimate, before any spend.
    let (estimate, basis) = estimate_cost(&req, &roles, &advertised);
    {
        let mut s = state.borrow_mut();
        s.record.estimated_cost_micros = estimate;
        s.record.cost_estimate_basis = Some(basis.clone());
        let record = s.record.clone();
        let _ = save_record(&s.root, &record);
    }
    emit(
        AgentEventKind::CostEstimate {
            estimated_cost_micros: estimate,
            basis: basis.clone(),
        },
        &session,
    );

    // Build the planner from the merged map. The planner gets the same
    // resolved auth as the pre-flight, so a per-call credential applies
    // to every Router call the run makes.
    let mut config = LivePlannerConfig::default_for(root);
    // Pin the planner to the endpoint resolved above (ADR-057), so
    // completions target the Router the pre-flight validated even
    // though `default_for` re-reads the environment.
    if let Some(endpoint) = &router_endpoint {
        config.router_host = endpoint.host.clone();
        config.router_port = endpoint.port;
        config.router_path = endpoint.chat_path.clone();
        config.router_assignment_path = endpoint.assignment_path.clone();
        config.endpoint_error = None;
    }
    config.auth = auth;
    // ADR-113: the accepted local endpoint the pre-flight probed.
    // Only `local:` candidates route here; Router candidates never do.
    config.local_endpoint = local_node
        .as_ref()
        .map(|node| (node.host.clone(), node.port));
    config.mode = mode;
    config.language = LanguageLens::Auto;
    // ADR-626: the planner shapes its prompts by the same tool
    // scopes the engine enforces below, so a patch=false role
    // is never offered a patch shape.
    config.role_tool_scopes = roles.tool_scopes();
    config.task_prompt = Some(req.task.clone());
    config.offline_mock = req.offline_mock;
    config.reasoning_effort = req.effort;
    config.max_cost_micros = roles.limits.max_cost_micros;
    config.transport_retry_budget_ms = roles.limits.transport_retry_budget_ms;
    config.test_selection_always_full = roles.limits.test_selection_always_full;
    config.gate_exclude_packages = roles.limits.gate_exclude_packages.clone();
    config.initial_cost_micros = base.cost_micros;
    // Sticky fallbacks from the previous segment (ADR-049): the
    // record carries each role's current model; the planner seeds
    // from it (dropping entries the current role map no longer
    // names) instead of re-paying the primary's refusal tax.
    config.initial_fallback_models = state.borrow().record.fallback_models.clone();
    // ADR-199: a sticky model this Router no longer advertises was
    // dropped from the effective chain; seeding it would re-call the
    // dropped candidate first. Drop the seed, keep the chain head.
    if !effective_chains.is_empty() {
        config.initial_fallback_models.retain(|role, model| {
            effective_chains
                .get(role)
                .is_none_or(|chain| chain.iter().any(|m| m == model))
        });
    }
    // Output cap (ADR-027): the per-call override rides in
    // `config.max_tokens`; per-role values ride in
    // `config.role_max_tokens`; the planner resolves the effective
    // value per role at every call (override > role > 16384 default),
    // so the repair re-prompt and the debug rewrite get the same cap
    // as the call they follow.
    config.max_tokens = req.max_tokens;
    // Per-call completion timeout (ADR-065): the run-wide override
    // rides in `config.call_timeout_ms`; per-role values ride in
    // `config.role_call_timeout_ms` below; the planner resolves the
    // configured value per role at every call (override > role >
    // 180 s default) and clamps each attempt to the run deadline.
    config.call_timeout_ms = req.call_timeout_ms;
    // Router-advertised pricing for the budget downgrade (ADR-064):
    // only models the Router stated a `price_micros` for — today it
    // states none, so this stays empty and the downgrade ranks by
    // chain order, labelled as such in its event.
    for model in &advertised {
        if let Some(price) = model.price_micros {
            config.model_pricing_micros.insert(model.id.clone(), price);
        }
        // ADR-081/094: advertised effort ladder + model
        // intelligence are tier signals (stated tier / coding
        // strength beat heuristics in derivation).
        config
            .model_signals
            .entry(model.id.clone())
            .or_default()
            .merge(ModelSignals {
                context_window: model.context_window,
                effort_levels: model.effort_levels.clone(),
                stated_tier: model.stated_tier,
                coding_strength_permille: model.coding_strength_permille,
                family: model.family.clone(),
                free: model.free,
                supports_tools: model.supports_tools,
                latency_p50_ms: model.latency_p50_ms,
                ..ModelSignals::default()
            });
    }
    // ADR-081: one assignment fetch for tier signals (class,
    // context window, ticket size, role->model hints), so the
    // Boss sizes the first step for the coder that will run it.
    // Best-effort: an offline or malformed assignment derives
    // nothing and the run proceeds exactly as before — the
    // pre-flight above already proved the Router answers models,
    // and a missing assignment endpoint must not refuse a run
    // that worked yesterday. Skipped with the pre-flight
    // (offline mock / all-external: `router_endpoint` is None).
    if let Some(endpoint) = &router_endpoint {
        let ctx = RequestContext {
            role: None,
            node_id: None,
            call_id: None,
            profile: Some(mode.as_str().to_string()),
            is_retry: false,
            reasoning_effort: ReasoningEffort::Auto,
        };
        let assignment = fetch_assignment_with_context(
            &endpoint.host,
            endpoint.port,
            &endpoint.assignment_path,
            &config.auth,
            &ctx,
            DEFAULT_CHAT_TIMEOUT_MS.min(2_000),
        );
        // ADR-544: catalogue-only auto-combo roles resolve
        // models too, labelled by their source; only
        // readiness claims require a live assignment.
        if assignment.has_usable_roles() {
            for role in &assignment.roles {
                config
                    .role_model_hints
                    .insert(role.mode.clone(), role.model.clone());
                config
                    .model_signals
                    .entry(role.model.clone())
                    .or_default()
                    .merge(ModelSignals {
                        class: role.class.clone(),
                        context_window: role.context_window,
                        ticket_size: role.recommended_ticket_size.clone(),
                        stated_tier: role.stated_tier,
                        coding_strength_permille: role.coding_strength_permille,
                        family: role.family.clone(),
                        free: role.free,
                        supports_tools: role.supports_tools,
                        latency_p50_ms: role.latency_p50_ms,
                        ..ModelSignals::default()
                    });
            }
        }
    }
    for (role, entry) in &roles.roles {
        // ADR-199: the planner walks the effective (advertised)
        // chain when pre-flight degraded it; the mapped chain
        // verbatim otherwise.
        let (primary, fallbacks): (String, Vec<String>) = match effective_chains.get(role) {
            Some(chain) if !chain.is_empty() => (chain[0].clone(), chain[1..].to_vec()),
            _ => (entry.model.clone(), entry.fallbacks.clone()),
        };
        config.role_models.insert(role.clone(), primary);
        if !fallbacks.is_empty() {
            config.role_fallbacks.insert(role.clone(), fallbacks);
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
        if let Some(milli) = roles.role_temperature_milli(role) {
            config.role_temperature_milli.insert(role.clone(), milli);
        }
    }
    let mut planner = LiveRouterPlanner::with_config(config)
        .with_event_sink(make_sink(state.clone()))
        .with_run_id(run_id.clone())
        .with_cancel_file(cancel_path(root, &run_id))
        .with_role_cost_spent(base.cost_by_role.clone())
        .with_prompt_usage(base.usage_by_role.clone().unwrap_or_default());
    planner.begin_task();

    // Models the run used, per role: live resolutions first, the role
    // map's assignment for anything the run never resolved (notably the
    // whole map in an offline-mock run, where no live call happens).
    let models_used = |planner: &LiveRouterPlanner| -> BTreeMap<String, String> {
        let mut used = planner.models_used().clone();
        // A seeded sticky fallback (ADR-049) is the model the role
        // would call even if this segment never resolved it live;
        // it outranks the role map's primary in the report.
        for (role, model) in planner.fallback_models() {
            used.entry(role.clone()).or_insert_with(|| model.clone());
        }
        for (role, entry) in &roles.roles {
            // ADR-199: an unresolved role reports the effective
            // chain head it would call, not a dropped primary.
            let head = effective_chains
                .get(role)
                .and_then(|chain| chain.first().cloned())
                .unwrap_or_else(|| entry.model.clone());
            used.entry(role.clone()).or_insert(head);
        }
        used
    };

    let probe_role = if mode == ExecutionMode::Chat {
        "chat"
    } else {
        "code"
    };
    let active_model = if req.offline_mock {
        "offline-mock".to_string()
    } else {
        planner.active_model(probe_role)
    };
    let context = ContextWindowConfig::new(context_window_tokens(&active_model));

    // Chat mode: one read-only ask.
    if mode == ExecutionMode::Chat {
        // No gate, no patches: the baseline decision is still
        // stated, never silent (ADR-118).
        emit(
            AgentEventKind::GateBaseline {
                source: "skipped".to_string(),
                commands: Vec::new(),
                failing_tests: Vec::new(),
                failing_test_fingerprints: Default::default(),
                check_signature: None,
                test_signature: None,
                duration_ms: 0,
                fingerprint: String::new(),
                detail: "baseline skipped: chat mode is read-only and runs no gate".to_string(),
            },
            &session,
        );
        let result = match planner.ask(&req.task, &session) {
            Ok(answer) => {
                let mut r = empty_result(mode.as_str(), &run_id, estimate, Some(basis.clone()));
                r.status = "ok".to_string();
                r.models_used = models_used(&planner);
                r.steps = base.steps + 1;
                r.cost_micros = planner.total_cost_micros();
                r.duration_ms = base.duration_ms + started.elapsed().as_millis() as u64;
                r.answer = Some(va_core::router_client::strip_think_blocks(&answer));
                r.stop_reason = StopReason::Complete;
                r
            }
            Err(e) => {
                let mut r = empty_result(mode.as_str(), &run_id, estimate, Some(basis.clone()));
                r.status = "error".to_string();
                r.models_used = models_used(&planner);
                r.cost_micros = planner.total_cost_micros();
                r.duration_ms = base.duration_ms + started.elapsed().as_millis() as u64;
                r.error = Some(e.to_string());
                r.error_kind = Some(error_kind_for(&e).to_string());
                let (stop_reason, budget_kind) = e.stop_reason();
                r.stop_reason = stop_reason;
                r.budget_kind = budget_kind;
                r.failure_category = Some(e.failure_category());
                r
            }
        };
        let mut result = result;
        stamp_usage(&mut result, &planner);
        // A successful chat answer is a checkpoint too (the session holds
        // the prompt + answer).
        if result.status == "ok" {
            let _ = save_checkpoint_session(root, &run_id, &session);
        }
        return finalize_run(&state, &session, started, result);
    }

    // Every other mode: the full engine loop.
    let remaining_steps = roles.limits.max_steps.saturating_sub(base.steps).max(1);
    let scopes = roles.tool_scopes();
    let recorded_baseline = state.borrow().record.gate_baseline.clone();
    let mut engine = Engine::new(root)
        .with_sandbox_mode(roles.limits.sandbox_mode)
        .with_max_steps(remaining_steps)
        .with_known_failing_tests(roles.limits.known_failing_tests.clone())
        .with_gate_exclude_packages(roles.limits.gate_exclude_packages.clone())
        .with_gate_baseline(gate_baseline_setting(
            &roles,
            resumed,
            recorded_baseline.as_ref(),
            req.offline_mock,
            base.patches == 0 && base.files_touched.is_empty(),
        ))
        .with_profile(mode, LanguageLens::Auto)
        // ADR-142: test weakening is rejected unless the task
        // itself explicitly asks for it.
        .with_allow_test_weakening(crate::judge::task_allows_test_weakening(&req.task))
        // ADR-164: unasked `pub fn` deletion is rejected
        // unless the task licenses that name.
        .with_removal_licence_task(&req.task)
        .with_context_window(context)
        .with_stagnation_policy(StagnationPolicy::EscalateTournament)
        .with_deadline(Duration::from_millis(roles.limits.run_timeout_ms))
        .with_event_sink(make_sink(state.clone()))
        .with_snapshot_sink(make_snapshot_sink(state.clone()))
        .with_run_id(run_id.clone())
        .with_tool_scopes(scopes)
        .with_cancel_file(cancel_path(root, &run_id))
        .with_steer_file(steer_path(root, &run_id));
    let result = engine.run(&mut session, &mut planner);
    let stats = engine.stats().clone();
    let mut files_touched: Vec<String> = base.files_touched.clone();
    files_touched.extend(engine.working_set().iter().map(|w| w.path.clone()));
    files_touched.sort();
    files_touched.dedup();
    let mut r = empty_result(mode.as_str(), &run_id, estimate, Some(basis));
    r.models_used = models_used(&planner);
    r.steps = base.steps + stats.steps;
    r.patches = base.patches + stats.patches_applied;
    r.verifications = base.verifications + stats.verifications_run;
    r.judge_rejections = base.judge_rejections + stats.judge_rejections;
    r.cost_micros = planner.total_cost_micros();
    r.duration_ms = base.duration_ms + started.elapsed().as_millis() as u64;
    r.files_touched = files_touched;
    let mut r = match result {
        Ok(_) => {
            r.status = "ok".to_string();
            r.stop_reason = StopReason::Complete;
            r
        }
        Err(e) => {
            apply_terminal_error(&mut r, &e);
            r
        }
    };
    stamp_usage(&mut r, &planner);
    finalize_run(&state, &session, started, r)
}

/// Fill a result's terminal fields from the typed engine error
/// (ADR-061): status, message, and error kind keep their
/// pre-ADR-061 shapes exactly — `error_kind` in particular stays
/// the generic `"error"` for the newly typed variants, because
/// the auto-resume kind gate (ADR-038) reads it — while
/// `stop_reason`/`budget_kind` come from the variant itself via
/// [`EngineError::stop_reason`], never from the message text.
fn apply_terminal_error(r: &mut AgentRunResult, e: &EngineError) {
    let (stop_reason, budget_kind) = e.stop_reason();
    r.stop_reason = stop_reason;
    r.budget_kind = budget_kind;
    // ADR-157: the exact taxonomy label from the same typed
    // variant — stagnation shape and judge-vs-review split
    // included, never read off the message.
    r.failure_category = Some(e.failure_category());
    match e {
        EngineError::StagnationDetected {
            signature,
            attempts,
            escalate_tournament,
            identical,
            diagnosis,
            ..
        } => {
            r.status = "stagnation".to_string();
            r.error = Some(format!(
                "stagnation detected after {attempts} {} failures ({signature}); diagnosis: {diagnosis}",
                if *identical {
                    "identical"
                } else {
                    "consecutive gate"
                }
            ));
            r.escalate_tournament = *escalate_tournament;
        }
        EngineError::Cancelled { .. } => {
            r.status = "cancelled".to_string();
            r.error = Some("run cancelled".to_string());
            r.error_kind = Some("cancelled".to_string());
        }
        EngineError::CostCapExceeded { role, spent, cap } => {
            r.status = "error".to_string();
            r.error = Some(match role {
                Some(role) => format!(
                    "cost cap exceeded for role `{role}`: spent {spent} µ$ of {cap} µ$ budget"
                ),
                None => format!("cost cap exceeded: spent {spent} µ$ of {cap} µ$ budget"),
            });
            r.error_kind = Some("cost_cap_exceeded".to_string());
        }
        EngineError::ScopeDenied { role, tool, reason } => {
            r.status = "error".to_string();
            r.error = Some(format!("role `{role}` may not use tool `{tool}`: {reason}"));
            r.error_kind = Some("scope_denied".to_string());
        }
        EngineError::DeadlineExceeded { .. } => {
            r.status = "error".to_string();
            r.error = Some("run deadline exceeded".to_string());
            r.error_kind = Some("deadline_exceeded".to_string());
        }
        EngineError::DeadlineReserve {
            steps,
            remaining_ms,
        } => {
            // ADR-036: the reserve ends the run before new work
            // starts rather than mid-step, but it is the same
            // failure kind — the run ran out of time — so it
            // keeps `deadline_exceeded`.
            r.status = "error".to_string();
            r.error = Some(format!(
                "run stopped before starting new work with {remaining_ms} ms left after {steps} step(s)"
            ));
            r.error_kind = Some("deadline_exceeded".to_string());
        }
        // Every other variant keeps the generic shape: message
        // verbatim, kind from the typed variant alone
        // (`error_kind_for`, ADR-326). An upstream body, a model
        // abort reason, or a verification stderr that happens to
        // mention "cancelled" or a budget must not reclassify the
        // kind or trip the auto-resume gate.
        _ => {
            r.status = "error".to_string();
            r.error = Some(e.to_string());
            r.error_kind = Some(error_kind_for(e).to_string());
        }
    }
}

/// The machine-readable error kind for an engine error
/// (ADR-326): a pure match on the typed variant, never a
/// substring read of the rendered message. The message can
/// carry model-written abort reasons, quoted provider bodies,
/// and verification stderr, so a mentioned budget, deadline,
/// cancellation, scope denial, or external role must not claim
/// that kind: the kind gates auto-resume (ADR-038) and drives
/// the next-action advice. Only the variants that state the
/// failure themselves earn a specific kind; everything else is
/// the generic `"error"`.
fn error_kind_for(e: &EngineError) -> &'static str {
    match e {
        EngineError::Cancelled { .. } => "cancelled",
        EngineError::CostCapExceeded { .. } => "cost_cap_exceeded",
        // ADR-036 reserve: same kind as a fired deadline.
        EngineError::DeadlineExceeded { .. } | EngineError::DeadlineReserve { .. } => {
            "deadline_exceeded"
        }
        EngineError::ScopeDenied { .. } | EngineError::ReadOnlyMode { .. } => "scope_denied",
        EngineError::RoleExternal { .. } => "role_external",
        _ => "error",
    }
}

/// A zeroed result with the run id and the cost estimate filled in.
fn empty_result(
    mode: &str,
    run_id: &str,
    estimate: Option<u64>,
    basis: Option<String>,
) -> AgentRunResult {
    AgentRunResult {
        status: "ok".to_string(),
        mode: mode.to_string(),
        run_id: run_id.to_string(),
        models_used: BTreeMap::new(),
        steps: 0,
        patches: 0,
        verifications: 0,
        judge_rejections: 0,
        cost_micros: 0,
        duration_ms: 0,
        files_touched: Vec::new(),
        answer: None,
        error: None,
        error_kind: None,
        stop_reason: StopReason::Other,
        budget_kind: None,
        failure_category: None,
        resumable: false,
        next_action: NextAction::Inspect,
        next_action_detail: "inspect the error, fix the cause, then start a fresh run".to_string(),
        estimated_cost_micros: estimate,
        cost_estimate_basis: basis,
        escalate_tournament: false,
        auto_resume_attempts: 0,
        model_calls: None,
        prompt_bytes: None,
        usage_by_role: None,
        cost_state: CostState::Unknown,
        measured_cost_micros: None,
        unknown_cost_calls: None,
    }
}

/// Stamp a result with the planner's recorded usage (ADR-111):
/// totals plus per-role detail. Always `Some` once a planner
/// ran — an empty map is recorded zero wire attempts (offline
/// mock), distinct from unknown.
fn stamp_usage(result: &mut AgentRunResult, planner: &LiveRouterPlanner) {
    let total = planner.prompt_usage_total();
    result.model_calls = Some(total.calls);
    result.prompt_bytes = Some(total.prompt_bytes());
    result.usage_by_role = Some(planner.prompt_usage().clone());
}

/// Write the terminal record, persist the session, emit the terminal
/// event, and return the result.
fn finalize_run(
    state: &Rc<RefCell<SinkState>>,
    session: &Session,
    started: Instant,
    mut result: AgentRunResult,
) -> AgentRunResult {
    // ADR-157 invariant: every finalized non-ok run carries a
    // category. Terminal engine/chat errors set the exact
    // label; pre-flight refusals that finalize a record
    // (router unreachable, unknown model, local unavailable)
    // derive the coarse label their stop reason proves here,
    // so no finalized failure is ever unlabelled.
    if result.failure_category.is_none() && result.status != "ok" {
        result.failure_category = FailureCategory::from_stop_reason(result.stop_reason);
    }
    {
        let mut s = state.borrow_mut();
        // ADR-143: flush a slice the run died inside before
        // the terminal record/summary, so the embedded digest
        // and the result carry its receipt and cost state.
        let outcome = match result.status.as_str() {
            "ok" => "completed",
            "cancelled" => "cancelled",
            _ => "failed",
        };
        let detail = result.error.clone().unwrap_or_default();
        flush_pending_receipt(
            &mut s,
            session,
            started.elapsed().as_millis() as u64,
            outcome,
            &detail,
        );
        s.record.status = match result.status.as_str() {
            "ok" => RunStatus::Ok,
            "stagnation" => RunStatus::Stagnation,
            "error" => RunStatus::Error,
            "router_unreachable" => RunStatus::RouterUnreachable,
            "refused" => RunStatus::Refused,
            "cancelled" => RunStatus::Cancelled,
            _ => RunStatus::Error,
        };
        s.record.finished_at_ms = Some(now_ms());
        s.record.last_heartbeat_ms = now_ms();
        s.record.steps = result.steps;
        s.record.patches = result.patches;
        s.record.verifications = result.verifications;
        s.record.judge_rejections = result.judge_rejections;
        s.record.cost_micros = result.cost_micros;
        s.record.duration_ms = result.duration_ms;
        s.record.models_used = result.models_used.clone();
        s.record.files_touched = result.files_touched.clone();
        s.record.error = result.error.clone();
        s.record.error_kind = result.error_kind.clone();
        // ADR-061: persist the structured stop reason before the
        // summary is built below, so the digest embedded in the
        // terminal event already carries it.
        s.record.stop_reason = Some(result.stop_reason);
        s.record.budget_kind = result.budget_kind;
        s.record.failure_category = result.failure_category;
        // ADR-111: recorded usage lands on the terminal record.
        // A result with unknown usage (pre-start refusal) keeps
        // whatever the sink accumulated / previous segments
        // recorded — never overwritten with an invented zero.
        if result.usage_by_role.is_some() {
            s.record.usage_by_role = result.usage_by_role.clone();
        }
        let record = s.record.clone();
        let _ = save_record(&s.root, &record);
        persist_session(&s.root, session);
    }
    // The run's digest (ADR-026), derived from the just-saved record
    // and the event log. Best-effort: a digest that cannot be built is
    // `None`, never a reason to fail the run.
    let summary = {
        let (root, run_id) = {
            let s = state.borrow();
            (s.root.clone(), s.record.run_id.clone())
        };
        summarize_run(&root, &run_id).ok().map(Box::new)
    };
    // ADR-143: the result and record carry the summary's
    // receipt-derived cost honesty — one derivation, every
    // surface. Without a summary, the sink's combined state.
    {
        let mut s = state.borrow_mut();
        let (cost_state, measured, unknown) = match &summary {
            Some(summary) => (
                summary.cost_state,
                summary.measured_cost_micros,
                summary.unknown_cost_calls,
            ),
            None => s.combined_cost(),
        };
        result.cost_state = cost_state;
        result.measured_cost_micros = measured;
        result.unknown_cost_calls = unknown;
        s.record.cost_state = cost_state;
        s.record.measured_cost_micros = measured;
        s.record.unknown_cost_calls = unknown;
        let record = s.record.clone();
        let _ = save_record(&s.root, &record);
    }
    // ADR-072: the terminal event carries the same next action as
    // the embedded summary — taken from it when it was built, so
    // the two surfaces cannot disagree. When the digest failed,
    // derive fail-closed from the typed stop state and the same
    // honest resumability predicate the summary uses (ADR-040).
    // ADR-151: the returned result carries it too — before this
    // a cold agent holding only the run_task result had to guess
    // that the next move lived in a separate summary call.
    let (next_action, next_action_detail, resumable) = match &summary {
        Some(summary) => (
            summary.next_action,
            summary.next_action_detail.clone(),
            summary.resumable,
        ),
        None => {
            // ADR-170: the shared derivation, not a bare
            // NextAction::detail — an upstream death must carry
            // the same preflight/resume detail here as in the
            // summary, or the two surfaces disagree exactly
            // when the digest failed.
            let s = state.borrow();
            let (_, _, resumable, action, detail) =
                crate::agent_runs::derive_run_next_action(&s.root, &s.record, now_ms());
            (action, detail, resumable)
        }
    };
    result.next_action = next_action;
    result.next_action_detail = next_action_detail.clone();
    result.resumable = resumable;
    let kind = if result.status == "cancelled" {
        AgentEventKind::RunCancelled {
            steps: result.steps,
            cost_micros: result.cost_micros,
            duration_ms: result.duration_ms,
            stop_reason: result.stop_reason,
            failure_category: result.failure_category,
            next_action,
            next_action_detail,
        }
    } else {
        AgentEventKind::RunFinished {
            status: result.status.clone(),
            steps: result.steps,
            patches: result.patches,
            verifications: result.verifications,
            cost_micros: result.cost_micros,
            duration_ms: result.duration_ms,
            files_touched: result.files_touched.clone(),
            error: result.error.clone(),
            error_kind: result.error_kind.clone(),
            stop_reason: result.stop_reason,
            budget_kind: result.budget_kind,
            failure_category: result.failure_category,
            next_action,
            next_action_detail,
            summary,
        }
    };
    let event = AgentEvent::new(
        result.run_id.clone(),
        result.steps,
        started.elapsed().as_millis() as u64,
        kind,
    );
    forward_event(state, &event, session);
    result
}

fn persist_session(root: &Path, session: &Session) {
    // ADR-482: never plant a canonical session beside a
    // stated trajectory that cannot bind where it sits;
    // the checked loaders refuse that workspace by name.
    if va_core::state::misplaced_session_file_error(root).is_some() {
        return;
    }
    // ADR-212: never write the session through a symlinked
    // .ai or session file.
    let _ = va_core::router::write_ai_text(
        root,
        "session.jsonl",
        &session.to_jsonl(),
        va_core::router::AI_SESSION_MAX_BYTES,
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use va_core::agent_roles::parse_agent_roles;

    // Run tests share one process and one environment: the depth test
    // mutates `VIBE_ASSEMBLY_DEPTH`, so every test that runs a task takes
    // the crate-shared guard for its whole duration — otherwise a mock
    // run executing while the depth variable is raised would be refused
    // spuriously. (The guard lives in agent_runs so the plan tests can
    // share it too.)
    use crate::agent_runs::ENV_GUARD;

    fn temp_root(tag: &str) -> std::path::PathBuf {
        // Unique per call and per process: a tag-only root is
        // shared by concurrent test processes, and the remove
        // below would delete it under the other process.
        static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let dir = std::env::temp_dir().join(format!(
            "va-agent-run-test-{tag}-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join(".ai")).unwrap();
        dir
    }

    #[test]
    fn gate_baseline_setting_precedence_is_stated_and_fail_closed() {
        use va_core::agent_roles::AgentRoles;
        let recorded = GateBaseline {
            source: BaselineSource::Captured,
            commands: vec!["cargo test".to_string()],
            failing_tests: vec!["tests::old".to_string()],
            failing_test_fingerprints: Default::default(),
            check_signature: None,
            test_signature: None,
            duration_ms: 1,
            fingerprint: "fp".to_string(),
            detail: "recorded".to_string(),
        };
        let mut roles = AgentRoles::default();
        assert_eq!(
            gate_baseline_setting(&roles, false, None, false, false),
            GateBaselineSetting::Auto
        );
        assert!(matches!(
            gate_baseline_setting(&roles, false, None, true, false),
            GateBaselineSetting::Skipped(_)
        ));
        assert!(matches!(
            gate_baseline_setting(&roles, true, Some(&recorded), false, false),
            GateBaselineSetting::Resumed(_)
        ));
        // Resume without a recorded baseline never captures
        // mid-run — but a resume that provably landed no
        // patch (died inside the first capture, ADR-129)
        // captures like a fresh run.
        assert!(matches!(
            gate_baseline_setting(&roles, true, None, false, false),
            GateBaselineSetting::Skipped(_)
        ));
        assert_eq!(
            gate_baseline_setting(&roles, true, None, false, true),
            GateBaselineSetting::Auto
        );
        roles.limits.baseline_off = true;
        assert_eq!(
            gate_baseline_setting(&roles, true, Some(&recorded), false, false),
            GateBaselineSetting::Off
        );
        // A declared list wins over off and resume alike.
        roles.limits.known_failing_tests = vec!["old".to_string()];
        assert_eq!(
            gate_baseline_setting(&roles, true, Some(&recorded), false, false),
            GateBaselineSetting::Config
        );
    }

    #[test]
    fn empty_task_is_refused_not_executed() {
        let _guard = ENV_GUARD.lock().unwrap_or_else(|e| e.into_inner());
        let root = temp_root("empty");
        let result = run_agent_task(
            &root,
            AgentRunRequest {
                task: "   ".to_string(),
                mode: ExecutionMode::Code,
                ..Default::default()
            },
        );
        assert_eq!(result.status, "refused");
        assert_eq!(result.steps, 0);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn unknown_override_role_is_refused() {
        let _guard = ENV_GUARD.lock().unwrap_or_else(|e| e.into_inner());
        let root = temp_root("bad-role");
        let mut overrides = BTreeMap::new();
        overrides.insert("wizard".to_string(), RoleModel::new("some-model"));
        let result = run_agent_task(
            &root,
            AgentRunRequest {
                task: "do a thing".to_string(),
                mode: ExecutionMode::Code,
                role_overrides: overrides,
                offline_mock: true,
                ..Default::default()
            },
        );
        assert_eq!(result.status, "refused");
        assert!(result.error.unwrap().contains("unknown role"));
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn invalid_role_file_refuses_the_run() {
        let _guard = ENV_GUARD.lock().unwrap_or_else(|e| e.into_inner());
        let root = temp_root("bad-file");
        std::fs::write(
            root.join(".ai").join("agent_roles.json"),
            r#"{"version": 1, "roles": {"boss": {"model": ""}}}"#,
        )
        .unwrap();
        let result = run_agent_task(
            &root,
            AgentRunRequest {
                task: "do a thing".to_string(),
                mode: ExecutionMode::Code,
                offline_mock: true,
                ..Default::default()
            },
        );
        assert_eq!(result.status, "refused");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn offline_mock_chat_run_returns_an_answer() {
        let _guard = ENV_GUARD.lock().unwrap_or_else(|e| e.into_inner());
        let root = temp_root("mock-chat");
        let result = run_agent_task(
            &root,
            AgentRunRequest {
                task: "what does this repo do?".to_string(),
                mode: ExecutionMode::Chat,
                offline_mock: true,
                ..Default::default()
            },
        );
        assert_eq!(result.status, "ok");
        assert!(result.answer.is_some());
        assert_eq!(result.cost_micros, 0);
        assert_eq!(result.stop_reason, StopReason::Complete);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn offline_mock_code_run_applies_the_role_map() {
        let _guard = ENV_GUARD.lock().unwrap_or_else(|e| e.into_inner());
        let root = temp_root("mock-code");
        let roles = parse_agent_roles(
            r#"{"version": 1, "roles": {"code": {"model": "mapped-code-model"}}}"#,
        )
        .unwrap();
        va_core::agent_roles::save_agent_roles(&root, &roles).unwrap();
        let result = run_agent_task(
            &root,
            AgentRunRequest {
                task: "add nothing".to_string(),
                mode: ExecutionMode::Code,
                offline_mock: true,
                ..Default::default()
            },
        );
        assert_eq!(result.status, "ok", "error: {:?}", result.error);
        assert_eq!(
            result.models_used.get("code").map(|s| s.as_str()),
            Some("mapped-code-model")
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn every_slice_receipts_and_failed_slice_flushes_with_quota_signal() {
        // ADR-143: an offline run receipts each finished step
        // with measured-zero cost (no wire calls); a slice the
        // run dies inside receipts at finalize with the quota
        // signal and unknown cost.
        let _guard = ENV_GUARD.lock().unwrap_or_else(|e| e.into_inner());
        let root = temp_root("receipts");
        let result = run_agent_task(
            &root,
            AgentRunRequest {
                task: "add nothing".to_string(),
                mode: ExecutionMode::Code,
                offline_mock: true,
                ..Default::default()
            },
        );
        assert_eq!(result.status, "ok", "error: {:?}", result.error);
        assert_eq!(result.cost_state, CostState::Measured);
        assert_eq!(result.measured_cost_micros, Some(0));
        assert_eq!(result.unknown_cost_calls, Some(0));
        let (events, skipped) = crate::agent_runs::read_events(&root, &result.run_id).unwrap();
        assert_eq!(skipped, 0);
        let receipts: Vec<_> = events
            .iter()
            .filter_map(|e| match &e.kind {
                AgentEventKind::SliceReceipt { receipt } => Some(receipt.clone()),
                _ => None,
            })
            .collect();
        assert!(!receipts.is_empty(), "every finished step receipts");
        assert!(receipts.iter().all(|r| r.calls == 0
            && r.cost_state == CostState::Measured
            && r.measured_cost_micros == Some(0)));
        assert_eq!(receipts.last().unwrap().outcome, "done_verified");
        let summary = summarize_run(&root, &result.run_id).unwrap();
        assert_eq!(summary.slice_receipts.len(), receipts.len());
        assert_eq!(summary.cost_state, CostState::Measured);

        // Failed slice: unpriced 429 attempt, chain exhausted.
        let root2 = temp_root("receipts-failed");
        let record = RunRecord::new("run-failed-slice", "do a thing", "code");
        save_record(&root2, &record).unwrap();
        let state = Rc::new(RefCell::new(SinkState {
            root: root2.clone(),
            base_cost_state: CostState::Measured,
            base_measured_cost_micros: Some(0),
            base_unknown_cost_calls: Some(0),
            record,
            step_offset: 0,
            last_engine_step: 0,
            last_cost_micros: 0,
            last_cost_by_role: BTreeMap::new(),
            caller_sink: None,
            lock_path: None,
            snapshots: None,
            receipt_acc: SliceAccumulator::new(),
            seg_priced_calls: 0,
            seg_unknown_cost_calls: 0,
            seg_measured_cost_micros: 0,
            open_slice_step: None,
        }));
        let session = Session::new();
        forward_event(
            &state,
            &AgentEvent::new(
                "run-failed-slice",
                1,
                10,
                AgentEventKind::ModelCall {
                    call_id: None,
                    role: "code".into(),
                    model: "coder:free".into(),
                    system_bytes: 100,
                    user_bytes: 900,
                    completion_bytes: 0,
                    latency_ms: 300,
                    succeeded: false,
                },
            ),
            &session,
        );
        let mut result = empty_result("code", "run-failed-slice", None, None);
        result.status = "error".to_string();
        result.error = Some(
            "Vibe Router chat completion failed (tried coder:free): HTTP 429: rate limited"
                .to_string(),
        );
        result.error_kind = Some("error".to_string());
        result.stop_reason = StopReason::UpstreamUnavailable;
        let result = finalize_run(&state, &session, Instant::now(), result);
        assert_eq!(result.cost_state, CostState::Unknown);
        assert_eq!(result.measured_cost_micros, None);
        assert_eq!(result.unknown_cost_calls, Some(1));
        let (events, _) = crate::agent_runs::read_events(&root2, "run-failed-slice").unwrap();
        let kinds: Vec<&str> = events
            .iter()
            .map(|e| match &e.kind {
                AgentEventKind::SliceReceipt { .. } => "slice_receipt",
                AgentEventKind::RunFinished { .. } => "run_finished",
                _ => "other",
            })
            .collect();
        assert_eq!(kinds, vec!["other", "slice_receipt", "run_finished"]);
        let summary = summarize_run(&root2, "run-failed-slice").unwrap();
        assert_eq!(summary.slice_receipts.len(), 1);
        let receipt = &summary.slice_receipts[0];
        assert_eq!(receipt.outcome, "failed");
        assert_eq!(receipt.cost_state, CostState::Unknown);
        assert_eq!(receipt.quota_signals.len(), 1);
        assert_eq!(receipt.quota_signals[0].kind, "rate_limited");
        assert_eq!(receipt.quota_signals[0].model, "coder:free");
        assert_eq!(summary.quota_signals.len(), 1);
        let _ = std::fs::remove_dir_all(&root);
        let _ = std::fs::remove_dir_all(&root2);
    }

    /// A one-model Vibe Local stand-in: answers `GET /v1/models`
    /// with the given id until the test drops the listener thread.
    fn mock_local_models(model: &str) -> u16 {
        use std::io::{Read, Write};
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let body = format!("{{\"data\":[{{\"id\":\"{model}\"}}],\"backend\":\"vulkan\"}}");
        std::thread::spawn(move || {
            for stream in listener.incoming() {
                let Ok(mut stream) = stream else { break };
                let mut buf = [0u8; 2048];
                let _ = stream.read(&mut buf);
                let response = format!(
                    "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
                    body.len()
                );
                let _ = stream.write_all(response.as_bytes());
            }
        });
        port
    }

    #[test]
    fn all_local_preview_validates_without_the_router() {
        // ADR-113: a chat role mapped to the accepted local node
        // previews as runnable with the stated tier — no Router
        // fetch, so gateway state cannot flake this.
        let _guard = ENV_GUARD.lock().unwrap_or_else(|e| e.into_inner());
        let root = temp_root("local-preview");
        let port = mock_local_models("qwen3-1.7b");
        let roles = parse_agent_roles(
            r#"{"version": 3, "roles": {"chat": {"model": "local:qwen3-1.7b"}}}"#,
        )
        .unwrap();
        va_core::agent_roles::save_agent_roles(&root, &roles).unwrap();
        va_core::local_node::save_local_offer(
            &root,
            &va_core::local_node::LocalOfferRecord {
                state: va_core::local_node::LocalOfferState::Accepted,
                host: "127.0.0.1".to_string(),
                port,
                model: Some("qwen3-1.7b".to_string()),
            },
        )
        .unwrap();
        let preview = preview_agent_run(
            &root,
            &AgentRunRequest {
                task: "hello".to_string(),
                mode: ExecutionMode::Chat,
                ..Default::default()
            },
        )
        .unwrap();
        assert!(preview.would_run, "refusal: {:?}", preview.refusal);
        assert_eq!(preview.roles.len(), 1);
        assert!(preview.roles[0].local);
        assert_eq!(
            preview.roles[0].local_tier.as_deref(),
            Some("weak · 1.7B in model id")
        );
        assert_eq!(preview.models_validated.len(), 1);
        assert_eq!(preview.models_validated[0].status, "local");
        assert_eq!(preview.estimated_cost_micros, Some(0));
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn local_preview_without_accept_refuses_honestly() {
        // ADR-113: detection is not consent — a local target with
        // no accepted node refuses in preview, naming the fix.
        let _guard = ENV_GUARD.lock().unwrap_or_else(|e| e.into_inner());
        let root = temp_root("local-preview-refused");
        let roles = parse_agent_roles(
            r#"{"version": 3, "roles": {"chat": {"model": "local:qwen3-1.7b"}}}"#,
        )
        .unwrap();
        va_core::agent_roles::save_agent_roles(&root, &roles).unwrap();
        let preview = preview_agent_run(
            &root,
            &AgentRunRequest {
                task: "hello".to_string(),
                mode: ExecutionMode::Chat,
                ..Default::default()
            },
        )
        .unwrap();
        assert!(!preview.would_run);
        let refusal = preview.refusal.expect("refusal stated");
        assert_eq!(refusal.code, "local_unavailable");
        assert!(refusal.fix.contains("--accept-local"), "{}", refusal.fix);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn depth_guard_refuses_a_nested_run() {
        let _guard = ENV_GUARD.lock().unwrap_or_else(|e| e.into_inner());
        let root = temp_root("depth");
        // ADR-369: the production depth guard restores the ambient
        // value on drop, so a panic inside the run cannot leak the
        // raised depth into the next test and a passing run does
        // not destroy an ambient depth. The old inline remove also
        // ran only after run_agent_task returned.
        let _depth = EnvDepthGuard::raise(1);
        let result = run_agent_task(
            &root,
            AgentRunRequest {
                task: "do a thing".to_string(),
                mode: ExecutionMode::Chat,
                offline_mock: true,
                ..Default::default()
            },
        );
        assert_eq!(result.status, "refused");
        assert!(result.error.unwrap().contains("nested Assembly run"));
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn consecutive_runs_do_not_leak_the_raised_depth() {
        // Regression guard: a run raises VIBE_ASSEMBLY_DEPTH for its own
        // children, then restores it. In a long-lived MCP server process
        // the second run would otherwise be refused as "nested".
        let _guard = ENV_GUARD.lock().unwrap_or_else(|e| e.into_inner());
        let root = temp_root("twice");
        for _ in 0..2 {
            let result = run_agent_task(
                &root,
                AgentRunRequest {
                    task: "Say hello in one sentence.".to_string(),
                    mode: ExecutionMode::Chat,
                    offline_mock: true,
                    ..Default::default()
                },
            );
            assert_eq!(result.status, "ok", "error: {:?}", result.error);
        }
        assert!(
            std::env::var(AGENT_DEPTH_ENV).is_err(),
            "the depth variable must be restored after a run"
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn traversal_caller_run_id_is_refused_and_writes_nothing() {
        // ADR-179: the CLI/MCP `--run-id ../escape` shape.
        let _guard = ENV_GUARD.lock().unwrap_or_else(|e| e.into_inner());
        let root = temp_root("traversal-id");
        for bad in ["../escape-run", "..", "  ", "bad id!"] {
            let result = run_agent_task(
                &root,
                AgentRunRequest {
                    task: "Say hello.".to_string(),
                    mode: ExecutionMode::Chat,
                    offline_mock: true,
                    run_id: Some(bad.to_string()),
                    ..Default::default()
                },
            );
            assert_eq!(result.status, "refused", "{bad:?}");
            assert_eq!(
                result.error_kind.as_deref(),
                Some("invalid_run_id"),
                "{bad:?}"
            );
        }
        assert!(!root.join(".ai/escape-run.json").exists());
        assert!(!crate::agent_runs::runs_dir(&root).exists());
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn duplicate_run_id_is_refused() {
        let _guard = ENV_GUARD.lock().unwrap_or_else(|e| e.into_inner());
        let root = temp_root("dup");
        let first = run_agent_task(
            &root,
            AgentRunRequest {
                task: "Say hello.".to_string(),
                mode: ExecutionMode::Chat,
                offline_mock: true,
                run_id: Some("run-dup".to_string()),
                ..Default::default()
            },
        );
        assert_eq!(first.status, "ok", "error: {:?}", first.error);
        let second = run_agent_task(
            &root,
            AgentRunRequest {
                task: "Say hello again.".to_string(),
                mode: ExecutionMode::Chat,
                offline_mock: true,
                run_id: Some("run-dup".to_string()),
                ..Default::default()
            },
        );
        assert_eq!(second.status, "refused");
        assert_eq!(second.error_kind.as_deref(), Some("duplicate_run_id"));
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn estimate_is_zero_for_offline_mock_and_free_models() {
        // The role map pins chat to the model under test; the advertised
        // pool only decides free-ness.
        let free_roles = parse_agent_roles(
            r#"{ "version": 1, "roles": { "chat": { "model": "some-model:free" } } }"#,
        )
        .unwrap();
        // Offline mock: no Router calls at all.
        let req = AgentRunRequest {
            task: "x".to_string(),
            mode: ExecutionMode::Chat,
            offline_mock: true,
            ..Default::default()
        };
        let (estimate, basis) = estimate_cost(&req, &free_roles, &[]);
        assert_eq!(estimate, Some(0));
        assert!(basis.contains("offline mock"));
        // Every model free: the advertised pool lists a :free model.
        let free = GatewayModel {
            id: "some-model:free".to_string(),
            effort_levels: None,
            members: None,
            price_micros: None,
            ..Default::default()
        };
        let req = AgentRunRequest {
            task: "x".to_string(),
            mode: ExecutionMode::Chat,
            offline_mock: false,
            ..Default::default()
        };
        let (estimate, _) = estimate_cost(&req, &free_roles, std::slice::from_ref(&free));
        assert_eq!(estimate, Some(0));
        // A paid model: unknown, never invented.
        let paid_roles = parse_agent_roles(
            r#"{ "version": 1, "roles": { "chat": { "model": "some-model" } } }"#,
        )
        .unwrap();
        let paid = GatewayModel {
            id: "some-model".to_string(),
            effort_levels: None,
            members: None,
            price_micros: None,
            ..Default::default()
        };
        let (estimate, basis) = estimate_cost(&req, &paid_roles, std::slice::from_ref(&paid));
        assert_eq!(estimate, None);
        assert!(basis.contains("no per-model pricing"));
    }

    #[test]
    fn preview_chat_mock_is_side_effect_free_and_files_are_known() {
        let _guard = ENV_GUARD.lock().unwrap_or_else(|e| e.into_inner());
        let root = temp_root("preview-chat");
        let req = AgentRunRequest {
            task: "what does this repo do?".to_string(),
            mode: ExecutionMode::Chat,
            offline_mock: true,
            ..Default::default()
        };
        let preview = preview_agent_run(&root, &req).unwrap();
        assert!(preview.dry_run);
        assert!(preview.would_run);
        assert!(preview.refusal.is_none());
        assert!(!preview.would_call_models);
        assert!(preview.files.known);
        assert!(preview.files.files.is_empty());
        assert_eq!(preview.estimated_cost_micros, Some(0));
        // Side-effect-free: no run record, no event log, no registry
        // directory at all.
        assert!(!crate::agent_runs::runs_dir(&root).exists());
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn preview_code_mock_reports_files_unknown_never_invented() {
        let _guard = ENV_GUARD.lock().unwrap_or_else(|e| e.into_inner());
        let root = temp_root("preview-code");
        let req = AgentRunRequest {
            task: "fix the bug".to_string(),
            mode: ExecutionMode::Code,
            offline_mock: true,
            ..Default::default()
        };
        let preview = preview_agent_run(&root, &req).unwrap();
        assert!(preview.would_run);
        // Offline mock never calls a model — but a live code run would,
        // and its files are still unknown in advance.
        assert!(!preview.would_call_models);
        assert!(!preview.files.known);
        assert!(preview.files.files.is_empty());
        assert!(preview.files.note.contains("cannot be known"));
        assert!(!crate::agent_runs::runs_dir(&root).exists());
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn preview_assignment_fill_only_fills_empty_unmapped_roles() {
        // ADR-123: the Router-path preview shape — no role map, the
        // assignment names boss/code/debug. Mapped and external rows
        // never fill; a role the assignment does not name stays
        // empty (reported `unvalidated`, never invented).
        let row = |role: &str, model: &str, external: bool| PreviewRole {
            role: role.to_string(),
            model: model.to_string(),
            external,
            local: false,
            local_tier: None,
            fallbacks: Vec::new(),
            tools: PreviewTools {
                patch: false,
                verify: false,
            },
            role_cap_micros: None,
            max_tokens: 8192,
            call_timeout_ms: DEFAULT_CHAT_TIMEOUT_MS,
        };
        let mut rows = vec![
            row("boss", "", false),
            row("code", "mapped/model", false),
            row("debug", "", true),
            row("judge", "", false),
        ];
        let assignment = vec![
            (
                "boss".to_string(),
                "openrouter/z-ai/glm-5.3:free".to_string(),
            ),
            ("code".to_string(), "other/model".to_string()),
            ("debug".to_string(), "other/model".to_string()),
        ];
        assert_eq!(fill_preview_from_assignment(&mut rows, &assignment), 1);
        assert_eq!(rows[0].model, "openrouter/z-ai/glm-5.3:free");
        assert_eq!(rows[1].model, "mapped/model");
        assert!(rows[2].model.is_empty());
        assert!(rows[3].model.is_empty());
    }

    #[test]
    fn preview_rejects_bad_input_fail_closed() {
        let _guard = ENV_GUARD.lock().unwrap_or_else(|e| e.into_inner());
        let root = temp_root("preview-bad");
        let empty = AgentRunRequest {
            task: "   ".to_string(),
            mode: ExecutionMode::Chat,
            ..Default::default()
        };
        assert_eq!(
            preview_agent_run(&root, &empty).unwrap_err().code,
            "empty_task"
        );
        let bad_wait = AgentRunRequest {
            task: "x".to_string(),
            mode: ExecutionMode::Chat,
            wait_ms: 3_600_001,
            ..Default::default()
        };
        assert_eq!(
            preview_agent_run(&root, &bad_wait).unwrap_err().code,
            "invalid_limit"
        );
        // ADR-374: a preview creates no run and takes no
        // lock, so a stated run id or lock wait beside it
        // was dropped at success: the caller believed a
        // run existed under that id, or that the preview
        // had waited its turn. Both refuse by name; the
        // default wait and no run id still preview.
        for (req, needle) in [
            (
                AgentRunRequest {
                    task: "x".to_string(),
                    mode: ExecutionMode::Chat,
                    offline_mock: true,
                    run_id: Some("run-preview".to_string()),
                    ..Default::default()
                },
                "run_id",
            ),
            (
                AgentRunRequest {
                    task: "x".to_string(),
                    mode: ExecutionMode::Chat,
                    offline_mock: true,
                    wait_ms: 1_000,
                    ..Default::default()
                },
                "wait_ms",
            ),
        ] {
            let err = preview_agent_run(&root, &req).unwrap_err();
            assert_eq!(err.code, "invalid_combination", "{needle}: {err:?}");
            assert!(err.message.contains(needle), "{needle}: {}", err.message);
        }
        let honest = AgentRunRequest {
            task: "x".to_string(),
            mode: ExecutionMode::Chat,
            offline_mock: true,
            wait_ms: 0,
            ..Default::default()
        };
        assert!(preview_agent_run(&root, &honest).is_ok());
        let mut overrides = BTreeMap::new();
        overrides.insert(
            "wizard".to_string(),
            va_core::agent_roles::RoleModel::new("some-model"),
        );
        let bad_role = AgentRunRequest {
            task: "x".to_string(),
            mode: ExecutionMode::Chat,
            role_overrides: overrides,
            ..Default::default()
        };
        assert_eq!(
            preview_agent_run(&root, &bad_role).unwrap_err().code,
            "unknown_role"
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn preview_rejects_out_of_range_max_tokens() {
        let _guard = ENV_GUARD.lock().unwrap_or_else(|e| e.into_inner());
        let root = temp_root("preview-bad-tokens");
        for bad in [0, 131_073, u32::MAX] {
            let req = AgentRunRequest {
                task: "x".to_string(),
                mode: ExecutionMode::Chat,
                max_tokens: Some(bad),
                ..Default::default()
            };
            let err = preview_agent_run(&root, &req).unwrap_err();
            assert_eq!(err.code, "invalid_limit", "max_tokens {bad}: {err:?}");
            assert!(
                err.message.contains("1..=131072"),
                "message: {}",
                err.message
            );
        }
        // The boundary values are accepted (the preview refuses later
        // only if the Router is unreachable — offline mock skips that).
        for ok in [1, 131_072] {
            let req = AgentRunRequest {
                task: "x".to_string(),
                mode: ExecutionMode::Chat,
                offline_mock: true,
                max_tokens: Some(ok),
                ..Default::default()
            };
            assert!(preview_agent_run(&root, &req).is_ok(), "max_tokens {ok}");
        }
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn preview_reports_the_effective_max_tokens_per_role() {
        let _guard = ENV_GUARD.lock().unwrap_or_else(|e| e.into_inner());
        let root = temp_root("preview-max-tokens");
        let roles = parse_agent_roles(
            r#"{"version": 3, "roles": {
                "boss": {"model": "boss-model"},
                "code": {"model": "code-model", "max_tokens": 8192},
                "debug": {"model": "debug-model"}
            }}"#,
        )
        .unwrap();
        va_core::agent_roles::save_agent_roles(&root, &roles).unwrap();
        // No per-call override: the code role reports its map value,
        // the other roles report the default.
        let req = AgentRunRequest {
            task: "fix the bug".to_string(),
            mode: ExecutionMode::Code,
            offline_mock: true,
            ..Default::default()
        };
        let preview = preview_agent_run(&root, &req).unwrap();
        let by_role: std::collections::BTreeMap<&str, u32> = preview
            .roles
            .iter()
            .map(|r| (r.role.as_str(), r.max_tokens))
            .collect();
        assert_eq!(by_role["code"], 8192);
        assert_eq!(by_role["boss"], 8_192);
        assert_eq!(by_role["debug"], 8_192);
        // A per-call override wins over the map for every role.
        let req = AgentRunRequest {
            task: "fix the bug".to_string(),
            mode: ExecutionMode::Code,
            offline_mock: true,
            max_tokens: Some(4096),
            ..Default::default()
        };
        let preview = preview_agent_run(&root, &req).unwrap();
        assert!(
            preview.roles.iter().all(|r| r.max_tokens == 4096),
            "roles: {:?}",
            preview.roles
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn run_refuses_out_of_range_max_tokens_before_any_call() {
        let _guard = ENV_GUARD.lock().unwrap_or_else(|e| e.into_inner());
        let root = temp_root("run-bad-tokens");
        for bad in [0, 200_000] {
            let result = run_agent_task(
                &root,
                AgentRunRequest {
                    task: "x".to_string(),
                    mode: ExecutionMode::Chat,
                    offline_mock: true,
                    max_tokens: Some(bad),
                    ..Default::default()
                },
            );
            assert_eq!(result.status, "refused", "max_tokens {bad}: {result:?}");
            assert_eq!(result.error_kind.as_deref(), Some("invalid_limit"));
            assert!(
                result.error.as_deref().unwrap_or("").contains("1..=131072"),
                "error: {:?}",
                result.error
            );
            // Refused before any work: the run id exists only in the
            // refusal — no record was ever written for it.
            assert!(!crate::agent_runs::record_path(&root, &result.run_id).exists());
        }
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn preview_rejects_out_of_range_call_timeout_ms() {
        let _guard = ENV_GUARD.lock().unwrap_or_else(|e| e.into_inner());
        let root = temp_root("preview-bad-call-timeout");
        for bad in [0, 180, 9_999, 600_001, u64::MAX] {
            let req = AgentRunRequest {
                task: "x".to_string(),
                mode: ExecutionMode::Chat,
                call_timeout_ms: Some(bad),
                ..Default::default()
            };
            let err = preview_agent_run(&root, &req).unwrap_err();
            assert_eq!(err.code, "invalid_limit", "call_timeout_ms {bad}: {err:?}");
            assert!(
                err.message.contains("10000..=600000"),
                "message: {}",
                err.message
            );
        }
        // The boundary values are accepted (offline mock skips the
        // Router validation a live preview would do).
        for ok in [10_000, 600_000] {
            let req = AgentRunRequest {
                task: "x".to_string(),
                mode: ExecutionMode::Chat,
                offline_mock: true,
                call_timeout_ms: Some(ok),
                ..Default::default()
            };
            assert!(
                preview_agent_run(&root, &req).is_ok(),
                "call_timeout_ms {ok}"
            );
        }
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn preview_reports_the_effective_call_timeout_ms_per_role() {
        let _guard = ENV_GUARD.lock().unwrap_or_else(|e| e.into_inner());
        let root = temp_root("preview-call-timeout");
        let roles = parse_agent_roles(
            r#"{"version": 3, "roles": {
                "boss": {"model": "boss-model"},
                "code": {"model": "code-model", "call_timeout_ms": 60000},
                "debug": {"model": "debug-model"}
            }}"#,
        )
        .unwrap();
        va_core::agent_roles::save_agent_roles(&root, &roles).unwrap();
        // No per-call override: the code role reports its map value,
        // the other roles report the unchanged 180 s default.
        let req = AgentRunRequest {
            task: "fix the bug".to_string(),
            mode: ExecutionMode::Code,
            offline_mock: true,
            ..Default::default()
        };
        let preview = preview_agent_run(&root, &req).unwrap();
        let by_role: std::collections::BTreeMap<&str, u64> = preview
            .roles
            .iter()
            .map(|r| (r.role.as_str(), r.call_timeout_ms))
            .collect();
        assert_eq!(by_role["code"], 60_000);
        assert_eq!(by_role["boss"], 180_000);
        assert_eq!(by_role["debug"], 180_000);
        // A per-call override wins over the map for every role.
        let req = AgentRunRequest {
            task: "fix the bug".to_string(),
            mode: ExecutionMode::Code,
            offline_mock: true,
            call_timeout_ms: Some(30_000),
            ..Default::default()
        };
        let preview = preview_agent_run(&root, &req).unwrap();
        assert!(
            preview.roles.iter().all(|r| r.call_timeout_ms == 30_000),
            "roles: {:?}",
            preview.roles
        );
        // A pre-ADR-065 preview role document (no call_timeout_ms)
        // still parses, reading as the 180 s default.
        let old: PreviewRole = serde_json::from_value(serde_json::json!({
            "role": "code",
            "model": "code-model",
            "external": false,
            "tools": {"patch": true, "verify": false},
            "role_cap_micros": null,
            "max_tokens": 16384
        }))
        .unwrap();
        assert_eq!(old.call_timeout_ms, 180_000);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn run_and_resume_refuse_out_of_range_call_timeout_ms_before_any_call() {
        let _guard = ENV_GUARD.lock().unwrap_or_else(|e| e.into_inner());
        let root = temp_root("run-bad-call-timeout");
        for bad in [0, 180, 600_001] {
            let result = run_agent_task(
                &root,
                AgentRunRequest {
                    task: "x".to_string(),
                    mode: ExecutionMode::Chat,
                    offline_mock: true,
                    call_timeout_ms: Some(bad),
                    ..Default::default()
                },
            );
            assert_eq!(
                result.status, "refused",
                "call_timeout_ms {bad}: {result:?}"
            );
            assert_eq!(result.error_kind.as_deref(), Some("invalid_limit"));
            assert!(
                result
                    .error
                    .as_deref()
                    .unwrap_or("")
                    .contains("10000..=600000"),
                "error: {:?}",
                result.error
            );
            // Refused before any work: no record was ever written.
            assert!(!crate::agent_runs::record_path(&root, &result.run_id).exists());
        }
        // Resume: a step-capped mock run, resumed with a bad timeout,
        // refuses the same way and leaves the record untouched.
        std::fs::write(root.join("README.md"), "# Title\n\nSome text.\n").unwrap();
        let first = run_agent_task(
            &root,
            AgentRunRequest {
                task: "add nothing".to_string(),
                mode: ExecutionMode::Code,
                offline_mock: true,
                max_steps: Some(1),
                ..Default::default()
            },
        );
        assert_eq!(first.status, "error", "error: {:?}", first.error);
        let resumed = resume_agent_run(
            &root,
            &first.run_id,
            ResumeRequest {
                max_steps: Some(5),
                call_timeout_ms: Some(180),
                ..Default::default()
            },
            None,
        );
        assert_eq!(resumed.status, "refused", "resumed: {resumed:?}");
        assert_eq!(resumed.error_kind.as_deref(), Some("invalid_limit"));
        let record = crate::agent_runs::load_record(&root, &first.run_id).unwrap();
        assert_eq!(record.resumes, 0, "a refused resume never started");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn run_record_events_and_checkpoint_are_written() {
        let _guard = ENV_GUARD.lock().unwrap_or_else(|e| e.into_inner());
        let root = temp_root("record");
        let result = run_agent_task(
            &root,
            AgentRunRequest {
                task: "Say hello.".to_string(),
                mode: ExecutionMode::Chat,
                offline_mock: true,
                ..Default::default()
            },
        );
        assert_eq!(result.status, "ok", "error: {:?}", result.error);
        let record = crate::agent_runs::load_record(&root, &result.run_id).unwrap();
        assert_eq!(record.status, crate::agent_runs::RunStatus::Ok);
        assert_eq!(record.estimated_cost_micros, Some(0));
        let (events, skipped) = crate::agent_runs::read_events(&root, &result.run_id).unwrap();
        assert_eq!(skipped, 0);
        assert!(events.len() >= 3, "events: {events:?}");
        assert!(events
            .iter()
            .any(|e| matches!(e.kind, AgentEventKind::RunStarted { .. })));
        assert!(events
            .iter()
            .any(|e| matches!(e.kind, AgentEventKind::RunFinished { .. })));
        assert!(
            crate::agent_runs::session_path(&root, &result.run_id).exists(),
            "a chat answer is a checkpoint"
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn resume_completes_a_step_capped_run() {
        let _guard = ENV_GUARD.lock().unwrap_or_else(|e| e.into_inner());
        let root = temp_root("resume");
        // The offline mock patches the first block of README.md, then
        // reports Done — without a file to patch it finishes in one step.
        std::fs::write(root.join("README.md"), "# Title\n\nSome text.\n").unwrap();
        // max_steps=1: the mock engine patches once, then aborts at the
        // cap — an error run, and therefore resumable.
        let first = run_agent_task(
            &root,
            AgentRunRequest {
                task: "add nothing".to_string(),
                mode: ExecutionMode::Code,
                offline_mock: true,
                max_steps: Some(1),
                ..Default::default()
            },
        );
        assert_eq!(first.status, "error", "error: {:?}", first.error);
        assert_eq!(first.steps, 1);
        // ADR-061: the step cap is a budget stop, distinguished
        // from cost and deadline without reading the error text.
        assert_eq!(first.stop_reason, StopReason::BudgetExhausted);
        assert_eq!(first.budget_kind, Some(BudgetKind::Steps));
        let run_id = first.run_id.clone();
        let resumed = resume_agent_run(
            &root,
            &run_id,
            ResumeRequest {
                max_steps: Some(5),
                ..Default::default()
            },
            None,
        );
        assert_eq!(resumed.status, "ok", "error: {:?}", resumed.error);
        assert_eq!(resumed.stop_reason, StopReason::Complete);
        assert_eq!(resumed.budget_kind, None);
        assert_eq!(resumed.run_id, run_id, "resume keeps the run id");
        assert!(
            resumed.steps > 1,
            "the resumed run continues past the first segment's step"
        );
        let record = crate::agent_runs::load_record(&root, &run_id).unwrap();
        assert_eq!(record.resumes, 1);
        assert_eq!(record.status, crate::agent_runs::RunStatus::Ok);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn resume_seeding_must_not_lag_a_stated_source() {
        // ADR-560: the resume twin of ADR-557/559.
        // The digest, list, and status floor their
        // counters and cost honesty at every stated
        // source, but resume still seeded its step
        // cap, run-wide and per-role cost caps, usage,
        // and terminal cost fields from the record
        // verbatim, so a segment that died after its
        // events appended resumed as if those steps
        // and that spend never happened: the step cap
        // read the checkpointed count beside
        // StepFinished events stating the cap already
        // spent, and the cost caps read the lagging
        // checkpoint spend beside Completion receipts
        // stating more. The lag is the writer shape
        // ADR-555 proved: patches, verifications,
        // judge rejections, touched files, usage, and
        // per-role spend land on the record only at a
        // checkpoint or the terminal write, while the
        // log appends per attempt and per step, so
        // every stated counter and spend floors the
        // seed the same way it floors the surfaces.
        // Parallel groups state each role's seeded
        // share in its Completion receipt, so the
        // floored per-role spends are disjoint and
        // their sum floors the run-wide seed beside
        // the highest stated total. The floor raises,
        // never lowers: a record ahead of its log
        // seeds exactly as before, and a refused
        // resume leaves the record file untouched.
        use crate::agent_events::AgentEvent;
        use crate::agent_runs::{append_event, load_record, save_record};
        let seed = |tag: &str| {
            let root = temp_root(tag);
            std::fs::write(root.join("README.md"), "# Title\n\nSome text.\n").unwrap();
            let first = run_agent_task(
                &root,
                AgentRunRequest {
                    task: "add nothing".to_string(),
                    mode: ExecutionMode::Code,
                    offline_mock: true,
                    max_steps: Some(1),
                    ..Default::default()
                },
            );
            assert_eq!(first.status, "error", "error: {:?}", first.error);
            (root, first.run_id)
        };
        let call = |run_id: &str| {
            AgentEvent::new(
                run_id,
                1,
                10,
                AgentEventKind::ModelCall {
                    call_id: None,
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
        let priced = |run_id: &str, role: &str, micros: u64| {
            AgentEvent::new(
                run_id,
                1,
                11,
                AgentEventKind::Completion {
                    role: role.to_string(),
                    model: "coder:free".to_string(),
                    cost_micros: micros,
                    total_cost_micros: micros,
                    role_total_cost_micros: micros,
                },
            )
        };
        let usage = |calls: u64| RolePromptUsage {
            calls,
            system_bytes: calls * 100,
            ..Default::default()
        };
        type SeedShape = (String, bool, bool, bool);
        let mut shapes: Vec<(SeedShape, SeedShape)> = Vec::new();
        // Step cap already spent in the log: resume
        // refuses instead of seeding past the cap.
        {
            let _guard = ENV_GUARD.lock().unwrap_or_else(|e| e.into_inner());
            let (root, run_id) = seed("resume-floor-steps");
            for _ in 0..5 {
                append_event(
                    &root,
                    &run_id,
                    &AgentEvent::new(
                        &run_id,
                        1,
                        10,
                        AgentEventKind::StepFinished {
                            action: "patch README.md".to_string(),
                            verified: true,
                            judge: None,
                            gate_command: None,
                            gate_tree: None,
                        },
                    ),
                );
            }
            let resumed = resume_agent_run(
                &root,
                &run_id,
                ResumeRequest {
                    max_steps: Some(5),
                    ..Default::default()
                },
                None,
            );
            let record = load_record(&root, &run_id).unwrap();
            shapes.push((
                (
                    resumed.status.clone(),
                    resumed.error_kind.as_deref() == Some("run_not_resumable"),
                    record.resumes == 0,
                    record.steps == 1,
                ),
                ("refused".to_string(), true, true, true),
            ));
            let _ = std::fs::remove_dir_all(&root);
        }
        // Spend, unpriced calls, and usage stated by
        // the log seed the resumed segment.
        {
            let _guard = ENV_GUARD.lock().unwrap_or_else(|e| e.into_inner());
            let (root, run_id) = seed("resume-floor-spend");
            let mut record = load_record(&root, &run_id).unwrap();
            record.cost_micros = 10;
            record.cost_state = CostState::Measured;
            record.measured_cost_micros = Some(10);
            record.unknown_cost_calls = Some(0);
            record.cost_by_role = BTreeMap::from([("code".to_string(), 10)]);
            record.usage_by_role = Some(BTreeMap::from([("code".to_string(), usage(1))]));
            save_record(&root, &record).unwrap();
            for _ in 0..3 {
                append_event(&root, &run_id, &call(&run_id));
            }
            append_event(&root, &run_id, &priced(&run_id, "code", 900));
            // The auto-resume parent's record result
            // states the same floored story.
            let stated = result_from_record(&root, &load_record(&root, &run_id).unwrap());
            shapes.push((
                (
                    stated.status.clone(),
                    stated.cost_micros >= 900,
                    stated.unknown_cost_calls.is_some_and(|n| n >= 2),
                    stated.model_calls.is_some_and(|n| n >= 3),
                ),
                ("error".to_string(), true, true, true),
            ));
            let resumed = resume_agent_run(
                &root,
                &run_id,
                ResumeRequest {
                    max_steps: Some(5),
                    ..Default::default()
                },
                None,
            );
            let record = load_record(&root, &run_id).unwrap();
            shapes.push((
                (
                    resumed.status.clone(),
                    resumed.cost_micros >= 900
                        && resumed.measured_cost_micros.is_some_and(|n| n >= 900),
                    resumed.unknown_cost_calls.is_some_and(|n| n >= 2)
                        && resumed.model_calls.is_some_and(|n| n >= 3),
                    record.cost_by_role.get("code").copied().unwrap_or(0) >= 900,
                ),
                ("ok".to_string(), true, true, true),
            ));
            let _ = std::fs::remove_dir_all(&root);
        }
        // Parallel role shares: each role's floored
        // spend is disjoint, so their sum floors the
        // run-wide seed beside the highest total.
        {
            let _guard = ENV_GUARD.lock().unwrap_or_else(|e| e.into_inner());
            let (root, run_id) = seed("resume-floor-parallel");
            let mut record = load_record(&root, &run_id).unwrap();
            record.cost_micros = 100;
            record.cost_state = CostState::Measured;
            record.measured_cost_micros = Some(100);
            record.unknown_cost_calls = Some(0);
            record.cost_by_role =
                BTreeMap::from([("boss".to_string(), 50), ("code".to_string(), 50)]);
            record.usage_by_role = Some(BTreeMap::from([
                ("boss".to_string(), usage(1)),
                ("code".to_string(), usage(1)),
            ]));
            save_record(&root, &record).unwrap();
            append_event(&root, &run_id, &priced(&run_id, "boss", 100));
            append_event(&root, &run_id, &priced(&run_id, "code", 100));
            let resumed = resume_agent_run(
                &root,
                &run_id,
                ResumeRequest {
                    max_steps: Some(5),
                    ..Default::default()
                },
                None,
            );
            let record = load_record(&root, &run_id).unwrap();
            let role_sum: u64 = record.cost_by_role.values().sum();
            shapes.push((
                (
                    resumed.status.clone(),
                    resumed.cost_micros >= 200,
                    record.cost_by_role.get("boss").copied().unwrap_or(0) >= 100
                        && record.cost_by_role.get("code").copied().unwrap_or(0) >= 100,
                    role_sum <= record.cost_micros,
                ),
                ("ok".to_string(), true, true, true),
            ));
            let _ = std::fs::remove_dir_all(&root);
        }
        // A record ahead of its log seeds as before.
        {
            let _guard = ENV_GUARD.lock().unwrap_or_else(|e| e.into_inner());
            let (root, run_id) = seed("resume-floor-ahead");
            let mut record = load_record(&root, &run_id).unwrap();
            record.steps = 2;
            record.current_step = 2;
            record.cost_micros = 900;
            record.cost_state = CostState::Measured;
            record.measured_cost_micros = Some(900);
            record.unknown_cost_calls = Some(0);
            record.cost_by_role = BTreeMap::from([("code".to_string(), 900)]);
            record.usage_by_role = Some(BTreeMap::from([("code".to_string(), usage(2))]));
            save_record(&root, &record).unwrap();
            let resumed = resume_agent_run(
                &root,
                &run_id,
                ResumeRequest {
                    max_steps: Some(5),
                    ..Default::default()
                },
                None,
            );
            shapes.push((
                (
                    resumed.status.clone(),
                    resumed.cost_micros >= 900,
                    resumed.steps > 2,
                    resumed.unknown_cost_calls == Some(0),
                ),
                ("ok".to_string(), true, true, true),
            ));
            let _ = std::fs::remove_dir_all(&root);
        }
        let lagging: Vec<_> = shapes
            .iter()
            .filter(|(actual, wanted)| actual != wanted)
            .collect();
        assert!(
            lagging.is_empty(),
            "resume seeding lagging a stated source: {lagging:?}"
        );
    }

    #[test]
    fn resume_recovers_a_killed_run_without_manual_state_edit() {
        // ADR-103: segment 1 is rewritten to the exact dogfood
        // shape — stored `running`, fresh heartbeat, dead owner,
        // stale `.lock` — and resume proceeds at once, logging
        // the structured recovery. Before ADR-103 this refused
        // as "running" for ten minutes.
        let _guard = ENV_GUARD.lock().unwrap_or_else(|e| e.into_inner());
        let root = temp_root("resume-killed");
        std::fs::write(root.join("README.md"), "# Title\n\nSome text.\n").unwrap();
        let first = run_agent_task(
            &root,
            AgentRunRequest {
                task: "add nothing".to_string(),
                mode: ExecutionMode::Code,
                offline_mock: true,
                max_steps: Some(1),
                ..Default::default()
            },
        );
        assert_eq!(first.status, "error", "error: {:?}", first.error);
        // The child handle stays open past `wait` on purpose:
        // an exited process with open handles is the Windows
        // zombie analogue and must still read as dead.
        let mut child = std::process::Command::new(if cfg!(windows) { "cmd" } else { "true" })
            .args(if cfg!(windows) {
                vec!["/C", "exit", "0"]
            } else {
                vec![]
            })
            .spawn()
            .expect("spawn short-lived child");
        let dead_pid = child.id();
        let _ = child.wait();
        let mut record = crate::agent_runs::load_record(&root, &first.run_id).unwrap();
        record.status = RunStatus::Running;
        record.error = None;
        record.error_kind = None;
        // ADR-298: a killed segment never reached the
        // terminal write, so every terminal field is absent,
        // exactly as start/resume cleared them.
        record.finished_at_ms = None;
        record.stop_reason = None;
        record.budget_kind = None;
        record.failure_category = None;
        record.last_heartbeat_ms = now_ms();
        record.owner_pid = Some(dead_pid);
        record.owner_started_at_ms = Some(1);
        crate::agent_runs::save_record(&root, &record).unwrap();
        std::fs::write(
            crate::agent_runs::run_lock_path(&root),
            serde_json::json!({
                "pid": dead_pid,
                "run_id": first.run_id,
                "holder": "agent-run",
                "acquired_at_ms": now_ms(),
                "heartbeat_ms": now_ms(),
                "proc_started_at_ms": 1,
            })
            .to_string(),
        )
        .unwrap();
        let resumed = resume_agent_run(
            &root,
            &first.run_id,
            ResumeRequest {
                max_steps: Some(5),
                ..Default::default()
            },
            None,
        );
        assert_eq!(resumed.status, "ok", "error: {:?}", resumed.error);
        let (events, _) = crate::agent_runs::read_events(&root, &first.run_id).unwrap();
        assert!(events.iter().any(|e| matches!(
            &e.kind,
            AgentEventKind::StaleRunRecovered {
                previous_owner_pid: Some(p),
                ..
            } if *p == dead_pid
        )));
        assert!(events.iter().any(|e| matches!(
            &e.kind,
            AgentEventKind::RunResumed { reason, .. }
                if reason.contains("stale-run recovery")
        )));
        let record = crate::agent_runs::load_record(&root, &first.run_id).unwrap();
        assert_eq!(record.owner_pid, Some(std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn resume_restores_the_persisted_sticky_fallback() {
        // ADR-049: a role that fell back in an earlier segment
        // resumes on the fallback, not back on the primary that
        // already failed or refused. The record is the carrier:
        // segment 1 ends step-capped, the fallback is written into
        // its record (as the FallbackUsed sink writes it live),
        // and the resumed segment reports the fallback as the
        // code model. A record without the field (pre-ADR-049)
        // resumes on the role-map primary, exactly as before.
        let _guard = ENV_GUARD.lock().unwrap_or_else(|e| e.into_inner());
        for (tag, persisted, expected) in [
            ("resume-fallback", true, "fallback-model"),
            ("resume-no-fallback", false, "mapped-code-model"),
        ] {
            let root = temp_root(tag);
            std::fs::write(root.join("README.md"), "# Title\n\nSome text.\n").unwrap();
            let roles = parse_agent_roles(
                r#"{"version": 3, "roles": {"code": {"model": "mapped-code-model", "fallbacks": ["fallback-model"]}}}"#,
            )
            .unwrap();
            va_core::agent_roles::save_agent_roles(&root, &roles).unwrap();
            let first = run_agent_task(
                &root,
                AgentRunRequest {
                    task: "add nothing".to_string(),
                    mode: ExecutionMode::Code,
                    offline_mock: true,
                    max_steps: Some(1),
                    ..Default::default()
                },
            );
            assert_eq!(first.status, "error", "error: {:?}", first.error);
            if persisted {
                let mut record = crate::agent_runs::load_record(&root, &first.run_id).unwrap();
                record
                    .fallback_models
                    .insert("code".to_string(), "fallback-model".to_string());
                crate::agent_runs::save_record(&root, &record).unwrap();
            }
            let resumed = resume_agent_run(
                &root,
                &first.run_id,
                ResumeRequest {
                    max_steps: Some(5),
                    ..Default::default()
                },
                None,
            );
            assert_eq!(resumed.status, "ok", "error: {:?}", resumed.error);
            assert_eq!(
                resumed.models_used.get("code").map(|s| s.as_str()),
                Some(expected),
                "persisted={persisted}"
            );
            let record = crate::agent_runs::load_record(&root, &first.run_id).unwrap();
            assert_eq!(
                record.fallback_models.get("code").map(|s| s.as_str()),
                persisted.then_some("fallback-model"),
                "the persisted fallback survives the resumed segment"
            );
            let _ = std::fs::remove_dir_all(&root);
        }
    }

    #[test]
    fn preflight_degrades_chains_to_advertised_candidates() {
        // ADR-199 (wave 114 mixed-model eval): the coder chain
        // prioritises a promo model this Router does not advertise
        // (`nararouter/mistral-5-0-nano` lives on the external
        // Router, not the local one). Pre-flight must degrade to
        // the advertised candidates and state the drop, not refuse
        // the whole run. A role with no advertised candidate still
        // refuses naming every unknown model; external and local:
        // candidates are never judged against the Router list.
        let roles = parse_agent_roles(
            r#"{"version": 3, "roles": {
                "boss": {"model": "external"},
                "code": {"model": "nararouter/mistral-5-0-nano",
                         "fallbacks": ["nararouter/glm-5.3-flash-free", "groq/openai/gpt-oss-120b", "gemini/gemini-3.5-flash-lite"]},
                "debug": {"model": "local:qwen3-1.7b", "fallbacks": ["groq/openai/gpt-oss-20b"]}
            }}"#,
        )
        .unwrap();
        let advertised: Vec<GatewayModel> = [
            "groq/openai/gpt-oss-120b",
            "gemini/gemini-3.5-flash-lite",
            "groq/openai/gpt-oss-20b",
        ]
        .iter()
        .map(|id| GatewayModel {
            id: id.to_string(),
            ..Default::default()
        })
        .collect();
        let out = degrade_unadvertised_chains(&roles, &advertised);
        assert!(out.problems.is_empty(), "problems: {:?}", out.problems);
        assert_eq!(
            out.effective["code"],
            vec![
                "groq/openai/gpt-oss-120b".to_string(),
                "gemini/gemini-3.5-flash-lite".to_string()
            ],
            "chain degrades in order to the advertised candidates"
        );
        assert_eq!(
            out.dropped,
            vec![
                (
                    "code".to_string(),
                    "nararouter/mistral-5-0-nano".to_string(),
                    "groq/openai/gpt-oss-120b".to_string()
                ),
                (
                    "code".to_string(),
                    "nararouter/glm-5.3-flash-free".to_string(),
                    "groq/openai/gpt-oss-120b".to_string()
                ),
            ],
            "every drop is stated with the surviving chain head"
        );
        assert_eq!(out.effective["boss"], vec!["external".to_string()]);
        assert_eq!(
            out.effective["debug"],
            vec![
                "local:qwen3-1.7b".to_string(),
                "groq/openai/gpt-oss-20b".to_string()
            ],
            "local candidates are kept for the local catalogue check"
        );

        // No advertised candidate: refuse, naming primary and
        // fallback exactly as the old all-or-nothing validation.
        let typo = parse_agent_roles(
            r#"{"version": 3, "roles": {"code": {"model": "nararouter/mistral-5-0-nano", "fallbacks": ["typo-model"]}}}"#,
        )
        .unwrap();
        let out = degrade_unadvertised_chains(&typo, &advertised);
        assert_eq!(
            out.problems,
            vec![
                "role `code` maps to `nararouter/mistral-5-0-nano`, which the Router does not advertise"
                    .to_string(),
                "role `code` fallback `typo-model` is not advertised by the Router".to_string(),
            ]
        );
        assert!(out.dropped.is_empty(), "a refused role states no drop");
    }

    #[test]
    fn auto_resume_retries_only_the_fallback_eligible_classes() {
        // The retryable set is the planner's fallback classifier, reused
        // (ADR-038) — transport/timeout/5xx/null-content, whatever the
        // error kind says, because those failures all land in the
        // generic "error" kind.
        for text in [
            "chat completion failed with HTTP 429: rate limited",
            "chat completion failed with HTTP 500: upstream error",
            "chat completion failed with HTTP 503: overloaded",
            "connect: Connection refused (os error 111)",
            "read: timed out",
            "read: Resource temporarily unavailable (os error 11)",
            "connection reset by peer",
            "broken pipe",
            // The capitalised spellings `std::io::Error` displays
            // (ADR-066): a real reset/broken pipe is retryable here
            // exactly as it is in the planner's chain walk.
            "read: Connection reset by peer (os error 104)",
            "write: Broken pipe (os error 32)",
            "chat completion contained no assistant content",
            // ADR-199 per-model shapes: an exhausted chain is
            // upstream_unavailable, and the same text under `other`
            // auto-resumes (bounded) exactly as the chain walks.
            r#"chat completion failed with HTTP 404: {"error":{"code":"model_not_found","message":"Model `x/y` not found: no provider `x` is configured"}}"#,
            r#"gateway returned 403: {"error":{"code":"upstream_error","message":"Upstream provider `openrouter` returned an invalid response (upstream 403)"}}"#,
            "chat completion failed with HTTP 413: Request too large on tokens per minute (TPM)",
        ] {
            assert!(
                should_auto_resume(Some(text), Some("error")),
                "retryable: {text}"
            );
        }
        // The planner wraps a failed completion chain as
        // `EngineError::Aborted` — the "aborted:" prefix must not hide
        // the retryable inner failure.
        assert!(should_auto_resume(
            Some("aborted: Vibe Router chat completion failed (tried minimaxai/minimax-m3.1-flash, nvidia/nemotron-3.5-super-vl-120b-a12b): chat completion contained no assistant content"),
            Some("error"),
        ));
        // An explicit model abort carries the model's own reason, with
        // no retryable substring: never retried, even though its kind
        // is the same generic "error".
        assert!(!should_auto_resume(
            Some("aborted: the ticket needs a file that does not exist"),
            Some("error"),
        ));
        assert!(!should_auto_resume(
            Some("aborted: cannot proceed without the missing config"),
            Some("error"),
        ));
        // Non-retryable shapes: auth/client errors, and the kinds the
        // brief names — cost cap, deadline (including the ADR-036
        // reserve wording), scope denial, cancellation, external role.
        for text in [
            "gateway returned 401 - set VIBE_ROUTER_TOKEN",
            "gateway returned 403 - set VIBE_ROUTER_TOKEN",
            r#"chat completion failed with HTTP 404: {"error":"not found"}"#,
            "cost cap exceeded",
            "run deadline exceeded after 5 step(s); the step cap was not reached",
            "run stopped before starting new work with 1000 ms left after 5 step(s); less than one per-call completion timeout remained before the deadline",
            "role code may not use tool verify",
            "run cancelled after 3 step(s)",
            "role boss is external",
        ] {
            assert!(!should_auto_resume(Some(text), Some("error")), "not retryable: {text}");
        }
        // The kind gate: a retryable-looking text under a
        // known-non-retryable kind is not retried, and neither is a
        // pre-start refusal (an AgentError code, never "error").
        assert!(!should_auto_resume(
            Some("read: timed out"),
            Some("deadline_exceeded"),
        ));
        assert!(!should_auto_resume(
            Some("read: timed out"),
            Some("cost_cap_exceeded"),
        ));
        assert!(!should_auto_resume(
            Some("connect: Connection refused (os error 111)"),
            Some("router_unreachable"),
        ));
        assert!(!should_auto_resume(
            Some("run `run-x` is router_unreachable and cannot be resumed"),
            Some("run_not_resumable"),
        ));
        // No error means nothing to retry.
        assert!(!should_auto_resume(None, Some("error")));
        assert!(!should_auto_resume(None, None));
    }

    #[test]
    fn error_kind_binds_the_typed_variant_not_the_message_text() {
        // ADR-326: error_kind_for read substrings anywhere in the
        // rendered message, so a plain abort whose reason merely
        // mentioned a budget, a cancellation, a scope denial, or an
        // external role was reclassified as that kind. The kind
        // gates auto-resume and drives the next-action advice, so
        // quoted or model-written text must never claim it: only
        // the typed variant states the kind.
        for reason in [
            "the ticket says the cost cap exceeded last week",
            "the deadline exceeded note in the README is stale",
            "run stopped before starting new work is quoted in the task",
            "the role may not use tool verify, per the ticket",
            "the previous run was cancelled by the operator",
            "the config file is external to this workspace",
        ] {
            assert_eq!(
                error_kind_for(&EngineError::Aborted(reason.to_string())),
                "error",
                "mentioned kind must not classify: {reason}"
            );
        }
        // An io error carrying the same words is still generic.
        assert_eq!(
            error_kind_for(&EngineError::Io(std::io::Error::other(
                "cancelled: cost cap exceeded"
            ))),
            "error"
        );
        // The honest typed variants keep their kinds.
        assert_eq!(
            error_kind_for(&EngineError::Cancelled { steps: 1 }),
            "cancelled"
        );
        assert_eq!(
            error_kind_for(&EngineError::CostCapExceeded {
                role: None,
                spent: 2,
                cap: 1,
            }),
            "cost_cap_exceeded"
        );
        assert_eq!(
            error_kind_for(&EngineError::DeadlineExceeded { steps: 1 }),
            "deadline_exceeded"
        );
        assert_eq!(
            error_kind_for(&EngineError::DeadlineReserve {
                steps: 1,
                remaining_ms: 1,
            }),
            "deadline_exceeded"
        );
        assert_eq!(
            error_kind_for(&EngineError::ScopeDenied {
                role: "code".to_string(),
                tool: "patch".to_string(),
                reason: "read-only scope".to_string(),
            }),
            "scope_denied"
        );
        assert_eq!(
            error_kind_for(&EngineError::ReadOnlyMode {
                mode: "chat".to_string(),
            }),
            "scope_denied"
        );
        assert_eq!(
            error_kind_for(&EngineError::RoleExternal {
                role: "boss".to_string(),
            }),
            "role_external"
        );
    }

    #[test]
    fn result_from_record_rebuilds_the_terminal_result() {
        let _guard = ENV_GUARD.lock().unwrap_or_else(|e| e.into_inner());
        let root = temp_root("result-from-record");
        let result = run_agent_task(
            &root,
            AgentRunRequest {
                task: "Say hello.".to_string(),
                mode: ExecutionMode::Chat,
                offline_mock: true,
                ..Default::default()
            },
        );
        assert_eq!(result.status, "ok");
        let record = crate::agent_runs::load_record(&root, &result.run_id).unwrap();
        let rebuilt = result_from_record(&root, &record);
        assert_eq!(rebuilt.status, "ok");
        assert_eq!(rebuilt.run_id, result.run_id);
        assert_eq!(rebuilt.mode, result.mode);
        assert_eq!(rebuilt.steps, result.steps);
        assert_eq!(rebuilt.cost_micros, result.cost_micros);
        assert_eq!(rebuilt.error, None);
        assert_eq!(rebuilt.auto_resume_attempts, 0);
        // The count is omitted from JSON when 0 (MCP output
        // byte-identical) and present when set.
        let json = serde_json::to_string(&rebuilt).unwrap();
        assert!(!json.contains("auto_resume_attempts"), "json: {json}");
        let mut with_attempts = rebuilt.clone();
        with_attempts.auto_resume_attempts = 2;
        let json = serde_json::to_string(&with_attempts).unwrap();
        assert!(json.contains("\"auto_resume_attempts\":2"), "json: {json}");
        // A stale running record (child killed mid-run) reads as
        // interrupted with no error — not retryable.
        let mut stale = record.clone();
        stale.status = crate::agent_runs::RunStatus::Running;
        stale.last_heartbeat_ms = 0;
        stale.error = None;
        stale.error_kind = None;
        let rebuilt = result_from_record(&root, &stale);
        assert_eq!(rebuilt.status, "interrupted");
        assert!(!should_auto_resume(
            rebuilt.error.as_deref(),
            rebuilt.error_kind.as_deref()
        ));
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn external_boss_does_not_block_an_offline_mock_run() {
        // The mock never calls a model, so an external Boss is fine here
        // — and the run reports the role honestly as `external`.
        let _guard = ENV_GUARD.lock().unwrap_or_else(|e| e.into_inner());
        let root = temp_root("external-mock");
        let roles = parse_agent_roles(
            r#"{"version": 3, "roles": {"boss": {"model": "external"}, "code": {"model": "mapped-code-model", "fallbacks": ["other-model"]}}}"#,
        )
        .unwrap();
        va_core::agent_roles::save_agent_roles(&root, &roles).unwrap();
        let result = run_agent_task(
            &root,
            AgentRunRequest {
                task: "add nothing".to_string(),
                mode: ExecutionMode::Code,
                offline_mock: true,
                ..Default::default()
            },
        );
        assert_eq!(result.status, "ok", "error: {:?}", result.error);
        assert_eq!(
            result.models_used.get("boss").map(|s| s.as_str()),
            Some("external")
        );
        assert_eq!(
            result.models_used.get("code").map(|s| s.as_str()),
            Some("mapped-code-model")
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn all_external_live_run_skips_the_router_preflight() {
        // No Router is running in this test. If the pre-flight ran, the
        // run would refuse as `router_unreachable`; with every used role
        // external it must reach the planner instead and fail closed as
        // `role_external` — the step belongs to the caller.
        let _guard = ENV_GUARD.lock().unwrap_or_else(|e| e.into_inner());
        let root = temp_root("all-external-live");
        let roles = parse_agent_roles(
            r#"{"version": 3, "roles": {"boss": {"model": "external"}, "code": {"model": "external"}, "debug": {"model": "external"}}}"#,
        )
        .unwrap();
        va_core::agent_roles::save_agent_roles(&root, &roles).unwrap();
        let result = run_agent_task(
            &root,
            AgentRunRequest {
                task: "add nothing".to_string(),
                mode: ExecutionMode::Code,
                offline_mock: false,
                ..Default::default()
            },
        );
        assert_eq!(result.status, "error", "error: {:?}", result.error);
        assert_eq!(result.error_kind.as_deref(), Some("role_external"));
        assert!(
            result.error.unwrap().contains("is external"),
            "the error must name the external role"
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn estimate_is_zero_when_every_used_role_is_external() {
        let roles =
            parse_agent_roles(r#"{ "version": 3, "roles": { "chat": { "model": "external" } } }"#)
                .unwrap();
        let req = AgentRunRequest {
            task: "x".to_string(),
            mode: ExecutionMode::Chat,
            offline_mock: false,
            ..Default::default()
        };
        let (estimate, basis) = estimate_cost(&req, &roles, &[]);
        assert_eq!(estimate, Some(0));
        assert!(basis.contains("external"), "basis: {basis}");
        // Mixed: an external role costs nothing, a mapped paid role is
        // still unknown-priced — the estimate never invents a number.
        let mixed = parse_agent_roles(
            r#"{ "version": 3, "roles": { "boss": { "model": "external" }, "code": { "model": "paid-model" }, "debug": { "model": "free-model:free" } } }"#,
        )
        .unwrap();
        let req = AgentRunRequest {
            task: "x".to_string(),
            mode: ExecutionMode::Code,
            offline_mock: false,
            ..Default::default()
        };
        let advertised = vec![GatewayModel {
            id: "free-model:free".to_string(),
            effort_levels: None,
            members: None,
            price_micros: None,
            ..Default::default()
        }];
        let (estimate, _) = estimate_cost(&req, &mixed, &advertised);
        assert_eq!(estimate, None);
    }

    #[test]
    fn resume_refuses_finished_and_unknown_runs() {
        let _guard = ENV_GUARD.lock().unwrap_or_else(|e| e.into_inner());
        let root = temp_root("resume-refuse");
        let done = run_agent_task(
            &root,
            AgentRunRequest {
                task: "Say hello.".to_string(),
                mode: ExecutionMode::Chat,
                offline_mock: true,
                ..Default::default()
            },
        );
        assert_eq!(done.status, "ok");
        let again = resume_agent_run(&root, &done.run_id, ResumeRequest::default(), None);
        assert_eq!(again.status, "refused");
        assert_eq!(again.error_kind.as_deref(), Some("run_not_resumable"));
        let unknown = resume_agent_run(&root, "run-nope", ResumeRequest::default(), None);
        assert_eq!(unknown.status, "refused");
        assert_eq!(unknown.error_kind.as_deref(), Some("unknown_run"));
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn every_stop_reason_lands_in_result_record_summary_and_event() {
        // ADR-061: each reachable stop reason, produced from its
        // typed terminal error (or a clean finish), asserted on
        // every surface an outer agent reads — the result, the
        // persisted record, the summary digest, and the terminal
        // event. The budget kinds distinguish cost / deadline /
        // steps under the one `budget_exhausted` reason.
        let _guard = ENV_GUARD.lock().unwrap_or_else(|e| e.into_inner());
        let cases: Vec<(&str, Option<EngineError>, StopReason, Option<BudgetKind>)> = vec![
            ("stop-complete", None, StopReason::Complete, None),
            (
                "stop-refusal",
                Some(EngineError::RefusalExhausted(
                    "code completion refused on every candidate (tried a, b): missing-context abort after re-prompt".to_string(),
                )),
                StopReason::RefusalExhausted,
                None,
            ),
            (
                "stop-upstream",
                Some(EngineError::UpstreamUnavailable(
                    "Vibe Router chat completion failed (tried a): chat completion failed with HTTP 503: overloaded".to_string(),
                )),
                StopReason::UpstreamUnavailable,
                None,
            ),
            (
                "stop-budget-cost",
                Some(EngineError::CostCapExceeded {
                    role: None,
                    spent: 1_000_001,
                    cap: 1_000_000,
                }),
                StopReason::BudgetExhausted,
                Some(BudgetKind::Cost),
            ),
            (
                "stop-budget-deadline",
                Some(EngineError::DeadlineReserve {
                    steps: 3,
                    remaining_ms: 12_000,
                }),
                StopReason::BudgetExhausted,
                Some(BudgetKind::Deadline),
            ),
            (
                "stop-budget-steps",
                Some(EngineError::StepCapExceeded { max_steps: 1 }),
                StopReason::BudgetExhausted,
                Some(BudgetKind::Steps),
            ),
            (
                "stop-verification",
                Some(EngineError::Verify {
                    command: "cargo test".to_string(),
                    code: 101,
                    stderr: "one test failed".to_string(),
                }),
                StopReason::VerificationFailed,
                None,
            ),
            (
                "stop-verification-stagnation",
                Some(EngineError::StagnationDetected {
                    signature: "src/lib.rs|-|cargo test|boom".to_string(),
                    attempts: 3,
                    escalate_tournament: true,
                    verification_failure: true,
                    identical: true,
                    diagnosis: "boom; tried: debug round".to_string(),
                }),
                StopReason::VerificationFailed,
                None,
            ),
            (
                "stop-review",
                Some(EngineError::ReviewRejected(
                    "completion review still incomplete after 3 rejections in this run segment — still missing: greet".to_string(),
                )),
                StopReason::ReviewRejected,
                None,
            ),
            (
                "stop-cancelled",
                Some(EngineError::Cancelled { steps: 2 }),
                StopReason::Cancelled,
                None,
            ),
            (
                "stop-scope",
                Some(EngineError::ScopeDenied {
                    role: "code".to_string(),
                    tool: "patch".to_string(),
                    reason: "read-only scope".to_string(),
                }),
                StopReason::ScopeDenied,
                None,
            ),
            (
                "stop-unparseable",
                Some(EngineError::UnparseableOutput(
                    "code returned no parseable JSON: {\"patches\":[{\"file\":\"src/count.rs\"}".to_string(),
                )),
                StopReason::UnparseableOutput,
                None,
            ),
            (
                "stop-other",
                Some(EngineError::Aborted(
                    "the ticket needs a file that does not exist".to_string(),
                )),
                StopReason::Other,
                None,
            ),
        ];
        for (tag, error, expected_reason, expected_budget) in cases {
            let root = temp_root(tag);
            let run_id = format!("run-{tag}");
            let record = RunRecord::new(&run_id, "do a thing", "code");
            save_record(&root, &record).unwrap();
            let state = Rc::new(RefCell::new(SinkState {
                root: root.clone(),
                record,
                step_offset: 0,
                last_engine_step: 0,
                last_cost_micros: 0,
                last_cost_by_role: BTreeMap::new(),
                caller_sink: None,
                lock_path: None,
                snapshots: None,
                receipt_acc: SliceAccumulator::new(),
                base_cost_state: CostState::Measured,
                base_measured_cost_micros: Some(0),
                base_unknown_cost_calls: Some(0),
                seg_priced_calls: 0,
                seg_unknown_cost_calls: 0,
                seg_measured_cost_micros: 0,
                open_slice_step: None,
            }));
            let session = Session::new();
            let mut result = empty_result("code", &run_id, Some(0), None);
            match &error {
                None => {
                    result.status = "ok".to_string();
                    result.stop_reason = StopReason::Complete;
                }
                Some(e) => apply_terminal_error(&mut result, e),
            }
            // ADR-157: the exact label the typed variant proves
            // (None only for the complete case) must land on
            // result, record, summary, and terminal event.
            let expected_category = error.as_ref().map(|e| e.failure_category());
            let result = finalize_run(&state, &session, Instant::now(), result);
            assert_eq!(result.failure_category, expected_category, "{tag} category");
            assert_eq!(result.stop_reason, expected_reason, "{tag} result");
            assert_eq!(result.budget_kind, expected_budget, "{tag} result budget");
            // The JSON an outer agent parses carries the wire
            // spelling, and the budget kind only when it fired.
            let json = serde_json::to_value(&result).unwrap();
            assert_eq!(json["stop_reason"], expected_reason.as_str(), "{tag} json");
            match expected_budget {
                Some(kind) => assert_eq!(json["budget_kind"], kind.as_str(), "{tag} json"),
                None => assert!(json.get("budget_kind").is_none(), "{tag} json: {json}"),
            }
            match expected_category {
                Some(category) => {
                    assert_eq!(json["failure_category"], category.as_str(), "{tag} json")
                }
                None => assert!(json.get("failure_category").is_none(), "{tag} json: {json}"),
            }
            let record = load_record(&root, &run_id).unwrap();
            assert_eq!(
                record.failure_category, expected_category,
                "{tag} record category"
            );
            assert_eq!(record.stop_reason, Some(expected_reason), "{tag} record");
            assert_eq!(record.budget_kind, expected_budget, "{tag} record budget");
            let summary = summarize_run(&root, &run_id).unwrap();
            assert_eq!(
                summary.failure_category, expected_category,
                "{tag} summary category"
            );
            assert_eq!(summary.stop_reason, expected_reason, "{tag} summary");
            assert_eq!(summary.budget_kind, expected_budget, "{tag} summary budget");
            // ADR-072: these matrix runs save no checkpoint, so
            // every non-complete finish degrades to inspect (no
            // resume-flavoured lie); the resumable mapping table
            // itself is pinned in engine's next-action test.
            let expected_action = if expected_reason == StopReason::Complete {
                NextAction::NoneComplete
            } else {
                NextAction::Inspect
            };
            assert_eq!(summary.next_action, expected_action, "{tag} summary action");
            assert!(
                !summary.next_action_detail.contains('\n'),
                "{tag} detail one line"
            );
            assert!(
                summary.lines.iter().any(|l| l.starts_with("stop reason: ")),
                "{tag} summary lines: {:?}",
                summary.lines
            );
            let (events, skipped) = crate::agent_runs::read_events(&root, &run_id).unwrap();
            assert_eq!(skipped, 0, "{tag} events");
            let terminal = events.last().expect("terminal event");
            match &terminal.kind {
                AgentEventKind::RunFinished {
                    stop_reason,
                    budget_kind,
                    failure_category,
                    next_action,
                    next_action_detail,
                    summary,
                    ..
                } => {
                    assert_eq!(*stop_reason, expected_reason, "{tag} event");
                    assert_eq!(*budget_kind, expected_budget, "{tag} event budget");
                    assert_eq!(*failure_category, expected_category, "{tag} event category");
                    // ADR-072: the event, the embedded summary, and
                    // a fresh summary all carry the same action.
                    assert_eq!(*next_action, expected_action, "{tag} event action");
                    let embedded = summary.as_ref().expect("embedded summary");
                    assert_eq!(embedded.stop_reason, expected_reason, "{tag} embedded");
                    assert_eq!(
                        embedded.next_action, expected_action,
                        "{tag} embedded action"
                    );
                    assert_eq!(
                        *next_action_detail, embedded.next_action_detail,
                        "{tag} event/embedded detail"
                    );
                }
                AgentEventKind::RunCancelled {
                    stop_reason,
                    failure_category,
                    next_action,
                    ..
                } => {
                    assert_eq!(*failure_category, expected_category, "{tag} event category");
                    assert_eq!(expected_reason, StopReason::Cancelled, "{tag}");
                    assert_eq!(*stop_reason, StopReason::Cancelled, "{tag} event");
                    assert_eq!(*next_action, NextAction::Inspect, "{tag} event action");
                }
                other => panic!("{tag}: expected a terminal event, got {other:?}"),
            }
            let _ = std::fs::remove_dir_all(&root);
        }
    }

    #[test]
    fn stop_reason_decides_auto_resume_before_the_text() {
        // ADR-061: the typed reason outranks retryable-looking
        // text — a review rejection naming an HTTP 500 is not a
        // transport failure, and an upstream exhaustion retries
        // even when its wording matches nothing.
        assert!(should_auto_resume_with_stop_reason(
            Some("aborted: Vibe Router chat completion failed (tried a): connect: refused"),
            Some("error"),
            StopReason::UpstreamUnavailable,
        ));
        assert!(!should_auto_resume_with_stop_reason(
            Some(
                "completion review still incomplete — still missing: handle HTTP 500 from the API"
            ),
            Some("error"),
            StopReason::ReviewRejected,
        ));
        assert!(!should_auto_resume_with_stop_reason(
            Some("code completion refused on every candidate (tried a, b)"),
            Some("error"),
            StopReason::RefusalExhausted,
        ));
        // ADR-070: an unparseable death is never auto-retried —
        // the same model re-asked the same prompt garbles the
        // same way — even when the unparseable reply's first line
        // carries a retryable-looking substring.
        assert!(!should_auto_resume_with_stop_reason(
            Some("aborted: code returned no parseable JSON: HTTP 500 handling in src/count.rs {{{"),
            Some("error"),
            StopReason::UnparseableOutput,
        ));
        // The kind gate still wins: a pre-flight router failure
        // is upstream-flavoured but not resumable.
        assert!(!should_auto_resume_with_stop_reason(
            Some("Vibe Router did not answer GET /v1/models"),
            Some("router_unreachable"),
            StopReason::UpstreamUnavailable,
        ));
        // `other` keeps the ADR-038 text behaviour for old
        // records and unclassified aborts.
        assert!(should_auto_resume_with_stop_reason(
            Some("read: timed out"),
            Some("error"),
            StopReason::Other,
        ));
    }

    #[test]
    fn old_result_json_without_stop_reason_parses_as_other() {
        // ADR-061 additive field: a result serialized before it
        // existed still parses, reading as `other` with no
        // budget kind — never an invented classification.
        let old = serde_json::json!({
            "status": "error",
            "mode": "code",
            "run_id": "run-old",
            "models_used": {},
            "steps": 1,
            "patches": 0,
            "verifications": 0,
            "judge_rejections": 0,
            "cost_micros": 0,
            "duration_ms": 5,
            "files_touched": [],
            "error": "aborted: something",
            "error_kind": "error",
            "escalate_tournament": false
        });
        let parsed: AgentRunResult = serde_json::from_value(old).unwrap();
        assert_eq!(parsed.stop_reason, StopReason::Other);
        assert_eq!(parsed.budget_kind, None);
    }
}
