//! Plan/step protocol for an external Boss (ADR-026).
//!
//! The one-shot `run` is for a caller that hands Assembly a task and
//! waits. A plan is for a caller that IS the Boss: it supplies an
//! ordered list of steps (each a role + a task) and Assembly executes
//! them one by one, emitting a plan event and a per-step result after
//! each step, so the caller can adapt between steps.
//!
//! A step whose role is external does NOT fail the plan: the plan
//! pauses in `AwaitingCaller`, reports the step as `needs_caller`, and
//! waits for the caller to perform it and submit the outcome with
//! `submit_plan_step_outcome`. A plan is persisted in the run registry
//! (`.ai/agent_runs/<plan-id>.plan.json`, events in
//! `<plan-id>.events.jsonl`) so it survives across CLI/MCP calls and
//! across process restarts. A plan holds the plan lock only while a
//! `run_plan`/`submit`/`cancel` call is executing it, and the
//! workspace run lock only while a model step executes (each step is
//! its own run, with its own run id and record).

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::str::FromStr;

use serde::{Deserialize, Serialize};
use va_core::agent_errors::AgentError;
use va_core::agent_roles::{AgentRoles, RoleModel, EXTERNAL_MODEL};
use va_core::knowledge::Role;
use va_core::modes::ExecutionMode;

use crate::agent_events::{AgentEvent, AgentEventKind, EventSink};
use crate::agent_run::{
    merge_roles, preview_agent_run, run_agent_task_with_sink, AgentRunPreview, AgentRunRequest,
};
use crate::agent_runs::{
    acquire_plan_lock, append_event, now_ms, read_registry_file, refuse_symlinked_registry_dirs,
    runs_dir, RegistryReadError, RUN_RECORD_MAX_BYTES,
};
use crate::session::Session;

/// Maximum steps in one plan. A plan is a Boss's work breakdown, not a
/// batch queue: 50 keeps a plan reviewable and a retry bounded.
pub const MAX_PLAN_STEPS: usize = 50;

/// One step as the caller supplies it (plan file or MCP `steps` array).
/// Unknown fields are rejected: a silently ignored key is a step the
/// caller thought it had specified.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PlanStepInput {
    /// Caller-chosen id; generated (`step-<n>`) when absent. Ids must
    /// be unique within the plan.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    /// Role that performs the step (`boss` | `code` | `debug` |
    /// `judge` | `agent` | `chat`).
    pub role: String,
    /// The step's task, as the one-shot `run` takes a task.
    pub task: String,
    /// Execution mode for a model step (`code` | `web` | `chat` |
    /// `debug`). Absent means "derive from the role" (chat -> Chat,
    /// debug -> Debug, everything else -> Code).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mode: Option<String>,
}

/// The plan file format: an object with a single `steps` array.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PlanFileInput {
    pub steps: Vec<PlanStepInput>,
}

/// A step's state inside a persisted plan.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PlanStepStatus {
    Pending,
    Done,
    Failed,
    Skipped,
    NeedsCaller,
}

/// A plan's state.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PlanStatus {
    Pending,
    Running,
    AwaitingCaller,
    Done,
    Failed,
    Cancelled,
}

/// The outcome a caller submits for a needs-caller step.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PlanStepOutcome {
    /// `ok` (default) or `failed`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub status: Option<String>,
    /// One line saying what the caller did.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub summary: Option<String>,
    /// Files the caller touched while performing the step.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub files_touched: Vec<String>,
    /// What the step cost the caller, in micro-dollars, when known.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cost_micros: Option<u64>,
}

/// One step inside a persisted plan.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PlanStepRecord {
    pub id: String,
    pub role: String,
    pub task: String,
    /// The mode the step ran (or will run) with, as a string.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mode: Option<String>,
    pub status: PlanStepStatus,
    /// The step run's id, for model steps.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub run_id: Option<String>,
    #[serde(default)]
    pub cost_micros: u64,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub files_touched: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error_kind: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub outcome_summary: Option<String>,
}

/// A persisted plan.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PlanRecord {
    pub plan_id: String,
    pub status: PlanStatus,
    pub steps: Vec<PlanStepRecord>,
    pub created_at_ms: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub finished_at_ms: Option<u64>,
    #[serde(default)]
    pub total_cost_micros: u64,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub files_touched: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error_kind: Option<String>,
}

/// One step's result, as a plan execution returns it.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PlanStepResult {
    pub step_id: String,
    pub role: String,
    pub status: PlanStepStatus,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub run_id: Option<String>,
    #[serde(default)]
    pub cost_micros: u64,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub files_touched: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error_kind: Option<String>,
}

/// The result of running (or submitting a step to, or previewing) a plan.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PlanRunResult {
    pub plan_id: String,
    pub status: PlanStatus,
    pub steps: Vec<PlanStepResult>,
    pub total_cost_micros: u64,
    pub files_touched: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error_kind: Option<String>,
}

/// A dry-run preview of one plan step.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PlanStepPreview {
    pub step_id: String,
    pub role: String,
    pub task: String,
    pub mode: String,
    /// True when the step's role is external: the caller performs it,
    /// so there is no model preview — `preview` is `None`.
    pub needs_caller: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub preview: Option<AgentRunPreview>,
}

/// The one derivation every surface reads a plan's next move
/// from (ADR-158, mirroring ADR-151 for runs): cold-drive
/// found plan-create/status/cancel/run results carried no
/// `next_action`, so an external Boss had to guess the exact
/// next command from help text. `needs_caller_step` names the
/// step awaiting the caller's outcome when the plan is
/// `AwaitingCaller`.
pub fn derive_plan_next_action(
    plan_id: &str,
    status: PlanStatus,
    needs_caller_step: Option<&str>,
) -> (&'static str, String) {
    match status {
        PlanStatus::Pending => (
            "run_plan",
            format!(
                "plan created, nothing executed yet — vibe-assembly-agent plan-run {plan_id} (or MCP vibe_assembly_plan action=run plan_id={plan_id}); plan-run --only-next executes one step then pauses"
            ),
        ),
        PlanStatus::Running => (
            "wait",
            format!(
                "plan is executing — vibe-assembly-agent plan-status {plan_id} to watch it; do not run it twice"
            ),
        ),
        PlanStatus::AwaitingCaller => (
            "submit_step",
            format!(
                "step {} needs the caller: perform it, then vibe-assembly-agent plan-step {plan_id} --status ok --summary \"<what you did>\" (or MCP vibe_assembly_plan action=step), then plan-run {plan_id} to continue",
                needs_caller_step.unwrap_or("<unknown>")
            ),
        ),
        PlanStatus::Done => (
            "none",
            "plan complete — every step done; nothing to run".to_string(),
        ),
        PlanStatus::Failed => (
            "inspect",
            format!(
                "plan failed — vibe-assembly-agent plan-status {plan_id} names the failed step and its error; fix the cause, then create a new plan for the remaining work"
            ),
        ),
        PlanStatus::Cancelled => (
            "none",
            "plan cancelled — remaining steps are skipped; create a new plan to redo the work"
                .to_string(),
        ),
    }
}

impl PlanRecord {
    /// `(next_action, detail)` for this plan (ADR-158).
    pub fn next_action(&self) -> (&'static str, String) {
        let needs = self
            .steps
            .iter()
            .find(|s| s.status == PlanStepStatus::NeedsCaller)
            .map(|s| s.id.as_str());
        derive_plan_next_action(&self.plan_id, self.status, needs)
    }
}

impl PlanRunResult {
    /// `(next_action, detail)` for this result (ADR-158).
    pub fn next_action(&self) -> (&'static str, String) {
        let needs = self
            .steps
            .iter()
            .find(|s| s.status == PlanStepStatus::NeedsCaller)
            .map(|s| s.step_id.as_str());
        derive_plan_next_action(&self.plan_id, self.status, needs)
    }
}

fn plan_path(root: &Path, plan_id: &str) -> PathBuf {
    runs_dir(root).join(format!("{plan_id}.plan.json"))
}

fn save_plan(root: &Path, plan: &PlanRecord) -> Result<(), AgentError> {
    // The plan id is a file stem (ADR-179/182): never let a
    // record write outside the registry, even from inside.
    if !crate::agent_runs::valid_run_id(&plan.plan_id) {
        return Err(AgentError::new(
            "plan_unwritable",
            format!("invalid plan id `{}`", plan.plan_id),
            "plan ids are generated by `agent plan-create` (plan-<hex>)",
        ));
    }
    refuse_symlinked_registry_dirs(root, None).map_err(|reason| {
        AgentError::new(
            "plan_unwritable",
            reason,
            "check the workspace .ai directory is a real directory",
        )
    })?;
    let dir = runs_dir(root);
    if let Err(e) = std::fs::create_dir_all(&dir) {
        return Err(AgentError::new(
            "plan_unwritable",
            format!("cannot create the run registry: {e}"),
            "check the workspace .ai directory is writable",
        ));
    }
    refuse_symlinked_registry_dirs(root, None).map_err(|reason| {
        AgentError::new(
            "plan_unwritable",
            reason,
            "check the workspace .ai directory is a real directory",
        )
    })?;
    let text = serde_json::to_string_pretty(plan).map_err(|e| {
        AgentError::new(
            "plan_unwritable",
            format!("cannot serialize the plan: {e}"),
            "this is an Assembly bug, not a plan problem — report it with the plan file",
        )
    })?;
    // Atomic like the run record (ADR-182): a crash mid-write
    // must not truncate the only copy of the plan state.
    va_core::runtime::AtomicStateSync::write_atomic(
        &plan_path(root, &plan.plan_id),
        text.as_bytes(),
    )
    .map_err(|e| {
        AgentError::new(
            "plan_unwritable",
            format!("cannot write the plan: {e}"),
            "check the workspace .ai directory is writable",
        )
    })
}

/// Load a plan by id. The id is validated as a file stem: anything
/// containing a path separator is rejected rather than read.
pub fn load_plan(root: &Path, plan_id: &str) -> Result<PlanRecord, AgentError> {
    if !crate::agent_runs::valid_run_id(plan_id) {
        return Err(AgentError::new(
            "plan_not_found",
            format!("no plan `{plan_id}`"),
            "pass the plan id from `agent plan-create` (plan-<hex>)",
        ));
    }
    // ADR-211: bounded regular-file read like run records; a
    // refused file is unreadable, never silently not-found.
    let text = match read_registry_file(
        root,
        &plan_path(root, plan_id),
        RUN_RECORD_MAX_BYTES,
        "plan",
    ) {
        Ok(text) => text,
        Err(RegistryReadError::Missing) => {
            return Err(AgentError::new(
                "plan_not_found",
                format!("no plan `{plan_id}`"),
                "pass the plan id from `agent plan-create` (plan-<hex>)",
            ))
        }
        Err(RegistryReadError::Refused(reason)) => {
            return Err(AgentError::new(
                "plan_unreadable",
                reason,
                "check the workspace .ai directory is a real directory holding regular files",
            ))
        }
    };
    // ADR-256: a repeated unknown field is dropped silently
    // by the derive, so the record states a field no reader
    // can resolve; refuse the ambiguity like a corrupt plan.
    if serde_json::from_str::<serde_json::Value>(&text).is_ok()
        && crate::envelope::has_duplicate_keys(&text)
    {
        return Err(AgentError::new(
            "plan_unreadable",
            format!("plan `{plan_id}` carries duplicate object keys"),
            "the plan file was edited by hand — delete it and create a new plan",
        ));
    }
    let plan: PlanRecord = serde_json::from_str(&text).map_err(|e| {
        AgentError::new(
            "plan_unreadable",
            format!("plan `{plan_id}` is corrupt: {e}"),
            "the plan file was edited by hand or truncated — delete it and create a new plan",
        )
    })?;
    // Identity, like run records (ADR-182): a plan file
    // naming another plan must not execute or overwrite
    // that other plan under this id's lock.
    // A persisted plan over the create-time step cap was
    // crafted, not created (ADR-211): executing it would run
    // steps no caller was ever allowed to submit.
    if plan.steps.len() > MAX_PLAN_STEPS {
        return Err(AgentError::new(
            "plan_unreadable",
            format!(
                "plan `{plan_id}` carries {} steps, over the {MAX_PLAN_STEPS}-step cap; refusing",
                plan.steps.len()
            ),
            "the plan file was edited by hand — delete it and create a new plan",
        ));
    }
    if plan.plan_id != plan_id {
        return Err(AgentError::new(
            "plan_unreadable",
            format!(
                "plan file {plan_id}.plan.json carries plan_id {}; \
                 the plan is corrupt or was renamed by hand",
                plan.plan_id
            ),
            "the plan file was edited by hand or truncated — delete it and create a new plan",
        ));
    }
    Ok(plan)
}

fn new_plan_id(root: &Path) -> String {
    // Time + pid folded to 64 bits, retried on collision: plan ids
    // must be unique within the registry.
    for attempt in 0..100u64 {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(0);
        let mut x = nanos
            .wrapping_add((std::process::id() as u64) << 32)
            .wrapping_add(attempt.wrapping_mul(0x9e37_79b9_7f4a_7c15));
        x ^= x >> 29;
        x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
        x ^= x >> 32;
        let id = format!("plan-{x:016x}");
        if !plan_path(root, &id).exists() {
            return id;
        }
    }
    // Practically unreachable (100 collisions in a row); fall back to
    // the timestamp so the caller still gets a usable id.
    format!("plan-{:016x}", now_ms())
}

/// Validate a parsed step list into plan records (fail-closed).
/// Unknown roles, empty tasks, unknown modes, duplicate ids, and an
/// empty or oversized plan are all rejected with structured errors.
pub fn parse_plan_steps(inputs: Vec<PlanStepInput>) -> Result<Vec<PlanStepRecord>, AgentError> {
    if inputs.is_empty() {
        return Err(AgentError::new(
            "empty_plan",
            "a plan needs at least one step",
            "add a step with a role and a task",
        ));
    }
    if inputs.len() > MAX_PLAN_STEPS {
        return Err(AgentError::new(
            "plan_too_large",
            format!(
                "a plan has at most {MAX_PLAN_STEPS} steps, got {}",
                inputs.len()
            ),
            "split the plan into smaller plans, or run the extra steps as separate one-shot runs",
        ));
    }
    let mut steps: Vec<PlanStepRecord> = Vec::with_capacity(inputs.len());
    for (i, input) in inputs.into_iter().enumerate() {
        // Finder is a role-map role, not a plan step: a finder
        // step used to parse and then run a full code-mode run
        // under the finder label, which is not the search-only
        // semantics the name promises (ADR-193). The documented
        // six are the contract on every surface.
        let role = match Role::parse(&input.role) {
            Some(
                role @ (Role::Boss
                | Role::Code
                | Role::Debug
                | Role::Judge
                | Role::Agent
                | Role::Chat),
            ) => role,
            _ => {
                return Err(AgentError::new(
                    "unknown_role",
                    format!(
                        "step {}: unknown role `{}` (expected boss|code|debug|judge|agent|chat)",
                        i + 1,
                        input.role
                    ),
                    "use one of boss, code, debug, judge, agent, chat",
                ));
            }
        };
        if input.task.trim().is_empty() {
            return Err(AgentError::new(
                "empty_step_task",
                format!("step {} has an empty task", i + 1),
                "give every step a non-empty task",
            ));
        }
        let mode = match &input.mode {
            Some(m) => match ExecutionMode::from_str(m) {
                Ok(parsed) => Some(parsed.as_str().to_string()),
                Err(e) => {
                    return Err(AgentError::new(
                        "unknown_mode",
                        format!("step {}: {e}", i + 1),
                        "use one of code, web, chat, debug for a step mode",
                    ));
                }
            },
            None => None,
        };
        let id = match input.id {
            Some(id) if !id.trim().is_empty() => id.trim().to_string(),
            _ => format!("step-{}", i + 1),
        };
        if steps.iter().any(|s| s.id == id) {
            return Err(AgentError::new(
                "duplicate_step_id",
                format!("step id `{id}` appears twice in the plan"),
                "give every step a unique id, or leave ids out to have them generated",
            ));
        }
        steps.push(PlanStepRecord {
            id,
            role: role.as_str().to_string(),
            task: input.task,
            mode,
            status: PlanStepStatus::Pending,
            run_id: None,
            cost_micros: 0,
            files_touched: Vec::new(),
            error: None,
            error_kind: None,
            outcome_summary: None,
        });
    }
    Ok(steps)
}

/// Parse a plan file's JSON value into validated step records.
pub fn parse_plan_file(value: &serde_json::Value) -> Result<Vec<PlanStepRecord>, AgentError> {
    let file: PlanFileInput = serde_json::from_value(value.clone()).map_err(|e| {
        AgentError::new(
            "invalid_plan",
            format!("the plan file is not a valid plan (expected {{\"steps\": [...]}}): {e}"),
            "write the plan as {\"steps\": [{\"role\": \"code\", \"task\": \"...\"}]} — see `agent plan-create --help`",
        )
    })?;
    parse_plan_steps(file.steps)
}

/// Create and persist a plan from validated steps. The plan starts
/// `Pending`; nothing executes until `run_plan`.
pub fn create_plan(root: &Path, steps: Vec<PlanStepRecord>) -> Result<PlanRecord, AgentError> {
    let plan = PlanRecord {
        plan_id: new_plan_id(root),
        status: PlanStatus::Pending,
        steps,
        created_at_ms: now_ms(),
        finished_at_ms: None,
        total_cost_micros: 0,
        files_touched: Vec::new(),
        error: None,
        error_kind: None,
    };
    save_plan(root, &plan)?;
    Ok(plan)
}

fn step_result(step: &PlanStepRecord) -> PlanStepResult {
    PlanStepResult {
        step_id: step.id.clone(),
        role: step.role.clone(),
        status: step.status,
        run_id: step.run_id.clone(),
        cost_micros: step.cost_micros,
        files_touched: step.files_touched.clone(),
        error: step.error.clone(),
        error_kind: step.error_kind.clone(),
    }
}

fn plan_result(plan: &PlanRecord) -> PlanRunResult {
    PlanRunResult {
        plan_id: plan.plan_id.clone(),
        status: plan.status,
        steps: plan.steps.iter().map(step_result).collect(),
        total_cost_micros: plan.total_cost_micros,
        files_touched: plan.files_touched.clone(),
        error: plan.error.clone(),
        error_kind: plan.error_kind.clone(),
    }
}

fn emit(root: &Path, plan_id: &str, step: u32, kind: AgentEventKind) {
    append_event(
        root,
        plan_id,
        &AgentEvent::new(plan_id, step, now_ms(), kind),
    );
}

/// The mode a step runs with: the step's explicit mode wins, otherwise
/// the role derives it (chat -> Chat, debug -> Debug, else Code).
fn mode_for_step(step: &PlanStepRecord) -> ExecutionMode {
    if let Some(mode) = &step.mode {
        ExecutionMode::from_str(mode).unwrap_or(ExecutionMode::Code)
    } else {
        match step.role.as_str() {
            "chat" => ExecutionMode::Chat,
            "debug" => ExecutionMode::Debug,
            _ => ExecutionMode::Code,
        }
    }
}

/// Whether the merged roles say this role is external (the caller
/// performs it). A per-call override of `external` wins over the map,
/// exactly as a run resolves it.
fn role_is_external(
    roles: &AgentRoles,
    overrides: &BTreeMap<String, RoleModel>,
    role: &str,
) -> bool {
    if let Some(entry) = overrides.get(role) {
        return entry.model.trim() == EXTERNAL_MODEL;
    }
    roles
        .roles
        .get(role)
        .map(|e| e.is_external())
        .unwrap_or(false)
}

/// Run a plan step by step. `base` carries the run-wide settings the
/// model steps inherit (role overrides, limits, offline mock, per-call
/// credentials, wait budget); each model step is its own run with its
/// own run id. `only_next` executes exactly one step and returns.
/// Plan events are forwarded to `caller_sink` (the sub-runs' own
/// events stay in their run logs).
///
/// A `Failed` plan retries from the first step that is not `Done`
/// (the failed step re-runs). A plan in `AwaitingCaller` refuses:
/// submit the step outcome first. A `Done` or `Cancelled` plan
/// refuses: create a new plan.
pub fn run_plan(
    root: &Path,
    plan_id: &str,
    base: &AgentRunRequest,
    only_next: bool,
    caller_sink: Option<EventSink>,
) -> Result<PlanRunResult, AgentError> {
    let _guard = acquire_plan_lock(root, plan_id)?;
    let mut plan = load_plan(root, plan_id)?;
    match plan.status {
        PlanStatus::Done | PlanStatus::Cancelled => {
            return Err(AgentError::new(
                "plan_terminal",
                format!(
                    "plan `{plan_id}` is already {:?}; it cannot run again",
                    plan.status
                ),
                "create a new plan for further work",
            ));
        }
        PlanStatus::AwaitingCaller => {
            return Err(AgentError::new(
                "plan_awaiting_caller",
                format!("plan `{plan_id}` is waiting for the caller to perform a step"),
                "submit the step outcome with `agent plan-step` first",
            ));
        }
        _ => {}
    }
    // The role map is resolved once per run_plan call, so an operator
    // edit between calls takes effect for the remaining steps.
    let roles = merge_roles(root, base)?;
    let mut sink = caller_sink;
    let mut emit_sink = |event: &AgentEvent, session: &Session| {
        if let Some(s) = sink.as_mut() {
            s(event, session);
        }
    };
    // `PlanStarted` fires once per plan, on its first execution — a
    // continuation after a needs-caller pause or a retry after a
    // failure is not a fresh start.
    let started_fresh = plan
        .steps
        .iter()
        .all(|s| s.status == PlanStepStatus::Pending);
    plan.status = PlanStatus::Running;
    plan.error = None;
    plan.error_kind = None;
    save_plan(root, &plan)?;
    if started_fresh {
        let event = AgentEvent::new(
            plan_id,
            0,
            now_ms(),
            AgentEventKind::PlanStarted {
                plan_id: plan_id.to_string(),
                steps: plan.steps.len() as u32,
            },
        );
        emit(root, plan_id, 0, event.kind.clone());
        emit_sink(&event, &Session::new());
    }
    let mut idx = 0usize;
    while idx < plan.steps.len() {
        let step = &plan.steps[idx];
        if step.status == PlanStepStatus::Done || step.status == PlanStepStatus::Skipped {
            idx += 1;
            continue;
        }
        let step_no = (idx + 1) as u32;
        let step_id = step.id.clone();
        let step_role = step.role.clone();
        let step_task = step.task.clone();
        let started = AgentEvent::new(
            plan_id,
            step_no,
            now_ms(),
            AgentEventKind::PlanStepStarted {
                step_id: step_id.clone(),
                role: step_role.clone(),
            },
        );
        emit(root, plan_id, step_no, started.kind.clone());
        emit_sink(&started, &Session::new());
        if role_is_external(&roles, &base.role_overrides, &step_role) {
            // The caller performs this step: pause, do not fail.
            plan.steps[idx].status = PlanStepStatus::NeedsCaller;
            plan.status = PlanStatus::AwaitingCaller;
            save_plan(root, &plan)?;
            let event = AgentEvent::new(
                plan_id,
                step_no,
                now_ms(),
                AgentEventKind::PlanStepNeedsCaller {
                    step_id: step_id.clone(),
                    role: step_role.clone(),
                    task: step_task.clone(),
                },
            );
            emit(root, plan_id, step_no, event.kind.clone());
            emit_sink(&event, &Session::new());
            return Ok(plan_result(&plan));
        }
        let sub = AgentRunRequest {
            task: step_task,
            mode: mode_for_step(&plan.steps[idx]),
            role_overrides: base.role_overrides.clone(),
            max_steps: base.max_steps,
            run_timeout_ms: base.run_timeout_ms,
            max_cost_micros: base.max_cost_micros,
            max_tokens: base.max_tokens,
            call_timeout_ms: base.call_timeout_ms,
            offline_mock: base.offline_mock,
            effort: base.effort,
            run_id: None,
            router_auth: base.router_auth.clone(),
            wait_ms: base.wait_ms,
        };
        // Sub-runs get no sink: their events live in their own run
        // logs; the plan stream carries plan-level events only.
        let result = run_agent_task_with_sink(root, sub, None);
        {
            let step = &mut plan.steps[idx];
            step.run_id = Some(result.run_id.clone());
            step.cost_micros = result.cost_micros;
            step.files_touched = result.files_touched.clone();
        }
        // ADR-187: caller-reported step costs are u64s from
        // outside; saturate instead of overflow-panicking.
        plan.total_cost_micros = plan
            .steps
            .iter()
            .fold(0u64, |acc, s| acc.saturating_add(s.cost_micros));
        for f in &result.files_touched {
            if !plan.files_touched.contains(f) {
                plan.files_touched.push(f.clone());
            }
        }
        if result.status == "ok" {
            plan.steps[idx].status = PlanStepStatus::Done;
            plan.steps[idx].error = None;
            plan.steps[idx].error_kind = None;
            save_plan(root, &plan)?;
            let event = AgentEvent::new(
                plan_id,
                step_no,
                now_ms(),
                AgentEventKind::PlanStepFinished {
                    step_id: step_id.clone(),
                    role: step_role.clone(),
                    status: "done".to_string(),
                    run_id: Some(result.run_id.clone()),
                    cost_micros: result.cost_micros,
                },
            );
            emit(root, plan_id, step_no, event.kind.clone());
            emit_sink(&event, &Session::new());
        } else {
            plan.steps[idx].status = PlanStepStatus::Failed;
            plan.steps[idx].error = result.error.clone();
            plan.steps[idx].error_kind = result.error_kind.clone();
            plan.status = PlanStatus::Failed;
            plan.finished_at_ms = Some(now_ms());
            plan.error = result.error.clone();
            plan.error_kind = result.error_kind.clone();
            save_plan(root, &plan)?;
            let event = AgentEvent::new(
                plan_id,
                step_no,
                now_ms(),
                AgentEventKind::PlanStepFinished {
                    step_id: step_id.clone(),
                    role: step_role.clone(),
                    status: "failed".to_string(),
                    run_id: Some(result.run_id.clone()),
                    cost_micros: result.cost_micros,
                },
            );
            emit(root, plan_id, step_no, event.kind.clone());
            emit_sink(&event, &Session::new());
            let finished = AgentEvent::new(
                plan_id,
                step_no,
                now_ms(),
                AgentEventKind::PlanFinished {
                    status: "failed".to_string(),
                    steps_done: plan
                        .steps
                        .iter()
                        .filter(|s| s.status == PlanStepStatus::Done)
                        .count() as u32,
                    cost_micros: plan.total_cost_micros,
                    files_touched: plan.files_touched.clone(),
                },
            );
            emit(root, plan_id, step_no, finished.kind.clone());
            emit_sink(&finished, &Session::new());
            return Ok(plan_result(&plan));
        }
        if only_next {
            // Pause between steps: back to Pending so the next
            // `run_plan` call continues from the next step.
            if plan.steps.iter().all(|s| s.status == PlanStepStatus::Done) {
                plan.status = PlanStatus::Done;
                plan.finished_at_ms = Some(now_ms());
                save_plan(root, &plan)?;
                let finished = AgentEvent::new(
                    plan_id,
                    step_no,
                    now_ms(),
                    AgentEventKind::PlanFinished {
                        status: "done".to_string(),
                        steps_done: plan.steps.len() as u32,
                        cost_micros: plan.total_cost_micros,
                        files_touched: plan.files_touched.clone(),
                    },
                );
                emit(root, plan_id, step_no, finished.kind.clone());
                emit_sink(&finished, &Session::new());
            } else {
                plan.status = PlanStatus::Pending;
                save_plan(root, &plan)?;
            }
            return Ok(plan_result(&plan));
        }
        idx += 1;
    }
    plan.status = PlanStatus::Done;
    plan.finished_at_ms = Some(now_ms());
    save_plan(root, &plan)?;
    let finished = AgentEvent::new(
        plan_id,
        plan.steps.len() as u32,
        now_ms(),
        AgentEventKind::PlanFinished {
            status: "done".to_string(),
            steps_done: plan.steps.len() as u32,
            cost_micros: plan.total_cost_micros,
            files_touched: plan.files_touched.clone(),
        },
    );
    emit(
        root,
        plan_id,
        plan.steps.len() as u32,
        finished.kind.clone(),
    );
    emit_sink(&finished, &Session::new());
    Ok(plan_result(&plan))
}

/// Submit the caller's outcome for the plan's current needs-caller
/// step. The step becomes `Done` (or `Failed` when the caller reports
/// failure); the plan returns to `Pending` (a failed step fails the
/// plan instead). The caller then runs `run_plan` to continue.
pub fn submit_plan_step_outcome(
    root: &Path,
    plan_id: &str,
    outcome: PlanStepOutcome,
) -> Result<PlanRunResult, AgentError> {
    let _guard = acquire_plan_lock(root, plan_id)?;
    let mut plan = load_plan(root, plan_id)?;
    if plan.status != PlanStatus::AwaitingCaller {
        return Err(AgentError::new(
            "plan_not_awaiting_caller",
            format!(
                "plan `{plan_id}` is not waiting for the caller (status {:?})",
                plan.status
            ),
            "run the plan first — a step must report needs-caller before an outcome can be submitted",
        ));
    }
    let Some(idx) = plan
        .steps
        .iter()
        .position(|s| s.status == PlanStepStatus::NeedsCaller)
    else {
        return Err(AgentError::new(
            "plan_not_awaiting_caller",
            format!("plan `{plan_id}` is awaiting the caller but no step needs one"),
            "this is an Assembly bug, not a plan problem — report it with the plan file",
        ));
    };
    let status = outcome.status.as_deref().unwrap_or("ok");
    if status != "ok" && status != "failed" {
        return Err(AgentError::new(
            "invalid_outcome",
            format!("outcome status must be `ok` or `failed`, got `{status}`"),
            "submit status ok when the caller performed the step, failed when it could not",
        ));
    }
    let step_no = (idx + 1) as u32;
    let step_id = plan.steps[idx].id.clone();
    let step = &mut plan.steps[idx];
    step.cost_micros = outcome.cost_micros.unwrap_or(0);
    step.files_touched = outcome.files_touched.clone();
    step.outcome_summary = outcome.summary.clone();
    if status == "failed" {
        step.status = PlanStepStatus::Failed;
        step.error = outcome.summary.clone();
        step.error_kind = Some("caller_step_failed".to_string());
        plan.status = PlanStatus::Failed;
        plan.finished_at_ms = Some(now_ms());
        plan.error = outcome.summary.clone();
        plan.error_kind = Some("caller_step_failed".to_string());
    } else {
        step.status = PlanStepStatus::Done;
        plan.status = PlanStatus::Pending;
    }
    // ADR-187: caller-reported step costs are u64s from
    // outside; saturate instead of overflow-panicking.
    plan.total_cost_micros = plan
        .steps
        .iter()
        .fold(0u64, |acc, s| acc.saturating_add(s.cost_micros));
    for f in &outcome.files_touched {
        if !plan.files_touched.contains(f) {
            plan.files_touched.push(f.clone());
        }
    }
    save_plan(root, &plan)?;
    let event = AgentEvent::new(
        plan_id,
        step_no,
        now_ms(),
        AgentEventKind::PlanStepOutcome {
            step_id,
            status: status.to_string(),
            summary: outcome.summary,
        },
    );
    emit(root, plan_id, step_no, event.kind.clone());
    if status == "failed" {
        let finished = AgentEvent::new(
            plan_id,
            step_no,
            now_ms(),
            AgentEventKind::PlanFinished {
                status: "failed".to_string(),
                steps_done: plan
                    .steps
                    .iter()
                    .filter(|s| s.status == PlanStepStatus::Done)
                    .count() as u32,
                cost_micros: plan.total_cost_micros,
                files_touched: plan.files_touched.clone(),
            },
        );
        emit(root, plan_id, step_no, finished.kind.clone());
    }
    Ok(plan_result(&plan))
}

/// Cancel a plan. Remaining `Pending` (and `NeedsCaller`) steps become
/// `Skipped`; finished steps stay as they are. A terminal plan
/// refuses.
pub fn cancel_plan(root: &Path, plan_id: &str, reason: &str) -> Result<PlanRecord, AgentError> {
    let _guard = acquire_plan_lock(root, plan_id)?;
    let mut plan = load_plan(root, plan_id)?;
    match plan.status {
        PlanStatus::Done | PlanStatus::Failed | PlanStatus::Cancelled => {
            return Err(AgentError::new(
                "plan_terminal",
                format!(
                    "plan `{plan_id}` is already {:?}; it cannot be cancelled",
                    plan.status
                ),
                "create a new plan for further work",
            ));
        }
        _ => {}
    }
    for step in plan.steps.iter_mut() {
        if step.status == PlanStepStatus::Pending || step.status == PlanStepStatus::NeedsCaller {
            step.status = PlanStepStatus::Skipped;
        }
    }
    plan.status = PlanStatus::Cancelled;
    plan.finished_at_ms = Some(now_ms());
    save_plan(root, &plan)?;
    let event = AgentEvent::new(
        plan_id,
        plan.steps.len() as u32,
        now_ms(),
        AgentEventKind::PlanCancelled {
            reason: reason.to_string(),
        },
    );
    emit(root, plan_id, plan.steps.len() as u32, event.kind.clone());
    Ok(plan)
}

/// Dry-run preview of a plan's steps: one preview per step, in order.
/// External steps preview as needs-caller (no model preview). No
/// files are written and no model is called.
pub fn preview_plan_steps(
    root: &Path,
    steps: &[PlanStepRecord],
    base: &AgentRunRequest,
) -> Result<Vec<PlanStepPreview>, AgentError> {
    let roles = merge_roles(root, base)?;
    let mut out: Vec<PlanStepPreview> = Vec::with_capacity(steps.len());
    for step in steps {
        let mode = mode_for_step(step);
        if role_is_external(&roles, &base.role_overrides, &step.role) {
            out.push(PlanStepPreview {
                step_id: step.id.clone(),
                role: step.role.clone(),
                task: step.task.clone(),
                mode: mode.as_str().to_string(),
                needs_caller: true,
                preview: None,
            });
            continue;
        }
        let sub = AgentRunRequest {
            task: step.task.clone(),
            mode,
            role_overrides: base.role_overrides.clone(),
            max_steps: base.max_steps,
            run_timeout_ms: base.run_timeout_ms,
            max_cost_micros: base.max_cost_micros,
            max_tokens: base.max_tokens,
            call_timeout_ms: base.call_timeout_ms,
            offline_mock: base.offline_mock,
            effort: base.effort,
            run_id: None,
            router_auth: base.router_auth.clone(),
            wait_ms: base.wait_ms,
        };
        let preview = preview_agent_run(root, &sub)?;
        out.push(PlanStepPreview {
            step_id: step.id.clone(),
            role: step.role.clone(),
            task: step.task.clone(),
            mode: mode.as_str().to_string(),
            needs_caller: false,
            preview: Some(preview),
        });
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::agent_runs::{acquire_run_lock, ENV_GUARD};
    use va_core::agent_roles::RoleModel;
    use va_core::modes::ReasoningEffort;

    #[test]
    fn plan_next_action_names_exact_next_command_per_status() {
        let (action, detail) = derive_plan_next_action("plan-x", PlanStatus::Pending, None);
        assert_eq!(action, "run_plan");
        assert!(detail.contains("plan-run plan-x"), "{detail}");
        let (action, detail) =
            derive_plan_next_action("plan-x", PlanStatus::AwaitingCaller, Some("step-2"));
        assert_eq!(action, "submit_step");
        assert!(detail.contains("step-2"), "{detail}");
        assert!(detail.contains("plan-step plan-x"), "{detail}");
        for status in [PlanStatus::Done, PlanStatus::Cancelled] {
            assert_eq!(derive_plan_next_action("plan-x", status, None).0, "none");
        }
        assert_eq!(
            derive_plan_next_action("plan-x", PlanStatus::Failed, None).0,
            "inspect"
        );
        assert_eq!(
            derive_plan_next_action("plan-x", PlanStatus::Running, None).0,
            "wait"
        );
    }

    fn temp_root() -> PathBuf {
        // A per-test counter: pid + milliseconds alone collide when
        // tests start in the same millisecond and share (then delete)
        // each other's workspace.
        static COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let n = COUNTER.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        let dir = std::env::temp_dir().join(format!(
            "va-agent-plan-test-{}-{}-{}",
            std::process::id(),
            now_ms(),
            n
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn step(role: &str, task: &str) -> PlanStepInput {
        PlanStepInput {
            id: None,
            role: role.to_string(),
            task: task.to_string(),
            mode: None,
        }
    }

    #[test]
    fn parse_rejects_unknown_role_empty_task_and_duplicate_ids() {
        let err = parse_plan_steps(vec![step("wizard", "do it")]).unwrap_err();
        assert_eq!(err.code, "unknown_role");
        let err = parse_plan_steps(vec![step("code", "   ")]).unwrap_err();
        assert_eq!(err.code, "empty_step_task");
        let err = parse_plan_steps(vec![]).unwrap_err();
        assert_eq!(err.code, "empty_plan");
        let mut a = step("code", "one");
        a.id = Some("s".to_string());
        let mut b = step("code", "two");
        b.id = Some("s".to_string());
        let err = parse_plan_steps(vec![a, b]).unwrap_err();
        assert_eq!(err.code, "duplicate_step_id");
        let mut bad_mode = step("code", "one");
        bad_mode.mode = Some("teleport".to_string());
        let err = parse_plan_steps(vec![bad_mode]).unwrap_err();
        assert_eq!(err.code, "unknown_mode");
        // ADR-193: finder is a role-map role, not a plan step;
        // it used to parse and run a full code-mode run.
        let err = parse_plan_steps(vec![step("finder", "search")]).unwrap_err();
        assert_eq!(err.code, "unknown_role");
        assert!(err.message.contains("step 1"), "{}", err.message);
    }

    #[test]
    fn parse_generates_ids_and_derives_roles() {
        let steps =
            parse_plan_steps(vec![step("boss", "plan it"), step("chat", "explain")]).unwrap();
        assert_eq!(steps[0].id, "step-1");
        assert_eq!(steps[1].id, "step-2");
        assert_eq!(steps[0].role, "boss");
    }

    #[test]
    fn parse_file_rejects_unknown_top_level_keys() {
        let value = serde_json::json!({"steps": [{"role": "code", "task": "x"}], "extra": 1});
        let err = parse_plan_file(&value).unwrap_err();
        assert_eq!(err.code, "invalid_plan");
        let value = serde_json::json!({"steps": [{"role": "code", "task": "x", "surprise": true}]});
        let err = parse_plan_file(&value).unwrap_err();
        assert_eq!(err.code, "invalid_plan");
    }

    #[test]
    fn plan_round_trips_through_the_registry() {
        let root = temp_root();
        let steps = parse_plan_steps(vec![step("code", "one"), step("chat", "two")]).unwrap();
        let plan = create_plan(&root, steps).unwrap();
        assert!(plan.plan_id.starts_with("plan-"));
        let loaded = load_plan(&root, &plan.plan_id).unwrap();
        assert_eq!(loaded.steps.len(), 2);
        assert_eq!(loaded.status, PlanStatus::Pending);
        std::fs::remove_dir_all(&root).ok();
    }

    #[test]
    fn load_rejects_path_traversal_ids() {
        let root = temp_root();
        assert_eq!(
            load_plan(&root, "../secret").unwrap_err().code,
            "plan_not_found"
        );
        std::fs::remove_dir_all(&root).ok();
    }

    #[test]
    fn load_rejects_a_plan_file_naming_another_plan() {
        // ADR-182: renamed plan files fail closed instead of
        // executing/overwriting the named plan.
        let root = temp_root();
        let steps = parse_plan_steps(vec![step("code", "one")]).unwrap();
        let plan = create_plan(&root, steps).unwrap();
        std::fs::copy(
            plan_path(&root, &plan.plan_id),
            plan_path(&root, "plan-other"),
        )
        .unwrap();
        let error = load_plan(&root, "plan-other").unwrap_err();
        assert_eq!(error.code, "plan_unreadable");
        assert!(error.message.contains(&plan.plan_id), "{}", error.message);
        std::fs::remove_dir_all(&root).ok();
    }

    #[test]
    fn cancel_skips_pending_steps_and_refuses_terminal_plans() {
        let root = temp_root();
        let steps = parse_plan_steps(vec![step("code", "one"), step("chat", "two")]).unwrap();
        let plan = create_plan(&root, steps).unwrap();
        let cancelled = cancel_plan(&root, &plan.plan_id, "no longer needed").unwrap();
        assert_eq!(cancelled.status, PlanStatus::Cancelled);
        assert!(cancelled
            .steps
            .iter()
            .all(|s| s.status == PlanStepStatus::Skipped));
        assert_eq!(
            cancel_plan(&root, &plan.plan_id, "again").unwrap_err().code,
            "plan_terminal"
        );
        std::fs::remove_dir_all(&root).ok();
    }

    #[test]
    fn submit_outcome_requires_awaiting_caller() {
        let root = temp_root();
        let steps = parse_plan_steps(vec![step("code", "one")]).unwrap();
        let plan = create_plan(&root, steps).unwrap();
        let err =
            submit_plan_step_outcome(&root, &plan.plan_id, PlanStepOutcome::default()).unwrap_err();
        assert_eq!(err.code, "plan_not_awaiting_caller");
        std::fs::remove_dir_all(&root).ok();
    }

    #[test]
    fn external_boss_step_pauses_the_plan_then_outcome_continues() {
        let _guard = ENV_GUARD.lock().unwrap_or_else(|e| e.into_inner());
        let root = temp_root();
        // Boss is external (the caller does it); code runs offline-mock.
        let mut overrides = BTreeMap::new();
        overrides.insert(
            "boss".to_string(),
            RoleModel {
                model: EXTERNAL_MODEL.to_string(),
                effort: ReasoningEffort::Auto,
                max_cost_micros: None,
                tools: None,
                fallbacks: Vec::new(),
                max_tokens: None,
                call_timeout_ms: None,
                tier: None,
                temperature_milli: None,
            },
        );
        let base = AgentRunRequest {
            task: String::new(),
            mode: ExecutionMode::Code,
            role_overrides: overrides,
            max_steps: None,
            run_timeout_ms: None,
            max_cost_micros: None,
            max_tokens: None,
            call_timeout_ms: None,
            offline_mock: true,
            effort: ReasoningEffort::Auto,
            run_id: None,
            router_auth: None,
            wait_ms: 0,
        };
        let steps = parse_plan_steps(vec![
            step("boss", "decide the approach"),
            step("chat", "summarize the approach"),
        ])
        .unwrap();
        let plan = create_plan(&root, steps).unwrap();
        let result = run_plan(&root, &plan.plan_id, &base, false, None).unwrap();
        assert_eq!(result.status, PlanStatus::AwaitingCaller);
        assert_eq!(result.steps[0].status, PlanStepStatus::NeedsCaller);
        // The caller performs the Boss step and submits the outcome.
        let outcome = PlanStepOutcome {
            status: Some("ok".to_string()),
            summary: Some("approach: minimal patch".to_string()),
            files_touched: vec!["plan.md".to_string()],
            cost_micros: Some(0),
        };
        let result = submit_plan_step_outcome(&root, &plan.plan_id, outcome).unwrap();
        assert_eq!(result.status, PlanStatus::Pending);
        assert_eq!(result.steps[0].status, PlanStepStatus::Done);
        assert!(result.files_touched.contains(&"plan.md".to_string()));
        // Continue: the chat step runs offline-mock to completion.
        let result = run_plan(&root, &plan.plan_id, &base, false, None).unwrap();
        assert_eq!(result.status, PlanStatus::Done);
        assert_eq!(result.steps[1].status, PlanStepStatus::Done);
        assert!(result.steps[1].run_id.is_some());
        std::fs::remove_dir_all(&root).ok();
    }

    #[test]
    fn only_next_executes_exactly_one_step_per_call() {
        let _guard = ENV_GUARD.lock().unwrap_or_else(|e| e.into_inner());
        let root = temp_root();
        let base = AgentRunRequest {
            task: String::new(),
            mode: ExecutionMode::Code,
            role_overrides: BTreeMap::new(),
            max_steps: None,
            run_timeout_ms: None,
            max_cost_micros: None,
            max_tokens: None,
            call_timeout_ms: None,
            offline_mock: true,
            effort: ReasoningEffort::Auto,
            run_id: None,
            router_auth: None,
            wait_ms: 0,
        };
        let steps = parse_plan_steps(vec![
            step("chat", "one"),
            step("chat", "two"),
            step("chat", "three"),
        ])
        .unwrap();
        let plan = create_plan(&root, steps).unwrap();
        let r1 = run_plan(&root, &plan.plan_id, &base, true, None).unwrap();
        assert_eq!(r1.status, PlanStatus::Pending);
        assert_eq!(r1.steps[0].status, PlanStepStatus::Done);
        assert_eq!(r1.steps[1].status, PlanStepStatus::Pending);
        let r2 = run_plan(&root, &plan.plan_id, &base, true, None).unwrap();
        assert_eq!(r2.steps[1].status, PlanStepStatus::Done);
        assert_eq!(r2.steps[2].status, PlanStepStatus::Pending);
        let r3 = run_plan(&root, &plan.plan_id, &base, true, None).unwrap();
        assert_eq!(r3.status, PlanStatus::Done);
        assert_eq!(r3.steps[2].status, PlanStepStatus::Done);
        std::fs::remove_dir_all(&root).ok();
    }

    #[test]
    fn preview_marks_external_steps_needs_caller_without_running() {
        let root = temp_root();
        let mut overrides = BTreeMap::new();
        overrides.insert(
            "boss".to_string(),
            RoleModel {
                model: EXTERNAL_MODEL.to_string(),
                effort: ReasoningEffort::Auto,
                max_cost_micros: None,
                tools: None,
                fallbacks: Vec::new(),
                max_tokens: None,
                call_timeout_ms: None,
                tier: None,
                temperature_milli: None,
            },
        );
        let base = AgentRunRequest {
            task: String::new(),
            mode: ExecutionMode::Code,
            role_overrides: overrides,
            max_steps: None,
            run_timeout_ms: None,
            max_cost_micros: None,
            max_tokens: None,
            call_timeout_ms: None,
            offline_mock: true,
            effort: ReasoningEffort::Auto,
            run_id: None,
            router_auth: None,
            wait_ms: 0,
        };
        let steps =
            parse_plan_steps(vec![step("boss", "decide"), step("chat", "explain")]).unwrap();
        let previews = preview_plan_steps(&root, &steps, &base).unwrap();
        assert_eq!(previews.len(), 2);
        assert!(previews[0].needs_caller);
        assert!(previews[0].preview.is_none());
        assert!(!previews[1].needs_caller);
        assert!(previews[1].preview.as_ref().unwrap().would_run);
        // Preview wrote nothing: no registry directory exists.
        assert!(!runs_dir(&root).exists());
        std::fs::remove_dir_all(&root).ok();
    }

    #[test]
    fn failed_model_step_fails_the_plan_and_retry_reruns_it() {
        let _guard = ENV_GUARD.lock().unwrap_or_else(|e| e.into_inner());
        let root = temp_root();
        // Hold the workspace run lock so the plan's model step is
        // refused with `workspace_busy` — a deterministic step failure
        // (the offline mock itself never fails a step).
        let holder = acquire_run_lock(&root, "test-holder", 0).unwrap();
        let base = AgentRunRequest {
            task: String::new(),
            mode: ExecutionMode::Code,
            role_overrides: BTreeMap::new(),
            max_steps: None,
            run_timeout_ms: None,
            max_cost_micros: None,
            max_tokens: None,
            call_timeout_ms: None,
            offline_mock: true,
            effort: ReasoningEffort::Auto,
            run_id: None,
            router_auth: None,
            wait_ms: 0,
        };
        let steps = parse_plan_steps(vec![step("chat", "explain the thing")]).unwrap();
        let plan = create_plan(&root, steps).unwrap();
        let result = run_plan(&root, &plan.plan_id, &base, false, None).unwrap();
        assert_eq!(result.status, PlanStatus::Failed);
        assert_eq!(result.steps[0].status, PlanStepStatus::Failed);
        assert_eq!(result.error_kind.as_deref(), Some("workspace_busy"));
        // Release the lock: the retry re-runs the failed step and the
        // plan completes. The plan is retryable, not terminal.
        drop(holder);
        let result = run_plan(&root, &plan.plan_id, &base, false, None).unwrap();
        assert_eq!(result.status, PlanStatus::Done);
        assert_eq!(result.steps[0].status, PlanStepStatus::Done);
        std::fs::remove_dir_all(&root).ok();
    }

    #[test]
    fn duplicate_keys_in_plan_audit_and_eval_fixture_fail_closed() {
        // ADR-256: plan record, audit line, and eval fixture
        // are derive structs (a repeated known field already
        // errors), but a repeated unknown field was dropped
        // silently, so each file stated a field no reader
        // could resolve while loading as clean.
        let root = temp_root();
        let steps = parse_plan_steps(vec![step("code", "one")]).unwrap();
        let plan = create_plan(&root, steps).unwrap();
        let path = plan_path(&root, &plan.plan_id);
        let clean = std::fs::read_to_string(&path).unwrap();
        let dup = clean.replacen('{', "{\"note\":1,\"note\":2,", 1);
        std::fs::write(&path, &dup).unwrap();
        let err = load_plan(&root, &plan.plan_id).unwrap_err();
        assert!(err.message.contains("duplicate"), "{}", err.message);
        std::fs::write(&path, &clean).unwrap();
        assert!(load_plan(&root, &plan.plan_id).is_ok());

        let audit = "{\"timestamp_ms\":1,\"action\":\"click\",\"target_app\":\"a\",\"window_title\":\"t\",\"coordinates\":null,\"decision\":\"allowed\",\"approver\":null,\"verified\":true,\"before_hash\":null,\"after_hash\":null,\"note\":1,\"note\":2}\n";
        let err = crate::computer_use::from_jsonl(audit).unwrap_err();
        assert!(err.to_string().contains("duplicate"), "{err}");
        assert_eq!(
            crate::computer_use::from_jsonl(&audit.replace(",\"note\":1,\"note\":2", ""))
                .unwrap()
                .len(),
            1
        );

        let fixtures = root.join("fixtures");
        let fixture = fixtures.join("fx");
        std::fs::create_dir_all(fixture.join("seed")).unwrap();
        std::fs::write(
            fixture.join("fixture.json"),
            r#"{"kind":"k","task":"t","check":{"command":"true"},"note":1,"note":2}"#,
        )
        .unwrap();
        let err = crate::eval::load_fixtures(&fixtures).unwrap_err();
        assert!(err.contains("duplicate"), "{err}");
        std::fs::write(
            fixture.join("fixture.json"),
            r#"{"kind":"k","task":"t","check":{"command":"true"}}"#,
        )
        .unwrap();
        assert_eq!(crate::eval::load_fixtures(&fixtures).unwrap().len(), 1);
        let _ = std::fs::remove_dir_all(&root);
    }
}
