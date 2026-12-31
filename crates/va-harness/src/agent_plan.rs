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
    merge_roles, preview_agent_run, refuse_preview_run_controls, run_agent_task_with_sink,
    AgentRunPreview, AgentRunRequest,
};
use crate::agent_runs::{
    acquire_plan_lock, append_event, invalid_plan_id_error, load_record, misplaced_plan_files,
    now_ms, read_registry_file, refuse_symlinked_registry_dirs, runs_dir, RegistryReadError,
    RunStatus, RUN_DOCUMENT_MAX_BYTES, RUN_RECORD_MAX_BYTES,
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

/// Plan-document fields a bounded plan document never sheds
/// (ADR-637): plan identity, the structured ending/next
/// move, and the counters an outer agent switches on.
/// Everything else is sheddable detail, counted in
/// `document_omitted` when shed.
const PLAN_DOCUMENT_PROTECTED: &[&str] = &[
    "plan_id",
    "status",
    "next_action",
    "next_action_detail",
    "error_kind",
    "total_cost_micros",
    "created_at_ms",
    "finished_at_ms",
    "dry_run",
];

/// Step fields a bounded plan document never sheds
/// (ADR-637): every step's identity and state survive
/// bounding, so a bounded document still states which step
/// is done, failed, or waiting on the caller; only the
/// step's detail (task, outcome, error, files, preview
/// detail) sheds.
const PLAN_STEP_PROTECTED: &[&str] = &[
    "id",
    "step_id",
    "role",
    "mode",
    "status",
    "run_id",
    "cost_micros",
    "error_kind",
    "needs_caller",
];

/// Preview fields a bounded plan document never sheds
/// (ADR-637): whether the step would run (the refusal
/// beside it keeps its code, ADR-637 below); every other
/// preview field repeats the same counters and detail per
/// step, so it is removed whole, counted, before any step
/// itself sheds.
const PLAN_PREVIEW_PROTECTED: &[&str] = &["would_run"];

fn plan_pretty_len(value: &serde_json::Value) -> usize {
    serde_json::to_string_pretty(value)
        .map(|text| text.len())
        .unwrap_or(usize::MAX)
}

/// Cheap in-document size estimate for ranking sheddable
/// detail (ADR-637): serialising every candidate on every
/// shed pass made a 50-step preview bound take seconds;
/// the document total itself is still measured exactly
/// with `plan_pretty_len` before any shed decision ends.
fn plan_value_size(value: &serde_json::Value) -> usize {
    match value {
        serde_json::Value::Null => 4,
        serde_json::Value::Bool(flag) => {
            if *flag {
                4
            } else {
                5
            }
        }
        serde_json::Value::Number(_) => 8,
        serde_json::Value::String(text) => text.len() + 2,
        serde_json::Value::Array(items) => {
            2 + items
                .iter()
                .map(|item| plan_value_size(item) + 8)
                .sum::<usize>()
        }
        serde_json::Value::Object(entries) => {
            2 + entries
                .iter()
                .map(|(key, value)| key.len() + plan_value_size(value) + 10)
                .sum::<usize>()
        }
    }
}

/// One sheddable detail inside a plan document (ADR-637),
/// addressed by the exact path the shed mutates.
enum PlanDetail {
    Top(String),
    Step(usize, String),
    Refusal(usize, String),
    RemoveStepTasks,
    RemoveStepField(String),
    RemovePreview(String),
    Steps,
}

impl PlanDetail {
    fn omission_key(&self) -> String {
        match self {
            PlanDetail::Top(field) => field.clone(),
            PlanDetail::Step(_, field) => format!("steps.{field}"),
            PlanDetail::Refusal(_, field) => format!("steps.preview.refusal.{field}"),
            PlanDetail::RemoveStepTasks => "steps.task".to_string(),
            PlanDetail::RemoveStepField(field) => format!("steps.{field}"),
            PlanDetail::RemovePreview(field) => format!("steps.preview.{field}"),
            PlanDetail::Steps => "steps".to_string(),
        }
    }

    fn value<'a>(&self, doc: &'a serde_json::Value) -> Option<&'a serde_json::Value> {
        match self {
            PlanDetail::Top(field) => doc.get(field),
            PlanDetail::Step(index, field) => doc
                .get("steps")
                .and_then(|steps| steps.get(*index))
                .and_then(|step| step.get(field)),
            PlanDetail::Refusal(index, field) => doc
                .get("steps")
                .and_then(|steps| steps.get(*index))
                .and_then(|step| step.get("preview"))
                .and_then(|preview| preview.get("refusal"))
                .and_then(|refusal| refusal.get(field)),
            PlanDetail::RemoveStepTasks
            | PlanDetail::RemoveStepField(_)
            | PlanDetail::RemovePreview(_) => None,
            PlanDetail::Steps => doc.get("steps"),
        }
    }

    fn value_mut<'a>(&self, doc: &'a mut serde_json::Value) -> Option<&'a mut serde_json::Value> {
        match self {
            PlanDetail::Top(field) => doc.get_mut(field),
            PlanDetail::Step(index, field) => doc
                .get_mut("steps")
                .and_then(|steps| steps.get_mut(*index))
                .and_then(|step| step.get_mut(field)),
            PlanDetail::Refusal(index, field) => doc
                .get_mut("steps")
                .and_then(|steps| steps.get_mut(*index))
                .and_then(|step| step.get_mut("preview"))
                .and_then(|preview| preview.get_mut("refusal"))
                .and_then(|refusal| refusal.get_mut(field)),
            PlanDetail::RemoveStepTasks
            | PlanDetail::RemoveStepField(_)
            | PlanDetail::RemovePreview(_) => None,
            PlanDetail::Steps => doc.get_mut("steps"),
        }
    }
}

/// Shed up to `chunk` pretty-printed bytes from one detail
/// value (ADR-637), exactly as the ADR-631 document bound
/// sheds: strings keep their prefix, arrays keep their
/// newest items, objects shed their largest entries.
/// Returns `(unit, dropped count)`.
fn shed_plan_detail(value: &mut serde_json::Value, chunk: usize) -> (&'static str, usize) {
    match value {
        serde_json::Value::String(text) => {
            let mut keep = text.len().saturating_sub(chunk.max(1));
            while keep > 0 && !text.is_char_boundary(keep) {
                keep -= 1;
            }
            if keep == text.len() && !text.is_empty() {
                keep = text
                    .char_indices()
                    .next_back()
                    .map(|(index, _)| index)
                    .unwrap_or(0);
            }
            let dropped = text.len() - keep;
            text.truncate(keep);
            ("bytes", dropped)
        }
        serde_json::Value::Array(items) => {
            let mut shed = 0usize;
            let mut drop = 0usize;
            while drop < items.len() && shed < chunk {
                shed += plan_value_size(&items[drop]) + 4;
                drop += 1;
            }
            items.drain(..drop);
            ("items", drop)
        }
        serde_json::Value::Object(entries) => {
            let mut ranked: Vec<(usize, String)> = entries
                .iter()
                .map(|(key, value)| (plan_value_size(value) + key.len() + 4, key.clone()))
                .collect();
            ranked.sort_by(|a, b| b.cmp(a));
            let mut shed = 0usize;
            let mut drop = 0usize;
            for (size, key) in ranked {
                if shed >= chunk {
                    break;
                }
                entries.remove(&key);
                shed += size;
                drop += 1;
            }
            ("entries", drop)
        }
        _ => ("items", 0),
    }
}

/// Bound one plan document (record, run/step result, or
/// preview, on either the CLI `--json` or the MCP surface)
/// to RUN_DOCUMENT_MAX_BYTES pretty-printed bytes
/// (ADR-637). A document already inside the budget is
/// returned unchanged, byte-identical. A larger one sheds
/// its largest detail first in chunks, re-ranking after
/// each chunk as the ADR-631 document bound does, but the
/// detail ranking reaches inside each step: a step's task,
/// outcome, error, files, and preview detail shed before
/// any step itself, so every step's identity and state
/// survive and the outer agent still sees the whole plan
/// shape. Whole steps shed oldest first only when no
/// detail remains and the skeleton alone is over budget.
/// Nothing is shed silently: `document_omitted` counts
/// every shed byte/item/entry per field,
/// `document_full_bytes` states the unbounded size, and
/// `document_full` names the exact full retrieval, so a
/// cold agent never reads a bounded document as the whole
/// plan or guesses how to get the rest. The protected
/// identity/ending fields are never shed; if they alone
/// exceeded the budget the document would state the
/// omission and stay over, rather than drop the next move.
pub fn bounded_plan_document(
    mut doc: serde_json::Value,
    full_retrieval: &str,
) -> serde_json::Value {
    let full_bytes = plan_pretty_len(&doc);
    if full_bytes <= RUN_DOCUMENT_MAX_BYTES {
        return doc;
    }
    let Some(object) = doc.as_object_mut() else {
        return doc;
    };
    // field -> (unit, dropped count), accumulated across sheds.
    let mut omitted: BTreeMap<String, (&'static str, usize)> = BTreeMap::new();
    object.insert(
        "document_budget_bytes".to_string(),
        serde_json::json!(RUN_DOCUMENT_MAX_BYTES),
    );
    object.insert(
        "document_full_bytes".to_string(),
        serde_json::json!(full_bytes),
    );
    object.insert(
        "document_full".to_string(),
        serde_json::json!(full_retrieval),
    );
    loop {
        // State the omission inside the measured document,
        // so the budget covers the accounting itself.
        let stated: serde_json::Map<String, serde_json::Value> = omitted
            .iter()
            .map(|(field, (unit, dropped))| {
                (
                    field.clone(),
                    serde_json::json!({"dropped": dropped, "unit": unit}),
                )
            })
            .collect();
        if let Some(object) = doc.as_object_mut() {
            object.insert(
                "document_omitted".to_string(),
                serde_json::Value::Object(stated),
            );
        }
        let current = plan_pretty_len(&doc);
        if current <= RUN_DOCUMENT_MAX_BYTES {
            break;
        }
        let needed = current - RUN_DOCUMENT_MAX_BYTES;
        // Largest sheddable detail; deterministic tie-break
        // by omission key, then step index. Repeated
        // preview detail is ranked by its total across
        // steps and removed in one pass per field: ranking
        // and removing it step by step re-serialised the
        // whole document hundreds of times.
        let mut candidates: Vec<(usize, String, PlanDetail)> = Vec::new();
        let mut consider = |detail: PlanDetail, doc: &serde_json::Value| {
            let Some(value) = detail.value(doc) else {
                return;
            };
            let sheddable = match value {
                serde_json::Value::Array(items) => !items.is_empty(),
                serde_json::Value::Object(entries) => !entries.is_empty(),
                serde_json::Value::String(text) => !text.is_empty(),
                _ => false,
            };
            if sheddable {
                let size = plan_value_size(value);
                let key = detail.omission_key();
                candidates.push((size, key, detail));
            }
        };
        let mut task_removal_size = 0usize;
        let mut step_removal_sizes: BTreeMap<String, usize> = BTreeMap::new();
        let mut preview_removal_sizes: BTreeMap<String, usize> = BTreeMap::new();
        if let Some(object) = doc.as_object() {
            let mut fields: Vec<&String> = object.keys().collect();
            fields.sort();
            for field in fields {
                if field == "steps"
                    || PLAN_DOCUMENT_PROTECTED.contains(&field.as_str())
                    || field.starts_with("document_")
                {
                    continue;
                }
                consider(PlanDetail::Top(field.clone()), &doc);
            }
            if let Some(steps) = object.get("steps").and_then(|steps| steps.as_array()) {
                for (index, step) in steps.iter().enumerate() {
                    let Some(step) = step.as_object() else {
                        continue;
                    };
                    let mut fields: Vec<&String> = step.keys().collect();
                    fields.sort();
                    let has_preview = step
                        .get("preview")
                        .is_some_and(|preview| preview.is_object());
                    for field in fields {
                        if field == "preview" || PLAN_STEP_PROTECTED.contains(&field.as_str()) {
                            continue;
                        }
                        // A preview step's task duplicates the
                        // preview's own task echo; both are
                        // detail beside the verdict, removed
                        // whole before any step sheds.
                        if has_preview && field == "task" {
                            if let Some(task) = step.get("task") {
                                task_removal_size += plan_value_size(task) + 10;
                            }
                        } else if matches!(field.as_str(), "files_touched" | "outcome_summary") {
                            // Per-step file lists and outcome
                            // summaries are detail beside the
                            // step state; removing the field
                            // whole keeps every step's identity
                            // inside the budget where shedding
                            // each list to an empty array did not.
                            if let Some(value) = step.get(field) {
                                *step_removal_sizes.entry(field.clone()).or_insert(0) +=
                                    plan_value_size(value) + field.len() + 10;
                            }
                        } else {
                            consider(PlanDetail::Step(index, field.clone()), &doc);
                        }
                    }
                    if let Some(preview) =
                        step.get("preview").and_then(|preview| preview.as_object())
                    {
                        let mut fields: Vec<&String> = preview.keys().collect();
                        fields.sort();
                        for field in fields {
                            if field == "refusal"
                                || PLAN_PREVIEW_PROTECTED.contains(&field.as_str())
                            {
                                continue;
                            }
                            if let Some(value) = preview.get(field) {
                                *preview_removal_sizes.entry(field.clone()).or_insert(0) +=
                                    plan_value_size(value) + field.len() + 10;
                            }
                        }
                        if let Some(refusal) = preview
                            .get("refusal")
                            .and_then(|refusal| refusal.as_object())
                        {
                            let mut fields: Vec<&String> = refusal.keys().collect();
                            fields.sort();
                            for field in fields {
                                if field == "code" {
                                    continue;
                                }
                                consider(PlanDetail::Refusal(index, field.clone()), &doc);
                            }
                        }
                    }
                }
            }
        }
        if task_removal_size > 0 {
            candidates.push((
                task_removal_size,
                "steps.task".to_string(),
                PlanDetail::RemoveStepTasks,
            ));
        }
        for (field, size) in step_removal_sizes {
            candidates.push((
                size,
                format!("steps.{field}"),
                PlanDetail::RemoveStepField(field),
            ));
        }
        for (field, size) in preview_removal_sizes {
            candidates.push((
                size,
                format!("steps.preview.{field}"),
                PlanDetail::RemovePreview(field),
            ));
        }
        candidates.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        let candidate = candidates.into_iter().next();
        // Whole steps shed only when no detail remains: the
        // plan shape outranks any one step's text.
        let (field_size, detail) = match candidate {
            Some((size, _, detail)) => (size, detail),
            None => {
                let steps_size = doc.get("steps").map(plan_pretty_len).unwrap_or(0);
                let steps_len = doc
                    .get("steps")
                    .and_then(|steps| steps.as_array())
                    .map(|steps| steps.len())
                    .unwrap_or(0);
                if steps_len == 0 {
                    break;
                }
                (steps_size, PlanDetail::Steps)
            }
        };
        // Shed in chunks, re-ranking the largest detail
        // after each, as in bounded_document (ADR-631).
        let chunk = needed.min((field_size / 4).max(1024));
        let key = detail.omission_key();
        let (unit, dropped, progressed) = match &detail {
            PlanDetail::RemoveStepTasks => {
                let mut dropped = 0usize;
                let mut progressed = false;
                if let Some(steps) = doc.get_mut("steps").and_then(|steps| steps.as_array_mut()) {
                    for step in steps.iter_mut() {
                        let has_preview = step
                            .get("preview")
                            .is_some_and(|preview| preview.is_object());
                        if !has_preview {
                            continue;
                        }
                        if let Some(value) =
                            step.as_object_mut().and_then(|step| step.remove("task"))
                        {
                            dropped += value.as_str().map_or(0, |text| text.len());
                            progressed = true;
                        }
                    }
                }
                ("bytes", dropped, progressed)
            }
            PlanDetail::RemoveStepField(field) => {
                let mut unit = "entries";
                let mut dropped = 0usize;
                let mut progressed = false;
                if let Some(steps) = doc.get_mut("steps").and_then(|steps| steps.as_array_mut()) {
                    for step in steps.iter_mut() {
                        let removed = step.as_object_mut().and_then(|step| step.remove(field));
                        if let Some(value) = removed {
                            progressed = true;
                            match &value {
                                serde_json::Value::Array(items) => {
                                    unit = "items";
                                    dropped += items.len();
                                }
                                serde_json::Value::String(text) => {
                                    unit = "bytes";
                                    dropped += text.len();
                                }
                                serde_json::Value::Object(entries) => {
                                    unit = "entries";
                                    dropped += entries.len();
                                }
                                _ => {
                                    unit = "entries";
                                    dropped += 1;
                                }
                            }
                        }
                    }
                }
                (unit, dropped, progressed)
            }
            PlanDetail::RemovePreview(field) => {
                let mut unit = "entries";
                let mut dropped = 0usize;
                let mut progressed = false;
                if let Some(steps) = doc.get_mut("steps").and_then(|steps| steps.as_array_mut()) {
                    for step in steps.iter_mut() {
                        let removed = step
                            .get_mut("preview")
                            .and_then(|preview| preview.as_object_mut())
                            .and_then(|preview| preview.remove(field));
                        if let Some(value) = removed {
                            progressed = true;
                            match &value {
                                serde_json::Value::Array(items) => {
                                    unit = "items";
                                    dropped += items.len();
                                }
                                serde_json::Value::String(text) => {
                                    unit = "bytes";
                                    dropped += text.len();
                                }
                                serde_json::Value::Object(entries) => {
                                    unit = "entries";
                                    dropped += entries.len();
                                }
                                _ => {
                                    unit = "entries";
                                    dropped += 1;
                                }
                            }
                        }
                    }
                }
                (unit, dropped, progressed)
            }
            PlanDetail::Steps => {
                // Whole steps shed only when no detail
                // remains, and a step needing attention
                // (failed, waiting on the caller, or a
                // preview refusal) sheds last: the bounded
                // document must not hide the step the next
                // action names behind routine steps.
                let attention = |step: &serde_json::Value| {
                    matches!(
                        step.get("status").and_then(|status| status.as_str()),
                        Some("failed" | "needs_caller")
                    ) || step.get("needs_caller").and_then(|flag| flag.as_bool()) == Some(true)
                        || step
                            .get("preview")
                            .and_then(|preview| preview.get("would_run"))
                            .and_then(|flag| flag.as_bool())
                            == Some(false)
                };
                match doc.get_mut("steps").and_then(|steps| steps.as_array_mut()) {
                    Some(steps) => {
                        let mut order: Vec<usize> = (0..steps.len()).collect();
                        order.sort_by_key(|&index| attention(&steps[index]));
                        let mut shed = 0usize;
                        let mut drop: Vec<usize> = Vec::new();
                        for index in order {
                            if shed >= chunk {
                                break;
                            }
                            let pretty =
                                serde_json::to_string_pretty(&steps[index]).unwrap_or_default();
                            shed += pretty.len() + 4 * (pretty.matches('\n').count() + 1) + 2;
                            drop.push(index);
                        }
                        let dropped = drop.len();
                        let mut mask = vec![false; steps.len()];
                        for index in drop {
                            mask[index] = true;
                        }
                        let mut index = 0usize;
                        steps.retain(|_| {
                            let keep = !mask[index];
                            index += 1;
                            keep
                        });
                        ("items", dropped, dropped > 0)
                    }
                    None => ("items", 0, false),
                }
            }
            _ => match detail.value_mut(&mut doc) {
                Some(value) => {
                    let (unit, dropped) = shed_plan_detail(value, chunk);
                    (unit, dropped, dropped > 0)
                }
                None => ("items", 0, false),
            },
        };
        if !progressed {
            break;
        }
        let entry = omitted.entry(key).or_insert((unit, 0));
        entry.1 += dropped;
    }
    doc
}

/// Step identity/vocabulary every plan surface shares
/// (ADR-300): the create-time parser's invariants, restated
/// for records that arrive from disk or a direct caller, so
/// an unknown role or mode is refused instead of silently
/// reinterpreted by the runner's defaults.
fn validate_step_records(steps: &[PlanStepRecord]) -> Result<(), String> {
    if steps.is_empty() {
        return Err("plan carries no steps; a plan needs at least one step".to_string());
    }
    if steps.len() > MAX_PLAN_STEPS {
        return Err(format!(
            "plan carries {} steps, over the {MAX_PLAN_STEPS}-step cap; refusing",
            steps.len()
        ));
    }
    for (index, step) in steps.iter().enumerate() {
        if step.id.trim().is_empty() || step.id.trim() != step.id {
            return Err(format!("step {} has a blank or padded id", index + 1));
        }
        if steps[..index].iter().any(|other| other.id == step.id) {
            return Err(format!("step id `{}` appears twice", step.id));
        }
        if !matches!(
            step.role.as_str(),
            "boss" | "code" | "debug" | "judge" | "agent" | "chat"
        ) {
            return Err(format!(
                "step `{}` has unknown role `{}` (expected boss|code|debug|judge|agent|chat)",
                step.id, step.role
            ));
        }
        if step.task.trim().is_empty() {
            return Err(format!("step `{}` has an empty task", step.id));
        }
        if let Some(mode) = &step.mode {
            match ExecutionMode::from_str(mode) {
                Ok(parsed) if parsed.as_str() == mode => {}
                _ => {
                    return Err(format!(
                        "step `{}` has unknown mode `{mode}` (expected code|web|chat|debug)",
                        step.id
                    ));
                }
            }
        }
    }
    Ok(())
}

/// Plan-record coherence (ADR-300): the status, the step
/// states in sequence order, and the terminal fields must
/// state one history an honest writer could have left.
/// `load_plan` used to check only the step cap and the file
/// identity, so a crafted record read as done beside
/// pending steps (terminal to run/cancel, unfinished to a
/// reader), awaiting a caller no step needed, finished
/// while live, or priced at a total no step sum makes; an
/// unknown role/mode was silently reinterpreted by the
/// runner. One validator for load and save, so a writer
/// transition that would leave an incoherent record fails
/// at the save instead of persisting it.
fn validate_plan_shape(plan: &PlanRecord) -> Result<(), String> {
    validate_step_records(&plan.steps)?;
    let total: u64 = plan
        .steps
        .iter()
        .fold(0u64, |acc, step| acc.saturating_add(step.cost_micros));
    if plan.total_cost_micros != total {
        return Err(format!(
            "plan total_cost_micros is {} but its steps sum to {total}",
            plan.total_cost_micros
        ));
    }
    for (index, file) in plan.files_touched.iter().enumerate() {
        if plan.files_touched[..index].contains(file) {
            return Err(format!("plan files_touched lists `{file}` twice"));
        }
    }
    // ADR-517: the plan's files must state every step's
    // files, as its total must sum the steps' costs
    // above. The writer appends each step result's and
    // caller outcome's files to the plan list as it
    // records the step, so a stated step file is always
    // stated at plan level; a crafted plan whose done
    // step touched src/a.rs beside a plan stating no
    // files touched loaded clean and plan status/result
    // certified the empty list. The plan list may hold
    // more than the steps state (append-only across a
    // retry that supersedes a step's files), so this is
    // a subset bound, not equality. A blank entry names
    // no file, as the outcome boundary already refuses.
    for file in &plan.files_touched {
        // ADR-591: a stated plan file is the confined
        // workspace-relative path its writer recorded
        // (ADR-590 residual), never an escaped write.
        if file.trim().is_empty() {
            return Err(
                "plan files_touched carries a blank entry; a blank entry names no file".to_string(),
            );
        }
        if !crate::stated_write_path_binds(file) {
            return Err(format!(
                "plan files_touched carries `{file}`, not a workspace-relative file; \
                 a stated file stays inside the workspace"
            ));
        }
    }
    for step in &plan.steps {
        for (index, file) in step.files_touched.iter().enumerate() {
            // ADR-568: a step states each touched file
            // once, as the plan list already must above.
            if step.files_touched[..index].contains(file) {
                return Err(format!(
                    "step `{}` files_touched lists `{file}` twice; the touched files are stated once each",
                    step.id
                ));
            }
            if file.trim().is_empty() {
                return Err(format!(
                    "step `{}` files_touched carries a blank entry; a blank entry names no file",
                    step.id
                ));
            }
            if !crate::stated_write_path_binds(file) {
                return Err(format!(
                    "step `{}` files_touched carries `{file}`, not a workspace-relative \
                     file; a stated file stays inside the workspace",
                    step.id
                ));
            }
            if !plan.files_touched.contains(file) {
                return Err(format!(
                    "step `{}` touched `{file}` but plan files_touched does not state it; \
                     the plan list states every step's files",
                    step.id
                ));
            }
        }
    }
    // ADR-518: a step's run_id must state one run, as the
    // plan's files must state every step's files above.
    // The writer gives every model step its own generated
    // run (the sub-request states no run id), a retry
    // overwrites the same step's run_id, and a caller
    // outcome keeps the failed model attempt's run_id on
    // that one step, so a stated run_id is always a valid
    // id (ADR-179), never the plan's own, and never a
    // second step's; a crafted plan whose two done steps
    // state the same run loaded clean and plan
    // status/result certified both steps done by the one
    // run a Boss then inspects for two tasks' work.
    for (index, step) in plan.steps.iter().enumerate() {
        let Some(run_id) = &step.run_id else {
            continue;
        };
        if !crate::agent_runs::valid_run_id(run_id) {
            return Err(format!(
                "step `{}` run_id `{run_id}` is not a valid run id; \
                 a stated run_id names the step's own run",
                step.id
            ));
        }
        if run_id == &plan.plan_id {
            return Err(format!(
                "step `{}` run_id `{run_id}` is the plan's own id; \
                 a step's run is never the plan itself",
                step.id
            ));
        }
        if let Some(other) = plan.steps[..index]
            .iter()
            .find(|other| other.run_id.as_deref() == Some(run_id.as_str()))
        {
            return Err(format!(
                "steps `{}` and `{}` both state run_id `{run_id}`; \
                 every model step is its own run",
                other.id, step.id
            ));
        }
    }
    let status_name = match plan.status {
        PlanStatus::Pending => "pending",
        PlanStatus::Running => "running",
        PlanStatus::AwaitingCaller => "awaiting_caller",
        PlanStatus::Done => "done",
        PlanStatus::Failed => "failed",
        PlanStatus::Cancelled => "cancelled",
    };
    let terminal = matches!(
        plan.status,
        PlanStatus::Done | PlanStatus::Failed | PlanStatus::Cancelled
    );
    match (terminal, plan.finished_at_ms) {
        (true, None) => {
            return Err(format!(
                "terminal plan status {status_name} has no finished_at_ms"
            ));
        }
        (true, Some(finished)) if finished < plan.created_at_ms => {
            return Err(format!(
                "plan finished_at_ms {finished} is before created_at_ms {}",
                plan.created_at_ms
            ));
        }
        (false, Some(_)) => {
            return Err(format!(
                "live plan status {status_name} carries a finished_at_ms"
            ));
        }
        _ => {}
    }
    if plan.status != PlanStatus::Failed && (plan.error.is_some() || plan.error_kind.is_some()) {
        return Err(format!(
            "plan status {status_name} carries an error; only a failed plan states one"
        ));
    }
    for step in &plan.steps {
        if step.status != PlanStepStatus::Failed
            && (step.error.is_some() || step.error_kind.is_some())
        {
            return Err(format!(
                "step `{}` is {:?} but carries an error; only a failed step states one",
                step.id, step.status
            ));
        }
        if step.outcome_summary.is_some()
            && !matches!(step.status, PlanStepStatus::Done | PlanStepStatus::Failed)
        {
            return Err(format!(
                "step `{}` is {:?} but carries an outcome_summary; only a caller-submitted done/failed step states one",
                step.id, step.status
            ));
        }
        if step.status == PlanStepStatus::Pending
            && (step.run_id.is_some() || step.cost_micros > 0 || !step.files_touched.is_empty())
        {
            return Err(format!(
                "pending step `{}` carries a run_id, cost, or touched files; a pending step has not run",
                step.id
            ));
        }
    }
    // ADR-568: the plan states an ending its writer
    // stamped, as a run record states a stop its ending
    // stamped (ADR-565). Both failure writers stamp the
    // same error and error_kind on the failed step and
    // the plan (the model result verbatim, or the caller
    // summary beside caller_step_failed, absent beside
    // an omitted summary), the outcome boundary refuses
    // a blank summary (ADR-350), and a stated kind names
    // its kind; a crafted failed plan stating another
    // ending than its failed step, or a blank error,
    // kind, or summary, validated clean and plan status
    // and result certified two endings at once. The
    // error kind's vocabulary is judged at ADR-573
    // below, and caller-attested file paths state
    // facts no boundary here re-derives.
    if plan.error.as_deref().is_some_and(|e| e.trim().is_empty()) {
        return Err("plan error is blank; a stated error names the failure".to_string());
    }
    if plan
        .error_kind
        .as_deref()
        .is_some_and(|k| k.trim().is_empty() || k.trim() != k)
    {
        return Err(format!(
            "plan error_kind states `{}`; a stated error kind names its kind",
            plan.error_kind.as_deref().unwrap_or("")
        ));
    }
    for step in &plan.steps {
        if step.error.as_deref().is_some_and(|e| e.trim().is_empty()) {
            return Err(format!(
                "step `{}` error is blank; a stated error names the failure",
                step.id
            ));
        }
        if step
            .error_kind
            .as_deref()
            .is_some_and(|k| k.trim().is_empty() || k.trim() != k)
        {
            return Err(format!(
                "step `{}` error_kind states `{}`; a stated error kind names its kind",
                step.id,
                step.error_kind.as_deref().unwrap_or("")
            ));
        }
        if step
            .outcome_summary
            .as_deref()
            .is_some_and(|summary| summary.trim().is_empty())
        {
            return Err(format!(
                "step `{}` outcome_summary is blank; a stated summary names what the caller did",
                step.id
            ));
        }
    }
    if plan.status == PlanStatus::Failed {
        let failed: Vec<&PlanStepRecord> = plan
            .steps
            .iter()
            .filter(|step| step.status == PlanStepStatus::Failed)
            .collect();
        if let [step] = failed.as_slice() {
            if plan.error != step.error || plan.error_kind != step.error_kind {
                return Err(format!(
                    "plan error states {:?} beside error_kind {:?} but failed step `{}` states {:?} beside {:?}; a failed plan states its failed step's ending",
                    plan.error, plan.error_kind, step.id, step.error, step.error_kind
                ));
            }
        }
    }
    // ADR-573: the failed step states an error kind
    // its writer stamped, the vocabulary ADR-568 and
    // ADR-571 named as their residual. The plan
    // judged a stated kind's shape and that plan and
    // step state one ending, never the kind itself:
    // a crafted failed plan stating an invented
    // kind, a model kind beside no run, a
    // pre-record refusal kind beside a run, a caller
    // kind beside another summary, and a model kind
    // beside a caller summary validated clean, and
    // plan status certified an ending no writer
    // stamped. The writer shape: a model step stamps
    // its run result's kind beside that run (the
    // record kinds ADR-571 judges, the structured
    // refusal codes included), a step refused before
    // its record existed stamps the refusal code
    // beside no run (the sub-request states no run
    // id, so the invalid/duplicate-id codes never
    // ride a step), and a caller failure stamps
    // caller_step_failed beside its summary as both
    // error and outcome, keeping a failed attempt's
    // run or none. Only that caller failure, beside
    // an omitted summary, states a kind with no
    // error; an absent kind binds as before (the
    // plain refusal, stagnation, an old record).
    for step in plan
        .steps
        .iter()
        .filter(|step| step.status == PlanStepStatus::Failed)
    {
        let kind = step.error_kind.as_deref();
        let caller = kind == Some("caller_step_failed");
        let model_kind = matches!(
            kind,
            Some(
                "error"
                    | "cancelled"
                    | "cost_cap_exceeded"
                    | "deadline_exceeded"
                    | "scope_denied"
                    | "role_external"
                    | "router_unreachable"
                    | "unknown_model"
                    | "local_unavailable"
                    | "invalid_router_endpoint"
                    | "invalid_models_timeout"
            )
        );
        let pre_record_kind = matches!(
            kind,
            Some(
                "empty_task"
                    | "invalid_role_file"
                    | "unknown_role"
                    | "role_without_model"
                    | "invalid_limit"
                    | "depth_exceeded"
                    | "invalid_configuration"
                    | "workspace_busy"
                    | "run_record_unreadable"
            )
        );
        let binds = match kind {
            None => step.outcome_summary.is_none(),
            Some(_) if caller => step.error == step.outcome_summary,
            Some(_) if model_kind => {
                step.run_id.is_some() && step.error.is_some() && step.outcome_summary.is_none()
            }
            Some(_) if pre_record_kind => {
                step.run_id.is_none() && step.error.is_some() && step.outcome_summary.is_none()
            }
            Some(_) => false,
        };
        if !binds {
            return Err(format!(
                "step `{}` error_kind states {:?} beside run_id {:?}, error {:?}, and outcome_summary {:?}; \
                 a stated error kind is the one its writer stamps; refusing",
                step.id, step.error_kind, step.run_id, step.error, step.outcome_summary
            ));
        }
    }
    let count = |wanted: PlanStepStatus| {
        plan.steps
            .iter()
            .filter(|step| step.status == wanted)
            .count()
    };
    match plan.status {
        PlanStatus::Done => {
            if let Some(step) = plan
                .steps
                .iter()
                .find(|step| step.status != PlanStepStatus::Done)
            {
                return Err(format!(
                    "plan status is done but step `{}` is {:?}",
                    step.id, step.status
                ));
            }
        }
        PlanStatus::Failed | PlanStatus::AwaitingCaller => {
            let (wanted, label) = if plan.status == PlanStatus::Failed {
                (PlanStepStatus::Failed, "failed")
            } else {
                (PlanStepStatus::NeedsCaller, "needs_caller")
            };
            let found = count(wanted);
            if found != 1 {
                return Err(format!(
                    "plan status is {status_name} but {found} step(s) are {label}; exactly one step is {label}"
                ));
            }
            let at = plan
                .steps
                .iter()
                .position(|step| step.status == wanted)
                .expect("counted above");
            if plan.steps[..at]
                .iter()
                .any(|step| step.status != PlanStepStatus::Done)
                || plan.steps[at + 1..]
                    .iter()
                    .any(|step| step.status != PlanStepStatus::Pending)
            {
                return Err(format!(
                    "plan steps are out of order around the {label} step `{}`; steps finish in order",
                    plan.steps[at].id
                ));
            }
        }
        PlanStatus::Pending | PlanStatus::Running | PlanStatus::Cancelled => {
            // Sequential history: done prefix, then at most
            // one failed step (the retry a running plan is
            // re-running, or the failure a cancelled crashed
            // retry kept), then the untouched tail.
            let mut tail_started = false;
            let mut failed_seen = false;
            for step in &plan.steps {
                match step.status {
                    PlanStepStatus::Done => {
                        if tail_started {
                            return Err(format!(
                                "step `{}` is done after an unfinished step; steps finish in order",
                                step.id
                            ));
                        }
                    }
                    PlanStepStatus::Failed => {
                        if plan.status == PlanStatus::Pending {
                            return Err(format!(
                                "step `{}` is failed but plan status is pending; a failed step fails the plan",
                                step.id
                            ));
                        }
                        if failed_seen {
                            return Err(format!(
                                "step `{}` is a second failed step; steps finish in order",
                                step.id
                            ));
                        }
                        failed_seen = true;
                        tail_started = true;
                    }
                    PlanStepStatus::NeedsCaller => {
                        return Err(format!(
                            "step `{}` is needs_caller but plan status is {status_name}",
                            step.id
                        ));
                    }
                    PlanStepStatus::Pending => {
                        if plan.status == PlanStatus::Cancelled {
                            return Err(format!(
                                "plan status is cancelled but step `{}` is pending; remaining steps are skipped",
                                step.id
                            ));
                        }
                        tail_started = true;
                    }
                    PlanStepStatus::Skipped => {
                        if plan.status != PlanStatus::Cancelled {
                            return Err(format!(
                                "step `{}` is skipped but plan status is {status_name}; skipped steps belong to a cancelled plan",
                                step.id
                            ));
                        }
                        tail_started = true;
                    }
                }
            }
        }
    }
    Ok(())
}

/// ADR-552: a plan step and its run record state
/// the same work, as a step's run_id must already
/// state one run (ADR-518). The plan was never
/// judged against that run's record, so a crafted
/// plan whose done step states a valid run id
/// whose record states another task, mode, cost,
/// or file set loaded clean, and plan status and
/// result certified the step's story beside a
/// record telling another. The writer runs each
/// model step as its own run over the step's task
/// in the step's mode and records the result's
/// cost, files, and error verbatim, so a stated
/// run_id names a readable terminal record stating
/// the same task and mode; a model-done step's
/// record is ok, a model-failed step's record
/// states the same error and error_kind, and a
/// needs-caller or skipped step keeping its failed
/// attempt states that attempt's cost and files
/// beside its non-ok ending. A caller outcome
/// keeps the failed attempt's run_id while its
/// cost and files are the caller's own, so those
/// two fields are not judged beside a caller
/// outcome, and a caller-failed step's error is
/// its outcome summary; a caller outcome that
/// omitted its summary beside a failed attempt is
/// indistinguishable from that shape and binds the
/// same way. One validator for load and save, so
/// a writer transition that would leave a plan
/// disagreeing with its records fails at the save
/// instead of persisting it.
fn validate_plan_run_records(root: &Path, plan: &PlanRecord) -> Result<(), String> {
    for step in &plan.steps {
        let Some(run_id) = &step.run_id else {
            continue;
        };
        let record = load_record(root, run_id).map_err(|err| {
            format!(
                "step `{}` states run_id `{run_id}` but its run record cannot be read ({}: {}); a stated run_id names a recorded run",
                step.id, err.code, err.message
            )
        })?;
        if record.task != step.task {
            return Err(format!(
                "step `{}` states run_id `{run_id}` but its run record states another task; a step's run runs the step's task",
                step.id
            ));
        }
        let mode = mode_for_step(step);
        if record.mode != mode.as_str() {
            return Err(format!(
                "step `{}` states run_id `{run_id}` but its run record states mode `{}` beside the step's mode `{}`; a step's run runs in the step's mode",
                step.id,
                record.mode,
                mode.as_str()
            ));
        }
        if record.status == RunStatus::Running {
            return Err(format!(
                "step `{}` states run_id `{run_id}` but its run record is still running; a recorded step states a run that ended",
                step.id
            ));
        }
        let record_ok = record.status == RunStatus::Ok;
        let caller_failed = step.status == PlanStepStatus::Failed
            && step.error_kind.as_deref() == Some("caller_step_failed");
        if step.outcome_summary.is_some() && record_ok {
            return Err(format!(
                "step `{}` states an outcome summary beside run_id `{run_id}` whose run record is ok; a caller outcome keeps a failed attempt, never an ok run",
                step.id
            ));
        }
        if caller_failed {
            if record_ok {
                return Err(format!(
                    "step `{}` failed by caller outcome beside run_id `{run_id}` whose run record is ok; a caller outcome keeps a failed attempt, never an ok run",
                    step.id
                ));
            }
            if step.error != step.outcome_summary {
                return Err(format!(
                    "step `{}` failed by caller outcome but its error is not its outcome summary; the caller outcome states one story",
                    step.id
                ));
            }
            continue;
        }
        if step.status == PlanStepStatus::Done && !record_ok {
            // A caller-done step beside the failed
            // attempt it keeps: cost and files are the
            // caller's. A caller outcome that omitted
            // its summary leaves exactly this shape, so
            // nothing in the plan distinguishes it from
            // a model ending the record contradicts.
            continue;
        }
        match step.status {
            PlanStepStatus::Failed if record_ok => {
                return Err(format!(
                    "step `{}` is failed but its run record `{run_id}` is ok; a model-failed step's run states its failure",
                    step.id
                ));
            }
            PlanStepStatus::NeedsCaller | PlanStepStatus::Skipped if record_ok => {
                return Err(format!(
                    "step `{}` is {:?} but its run record `{run_id}` is ok; the attempt a step keeps beside the caller failed, or it would not need the caller",
                    step.id, step.status
                ));
            }
            _ => {}
        }
        if step.cost_micros != record.cost_micros {
            return Err(format!(
                "step `{}` states cost_micros {} but its run record `{run_id}` states cost {}; a step states its run's cost",
                step.id, step.cost_micros, record.cost_micros
            ));
        }
        if step.files_touched != record.files_touched {
            return Err(format!(
                "step `{}` states files_touched {:?} but its run record `{run_id}` states files {:?}; a step states its run's files",
                step.id, step.files_touched, record.files_touched
            ));
        }
        if step.status == PlanStepStatus::Failed {
            if step.error != record.error {
                return Err(format!(
                    "step `{}` states an error its run record `{run_id}` does not; a model-failed step states its run's error",
                    step.id
                ));
            }
            if step.error_kind != record.error_kind {
                return Err(format!(
                    "step `{}` states error_kind {:?} but its run record `{run_id}` states error_kind {:?}; a model-failed step states its run's error_kind",
                    step.id, step.error_kind, record.error_kind
                ));
            }
        }
    }
    Ok(())
}

fn plan_path(root: &Path, plan_id: &str) -> PathBuf {
    runs_dir(root).join(format!("{plan_id}.plan.json"))
}

fn save_plan(root: &Path, plan: &PlanRecord) -> Result<(), AgentError> {
    // ADR-300: never persist a record load would refuse.
    validate_plan_shape(plan).map_err(|reason| {
        AgentError::new(
            "plan_unwritable",
            format!(
                "refusing to save incoherent plan {}: {reason}",
                plan.plan_id
            ),
            "this is an Assembly bug, not a plan problem — report it with the plan file",
        )
    })?;
    // ADR-552: never persist a plan disagreeing with
    // the run records its steps state.
    validate_plan_run_records(root, plan).map_err(|reason| {
        AgentError::new(
            "plan_unwritable",
            format!(
                "refusing to save incoherent plan {}: {reason}",
                plan.plan_id
            ),
            "this is an Assembly bug, not a plan problem — report it with the plan file",
        )
    })?;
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

/// Stated copies of one plan that cannot bind where they
/// sit (ADR-420): the persisted shape at the workspace
/// root or directly in `.ai/`, and a backup or case-variant
/// name directly in the registry beside the canonical
/// file. Sorted, as paths relative to the workspace root.
fn misplaced_plan_copies(root: &Path, plan_id: &str) -> Vec<String> {
    let canonical = format!("{plan_id}.plan.json");
    let mut copies: Vec<String> = misplaced_plan_files(root)
        .into_iter()
        .filter(|stated| {
            stated
                .rsplit('/')
                .next()
                .is_some_and(|name| name.to_ascii_lowercase().starts_with(&canonical))
        })
        .collect();
    if let Ok(entries) = std::fs::read_dir(runs_dir(root)) {
        for entry in entries.flatten() {
            let name = entry.file_name().to_string_lossy().into_owned();
            if name != canonical && name.to_ascii_lowercase().starts_with(&canonical) {
                copies.push(format!(".ai/agent_runs/{name}"));
            }
        }
    }
    copies.sort();
    copies.dedup();
    copies
}

/// Load a plan by id. The id is validated as a file stem: anything
/// containing a path separator is rejected rather than read.
pub fn load_plan(root: &Path, plan_id: &str) -> Result<PlanRecord, AgentError> {
    if !crate::agent_runs::valid_run_id(plan_id) {
        return Err(invalid_plan_id_error(plan_id));
    }
    // ADR-420: a stated copy of this plan that cannot bind
    // where it sits refuses by name, beside an absent
    // canonical file and beside a coherent one alike: the
    // stated plan never binds, and a bare no-plan or
    // canonical-only verdict would drop it without a word.
    let copies = misplaced_plan_copies(root, plan_id);
    if !copies.is_empty() {
        let shown = copies
            .iter()
            .map(|stated| format!("`{stated}`"))
            .collect::<Vec<_>>()
            .join(", ");
        return Err(AgentError::new(
            "plan_misplaced",
            format!(
                "plan file(s) that cannot bind {shown}; a persisted plan lives \
                 in .ai/agent_runs/{plan_id}.plan.json"
            ),
            "move the stated plan file there, or remove it, then retry",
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
    // ADR-300 (subsuming the ADR-211 step cap): a persisted
    // plan no honest writer could have left is crafted, not
    // created; executing or reporting it would state a
    // history that never happened.
    validate_plan_shape(&plan).map_err(|reason| {
        AgentError::new(
            "plan_unreadable",
            format!("plan `{plan_id}` is incoherent: {reason}"),
            "the plan file was edited by hand — delete it and create a new plan",
        )
    })?;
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
    // ADR-552: a step and the run record it states
    // must tell the same story, as the plan's own
    // fields must above.
    validate_plan_run_records(root, &plan).map_err(|reason| {
        AgentError::new(
            "plan_unreadable",
            format!("plan `{plan_id}` is incoherent: {reason}"),
            "the plan file was edited by hand — delete it and create a new plan",
        )
    })?;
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
    // ADR-300: creation is a fresh pending plan; a caller
    // handing in already-finished steps would mint a
    // history no execution produced.
    if steps
        .iter()
        .any(|step| step.status != PlanStepStatus::Pending)
    {
        return Err(AgentError::new(
            "invalid_plan",
            "a new plan's steps must all be pending",
            "create the plan from parse_plan_steps, then run it",
        ));
    }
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
    // ADR-300: a retry is live again; the failed attempt's
    // finished time must not ride beside the running status.
    plan.finished_at_ms = None;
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
            // ADR-300: pausing for the caller is not a
            // failure; a retried step whose role became
            // external must not keep its old error/outcome.
            plan.steps[idx].error = None;
            plan.steps[idx].error_kind = None;
            plan.steps[idx].outcome_summary = None;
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
        // ADR-518: a pre-record refusal states no run id
        // (ADR-478: the generated id binds nothing), so the
        // step records none; stamping the empty string
        // stated a run identity no record can carry.
        let step_run_id = (!result.run_id.is_empty()).then(|| result.run_id.clone());
        {
            let step = &mut plan.steps[idx];
            step.run_id = step_run_id.clone();
            step.cost_micros = result.cost_micros;
            step.files_touched = result.files_touched.clone();
            // ADR-300: a model re-run supersedes any caller
            // outcome an earlier attempt recorded.
            step.outcome_summary = None;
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
                    run_id: step_run_id.clone(),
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
                    run_id: step_run_id.clone(),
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
    // ADR-350: a stated empty summary marks the step done
    // with no account of what was done, and an empty
    // files-touched entry records a file that is not one;
    // refuse both instead of writing the record. An omitted
    // summary and an empty file list still bind as before.
    if outcome
        .summary
        .as_deref()
        .is_some_and(|s| s.trim().is_empty())
    {
        return Err(AgentError::new(
            "invalid_outcome",
            "outcome summary is empty; state what the caller did, or omit the summary",
            "submit a non-empty summary, or omit it",
        ));
    }
    // ADR-568: a repeated stated file would record the
    // step touching it twice; refuse it at the boundary
    // the blank entry already refuses at.
    if outcome
        .files_touched
        .iter()
        .enumerate()
        .any(|(index, f)| outcome.files_touched[..index].contains(f))
    {
        return Err(AgentError::new(
            "invalid_outcome",
            "outcome files_touched lists a file twice; name each file touched once",
            "submit each touched file once in files_touched",
        ));
    }
    if outcome.files_touched.iter().any(|f| f.trim().is_empty()) {
        return Err(AgentError::new(
            "invalid_outcome",
            "outcome files_touched carries an empty entry; name each file touched, or omit the list",
            "submit only real file paths in files_touched",
        ));
    }
    // ADR-591: a caller-attested file states the
    // workspace-relative path it touched, never an
    // escaped write plan status would certify.
    if let Some(file) = outcome
        .files_touched
        .iter()
        .find(|f| !crate::stated_write_path_binds(f))
    {
        return Err(AgentError::new(
            "invalid_outcome",
            format!(
                "outcome files_touched carries `{file}`, not a workspace-relative file; \
                 name each touched file inside the workspace"
            ),
            "submit workspace-relative file paths in files_touched",
        ));
    }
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
        // ADR-300: a done step states no error.
        step.error = None;
        step.error_kind = None;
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
    // ADR-350: an empty stated reason records a cancellation
    // with no cause instead of the default; refuse it. The
    // CLI and MCP defaults bind when the caller omits it.
    if reason.trim().is_empty() {
        return Err(AgentError::new(
            "invalid_outcome",
            "cancel reason is empty; state why the plan is being cancelled, or omit the reason for the default",
            "submit a non-empty reason, or omit it",
        ));
    }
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
    // ADR-374: judge the preview run controls before any
    // step previews, so an all-external plan (whose steps
    // never reach preview_agent_run) refuses a stated run
    // id or lock wait the same way.
    refuse_preview_run_controls(base)?;
    validate_step_records(steps).map_err(|reason| {
        AgentError::new(
            "invalid_plan",
            reason,
            "preview steps from parse_plan_steps or a loaded plan",
        )
    })?;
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

    #[test]
    fn bounded_plan_document_sheds_detail_keeps_every_step_and_counts_omitted() {
        // ADR-637: plan documents were unbounded (seeded
        // 50-step fixture on the shipped binary, 389-byte
        // step tasks: preview JSON 147,822 bytes, record
        // JSON 26,395, record human 21,513, against the
        // result JSON 28,164 on the same record seeded
        // done, so the preview was the largest measured
        // loss and the record the named residual). The
        // default now fits 8192 pretty-printed bytes
        // shedding largest detail first inside each step,
        // with plan identity, counters, next action, and
        // every step's identity/state stated, every
        // omission counted, and the exact retrieval named;
        // a small document is byte-identical.
        let task = "t".repeat(389);
        let steps: Vec<serde_json::Value> = (1..=50)
            .map(|i| {
                serde_json::json!({
                    "id": format!("step-{i}"),
                    "role": "code",
                    "task": task,
                    "status": if i == 50 { "failed" } else { "done" },
                    "cost_micros": 100,
                    "files_touched": [format!("crates/module-{i}/src/lib.rs")],
                })
            })
            .collect();
        let record = serde_json::json!({
            "plan_id": "plan-552fixture",
            "status": "failed",
            "steps": steps,
            "created_at_ms": 1,
            "finished_at_ms": 2,
            "total_cost_micros": 5000,
            "files_touched": (1..=50)
                .map(|i| format!("crates/module-{i}/src/lib.rs"))
                .collect::<Vec<_>>(),
            "error": "e".repeat(1200),
            "error_kind": "gate_failure",
            "next_action": "inspect",
            "next_action_detail": "plan failed — inspect the failed step",
        });
        let full_bytes = plan_pretty_len(&record);
        assert!(full_bytes > RUN_DOCUMENT_MAX_BYTES * 3, "{full_bytes}");
        let bounded = bounded_plan_document(
            record.clone(),
            "vibe-assembly-agent plan-status plan-552fixture --json --full returns the exact plan record",
        );
        let rendered = serde_json::to_string_pretty(&bounded).unwrap();
        assert!(
            rendered.len() <= RUN_DOCUMENT_MAX_BYTES,
            "bounded plan record {} bytes over budget",
            rendered.len()
        );
        assert_eq!(bounded["plan_id"], "plan-552fixture");
        assert_eq!(bounded["status"], "failed");
        assert_eq!(bounded["total_cost_micros"], 5000);
        assert_eq!(bounded["next_action"], "inspect");
        assert_eq!(bounded["document_budget_bytes"], RUN_DOCUMENT_MAX_BYTES);
        assert_eq!(bounded["document_full_bytes"], full_bytes);
        assert!(
            bounded["document_full"]
                .as_str()
                .unwrap()
                .contains("plan-status plan-552fixture --json --full"),
            "{bounded}"
        );
        let omitted = bounded["document_omitted"].as_object().unwrap();
        assert!(!omitted.is_empty(), "{bounded}");
        // Every step's identity and state survive; only
        // detail sheds.
        let shown = bounded["steps"].as_array().unwrap();
        assert_eq!(shown.len(), 50, "{bounded}");
        assert_eq!(shown[0]["id"], "step-1");
        assert_eq!(shown[49]["id"], "step-50");
        assert_eq!(shown[49]["status"], "failed");
        // A preview sheds its repeated per-step detail
        // before whole steps, and a refusal step (the one
        // needing attention) survives whole-step shedding.
        let preview_steps: Vec<serde_json::Value> = (1..=50)
            .map(|i| {
                serde_json::json!({
                    "step_id": format!("step-{i}"),
                    "role": "code",
                    "task": task,
                    "mode": "code",
                    "needs_caller": false,
                    "preview": {
                        "dry_run": true,
                        "would_run": i != 1,
                        "mode": "code",
                        "task_preview": task,
                        "task_truncated": false,
                        "roles": [{"role": "code", "model": "m".repeat(80)}],
                        "max_steps": 50,
                        "cost_estimate_basis": "b".repeat(120),
                        "models_validated": [{"role": "code", "status": "mock"}],
                        "files": {"known": false, "files": [], "note": "n".repeat(160)},
                        "would_call_models": false,
                        "refusal": if i == 1 {
                            serde_json::json!({"code": "no_model", "message": "m".repeat(300), "fix": "f".repeat(120)})
                        } else {
                            serde_json::Value::Null
                        },
                    },
                })
            })
            .collect();
        let preview = serde_json::json!({
            "plan_id": "plan-552fixture",
            "dry_run": true,
            "steps": preview_steps,
        });
        let bounded = bounded_plan_document(
            preview,
            "vibe_assembly_plan action=preview plan_id=plan-552fixture full:true returns the exact preview document",
        );
        let rendered = serde_json::to_string_pretty(&bounded).unwrap();
        assert!(
            rendered.len() <= RUN_DOCUMENT_MAX_BYTES,
            "bounded plan preview {} bytes over budget",
            rendered.len()
        );
        let shown = bounded["steps"].as_array().unwrap();
        assert!(
            shown.iter().any(|step| step["step_id"] == "step-1"
                && step["preview"]["would_run"] == false
                && step["preview"]["refusal"]["code"] == "no_model"),
            "refusal step survives: {bounded}"
        );
        assert!(
            bounded["document_omitted"]["steps.preview.roles"]["dropped"]
                .as_u64()
                .unwrap()
                > 0,
            "{bounded}"
        );
        // A small document is byte-identical.
        let small = serde_json::json!({
            "plan_id": "plan-small",
            "status": "pending",
            "steps": [{"id": "step-1", "role": "code", "task": "fix it", "status": "pending", "cost_micros": 0}],
            "created_at_ms": 1,
            "total_cost_micros": 0,
            "next_action": "run_plan",
            "next_action_detail": "run it",
        });
        assert_eq!(
            bounded_plan_document(small.clone(), "exact retrieval"),
            small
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
    fn misplaced_plan_file_refuses_instead_of_no_plan() {
        // ADR-420: a stated persisted plan outside the run
        // registry, or under a backup or case-variant name
        // inside it, used to read as no plan beside an absent
        // canonical file and as nothing beside a coherent
        // one, so plan-status reported no plan and the runs
        // list an empty registry while the stated plan never
        // bound. A plan input file states no persisted plan
        // and stays unjudged.
        let root = temp_root();
        let steps = parse_plan_steps(vec![step("code", "one")]).unwrap();
        let plan = create_plan(&root, steps).unwrap();
        let canonical = plan_path(&root, &plan.plan_id);
        std::fs::write(root.join("plan.json"), "{\"steps\":[]}").unwrap();
        std::fs::write(root.join("my.plan.json"), "{}").unwrap();
        assert!(load_plan(&root, &plan.plan_id).is_ok());
        for stated in [
            format!("{}.plan.json", plan.plan_id),
            format!(".ai/{}.plan.json", plan.plan_id),
            format!(".ai/agent_runs/{}.plan.json.bak", plan.plan_id),
            format!(".ai/agent_runs/{}.PLAN.JSON", plan.plan_id.to_uppercase()),
        ] {
            if cfg!(windows) && stated.ends_with(".PLAN.JSON") {
                continue;
            }
            std::fs::copy(&canonical, root.join(&stated)).unwrap();
            let error = load_plan(&root, &plan.plan_id).unwrap_err();
            assert_eq!(error.code, "plan_misplaced", "{stated}");
            assert!(
                error.message.contains(&format!("`{stated}`")),
                "{stated} -> {}",
                error.message
            );
            let scan = crate::agent_runs::scan_run_records(&root);
            assert!(
                scan.unreadable
                    .iter()
                    .any(|record| { record.message.contains(stated.rsplit('/').next().unwrap()) }),
                "{stated} -> {:?}",
                scan.unreadable
            );
            std::fs::remove_file(root.join(&stated)).unwrap();
        }
        // Beside no canonical plan, the stated copy is named
        // instead of a bare no-plan verdict.
        std::fs::rename(
            &canonical,
            root.join(format!(".ai/{}.plan.json", plan.plan_id)),
        )
        .unwrap();
        let error = load_plan(&root, &plan.plan_id).unwrap_err();
        assert_eq!(error.code, "plan_misplaced");
        assert!(
            error
                .message
                .contains(&format!("`.ai/{}.plan.json`", plan.plan_id)),
            "{}",
            error.message
        );
        std::fs::remove_dir_all(&root).ok();
    }

    #[test]
    fn load_rejects_path_traversal_ids() {
        let root = temp_root();
        assert_eq!(
            load_plan(&root, "../secret").unwrap_err().code,
            "invalid_plan_id"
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
        // ADR-518: the refusal happened before any run
        // record existed, so the step states no run id
        // instead of the empty identity ADR-478 withholds.
        assert_eq!(result.steps[0].run_id, None);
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

        let audit = "{\"timestamp_ms\":1,\"action\":\"{\\\"type\\\":\\\"screenshot\\\"}\",\"target_app\":\"a\",\"window_title\":\"t\",\"coordinates\":null,\"decision\":\"allowed\",\"approver\":null,\"verified\":true,\"before_hash\":null,\"after_hash\":7,\"note\":1,\"note\":2}\n";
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

    #[test]
    fn incoherent_plan_record_fails_closed() {
        // ADR-300: load_plan checked only the step cap and
        // the file identity, so a crafted plan could state
        // done beside pending steps, awaiting_caller with
        // no needs-caller step, a finished time on a live
        // plan, an error on a done plan, duplicate step
        // ids, an unknown role/mode the runner silently
        // reinterpreted, or a total cost no step sum makes.
        let root = temp_root();
        let base = serde_json::json!({
            "plan_id": "plan-coherence",
            "status": "pending",
            "steps": [
                {"id": "step-1", "role": "code", "task": "one", "status": "pending"},
                {"id": "step-2", "role": "code", "task": "two", "status": "pending"}
            ],
            "created_at_ms": 1000,
            "total_cost_micros": 0
        });
        let write = |value: &serde_json::Value| {
            let path = plan_path(&root, "plan-coherence");
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(&path, value.to_string()).unwrap();
        };
        let mut cases: Vec<(serde_json::Value, &str)> = Vec::new();
        let mut case = |mutate: &dyn Fn(&mut serde_json::Value), needle: &'static str| {
            let mut value = base.clone();
            mutate(&mut value);
            cases.push((value, needle));
        };
        // Terminal status beside unfinished steps / no finish.
        case(
            &|v| {
                v["status"] = "done".into();
                v["finished_at_ms"] = 2000.into();
            },
            "done",
        );
        case(
            &|v| {
                v["status"] = "done".into();
                v["steps"][0]["status"] = "done".into();
                v["steps"][1]["status"] = "done".into();
            },
            "finished",
        );
        case(
            &|v| {
                v["status"] = "failed".into();
                v["finished_at_ms"] = 2000.into();
            },
            "failed",
        );
        case(
            &|v| {
                v["status"] = "cancelled".into();
                v["finished_at_ms"] = 2000.into();
            },
            "cancelled",
        );
        // Live status beside terminal fields.
        case(
            &|v| {
                v["finished_at_ms"] = 2000.into();
            },
            "finished",
        );
        case(
            &|v| {
                v["error"] = "boom".into();
            },
            "error",
        );
        case(
            &|v| {
                v["status"] = "running".into();
                v["finished_at_ms"] = 500.into();
            },
            "finished",
        );
        // Awaiting with nobody to submit, and two waiters.
        case(
            &|v| {
                v["status"] = "awaiting_caller".into();
            },
            "needs_caller",
        );
        case(
            &|v| {
                v["status"] = "awaiting_caller".into();
                v["steps"][0]["status"] = "needs_caller".into();
                v["steps"][1]["status"] = "needs_caller".into();
            },
            "needs_caller",
        );
        // Step order no sequential writer leaves.
        case(
            &|v| {
                v["steps"][1]["status"] = "done".into();
            },
            "order",
        );
        case(
            &|v| {
                v["steps"][0]["status"] = "skipped".into();
            },
            "skipped",
        );
        case(
            &|v| {
                v["steps"][0]["status"] = "failed".into();
            },
            "failed",
        );
        // Step fields disagreeing with the step status.
        case(
            &|v| {
                v["steps"][0]["status"] = "done".into();
                v["steps"][0]["error"] = "boom".into();
            },
            "error",
        );
        case(
            &|v| {
                v["steps"][0]["run_id"] = "run-1".into();
            },
            "pending",
        );
        case(
            &|v| {
                v["steps"][0]["cost_micros"] = 5.into();
                v["total_cost_micros"] = 5.into();
            },
            "pending",
        );
        case(
            &|v| {
                v["steps"][0]["outcome_summary"] = "did it".into();
            },
            "outcome",
        );
        // Identity / vocabulary / arithmetic.
        case(
            &|v| {
                v["steps"][1]["id"] = "step-1".into();
            },
            "twice",
        );
        case(
            &|v| {
                v["steps"][0]["role"] = "wizard".into();
            },
            "role",
        );
        case(
            &|v| {
                v["steps"][0]["mode"] = "yolo".into();
            },
            "mode",
        );
        case(
            &|v| {
                v["steps"][0]["task"] = "   ".into();
            },
            "task",
        );
        case(
            &|v| {
                v["steps"] = serde_json::json!([]);
            },
            "step",
        );
        case(
            &|v| {
                v["total_cost_micros"] = 99.into();
            },
            "total_cost_micros",
        );
        case(
            &|v| {
                v["files_touched"] = serde_json::json!(["a.rs", "a.rs"]);
            },
            "files_touched",
        );
        for (value, needle) in &cases {
            write(value);
            let err = load_plan(&root, "plan-coherence").unwrap_err();
            assert!(
                err.message.contains(needle),
                "case {value}: {} (want {needle})",
                err.message
            );
        }
        // Survivors: every shape an honest writer leaves.
        let mut survivors: Vec<serde_json::Value> = vec![base.clone()];
        let mut survivor = |mutate: &dyn Fn(&mut serde_json::Value)| {
            let mut value = base.clone();
            mutate(&mut value);
            survivors.push(value);
        };
        // Caller submitted the last step: pending, all done.
        survivor(&|v| {
            v["steps"][0]["status"] = "done".into();
            v["steps"][1]["status"] = "done".into();
            v["steps"][1]["outcome_summary"] = "did it".into();
        });
        survivor(&|v| {
            v["status"] = "awaiting_caller".into();
            v["steps"][0]["status"] = "needs_caller".into();
        });
        survivor(&|v| {
            v["status"] = "failed".into();
            v["finished_at_ms"] = 2000.into();
            v["error"] = "boom".into();
            v["error_kind"] = "caller_step_failed".into();
            v["steps"][0]["status"] = "failed".into();
            v["steps"][0]["error"] = "boom".into();
            // ADR-568: the failed step states the same
            // ending the plan states.
            v["steps"][0]["error_kind"] = "caller_step_failed".into();
            v["steps"][0]["outcome_summary"] = "boom".into();
        });
        survivor(&|v| {
            v["status"] = "done".into();
            v["finished_at_ms"] = 2000.into();
            v["steps"][0]["status"] = "done".into();
            v["steps"][1]["status"] = "done".into();
        });
        survivor(&|v| {
            v["status"] = "cancelled".into();
            v["finished_at_ms"] = 2000.into();
            v["steps"][0]["status"] = "done".into();
            v["steps"][1]["status"] = "skipped".into();
        });
        // Retry of a failed plan, mid-run: running beside
        // the failed step it is re-running.
        survivor(&|v| {
            v["status"] = "running".into();
            v["steps"][0]["status"] = "failed".into();
            v["steps"][0]["error"] = "boom".into();
        });
        // Cancelling that crashed retry: failed stays,
        // the rest skip.
        survivor(&|v| {
            v["status"] = "cancelled".into();
            v["finished_at_ms"] = 2000.into();
            v["steps"][0]["status"] = "failed".into();
            v["steps"][0]["error"] = "boom".into();
            v["steps"][1]["status"] = "skipped".into();
        });
        for value in &survivors {
            write(value);
            load_plan(&root, "plan-coherence")
                .unwrap_or_else(|e| panic!("survivor {value}: {}", e.message));
        }
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn plan_files_must_state_every_step_file() {
        // ADR-517: plan steps must sum to the plan total
        // (ADR-300), but the plan's files_touched was never
        // judged against the steps': a crafted plan whose
        // done step touched src/a.rs beside a plan stating
        // no files touched loaded clean, and plan status /
        // result certified the empty list a Boss reads to
        // learn what changed. The writer appends every
        // step result's and caller outcome's files to the
        // plan list as it records the step, so every stated
        // step file is stated at plan level; the plan list
        // may hold more (a retry supersedes a step's files,
        // the plan list is append-only), which is why this
        // is a subset bound, not equality. A blank entry
        // names no file: the outcome boundary already
        // refuses one.
        let root = temp_root();
        let base = serde_json::json!({
            "plan_id": "plan-files",
            "status": "pending",
            "steps": [
                {"id": "step-1", "role": "code", "task": "one", "status": "done",
                 "files_touched": ["src/a.rs"]},
                {"id": "step-2", "role": "code", "task": "two", "status": "pending"}
            ],
            "created_at_ms": 1000,
            "total_cost_micros": 0,
            "files_touched": ["src/a.rs"]
        });
        let write = |value: &serde_json::Value| {
            let path = plan_path(&root, "plan-files");
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(&path, value.to_string()).unwrap();
        };
        let mut cases: Vec<(serde_json::Value, &str)> = Vec::new();
        let mut case = |mutate: &dyn Fn(&mut serde_json::Value), needle: &'static str| {
            let mut value = base.clone();
            mutate(&mut value);
            cases.push((value, needle));
        };
        // Done step touched a file the plan never states.
        case(&|v| v["files_touched"] = serde_json::json!([]), "src/a.rs");
        // One of two step files missing at plan level.
        case(
            &|v| v["steps"][0]["files_touched"] = serde_json::json!(["src/a.rs", "src/b.rs"]),
            "src/b.rs",
        );
        // A blank entry names no file, at either level.
        case(
            &|v| {
                v["steps"][0]["files_touched"] = serde_json::json!([""]);
                v["files_touched"] = serde_json::json!([""]);
            },
            "blank",
        );
        case(
            &|v| v["files_touched"] = serde_json::json!(["src/a.rs", "  "]),
            "blank",
        );
        // ADR-568: a step states each touched file once.
        case(
            &|v| v["steps"][0]["files_touched"] = serde_json::json!(["src/a.rs", "src/a.rs"]),
            "twice",
        );
        for (value, needle) in &cases {
            write(value);
            let err = load_plan(&root, "plan-files").unwrap_err();
            assert!(
                err.message.contains(needle),
                "case {value}: {} (want {needle})",
                err.message
            );
        }
        // Survivors: the exact union, the append-only
        // superset a retry leaves, and a needs-caller retry
        // still stating its failed attempt's files.
        let mut survivors: Vec<serde_json::Value> = vec![base.clone()];
        let mut survivor = |mutate: &dyn Fn(&mut serde_json::Value)| {
            let mut value = base.clone();
            mutate(&mut value);
            survivors.push(value);
        };
        survivor(&|v| v["files_touched"] = serde_json::json!(["src/old.rs", "src/a.rs"]));
        survivor(&|v| {
            v["status"] = "awaiting_caller".into();
            v["steps"][0]["status"] = "needs_caller".into();
            v["steps"][1]["status"] = "pending".into();
        });
        for value in &survivors {
            write(value);
            load_plan(&root, "plan-files")
                .unwrap_or_else(|e| panic!("survivor {value}: {}", e.message));
        }
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn plan_step_run_ids_must_state_one_run_each() {
        // ADR-518: the plan's files must state every step's
        // files (ADR-517), but a step's run_id was never
        // judged as an identity: a crafted plan whose two
        // done steps state the same run loaded clean, and
        // plan status/result certified both steps done by
        // the one run a Boss then inspects for two tasks'
        // work; a blank or traversal run_id, or the plan's
        // own id stated as a step's run, certified an
        // identity no run record can carry (ADR-179). The
        // writer gives every model step its own generated
        // run (the sub-request states no run id), a retry
        // overwrites the same step's run_id, and a caller
        // outcome keeps the failed model attempt's run_id
        // on that one step, so a stated run_id is always a
        // valid id, never the plan's, and never a second
        // step's.
        let root = temp_root();
        let base = serde_json::json!({
            "plan_id": "plan-run-ids",
            "status": "pending",
            "steps": [
                {"id": "step-1", "role": "code", "task": "one", "status": "done",
                 "run_id": "run-aaa"},
                {"id": "step-2", "role": "code", "task": "two", "status": "done",
                 "run_id": "run-bbb"},
                {"id": "step-3", "role": "code", "task": "three", "status": "pending"}
            ],
            "created_at_ms": 1000,
            "total_cost_micros": 0,
            "files_touched": []
        });
        let write = |value: &serde_json::Value| {
            let path = plan_path(&root, "plan-run-ids");
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(&path, value.to_string()).unwrap();
        };
        // ADR-552: the stated runs state agreeing
        // records, so this test judges identity alone:
        // run-aaa finished step-1's task, run-bbb is
        // the failed attempt step-2 keeps beside the
        // caller, and my-run_1 is the plain valid id.
        {
            use crate::agent_runs::{save_record, RunRecord, RunStatus};
            std::fs::create_dir_all(runs_dir(&root)).unwrap();
            for (run_id, task, status) in [
                ("run-aaa", "one", RunStatus::Ok),
                ("run-bbb", "two", RunStatus::Error),
                ("my-run_1", "one", RunStatus::Ok),
            ] {
                let mut record = RunRecord::new(run_id, task, "code");
                record.status = status;
                record.finished_at_ms = Some(record.started_at_ms);
                if status == RunStatus::Error {
                    record.error = Some("boom".to_string());
                    record.error_kind = Some("error".to_string());
                }
                save_record(&root, &record).unwrap();
            }
        }
        let mut cases: Vec<(serde_json::Value, &str)> = Vec::new();
        let mut case = |mutate: &dyn Fn(&mut serde_json::Value), needle: &'static str| {
            let mut value = base.clone();
            mutate(&mut value);
            cases.push((value, needle));
        };
        // Two done steps stating the one run.
        case(&|v| v["steps"][1]["run_id"] = "run-aaa".into(), "run-aaa");
        // A blank run identity.
        case(&|v| v["steps"][0]["run_id"] = "".into(), "run_id");
        // A traversal identity no run record can carry.
        case(&|v| v["steps"][0]["run_id"] = "../escape".into(), "run_id");
        // The plan's own id stated as a step's run.
        case(
            &|v| v["steps"][0]["run_id"] = "plan-run-ids".into(),
            "plan-run-ids",
        );
        for (value, needle) in &cases {
            write(value);
            let err = load_plan(&root, "plan-run-ids").unwrap_err();
            assert!(
                err.message.contains(needle),
                "case {value}: {} (want {needle})",
                err.message
            );
        }
        // Survivors: distinct model runs, a caller-done step
        // stating no run beside a model step, a needs-caller
        // retry still stating its failed attempt's run, a
        // cancelled plan whose skipped step keeps that run,
        // and a plain valid id (the bound is validity, not
        // the generated prefix).
        let mut survivors: Vec<serde_json::Value> = vec![base.clone()];
        let mut survivor = |mutate: &dyn Fn(&mut serde_json::Value)| {
            let mut value = base.clone();
            mutate(&mut value);
            survivors.push(value);
        };
        survivor(&|v| {
            v["steps"][0].as_object_mut().unwrap().remove("run_id");
            v["steps"][0]["outcome_summary"] = "caller did it".into();
        });
        survivor(&|v| {
            v["status"] = "awaiting_caller".into();
            v["steps"][1]["status"] = "needs_caller".into();
        });
        survivor(&|v| {
            v["status"] = "cancelled".into();
            v["finished_at_ms"] = 2000.into();
            v["steps"][1]["status"] = "skipped".into();
            v["steps"][2]["status"] = "skipped".into();
        });
        survivor(&|v| v["steps"][0]["run_id"] = "my-run_1".into());
        // A step refused before its run record existed
        // states no run id (ADR-478/518).
        survivor(&|v| {
            v["status"] = "failed".into();
            v["finished_at_ms"] = 2000.into();
            v["error"] = "workspace busy".into();
            v["error_kind"] = "workspace_busy".into();
            v["steps"][1]["status"] = "failed".into();
            v["steps"][1]["error"] = "workspace busy".into();
            v["steps"][1]["error_kind"] = "workspace_busy".into();
            v["steps"][1].as_object_mut().unwrap().remove("run_id");
        });
        for value in &survivors {
            write(value);
            load_plan(&root, "plan-run-ids")
                .unwrap_or_else(|e| panic!("survivor {value}: {}", e.message));
        }
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn plan_step_run_record_must_state_the_same_work() {
        // ADR-552: a step's run_id must state one run
        // (ADR-518), but the plan was never judged
        // against that run's record: a crafted plan
        // whose done step states a valid run id whose
        // record states another task, mode, cost, or
        // file set loaded clean, and plan status and
        // result certified the step's story beside a
        // record telling another. The writer runs each
        // model step as its own run over the step's
        // task in the step's mode and records the
        // result's cost, files, and error verbatim, so
        // a stated run_id names a readable terminal
        // record stating the same task and mode; a
        // model-done step's record is ok, a model-
        // failed step's record states the same error,
        // and a needs-caller or skipped step keeping
        // its failed attempt states that attempt's
        // cost and files beside its non-ok ending. A
        // caller outcome keeps the failed attempt's
        // run_id while its cost and files are the
        // caller's own, so those two fields are not
        // judged beside a caller outcome; a caller
        // outcome that omitted its summary beside a
        // failed attempt is indistinguishable from
        // that shape and binds the same way.
        use crate::agent_runs::{save_record, RunRecord, RunStatus};
        let root = temp_root();
        #[derive(Clone)]
        struct Spec {
            status: &'static str,
            task: &'static str,
            mode: &'static str,
            cost: u64,
            files: Vec<&'static str>,
            error: Option<&'static str>,
            kind: Option<&'static str>,
        }
        let ok_record = Spec {
            status: "ok",
            task: "one",
            mode: "code",
            cost: 500,
            files: vec!["src/a.rs"],
            error: None,
            kind: None,
        };
        let failed_record = Spec {
            status: "error",
            error: Some("boom"),
            kind: Some("error"),
            ..ok_record.clone()
        };
        let base = serde_json::json!({
            "plan_id": "plan-cross-record",
            "status": "pending",
            "steps": [
                {"id": "step-1", "role": "code", "task": "one", "status": "done",
                 "run_id": "run-aaa", "cost_micros": 500,
                 "files_touched": ["src/a.rs"]},
                {"id": "step-2", "role": "code", "task": "two", "status": "pending"}
            ],
            "created_at_ms": 1000,
            "total_cost_micros": 500,
            "files_touched": ["src/a.rs"]
        });
        let write_plan = |value: &serde_json::Value| {
            let path = plan_path(&root, "plan-cross-record");
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(&path, value.to_string()).unwrap();
        };
        let seed_record = |spec: &Option<Spec>| {
            let path = runs_dir(&root).join("run-aaa.json");
            let _ = std::fs::remove_file(&path);
            let Some(spec) = spec else { return };
            std::fs::create_dir_all(runs_dir(&root)).unwrap();
            if spec.status == "corrupt" {
                std::fs::write(&path, "not json").unwrap();
                return;
            }
            let mut record = RunRecord::new("run-aaa", spec.task, spec.mode);
            record.status = match spec.status {
                "ok" => RunStatus::Ok,
                "error" => RunStatus::Error,
                _ => RunStatus::Running,
            };
            if spec.status != "running" {
                record.finished_at_ms = Some(record.started_at_ms);
            }
            record.cost_micros = spec.cost;
            record.measured_cost_micros = Some(spec.cost);
            record.files_touched = spec.files.iter().map(|f| f.to_string()).collect();
            record.error = spec.error.map(str::to_string);
            record.error_kind = spec.kind.map(str::to_string);
            save_record(&root, &record).unwrap();
        };
        type Mutate = Box<dyn Fn(&mut serde_json::Value)>;
        let mut cases: Vec<(Mutate, Option<Spec>, &'static str)> = Vec::new();
        let mut case = |mutate: Mutate, spec: Option<Spec>, needle: &'static str| {
            cases.push((mutate, spec, needle));
        };
        // A stated run with no record, and with a
        // corrupt one.
        case(Box::new(|_| {}), None, "run-aaa");
        case(
            Box::new(|_| {}),
            Some(Spec {
                status: "corrupt",
                ..ok_record.clone()
            }),
            "run-aaa",
        );
        // The record states another task, mode, cost,
        // or file set than the step it supposedly ran.
        case(
            Box::new(|_| {}),
            Some(Spec {
                task: "another task",
                ..ok_record.clone()
            }),
            "task",
        );
        case(
            Box::new(|_| {}),
            Some(Spec {
                mode: "debug",
                ..ok_record.clone()
            }),
            "mode",
        );
        case(
            Box::new(|_| {}),
            Some(Spec {
                cost: 900,
                ..ok_record.clone()
            }),
            "cost",
        );
        case(
            Box::new(|_| {}),
            Some(Spec {
                files: vec!["src/b.rs"],
                ..ok_record.clone()
            }),
            "files",
        );
        // A record still running states no ending a
        // finished step could record.
        case(
            Box::new(|_| {}),
            Some(Spec {
                status: "running",
                ..ok_record.clone()
            }),
            "running",
        );
        // A caller outcome beside the ok record no
        // caller outcome can keep.
        case(
            Box::new(|v| v["steps"][0]["outcome_summary"] = "caller did it".into()),
            Some(ok_record.clone()),
            "outcome",
        );
        // A model-failed step beside an ok record, and
        // beside a record stating another error.
        let failed_plan: Mutate = Box::new(|v| {
            v["status"] = "failed".into();
            v["finished_at_ms"] = 2000.into();
            v["error"] = "boom".into();
            v["error_kind"] = "error".into();
            v["steps"][0]["status"] = "failed".into();
            v["steps"][0]["error"] = "boom".into();
            v["steps"][0]["error_kind"] = "error".into();
        });
        case(
            Box::new(move |v| failed_plan(v)),
            Some(ok_record.clone()),
            "ok",
        );
        case(
            Box::new(|v| {
                v["status"] = "failed".into();
                v["finished_at_ms"] = 2000.into();
                v["error"] = "boom".into();
                v["error_kind"] = "error".into();
                v["steps"][0]["status"] = "failed".into();
                v["steps"][0]["error"] = "boom".into();
                v["steps"][0]["error_kind"] = "error".into();
            }),
            Some(Spec {
                error: Some("another boom"),
                ..failed_record.clone()
            }),
            "error",
        );
        case(
            Box::new(|v| {
                v["status"] = "failed".into();
                v["finished_at_ms"] = 2000.into();
                v["error"] = "boom".into();
                v["error_kind"] = "error".into();
                v["steps"][0]["status"] = "failed".into();
                v["steps"][0]["error"] = "boom".into();
                v["steps"][0]["error_kind"] = "error".into();
            }),
            Some(Spec {
                kind: Some("scope_denied"),
                ..failed_record.clone()
            }),
            "error_kind",
        );
        // A needs-caller or skipped step keeping an ok
        // run: the attempt it keeps failed, or it
        // would not need the caller.
        case(
            Box::new(|v| {
                v["status"] = "awaiting_caller".into();
                v["steps"][0]["status"] = "needs_caller".into();
            }),
            Some(ok_record.clone()),
            "ok",
        );
        case(
            Box::new(|v| {
                v["status"] = "cancelled".into();
                v["finished_at_ms"] = 2000.into();
                v["steps"][0]["status"] = "skipped".into();
                v["steps"][1]["status"] = "skipped".into();
            }),
            Some(ok_record.clone()),
            "ok",
        );
        // A caller-failed step beside an ok record,
        // and one whose error is not its summary.
        case(
            Box::new(|v| {
                v["status"] = "failed".into();
                v["finished_at_ms"] = 2000.into();
                v["error"] = "caller boom".into();
                v["error_kind"] = "caller_step_failed".into();
                v["steps"][0]["status"] = "failed".into();
                v["steps"][0]["error"] = "caller boom".into();
                v["steps"][0]["error_kind"] = "caller_step_failed".into();
                v["steps"][0]["outcome_summary"] = "caller boom".into();
            }),
            Some(ok_record.clone()),
            "ok",
        );
        case(
            Box::new(|v| {
                v["status"] = "failed".into();
                v["finished_at_ms"] = 2000.into();
                v["error"] = "one story".into();
                v["error_kind"] = "caller_step_failed".into();
                v["steps"][0]["status"] = "failed".into();
                v["steps"][0]["error"] = "one story".into();
                v["steps"][0]["error_kind"] = "caller_step_failed".into();
                v["steps"][0]["outcome_summary"] = "another story".into();
            }),
            Some(failed_record.clone()),
            "outcome",
        );
        let mut loaded_clean = 0usize;
        for (mutate, spec, needle) in &cases {
            let mut value = base.clone();
            mutate(&mut value);
            write_plan(&value);
            seed_record(spec);
            match load_plan(&root, "plan-cross-record") {
                Ok(_) => loaded_clean += 1,
                Err(err) => assert!(
                    err.message.contains(needle),
                    "case {value}: {} (want {needle})",
                    err.message
                ),
            }
        }
        assert_eq!(
            loaded_clean, 0,
            "every impossible cross-record shape refuses"
        );
        // Survivors: every shape an honest writer
        // leaves.
        let mut survivors: Vec<(Mutate, Option<Spec>)> = Vec::new();
        let mut survivor = |mutate: Mutate, spec: Option<Spec>| {
            survivors.push((mutate, spec));
        };
        survivor(Box::new(|_| {}), Some(ok_record.clone()));
        survivor(
            Box::new(|v| {
                v["status"] = "failed".into();
                v["finished_at_ms"] = 2000.into();
                v["error"] = "boom".into();
                v["error_kind"] = "error".into();
                v["steps"][0]["status"] = "failed".into();
                v["steps"][0]["error"] = "boom".into();
                v["steps"][0]["error_kind"] = "error".into();
            }),
            Some(failed_record.clone()),
        );
        survivor(
            Box::new(|v| {
                v["status"] = "awaiting_caller".into();
                v["steps"][0]["status"] = "needs_caller".into();
            }),
            Some(failed_record.clone()),
        );
        survivor(
            Box::new(|v| {
                v["status"] = "cancelled".into();
                v["finished_at_ms"] = 2000.into();
                v["steps"][0]["status"] = "skipped".into();
                v["steps"][1]["status"] = "skipped".into();
            }),
            Some(failed_record.clone()),
        );
        // Caller outcomes keep the failed attempt's
        // run while stating the caller's cost and
        // files, summary stated or omitted.
        survivor(
            Box::new(|v| {
                v["steps"][0]["cost_micros"] = 700.into();
                v["steps"][0]["files_touched"] = serde_json::json!(["src/caller.rs"]);
                v["steps"][0]["outcome_summary"] = "caller did it".into();
                v["total_cost_micros"] = 700.into();
                v["files_touched"] = serde_json::json!(["src/a.rs", "src/caller.rs"]);
            }),
            Some(failed_record.clone()),
        );
        survivor(
            Box::new(|v| {
                v["steps"][0]["cost_micros"] = 700.into();
                v["steps"][0]["files_touched"] = serde_json::json!(["src/caller.rs"]);
                v["total_cost_micros"] = 700.into();
                v["files_touched"] = serde_json::json!(["src/a.rs", "src/caller.rs"]);
            }),
            Some(failed_record.clone()),
        );
        survivor(
            Box::new(|v| {
                v["status"] = "failed".into();
                v["finished_at_ms"] = 2000.into();
                v["error"] = "caller boom".into();
                v["error_kind"] = "caller_step_failed".into();
                v["steps"][0]["status"] = "failed".into();
                v["steps"][0]["error"] = "caller boom".into();
                v["steps"][0]["error_kind"] = "caller_step_failed".into();
                v["steps"][0]["outcome_summary"] = "caller boom".into();
                v["steps"][0]["cost_micros"] = 700.into();
                v["steps"][0]["files_touched"] = serde_json::json!(["src/caller.rs"]);
                v["total_cost_micros"] = 700.into();
                v["files_touched"] = serde_json::json!(["src/a.rs", "src/caller.rs"]);
            }),
            Some(failed_record.clone()),
        );
        // The mode a step derives from its role, and
        // the mode it states outright.
        survivor(
            Box::new(|v| {
                v["steps"][0]["role"] = "chat".into();
                v["steps"][0]["cost_micros"] = 0.into();
                v["steps"][0]["files_touched"] = serde_json::json!([]);
                v["total_cost_micros"] = 0.into();
                v["files_touched"] = serde_json::json!([]);
            }),
            Some(Spec {
                mode: "chat",
                cost: 0,
                files: vec![],
                ..ok_record.clone()
            }),
        );
        survivor(
            Box::new(|v| v["steps"][0]["mode"] = "debug".into()),
            Some(Spec {
                mode: "debug",
                ..ok_record.clone()
            }),
        );
        for (mutate, spec) in &survivors {
            let mut value = base.clone();
            mutate(&mut value);
            write_plan(&value);
            seed_record(spec);
            load_plan(&root, "plan-cross-record")
                .unwrap_or_else(|e| panic!("survivor {value}: {}", e.message));
        }
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn plan_must_state_an_ending_its_writer_stamped() {
        // ADR-568: the plan and step error fields state
        // the one ending the writer stamped on both.
        fn failed_plan() -> PlanRecord {
            PlanRecord {
                plan_id: "plan-ending".to_string(),
                status: PlanStatus::Failed,
                steps: vec![PlanStepRecord {
                    id: "step-1".to_string(),
                    role: "code".to_string(),
                    task: "do it".to_string(),
                    mode: None,
                    status: PlanStepStatus::Failed,
                    run_id: Some("run-ending".to_string()),
                    cost_micros: 0,
                    files_touched: vec!["a.rs".to_string()],
                    error: Some("boom".to_string()),
                    error_kind: Some("error".to_string()),
                    outcome_summary: None,
                }],
                created_at_ms: 1_000,
                finished_at_ms: Some(2_000),
                total_cost_micros: 0,
                files_touched: vec!["a.rs".to_string()],
                error: Some("boom".to_string()),
                error_kind: Some("error".to_string()),
            }
        }
        let mut refused: Vec<PlanRecord> = Vec::new();
        // The plan states another ending than its failed step.
        let mut plan = failed_plan();
        plan.error = Some("another boom".to_string());
        refused.push(plan);
        let mut plan = failed_plan();
        plan.error_kind = Some("scope_denied".to_string());
        refused.push(plan);
        let mut plan = failed_plan();
        plan.error = None;
        refused.push(plan);
        // A blank error, kind, or outcome summary names nothing.
        let mut plan = failed_plan();
        plan.error = Some("  ".to_string());
        plan.steps[0].error = Some("  ".to_string());
        refused.push(plan);
        let mut plan = failed_plan();
        plan.error_kind = Some(" error".to_string());
        plan.steps[0].error_kind = Some(" error".to_string());
        refused.push(plan);
        let mut plan = failed_plan();
        plan.steps[0].outcome_summary = Some(" ".to_string());
        refused.push(plan);
        // A step states a touched file twice.
        let mut plan = failed_plan();
        plan.steps[0].files_touched = vec!["a.rs".to_string(), "a.rs".to_string()];
        refused.push(plan);
        for (index, plan) in refused.iter().enumerate() {
            assert!(
                validate_plan_shape(plan).is_err(),
                "seeded plan {index} validated clean: {plan:?}"
            );
        }
        // Stated histories bind: model failure, caller
        // failure with and without its summary, caller done.
        let mut bound: Vec<PlanRecord> = Vec::new();
        bound.push(failed_plan());
        let mut plan = failed_plan();
        plan.error = Some("caller could not".to_string());
        plan.error_kind = Some("caller_step_failed".to_string());
        plan.steps[0].error = Some("caller could not".to_string());
        plan.steps[0].error_kind = Some("caller_step_failed".to_string());
        plan.steps[0].outcome_summary = Some("caller could not".to_string());
        bound.push(plan);
        let mut plan = failed_plan();
        plan.error = None;
        plan.error_kind = Some("caller_step_failed".to_string());
        plan.steps[0].error = None;
        plan.steps[0].error_kind = Some("caller_step_failed".to_string());
        bound.push(plan);
        let mut plan = failed_plan();
        plan.status = PlanStatus::Pending;
        plan.finished_at_ms = None;
        plan.error = None;
        plan.error_kind = None;
        plan.steps[0].status = PlanStepStatus::Done;
        plan.steps[0].error = None;
        plan.steps[0].error_kind = None;
        plan.steps[0].outcome_summary = Some("did it".to_string());
        bound.push(plan);
        for (index, plan) in bound.iter().enumerate() {
            assert!(
                validate_plan_shape(plan).is_ok(),
                "stated plan {index} refused: {:?}",
                validate_plan_shape(plan)
            );
        }
        // The caller outcome boundary refuses a repeated
        // file instead of recording it twice.
        let root = temp_root();
        let mut plan = failed_plan();
        plan.status = PlanStatus::AwaitingCaller;
        plan.finished_at_ms = None;
        plan.error = None;
        plan.error_kind = None;
        plan.steps[0].status = PlanStepStatus::NeedsCaller;
        plan.steps[0].error = None;
        plan.steps[0].error_kind = None;
        plan.steps[0].run_id = None;
        plan.steps[0].files_touched = Vec::new();
        plan.files_touched = Vec::new();
        save_plan(&root, &plan).unwrap();
        let outcome = PlanStepOutcome {
            status: Some("ok".to_string()),
            summary: Some("did it".to_string()),
            files_touched: vec!["a.rs".to_string(), "a.rs".to_string()],
            cost_micros: Some(0),
        };
        let err = submit_plan_step_outcome(&root, &plan.plan_id, outcome).unwrap_err();
        assert_eq!(err.code, "invalid_outcome");
        std::fs::remove_dir_all(&root).ok();
    }

    #[test]
    fn plan_files_must_stay_inside_the_workspace() {
        // ADR-591: the plan twin of the stated write
        // path ADR-590 judges, its named residual.
        // The plan validator judged the touched-file
        // lists for blank, repeated, and unstated
        // entries (ADR-517/568), never the paths, and
        // the caller-outcome boundary refused only a
        // blank or repeated entry, so a crafted plan
        // stating ../outside.rs or /etc/passwd, and a
        // caller outcome attesting the same, loaded
        // and recorded clean, and plan status
        // certified a write outside the workspace.
        // A model step states its run record's
        // confined files and a caller step states
        // the workspace files it touched, so an
        // escaped entry is a shape no writer leaves;
        // a stated workspace-relative file binds.
        fn done_plan(files: Vec<&str>) -> PlanRecord {
            PlanRecord {
                plan_id: "plan-files".to_string(),
                status: PlanStatus::Pending,
                steps: vec![PlanStepRecord {
                    id: "step-1".to_string(),
                    role: "code".to_string(),
                    task: "do it".to_string(),
                    mode: None,
                    status: PlanStepStatus::Done,
                    run_id: None,
                    cost_micros: 0,
                    files_touched: files.iter().map(|file| file.to_string()).collect(),
                    error: None,
                    error_kind: None,
                    outcome_summary: Some("did it".to_string()),
                }],
                created_at_ms: 1_000,
                finished_at_ms: None,
                total_cost_micros: 0,
                files_touched: files.iter().map(|file| file.to_string()).collect(),
                error: None,
                error_kind: None,
            }
        }
        for files in [
            vec!["../outside.rs"],
            vec!["/etc/passwd"],
            vec!["src/a.rs", "C:\\outside.rs"],
            vec!["src/a.rs:stream"],
            vec!["."],
        ] {
            assert!(
                validate_plan_shape(&done_plan(files.clone())).is_err(),
                "escaped plan files validated clean: {files:?}"
            );
        }
        // The plan list alone stating an escaped file
        // no step states refuses the same way.
        let mut plan = done_plan(vec!["src/a.rs"]);
        plan.files_touched.push("../outside.rs".to_string());
        assert!(validate_plan_shape(&plan).is_err());
        validate_plan_shape(&done_plan(vec!["src/a.rs", ".env"])).unwrap();
        // The caller outcome boundary refuses an
        // escaped attested file instead of recording
        // it, naming the workspace-relative shape.
        let root = temp_root();
        let mut plan = done_plan(vec![]);
        plan.status = PlanStatus::AwaitingCaller;
        plan.steps[0].status = PlanStepStatus::NeedsCaller;
        plan.steps[0].outcome_summary = None;
        save_plan(&root, &plan).unwrap();
        let outcome = PlanStepOutcome {
            status: Some("ok".to_string()),
            summary: Some("did it".to_string()),
            files_touched: vec!["../outside.rs".to_string()],
            cost_micros: Some(0),
        };
        let err = submit_plan_step_outcome(&root, &plan.plan_id, outcome).unwrap_err();
        assert_eq!(err.code, "invalid_outcome");
        std::fs::remove_dir_all(&root).ok();
    }

    #[test]
    fn plan_step_must_state_an_error_kind_its_writer_stamped() {
        // ADR-573: the plan-step kind vocabulary
        // ADR-568 and ADR-571 named as their residual.
        // The plan judged a stated kind's shape and
        // that plan and step state one ending, never
        // the kind itself: a crafted failed plan
        // stating an invented kind, a model kind
        // beside no run, a pre-record refusal kind
        // beside a run, a caller kind beside another
        // summary, and a model kind beside a caller
        // summary validated clean, and plan status
        // certified an ending no writer stamped. The
        // writer shape: a model step stamps its run
        // result's kind beside that run (the record
        // kinds ADR-571 judges), a step refused
        // before its record existed stamps the
        // refusal code beside no run, and a caller
        // failure stamps caller_step_failed beside
        // its summary as both error and outcome.
        fn failed_plan(kind: Option<&str>, run_id: Option<&str>) -> PlanRecord {
            PlanRecord {
                plan_id: "plan-kind".to_string(),
                status: PlanStatus::Failed,
                steps: vec![PlanStepRecord {
                    id: "step-1".to_string(),
                    role: "code".to_string(),
                    task: "do it".to_string(),
                    mode: None,
                    status: PlanStepStatus::Failed,
                    run_id: run_id.map(str::to_string),
                    cost_micros: 0,
                    files_touched: Vec::new(),
                    error: Some("boom".to_string()),
                    error_kind: kind.map(str::to_string),
                    outcome_summary: None,
                }],
                created_at_ms: 1_000,
                finished_at_ms: Some(2_000),
                total_cost_micros: 0,
                files_touched: Vec::new(),
                error: Some("boom".to_string()),
                error_kind: kind.map(str::to_string),
            }
        }
        let mut refused: Vec<PlanRecord> = Vec::new();
        // An invented kind, beside a run and beside none.
        refused.push(failed_plan(Some("banana"), Some("run-aaa")));
        refused.push(failed_plan(Some("banana"), None));
        refused.push(failed_plan(Some("gate_failed"), Some("run-aaa")));
        // A model/record kind beside no run: the run
        // that stamped it would be stated.
        for kind in [
            "error",
            "cancelled",
            "cost_cap_exceeded",
            "deadline_exceeded",
            "scope_denied",
            "role_external",
            "router_unreachable",
            "unknown_model",
            "local_unavailable",
            "invalid_router_endpoint",
            "invalid_models_timeout",
        ] {
            refused.push(failed_plan(Some(kind), None));
        }
        // A pre-record refusal kind beside a run: the
        // refusal states no run id.
        for kind in [
            "empty_task",
            "invalid_role_file",
            "unknown_role",
            "role_without_model",
            "invalid_limit",
            "depth_exceeded",
            "invalid_configuration",
            "workspace_busy",
            "run_record_unreadable",
        ] {
            refused.push(failed_plan(Some(kind), Some("run-aaa")));
        }
        // A caller kind beside another story than its
        // summary, and a summary beside no caller kind.
        let mut plan = failed_plan(Some("caller_step_failed"), None);
        plan.steps[0].outcome_summary = Some("another story".to_string());
        refused.push(plan);
        let mut plan = failed_plan(Some("caller_step_failed"), Some("run-aaa"));
        plan.steps[0].outcome_summary = None;
        refused.push(plan);
        let mut plan = failed_plan(Some("error"), Some("run-aaa"));
        plan.steps[0].outcome_summary = Some("caller did it".to_string());
        refused.push(plan);
        let mut plan = failed_plan(None, Some("run-aaa"));
        plan.steps[0].outcome_summary = Some("caller did it".to_string());
        refused.push(plan);
        // A stated kind beside no error: only the
        // caller failure that omitted its summary
        // states a kind alone.
        let mut plan = failed_plan(Some("workspace_busy"), None);
        plan.error = None;
        plan.steps[0].error = None;
        refused.push(plan);
        let mut plan = failed_plan(Some("error"), Some("run-aaa"));
        plan.error = None;
        plan.steps[0].error = None;
        refused.push(plan);
        for (index, plan) in refused.iter().enumerate() {
            let error = validate_plan_shape(plan).unwrap_err();
            assert!(
                error.contains("error_kind"),
                "seeded plan {index} refused for another reason: {error}"
            );
        }
        // Stated histories bind: every model kind
        // beside its run, every pre-record code beside
        // no run, the caller failure with and without
        // its summary and its kept failed attempt, and
        // the absent kind (plain refusal, stagnation,
        // old record) beside either.
        let mut bound: Vec<PlanRecord> = Vec::new();
        for kind in [
            "error",
            "cancelled",
            "cost_cap_exceeded",
            "deadline_exceeded",
            "scope_denied",
            "role_external",
            "router_unreachable",
            "unknown_model",
            "local_unavailable",
            "invalid_router_endpoint",
            "invalid_models_timeout",
        ] {
            bound.push(failed_plan(Some(kind), Some("run-aaa")));
        }
        for kind in [
            "empty_task",
            "invalid_role_file",
            "unknown_role",
            "role_without_model",
            "invalid_limit",
            "depth_exceeded",
            "invalid_configuration",
            "workspace_busy",
            "run_record_unreadable",
        ] {
            bound.push(failed_plan(Some(kind), None));
        }
        for run_id in [None, Some("run-aaa")] {
            let mut plan = failed_plan(Some("caller_step_failed"), run_id);
            plan.steps[0].outcome_summary = Some("boom".to_string());
            bound.push(plan);
            let mut plan = failed_plan(Some("caller_step_failed"), run_id);
            plan.error = None;
            plan.steps[0].error = None;
            bound.push(plan);
        }
        bound.push(failed_plan(None, Some("run-aaa")));
        bound.push(failed_plan(None, None));
        for (index, plan) in bound.iter().enumerate() {
            assert!(
                validate_plan_shape(plan).is_ok(),
                "stated plan {index} refused: {:?}",
                validate_plan_shape(plan)
            );
        }
    }
}
