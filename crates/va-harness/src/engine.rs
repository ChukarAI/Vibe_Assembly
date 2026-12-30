//! Unified execution loop: Observe → Think → Tool Call → Patch → Verify →
//! Judge → Commit.
//!
//! The loop is deliberately **model-agnostic**: the model is supplied as a
//! `Planner` trait so the harness can be tested deterministically without a
//! network, and so Vibe Router allocation can choose the implementation at
//! runtime without the harness knowing anything about routing.
//!
//! The `DONE`-sentinel reviewer pattern comes from the upstream (`pi` durable
//! harness): a reviewer re-prompted until it emits a sentinel. Here the
//! deterministic `judge` plays that role, and the single permitted retry is
//! enforced by `Judge::record_failure`.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use va_core::agent_roles::RoleScope;
use va_core::modes::{ExecutionMode, LanguageLens};

use crate::agent_events::{AgentEvent, AgentEventKind, EventSink, DEBUG_VERIFY_FALSE_REASON};
use crate::baseline::{
    capture_baseline, failing_test_names, fixed_baseline_tests, judge_gate, load_baseline_cache,
    resolve_gate_scope, store_baseline_cache, workspace_fingerprint, BaselineCommandOutcome,
    BaselineSource, GateBaseline, GateBaselineSetting, GateScope,
};
use crate::display_rel_path;
use crate::experience::StepFailure;
use crate::judge::{FindingKind, Judge, JudgeConfig, Verdict};
use crate::patcher::{apply_hashline, apply_patch_with_tier, segment_blocks, HashlineOp, PatchOp};
use crate::review::{ReviewError, Reviewer};
use crate::sandbox::{SandboxConfig, SandboxExecutor};
use crate::session::{ContextWindowConfig, NodeKind, Session, WorkingSetEntry};
use crate::slice_spec::RetryPolicy;

/// The sentinel that terminates a review loop, mirroring the upstream's
/// `DONE` convention.
pub const REVIEW_DONE: &str = "No further findings.";

/// What the model is asked to do next. Implemented by anything that can turn a
/// trajectory into a next action.
pub trait Planner {
    /// Given the trajectory so far, return the next action.
    fn next_action(&mut self, session: &Session) -> Result<Action, EngineError>;

    /// Called when a patch or verification fails. Return `true` to let the
    /// planner attempt a recovery (Debug feedback loop); the default keeps the
    /// original fail-fast behaviour.
    fn on_failure(&mut self, _failure: &StepFailure, _session: &Session) -> bool {
        false
    }

    /// Called after a verification gate result is judged
    /// (ADR-203): `excluded` names baseline/known-failing tests
    /// that still fail but were excluded from the verdict, so a
    /// planner that later judges completion never claims those
    /// tests pass. Empty on a clean pass. Default ignores it.
    fn on_gate_result(&mut self, _command: &str, _excluded: &[String]) {}

    /// Called instead of [`Planner::on_failure`] when the *same*
    /// normalized failure repeats (verification core, ADR-117;
    /// write patch shape, ADR-125)
    /// (ADR-117, `attempts` is 2): the recovery round must change
    /// strategy — exact error span and block in the prompt, the
    /// previous patch shape forbidden — never a verbatim repeat of
    /// the round that just failed. The default delegates to
    /// `on_failure`, preserving scripted-planner behaviour.
    fn on_failure_repeat(
        &mut self,
        failure: &StepFailure,
        _attempts: u32,
        session: &Session,
    ) -> bool {
        self.on_failure(failure, session)
    }

    /// Called when the same normalized failure
    /// repeats a third time, after the strategy-change round also
    /// failed identically (ADR-117/125). Return
    /// `true` only if the planner escalated the recovery — a
    /// different model from the debug role's fallback chain — and
    /// set up one more Debug round; that round is the last: a
    /// fourth identical failure always stops the run. The default
    /// declines, and the engine stops with the structured
    /// stagnation diagnosis.
    fn on_stagnation_escalation(
        &mut self,
        _failure: &StepFailure,
        _attempts: u32,
        _session: &Session,
    ) -> bool {
        false
    }

    /// Called when verification failures keep arriving with
    /// *different* signatures (ADR-135): the identical-failure
    /// breaker never fires, yet the gate has now failed
    /// `consecutive` times in a row with no terminal gate pass
    /// between them — each repair changed the failure without
    /// clearing it. Return `true` only if the planner escalated
    /// the recovery (a different model from the debug role's
    /// fallback chain) and set up one more Debug round. The
    /// default declines; unlike the identical ladder a decline
    /// does not stop the run here — distinct failures are a
    /// progress signal, so ordinary Debug continues until the
    /// consecutive-failure cap stops it with a diagnosis.
    fn on_gate_pressure_escalation(
        &mut self,
        _failure: &StepFailure,
        _consecutive: u32,
        _session: &Session,
    ) -> bool {
        false
    }

    /// The planner role that produced the last action (`boss` / `code` /
    /// `debug` / `chat`), when the planner tracks one. The engine uses it
    /// for per-role tool scoping; the default (`None`) means "unscoped"
    /// and keeps every non-agent planner unrestricted, as before.
    fn acting_role(&self) -> Option<&str> {
        None
    }

    /// Hand the planner the run's wall-clock deadline, if one is set.
    /// The engine calls this once before the first step; the default is
    /// a no-op, so planners that never place model calls (scripted /
    /// mock planners) ignore it. A planner that places model
    /// completions uses it for the deadline reserve (ADR-036): it must
    /// not start a completion when less than one per-call timeout
    /// remains before the deadline.
    fn set_deadline(&mut self, _deadline: Option<std::time::Instant>) {}

    /// Whether the edit-time compile check (ADR-130) must defer
    /// for a write to `path`: an intermediate state of a
    /// multi-file change (atomic set, queued patches, sliced
    /// remainder) legitimately does not compile until the rest
    /// lands, and rejecting its first patch would roll back
    /// correct work. Default: never defer (scripted planners).
    fn defer_edit_check(&self, _path: &Path) -> bool {
        false
    }

    /// Whether the engine may restore the per-slice checkpoint
    /// (ADR-139) when an escalation round is accepted: files
    /// written since the last terminal gate pass return to
    /// their slice-start content and the session transcript
    /// truncates to the checkpoint head, so the escalated
    /// model re-dispatches from clean state instead of
    /// repairing a poisoned one. A planner with its own
    /// rollback contract for the in-flight step (an atomic
    /// set, ADR-098) declines; the escalation then proceeds
    /// exactly as before. Default: allowed.
    fn slice_checkpoint_restore_allowed(&self) -> bool {
        true
    }

    /// Called after the engine restored the per-slice
    /// checkpoint (ADR-139) for an accepted escalation:
    /// `restored` names the files put back. The planner must
    /// drop state that described the poisoned attempt
    /// (diagnostics pinned to restored-away code, stale
    /// targets/hashes) and re-dispatch the slice fresh; the
    /// failure core is the only evidence that carries over.
    /// Default: no planner state to fix.
    fn on_slice_checkpoint_restored(
        &mut self,
        _failure: &StepFailure,
        _restored: &[PathBuf],
        _session: &Session,
    ) {
    }

    /// The current slice's declared retry/escalation policy
    /// (ADR-147): the engine reads it at each gate failure to
    /// set the consecutive-failure escalation threshold and
    /// repair-round cap for the slice in flight. Default:
    /// standard (ADR-135 thresholds), so scripted planners
    /// keep the standing behaviour.
    fn slice_retry_policy(&self) -> RetryPolicy {
        RetryPolicy::Standard
    }
}

/// First-touch snapshot sink (ADR-062): called with the
/// workspace-relative path and the file's pre-write content
/// immediately before a write, so the caller can persist the
/// before-image a later `runs diff` compares against.
pub type SnapshotSink = Box<dyn FnMut(&Path, &str)>;

/// Why a run stopped, as a structured value an outer agent can switch
/// on without parsing the error text (ADR-061). Derived where the run
/// ends, from the typed [`EngineError`] variant or the planner state
/// that produced the terminal action — never by classifying the
/// rendered error string.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StopReason {
    /// The planner reported Done and every gate passed (or a chat
    /// ask answered).
    Complete,
    /// Every candidate model repeated the provably-false
    /// missing-context abort after its re-prompt (ADR-044).
    RefusalExhausted,
    /// The completion chain failed on a fallback-eligible transport /
    /// timeout / 5xx / null-content failure on every candidate, or
    /// the Router did not answer the pre-flight.
    UpstreamUnavailable,
    /// A run budget fired; [`BudgetKind`] says which one.
    BudgetExhausted,
    /// A verification command failed and no recovery remained
    /// (including identical verification failures that stagnated).
    VerificationFailed,
    /// A review rejected the work terminally: the deterministic
    /// judge, or the Boss completion review after its rejections.
    ReviewRejected,
    /// The cancel marker stopped the run.
    Cancelled,
    /// A role tried to use a tool outside its scope, or a write was
    /// attempted in a read-only mode.
    ScopeDenied,
    /// A model reply stayed unparseable after `complete_json`'s
    /// bounded recovery (the one JSON repair, plus the one
    /// truncation recovery for a cut-off patch reply, ADR-069/070).
    UnparseableOutput,
    /// Three consecutive format failures in one step (ADR-083):
    /// unparseable/truncated replies, empty actions, and malformed
    /// reads counted across the repair/recovery one-shots, with no
    /// usable envelope in between. Distinct from
    /// `UnparseableOutput`, which is one reply chain dying inside a
    /// single `complete_json` call below the budget.
    FormatBudgetExhausted,
    /// A live model envelope was rejected after its one
    /// denial-with-hint re-prompt (ADR-085): an unknown field the
    /// schema does not carry. The message names the offending
    /// field and the sanctioned next move (re-emit with only
    /// known fields). Recorded run JSON is never judged by this:
    /// strictness applies to live envelopes only.
    EnvelopeRejected,
    /// The per-step transport-retry wall-clock budget fired
    /// (ADR-091): same-model retries and fallback candidates
    /// together spent the budget without an answer. Distinct
    /// from `UpstreamUnavailable` (the chain exhausted below the
    /// budget): here the harness stopped the burn itself, and
    /// resuming on the same models repeats it.
    TransportRetryBudgetExhausted,
    /// The pre-send context-budget assertion fired (ADR-138): the
    /// estimated prompt plus the output cap exceeded the served
    /// context window the Router stated for every candidate, so no
    /// completion was sent rather than letting the provider
    /// silently truncate the prompt (the Aider lesson).
    ContextBudgetExceeded,
    /// A reply carried no usable action/envelope at all — empty
    /// content, reasoning only, prose with no envelope, an empty
    /// Boss plan, or a repeated empty code action — and stayed
    /// that way through the bounded protocol re-prompts on every
    /// candidate model (ADR-140). Distinct from
    /// `UnparseableOutput` (malformed JSON) and from a slice
    /// result: the model never entered the protocol, so the run
    /// did not fail the task, it never got an answer to judge.
    ProtocolTermination,
    /// Anything else, and the default for records/summaries/events
    /// written before ADR-061.
    #[default]
    Other,
}

impl StopReason {
    /// The wire spelling (`complete`, `refusal_exhausted`, …).
    pub fn as_str(&self) -> &'static str {
        match self {
            StopReason::Complete => "complete",
            StopReason::RefusalExhausted => "refusal_exhausted",
            StopReason::UpstreamUnavailable => "upstream_unavailable",
            StopReason::BudgetExhausted => "budget_exhausted",
            StopReason::VerificationFailed => "verification_failed",
            StopReason::ReviewRejected => "review_rejected",
            StopReason::Cancelled => "cancelled",
            StopReason::ScopeDenied => "scope_denied",
            StopReason::UnparseableOutput => "unparseable_output",
            StopReason::FormatBudgetExhausted => "format_budget_exhausted",
            StopReason::EnvelopeRejected => "envelope_rejected",
            StopReason::TransportRetryBudgetExhausted => "transport_retry_budget_exhausted",
            StopReason::ContextBudgetExceeded => "context_budget_exceeded",
            StopReason::ProtocolTermination => "protocol_termination",
            StopReason::Other => "other",
        }
    }
}

impl std::fmt::Display for StopReason {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Which budget fired when [`StopReason::BudgetExhausted`] stopped a
/// run (ADR-061): the distinction an outer agent needs to decide what
/// to raise before resuming.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BudgetKind {
    /// The run-wide or per-role cost cap.
    Cost,
    /// The wall-clock deadline, or the ADR-036 reserve before it.
    Deadline,
    /// The step cap, reached before the planner reported Done.
    Steps,
}

impl BudgetKind {
    /// The wire spelling (`cost` / `deadline` / `steps`).
    pub fn as_str(&self) -> &'static str {
        match self {
            BudgetKind::Cost => "cost",
            BudgetKind::Deadline => "deadline",
            BudgetKind::Steps => "steps",
        }
    }
}

impl std::fmt::Display for BudgetKind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// What an outer agent should do next with a run, as a structured
/// value it can switch on without parsing prose (ADR-072). Derived
/// by [`NextAction::derive`] from the typed [`StopReason`] /
/// [`BudgetKind`] plus whether the run can actually be resumed —
/// never from the error text. The review state needs no separate
/// input: a terminal judge / Boss completion-review rejection is
/// already folded into [`StopReason::ReviewRejected`] (ADR-061),
/// and the summary's counters distinguish the two for a human.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NextAction {
    /// The run completed; nothing is left to do with it.
    NoneComplete,
    /// Resume as-is: the stop was transient (upstream unavailable)
    /// or a fresh segment gets a fresh deadline window.
    Resume,
    /// Change the model first, then resume: every candidate
    /// refused, or the reply stayed unparseable — re-asking the
    /// same model the same prompt repeats the death (ADR-070).
    ResumeWithDifferentModel,
    /// Fix the task (or the workspace it names) first, then resume:
    /// a review rejected the work, or verification failed.
    FixTaskThenResume,
    /// Raise the budget that fired (cost cap or step cap), then
    /// resume.
    RaiseBudgetThenResume,
    /// Look before acting: an unclassified stop, a scope denial, a
    /// cancellation, a run still in flight, or any stop that
    /// cannot be resumed. Also the default for summaries/events
    /// written before ADR-072 — unknown reads as "inspect", never
    /// as an invented resume or completion.
    #[default]
    Inspect,
}

impl NextAction {
    /// The wire spelling (`none_complete`, `resume`, …).
    pub fn as_str(&self) -> &'static str {
        match self {
            NextAction::NoneComplete => "none_complete",
            NextAction::Resume => "resume",
            NextAction::ResumeWithDifferentModel => "resume_with_different_model",
            NextAction::FixTaskThenResume => "fix_task_then_resume",
            NextAction::RaiseBudgetThenResume => "raise_budget_then_resume",
            NextAction::Inspect => "inspect",
        }
    }

    /// Derive the next action from the typed stop state (ADR-072).
    /// A pure typed match — no string parsing anywhere.
    ///
    /// Precedence, in order:
    /// 1. A run that has not finished reads `inspect`, whatever a
    ///    previous segment's stored reason says: resuming a live
    ///    run would race it.
    /// 2. `complete` reads `none_complete`, even if a stale
    ///    resumable flag disagrees: the work is done.
    /// 3. A finished run that cannot actually be resumed (no usable
    ///    checkpoint, or a non-resumable status such as stagnation
    ///    or refused) reads `inspect` for every other reason. A
    ///    resume-flavoured action there would be a lie — `resume`
    ///    would refuse — so the detail names the fix and a fresh
    ///    run instead.
    /// 4. Only then does the stop reason pick the resume flavour.
    ///    `cancelled` / `scope_denied` / `other` stay `inspect`
    ///    even when resumable: a human (or Boss) decision comes
    ///    first, and the detail still names the resume command so
    ///    the option is not hidden. A `budget_exhausted` with no
    ///    recorded kind also stays `inspect` — fail-closed rather
    ///    than telling the caller to raise a budget we cannot name.
    pub fn derive(
        stop_reason: StopReason,
        budget_kind: Option<BudgetKind>,
        resumable: bool,
        finished: bool,
    ) -> NextAction {
        if !finished {
            return NextAction::Inspect;
        }
        match stop_reason {
            StopReason::Complete => NextAction::NoneComplete,
            _ if !resumable => NextAction::Inspect,
            StopReason::UpstreamUnavailable => NextAction::Resume,
            StopReason::BudgetExhausted => match budget_kind {
                Some(BudgetKind::Deadline) => NextAction::Resume,
                Some(BudgetKind::Cost) | Some(BudgetKind::Steps) => {
                    NextAction::RaiseBudgetThenResume
                }
                None => NextAction::Inspect,
            },
            StopReason::RefusalExhausted
            | StopReason::UnparseableOutput
            | StopReason::FormatBudgetExhausted
            | StopReason::EnvelopeRejected
            | StopReason::TransportRetryBudgetExhausted
            | StopReason::ContextBudgetExceeded
            | StopReason::ProtocolTermination => NextAction::ResumeWithDifferentModel,
            StopReason::ReviewRejected | StopReason::VerificationFailed => {
                NextAction::FixTaskThenResume
            }
            StopReason::Cancelled | StopReason::ScopeDenied | StopReason::Other => {
                NextAction::Inspect
            }
        }
    }

    /// The one-line human detail for a derived action (ADR-072):
    /// the concrete command where one exists, naming the run id.
    /// Derived from the same typed inputs as [`NextAction::derive`]
    /// so the two can never disagree about resumability.
    pub fn detail(
        &self,
        stop_reason: StopReason,
        budget_kind: Option<BudgetKind>,
        resumable: bool,
        finished: bool,
        run_id: &str,
    ) -> String {
        let resume = format!("vibe-assembly-agent resume {run_id}");
        let show = format!("vibe-assembly-agent runs show {run_id}");
        match self {
            NextAction::NoneComplete => {
                "run complete — no next action; inspect the diff or start the next task"
                    .to_string()
            }
            NextAction::Resume => match (stop_reason, budget_kind) {
                (StopReason::BudgetExhausted, Some(BudgetKind::Deadline)) => format!(
                    "deadline stopped the run; a resumed segment gets a fresh window — {resume} (add --run-timeout-ms <ms> for a longer one)"
                ),
                _ => format!(
                    "upstream was unavailable; when the Router answers again — {resume}"
                ),
            },
            NextAction::ResumeWithDifferentModel
                if stop_reason == StopReason::TransportRetryBudgetExhausted =>
            {
                // ADR-151: name both sanctioned moves with their
                // exact command shape — a cold agent must not have
                // to guess the flag names (the failing role is in
                // the run's error text / summary).
                format!(
                    "transport died mid-step; change the failing role's model (vibe-assembly-agent roles-set --role <role> --model <id>) or raise the retry budget (vibe-assembly-agent roles-set --transport-retry-budget-ms <10000..=600000>), then {resume} — work already patched stays patched"
                )
            }
            NextAction::ResumeWithDifferentModel => format!(
                "change the role's model first (vibe-assembly-agent roles-set --role <role> --model <id>), then {resume} — the same model repeats this stop"
            ),
            NextAction::FixTaskThenResume => match stop_reason {
                StopReason::ReviewRejected => format!(
                    "address the review's missing items in the task or workspace, then {resume}"
                ),
                _ => format!(
                    "fix the failing verification (task or workspace), then {resume}"
                ),
            },
            NextAction::RaiseBudgetThenResume => match budget_kind {
                Some(BudgetKind::Steps) => {
                    format!("raise the step cap, then resume — {resume} --max-steps <n>")
                }
                _ => format!(
                    "raise the cost cap, then resume — {resume} --max-cost-micros <n>"
                ),
            },
            NextAction::Inspect => {
                if !finished {
                    format!("run still in flight — {show} to inspect; do not resume a live run")
                } else if stop_reason == StopReason::Complete {
                    // Unreachable through `derive` (complete is
                    // none_complete); kept honest for direct callers.
                    format!("run complete — {show} to inspect the result")
                } else if !resumable {
                    format!(
                        "this run cannot be resumed ({}); {show} to inspect, fix the cause, then start a fresh run",
                        stop_reason.as_str()
                    )
                } else {
                    match stop_reason {
                        StopReason::ScopeDenied => format!(
                            "fix the role scope in .ai/agent_roles.json, then {resume} — {show} first"
                        ),
                        StopReason::Cancelled => format!(
                            "run was cancelled; {show} to inspect, then {resume} only if the work is still wanted"
                        ),
                        _ => format!(
                            "{show} to inspect the stop ({}), then {resume} if the cause is fixed",
                            stop_reason.as_str()
                        ),
                    }
                }
            }
        }
    }
}

impl std::fmt::Display for NextAction {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// One unit of work the loop can perform.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Action {
    /// Apply a hash-anchored patch to a file.
    Patch { path: PathBuf, op: PatchOp },
    /// Replace a whole file with new content (debug rewrite mode for
    /// small files whose structure is broken beyond block patching —
    /// e.g. a missing closing delimiter the model keeps failing to
    /// close with a block patch). `expected_file_hash` is the hash
    /// the planner saw when it read the file for the prompt: the
    /// engine refuses the rewrite when the file drifted since, so a
    /// concurrent external edit is never silently clobbered. The
    /// rewrite is validated exactly like a patch afterwards — the
    /// deterministic judge reviews the delta and the run's
    /// verification command still has to pass.
    Rewrite {
        path: PathBuf,
        content: String,
        expected_file_hash: u64,
    },
    /// Apply a hashline edit (ADR-145, opt-in format):
    /// replace the anchored line range, both anchor hashes
    /// verified against the live file first. Validated
    /// exactly like a patch afterwards — edit-time compile
    /// check, judge, and the verification gate all apply.
    Hashline { path: PathBuf, op: HashlineOp },
    /// Run a verification command.
    Verify { command: String },
    /// Finish successfully.
    Done,
    /// Stop with a reason. `stop_reason` carries the planner's
    /// structured classification when it knows one (ADR-061) — e.g.
    /// the last candidate repeating a missing-context refusal —
    /// so the engine can surface the typed terminal error instead
    /// of a plain abort; `None` is an ordinary model abort.
    Abort {
        reason: String,
        stop_reason: Option<StopReason>,
    },
}

#[derive(Debug)]
pub enum EngineError {
    Io(std::io::Error),
    Patch(crate::patcher::PatchError),
    Review(ReviewError),
    Verify {
        command: String,
        code: i32,
        stderr: String,
    },
    Rejected(String),
    Aborted(String),
    /// Every candidate repeated the provably-false missing-context
    /// abort after its re-prompt (ADR-044/061). The message is the
    /// same text the plain abort carried; the variant is what lets
    /// the run layer report `refusal_exhausted` without reading it.
    RefusalExhausted(String),
    /// The completion chain failed on a fallback-eligible failure
    /// (transport / timeout / 5xx / null content) on every
    /// candidate (ADR-061). Non-eligible failures (auth, other 4xx)
    /// stay plain aborts: the upstream answered, it just refused.
    UpstreamUnavailable(String),
    /// The Boss completion review rejected the work terminally
    /// (ADR-050/061): still incomplete after its rejections.
    ReviewRejected(String),
    /// A model reply stayed unparseable after `complete_json`'s
    /// bounded recovery — the one JSON repair, plus the one
    /// truncation recovery when a patch reply was cut off
    /// (ADR-069/070). The message is the same text the plain
    /// abort carried (`{label} returned no parseable JSON: …`);
    /// the variant is what lets the run layer report
    /// `unparseable_output` without reading it.
    UnparseableOutput(String),
    /// The consecutive format-failure budget fired (ADR-083): the
    /// third format failure in one step with no usable envelope in
    /// between. The message names the count, the last failure, and
    /// the sanctioned next move (change model / smaller step); the
    /// variant is what lets the run layer report
    /// `format_budget_exhausted` without reading it. Cost and
    /// prompt bytes for the calls already placed stay counted —
    /// the budget stops further calls, it does not refund past
    /// ones.
    FormatBudgetExhausted(String),
    /// A live envelope carried an unknown field and the denial
    /// re-prompt repeated it (ADR-085). The message names the
    /// offending field, the known fields, and the sanctioned
    /// next move; the variant is what lets the run layer report
    /// `envelope_rejected` without reading it.
    EnvelopeRejected(String),
    /// The per-step transport-retry budget fired (ADR-091): the
    /// message names the role, the budget, the time spent on
    /// retry/fallback attempts, and the models tried; the
    /// variant is what lets the run layer report
    /// `transport_retry_budget_exhausted` (next action:
    /// resume with a different model) without reading it.
    TransportRetryBudgetExhausted(String),
    /// The pre-send context-budget assertion fired on every
    /// candidate (ADR-138): estimated prompt tokens plus the
    /// resolved output cap exceeded each candidate's stated
    /// served window, so nothing was sent. The message names the
    /// estimate, the cap, each window, and the sanctioned next
    /// moves (a larger-window model, a smaller slice, or a lower
    /// output cap); the variant lets the run layer report
    /// `context_budget_exceeded` without reading it.
    ContextBudgetExceeded(String),
    /// The termination contract fired (ADR-140): a reply with no
    /// valid action/envelope (empty content, reasoning only, no
    /// envelope, empty plan, repeated empty action) survived the
    /// bounded deterministic re-prompts and model escalation on
    /// every candidate. The message names the shape, the models
    /// tried, and the sanctioned next move; the variant lets the
    /// run layer report `protocol_termination` without reading it.
    ProtocolTermination(String),
    /// The step cap was reached before the planner reported Done
    /// (ADR-061). Distinct from the deadline errors, which name the
    /// wall clock; this one names the step budget.
    StepCapExceeded {
        max_steps: u32,
    },
    /// A write was attempted in a read-only mode (Chat / Architect).
    ReadOnlyMode {
        mode: String,
    },
    /// A step needs a caller-supplied (`external`) role (ADR-326):
    /// the variant is what lets the run layer report
    /// `role_external` without reading the message text, so a
    /// plain abort that merely mentions an external role stays a
    /// generic error.
    RoleExternal {
        role: String,
    },
    /// The same (file, block, failure) repeated - the loop is spinning.
    StagnationDetected {
        signature: String,
        attempts: u32,
        escalate_tournament: bool,
        /// Whether the repeated failure was a verification command
        /// (as opposed to a patch/rewrite write failure), so the
        /// stop reason can say `verification_failed` honestly
        /// (ADR-061) instead of guessing from the signature text.
        verification_failure: bool,
        /// Whether the stop is the identical-failure ladder
        /// (ADR-117/125, `attempts` repeats of one signature)
        /// or the consecutive gate-failure cap (ADR-135,
        /// `attempts` failures in a row, signatures distinct).
        /// Rendered wording must not call the second identical.
        identical: bool,
        /// Structured diagnosis (ADR-117): the normalized failure
        /// core and which breaker rounds were spent (strategy
        /// change, model escalation, or why neither was earned),
        /// so the stop says what was tried, not just that it
        /// repeated.
        diagnosis: String,
    },
    /// The run-level wall-clock deadline fired. `steps` is how many steps
    /// completed before the deadline; the trajectory DAG keeps them all, so
    /// the run is resumable and auditable, never silently "completed".
    DeadlineExceeded {
        steps: u32,
    },
    /// The run stopped cleanly *before* starting new model work: less
    /// than one configured per-call completion timeout remained
    /// before the deadline, so starting another completion could only
    /// overrun it (ADR-036) — or, inside a completion, a retry /
    /// fallback attempt was not started because only the 5 s
    /// finalization reserve remained (ADR-065). `steps` is how many
    /// steps completed; `remaining_ms` is how much time was left when
    /// the reserve tripped. Distinct
    /// from `DeadlineExceeded`, which fires mid-step when the deadline
    /// itself passes — the reserve ends the run before new work starts,
    /// never mid-call. The agent-run layer maps this to the same
    /// `deadline_exceeded` error kind.
    DeadlineReserve {
        steps: u32,
        remaining_ms: u64,
    },
    /// The run was cancelled through its cancel marker
    /// (`.ai/agent_runs/<id>.cancel`). `steps` is how many steps completed
    /// before the cancellation took effect at the next step boundary.
    Cancelled {
        steps: u32,
    },
    /// A role tried to use a tool outside its scope (ADR-024): the acting
    /// role, the tool (`patch` or `verify`), and why it was refused.
    ScopeDenied {
        role: String,
        tool: String,
        reason: String,
    },
    /// A spend cap fired: the run-wide cap (`role` is `None`) or one
    /// role's cap. `spent` / `cap` are micro-dollars.
    CostCapExceeded {
        role: Option<String>,
        spent: u64,
        cap: u64,
    },
}

impl std::fmt::Display for EngineError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            EngineError::Io(e) => write!(f, "io error: {e}"),
            EngineError::Patch(e) => write!(f, "patch failed: {e}"),
            EngineError::Review(e) => write!(f, "review failed: {e}"),
            EngineError::Verify {
                command,
                code,
                stderr,
            } => write!(f, "verification `{command}` exited {code}: {stderr}"),
            EngineError::Rejected(feedback) => {
                write!(f, "judge rejected the change:\n{feedback}")
            }
            EngineError::Aborted(r) => write!(f, "aborted: {r}"),
            EngineError::RefusalExhausted(r) => write!(f, "aborted: {r}"),
            EngineError::UpstreamUnavailable(r) => write!(f, "aborted: {r}"),
            EngineError::ReviewRejected(r) => write!(f, "aborted: {r}"),
            EngineError::UnparseableOutput(r) => write!(f, "aborted: {r}"),
            EngineError::FormatBudgetExhausted(r) => write!(f, "aborted: {r}"),
            EngineError::EnvelopeRejected(r) => write!(f, "aborted: {r}"),
            EngineError::TransportRetryBudgetExhausted(r) => write!(f, "aborted: {r}"),
            EngineError::ContextBudgetExceeded(r) => write!(f, "aborted: {r}"),
            EngineError::ProtocolTermination(r) => write!(f, "aborted: {r}"),
            EngineError::StepCapExceeded { max_steps } => write!(
                f,
                "aborted: step cap ({max_steps}) reached before the planner reported Done"
            ),
            EngineError::DeadlineExceeded { steps } => write!(
                f,
                "run deadline exceeded after {steps} step(s); the step cap was not reached"
            ),
            EngineError::DeadlineReserve { steps, remaining_ms } => write!(
                f,
                "run stopped before starting new work with {remaining_ms} ms left after {steps} step(s); less than one per-call completion timeout remained before the deadline"
            ),
            EngineError::Cancelled { steps } => write!(
                f,
                "run cancelled after {steps} step(s)"
            ),
            EngineError::ScopeDenied { role, tool, reason } => write!(
                f,
                "role `{role}` may not use tool `{tool}`: {reason}"
            ),
            EngineError::CostCapExceeded { role, spent, cap } => match role {
                Some(role) => write!(
                    f,
                    "cost cap exceeded for role `{role}`: spent {spent} µ$ of {cap} µ$ budget"
                ),
                None => write!(
                    f,
                    "cost cap exceeded: spent {spent} µ$ of {cap} µ$ budget"
                ),
            },
            EngineError::ReadOnlyMode { mode } => write!(
                f,
                "mode `{mode}` is read-only - patches are forbidden; switch to code, web or debug"
            ),
            EngineError::RoleExternal { role } => write!(
                f,
                "aborted: role `{role}` is external: planning/execution for this role is done by the calling agent, not by a model call inside Assembly — set a model for `{role}` in .ai/agent_roles.json, or have the caller perform this step"
            ),
            EngineError::StagnationDetected {
                signature,
                attempts,
                escalate_tournament,
                identical,
                diagnosis,
                ..
            } => write!(
                f,
                "stagnation detected after {attempts} {} failures ({signature}); escalate_tournament={escalate_tournament}; diagnosis: {diagnosis}",
                if *identical {
                    "identical"
                } else {
                    "consecutive gate"
                }
            ),
        }
    }
}

impl EngineError {
    /// The structured stop reason for a run ending on this error
    /// (ADR-061), plus which budget fired when the reason is
    /// [`StopReason::BudgetExhausted`]. A pure match on the typed
    /// variant — the rendered message is never read, so rewording
    /// an error cannot silently reclassify a run.
    pub fn stop_reason(&self) -> (StopReason, Option<BudgetKind>) {
        match self {
            EngineError::Verify { .. } => (StopReason::VerificationFailed, None),
            EngineError::Rejected(_) | EngineError::ReviewRejected(_) => {
                (StopReason::ReviewRejected, None)
            }
            EngineError::RefusalExhausted(_) => (StopReason::RefusalExhausted, None),
            EngineError::UpstreamUnavailable(_) => (StopReason::UpstreamUnavailable, None),
            EngineError::UnparseableOutput(_) => (StopReason::UnparseableOutput, None),
            EngineError::FormatBudgetExhausted(_) => (StopReason::FormatBudgetExhausted, None),
            EngineError::EnvelopeRejected(_) => (StopReason::EnvelopeRejected, None),
            EngineError::TransportRetryBudgetExhausted(_) => {
                (StopReason::TransportRetryBudgetExhausted, None)
            }
            EngineError::ContextBudgetExceeded(_) => (StopReason::ContextBudgetExceeded, None),
            EngineError::ProtocolTermination(_) => (StopReason::ProtocolTermination, None),
            EngineError::StepCapExceeded { .. } => {
                (StopReason::BudgetExhausted, Some(BudgetKind::Steps))
            }
            EngineError::DeadlineExceeded { .. } | EngineError::DeadlineReserve { .. } => {
                (StopReason::BudgetExhausted, Some(BudgetKind::Deadline))
            }
            EngineError::CostCapExceeded { .. } => {
                (StopReason::BudgetExhausted, Some(BudgetKind::Cost))
            }
            EngineError::Cancelled { .. } => (StopReason::Cancelled, None),
            EngineError::ScopeDenied { .. } | EngineError::ReadOnlyMode { .. } => {
                (StopReason::ScopeDenied, None)
            }
            EngineError::StagnationDetected {
                verification_failure,
                ..
            } => {
                if *verification_failure {
                    (StopReason::VerificationFailed, None)
                } else {
                    (StopReason::Other, None)
                }
            }
            EngineError::Io(_)
            | EngineError::Patch(_)
            | EngineError::Review(_)
            | EngineError::RoleExternal { .. }
            | EngineError::Aborted(_) => (StopReason::Other, None),
        }
    }

    /// The deterministic failure category for a run ending on
    /// this error (ADR-157): the coarse taxonomy label beside
    /// [`EngineError::stop_reason`]. A pure match on the typed
    /// variant — the two refinements a bare stop reason cannot
    /// prove live here: the stagnation shape (`identical` vs
    /// the consecutive gate cap) and judge rejection vs the
    /// Boss completion review's missing requirements. Every
    /// variant labels; `unclassified` is the honest remainder,
    /// never an absent label on a finished failure.
    pub fn failure_category(&self) -> crate::failure::FailureCategory {
        use crate::failure::FailureCategory as Category;
        match self {
            EngineError::StagnationDetected { identical, .. } => {
                if *identical {
                    Category::StagnationIdentical
                } else {
                    Category::GatePressure
                }
            }
            EngineError::Rejected(_) => Category::ReviewReject,
            EngineError::ReviewRejected(_) => Category::CriterionUnmet,
            EngineError::Verify { .. } => Category::GateFailure,
            // Everything else is exactly what its stop reason
            // proves; the mapping is total over non-complete
            // reasons, and no error variant stops `complete`.
            other => {
                Category::from_stop_reason(other.stop_reason().0).unwrap_or(Category::Unclassified)
            }
        }
    }

    /// The terminal error for a planner abort that carried a
    /// structured classification (ADR-061). Reasons with a typed
    /// variant keep it; anything else stays a plain abort, so the
    /// message text is always the planner's own.
    pub fn from_abort(reason: String, stop_reason: Option<StopReason>) -> Self {
        match stop_reason {
            Some(StopReason::RefusalExhausted) => EngineError::RefusalExhausted(reason),
            Some(StopReason::UpstreamUnavailable) => EngineError::UpstreamUnavailable(reason),
            Some(StopReason::ReviewRejected) => EngineError::ReviewRejected(reason),
            Some(StopReason::UnparseableOutput) => EngineError::UnparseableOutput(reason),
            Some(StopReason::FormatBudgetExhausted) => EngineError::FormatBudgetExhausted(reason),
            Some(StopReason::EnvelopeRejected) => EngineError::EnvelopeRejected(reason),
            Some(StopReason::TransportRetryBudgetExhausted) => {
                EngineError::TransportRetryBudgetExhausted(reason)
            }
            Some(StopReason::ContextBudgetExceeded) => EngineError::ContextBudgetExceeded(reason),
            Some(StopReason::ProtocolTermination) => EngineError::ProtocolTermination(reason),
            _ => EngineError::Aborted(reason),
        }
    }
}

impl std::error::Error for EngineError {}

impl From<std::io::Error> for EngineError {
    fn from(e: std::io::Error) -> Self {
        EngineError::Io(e)
    }
}

impl From<crate::patcher::PatchError> for EngineError {
    fn from(e: crate::patcher::PatchError) -> Self {
        EngineError::Patch(e)
    }
}

impl From<ReviewError> for EngineError {
    fn from(e: ReviewError) -> Self {
        EngineError::Review(e)
    }
}

impl From<crate::session::SessionError> for EngineError {
    fn from(e: crate::session::SessionError) -> Self {
        EngineError::Aborted(format!("session trajectory error: {e}"))
    }
}

/// One completed iteration of the loop.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StepRecord {
    pub action: String,
    pub verified: bool,
    pub judge: Option<String>,
}

/// Counters for the run.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct EngineStats {
    pub steps: u32,
    pub patches_applied: u32,
    /// Patch/rewrite attempts the coder emitted (ADR-131
    /// well-formedness denominator): applied + apply-failed +
    /// edit-rejected.
    pub patch_attempts: u32,
    /// Attempts that never landed: unresolvable anchor/hash
    /// or an edit-time compile rejection (ADR-130).
    pub patch_apply_failures: u32,
    /// Whole-file rewrites applied (ADR-131 format mix).
    pub rewrites_applied: u32,
    /// Hashline edits applied (ADR-145 format mix): with
    /// `patch_attempts`/`patch_apply_failures` this is the
    /// per-format landed-rate evidence.
    pub hashline_applied: u32,
    pub verifications_run: u32,
    pub judge_rejections: u32,
    pub retries_used: u32,
    /// How many times context auto-compaction fired.
    pub context_compactions: u32,
    /// Estimated prompt tokens after the latest compaction pass.
    pub context_tokens: usize,
    /// Identical-failure streaks detected.
    pub stagnation_events: u32,
    /// Consecutive gate-failure escalations accepted
    /// (ADR-135): distinct-signature failures reached the
    /// escalation threshold and the planner advanced the
    /// debug model. Declines are not counted here; the cap
    /// stop they lead to is a stagnation event.
    pub gate_pressure_escalations: u32,
    /// Per-slice checkpoint restores (ADR-139): an accepted
    /// escalation put the unverified window's files back to
    /// slice-start and truncated the transcript, instead of
    /// handing the escalated model the poisoned state.
    pub checkpoint_restores: u32,
    /// Wall-clock milliseconds this segment spent capturing
    /// the gate baseline (ADR-118). Zero when the baseline
    /// was reused, declared, off, or skipped — the stated
    /// cost of auto-detection, never hidden in step time.
    pub baseline_duration_ms: u64,
    /// Times `Done` arrived with missing/stale tree-bound gate
    /// evidence and the engine re-ran the canonical gate itself
    /// before accepting it (ADR-142). Zero on the healthy path
    /// where the planner's terminal gate passed on the final
    /// tree.
    pub stale_gate_reruns: u32,
}

/// Tree-bound gate evidence (ADR-142): the terminal gate
/// command that passed and the git tree hash of the working
/// tree as it stood when the pass completed. A later write
/// changes the tree, so the evidence goes stale by
/// construction — a stale pass cannot certify a changed tree
/// at `Done`.
struct GateEvidence {
    tree: String,
    command: String,
}

/// One run of identical failures. A successful file write does not
/// erase the streak: if the next verification produces exactly the
/// same failure, the engine can distinguish "the model changed code
/// and the error survived" from "nothing changed and the loop is
/// spinning". The former earns the strategy-change round (ADR-117);
/// the latter trips stagnation at the second failure as before.
#[derive(Debug, Clone, PartialEq, Eq)]
struct FailureStreak {
    signature: String,
    /// Target file of a write failure (ADR-125), so a successful
    /// write to that file clears its write streaks and write
    /// pressure is counted per target. `None` for verification.
    file: Option<String>,
    /// Target block of a write failure (ADR-125); `None` is a
    /// whole-file rewrite (or a verification failure).
    block_hash: Option<u64>,
    /// The command whose failure opened the streak. Only a pass of
    /// this same command clears it (wave 24): a passing
    /// `cargo check` interleaved with a failing `cargo test`
    /// cleared the streak every cycle, so identical-failure
    /// stagnation never tripped and the run looped check/test
    /// until the step cap.
    command: String,
    attempts: u32,
    changed_since_failure: bool,
    second_chance_used: bool,
    /// The one model-escalation round (ADR-117) has been spent
    /// on this streak; a fourth identical failure always stops.
    escalation_used: bool,
}

/// What to do when the same failure repeats.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StagnationPolicy {
    /// Stop with `StagnationDetected`.
    Fail,
    /// Stop and ask the caller to run a speculative tournament.
    EscalateTournament,
}

/// How much wall clock a gate-baseline capture may spend
/// (ADR-129). Wave 43's cold capture ran 1,381 s against a
/// 900 s run deadline: the sandbox timeout did not bound the
/// process tree, and nothing sized capture to the deadline,
/// so the segment died `deadline_exceeded` with zero model
/// calls. Capture is an aid, not the work: it may spend at
/// most half of what remains, reserving the rest for
/// planning, patching, and the gate itself (which capture
/// leaves warm). Under a minute of budget it is not worth
/// starting — the skip is stated in the baseline event.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BaselineCaptureBudget {
    /// No run deadline: the sandbox's per-command timeout
    /// is the only bound.
    Unbounded,
    /// Total budget across all capture commands.
    Bounded(std::time::Duration),
    /// Too little deadline remains; skip capture, stated.
    Skip,
}

fn baseline_capture_budget(deadline: Option<std::time::Instant>) -> BaselineCaptureBudget {
    let Some(deadline) = deadline else {
        return BaselineCaptureBudget::Unbounded;
    };
    let remaining = deadline.saturating_duration_since(std::time::Instant::now());
    let budget = remaining / 2;
    if budget < std::time::Duration::from_secs(30) {
        BaselineCaptureBudget::Skip
    } else {
        BaselineCaptureBudget::Bounded(budget)
    }
}

/// Consecutive verification failures (any signature, no
/// terminal gate pass between them) at which the recovery
/// escalates to a different debug model (ADR-135). The
/// research shape is Goose's fallback after 2 consecutive
/// failures; locally, passing eval runs have used three
/// failure rounds before the gate cleared, and a changed
/// signature is a progress signal the identical ladder does
/// not have — so escalation lands on the third failure,
/// aligned with the identical ladder's escalation round,
/// instead of burning the fallback chain on the second.
/// The standard policy's escalation threshold; a declared
/// slice spec (ADR-147) overrides it per slice via
/// `RetryPolicy::escalation_at`.
const GATE_PRESSURE_ESCALATION_AT: u32 = 3;

/// Consecutive verification failures at which the run stops
/// with a structured diagnosis (ADR-135): the total
/// repair-round cap per gate sequence. Four repair rounds
/// (after failures 1-4) is one more than the identical
/// ladder allows, for the same progress-signal reason; a
/// round already earned by the identical ladder (strategy
/// change or its escalation) is never pre-empted by the cap,
/// so alternating signatures stop at the first failure at or
/// past the cap that earns no identical round.
/// The standard policy's repair-round cap; a declared slice
/// spec (ADR-147) overrides it per slice via
/// `RetryPolicy::cap`.
const GATE_PRESSURE_CAP: u32 = 5;

// ADR-147: the standard slice retry policy reproduces the
// ADR-135 thresholds exactly — pinned at compile time so the
// policy table and the standing behaviour cannot drift apart.
const _: () = assert!(RetryPolicy::Standard.escalation_at() == GATE_PRESSURE_ESCALATION_AT);
const _: () = assert!(RetryPolicy::Standard.cap() == GATE_PRESSURE_CAP);

/// Per-slice checkpoint caps (ADR-139): bounded storage is
/// the price of keeping before-images in memory. A window
/// that exceeds any cap is marked incomplete and its
/// restore is refused whole — never a partial restore that
/// leaves half the poison in place.
const CHECKPOINT_MAX_FILES: usize = 16;
const CHECKPOINT_MAX_FILE_BYTES: usize = 256 * 1024;
const CHECKPOINT_MAX_TOTAL_BYTES: usize = 1024 * 1024;

/// The unverified window's checkpoint (ADR-139): opened at
/// the first write after the last terminal gate pass (or
/// run start), it holds each touched file's slice-start
/// content (first touch in the window wins) and the session
/// head at that moment. Restoring puts files and transcript
/// back together; a terminal gate pass closes the window
/// and drops it — verified work is never restored away.
struct SliceCheckpoint {
    head: Option<crate::session::NodeId>,
    files: Vec<(PathBuf, String)>,
    bytes: usize,
    /// Why this checkpoint can never restore (cap exceeded,
    /// secret-looking path withheld). Stated at refusal.
    incomplete: Option<String>,
}

pub struct Engine {
    repo: PathBuf,
    reviewer: Reviewer,
    judge: Judge,
    judge_config: JudgeConfig,
    sandbox: SandboxExecutor,
    verification_commands: Vec<String>,
    stats: EngineStats,
    /// Hard cap so a misbehaving planner cannot loop forever.
    max_steps: u32,
    /// Wall-clock deadline for the whole run, if set. Checked at the top
    /// of every step; `None` means "no deadline" (the historical
    /// behaviour). Agent runs always set one.
    deadline: Option<std::time::Instant>,
    mode: ExecutionMode,
    language: LanguageLens,
    context: ContextWindowConfig,
    stagnation_policy: StagnationPolicy,
    /// Identical-failure streaks still open (ADR-060/117/125),
    /// most recent last, bounded. A history, not just the last
    /// failure: alternating two failing shapes (A B A B) must
    /// accumulate each shape's streak instead of resetting it on
    /// every switch. A streak leaves when its own command passes
    /// (verification) or a write to its file succeeds (write).
    failure_streaks: Vec<FailureStreak>,
    /// Consecutive verification failures since the last
    /// terminal gate pass (ADR-135), any signature. The
    /// identical streaks above cannot see a repair loop that
    /// changes the failure every round; this counts it.
    /// Write failures do not count (ADR-125 per-target
    /// pressure already bounds them), and a passing check
    /// does not reset it — check-pass/test-fail is one failed
    /// gate round, not progress to zero.
    gate_failure_pressure: u32,
    /// The one gate-pressure model escalation (ADR-135) has
    /// been offered this pressure window, accepted or
    /// declined; reset with the pressure on a terminal pass.
    gate_pressure_escalation_offered: bool,
    /// The offered escalation was accepted (the debug model
    /// advanced); named in the cap diagnosis.
    gate_pressure_escalation_accepted: bool,
    /// Normalized cores of this window's failures, bounded,
    /// for the cap diagnosis — the stop names what cycled.
    gate_failure_cores: Vec<String>,
    /// Fresh block hashes for files modified during this run.
    working_set: Vec<WorkingSetEntry>,
    /// Live event stream (agent runs only). `None` keeps the historical
    /// silent behaviour for human/desktop runs.
    event_sink: Option<EventSink>,
    /// First-touch snapshot sink (ADR-062): called with the
    /// workspace-relative path and the file's current content
    /// immediately before the first write to it in this engine
    /// segment, so the agent layer can persist the before-image
    /// a later `runs diff` compares against. The sink decides
    /// first-touch across segments and all storage bounds; the
    /// engine only guarantees the call happens before the write.
    /// `None` (human/desktop runs) captures nothing.
    snapshot_sink: Option<SnapshotSink>,
    /// Run id stamped on every emitted event.
    run_id: String,
    /// Clock for event `at_ms`; starts when the sink is attached.
    event_clock: Option<std::time::Instant>,
    /// Per-role tool scopes (ADR-024). Empty means "unrestricted" — the
    /// historical behaviour for every non-agent run.
    tool_scopes: BTreeMap<String, RoleScope>,
    /// Cancel marker file (`.ai/agent_runs/<id>.cancel`); when it exists
    /// the loop stops at the next step boundary.
    cancel_file: Option<PathBuf>,
    /// Operator steering inbox (ADR-619), drained at step boundaries.
    steer_file: Option<PathBuf>,
    /// The planner role that produced the current step's action, refreshed
    /// from the planner after each `next_action` call. Used for tool
    /// scoping; `None` when the planner reports none.
    current_role: Option<String>,
    /// Pre-existing failing test names the gate must not blame
    /// on the change (ADR-109, `limits.known_failing_tests`).
    known_failing_tests: Vec<String>,
    /// Cargo packages the canonical gate may skip while
    /// untouched (ADR-154, `limits.gate_exclude_packages`);
    /// the workspace's own `default-members` narrows the same
    /// way. Touching an excluded package expands the gate
    /// back to the full workspace.
    gate_exclude_packages: Vec<String>,
    /// How this segment obtains its gate baseline (ADR-118).
    /// `Disabled` (the default) keeps eval/desktop/human gate
    /// behaviour byte-identical and emits no baseline event;
    /// agent runs always set an explicit setting.
    baseline_setting: GateBaselineSetting,
    /// The resolved baseline for this segment, once
    /// `resolve_gate_baseline` has run.
    baseline: Option<GateBaseline>,
    /// Baseline tests already noted as fixed this segment, so
    /// the note fires once per newly-fixed set.
    baseline_fixed_noted: Vec<String>,
    /// The open unverified window's per-slice checkpoint
    /// (ADR-139); `None` until its first write, dropped on
    /// a terminal gate pass or after a restore.
    slice_checkpoint: Option<SliceCheckpoint>,
    /// The latest terminal gate pass, bound to the tree it
    /// passed on (ADR-142). `None` until a terminal command
    /// passes in a git workspace.
    gate_evidence: Option<GateEvidence>,
    /// Tree hash at segment start (ADR-142): `Done` re-judges
    /// test weakening over the whole segment against it.
    segment_base_tree: Option<String>,
}

impl Engine {
    pub fn new(repo: &Path) -> Self {
        let sandbox_config = SandboxConfig::default_for(repo);
        let judge_config = JudgeConfig::default();
        Self {
            repo: repo.to_path_buf(),
            reviewer: Reviewer::new(repo),
            judge: Judge::new(judge_config.clone()),
            judge_config,
            sandbox: SandboxExecutor::new(sandbox_config),
            verification_commands: Vec::new(),
            stats: EngineStats::default(),
            max_steps: 50,
            deadline: None,
            mode: ExecutionMode::Code,
            language: LanguageLens::Auto,
            context: ContextWindowConfig::default(),
            stagnation_policy: StagnationPolicy::EscalateTournament,
            failure_streaks: Vec::new(),
            gate_failure_pressure: 0,
            gate_pressure_escalation_offered: false,
            gate_pressure_escalation_accepted: false,
            gate_failure_cores: Vec::new(),
            working_set: Vec::new(),
            event_sink: None,
            snapshot_sink: None,
            run_id: String::new(),
            event_clock: None,
            tool_scopes: BTreeMap::new(),
            cancel_file: None,
            steer_file: None,
            current_role: None,
            known_failing_tests: Vec::new(),
            gate_exclude_packages: Vec::new(),
            baseline_setting: GateBaselineSetting::Disabled,
            baseline: None,
            baseline_fixed_noted: Vec::new(),
            slice_checkpoint: None,
            gate_evidence: None,
            segment_base_tree: None,
        }
    }

    /// Licence the judge's anti-test-weakening check to stand
    /// down (ADR-142) — set only when the task explicitly asks
    /// to remove/skip/weaken tests
    /// (`judge::task_allows_test_weakening`).
    pub fn with_allow_test_weakening(mut self, allow: bool) -> Self {
        self.judge_config.allow_test_weakening = allow;
        self.judge = Judge::new(self.judge_config.clone());
        self
    }

    /// Give the judge the task text for the symbol-removal
    /// licence check (ADR-164): a removed `pub fn` stands
    /// only when the task names it with a removal/rename
    /// verb (`judge::task_licenses_symbol_removal`).
    pub fn with_removal_licence_task(mut self, task: &str) -> Self {
        self.judge_config.removal_licence_task = task.to_string();
        self.judge = Judge::new(self.judge_config.clone());
        self
    }

    pub fn with_judge_config(mut self, config: JudgeConfig) -> Self {
        self.judge_config = config.clone();
        self.judge = Judge::new(config);
        self
    }

    /// Select the execution mode and language lens. Their guardrails are
    /// appended to the judge configuration.
    pub fn with_profile(mut self, mode: ExecutionMode, language: LanguageLens) -> Self {
        self.mode = mode;
        self.language = language;
        let mut guardrails: Vec<(String, String)> = Vec::new();
        for (token, message) in language.guardrails() {
            guardrails.push((token.to_string(), message.to_string()));
        }
        for (token, message) in mode.mode_guardrails() {
            guardrails.push((token.to_string(), message.to_string()));
        }
        self.judge_config = self.judge_config.clone().with_guardrails(guardrails);
        self.judge = Judge::new(self.judge_config.clone());
        self
    }

    pub fn with_context_window(mut self, config: ContextWindowConfig) -> Self {
        self.context = config;
        self
    }

    pub fn with_stagnation_policy(mut self, policy: StagnationPolicy) -> Self {
        self.stagnation_policy = policy;
        self
    }

    pub fn mode(&self) -> ExecutionMode {
        self.mode
    }

    pub fn language(&self) -> LanguageLens {
        self.language
    }

    /// Fresh hashes for every file modified during this run, for the pinned
    /// working-set tail.
    pub fn working_set(&self) -> &[WorkingSetEntry] {
        &self.working_set
    }

    pub fn with_sandbox_config(mut self, config: SandboxConfig) -> Self {
        self.sandbox = SandboxExecutor::new(config);
        self
    }

    /// Set gate-execution confinement mode (ADR-095), keeping the
    /// rest of the sandbox config (root, timeout, env allowlist).
    pub fn with_sandbox_mode(mut self, mode: va_core::sandbox::SandboxMode) -> Self {
        let config = SandboxConfig::default_for(&self.repo).with_mode(mode);
        self.sandbox = SandboxExecutor::new(config);
        self
    }

    pub fn with_verification_command(mut self, cmd: impl Into<String>) -> Self {
        self.verification_commands.push(cmd.into());
        self
    }

    pub fn with_max_steps(mut self, n: u32) -> Self {
        self.max_steps = n;
        self
    }

    pub fn with_known_failing_tests(mut self, names: Vec<String>) -> Self {
        self.known_failing_tests = names;
        self
    }

    /// Set the cargo packages the canonical gate may skip
    /// while untouched (ADR-154). Agent runs fill this from
    /// `limits.gate_exclude_packages`; empty keeps the plain
    /// gate (a workspace `default-members` still applies via
    /// cargo itself, with the same touch expansion).
    pub fn with_gate_exclude_packages(mut self, names: Vec<String>) -> Self {
        self.gate_exclude_packages = names;
        self
    }

    /// Set how this segment obtains its gate baseline
    /// (ADR-118). Agent runs resolve the setting from the
    /// role-map limits and the run record; every other caller
    /// leaves the `Disabled` default.
    pub fn with_gate_baseline(mut self, setting: GateBaselineSetting) -> Self {
        self.baseline_setting = setting;
        self
    }

    /// The resolved gate baseline for this segment, after
    /// `run` has started. `None` before resolution or when
    /// baseline handling is disabled.
    pub fn gate_baseline(&self) -> Option<&GateBaseline> {
        self.baseline.as_ref()
    }

    /// The resolved gate package scope for this workspace
    /// (ADR-154). Resolved fresh from the manifests so a
    /// manifest patch is never judged under a stale scope;
    /// the reads are a handful of small files.
    fn gate_scope(&self) -> GateScope {
        resolve_gate_scope(&self.repo, &self.gate_exclude_packages)
    }

    /// The canonical gate commands for this workspace, check
    /// first and test second when the language has one — the
    /// same pair the planner's terminal gate runs, scoped to
    /// the non-excluded workspace members (ADR-154).
    fn canonical_gate_commands(&self) -> Vec<String> {
        let check = self.language.verification_command(&self.repo);
        let test = self.language.test_command(&self.repo);
        self.gate_scope().base_commands(&check, test.as_deref())
    }

    /// The gate commands the current tree requires: the base
    /// scope, expanded to the full workspace when the
    /// git-visible touched set (earlier segments and outside
    /// edits included) falls in an excluded package or a
    /// Cargo manifest (ADR-154). An unreadable touched set
    /// fails closed to the full workspace.
    fn required_gate_commands(&self) -> Vec<String> {
        let check = self.language.verification_command(&self.repo);
        let test = self.language.test_command(&self.repo);
        let scope = self.gate_scope();
        if !scope.excludes_anything() {
            return scope.base_commands(&check, test.as_deref());
        }
        match self.reviewer.changed_paths() {
            Some(touched) => scope.commands_for_touched(&check, test.as_deref(), &touched),
            None => {
                scope.commands_for_touched(&check, test.as_deref(), &[PathBuf::from("Cargo.toml")])
            }
        }
    }

    /// Whether a passing `command` completes the canonical
    /// gate (ADR-135): the last canonical command (test when
    /// the language has one, else check), or a selected-test
    /// variant of it (`cargo test -- <names>`).
    fn is_terminal_gate_command(&self, command: &str) -> bool {
        let check = self.language.verification_command(&self.repo);
        let test = self.language.test_command(&self.repo);
        self.gate_scope()
            .terminal_variants(&check, test.as_deref())
            .iter()
            .any(|terminal| {
                command == terminal
                    || command
                        .strip_prefix(terminal.as_str())
                        .is_some_and(|rest| rest.starts_with(" --"))
            })
    }

    /// Whether the workspace carries the manifest the
    /// canonical gate commands need. Without one (an empty or
    /// scratch directory), `cargo check` failing with "could
    /// not find Cargo.toml" is not a baseline worth excluding
    /// anything for — capture is skipped, stated.
    fn gate_manifest_present(&self) -> bool {
        // One marker rule with detection and the gate commands
        // (ADR-329): a directory named Cargo.toml is not a
        // manifest, so its cargo failure earns no baseline.
        self.language.has_gate_manifest(&self.repo)
    }

    /// Resolve the gate baseline before the first planner
    /// step — hence before the first patch — and state the
    /// decision as a `GateBaseline` event (ADR-118). Capture
    /// cost counts against the run deadline like any other
    /// gate run; the event states it. Capture itself is
    /// bounded by that deadline (ADR-129, see
    /// `baseline_capture_budget`).
    fn resolve_gate_baseline(&mut self, session: &Session) {
        if self.baseline_setting == GateBaselineSetting::Disabled {
            return;
        }
        let commands = self.canonical_gate_commands();
        let baseline = match &self.baseline_setting {
            GateBaselineSetting::Disabled => return,
            GateBaselineSetting::Off => GateBaseline {
                source: BaselineSource::Off,
                commands: commands.clone(),
                failing_tests: Vec::new(),
                failing_test_fingerprints: Default::default(),
                check_signature: None,
                test_signature: None,
                duration_ms: 0,
                fingerprint: String::new(),
                detail: "limits.baseline is \"off\": no baseline captured, so                          pre-existing gate failures will fail the gate"
                    .to_string(),
            },
            GateBaselineSetting::Config => GateBaseline {
                source: BaselineSource::Config,
                commands: commands.clone(),
                failing_tests: self.known_failing_tests.clone(),
                failing_test_fingerprints: Default::default(),
                check_signature: None,
                test_signature: None,
                duration_ms: 0,
                fingerprint: String::new(),
                detail: format!(
                    "reused limits.known_failing_tests ({} declared name(s): {});                      the gate was not run for a baseline",
                    self.known_failing_tests.len(),
                    self.known_failing_tests.join(", ")
                ),
            },
            GateBaselineSetting::Resumed(recorded) => {
                let mut baseline = (**recorded).clone();
                let capture_ms = baseline.duration_ms;
                baseline.source = BaselineSource::Resumed;
                baseline.duration_ms = 0;
                baseline.detail = format!(
                    "reused the baseline recorded by this run's first segment                      ({} pre-existing failing test(s) excluded; capture cost                      {capture_ms} ms when taken, not recaptured on a possibly                      patched workspace)",
                    baseline.failing_tests.len()
                );
                if !baseline.failing_tests.is_empty() {
                    baseline
                        .detail
                        .push_str(&format!(": {}", baseline.failing_tests.join(", ")));
                }
                baseline
            }
            GateBaselineSetting::Skipped(reason) => GateBaseline {
                source: BaselineSource::Skipped,
                commands: commands.clone(),
                failing_tests: Vec::new(),
                failing_test_fingerprints: Default::default(),
                check_signature: None,
                test_signature: None,
                duration_ms: 0,
                fingerprint: String::new(),
                detail: format!("baseline skipped: {reason}"),
            },
            GateBaselineSetting::Auto => {
                if !self.gate_manifest_present() {
                    GateBaseline {
                        source: BaselineSource::Skipped,
                        commands: commands.clone(),
                        failing_tests: Vec::new(),
                        failing_test_fingerprints: Default::default(),
                        check_signature: None,
                        test_signature: None,
                        duration_ms: 0,
                        fingerprint: String::new(),
                        detail: format!(
                            "baseline skipped: no manifest for the canonical gate                              commands ({}) in this workspace, so there is no gate                              to baseline",
                            commands.join(" + ")
                        ),
                    }
                } else if self.cancel_requested() {
                    GateBaseline {
                        source: BaselineSource::Skipped,
                        commands: commands.clone(),
                        failing_tests: Vec::new(),
                        failing_test_fingerprints: Default::default(),
                        check_signature: None,
                        test_signature: None,
                        duration_ms: 0,
                        fingerprint: String::new(),
                        detail: "baseline skipped: cancellation was already                                  requested, so the gate was not run for a baseline"
                            .to_string(),
                    }
                } else {
                    // Cache reuse is free and never gated by
                    // the capture budget (ADR-129): only
                    // running the gate for a capture is.
                    let fingerprint = workspace_fingerprint(&self.repo, &commands);
                    match load_baseline_cache(&self.repo, &fingerprint, &commands) {
                        Ok(cached) => cached,
                        Err(reason)
                            if baseline_capture_budget(self.deadline)
                                == BaselineCaptureBudget::Skip =>
                        {
                            // Capture is bounded by the run
                            // deadline with at least half of
                            // what remains reserved for the
                            // actual work; too little left (or
                            // the deadline already spent) skips
                            // the capture, stated, instead of
                            // starting a gate the segment
                            // cannot afford.
                            GateBaseline {
                                source: BaselineSource::Skipped,
                                commands: commands.clone(),
                                failing_tests: Vec::new(),
                                failing_test_fingerprints: Default::default(),
                                check_signature: None,
                                test_signature: None,
                                duration_ms: 0,
                                fingerprint: String::new(),
                                detail: format!(
                                    "{reason}; baseline skipped: too little of the run deadline remains to capture a baseline and still do the work, so the gate was not run for a baseline"
                                ),
                            }
                        }
                        Err(reason) => {
                            // Each command's timeout is the
                            // capture budget still unspent
                            // (ADR-129), so check + test together
                            // cannot exceed the budget however
                            // they split it. No deadline: the
                            // sandbox's own per-command timeout
                            // stands, now actually enforced on
                            // the whole process tree.
                            let budget = baseline_capture_budget(self.deadline);
                            let capture_started = std::time::Instant::now();
                            let sandbox = &self.sandbox;
                            let captured =
                                capture_baseline(&commands, fingerprint, |command| {
                                    let timeout = match budget {
                                        BaselineCaptureBudget::Bounded(budget) => budget
                                            .saturating_sub(capture_started.elapsed())
                                            .max(std::time::Duration::from_secs(1)),
                                        // Skip never reaches capture
                                        // (checked above); Unbounded
                                        // keeps the sandbox timeout.
                                        BaselineCaptureBudget::Unbounded
                                        | BaselineCaptureBudget::Skip => {
                                            sandbox.config_timeout()
                                        }
                                    };
                                    sandbox
                                        .execute_with_timeout(command, None, timeout)
                                        .map(|res| BaselineCommandOutcome {
                                            success: res.success,
                                            stdout: res.stdout,
                                            stderr: res.stderr,
                                            timed_out: res.timed_out,
                                            duration_ms: res.duration.as_millis() as u64,
                                        })
                                        .map_err(|e| e.to_string())
                                });
                            let mut captured = captured;
                            // The capture gate itself can create
                            // files the fingerprint hashes (a
                            // first `cargo test` writes
                            // Cargo.lock); key the cache by the
                            // workspace as capture left it, or
                            // the next run would recapture once
                            // for no real change.
                            captured.fingerprint =
                                workspace_fingerprint(&self.repo, &commands);
                            store_baseline_cache(&self.repo, &captured);
                            captured.detail =
                                format!("{reason}; {}", captured.detail);
                            captured
                        }
                    }
                }
            }
        };
        let mut baseline = baseline;
        let scope_note = self.gate_scope().note;
        if !scope_note.is_empty() && !baseline.detail.contains(&scope_note) {
            baseline.detail = format!("{}; {scope_note}", baseline.detail);
        }
        self.stats.baseline_duration_ms = baseline.duration_ms;
        self.emit(
            AgentEventKind::GateBaseline {
                source: baseline.source.as_str().to_string(),
                commands: baseline.commands.clone(),
                failing_tests: baseline.failing_tests.clone(),
                failing_test_fingerprints: baseline.failing_test_fingerprints.clone(),
                check_signature: baseline.check_signature.clone(),
                test_signature: baseline.test_signature.clone(),
                duration_ms: baseline.duration_ms,
                fingerprint: baseline.fingerprint.clone(),
                detail: baseline.detail.clone(),
            },
            0,
            session,
        );
        self.baseline = Some(baseline);
    }

    /// Note baseline tests a full canonical test gate no
    /// longer reports failing (ADR-118): fixed, removed, or
    /// renamed by the change. Noted once per newly-fixed set,
    /// never an error. Returns the newly-fixed names so the
    /// verification detail can state them to the planner.
    fn note_fixed_baseline_tests(
        &mut self,
        command: &str,
        stdout: &str,
        stderr: &str,
        session: &Session,
    ) -> Vec<String> {
        let Some(baseline) = &self.baseline else {
            return Vec::new();
        };
        if baseline.test_command() != Some(command) || baseline.failing_tests.is_empty() {
            return Vec::new();
        }
        let current = failing_test_names(stdout, stderr);
        let newly_fixed: Vec<String> = fixed_baseline_tests(baseline, &current)
            .into_iter()
            .filter(|name| !self.baseline_fixed_noted.contains(name))
            .collect();
        if newly_fixed.is_empty() {
            return Vec::new();
        }
        self.baseline_fixed_noted
            .extend(newly_fixed.iter().cloned());
        self.emit(
            AgentEventKind::GateBaselineUpdate {
                fixed_tests: newly_fixed.clone(),
                detail: format!(
                    "{} baseline failing test(s) no longer failing (fixed, removed, or renamed): {}",
                    newly_fixed.len(),
                    newly_fixed.join(", ")
                ),
            },
            self.stats.steps,
            session,
        );
        newly_fixed
    }

    /// Bound the whole run by wall-clock time. The deadline is checked at
    /// the top of every step and aborts with
    /// `EngineError::DeadlineExceeded` — an honest failure, never a silent
    /// "completed". A zero duration aborts before the first step.
    pub fn with_deadline(mut self, duration: std::time::Duration) -> Self {
        // ADR-184: an absurd duration saturates at one hour
        // (the role-map run-timeout bound) instead of
        // overflowing `Instant + Duration` into a panic.
        let now = std::time::Instant::now();
        self.deadline = Some(
            now.checked_add(duration)
                .unwrap_or_else(|| now + std::time::Duration::from_secs(3600)),
        );
        self
    }

    /// Attach a live event sink for an agent run. The clock starts here,
    /// so event `at_ms` is milliseconds since just before the run.
    pub fn with_event_sink(mut self, sink: EventSink) -> Self {
        self.event_sink = Some(sink);
        self.event_clock = Some(std::time::Instant::now());
        self
    }

    /// Attach the first-touch snapshot sink (ADR-062). It is
    /// called before every file write with the path and the
    /// pre-write content; persisting only the first touch per
    /// run (across resume segments) is the sink's job.
    pub fn with_snapshot_sink(mut self, sink: SnapshotSink) -> Self {
        self.snapshot_sink = Some(sink);
        self
    }

    /// Stamp this run id on every emitted event.
    pub fn with_run_id(mut self, run_id: impl Into<String>) -> Self {
        self.run_id = run_id.into();
        self
    }

    /// Per-role tool scopes for this run (ADR-024). An empty map means
    /// unrestricted. A role with no entry falls back to its default scope.
    pub fn with_tool_scopes(mut self, scopes: BTreeMap<String, RoleScope>) -> Self {
        self.tool_scopes = scopes;
        self
    }

    /// Cancel marker file: when it exists the loop stops at the next step
    /// boundary with `EngineError::Cancelled`.
    pub fn with_cancel_file(mut self, path: PathBuf) -> Self {
        self.cancel_file = Some(path);
        self
    }

    /// Operator steering inbox: follow-up and clarification
    /// messages queued for this run are applied once, in
    /// sequence order, at the next step boundary (ADR-619).
    pub fn with_steer_file(mut self, path: PathBuf) -> Self {
        self.steer_file = Some(path);
        self
    }

    fn apply_steering(&mut self, session: &mut Session) -> Result<(), EngineError> {
        if self.steer_file.is_none() || self.run_id.is_empty() {
            return Ok(());
        }
        let messages = crate::agent_runs::read_steer_messages(&self.repo, &self.run_id)
            .map_err(|e| EngineError::Aborted(format!("{}; {}", e.message, e.fix)))?;
        let applied: std::collections::BTreeSet<String> = session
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
            .collect();
        for message in messages {
            if applied.contains(&message.message_id) {
                continue;
            }
            session.push(NodeKind::Thought {
                text: format!(
                    "[operator steer id={} seq={} kind={}]\n{}",
                    message.message_id,
                    message.seq,
                    message.kind.as_str(),
                    message.message
                ),
            });
            // Commit each message before staging the next:
            // Session::push parents on the committed head, so
            // a multi-message batch staged at once would mint
            // sibling roots the trajectory loader refuses.
            if let Err(error) = session.commit() {
                session.discard_pending();
                return Err(error.into());
            }
        }
        Ok(())
    }

    /// Emit one event to the sink, if one is attached. Never panics: a
    /// failing sink must not take the run down with it.
    fn emit(&mut self, kind: AgentEventKind, step: u32, session: &Session) {
        let Some(sink) = self.event_sink.as_mut() else {
            return;
        };
        let at_ms = self
            .event_clock
            .map(|t| t.elapsed().as_millis() as u64)
            .unwrap_or(0);
        let event = AgentEvent::new(self.run_id.clone(), step, at_ms, kind);
        sink(&event, session);
    }

    /// Whether the run's cancel marker exists.
    fn cancel_requested(&self) -> bool {
        self.cancel_file
            .as_ref()
            .is_some_and(|p| crate::agent_runs::cancel_marker_present(p))
    }

    /// Enforce the acting role's tool scope for one tool use. Unrestricted
    /// when no scopes are configured (every non-agent run) or when the
    /// planner reports no acting role.
    fn check_scope(&mut self, tool: &str, session: &Session) -> Result<(), EngineError> {
        if self.tool_scopes.is_empty() {
            return Ok(());
        }
        let Some(role) = self.current_role.clone() else {
            return Ok(());
        };
        let scope = self.tool_scopes.get(&role).copied().unwrap_or_else(|| {
            va_core::knowledge::Role::parse(&role)
                .map(|r| RoleScope::default_for(&r))
                .unwrap_or_else(RoleScope::read_only)
        });
        let allowed = match tool {
            "patch" => scope.patch,
            "verify" => scope.verify,
            _ => true,
        };
        if allowed {
            return Ok(());
        }
        let reason = match tool {
            "patch" => format!("role `{role}` has patch=false in its tool scope (read-only role)"),
            "verify" => {
                format!("role `{role}` has verify=false in its tool scope (no shell commands)")
            }
            _ => format!("role `{role}` may not use tool `{tool}`"),
        };
        let step = self.stats.steps;
        self.emit(
            AgentEventKind::ScopeDenied {
                role: role.clone(),
                tool: tool.to_string(),
                reason: reason.clone(),
            },
            step,
            session,
        );
        Err(EngineError::ScopeDenied {
            role,
            tool: tool.to_string(),
            reason,
        })
    }

    pub fn stats(&self) -> &EngineStats {
        &self.stats
    }

    /// Borrow the underlying reviewer, e.g. to take a checkpoint or read the
    /// current delta.
    pub fn reviewer(&self) -> &Reviewer {
        &self.reviewer
    }

    /// Run the loop until the planner says `Done`, a verification fails, or
    /// the judge exhausts its single retry.
    pub fn run<P: Planner>(
        &mut self,
        session: &mut Session,
        planner: &mut P,
    ) -> Result<Vec<StepRecord>, EngineError> {
        let mut records = Vec::new();

        // ADR-627: the terminal gate verification is Debug's job
        // (the planner stamps action_role=debug for it), so a
        // write-mode run whose debug scope states verify=false
        // can never finish ok — it used to spend the whole run
        // and die ScopeDenied at the gate, with no prompt ever
        // stating the restriction. Refuse before the planner,
        // the baseline, or any patch, naming the fix. Chat mode
        // never reaches the gate and is not refused; no scopes
        // installed stays unrestricted, as in check_scope.
        if self.mode.allows_writes() && !self.tool_scopes.is_empty() {
            let debug_scope = self
                .tool_scopes
                .get("debug")
                .copied()
                .unwrap_or_else(|| RoleScope::default_for(&va_core::knowledge::Role::Debug));
            if !debug_scope.verify {
                let reason = DEBUG_VERIFY_FALSE_REASON.to_string();
                let step = self.stats.steps;
                self.emit(
                    AgentEventKind::ScopeDenied {
                        role: "debug".to_string(),
                        tool: "verify".to_string(),
                        reason: reason.clone(),
                    },
                    step,
                    session,
                );
                return Err(EngineError::ScopeDenied {
                    role: "debug".to_string(),
                    tool: "verify".to_string(),
                    reason,
                });
            }
        }

        // The planner owns model calls, so it owns the reserve check —
        // but the engine owns the deadline. Hand it over once, up
        // front (ADR-036); a planner that never calls a model ignores
        // it via the trait default.
        planner.set_deadline(self.deadline);

        // Checkpoint before the baseline (ADR-129): a cold
        // capture is the longest pre-step work a segment does,
        // and wave 43's segment died inside it with no
        // checkpoint at all, so resume refused
        // `run_checkpoint_missing` and the run was lost. The
        // run layer persists the session on this event exactly
        // as on a plan checkpoint (ADR-070); a death during
        // capture now resumes (and, with no patches landed,
        // may capture then). Only when baseline handling is
        // enabled — other callers' event streams are unchanged.
        if self.baseline_setting != GateBaselineSetting::Disabled {
            self.emit(
                AgentEventKind::Checkpoint {
                    session_head: session.head(),
                },
                self.stats.steps,
                session,
            );
        }

        // Gate baseline (ADR-118): resolved before the first
        // step, hence before the first patch, so pre-existing
        // failures are never blamed on the change.
        self.resolve_gate_baseline(session);

        // ADR-142: the segment-start tree. `Done` re-judges
        // test weakening over the whole segment against it.
        self.segment_base_tree = self.reviewer.worktree_tree_hash();

        while self.stats.steps < self.max_steps {
            if let Some(deadline) = self.deadline {
                if std::time::Instant::now() >= deadline {
                    return Err(EngineError::DeadlineExceeded {
                        steps: self.stats.steps,
                    });
                }
            }
            // Cancel takes effect at the next step boundary: the marker
            // file is how `agent cancel` stops a running run.
            if self.cancel_requested() {
                let steps = self.stats.steps;
                self.emit(AgentEventKind::CancelRequested, steps, session);
                return Err(EngineError::Cancelled { steps });
            }
            self.apply_steering(session)?;
            self.stats.steps += 1;

            // Automatic context management: compact the *view* at the model's
            // watermark. The immutable DAG is never mutated, so replay and
            // rollback keep working exactly as before.
            let (surface, compacted) = session.context_surface_with_budget(&self.context)?;
            self.stats.context_tokens = surface.estimate_tokens();
            if compacted > 0 {
                self.stats.context_compactions += 1;
            }

            // Checkpoint so this step's delta is precisely attributable.
            if self.reviewer.is_repository() {
                let _ = self.reviewer.checkpoint();
            }

            // A reserve trip is the planner refusing to start new model
            // work, not a step that failed: the step never started, so
            // the completed count is one less than the in-progress
            // counter, and the run log gets the warning event (ADR-036).
            // Any other planner error propagates untouched.
            let action = match planner.next_action(session) {
                Ok(action) => action,
                Err(EngineError::DeadlineReserve { remaining_ms, .. }) => {
                    let steps = self.stats.steps.saturating_sub(1);
                    self.emit(
                        AgentEventKind::DeadlineWarning { remaining_ms },
                        steps,
                        session,
                    );
                    return Err(EngineError::DeadlineReserve {
                        steps,
                        remaining_ms,
                    });
                }
                Err(e) => return Err(e),
            };
            let label = describe(&action);
            self.current_role = planner.acting_role().map(str::to_string);
            self.emit(
                AgentEventKind::StepStarted {
                    action: label.clone(),
                    role: self.current_role.clone(),
                },
                self.stats.steps,
                session,
            );

            match action {
                Action::Done => {
                    // Durable onYield verification gate (ported from pi/packages/durable)
                    if self.reviewer.is_repository() {
                        let verdict = self.reviewer.review_since_checkpoint(&self.judge)?;
                        if let Verdict::Reject(findings) = verdict {
                            let feedback = Judge::feedback(&findings);
                            self.stats.judge_rejections += 1;
                            records.push(StepRecord {
                                action: label.clone(),
                                verified: false,
                                judge: Some(feedback.clone()),
                            });
                            self.emit(
                                AgentEventKind::StepFinished {
                                    action: label.clone(),
                                    verified: false,
                                    judge: Some(feedback.clone()),
                                    gate_command: None,
                                    gate_tree: None,
                                },
                                self.stats.steps,
                                session,
                            );
                            if self.judge.record_failure() {
                                self.stats.retries_used += 1;
                                session.push(NodeKind::Thought {
                                    text: format!("onYield judge feedback: {feedback}"),
                                });
                                session.commit()?;
                                continue;
                            } else {
                                session.push(NodeKind::Verification {
                                    passed: false,
                                    detail: "onYield judge rejected diff".to_string(),
                                });
                                session.commit()?;
                                session.rollback_to_last_verified()?;
                                return Err(EngineError::Rejected(feedback));
                            }
                        }
                    }

                    // ADR-142/164: test weakening and unasked
                    // symbol removal are re-judged over the
                    // WHOLE segment at Done. The per-write
                    // judge already rejected them once; a planner
                    // that ignores that feedback and says Done
                    // anyway must not land them. Only those two
                    // finding kinds count here — the rest were
                    // judged per step. Restoring the test or
                    // function in the retry makes the segment
                    // net zero and Done proceeds.
                    if self.stats.patches_applied > 0 {
                        if let Some(base) = self.segment_base_tree.clone() {
                            if let Verdict::Reject(findings) =
                                self.reviewer.review_since_id(&base, &self.judge)?
                            {
                                let weakening: Vec<_> = findings
                                    .into_iter()
                                    .filter(|f| {
                                        f.kind == FindingKind::TestWeakening
                                            || f.kind == FindingKind::SymbolRemoval
                                    })
                                    .collect();
                                if !weakening.is_empty() {
                                    let feedback = Judge::feedback(&weakening);
                                    self.stats.judge_rejections += 1;
                                    records.push(StepRecord {
                                        action: label.clone(),
                                        verified: false,
                                        judge: Some(feedback.clone()),
                                    });
                                    self.emit(
                                        AgentEventKind::StepFinished {
                                            action: label.clone(),
                                            verified: false,
                                            judge: Some(feedback.clone()),
                                            gate_command: None,
                                            gate_tree: None,
                                        },
                                        self.stats.steps,
                                        session,
                                    );
                                    if self.judge.record_failure() {
                                        self.stats.retries_used += 1;
                                        session.push(NodeKind::Thought {
                                            text: format!(
                                                "onYield segment-guard feedback: {feedback}"
                                            ),
                                        });
                                        session.commit()?;
                                        continue;
                                    } else {
                                        session.push(NodeKind::Verification {
                                            passed: false,
                                            detail:
                                                "onYield segment guard rejected the segment diff"
                                                    .to_string(),
                                        });
                                        session.commit()?;
                                        session.rollback_to_last_verified()?;
                                        return Err(EngineError::Rejected(feedback));
                                    }
                                }
                            }
                        }
                    }

                    // Run configured verification commands through sandboxed executor
                    for cmd in &self.verification_commands.clone() {
                        self.stats.verifications_run += 1;
                        let res = self
                            .sandbox
                            .execute(cmd, None)
                            .map_err(|e| EngineError::Io(std::io::Error::other(e.to_string())))?;
                        // ADR-118: the Done gate judges baseline
                        // exclusions exactly like a Verify step.
                        let judgement = judge_gate(
                            cmd,
                            res.success,
                            &res.stdout,
                            &res.stderr,
                            &self.known_failing_tests,
                            self.baseline.as_ref(),
                        );
                        if !judgement.passed {
                            let pinned = crate::diagnostics::DiagnosticPinpointer::pin_from_output(
                                &self.repo,
                                &format!("{}\n{}", res.stdout, res.stderr),
                            );
                            // ADR-168: a failure note (e.g. the
                            // gate tool never resolved, with its
                            // remediation) leads the detail; a
                            // bare shell error names no fix.
                            let detail = if !judgement.note.is_empty() {
                                format!("onYield verify `{cmd}` failed: {}", judgement.note)
                            } else if !pinned.is_empty() {
                                let feedback =
                                    crate::diagnostics::PinnedDiagnostic::format_feedback(&pinned);
                                format!("onYield verify `{cmd}` failed:\n{feedback}")
                            } else {
                                format!("onYield verify `{cmd}` failed: {}", res.stderr)
                            };

                            session.push(NodeKind::Verification {
                                passed: false,
                                detail: detail.clone(),
                            });
                            session.commit()?;
                            session.rollback_to_last_verified()?;
                            return Err(EngineError::Verify {
                                command: cmd.clone(),
                                code: res.exit_code.unwrap_or(-1),
                                stderr: detail,
                            });
                        }
                    }

                    // ADR-142: a configured verification that
                    // just passed certifies the current tree.
                    if let Some(last) = self.verification_commands.last().cloned() {
                        if let Some(tree) = self.reviewer.worktree_tree_hash() {
                            self.gate_evidence = Some(GateEvidence {
                                tree,
                                command: last,
                            });
                        }
                    }

                    // ADR-142: tree-bound evidence. When no
                    // configured verification just ran, `Done`
                    // is accepted only on a terminal gate pass
                    // recorded against the CURRENT tree; a
                    // missing/stale pass makes the engine re-run
                    // the canonical gate itself, deterministically,
                    // before `Done` can certify anything.
                    self.ensure_fresh_gate_evidence(session)?;

                    // All gates passed: the verified hash binds
                    // the tree that was certified (ADR-142), not
                    // merely the transcript head — two different
                    // trees can no longer share one evidence hash.
                    let certified_tree = self
                        .gate_evidence
                        .as_ref()
                        .map(|e| e.tree.clone())
                        .or_else(|| self.reviewer.worktree_tree_hash());
                    let verified_hash = crate::session::fnv1a64(
                        format!(
                            "verified:{}:{}",
                            certified_tree
                                .clone()
                                .unwrap_or_else(|| session.head().unwrap_or(0).to_string()),
                            self.stats.steps
                        )
                        .as_bytes(),
                    );
                    let detail = match &certified_tree {
                        Some(tree) => format!(
                            "planner reported Done; all verification gates passed; tree {tree}"
                        ),
                        None => "planner reported Done; all verification gates passed".to_string(),
                    };

                    let v_id = session.push(NodeKind::Verification {
                        passed: true,
                        detail,
                    });
                    session.commit()?;
                    let _ = session.record_judge_verified(v_id, verified_hash);

                    records.push(StepRecord {
                        action: label,
                        verified: true,
                        judge: None,
                    });
                    self.emit(
                        AgentEventKind::StepFinished {
                            action: describe(&Action::Done),
                            verified: true,
                            judge: None,
                            // ADR-143: the receipt binds Done to
                            // the evidence it certified.
                            gate_command: self.gate_evidence.as_ref().map(|e| e.command.clone()),
                            gate_tree: certified_tree.clone(),
                        },
                        self.stats.steps,
                        session,
                    );
                    return Ok(records);
                }
                Action::Abort {
                    reason,
                    stop_reason,
                } => {
                    session.push(NodeKind::Thought {
                        text: format!("abort: {reason}"),
                    });
                    session.commit()?;
                    self.emit(
                        AgentEventKind::StepFinished {
                            action: format!("abort: {reason}"),
                            verified: false,
                            judge: None,
                            gate_command: None,
                            gate_tree: None,
                        },
                        self.stats.steps,
                        session,
                    );
                    return Err(EngineError::from_abort(reason, stop_reason));
                }
                Action::Patch { path, op } => {
                    self.stats.patch_attempts += 1;
                    self.check_write(&path, session)?;
                    let before = va_core::router::read_workspace_text(
                        &self.repo,
                        &path,
                        va_core::router::SOURCE_MAX_BYTES,
                    )
                    .map_err(|e| EngineError::Io(std::io::Error::other(e)))?;
                    let (after, edit_tier) = match apply_patch_with_tier(&before, &op) {
                        Ok(resolved) => resolved,
                        Err(e) => {
                            let failure = StepFailure {
                                language: self.language.as_str().to_string(),
                                domain: self.mode.as_str().to_string(),
                                file: Some(display_rel_path(&path)),
                                block_hash: Some(op.target_hash),
                                command: "patch".to_string(),
                                detail: e.to_string(),
                                write_shape: Some(crate::experience::patch_shape_signature(
                                    &display_rel_path(&path),
                                    Some(op.target_hash),
                                    &op.replacement,
                                )),
                            };
                            if self.note_write_failure(&label, &failure, planner, session)? {
                                continue;
                            }
                            return Err(EngineError::Patch(e));
                        }
                    };
                    if let Some(detail) = self.edit_time_check(&path, &before, &after, planner)? {
                        let failure = StepFailure {
                            language: self.language.as_str().to_string(),
                            domain: self.mode.as_str().to_string(),
                            file: Some(display_rel_path(&path)),
                            block_hash: Some(op.target_hash),
                            command: "patch".to_string(),
                            detail: detail.clone(),
                            write_shape: Some(crate::experience::patch_shape_signature(
                                &display_rel_path(&path),
                                Some(op.target_hash),
                                &op.replacement,
                            )),
                        };
                        if self.note_write_failure(&label, &failure, planner, session)? {
                            continue;
                        }
                        return Err(EngineError::Patch(
                            crate::patcher::PatchError::EditRejected { detail },
                        ));
                    }
                    if self.finish_file_write(
                        &label,
                        &path,
                        &before,
                        &after,
                        edit_tier.as_str(),
                        &mut records,
                        session,
                    )? {
                        continue;
                    }
                }
                Action::Rewrite {
                    path,
                    content,
                    expected_file_hash,
                } => {
                    self.stats.patch_attempts += 1;
                    self.check_write(&path, session)?;
                    let before = va_core::router::read_workspace_text(
                        &self.repo,
                        &path,
                        va_core::router::SOURCE_MAX_BYTES,
                    )
                    .map_err(|e| EngineError::Io(std::io::Error::other(e)))?;
                    // Fail-closed before touching disk: an empty
                    // rewrite would delete the file, and a drifted
                    // file means someone else edited it since the
                    // planner read it for the prompt — refusing is
                    // the only safe answer in both cases.
                    let after = if content.trim().is_empty() {
                        Err(crate::patcher::PatchError::EmptyReplacement)
                    } else if crate::patcher::hash_file(&before) != expected_file_hash {
                        Err(crate::patcher::PatchError::FileDrifted {
                            expected: expected_file_hash,
                            actual: crate::patcher::hash_file(&before),
                        })
                    } else {
                        // ADR-264: a rewrite keeps the file's own
                        // line endings, final-newline presence,
                        // and BOM, exactly as the patch tiers do.
                        Ok(crate::patcher::adapt_rewrite_to_source(&before, &content))
                    };
                    let after = match after {
                        Ok(after) => after,
                        Err(e) => {
                            let failure = StepFailure {
                                language: self.language.as_str().to_string(),
                                domain: self.mode.as_str().to_string(),
                                file: Some(display_rel_path(&path)),
                                block_hash: None,
                                command: "rewrite".to_string(),
                                detail: e.to_string(),
                                write_shape: Some(crate::experience::patch_shape_signature(
                                    &display_rel_path(&path),
                                    None,
                                    &content,
                                )),
                            };
                            if self.note_write_failure(&label, &failure, planner, session)? {
                                continue;
                            }
                            return Err(EngineError::Patch(e));
                        }
                    };
                    if let Some(detail) = self.edit_time_check(&path, &before, &after, planner)? {
                        let failure = StepFailure {
                            language: self.language.as_str().to_string(),
                            domain: self.mode.as_str().to_string(),
                            file: Some(display_rel_path(&path)),
                            block_hash: None,
                            command: "rewrite".to_string(),
                            detail: detail.clone(),
                            write_shape: Some(crate::experience::patch_shape_signature(
                                &display_rel_path(&path),
                                None,
                                &content,
                            )),
                        };
                        if self.note_write_failure(&label, &failure, planner, session)? {
                            continue;
                        }
                        return Err(EngineError::Patch(
                            crate::patcher::PatchError::EditRejected { detail },
                        ));
                    }
                    if self.finish_file_write(
                        &label,
                        &path,
                        &before,
                        &after,
                        "rewrite",
                        &mut records,
                        session,
                    )? {
                        continue;
                    }
                }
                Action::Hashline { path, op } => {
                    // ADR-145: same accounting and gates as a
                    // block patch — attempts denominator,
                    // anchor failure as a write failure with
                    // remediation detail, edit-time compile
                    // check, then the shared finish path.
                    self.stats.patch_attempts += 1;
                    self.check_write(&path, session)?;
                    let before = va_core::router::read_workspace_text(
                        &self.repo,
                        &path,
                        va_core::router::SOURCE_MAX_BYTES,
                    )
                    .map_err(|e| EngineError::Io(std::io::Error::other(e)))?;
                    let after = match apply_hashline(&before, &op) {
                        Ok(updated) => updated,
                        Err(e) => {
                            let failure = StepFailure {
                                language: self.language.as_str().to_string(),
                                domain: self.mode.as_str().to_string(),
                                file: Some(display_rel_path(&path)),
                                block_hash: None,
                                command: "hashline".to_string(),
                                detail: e.to_string(),
                                write_shape: Some(crate::experience::patch_shape_signature(
                                    &display_rel_path(&path),
                                    None,
                                    &op.replacement,
                                )),
                            };
                            if self.note_write_failure(&label, &failure, planner, session)? {
                                continue;
                            }
                            return Err(EngineError::Patch(e));
                        }
                    };
                    if let Some(detail) = self.edit_time_check(&path, &before, &after, planner)? {
                        let failure = StepFailure {
                            language: self.language.as_str().to_string(),
                            domain: self.mode.as_str().to_string(),
                            file: Some(display_rel_path(&path)),
                            block_hash: None,
                            command: "hashline".to_string(),
                            detail: detail.clone(),
                            write_shape: Some(crate::experience::patch_shape_signature(
                                &display_rel_path(&path),
                                None,
                                &op.replacement,
                            )),
                        };
                        if self.note_write_failure(&label, &failure, planner, session)? {
                            continue;
                        }
                        return Err(EngineError::Patch(
                            crate::patcher::PatchError::EditRejected { detail },
                        ));
                    }
                    if self.finish_file_write(
                        &label,
                        &path,
                        &before,
                        &after,
                        "hashline",
                        &mut records,
                        session,
                    )? {
                        continue;
                    }
                }
                Action::Verify { command } => {
                    // Per-role tool scope (ADR-024): a role without shell
                    // access may not run verification commands.
                    self.check_scope("verify", session)?;
                    self.stats.verifications_run += 1;
                    let res = self
                        .sandbox
                        .execute(&command, None)
                        .map_err(|e| EngineError::Io(std::io::Error::other(e.to_string())))?;
                    // ADR-109/118 baseline: a gate whose only
                    // failures were already present before the
                    // first patch (declared known-failing tests
                    // or the auto-detected baseline) passes,
                    // stated — the change is not blamed for
                    // failures it did not cause. Any new failure
                    // still fails.
                    let judgement = judge_gate(
                        &command,
                        res.success,
                        &res.stdout,
                        &res.stderr,
                        &self.known_failing_tests,
                        self.baseline.as_ref(),
                    );
                    let passed = judgement.passed;
                    let excluded = judgement.excluded.clone();
                    // ADR-203: the completion reviewer must hear
                    // about still-failing excluded tests from the
                    // gate that judged them, not infer a pass.
                    planner.on_gate_result(&command, &excluded);
                    let baseline_note = judgement.note.clone();
                    // A full test gate that no longer reports a
                    // baseline failure notes it fixed (ADR-118),
                    // pass or fail.
                    // Reliable only when the test binary
                    // actually ran: a pass, or a failure with
                    // named failing tests. A compile failure
                    // reports no names and proves nothing.
                    let fixed = if passed
                        || !failing_test_names(&res.stdout, &res.stderr).is_empty()
                    {
                        self.note_fixed_baseline_tests(&command, &res.stdout, &res.stderr, session)
                    } else {
                        Vec::new()
                    };

                    let (detail, mut err_detail) = if !passed && !baseline_note.is_empty() {
                        // ADR-168: the judgement's failure note
                        // (gate tool unresolvable + remediation)
                        // is the detail Debug and the operator
                        // act on, ahead of the raw shell error.
                        (
                            format!("{command} failed: {baseline_note}"),
                            format!("{baseline_note}\n{}", res.stderr),
                        )
                    } else if !passed {
                        let pinned = crate::diagnostics::DiagnosticPinpointer::pin_from_output(
                            &self.repo,
                            &format!("{}\n{}", res.stdout, res.stderr),
                        );
                        if !pinned.is_empty() {
                            let feedback =
                                crate::diagnostics::PinnedDiagnostic::format_feedback(&pinned);
                            (
                                format!("{command} failed:\n{feedback}"),
                                format!("{feedback}\n{}", res.stderr),
                            )
                        } else {
                            (format!("{command} → exit {:?}", res.exit_code), res.stderr)
                        }
                    } else {
                        let mut detail = format!("{command} → exit {:?}", res.exit_code);
                        if !baseline_note.is_empty() {
                            detail.push_str(&format!("; {baseline_note}"));
                        }
                        if !fixed.is_empty() {
                            detail.push_str(&format!(
                                "; {} baseline failing test(s) no longer failing (fixed, removed, or renamed): {}",
                                fixed.len(),
                                fixed.join(", ")
                            ));
                        }
                        (detail, String::new())
                    };
                    // ADR-039: a failing test gate reports on stdout,
                    // not stderr — `cargo test`, `go test`, `pytest`
                    // and `npm test` all print the failure report to
                    // stdout, and `cargo test` prints nothing at all
                    // to stderr on a test failure. The failure detail
                    // Debug receives is stderr-only today, so a test
                    // failure would reach Debug as an empty "RAW
                    // FAILURE OUTPUT" and the recovery would be blind.
                    // Append the (sandbox-bounded) stdout after the
                    // stderr, so the evidence travels with the
                    // failure. Check failures are unchanged: their
                    // stdout is empty, so nothing is appended.
                    if !passed && !res.stdout.trim().is_empty() {
                        err_detail.push_str(&format!("\n{}", res.stdout));
                    }

                    session.push(NodeKind::Verification { passed, detail });
                    session.commit()?;

                    // ADR-142/143: a terminal gate pass binds to
                    // the tree it passed on, snapshotted after
                    // the gate ran (files the gate itself
                    // rewrote are part of the certified tree).
                    // Computed before StepFinished so the slice
                    // receipt carries the evidence; reused below
                    // as the stored gate evidence, never
                    // rehashed into a possibly different tree.
                    let gate_tree = if passed && self.is_terminal_gate_command(&command) {
                        self.reviewer.worktree_tree_hash()
                    } else {
                        None
                    };

                    records.push(StepRecord {
                        action: label.clone(),
                        verified: passed,
                        judge: None,
                    });
                    self.emit(
                        AgentEventKind::Verification {
                            command: command.clone(),
                            passed,
                            excluded_baseline_failures: excluded.clone(),
                            duration_ms: Some(res.duration.as_millis() as u64),
                        },
                        self.stats.steps,
                        session,
                    );
                    self.emit(
                        AgentEventKind::StepFinished {
                            action: label,
                            verified: passed,
                            judge: None,
                            gate_command: gate_tree.as_ref().map(|_| command.clone()),
                            gate_tree: gate_tree.clone(),
                        },
                        self.stats.steps,
                        session,
                    );

                    if !passed {
                        // Roll back to the last verified node so the next
                        // attempt branches from a known-good state.
                        session.rollback_to_last_verified()?;
                        let failure = StepFailure {
                            language: self.language.as_str().to_string(),
                            domain: self.mode.as_str().to_string(),
                            file: None,
                            block_hash: None,
                            command: command.clone(),
                            detail: err_detail.clone(),
                            write_shape: None,
                        };
                        if self.note_failure(&failure, planner, session)? {
                            continue;
                        }
                        return Err(EngineError::Verify {
                            command,
                            code: res.exit_code.unwrap_or(-1),
                            stderr: err_detail,
                        });
                    }
                    // Only a pass of the streak's own command
                    // clears it; an unrelated passing verification
                    // (check between test failures) must not reset
                    // identical-failure stagnation (wave 24).
                    self.failure_streaks
                        .retain(|streak| streak.command != command);
                    // ADR-135: only a terminal gate pass ends
                    // the consecutive-failure window — the
                    // test command when the language has one
                    // (a selected-test variant of it counts),
                    // else the check command. A passing check
                    // before a failing test is the same gate
                    // round failing, so it must not reset.
                    if self.is_terminal_gate_command(&command) {
                        // ADR-142: the evidence tree snapshotted
                        // above, before StepFinished; any later
                        // coder write rehashes and stales it.
                        if let Some(tree) = gate_tree {
                            self.gate_evidence = Some(GateEvidence {
                                tree,
                                command: command.clone(),
                            });
                        }
                        // ADR-139: verified work closes the
                        // checkpoint window; it is never
                        // restored away by a later escalation.
                        self.slice_checkpoint = None;
                        self.gate_failure_pressure = 0;
                        self.gate_pressure_escalation_offered = false;
                        self.gate_pressure_escalation_accepted = false;
                        self.gate_failure_cores.clear();
                    }
                }
            }
        }

        // Exhausting the step cap is not success: the planner never reported
        // Done, so callers must not present the run as completed.
        Err(EngineError::StepCapExceeded {
            max_steps: self.max_steps,
        })
    }

    /// ADR-142: refuse to let `Done` certify a tree no terminal
    /// gate pass covers. The planner's own flags already re-run
    /// the gate after post-review patches, but they are planner
    /// state — a planner bug, a resume seam, or a write path
    /// that forgot to reset them would let a stale pass certify
    /// a changed tree. This is the deterministic backstop: when
    /// the recorded evidence is missing or its tree differs
    /// from the current tree, the engine re-runs the canonical
    /// gate itself (baseline exclusions judged exactly as a
    /// Verify step) and only a fresh pass lets `Done` proceed.
    /// Scoped like ADR-118: agent runs only (`baseline_setting`
    /// enabled), only when this segment actually wrote files,
    /// only in a git workspace (outside one there is no tree
    /// identity to bind — the same boundary the judge has), and
    /// never when configured verification commands just ran at
    /// `Done` on the current tree.
    fn ensure_fresh_gate_evidence(&mut self, session: &mut Session) -> Result<(), EngineError> {
        if self.baseline_setting == GateBaselineSetting::Disabled
            || self.stats.patches_applied == 0
            || !self.verification_commands.is_empty()
            || !self.reviewer.is_repository()
        {
            return Ok(());
        }
        let current = self.reviewer.worktree_tree_hash();
        let commands = self.required_gate_commands();
        let required_terminal = commands.last().cloned();
        let fresh = match (&self.gate_evidence, &current, &required_terminal) {
            (Some(evidence), Some(tree), Some(terminal)) => {
                &evidence.tree == tree && &evidence.command == terminal
            }
            _ => false,
        };
        if fresh {
            return Ok(());
        }
        let mut reason = match (&self.gate_evidence, &current) {
            (Some(evidence), Some(tree)) if &evidence.tree == tree => format!(
                "gate evidence `{}` does not cover this tree's required gate `{}`",
                evidence.command,
                required_terminal.as_deref().unwrap_or("")
            ),
            (Some(evidence), Some(tree)) => format!(
                "gate evidence stale: `{}` passed on tree {} but the tree is now {}",
                evidence.command, evidence.tree, tree
            ),
            _ => "no tree-bound gate evidence for this segment's writes".to_string(),
        };
        if commands != self.canonical_gate_commands() {
            reason.push_str(
                "; gate scope expanded to the full workspace because touched files fall in an excluded package or a Cargo manifest (ADR-154)",
            );
        }
        self.stats.stale_gate_reruns += 1;
        for cmd in &commands {
            self.stats.verifications_run += 1;
            let res = self
                .sandbox
                .execute(cmd, None)
                .map_err(|e| EngineError::Io(std::io::Error::other(e.to_string())))?;
            let judgement = judge_gate(
                cmd,
                res.success,
                &res.stdout,
                &res.stderr,
                &self.known_failing_tests,
                self.baseline.as_ref(),
            );
            self.emit(
                AgentEventKind::Verification {
                    command: cmd.clone(),
                    passed: judgement.passed,
                    excluded_baseline_failures: judgement.excluded.clone(),
                    duration_ms: Some(res.duration.as_millis() as u64),
                },
                self.stats.steps,
                session,
            );
            if !judgement.passed {
                // ADR-169: a did-not-run judgement's note (the
                // remediation) leads, exactly like the Verify
                // and onYield paths; the bare shell error names
                // no fix.
                let detail = if !judgement.note.is_empty() {
                    format!(
                        "{reason}; engine re-ran the canonical gate before Done and `{cmd}` failed: {}",
                        judgement.note
                    )
                } else {
                    format!(
                        "{reason}; engine re-ran the canonical gate before Done and `{cmd}` failed: {}",
                        res.stderr
                    )
                };
                session.push(NodeKind::Verification {
                    passed: false,
                    detail: detail.clone(),
                });
                session.commit()?;
                session.rollback_to_last_verified()?;
                return Err(EngineError::Verify {
                    command: cmd.clone(),
                    code: res.exit_code.unwrap_or(-1),
                    stderr: detail,
                });
            }
        }
        if let (Some(tree), Some(last)) = (self.reviewer.worktree_tree_hash(), commands.last()) {
            self.gate_evidence = Some(GateEvidence {
                tree: tree.clone(),
                command: last.clone(),
            });
            session.push(NodeKind::Verification {
                passed: true,
                detail: format!(
                    "{reason}; engine re-ran the canonical gate before Done; \
                     fresh evidence bound to tree {tree}"
                ),
            });
            session.commit()?;
        }
        Ok(())
    }

    /// Guards shared by every file-writing action (patch / rewrite):
    /// the mode must allow writes, the acting role's scope must allow
    /// the patch tool, and the path must stay inside the workspace.
    /// A rewrite is a write, so it is scoped as the patch tool —
    /// read-only roles are refused the same way as for block patches.
    fn check_write(&mut self, path: &Path, session: &mut Session) -> Result<(), EngineError> {
        if !self.mode.allows_writes() {
            return Err(EngineError::ReadOnlyMode {
                mode: self.mode.as_str().to_string(),
            });
        }
        // Per-role tool scope (ADR-024): a read-only role may not
        // write, whatever the planner asked for.
        self.check_scope("patch", session)?;
        // Reject traversal, absolute paths, Windows drive-relative
        // prefixes ("C:file" joins onto another drive's cwd), and
        // NTFS alternate data streams ("file.rs:stream").
        // ADR-607: a rooted path ("/etc/passwd") refuses by its
        // RootDir component too: on Windows it is rooted but not
        // absolute, so is_absolute alone let it reach the
        // canonical backstop instead of refusing here, and the
        // stated-path judge (ADR-590) rests on this writer never
        // stamping a leading-separator label.
        if path.components().any(|c| {
            matches!(
                c,
                std::path::Component::ParentDir
                    | std::path::Component::RootDir
                    | std::path::Component::Prefix(_)
            )
        }) || path.is_absolute()
            || path.to_string_lossy().contains(':')
        {
            return Err(EngineError::Io(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                format!(
                    "patch path must stay inside the workspace: {}",
                    display_rel_path(path)
                ),
            )));
        }
        // ADR-213: lexical shape is not confinement. A parent
        // directory symlinked out of the workspace used to let
        // the atomic rename land outside, and a symlinked final
        // component was silently detached by the rename (its
        // target read into the run first). Both refuse here,
        // before any read; an in-workspace parent symlink
        // writes to its real in-workspace location.
        va_core::router::workspace_write_target(&self.repo, path).map_err(|e| {
            EngineError::Io(std::io::Error::new(std::io::ErrorKind::InvalidInput, e))
        })?;
        Ok(())
    }

    /// Record a failed file write (patch or rewrite) as a
    /// `StepFailure`, emit the failed step, and ask the planner
    /// whether to retry. Returns `Ok(true)` when the planner wants
    /// another attempt (the caller continues the loop), `Ok(false)`
    /// when the run must fail with the write error. The caller builds
    /// the failure with `command` `"patch"` or `"rewrite"`: the
    /// planner counts verification failures — not write failures —
    /// towards rewrite eligibility, so a failed rewrite never makes
    /// itself eligible again.
    fn note_write_failure<P: Planner>(
        &mut self,
        label: &str,
        failure: &StepFailure,
        planner: &mut P,
        session: &mut Session,
    ) -> Result<bool, EngineError> {
        self.stats.patch_apply_failures += 1;
        self.emit(
            AgentEventKind::StepFinished {
                action: label.to_string(),
                verified: false,
                judge: None,
                gate_command: None,
                gate_tree: None,
            },
            self.stats.steps,
            session,
        );
        self.note_failure(failure, planner, session)
    }

    /// Edit-time compile check with rejection (ADR-130,
    /// SWE-agent/Crush shape): after a write computes its
    /// after-image, run the canonical compile command before
    /// the write is accepted; a failure rolls the file back
    /// and the compiler output rides the write-failure path
    /// to the coder in the same round, instead of surfacing
    /// at the gate after later patches built on broken code.
    /// Attribution is fail-closed: the check runs only when
    /// the gate baseline's compile command passed before the
    /// first patch (a pre-existing failure is never blamed on
    /// this edit), only for Rust/Go compile commands (Python
    /// compileall and `make` have side effects; `npx tsc`
    /// costs a download), and never when the planner defers
    /// for a multi-file intermediate state. Returns
    /// `Ok(Some(detail))` when the edit was rejected and
    /// rolled back, `Ok(None)` when accepted or skipped. On
    /// acceptance the after-image stays on disk;
    /// `finish_file_write` rewrites the same bytes through
    /// the atomic path.
    fn edit_time_check<P: Planner>(
        &mut self,
        path: &Path,
        before: &str,
        after: &str,
        planner: &P,
    ) -> Result<Option<String>, EngineError> {
        if before == after || planner.defer_edit_check(path) {
            return Ok(None);
        }
        let Some(baseline) = &self.baseline else {
            return Ok(None);
        };
        if baseline.check_signature.is_some() || !self.gate_manifest_present() {
            return Ok(None);
        }
        if !matches!(
            self.language.resolve(&self.repo),
            LanguageLens::Rust | LanguageLens::Go
        ) {
            return Ok(None);
        }
        // Bounded by the run deadline like baseline capture:
        // a check that cannot finish inside the remaining
        // budget is skipped, never a deadline death.
        let timeout = match self.deadline {
            Some(deadline) => {
                let remaining = deadline.saturating_duration_since(std::time::Instant::now());
                if remaining < std::time::Duration::from_secs(10) {
                    return Ok(None);
                }
                remaining.min(self.sandbox.config_timeout())
            }
            None => self.sandbox.config_timeout(),
        };
        let full = va_core::router::workspace_write_target(&self.repo, path)
            .map_err(|e| EngineError::Io(std::io::Error::other(e)))?;
        va_core::runtime::AtomicStateSync::write_atomic(full.as_path(), after.as_bytes())?;
        let command = self.language.verification_command(&self.repo);
        let res = self
            .sandbox
            .execute_with_timeout(&command, None, timeout)
            .map_err(|e| EngineError::Io(std::io::Error::other(e.to_string())))?;
        if res.success {
            return Ok(None);
        }
        // Roll back: the edit is rejected, the workspace keeps
        // the last compiling state, and the compiler's own
        // words (pinned to spans when possible) are the
        // feedback — no model tokens spent discovering it.
        va_core::runtime::AtomicStateSync::write_atomic(full.as_path(), before.as_bytes())?;
        let pinned = crate::diagnostics::DiagnosticPinpointer::pin_from_output(
            &self.repo,
            &format!("{}\n{}", res.stdout, res.stderr),
        );
        let evidence = if pinned.is_empty() {
            let tail: String = res
                .stderr
                .chars()
                .rev()
                .take(2000)
                .collect::<String>()
                .chars()
                .rev()
                .collect();
            tail
        } else {
            crate::diagnostics::PinnedDiagnostic::format_feedback(&pinned)
        };
        Ok(Some(format!(
            "edit rejected: `{command}` failed after this patch and the file was rolled back to its previous compiling state. Fix the error below in a new patch; do not repeat this patch unchanged.\n{evidence}"
        )))
    }

    /// Shared tail for file-writing actions (patch / rewrite):
    /// atomic write, stats, `PatchApplied` event, session node,
    /// working-set refresh, then the deterministic judge on the
    /// delta. A rewrite is reported as a patch application: it is a
    /// file write, the byte counts are the same shape, and the run
    /// summary's patch count stays meaningful; the step label
    /// (`rewrite <path>`) is what distinguishes it in the log.
    /// Returns `Ok(true)` when the judge rejected once and the loop
    /// should retry (the planner addresses the feedback next step),
    /// `Ok(false)` when the write is accepted. A second judge
    /// rejection returns `Err(EngineError::Rejected)`.
    // The edit tier (ADR-088) is the eighth argument; bundling
    // the write's facts into a struct for two call sites would
    // obscure more than it clarifies.
    #[allow(clippy::too_many_arguments)]
    fn finish_file_write(
        &mut self,
        label: &str,
        path: &Path,
        before: &str,
        after: &str,
        edit_tier: &str,
        records: &mut Vec<StepRecord>,
        session: &mut Session,
    ) -> Result<bool, EngineError> {
        // ADR-139: capture the slice-start before-image
        // before touching disk, so an accepted escalation
        // can restore this window whole.
        if before != after {
            self.capture_slice_checkpoint(path, before, session);
        }
        // ADR-062: hand the before-image to the snapshot sink
        // before touching disk. A snapshot is observability, not
        // a safety gate: the sink is best-effort and a failure to
        // persist must never block the write it describes.
        // ADR-213: the snapshot denylist runs on the canonical
        // target too — an innocent-named alias to a secret file
        // must not persist its before-image into the run record.
        if !crate::is_secret_path(path) && !canonical_secret(&self.repo, path) {
            if let Some(sink) = self.snapshot_sink.as_mut() {
                sink(path, before);
            }
        }
        // Atomic replace: a crash mid-write must never corrupt the
        // source file the harness is trusted to edit.
        let full = va_core::router::workspace_write_target(&self.repo, path)
            .map_err(|e| EngineError::Io(std::io::Error::other(e)))?;
        va_core::runtime::AtomicStateSync::write_atomic(full.as_path(), after.as_bytes())?;
        self.stats.patches_applied += 1;
        if edit_tier == "rewrite" {
            self.stats.rewrites_applied += 1;
        }
        if edit_tier == "hashline" {
            self.stats.hashline_applied += 1;
        }
        self.refresh_working_set(path);
        // ADR-125: a successful write to a file ends that file's
        // write-stagnation streaks — the shape landed. Remaining
        // streaks (verification failures the write may fix) note
        // that code changed since they opened.
        let written = display_rel_path(path);
        self.failure_streaks.retain(|streak| {
            !(matches!(streak.command.as_str(), "patch" | "rewrite" | "hashline")
                && streak.file.as_deref() == Some(written.as_str()))
        });
        if before != after {
            for streak in &mut self.failure_streaks {
                streak.changed_since_failure = true;
            }
        }
        self.emit(
            AgentEventKind::PatchApplied {
                path: display_rel_path(path),
                bytes_before: before.len(),
                bytes_after: after.len(),
                edit_tier: edit_tier.to_string(),
            },
            self.stats.steps,
            session,
        );

        // ADR-136 summary-only coder return: the patch record the
        // Boss replans from carries the size and line delta, never
        // the patch body — enough to tell a stub fill from a
        // one-line fix without re-reading the file.
        session.push(NodeKind::Patch {
            path: display_rel_path(path),
            summary: format!(
                "{} bytes → {}, {} lines → {}",
                before.len(),
                after.len(),
                before.lines().count(),
                after.lines().count()
            ),
        });
        session.commit()?;

        // Judge the delta this write produced.
        let verdict = if self.reviewer.is_repository() {
            self.reviewer.review_since_checkpoint(&self.judge)?
        } else {
            Verdict::Pass
        };
        match verdict {
            Verdict::Pass => {
                records.push(StepRecord {
                    action: label.to_string(),
                    verified: true,
                    judge: None,
                });
                self.emit(
                    AgentEventKind::StepFinished {
                        action: label.to_string(),
                        verified: true,
                        judge: None,
                        gate_command: None,
                        gate_tree: None,
                    },
                    self.stats.steps,
                    session,
                );
                Ok(false)
            }
            Verdict::Reject(findings) => {
                let feedback = Judge::feedback(&findings);
                self.stats.judge_rejections += 1;
                records.push(StepRecord {
                    action: label.to_string(),
                    verified: false,
                    judge: Some(feedback.clone()),
                });
                self.emit(
                    AgentEventKind::StepFinished {
                        action: label.to_string(),
                        verified: false,
                        judge: Some(feedback.clone()),
                        gate_command: None,
                        gate_tree: None,
                    },
                    self.stats.steps,
                    session,
                );
                if self.judge.record_failure() {
                    // One targeted retry is permitted; the planner
                    // is expected to address the feedback.
                    self.stats.retries_used += 1;
                    session.push(NodeKind::Thought {
                        text: format!("judge feedback: {feedback}"),
                    });
                    session.commit()?;
                    Ok(true)
                } else {
                    session.push(NodeKind::Verification {
                        passed: false,
                        detail: "judge rejected twice".to_string(),
                    });
                    session.commit()?;
                    Err(EngineError::Rejected(feedback))
                }
            }
        }
    }

    /// Record a failure, detect identical-failure stagnation, and let the
    /// planner attempt a recovery.
    fn note_failure<P: Planner>(
        &mut self,
        failure: &StepFailure,
        planner: &mut P,
        session: &mut Session,
    ) -> Result<bool, EngineError> {
        let key = failure.signature();
        let verification_failure = !matches!(failure.command.as_str(), "patch" | "rewrite");
        // ADR-135: count consecutive gate failures across
        // signatures. A repair loop that changes the failure
        // every round (fix A, break B, break C) never repeats
        // a signature, so the identical streaks below stay at
        // attempt 1 forever and only the step cap, deadline,
        // or cost cap ends it. This window ends only on a
        // terminal gate pass (see the Verify pass arm).
        if verification_failure {
            self.gate_failure_pressure += 1;
            let core = crate::experience::failure_core(&failure.detail);
            self.gate_failure_cores.push(if core.is_empty() {
                "(no error output)".to_string()
            } else {
                core
            });
            while self.gate_failure_cores.len() > 8 {
                self.gate_failure_cores.remove(0);
            }
        }
        let gate_pressure = self.gate_failure_pressure;
        // ADR-147: the slice's declared retry policy sets this
        // window's thresholds. Standard reproduces ADR-135
        // exactly; abort_on_failure stops at the first gate
        // failure, before any repair round is earned.
        let retry_policy = planner.slice_retry_policy();
        if verification_failure && retry_policy == RetryPolicy::AbortOnFailure {
            self.stats.stagnation_events += 1;
            return Err(EngineError::StagnationDetected {
                signature: key,
                attempts: gate_pressure,
                escalate_tournament: self.stagnation_policy
                    == StagnationPolicy::EscalateTournament,
                verification_failure,
                identical: false,
                diagnosis: format!(
                    "slice spec retry policy abort_on_failure: gate `{}` failed and the declared policy stops this slice at the first failure with no repair round; failure core: {}; re-slice or resume with a different approach",
                    failure.command,
                    crate::experience::failure_core(&failure.detail)
                ),
            });
        }
        // ADR-125: write pressure is per target (file + block),
        // not only per shape. The same shape repeated is the
        // clearest stagnation, but a coder cycling through
        // different wrong shapes for one block — or alternating
        // two of them — is stagnating too, and the old single
        // last-failure streak reset on every switch. Streaks are
        // therefore kept as a bounded history keyed by signature,
        // and a write failure's effective attempt count is the
        // total write failures against its target since the last
        // successful write to that file.
        let same_target = |streak: &FailureStreak| {
            !verification_failure
                && matches!(streak.command.as_str(), "patch" | "rewrite")
                && streak.file == failure.file
                && streak.block_hash == failure.block_hash
        };
        let prior = self
            .failure_streaks
            .iter()
            .find(|streak| streak.signature == key);
        let shape_attempts = prior.map_or(1, |streak| streak.attempts + 1);
        let changed_since_failure = prior.is_some_and(|streak| streak.changed_since_failure);
        let attempts = if verification_failure {
            shape_attempts
        } else {
            self.failure_streaks
                .iter()
                .filter(|streak| same_target(streak))
                .map(|streak| streak.attempts)
                .sum::<u32>()
                + 1
        };
        let second_chance_used = self.failure_streaks.iter().any(|streak| {
            (streak.signature == key || same_target(streak)) && streak.second_chance_used
        });
        let escalation_used = self.failure_streaks.iter().any(|streak| {
            (streak.signature == key || same_target(streak)) && streak.escalation_used
        });

        // ADR-060 + ADR-117 + ADR-125: one failure streak earns at
        // most three recovery rounds, and no two are the same
        // round twice. After the first failure, the ordinary Debug
        // round. A second identical failure earns the
        // strategy-change round (`on_failure_repeat`: exact span
        // or target block, previous patch shape forbidden) whether
        // or not code changed — aborting there never gave Debug
        // the changed instruction. A third earns one
        // model-escalation round if the planner can advance the
        // debug role's fallback chain — including when no code
        // changed since the strategy round (ADR-124): a different
        // model is itself the change being tested. A fourth always
        // stagnates. Write failures earn the same rounds as
        // verification failures (ADR-125): the wave-38 eval died
        // at the second identical unbalanced-delimiter patch
        // because write failures earned no breaker rounds, so the
        // strategy instruction that names the exact block extent
        // was never sent.
        let earns_second_chance = attempts == 2 && !second_chance_used;
        let earns_escalation = attempts == 3 && second_chance_used && !escalation_used;
        // Record/update this signature's streak, most recent last,
        // bounded so a long run cannot grow it without limit.
        let mut streak = match self
            .failure_streaks
            .iter()
            .position(|streak| streak.signature == key)
        {
            Some(at) => self.failure_streaks.remove(at),
            None => FailureStreak {
                signature: key.clone(),
                file: failure.file.clone(),
                block_hash: failure.block_hash,
                command: failure.command.clone(),
                attempts: 0,
                changed_since_failure: false,
                second_chance_used: false,
                escalation_used: false,
            },
        };
        streak.attempts = shape_attempts;
        streak.changed_since_failure = false;
        streak.second_chance_used |= second_chance_used || earns_second_chance;
        streak.escalation_used |= escalation_used || earns_escalation;
        self.failure_streaks.push(streak);
        if earns_second_chance || earns_escalation {
            // The round is spent for the whole target, not only
            // this shape: alternating shapes must not re-earn it.
            for streak in &mut self.failure_streaks {
                if same_target(streak) {
                    streak.second_chance_used |= earns_second_chance;
                    streak.escalation_used |= earns_escalation;
                }
            }
        }
        while self.failure_streaks.len() > 16 {
            self.failure_streaks.remove(0);
        }

        session.push(NodeKind::Observation {
            text: format!(
                "[failure:{attempts}] {}\n{}",
                failure.command, failure.detail
            ),
        });
        session.commit()?;

        if attempts >= 2 && !earns_second_chance && !earns_escalation {
            self.stats.stagnation_events += 1;
            return Err(EngineError::StagnationDetected {
                signature: key,
                attempts,
                escalate_tournament: self.stagnation_policy == StagnationPolicy::EscalateTournament,
                verification_failure,
                identical: true,
                diagnosis: stagnation_diagnosis(
                    failure,
                    attempts,
                    changed_since_failure,
                    second_chance_used,
                    escalation_used,
                    verification_failure,
                ),
            });
        }
        if earns_escalation {
            // The debug model advancing here is this window's
            // one escalation (ADR-135); do not offer a second
            // for the same pressure window.
            self.gate_pressure_escalation_offered = true;
            if planner.on_stagnation_escalation(failure, attempts, session) {
                self.gate_pressure_escalation_accepted = true;
                // ADR-139: the escalated model re-dispatches
                // from slice-start state, not the poisoned
                // files+transcript that stagnated.
                self.restore_slice_checkpoint(failure, planner, session)?;
                return Ok(true);
            }
            // No candidate to escalate to (or the planner
            // declined): structured abort with the diagnosis,
            // never another identical round.
            self.stats.stagnation_events += 1;
            return Err(EngineError::StagnationDetected {
                signature: key,
                attempts,
                escalate_tournament: self.stagnation_policy == StagnationPolicy::EscalateTournament,
                verification_failure,
                identical: true,
                diagnosis: format!(
                    "{}; model escalation unavailable or declined",
                    stagnation_diagnosis(
                        failure,
                        attempts,
                        changed_since_failure,
                        second_chance_used,
                        escalation_used,
                        verification_failure,
                    )
                ),
            });
        }
        if earns_second_chance {
            return Ok(planner.on_failure_repeat(failure, attempts, session));
        }
        // ADR-135 cap: the total repair-round bound per gate
        // sequence. Reached only when this failure earned no
        // identical-ladder round above, so an earned strategy
        // or escalation round is never pre-empted; the next
        // unearned failure at or past the cap stops here with
        // the cycled cores named, instead of burning rounds
        // until the step cap. Resume/Boss re-slice is the
        // caller's move, exactly as for identical stagnation.
        if verification_failure && gate_pressure >= retry_policy.cap() {
            self.stats.stagnation_events += 1;
            return Err(EngineError::StagnationDetected {
                signature: key,
                attempts: gate_pressure,
                escalate_tournament: self.stagnation_policy == StagnationPolicy::EscalateTournament,
                verification_failure,
                identical: false,
                diagnosis: consecutive_gate_diagnosis(
                    gate_pressure,
                    &self.gate_failure_cores,
                    self.gate_pressure_escalation_offered,
                    self.gate_pressure_escalation_accepted,
                    retry_policy,
                ),
            });
        }
        // ADR-135 escalation: distinct failures have piled up
        // without a terminal pass, so the next Debug round
        // goes to a different model if the planner can advance
        // the chain. A decline (pinned/external/exhausted)
        // falls through to ordinary Debug — distinct failures
        // are progress-shaped, so the cap above, not this
        // threshold, is the stop.
        if verification_failure
            && gate_pressure >= retry_policy.escalation_at()
            && !self.gate_pressure_escalation_offered
        {
            self.gate_pressure_escalation_offered = true;
            if planner.on_gate_pressure_escalation(failure, gate_pressure, session) {
                self.gate_pressure_escalation_accepted = true;
                self.stats.gate_pressure_escalations += 1;
                self.restore_slice_checkpoint(failure, planner, session)?;
                return Ok(true);
            }
        }
        Ok(planner.on_failure(failure, session))
    }

    /// Record `before` as `path`'s slice-start content in
    /// the open checkpoint window (ADR-139), opening the
    /// window (and pinning the session head) at its first
    /// write. First touch in the window wins; exceeding a
    /// cap or touching a secret-looking path marks the
    /// checkpoint incomplete and frees its contents — the
    /// restore is then refused whole, stated, never partial.
    fn capture_slice_checkpoint(&mut self, path: &Path, before: &str, session: &Session) {
        let checkpoint = self
            .slice_checkpoint
            .get_or_insert_with(|| SliceCheckpoint {
                head: session.head(),
                files: Vec::new(),
                bytes: 0,
                incomplete: None,
            });
        if checkpoint.incomplete.is_some() || checkpoint.files.iter().any(|(p, _)| p == path) {
            return;
        }
        let refuse = if crate::is_secret_path(path) || canonical_secret(&self.repo, path) {
            Some(format!(
                "{} is secret-looking; its before-image is withheld (ADR-042 denylist)",
                display_rel_path(path)
            ))
        } else if before.len() > CHECKPOINT_MAX_FILE_BYTES {
            Some(format!(
                "{} is {} bytes, over the {CHECKPOINT_MAX_FILE_BYTES}-byte checkpoint file cap",
                display_rel_path(path),
                before.len()
            ))
        } else if checkpoint.files.len() >= CHECKPOINT_MAX_FILES {
            Some(format!(
                "the unverified window touched more than {CHECKPOINT_MAX_FILES} files"
            ))
        } else if checkpoint.bytes + before.len() > CHECKPOINT_MAX_TOTAL_BYTES {
            Some(format!(
                "the unverified window's before-images exceed the {CHECKPOINT_MAX_TOTAL_BYTES}-byte checkpoint cap"
            ))
        } else {
            None
        };
        match refuse {
            Some(reason) => {
                checkpoint.incomplete = Some(reason);
                checkpoint.files.clear();
                checkpoint.bytes = 0;
            }
            None => {
                checkpoint.bytes += before.len();
                checkpoint
                    .files
                    .push((path.to_path_buf(), before.to_string()));
            }
        }
    }

    /// Restore the per-slice checkpoint for an accepted
    /// escalation (ADR-139): every file written in the
    /// unverified window returns to its slice-start content
    /// and the session head truncates to the checkpoint
    /// head, together — the escalated model (and, via its
    /// tier, possibly a different edit format, ADR-131)
    /// re-dispatches the slice instead of repairing the
    /// poisoned attempt. Refused whole, with the reason
    /// emitted, when the checkpoint is incomplete or the
    /// planner holds its own rollback contract for the
    /// in-flight step; the escalation then proceeds on the
    /// current state exactly as before ADR-139. A restore
    /// write failure stops the run: continuing on a
    /// half-restored workspace is the one outcome worse
    /// than stopping.
    fn restore_slice_checkpoint<P: Planner>(
        &mut self,
        failure: &StepFailure,
        planner: &mut P,
        session: &mut Session,
    ) -> Result<(), EngineError> {
        let Some(checkpoint) = &self.slice_checkpoint else {
            return Ok(());
        };
        if checkpoint.files.is_empty() && checkpoint.incomplete.is_none() {
            return Ok(());
        }
        let refusal = match &checkpoint.incomplete {
            Some(reason) => Some(format!("checkpoint incomplete: {reason}")),
            None if !planner.slice_checkpoint_restore_allowed() => Some(
                "the planner holds its own rollback contract for the in-flight step".to_string(),
            ),
            None => None,
        };
        if let Some(detail) = refusal {
            let step = self.stats.steps;
            self.emit(
                AgentEventKind::SliceCheckpointRestored {
                    files: Vec::new(),
                    restored: false,
                    detail,
                },
                step,
                session,
            );
            return Ok(());
        }
        let checkpoint = self.slice_checkpoint.take().expect("checked above");
        // ADR-187 preflight: a parent directory deleted during
        // the window is recreated (the slice-start file lived
        // there), and a target replaced by a directory refuses
        // before any file is restored — never a half-restore
        // discovered midway.
        for (path, _) in &checkpoint.files {
            let full = self.repo.join(path);
            if full.is_dir() && !full.is_symlink() {
                return Err(EngineError::Io(std::io::Error::other(format!(
                    "slice checkpoint restore refused: {} is now a directory; no files were restored",
                    display_rel_path(path)
                ))));
            }
            if let Some(parent) = full.parent() {
                // ADR-213: never create directories through a
                // parent symlink that escapes the workspace;
                // the nearest existing ancestor must resolve
                // inside before anything is created.
                let mut ancestor = parent;
                while !ancestor.exists() {
                    match ancestor.parent() {
                        Some(next) => ancestor = next,
                        None => break,
                    }
                }
                let confined = match (
                    std::fs::canonicalize(ancestor),
                    std::fs::canonicalize(&self.repo),
                ) {
                    (Ok(ancestor), Ok(root)) => ancestor.starts_with(&root),
                    _ => false,
                };
                if !confined {
                    return Err(EngineError::Io(std::io::Error::other(format!(
                        "slice checkpoint restore refused: {} resolves outside the workspace; no files were restored",
                        display_rel_path(path)
                    ))));
                }
                std::fs::create_dir_all(parent)?;
            }
            // A final component swapped for a symlink since the
            // checkpoint refuses whole, before any restore.
            va_core::router::workspace_write_target(&self.repo, path).map_err(|e| {
                EngineError::Io(std::io::Error::other(format!(
                    "slice checkpoint restore refused: {e}; no files were restored"
                )))
            })?;
        }
        let mut restored: Vec<PathBuf> = Vec::new();
        for (path, content) in &checkpoint.files {
            let full = va_core::router::workspace_write_target(&self.repo, path)
                .map_err(|e| EngineError::Io(std::io::Error::other(e)))?;
            va_core::runtime::AtomicStateSync::write_atomic(full.as_path(), content.as_bytes())?;
            restored.push(path.clone());
        }
        for path in &restored {
            self.refresh_working_set(path);
        }
        // Transcript truncation together with the files: the
        // poisoned patch/verify/failure nodes leave the
        // current path (the DAG keeps them for audit), and
        // one observation carries the failure core forward
        // so the re-dispatch knows what not to repeat.
        if let Some(head) = checkpoint.head {
            session.rollback(head)?;
        }
        let names: Vec<String> = restored.iter().map(|p| display_rel_path(p)).collect();
        let core = crate::experience::failure_core(&failure.detail);
        session.push(NodeKind::Observation {
            text: format!(
                "[slice checkpoint restored] {} file(s) restored to slice-start state ({}) and the transcript truncated to the checkpoint after the previous attempt stagnated on `{}`: {}. The restored files do NOT contain that attempt; re-dispatch the slice with a different approach, do not repeat it.",
                restored.len(),
                names.join(", "),
                failure.command,
                if core.is_empty() { "(no error output)" } else { &core },
            ),
        });
        session.commit()?;
        self.stats.checkpoint_restores += 1;
        let step = self.stats.steps;
        self.emit(
            AgentEventKind::SliceCheckpointRestored {
                files: names,
                restored: true,
                detail:
                    "files and transcript restored to slice-start for the escalated re-dispatch"
                        .to_string(),
            },
            step,
            session,
        );
        planner.on_slice_checkpoint_restored(failure, &restored, session);
        Ok(())
    }

    /// Re-hash every block of a just-modified file so the pinned working-set
    /// tail never carries stale hashes.
    fn refresh_working_set(&mut self, path: &Path) {
        let Ok(content) = va_core::router::read_workspace_text(
            &self.repo,
            path,
            va_core::router::SOURCE_MAX_BYTES,
        ) else {
            return;
        };
        let blocks: Vec<crate::session::WorkingSetBlock> = segment_blocks(&content)
            .into_iter()
            .take(32)
            .map(|b| crate::session::WorkingSetBlock {
                hash: b.hash,
                start_line: b.start_line,
                end_line: b.end_line,
            })
            .collect();
        let rel = display_rel_path(path);
        if let Some(existing) = self.working_set.iter_mut().find(|e| e.path == rel) {
            existing.blocks = blocks;
        } else {
            self.working_set.push(WorkingSetEntry { path: rel, blocks });
        }
    }
}

/// Whether `path`'s canonical target inside the workspace
/// is secret-looking (ADR-213), whatever its requested
/// spelling. Unresolvable paths are not secret by this check;
/// the write/read boundary refuses them separately.
fn canonical_secret(root: &Path, path: &Path) -> bool {
    let Ok(canonical) = va_core::router::resolve_workspace_file(root, path) else {
        return false;
    };
    let Ok(canonical_root) = root.canonicalize() else {
        return false;
    };
    canonical
        .strip_prefix(&canonical_root)
        .map(crate::is_secret_path)
        .unwrap_or(false)
}

/// The structured stagnation diagnosis (ADR-117): the normalized
/// failure core plus which breaker rounds this streak spent, so a
/// stopped run states what was tried — ordinary Debug, strategy
/// change, model escalation — or why a round was never earned.
fn stagnation_diagnosis(
    failure: &StepFailure,
    attempts: u32,
    changed_since_failure: bool,
    second_chance_used: bool,
    escalation_used: bool,
    verification_failure: bool,
) -> String {
    let core = crate::experience::failure_core(&failure.detail);
    let core = if core.is_empty() {
        "(no error output)".to_string()
    } else {
        core
    };
    let mut tried = vec!["debug round after first failure"];
    if second_chance_used {
        tried.push("strategy-change round after second identical failure");
    }
    if escalation_used {
        tried.push("model-escalation round after third identical failure");
    }
    let mut diagnosis = format!(
        "`{}` failed identically {attempts} time(s): {core}; tried: {}",
        failure.command,
        tried.join(", ")
    );
    if !verification_failure {
        if let Some(shape) = &failure.write_shape {
            diagnosis.push_str(&format!(
                "; write stagnation on {} (repeated patch shape {shape})",
                failure.file.as_deref().unwrap_or("-")
            ));
        }
    } else if !changed_since_failure && attempts >= 2 {
        diagnosis.push_str("; no code changed since the previous failure");
    }
    diagnosis
}

/// The consecutive gate-failure diagnosis (ADR-135): how
/// many failures in a row, which cores cycled, and whether
/// the model escalation was spent — so the stop reads as a
/// repair budget exhausted, never as an identical repeat.
fn consecutive_gate_diagnosis(
    pressure: u32,
    cores: &[String],
    escalation_offered: bool,
    escalation_accepted: bool,
    retry_policy: RetryPolicy,
) -> String {
    let escalation = if escalation_accepted {
        "model-escalation round spent"
    } else if escalation_offered {
        "model escalation unavailable or declined"
    } else {
        "model escalation never earned"
    };
    format!(
        "gate failed {pressure} time(s) in a row with no terminal gate pass between them (repair-round cap {}, slice retry policy {}); failure cores in order: {}; tried: debug rounds, {escalation}; re-slice or resume with a different approach instead of another repair round",
        retry_policy.cap(),
        retry_policy.as_str(),
        cores.join(" | ")
    )
}

fn describe(action: &Action) -> String {
    match action {
        Action::Patch { path, .. } => format!("patch {}", display_rel_path(path)),
        Action::Rewrite { path, .. } => format!("rewrite {}", display_rel_path(path)),
        Action::Hashline { path, op } => format!(
            "hashline {} {}-{}",
            display_rel_path(path),
            op.start.render(),
            op.end.render()
        ),
        Action::Verify { command } => format!("verify `{command}`"),
        Action::Done => "done".to_string(),
        Action::Abort { reason, .. } => format!("abort: {reason}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn failure_category_refines_only_where_the_variant_proves_it() {
        // ADR-157: the two refinements a bare stop reason
        // cannot prove — stagnation shape and judge vs
        // completion review — come from the typed variant.
        use crate::failure::FailureCategory;
        let stagnation = |identical: bool| EngineError::StagnationDetected {
            signature: "sig".to_string(),
            attempts: 4,
            escalate_tournament: false,
            verification_failure: true,
            identical,
            diagnosis: "d".to_string(),
        };
        assert_eq!(
            stagnation(true).failure_category(),
            FailureCategory::StagnationIdentical
        );
        assert_eq!(
            stagnation(false).failure_category(),
            FailureCategory::GatePressure
        );
        // Both fold to verification_failed as a stop reason —
        // the category is where the shape survives.
        assert_eq!(
            stagnation(true).stop_reason().0,
            StopReason::VerificationFailed
        );
        assert_eq!(
            EngineError::Rejected("judge".to_string()).failure_category(),
            FailureCategory::ReviewReject
        );
        assert_eq!(
            EngineError::ReviewRejected("missing".to_string()).failure_category(),
            FailureCategory::CriterionUnmet
        );
        assert_eq!(
            EngineError::Verify {
                command: "cargo test".to_string(),
                code: 101,
                stderr: String::new(),
            }
            .failure_category(),
            FailureCategory::GateFailure
        );
        assert_eq!(
            EngineError::Aborted("plain".to_string()).failure_category(),
            FailureCategory::Unclassified
        );
    }

    #[test]
    fn every_stop_reason_maps_to_its_next_action() {
        // ADR-072 table: a finished, resumable run for every stop
        // reason (budget kinds spelled out), plus the precedence
        // rows — complete wins over a resumable flag, a
        // non-resumable finish degrades every resume flavour to
        // inspect, and a run still in flight is inspect whatever
        // a previous segment's reason says.
        let cases: Vec<(StopReason, Option<BudgetKind>, bool, bool, NextAction)> = vec![
            (
                StopReason::Complete,
                None,
                false,
                true,
                NextAction::NoneComplete,
            ),
            (
                StopReason::Complete,
                None,
                true,
                true,
                NextAction::NoneComplete,
            ),
            (
                StopReason::UpstreamUnavailable,
                None,
                true,
                true,
                NextAction::Resume,
            ),
            (
                StopReason::BudgetExhausted,
                Some(BudgetKind::Deadline),
                true,
                true,
                NextAction::Resume,
            ),
            (
                StopReason::BudgetExhausted,
                Some(BudgetKind::Cost),
                true,
                true,
                NextAction::RaiseBudgetThenResume,
            ),
            (
                StopReason::BudgetExhausted,
                Some(BudgetKind::Steps),
                true,
                true,
                NextAction::RaiseBudgetThenResume,
            ),
            // A budget death with no recorded kind: fail-closed
            // inspect rather than naming a budget we do not know.
            (
                StopReason::BudgetExhausted,
                None,
                true,
                true,
                NextAction::Inspect,
            ),
            (
                StopReason::RefusalExhausted,
                None,
                true,
                true,
                NextAction::ResumeWithDifferentModel,
            ),
            (
                StopReason::UnparseableOutput,
                None,
                true,
                true,
                NextAction::ResumeWithDifferentModel,
            ),
            (
                StopReason::ReviewRejected,
                None,
                true,
                true,
                NextAction::FixTaskThenResume,
            ),
            (
                StopReason::VerificationFailed,
                None,
                true,
                true,
                NextAction::FixTaskThenResume,
            ),
            (StopReason::Cancelled, None, true, true, NextAction::Inspect),
            (
                StopReason::ScopeDenied,
                None,
                true,
                true,
                NextAction::Inspect,
            ),
            (StopReason::Other, None, true, true, NextAction::Inspect),
            // Non-resumable precedence: no resume-flavoured lie.
            (
                StopReason::UpstreamUnavailable,
                None,
                false,
                true,
                NextAction::Inspect,
            ),
            (
                StopReason::BudgetExhausted,
                Some(BudgetKind::Cost),
                false,
                true,
                NextAction::Inspect,
            ),
            (
                StopReason::RefusalExhausted,
                None,
                false,
                true,
                NextAction::Inspect,
            ),
            (
                StopReason::ReviewRejected,
                None,
                false,
                true,
                NextAction::Inspect,
            ),
            (
                StopReason::VerificationFailed,
                None,
                false,
                true,
                NextAction::Inspect,
            ),
            // Still in flight: inspect, even with a stale reason.
            (StopReason::Other, None, false, false, NextAction::Inspect),
            (
                StopReason::UpstreamUnavailable,
                None,
                true,
                false,
                NextAction::Inspect,
            ),
        ];
        for (reason, kind, resumable, finished, expected) in cases {
            assert_eq!(
                NextAction::derive(reason, kind, resumable, finished),
                expected,
                "{reason} kind={kind:?} resumable={resumable} finished={finished}"
            );
            // The detail is one line and, whenever a resume is on
            // the table, names the exact command with the run id.
            let detail = expected.detail(reason, kind, resumable, finished, "run-abc123");
            assert!(!detail.contains('\n'), "{detail}");
            if resumable && finished && expected != NextAction::NoneComplete {
                assert!(
                    detail.contains("vibe-assembly-agent resume run-abc123"),
                    "{reason}: {detail}"
                );
            }
            if !resumable && finished && expected == NextAction::Inspect {
                assert!(
                    detail.contains("cannot be resumed")
                        && detail.contains("vibe-assembly-agent runs show run-abc123"),
                    "{reason}: {detail}"
                );
                assert!(
                    !detail.contains("resume run-abc123"),
                    "non-resumable detail must not offer resume: {detail}"
                );
            }
        }
        // Wire spellings are the contract an outer agent switches on.
        assert_eq!(NextAction::NoneComplete.as_str(), "none_complete");
        assert_eq!(NextAction::Resume.as_str(), "resume");
        assert_eq!(
            NextAction::ResumeWithDifferentModel.as_str(),
            "resume_with_different_model"
        );
        assert_eq!(
            NextAction::FixTaskThenResume.as_str(),
            "fix_task_then_resume"
        );
        assert_eq!(
            NextAction::RaiseBudgetThenResume.as_str(),
            "raise_budget_then_resume"
        );
        assert_eq!(NextAction::Inspect.as_str(), "inspect");
        assert_eq!(NextAction::default(), NextAction::Inspect);
        // ADR-151: a transport death's detail names both exact
        // sanctioned commands — a cold agent guesses no flags.
        let detail = NextAction::ResumeWithDifferentModel.detail(
            StopReason::TransportRetryBudgetExhausted,
            None,
            true,
            true,
            "run-abc123",
        );
        assert!(
            detail.contains("roles-set --role <role> --model <id>")
                && detail.contains("roles-set --transport-retry-budget-ms <10000..=600000>")
                && detail.contains("vibe-assembly-agent resume run-abc123"),
            "{detail}"
        );
    }

    /// A planner that replays a fixed script - no network, fully deterministic.
    struct ScriptedPlanner {
        script: Vec<Action>,
        index: usize,
    }

    impl Planner for ScriptedPlanner {
        fn next_action(&mut self, _session: &Session) -> Result<Action, EngineError> {
            let action = self.script.get(self.index).cloned().unwrap_or(Action::Done);
            self.index += 1;
            Ok(action)
        }
    }

    /// A planner that always asks for the same failing verification and accepts
    /// recovery, which is exactly the spin loop the stagnation guard must stop.
    struct AlwaysRetryPlanner {
        command: String,
    }

    impl Planner for AlwaysRetryPlanner {
        fn next_action(&mut self, _session: &Session) -> Result<Action, EngineError> {
            Ok(Action::Verify {
                command: self.command.clone(),
            })
        }

        fn on_failure(&mut self, _failure: &StepFailure, _session: &Session) -> bool {
            true
        }
    }

    /// A scripted planner that accepts recovery, for exercising the
    /// changed-code stagnation second chance (ADR-060).
    struct ScriptedRetryPlanner {
        script: Vec<Action>,
        index: usize,
        recoveries: u32,
    }

    impl Planner for ScriptedRetryPlanner {
        fn next_action(&mut self, _session: &Session) -> Result<Action, EngineError> {
            let action = self.script.get(self.index).cloned().unwrap_or(Action::Done);
            self.index += 1;
            Ok(action)
        }

        fn on_failure(&mut self, _failure: &StepFailure, _session: &Session) -> bool {
            self.recoveries += 1;
            true
        }
    }

    /// A scripted planner recording which breaker round the engine
    /// granted (ADR-117), optionally accepting the escalation.
    struct BreakerPlanner {
        script: Vec<Action>,
        index: usize,
        rounds: Vec<&'static str>,
        accept_escalation: bool,
    }

    impl Planner for BreakerPlanner {
        fn next_action(&mut self, _session: &Session) -> Result<Action, EngineError> {
            let action = self.script.get(self.index).cloned().unwrap_or(Action::Done);
            self.index += 1;
            Ok(action)
        }

        fn on_failure(&mut self, _failure: &StepFailure, _session: &Session) -> bool {
            self.rounds.push("debug");
            true
        }

        fn on_failure_repeat(
            &mut self,
            _failure: &StepFailure,
            attempts: u32,
            _session: &Session,
        ) -> bool {
            assert_eq!(attempts, 2, "strategy change fires on the second failure");
            self.rounds.push("strategy_change");
            true
        }

        fn on_stagnation_escalation(
            &mut self,
            _failure: &StepFailure,
            attempts: u32,
            _session: &Session,
        ) -> bool {
            assert_eq!(attempts, 3, "escalation fires on the third failure");
            self.rounds.push("model_escalation");
            self.accept_escalation
        }
    }

    /// A unique temp repo per call - cargo runs tests in parallel threads, so
    /// a shared fixed name would let one test delete another's directory.
    fn temp_repo(tag: &str) -> PathBuf {
        // Unique per call and per process: a tag-only root is
        // shared by concurrent test processes, and the remove
        // below would delete it under the other process.
        static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let dir = std::env::temp_dir().join(format!(
            "va-engine-test-{tag}-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("lib.rs"), "fn a() {\n    let x = 1;\n    x\n}\n").unwrap();
        dir
    }

    #[test]
    fn reaching_done_is_a_clean_pass() {
        let repo = temp_repo("done");
        let mut engine = Engine::new(&repo);
        let mut session = Session::new();
        let mut planner = ScriptedPlanner {
            script: vec![Action::Done],
            index: 0,
        };
        let records = engine.run(&mut session, &mut planner).unwrap();
        assert_eq!(records.len(), 1);
        assert!(records[0].verified);
        let _ = std::fs::remove_dir_all(&repo);
    }

    #[test]
    fn abort_surfaces_the_reason() {
        let repo = temp_repo("abort");
        let mut engine = Engine::new(&repo);
        let mut session = Session::new();
        let mut planner = ScriptedPlanner {
            script: vec![Action::Abort {
                reason: "planner gave up".to_string(),
                stop_reason: None,
            }],
            index: 0,
        };
        assert!(matches!(
            engine.run(&mut session, &mut planner),
            Err(EngineError::Aborted(_))
        ));
        let _ = std::fs::remove_dir_all(&repo);
    }

    #[test]
    fn failing_verification_rolls_back_to_last_verified() {
        let repo = temp_repo("rollback");
        let mut engine = Engine::new(&repo);
        let mut session = Session::new();
        // Mark an earlier node verified so there is somewhere to roll back to.
        session.push(NodeKind::Verification {
            passed: true,
            detail: "baseline".to_string(),
        });
        session.commit().unwrap();
        let good = session.head().unwrap();

        // A command that cannot succeed on any platform.
        let mut planner = ScriptedPlanner {
            script: vec![Action::Verify {
                command: "this-command-does-not-exist-xyz".to_string(),
            }],
            index: 0,
        };
        assert!(matches!(
            engine.run(&mut session, &mut planner),
            Err(EngineError::Verify { .. })
        ));
        let head = session.head().unwrap();
        assert_ne!(head, good, "the failure observation must be recorded");
        assert_eq!(
            session.last_verified().unwrap(),
            Some(good),
            "the verified checkpoint must survive the failure"
        );
        assert!(
            session.current_path().unwrap().contains(&good),
            "the failure branch must descend from the last verified node"
        );
        assert!(matches!(
            session.get(head).map(|n| &n.kind),
            Some(NodeKind::Observation { .. })
        ));
        let _ = std::fs::remove_dir_all(&repo);
    }

    #[test]
    fn rewrite_replaces_the_whole_file() {
        let repo = temp_repo("rewrite");
        let before = "fn a() {\n    let x = 1;\n    x\n}\n";
        let after = "fn a() {\n    let x = 2;\n    x\n}\n";
        std::fs::write(repo.join("lib.rs"), before).unwrap();
        let mut engine = Engine::new(&repo);
        let mut session = Session::new();
        let mut planner = ScriptedPlanner {
            script: vec![
                Action::Rewrite {
                    path: PathBuf::from("lib.rs"),
                    content: after.to_string(),
                    expected_file_hash: crate::patcher::hash_file(before),
                },
                Action::Done,
            ],
            index: 0,
        };
        let records = engine.run(&mut session, &mut planner).unwrap();
        assert_eq!(std::fs::read_to_string(repo.join("lib.rs")).unwrap(), after);
        assert_eq!(records.len(), 2);
        assert!(records.iter().all(|r| r.verified));
        let _ = std::fs::remove_dir_all(&repo);
    }

    #[test]
    fn rewrite_refuses_a_drifted_file() {
        let repo = temp_repo("rewrite-drift");
        let before = "fn a() {\n    let x = 1;\n    x\n}\n";
        std::fs::write(repo.join("lib.rs"), before).unwrap();
        let mut engine = Engine::new(&repo);
        let mut session = Session::new();
        let mut planner = ScriptedPlanner {
            script: vec![Action::Rewrite {
                path: PathBuf::from("lib.rs"),
                content: "fn a() {\n    99\n}\n".to_string(),
                expected_file_hash: 0xDEAD,
            }],
            index: 0,
        };
        assert!(matches!(
            engine.run(&mut session, &mut planner),
            Err(EngineError::Patch(
                crate::patcher::PatchError::FileDrifted { .. }
            ))
        ));
        // The file is untouched: a refused rewrite never writes.
        assert_eq!(
            std::fs::read_to_string(repo.join("lib.rs")).unwrap(),
            before
        );
        let _ = std::fs::remove_dir_all(&repo);
    }

    #[test]
    fn rewrite_preserves_line_endings_final_newline_and_bom() {
        // ADR-264: patch/hashline tiers preserve a file's line
        // endings and final-newline presence (ADR-239), but the
        // whole-file rewrite tier wrote model content verbatim,
        // so a weak coder rewriting a CRLF file flipped every
        // line to LF (a whole-file diff, and a broken batch
        // script where CRLF is load-bearing), stripped or
        // invented the final newline, and dropped a BOM.
        let lf = "fn a() {\n    let x = 2;\n    x\n}\n";
        let crlf = lf.replace('\n', "\r\n");
        for (tag, before, content, expected) in [
            // CRLF file, LF content with no final newline.
            (
                "rewrite-crlf",
                crlf.replace("x = 2", "x = 1"),
                lf.trim_end_matches('\n').to_string(),
                crlf.clone(),
            ),
            // LF file, CRLF content.
            (
                "rewrite-lf",
                lf.replace("x = 2", "x = 1"),
                crlf.clone(),
                lf.to_string(),
            ),
            // No final newline is not invented.
            (
                "rewrite-no-final",
                lf.replace("x = 2", "x = 1")
                    .trim_end_matches('\n')
                    .to_string(),
                lf.to_string(),
                lf.trim_end_matches('\n').to_string(),
            ),
            // A BOM the file carries survives content without one.
            (
                "rewrite-bom",
                format!("\u{feff}{}", crlf.replace("x = 2", "x = 1")),
                lf.to_string(),
                format!("\u{feff}{crlf}"),
            ),
            // A BOM the file never had is not invented.
            (
                "rewrite-no-bom",
                lf.replace("x = 2", "x = 1"),
                format!("\u{feff}{lf}"),
                lf.to_string(),
            ),
            // Trailing blank lines in the content stay.
            (
                "rewrite-blank-tail",
                lf.replace("x = 2", "x = 1"),
                format!("{lf}\n"),
                format!("{lf}\n"),
            ),
        ] {
            let repo = temp_repo(tag);
            std::fs::write(repo.join("lib.rs"), &before).unwrap();
            let mut engine = Engine::new(&repo);
            let mut session = Session::new();
            let mut planner = ScriptedPlanner {
                script: vec![
                    Action::Rewrite {
                        path: PathBuf::from("lib.rs"),
                        content,
                        expected_file_hash: crate::patcher::hash_file(&before),
                    },
                    Action::Done,
                ],
                index: 0,
            };
            engine.run(&mut session, &mut planner).unwrap();
            assert_eq!(
                std::fs::read_to_string(repo.join("lib.rs")).unwrap(),
                expected,
                "{tag}"
            );
            let _ = std::fs::remove_dir_all(&repo);
        }
    }

    /// A git-initialised tiny Rust crate for ADR-142 tests:
    /// tree hashing and the canonical gate need a real repo.
    fn git_crate(tag: &str, lib: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("va-engine-git-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("src")).unwrap();
        std::fs::write(
            dir.join("Cargo.toml"),
            "[package]\nname = \"fixture\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
        )
        .unwrap();
        std::fs::write(dir.join("src/lib.rs"), lib).unwrap();
        for args in [
            vec!["init", "-q"],
            vec!["config", "user.email", "test@example.com"],
            vec!["config", "user.name", "Test"],
            vec!["add", "-A"],
            vec!["commit", "-qm", "base"],
        ] {
            let out = std::process::Command::new("git")
                .args(&args)
                .current_dir(&dir)
                .output()
                .expect("git must be available for these tests");
            assert!(out.status.success(), "git {args:?} failed");
        }
        dir
    }

    const LIB_WITH_TEST: &str = "pub fn total() -> u32 {\n    3\n}\n\n#[cfg(test)]\nmod tests {\n    #[test]\n    fn checks_total() {\n        assert_eq!(super::total(), 3);\n    }\n}\n";

    fn rewrite_lib(before: &str, after: &str) -> Action {
        Action::Rewrite {
            path: PathBuf::from("src/lib.rs"),
            content: after.to_string(),
            expected_file_hash: crate::patcher::hash_file(before),
        }
    }

    #[test]
    fn done_without_gate_evidence_reruns_the_canonical_gate() {
        // ADR-142: a write followed straight by Done carries no
        // tree-bound pass, so the engine runs check+test itself
        // before accepting.
        let repo = git_crate("no-evidence", LIB_WITH_TEST);
        let after = LIB_WITH_TEST.replace("    3\n", "    1 + 2\n");
        let mut engine = Engine::new(&repo).with_gate_baseline(GateBaselineSetting::Off);
        let mut session = Session::new();
        let mut planner = ScriptedPlanner {
            script: vec![rewrite_lib(LIB_WITH_TEST, &after), Action::Done],
            index: 0,
        };
        engine.run(&mut session, &mut planner).unwrap();
        assert_eq!(engine.stats().stale_gate_reruns, 1);
        assert_eq!(
            engine.stats().verifications_run,
            2,
            "canonical check + test both ran at Done"
        );
        let _ = std::fs::remove_dir_all(&repo);
    }

    #[test]
    fn fresh_tree_bound_evidence_lets_done_pass_without_rerun() {
        let repo = git_crate("fresh-evidence", LIB_WITH_TEST);
        let after = LIB_WITH_TEST.replace("    3\n", "    1 + 2\n");
        let mut engine = Engine::new(&repo).with_gate_baseline(GateBaselineSetting::Off);
        let mut session = Session::new();
        let mut planner = ScriptedPlanner {
            script: vec![
                rewrite_lib(LIB_WITH_TEST, &after),
                Action::Verify {
                    command: "cargo test".to_string(),
                },
                Action::Done,
            ],
            index: 0,
        };
        engine.run(&mut session, &mut planner).unwrap();
        assert_eq!(engine.stats().stale_gate_reruns, 0);
        assert_eq!(engine.stats().verifications_run, 1);
        let _ = std::fs::remove_dir_all(&repo);
    }

    #[test]
    fn scoped_gate_pass_cannot_certify_an_excluded_package_touch() {
        // ADR-154: default-members scopes the bare gate to
        // `core`; a patch breaking the excluded `gui` member
        // passes that scoped gate, but Done must expand to the
        // full workspace and refuse.
        let repo =
            std::env::temp_dir().join(format!("va-engine-gate-scope-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&repo);
        for (dir, name) in [("crates/core", "core"), ("crates/gui", "gui")] {
            std::fs::create_dir_all(repo.join(dir).join("src")).unwrap();
            std::fs::write(
                repo.join(dir).join("Cargo.toml"),
                format!("[package]\nname = \"{name}\"\nversion = \"0.1.0\"\nedition = \"2021\"\n"),
            )
            .unwrap();
            std::fs::write(
                repo.join(dir).join("src/lib.rs"),
                "pub fn v() -> u32 { 1 }\n",
            )
            .unwrap();
        }
        std::fs::write(
            repo.join("Cargo.toml"),
            "[workspace]\nresolver = \"2\"\nmembers = [\"crates/core\", \"crates/gui\"]\ndefault-members = [\"crates/core\"]\n",
        )
        .unwrap();
        for args in [
            vec!["init", "-q"],
            vec!["config", "user.email", "test@example.com"],
            vec!["config", "user.name", "Test"],
            vec!["add", "-A"],
            vec!["commit", "-qm", "base"],
        ] {
            let out = std::process::Command::new("git")
                .args(&args)
                .current_dir(&repo)
                .output()
                .expect("git must be available for these tests");
            assert!(out.status.success(), "git {args:?} failed");
        }
        let before = "pub fn v() -> u32 { 1 }\n";
        let broken = "pub fn v() -> u32 { missing() }\n";
        let mut engine = Engine::new(&repo).with_gate_baseline(GateBaselineSetting::Off);
        let mut session = Session::new();
        let mut planner = ScriptedPlanner {
            script: vec![
                Action::Rewrite {
                    path: PathBuf::from("crates/gui/src/lib.rs"),
                    content: broken.to_string(),
                    expected_file_hash: crate::patcher::hash_file(before),
                },
                Action::Verify {
                    command: "cargo test".to_string(),
                },
                Action::Done,
            ],
            index: 0,
        };
        let result = engine.run(&mut session, &mut planner);
        assert!(
            result.is_err(),
            "scoped pass must not certify a broken excluded member"
        );
        assert_eq!(engine.stats().stale_gate_reruns, 1);
        let _ = std::fs::remove_dir_all(&repo);
    }

    #[test]
    fn step_finished_carries_gate_evidence_for_the_receipt() {
        // ADR-143: the terminal verify step and the accepted
        // Done both carry the evidence command + tree, so the
        // slice receipt binds to the certified tree.
        let repo = git_crate("receipt-evidence", LIB_WITH_TEST);
        let after = LIB_WITH_TEST.replace("    3\n", "    1 + 2\n");
        let captured: std::rc::Rc<std::cell::RefCell<Vec<AgentEvent>>> =
            std::rc::Rc::new(std::cell::RefCell::new(Vec::new()));
        let sink_capture = captured.clone();
        let sink: EventSink = Box::new(move |event, _session| {
            sink_capture.borrow_mut().push(event.clone());
        });
        let mut engine = Engine::new(&repo)
            .with_gate_baseline(GateBaselineSetting::Off)
            .with_event_sink(sink);
        let mut session = Session::new();
        let mut planner = ScriptedPlanner {
            script: vec![
                rewrite_lib(LIB_WITH_TEST, &after),
                Action::Verify {
                    command: "cargo test".to_string(),
                },
                Action::Done,
            ],
            index: 0,
        };
        engine.run(&mut session, &mut planner).unwrap();
        let finished: Vec<_> = captured
            .borrow()
            .iter()
            .filter_map(|e| match &e.kind {
                AgentEventKind::StepFinished {
                    action,
                    gate_command,
                    gate_tree,
                    ..
                } => Some((action.clone(), gate_command.clone(), gate_tree.clone())),
                _ => None,
            })
            .collect();
        assert_eq!(finished.len(), 3);
        assert_eq!(finished[0].1, None, "patch step ends on no gate pass");
        assert_eq!(finished[0].2, None);
        assert_eq!(finished[1].1.as_deref(), Some("cargo test"));
        let tree = finished[1].2.clone().expect("verify step certifies a tree");
        assert_eq!(finished[2].0, "done");
        assert_eq!(finished[2].1.as_deref(), Some("cargo test"));
        assert_eq!(finished[2].2.as_deref(), Some(tree.as_str()));
        let _ = std::fs::remove_dir_all(&repo);
    }

    #[test]
    fn a_write_after_the_gate_pass_stales_the_evidence() {
        // The claim-check shape: gate passes, tree changes,
        // Done must not certify the new tree on the old pass.
        let repo = git_crate("stale-evidence", LIB_WITH_TEST);
        let mid = LIB_WITH_TEST.replace("    3\n", "    1 + 2\n");
        let after = mid.replace("    1 + 2\n", "    6 / 2\n");
        let mut engine = Engine::new(&repo).with_gate_baseline(GateBaselineSetting::Off);
        let mut session = Session::new();
        let mut planner = ScriptedPlanner {
            script: vec![
                rewrite_lib(LIB_WITH_TEST, &mid),
                Action::Verify {
                    command: "cargo test".to_string(),
                },
                rewrite_lib(&mid, &after),
                Action::Done,
            ],
            index: 0,
        };
        engine.run(&mut session, &mut planner).unwrap();
        assert_eq!(engine.stats().stale_gate_reruns, 1);
        assert_eq!(engine.stats().verifications_run, 3);
        let _ = std::fs::remove_dir_all(&repo);
    }

    #[test]
    fn ignoring_the_weakening_rejection_still_fails_at_done() {
        // Remove the test, ignore the per-write rejection, say
        // Done: the segment-wide re-judge refuses.
        let repo = git_crate("weakening-done", LIB_WITH_TEST);
        let gutted = "pub fn total() -> u32 {\n    3\n}\n";
        let mut engine = Engine::new(&repo).with_gate_baseline(GateBaselineSetting::Off);
        let mut session = Session::new();
        let mut planner = ScriptedPlanner {
            script: vec![rewrite_lib(LIB_WITH_TEST, gutted), Action::Done],
            index: 0,
        };
        match engine.run(&mut session, &mut planner) {
            Err(EngineError::Rejected(feedback)) => {
                assert!(feedback.contains("test-weakening"), "feedback: {feedback}");
            }
            other => panic!("expected weakening rejection, got {other:?}"),
        }
        let _ = std::fs::remove_dir_all(&repo);
    }

    #[test]
    fn ignoring_the_symbol_removal_rejection_still_fails_at_done() {
        // ADR-164: delete a pre-existing pub fn unasked, ignore
        // the per-write rejection, say Done: the segment-wide
        // re-judge refuses, exactly like test weakening.
        let before = "pub fn total() -> u32 {\n    3\n}\n\npub fn shout(s: &str) -> String {\n    s.to_uppercase()\n}\n";
        let after = "pub fn total() -> u32 {\n    3\n}\n\npub fn whisper(s: &str) -> String {\n    s.to_lowercase()\n}\n";
        let repo = git_crate("symbol-removal-done", before);
        let mut engine = Engine::new(&repo)
            .with_gate_baseline(GateBaselineSetting::Off)
            .with_removal_licence_task("Add a `whisper` function to src/lib.rs");
        let mut session = Session::new();
        let mut planner = ScriptedPlanner {
            script: vec![rewrite_lib(before, after), Action::Done],
            index: 0,
        };
        match engine.run(&mut session, &mut planner) {
            Err(EngineError::Rejected(feedback)) => {
                assert!(feedback.contains("symbol-removal"), "feedback: {feedback}");
                assert!(feedback.contains("shout"), "feedback: {feedback}");
            }
            other => panic!("expected symbol-removal rejection, got {other:?}"),
        }
        let _ = std::fs::remove_dir_all(&repo);
    }

    #[test]
    fn repeated_identical_failure_triggers_stagnation_and_escalation() {
        let repo = temp_repo("spin");
        let mut engine = Engine::new(&repo)
            .with_max_steps(10)
            .with_stagnation_policy(StagnationPolicy::EscalateTournament);
        let mut session = Session::new();
        let mut planner = AlwaysRetryPlanner {
            command: "exit 1".to_string(),
        };
        match engine.run(&mut session, &mut planner) {
            Err(EngineError::StagnationDetected {
                attempts,
                escalate_tournament,
                ..
            }) => {
                // ADR-117: failure 2 earns the strategy-change
                // round even with no code change; failure 3 with
                // still no change trips the guard.
                assert_eq!(
                    attempts, 3,
                    "the third unchanged failure must trip the guard"
                );
                assert!(escalate_tournament, "policy must request the tournament");
            }
            other => panic!("expected StagnationDetected, got {other:?}"),
        }
        assert_eq!(engine.stats().stagnation_events, 1);
        let failures = session.to_jsonl().matches("[failure:").count();
        assert_eq!(
            failures, 3,
            "all failed attempts must stay in the DAG even when the branch is rolled back"
        );
        let _ = std::fs::remove_dir_all(&repo);
    }

    #[test]
    fn changed_code_earns_one_extra_round_then_third_identical_failure_stagnates() {
        let repo = temp_repo("changed-second-chance");
        let v1 = "fn value() -> u32 {\n    1\n}\n";
        let v2 = "fn value() -> u32 {\n    2\n}\n";
        let v3 = "fn value() -> u32 {\n    3\n}\n";
        std::fs::write(repo.join("lib.rs"), v1).unwrap();
        let first_block = segment_blocks(v1).first().cloned().unwrap();
        let second_block = segment_blocks(v2).first().cloned().unwrap();
        let verify = || Action::Verify {
            command: "exit 1".to_string(),
        };
        let mut planner = ScriptedRetryPlanner {
            script: vec![
                verify(),
                Action::Patch {
                    path: PathBuf::from("lib.rs"),
                    op: PatchOp::new(first_block.hash, v2),
                },
                verify(),
                Action::Patch {
                    path: PathBuf::from("lib.rs"),
                    op: PatchOp::new(second_block.hash, v3),
                },
                verify(),
            ],
            index: 0,
            recoveries: 0,
        };
        let mut engine = Engine::new(&repo).with_max_steps(10);
        let mut session = Session::new();

        match engine.run(&mut session, &mut planner) {
            Err(EngineError::StagnationDetected { attempts, .. }) => {
                assert_eq!(attempts, 3, "the third identical failure must stop the run");
            }
            other => panic!("expected third-failure stagnation, got {other:?}"),
        }
        assert_eq!(
            planner.recoveries, 2,
            "one streak gets recovery after failure 1 and the changed-code failure 2 only"
        );
        assert_eq!(engine.stats().patches_applied, 2);
        assert_eq!(engine.stats().stagnation_events, 1);
        assert_eq!(session.to_jsonl().matches("[failure:").count(), 3);
        let _ = std::fs::remove_dir_all(&repo);
    }

    /// verify/patch/verify/patch/... against a one-block file,
    /// every verification failing identically (`exit 1`, no
    /// output): the script a stagnation streak consumes.
    fn identical_failure_script(values: &[u32]) -> Vec<Action> {
        let mut script = vec![Action::Verify {
            command: "exit 1".to_string(),
        }];
        for pair in values.windows(2) {
            let before = format!("fn value() -> u32 {{\n    {}\n}}\n", pair[0]);
            let after = format!("fn value() -> u32 {{\n    {}\n}}\n", pair[1]);
            let block = segment_blocks(&before).first().cloned().unwrap();
            script.push(Action::Patch {
                path: PathBuf::from("lib.rs"),
                op: PatchOp::new(block.hash, after),
            });
            script.push(Action::Verify {
                command: "exit 1".to_string(),
            });
        }
        script
    }

    #[test]
    fn stagnation_breaker_grants_strategy_then_escalation_then_stops() {
        // ADR-117: no two recovery rounds in one identical streak
        // are the same round — debug, strategy change, model
        // escalation — and the fourth identical failure stops
        // with a diagnosis naming all three.
        let repo = temp_repo("breaker-escalates");
        std::fs::write(repo.join("lib.rs"), "fn value() -> u32 {\n    1\n}\n").unwrap();
        let mut planner = BreakerPlanner {
            script: identical_failure_script(&[1, 2, 3, 4]),
            index: 0,
            rounds: Vec::new(),
            accept_escalation: true,
        };
        let mut engine = Engine::new(&repo).with_max_steps(20);
        let mut session = Session::new();
        match engine.run(&mut session, &mut planner) {
            Err(EngineError::StagnationDetected {
                attempts,
                diagnosis,
                ..
            }) => {
                assert_eq!(attempts, 4, "the fourth identical failure must stop");
                assert!(
                    diagnosis.contains("strategy-change round"),
                    "diagnosis: {diagnosis}"
                );
                assert!(
                    diagnosis.contains("model-escalation round"),
                    "diagnosis: {diagnosis}"
                );
            }
            other => panic!("expected fourth-failure stagnation, got {other:?}"),
        }
        // ADR-139: the accepted escalation restored the
        // slice checkpoint (lib.rs back to value 1), so the
        // script's next patch — written against the poisoned
        // value-3 state — fails to land and earns one
        // ordinary debug round before the fourth identical
        // verification failure stops the run.
        assert_eq!(
            planner.rounds,
            vec!["debug", "strategy_change", "model_escalation", "debug"]
        );
        assert_eq!(engine.stats().checkpoint_restores, 1);
        assert_eq!(
            std::fs::read_to_string(repo.join("lib.rs")).unwrap(),
            "fn value() -> u32 {\n    1\n}\n"
        );
        assert_eq!(engine.stats().stagnation_events, 1);
        let _ = std::fs::remove_dir_all(&repo);
    }

    #[test]
    fn stagnation_escalation_fires_even_when_no_code_changed() {
        // ADR-124, the wave-37 eval shape: the model emitted no
        // patch across debug rounds, so changed_since_failure
        // stayed false and the streak stopped at the third
        // failure without ever exercising model escalation.
        // A different model is itself the change being tested.
        let repo = temp_repo("breaker-no-change");
        let verify = || Action::Verify {
            command: "exit 1".to_string(),
        };
        let mut planner = BreakerPlanner {
            script: vec![verify(), verify(), verify(), verify()],
            index: 0,
            rounds: Vec::new(),
            accept_escalation: true,
        };
        let mut engine = Engine::new(&repo).with_max_steps(20);
        let mut session = Session::new();
        match engine.run(&mut session, &mut planner) {
            Err(EngineError::StagnationDetected { attempts, .. }) => {
                assert_eq!(attempts, 4, "the fourth identical failure must stop");
            }
            other => panic!("expected fourth-failure stagnation, got {other:?}"),
        }
        assert_eq!(
            planner.rounds,
            vec!["debug", "strategy_change", "model_escalation"]
        );
        let _ = std::fs::remove_dir_all(&repo);
    }

    #[test]
    fn stagnation_breaker_declined_escalation_aborts_with_diagnosis() {
        // ADR-117: no fallback candidate to escalate to means a
        // structured abort at the third failure — never a repeat
        // of the strategy round.
        let repo = temp_repo("breaker-declines");
        std::fs::write(repo.join("lib.rs"), "fn value() -> u32 {\n    1\n}\n").unwrap();
        let mut planner = BreakerPlanner {
            script: identical_failure_script(&[1, 2, 3]),
            index: 0,
            rounds: Vec::new(),
            accept_escalation: false,
        };
        let mut engine = Engine::new(&repo).with_max_steps(20);
        let mut session = Session::new();
        match engine.run(&mut session, &mut planner) {
            Err(EngineError::StagnationDetected {
                attempts,
                diagnosis,
                ..
            }) => {
                assert_eq!(attempts, 3);
                assert!(
                    diagnosis.contains("model escalation unavailable or declined"),
                    "diagnosis: {diagnosis}"
                );
            }
            other => panic!("expected third-failure stagnation, got {other:?}"),
        }
        assert_eq!(
            planner.rounds,
            vec!["debug", "strategy_change", "model_escalation"]
        );
        let _ = std::fs::remove_dir_all(&repo);
    }

    /// One unbalanced patch against `lib.rs`'s only block: the
    /// wave-38 write-failure shape (rejected before disk, file
    /// unchanged, so the same target hash stays valid).
    fn unbalanced_patch(replacement: &str) -> Action {
        let before = "fn a() {\n    let x = 1;\n    x\n}\n";
        let block = segment_blocks(before).first().cloned().unwrap();
        Action::Patch {
            path: PathBuf::from("lib.rs"),
            op: PatchOp::new(block.hash, replacement),
        }
    }

    #[test]
    fn write_stagnation_earns_strategy_then_escalation_then_stops() {
        // ADR-125, the wave-38 fix-off-by-one shape: the same
        // unbalanced patch shape resubmitted in different bytes
        // (renamed variable, different literal) used to die at
        // the second failure with no breaker round. Now: debug,
        // strategy change, model escalation, structured abort
        // naming the repeated shape.
        let repo = temp_repo("write-stagnation");
        let mut planner = BreakerPlanner {
            script: vec![
                unbalanced_patch("fn a() {\n    let x = 2;\n    x\n"),
                unbalanced_patch("fn a() {\n    let z = 99;\n    z\n"),
                unbalanced_patch("fn a() {\n    let q = 7;\n    q\n"),
                unbalanced_patch("fn a() {\n    let w = 3;\n    w\n"),
            ],
            index: 0,
            rounds: Vec::new(),
            accept_escalation: true,
        };
        let mut engine = Engine::new(&repo).with_max_steps(20);
        let mut session = Session::new();
        match engine.run(&mut session, &mut planner) {
            Err(EngineError::StagnationDetected {
                attempts,
                verification_failure,
                diagnosis,
                signature,
                ..
            }) => {
                assert_eq!(attempts, 4, "the fourth write failure must stop");
                assert!(!verification_failure, "a write failure, stated as one");
                assert!(signature.contains("shape:"), "signature: {signature}");
                assert!(
                    diagnosis.contains("write stagnation on lib.rs"),
                    "diagnosis: {diagnosis}"
                );
                assert!(
                    diagnosis.contains("strategy-change round")
                        && diagnosis.contains("model-escalation round"),
                    "diagnosis: {diagnosis}"
                );
            }
            other => panic!("expected fourth-failure write stagnation, got {other:?}"),
        }
        assert_eq!(
            planner.rounds,
            vec!["debug", "strategy_change", "model_escalation"]
        );
        assert_eq!(
            engine.stats().patches_applied,
            0,
            "rejected writes never land"
        );
        assert_eq!(
            std::fs::read_to_string(repo.join("lib.rs")).unwrap(),
            "fn a() {\n    let x = 1;\n    x\n}\n",
            "file untouched by every rejected shape"
        );
        let _ = std::fs::remove_dir_all(&repo);
    }

    /// A scripted planner recording every recovery round the
    /// engine grants, including the ADR-135 gate-pressure
    /// escalation, optionally accepting that escalation.
    struct PressurePlanner {
        script: Vec<Action>,
        index: usize,
        rounds: Vec<&'static str>,
        accept_pressure_escalation: bool,
        retry_policy: RetryPolicy,
    }

    impl Planner for PressurePlanner {
        fn next_action(&mut self, _session: &Session) -> Result<Action, EngineError> {
            let action = self.script.get(self.index).cloned().unwrap_or(Action::Done);
            self.index += 1;
            Ok(action)
        }

        fn on_failure(&mut self, _failure: &StepFailure, _session: &Session) -> bool {
            self.rounds.push("debug");
            true
        }

        fn on_failure_repeat(
            &mut self,
            _failure: &StepFailure,
            _attempts: u32,
            _session: &Session,
        ) -> bool {
            self.rounds.push("strategy_change");
            true
        }

        fn on_stagnation_escalation(
            &mut self,
            _failure: &StepFailure,
            _attempts: u32,
            _session: &Session,
        ) -> bool {
            self.rounds.push("model_escalation");
            true
        }

        fn on_gate_pressure_escalation(
            &mut self,
            _failure: &StepFailure,
            consecutive: u32,
            _session: &Session,
        ) -> bool {
            assert_eq!(
                consecutive,
                self.retry_policy.escalation_at(),
                "gate-pressure escalation fires at the slice policy's threshold"
            );
            self.rounds.push("gate_pressure_escalation");
            self.accept_pressure_escalation
        }

        fn slice_retry_policy(&self) -> RetryPolicy {
            self.retry_policy
        }
    }

    /// A verification that fails with a distinct named error:
    /// each repair round changes the failure, so no identical
    /// streak ever reaches attempt 2 (ADR-135's gap).
    fn distinct_failure(name: &str) -> Action {
        // `&&` chains in both `sh -c` and `cmd /C`, so the
        // distinct named failure is portable (the Windows CI
        // job caught the `;`/`>&2` spelling).
        Action::Verify {
            command: format!("echo error: {name} broke 1>&2 && exit 1"),
        }
    }

    #[test]
    fn distinct_gate_failures_escalate_at_third_and_cap_at_fifth() {
        // ADR-135: five different gate failures in a row used
        // to earn five ordinary Debug rounds and keep going to
        // the step cap. Now the third escalates the model and
        // the fifth stops with the cycled cores named — never
        // called identical.
        let repo = temp_repo("gate-pressure-cap");
        let mut planner = PressurePlanner {
            script: vec![
                distinct_failure("alpha"),
                distinct_failure("beta"),
                distinct_failure("gamma"),
                distinct_failure("delta"),
                distinct_failure("epsilon"),
                distinct_failure("zeta"),
            ],
            index: 0,
            rounds: Vec::new(),
            accept_pressure_escalation: true,
            retry_policy: RetryPolicy::Standard,
        };
        let mut engine = Engine::new(&repo).with_max_steps(20);
        let mut session = Session::new();
        match engine.run(&mut session, &mut planner) {
            Err(EngineError::StagnationDetected {
                attempts,
                identical,
                verification_failure,
                diagnosis,
                ..
            }) => {
                assert_eq!(attempts, 5, "the fifth consecutive failure must stop");
                assert!(!identical, "distinct failures, stated as distinct");
                assert!(verification_failure);
                for core in [
                    "alpha broke",
                    "beta broke",
                    "gamma broke",
                    "delta broke",
                    "epsilon broke",
                ] {
                    assert!(diagnosis.contains(core), "diagnosis: {diagnosis}");
                }
                assert!(
                    diagnosis.contains("model-escalation round spent"),
                    "diagnosis: {diagnosis}"
                );
            }
            other => panic!("expected fifth-failure gate-pressure stop, got {other:?}"),
        }
        assert_eq!(
            planner.rounds,
            vec!["debug", "debug", "gate_pressure_escalation", "debug"]
        );
        assert_eq!(engine.stats().gate_pressure_escalations, 1);
        assert_eq!(engine.stats().stagnation_events, 1);
        let _ = std::fs::remove_dir_all(&repo);
    }

    #[test]
    fn declined_gate_pressure_escalation_continues_to_the_cap() {
        // ADR-135: no fallback candidate at the third distinct
        // failure is not an immediate abort (unlike the
        // identical ladder) — distinct failures are
        // progress-shaped, so ordinary Debug continues and the
        // cap at five is the stop, diagnosis stating the
        // decline.
        let repo = temp_repo("gate-pressure-declines");
        let mut planner = PressurePlanner {
            script: vec![
                distinct_failure("alpha"),
                distinct_failure("beta"),
                distinct_failure("gamma"),
                distinct_failure("delta"),
                distinct_failure("epsilon"),
            ],
            index: 0,
            rounds: Vec::new(),
            accept_pressure_escalation: false,
            retry_policy: RetryPolicy::Standard,
        };
        let mut engine = Engine::new(&repo).with_max_steps(20);
        let mut session = Session::new();
        match engine.run(&mut session, &mut planner) {
            Err(EngineError::StagnationDetected {
                attempts,
                identical,
                diagnosis,
                ..
            }) => {
                assert_eq!(attempts, 5);
                assert!(!identical);
                assert!(
                    diagnosis.contains("model escalation unavailable or declined"),
                    "diagnosis: {diagnosis}"
                );
            }
            other => panic!("expected fifth-failure gate-pressure stop, got {other:?}"),
        }
        assert_eq!(
            planner.rounds,
            vec![
                "debug",
                "debug",
                "gate_pressure_escalation",
                "debug",
                "debug"
            ]
        );
        assert_eq!(engine.stats().gate_pressure_escalations, 0);
        let _ = std::fs::remove_dir_all(&repo);
    }

    #[test]
    fn declared_retry_policy_moves_escalation_and_cap() {
        // ADR-147: escalate_early escalates at the second
        // distinct gate failure and caps at the fourth — the
        // Boss-declared policy, not the standing ADR-135
        // thresholds, governs this slice's window.
        let repo = temp_repo("gate-pressure-escalate-early");
        let mut planner = PressurePlanner {
            script: vec![
                distinct_failure("alpha"),
                distinct_failure("beta"),
                distinct_failure("gamma"),
                distinct_failure("delta"),
                distinct_failure("epsilon"),
            ],
            index: 0,
            rounds: Vec::new(),
            accept_pressure_escalation: true,
            retry_policy: RetryPolicy::EscalateEarly,
        };
        let mut engine = Engine::new(&repo).with_max_steps(20);
        let mut session = Session::new();
        match engine.run(&mut session, &mut planner) {
            Err(EngineError::StagnationDetected {
                attempts,
                diagnosis,
                ..
            }) => {
                assert_eq!(attempts, 4, "escalate_early caps at the fourth");
                assert!(
                    diagnosis.contains("slice retry policy escalate_early"),
                    "diagnosis: {diagnosis}"
                );
            }
            other => panic!("expected fourth-failure stop, got {other:?}"),
        }
        assert_eq!(
            planner.rounds,
            vec!["debug", "gate_pressure_escalation", "debug"]
        );
        let _ = std::fs::remove_dir_all(&repo);
    }

    #[test]
    fn abort_on_failure_policy_stops_at_first_gate_failure() {
        // ADR-147: a probe slice declared abort_on_failure
        // earns no repair round — the first gate failure stops
        // structured naming the policy.
        let repo = temp_repo("gate-pressure-abort-on-failure");
        let mut planner = PressurePlanner {
            script: vec![distinct_failure("alpha"), distinct_failure("beta")],
            index: 0,
            rounds: Vec::new(),
            accept_pressure_escalation: true,
            retry_policy: RetryPolicy::AbortOnFailure,
        };
        let mut engine = Engine::new(&repo).with_max_steps(20);
        let mut session = Session::new();
        match engine.run(&mut session, &mut planner) {
            Err(EngineError::StagnationDetected {
                attempts,
                identical,
                diagnosis,
                ..
            }) => {
                assert_eq!(attempts, 1);
                assert!(!identical);
                assert!(
                    diagnosis.contains("abort_on_failure"),
                    "diagnosis: {diagnosis}"
                );
            }
            other => panic!("expected first-failure stop, got {other:?}"),
        }
        assert!(planner.rounds.is_empty(), "no repair round earned");
        let _ = std::fs::remove_dir_all(&repo);
    }

    #[test]
    fn terminal_gate_pass_resets_gate_pressure() {
        // ADR-135: a completed gate ends the window, so two
        // failures, a terminal pass, and two more failures is
        // ordinary repair — no escalation, no cap. A
        // selected-test variant of the terminal command
        // counts; the check command does not. The reset pass
        // itself is a real `cargo test` on a minimal crate,
        // portable to the Windows CI job.
        let repo = temp_repo("gate-pressure-reset");
        let engine = Engine::new(&repo);
        assert!(engine.is_terminal_gate_command("cargo test"));
        assert!(engine.is_terminal_gate_command("cargo test -- some_test"));
        assert!(!engine.is_terminal_gate_command("cargo check --all-targets"));
        assert!(!engine.is_terminal_gate_command("cargo testx"));
        std::fs::write(
            repo.join("Cargo.toml"),
            "[package]\nname = \"gate-pressure-reset\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
        )
        .unwrap();
        std::fs::create_dir_all(repo.join("src")).unwrap();
        std::fs::write(repo.join("src/lib.rs"), "pub fn ok() -> bool { true }\n").unwrap();
        let mut planner = PressurePlanner {
            script: vec![
                distinct_failure("alpha"),
                distinct_failure("beta"),
                Action::Verify {
                    command: "cargo test".to_string(),
                },
                distinct_failure("gamma"),
                distinct_failure("delta"),
                Action::Done,
            ],
            index: 0,
            rounds: Vec::new(),
            accept_pressure_escalation: true,
            retry_policy: RetryPolicy::Standard,
        };
        let mut engine = Engine::new(&repo).with_max_steps(20);
        let mut session = Session::new();
        engine
            .run(&mut session, &mut planner)
            .expect("reset window must complete");
        assert_eq!(planner.rounds, vec!["debug", "debug", "debug", "debug"]);
        assert_eq!(engine.stats().gate_pressure_escalations, 0);
        assert_eq!(engine.stats().stagnation_events, 0);
        let _ = std::fs::remove_dir_all(&repo);
    }

    #[test]
    fn non_terminal_pass_does_not_reset_gate_pressure() {
        // ADR-135: check-pass/test-fail is one failed gate
        // round. A passing non-terminal verification between
        // failures must not reset the window — the third
        // failure still escalates.
        let repo = temp_repo("gate-pressure-check-pass");
        let mut planner = PressurePlanner {
            script: vec![
                distinct_failure("alpha"),
                distinct_failure("beta"),
                Action::Verify {
                    // Portable pass (`true` is not a cmd builtin).
                    command: "exit 0".to_string(),
                },
                distinct_failure("gamma"),
                Action::Done,
            ],
            index: 0,
            rounds: Vec::new(),
            accept_pressure_escalation: true,
            retry_policy: RetryPolicy::Standard,
        };
        let mut engine = Engine::new(&repo).with_max_steps(20);
        let mut session = Session::new();
        engine
            .run(&mut session, &mut planner)
            .expect("escalated round then Done completes");
        assert_eq!(
            planner.rounds,
            vec!["debug", "debug", "gate_pressure_escalation"]
        );
        let _ = std::fs::remove_dir_all(&repo);
    }

    #[test]
    fn alternating_signatures_earn_identical_rounds_past_the_cap() {
        // ADR-135: A B A B A B A — the cap never pre-empts a
        // round the identical ladder earned (strategy at each
        // signature's second failure, escalation at its
        // third, even past five consecutive), and the stop is
        // the identical ladder's fourth repeat of A.
        let repo = temp_repo("gate-pressure-alternating");
        let mut planner = PressurePlanner {
            script: vec![
                distinct_failure("alpha"),
                distinct_failure("beta"),
                distinct_failure("alpha"),
                distinct_failure("beta"),
                distinct_failure("alpha"),
                distinct_failure("beta"),
                distinct_failure("alpha"),
            ],
            index: 0,
            rounds: Vec::new(),
            accept_pressure_escalation: true,
            retry_policy: RetryPolicy::Standard,
        };
        let mut engine = Engine::new(&repo).with_max_steps(20);
        let mut session = Session::new();
        match engine.run(&mut session, &mut planner) {
            Err(EngineError::StagnationDetected {
                attempts,
                identical,
                ..
            }) => {
                assert_eq!(attempts, 4, "fourth repeat of one signature stops");
                assert!(identical);
            }
            other => panic!("expected identical stagnation, got {other:?}"),
        }
        assert_eq!(
            planner.rounds,
            vec![
                "debug",
                "debug",
                "strategy_change",
                "strategy_change",
                "model_escalation",
                "model_escalation"
            ]
        );
        let _ = std::fs::remove_dir_all(&repo);
    }

    #[test]
    fn write_failures_do_not_count_toward_gate_pressure() {
        // ADR-135 + ADR-125: write failures have their own
        // per-target pressure; they must not inflate the gate
        // window. Two write failures then three distinct gate
        // failures escalate on the third gate failure, not
        // cap on the fifth failure overall.
        let repo = temp_repo("gate-pressure-writes");
        let mut planner = PressurePlanner {
            script: vec![
                unbalanced_patch("fn a() {\n    let x = 2;\n    x\n"),
                unbalanced_patch("fn a() {\n    let z = 99;\n    z\n"),
                distinct_failure("alpha"),
                distinct_failure("beta"),
                distinct_failure("gamma"),
                Action::Done,
            ],
            index: 0,
            rounds: Vec::new(),
            accept_pressure_escalation: true,
            retry_policy: RetryPolicy::Standard,
        };
        let mut engine = Engine::new(&repo).with_max_steps(20);
        let mut session = Session::new();
        engine
            .run(&mut session, &mut planner)
            .expect("gate escalation then Done completes");
        assert_eq!(
            planner.rounds,
            vec![
                "debug",
                "strategy_change",
                "debug",
                "debug",
                "gate_pressure_escalation"
            ]
        );
        let _ = std::fs::remove_dir_all(&repo);
    }

    #[test]
    fn alternating_write_shapes_accumulate_per_target() {
        // ADR-125: A B A B against one block — each shape's
        // streak survives the switch, and target pressure earns
        // strategy at the second write failure, escalation at
        // the third, abort at the fourth. The old single
        // last-failure streak reset on every alternation.
        let repo = temp_repo("write-alternating");
        let shape_a = "fn a() {\n    let x = 2;\n    x\n";
        let shape_b = "fn a() {\n    let x = 2;\n    let y = x + 1;\n    y\n";
        let mut planner = BreakerPlanner {
            script: vec![
                unbalanced_patch(shape_a),
                unbalanced_patch(shape_b),
                unbalanced_patch(shape_a),
                unbalanced_patch(shape_b),
            ],
            index: 0,
            rounds: Vec::new(),
            accept_escalation: true,
        };
        let mut engine = Engine::new(&repo).with_max_steps(20);
        let mut session = Session::new();
        match engine.run(&mut session, &mut planner) {
            Err(EngineError::StagnationDetected { attempts, .. }) => {
                assert_eq!(attempts, 4, "alternation must not reset the count");
            }
            other => panic!("expected write stagnation, got {other:?}"),
        }
        assert_eq!(
            planner.rounds,
            vec!["debug", "strategy_change", "model_escalation"]
        );
        let _ = std::fs::remove_dir_all(&repo);
    }

    #[test]
    fn write_failure_then_success_is_unaffected() {
        // ADR-125 non-repeat: one rejected shape, then a valid
        // patch to the same block lands and the run completes —
        // no strategy round, no stagnation, and the successful
        // write clears the target's streak.
        let repo = temp_repo("write-recovers");
        let before = "fn a() {\n    let x = 1;\n    x\n}\n";
        let block = segment_blocks(before).first().cloned().unwrap();
        let mut planner = BreakerPlanner {
            script: vec![
                unbalanced_patch("fn a() {\n    let x = 2;\n    x\n"),
                Action::Patch {
                    path: PathBuf::from("lib.rs"),
                    op: PatchOp::new(block.hash, "fn a() {\n    let x = 2;\n    x\n}\n"),
                },
                Action::Done,
            ],
            index: 0,
            rounds: Vec::new(),
            accept_escalation: true,
        };
        let mut engine = Engine::new(&repo).with_max_steps(20);
        let mut session = Session::new();
        engine
            .run(&mut session, &mut planner)
            .expect("recovered write completes");
        assert_eq!(planner.rounds, vec!["debug"], "no breaker round earned");
        assert_eq!(engine.stats().patches_applied, 1);
        assert_eq!(engine.stats().stagnation_events, 0);
        let _ = std::fs::remove_dir_all(&repo);
    }

    #[test]
    fn write_stagnation_declined_escalation_aborts_with_diagnosis() {
        // ADR-125: no fallback candidate for a write streak
        // aborts at the third failure with the shape diagnosis —
        // never another identical round.
        let repo = temp_repo("write-declines");
        let mut planner = BreakerPlanner {
            script: vec![
                unbalanced_patch("fn a() {\n    let x = 2;\n    x\n"),
                unbalanced_patch("fn a() {\n    let x = 2;\n    x\n"),
                unbalanced_patch("fn a() {\n    let x = 2;\n    x\n"),
            ],
            index: 0,
            rounds: Vec::new(),
            accept_escalation: false,
        };
        let mut engine = Engine::new(&repo).with_max_steps(20);
        let mut session = Session::new();
        match engine.run(&mut session, &mut planner) {
            Err(EngineError::StagnationDetected {
                attempts,
                diagnosis,
                ..
            }) => {
                assert_eq!(attempts, 3);
                assert!(
                    diagnosis.contains("model escalation unavailable or declined")
                        && diagnosis.contains("repeated patch shape shape:"),
                    "diagnosis: {diagnosis}"
                );
            }
            other => panic!("expected third-failure write stagnation, got {other:?}"),
        }
        assert_eq!(
            planner.rounds,
            vec!["debug", "strategy_change", "model_escalation"]
        );
        let _ = std::fs::remove_dir_all(&repo);
    }

    #[test]
    fn passing_other_command_does_not_reset_failure_streak() {
        // Wave 24 live shape: `cargo check` passes, `cargo test`
        // fails identically, repeat. The passing check cleared
        // the streak every cycle, so stagnation never tripped
        // and the run looped until the step cap.
        let repo = temp_repo("alternating-streak");
        let verify = |command: &str| Action::Verify {
            command: command.to_string(),
        };
        let mut planner = ScriptedRetryPlanner {
            script: vec![
                verify("exit 1"),
                verify("exit 0"),
                verify("exit 1"),
                verify("exit 1"),
            ],
            index: 0,
            recoveries: 0,
        };
        let mut engine = Engine::new(&repo).with_max_steps(10);
        let mut session = Session::new();
        match engine.run(&mut session, &mut planner) {
            Err(EngineError::StagnationDetected { attempts, .. }) => {
                // ADR-117: the second identical failure earns the
                // strategy round; the third unchanged stagnates —
                // the streak was never cleared by the passing
                // other command.
                assert_eq!(attempts, 3, "the third identical failure must stagnate");
            }
            other => panic!("expected StagnationDetected, got {other:?}"),
        }
        assert_eq!(engine.stats().stagnation_events, 1);
        let _ = std::fs::remove_dir_all(&repo);
    }

    #[test]
    fn known_failing_baseline_matches_bare_and_partial_names() {
        use crate::baseline::{failing_test_names, known_failing_covers};
        // Cargo prints unit tests with module paths; operators
        // declare bare names (wave 24).
        assert!(known_failing_covers(
            "mcp_plan_flow_with_external_boss",
            "mcp::tests::mcp_plan_flow_with_external_boss"
        ));
        assert!(known_failing_covers(
            "tests::mcp_plan_flow_with_external_boss",
            "mcp::tests::mcp_plan_flow_with_external_boss"
        ));
        assert!(known_failing_covers(
            "udp_discovery_collects_worker_announcements",
            "udp_discovery_collects_worker_announcements"
        ));
        // A name that is only a substring tail, not a `::`
        // segment, must not cover a different test.
        assert!(!known_failing_covers(
            "flow_with_external_boss",
            "mcp::tests::mcp_plan_flow_with_external_boss"
        ));
        assert!(!known_failing_covers("other_test", "mcp::tests::foo"));
        let names = failing_test_names(
            "test mcp::tests::foo ... FAILED\ntest bar ... ok\n",
            "test baz ... FAILED\n",
        );
        assert_eq!(
            names,
            vec!["baz".to_string(), "mcp::tests::foo".to_string()]
        );
    }

    /// A tiny real cargo crate for gate-baseline tests
    /// (ADR-118): capture runs the actual canonical gate.
    fn temp_crate(tag: &str, lib_rs: &str) -> PathBuf {
        // Unique per call and per process: a tag-only root is
        // shared by concurrent test processes, and the remove
        // below would delete it under the other process.
        static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let dir = std::env::temp_dir().join(format!(
            "va-engine-baseline-{tag}-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("src")).unwrap();
        std::fs::write(
            dir.join("Cargo.toml"),
            "[package]\nname = \"va_baseline_fixture\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
        )
        .unwrap();
        std::fs::write(dir.join("src/lib.rs"), lib_rs).unwrap();
        dir
    }

    fn collect_events() -> (
        std::rc::Rc<std::cell::RefCell<Vec<AgentEventKind>>>,
        EventSink,
    ) {
        let events = std::rc::Rc::new(std::cell::RefCell::new(Vec::new()));
        let sink_events = events.clone();
        let sink: EventSink = Box::new(move |event, _session| {
            sink_events.borrow_mut().push(event.kind.clone());
        });
        (events, sink)
    }

    fn baseline_sources(events: &[AgentEventKind]) -> Vec<String> {
        events
            .iter()
            .filter_map(|kind| match kind {
                AgentEventKind::GateBaseline { source, .. } => Some(source.clone()),
                _ => None,
            })
            .collect()
    }

    const FAILING_CRATE: &str = "pub fn ok() -> u32 { 1 }\n\
        #[cfg(test)]\nmod tests {\n\
        #[test] fn pre_existing_failure() { assert_eq!(1, 2); }\n\
        #[test] fn passing() { assert_eq!(super::ok(), 1); }\n}\n";

    #[test]
    fn gate_baseline_captures_pre_existing_failure_then_reuses_cache() {
        let repo = temp_crate("capture", FAILING_CRATE);
        let script = || ScriptedPlanner {
            script: vec![
                Action::Verify {
                    command: "cargo test".to_string(),
                },
                Action::Done,
            ],
            index: 0,
        };
        // First segment: capture runs the gate before the
        // first step; the pre-existing failure is excluded
        // from the Verify verdict, stated in the event.
        let (events, sink) = collect_events();
        let mut engine = Engine::new(&repo)
            .with_gate_baseline(GateBaselineSetting::Auto)
            .with_event_sink(sink)
            .with_run_id("run-baseline-capture");
        let mut session = Session::new();
        let records = engine
            .run(&mut session, &mut script())
            .expect("baseline failure must not fail the gate");
        assert!(records[0].verified);
        assert_eq!(baseline_sources(&events.borrow()), vec!["captured"]);
        let captured = engine.gate_baseline().expect("baseline resolved");
        assert_eq!(
            captured.failing_tests,
            vec!["tests::pre_existing_failure".to_string()]
        );
        assert!(captured.duration_ms > 0, "capture cost stated");
        assert!(repo.join(".ai/agent_runs/gate-baseline.json").exists());
        let excluded: Vec<String> = events
            .borrow()
            .iter()
            .filter_map(|kind| match kind {
                AgentEventKind::Verification {
                    excluded_baseline_failures,
                    ..
                } => Some(excluded_baseline_failures.clone()),
                _ => None,
            })
            .flatten()
            .collect();
        assert_eq!(excluded, vec!["tests::pre_existing_failure".to_string()]);

        // Second run, same workspace shape: cache reuse, no
        // capture cost, same exclusion.
        let (events, sink) = collect_events();
        let mut engine = Engine::new(&repo)
            .with_gate_baseline(GateBaselineSetting::Auto)
            .with_event_sink(sink)
            .with_run_id("run-baseline-cache");
        let mut session = Session::new();
        engine
            .run(&mut session, &mut script())
            .expect("cached baseline still excludes");
        assert_eq!(baseline_sources(&events.borrow()), vec!["cache"]);
        assert_eq!(engine.stats().baseline_duration_ms, 0);
        let _ = std::fs::remove_dir_all(&repo);
    }

    #[test]
    fn gate_baseline_new_failure_still_fails_and_fixed_is_noted() {
        // A baseline naming a different test does not cover
        // this crate's failing test: the gate fails.
        let repo = temp_crate("new-failure", FAILING_CRATE);
        let recorded = GateBaseline {
            source: BaselineSource::Captured,
            commands: vec![
                "cargo check --all-targets".to_string(),
                "cargo test".to_string(),
            ],
            failing_tests: vec!["tests::some_other_failure".to_string()],
            failing_test_fingerprints: Default::default(),
            check_signature: None,
            test_signature: None,
            duration_ms: 42,
            fingerprint: "fp".to_string(),
            detail: "recorded".to_string(),
        };
        let (events, sink) = collect_events();
        let mut engine = Engine::new(&repo)
            .with_gate_baseline(GateBaselineSetting::Resumed(Box::new(recorded.clone())))
            .with_event_sink(sink)
            .with_run_id("run-baseline-new");
        let mut session = Session::new();
        let mut planner = ScriptedPlanner {
            script: vec![Action::Verify {
                command: "cargo test".to_string(),
            }],
            index: 0,
        };
        assert!(matches!(
            engine.run(&mut session, &mut planner),
            Err(EngineError::Verify { .. })
        ));
        assert_eq!(baseline_sources(&events.borrow()), vec!["resumed"]);
        let _ = std::fs::remove_dir_all(&repo);

        // The recorded baseline failure now passes: noted as
        // fixed, not an error.
        let repo = temp_crate(
            "fixed",
            "pub fn ok() -> u32 { 1 }\n#[cfg(test)]\nmod tests {\n\
             #[test] fn some_other_failure() { assert_eq!(1, 1); }\n}\n",
        );
        let (events, sink) = collect_events();
        let mut engine = Engine::new(&repo)
            .with_gate_baseline(GateBaselineSetting::Resumed(Box::new(recorded)))
            .with_event_sink(sink)
            .with_run_id("run-baseline-fixed");
        let mut session = Session::new();
        let mut planner = ScriptedPlanner {
            script: vec![
                Action::Verify {
                    command: "cargo test".to_string(),
                },
                Action::Done,
            ],
            index: 0,
        };
        engine.run(&mut session, &mut planner).unwrap();
        let fixed: Vec<String> = events
            .borrow()
            .iter()
            .filter_map(|kind| match kind {
                AgentEventKind::GateBaselineUpdate { fixed_tests, .. } => Some(fixed_tests.clone()),
                _ => None,
            })
            .flatten()
            .collect();
        assert_eq!(fixed, vec!["tests::some_other_failure".to_string()]);
        let _ = std::fs::remove_dir_all(&repo);
    }

    #[test]
    fn gate_baseline_off_config_and_skipped_are_stated_never_silent() {
        for (tag, setting, known, expected) in [
            ("off", GateBaselineSetting::Off, Vec::new(), "off"),
            (
                "config",
                GateBaselineSetting::Config,
                vec!["pre_existing_failure".to_string()],
                "config",
            ),
            (
                "skipped",
                GateBaselineSetting::Skipped("test reason".to_string()),
                Vec::new(),
                "skipped",
            ),
            // Auto in a manifest-less directory skips capture,
            // stated, instead of baselining a cargo error.
            (
                "auto-no-manifest",
                GateBaselineSetting::Auto,
                Vec::new(),
                "skipped",
            ),
        ] {
            let repo = temp_repo(&format!("baseline-{tag}"));
            let (events, sink) = collect_events();
            let mut engine = Engine::new(&repo)
                .with_known_failing_tests(known)
                .with_gate_baseline(setting)
                .with_event_sink(sink)
                .with_run_id("run-baseline-stated");
            let mut session = Session::new();
            let mut planner = ScriptedPlanner {
                script: vec![Action::Done],
                index: 0,
            };
            engine.run(&mut session, &mut planner).unwrap();
            assert_eq!(
                baseline_sources(&events.borrow()),
                vec![expected.to_string()],
                "{tag}"
            );
            let _ = std::fs::remove_dir_all(&repo);
        }
    }

    #[test]
    fn baseline_capture_is_deadline_bounded_and_checkpointed_first() {
        // ADR-129: budget is half of what remains (the rest is
        // reserved for the work), too little skips, no deadline
        // is unbounded-by-deadline.
        assert_eq!(
            baseline_capture_budget(None),
            BaselineCaptureBudget::Unbounded
        );
        let now = std::time::Instant::now();
        match baseline_capture_budget(Some(now + std::time::Duration::from_secs(900))) {
            BaselineCaptureBudget::Bounded(budget) => {
                assert!(budget <= std::time::Duration::from_secs(450), "{budget:?}");
                assert!(budget > std::time::Duration::from_secs(440), "{budget:?}");
            }
            other => panic!("expected bounded budget, got {other:?}"),
        }
        assert_eq!(
            baseline_capture_budget(Some(now + std::time::Duration::from_secs(40))),
            BaselineCaptureBudget::Skip
        );
        assert_eq!(
            baseline_capture_budget(Some(now - std::time::Duration::from_secs(1))),
            BaselineCaptureBudget::Skip
        );

        // A segment whose deadline cannot afford capture skips
        // it, stated — and the checkpoint event precedes the
        // baseline decision, so a death in either is resumable
        // (wave 43 died in capture with no checkpoint at all).
        let repo = temp_crate("deadline-skip", FAILING_CRATE);
        let (events, sink) = collect_events();
        let mut engine = Engine::new(&repo)
            .with_gate_baseline(GateBaselineSetting::Auto)
            .with_deadline(std::time::Duration::from_secs(40))
            .with_event_sink(sink)
            .with_run_id("run-baseline-deadline-skip");
        let mut session = Session::new();
        let mut planner = ScriptedPlanner {
            script: vec![Action::Done],
            index: 0,
        };
        engine.run(&mut session, &mut planner).unwrap();
        let kinds = events.borrow();
        let checkpoint_at = kinds
            .iter()
            .position(|kind| matches!(kind, AgentEventKind::Checkpoint { .. }))
            .expect("checkpoint before baseline");
        let baseline_at = kinds
            .iter()
            .position(|kind| matches!(kind, AgentEventKind::GateBaseline { .. }))
            .expect("baseline decision stated");
        assert!(checkpoint_at < baseline_at, "{kinds:?}");
        assert_eq!(baseline_sources(&kinds), vec!["skipped"]);
        assert!(
            !repo.join(".ai/agent_runs/gate-baseline.json").exists(),
            "skipped capture must not write a cache"
        );
        drop(kinds);
        let _ = std::fs::remove_dir_all(&repo);
    }

    #[test]
    fn edit_time_check_rejects_compile_breaking_patch_and_rolls_back() {
        // ADR-130: baseline compile passed, so a patch that
        // breaks compilation is rejected at edit time, the
        // file rolls back, and the coder's next attempt
        // addresses the compiler evidence — instead of the
        // break surfacing at the gate after later patches.
        struct RetryPlanner {
            script: Vec<Action>,
            index: usize,
        }
        impl Planner for RetryPlanner {
            fn next_action(&mut self, _session: &Session) -> Result<Action, EngineError> {
                let action = self.script.get(self.index).cloned().unwrap_or(Action::Done);
                self.index += 1;
                Ok(action)
            }
            fn on_failure(&mut self, failure: &StepFailure, _session: &Session) -> bool {
                assert!(
                    failure.detail.contains("edit rejected"),
                    "compiler evidence rides the failure: {}",
                    failure.detail
                );
                true
            }
        }
        let lib = "pub fn ok() -> u32 {\n    1\n}\n";
        let repo = temp_crate("edit-check", lib);
        let block = segment_blocks(lib).first().cloned().unwrap();
        let breaking = PatchOp::new(block.hash, "pub fn ok() -> u32 {\n    \"x\"\n}\n");
        let fixing = PatchOp::new(block.hash, "pub fn ok() -> u32 {\n    2\n}\n");
        let mut planner = RetryPlanner {
            script: vec![
                Action::Patch {
                    path: PathBuf::from("src/lib.rs"),
                    op: breaking,
                },
                Action::Patch {
                    path: PathBuf::from("src/lib.rs"),
                    op: fixing,
                },
                Action::Done,
            ],
            index: 0,
        };
        let mut engine = Engine::new(&repo)
            .with_gate_baseline(GateBaselineSetting::Auto)
            .with_run_id("run-edit-check");
        let mut session = Session::new();
        engine.run(&mut session, &mut planner).unwrap();
        let final_lib = std::fs::read_to_string(repo.join("src/lib.rs")).unwrap();
        assert!(final_lib.contains('2'), "fix landed: {final_lib}");
        assert!(
            !final_lib.contains("\"x\""),
            "break never landed: {final_lib}"
        );
        let _ = std::fs::remove_dir_all(&repo);
    }

    #[test]
    fn chat_mode_is_a_hard_read_only_boundary() {
        let repo = temp_repo("readonly");
        let path = repo.join("main.rs");
        std::fs::write(&path, "fn value() -> u32 {\n    1\n}\n").unwrap();
        let before = std::fs::read_to_string(&path).unwrap();
        let block = segment_blocks(&before).first().cloned().unwrap();
        let op = PatchOp::new(block.hash, "fn value() -> u32 {\n    2\n}\n");
        let mut planner = ScriptedPlanner {
            script: vec![
                Action::Patch {
                    path: PathBuf::from("main.rs"),
                    op,
                },
                Action::Done,
            ],
            index: 0,
        };
        let mut engine = Engine::new(&repo)
            .with_profile(ExecutionMode::Chat, LanguageLens::Rust)
            .with_max_steps(4);
        let mut session = Session::new();
        let result = engine.run(&mut session, &mut planner);
        assert!(
            matches!(result, Err(EngineError::ReadOnlyMode { .. })),
            "chat/architect must reject writes, got {result:?}"
        );
        assert_eq!(
            std::fs::read_to_string(&path).unwrap(),
            before,
            "read-only mode must not modify a single byte"
        );
        let _ = std::fs::remove_dir_all(&repo);
    }

    #[test]
    fn step_cap_prevents_an_endless_loop() {
        let repo = temp_repo("cap");
        let mut engine = Engine::new(&repo).with_max_steps(3);
        let mut session = Session::new();
        // A planner that never says Done - verify commands that pass, forever.
        let mut planner = ScriptedPlanner {
            script: (0..100)
                .map(|_| Action::Verify {
                    command: "exit 0".to_string(),
                })
                .collect(),
            index: 0,
        };
        // Hitting the cap is an honest failure, never a silent "completed".
        match engine.run(&mut session, &mut planner) {
            Err(e @ EngineError::StepCapExceeded { max_steps: 3 }) => {
                // ADR-061: typed step budget, same message shape.
                assert_eq!(
                    e.stop_reason(),
                    (StopReason::BudgetExhausted, Some(BudgetKind::Steps))
                );
                assert!(e.to_string().contains("step cap (3)"), "got: {e}");
            }
            other => panic!("expected step-cap error, got {other:?}"),
        }
        assert_eq!(engine.stats().steps, 3, "must stop at the cap");
        assert_eq!(engine.stats().verifications_run, 3);
        let _ = std::fs::remove_dir_all(&repo);
    }

    #[test]
    fn zero_deadline_aborts_before_the_first_step() {
        let repo = temp_repo("deadline0");
        let mut engine = Engine::new(&repo)
            .with_max_steps(50)
            .with_deadline(std::time::Duration::ZERO);
        let mut session = Session::new();
        let mut planner = ScriptedPlanner {
            script: vec![Action::Done],
            index: 0,
        };
        match engine.run(&mut session, &mut planner) {
            Err(EngineError::DeadlineExceeded { steps }) => assert_eq!(steps, 0),
            other => panic!("expected DeadlineExceeded, got {other:?}"),
        }
        assert_eq!(engine.stats().steps, 0);
        let _ = std::fs::remove_dir_all(&repo);
    }

    #[test]
    fn generous_deadline_does_not_trip_a_short_run() {
        let repo = temp_repo("deadline-ok");
        let mut engine = Engine::new(&repo)
            .with_max_steps(50)
            .with_deadline(std::time::Duration::from_secs(60));
        let mut session = Session::new();
        let mut planner = ScriptedPlanner {
            script: vec![Action::Done],
            index: 0,
        };
        assert!(engine.run(&mut session, &mut planner).is_ok());
        let _ = std::fs::remove_dir_all(&repo);
    }

    /// A planner that places a (fake) model completion on every step
    /// and enforces the deadline reserve itself, mirroring what
    /// `LiveRouterPlanner::complete` does — the engine side of the
    /// seam (deadline delivery, warning event, completed-step count)
    /// is what this tests, not the planner's own check.
    struct ReservePlanner {
        deadline: Option<std::time::Instant>,
        timeout_ms: u64,
        model_calls: u32,
        script: Vec<Action>,
        index: usize,
    }

    impl Planner for ReservePlanner {
        fn set_deadline(&mut self, deadline: Option<std::time::Instant>) {
            self.deadline = deadline;
        }

        fn next_action(&mut self, _session: &Session) -> Result<Action, EngineError> {
            if let Some(deadline) = self.deadline {
                let remaining = deadline.saturating_duration_since(std::time::Instant::now());
                if remaining < std::time::Duration::from_millis(self.timeout_ms) {
                    return Err(EngineError::DeadlineReserve {
                        steps: 0,
                        remaining_ms: remaining.as_millis() as u64,
                    });
                }
            }
            self.model_calls += 1;
            let action = self.script.get(self.index).cloned().unwrap_or(Action::Done);
            self.index += 1;
            Ok(action)
        }
    }

    #[test]
    fn reserve_stops_the_run_before_the_first_model_call() {
        use crate::agent_events::AgentEventKind;
        let repo = temp_repo("reserve");
        let seen: std::rc::Rc<std::cell::RefCell<Vec<String>>> =
            std::rc::Rc::new(std::cell::RefCell::new(Vec::new()));
        let capture = seen.clone();
        let sink: crate::agent_events::EventSink = Box::new(move |event, _session| {
            let kind = match &event.kind {
                AgentEventKind::DeadlineWarning { .. } => "deadline_warning",
                _ => "other",
            };
            capture.borrow_mut().push(kind.to_string());
        });
        let mut engine = Engine::new(&repo)
            .with_max_steps(50)
            .with_deadline(std::time::Duration::from_secs(2))
            .with_run_id("run-reserve")
            .with_event_sink(sink);
        let mut session = Session::new();
        // One per-call timeout of reserve: a 2 s deadline leaves less
        // than the 5 s timeout, so the run must stop before any model
        // call.
        let mut planner = ReservePlanner {
            deadline: None,
            timeout_ms: 5000,
            model_calls: 0,
            script: vec![Action::Done],
            index: 0,
        };
        match engine.run(&mut session, &mut planner) {
            Err(EngineError::DeadlineReserve {
                steps,
                remaining_ms,
            }) => {
                assert_eq!(steps, 0, "no step completed before the reserve tripped");
                assert!(
                    remaining_ms > 0 && remaining_ms < 5000,
                    "the outcome must name the remaining ms, got {remaining_ms}"
                );
                let message = EngineError::DeadlineReserve {
                    steps,
                    remaining_ms,
                }
                .to_string();
                assert!(
                    message.contains(&remaining_ms.to_string()),
                    "message must name the remaining ms: {message}"
                );
                assert!(
                    message.contains("stopped before starting new work"),
                    "message must say the run stopped before starting new work, not that it died mid-step: {message}"
                );
            }
            other => panic!("expected DeadlineReserve, got {other:?}"),
        }
        assert_eq!(
            planner.model_calls, 0,
            "no model call may start once the reserve trips"
        );
        assert_eq!(
            seen.borrow().clone(),
            vec!["deadline_warning"],
            "the reserve trip must emit the warning event"
        );
        // The step counter advanced for the step that never started an
        // action; the completed count in the error above stays 0.
        assert_eq!(engine.stats().steps, 1);
        let _ = std::fs::remove_dir_all(&repo);
    }

    #[test]
    fn ample_time_runs_normally_with_the_reserve_in_place() {
        use crate::agent_events::AgentEventKind;
        let repo = temp_repo("reserve-ok");
        let seen: std::rc::Rc<std::cell::RefCell<Vec<String>>> =
            std::rc::Rc::new(std::cell::RefCell::new(Vec::new()));
        let capture = seen.clone();
        let sink: crate::agent_events::EventSink = Box::new(move |event, _session| {
            let kind = match &event.kind {
                AgentEventKind::DeadlineWarning { .. } => "deadline_warning",
                _ => "other",
            };
            capture.borrow_mut().push(kind.to_string());
        });
        let mut engine = Engine::new(&repo)
            .with_max_steps(50)
            .with_deadline(std::time::Duration::from_secs(60))
            .with_run_id("run-reserve-ok")
            .with_event_sink(sink);
        let mut session = Session::new();
        let mut planner = ReservePlanner {
            deadline: None,
            timeout_ms: 1000,
            model_calls: 0,
            script: vec![Action::Done],
            index: 0,
        };
        assert!(engine.run(&mut session, &mut planner).is_ok());
        assert_eq!(
            planner.model_calls, 1,
            "the short run still places its model call"
        );
        assert!(
            !seen.borrow().contains(&"deadline_warning".to_string()),
            "no warning when ample time remains, got {:?}",
            seen.borrow()
        );
        let _ = std::fs::remove_dir_all(&repo);
    }

    #[test]
    fn events_stream_the_step_lifecycle() {
        use crate::agent_events::AgentEventKind;
        let repo = temp_repo("events");
        let seen: std::rc::Rc<std::cell::RefCell<Vec<String>>> =
            std::rc::Rc::new(std::cell::RefCell::new(Vec::new()));
        let capture = seen.clone();
        let sink: crate::agent_events::EventSink = Box::new(move |event, _session| {
            let kind = match &event.kind {
                AgentEventKind::StepStarted { .. } => "step_started",
                AgentEventKind::StepFinished { .. } => "step_finished",
                AgentEventKind::PatchApplied { .. } => "patch_applied",
                AgentEventKind::Verification { .. } => "verification",
                _ => "other",
            };
            capture.borrow_mut().push(kind.to_string());
        });
        let path = repo.join("lib.rs");
        let before = std::fs::read_to_string(&path).unwrap();
        let block = segment_blocks(&before).first().cloned().unwrap();
        let op = PatchOp::new(block.hash, "fn a() {\n    let x = 2;\n    x\n}\n");
        let mut planner = ScriptedPlanner {
            script: vec![
                Action::Patch {
                    path: PathBuf::from("lib.rs"),
                    op,
                },
                Action::Verify {
                    command: "exit 0".to_string(),
                },
                Action::Done,
            ],
            index: 0,
        };
        let mut session = Session::new();
        let mut engine = Engine::new(&repo)
            .with_max_steps(10)
            .with_run_id("run-events")
            .with_event_sink(sink);
        let records = engine.run(&mut session, &mut planner).unwrap();
        assert_eq!(records.len(), 3);
        let kinds = seen.borrow().clone();
        assert_eq!(
            kinds,
            vec![
                "step_started",
                "patch_applied",
                "step_finished",
                "step_started",
                "verification",
                "step_finished",
                "step_started",
                "step_finished",
            ],
            "every step must open and close in the stream, got {kinds:?}"
        );
        let _ = std::fs::remove_dir_all(&repo);
    }

    /// A planner that arms the run's own cancel marker on its first step:
    /// the marker must stop the loop at the next step boundary.
    struct CancellingPlanner {
        marker: PathBuf,
        armed: bool,
    }

    impl Planner for CancellingPlanner {
        fn next_action(&mut self, _session: &Session) -> Result<Action, EngineError> {
            if !self.armed {
                self.armed = true;
                let _ = std::fs::write(&self.marker, b"cancel");
            }
            Ok(Action::Verify {
                command: "exit 0".to_string(),
            })
        }
    }

    #[test]
    fn cancel_marker_stops_the_run_at_the_next_step_boundary() {
        let repo = temp_repo("cancel");
        let marker = repo.join("run.cancel");
        let mut engine = Engine::new(&repo)
            .with_max_steps(50)
            .with_cancel_file(marker);
        let mut session = Session::new();
        let mut planner = CancellingPlanner {
            marker: repo.join("run.cancel"),
            armed: false,
        };
        match engine.run(&mut session, &mut planner) {
            Err(EngineError::Cancelled { steps }) => {
                assert_eq!(steps, 1, "one step ran before the marker took effect")
            }
            other => panic!("expected Cancelled, got {other:?}"),
        }
        assert_eq!(engine.stats().steps, 1);
        let _ = std::fs::remove_dir_all(&repo);
    }

    #[test]
    fn operator_steering_applies_once_in_order_at_step_boundary() {
        use crate::agent_runs::{queue_steer, save_record, RunRecord, SteerKind};
        let repo = temp_repo("steer");
        std::fs::create_dir_all(repo.join(".ai")).unwrap();
        let record = RunRecord::new("run-steer-engine", "task", "code");
        save_record(&repo, &record).unwrap();
        queue_steer(
            &repo,
            "run-steer-engine",
            SteerKind::FollowUp,
            "prefer the smaller patch",
            Some("msg-1"),
        )
        .unwrap();
        queue_steer(
            &repo,
            "run-steer-engine",
            SteerKind::Clarification,
            "the answer is blue",
            Some("msg-2"),
        )
        .unwrap();
        let mut engine = Engine::new(&repo)
            .with_max_steps(2)
            .with_run_id("run-steer-engine")
            .with_steer_file(crate::agent_runs::steer_path(&repo, "run-steer-engine"));
        let mut session = Session::new();
        let mut planner = ScriptedPlanner {
            script: vec![Action::Done],
            index: 0,
        };
        engine.run(&mut session, &mut planner).unwrap();
        let thoughts: Vec<String> = session
            .nodes()
            .filter_map(|node| match &node.kind {
                NodeKind::Thought { text } if text.starts_with("[operator steer ") => {
                    Some(text.clone())
                }
                _ => None,
            })
            .collect();
        assert_eq!(thoughts.len(), 2, "{thoughts:?}");
        assert!(thoughts[0].contains("id=msg-1 seq=1 kind=follow_up"));
        assert!(thoughts[0].contains("prefer the smaller patch"));
        assert!(thoughts[1].contains("id=msg-2 seq=2 kind=clarification"));
        assert!(thoughts[1].contains("the answer is blue"));
        // A resumed segment over the same session/checkpoint must
        // not apply either message a second time.
        let mut resumed = Engine::new(&repo)
            .with_max_steps(2)
            .with_run_id("run-steer-engine")
            .with_steer_file(crate::agent_runs::steer_path(&repo, "run-steer-engine"));
        let mut planner = ScriptedPlanner {
            script: vec![Action::Done],
            index: 0,
        };
        resumed.run(&mut session, &mut planner).unwrap();
        let count = session
            .nodes()
            .filter(|node| matches!(&node.kind, NodeKind::Thought { text } if text.starts_with("[operator steer ")))
            .count();
        assert_eq!(count, 2);
        let _ = std::fs::remove_dir_all(&repo);
    }

    /// A planner that reports which role it acts as, for scope tests.
    struct RolePlanner {
        role: &'static str,
        script: Vec<Action>,
        index: usize,
    }

    impl Planner for RolePlanner {
        fn next_action(&mut self, _session: &Session) -> Result<Action, EngineError> {
            let action = self.script.get(self.index).cloned().unwrap_or(Action::Done);
            self.index += 1;
            Ok(action)
        }

        fn acting_role(&self) -> Option<&str> {
            Some(self.role)
        }
    }

    #[test]
    fn scope_denial_blocks_a_read_only_role_from_patching() {
        use va_core::agent_roles::RoleScope;
        let repo = temp_repo("scope-deny");
        let path = repo.join("lib.rs");
        let before = std::fs::read_to_string(&path).unwrap();
        let block = segment_blocks(&before).first().cloned().unwrap();
        let op = PatchOp::new(block.hash, "fn a() {\n    let x = 2;\n    x\n}\n");
        let mut scopes = std::collections::BTreeMap::new();
        scopes.insert("boss".to_string(), RoleScope::read_only());
        let mut engine = Engine::new(&repo)
            .with_max_steps(4)
            .with_tool_scopes(scopes);
        let mut session = Session::new();
        let mut planner = RolePlanner {
            role: "boss",
            script: vec![Action::Patch {
                path: PathBuf::from("lib.rs"),
                op,
            }],
            index: 0,
        };
        match engine.run(&mut session, &mut planner) {
            Err(EngineError::ScopeDenied { role, tool, .. }) => {
                assert_eq!(role, "boss");
                assert_eq!(tool, "patch");
            }
            other => panic!("expected ScopeDenied, got {other:?}"),
        }
        assert_eq!(
            std::fs::read_to_string(&path).unwrap(),
            before,
            "a denied patch must not touch the file"
        );
        let _ = std::fs::remove_dir_all(&repo);
    }

    #[test]
    fn scope_allows_a_role_within_its_scope() {
        use va_core::agent_roles::RoleScope;
        let repo = temp_repo("scope-allow");
        let path = repo.join("lib.rs");
        let before = std::fs::read_to_string(&path).unwrap();
        let block = segment_blocks(&before).first().cloned().unwrap();
        let op = PatchOp::new(block.hash, "fn a() {\n    let x = 2;\n    x\n}\n");
        let mut scopes = std::collections::BTreeMap::new();
        scopes.insert("code".to_string(), RoleScope::new(true, false));
        let mut engine = Engine::new(&repo)
            .with_max_steps(4)
            .with_tool_scopes(scopes);
        let mut session = Session::new();
        let mut planner = RolePlanner {
            role: "code",
            script: vec![
                Action::Patch {
                    path: PathBuf::from("lib.rs"),
                    op,
                },
                Action::Done,
            ],
            index: 0,
        };
        assert!(engine.run(&mut session, &mut planner).is_ok());
        assert_ne!(std::fs::read_to_string(&path).unwrap(), before);
        let _ = std::fs::remove_dir_all(&repo);
    }

    #[test]
    fn debug_verify_false_refuses_write_run_before_planner() {
        use va_core::agent_roles::RoleScope;
        // ADR-627: the terminal gate is Debug's verification, so a
        // write-mode run whose debug scope states verify=false can
        // never finish ok. It must refuse before the planner (and
        // therefore before any model spend or patch), naming the
        // fix, instead of dying at the gate after the whole run.
        let repo = temp_repo("scope-debug-verify");
        let path = repo.join("lib.rs");
        let before = std::fs::read_to_string(&path).unwrap();
        let block = segment_blocks(&before).first().cloned().unwrap();
        let op = PatchOp::new(block.hash, "fn a() {\n    let x = 2;\n    x\n}\n");
        let mut scopes = std::collections::BTreeMap::new();
        scopes.insert("code".to_string(), RoleScope::new(true, false));
        scopes.insert("debug".to_string(), RoleScope::new(true, false));
        let mut engine = Engine::new(&repo)
            .with_max_steps(4)
            .with_tool_scopes(scopes.clone());
        let mut session = Session::new();
        let mut planner = RolePlanner {
            role: "code",
            script: vec![
                Action::Patch {
                    path: PathBuf::from("lib.rs"),
                    op,
                },
                Action::Done,
            ],
            index: 0,
        };
        match engine.run(&mut session, &mut planner) {
            Err(EngineError::ScopeDenied { role, tool, reason }) => {
                assert_eq!(role, "debug");
                assert_eq!(tool, "verify");
                assert!(
                    reason.contains("verify=false") && reason.contains("terminal gate"),
                    "reason must name the restriction and the gate: {reason}"
                );
            }
            other => panic!("expected ScopeDenied before planning, got {other:?}"),
        }
        assert_eq!(planner.index, 0, "planner must never be called");
        assert_eq!(
            std::fs::read_to_string(&path).unwrap(),
            before,
            "a refused run must not touch the file"
        );
        // Chat mode never reaches the terminal gate, so the same
        // scope map must not refuse a read-only run.
        let mut chat_engine = Engine::new(&repo)
            .with_max_steps(4)
            .with_profile(ExecutionMode::Chat, LanguageLens::Rust)
            .with_tool_scopes(scopes);
        let mut chat_session = Session::new();
        let mut chat_planner = RolePlanner {
            role: "chat",
            script: vec![Action::Done],
            index: 0,
        };
        assert!(
            chat_engine
                .run(&mut chat_session, &mut chat_planner)
                .is_ok(),
            "chat mode must survive a debug verify=false scope"
        );
        let _ = std::fs::remove_dir_all(&repo);
    }

    #[test]
    fn patch_paths_cannot_escape_via_drive_prefix_or_ads() {
        let repo = temp_repo("escape");
        let mut engine = Engine::new(&repo).with_max_steps(4);
        let mut session = Session::new();
        for evil in ["C:escape.rs", "lib.rs:stream", "../outside.rs"] {
            let mut planner = ScriptedPlanner {
                script: vec![Action::Patch {
                    path: PathBuf::from(evil),
                    op: PatchOp::new(0xDEAD, "x".to_string()),
                }],
                index: 0,
            };
            let result = engine.run(&mut session, &mut planner);
            assert!(
                matches!(result, Err(EngineError::Io(_))),
                "{evil} must be rejected, got {result:?}"
            );
        }
        let _ = std::fs::remove_dir_all(&repo);
    }

    /// A scripted planner accepting every breaker round and
    /// recording checkpoint restores (ADR-139).
    struct CheckpointPlanner {
        script: Vec<Action>,
        index: usize,
        restored: Vec<PathBuf>,
    }

    impl Planner for CheckpointPlanner {
        fn next_action(&mut self, _session: &Session) -> Result<Action, EngineError> {
            let action = self.script.get(self.index).cloned().unwrap_or(Action::Done);
            self.index += 1;
            Ok(action)
        }

        fn on_failure(&mut self, _failure: &StepFailure, _session: &Session) -> bool {
            true
        }

        fn on_stagnation_escalation(
            &mut self,
            _failure: &StepFailure,
            _attempts: u32,
            _session: &Session,
        ) -> bool {
            true
        }

        fn on_gate_pressure_escalation(
            &mut self,
            _failure: &StepFailure,
            _consecutive: u32,
            _session: &Session,
        ) -> bool {
            true
        }

        fn on_slice_checkpoint_restored(
            &mut self,
            _failure: &StepFailure,
            restored: &[PathBuf],
            _session: &Session,
        ) {
            self.restored = restored.to_vec();
        }
    }

    #[test]
    fn escalation_restores_slice_checkpoint_files_and_transcript() {
        // ADR-139: three identical gate failures after a
        // poisoned rewrite — the accepted escalation restores
        // the file to slice-start and truncates the
        // transcript to the checkpoint head, together, so
        // the escalated model re-dispatches clean.
        let repo = temp_repo("checkpoint-restore");
        let before = "fn a() {\n    let x = 1;\n    x\n}\n";
        let poisoned = "fn a() {\n    let x = 999;\n    x\n}\n";
        std::fs::write(repo.join("lib.rs"), before).unwrap();
        let mut engine = Engine::new(&repo).with_max_steps(10);
        let mut session = Session::new();
        session.push(NodeKind::Thought {
            text: "task".to_string(),
        });
        session.commit().unwrap();
        let checkpoint_head = session.head().unwrap();
        let verify = || Action::Verify {
            command: "exit 1".to_string(),
        };
        let mut planner = CheckpointPlanner {
            script: vec![
                Action::Rewrite {
                    path: PathBuf::from("lib.rs"),
                    content: poisoned.to_string(),
                    expected_file_hash: crate::patcher::hash_file(before),
                },
                verify(),
                verify(),
                verify(),
                Action::Done,
            ],
            index: 0,
            restored: Vec::new(),
        };
        engine.run(&mut session, &mut planner).unwrap();
        assert_eq!(
            std::fs::read_to_string(repo.join("lib.rs")).unwrap(),
            before,
            "the poisoned rewrite is restored away"
        );
        assert_eq!(planner.restored, vec![PathBuf::from("lib.rs")]);
        assert_eq!(engine.stats().checkpoint_restores, 1);
        let path = session.current_path().unwrap();
        assert_eq!(path.first(), Some(&checkpoint_head));
        assert!(
            !path.iter().any(|id| matches!(
                session.get(*id).map(|n| &n.kind),
                Some(NodeKind::Patch { .. })
            )),
            "the poisoned patch node left the current transcript: {path:?}"
        );
        assert!(
            path.iter().any(|id| matches!(
                session.get(*id).map(|n| &n.kind),
                Some(NodeKind::Observation { text }) if text.contains("slice checkpoint restored")
            )),
            "the restore observation carries the failure forward"
        );
        let _ = std::fs::remove_dir_all(&repo);
    }

    #[test]
    fn incomplete_checkpoint_restore_is_refused_whole() {
        // ADR-139 fail-closed: a secret-looking file in the
        // window withholds its before-image, so the restore
        // is refused whole — the escalation proceeds on the
        // current state, never a partial restore.
        let repo = temp_repo("checkpoint-incomplete");
        let before = "TOKEN=old\n";
        let after = "TOKEN=new\n";
        std::fs::write(repo.join(".env"), before).unwrap();
        let mut engine = Engine::new(&repo).with_max_steps(10);
        let mut session = Session::new();
        session.push(NodeKind::Thought {
            text: "task".to_string(),
        });
        session.commit().unwrap();
        let verify = || Action::Verify {
            command: "exit 1".to_string(),
        };
        let mut planner = CheckpointPlanner {
            script: vec![
                Action::Rewrite {
                    path: PathBuf::from(".env"),
                    content: after.to_string(),
                    expected_file_hash: crate::patcher::hash_file(before),
                },
                verify(),
                verify(),
                verify(),
                Action::Done,
            ],
            index: 0,
            restored: Vec::new(),
        };
        engine.run(&mut session, &mut planner).unwrap();
        assert_eq!(
            std::fs::read_to_string(repo.join(".env")).unwrap(),
            after,
            "a refused restore touches nothing"
        );
        assert!(planner.restored.is_empty());
        assert_eq!(engine.stats().checkpoint_restores, 0);
        let _ = std::fs::remove_dir_all(&repo);
    }

    #[test]
    fn gate_pressure_escalation_also_restores_checkpoint() {
        // ADR-139 + ADR-135: distinct failures cycling to
        // the gate-pressure escalation restore the same way
        // — whack-a-mole repairs are poison too.
        let repo = temp_repo("checkpoint-gate-pressure");
        let before = "fn a() {\n    let x = 1;\n    x\n}\n";
        let poisoned = "fn a() {\n    let x = 999;\n    x\n}\n";
        std::fs::write(repo.join("lib.rs"), before).unwrap();
        let mut engine = Engine::new(&repo).with_max_steps(10);
        let mut session = Session::new();
        session.push(NodeKind::Thought {
            text: "task".to_string(),
        });
        session.commit().unwrap();
        let mut planner = CheckpointPlanner {
            script: vec![
                Action::Rewrite {
                    path: PathBuf::from("lib.rs"),
                    content: poisoned.to_string(),
                    expected_file_hash: crate::patcher::hash_file(before),
                },
                Action::Verify {
                    command: "exit 1".to_string(),
                },
                Action::Verify {
                    command: "exit 2".to_string(),
                },
                Action::Verify {
                    command: "exit 3".to_string(),
                },
                Action::Done,
            ],
            index: 0,
            restored: Vec::new(),
        };
        engine.run(&mut session, &mut planner).unwrap();
        assert_eq!(
            std::fs::read_to_string(repo.join("lib.rs")).unwrap(),
            before
        );
        assert_eq!(engine.stats().checkpoint_restores, 1);
        assert_eq!(engine.stats().gate_pressure_escalations, 1);
        let _ = std::fs::remove_dir_all(&repo);
    }
}
