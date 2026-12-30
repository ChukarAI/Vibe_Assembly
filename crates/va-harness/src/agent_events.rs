//! Agent run events: the incremental JSONL stream a run emits (ADR-024).
//!
//! One event is one JSON object on one line:
//! `{"run_id": "...", "step": 3, "at_ms": 1234, "type": "step_finished", ...}`
//! `at_ms` is milliseconds since the run started; `step` is the engine
//! step the event belongs to (0 for run-level events). The CLI prints
//! these live with `agent run --stream-jsonl`; the MCP run tool can emit
//! them as `notifications/message` while the run executes; every event is
//! also appended to the run's `.ai/agent_runs/<id>.events.jsonl` log, so
//! `agent logs <id>` can replay them after the fact.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::engine::{BudgetKind, NextAction, StopReason};
use crate::failure::FailureCategory;
use crate::session::Session;

fn default_edit_tier() -> String {
    "exact_hash".to_string()
}

/// One event in a run's stream.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AgentEvent {
    pub run_id: String,
    pub step: u32,
    pub at_ms: u64,
    #[serde(flatten)]
    pub kind: AgentEventKind,
}

impl AgentEvent {
    pub fn new(run_id: impl Into<String>, step: u32, at_ms: u64, kind: AgentEventKind) -> Self {
        Self {
            run_id: run_id.into(),
            step,
            at_ms,
            kind,
        }
    }

    /// The event as one JSONL line (no trailing newline).
    pub fn to_json_line(&self) -> String {
        serde_json::to_string(self).unwrap_or_default()
    }
}

/// The exact `ScopeDenied` reason the engine stamps when a
/// write-mode run is refused up front because the debug role's
/// scope states verify=false (ADR-627): the terminal gate
/// verification runs as debug, so the run could never finish
/// ok. One constant for the writer (engine) and the log
/// coherence judge (agent_runs), so the two cannot drift.
pub const DEBUG_VERIFY_FALSE_REASON: &str = "role `debug` has verify=false in its tool scope (no shell commands), but the terminal gate verification runs as debug, so this write-mode run can never finish ok; set debug tools.verify=true in .ai/agent_roles.json (or remove the restriction) and retry — nothing ran";

/// The payload of one event. `type` is the discriminant, serialized
/// snake_case alongside the event envelope.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum AgentEventKind {
    RunStarted {
        task: String,
        mode: String,
        models: BTreeMap<String, String>,
        max_steps: u32,
        max_cost_micros: u64,
        run_timeout_ms: u64,
    },
    RunResumed {
        from_step: u32,
        reason: String,
    },
    /// A stale `running` record was recovered without manual
    /// state edits (ADR-103): the recorded owner process is
    /// provably dead (pid gone, or pid reused by a process with
    /// a different start time), so resume/cancel proceeded
    /// immediately instead of waiting out the heartbeat window.
    /// `detail` names the evidence; `previous_owner_pid` is the
    /// dead owner when known.
    StaleRunRecovered {
        previous_owner_pid: Option<u32>,
        detail: String,
    },
    CostEstimate {
        estimated_cost_micros: Option<u64>,
        basis: String,
    },
    StepStarted {
        action: String,
        role: Option<String>,
    },
    StepFinished {
        action: String,
        verified: bool,
        judge: Option<String>,
        /// The gate command whose pass this step ended on
        /// (ADR-143): a terminal verify step, or the evidence
        /// command an accepted `Done` certified. Absent when
        /// the step ended on no gate pass, and in old logs.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        gate_command: Option<String>,
        /// The tree hash that gate pass certifies (ADR-142),
        /// carried here so the slice receipt (ADR-143) binds
        /// the step to its evidence. Absent as above.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        gate_tree: Option<String>,
    },
    /// One slice's structured receipt (ADR-143), emitted by
    /// the run layer immediately after the step it receipts —
    /// or, for a slice the run died inside, immediately before
    /// the terminal event. Models, calls, prompt bytes,
    /// latency, gate evidence tree, outcome, quota/rate-limit
    /// signals, and cost stated measured/partial/unknown
    /// (unknown is never $0). Logs written before ADR-143 have
    /// no receipts; summaries derive cost honesty from the
    /// ModelCall/Completion events instead and say so.
    SliceReceipt {
        receipt: crate::receipt::SliceReceipt,
    },
    PatchApplied {
        path: String,
        bytes_before: usize,
        bytes_after: usize,
        /// Which edit tier resolved the patch (ADR-088):
        /// `exact_hash`, `exact_anchor`, `exact_signature`,
        /// `typographic`, `trailing_whitespace`, or `rewrite`.
        /// A fallback application is never silent. Old event
        /// logs without the field read as `exact_hash`.
        #[serde(default = "default_edit_tier")]
        edit_tier: String,
    },
    Verification {
        command: String,
        passed: bool,
        /// Failing tests the gate baseline excluded to reach a
        /// pass (ADR-118). Empty on an outright pass or a real
        /// failure; absent in old logs.
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        excluded_baseline_failures: Vec<String>,
        /// Wall-clock milliseconds the gate command ran
        /// (ADR-623), from the sandbox result. Absent in
        /// old logs: unknown, never zero-filled.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        duration_ms: Option<u64>,
    },
    /// The gate baseline decision for this segment (ADR-118),
    /// emitted once before the first patch: `source` is
    /// `captured` (the canonical gate ran on the untouched
    /// workspace), `cache` (fingerprint-matching reuse),
    /// `config` (`limits.known_failing_tests` reused), `off`
    /// (`limits.baseline: "off"`), `resumed` (the first
    /// segment's recorded baseline), or `skipped` (with the
    /// reason in `detail`). Never silent: every agent-run
    /// segment states which and why, what it cost
    /// (`duration_ms` this segment; the original capture cost
    /// rides in `detail` on reuse), and which pre-existing
    /// failures are excluded from gate verdicts.
    GateBaseline {
        source: String,
        commands: Vec<String>,
        failing_tests: Vec<String>,
        /// ADR-158 per-test failure fingerprints, carried so a
        /// resumed segment keeps identical-failure exclusion.
        #[serde(default, skip_serializing_if = "std::collections::BTreeMap::is_empty")]
        failing_test_fingerprints: std::collections::BTreeMap<String, String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        check_signature: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        test_signature: Option<String>,
        duration_ms: u64,
        #[serde(default, skip_serializing_if = "String::is_empty")]
        fingerprint: String,
        detail: String,
    },
    /// Baseline failing tests stopped failing (ADR-118): a
    /// full canonical test gate no longer reports them, so
    /// the change fixed, removed, or renamed them. Noted,
    /// never an error; emitted once per newly-fixed set.
    GateBaselineUpdate {
        fixed_tests: Vec<String>,
        detail: String,
    },
    Completion {
        role: String,
        model: String,
        cost_micros: u64,
        total_cost_micros: u64,
        role_total_cost_micros: u64,
    },
    /// One wire attempt to a model (ADR-111): every attempt that
    /// was actually sent — first try, transport retry, fallback
    /// candidate — with the prompt bytes it carried, the
    /// completion bytes that came back (0 on failure), and its
    /// measured wall latency. Emitted whether or not the Router
    /// reported cost telemetry (unlike `Completion`), so run
    /// summaries can state calls / prompt bytes / per-role
    /// latency from the log alone, including for a segment that
    /// died before its terminal record write. Logs written
    /// before ADR-111 have no such events; summaries read that
    /// as unknown, never as zero calls.
    ModelCall {
        /// Per-wire-attempt identity (ADR-624), reserved
        /// before the send and never reused across
        /// retries, fallbacks, resumes, or continuations.
        /// Absent in old logs.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        call_id: Option<String>,
        role: String,
        model: String,
        system_bytes: u64,
        user_bytes: u64,
        completion_bytes: u64,
        latency_ms: u64,
        succeeded: bool,
    },
    /// A role's primary model failed with a rate-limit / unreachable /
    /// 5xx-class or per-model 4xx error (ADR-199), was dropped at
    /// pre-flight because this Router does not advertise it while a
    /// later candidate is advertised (ADR-199), or repeated a
    /// provably-false missing-context
    /// abort after its re-prompt, a refusal loop (ADR-044) — and the
    /// run switched to the next model in the role's fallback chain.
    /// The run continues with the new model for the rest of the run
    /// (sticky per role); the chain is exhausted only when no
    /// candidate is left, which fails the run. `reason` names which
    /// failure walked the chain.
    FallbackUsed {
        role: String,
        failed_model: String,
        reason: String,
        next_model: String,
    },
    /// Measured spend reached 80% of the run-wide cost cap, so a
    /// code/debug role was switched to a cheaper configured
    /// fallback for the remaining steps (ADR-064). Distinct from
    /// `FallbackUsed`: nothing failed — the budget fired. `basis`
    /// says how "cheaper" was decided: `pricing` (Router-advertised
    /// prices proved the target cheaper than the current model) or
    /// `chain_order` (pricing unknown; the last fallback was taken
    /// on the assumption the chain is ordered dear-to-cheap, which
    /// is assumed, not proven). Sticky for the rest of the segment,
    /// at most once per role per segment; boss/judge/chat/agent are
    /// never downgraded.
    BudgetDowngrade {
        role: String,
        from_model: String,
        to_model: String,
        spent_micros: u64,
        cap_micros: u64,
        basis: String,
    },
    /// The debug-loop stagnation breaker fired (ADR-117): the same
    /// normalized verification failure repeated, so the next Debug
    /// round is deliberately not a repeat of the last one.
    /// `action` is `strategy_change` (second identical failure:
    /// exact span + block, previous patch shape forbidden),
    /// `model_escalation` (third: the debug role advanced along
    /// its fallback chain, paired with a `FallbackUsed` event),
    /// `gate_pressure_escalation` (ADR-135), or
    /// `deterministic_rejection_model_escalation` /
    /// `deterministic_rejection_repeat_no_candidate` (ADR-176:
    /// the same deterministic completion-review item rejected
    /// again; the code role advanced when a candidate existed).
    /// `signature` is the normalized failure core both rounds
    /// share (the criterion key for ADR-176). A fourth identical
    /// failure stops the run with a structured stagnation
    /// diagnosis instead of looping.
    StagnationBreak {
        attempts: u32,
        action: String,
        signature: String,
    },
    /// The per-slice checkpoint restore (ADR-139) at an
    /// accepted escalation: `restored` true means every file
    /// written in the unverified window returned to its
    /// slice-start content and the transcript truncated to
    /// the checkpoint head before the escalated model
    /// re-dispatched; false means the restore was refused
    /// whole (incomplete checkpoint, or the planner's own
    /// rollback contract) and `detail` says why — the
    /// escalation proceeded on the current state.
    SliceCheckpointRestored {
        files: Vec<String>,
        restored: bool,
        detail: String,
    },
    /// A role's JSON reply failed to parse, so the run re-prompted the
    /// same role once with the raw output and asked for the corrected
    /// JSON only. `attempt` is always 1 today: exactly one repair per
    /// step, then the run aborts as before. `succeeded` says whether
    /// the repair output parsed; `detail` classifies the original
    /// failure (see `parse_failure_kind` in `live_planner`).
    JsonRepair {
        role: String,
        attempt: u32,
        succeeded: bool,
        detail: String,
    },
    /// A code/debug reply was cut off mid-JSON — a giant patch whose
    /// braces/brackets never closed (ADR-069) — so the run
    /// re-prompted the same role once demanding a smaller reply: one
    /// file, a replacement of at most ~120 lines, no rewrite.
    /// `attempt` is always 1 today: exactly one recovery per
    /// `complete_json` call, then the run aborts as before.
    /// `succeeded` says whether the recovery output parsed; `detail`
    /// names the truncation evidence (size and unclosed structure).
    /// A distinct kind from `JsonRepair` on purpose: the JSON was
    /// not merely malformed, it never finished arriving, and asking
    /// for the same giant output corrected would truncate again —
    /// the log should say which recovery ran.
    TruncationRecovery {
        role: String,
        attempt: u32,
        succeeded: bool,
        detail: String,
    },
    /// A role's JSON reply parsed but carried no action — no patches,
    /// no rewrite, and done was not true — so the run re-prompted the
    /// same role once and asked for patches, done:true, or an explicit
    /// abort reason. `attempt` is always 1 today: exactly one
    /// re-prompt per step, then the run aborts as before. `succeeded`
    /// says whether the re-prompt reply carried an action; `detail`
    /// names what the empty reply contained (see `empty_action_detail`
    /// in `live_planner`). A distinct kind from `JsonRepair` on
    /// purpose: the JSON was fine, the action was missing, and the log
    /// should say so (ADR-030).
    EmptyAction {
        role: String,
        attempt: u32,
        succeeded: bool,
        detail: String,
    },
    /// A code/debug reply explicitly aborted claiming the
    /// task/ticket context was missing from the prompt, while the
    /// harness had provably inlined the full task text in the TASK
    /// section — so the run re-prompted the same role once, stating
    /// the TASK section is inlined above (ADR-041). `attempt` is
    /// always 1 today: exactly one re-prompt per candidate model
    /// (ADR-044) — a repeat of the claim after it walks the role's
    /// fallback chain, and only when no candidate remains is the
    /// abort respected as before. `succeeded` says whether the
    /// re-prompt reply let the run proceed (patches or done:true);
    /// `detail` carries the abort claim, truncated. A distinct kind
    /// from `EmptyAction` on purpose: the reply carried a decisive
    /// action — an abort — whose stated reason was provably false,
    /// and the log should say so.
    AbortReprompt {
        role: String,
        attempt: u32,
        succeeded: bool,
        detail: String,
    },
    /// The consecutive format-failure budget fired (ADR-083): the
    /// third format failure in one step — unparseable/truncated
    /// replies, empty actions, malformed reads counted across the
    /// repair/recovery one-shots — with no usable envelope in
    /// between, so the run stopped instead of placing another
    /// recovery call. `failures` is the streak that fired (the
    /// cap); `detail` names the last failure. A distinct kind from
    /// the one-shot events on purpose: those record a recovery
    /// attempt, this records the budget refusing another one.
    FormatBudgetExhausted {
        role: String,
        failures: u32,
        detail: String,
    },
    /// One deterministic input repair on a live model envelope
    /// (ADR-084): a stringified JSON object/array parsed, a
    /// numeric string coerced to a number, or a boolean string
    /// coerced to a bool, before schema interpretation. `field`
    /// is the field path (`done`, `patches[0]`, `$` for a
    /// stringified root); `coercion` names the rule. One event
    /// per repair, so the log says exactly what the harness
    /// changed about the reply it accepted.
    InputRepair {
        role: String,
        field: String,
        coercion: String,
    },
    /// A live reply carried data outside its one envelope
    /// (ADR-092): strict parsing failed on the extra data
    /// (leading prose, markdown fences, a trailing bare
    /// `{"done":true}` marker) and exactly one action-bearing
    /// candidate passed repair + strict decoding, so it was
    /// extracted deterministically instead of spending a
    /// JSON-repair call. `discarded_bytes` counts everything
    /// outside the retained envelope; `detail` says where it
    /// sat. Ambiguous replies (two action-bearing envelopes)
    /// never produce this event — they keep the repair path.
    JsonExtraction {
        role: String,
        discarded_bytes: usize,
        detail: String,
    },
    /// A live model envelope was rejected for an unknown field
    /// (ADR-085): strict exact-key decoding names the offending
    /// field path and the denial hint states the sanctioned next
    /// move (re-emit with only known fields). Emitted for the
    /// first rejection (which earns one denial re-prompt) and
    /// for a repeat (which stops the step as
    /// `envelope_rejected`). Recorded run JSON never produces
    /// this event: strictness is live-envelope only.
    EnvelopeRejected {
        role: String,
        field: String,
        detail: String,
    },
    /// The Boss named a recipe for this step (ADR-086): its body
    /// attaches to this step's coder slice only. The catalog
    /// (name+description lines) is Boss-prompt only and never
    /// reaches the coder; no recipe chosen emits no event and
    /// the coder prompt carries no recipe text.
    /// The per-step transport-retry wall-clock budget fired
    /// (ADR-091): same-model retries and fallback candidates
    /// together spent `budget_ms` in this step without an
    /// answer, so the run stopped instead of placing another
    /// attempt. `spent_ms` is the measured retry/fallback wait;
    /// `detail` names the models tried and the last failure.
    /// A successful first attempt is never charged; a failed
    /// first attempt with a chain behind it counts its fair
    /// share (wave 82), and a single-candidate first attempt
    /// keeps its full call timeout.
    TransportRetryBudgetExhausted {
        role: String,
        budget_ms: u64,
        spent_ms: u64,
        detail: String,
    },
    /// ADR-175: a completion's connect was refused by a local
    /// endpoint (the gateway-restart window), so the planner
    /// waits inside the existing per-step transport budget for
    /// the endpoint to accept connections again instead of
    /// aborting in milliseconds with the budget unspent. Emitted
    /// when the wait starts (`detail` states the bound) and
    /// again when it ends (`detail` states recovered or still
    /// refusing, with the measured wait); `wait_ms` is the
    /// allowance on the first event and the measured wait on
    /// the second. The probes are bare TCP connects: no prompt
    /// bytes, no model call, no cost. The wait is charged to
    /// the step's transport budget exactly like a retry
    /// attempt, so it can never extend the step past
    /// `budget_ms` of transport waiting.
    ConnectionRefusedWait {
        role: String,
        model: String,
        endpoint: String,
        wait_ms: u64,
        budget_ms: u64,
        spent_ms: u64,
        detail: String,
    },
    /// The pre-send context-budget assertion refused one candidate
    /// (ADR-138): the estimated prompt tokens plus the resolved
    /// output cap exceeded the served window the Router stated for
    /// `model`, so the completion was NOT sent to it — a provider
    /// silently truncating the prompt is the catastrophic failure
    /// this prevents (Aider: 71.4% -> 51.9% at 2k context). The
    /// chain then tries the next candidate (named in `detail`);
    /// when every candidate is refused the run stops with
    /// `context_budget_exceeded`. The skip is per call, not sticky:
    /// a later, smaller prompt may use this model again, and no
    /// prompt bytes or call are counted for a completion never
    /// sent. `estimated_prompt_tokens` is the harness estimate
    /// (prompt bytes / 4 + per-message overhead), stated as an
    /// estimate, never a tokenizer count.
    ContextBudgetExceeded {
        role: String,
        model: String,
        prompt_bytes: u64,
        estimated_prompt_tokens: u64,
        output_cap_tokens: u32,
        window_tokens: u64,
        detail: String,
    },
    /// The Router stated no served context window for this
    /// role/model, so the ADR-138 assertion could not run and the
    /// completion was sent unchecked. Stated once per role/model
    /// per segment, never guessed from the model name: an unknown
    /// window is unknown, and the log says so instead of implying
    /// the call was verified to fit.
    ContextWindowUnknown {
        role: String,
        model: String,
        detail: String,
    },
    /// A reply carried no valid action/envelope at all (ADR-140):
    /// empty content, reasoning only (think block or a wire
    /// reasoning field with no final content), prose with no
    /// envelope object, an empty Boss plan, or a repeated empty
    /// code action. This is a protocol error, not a slice result:
    /// the harness re-prompts deterministically with the exact
    /// required shape (bounded per model), then escalates to the
    /// next candidate; only a chain-wide repeat stops the run as
    /// `protocol_termination`. `shape` names which form arrived;
    /// `attempt` is the protocol reply count for the answering
    /// model in this call (1 = first); `detail` states the fix
    /// the re-prompt demanded. One event per protocol reply, so
    /// early surrender is countable from the log alone.
    ProtocolTermination {
        role: String,
        shape: String,
        attempt: u32,
        detail: String,
    },
    RecipeAttached {
        name: String,
        source: String,
    },
    /// One accepted Boss plan's resolved slice spec (ADR-147):
    /// the explicit success check the gate will run, the
    /// retry/escalation policy in force, and the wire (ADR-141)
    /// and termination (ADR-140) contract references the
    /// harness stamped. Emitted for every accepted non-done
    /// plan, declared or defaulted (`declared` says which), so
    /// a slice's terms are auditable from the log alone. Old
    /// logs have no such events.
    SliceSpecDeclared {
        success_check: String,
        success_declared: bool,
        retry: String,
        declared: bool,
        wire_ref: String,
        termination_ref: String,
    },
    /// A run-meter line was shown in a decision prompt
    /// (ADR-148): `surface` is `boss_replan` (tokens/calls/
    /// elapsed/remaining budget for the planning decision),
    /// `escalation` (the same line in an ADR-117/135
    /// escalation round), or `coder_permission` (remaining
    /// budget only, phrased as permission — never spend or
    /// elapsed). The snapshot fields are exactly what the
    /// line rendered, so what the model was told is auditable
    /// from the log alone. Old logs have no such events.
    MeterShown {
        surface: String,
        calls: u64,
        prompt_bytes: u64,
        completion_bytes: u64,
        elapsed_ms: u64,
        spent_micros: u64,
        cost_cap_micros: u64,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        deadline_remaining_ms: Option<u64>,
    },
    /// An atomic multi-file step moved (ADR-098): `phase` is
    /// `declared` (Boss declaration justified, caps raised for
    /// this step only), `remainder_pending` (a partial edit is
    /// expected progress; the engine proceeds to the declared
    /// remainder instead of debug-repairing a known-incomplete
    /// state), `debug_round` (gate failed after the full set
    /// was attempted; one debug round over the whole set), or
    /// `rolled_back` (that debug round also failed the gate;
    /// every atomic file was restored to its pre-step
    /// snapshot). `files` is the declared set; `detail` names
    /// the pending/restored files or the failure.
    AtomicStep {
        symbol: String,
        phase: String,
        files: Vec<String>,
        detail: String,
    },
    /// A parallel independent step moved (ADR-119): `phase` is
    /// `declared` (graph verified disjoint targets), `serial`
    /// (Boss marked parallel but the graph refused; ordinary
    /// serial step), `completed` (batch drained into the gate),
    /// or `partial_failure` (one group failed; other groups'
    /// patches were kept and queued first). `groups` names the
    /// per-file groups; `detail` states the evidence or failure.
    ParallelStep {
        phase: String,
        groups: Vec<Vec<String>>,
        detail: String,
    },
    /// Dependency-edge source for Boss slicing (ADR-082): whether
    /// rust-analyzer resolved edges were used, served from the
    /// fingerprint cache, or text edges carried the plan because
    /// rust-analyzer was absent/failed/timed out. `note` states why.
    GraphSource {
        source: String,
        note: String,
    },
    /// Graph test selection decided one gate pass (ADR-099):
    /// `selected` of `total` known tests run first because the
    /// graph connects them to the changed files, or selection
    /// was uncertain / opted out and the full suite carries
    /// the gate alone. `reason` states which, never silent.
    /// The full suite still runs before completion review.
    TestSelection {
        selected: usize,
        total: usize,
        reason: String,
    },
    /// A code/debug reply asked to read a file but named none — the
    /// `read` object's `file` was missing, empty, or whitespace
    /// only — so the run re-prompted the same role once, stating a
    /// read must name a non-empty file (ADR-051). `attempt` is
    /// always 1 today: exactly one re-prompt per step, then a
    /// second malformed read aborts as before. `succeeded` says
    /// whether the re-prompt reply itself carried patches, a
    /// rewrite, done:true, or a well-formed read; `detail` names
    /// what the malformed reply carried (see
    /// `malformed_read_detail` in `live_planner`). A distinct kind
    /// from `EmptyAction`/`CodeRead` on purpose: the JSON was fine
    /// and an action was attempted — a read — but it named no
    /// file, no read round was spent, and the log should say so.
    MalformedRead {
        role: String,
        attempt: u32,
        succeeded: bool,
        detail: String,
    },
    /// A code/debug reply asked to read a file (or one block of it)
    /// instead of patching (ADR-037): the harness inlined the
    /// requested content and re-prompted the same role. `round` is
    /// the 1-based read round for the answering model within the
    /// step (at most 4 per model, ADR-046/048 — it restarts when a
    /// fallback model takes over); `block_hash` is the requested
    /// short hash when the model asked for one block, `None` for a
    /// whole-file read. A distinct kind
    /// from `JsonRepair`/`EmptyAction` on purpose: the JSON was fine
    /// and an action was present — a read request — and the log
    /// should say so.
    CodeRead {
        role: String,
        round: u32,
        file: String,
        block_hash: Option<String>,
        /// ADR-102: the same content was already inlined in this
        /// orientation session, so the answer came from cache and
        /// no orientation budget was charged. Absent in old logs.
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        duplicate: bool,
    },
    /// A Boss/code reply asked the live graph instead of
    /// reading a file to orient (ADR-096). `round` is the
    /// 1-based graph-query count for the answering model in
    /// the step; it spends half a read round of orientation
    /// budget. `generation`/`answer_bytes` state which graph
    /// answered and what the answer cost in prompt bytes.
    GraphQuery {
        role: String,
        round: u32,
        kind: String,
        target: String,
        depth: u32,
        generation: u64,
        answer_bytes: usize,
        /// ADR-102: identical (or shallower) repeat of a query
        /// already answered in this orientation session — served
        /// from cache, no budget charged. Absent in old logs.
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        duplicate: bool,
    },
    /// ADR-146: the Boss dispatched the search-only Finder
    /// instead of planning, because the graph could not answer a
    /// textual/conceptual location question. `candidates` is the
    /// deterministic sweep's yield (0 = no model call was made);
    /// `verified`/`dropped` state how many claimed locations
    /// survived deterministic verification against the workspace
    /// and how many were dropped as invented, escaping, or
    /// term-free. `detail` names the outcome when nothing was
    /// verified (no candidates, external role, malformed reply,
    /// transport failure). Absent in old logs.
    FinderDispatch {
        question: String,
        terms: Vec<String>,
        candidates: usize,
        verified: usize,
        dropped: usize,
        #[serde(default, skip_serializing_if = "String::is_empty")]
        detail: String,
    },
    /// The Boss completion review judged the run before `Done` was
    /// accepted (ADR-050): after the canonical check/test gate
    /// passed, the Boss was asked whether the TASK's stated
    /// requirements are actually present in the workspace — the
    /// gate proves compilation, not completion. `attempt` is the
    /// 1-based review number within the run segment; `complete`
    /// says whether the review accepted `Done`; `missing_count` is
    /// how many missing items a rejecting review named (0 on an
    /// accept, and on a review call that failed outright); `detail`
    /// carries the missing items joined, or the failure, capped.
    /// A distinct kind from the recovery re-prompts on purpose: this
    /// is a judgment on the whole task, not a repair of one reply.
    CompletionReview {
        attempt: u32,
        complete: bool,
        missing_count: u32,
        detail: String,
    },
    /// ADR-106: the coder kept orienting after the slice already
    /// showed the task-relevant blocks of a large file, so the
    /// harness denied further orientation and forced
    /// patch/done/abort with the shown-blocks summary. `detail`
    /// names the limit spent and what was shown.
    OrientationForced {
        role: String,
        model: String,
        detail: String,
    },
    /// ADR-106: deadline-aware call sizing acted — a faster
    /// observed fallback was preferred, the slice was shrunk, or
    /// a call that could not finish inside the reserve was not
    /// started. `detail` states remaining time and the observed
    /// latencies the decision used.
    DeadlineSizing {
        role: String,
        detail: String,
    },
    CostExceeded {
        role: Option<String>,
        spent_micros: u64,
        cap_micros: u64,
        scope: String,
    },
    ScopeDenied {
        role: String,
        tool: String,
        reason: String,
    },
    CancelRequested,
    /// The deadline reserve tripped (ADR-036): the run stopped before
    /// starting new model work because less than one per-call
    /// completion timeout remained. `remaining_ms` is how much time
    /// was left when it tripped; the envelope's `step` is the
    /// completed step count.
    DeadlineWarning {
        remaining_ms: u64,
    },
    /// A Boss plan exists and the code call it leads to is about
    /// to happen (ADR-070): the run layer persists the session
    /// checkpoint on this event, so a death in that first code
    /// call is resumable instead of checkpoint-less.
    Checkpoint {
        session_head: Option<u64>,
    },
    RunFinished {
        status: String,
        steps: u32,
        patches: u32,
        verifications: u32,
        cost_micros: u64,
        duration_ms: u64,
        files_touched: Vec<String>,
        error: Option<String>,
        error_kind: Option<String>,
        /// Why the run stopped, structured (ADR-061): an outer
        /// agent switches on this instead of parsing `error`.
        /// `#[serde(default)]` so logs written before ADR-061
        /// still parse, reading as `other`.
        #[serde(default)]
        stop_reason: StopReason,
        /// Which budget fired when `stop_reason` is
        /// `budget_exhausted` (`cost` / `deadline` / `steps`);
        /// absent otherwise.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        budget_kind: Option<BudgetKind>,
        /// The deterministic failure category (ADR-157) for a
        /// failed run; absent on completion and in logs written
        /// before ADR-157. A consumer aggregating terminal
        /// events groups on this, never on `error` text.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        failure_category: Option<FailureCategory>,
        /// What to do next with this run, structured (ADR-072):
        /// derived from the typed stop state and honest
        /// resumability, so a consumer of the terminal event alone
        /// need not parse `error` or the embedded summary.
        /// `#[serde(default)]` so logs written before ADR-072
        /// still parse, reading as `inspect`.
        #[serde(default)]
        next_action: NextAction,
        /// One-line human detail for `next_action`, naming the
        /// concrete command (with the run id) where one exists.
        /// Empty in logs written before ADR-072.
        #[serde(default)]
        next_action_detail: String,
        /// The run's compact digest (ADR-026), derived from the record
        /// and the event log. `None` when the digest could not be built;
        /// a missing digest never fails the run. `#[serde(default)]` so
        /// logs written before the digest existed still parse. Boxed:
        /// the digest is large and events are constructed on every
        /// step, so embedding it by value would bloat the whole enum.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        summary: Option<Box<crate::agent_runs::RunSummary>>,
    },
    RunCancelled {
        steps: u32,
        cost_micros: u64,
        duration_ms: u64,
        /// Always `cancelled` (ADR-061), carried so a consumer
        /// reading only terminal events sees the same field on
        /// both shapes. Defaults to `cancelled` for logs written
        /// before ADR-061 — the event kind already said so.
        #[serde(default = "default_cancelled_stop_reason")]
        stop_reason: StopReason,
        /// Always `cancelled` when present (ADR-157), carried
        /// so a terminal-event aggregate sums to the failed
        /// total. Absent in logs written before ADR-157.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        failure_category: Option<FailureCategory>,
        /// What to do next (ADR-072), carried on both terminal
        /// shapes like `stop_reason`: a cancelled run reads
        /// `inspect` (a decision comes before any resume), with
        /// the detail naming the resume command when the run is
        /// actually resumable. Defaults to `inspect` for logs
        /// written before ADR-072, which is the same derivation.
        #[serde(default)]
        next_action: NextAction,
        /// One-line human detail for `next_action`. Empty in logs
        /// written before ADR-072.
        #[serde(default)]
        next_action_detail: String,
    },
    /// A plan started executing (`run_id` carries the plan id).
    PlanStarted {
        plan_id: String,
        steps: u32,
    },
    /// One plan step started executing. `step` is the 1-based step index.
    PlanStepStarted {
        step_id: String,
        role: String,
    },
    /// One plan step finished. `status` is the step's terminal state
    /// (`done` | `failed`); `run_id` is the step run's id for model
    /// steps, absent for caller steps and pre-record refusals. It
    /// serializes as `step_run_id` (ADR-541): as `run_id` it
    /// duplicated the envelope key on the same flat line, so the
    /// loader's duplicate-key guard skipped every such event and
    /// no plan step finish ever read back. The alias and default
    /// keep a hand-stated single-key line parseable.
    PlanStepFinished {
        step_id: String,
        role: String,
        status: String,
        #[serde(default, rename = "step_run_id", alias = "run_id")]
        run_id: Option<String>,
        cost_micros: u64,
    },
    /// A step's role is external: the plan pauses here and the caller
    /// must perform the step and submit the outcome (`plan-step`).
    PlanStepNeedsCaller {
        step_id: String,
        role: String,
        task: String,
    },
    /// The caller submitted an outcome for a needs-caller step.
    PlanStepOutcome {
        step_id: String,
        status: String,
        summary: Option<String>,
    },
    /// The plan reached a terminal state.
    PlanFinished {
        status: String,
        steps_done: u32,
        cost_micros: u64,
        files_touched: Vec<String>,
    },
    PlanCancelled {
        reason: String,
    },
}

/// Serde default for [`AgentEventKind::RunCancelled`]'s stop
/// reason: a pre-ADR-061 cancelled event meant `cancelled` by
/// construction.
fn default_cancelled_stop_reason() -> StopReason {
    StopReason::Cancelled
}

/// A run-event sink: called with each event and the session as it stands,
/// so the sink can persist a checkpoint from the live trajectory. The run
/// layer's sink persists checkpoints and forwards to the caller's sink
/// (stdout JSONL for the CLI, MCP notifications for the server).
pub type EventSink = Box<dyn FnMut(&AgentEvent, &Session)>;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn event_serializes_as_one_flat_json_object() {
        let event = AgentEvent::new(
            "run-abc",
            2,
            150,
            AgentEventKind::StepFinished {
                action: "patch lib.rs".to_string(),
                verified: true,
                judge: None,
                gate_command: None,
                gate_tree: None,
            },
        );
        let line = event.to_json_line();
        assert!(!line.contains('\n'));
        let v: serde_json::Value = serde_json::from_str(&line).unwrap();
        assert_eq!(v["run_id"], "run-abc");
        assert_eq!(v["step"], 2);
        assert_eq!(v["at_ms"], 150);
        assert_eq!(v["type"], "step_finished");
        assert_eq!(v["action"], "patch lib.rs");
        assert_eq!(v["verified"], true);
    }

    #[test]
    fn old_patch_applied_without_edit_tier_reads_as_exact_hash() {
        // ADR-088 additive field: pre-tier event logs still parse.
        let line = r#"{"run_id":"run-old","step":1,"at_ms":5,"type":"patch_applied","path":"src/lib.rs","bytes_before":10,"bytes_after":12}"#;
        let event: AgentEvent = serde_json::from_str(line).unwrap();
        match event.kind {
            AgentEventKind::PatchApplied { edit_tier, .. } => {
                assert_eq!(edit_tier, "exact_hash");
            }
            other => panic!("expected PatchApplied, got {other:?}"),
        }
    }

    #[test]
    fn old_terminal_events_without_stop_reason_still_parse() {
        // ADR-061 additive fields: a run_finished line written
        // before stop_reason existed reads as `other`; a
        // run_cancelled line reads as `cancelled`, which its kind
        // already said.
        let finished: AgentEvent = serde_json::from_str(
            r#"{"run_id":"run-old","step":3,"at_ms":9,"type":"run_finished","status":"error","steps":3,"patches":1,"verifications":1,"cost_micros":0,"duration_ms":9,"files_touched":[],"error":"aborted: x","error_kind":"error"}"#,
        )
        .unwrap();
        match finished.kind {
            AgentEventKind::RunFinished {
                stop_reason,
                budget_kind,
                next_action,
                next_action_detail,
                ..
            } => {
                assert_eq!(stop_reason, StopReason::Other);
                assert_eq!(budget_kind, None);
                // ADR-072: pre-next_action logs read as inspect
                // with an empty detail.
                assert_eq!(next_action, NextAction::Inspect);
                assert_eq!(next_action_detail, "");
            }
            other => panic!("expected run_finished, got {other:?}"),
        }
        let cancelled: AgentEvent = serde_json::from_str(
            r#"{"run_id":"run-old","step":2,"at_ms":9,"type":"run_cancelled","steps":2,"cost_micros":0,"duration_ms":9}"#,
        )
        .unwrap();
        match cancelled.kind {
            AgentEventKind::RunCancelled {
                stop_reason,
                next_action,
                next_action_detail,
                ..
            } => {
                assert_eq!(stop_reason, StopReason::Cancelled);
                assert_eq!(next_action, NextAction::Inspect);
                assert_eq!(next_action_detail, "");
            }
            other => panic!("expected run_cancelled, got {other:?}"),
        }
    }
}
