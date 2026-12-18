//! Live Router-Backed Planner (`va-harness::live_planner`).
//!
//! Production planner wired to `va-core::router_client`'s real
//! `POST /v1/chat/completions` client, the harness RepoMap, the diagnostic
//! pinpointer, the immutable session DAG, and `.ai/EXPERIENCE.md`.
//!
//! Flow:
//! 1. **Observe** - scan the workspace into a token-budgeted `RepoMap`.
//! 2. **Think (Boss)** - ask the router which files/blocks the ticket touches
//!    and what verification command proves it.
//! 3. **Patch (Code)** - send the exact hashed block bodies and receive
//!    model-authored replacements, applied through `va-harness::patcher`.
//! 4. **Verify (Debug)** - when a verification fails, feed pinned diagnostics
//!    back to the Debug role and apply the recovery patch.
//! 5. **Judge** - deterministic anti-slop gate; the Judge always runs
//!    independently of the model that authored the patch.
//!
//! Offline synthesis exists only behind `offline_mock` (unit tests and the
//! explicit `--offline-mock` flag). A normal live run never fabricates edits.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::path::{Path, PathBuf};

use serde_json::Value;
use va_core::local_node::{is_local_model, local_model_id, local_model_tier, local_token};
use va_core::model_profile::{ModelSignals, StrengthTier};
use va_core::modes::{ExecutionMode, LanguageLens, ReasoningEffort};
use va_core::parser::parse_active_task;
use va_core::router_client::{
    anthropic_chat_completion, chat_completion, chat_completion_streaming, chat_completion_tls,
    fetch_assignment_with_context, resolve_router_endpoint, streaming_decision, ChatCompletion,
    ChatMessage, RequestContext, RouterAuth, RouterEndpoint, RouterStatus, StreamingDecision,
    WireFormat, DEFAULT_CHAT_TIMEOUT_MS,
};

use crate::agent_events::{AgentEvent, AgentEventKind, EventSink};
use crate::chat_store::ChatCall;
use crate::components::HarnessLayers;
use crate::diagnostics::{DiagnosticPinpointer, PinnedDiagnostic};
use crate::display_rel_path;
use crate::engine::{Action, EngineError, Planner, StopReason};
use crate::envelope::{
    check_envelope, parse_envelope_reply, repair_envelope, EnvelopeKind, ReplyParse,
};
use crate::experience::{ContrastiveRecovery, ExperienceStore, RecoveryCandidate, StepFailure};
use crate::is_secret_path as is_secret_read_path;
use crate::patcher::{hash_file, segment_blocks, Block, PatchOp};
use crate::recipes::{discover_recipes, recipe_names, render_catalog, Recipe};
use crate::repomap::{
    extract_symbols, load_graph_cache, rust_analyzer_edges, store_graph_cache, EdgeConfidence,
    GraphQuery, GraphQueryKind, RepoEdge, RepoMap,
};
use crate::session::{hash_str, ContextWindowConfig, NodeKind, Session, WorkingSetEntry};

/// How much per-file evidence a workspace inventory carries.
/// `Lean` is the Boss-plan inventory (paths and counts only).
/// `Review` adds each listed file's whole-file symbol index and
/// capped head inside the ADR-059 budget. `ExpandedReview` is
/// the one targeted second look (ADR-090) after a rejecting
/// review on truncated evidence: symbol signatures and file
/// tails inside a larger, still bounded budget.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum InventoryEvidence {
    Lean,
    Review,
    ExpandedReview,
}

impl InventoryEvidence {
    fn include_evidence(self) -> bool {
        !matches!(self, InventoryEvidence::Lean)
    }

    fn per_file_cap(self) -> usize {
        match self {
            InventoryEvidence::ExpandedReview => MAX_INVENTORY_EXPANDED_EVIDENCE_BYTES,
            _ => MAX_INVENTORY_HEAD_BYTES,
        }
    }

    fn total_cap(self) -> usize {
        match self {
            InventoryEvidence::ExpandedReview => MAX_INVENTORY_EXPANDED_TOTAL_BYTES,
            _ => MAX_INVENTORY_HEADS_TOTAL_BYTES,
        }
    }
}

/// Configuration for `LiveRouterPlanner`.
#[derive(Debug, Clone)]
pub struct LivePlannerConfig {
    pub repo_root: PathBuf,
    pub router_host: String,
    pub router_port: u16,
    pub router_path: String,
    /// Assignment path on the same endpoint (`VIBE_ROUTER_PATH` /
    /// `VIBE_ROUTER_URL` prefix, default `/v1/assignment`, ADR-057).
    pub router_assignment_path: String,
    /// Set when a `VIBE_ROUTER_*` endpoint override was present but
    /// malformed (ADR-057). The host/port/path fields then hold the
    /// defaults but are never used: `complete` refuses with this
    /// error before any call, so a typo'd override cannot silently
    /// send completions to the default Router. Cleared when the
    /// destination is replaced explicitly (`with_router`, the
    /// desktop's direct-provider / local-node routing).
    pub endpoint_error: Option<String>,
    pub auth: RouterAuth,
    /// Base per-call completion timeout in milliseconds: the default
    /// layer of the ADR-065 resolution (180 s unless a caller sets this
    /// directly, as the desktop/tests do). A role-map `call_timeout_ms`
    /// wins over it for that role; the run-wide `call_timeout_ms`
    /// override below wins over both.
    pub timeout_ms: u64,
    pub repomap_token_budget: usize,
    pub verification_command: Option<String>,
    pub mock_actions: Option<Vec<Action>>,
    /// Active execution mode (code / web / chat / debug).
    pub mode: ExecutionMode,
    /// Language lens; `Auto` resolves against the repository.
    pub language: LanguageLens,
    /// Pinned model for every role, or `None` for router auto-combo.
    pub model: Option<String>,
    /// Per-role model overrides from `.ai/agent_roles.json` (role slug ->
    /// model id). Consulted by `resolve_model` after the pinned `--model`
    /// and before the per-mode file: an explicit operator choice for a
    /// role always wins over the allocator and the router assignment.
    /// A value of `"external"` means the caller does this role itself —
    /// see `complete`: no model is ever called for that role.
    pub role_models: BTreeMap<String, String>,
    /// Per-role fallback chains from `.ai/agent_roles.json` (role slug ->
    /// ordered model ids). When a completion for the role fails with a
    /// rate-limit / unreachable / 5xx-class error, `complete` tries the
    /// next model in the chain instead of failing the run; a
    /// missing-context abort that survives its re-prompt walks the
    /// same chain (ADR-044). Empty means "no fallback". Ignored when a
    /// pinned `--model` is set (the pin wins entirely) and for
    /// external roles (which never call a model).
    pub role_fallbacks: BTreeMap<String, Vec<String>>,
    /// Per-role reasoning effort, same precedence as `role_models`.
    pub role_effort: BTreeMap<String, ReasoningEffort>,
    /// Cumulative spend cap in micro-dollars; 0 = no cap. Enforced before
    /// every completion: once spent >= cap the run aborts instead of
    /// placing another call. A single call can overshoot the cap (its
    /// price is only known after it returns); the cap bounds all further
    /// calls, not the one already placed.
    pub max_cost_micros: u64,
    /// Per-role spend caps in micro-dollars (role slug -> cap); 0 or
    /// absent means "no per-role cap". Enforced alongside the run-wide
    /// cap before every completion (ADR-024).
    pub role_cost_caps: BTreeMap<String, u64>,
    /// Router-advertised per-model prices (model id -> micro-dollars,
    /// ADR-064), used only to rank fallback candidates when the
    /// budget downgrade fires. Empty means pricing is unknown —
    /// the Router publishes no per-model pricing today, so the run
    /// layer fills this only from a stated `price_micros`
    /// annotation in `/v1/models`, never from a guess. A `:free`
    /// model needs no entry: free-ness is known from the id.
    pub model_pricing_micros: BTreeMap<String, u64>,
    /// Spend already incurred before this planner started (micro-dollars):
    /// a resumed run seeds it from the previous segment so the caps bound
    /// the whole logical run, not just the new segment.
    pub initial_cost_micros: u64,
    /// Sticky fallbacks carried in from a previous segment of the
    /// same run (role -> model now in use, ADR-049): a resumed run
    /// seeds them from the run record so the role does not restart
    /// on the primary that already failed or refused. Entries the
    /// current role map no longer names (neither the primary nor
    /// the fallback chain, or an external role) are dropped at
    /// planner construction — an operator edit of the role map
    /// between segments wins over history. A pinned `model` still
    /// wins over a seeded fallback in `resolve_model`.
    pub initial_fallback_models: BTreeMap<String, String>,
    /// Optional independent judge model (reported to the UI; the deterministic
    /// judge always runs regardless).
    pub judge_model: Option<String>,
    /// Requested reasoning effort; coerced per model before emission.
    pub reasoning_effort: ReasoningEffort,
    /// Deterministic local synthesis. Never enabled for a real live run.
    pub offline_mock: bool,
    pub temperature: f32,
    /// Per-call output cap (`max_tokens`) for every model call in this
    /// run: the highest-precedence override (CLI `--max-tokens`, MCP
    /// `max_tokens`). `None` means "no per-call override".
    pub max_tokens: Option<u32>,
    /// Per-role output caps from `.ai/agent_roles.json` (role slug ->
    /// tokens). A role's own value wins over the default below; the
    /// per-call `max_tokens` above wins over both. Every value in this
    /// map was validated 1..=131072 when the role map was read, so the
    /// planner trusts it without re-checking.
    pub role_max_tokens: BTreeMap<String, u32>,
    /// Per-call completion timeout (`call_timeout_ms`, ADR-065) for
    /// every model call in this run: the highest-precedence override
    /// (CLI `--call-timeout-ms`, MCP `call_timeout_ms`), run-wide — it
    /// overrides every role. `None` means "no per-call override".
    /// Values arriving through the agent surfaces were validated
    /// 10000..=600000 before the run started; the planner trusts them.
    pub call_timeout_ms: Option<u64>,
    /// Per-role per-call completion timeouts from
    /// `.ai/agent_roles.json` (role slug -> milliseconds). A role's
    /// own value wins over the `timeout_ms` default above; the
    /// per-call `call_timeout_ms` above wins over both. Every value
    /// in this map was validated 10000..=600000 when the role map was
    /// read, so the planner trusts it without re-checking.
    pub role_call_timeout_ms: BTreeMap<String, u64>,
    /// Per-step transport-retry wall-clock budget, milliseconds
    /// (ADR-091): same-model retries and fallback candidates in
    /// one step together wait at most this long. The first
    /// attempt of each completion is never charged. Filled from
    /// the role map's `limits.transport_retry_budget_ms` by the
    /// run/eval layers; the default is one default call timeout.
    pub transport_retry_budget_ms: u64,
    /// Graph test-selection opt-out (ADR-099): true = always
    /// run the full suite alone, never a selected-first pass.
    /// Filled from `limits.test_selection` by run/eval layers.
    pub test_selection_always_full: bool,
    /// Operator-pinned strength tiers from `.ai/agent_roles.json`
    /// (role slug -> tier, ADR-081). A pin beats derivation for
    /// that role entirely: step sizing and harness weight follow
    /// the pin even when Router signals say otherwise.
    pub role_tier_overrides: BTreeMap<String, StrengthTier>,
    /// Router-advertised model signals by model id (ADR-081):
    /// assignment class/context/ticket and `/v1/models` effort
    /// ladders, merged by the run layer. The planner also records
    /// what its own assignment fetch returns. Empty (offline, no
    /// Router, desktop direct provider) derives nothing: tiers
    /// fall back to a parameter count in the model id, then to
    /// Standard — today's behaviour.
    pub model_signals: BTreeMap<String, ModelSignals>,
    /// Assignment role -> model hints (ADR-081), so a role's tier
    /// is known at Boss-plan time even before that role's model
    /// was resolved by a call. A role-map model or a sticky
    /// fallback outranks the hint, exactly as in `resolve_model`.
    pub role_model_hints: BTreeMap<String, String>,
    pub context: ContextWindowConfig,
    /// Explicit task text from `vibe-assembly prompt/chat`.
    pub task_prompt: Option<String>,
    /// Wire protocol of the endpoint: the router and local nodes speak
    /// OpenAI chat completions; a direct Anthropic provider speaks the
    /// Messages format (the desktop sets this from the saved provider).
    pub wire_format: WireFormat,
    /// Route the completion over HTTPS (WinHTTP) instead of raw TCP —
    /// set for direct `https://` provider endpoints only.
    pub tls: bool,
    /// The accepted Vibe Local endpoint (ADR-113), when the user
    /// accepted the local-node offer and the node answered the
    /// pre-flight probe. A `local:<model-id>` candidate routes here
    /// (inner id on the wire, local token as bearer); with `None` a
    /// local candidate fails closed as fallback-eligible and is never
    /// sent to the Router. Router candidates never use this endpoint.
    pub local_endpoint: Option<(String, u16)>,
}

impl LivePlannerConfig {
    pub fn default_for(repo_root: &Path) -> Self {
        // The one resolved Router endpoint (ADR-057): completions go
        // where the pre-flight and models fetch go. With no override
        // set this is exactly the historical 127.0.0.1:20128 default;
        // a malformed override is carried as `endpoint_error` and
        // refused in `complete`, never silently defaulted.
        let (endpoint, endpoint_error) = match resolve_router_endpoint() {
            Ok(endpoint) => (endpoint, None),
            Err(e) => (RouterEndpoint::default_endpoint(), Some(e)),
        };
        Self {
            repo_root: repo_root.to_path_buf(),
            router_host: endpoint.host,
            router_port: endpoint.port,
            router_path: endpoint.chat_path,
            router_assignment_path: endpoint.assignment_path,
            endpoint_error,
            auth: RouterAuth::discover(Some(repo_root)),
            timeout_ms: DEFAULT_CHAT_TIMEOUT_MS,
            repomap_token_budget: 2048,
            verification_command: None,
            mock_actions: None,
            mode: ExecutionMode::Code,
            language: LanguageLens::Auto,
            model: None,
            role_models: BTreeMap::new(),
            role_fallbacks: BTreeMap::new(),
            role_effort: BTreeMap::new(),
            max_cost_micros: 0,
            role_cost_caps: BTreeMap::new(),
            model_pricing_micros: BTreeMap::new(),
            initial_cost_micros: 0,
            initial_fallback_models: BTreeMap::new(),
            judge_model: None,
            reasoning_effort: ReasoningEffort::Auto,
            offline_mock: false,
            temperature: 0.2,
            max_tokens: None,
            role_max_tokens: BTreeMap::new(),
            call_timeout_ms: None,
            role_call_timeout_ms: BTreeMap::new(),
            transport_retry_budget_ms: va_core::agent_roles::DEFAULT_TRANSPORT_RETRY_BUDGET_MS,
            test_selection_always_full: false,
            role_tier_overrides: BTreeMap::new(),
            model_signals: BTreeMap::new(),
            role_model_hints: BTreeMap::new(),
            context: ContextWindowConfig::default(),
            task_prompt: None,
            wire_format: WireFormat::OpenAi,
            tls: false,
            local_endpoint: None,
        }
    }

    pub fn with_router(mut self, host: impl Into<String>, port: u16) -> Self {
        self.router_host = host.into();
        self.router_port = port;
        // An explicit destination replaces the environment's: a
        // malformed `VIBE_ROUTER_*` override no longer decides where
        // completions go, so it no longer refuses them.
        self.endpoint_error = None;
        self
    }

    pub fn with_model(mut self, model: impl Into<String>) -> Self {
        self.model = Some(model.into());
        self
    }
}

/// Finalization reserve held back from the run deadline when a
/// completion attempt's timeout is clamped to the time left (ADR-065):
/// 5 s to record the outcome, write the run record/checkpoint and emit
/// the terminal event after the last attempt ends, instead of the
/// attempt consuming the deadline to the millisecond and the run dying
/// mid-finalization. It is deliberately small against the 180 s
/// default call timeout — it bounds bookkeeping, not verification
/// (a local verify command can take far longer and is not gated by
/// the reserve; see ADR-036) — and it is not configurable: one stated
/// number, like the ADR-036 reserve being exactly one call timeout.
const DEADLINE_FINALIZATION_RESERVE_MS: u64 = 5_000;

/// The effective timeout for one completion attempt (ADR-065): the
/// configured per-call timeout, clamped so the attempt cannot run
/// past the run deadline minus the finalization reserve. `None`
/// remaining (no deadline set) means the configured timeout stands.
/// `Some(remaining)` at or below the reserve returns `None`: the
/// attempt must not start at all. With ample time left
/// (`remaining >= configured + reserve`) the full configured timeout
/// is returned unchanged.
fn deadline_clamped_timeout_ms(configured_ms: u64, remaining_ms: Option<u64>) -> Option<u64> {
    match remaining_ms {
        None => Some(configured_ms),
        Some(remaining) => remaining
            .checked_sub(DEADLINE_FINALIZATION_RESERVE_MS)
            .filter(|budget| *budget > 0)
            .map(|budget| configured_ms.min(budget)),
    }
}

/// ADR-108 timeout-adaptive retry: a model observed to answer
/// slowly (dogfood wall: 60–180 s upstream calls timing out at
/// the 180 s default, then retry/fallback burning the step
/// budget re-asking) gets a longer single attempt instead of
/// retry burn. Bounds, all stated: adaptation only stretches,
/// never shrinks; only when observed latency reached at least
/// half the configured timeout (a fast model is untouched);
/// stretch is observed × 3/2 + 30 s, capped at
/// `MAX_CALL_TIMEOUT_MS` (600 s, the ADR-065 validation
/// ceiling); an explicit operator timeout (run-wide override
/// or role-map value) is never stretched — the operator's
/// number is the whole answer. The deadline clamp
/// (`deadline_clamped_timeout_ms`) still applies after this.
fn adaptive_call_timeout_ms(configured_ms: u64, observed_ms: Option<u64>, explicit: bool) -> u64 {
    if explicit {
        return configured_ms;
    }
    match observed_ms {
        Some(observed) if observed >= configured_ms / 2 && observed > 0 => {
            let stretched = observed
                .saturating_mul(3)
                .saturating_div(2)
                .saturating_add(30_000);
            configured_ms
                .max(stretched)
                .min(va_core::router_client::MAX_CALL_TIMEOUT_MS)
        }
        _ => configured_ms,
    }
}

/// ADR-108: a timeout from a model already observed slow
/// (≥60 s) is not same-model retried — the retry would burn a
/// second slow wait for the same answer; the chain falls back
/// or fails structured instead. Quick transient faults
/// (502/reset, fast-fail connection errors) keep their retry:
/// this only fires on timeout-class failures.
fn slow_model_timeout_skips_retry(observed_ms: Option<u64>) -> bool {
    matches!(observed_ms, Some(observed) if observed >= 60_000)
}

/// One block the Boss wants Code to rewrite.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Target {
    file: PathBuf,
    block_hash: Option<u64>,
}

/// One Boss-declared atomic step in flight (ADR-098): a
/// definition plus every site that must change with it, or
/// nothing compiles. The declaration raised the tier caps for
/// this step only (see `StrengthTier::atomic_step_caps`); the
/// slice byte budget was not raised. `snapshot` is each
/// declared file's pre-step content, captured at declaration
/// time, so a gate failure after the full set was attempted
/// (plus one atomic debug round) rolls every file back
/// together — never a half-applied signature change left as
/// the workspace state. `patched_files` tracks progress
/// through the set: while a remainder is pending, a partial
/// edit is expected progress and the engine proceeds to the
/// remainder instead of verifying or debug-repairing a
/// known-incomplete state.
#[derive(Debug, Clone)]
struct AtomicStep {
    symbol: String,
    files: Vec<PathBuf>,
    targets: Vec<Target>,
    snapshot: Vec<(PathBuf, String)>,
    patched_files: BTreeSet<PathBuf>,
    /// Gate failures after the full set was attempted. The
    /// first earns one debug round over the whole set; the
    /// second rolls the set back.
    gate_failures: u32,
    /// `done:true` replies refused while a remainder was
    /// pending (bounded, then the run aborts naming it).
    done_refusals: u32,
}

impl AtomicStep {
    fn remainder_files(&self) -> Vec<PathBuf> {
        self.files
            .iter()
            .filter(|f| !self.patched_files.contains(*f))
            .cloned()
            .collect()
    }

    fn remainder_targets(&self) -> Vec<Target> {
        let remainder = self.remainder_files();
        self.targets
            .iter()
            .filter(|t| remainder.contains(&t.file))
            .cloned()
            .collect()
    }
}

/// Measured prompt/completion traffic for one role (ADR-075).
///
/// Counted at the wire seam in `complete`: every attempt that is
/// actually sent (first try, transport retry, fallback candidate)
/// adds one `calls`, the system+user prompt bytes it carried, and —
/// when the attempt succeeds — the completion content bytes that
/// came back. A refused call (external role, malformed endpoint,
/// deadline reserve, cost cap) sends nothing and counts nothing.
/// This is measurement only: prompts are byte-identical with or
/// without the counter, and nothing in the harness reads it back.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct RolePromptUsage {
    /// Wire attempts sent for this role.
    pub calls: u64,
    /// System-prompt bytes sent, summed over attempts.
    pub system_bytes: u64,
    /// User-prompt bytes sent, summed over attempts.
    pub user_bytes: u64,
    /// Completion content bytes received on successful attempts.
    pub completion_bytes: u64,
    /// Wall-clock milliseconds spent in wire attempts for this
    /// role, summed over attempts (ADR-111). Absent in usage
    /// serialized before ADR-111, reading as 0 = not recorded,
    /// never as a measured instant call.
    #[serde(default, skip_serializing_if = "is_zero_u64")]
    pub latency_ms_total: u64,
    /// Slowest single wire attempt for this role, milliseconds
    /// (ADR-111). Same absence rule as `latency_ms_total`.
    #[serde(default, skip_serializing_if = "is_zero_u64")]
    pub latency_ms_max: u64,
}

fn is_zero_u64(n: &u64) -> bool {
    *n == 0
}

impl RolePromptUsage {
    /// Total prompt bytes sent (system + user).
    pub fn prompt_bytes(&self) -> u64 {
        self.system_bytes.saturating_add(self.user_bytes)
    }

    /// Fold another role's (or run's) usage into this one.
    pub fn add(&mut self, other: &RolePromptUsage) {
        self.calls = self.calls.saturating_add(other.calls);
        self.system_bytes = self.system_bytes.saturating_add(other.system_bytes);
        self.user_bytes = self.user_bytes.saturating_add(other.user_bytes);
        self.completion_bytes = self.completion_bytes.saturating_add(other.completion_bytes);
        self.latency_ms_total = self.latency_ms_total.saturating_add(other.latency_ms_total);
        self.latency_ms_max = self.latency_ms_max.max(other.latency_ms_max);
    }

    /// Mean wall latency per wire attempt, when latency was
    /// recorded (ADR-111). `None` when no attempt ran or the
    /// usage predates latency recording — unknown, not zero.
    pub fn mean_latency_ms(&self) -> Option<u64> {
        if self.calls == 0 || self.latency_ms_total == 0 {
            None
        } else {
            Some(self.latency_ms_total / self.calls)
        }
    }
}

/// How a chat reply actually arrived (ADR-116). Surfaces
/// state this verbatim: streamed token-by-token, or
/// synchronous with the reason — never a fake drip-feed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ChatDelivery {
    Streamed { chunks: usize },
    Synchronous { reason: String },
}

impl ChatDelivery {
    pub fn label(&self) -> String {
        match self {
            ChatDelivery::Streamed { chunks } => {
                format!("streamed \u{b7} {chunks} chunk(s)")
            }
            ChatDelivery::Synchronous { reason } => {
                format!("synchronous fallback: {reason}")
            }
        }
    }
}

/// One chat answer plus its delivery facts.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AskOutcome {
    pub text: String,
    pub delivery: ChatDelivery,
}

pub struct LiveRouterPlanner {
    config: LivePlannerConfig,
    step_index: usize,
    repomap_rendered: Option<String>,
    /// ADR-100: (generation, task hash, resolved-edge count) the
    /// cached ranked render was built for; a mismatch re-renders
    /// so task-mentioned symbols rank first for the current task.
    repomap_render_key: Option<(u64, u64, usize)>,
    /// ADR-079: a patch/rewrite was emitted (or a failure observed
    /// after one) since the map was rendered, so the cached map may
    /// name stale hashes/symbols. `ensure_repomap` rescans.
    repomap_dirty: bool,
    /// ADR-082: the scanned map itself, for dependency edges near
    /// the task in the Boss prompt. Kept beside the rendered text;
    /// rescanned together with it.
    repomap_map: Option<RepoMap>,
    /// ADR-082: rust-analyzer resolved edges for the current map
    /// fingerprint; empty when text edges carry the plan.
    resolved_edges: Vec<RepoEdge>,
    /// ADR-082: resolved-edge attempt is once per fingerprint; a
    /// patch changes the fingerprint and re-arms it.
    graph_attempted_fingerprint: Option<u64>,
    last_diagnostics: Vec<PinnedDiagnostic>,
    pub last_cost_micros: u64,
    pub last_latency_ms: u64,
    /// Decode throughput reported by the last Vibe Local completion.
    pub last_tok_per_sec: Option<f32>,
    /// Inference backend (`vulkan|cuda|cpu`) reported by the last completion.
    pub last_backend: Option<String>,
    /// ADR-112: the last wire attempt as a chat call record —
    /// the same facts the ADR-111 `ModelCall` event carries,
    /// kept on the planner so surfaces without an event sink
    /// (desktop chat mode, CLI chat) can state model, latency,
    /// and prompt bytes per reply. Every attempt overwrites
    /// it, so after a fallback it names the attempt that
    /// produced the reply; `None` until the first wire call
    /// (an offline-mock answer leaves it `None`: unknown,
    /// never a fabricated zero).
    pub last_model_call: Option<ChatCall>,
    /// Resolved role → model map, cached after the first assignment query.
    models: BTreeMap<String, String>,
    /// Roles that fell back mid-run: role → the fallback model now in
    /// use. Consulted by `resolve_model` before the role map, so a
    /// fallback is sticky for the rest of the run — a later step does not
    /// silently return to the primary that just failed. (A plain cache
    /// check cannot do this: the assignment branch caches *all* roles at
    /// once, and the role map must still win over the allocator for a
    /// role that never fell back.)
    fallback_models: BTreeMap<String, String>,
    /// Roles already budget-downgraded in this segment (ADR-064):
    /// the downgrade fires at most once per role per segment, even
    /// if the downgraded model later transport-fails and the
    /// fallback chain walks on from it.
    budget_downgraded: BTreeSet<String>,
    /// Cumulative Router spend for this planner (micro-dollars), summed
    /// over every completion that reported cost telemetry.
    total_cost_micros: u64,
    /// Spend per role (micro-dollars), for per-role caps (ADR-024).
    role_cost_spent: BTreeMap<String, u64>,
    /// Live event stream (agent runs only); `None` keeps the historical
    /// silent behaviour.
    event_sink: Option<EventSink>,
    /// Run id stamped on every emitted event.
    run_id: String,
    /// Clock for event `at_ms`; starts when the sink is attached.
    event_clock: Option<std::time::Instant>,
    /// Cancel marker file; when it exists the next completion refuses.
    cancel_file: Option<std::path::PathBuf>,
    /// The run's wall-clock deadline, handed over by the engine via
    /// `Planner::set_deadline` (ADR-036). `None` means no deadline was
    /// set — the historical behaviour, no reserve and no clamping.
    /// The planner checks the reserve against it before starting a
    /// completion and clamps every attempt's timeout to it (ADR-065).
    deadline: Option<std::time::Instant>,
    /// ADR-106: summary of the large-file slice the current code
    /// prompt showed (file, bytes, shown block hashes), set by
    /// `code_prompt` when any target file is over the reference
    /// cap. Its presence arms patch-or-abort forcing: the
    /// task-relevant blocks are already in the prompt, so
    /// orientation rounds after that are rationed by tier.
    large_slice_summary: Option<String>,
    /// ADR-106: largest target-file size in the current slice,
    /// for the file-size-scaled orientation budget.
    large_slice_max_bytes: usize,
    /// ADR-106: observed wall latency per model (ms, last
    /// attempt), for deadline-aware call sizing. Measured here;
    /// seeded only from a Router-advertised p50 (ADR-111) until
    /// the first real attempt overwrites it. Never guessed.
    observed_latency_ms: BTreeMap<String, u64>,
    /// The planner role that produced the last action, for the engine's
    /// per-role tool scoping (see `Planner::acting_role`).
    action_role: Option<String>,
    /// Boss targets waiting for a Code call.
    plan_targets: Vec<Target>,
    /// Distinct files the Boss planned but ADR-035 slicing deferred
    /// to later steps. Named in the code prompt's STEP SCOPE line
    /// (ADR-047) so the model can see the missing files are planned
    /// work, not missing context. Empty when the plan was not sliced
    /// (or the slice deferred only blocks in this step's files).
    plan_remainder_files: Vec<PathBuf>,
    boss_done: bool,
    verification_emitted: bool,
    /// Whether the canonical verification (see
    /// `canonical_verification_command`) has already run since the
    /// last patch: the canonical gate must run on the final file state
    /// before a run may finish `ok` (ADR-028). Reset wherever
    /// `verification_emitted` is reset — a new patch, a failure, or a
    /// new task invalidates a previous canonical pass.
    canonical_verification_emitted: bool,
    /// Whether the canonical test command (see
    /// `canonical_test_command`) has already run since the last
    /// patch: the ADR-039 gate is check AND test, so the test pass
    /// is tracked separately from the check pass and reset
    /// wherever the check flags are reset. A lens with no test
    /// command never sets this; the check alone stands.
    canonical_test_emitted: bool,
    /// ADR-099: graph-selected tests already ran since the
    /// last patch. Reset wherever the gate flags reset.
    selected_test_emitted: bool,
    /// Files patched in this task (ADR-099): the changed set
    /// test selection connects tests to. Reset by begin_task.
    changed_files: BTreeSet<PathBuf>,
    /// A selected-test pass failed (ADR-099): the next gate
    /// skips selection and runs the full suite, so the full
    /// evidence lands after the fix, before review.
    test_selection_force_full: bool,
    /// Last selection decision (selected, total, reason) for
    /// eval/summary reporting; never silent.
    last_test_selection: Option<(usize, usize, String)>,
    /// Boss completion reviews run in this segment (ADR-050): the
    /// `attempt` number on the `CompletionReview` event. Reset by
    /// `begin_task`; a resumed segment starts a fresh count, like
    /// the rejection bound below.
    completion_reviews: u32,
    /// Completion reviews that rejected `Done` in this segment
    /// (ADR-050). At most `MAX_COMPLETION_REVIEW_REJECTIONS` may
    /// reject and send the run back to planning; the next rejection
    /// aborts honestly naming the still-missing items, so a Boss
    /// that keeps rejecting cannot loop the run forever.
    completion_review_rejections: u32,
    /// Missing items from the latest rejecting completion review,
    /// waiting to be handed to the next `boss_plan` as planner-only
    /// context (ADR-050). Consumed by that planning round; never
    /// appended to the task text itself, so the code prompt's TASK
    /// section and `task_inlined()` are untouched.
    pending_completion_missing: Vec<String>,
    /// Patch actions produced by one Code response.
    pending_actions: VecDeque<Action>,
    /// The last block we patched, as `(file, signature)`. The signature lets
    /// Debug re-resolve the *new* hash after the patch changed the block body.
    /// `None` for the signature means "whole file": a whole-file rewrite
    /// has no block to re-target, so the next Debug round targets the
    /// file as a whole (block_hash `None`) instead of one stale block.
    last_patch: Option<(PathBuf, Option<String>)>,
    /// Failed verifications per file in this run. Debug is offered the
    /// whole-file rewrite for a file once its count reaches
    /// `REWRITE_AFTER_FAILED_VERIFICATIONS`. Only verification
    /// failures count — a patch that fails to apply is a different
    /// problem and never makes a rewrite eligible. Cleared when a new
    /// task starts.
    failed_verifications: BTreeMap<PathBuf, u32>,
    /// Files already covered by the current Code response. Only the first
    /// patch per file carries the whole-file drift assertion; later patches
    /// run against the file as updated by earlier patches in the same batch.
    response_files: std::collections::HashSet<PathBuf>,
    /// Raw failure text when diagnostics could not be pinned to a span.
    last_failure_detail: Option<String>,
    /// ADR-117 stagnation-breaker section for the next code/debug
    /// prompt: set when the same normalized verification failure
    /// repeats (strategy change) or the debug model escalates,
    /// rendered after the raw failure output, cleared once the
    /// prompt that carries it is placed. `None` on every ordinary
    /// round, so those prompts stay byte-identical to before.
    stagnation_strategy: Option<String>,
    /// API-shaped tokens (`Command::factory`, `.try_parse_from(`)
    /// from the most recent patch/rewrite this planner produced:
    /// the "patch shape" a strategy-change round forbids repeating
    /// (ADR-117). Bounded and sorted; empty until the first patch.
    last_patch_shape: Vec<String>,
    /// Durable lessons.
    experience: ExperienceStore,
    /// The EXPERIENCE section for the Boss plan prompt (ADR-067),
    /// rendered once from the workspace's finished run records on the
    /// first planning round of a task — by then `run_id` is stamped,
    /// so the current run excludes itself — and cached, so every
    /// planning round of the task carries the identical section.
    /// `None` until first rendered; reset by `begin_task`.
    run_experience: Option<String>,
    /// Per-role prompt/completion byte accounting (ADR-075),
    /// cumulative for this planner's lifetime. `begin_task` does
    /// not reset it: a resumed segment builds a fresh planner, and
    /// an eval run reads it once after the engine stops.
    prompt_usage: BTreeMap<String, RolePromptUsage>,
    /// Orientation counters (ADR-097): graph queries answered and
    /// code reads inlined, across every role. Eval reports these so
    /// graph-query saving is measured, not assumed.
    graph_query_count: u32,
    code_read_count: u32,
    /// Duplicate orientation requests served from cache without
    /// a budget charge (ADR-102), across every role.
    duplicate_orientation_count: u32,
    /// Atomic steps declared this planner's lifetime
    /// (ADR-098): eval reports it so an atomic-mechanism
    /// effect is measured, not assumed from pass rates.
    atomic_step_count: u32,
    /// Consecutive format failures in the current step (ADR-083):
    /// unparseable/truncated replies counted in `complete_json`,
    /// empty actions and malformed reads counted in
    /// `interpret_code_value`, across every repair/recovery
    /// one-shot of the step. A usable envelope resets it to zero;
    /// a new step resets it lazily (see
    /// `note_format_failure`). At `MAX_CONSECUTIVE_FORMAT_FAILURES`
    /// the step stops with `format_budget_exhausted` instead of
    /// placing another recovery call.
    format_failure_streak: u32,
    /// The `step_index` the streak above belongs to. Steps are
    /// planner `next_action` rounds (Boss plan + code call share
    /// one); a streak from an earlier step never taxes a later
    /// one.
    format_failure_step: usize,
    /// Transport-retry wait already spent in the current step
    /// (ADR-091), milliseconds of retry/fallback attempt time.
    /// Reset lazily when `step_index` moves on, like the format
    /// streak; the first attempt of each completion never adds
    /// to it.
    transport_retry_spent_ms: u64,
    /// The `step_index` the retry spend above belongs to.
    transport_retry_step: usize,
    /// The recipe the Boss named for the current step (ADR-086):
    /// its body attaches to this step's coder slice only, and it
    /// is re-chosen on every planning round. `None` = no recipe
    /// chosen, the coder prompt carries no recipe text.
    plan_recipe: Option<Recipe>,
    /// The atomic step in flight (ADR-098), if the Boss
    /// declared one and it has neither passed the gate nor
    /// rolled back. Scoped to that step: a non-atomic plan
    /// clears it, and the raised caps die with it.
    plan_atomic: Option<AtomicStep>,
    /// Graph-verified parallel groups for the current step
    /// (ADR-119): one group per target file, coder calls run
    /// concurrently, patches queue serially. Empty = serial.
    plan_parallel_groups: Vec<Vec<Target>>,
    /// Parallel steps declared this planner's lifetime (ADR-119).
    parallel_step_count: u32,
    /// This planner is one parallel group child: its Done is
    /// slice-local and must not run the gate/review itself.
    parallel_child: bool,
    /// A parallel group failure waiting behind the successful
    /// groups' queued patches, so their checkpoints land first.
    pending_parallel_failure: Option<String>,
    /// Symbols whose atomic step already rolled back this
    /// task (ADR-098): at most one rollback per symbol, and a
    /// re-declaration is rejected with the sanctioned next
    /// move, so rollback → redeclare cannot loop.
    atomic_rollbacks: BTreeSet<String>,
    /// Failure evidence from a rolled-back atomic step,
    /// handed to the next Boss planning round as a delimited
    /// section (like completion-review missing items) and
    /// consumed there.
    pending_atomic_failure: Option<String>,
    /// Eight harness surfaces, strictly reset to base at every task start.
    layers: HarnessLayers,
    /// Offline-mock: the no-op patch has been produced.
    offline_patched: bool,
}

/// What one code/debug role's JSON reply asks the run to do next.
enum CodeOutcome {
    /// `done:true` — the ticket is complete; the run moves to the
    /// terminal verification sequence.
    Done,
    /// An explicit non-empty `abort` string — a deliberate model
    /// decision, respected immediately, with one exception
    /// (ADR-041): an abort claiming the task/ticket context is
    /// missing, when the harness provably inlined the task text,
    /// gets exactly one re-prompt per candidate model; a repeat of
    /// the same provably-false claim after that re-prompt is a
    /// refusal loop and walks the role's fallback chain instead of
    /// being respected (ADR-044).
    Abort(String),
    /// One or more patch/rewrite actions to apply.
    Actions(Vec<Action>),
    /// Valid JSON that carries no action at all: no patches, no
    /// rewrite, done is not true, no abort string.
    Empty,
    /// A request to read a file (or one block of it) before patching
    /// (ADR-037, scope widened by ADR-042): the harness inlines the
    /// content and re-prompts the same role. `block_hash` is the raw
    /// hash text the model sent (`None` for a whole-file read); the
    /// path is resolved — and validated for workspace confinement
    /// and the secret-file denylist — by the read round, not here,
    /// so a read combined with patches can be decided by precedence
    /// first (patches win, see `interpret_code_value`).
    Read {
        file: PathBuf,
        block_hash: Option<String>,
    },
    /// A read request that named no file: the `read` object's
    /// `file` was missing, empty, or whitespace only (ADR-051).
    /// The harness cannot inline nothing, but the reply is
    /// well-formed JSON carrying an attempted action, so — like
    /// the empty action (ADR-030) — it gets exactly one corrective
    /// re-prompt per `code_action` call instead of killing the
    /// run; a second malformed read in the same call aborts with
    /// the pre-ADR-051 error. No read round is spent: nothing was
    /// read.
    MalformedRead,
    /// Ask the live graph instead of reading to orient
    /// (ADR-096). Honoured only with no patches, like `Read`;
    /// spends half a read round of orientation budget.
    GraphQuery(GraphQuery),
    /// A graph query with an unknown kind, empty target, or
    /// depth outside 1..=2: one corrective re-prompt, like
    /// `MalformedRead`, naming the sanctioned shape.
    MalformedGraphQuery(String),
}

/// Orientation budget per answering model in one code call
/// (ADR-096): a file read costs 2 units, a graph query 1,
/// cap 8 — exactly the old four-read bound when only reads
/// are used, cheaper when the graph answers instead.
#[derive(Debug, Clone, Copy, Default)]
struct OrientationBudget {
    units: u32,
    reads: u32,
    graph_queries: u32,
}

/// Free duplicate re-prompts allowed in one orientation session
/// (ADR-102): a repeat is answered from cache with no budget
/// charge, but each repeat is still a model call, so the loop is
/// bounded — the fourth duplicate request in one session aborts
/// naming the loop instead of re-prompting forever.
const MAX_FREE_DUPLICATE_ORIENTATION: u32 = 3;

/// Canonical spelling of a graph-query target for dedupe
/// (ADR-102): trimmed, forward slashes, no leading `./`, no
/// trailing slash. Symbol case is preserved — `Add` and `add`
/// are different symbols and never dedupe into each other.
fn canonical_graph_target(text: &str) -> String {
    let mut out = text.trim().replace('\\', "/");
    while let Some(rest) = out.strip_prefix("./") {
        out = rest.to_string();
    }
    while out.len() > 1 && out.ends_with('/') {
        out.pop();
    }
    out
}

/// What a graph query means for dedupe: the cached answer covers
/// the request, the request asks deeper than the cache (answer
/// fresh, still charged once in total), or it is new.
enum GraphCacheHit {
    Duplicate(String),
    Upgrade,
    Miss,
}

struct SeenGraphQuery {
    /// Answering model that was shown the answer. Dedupe is
    /// per model: a fallback that never saw the content asks
    /// on its own fresh budget (ADR-046), it is not repeating
    /// itself.
    model: String,
    kind: GraphQueryKind,
    target: String,
    to: Option<String>,
    max_depth: usize,
    answer: String,
}

/// Orientation answers already shown in one session (ADR-102):
/// one Boss planning round, or one `code_action` call. A repeat
/// request whose answer is already in the follow-up prompt is
/// served from here with a note and no budget charge — live, the
/// Boss sent the identical query three times and burned three of
/// its four queries learning nothing new. Near-duplicates count
/// once at max depth: same kind+target(+`to`) at a shallower or
/// equal depth is a duplicate; deeper re-answers and replaces
/// the cached answer without a second charge. Reads key on the
/// resolved content (whole file / block hash / block index /
/// missing), so spelling variants of one read dedupe too.
#[derive(Default)]
struct OrientationCache {
    graph: Vec<SeenGraphQuery>,
    /// (answering model, canonical read key, section).
    reads: Vec<(String, String, String)>,
    /// Free duplicate re-prompts spent, per answering model.
    free_duplicates: Vec<(String, u32)>,
}

impl OrientationCache {
    fn graph_lookup(&self, model: &str, query: &GraphQuery) -> GraphCacheHit {
        let target = canonical_graph_target(&query.target);
        let to = query.to.as_deref().map(canonical_graph_target);
        for seen in &self.graph {
            if seen.model == model
                && seen.kind == query.kind
                && seen.target == target
                && seen.to == to
            {
                return if query.depth <= seen.max_depth {
                    GraphCacheHit::Duplicate(seen.answer.clone())
                } else {
                    GraphCacheHit::Upgrade
                };
            }
        }
        GraphCacheHit::Miss
    }

    fn graph_cached_answer(&self, model: &str, query: &GraphQuery) -> Option<String> {
        let target = canonical_graph_target(&query.target);
        let to = query.to.as_deref().map(canonical_graph_target);
        self.graph
            .iter()
            .find(|s| s.model == model && s.kind == query.kind && s.target == target && s.to == to)
            .map(|s| s.answer.clone())
    }

    fn graph_store(&mut self, model: &str, query: &GraphQuery, answer: String) {
        let target = canonical_graph_target(&query.target);
        let to = query.to.as_deref().map(canonical_graph_target);
        if let Some(seen) = self
            .graph
            .iter_mut()
            .find(|s| s.model == model && s.kind == query.kind && s.target == target && s.to == to)
        {
            seen.max_depth = seen.max_depth.max(query.depth);
            seen.answer = answer;
        } else {
            self.graph.push(SeenGraphQuery {
                model: model.to_string(),
                kind: query.kind,
                target,
                to,
                max_depth: query.depth,
                answer,
            });
        }
    }

    fn read_lookup(&self, model: &str, key: &str) -> Option<String> {
        self.reads
            .iter()
            .find(|(m, k, _)| m == model && k == key)
            .map(|(_, _, section)| section.clone())
    }

    fn read_store(&mut self, model: &str, key: String, section: String) {
        if !self.reads.iter().any(|(m, k, _)| m == model && *k == key) {
            self.reads.push((model.to_string(), key, section));
        }
    }

    /// Charge one free duplicate re-prompt against the loop
    /// bound. Returns true when the bound is exceeded: the
    /// caller forces plan/patch-or-abort (ADR-106) instead of
    /// aborting the run — wave-21 dogfood, the Boss repeated
    /// one neighbours query and the run died before the coder
    /// ever saw the slice.
    fn note_duplicate(&mut self, model: &str, _what: &str) -> bool {
        let spent = match self.free_duplicates.iter_mut().find(|(m, _)| m == model) {
            Some((_, count)) => {
                *count += 1;
                *count
            }
            None => {
                self.free_duplicates.push((model.to_string(), 1));
                1
            }
        };
        spent > MAX_FREE_DUPLICATE_ORIENTATION
    }
}

/// Per-`code_action` orientation state (ADR-037/046/055/102):
/// per-model budgets, accumulated sections, and the dedupe
/// cache, threaded through every re-prompt of the call.
#[derive(Default)]
struct OrientationSession {
    rounds: Vec<(String, OrientationBudget)>,
    sections: Vec<String>,
    cache: OrientationCache,
    /// ADR-106: models already sent the patch-or-abort denial
    /// in this call. A further orientation ask from one of them
    /// ends the step with a structured abort instead of another
    /// denial round.
    forced_models: Vec<String>,
}

/// What one read round resolved to: the workspace-relative label the
/// event log and re-prompt carry, the section inlined into the
/// re-prompt, and whether real file content was inlined (`false` for
/// the missing / not-a-regular-file re-prompt, ADR-042).
struct ReadInline {
    file: String,
    section: String,
    found: bool,
    /// Canonical identity of the resolved content (ADR-102):
    /// whole-file / block / block-index / missing, keyed on the
    /// content hash where content was inlined, so spelling
    /// variants of one read dedupe against each other.
    key: String,
}

/// A read request after workspace confinement and the secret-file
/// denylist have been applied (ADR-042). `relative` is always the
/// workspace-relative path shown to the model and the event log —
/// never an absolute host path. `canonical` is the resolved file to
/// read, so a symlink is followed only after its target has been
/// proven to stay inside the workspace.
enum ReadTarget {
    File {
        relative: PathBuf,
        canonical: PathBuf,
    },
    Missing {
        relative: PathBuf,
    },
    NotFile {
        relative: PathBuf,
    },
}

impl LiveRouterPlanner {
    pub fn new(repo_root: &Path) -> Self {
        Self::with_config(LivePlannerConfig::default_for(repo_root))
    }

    pub fn with_config(config: LivePlannerConfig) -> Self {
        let experience = ExperienceStore::load(&config.repo_root);
        let initial_cost = config.initial_cost_micros;
        // Seed sticky fallbacks from the previous segment (ADR-049),
        // keeping only entries the current role map still names:
        // the primary itself or a chain member, never an external
        // role. A stale entry (the operator edited the map between
        // segments) is history, not an instruction.
        let initial_fallbacks: BTreeMap<String, String> = config
            .initial_fallback_models
            .iter()
            .filter(|(role, model)| {
                let primary = config.role_models.get(*role);
                primary.map(String::as_str) != Some(va_core::agent_roles::EXTERNAL_MODEL)
                    && (primary == Some(*model)
                        || config
                            .role_fallbacks
                            .get(*role)
                            .is_some_and(|chain| chain.contains(model)))
            })
            .map(|(role, model)| (role.clone(), model.clone()))
            .collect();
        // ADR-111: seed deadline-sizing latency from the
        // Router-advertised p50 (`latency_p50_ms`) when stated.
        // It is the Router's measurement, labelled advertised in
        // the signals; the first real attempt on a model
        // overwrites it with this run's own wall latency.
        // Absent advertisement seeds nothing — unobserved stays
        // unobserved, exactly as ADR-106.
        let advertised_latency_ms: BTreeMap<String, u64> = config
            .model_signals
            .iter()
            .filter_map(|(model, signals)| {
                signals
                    .latency_p50_ms
                    .filter(|n| *n > 0)
                    .map(|n| (model.clone(), n))
            })
            .collect();
        Self {
            config,
            step_index: 0,
            repomap_rendered: None,
            repomap_render_key: None,
            repomap_dirty: false,
            repomap_map: None,
            resolved_edges: Vec::new(),
            graph_attempted_fingerprint: None,
            last_diagnostics: Vec::new(),
            last_cost_micros: 0,
            last_latency_ms: 0,
            last_tok_per_sec: None,
            last_backend: None,
            last_model_call: None,
            models: BTreeMap::new(),
            fallback_models: initial_fallbacks,
            budget_downgraded: BTreeSet::new(),
            total_cost_micros: initial_cost,
            role_cost_spent: BTreeMap::new(),
            event_sink: None,
            run_id: String::new(),
            event_clock: None,
            cancel_file: None,
            deadline: None,
            large_slice_summary: None,
            large_slice_max_bytes: 0,
            observed_latency_ms: advertised_latency_ms,
            action_role: None,
            plan_targets: Vec::new(),
            plan_remainder_files: Vec::new(),
            boss_done: false,
            verification_emitted: false,
            canonical_verification_emitted: false,
            canonical_test_emitted: false,
            selected_test_emitted: false,
            changed_files: BTreeSet::new(),
            test_selection_force_full: false,
            last_test_selection: None,
            completion_reviews: 0,
            completion_review_rejections: 0,
            pending_completion_missing: Vec::new(),
            pending_actions: VecDeque::new(),
            last_patch: None,
            failed_verifications: BTreeMap::new(),
            response_files: std::collections::HashSet::new(),
            last_failure_detail: None,
            stagnation_strategy: None,
            last_patch_shape: Vec::new(),
            experience,
            run_experience: None,
            prompt_usage: BTreeMap::new(),
            graph_query_count: 0,
            code_read_count: 0,
            duplicate_orientation_count: 0,
            atomic_step_count: 0,
            format_failure_streak: 0,
            format_failure_step: 0,
            transport_retry_spent_ms: 0,
            transport_retry_step: 0,
            plan_recipe: None,
            plan_atomic: None,
            plan_parallel_groups: Vec::new(),
            parallel_step_count: 0,
            parallel_child: false,
            pending_parallel_failure: None,
            atomic_rollbacks: BTreeSet::new(),
            pending_atomic_failure: None,
            layers: HarnessLayers::base(),
            offline_patched: false,
        }
    }

    pub fn with_mock_actions(repo_root: &Path, actions: Vec<Action>) -> Self {
        let mut config = LivePlannerConfig::default_for(repo_root);
        config.mock_actions = Some(actions);
        Self::with_config(config)
    }

    pub fn with_verification_command(mut self, cmd: impl Into<String>) -> Self {
        self.config.verification_command = Some(cmd.into());
        self
    }

    /// Attach a live event sink for an agent run (ADR-024). The clock
    /// starts here, so event `at_ms` is milliseconds since just before
    /// the run.
    pub fn with_event_sink(mut self, sink: EventSink) -> Self {
        self.event_sink = Some(sink);
        self.event_clock = Some(std::time::Instant::now());
        self
    }

    /// Stamp this run id on every emitted event.
    pub fn with_run_id(mut self, run_id: impl Into<String>) -> Self {
        self.run_id = run_id.into();
        self
    }

    /// Cancel marker file: when it exists the next completion refuses
    /// with `EngineError::Cancelled`.
    pub fn with_cancel_file(mut self, path: std::path::PathBuf) -> Self {
        self.cancel_file = Some(path);
        self
    }

    /// Seed per-role spend (micro-dollars) from a previous run segment,
    /// so per-role caps bound a resumed run as a whole.
    pub fn with_role_cost_spent(mut self, spent: BTreeMap<String, u64>) -> Self {
        self.role_cost_spent = spent;
        self
    }

    /// Seed per-role usage from a previous segment (ADR-111), so
    /// a resumed run's totals bound the whole logical run, like
    /// seeded spend. Empty for a fresh run.
    pub fn with_prompt_usage(mut self, usage: BTreeMap<String, RolePromptUsage>) -> Self {
        self.prompt_usage = usage;
        self
    }

    /// Spend by role so far, for run records and resume seeding.
    pub fn role_cost_spent(&self) -> &BTreeMap<String, u64> {
        &self.role_cost_spent
    }

    /// Emit one event to the sink, if one is attached. Never panics.
    fn emit(&mut self, kind: AgentEventKind, session: &Session) {
        let Some(sink) = self.event_sink.as_mut() else {
            return;
        };
        let at_ms = self
            .event_clock
            .map(|t| t.elapsed().as_millis() as u64)
            .unwrap_or(0);
        let event = AgentEvent::new(self.run_id.clone(), self.step_index as u32, at_ms, kind);
        sink(&event, session);
    }

    fn cancel_requested(&self) -> bool {
        self.cancel_file.as_ref().is_some_and(|p| p.exists())
    }

    /// Count one format failure in the current step (ADR-083) and
    /// refuse further recovery once the budget is spent. A format
    /// failure is a reply the harness cannot use as its role's
    /// envelope: unparseable or truncated JSON (counted in
    /// `complete_json` / `truncation_recovery`, truncation keeping
    /// its distinct recovery branch), an empty action, or a
    /// malformed read (counted in `interpret_code_value`). The
    /// streak is per step and consecutive: `note_format_success`
    /// (a usable envelope) resets it, and a streak left over from
    /// an earlier step is dropped here before counting, so it
    /// never taxes a later step. Below the cap this returns `Ok`
    /// and the existing one-shot recovery proceeds exactly as
    /// before; at the cap it emits one `FormatBudgetExhausted`
    /// event and returns the typed error — no further completion
    /// is placed for this step, and the cost/prompt bytes of the
    /// calls already placed stay counted (they were counted in
    /// `complete`, before parsing).
    fn note_format_failure(
        &mut self,
        role: &str,
        detail: &str,
        session: &Session,
    ) -> Result<(), EngineError> {
        if self.format_failure_step != self.step_index {
            self.format_failure_step = self.step_index;
            self.format_failure_streak = 0;
        }
        self.format_failure_streak = self.format_failure_streak.saturating_add(1);
        if self.format_failure_streak < MAX_CONSECUTIVE_FORMAT_FAILURES {
            return Ok(());
        }
        let failures = self.format_failure_streak;
        self.emit(
            AgentEventKind::FormatBudgetExhausted {
                role: role.to_string(),
                failures,
                detail: detail.to_string(),
            },
            session,
        );
        Err(EngineError::FormatBudgetExhausted(format!(
            "format budget exhausted: {failures} consecutive format failures in one step \
             (last: {detail}) — change the role's model or plan a smaller step, then resume"
        )))
    }

    /// A reply parsed into a usable envelope for its role
    /// (ADR-083): the consecutive format-failure streak resets.
    /// Mere JSON parseability is not enough — an empty action
    /// parses and still counts as a failure — so this is called
    /// where the envelope is accepted: a Boss plan, a completion
    /// review judgment, and the usable code outcomes (patches,
    /// rewrite, read, done, explicit abort).
    fn note_format_success(&mut self) {
        self.format_failure_streak = 0;
        self.format_failure_step = self.step_index;
    }

    /// Whether one role's cap already tripped.
    pub fn role_cap_exceeded(&self, role: &str) -> bool {
        match self.config.role_cost_caps.get(role) {
            Some(cap) if *cap > 0 => self.role_cost_spent.get(role).copied().unwrap_or(0) >= *cap,
            _ => false,
        }
    }

    /// Enforce the caps and the cancel marker before a completion for
    /// `role`: run-wide cap, then the role's cap, then cancellation.
    /// Emits a `cost_exceeded` event on a cap trip so the run log shows
    /// which budget fired, for which role, at what spend.
    /// Deadline reserve (ADR-036): refuse to START a model completion
    /// when less than one configured per-call completion timeout for
    /// this role (ADR-065 resolution; 180 s by default) remains before
    /// the run deadline. A call started with less time than its own
    /// timeout can only overrun the deadline — the evidence is todo
    /// step 2f, which started 1 s before the deadline and burned a
    /// full model-call chain past it. No deadline means no reserve
    /// (the historical behaviour). This gate runs once per
    /// `complete()` — a new completion (a repair re-prompt, a read
    /// round, the next step's call) is new model work and is gated;
    /// the transport retry and fallback attempts *inside* one
    /// completion are a continuation of work already started, so they
    /// are not re-gated by the full reserve but clamped instead (see
    /// `attempt_timeout_ms`, ADR-065). `steps` is best-effort here —
    /// the engine overwrites it with the completed step count when
    /// the error surfaces from `next_action`; outside a run (`ask`)
    /// it is 0.
    /// ADR-106: milliseconds left before the run deadline, if
    /// one is set.
    fn deadline_remaining_ms(&self) -> Option<u64> {
        self.deadline.map(|deadline| {
            deadline
                .saturating_duration_since(std::time::Instant::now())
                .as_millis() as u64
        })
    }

    /// ADR-106: the deadline is tight for `role` when less than
    /// twice the current model's observed call latency remains
    /// — one more slow call plus its follow-up may not fit.
    /// Unobserved models are never tight: no data, no shrink.
    fn deadline_tight_for(&mut self, role: &str) -> bool {
        let Some(remaining) = self.deadline_remaining_ms() else {
            return false;
        };
        let model = self.resolve_model(role);
        match self.observed_latency_ms.get(&model) {
            Some(&observed) if observed > 0 => remaining < observed.saturating_mul(2),
            _ => false,
        }
    }

    fn check_deadline_reserve(&self, role: &str) -> Result<(), EngineError> {
        let Some(deadline) = self.deadline else {
            return Ok(());
        };
        let remaining = deadline.saturating_duration_since(std::time::Instant::now());
        if remaining < std::time::Duration::from_millis(self.configured_call_timeout_ms(role)) {
            return Err(EngineError::DeadlineReserve {
                steps: (self.step_index as u32).saturating_sub(1),
                remaining_ms: remaining.as_millis() as u64,
            });
        }
        Ok(())
    }

    /// The timeout one completion attempt actually gets (ADR-065):
    /// the role's configured timeout, clamped to the time left before
    /// the run deadline minus the finalization reserve, so a hung
    /// retry or fallback attempt cannot eat past the deadline. When
    /// only the reserve (or less) remains, the attempt does not start
    /// and the run ends with the deadline error naming the remaining
    /// milliseconds — the same `DeadlineReserve` outcome (and
    /// `deadline_exceeded` kind) as the start gate. The first attempt
    /// of a completion that passed the start gate with ample time
    /// gets its full configured timeout.
    fn attempt_timeout_ms(&self, role: &str, model: &str) -> Result<u64, EngineError> {
        // ADR-108: stretch for an observed-slow model unless the
        // operator set the timeout explicitly for this role.
        let explicit = self.config.call_timeout_ms.is_some()
            || self.config.role_call_timeout_ms.contains_key(role);
        let configured = adaptive_call_timeout_ms(
            self.configured_call_timeout_ms(role),
            self.observed_latency_ms.get(model).copied(),
            explicit,
        );
        let Some(deadline) = self.deadline else {
            return Ok(configured);
        };
        let remaining_ms = deadline
            .saturating_duration_since(std::time::Instant::now())
            .as_millis() as u64;
        deadline_clamped_timeout_ms(configured, Some(remaining_ms)).ok_or(
            EngineError::DeadlineReserve {
                steps: (self.step_index as u32).saturating_sub(1),
                remaining_ms,
            },
        )
    }

    fn check_caps(&mut self, role: &str, session: &Session) -> Result<(), EngineError> {
        if self.cancel_requested() {
            return Err(EngineError::Cancelled {
                steps: self.step_index as u32,
            });
        }
        if self.cost_cap_exceeded() {
            self.emit(
                AgentEventKind::CostExceeded {
                    role: Some(role.to_string()),
                    spent_micros: self.total_cost_micros,
                    cap_micros: self.config.max_cost_micros,
                    scope: "run".to_string(),
                },
                session,
            );
            return Err(EngineError::CostCapExceeded {
                role: None,
                spent: self.total_cost_micros,
                cap: self.config.max_cost_micros,
            });
        }
        if self.role_cap_exceeded(role) {
            let spent = self.role_cost_spent.get(role).copied().unwrap_or(0);
            let cap = self.config.role_cost_caps[role];
            self.emit(
                AgentEventKind::CostExceeded {
                    role: Some(role.to_string()),
                    spent_micros: spent,
                    cap_micros: cap,
                    scope: "role".to_string(),
                },
                session,
            );
            return Err(EngineError::CostCapExceeded {
                role: Some(role.to_string()),
                spent,
                cap,
            });
        }
        Ok(())
    }

    pub fn config(&self) -> &LivePlannerConfig {
        &self.config
    }

    pub fn mode(&self) -> ExecutionMode {
        self.config.mode
    }

    pub fn language(&self) -> LanguageLens {
        self.config.language.resolve(&self.config.repo_root)
    }

    /// Model used by the independent judge role (display / audit).
    pub fn judge_model(&self) -> Option<String> {
        if let Some(m) = &self.config.judge_model {
            return Some(m.clone());
        }
        self.models.get("judge").cloned()
    }

    /// Cumulative Router spend for this planner (micro-dollars), summed
    /// over every completion that reported cost telemetry.
    pub fn total_cost_micros(&self) -> u64 {
        self.total_cost_micros
    }

    /// Per-role prompt/completion byte accounting (ADR-075). Only
    /// roles that actually sent a completion appear.
    pub fn prompt_usage(&self) -> &BTreeMap<String, RolePromptUsage> {
        &self.prompt_usage
    }

    /// Prompt/completion accounting summed over every role.
    pub fn prompt_usage_total(&self) -> RolePromptUsage {
        let mut total = RolePromptUsage::default();
        for usage in self.prompt_usage.values() {
            total.add(usage);
        }
        total
    }

    /// Orientation counters: (graph queries answered, code reads
    /// inlined) across every role (ADR-097).
    pub fn orientation_counts(&self) -> (u32, u32) {
        (self.graph_query_count, self.code_read_count)
    }

    /// Duplicate orientation requests answered from cache with
    /// no budget charge (ADR-102).
    pub fn duplicate_orientation_count(&self) -> u32 {
        self.duplicate_orientation_count
    }

    /// Atomic steps declared so far (ADR-098).
    pub fn atomic_step_count(&self) -> u32 {
        self.atomic_step_count
    }

    /// Parallel steps declared so far (ADR-119).
    pub fn parallel_step_count(&self) -> u32 {
        self.parallel_step_count
    }

    /// Last graph test-selection decision (ADR-099):
    /// (selected, total, reason).
    pub fn last_test_selection(&self) -> Option<&(usize, usize, String)> {
        self.last_test_selection.as_ref()
    }

    /// Resolved role → model map for the roles actually used so far.
    /// Only roles the run resolved appear here — never a guess.
    pub fn models_used(&self) -> &BTreeMap<String, String> {
        &self.models
    }

    /// Roles currently on a sticky fallback: role -> model in use.
    /// Seeded from the run record on resume and updated by both
    /// fallback paths (ADR-049); the run record persists it via
    /// the `FallbackUsed` event.
    pub fn fallback_models(&self) -> &BTreeMap<String, String> {
        &self.fallback_models
    }

    /// Roles budget-downgraded in this segment (ADR-064). The model
    /// each role landed on is in `fallback_models` — a downgrade is
    /// sticky through the same map a transport fallback uses.
    pub fn budget_downgraded_roles(&self) -> &BTreeSet<String> {
        &self.budget_downgraded
    }

    /// Whether the cumulative spend already reached the configured cap.
    /// A cap of 0 means "no cap" and never trips.
    pub fn cost_cap_exceeded(&self) -> bool {
        self.config.max_cost_micros > 0 && self.total_cost_micros >= self.config.max_cost_micros
    }

    /// Reasoning effort for a role: the role map's value wins over the
    /// run-wide setting.
    fn effort_for(&self, role: &str) -> ReasoningEffort {
        let configured = self
            .config
            .role_effort
            .get(role)
            .copied()
            .unwrap_or(self.config.reasoning_effort);
        if configured != ReasoningEffort::Auto {
            return configured;
        }
        // ADR-109: Auto used to omit `reasoning_effort`, leaving
        // the provider default in charge. Live dogfood (wave 23):
        // reasoning models burned 60 KB of reasoning on a 12 KB
        // coder prompt and timed out on both chain links, while
        // the same task at low effort answered in seconds. The
        // harness asks bounded JSON questions; effort is sized
        // by role, and an explicit role/run setting always wins.
        // `resolve_for_model` still omits the field for model
        // classes that reject it.
        // Low, not Medium, even for Boss: live, one upstream
        // 502s on `medium` while answering `low` in ~1 s, and
        // a bounded plan needs no deep trace. An operator who
        // wants deeper Boss reasoning sets it explicitly.
        match role {
            "boss" | "code" | "debug" | "judge" => ReasoningEffort::Low,
            _ => ReasoningEffort::Auto,
        }
    }

    /// The output cap for one role's model call, resolved in precedence
    /// order (ADR-027): the per-call override first, then the role's own
    /// map value, then [`DEFAULT_MAX_TOKENS`]. The result is always a
    /// concrete number: every model call the planner places carries an
    /// explicit `max_tokens`, so no provider silently applies its own
    /// small default (that is what truncated Lightning's patch JSON in
    /// the 2026-12-09 live trial, when the wire carried `null`). The
    /// JSON-repair re-prompt goes through `complete`, so it gets the
    /// same cap as the call it repairs; the debug rewrite path is the
    /// same call too. Effort is deliberately not consulted here:
    /// effort says how much a model thinks, this caps total output.
    fn effective_max_tokens(&self, role: &str) -> u32 {
        self.config
            .max_tokens
            .or_else(|| self.config.role_max_tokens.get(role).copied())
            .unwrap_or_else(|| role_default_max_tokens(role))
    }

    /// The configured per-call completion timeout for one role,
    /// resolved in precedence order (ADR-065): the run-wide per-call
    /// override first, then the role's own map value, then the
    /// `timeout_ms` default (180 s). This is the timeout before the
    /// deadline clamp (`attempt_timeout_ms`); the JSON-repair
    /// re-prompt and every retry/fallback attempt resolve it the same
    /// way, by construction.
    fn configured_call_timeout_ms(&self, role: &str) -> u64 {
        self.config
            .call_timeout_ms
            .or_else(|| self.config.role_call_timeout_ms.get(role).copied())
            .unwrap_or(self.config.timeout_ms)
    }

    /// Access the generated repository symbol map text.
    pub fn repomap(&self) -> Option<&str> {
        self.repomap_rendered.as_deref()
    }

    /// Feed pinned diagnostics from compiler failure to the planner.
    pub fn set_diagnostics(&mut self, diags: Vec<PinnedDiagnostic>) {
        self.last_diagnostics = diags;
    }

    /// Start a new task: strict reset-to-base for all harness surfaces.
    pub fn begin_task(&mut self) {
        self.layers.reset_to_base();
        self.step_index = 0;
        self.plan_targets.clear();
        self.plan_parallel_groups.clear();
        self.pending_parallel_failure = None;
        self.plan_remainder_files.clear();
        self.boss_done = false;
        self.verification_emitted = false;
        self.canonical_verification_emitted = false;
        self.canonical_test_emitted = false;
        self.selected_test_emitted = false;
        self.changed_files.clear();
        self.test_selection_force_full = false;
        self.last_test_selection = None;
        self.completion_reviews = 0;
        self.completion_review_rejections = 0;
        self.pending_completion_missing.clear();
        self.pending_actions.clear();
        self.last_diagnostics.clear();
        self.last_patch = None;
        self.failed_verifications.clear();
        self.response_files.clear();
        self.offline_patched = false;
        self.last_failure_detail = None;
        self.stagnation_strategy = None;
        self.last_patch_shape.clear();
        self.action_role = None;
        self.format_failure_streak = 0;
        self.format_failure_step = 0;
        self.transport_retry_spent_ms = 0;
        self.transport_retry_step = 0;
        self.plan_recipe = None;
        self.plan_atomic = None;
        self.atomic_rollbacks.clear();
        self.pending_atomic_failure = None;
        // A new task re-reads the run records (ADR-067): runs that
        // finished since the last task are history for this one.
        self.run_experience = None;
        // ADR-096: the live graph survives task boundaries;
        // `ensure_repomap` stat-sweeps and incrementally
        // refreshes before any planning use, so a new task
        // never plans on stale hashes — and does not pay a
        // full rescan for an unchanged workspace either.
        self.repomap_dirty = true;
    }

    /// The EXPERIENCE section for the Boss plan prompt (ADR-067):
    /// the last finished runs in this workspace, rendered once per
    /// task and cached. Empty when no prior run finished, leaving
    /// the prompt byte-identical to the pre-ADR-067 prompt.
    fn run_experience_section(&mut self) -> String {
        if self.run_experience.is_none() {
            self.run_experience = Some(crate::experience::run_experience_section(
                &self.config.repo_root,
                &self.run_id,
            ));
        }
        self.run_experience.clone().unwrap_or_default()
    }

    /// Model-authored patches are the only live path; nothing is synthesized.
    fn is_live(&self) -> bool {
        !self.config.offline_mock && self.config.mock_actions.is_none()
    }

    fn ensure_repomap(&mut self) {
        // ADR-096 live graph: check-on-use. First use scans;
        // every later planning round stat-sweeps and rescans
        // only changed files, so external edits and landed
        // patches are picked up without a watcher thread and
        // without the old full rescan. The rendered map is
        // rebuilt only when the generation moved (or a patch
        // marked it dirty and the sweep confirms movement).
        if self.repomap_map.is_none() {
            self.repomap_map = Some(RepoMap::scan(&self.config.repo_root));
        } else if let Some(map) = &mut self.repomap_map {
            map.refresh_incremental();
        }
        // ADR-100 ranked render: over budget the graph decides
        // what survives (task-mentioned first, then hubs by
        // exact/resolved degree). Re-render only when the
        // generation, the task, or the resolved-edge set moved.
        let task = self.task_text();
        let key = (
            self.repomap_map.as_ref().map(|m| m.generation).unwrap_or(0),
            hash_str(&task),
            self.resolved_edges.len(),
        );
        if self.repomap_rendered.is_none() || self.repomap_render_key != Some(key) {
            if let Some(map) = &self.repomap_map {
                self.repomap_rendered = Some(map.render_ranked(
                    self.config.repomap_token_budget,
                    &[],
                    Some(&task),
                    &self.resolved_edges,
                ));
            }
            self.repomap_render_key = Some(key);
        }
        self.repomap_dirty = false;
    }

    /// ADR-082 resolved-edge attempt, once per graph
    /// fingerprint: cache-first, time-boxed, failure falls
    /// back to text edges with a `GraphSource` note.
    /// `VIBE_RUST_ANALYZER_TIMEOUT_MS=0` disables it.
    fn ensure_resolved_edges(&mut self, session: &Session) {
        self.ensure_repomap();
        let Some(map) = &self.repomap_map else {
            return;
        };
        let fingerprint = map.fingerprint();
        if self.graph_attempted_fingerprint == Some(fingerprint) {
            return;
        }
        self.graph_attempted_fingerprint = Some(fingerprint);
        self.resolved_edges.clear();
        let timeout_ms: u64 = std::env::var("VIBE_RUST_ANALYZER_TIMEOUT_MS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(15_000);
        if timeout_ms == 0 {
            self.emit(
                AgentEventKind::GraphSource {
                    source: "text".to_string(),
                    note: "rust-analyzer disabled by VIBE_RUST_ANALYZER_TIMEOUT_MS=0".to_string(),
                },
                session,
            );
        } else if let Some(cached) = load_graph_cache(&self.config.repo_root, fingerprint) {
            let count = cached.len();
            self.resolved_edges = cached;
            self.emit(
                AgentEventKind::GraphSource {
                    source: "rust-analyzer-cache".to_string(),
                    note: format!("{count} resolved edges from fingerprint cache"),
                },
                session,
            );
        } else {
            let Some(map) = &self.repomap_map else {
                return;
            };
            match rust_analyzer_edges(
                &self.config.repo_root,
                map,
                std::time::Duration::from_millis(timeout_ms),
            ) {
                Ok(edges) => {
                    store_graph_cache(&self.config.repo_root, fingerprint, &edges);
                    let count = edges.len();
                    self.resolved_edges = edges;
                    self.emit(
                        AgentEventKind::GraphSource {
                            source: "rust-analyzer".to_string(),
                            note: format!("{count} resolved edges via SCIP"),
                        },
                        session,
                    );
                }
                Err(reason) => {
                    self.emit(
                        AgentEventKind::GraphSource {
                            source: "text".to_string(),
                            note: format!("{reason}; text edges carry the plan"),
                        },
                        session,
                    );
                }
            }
        }
    }

    /// Answer one model graph query from the live graph
    /// (ADR-096), emitting the `GraphQuery` event. The graph
    /// is refreshed first, so the answer never describes a
    /// workspace that has already moved.
    fn graph_query_answer(
        &mut self,
        role: &str,
        session: &Session,
        query: &GraphQuery,
        round: u32,
        max_bytes: usize,
        count_toward_total: bool,
    ) -> String {
        self.ensure_resolved_edges(session);
        let (answer, generation) = match &self.repomap_map {
            Some(map) => (
                map.query_graph(query, max_bytes, &self.resolved_edges),
                map.generation,
            ),
            None => (
                "GRAPH QUERY unavailable: no repository map\n".to_string(),
                0,
            ),
        };
        if count_toward_total {
            self.graph_query_count += 1;
        }
        self.emit(
            AgentEventKind::GraphQuery {
                role: role.to_string(),
                round,
                kind: query.kind.as_str().to_string(),
                target: query.target.clone(),
                depth: query.depth as u32,
                generation,
                answer_bytes: answer.len(),
                duplicate: false,
            },
            session,
        );
        answer
    }

    /// Emit the structured duplicate note for a graph query
    /// served from the orientation cache (ADR-102): the event
    /// log says the repeat happened and was uncharged, and the
    /// charged-query counter does not move.
    fn emit_duplicate_graph_query(
        &mut self,
        role: &str,
        session: &Session,
        query: &GraphQuery,
        round: u32,
        answer_bytes: usize,
    ) {
        self.duplicate_orientation_count += 1;
        let generation = self.repomap_map.as_ref().map(|m| m.generation).unwrap_or(0);
        self.emit(
            AgentEventKind::GraphQuery {
                role: role.to_string(),
                round,
                kind: query.kind.as_str().to_string(),
                target: query.target.clone(),
                depth: query.depth as u32,
                generation,
                answer_bytes,
                duplicate: true,
            },
            session,
        );
    }

    /// ADR-099: blast-radius section for the Boss prompt —
    /// graph-decided scope replacing the ADR-082 edge list.
    /// Byte-bounded; empty when no unique seed is near.
    fn boss_edge_section(&mut self, session: &Session) -> String {
        self.ensure_resolved_edges(session);
        let Some(map) = &self.repomap_map else {
            return String::new();
        };
        let task = self.task_text();
        let tier = self.role_tier("code");
        let (_, tier_files) = tier.step_caps();
        let (_, atomic_files) = tier.atomic_step_caps();
        let rendered =
            map.render_blast_radius(&task, &self.resolved_edges, 1024, tier_files, atomic_files);
        // ADR-100: dependency cycles ride along only when the
        // task touches a cycle member (bounded, else empty).
        let cycles = map.render_cycles_near(&task, &self.resolved_edges, 512);
        let combined = format!("{rendered}{cycles}");
        if combined.is_empty() {
            String::new()
        } else {
            format!("{combined}\n")
        }
    }

    fn task_text(&self) -> String {
        if let Some(prompt) = &self.config.task_prompt {
            return prompt.clone();
        }
        let path = self.config.repo_root.join(".ai").join("active_task.md");
        std::fs::read_to_string(path).unwrap_or_else(|_| {
            "No .ai/active_task.md found. Inspect the repository and report done.".to_string()
        })
    }

    /// Whether the TASK section of the code prompt carried a real
    /// task text, as opposed to `task_text`'s fallback placeholder
    /// (no task_prompt and no readable `.ai/active_task.md`) or an
    /// empty string. Mirrors `task_text`'s source precedence
    /// exactly, so the two can never disagree about what was
    /// inlined. This is the provably-false precondition for the
    /// abort re-prompt (ADR-041): only when a real task was inlined
    /// is a "no ticket in the prompt" abort claim false.
    fn task_inlined(&self) -> bool {
        if let Some(prompt) = &self.config.task_prompt {
            return !prompt.trim().is_empty();
        }
        let path = self.config.repo_root.join(".ai").join("active_task.md");
        std::fs::read_to_string(path).is_ok_and(|text| !text.trim().is_empty())
    }

    /// Fresh working set from every patch on the current branch.
    fn working_set(&self, session: &Session) -> Vec<WorkingSetEntry> {
        let path = match session.current_path() {
            Ok(p) => p,
            Err(_) => return Vec::new(),
        };
        let mut entries: Vec<WorkingSetEntry> = Vec::new();
        for id in path {
            let Some(node) = session.get(id) else {
                continue;
            };
            let NodeKind::Patch { path: rel, .. } = &node.kind else {
                continue;
            };
            if entries.iter().any(|e| &e.path == rel) {
                continue;
            }
            let full = self.config.repo_root.join(rel);
            let Ok(content) = std::fs::read_to_string(&full) else {
                continue;
            };
            let mut entry = WorkingSetEntry::new(rel.clone());
            for block in segment_blocks(&content).into_iter().take(32) {
                entry = entry.with_block(block.hash, block.start_line, block.end_line);
            }
            entries.push(entry);
        }
        entries
    }

    fn system_prompt(&self, role: &str) -> String {
        let language = self.language();
        let mut out = String::new();
        out.push_str("# Vibe Assembly\n");
        // The contract is scoped to the role being called, not only
        // to the configured mode (ADR-047): a Boss planning call
        // inside Code mode must not be told to implement the ticket,
        // and a Chat call must not inherit a writer contract.
        // Code/Debug keep the mode contract (Code/Web/Debug carry
        // the writing specialization); unknown roles keep the
        // historical mode contract.
        let contract = match role {
            "boss" => {
                "Plan the next step of the TASK: identify the exact files and blocks needed                  and the verification command that proves it. Never write production code."
            }
            "chat" => ExecutionMode::Chat.contract(),
            "judge" => {
                "Independently review the proposed change against the TASK, its authorized                  targets, and the verification evidence. Never approve a failing verification."
            }
            "agent" => {
                "Document what the evidence proves, clearly and durably. Never invent features                  and never change production code."
            }
            "code" if self.config.mode == ExecutionMode::Chat => ExecutionMode::Code.contract(),
            _ => self.config.mode.contract(),
        };
        out.push_str(contract);
        out.push_str("\n\n");
        out.push_str(&format!(
            "Language: {}. Verification: {}\n",
            language.label(),
            language.verification_command(&self.config.repo_root)
        ));
        // Patch guardrails and the judge note are writer/reviewer
        // apparatus; Boss, Chat, and Agent do not receive them.
        if matches!(role, "code" | "debug" | "judge") || !matches!(role, "boss" | "chat" | "agent")
        {
            out.push_str("Language guardrails (a patch that violates one will be rejected):\n");
            for (token, message) in language.guardrails() {
                out.push_str(&format!("- `{token}` - {message}\n"));
            }
            for (token, message) in self.config.mode.mode_guardrails() {
                out.push_str(&format!("- `{token}` - {message}\n"));
            }
            // ADR-078: the judge note restates the guardrails for
            // writers; only the judge role receives it.
            if role == "judge" {
                out.push_str("\nJudge note: ");
                out.push_str(language.judge_note());
                out.push('\n');
            }
        }
        if role == "chat" || !self.config.mode.allows_writes() {
            out.push_str(
                "\nREAD-ONLY MODE: never emit patches. Answer questions and propose plans only.\n",
            );
        }
        out.push_str("\n<harness_surfaces>\n");
        // ADR-081: a Strong coder/debug gets the light surfaces;
        // every other role/tier renders exactly as before.
        out.push_str(&self.layers.render_for_role_tier(role, self.role_tier(role)));
        out.push_str("</harness_surfaces>\n");
        let experience = self
            .experience
            .render_precondition(language.as_str(), self.config.mode.as_str());
        if !experience.is_empty() {
            out.push('\n');
            out.push_str(&experience);
        }
        out
    }

    /// The strength tier of a role's model (ADR-081): operator pin
    /// first, then the tier derived from Router-advertised signals
    /// for the model the role will actually call (pinned model,
    /// sticky fallback, role map, resolution cache, assignment
    /// hint — the `resolve_model` precedence, read without
    /// resolving), then a parameter count in that model's id.
    /// No pin, no signals and no id figure is Standard: today's
    /// caps and prompt, byte-identical. An external role has no
    /// coder to size for and reports Standard.
    pub fn role_tier(&self, role: &str) -> StrengthTier {
        if let Some(tier) = self.config.role_tier_overrides.get(role) {
            return *tier;
        }
        let model = self
            .config
            .model
            .as_deref()
            .or_else(|| self.fallback_models.get(role).map(String::as_str))
            .or_else(|| self.config.role_models.get(role).map(String::as_str))
            .or_else(|| self.models.get(role).map(String::as_str))
            .or_else(|| self.config.role_model_hints.get(role).map(String::as_str));
        let Some(model) = model else {
            return StrengthTier::Standard;
        };
        if model == va_core::agent_roles::EXTERNAL_MODEL {
            return StrengthTier::Standard;
        }
        // ADR-113: a local target's tier is stated from its own id
        // (unknown size is Weak) — Router signals never describe it,
        // and the Standard absence default must not inflate it.
        if let Some(inner) = local_model_id(model) {
            return local_model_tier(inner);
        }
        let signals = self
            .config
            .model_signals
            .get(model)
            .cloned()
            .unwrap_or_default();
        signals.derive(model).unwrap_or(StrengthTier::Standard)
    }

    /// Resolve the model for a role: pinned override, agent role map,
    /// router assignment cache, per-mode file, live router assignment,
    /// local combo file, then a conservative default.
    fn resolve_model(&mut self, role: &str) -> String {
        if let Some(model) = &self.config.model {
            let model = model.clone();
            self.models.insert(role.to_string(), model.clone());
            return model;
        }
        // A role that fell back mid-run stays on its fallback: the
        // primary just failed, so returning to it would repeat the
        // failure on the next step. Checked before the role map, which
        // still wins for a role that never fell back.
        if let Some(model) = self.fallback_models.get(role) {
            let model = model.clone();
            self.models.insert(role.to_string(), model.clone());
            return model;
        }
        // The agent role map (`.ai/agent_roles.json`) is an explicit
        // operator choice for this role; it wins over the allocator, the
        // router assignment, and the per-mode file alike.
        if let Some(model) = self.config.role_models.get(role) {
            let model = model.clone();
            self.models.insert(role.to_string(), model.clone());
            return model;
        }
        if let Some(model) = self.models.get(role) {
            return model.clone();
        }
        // Per-mode override: `.ai/models/<mode>.txt` or `.ai/model_<mode>.txt`.
        // This lets an operator pin a different model for Code/Web/Chat/Debug
        // without touching the global combo or the router assignment.
        let mode = self.config.mode.as_str();
        for candidate in [
            self.config
                .repo_root
                .join(".ai")
                .join("models")
                .join(format!("{mode}.txt")),
            self.config
                .repo_root
                .join(".ai")
                .join(format!("model_{mode}.txt")),
        ] {
            if let Ok(raw) = std::fs::read_to_string(candidate) {
                if let Some(model) = first_model_line(&raw) {
                    self.models.insert(role.to_string(), model.clone());
                    return model;
                }
            }
        }
        let ctx = RequestContext {
            role: Some(role.to_string()),
            node_id: None,
            profile: Some(self.config.mode.as_str().to_string()),
            is_retry: false,
            reasoning_effort: ReasoningEffort::Auto,
        };
        // A malformed endpoint override (ADR-057) makes no call at
        // all — not even to the default Router. `complete` refuses
        // the run with the reason; model resolution for reporting
        // falls through to the combo files below.
        let assignment = if self.config.endpoint_error.is_some() {
            va_core::router_client::RouterAssignment::offline(
                "invalid router endpoint (see endpoint_error)",
            )
        } else {
            fetch_assignment_with_context(
                &self.config.router_host,
                self.config.router_port,
                &self.config.router_assignment_path,
                &self.config.auth,
                &ctx,
                self.config.timeout_ms.min(2_000),
            )
        };
        if assignment.status == RouterStatus::Live {
            for r in &assignment.roles {
                self.models.insert(r.mode.clone(), r.model.clone());
                // ADR-081: record the assignment's tier signals so
                // later planning rounds size steps for the model
                // each role will actually call.
                self.config
                    .role_model_hints
                    .insert(r.mode.clone(), r.model.clone());
                self.config
                    .model_signals
                    .entry(r.model.clone())
                    .or_default()
                    .merge(ModelSignals {
                        class: r.class.clone(),
                        context_window: r.context_window,
                        ticket_size: r.recommended_ticket_size.clone(),
                        stated_tier: r.stated_tier,
                        coding_strength_permille: r.coding_strength_permille,
                        family: r.family.clone(),
                        free: r.free,
                        supports_tools: r.supports_tools,
                        latency_p50_ms: r.latency_p50_ms,
                        ..ModelSignals::default()
                    });
                if let Some(p50) = r.latency_p50_ms.filter(|n| *n > 0) {
                    self.observed_latency_ms
                        .entry(r.model.clone())
                        .or_insert(p50);
                }
            }
            if let Some(model) = self.models.get(role) {
                return model.clone();
            }
            if let Some(first) = assignment.roles.first() {
                return first.model.clone();
            }
        }
        let combo = self.config.repo_root.join(".ai").join("model_combo.txt");
        let example = self
            .config
            .repo_root
            .join(".ai")
            .join("model_combo.example.txt");
        for path in [combo, example] {
            if let Ok(raw) = std::fs::read_to_string(path) {
                if let Some(model) = first_model_line(&raw) {
                    return model;
                }
            }
        }
        "gpt-4o-mini".to_string()
    }

    /// The role's candidate models in chain order: the primary, then
    /// the fallback chain, de-duplicated keeping first occurrence.
    /// `current` is the model `resolve_model` just returned for the
    /// role. Before any fallback the current model IS the primary.
    /// After a fallback the primary is recovered from the role map
    /// when it came from there; when it came from the assignment /
    /// per-mode file / combo, the sticky fallback has overwritten
    /// the resolution cache and the primary is no longer
    /// recoverable — but it is also already passed, so the chain
    /// order alone is the canonical order from there. A pinned
    /// `--model` and an external role have exactly one candidate:
    /// the pin wins entirely, and an external role never calls a
    /// model. This is the single candidate list both fallback
    /// paths walk — completion failures in `complete` (ADR-032)
    /// and refusal loops in `code_action` (ADR-044) — so the two
    /// can never disagree about who is next, and neither can walk
    /// backwards to a candidate an earlier fallback already passed
    /// (the list is sliced from the current position, never rebuilt
    /// as sticky-model-plus-whole-chain).
    fn canonical_role_candidates(&self, role: &str, current: &str) -> Vec<String> {
        if self.config.model.is_some()
            || self.config.role_models.get(role).map(String::as_str)
                == Some(va_core::agent_roles::EXTERNAL_MODEL)
        {
            return vec![current.to_string()];
        }
        let mut candidates: Vec<String> = Vec::new();
        if self.fallback_models.contains_key(role) {
            if let Some(primary) = self.config.role_models.get(role) {
                candidates.push(primary.clone());
            }
        } else {
            candidates.push(current.to_string());
        }
        if let Some(chain) = self.config.role_fallbacks.get(role) {
            for model in chain {
                if !candidates.contains(model) {
                    candidates.push(model.clone());
                }
            }
        }
        if !candidates.iter().any(|m| m == current) {
            candidates.insert(0, current.to_string());
        }
        candidates
    }

    /// The candidates a new completion for `role` may still try:
    /// the canonical list sliced from the current model's position
    /// onward. Candidates before the current position already
    /// failed or refused earlier in the run and are never retried.
    fn remaining_role_candidates(&mut self, role: &str) -> Vec<String> {
        let current = self.resolve_model(role);
        let canonical = self.canonical_role_candidates(role, &current);
        match canonical.iter().position(|m| m == &current) {
            Some(pos) => canonical[pos..].to_vec(),
            // Unreachable: `canonical_role_candidates` guarantees
            // the current model is present. Fail closed on it alone
            // rather than inventing a chain.
            None => vec![current],
        }
    }

    /// Advance `role` to the next candidate after the current model
    /// that is not in `refused`, for a failure that is not a
    /// completion error — today the ADR-044 refusal loop, where the
    /// parsed abort outcome never reaches `complete`'s fallback
    /// machinery. Emits the existing `FallbackUsed` event with
    /// `reason` and makes the switch sticky exactly as a completion
    /// fallback does, so later steps resolve to the new model.
    /// Returns the new model, or `None` when no candidate remains
    /// (no chain, a pinned model, or every later candidate already
    /// refused in this step).
    fn advance_role_fallback(
        &mut self,
        role: &str,
        session: &Session,
        reason: &str,
        refused: &[String],
    ) -> Option<String> {
        let current = self.resolve_model(role);
        let canonical = self.canonical_role_candidates(role, &current);
        let pos = canonical.iter().position(|m| m == &current)?;
        let next = canonical[pos + 1..]
            .iter()
            .find(|m| !refused.contains(m))?
            .clone();
        self.emit(
            AgentEventKind::FallbackUsed {
                role: role.to_string(),
                failed_model: current,
                reason: reason.to_string(),
                next_model: next.clone(),
            },
            session,
        );
        // Sticky: later steps resolve to the fallback, not back to
        // the model that just refused.
        self.fallback_models.insert(role.to_string(), next.clone());
        self.models.insert(role.to_string(), next.clone());
        Some(next)
    }

    /// The known price of one model (ADR-064): the Router-advertised
    /// pricing map when it names the model, else 0 for an id that is
    /// free by construction (`:free` suffix, `free`, `daily-free` —
    /// the same evidence `is_free_model` uses without a catalogue),
    /// else `None`: unknown, never guessed.
    fn known_price_micros(&self, model: &str) -> Option<u64> {
        // ADR-113: a local target is zero-cost by construction.
        if is_local_model(model) {
            return Some(0);
        }
        if let Some(price) = self.config.model_pricing_micros.get(model) {
            return Some(*price);
        }
        if model.ends_with(":free") || model == "free" || model == "daily-free" {
            return Some(0);
        }
        None
    }

    /// Choose the budget-downgrade target among the candidates after
    /// the current model (ADR-064), or `None` to stay. The returned
    /// basis is what the event records:
    /// - `pricing`: the current model's price is known and at least
    ///   one candidate's known price is strictly cheaper — the
    ///   cheapest such candidate wins (earliest in the chain on a
    ///   tie). Candidates with unknown prices are not chosen over a
    ///   proven-cheaper one: unproven is not cheaper.
    /// - `chain_order`: pricing is wholly unknown (current and every
    ///   candidate) — the last candidate wins, on the stated
    ///   assumption that the operator ordered the chain
    ///   dear-to-cheap. Assumed, not proven; the event says so.
    ///
    /// Partial knowledge with no proven-cheaper candidate (current
    /// known but nothing known-cheaper, or current unknown while
    /// candidates are priced) stays: switching then would be a
    /// guess dressed as a saving.
    fn choose_budget_downgrade(
        &self,
        current: &str,
        rest: &[String],
    ) -> Option<(String, &'static str)> {
        if rest.is_empty() {
            return None;
        }
        let current_price = self.known_price_micros(current);
        let priced: Vec<(&String, Option<u64>)> = rest
            .iter()
            .map(|m| (m, self.known_price_micros(m)))
            .collect();
        if let Some(current_price) = current_price {
            let cheapest = priced
                .iter()
                .filter_map(|(model, price)| price.map(|p| (*model, p)))
                .filter(|(_, price)| *price < current_price)
                .min_by_key(|(_, price)| *price);
            return cheapest.map(|(model, _)| (model.clone(), "pricing"));
        }
        if priced.iter().all(|(_, price)| price.is_none()) {
            return rest.last().map(|model| (model.clone(), "chain_order"));
        }
        None
    }

    /// Budget downgrade (ADR-064), evaluated at the start of a
    /// code/debug completion — lazily, per role, so a role the run
    /// never calls again is never switched and a boss call that
    /// crosses the threshold downgrades code/debug at their next
    /// call, not mid-step. Fires only on measured spend: the total
    /// accumulates solely from completion cost telemetry (plus the
    /// measured spend seeded from a previous segment), so a run
    /// whose calls report no cost — or report 0 — never reaches a
    /// nonzero 80% and never downgrades; the caps then behave
    /// exactly as before. The trigger is the run-wide cap only: a
    /// per-role cap that trips first keeps its existing refusal
    /// (checked here so no downgrade event precedes that refusal),
    /// and spend already at/over the run-wide cap refuses in
    /// `check_caps` as today instead of downgrading pointlessly.
    /// Boss/judge/chat/agent are never downgraded — planning and
    /// judgment quality is what the remaining budget is for. A
    /// pinned `--model` and an external role have a single
    /// candidate, so they cannot downgrade either. The switch is
    /// sticky through `fallback_models`, the same map a transport
    /// fallback uses: the downgraded model becomes the role's
    /// candidate head, and if it then fails transport the existing
    /// chain walks forward from its position (candidates after it,
    /// possibly dearer, remain as cover; candidates before it —
    /// including the expensive model just left — are never
    /// retried). When the target is the last candidate there is no
    /// cover left and a transport failure exhausts the chain, the
    /// honest price of the cheapest seat. Once per role per
    /// segment: a role with no cheaper candidate now is
    /// re-evaluated at its next call (a transport fallback may
    /// have moved it somewhere downgradeable), but a role that
    /// downgraded never downgrades again this segment.
    fn maybe_budget_downgrade(&mut self, role: &str, session: &Session) {
        if !matches!(role, "code" | "debug") || self.budget_downgraded.contains(role) {
            return;
        }
        let cap = self.config.max_cost_micros;
        let spent = self.total_cost_micros;
        // 80% of a nonzero cap, measured spend only, not yet at the
        // cap itself. u128 so a huge cap cannot overflow the ratio.
        if cap == 0 || spent == 0 || spent >= cap || (spent as u128) * 5 < (cap as u128) * 4 {
            return;
        }
        if self.role_cap_exceeded(role) {
            return;
        }
        let current = self.resolve_model(role);
        let canonical = self.canonical_role_candidates(role, &current);
        let Some(pos) = canonical.iter().position(|m| m == &current) else {
            return;
        };
        let Some((target, basis)) = self.choose_budget_downgrade(&current, &canonical[pos + 1..])
        else {
            return;
        };
        self.emit(
            AgentEventKind::BudgetDowngrade {
                role: role.to_string(),
                from_model: current,
                to_model: target.clone(),
                spent_micros: spent,
                cap_micros: cap,
                basis: basis.to_string(),
            },
            session,
        );
        self.fallback_models
            .insert(role.to_string(), target.clone());
        self.models.insert(role.to_string(), target);
        self.budget_downgraded.insert(role.to_string());
    }

    fn complete(
        &mut self,
        role: &str,
        user_prompt: &str,
        session: &Session,
    ) -> Result<String, EngineError> {
        Ok(self
            .complete_with_delivery(role, user_prompt, session, None)?
            .0)
    }

    /// `complete` with an optional delta sink (ADR-116, chat
    /// only). With a sink, plain-HTTP OpenAI-wire attempts
    /// request SSE streaming and emit deltas as they arrive;
    /// every other shape — https, Anthropic wire, a provider
    /// answering JSON anyway — is synchronous and says so in
    /// the returned [`ChatDelivery`]. A stream that fails
    /// after emitting deltas is never retried or fallen back:
    /// the user already saw partial text, and a second answer
    /// would silently replace it.
    fn complete_with_delivery(
        &mut self,
        role: &str,
        user_prompt: &str,
        session: &Session,
        mut sink: Option<&mut dyn FnMut(&str)>,
    ) -> Result<(String, ChatDelivery), EngineError> {
        // Deltas emitted to the sink across all attempts of
        // this completion; >0 forbids retry/fallback.
        let mut emitted_chunks = 0usize;
        // An external role is done by the calling agent, not by a model:
        // Assembly never places a completion for it. This fires before
        // any network call, so an external Boss refuses fast even when
        // the Router is down — the refusal is about the role, not the
        // network. (A pinned `--model` never overrides this: the role
        // map's explicit `external` is the operator's statement that
        // the caller owns the role.)
        if self.config.role_models.get(role).map(String::as_str)
            == Some(va_core::agent_roles::EXTERNAL_MODEL)
        {
            return Err(EngineError::Aborted(format!(
                "role `{role}` is external: planning/execution for this role is done by the calling agent, not by a model call inside Assembly — set a model for `{role}` in .ai/agent_roles.json, or have the caller perform this step"
            )));
        }
        // Malformed Router endpoint override (ADR-057): refuse before
        // any network call — including the assignment fetch inside
        // `resolve_model` — rather than silently completing against
        // the default Router the operator did not choose. The wording
        // matches no fallback-eligible class, so neither the fallback
        // chain nor auto-resume retries it.
        // ADR-113: a role whose pinned/mapped model is a local target
        // never touches the Router first, so a malformed Router
        // override does not refuse it; a later Router fallback
        // candidate is refused at its own attempt below, before any
        // call to the default endpoint.
        let local_primary = self
            .config
            .model
            .as_deref()
            .or_else(|| self.config.role_models.get(role).map(String::as_str))
            .is_some_and(is_local_model);
        if let Some(e) = &self.config.endpoint_error {
            if !local_primary {
                return Err(EngineError::Aborted(format!(
                    "invalid router endpoint: {e} — fix or unset the named VIBE_ROUTER_* variable; no completion was sent"
                )));
            }
        }
        // Deadline reserve (ADR-036): refuse to start a completion when
        // less than one configured per-call timeout for this role
        // remains. This sits before `resolve_model` on purpose — the
        // assignment fetch is a network call too, and a refused step
        // must not touch the network at all. Inside the attempt loop
        // the retry/fallback attempts are not re-gated by this full
        // reserve; their timeouts are clamped to the deadline instead
        // (ADR-065, `attempt_timeout_ms`).
        self.check_deadline_reserve(role)?;
        // Budget downgrade (ADR-064): at 80% of the run-wide cap,
        // code/debug switch to a cheaper configured fallback for
        // the remaining steps. Evaluated before candidate
        // selection so this very call already uses the downgraded
        // model; a no-op for every other role and below threshold.
        self.maybe_budget_downgrade(role, session);
        let messages = [
            ChatMessage::system(self.system_prompt(role)),
            ChatMessage::user(user_prompt),
        ];
        // Candidates in order: the current model, then the rest of
        // the role's fallback chain after it (see
        // `canonical_role_candidates`). A pinned `--model` wins
        // entirely, so it has no chain (the pin is the operator's
        // whole answer for the role), and candidates an earlier
        // fallback already passed are never retried.
        let mut candidates = self.remaining_role_candidates(role);
        // ADR-106 deadline-aware call sizing: when the time
        // left is under twice the current model's observed
        // latency, prefer a fallback observed to be faster
        // (this completion only; stickiness still belongs to
        // real fallbacks). Unobserved fallbacks are not
        // assumed faster — wave-20's fallback was itself the
        // slow model. And a call whose observed latency cannot
        // finish inside the remaining time minus the
        // finalization reserve is not started at all.
        if let Some(remaining) = self.deadline_remaining_ms() {
            if let Some(current) = candidates.first().cloned() {
                if let Some(&observed) = self.observed_latency_ms.get(&current) {
                    if observed > 0 && remaining < observed.saturating_mul(2) {
                        let faster = candidates[1..]
                            .iter()
                            .filter_map(|m| {
                                self.observed_latency_ms
                                    .get(m)
                                    .filter(|&&lat| lat > 0 && lat < observed)
                                    .map(|&lat| (lat, m.clone()))
                            })
                            .min();
                        if let Some((lat, faster_model)) = faster {
                            self.emit(
                                AgentEventKind::DeadlineSizing {
                                    role: role.to_string(),
                                    detail: format!(
                                        "remaining {remaining} ms < 2x observed {observed} ms for {current}; preferring faster observed fallback {faster_model} ({lat} ms) for this call"
                                    ),
                                },
                                session,
                            );
                            candidates.retain(|m| *m != faster_model);
                            candidates.insert(0, faster_model);
                        } else if remaining
                            <= observed.saturating_add(DEADLINE_FINALIZATION_RESERVE_MS)
                        {
                            self.emit(
                                AgentEventKind::DeadlineSizing {
                                    role: role.to_string(),
                                    detail: format!(
                                        "not starting call: remaining {remaining} ms cannot cover observed {observed} ms for {current} plus the finalization reserve"
                                    ),
                                },
                                session,
                            );
                            return Err(EngineError::DeadlineReserve {
                                steps: (self.step_index as u32).saturating_sub(1),
                                remaining_ms: remaining,
                            });
                        }
                    }
                }
            }
        }
        // ADR-091: the transport-retry budget is per planner
        // step. Reset lazily when the step moved on; the first
        // attempt of each completion is never charged, so a
        // legitimately slow model keeps its full call timeout
        // and only retry/fallback wait counts against the cap.
        if self.transport_retry_step != self.step_index {
            self.transport_retry_step = self.step_index;
            self.transport_retry_spent_ms = 0;
        }
        let mut tried: Vec<String> = Vec::new();
        let mut candidate = 0;
        let mut attempt_number = 0usize;
        let mut last_transport_error = String::new();
        loop {
            let model = candidates[candidate].clone();
            tried.push(model.clone());
            let mut retried = false;
            // ADR-113 candidate routing, decided before any wire
            // attempt so a refused candidate counts no call: a local
            // target with no accepted endpoint fails closed as
            // fallback-eligible (the chain may still walk to a Router
            // model, and the `local:` id is never sent to the Router);
            // a Router candidate under a malformed endpoint override
            // refuses outright instead of calling the default Router.
            let outcome = if is_local_model(&model) && self.config.local_endpoint.is_none() {
                Err(format!(
                    "connect: local target `{model}` has no accepted Vibe Local endpoint — start Vibe Local and accept it with `vibe-assembly-agent doctor --accept-local`, or map the role to a Router model"
                ))
            } else if !is_local_model(&model) && self.config.endpoint_error.is_some() {
                let e = self.config.endpoint_error.clone().unwrap_or_default();
                return Err(EngineError::Aborted(format!(
                    "invalid router endpoint: {e} — fix or unset the named VIBE_ROUTER_* variable; no completion was sent"
                )));
            } else {
                loop {
                    // Caps and cancel: checked before every completion
                    // (including the retry and every fallback attempt), so a
                    // run that already spent its budget — or was cancelled —
                    // places no further calls. A single call can still
                    // overshoot its cap: its price is only known after it
                    // returns.
                    self.check_caps(role, session)?;
                    // Deadline-aware attempt timeout (ADR-065): every
                    // attempt — first, transport retry, fallback — gets
                    // the configured timeout clamped to the time left
                    // before the deadline minus the finalization reserve,
                    // so a hung retry cannot eat past the deadline; when
                    // only the reserve remains the attempt does not start
                    // and the run ends on the deadline error. (The full
                    // ADR-036 reserve gated starting this completion, at
                    // entry above; re-gating a continuation attempt by a
                    // whole call timeout would throw away a fallback that
                    // could still answer inside the time left.)
                    let mut attempt_timeout_ms = self.attempt_timeout_ms(role, &model)?;
                    // ADR-091: every attempt after this completion's
                    // first — same-model retry or fallback candidate —
                    // is charged to the step's retry budget and its
                    // timeout is clamped to what remains. With nothing
                    // left, no further attempt is placed: the run
                    // stops structured instead of burning another
                    // full call timeout per chain link (the wave-10
                    // live eval waited 734 s this way: 180 s first +
                    // retry + fallback + fallback-retry).
                    let charged_to_retry_budget = attempt_number > 0;
                    if charged_to_retry_budget {
                        let remaining = self
                            .config
                            .transport_retry_budget_ms
                            .saturating_sub(self.transport_retry_spent_ms);
                        if remaining == 0 {
                            return Err(self.transport_retry_budget_error(
                                role,
                                &tried,
                                &last_transport_error,
                                session,
                            ));
                        }
                        attempt_timeout_ms = attempt_timeout_ms.min(remaining);
                    }
                    attempt_number += 1;
                    let attempt_started = std::time::Instant::now();
                    let ctx = RequestContext {
                        role: Some(role.to_string()),
                        node_id: session.head(),
                        profile: Some(self.config.mode.as_str().to_string()),
                        is_retry: retried
                            || !self.last_diagnostics.is_empty()
                            || self.last_failure_detail.is_some(),
                        reasoning_effort: self.effort_for(role),
                    };
                    // ADR-075 measurement seam: this attempt is about to
                    // be sent, so its prompt bytes count — retries and
                    // fallback candidates included, because each one
                    // really re-sends the whole prompt.
                    {
                        let usage = self.prompt_usage.entry(role.to_string()).or_default();
                        usage.calls = usage.calls.saturating_add(1);
                        usage.system_bytes = usage
                            .system_bytes
                            .saturating_add(messages[0].content.len() as u64);
                        usage.user_bytes = usage
                            .user_bytes
                            .saturating_add(messages[1].content.len() as u64);
                    }
                    // ADR-113: a local target routes to the accepted Vibe
                    // Local endpoint with the inner model id on the wire
                    // and the local token as bearer — the Router endpoint,
                    // wire format, and credentials never see it. The
                    // endpoint's presence was checked before the attempt
                    // loop; the fallback arm is unreachable by construction
                    // and fails closed rather than guessing a destination.
                    // Otherwise the wire format selects the client: OpenAI
                    // chat completions for the router / OpenAI-shaped
                    // providers, the Anthropic Messages client for direct
                    // Anthropic providers. `tls` picks the WinHTTP HTTPS
                    // transport in either case.
                    // ADR-116: with a delta sink, plain-HTTP
                    // OpenAI-wire attempts stream; everything
                    // else is synchronous with the reason
                    // stated in the delivery. Without a sink
                    // this is exactly the historical path.
                    let sync_delivery = |reason: &str| ChatDelivery::Synchronous {
                        reason: reason.to_string(),
                    };
                    let decision = streaming_decision(
                        self.config.tls && local_model_id(&model).is_none(),
                        if local_model_id(&model).is_some() {
                            WireFormat::OpenAi
                        } else {
                            self.config.wire_format
                        },
                    );
                    let want_stream = sink.is_some() && decision == StreamingDecision::Stream;
                    let completion: Result<(ChatCompletion, ChatDelivery), String> = if let Some(
                        inner,
                    ) =
                        local_model_id(&model)
                    {
                        match &self.config.local_endpoint {
                                Some((host, port)) => {
                                    let auth = RouterAuth {
                                        bearer: local_token(),
                                        api_key: None,
                                    };
                                    if want_stream {
                                        let sink_ref = sink.as_deref_mut().expect("want_stream");
                                        let mut counting = |text: &str| {
                                            emitted_chunks += 1;
                                            sink_ref(text);
                                        };
                                        chat_completion_streaming(
                                            host,
                                            *port,
                                            "/v1/chat/completions",
                                            &auth,
                                            &ctx,
                                            inner,
                                            &messages,
                                            self.config.temperature,
                                            Some(self.effective_max_tokens(role)),
                                            attempt_timeout_ms,
                                            &mut counting,
                                        )
                                        .map(|streamed| {
                                            let delivery = if streamed.streamed {
                                                ChatDelivery::Streamed {
                                                    chunks: streamed.chunks,
                                                }
                                            } else {
                                                sync_delivery(
                                                    streamed
                                                        .fallback_reason
                                                        .as_deref()
                                                        .unwrap_or("provider answered synchronously"),
                                                )
                                            };
                                            (streamed.completion, delivery)
                                        })
                                    } else {
                                        chat_completion(
                                            host,
                                            *port,
                                            "/v1/chat/completions",
                                            &auth,
                                            &ctx,
                                            inner,
                                            &messages,
                                            self.config.temperature,
                                            Some(self.effective_max_tokens(role)),
                                            attempt_timeout_ms,
                                        )
                                        .map(|completion| {
                                            (completion, sync_delivery("streaming not requested"))
                                        })
                                    }
                                }
                                None => Err(format!(
                                    "connect: local target `{model}` has no accepted Vibe Local endpoint"
                                )),
                            }
                    } else {
                        match self.config.wire_format {
                            WireFormat::Anthropic => {
                                let key = self
                                    .config
                                    .auth
                                    .api_key
                                    .as_deref()
                                    .or(self.config.auth.bearer.as_deref())
                                    .unwrap_or("");
                                let reason = match &decision {
                                    StreamingDecision::Synchronous(reason) => *reason,
                                    StreamingDecision::Stream => "streaming not requested",
                                };
                                anthropic_chat_completion(
                                    &self.config.router_host,
                                    self.config.router_port,
                                    &self.config.router_path,
                                    self.config.tls,
                                    key,
                                    &ctx,
                                    &model,
                                    &messages,
                                    self.config.temperature,
                                    Some(self.effective_max_tokens(role)),
                                    attempt_timeout_ms,
                                )
                                .map(|completion| (completion, sync_delivery(reason)))
                            }
                            WireFormat::OpenAi if self.config.tls => {
                                let reason = match &decision {
                                    StreamingDecision::Synchronous(reason) => *reason,
                                    StreamingDecision::Stream => "streaming not requested",
                                };
                                chat_completion_tls(
                                    &self.config.router_host,
                                    self.config.router_port,
                                    &self.config.router_path,
                                    &self.config.auth,
                                    &ctx,
                                    &model,
                                    &messages,
                                    self.config.temperature,
                                    Some(self.effective_max_tokens(role)),
                                    attempt_timeout_ms,
                                )
                                .map(|completion| (completion, sync_delivery(reason)))
                            }
                            WireFormat::OpenAi if want_stream => {
                                let sink_ref = sink.as_deref_mut().expect("want_stream");
                                let mut counting = |text: &str| {
                                    emitted_chunks += 1;
                                    sink_ref(text);
                                };
                                chat_completion_streaming(
                                    &self.config.router_host,
                                    self.config.router_port,
                                    &self.config.router_path,
                                    &self.config.auth,
                                    &ctx,
                                    &model,
                                    &messages,
                                    self.config.temperature,
                                    Some(self.effective_max_tokens(role)),
                                    attempt_timeout_ms,
                                    &mut counting,
                                )
                                .map(|streamed| {
                                    let delivery = if streamed.streamed {
                                        ChatDelivery::Streamed {
                                            chunks: streamed.chunks,
                                        }
                                    } else {
                                        sync_delivery(
                                            streamed
                                                .fallback_reason
                                                .as_deref()
                                                .unwrap_or("provider answered synchronously"),
                                        )
                                    };
                                    (streamed.completion, delivery)
                                })
                            }
                            WireFormat::OpenAi => chat_completion(
                                &self.config.router_host,
                                self.config.router_port,
                                &self.config.router_path,
                                &self.config.auth,
                                &ctx,
                                &model,
                                &messages,
                                self.config.temperature,
                                Some(self.effective_max_tokens(role)),
                                attempt_timeout_ms,
                            )
                            .map(|completion| {
                                (completion, sync_delivery("streaming not requested"))
                            }),
                        }
                    };
                    if charged_to_retry_budget {
                        self.transport_retry_spent_ms = self
                            .transport_retry_spent_ms
                            .saturating_add(attempt_started.elapsed().as_millis() as u64);
                    }
                    // ADR-106: observed wall latency per model, every
                    // attempt, success or failure — the seam deadline
                    // sizing reads. Telemetry latency (when present)
                    // still feeds `last_latency_ms` below.
                    let attempt_latency_ms = attempt_started.elapsed().as_millis() as u64;
                    self.observed_latency_ms
                        .insert(model.clone(), attempt_latency_ms);
                    // ADR-111: per-role latency accounting + the
                    // ModelCall event, for every wire attempt success
                    // or failure. This is the record `runs show`
                    // derives calls / prompt bytes / latency from;
                    // refused calls never reach here and count
                    // nothing, exactly as ADR-075 usage.
                    {
                        let usage = self.prompt_usage.entry(role.to_string()).or_default();
                        usage.latency_ms_total =
                            usage.latency_ms_total.saturating_add(attempt_latency_ms);
                        usage.latency_ms_max = usage.latency_ms_max.max(attempt_latency_ms);
                    }
                    let call = ChatCall {
                        role: role.to_string(),
                        model: model.clone(),
                        system_bytes: messages[0].content.len() as u64,
                        user_bytes: messages[1].content.len() as u64,
                        completion_bytes: match &completion {
                            Ok((result, _)) => result.content.len() as u64,
                            Err(_) => 0,
                        },
                        latency_ms: attempt_latency_ms,
                        succeeded: completion.is_ok(),
                    };
                    self.emit(call.to_event_kind(), session);
                    self.last_model_call = Some(call);
                    match completion {
                        Ok((result, delivery)) => {
                            // ADR-075: completion bytes that came back.
                            {
                                let usage = self.prompt_usage.entry(role.to_string()).or_default();
                                usage.completion_bytes = usage
                                    .completion_bytes
                                    .saturating_add(result.content.len() as u64);
                            }
                            if let Some(cost) = result.telemetry.cost_micros {
                                self.last_cost_micros = cost;
                                self.total_cost_micros =
                                    self.total_cost_micros.saturating_add(cost);
                                let entry =
                                    self.role_cost_spent.entry(role.to_string()).or_insert(0);
                                *entry = entry.saturating_add(cost);
                                let role_total =
                                    self.role_cost_spent.get(role).copied().unwrap_or(0);
                                self.emit(
                                    AgentEventKind::Completion {
                                        role: role.to_string(),
                                        model: model.clone(),
                                        cost_micros: cost,
                                        total_cost_micros: self.total_cost_micros,
                                        role_total_cost_micros: role_total,
                                    },
                                    session,
                                );
                            }
                            if let Some(latency) = result.telemetry.latency_ms {
                                self.last_latency_ms = latency;
                            }
                            if let Some(tps) = result.telemetry.tok_per_sec {
                                self.last_tok_per_sec = Some(tps);
                            }
                            if let Some(backend) = &result.telemetry.backend {
                                self.last_backend = Some(backend.clone());
                            }
                            break Ok((result.content, delivery));
                        }
                        Err(e) => {
                            // ADR-116: partial deltas already
                            // reached the user; retrying or
                            // falling back would silently
                            // replace shown text. Fail stated.
                            if emitted_chunks > 0 {
                                break Err(format!(
                                    "stream interrupted after {emitted_chunks} chunk(s) already shown: {e}"
                                ));
                            }
                            last_transport_error = e.clone();
                            let retryable =
                                !e.contains("401") && !e.contains("403") && !e.contains("HTTP 4");
                            // ADR-091: a timeout with a fallback still
                            // untried goes straight to the fallback.
                            // Retrying the model that just hung would
                            // spend the whole retry budget re-asking
                            // it and starve the healthy candidate;
                            // quick transient faults (502, reset)
                            // keep their same-model retry.
                            // ADR-108: same for a model already
                            // observed slow even with no fallback —
                            // one longer attempt (adaptive timeout
                            // above) instead of a second slow wait.
                            let timeout_with_fallback = completion_failure_is_timeout(&e)
                                && (candidate + 1 < candidates.len()
                                    || slow_model_timeout_skips_retry(
                                        self.observed_latency_ms.get(&model).copied(),
                                    ));
                            if retried || !retryable || timeout_with_fallback {
                                break Err(e);
                            }
                            // One transparent retry for transport / 5xx faults;
                            // the second request carries X-Vibe-Retry: 1.
                            retried = true;
                        }
                    }
                }
            };
            match outcome {
                Ok(pair) => return Ok(pair),
                Err(e) => {
                    // ADR-091: a charged attempt that spent the
                    // last of the budget ends the step structured,
                    // even when chain links remain — placing the
                    // next one is exactly the unbounded burn the
                    // budget exists to stop. (An uncharged first
                    // attempt never lands here with a spent
                    // budget of its own making; earlier charged
                    // spend in the same step still counts, which
                    // is the per-step scope.)
                    if attempt_number > 1
                        && self.transport_retry_spent_ms >= self.config.transport_retry_budget_ms
                        && completion_failure_is_fallback_eligible(&e)
                    {
                        return Err(self.transport_retry_budget_error(role, &tried, &e, session));
                    }
                    // Fallback, and only for the failures it is for:
                    // rate-limits, unreachable endpoints, 5xx. Auth
                    // failures, other 4xx, scope denials and cost caps
                    // never fall back — another model on the same
                    // endpoint would fail the same way, or the failure
                    // is about the run, not the model.
                    if emitted_chunks == 0
                        && completion_failure_is_fallback_eligible(&e)
                        && candidate + 1 < candidates.len()
                    {
                        let next = candidates[candidate + 1].clone();
                        self.emit(
                            AgentEventKind::FallbackUsed {
                                role: role.to_string(),
                                failed_model: model.clone(),
                                reason: e.clone(),
                                next_model: next.clone(),
                            },
                            session,
                        );
                        // Sticky: later steps resolve to the fallback,
                        // not back to the primary that just failed.
                        self.fallback_models.insert(role.to_string(), next.clone());
                        self.models.insert(role.to_string(), next);
                        candidate += 1;
                        continue;
                    }
                    let tried_list = tried.join(", ");
                    let message =
                        format!("Vibe Router chat completion failed (tried {tried_list}): {e}");
                    // ADR-061: a fallback-eligible failure that
                    // exhausted every candidate is the upstream
                    // being unavailable; a non-eligible one (auth,
                    // other 4xx) means the upstream answered and
                    // refused, which stays a plain abort. The
                    // eligibility classifier is the planner's own
                    // (ADR-032/038), reused — not a second list.
                    return Err(if completion_failure_is_fallback_eligible(&e) {
                        EngineError::UpstreamUnavailable(message)
                    } else {
                        EngineError::Aborted(message)
                    });
                }
            }
        }
    }

    /// The structured ADR-091 stop: emit the budget event and
    /// build the typed error naming role, budget, measured
    /// retry/fallback wait, models tried, and last failure.
    /// Next action is resume-with-different-model (engine
    /// mapping): the same chain would burn the same budget.
    fn transport_retry_budget_error(
        &mut self,
        role: &str,
        tried: &[String],
        last_error: &str,
        session: &Session,
    ) -> EngineError {
        let budget_ms = self.config.transport_retry_budget_ms;
        let spent_ms = self.transport_retry_spent_ms;
        let tried_list = tried.join(", ");
        let detail = format!("tried {tried_list}; last failure: {last_error}");
        self.emit(
            AgentEventKind::TransportRetryBudgetExhausted {
                role: role.to_string(),
                budget_ms,
                spent_ms,
                detail: detail.clone(),
            },
            session,
        );
        EngineError::TransportRetryBudgetExhausted(format!(
            "transport retry budget exhausted for role `{role}` in step {}:              retry/fallback attempts waited {spent_ms} ms of the {budget_ms} ms              per-step budget ({detail}); resume with a different model or raise              limits.transport_retry_budget_ms",
            self.step_index
        ))
    }

    /// Parse one live reply into its envelope value (ADR-092):
    /// think blocks stripped, strict whole-reply parse first,
    /// then tolerant extraction of exactly one action-bearing
    /// candidate that passes repair + strict decoding (see
    /// `crate::envelope::parse_envelope_reply` for the safety
    /// bound). Every extraction is logged with the bytes
    /// discarded; a clean reply logs nothing. `None` is the
    /// existing unparseable path — format failure, JSON repair,
    /// truncation recovery — unchanged for ambiguous replies.
    fn parse_reply(
        &mut self,
        role: &str,
        kind: EnvelopeKind,
        text: &str,
        session: &Session,
    ) -> Option<Value> {
        let cleaned = va_core::router_client::strip_think_blocks(text);
        match parse_envelope_reply(kind, &cleaned) {
            ReplyParse::Strict(value) => Some(value),
            ReplyParse::Extracted(extraction) => {
                self.emit(
                    AgentEventKind::JsonExtraction {
                        role: role.to_string(),
                        discarded_bytes: extraction.discarded_bytes,
                        detail: extraction.detail,
                    },
                    session,
                );
                Some(extraction.value)
            }
            ReplyParse::Unparseable => None,
        }
    }

    /// Deterministic input repair (ADR-084) on a parsed reply:
    /// stringified JSON objects/arrays, numeric strings, and
    /// boolean strings coerced where the envelope schema expects
    /// the real type, one `InputRepair` event per coercion naming
    /// the field and the rule. Runs on every accepted reply —
    /// first try, JSON repair, truncation recovery — before the
    /// caller interprets it. Content semantics are never
    /// repaired and missing fields are never invented (see
    /// `crate::envelope`).
    fn accept_envelope(
        &mut self,
        role: &str,
        kind: EnvelopeKind,
        mut value: Value,
        session: &Session,
    ) -> Value {
        for repair in repair_envelope(kind, &mut value) {
            self.emit(
                AgentEventKind::InputRepair {
                    role: role.to_string(),
                    field: repair.field,
                    coercion: repair.coercion.to_string(),
                },
                session,
            );
        }
        value
    }

    /// Strict envelope decoding with denial-with-hint (ADR-085):
    /// after deterministic input repair, an unknown field is a
    /// structured rejection naming the field — the model gets
    /// exactly one denial re-prompt stating the sanctioned next
    /// move (re-emit with only known fields, under the same
    /// schema, original prompt repeated per ADR-054), and a
    /// repeat stops the step as `envelope_rejected`. Each
    /// rejection counts toward the ADR-083 format budget, so a
    /// rejection arriving on a streak of two fires the budget
    /// instead of spending the re-prompt. A denial reply that
    /// does not parse is likewise a format failure and stops as
    /// `envelope_rejected` naming the original field — no JSON
    /// repair is stacked on the denial re-prompt. Recorded run
    /// JSON never passes through here.
    fn accept_or_reprompt(
        &mut self,
        role: &str,
        kind: EnvelopeKind,
        prompt: &str,
        schema: &str,
        session: &Session,
        value: Value,
    ) -> Result<Value, EngineError> {
        let value = self.accept_envelope(role, kind, value, session);
        let rejection = match check_envelope(kind, &value) {
            Ok(()) => return Ok(value),
            Err(rejection) => rejection,
        };
        let detail = rejection.detail();
        self.emit(
            AgentEventKind::EnvelopeRejected {
                role: role.to_string(),
                field: rejection.field.clone(),
                detail: detail.clone(),
            },
            session,
        );
        self.note_format_failure(role, &format!("envelope rejected ({detail})"), session)?;
        let denial_prompt = follow_up_prompt(
            prompt,
            &format!(
                "Your previous reply was rejected: {detail}. \
                 Reply with ONLY JSON using exactly this schema:\n\
                 {schema}\n\
                 No prose, no markdown fences, no commentary."
            ),
        );
        let response = self.complete(role, &denial_prompt, session)?;
        let Some(value) = self.parse_reply(role, kind, &response, session) else {
            self.note_format_failure(
                role,
                &format!(
                    "denial re-prompt reply was not usable JSON (after unknown field `{}`)",
                    rejection.field
                ),
                session,
            )?;
            return Err(EngineError::EnvelopeRejected(format!(
                "{} envelope rejected ({detail}); the denial re-prompt reply was not parseable JSON: {}",
                kind.label(),
                first_line(&response)
            )));
        };
        let value = self.accept_envelope(role, kind, value, session);
        match check_envelope(kind, &value) {
            Ok(()) => Ok(value),
            Err(rejection) => {
                let detail = rejection.detail();
                self.emit(
                    AgentEventKind::EnvelopeRejected {
                        role: role.to_string(),
                        field: rejection.field.clone(),
                        detail: detail.clone(),
                    },
                    session,
                );
                self.note_format_failure(
                    role,
                    &format!("envelope rejected again ({detail})"),
                    session,
                )?;
                Err(EngineError::EnvelopeRejected(format!(
                    "{} envelope rejected after denial re-prompt: {detail}",
                    kind.label()
                )))
            }
        }
    }

    /// Complete once for `role`, parse the reply as JSON (strict,
    /// then tolerant extraction of one action-bearing envelope
    /// under ADR-092, logged with bytes discarded), and — when
    /// the reply still does not parse — re-prompt the same role
    /// once with the raw
    /// output (capped to the first 4000 characters) and the parse
    /// failure, asking for the corrected JSON only. Exactly one repair
    /// attempt per call; a second parse failure aborts with the same
    /// error shape as an unrepaired one. The repair runs inside the
    /// current step: it consumes no step from `max_steps`. It goes
    /// through `complete`, so the cost caps, the cancel marker and the
    /// fallback chain all still apply to it. One `JsonRepair` event is
    /// emitted for the attempt, recording whether it succeeded.
    ///
    /// Truncation recovery (ADR-069): a code/debug reply that looks
    /// cut off — over [`TRUNCATION_MIN_CHARS`] characters with
    /// braces/brackets (or a string) never closed — skips repair
    /// entirely and goes straight to
    /// [`Self::truncation_recovery`]: the repair prompt would cap
    /// the raw reply at 4000 characters and ask for the same giant
    /// output corrected, which truncates again (live: two wordfreq
    /// runs died at step 1 exactly this way). A smaller unparseable
    /// reply keeps the repair path unchanged — a missing bracket on
    /// a small reply is malformed, not truncated — and only if the
    /// repair reply itself comes back giant and cut off does the
    /// one recovery follow it. So per call the extra completions
    /// are bounded: at most one repair plus at most one recovery,
    /// and the giant-first-reply case spends only the recovery.
    /// Boss plan / completion-review replies never take the
    /// recovery: their schemas carry no patch replacement to
    /// shrink, so "one file, ~120 lines" would be meaningless
    /// there; their repair path is unchanged.
    fn complete_json(
        &mut self,
        role: &str,
        prompt: &str,
        schema: &str,
        session: &Session,
        kind: EnvelopeKind,
    ) -> Result<Value, EngineError> {
        let label = kind.label();
        let response = self.complete(role, prompt, session)?;
        if let Some(value) = self.parse_reply(role, kind, &response, session) {
            return self.accept_or_reprompt(role, kind, prompt, schema, session, value);
        }
        // ADR-083: an unparseable reply is a format failure,
        // counted before any recovery call is placed — at the cap
        // no repair/recovery completion is spent on this step.
        // Truncation-shaped failures count too; they keep their
        // distinct recovery branch below (ADR-069).
        let truncation = if is_patch_role(role) {
            truncation_detail(&response)
        } else {
            None
        };
        let failure_detail = truncation
            .clone()
            .unwrap_or_else(|| parse_failure_kind(&response));
        self.note_format_failure(
            role,
            &format!("{label} reply was not usable JSON ({failure_detail})"),
            session,
        )?;
        // ADR-069: a giant cut-off patch reply goes straight to
        // truncation recovery — repair would re-ask for the same
        // oversized output and truncate again. Patch roles only;
        // boss/review replies keep the repair path below.
        if let Some(detail) = truncation {
            return self.truncation_recovery(role, prompt, schema, session, kind, detail);
        }
        let detail = parse_failure_kind(&response);
        let (capped, cut) = if response.chars().count() > 4000 {
            (response.chars().take(4000).collect::<String>(), true)
        } else {
            (response.clone(), false)
        };
        let cut_note = if cut {
            " (first 4000 characters; the rest was cut off)"
        } else {
            ""
        };
        // The repair prompt carries the original prompt (ADR-054):
        // completions are stateless, so a repair that sent only
        // the raw reply would ask the model to fix JSON for a task
        // it can no longer see. The original is already in hand
        // here, so including it costs no plumbing.
        let repair_prompt = follow_up_prompt(
            prompt,
            &format!(
                "Your previous reply was not valid JSON ({detail}). Here is the raw reply{cut_note}:\n\
                 ---\n{capped}\n---\n\
                 Reply with ONLY the corrected JSON, using exactly this schema:\n\
                 {schema}\n\
                 No prose, no markdown fences, no commentary."
            ),
        );
        let repaired = self.complete(role, &repair_prompt, session)?;
        match self.parse_reply(role, kind, &repaired, session) {
            Some(value) => {
                self.emit(
                    AgentEventKind::JsonRepair {
                        role: role.to_string(),
                        attempt: 1,
                        succeeded: true,
                        detail,
                    },
                    session,
                );
                self.accept_or_reprompt(role, kind, prompt, schema, session, value)
            }
            None => {
                self.emit(
                    AgentEventKind::JsonRepair {
                        role: role.to_string(),
                        attempt: 1,
                        succeeded: false,
                        detail: detail.clone(),
                    },
                    session,
                );
                // ADR-083: the repair reply is the next consecutive
                // format failure; at the cap the truncation
                // recovery below is not spent either.
                self.note_format_failure(
                    role,
                    &format!("{label} repair reply was not usable JSON ({detail})"),
                    session,
                )?;
                // ADR-069: the first reply was small enough to
                // repair, but the repair reply itself came back
                // giant and cut off — the one recovery follows.
                // Any other second failure aborts exactly as
                // before, with no third call.
                if is_patch_role(role) {
                    if let Some(detail) = truncation_detail(&repaired) {
                        return self
                            .truncation_recovery(role, prompt, schema, session, kind, detail);
                    }
                }
                Err(EngineError::UnparseableOutput(format!(
                    "{label} returned no parseable JSON: {}",
                    first_line(&repaired)
                )))
            }
        }
    }

    /// The one truncation-recovery re-prompt (ADR-069): the
    /// code/debug reply was cut off mid-JSON because the patch was
    /// too large to finish, so ask the same role once for a
    /// smaller reply — one file, at most one patch, a replacement
    /// of at most ~120 lines, no whole-file rewrite — under the
    /// same schema, with the full original prompt repeated above
    /// the follow-up (ADR-054: completions are stateless, and the
    /// smaller patch still needs the TASK, the step scope and the
    /// blocks). The cut-off reply itself is not echoed back: it is
    /// giant, incomplete, and re-sending it would spend the budget
    /// the recovery is trying to save. Goes through `complete`,
    /// so caps, cancel, the deadline reserve and the fallback
    /// chain all apply. Exactly one attempt; a recovery reply
    /// that still does not parse aborts with the same error shape
    /// as a failed repair. One `TruncationRecovery` event records
    /// the attempt and whether it succeeded.
    fn truncation_recovery(
        &mut self,
        role: &str,
        prompt: &str,
        schema: &str,
        session: &Session,
        kind: EnvelopeKind,
        detail: String,
    ) -> Result<Value, EngineError> {
        let label = kind.label();
        let recovery_prompt = follow_up_prompt(
            prompt,
            &format!(
                "Your previous reply was cut off before the JSON finished ({detail}) — \
                 the patch was too large to complete. Reply again with a SMALLER patch:\n\
                 - Patch ONE file only, with at most one patch.\n\
                 - Keep the `replacement` to at most about 120 lines; if the step needs \
                 more than that, do the first part only and leave the rest for a later step.\n\
                 - Do not use a whole-file `rewrite` in this reply.\n\
                 Reply with ONLY the JSON, using exactly this schema:\n\
                 {schema}\n\
                 No prose, no markdown fences, no commentary."
            ),
        );
        let recovered = self.complete(role, &recovery_prompt, session)?;
        match self.parse_reply(role, kind, &recovered, session) {
            Some(value) => {
                self.emit(
                    AgentEventKind::TruncationRecovery {
                        role: role.to_string(),
                        attempt: 1,
                        succeeded: true,
                        detail,
                    },
                    session,
                );
                self.accept_or_reprompt(role, kind, prompt, schema, session, value)
            }
            None => {
                self.emit(
                    AgentEventKind::TruncationRecovery {
                        role: role.to_string(),
                        attempt: 1,
                        succeeded: false,
                        detail: detail.clone(),
                    },
                    session,
                );
                // ADR-083: the recovery reply counts like any
                // other format failure; below the cap the abort
                // shape is exactly the pre-budget one.
                self.note_format_failure(
                    role,
                    &format!("{label} truncation-recovery reply was not usable JSON ({detail})"),
                    session,
                )?;
                Err(EngineError::UnparseableOutput(format!(
                    "{label} returned no parseable JSON: {}",
                    first_line(&recovered)
                )))
            }
        }
    }

    fn boss_plan(&mut self, session: &Session) -> Result<(), EngineError> {
        let (surface, _) = session
            .context_surface_with_budget(&self.config.context)
            .map_err(|e| EngineError::Aborted(format!("context surface: {e}")))?;
        let working_set = self.working_set(session);
        // A rejecting completion review (ADR-050) hands its missing
        // items to this planning round as a clearly delimited,
        // planner-only section after the TASK. The task text itself
        // is never mutated: the code prompt renders the same TASK
        // section as before, and `task_inlined()` (the ADR-041
        // precondition) cannot be corrupted by review output. The
        // section is consumed once the Boss reply parses (below), so
        // a later planning round is not re-fed a stale list — if the
        // work is still missing, the next review says so again.
        let completion_missing_section = if self.pending_completion_missing.is_empty() {
            String::new()
        } else {
            let items = self
                .pending_completion_missing
                .iter()
                .map(|item| format!("- {item}"))
                .collect::<Vec<_>>()
                .join("\n");
            format!(
                "COMPLETION REVIEW — still missing:\n{items}\n\
                 A completion review judged the TASK incomplete for the items above. \
                 Plan the next step to implement exactly those missing items; do not \
                 reply done:true while any of them is still missing.\n\n"
            )
        };
        // The Boss plans with the workspace inventory in view
        // (ADR-052): the same bounded paths-with-sizes listing the
        // completion review judges on (ADR-050), in its lean form
        // — file heads are review-only (ADR-059), so this prompt
        // is byte-unchanged by them. Without it the
        // Boss plans blind to file state — live, after a review
        // rejection named the main.rs/report.rs stubs, it kept
        // planning steps against the already-complete model.rs
        // (listed first in the TASK) and the segment died on
        // refusal exhaustion with the stubs untouched. Sizes are
        // the evidence: a 1-line file the TASK demands behaviour
        // from is the work; a full-size file is not.
        // The Boss also plans with the workspace's run history in
        // view (ADR-067): the last finished runs' stop reasons and
        // deterministic lessons, bounded to 1 KiB, between the TASK
        // (and any completion-review missing items) and the
        // inventory. Empty when no prior run finished, so a fresh
        // workspace's prompt is byte-identical to before. Boss-only:
        // the lessons are planning decisions (step size, batching,
        // real implementations over stubs); the code prompt repeats
        // every step and already carries the STEP SCOPE line, so
        // repeating history there would spend tokens per step for
        // decisions the Boss already made.
        let experience_section = self.run_experience_section();
        // ADR-081: step size follows the coder's strength tier.
        // The Boss is told the cap it plans inside (before this,
        // slicing surprised it); enforcement below uses the same
        // numbers, so prompt and validation cannot disagree.
        let code_tier = self.role_tier("code");
        let (max_targets, max_files) = code_tier.step_caps();
        // ADR-098: the raised caps an atomic declaration may
        // use for one step, stated beside the ordinary caps so
        // prompt and validation cannot disagree.
        let (atomic_max_targets, atomic_max_files) = code_tier.atomic_step_caps();
        // A rolled-back atomic step hands its gate failure to
        // this planning round (ADR-098), consumed once the
        // reply parses, like completion-review missing items.
        let atomic_failure_section = match &self.pending_atomic_failure {
            Some(detail) => format!(
                "ATOMIC STEP ROLLED BACK — the previous atomic change failed verification after its debug round and every file was restored to its pre-step state. Do not re-declare it atomic; plan the smallest ordinary step that moves toward the TASK, or reply done:true if the TASK is already complete.\n{detail}\n\n"
            ),
            None => String::new(),
        };
        // ADR-099: blast radius near the task (<=1 KiB, empty
        // when nothing is near): graph-decided scope so related
        // files land in one step, atomic set pre-filled.
        let edge_section = self.boss_edge_section(session);
        // ADR-086: the recipe catalog (name+description lines
        // only, byte-bounded at discovery) rides the Boss prompt;
        // bodies never do. A malformed workspace recipe refuses
        // planning fail-closed, naming the file — an operator
        // error, not text to silently skip.
        let recipes = discover_recipes(&self.config.repo_root)
            .map_err(|e| EngineError::Aborted(format!("recipe catalog refused: {e}")))?;
        let catalog_section = render_catalog(&recipes);
        let prompt = format!(
            "TASK\n{}\n\n{}{}{}WORKSPACE FILES (source file paths with byte/line counts only; file contents are not shown)\n{}\n\n\
             REPOSITORY MAP (symbols bound to block hashes)\n{}\n\n{}\
             SESSION CONTEXT\n{}\n\n{}\n\
             Your job: identify the files and exact blocks needed for the next step of the task.\n\
             Reply with JSON only, no prose, using this schema:\n\
             {}\n\
             Rules:\n\
             - `block_hash` is the 4-hex short hash from the repository map.\n\
             - Never invent a hash; copy it from the map.\n\
             - Plan steps only for work the WORKSPACE FILES inventory shows is missing or stub-sized. Do not plan steps for a file that already looks complete unless the TASK demands changing it.\n\
             - If a still-missing section is present above, the plan must target exactly those items.\n\
             - Step size: at most {max_targets} targets across at most {max_files} file(s) in one step (coder tier: {code_tier}). Plan finer steps than that when the work allows; targets past the cap are deferred to later steps, not executed now.\n\
             - When BLAST RADIUS is present, its must-consider files are the graph-decided scope: keep them in the same step when the cap allows, follow its ATOMIC SUGGESTION when present, and never guess an ambiguous target.\n\
             - Orient via graph first: reply {{\"graph_query\":{{\"kind\":\"callers|callees|depends_on|used_by|neighbors\",\"target\":\"symbol-or-relative/path\",\"depth\":1}}}} with no targets (depth 1-2, max 4 queries); plan from the bounded answer. Ambiguous claims no target. For flow questions (how A reaches B) use {{\"kind\":\"path\",\"target\":\"A\",\"to\":\"B\",\"depth\":4}} (exact/resolved hops only).\n\
             - Atomic change: if the TASK changes a function signature or an enum variant (definition + sites must compile together), declare \"atomic\":{{\"symbol\":\"<defined function/type name>\",\"files\":[definition file + EVERY caller/match-site file]}} and target every atomic file in this one plan; caps raise for this step only (at most {atomic_max_targets} targets across at most {atomic_max_files} files). Every atomic file must be linked to the symbol (graph edge or reference); an unrelated or over-cap atomic declaration is rejected. Otherwise reply \"atomic\":null. Graph_query first only if you do not know the sites. A partial signature/variant change does not compile, so never plan only some of the sites.\n\
             - Parallel independent step: when this step's targets sit in different files that do not depend on each other (no shared symbols, neither file uses the other), reply \"parallel\":true and the coder calls run concurrently, one per file; the graph verifies independence and an unproven mark simply stays serial. Otherwise reply \"parallel\":false. Never mark an atomic step parallel.\n\
             - If the task is already complete, reply {{\"done\":true}}.\n\
             - If the ticket requires no code change, reply {{\"done\":true}}.\n",
            self.task_text(),
            completion_missing_section,
            atomic_failure_section,
            experience_section,
            // Lean inventory, no file heads (ADR-059).
            self.workspace_inventory(session, InventoryEvidence::Lean),
            self.repomap_rendered.as_deref().unwrap_or(""),
            edge_section,
            // ADR-053: write prompts omit recorded abort thoughts.
            surface.render_for_write_prompt(&working_set),
            catalog_section,
            BOSS_PLAN_SCHEMA,
        );

        // ADR-058: the plan reply goes through the same
        // `complete_json` repair path as code/debug (and the
        // completion review): one repair re-prompt when the reply
        // does not parse, with caps, cancel, the deadline reserve
        // and the fallback chain applying to both calls, and a
        // `JsonRepair` event under role `boss`. The repair prompt
        // repeats this prompt verbatim (ADR-054), so the model
        // fixing its JSON still sees the TASK, the inventory and
        // the plan rules. The label is `boss`, so a reply that
        // stays unparseable after repair aborts with exactly the
        // pre-ADR-058 shape (`boss returned no parseable JSON: …`,
        // carrying the repair reply's first line). Everything
        // below — done handling, target parsing, ADR-035 slicing
        // — is unchanged and judges the repaired value exactly as
        // it judged a first-try one.
        // ADR-086: the plan's `recipe` name is strict-decoded
        // against the catalog. An unknown (or non-string) recipe
        // is a structured rejection with a denial hint listing
        // the valid names; one denial re-prompt, then
        // `envelope_rejected`. Rejections count toward the
        // ADR-083 format budget. A done plan carries no recipe.
        let mut denial_hint: Option<String> = None;
        // ADR-098: the validated atomic declaration for this
        // plan, if any; caps and snapshot below key off it.
        let mut atomic_decl: Option<(String, Vec<PathBuf>)> = None;
        let mut denial_used = false;
        let mut graph_rounds = 0u32;
        let mut graph_answers: Vec<String> = Vec::new();
        // ADR-102: repeats inside this planning round are
        // answered from cache, uncharged.
        let mut graph_cache = OrientationCache::default();
        let value = loop {
            let attempt_prompt = match &denial_hint {
                None => prompt.clone(),
                Some(hint) => follow_up_prompt(&prompt, hint),
            };
            let value = self.complete_json(
                "boss",
                &attempt_prompt,
                BOSS_PLAN_SCHEMA,
                session,
                EnvelopeKind::BossPlan,
            )?;
            if value.get("done").and_then(Value::as_bool) == Some(true) {
                self.plan_recipe = None;
                break value;
            }
            // ADR-096: a graph query with no targets is
            // orientation, not a plan. Answer from the live
            // graph (bounded, confidence-labelled) and
            // re-prompt with every answer so far; at most four
            // queries per planning round. A reply carrying
            // targets plans — the query is ignored, like a
            // read combined with patches.
            let has_targets = value
                .get("targets")
                .and_then(Value::as_array)
                .is_some_and(|list| !list.is_empty());
            if !has_targets && value.get("graph_query").is_some_and(|q| !q.is_null()) {
                match parse_graph_query(value.get("graph_query")) {
                    // ADR-102: a repeat (identical, or same
                    // kind+target at no greater depth) is served
                    // from cache with a note and no budget charge
                    // — even after the budget is exhausted, since
                    // the answer is already in the prompt. A
                    // deeper repeat re-answers once at max depth,
                    // still one charge in total.
                    Ok(Some(query))
                        if !matches!(
                            graph_cache.graph_lookup(&self.resolve_model("boss"), &query),
                            GraphCacheHit::Miss
                        ) =>
                    {
                        let boss_model = self.resolve_model("boss");
                        let note = match graph_cache.graph_lookup(&boss_model, &query) {
                            GraphCacheHit::Duplicate(answer) => {
                                if graph_cache.note_duplicate(
                                    &boss_model,
                                    &format!(
                                        "graph query {} {}",
                                        query.kind.as_str(),
                                        query.target
                                    ),
                                ) {
                                    // ADR-106: duplicate loop forces
                                    // a plan, not run death.
                                    graph_rounds = MAX_BOSS_GRAPH_QUERIES;
                                    self.emit(
                                        AgentEventKind::OrientationForced {
                                            role: "boss".to_string(),
                                            model: boss_model.clone(),
                                            detail: format!(
                                                "duplicate graph query loop ({} {}); graph budget forced exhausted, plan required",
                                                query.kind.as_str(),
                                                query.target
                                            ),
                                        },
                                        session,
                                    );
                                }
                                self.emit_duplicate_graph_query(
                                    "boss",
                                    session,
                                    &query,
                                    graph_rounds,
                                    answer.len(),
                                );
                                format!(
                                    "DUPLICATE graph query ({} {} depth {}): already answered above; served from cache, no budget charged ({} of {} used). Do NOT ask it again.",
                                    query.kind.as_str(),
                                    query.target,
                                    query.depth,
                                    graph_rounds,
                                    MAX_BOSS_GRAPH_QUERIES
                                )
                            }
                            GraphCacheHit::Upgrade => {
                                let old = graph_cache.graph_cached_answer(&boss_model, &query);
                                let answer = self.graph_query_answer(
                                    "boss",
                                    session,
                                    &query,
                                    graph_rounds,
                                    2048,
                                    false,
                                );
                                // Replace the shallower answer so
                                // the prompt carries one answer per
                                // query, at max depth.
                                if let Some(old) = old {
                                    if let Some(slot) =
                                        graph_answers.iter_mut().find(|a| **a == old)
                                    {
                                        *slot = answer.clone();
                                    }
                                }
                                graph_cache.graph_store(&boss_model, &query, answer);
                                format!(
                                    "Graph query {} {} deepened to depth {}: re-answered above at max depth, still charged once in total ({} of {} used).",
                                    query.kind.as_str(),
                                    query.target,
                                    query.depth,
                                    graph_rounds,
                                    MAX_BOSS_GRAPH_QUERIES
                                )
                            }
                            GraphCacheHit::Miss => unreachable!("guarded by the match arm"),
                        };
                        denial_hint = Some(format!(
                            "Graph answers so far:\n{}\n{note} {} Reply with ONLY JSON using exactly this schema:\n{BOSS_PLAN_SCHEMA}\nNo prose, no markdown fences, no commentary.",
                            graph_answers.join("\n"),
                            if graph_rounds >= MAX_BOSS_GRAPH_QUERIES {
                                "Graph query budget is now exhausted: do NOT send graph_query again. Reply with a plan carrying non-empty targets now.".to_string()
                            } else {
                                "Plan the next step from these answers, or ask a DIFFERENT graph_query.".to_string()
                            }
                        ));
                        continue;
                    }
                    Ok(Some(query)) if graph_rounds < MAX_BOSS_GRAPH_QUERIES => {
                        graph_rounds += 1;
                        let answer = self.graph_query_answer(
                            "boss",
                            session,
                            &query,
                            graph_rounds,
                            2048,
                            true,
                        );
                        graph_cache.graph_store(
                            &self.resolve_model("boss"),
                            &query,
                            answer.clone(),
                        );
                        if !graph_answers.contains(&answer) {
                            graph_answers.push(answer);
                        }
                        denial_hint = Some(format!(
                            "Graph answers so far:\n{}\n{} Reply with ONLY JSON using exactly this schema:\n{BOSS_PLAN_SCHEMA}\nNo prose, no markdown fences, no commentary.",
                            graph_answers.join("\n"),
                            if graph_rounds >= MAX_BOSS_GRAPH_QUERIES {
                                "Graph query budget is now exhausted: do NOT send graph_query again. Reply with a plan carrying non-empty targets now.".to_string()
                            } else {
                                format!(
                                    "Plan the next step from these answers, or ask another graph_query ({} of {} used). Repeating a query already answered is served from cache and charges nothing, but wastes a call — do not repeat.",
                                    graph_rounds, MAX_BOSS_GRAPH_QUERIES
                                )
                            }
                        ));
                        continue;
                    }
                    Ok(_) => {
                        let detail = format!(
                            "graph query budget exhausted ({MAX_BOSS_GRAPH_QUERIES} per planning round); plan from the answers already given"
                        );
                        self.emit(
                            AgentEventKind::EnvelopeRejected {
                                role: "boss".to_string(),
                                field: "graph_query".to_string(),
                                detail: detail.clone(),
                            },
                            session,
                        );
                        self.note_format_failure(
                            "boss",
                            &format!("envelope rejected ({detail})"),
                            session,
                        )?;
                        if denial_used {
                            return Err(EngineError::EnvelopeRejected(format!(
                                "boss envelope rejected after denial re-prompt: {detail}"
                            )));
                        }
                        denial_used = true;
                        denial_hint = Some(format!(
                            "Your previous reply was rejected: {detail}. Graph answers so far:\n{}\nDo NOT send graph_query again. Reply with a plan carrying non-empty targets now, using ONLY JSON with exactly this schema:\n{BOSS_PLAN_SCHEMA}\nNo prose, no markdown fences, no commentary.",
                            graph_answers.join("\n")
                        ));
                        continue;
                    }
                    Err(detail) => {
                        self.emit(
                            AgentEventKind::EnvelopeRejected {
                                role: "boss".to_string(),
                                field: "graph_query".to_string(),
                                detail: detail.clone(),
                            },
                            session,
                        );
                        self.note_format_failure(
                            "boss",
                            &format!("envelope rejected ({detail})"),
                            session,
                        )?;
                        if denial_used {
                            return Err(EngineError::EnvelopeRejected(format!(
                                "boss envelope rejected after denial re-prompt: {detail}"
                            )));
                        }
                        denial_used = true;
                        denial_hint = Some(format!(
                            "Your previous reply was rejected: {detail}. Reply with ONLY JSON using exactly this schema:\n{BOSS_PLAN_SCHEMA}\nNo prose, no markdown fences, no commentary."
                        ));
                        continue;
                    }
                }
            }
            let valid = recipe_names(&recipes).join(", ");
            let chosen = match value.get("recipe") {
                None | Some(Value::Null) => Ok(None),
                Some(Value::String(name)) => match recipes.iter().find(|r| &r.name == name) {
                    Some(recipe) => Ok(Some(recipe.clone())),
                    None => Err(format!(
                        "unknown recipe `{name}`; valid recipes: {valid}; name one of those or reply \"recipe\":null"
                    )),
                },
                Some(_) => Err(format!(
                    "recipe must be a recipe name or null; valid recipes: {valid}"
                )),
            };
            // ADR-098: an atomic declaration is validated
            // against the graph and the tier's atomic caps
            // before the plan is accepted; an unjustified or
            // over-cap declaration is a structured rejection
            // whose hint names the sanctioned next move, one
            // denial re-prompt, then `envelope_rejected` —
            // exactly the recipe path.
            let chosen = chosen
                .map_err(|detail| ("recipe", detail))
                .and_then(|recipe| {
                    self.validate_atomic_declaration(&value, code_tier)
                        .map(|atomic| (recipe, atomic))
                        .map_err(|detail| ("atomic", detail))
                });
            match chosen {
                Ok((recipe, atomic)) => {
                    if let Some(recipe) = &recipe {
                        self.emit(
                            AgentEventKind::RecipeAttached {
                                name: recipe.name.clone(),
                                source: recipe.source.clone(),
                            },
                            session,
                        );
                    }
                    self.plan_recipe = recipe;
                    atomic_decl = atomic;
                    break value;
                }
                Err((field, detail)) => {
                    self.emit(
                        AgentEventKind::EnvelopeRejected {
                            role: "boss".to_string(),
                            field: field.to_string(),
                            detail: detail.clone(),
                        },
                        session,
                    );
                    self.note_format_failure(
                        "boss",
                        &format!("envelope rejected ({detail})"),
                        session,
                    )?;
                    if denial_used {
                        return Err(EngineError::EnvelopeRejected(format!(
                            "boss envelope rejected after denial re-prompt: {detail}"
                        )));
                    }
                    denial_used = true;
                    denial_hint = Some(format!(
                        "Your previous reply was rejected: {detail}. \
                         Reply with ONLY JSON using exactly this schema:\n\
                         {BOSS_PLAN_SCHEMA}\n\
                         No prose, no markdown fences, no commentary."
                    ));
                }
            }
        };
        // ADR-083: a parsed Boss plan with a valid recipe choice
        // is a usable envelope; the format-failure streak resets
        // before the code call.
        self.note_format_success();
        // The missing-items section reached the Boss and its reply
        // parsed: consume it (see the section's construction above).
        self.pending_completion_missing.clear();
        self.pending_atomic_failure = None;

        if value.get("done").and_then(Value::as_bool) == Some(true) {
            self.boss_done = true;
            self.plan_targets.clear();
            self.plan_parallel_groups.clear();
            self.plan_remainder_files.clear();
            self.plan_atomic = None;
            self.emit_plan_checkpoint(session);
            return Ok(());
        }

        let mut targets = Vec::new();
        if let Some(list) = value.get("targets").and_then(Value::as_array) {
            for item in list {
                let file = item
                    .get("file")
                    .or_else(|| item.get("path"))
                    .and_then(Value::as_str);
                let Some(file) = file else { continue };
                let hash_text = item
                    .get("block_hash")
                    .or_else(|| item.get("hash"))
                    .and_then(Value::as_str);
                let file_path = normalize_plan_path(file);
                let block_hash =
                    hash_text.and_then(|h| resolve_hash(&file_path, h, &self.config.repo_root));
                targets.push(Target {
                    file: file_path,
                    block_hash,
                });
            }
        }
        if targets.is_empty() {
            if let Some(files) = value.get("files").and_then(Value::as_array) {
                for file in files.iter().filter_map(Value::as_str) {
                    targets.push(Target {
                        file: normalize_plan_path(file),
                        block_hash: None,
                    });
                }
            }
        }
        // De-duplicate on (file, hash).
        let mut seen = std::collections::HashSet::new();
        targets.retain(|t| seen.insert((t.file.clone(), t.block_hash)));
        // ADR-098: a justified atomic declaration raises the
        // caps for this step only; validation already bounded
        // the declaration inside them, so an atomic plan is
        // never sliced — slicing it would recreate the partial
        // change it exists to prevent.
        let (max_targets, max_files) = if atomic_decl.is_some() {
            (atomic_max_targets, atomic_max_files)
        } else {
            (max_targets, max_files)
        };
        // Cap the step (ADR-035, scaled by coder tier in ADR-081):
        // at most `max_targets` targets across at most `max_files`
        // distinct files, in the Boss's order. A target is kept
        // only while the kept count is below
        // the cap and its file is among the first distinct files seen;
        // a target in a later file is skipped, not fatal — later
        // targets in the first files are still collected, up to the
        // cap. The remainder is NOT executed this step; it is left for
        // the next planning round (see the `boss_done` assignment
        // below), so no target is silently dropped.
        let mut sliced = false;
        let mut seen_files: Vec<PathBuf> = Vec::new();
        let mut kept: Vec<Target> = Vec::new();
        let mut remainder_files: Vec<PathBuf> = Vec::new();
        for target in targets {
            if kept.len() >= max_targets {
                sliced = true;
                if !seen_files.contains(&target.file) && !remainder_files.contains(&target.file) {
                    remainder_files.push(target.file.clone());
                }
                continue;
            }
            if !seen_files.contains(&target.file) {
                if seen_files.len() >= max_files {
                    sliced = true;
                    if !remainder_files.contains(&target.file) {
                        remainder_files.push(target.file.clone());
                    }
                    continue;
                }
                seen_files.push(target.file.clone());
            }
            kept.push(target);
        }
        let targets = kept;
        if let Some(cmd) = value.get("verify").and_then(Value::as_str) {
            if !cmd.trim().is_empty() {
                self.config.verification_command = Some(cmd.trim().to_string());
            }
        }
        // ADR-098: arm the atomic step (or clear any previous
        // one — the raise is scoped to this step). The
        // snapshot is captured now, before the code call, so
        // rollback restores the exact pre-step state.
        self.plan_atomic = match &atomic_decl {
            Some((symbol, files)) => {
                self.atomic_step_count += 1;
                let snapshot = files
                    .iter()
                    .map(|file| {
                        let content = std::fs::read_to_string(self.config.repo_root.join(file))
                            .unwrap_or_default();
                        (file.clone(), content)
                    })
                    .collect();
                self.emit(
                    AgentEventKind::AtomicStep {
                        symbol: symbol.clone(),
                        phase: "declared".to_string(),
                        files: files.iter().map(|f| display_rel_path(f)).collect(),
                        detail: format!(
                            "caps raised for this step only: at most {atomic_max_targets} targets across at most {atomic_max_files} files; slice byte budget unchanged"
                        ),
                    },
                    session,
                );
                Some(AtomicStep {
                    symbol: symbol.clone(),
                    files: files.clone(),
                    targets: targets.clone(),
                    snapshot,
                    patched_files: BTreeSet::new(),
                    gate_failures: 0,
                    done_refusals: 0,
                })
            }
            None => None,
        };
        // ADR-119: Boss-marked parallel independence is a
        // claim; the graph verifies it. Verified groups run
        // coder calls concurrently (one group per file);
        // an unproven mark stays an ordinary serial step and
        // says so. Atomic steps are never parallel.
        self.plan_parallel_groups = Vec::new();
        if value.get("parallel").and_then(Value::as_bool) == Some(true) && atomic_decl.is_none() {
            let mut groups: Vec<Vec<Target>> = Vec::new();
            for target in &targets {
                match groups.iter_mut().find(|g| g[0].file == target.file) {
                    Some(group) => group.push(target.clone()),
                    None => groups.push(vec![target.clone()]),
                }
            }
            let files: Vec<PathBuf> = groups.iter().map(|g| g[0].file.clone()).collect();
            let verdict = match &self.repomap_map {
                Some(map) => map.verify_parallel_files(&files, &self.resolved_edges),
                None => {
                    Err("repository map unavailable; independence cannot be proven".to_string())
                }
            };
            let group_names: Vec<Vec<String>> = groups
                .iter()
                .map(|g| vec![display_rel_path(&g[0].file)])
                .collect();
            match verdict {
                Ok(()) => {
                    self.parallel_step_count += 1;
                    self.emit(
                        AgentEventKind::ParallelStep {
                            phase: "declared".to_string(),
                            groups: group_names,
                            detail: format!(
                                "graph verified {} disjoint target file(s); coder calls run concurrently, patches apply serially, gate once after the batch",
                                files.len()
                            ),
                        },
                        session,
                    );
                    self.plan_parallel_groups = groups;
                }
                Err(reason) => {
                    self.emit(
                        AgentEventKind::ParallelStep {
                            phase: "serial".to_string(),
                            groups: group_names,
                            detail: format!(
                                "parallel mark refused by the graph: {reason}; step stays serial"
                            ),
                        },
                        session,
                    );
                }
            }
        }
        self.plan_targets = targets;
        self.plan_remainder_files = remainder_files;
        // A sliced plan is not the whole step, so the run must re-plan
        // once this slice's patches drain: `boss_done` stays false.
        // This is load-bearing, not bookkeeping — on the success path
        // nothing else resets `boss_done` (only `begin_task` and
        // `on_failure` without a last patch do), so leaving it true
        // here would end the run `Done` after the first slice with
        // the rest of the task unplanned. With it false, the next
        // `next_action` call re-plans after the slice's patches have
        // drained, and the Boss — seeing the applied slice in the
        // session context — plans the remainder. A whole plan keeps
        // today's `boss_done = true`.
        self.boss_done = !sliced;
        self.emit_plan_checkpoint(session);
        Ok(())
    }

    /// Announce that a plan exists (ADR-070): the run layer's sink
    /// persists the session checkpoint on this event, before the
    /// first code call the plan leads to. A run that then dies in
    /// that call — the wordfreq step-1 unparseable death — has a
    /// checkpoint to resume from instead of refusing with
    /// `run_checkpoint_missing`. The plan itself is planner state
    /// and is not persisted; a resume re-plans from the restored
    /// session, which is the existing resume semantics. Emitted on
    /// every successful planning round, not only the first: a
    /// re-plan after a review rejection or a drained slice is the
    /// same shape (a code call is about to happen that no finished
    /// step has checkpointed since). No sink attached (unit tests,
    /// `ask`) means no event and no behaviour change.
    fn emit_plan_checkpoint(&mut self, session: &Session) {
        self.emit(
            AgentEventKind::Checkpoint {
                session_head: session.head(),
            },
            session,
        );
    }

    /// Validate a Boss atomic declaration (ADR-098). `Ok(None)`
    /// is an ordinary step. A declaration must justify itself:
    /// the symbol is defined exactly once in the workspace,
    /// its definition file is in the set, every other file is
    /// linked to the symbol by an exact/resolved graph edge
    /// or a textual reference (ambiguous edges claim no
    /// target and justify nothing), the plan targets every
    /// atomic file and no file outside the set, and the set
    /// fits the tier's atomic caps. Every rejection names the
    /// sanctioned next move for the denial re-prompt.
    fn validate_atomic_declaration(
        &self,
        value: &Value,
        code_tier: StrengthTier,
    ) -> Result<Option<(String, Vec<PathBuf>)>, String> {
        let Some(atomic) = value.get("atomic") else {
            return Ok(None);
        };
        if atomic.is_null() {
            return Ok(None);
        }
        let (atomic_max_targets, atomic_max_files) = code_tier.atomic_step_caps();
        let hint = format!(
            "declare atomic only for a definition+sites change that must compile together (at most {atomic_max_targets} targets across at most {atomic_max_files} files, every atomic file targeted), or reply \"atomic\":null and plan an ordinary step"
        );
        let Some(obj) = atomic.as_object() else {
            return Err(format!(
                "atomic must be null or {{\"symbol\":\"defined-name\",\"files\":[\"relative/path\"]}}; {hint}"
            ));
        };
        let symbol = obj
            .get("symbol")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| {
                !s.is_empty()
                    && s.len() <= 128
                    && s.chars()
                        .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == ':')
            })
            .ok_or_else(|| format!("atomic.symbol must name the defined function/type; {hint}"))?;
        // `Shape::Triangle` names the enum that must change;
        // the definition that justifies the set is `Shape`.
        let symbol = symbol.split("::").next().unwrap_or(symbol).to_string();
        if self.atomic_rollbacks.contains(&symbol) {
            return Err(format!(
                "atomic step for `{symbol}` already rolled back this task; do not re-declare it atomic — plan the smallest ordinary step toward the TASK"
            ));
        }
        let Some(file_list) = obj.get("files").and_then(Value::as_array) else {
            return Err(format!(
                "atomic.files must list the definition file plus every site file; {hint}"
            ));
        };
        let mut files: Vec<PathBuf> = Vec::new();
        for item in file_list {
            let Some(text) = item.as_str().map(str::trim).filter(|s| !s.is_empty()) else {
                return Err(format!(
                    "atomic.files entries must be relative paths; {hint}"
                ));
            };
            let path = normalize_plan_path(text);
            if path.is_absolute()
                || path.components().any(|c| {
                    matches!(
                        c,
                        std::path::Component::ParentDir | std::path::Component::Prefix(_)
                    )
                })
                || text.contains(':')
                || is_secret_read_path(&path)
            {
                return Err(format!(
                    "atomic file `{text}` must be a workspace-relative non-secret path; {hint}"
                ));
            }
            if !files.contains(&path) {
                files.push(path);
            }
        }
        if files.len() < 2 {
            return Err(format!(
                "atomic declares {} file(s); a one-file change needs no atomic declaration — {hint}",
                files.len()
            ));
        }
        if files.len() > atomic_max_files {
            return Err(format!(
                "atomic declares {} files, over the {atomic_max_files}-file atomic cap for tier {code_tier}; name only the definition and its sites, or {hint}",
                files.len()
            ));
        }
        // The plan must target exactly the atomic set.
        let mut planned_files: Vec<PathBuf> = Vec::new();
        let mut planned_targets = 0usize;
        if let Some(list) = value.get("targets").and_then(Value::as_array) {
            for item in list {
                if let Some(file) = item
                    .get("file")
                    .or_else(|| item.get("path"))
                    .and_then(Value::as_str)
                {
                    planned_targets += 1;
                    let path = normalize_plan_path(file);
                    if !planned_files.contains(&path) {
                        planned_files.push(path);
                    }
                }
            }
        }
        if planned_files.is_empty() {
            if let Some(list) = value.get("files").and_then(Value::as_array) {
                for file in list.iter().filter_map(Value::as_str) {
                    planned_targets += 1;
                    let path = normalize_plan_path(file);
                    if !planned_files.contains(&path) {
                        planned_files.push(path);
                    }
                }
            }
        }
        if planned_targets > atomic_max_targets {
            return Err(format!(
                "atomic plan carries {planned_targets} targets, over the {atomic_max_targets}-target atomic cap for tier {code_tier}; target one block per site, or {hint}"
            ));
        }
        for file in &files {
            if !planned_files.contains(file) {
                return Err(format!(
                    "atomic file {} is declared but not targeted; target every atomic file in this plan, or {hint}",
                    display_rel_path(file)
                ));
            }
        }
        for file in &planned_files {
            if !files.contains(file) {
                return Err(format!(
                    "planned file {} is outside the atomic set; include it in atomic.files if it must change with `{symbol}`, or drop it from this step",
                    display_rel_path(file)
                ));
            }
        }
        // Justification from the graph where available.
        let Some(map) = &self.repomap_map else {
            return Err(format!(
                "atomic declaration for `{symbol}` cannot be justified without a repository map; {hint}"
            ));
        };
        let mut definition_files: Vec<PathBuf> = Vec::new();
        for (path, entry) in &map.files {
            if entry.symbols.iter().any(|s| s.name == symbol) && !definition_files.contains(path) {
                definition_files.push(path.clone());
            }
        }
        if definition_files.is_empty() {
            return Err(format!(
                "atomic symbol `{symbol}` is not defined in the workspace; name the defined function/type that changes (for a new enum variant, the enum), or {hint}"
            ));
        }
        if definition_files.len() > 1 {
            return Err(format!(
                "atomic symbol `{symbol}` has {} definitions ({}); ambiguous identity justifies no atomic set — graph_query first, or {hint}",
                definition_files.len(),
                definition_files
                    .iter()
                    .map(|f| display_rel_path(f))
                    .collect::<Vec<_>>()
                    .join(", ")
            ));
        }
        let definition_file = definition_files.into_iter().next().expect("one definition");
        if !files.contains(&definition_file) {
            return Err(format!(
                "atomic set for `{symbol}` omits its definition file {}; include it, or {hint}",
                display_rel_path(&definition_file)
            ));
        }
        let edges = map.edges_with_resolved(&self.resolved_edges);
        for file in &files {
            if *file == definition_file {
                continue;
            }
            let graph_linked = edges.iter().any(|edge| {
                edge.from_file == *file
                    && edge.to_file.as_ref() == Some(&definition_file)
                    && edge.to_symbol == symbol
                    && matches!(
                        edge.confidence,
                        EdgeConfidence::Exact | EdgeConfidence::Resolved
                    )
            });
            if graph_linked {
                continue;
            }
            // Where the graph has no edge (fully-qualified use,
            // a match site the extractor cannot see), a textual
            // reference is the justification. A file with
            // neither is unrelated per the graph and rejects.
            let text_linked = std::fs::read_to_string(self.config.repo_root.join(file))
                .map(|content| contains_symbol_word(&content, &symbol))
                .unwrap_or(false);
            if !text_linked {
                return Err(format!(
                    "atomic file {} is unrelated to `{symbol}` per the graph (no exact/resolved edge and no reference); drop it from the atomic set, or {hint}",
                    display_rel_path(file)
                ));
            }
        }
        Ok(Some((symbol, files)))
    }

    /// Roll the atomic set back to its pre-step snapshot
    /// (ADR-098) and clear it. Returns the restored files.
    /// Best-effort per file: a restore that fails is named in
    /// the event detail, never silent.
    fn rollback_atomic(&mut self, session: &Session, detail: &str) -> Vec<PathBuf> {
        let Some(atomic) = self.plan_atomic.take() else {
            return Vec::new();
        };
        let mut restored = Vec::new();
        let mut failures = Vec::new();
        for (file, content) in &atomic.snapshot {
            let full = self.config.repo_root.join(file);
            match va_core::runtime::AtomicStateSync::write_atomic(
                full.as_path(),
                content.as_bytes(),
            ) {
                Ok(()) => restored.push(file.clone()),
                Err(e) => failures.push(format!("{}: {e}", display_rel_path(file))),
            }
        }
        self.atomic_rollbacks.insert(atomic.symbol.clone());
        self.repomap_dirty = true;
        self.emit(
            AgentEventKind::AtomicStep {
                symbol: atomic.symbol.clone(),
                phase: "rolled_back".to_string(),
                files: atomic.files.iter().map(|f| display_rel_path(f)).collect(),
                detail: if failures.is_empty() {
                    format!(
                        "{detail}; restored {} file(s) to the pre-step snapshot",
                        restored.len()
                    )
                } else {
                    format!(
                        "{detail}; restored {} file(s), FAILED to restore {}",
                        restored.len(),
                        failures.join(", ")
                    )
                },
            },
            session,
        );
        restored
    }

    /// Whether the next call is a Debug round: a previous step failed
    /// and left evidence. The Code role runs the first pass; Debug
    /// runs every retry.
    fn is_debug_round(&self) -> bool {
        !self.last_diagnostics.is_empty() || self.last_failure_detail.is_some()
    }

    /// Files Debug may rewrite whole in the next call: files within
    /// the rewrite cap (see `REWRITE_MAX_BYTES`) whose verification has already
    /// failed at least `REWRITE_AFTER_FAILED_VERIFICATIONS` times in
    /// this run. Only the files the run is currently targeting (or
    /// just patched) are considered, and only in a Debug round — the
    /// first-pass Code role never gets a rewrite offer, so the normal
    /// path is unchanged.
    fn rewrite_candidates(&self) -> Vec<PathBuf> {
        if !self.is_debug_round() {
            return Vec::new();
        }
        let mut files: Vec<PathBuf> = self
            .plan_targets
            .iter()
            .map(|t| t.file.clone())
            .chain(self.last_patch.as_ref().map(|(f, _)| f.clone()))
            .collect();
        files.sort();
        files.dedup();
        files
            .into_iter()
            .filter(|f| {
                self.failed_verifications.get(f).copied().unwrap_or(0)
                    >= REWRITE_AFTER_FAILED_VERIFICATIONS
                    && std::fs::metadata(self.config.repo_root.join(f))
                        .map(|m| m.len() as usize <= REWRITE_MAX_BYTES)
                        .unwrap_or(false)
            })
            .collect()
    }

    /// The patch schema for the next call: v2 (with the optional
    /// `rewrite` object) when a rewrite is offered, v1 otherwise.
    fn patch_schema(&self) -> &'static str {
        if self.rewrite_candidates().is_empty() {
            CODE_PATCH_SCHEMA
        } else {
            CODE_PATCH_SCHEMA_WITH_REWRITE
        }
    }

    /// The STEP SCOPE line rendered between TASK and the blocks
    /// (ADR-047). ADR-035 slicing means the TASK can name more
    /// files than this step shows; without this line the prompt
    /// reads as if context is missing, and live models refused in
    /// exactly those words. Rendered on every code/debug call,
    /// sliced or not — a small Boss plan creates the same mismatch.
    fn step_scope_line(&self) -> String {
        // ADR-098: an atomic slice names the whole set, what
        // already landed, and what is still pending — the
        // coder must patch every pending file, and a partial
        // reply is progress toward the remainder, never done.
        if let Some(atomic) = &self.plan_atomic {
            let pending = atomic
                .remainder_files()
                .iter()
                .map(|f| display_rel_path(f))
                .collect::<Vec<_>>()
                .join(", ");
            let patched = if atomic.patched_files.is_empty() {
                "none yet".to_string()
            } else {
                atomic
                    .patched_files
                    .iter()
                    .map(|f| display_rel_path(f))
                    .collect::<Vec<_>>()
                    .join(", ")
            };
            if pending.is_empty() {
                return format!(
                    "STEP SCOPE: ATOMIC STEP for `{}` — every declared file was patched but verification failed; the whole set is shown below. Fix the failure across the set; a partial fix does not compile either.",
                    atomic.symbol
                );
            }
            return format!(
                "STEP SCOPE: ATOMIC STEP for `{}` — the definition and every site below must change together or nothing compiles. Already patched: {patched}. Still pending: {pending}. Patch EVERY pending file in this reply; do not reply done:true while any pending file is unpatched.",
                atomic.symbol
            );
        }
        let mut files: Vec<String> = Vec::new();
        for target in &self.plan_targets {
            let file = display_rel_path(&target.file);
            if !files.contains(&file) {
                files.push(file);
            }
        }
        let current = if files.is_empty() {
            "no files".to_string()
        } else {
            files.join(", ")
        };
        let deferred = if self.plan_remainder_files.is_empty() {
            "The TASK may name more files than this step shows — the remaining files are handled in later steps.".to_string()
        } else {
            format!(
                "Files from the Boss plan deferred to later steps: {}.",
                self.plan_remainder_files
                    .iter()
                    .map(|f| display_rel_path(f))
                    .collect::<Vec<_>>()
                    .join(", ")
            )
        };
        format!(
            "STEP SCOPE: This step edits only the blocks below (files: {current}). {deferred} Do not abort because other files are not shown here; patch this step's blocks, read a workspace file if you need context, or reply {{\"done\":true}}."
        )
    }

    fn code_prompt(&mut self, session: &Session) -> Result<String, EngineError> {
        // ADR-076: one content form per file, never both. When the
        // whole file is shown (reference inline or rewrite offer)
        // the target blocks ride as hash+range references into that
        // text instead of a second verbatim copy; when it is not,
        // the blocks are verbatim as before. Targets are grouped
        // by file first, so several targets in one file share one
        // FILE header and at most one full-file section (the old
        // per-target loop repeated both). An aggregate budget
        // bounds all block/full-file content in the slice: a
        // reference inline that would break it falls back to
        // verbatim blocks for that file, and verbatim blocks past
        // the budget are elided with a note (read rounds can fetch
        // them) instead of silently blowing the prompt.
        let rewrite_files = self.rewrite_candidates();
        // ADR-081: the slice content budget scales with the
        // coder's tier, like the step caps that produced the
        // targets. The code tier sizes the step; a debug round
        // reuses the same slice shape.
        // ADR-106 deadline-aware call sizing: when the time
        // left is under twice the code model's observed call
        // latency, the slice shrinks (half budget, no neighbour
        // signatures below) so the call that must land is the
        // smallest one that can still patch. The decision is
        // logged by `code_action` via DeadlineSizing.
        let deadline_tight = self.deadline_tight_for("code");
        if deadline_tight {
            self.emit(
                AgentEventKind::DeadlineSizing {
                    role: "code".to_string(),
                    detail: format!(
                        "remaining {:?} ms < 2x observed latency for the code model; slice budget halved and neighbour signatures dropped for this step",
                        self.deadline_remaining_ms()
                    ),
                },
                session,
            );
        }
        let slice_budget = if deadline_tight {
            self.role_tier("code").slice_budget_bytes() / 2
        } else {
            self.role_tier("code").slice_budget_bytes()
        };
        let targets = self.plan_targets.clone();
        // Group target hashes by file, preserving first-seen order.
        // `None` in a file's list means "all blocks" (no hash named).
        let mut files: Vec<(PathBuf, Vec<Option<u64>>)> = Vec::new();
        for target in &targets {
            match files.iter_mut().find(|(f, _)| *f == target.file) {
                Some((_, hashes)) => {
                    if !hashes.contains(&target.block_hash) {
                        hashes.push(target.block_hash);
                    }
                }
                None => files.push((target.file.clone(), vec![target.block_hash])),
            }
        }
        let mut block_sections = String::new();
        let mut full_sections = String::new();
        let mut content_bytes = 0usize;
        // ADR-117: when the task adds tests — or the failing
        // block Debug is fixing is itself a test — the coder
        // slice carries the nearest existing test block as a
        // template plus the prefer-existing-APIs rule.
        let adds_tests = task_adds_tests(&self.task_text())
            || self.last_diagnostics.iter().any(|d| {
                d.snippet.contains("#[test]") || display_rel_path(&d.file_path).contains("test")
            });
        let mut test_template: Option<(PathBuf, String)> = None;
        // ADR-106: large-file slice summary for patch-or-abort
        // forcing, rebuilt on every code prompt.
        self.large_slice_summary = None;
        self.large_slice_max_bytes = 0;
        let mut large_summary_parts: Vec<String> = Vec::new();
        for (file, hashes) in &files {
            let full = self.config.repo_root.join(file);
            let content = std::fs::read_to_string(&full).map_err(|e| {
                EngineError::Aborted(format!("cannot read {}: {e}", display_rel_path(file)))
            })?;
            let file_hash = hash_file(&content);
            let blocks = segment_blocks(&content);
            // ADR-105 large-file slice: over the reference cap
            // there is no whole-file form, so the slice is the
            // targeted blocks verbatim plus a bounded block
            // index of the whole file (tier-aware cap: weak
            // coders get the most orientation). With no block
            // targeted, never dump the first 24 blocks — show
            // the task-relevant blocks (signature names a task
            // word) up to a tier count, else the first two, and
            // let the index + read rounds reach the rest. Live,
            // a coder in a 136 KB file invented block hashes
            // because nothing showed it the valid set.
            let large_file = content.len() > REFERENCE_MAX_BYTES;
            let tier = self.role_tier("code");
            let specific: Vec<u64> = hashes.iter().flatten().copied().collect();
            let mut large_note = String::new();
            let relevant_ranked = if large_file {
                ranked_task_relevant_blocks(&content, &self.task_text())
            } else {
                Vec::new()
            };
            let wanted: Vec<&Block> = if large_file && specific.is_empty() {
                let cap = match tier {
                    StrengthTier::Weak => 6,
                    StrengthTier::Standard => 4,
                    StrengthTier::Strong => 3,
                };
                // ADR-109: ranked relevance, not file order —
                // the first blocks of a large file are imports
                // and headers, not the definition being edited.
                let relevant: Vec<&Block> = relevant_ranked
                    .iter()
                    .filter_map(|hash| blocks.iter().find(|b| b.hash == *hash))
                    .take(cap)
                    .collect();
                let chosen: Vec<&Block> = if relevant.is_empty() {
                    blocks.iter().take(2).collect()
                } else {
                    relevant
                };
                large_note = format!(
                    "[large file ({} bytes): no block was targeted, so {} task-relevant block(s) are shown verbatim with the block index below — read any other block by its index hash; never invent a hash]\n",
                    content.len(),
                    chosen.len()
                );
                chosen
            } else if large_file {
                // Targeted blocks plus a tier-capped set of
                // task-relevant blocks the Boss did not target:
                // live, the Boss targeted the imports of a
                // 136 KB file and the coder never saw the Eval
                // definition it had to edit (wave-20 dogfood).
                // Wave-30: +1 per tier. The defining block
                // consumes a supplement slot, so a three-arm
                // dispatch chain (enum + Show + Diff) left
                // the last arm and its fallthrough listing
                // out of the slice and the coder aborted.
                let supplement_cap = match tier {
                    StrengthTier::Weak => 5,
                    StrengthTier::Standard => 4,
                    StrengthTier::Strong => 3,
                };
                let mut chosen: Vec<&Block> = blocks
                    .iter()
                    .filter(|b| specific.contains(&b.hash))
                    .collect();
                let mut supplemented = 0usize;
                for hash in &relevant_ranked {
                    if supplemented >= supplement_cap {
                        break;
                    }
                    if let Some(block) = blocks.iter().find(|b| b.hash == *hash) {
                        if !chosen.iter().any(|c| c.hash == block.hash) {
                            chosen.push(block);
                            supplemented += 1;
                        }
                    }
                }
                if supplemented > 0 {
                    large_note = format!(
                        "[large file ({} bytes): targeted block(s) plus {supplemented} task-relevant block(s) shown verbatim with the block index below — read any other block by its index hash; never invent a hash]\n",
                        content.len()
                    );
                }
                chosen
            } else {
                blocks
                    .iter()
                    .filter(|b| hashes.iter().any(|h| h.is_none() || *h == Some(b.hash)))
                    .take(24)
                    .collect()
            };
            // ADR-109 adjacency: segmentation splits a match
            // arm / call across blocks, so a shown definition
            // can end mid-call with its continuation unshown —
            // live, the coder correctly aborted rather than
            // patch an unterminated arm. Show each wanted
            // block's neighbours verbatim, in file order,
            // deduplicated. Forward reach is longer (wave-30
            // dogfood): a dispatch chain's fallthrough — the
            // plain `runs` listing a new `runs count` handler
            // must match — sat five fragmented blocks past
            // the last `RunsCommand::` usage block, beyond
            // the old +3 reach, and the coder correctly
            // aborted rather than guess the enumeration API.
            // Budget elision below spends on core blocks
            // before adjacency, so the wider window cannot
            // starve the blocks that matter.
            // Wave-30 dogfood: core blocks (targeted +
            // supplement) vs adjacency neighbours, kept apart
            // so budget elision below can spend on the core
            // first instead of in file order.
            let core_hashes: BTreeSet<u64> = wanted.iter().map(|b| b.hash).collect();
            // A neighbour of a ranked block inherits its
            // parent's rank for budget allocation: the
            // fallthrough listing is adjacency of the
            // dispatch usage blocks, and ranking adjacency
            // last elided exactly it (wave-30 retry).
            let mut neighbour_rank: std::collections::BTreeMap<u64, usize> =
                std::collections::BTreeMap::new();
            let wanted: Vec<&Block> = if large_file && !wanted.is_empty() {
                let mut indices: BTreeSet<usize> = BTreeSet::new();
                for block in &wanted {
                    if let Some(i) = blocks.iter().position(|b| b.hash == block.hash) {
                        let parent_rank = relevant_ranked.iter().position(|h| *h == block.hash);
                        for offset in [-2isize, -1, 0, 1, 2, 3, 4, 5, 6] {
                            let j = i as isize + offset;
                            if j >= 0 && (j as usize) < blocks.len() {
                                indices.insert(j as usize);
                                if let Some(rank) = parent_rank {
                                    let entry = neighbour_rank
                                        .entry(blocks[j as usize].hash)
                                        .or_insert(rank);
                                    *entry = (*entry).min(rank);
                                }
                            }
                        }
                    }
                }
                indices.into_iter().map(|i| &blocks[i]).collect()
            } else {
                wanted
            };
            let index_section = if large_file {
                let targeted: BTreeSet<u64> = wanted.iter().map(|b| b.hash).collect();
                // ADR-107 diet: index caps cut by a third; the
                // compact index line below fits more blocks per
                // byte than the old full-hash line did.
                let index_cap = match tier {
                    StrengthTier::Weak => 3072,
                    StrengthTier::Standard => 2048,
                    StrengthTier::Strong => 1536,
                };
                block_index_section_capped(
                    &display_rel_path(file),
                    &content,
                    &format!(
                        "BLOCK INDEX {} ({} bytes, {} blocks; short-hash range signature — read or patch only hashes shown here or below)",
                        display_rel_path(file),
                        content.len(),
                        blocks.len()
                    ),
                    index_cap,
                    &targeted,
                    &relevant_ranked,
                )
            } else {
                String::new()
            };
            if large_file {
                self.large_slice_max_bytes = self.large_slice_max_bytes.max(content.len());
            }
            // Blocks actually admitted verbatim; the elision
            // branch narrows this. The slice summary built
            // after the branch must not claim elided blocks
            // were shown (wave-30: it did, and patch-or-abort
            // forcing then denied reads for unseen code).
            let mut admitted_hashes: BTreeSet<u64> = wanted.iter().map(|b| b.hash).collect();
            let lines: Vec<&str> = content.lines().collect();
            let block_body = |block: &Block| lines[block.start_line - 1..block.end_line].join("\n");
            // Verbatim form, built once so its size can be weighed
            // against the full-file form under the budget.
            let mut verbatim = format!(
                "\nFILE {}\nfile_hash={file_hash:016X}\n",
                display_rel_path(file)
            );
            verbatim.push_str(&large_note);
            verbatim.push_str(&index_section);
            if wanted.is_empty() {
                verbatim.push_str(if large_file {
                    "[no matching block - pick a real hash from the block index above and read it]\n"
                } else {
                    "[no matching block - re-read the file map]\n"
                });
            }
            for block in &wanted {
                verbatim.push_str(&format!(
                    "BLOCK hash={:04X} full={:016X} lines={}-{}\n---\n{}\n---\n",
                    (block.hash >> 48) as u16,
                    block.hash,
                    block.start_line,
                    block.end_line,
                    block_body(block)
                ));
            }
            let is_rewrite = rewrite_files.contains(file);
            let full_section = if content.len() <= REFERENCE_MAX_BYTES {
                let note = if is_rewrite {
                    "rewrite mode: block patches already failed on this file, so you may return the complete corrected file in \"rewrite\" instead"
                } else {
                    "full content for reference: struct fields, method signatures, and dispatch code the patch must reuse"
                };
                Some(format!(
                    "\nFULL FILE {} ({} bytes — {note})\n---\n{}\n---\n",
                    display_rel_path(file),
                    content.len(),
                    content
                ))
            } else {
                None
            };
            // Full-file form: hash+range references (small) plus the
            // one whole copy. Chosen when it fits the aggregate
            // budget; a rewrite offer is never dropped for budget
            // (it is the recovery path, and its file is ≤16 KiB),
            // a reference inline is.
            let mut refs = format!(
                "\nFILE {}\nfile_hash={file_hash:016X}\n",
                display_rel_path(file)
            );
            if wanted.is_empty() {
                refs.push_str("[no matching block - re-read the file map]\n");
            }
            for block in &wanted {
                refs.push_str(&format!(
                    "BLOCK hash={:04X} full={:016X} lines={}-{} (text in FULL FILE below)\n",
                    (block.hash >> 48) as u16,
                    block.hash,
                    block.start_line,
                    block.end_line
                ));
            }
            let use_full = match &full_section {
                Some(section) => {
                    is_rewrite || content_bytes + refs.len() + section.len() <= slice_budget
                }
                None => false,
            };
            if use_full {
                content_bytes += refs.len();
                block_sections.push_str(&refs);
                let section = full_section.expect("use_full implies a full section");
                content_bytes += section.len();
                full_sections.push_str(&section);
            } else if content_bytes + verbatim.len() <= slice_budget || content_bytes == 0 {
                // First file always lands whole: a slice with no
                // block text at all cannot be patched, and one
                // file's blocks are bounded by the 24-block cap.
                content_bytes += verbatim.len();
                block_sections.push_str(&verbatim);
            } else {
                // Over budget: emit blocks until the budget is
                // spent, then name what was elided. The hashes
                // stay visible so the model can read the rest.
                let mut emitted = format!(
                    "\nFILE {}\nfile_hash={file_hash:016X}\n",
                    display_rel_path(file)
                );
                emitted.push_str(&large_note);
                emitted.push_str(&index_section);
                // Wave-30 dogfood (`runs count`, third failure
                // shape): elision spent the budget in file
                // order, so early Boss targets and their
                // adjacency neighbours consumed it and the
                // task-relevant dispatch blocks late in the
                // file were the ones elided — the coder then
                // correctly aborted. Allocate by priority
                // (ranked task-relevant first, then other core
                // blocks, adjacency last), emit in file order.
                let pieces: Vec<String> = wanted
                    .iter()
                    .map(|block| {
                        format!(
                            "BLOCK hash={:04X} full={:016X} lines={}-{}\n---\n{}\n---\n",
                            (block.hash >> 48) as u16,
                            block.hash,
                            block.start_line,
                            block.end_line,
                            block_body(block)
                        )
                    })
                    .collect();
                let rank_of = |hash: u64| {
                    if let Some(at) = relevant_ranked.iter().position(|h| *h == hash) {
                        (0usize, at)
                    } else if let Some(at) = neighbour_rank.get(&hash) {
                        (1, *at)
                    } else if core_hashes.contains(&hash) {
                        (2, usize::MAX)
                    } else {
                        (3, usize::MAX)
                    }
                };
                let mut allocation: Vec<usize> = (0..wanted.len()).collect();
                allocation.sort_by_key(|&i| (rank_of(wanted[i].hash), i));
                let mut admitted: BTreeSet<usize> = BTreeSet::new();
                let mut spent = content_bytes + emitted.len();
                for i in allocation {
                    if spent + pieces[i].len() <= slice_budget {
                        spent += pieces[i].len();
                        admitted.insert(i);
                    }
                }
                let mut elided = 0usize;
                for (i, block) in wanted.iter().enumerate() {
                    if admitted.contains(&i) {
                        emitted.push_str(&pieces[i]);
                    } else {
                        elided += 1;
                        emitted.push_str(&format!(
                            "BLOCK hash={:04X} full={:016X} lines={}-{} (elided by the slice budget; read it by hash if needed)\n",
                            (block.hash >> 48) as u16,
                            block.hash,
                            block.start_line,
                            block.end_line
                        ));
                    }
                }
                if elided > 0 {
                    emitted.push_str(&format!(
                        "[{elided} block(s) elided by the {slice_budget}-byte slice budget]\n"
                    ));
                }
                admitted_hashes = admitted.iter().map(|&i| wanted[i].hash).collect();
                content_bytes += emitted.len();
                block_sections.push_str(&emitted);
            }
            // ADR-117: capture the nearest existing test block as
            // the template, unless the whole file is already
            // inlined (then its tests are already in the prompt
            // and a second copy is pure cost).
            if adds_tests && test_template.is_none() && !use_full {
                let target_lines: Vec<usize> = blocks
                    .iter()
                    .filter(|b| specific.contains(&b.hash))
                    .map(|b| b.start_line)
                    .collect();
                if let Some(template) = nearest_test_template(&content, &blocks, &target_lines) {
                    test_template = Some((file.clone(), template));
                }
            }
            if large_file {
                let shown_blocks: Vec<&&Block> = wanted
                    .iter()
                    .filter(|b| admitted_hashes.contains(&b.hash))
                    .collect();
                let shown: Vec<String> = shown_blocks
                    .iter()
                    .take(8)
                    .map(|b| {
                        format!(
                            "{:04X} lines={}-{} {}",
                            (b.hash >> 48) as u16,
                            b.start_line,
                            b.end_line,
                            b.signature.chars().take(48).collect::<String>()
                        )
                    })
                    .collect();
                let elided_count = wanted.len() - shown_blocks.len();
                large_summary_parts.push(format!(
                    "{} ({} bytes, {} blocks): shown verbatim [{}]{}{}",
                    display_rel_path(file),
                    content.len(),
                    blocks.len(),
                    shown.join("; "),
                    if shown_blocks.len() > shown.len() {
                        format!(" +{} more shown", shown_blocks.len() - shown.len())
                    } else {
                        String::new()
                    },
                    if elided_count > 0 {
                        format!("; {elided_count} slice block(s) elided by budget, not shown")
                    } else {
                        String::new()
                    }
                ));
            }
        }
        if !large_summary_parts.is_empty() {
            self.large_slice_summary = Some(large_summary_parts.join("\n"));
        }
        let (surface, _) = session
            .context_surface_with_budget(&self.config.context)
            .map_err(|e| EngineError::Aborted(format!("context surface: {e}")))?;
        let working_set = self.working_set(session);

        let mut diagnostics = String::new();
        if !self.last_diagnostics.is_empty() {
            diagnostics.push_str("\nFAILURE EVIDENCE (fix the root cause, not the symptom)\n");
            diagnostics.push_str(&PinnedDiagnostic::format_feedback(&self.last_diagnostics));
            diagnostics.push('\n');
        }
        if let Some(detail) = &self.last_failure_detail {
            diagnostics.push_str("\nRAW FAILURE OUTPUT (verification output, head+tail)\n");
            diagnostics.push_str(detail);
            if !detail.ends_with('\n') {
                diagnostics.push('\n');
            }
        }
        // ADR-117: the stagnation-breaker instruction rides last
        // (recency), after the evidence it refers to.
        if let Some(strategy) = &self.stagnation_strategy {
            diagnostics.push_str(strategy);
            if !strategy.ends_with('\n') {
                diagnostics.push('\n');
            }
        }
        let test_section = if adds_tests {
            test_guidance_section(
                test_template
                    .as_ref()
                    .map(|(file, template)| (file.as_path(), template.as_str())),
            )
        } else {
            String::new()
        };

        let rewrite_rules = if rewrite_files.is_empty() {
            String::new()
        } else {
            "\n- Whole-file rewrite is available ONLY for the file(s) shown under FULL FILE with the rewrite-mode note above: return the COMPLETE corrected file in \"rewrite\" (every line, including the parts you do not change). Never drop existing functions or tests — a rewrite that loses code is worse than the breakage.\n- Use either \"patches\" or \"rewrite\" for a file, never both for the same file. Patches for other files may accompany a rewrite.\n- Never rewrite a file that is not listed under FULL FILE with the rewrite-mode note above.\n".to_string()
        };

        // ADR-086: the Boss-chosen recipe's body attaches to
        // this step's slice only. No recipe chosen = no section,
        // byte-identical to before; the catalog never reaches
        // the coder.
        let recipe_section = match &self.plan_recipe {
            Some(recipe) => format!(
                "\nRECIPE {} (guidance for this step only; follow it while editing the blocks below)\n{}\n",
                recipe.name, recipe.body
            ),
            // The bare newline keeps the no-recipe prompt
            // byte-identical to before ADR-086.
            None => "\n".to_string(),
        };
        // ADR-096 slice-from-graph: neighbour signatures (not
        // bodies) ride the slice so the coder orients without
        // reading neighbouring files whole. Tier-aware: weak
        // coders get the most orientation, strong the least.
        self.ensure_resolved_edges(session);
        let neighbor_budget = if deadline_tight {
            0
        } else {
            // ADR-107 diet: neighbour budgets cut by a third —
            // orientation already rides the block index and
            // session context; signatures are the repeat cost
            // on every follow-up prompt.
            match self.role_tier("code") {
                StrengthTier::Weak => 1536,
                StrengthTier::Standard => 1024,
                StrengthTier::Strong => 512,
            }
        };
        let neighbor_targets: Vec<(PathBuf, Option<u64>)> = targets
            .iter()
            .map(|t| (t.file.clone(), t.block_hash))
            .collect();
        let neighbor_section = match &self.repomap_map {
            Some(map) => {
                let rendered = map.render_neighbor_signatures(
                    &neighbor_targets,
                    neighbor_budget,
                    &self.resolved_edges,
                );
                if rendered.is_empty() {
                    String::new()
                } else {
                    format!("\n{rendered}")
                }
            }
            None => String::new(),
        };
        // ADR-107 cache-prefix ordering: the stable head (TASK +
        // schema + rules, identical across this task's code/debug
        // calls) comes first so provider prefix caching can hit;
        // volatile sections (step scope, recipe, blocks, session,
        // diagnostics) follow, diagnostics last for recency.
        // Rules were compressed in the same wave; every
        // load-bearing rule is kept (hash addressing, never
        // invent, complete replacement, reference-not-rewrite,
        // no placeholders, graph-before-read, read bounds).
        Ok(format!(
            "TASK\n{}\n\n\
             Reply with JSON only, no prose, using this schema:\n\
             {}\n\
             Rules:\n\
             - Address blocks by the short hash shown in this prompt, never by line number; never invent a hash (a large file's BLOCK INDEX lists the valid set). \"(text in FULL FILE below)\" blocks patch by hash like verbatim ones; their text is the named line range of the FULL FILE section.\n\
             - `replacement` is the complete new block text, indentation preserved. Real code only, never placeholders such as `todo!()`. Blocks are often part of a function: replacement replaces exactly its lines= range, rest remains. To append items, target the last block, starting with its exact text.\n\
             - A FULL FILE marked \"for reference\" is context to reuse (structs, methods, dispatch), not a rewrite offer — patch the EXACT BLOCKS.\n\
             - Orient via graph before reading: {{\"graph_query\":{{\"kind\":\"callers|callees|depends_on|used_by|neighbors|path\",\"target\":\"symbol-or-relative/path\",\"depth\":1}}}} instead of patches (depth 1-2, path takes \"to\" + hop bound; ambiguous claims no target; half a read round).\n\
             - Need unseen content? {{\"read\":{{\"file\":\"relative/path\",\"block_hash\":\"1A2B\"}}}} instead of patches; it is inlined and you are asked again. Non-empty workspace path only, secret-looking files refused, at most {MAX_READ_ROUNDS} read rounds per step. Files ≤{REFERENCE_MAX_BYTES} bytes inline whole; reads stay inlined later this step, so never re-ask.\n\
             - No change needed: {{\"done\":true}}.\n{}\n{}{}\nEXACT BLOCKS TO EDIT\n{}{}{}{}\n\nSESSION CONTEXT\n{}\n{}",
            self.task_text(),
            self.patch_schema(),
            rewrite_rules,
            self.step_scope_line(),
            recipe_section,
            block_sections,
            full_sections,
            neighbor_section,
            test_section,
            // ADR-053: write prompts omit recorded abort thoughts.
            surface.render_for_write_prompt(&working_set),
            diagnostics,
        ))
    }

    /// Execute a graph-verified parallel step (ADR-119): one
    /// coder call per target file, concurrently on scoped
    /// threads, each child planner carrying the same config,
    /// deadline, cancel file, and budget snapshot as the
    /// parent. Concurrency is bounded by the tier file cap
    /// that sized the plan (Weak 1 file never parallel,
    /// Standard 2, Strong 4). Patches are conflict-checked
    /// against their group file and queued serially in group
    /// order; the ordinary gate then runs once after the
    /// batch drains. Accounting merges back: cost, per-role
    /// spend, prompt usage, orientation counts, fallbacks,
    /// observed latency, and every child event (replayed in
    /// group order). One group's failure never loses the
    /// others: their patches queue first and the failure
    /// surfaces after they drain, so checkpoints land.
    /// Budget note: children share the parent's cap snapshot,
    /// so a batch can overshoot a cost cap by at most one
    /// call per group — the same per-call overshoot the
    /// serial path already allows, bounded by group count.
    fn parallel_code_action(&mut self, session: &Session) -> Result<Action, EngineError> {
        let groups = std::mem::take(&mut self.plan_parallel_groups);
        let started = std::time::Instant::now();
        self.action_role = Some("code".to_string());
        let parent_total = self.total_cost_micros;
        let parent_role_spent = self.role_cost_spent.clone();
        let parent_usage = self.prompt_usage.clone();
        // Accounting extracted inside the thread: the child
        // planner itself never crosses threads (its event sink
        // is not Send).
        struct ChildAccounting {
            total_cost_micros: u64,
            role_cost_spent: BTreeMap<String, u64>,
            prompt_usage: BTreeMap<String, RolePromptUsage>,
            graph_query_count: u32,
            code_read_count: u32,
            duplicate_orientation_count: u32,
            fallback_models: BTreeMap<String, String>,
            observed_latency_ms: BTreeMap<String, u64>,
            last_model_call: Option<ChatCall>,
            last_cost_micros: u64,
            last_latency_ms: u64,
        }
        type ChildResult = (
            PathBuf,
            Result<Vec<Action>, String>,
            ChildAccounting,
            Vec<AgentEvent>,
        );
        let results: Vec<ChildResult> = std::thread::scope(|scope| {
            let mut handles = Vec::new();
            for group in &groups {
                let config = self.config.clone();
                let models = self.models.clone();
                let fallbacks = self.fallback_models.clone();
                let role_spent = self.role_cost_spent.clone();
                let usage = self.prompt_usage.clone();
                let deadline = self.deadline;
                let cancel_file = self.cancel_file.clone();
                let run_id = self.run_id.clone();
                let step_index = self.step_index;
                let recipe = self.plan_recipe.clone();
                let other_files: Vec<PathBuf> = groups
                    .iter()
                    .filter(|g| g[0].file != group[0].file)
                    .map(|g| g[0].file.clone())
                    .collect();
                let group = group.clone();
                let child_session = session.clone();
                handles.push(scope.spawn(move || {
                    let events = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
                    let capture = events.clone();
                    let mut child = LiveRouterPlanner::with_config(config)
                        .with_event_sink(Box::new(move |event, _session| {
                            if let Ok(mut held) = capture.lock() {
                                held.push(event.clone());
                            }
                        }))
                        .with_run_id(run_id)
                        .with_role_cost_spent(role_spent)
                        .with_prompt_usage(usage);
                    child.models = models;
                    child.fallback_models = fallbacks;
                    child.total_cost_micros = parent_total;
                    child.deadline = deadline;
                    child.cancel_file = cancel_file;
                    child.step_index = step_index;
                    child.plan_recipe = recipe;
                    child.parallel_child = true;
                    child.boss_done = true;
                    child.plan_targets = group.clone();
                    child.plan_remainder_files = other_files;
                    let file = group[0].file.clone();
                    let outcome = match child.code_action(&child_session) {
                        Ok(Action::Done) => Ok(Vec::new()),
                        Ok(Action::Abort { reason, .. }) => Err(reason),
                        Ok(first) => {
                            let mut actions = vec![first];
                            actions.extend(child.pending_actions.drain(..));
                            Ok(actions)
                        }
                        Err(e) => Err(e.to_string()),
                    };
                    let events = events.lock().map(|held| held.clone()).unwrap_or_default();
                    let accounting = ChildAccounting {
                        total_cost_micros: child.total_cost_micros,
                        role_cost_spent: child.role_cost_spent.clone(),
                        prompt_usage: child.prompt_usage.clone(),
                        graph_query_count: child.graph_query_count,
                        code_read_count: child.code_read_count,
                        duplicate_orientation_count: child.duplicate_orientation_count,
                        fallback_models: child.fallback_models.clone(),
                        observed_latency_ms: child.observed_latency_ms.clone(),
                        last_model_call: child.last_model_call.clone(),
                        last_cost_micros: child.last_cost_micros,
                        last_latency_ms: child.last_latency_ms,
                    };
                    (file, outcome, accounting, events)
                }));
            }
            handles
                .into_iter()
                .map(|h| h.join().expect("parallel coder thread"))
                .collect()
        });
        let wall_ms = started.elapsed().as_millis() as u64;
        let mut queued: Vec<Action> = Vec::new();
        let mut failures: Vec<String> = Vec::new();
        let mut summed_latency_ms = 0u64;
        for (file, outcome, child, events) in results {
            // Replay child events in group order; nothing a
            // concurrent call did is silent.
            if let Some(sink) = self.event_sink.as_mut() {
                for event in &events {
                    sink(event, session);
                }
            }
            self.total_cost_micros = self
                .total_cost_micros
                .saturating_add(child.total_cost_micros.saturating_sub(parent_total));
            for (role, spent) in &child.role_cost_spent {
                let before = parent_role_spent.get(role).copied().unwrap_or(0);
                *self.role_cost_spent.entry(role.clone()).or_default() +=
                    spent.saturating_sub(before);
            }
            for (role, usage) in &child.prompt_usage {
                let before = parent_usage.get(role).copied().unwrap_or_default();
                let delta = RolePromptUsage {
                    calls: usage.calls.saturating_sub(before.calls),
                    system_bytes: usage.system_bytes.saturating_sub(before.system_bytes),
                    user_bytes: usage.user_bytes.saturating_sub(before.user_bytes),
                    completion_bytes: usage
                        .completion_bytes
                        .saturating_sub(before.completion_bytes),
                    latency_ms_total: usage
                        .latency_ms_total
                        .saturating_sub(before.latency_ms_total),
                    latency_ms_max: usage.latency_ms_max,
                };
                summed_latency_ms = summed_latency_ms.saturating_add(delta.latency_ms_total);
                self.prompt_usage
                    .entry(role.clone())
                    .or_default()
                    .add(&delta);
            }
            self.graph_query_count += child.graph_query_count;
            self.code_read_count += child.code_read_count;
            self.duplicate_orientation_count += child.duplicate_orientation_count;
            for (role, model) in child.fallback_models {
                self.fallback_models.entry(role).or_insert(model);
            }
            for (model, latency) in child.observed_latency_ms {
                self.observed_latency_ms.insert(model, latency);
            }
            if child.last_model_call.is_some() {
                self.last_model_call = child.last_model_call;
                self.last_cost_micros = child.last_cost_micros;
                self.last_latency_ms = child.last_latency_ms;
            }
            match outcome {
                Ok(actions) => {
                    // Conflict check: a group may only patch its
                    // own file. Anything else drops the group.
                    let conflict = actions.iter().find_map(|action| match action {
                        Action::Patch { path, .. } | Action::Rewrite { path, .. }
                            if *path != file =>
                        {
                            Some(path.clone())
                        }
                        _ => None,
                    });
                    match conflict {
                        Some(path) => failures.push(format!(
                            "{}: patch escaped its parallel group into {}",
                            display_rel_path(&file),
                            display_rel_path(&path)
                        )),
                        None => queued.extend(actions),
                    }
                }
                Err(reason) => failures.push(format!(
                    "{}: {}",
                    display_rel_path(&file),
                    truncate_chars(&reason, 300)
                )),
            }
        }
        self.plan_targets.clear();
        self.plan_remainder_files.clear();
        self.repomap_dirty = true;
        let group_names: Vec<Vec<String>> = groups
            .iter()
            .map(|g| vec![display_rel_path(&g[0].file)])
            .collect();
        if queued.is_empty() && !failures.is_empty() {
            self.emit(
                AgentEventKind::ParallelStep {
                    phase: "partial_failure".to_string(),
                    groups: group_names,
                    detail: format!(
                        "every parallel group failed in {wall_ms} ms wall: {}",
                        failures.join("; ")
                    ),
                },
                session,
            );
            return Ok(Action::Abort {
                reason: format!("parallel step failed: {}", failures.join("; ")),
                stop_reason: None,
            });
        }
        if !queued.is_empty() {
            self.verification_emitted = false;
            self.canonical_verification_emitted = false;
            self.canonical_test_emitted = false;
            self.selected_test_emitted = false;
            for action in &queued {
                if let Action::Patch { path, .. } | Action::Rewrite { path, .. } = action {
                    self.changed_files.insert(path.clone());
                }
            }
        }
        if failures.is_empty() {
            self.emit(
                AgentEventKind::ParallelStep {
                    phase: "completed".to_string(),
                    groups: group_names,
                    detail: format!(
                        "{} group(s), {} patch(es) queued serially; wall {wall_ms} ms vs summed call latency {summed_latency_ms} ms; gate runs once after the batch",
                        groups.len(),
                        queued.len()
                    ),
                },
                session,
            );
        } else {
            self.pending_parallel_failure = Some(failures.join("; "));
            self.emit(
                AgentEventKind::ParallelStep {
                    phase: "partial_failure".to_string(),
                    groups: group_names,
                    detail: format!(
                        "{} patch(es) from successful groups queued first; failure surfaces after they drain: {}",
                        queued.len(),
                        failures.join("; ")
                    ),
                },
                session,
            );
        }
        self.pending_actions.extend(queued);
        match self.pending_actions.pop_front() {
            Some(action) => Ok(action),
            None => self.next_terminal_action(session),
        }
    }

    fn code_action(&mut self, session: &Session) -> Result<Action, EngineError> {
        // ADR-119: a graph-verified parallel step runs its
        // groups concurrently. Debug rounds stay serial: a
        // failure is one conversation, not independent work.
        if !self.plan_parallel_groups.is_empty()
            && !self.parallel_child
            && self.plan_atomic.is_none()
        {
            if self.is_debug_round() {
                self.plan_parallel_groups.clear();
            } else {
                return self.parallel_code_action(session);
            }
        }
        let prompt = self.code_prompt(session)?;
        let role = if self.is_debug_round() {
            "debug"
        } else {
            "code"
        };
        // The patches (and the terminal action) this call produces act as
        // this role — the engine scopes them accordingly.
        self.action_role = Some(role.to_string());
        let mut value = self.complete_json(
            role,
            &prompt,
            self.patch_schema(),
            session,
            EnvelopeKind::CodePatch,
        )?;
        self.last_diagnostics.clear();
        self.last_failure_detail = None;
        self.stagnation_strategy = None;
        // Read rounds are bounded per `code_action` call (ADR-037)
        // and per candidate model within it (ADR-046): the counter
        // is created here, keyed by answering model, and shared by
        // the initial reply and every re-prompt below, so a later
        // step gets its own rounds and a fallback model is not
        // charged for the refusing model's reads.
        let mut orientation = OrientationSession::default();
        // Every read section inlined so far in this call, in the
        // order first asked for (ADR-055). Completions are
        // stateless, so a follow-up that carries only the latest
        // read silently drops the earlier ones — live, the model
        // re-read a block it had seen two rounds earlier because
        // round 4's prompt no longer contained round 2's content,
        // then died on the round cap. Every follow-up below
        // therefore repeats all sections gathered so far. The
        // list is shared across candidates: a fallback model
        // inherits the content its predecessor gathered (its read
        // *budget* still starts fresh, ADR-046 — inheriting
        // content is context for free, inheriting spent rounds
        // was the starvation).
        // ADR-102: orientation already shown in this call;
        // repeats by the same model are served from cache,
        // uncharged (see `OrientationSession`).
        let mut outcome = self.interpret_code_value(&value, session)?;
        outcome = self.handle_read_rounds(role, session, &prompt, outcome, &mut orientation)?;
        // The three one-shot re-prompts — empty-action (ADR-030),
        // missing-context abort (ADR-041), and malformed read
        // (ADR-051) — compose in any order (ADR-043). The loop
        // spends whichever budget the current outcome calls for and
        // re-checks: an empty reply to the abort re-prompt still
        // gets the empty-action re-prompt when that budget is
        // unspent (the expense-cli live shape — read,
        // missing-context abort, empty reply — which killed two runs
        // in a row at step 1), a missing-context abort answering
        // the empty-action re-prompt still gets the abort re-prompt
        // (the todo resume2 shape), and a malformed read answering
        // any re-prompt — or arriving as a read round's reply —
        // still gets its own corrective re-prompt. The empty-action
        // and malformed-read budgets are one per `code_action`
        // call, shared across candidates; the abort budget is one
        // per candidate model (ADR-044): each model gets its own
        // re-prompt before it is declared stuck, and a model that
        // repeats the provably-false claim after its re-prompt
        // walks the role's fallback chain instead of killing the
        // step. The read-round budget is per candidate too
        // (ADR-046): inheriting the refusing model's spent rounds
        // starved the fallback before it had the context
        // (expense-cli run 7) — though since ADR-055 the fallback
        // does inherit the read *content* gathered so far, in its
        // follow-up prompts. The bound is therefore
        // candidates × (one abort re-prompt + ≤4 read rounds) plus
        // one empty re-prompt and one malformed-read re-prompt, and
        // one JSON repair per completion. `value` tracks the reply
        // the current outcome was interpreted from, so the
        // empty-action and malformed-read details name what that
        // reply contained.
        let mut empty_reprompt_used = false;
        let mut malformed_read_reprompt_used = false;
        let mut malformed_graph_reprompt_used = false;
        let mut abort_reprompt_spent_for: Vec<String> = Vec::new();
        let mut refused_models: Vec<String> = Vec::new();
        // ADR-061: set when the terminal abort is the last
        // candidate repeating its missing-context refusal, so the
        // engine surfaces `refusal_exhausted` while the abort text
        // and session record stay exactly as before.
        let mut abort_stop_reason: Option<StopReason> = None;
        loop {
            if matches!(outcome, CodeOutcome::MalformedGraphQuery(_))
                && !malformed_graph_reprompt_used
            {
                // ADR-096: one corrective re-prompt for a
                // malformed graph query, naming the sanctioned
                // shape; no orientation budget is spent.
                malformed_graph_reprompt_used = true;
                let detail = match &outcome {
                    CodeOutcome::MalformedGraphQuery(detail) => detail.clone(),
                    _ => unreachable!(),
                };
                self.emit(
                    AgentEventKind::EnvelopeRejected {
                        role: role.to_string(),
                        field: "graph_query".to_string(),
                        detail: detail.clone(),
                    },
                    session,
                );
                let mut follow_up = format!(
                    "Your previous graph query was rejected: {detail}. A graph query is {{\"graph_query\":{{\"kind\":\"callers|callees|depends_on|used_by|neighbors|path\",\"target\":\"symbol-or-relative/path\",\"depth\":1}}}} with depth 1 or 2 (path also needs \"to\" and depth is the hop bound, 1-6). "
                );
                follow_up.push_str(&reads_reminder(&orientation.sections));
                follow_up.push_str(&format!(
                    "Reply with ONLY JSON using exactly this schema:\n\
                     {}\n\
                     Return either one or more patches (or a whole-file rewrite where one was offered), a graph_query, a \"read\" request naming a non-empty \"file\", or {{\"done\":true}} if the ticket is already complete, or an \"abort\" string with the reason the ticket cannot be done. No prose, no markdown fences, no commentary.",
                    self.patch_schema(),
                ));
                let reprompt = follow_up_prompt(&prompt, &follow_up);
                value = self.complete_json(
                    role,
                    &reprompt,
                    self.patch_schema(),
                    session,
                    EnvelopeKind::CodePatch,
                )?;
                outcome = self.interpret_code_value(&value, session)?;
                outcome =
                    self.handle_read_rounds(role, session, &prompt, outcome, &mut orientation)?;
                continue;
            }
            if matches!(outcome, CodeOutcome::MalformedRead) && !malformed_read_reprompt_used {
                // The reply asked to read a file but named none —
                // the `read` object's `file` was missing, empty, or
                // whitespace only. Re-prompt the same role exactly
                // once (ADR-051), through `complete_json` so caps,
                // cancel, the fallback chain and max_tokens apply:
                // a well-formed reply whose only fault is an
                // unnamed file gets one second chance to name it,
                // patch, say it is done, or abort with a reason,
                // instead of killing the run (three live segments
                // died on this shape). No read round is spent —
                // nothing was read.
                malformed_read_reprompt_used = true;
                let detail = malformed_read_detail(&value);
                // ADR-054: the re-prompt repeats the original code
                // prompt — completions are stateless, so a
                // correction sent alone leaves the model with no
                // TASK and no blocks to edit. ADR-055: it also
                // repeats every read section gathered so far, so
                // the correction does not silently drop content
                // the model already asked for.
                let mut follow_up = format!(
                    "Your previous reply asked to read a file but named none ({detail}), so nothing can be inlined. A read request must carry a non-empty \"file\" naming a path inside the workspace. "
                );
                follow_up.push_str(&reads_reminder(&orientation.sections));
                follow_up.push_str(&format!(
                    "Reply with ONLY JSON using exactly this schema:\n\
                     {}\n\
                     Return either one or more patches (or a whole-file rewrite where one was offered), a \"read\" request naming a non-empty \"file\", or {{\"done\":true}} if the ticket is already complete, or an \"abort\" string with the reason the ticket cannot be done. No prose, no markdown fences, no commentary.",
                    self.patch_schema(),
                ));
                let reprompt = follow_up_prompt(&prompt, &follow_up);
                value = self.complete_json(
                    role,
                    &reprompt,
                    self.patch_schema(),
                    session,
                    EnvelopeKind::CodePatch,
                )?;
                outcome = self.interpret_code_value(&value, session)?;
                // `succeeded` records what this re-prompt's own
                // reply carried (ADR-051) — patches, a rewrite,
                // done:true, or a well-formed read — judged before
                // any read round resolves, so a well-formed read
                // whose follow-up reply then fails does not
                // retroactively make this re-prompt a failure; the
                // later events tell that part of the story.
                let succeeded = matches!(
                    outcome,
                    CodeOutcome::Done
                        | CodeOutcome::Actions(_)
                        | CodeOutcome::Read { .. }
                        | CodeOutcome::GraphQuery(_)
                );
                // A well-formed read on the re-prompt reply spends
                // the answering model's own read budget (ADR-046),
                // not a fresh one.
                outcome =
                    self.handle_read_rounds(role, session, &prompt, outcome, &mut orientation)?;
                self.emit(
                    AgentEventKind::MalformedRead {
                        role: role.to_string(),
                        attempt: 1,
                        succeeded,
                        detail,
                    },
                    session,
                );
                continue;
            }
            if matches!(outcome, CodeOutcome::Empty) && !empty_reprompt_used {
                // The reply parsed but carried no action — no patches,
                // no rewrite, done was not true, no abort string.
                // Re-prompt the same role exactly once (ADR-030): a
                // model that answers with an empty action gets one
                // second chance to do the work, say it is done, or
                // abort with a reason. The re-prompt goes through
                // `complete_json`, so a malformed reply still gets its
                // one JSON repair, and cost caps, cancel, the fallback
                // chain and max_tokens all apply by construction.
                empty_reprompt_used = true;
                let detail = empty_action_detail(&value);
                // ADR-054: carry the original code prompt (see the
                // malformed-read re-prompt above); ADR-055: and
                // every read section gathered so far.
                let mut follow_up = format!(
                    "Your previous reply contained no patches, no rewrite, and done was not true ({detail}), so the run cannot proceed. "
                );
                follow_up.push_str(&reads_reminder(&orientation.sections));
                follow_up.push_str(&format!(
                    "Reply with ONLY JSON using exactly this schema:\n\
                     {}\n\
                     Return either one or more patches (or a whole-file rewrite where one was offered), or {{\"done\":true}} if the ticket is already complete, or an \"abort\" string with the reason the ticket cannot be done. Do not reply with empty patches and done:false. No prose, no markdown fences, no commentary.",
                    self.patch_schema(),
                ));
                let reprompt = follow_up_prompt(&prompt, &follow_up);
                value = self.complete_json(
                    role,
                    &reprompt,
                    self.patch_schema(),
                    session,
                    EnvelopeKind::CodePatch,
                )?;
                outcome = self.interpret_code_value(&value, session)?;
                // A read request may also arrive on the re-prompt
                // reply; it spends the answering model's own read
                // budget (ADR-046), not a fresh one.
                outcome =
                    self.handle_read_rounds(role, session, &prompt, outcome, &mut orientation)?;
                self.emit(
                    AgentEventKind::EmptyAction {
                        role: role.to_string(),
                        attempt: 1,
                        succeeded: !matches!(outcome, CodeOutcome::Empty),
                        detail,
                    },
                    session,
                );
                continue;
            }
            // A missing-context abort whose claim is provably false —
            // the TASK section carried a real task text — gets exactly
            // one re-prompt per candidate model (ADR-041, per-candidate
            // under ADR-044). A legitimate abort, or a missing-context
            // claim when no real task was inlined (the claim is then
            // effectively true), is respected immediately as before
            // and never triggers a fallback.
            let abort_claim = match &outcome {
                CodeOutcome::Abort(reason)
                    if is_missing_context_abort(reason) && self.task_inlined() =>
                {
                    Some(reason.clone())
                }
                _ => None,
            };
            let Some(claim) = abort_claim else {
                break;
            };
            // Which model produced this abort? The role's current
            // model — a completion fallback inside any call above
            // (initial, read, empty or abort re-prompt) may already
            // have advanced it, and the budget that matters is the
            // answering model's own.
            let current_model = self.resolve_model(role);
            if abort_reprompt_spent_for.contains(&current_model) {
                // Refusal loop (ADR-044): this model already got its
                // re-prompt — with the original code prompt repeated
                // above the correction (ADR-054) — and repeated the
                // provably-false claim.
                // Re-prompting it again does not break the loop
                // (expense-cli run-a21b570cb4ce02da); switching
                // models might. Treat the repeat like ADR-032's
                // null content: fallback-eligible. Advance the role
                // to the next candidate (sticky, `FallbackUsed`
                // emitted by the seam) and re-issue this step's
                // original code call on the new model, through
                // `complete_json` so caps, cancel, the deadline
                // reserve, max_tokens and one JSON repair all apply
                // to the re-issued call as to any other.
                if !refused_models.contains(&current_model) {
                    refused_models.push(current_model);
                }
                let reason = format!(
                    "missing-context abort after re-prompt: {}",
                    truncate_chars(&claim, 200)
                );
                match self.advance_role_fallback(role, session, &reason, &refused_models) {
                    Some(_next_model) => {
                        value = self.complete_json(
                            role,
                            &prompt,
                            self.patch_schema(),
                            session,
                            EnvelopeKind::CodePatch,
                        )?;
                        outcome = self.interpret_code_value(&value, session)?;
                        // A read request from the new model spends
                        // its own read budget (ADR-046), not the
                        // refusing model's leftovers — but its
                        // follow-ups inherit the read content
                        // gathered so far (ADR-055).
                        outcome = self.handle_read_rounds(
                            role,
                            session,
                            &prompt,
                            outcome,
                            &mut orientation,
                        )?;
                        continue;
                    }
                    None => {
                        if refused_models.len() > 1 {
                            // Every candidate refused in this step:
                            // abort naming all of them, in the shape
                            // of the completion-fallback exhaustion
                            // error (`complete`'s "(tried …)"). The
                            // claim itself is deliberately not
                            // embedded: it already lives on the
                            // `AbortReprompt`/`FallbackUsed` events,
                            // and embedding model text here could let
                            // the auto-resume classifier (ADR-038,
                            // the same eligibility function) mistake
                            // a refusal for a transport failure and
                            // resume into the same loop.
                            return Err(EngineError::RefusalExhausted(format!(
                                "code completion refused on every candidate (tried {}): missing-context abort after re-prompt",
                                refused_models.join(", ")
                            )));
                        }
                        // No candidate remains and none was walked
                        // to in this step (no chain configured, a
                        // pinned model, or the role already sat on
                        // the last candidate): exactly today's
                        // behaviour — the abort is respected
                        // verbatim by the match below. It is still
                        // a refusal that exhausted its candidates
                        // (ADR-061): the one candidate there was
                        // repeated the claim after its re-prompt.
                        abort_stop_reason = Some(StopReason::RefusalExhausted);
                        break;
                    }
                }
            }
            abort_reprompt_spent_for.push(current_model);
            // ADR-054: the re-prompt repeats the original code
            // prompt verbatim, so the TASK section and the exact
            // blocks are in the prompt above the correction — the
            // ADR-043 task-opening quote is redundant once the
            // full TASK is present and is removed. (The bare
            // assertion alone was twice answered with an empty
            // reply live; the repeated prompt is the concrete
            // proof, and completions are stateless, so without it
            // the claim the model just made would be true of this
            // prompt.) ADR-055: every read section gathered so
            // far rides along too.
            let mut follow_up = "Your previous reply aborted claiming the task/ticket context is missing, but the TASK section IS inlined in the prompt above, together with the exact blocks to edit and their hashes. There is no ticket file to read and no further context to provide. "
                .to_string();
            follow_up.push_str(&reads_reminder(&orientation.sections));
            follow_up.push_str(&format!(
                "Reply with ONLY JSON using exactly this schema:\n\
                 {}\n\
                 Return either one or more patches (or a whole-file rewrite where one was offered), a \"read\" request for a file inside the workspace, or {{\"done\":true}} if the ticket is already complete. If the ticket genuinely cannot be done, abort again with the concrete reason — do not repeat the missing-context claim. No prose, no markdown fences, no commentary.",
                self.patch_schema(),
            ));
            let reprompt = follow_up_prompt(&prompt, &follow_up);
            value = self.complete_json(
                role,
                &reprompt,
                self.patch_schema(),
                session,
                EnvelopeKind::CodePatch,
            )?;
            outcome = self.interpret_code_value(&value, session)?;
            // A read request may also arrive on the re-prompt reply;
            // it spends the answering model's own read budget
            // (ADR-046), not a fresh one. An empty reply loops back
            // to the empty-action budget above when that is still
            // unspent (ADR-043).
            outcome = self.handle_read_rounds(role, session, &prompt, outcome, &mut orientation)?;
            let detail = truncate_chars(&claim, 200);
            self.emit(
                AgentEventKind::AbortReprompt {
                    role: role.to_string(),
                    attempt: 1,
                    // `succeeded` records what this re-prompt's own
                    // reply did (ADR-041): patches or done. An empty
                    // reply that later recovers through the
                    // empty-action re-prompt does not retroactively
                    // make this re-prompt a success — the two events
                    // together tell the story (ADR-043).
                    succeeded: matches!(outcome, CodeOutcome::Done | CodeOutcome::Actions(_)),
                    detail,
                },
                session,
            );
        }
        match outcome {
            CodeOutcome::Done => {
                // ADR-119: a parallel child's done is slice-local;
                // the parent gates once after the whole batch.
                if self.parallel_child {
                    self.plan_targets.clear();
                    self.plan_remainder_files.clear();
                    return Ok(Action::Done);
                }
                // ADR-098: done:true while an atomic remainder
                // is pending is not completion — the partial
                // state does not compile and is never reported
                // ok. Proceed to the declared remainder; a
                // coder that keeps declaring done over it
                // aborts honestly after two refusals, with the
                // set rolled back.
                if let Some(atomic) = &mut self.plan_atomic {
                    let remainder = atomic.remainder_files();
                    if !remainder.is_empty() {
                        atomic.done_refusals += 1;
                        let refusals = atomic.done_refusals;
                        let symbol = atomic.symbol.clone();
                        let files: Vec<String> =
                            atomic.files.iter().map(|f| display_rel_path(f)).collect();
                        if refusals > 2 {
                            self.rollback_atomic(
                                session,
                                "coder declared done over a pending atomic remainder",
                            );
                            return Ok(Action::Abort {
                                reason: format!(
                                    "atomic step for `{symbol}` incomplete: coder declared done:true with {} file(s) still pending ({})",
                                    remainder.len(),
                                    remainder
                                        .iter()
                                        .map(|f| display_rel_path(f))
                                        .collect::<Vec<_>>()
                                        .join(", ")
                                ),
                                stop_reason: None,
                            });
                        }
                        self.plan_targets = atomic.remainder_targets();
                        self.plan_remainder_files = remainder.clone();
                        self.boss_done = true;
                        self.emit(
                            AgentEventKind::AtomicStep {
                                symbol,
                                phase: "remainder_pending".to_string(),
                                files,
                                detail: format!(
                                    "done:true refused; proceeding to pending file(s): {}",
                                    remainder
                                        .iter()
                                        .map(|f| display_rel_path(f))
                                        .collect::<Vec<_>>()
                                        .join(", ")
                                ),
                            },
                            session,
                        );
                        return self.code_action(session);
                    }
                }
                self.plan_targets.clear();
                self.plan_remainder_files.clear();
                self.next_terminal_action(session)
            }
            CodeOutcome::Abort(reason) => {
                // ADR-098: an abort mid-atomic-step must not
                // leave a half-applied set as workspace state.
                if self
                    .plan_atomic
                    .as_ref()
                    .is_some_and(|a| !a.patched_files.is_empty())
                {
                    self.rollback_atomic(session, "coder aborted mid-atomic-step");
                } else {
                    self.plan_atomic = None;
                }
                Ok(Action::Abort {
                    reason,
                    stop_reason: abort_stop_reason,
                })
            }
            CodeOutcome::Actions(patches) => {
                self.verification_emitted = false;
                self.canonical_verification_emitted = false;
                self.canonical_test_emitted = false;
                self.selected_test_emitted = false;
                self.selected_test_emitted = false;
                for action in &patches {
                    if let Action::Patch { path, .. } | Action::Rewrite { path, .. } = action {
                        self.changed_files.insert(path.clone());
                    }
                }
                // ADR-098: track progress through the atomic
                // set. A partial reply that patched at least
                // one new declared file is expected progress:
                // the next call targets the declared remainder
                // directly — no gate, no debug round on a
                // known-incomplete state. A reply that made no
                // new progress falls through to the gate, whose
                // failure `on_failure` routes to the remainder.
                let mut remainder_targets: Vec<Target> = Vec::new();
                let mut remainder_files: Vec<PathBuf> = Vec::new();
                if let Some(atomic) = &mut self.plan_atomic {
                    let before = atomic.patched_files.len();
                    for action in &patches {
                        let path = match action {
                            Action::Patch { path, .. } | Action::Rewrite { path, .. } => {
                                Some(path)
                            }
                            _ => None,
                        };
                        if let Some(path) = path {
                            if atomic.files.contains(path) {
                                atomic.patched_files.insert(path.clone());
                            }
                        }
                    }
                    let remainder = atomic.remainder_files();
                    if !remainder.is_empty() && atomic.patched_files.len() > before {
                        remainder_targets = atomic.remainder_targets();
                        remainder_files = remainder;
                    }
                }
                if remainder_files.is_empty() {
                    self.plan_targets.clear();
                    self.plan_remainder_files.clear();
                } else {
                    let (symbol, files) = self
                        .plan_atomic
                        .as_ref()
                        .map(|a| {
                            (
                                a.symbol.clone(),
                                a.files.iter().map(|f| display_rel_path(f)).collect(),
                            )
                        })
                        .unwrap_or_default();
                    self.emit(
                        AgentEventKind::AtomicStep {
                            symbol,
                            phase: "remainder_pending".to_string(),
                            files,
                            detail: format!(
                                "partial atomic edit is expected progress; proceeding to pending file(s) without verification: {}",
                                remainder_files
                                    .iter()
                                    .map(|f| display_rel_path(f))
                                    .collect::<Vec<_>>()
                                    .join(", ")
                            ),
                        },
                        session,
                    );
                    self.plan_targets = remainder_targets;
                    self.plan_remainder_files = remainder_files;
                    self.boss_done = true;
                }
                self.pending_actions.extend(patches);
                self.pending_actions
                    .pop_front()
                    .ok_or_else(|| EngineError::Aborted("empty patch queue".to_string()))
            }
            CodeOutcome::Empty => Ok(Action::Abort {
                reason: "code returned neither patches nor done:true".to_string(),
                stop_reason: None,
            }),
            // A second malformed read in the same call: the one
            // corrective re-prompt (ADR-051) was already spent and
            // the reply still names no file, so the run aborts with
            // the pre-ADR-051 error shape, exactly as before.
            CodeOutcome::MalformedRead => Err(EngineError::Aborted(
                "code asked to read a file but named none — a read request must carry a non-empty \"file\"".to_string(),
            )),
            // Unreachable: `handle_read_rounds` resolves every read
            // request before this match, returning either a terminal
            // outcome or an error. The arm exists so the match stays
            // exhaustive — a read that somehow survived is a harness
            // bug, and aborting honestly beats silently dropping it.
            CodeOutcome::Read { file, .. } => Ok(Action::Abort {
                reason: format!(
                    "unresolved read request for {} reached the action match",
                    display_rel_path(&file)
                ),
                stop_reason: None,
            }),
            // A second malformed graph query: the corrective
            // re-prompt was spent; abort with the detail.
            CodeOutcome::MalformedGraphQuery(detail) => Err(EngineError::Aborted(format!(
                "code graph query rejected after corrective re-prompt: {detail}"
            ))),
            CodeOutcome::GraphQuery(query) => Ok(Action::Abort {
                reason: format!(
                    "unresolved graph query {} {} reached the action match",
                    query.kind.as_str(),
                    query.target
                ),
                stop_reason: None,
            }),
        }
    }

    /// Interpret one code/debug reply: done, an explicit abort, the
    /// patch/rewrite actions it carries, or Empty when it carries
    /// nothing usable. Shared by the first reply and the one
    /// empty-action re-prompt, so both attempts parse identically.
    fn interpret_code_value(
        &mut self,
        value: &Value,
        session: &Session,
    ) -> Result<CodeOutcome, EngineError> {
        // ADR-083: usable outcomes reset the format-failure
        // streak; Empty and MalformedRead count toward it (and
        // stop the step at the cap, before another one-shot
        // re-prompt is spent).
        if value.get("done").and_then(Value::as_bool) == Some(true) {
            self.note_format_success();
            return Ok(CodeOutcome::Done);
        }
        if let Some(reason) = value.get("abort").and_then(Value::as_str) {
            if !reason.trim().is_empty() {
                self.note_format_success();
                return Ok(CodeOutcome::Abort(reason.to_string()));
            }
        }

        let mut patches = Vec::new();
        self.response_files.clear();
        if let Some(list) = value.get("patches").and_then(Value::as_array) {
            for item in list {
                if let Some(action) = self.parse_patch(item)? {
                    patches.push(action);
                }
            }
        } else if value.get("target_hash").is_some() {
            if let Some(action) = self.parse_patch(value)? {
                patches.push(action);
            }
        }
        // A rewrite replaces its whole file, so patches for that same
        // file would apply to pre-rewrite content — drop them.
        // Patches for other files are independent and still apply.
        // The rewrite is parsed after the patches so its `last_patch`
        // (whole-file, no signature) wins over any block signature a
        // dropped same-file patch just recorded.
        let rewrite = match value.get("rewrite") {
            Some(item) => self.parse_rewrite(item)?,
            None => None,
        };
        if let Some(rewrite) = &rewrite {
            if let Action::Rewrite { path, .. } = rewrite {
                let rewrite_path = path.clone();
                patches.retain(|a| match a {
                    Action::Patch { path, .. } => path != &rewrite_path,
                    _ => true,
                });
                patches.insert(0, rewrite.clone());
            }
        }

        if patches.is_empty() {
            // ADR-096: graph query before read — orientation
            // from the graph is cheaper than inlining a file,
            // so a reply carrying both asks the graph first
            // and may still read on the follow-up.
            if value.get("graph_query").is_some_and(|q| !q.is_null()) {
                let role = self
                    .action_role
                    .clone()
                    .unwrap_or_else(|| "code".to_string());
                return match parse_graph_query(value.get("graph_query")) {
                    Ok(Some(query)) => {
                        self.note_format_success();
                        Ok(CodeOutcome::GraphQuery(query))
                    }
                    Ok(None) => Ok(CodeOutcome::Empty),
                    Err(detail) => {
                        self.note_format_failure(
                            &role,
                            &format!("malformed graph query ({detail})"),
                            session,
                        )?;
                        Ok(CodeOutcome::MalformedGraphQuery(detail))
                    }
                };
            }
            // A read request is honoured only when the reply carries
            // nothing actionable (ADR-037): a reply that already has
            // patches (or a rewrite) is progress, and the patches
            // win over the read — the model asked for context it
            // apparently did not need. The read is therefore parsed
            // last, after done/abort/patches/rewrite.
            if let Some(read) = value.get("read") {
                if !read.is_null() {
                    let outcome = self.parse_read_request(read)?;
                    let role = self
                        .action_role
                        .clone()
                        .unwrap_or_else(|| "code".to_string());
                    match outcome {
                        CodeOutcome::MalformedRead => {
                            self.note_format_failure(
                                &role,
                                &format!(
                                    "malformed read request ({})",
                                    malformed_read_detail(value)
                                ),
                                session,
                            )?;
                        }
                        _ => self.note_format_success(),
                    }
                    return Ok(outcome);
                }
            }
            let role = self
                .action_role
                .clone()
                .unwrap_or_else(|| "code".to_string());
            self.note_format_failure(
                &role,
                &format!("empty action ({})", empty_action_detail(value)),
                session,
            )?;
            return Ok(CodeOutcome::Empty);
        }
        self.note_format_success();
        Ok(CodeOutcome::Actions(patches))
    }

    /// Parse a top-level `read` object (`{"file": ..., "block_hash":
    /// ...}`) into a `CodeOutcome::Read`. A missing, empty, or
    /// whitespace-only `file` is a `CodeOutcome::MalformedRead`
    /// (ADR-051): the harness cannot inline nothing, and silently
    /// treating it as an empty action would spend the one
    /// empty-action re-prompt on a request that names no file —
    /// but aborting on the spot killed three live segments for a
    /// well-formed reply whose only fault was an unnamed file, so
    /// the `code_action` loop gives it one corrective re-prompt of
    /// its own. The block hash is optional and carried as the raw
    /// text the model sent — resolution, workspace confinement,
    /// and the secret-file denylist happen in the read round
    /// (`read_inline`), so a read combined with patches can be
    /// decided by precedence first (see `interpret_code_value`).
    fn parse_read_request(&self, item: &Value) -> Result<CodeOutcome, EngineError> {
        let file = item
            .get("file")
            .or_else(|| item.get("path"))
            .or_else(|| item.get("filename"))
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|f| !f.is_empty())
            .map(PathBuf::from);
        let Some(file) = file else {
            return Ok(CodeOutcome::MalformedRead);
        };
        let block_hash = item
            .get("block_hash")
            .or_else(|| item.get("hash"))
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|h| !h.is_empty())
            .map(str::to_string);
        Ok(CodeOutcome::Read { file, block_hash })
    }

    /// Resolve one read request against the workspace (ADR-042).
    ///
    /// Any file inside the workspace may be read — not only this
    /// step's plan targets: ADR-035 slices a big Boss plan to at
    /// most 2 files, so the context the model legitimately needs is
    /// exactly what was sliced out, and the old in-target rule
    /// killed two live runs at step 1 for asking. What replaces it
    /// is confinement plus a secret-file denylist, both fail-closed:
    ///
    /// - The requested path (relative to the workspace root, or
    ///   absolute) is normalized lexically, then canonicalized when
    ///   it exists (for a missing path, its nearest existing
    ///   ancestor is canonicalized and the missing suffix
    ///   re-attached), so `..` traversal and symlinks are resolved
    ///   before anything is read. The resolved target must stay
    ///   inside the canonical workspace root; an escape — relative,
    ///   absolute, or through a symlink — aborts naming the rule
    ///   and inlines nothing.
    /// - A secret-looking path (`is_secret_read_path`) is refused
    ///   the same way. The check runs on the workspace-relative
    ///   requested path and on the canonical target's relative
    ///   path, so a symlink with an innocent name pointing at
    ///   `.env` is still refused.
    /// - A path inside the workspace that does not exist, or is not
    ///   a regular file, is not an abort: it resolves to
    ///   `Missing` / `NotFile` and the read round re-prompts within
    ///   the existing round bound (see `read_inline`).
    fn resolve_read_target(&self, file: &Path) -> Result<ReadTarget, EngineError> {
        let canonical_root = std::fs::canonicalize(&self.config.repo_root).map_err(|e| {
            EngineError::Aborted(format!(
                "cannot resolve workspace root {}: {e}",
                self.config.repo_root.display()
            ))
        })?;
        let candidate = if file.is_absolute() {
            file.to_path_buf()
        } else {
            canonical_root.join(file)
        };
        let normalized = normalize_path_lexically(&candidate);
        let confinement = || {
            EngineError::Aborted(format!(
                "code asked to read {} but it is outside the workspace — reads are limited to files inside the workspace",
                display_rel_path(file)
            ))
        };
        let secret = || {
            EngineError::Aborted(format!(
                "code asked to read {} but secret-looking files are never inlined — reads refuse .env*, credentials*, private-key and similar secret files",
                display_rel_path(file)
            ))
        };
        match std::fs::canonicalize(&normalized) {
            Ok(canonical) => {
                if !canonical.starts_with(&canonical_root) {
                    return Err(confinement());
                }
                let relative = canonical
                    .strip_prefix(&canonical_root)
                    .unwrap_or(&canonical)
                    .to_path_buf();
                // The requested spelling is checked too when it is
                // lexically inside the workspace: `src/../.env`
                // normalizes to `.env`, and a secret name asked for
                // through a symlink alias is still a secret name.
                let requested_relative = normalized.strip_prefix(&canonical_root).ok();
                if is_secret_read_path(&relative)
                    || requested_relative.is_some_and(is_secret_read_path)
                {
                    return Err(secret());
                }
                let relative = if relative.as_os_str().is_empty() {
                    PathBuf::from(".")
                } else {
                    relative
                };
                let metadata = std::fs::metadata(&canonical).map_err(|e| {
                    EngineError::Aborted(format!("cannot read {}: {e}", display_rel_path(file)))
                })?;
                if metadata.is_file() {
                    Ok(ReadTarget::File {
                        relative,
                        canonical,
                    })
                } else {
                    Ok(ReadTarget::NotFile { relative })
                }
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                // The file itself cannot be canonicalized, so resolve
                // the nearest existing ancestor and re-attach the
                // missing suffix: a missing path through a symlinked
                // directory that leaves the workspace is still a
                // confinement escape, not a missing file.
                let resolved = normalized.ancestors().find_map(|ancestor| {
                    let suffix = normalized.strip_prefix(ancestor).ok()?;
                    std::fs::canonicalize(ancestor)
                        .ok()
                        .map(|canonical| canonical.join(suffix))
                });
                let Some(resolved) = resolved else {
                    return Err(confinement());
                };
                if !resolved.starts_with(&canonical_root) {
                    return Err(confinement());
                }
                let relative = resolved
                    .strip_prefix(&canonical_root)
                    .unwrap_or(&resolved)
                    .to_path_buf();
                if is_secret_read_path(&relative)
                    || (!file.is_absolute() && is_secret_read_path(file))
                {
                    return Err(secret());
                }
                let relative = if relative.as_os_str().is_empty() {
                    PathBuf::from(".")
                } else {
                    relative
                };
                Ok(ReadTarget::Missing { relative })
            }
            Err(e) => {
                // A non-NotFound canonicalize failure (a symlink
                // loop, a permission error) is judged lexically:
                // outside the root is a confinement escape, inside
                // is an honest read error.
                if !normalized.starts_with(&canonical_root) {
                    Err(confinement())
                } else {
                    Err(EngineError::Aborted(format!(
                        "cannot read {}: {e}",
                        display_rel_path(file)
                    )))
                }
            }
        }
    }

    /// Render the content one read round inlines, reusing the ADR-031
    /// mechanism: the whole file when it fits `REFERENCE_MAX_BYTES`
    /// — even when a block hash was named (ADR-055), so one round
    /// per small file suffices instead of gathering signatures
    /// block by block until the round budget dies — else the
    /// requested block (resolved with the same `lookup_block` the
    /// patch path uses, so a read and a patch agree on what a hash
    /// names). Scope is the workspace, not the plan (ADR-042):
    /// confinement escapes and secret-looking files abort naming
    /// the rule and inline nothing (see `resolve_read_target`). A
    /// missing path or a path that is not a regular file re-prompts
    /// instead of aborting — asking for a file that is not there is
    /// the same class of mistake as asking for sliced-out context,
    /// and the round bound already caps the cost. An unknown block
    /// hash falls back to the whole file when it fits, and aborts
    /// naming the hash when it does not; a whole-file read of a
    /// file over the cap aborts naming the cap and telling the
    /// model to ask for one block instead. A file that cannot be
    /// read aborts naming the read error — the read round never
    /// inlines nothing silently.
    fn read_inline(
        &self,
        file: &Path,
        block_hash: Option<&str>,
    ) -> Result<ReadInline, EngineError> {
        let (relative, canonical) = match self.resolve_read_target(file)? {
            ReadTarget::File {
                relative,
                canonical,
            } => (relative, canonical),
            ReadTarget::Missing { relative } => {
                let label = display_rel_path(&relative);
                return Ok(ReadInline {
                    section: format!(
                        "READ FILE {label} does not exist in the workspace. No content was inlined.\n"
                    ),
                    key: format!("missing:{label}"),
                    file: label,
                    found: false,
                });
            }
            ReadTarget::NotFile { relative } => {
                let label = display_rel_path(&relative);
                return Ok(ReadInline {
                    section: format!(
                        "READ PATH {label} is not a regular file in the workspace. No content was inlined.\n"
                    ),
                    key: format!("notfile:{label}"),
                    file: label,
                    found: false,
                });
            }
        };
        let label = display_rel_path(&relative);
        // A whole-file read over the cap is refused from metadata,
        // before the file is loaded: asking for a huge log must not
        // pull it into memory just to say no.
        if block_hash.is_none() {
            if let Ok(metadata) = std::fs::metadata(&canonical) {
                if metadata.len() > 2 * 1024 * 1024 {
                    return Err(EngineError::Aborted(format!(
                        "code asked to read {label} whole but the file ({} bytes) is over the {}-byte whole-file read cap — ask for one block by hash instead",
                        metadata.len(),
                        REFERENCE_MAX_BYTES
                    )));
                }
            }
        }
        let content = std::fs::read_to_string(&canonical)
            .map_err(|e| EngineError::Aborted(format!("cannot read {label}: {e}")))?;
        let (section, key) = match block_hash {
            Some(hash_text) => match lookup_block(&content, hash_text) {
                Some((_hash, block)) => {
                    if content.len() <= REFERENCE_MAX_BYTES {
                        // ADR-055: a small file is inlined whole
                        // even when a block was named — gathering
                        // model/store/lib signatures block by
                        // block blew the 4-round budget live
                        // (expense-cli2 resume5) when one round
                        // per file would have done. The label
                        // says so, and names the asked-for block
                        // so the model can find it in the whole.
                        (
                            format!(
                                "READ FILE {label} (whole file, {} bytes; you asked for block {hash_text})\n---\n{}\n---\n",
                                content.len(),
                                content
                            ),
                            format!("whole:{label}:{:016X}", hash_file(&content)),
                        )
                    } else {
                        let lines: Vec<&str> = content.lines().collect();
                        let body = lines[block.start_line - 1..block.end_line].join("\n");
                        (
                            format!(
                                "READ BLOCK {label} hash={:04X} lines={}-{}\n---\n{}\n---\n",
                                (block.hash >> 48) as u16,
                                block.start_line,
                                block.end_line,
                                body
                            ),
                            format!("block:{label}:{:016X}", block.hash),
                        )
                    }
                }
                None => {
                    if content.len() <= REFERENCE_MAX_BYTES {
                        (
                            format!(
                                "READ FILE {label} ({} bytes — the requested block hash {hash_text} was not found, so the whole file is shown instead)\n---\n{}\n---\n",
                                content.len(),
                                content
                            ),
                            format!("whole:{label}:{:016X}", hash_file(&content)),
                        )
                    } else {
                        // Wave-19 dogfood: an invented hash in a
                        // large file aborted the run. Answer
                        // with the block index instead — the
                        // model picks a real hash next round.
                        return Ok(ReadInline {
                            section: block_index_section_capped(
                                &label,
                                &content,
                                &format!(
                                    "READ BLOCK {label} hash={hash_text} was not found; no content was inlined. Valid blocks in this file (ask for one by hash):"
                                ),
                                2048,
                                &BTreeSet::new(),
                                &ranked_task_relevant_blocks(&content, &self.task_text()),
                            ),
                            key: format!("index:{label}:{:016X}", hash_file(&content)),
                            file: label,
                            found: false,
                        });
                    }
                }
            },
            None => {
                if content.len() <= REFERENCE_MAX_BYTES {
                    (
                        format!(
                            "READ FILE {label} ({} bytes)\n---\n{}\n---\n",
                            content.len(),
                            content
                        ),
                        format!("whole:{label}:{:016X}", hash_file(&content)),
                    )
                } else {
                    return Ok(ReadInline {
                        section: block_index_section_capped(
                            &label,
                            &content,
                            &format!(
                                "READ FILE {label} whole ({} bytes) is over the {}-byte whole-file read cap; no content was inlined. Valid blocks in this file (ask for one by hash):",
                                content.len(),
                                REFERENCE_MAX_BYTES
                            ),
                            2048,
                            &BTreeSet::new(),
                            &ranked_task_relevant_blocks(&content, &self.task_text()),
                        ),
                        key: format!("index:{label}:{:016X}", hash_file(&content)),
                        file: label,
                        found: false,
                    });
                }
            }
        };
        Ok(ReadInline {
            file: label,
            section,
            found: true,
            key,
        })
    }

    /// Drive read rounds until the outcome is no longer a read
    /// request. `rounds` counts the rounds spent per answering
    /// model in this `code_action` call (ADR-046): each candidate
    /// gets its own `MAX_READ_ROUNDS` budget, mirroring the
    /// per-candidate abort re-prompt (ADR-044), because inheriting
    /// the refusing model's spent budget starved the fallback
    /// before it had the context (expense-cli run 7). A round is
    /// charged to the model that produced the read request,
    /// resolved at the moment the request is processed: fallbacks
    /// are sticky, so `resolve_model` names the answering model
    /// whether the switch was the ADR-044 refusal advance or a
    /// completion fallback inside a read round's own re-prompt.
    /// The bound per call is therefore candidates ×
    /// `MAX_READ_ROUNDS` rounds (chain ≤5 fallbacks, so ≤24), each
    /// round one completion through `complete_json`, so a
    /// malformed re-prompt reply still gets its one JSON repair,
    /// and cost caps, cancel, the fallback chain, the deadline
    /// reserve (checked inside `complete`, ADR-036) and max_tokens
    /// all apply by construction — no separate deadline-reserve
    /// interaction is needed. One `CodeRead` event is emitted per
    /// round that resolves — including a missing / not-a-regular-
    /// file re-prompt, which spends the round — recording the
    /// workspace-relative file (and block when present); its
    /// `round` restarts per candidate, matching the budget that
    /// would refuse the next ask. A refused read (confinement
    /// escape, secret-looking file, over-cap whole file, unknown
    /// hash on a large file) emits no event: the refusal is the
    /// error itself. A model's read request beyond its budget in
    /// the step aborts naming the limit (ADR-048).
    ///
    /// `read_sections` accumulates every section inlined so far
    /// in the call (ADR-055), shared across candidates, and each
    /// follow-up repeats all of them in the order first asked
    /// for: completions are stateless, so carrying only the
    /// latest read silently dropped the earlier ones — live, the
    /// model re-read a block from two rounds earlier because
    /// that content was no longer in its prompt, then died on
    /// the round cap (expense-cli2 resume5). A byte-identical
    /// section is not accumulated twice: files do not change
    /// inside one `code_action` call, so a re-read of the same
    /// content adds nothing but prompt size. The fallback
    /// inherits the sections its predecessor gathered — context
    /// for free — while its round budget still starts fresh
    /// (ADR-046).
    fn handle_read_rounds(
        &mut self,
        role: &str,
        session: &Session,
        prompt: &str,
        mut outcome: CodeOutcome,
        orientation: &mut OrientationSession,
    ) -> Result<CodeOutcome, EngineError> {
        let rounds = &mut orientation.rounds;
        let read_sections = &mut orientation.sections;
        let cache = &mut orientation.cache;
        // ADR-096: reads and graph queries share one
        // orientation budget per answering model — read 2
        // units, graph query 1, cap 8 (the old four-read
        // bound). Sections accumulate across both kinds
        // (ADR-055): every follow-up repeats all orientation
        // gathered so far, in first-asked order.
        loop {
            // ADR-106 patch-or-abort forcing: the slice already
            // showed the task-relevant blocks of a large file,
            // and this model has spent its tier's orientation
            // rounds since. Deny further orientation once, with
            // the shown-blocks summary, and force
            // patch/done/abort; a second orientation ask after
            // the denial ends the step as a structured abort —
            // an honest outcome, not loop death by budget.
            if matches!(
                outcome,
                CodeOutcome::Read { .. } | CodeOutcome::GraphQuery(_)
            ) {
                if let Some(summary) = self.large_slice_summary.clone() {
                    let model = self.resolve_model(role);
                    let charged = rounds
                        .iter()
                        .find(|(m, _)| *m == model)
                        .map(|(_, b)| b.reads + b.graph_queries)
                        .unwrap_or(0);
                    let limit = patch_or_abort_round_limit(self.role_tier(role));
                    if charged >= limit {
                        if orientation.forced_models.contains(&model) {
                            return Ok(CodeOutcome::Abort(format!(
                                "patch-or-abort forcing (ADR-106): {model} asked for orientation again after the denial; the slice already showed the task-relevant blocks and {charged} orientation round(s) were spent. Shown: {summary}"
                            )));
                        }
                        orientation.forced_models.push(model.clone());
                        self.emit(
                            AgentEventKind::OrientationForced {
                                role: role.to_string(),
                                model: model.clone(),
                                detail: format!(
                                    "{charged} orientation round(s) spent (tier limit {limit}) after relevant blocks were shown; further orientation denied. Shown: {summary}"
                                ),
                            },
                            session,
                        );
                        let mut follow_up = format!(
                            "ORIENTATION DENIED (patch-or-abort): the slice already showed the task-relevant blocks of the large file, and you have spent {charged} orientation round(s) since. No further reads or graph queries will be answered in this step. Shown blocks summary:\n{summary}\n"
                        );
                        follow_up.push_str(&reads_reminder(read_sections));
                        follow_up.push_str(&format!(
                            "Reply with ONLY JSON using exactly this schema:\n{}\nReturn one or more patches (or a whole-file rewrite where one was offered), or {{\"done\":true}} if the ticket is already complete, or an \"abort\" string with the concrete reason the shown blocks cannot be patched. Do NOT send read or graph_query again. No prose, no markdown fences, no commentary.",
                            self.patch_schema()
                        ));
                        let reprompt = follow_up_prompt(prompt, &follow_up);
                        let value = self.complete_json(
                            role,
                            &reprompt,
                            self.patch_schema(),
                            session,
                            EnvelopeKind::CodePatch,
                        )?;
                        outcome = self.interpret_code_value(&value, session)?;
                        continue;
                    }
                }
            }
            // ADR-102: `duplicate_note` is set when the request
            // was already answered in this call — the cached
            // section rides the follow-up again with the note,
            // and no budget unit moves.
            let mut duplicate_note: Option<String> = None;
            let (section, intro) = match &outcome {
                CodeOutcome::Read { file, block_hash } => {
                    let file = file.clone();
                    let block_hash = block_hash.clone();
                    // Resolve first: the canonical key decides
                    // duplicate-vs-new before any budget moves.
                    // A refused read (confinement, secret,
                    // over-cap whole) still aborts exactly as
                    // before, charged or not.
                    let inline = self.read_inline(&file, block_hash.as_deref())?;
                    if let Some(cached) = cache.read_lookup(&self.resolve_model(role), &inline.key)
                    {
                        if cache.note_duplicate(
                            &self.resolve_model(role),
                            &format!("read of {}", inline.file),
                        ) {
                            return Ok(CodeOutcome::Abort(format!(
                                "orientation loop forcing (ADR-106): read of {} was requested again after {MAX_FREE_DUPLICATE_ORIENTATION} duplicate answers from cache in one step — the answer is already in the prompt",
                                inline.file
                            )));
                        }
                        self.duplicate_orientation_count += 1;
                        let round = rounds
                            .iter()
                            .find(|(m, _)| *m == self.resolve_model(role))
                            .map(|(_, b)| b.reads)
                            .unwrap_or(0);
                        self.emit(
                            AgentEventKind::CodeRead {
                                role: role.to_string(),
                                round,
                                file: inline.file.clone(),
                                block_hash: block_hash.clone(),
                                duplicate: true,
                            },
                            session,
                        );
                        duplicate_note = Some(format!(
                            "DUPLICATE read ({}): that content is already inlined below; served from cache, no orientation budget charged. Do NOT ask for it again — patch with what is shown.",
                            inline.file
                        ));
                        (cached, "Here is the content you asked to read:")
                    } else {
                        let model = self.resolve_model(role);
                        let budget = match rounds.iter_mut().find(|(m, _)| *m == model) {
                            Some((_, budget)) => budget,
                            None => {
                                rounds.push((model.clone(), OrientationBudget::default()));
                                &mut rounds.last_mut().expect("just pushed").1
                            }
                        };
                        budget.units += 2;
                        budget.reads += 1;
                        let round = budget.reads;
                        if budget.units
                            > orientation_units_cap(
                                self.role_tier(role),
                                self.large_slice_max_bytes,
                            )
                        {
                            return Err(EngineError::Aborted(format!(
                                "code asked for read round {round} in one step — at most {MAX_READ_ROUNDS} read rounds are allowed per model in one step (orientation budget exhausted for this step); patch with what has been shown, reply done:true, or abort with a reason"
                            )));
                        }
                        cache.read_store(&model, inline.key.clone(), inline.section.clone());
                        self.code_read_count += 1;
                        self.emit(
                            AgentEventKind::CodeRead {
                                role: role.to_string(),
                                round,
                                file: inline.file.clone(),
                                block_hash: block_hash.clone(),
                                duplicate: false,
                            },
                            session,
                        );
                        let intro = if inline.found {
                            "Here is the content you asked to read:"
                        } else {
                            "The read you asked for could not be inlined:"
                        };
                        (inline.section, intro)
                    }
                }
                CodeOutcome::GraphQuery(query) => {
                    let query = query.clone();
                    match cache.graph_lookup(&self.resolve_model(role), &query) {
                        GraphCacheHit::Duplicate(answer) => {
                            if cache.note_duplicate(
                                &self.resolve_model(role),
                                &format!("graph query {} {}", query.kind.as_str(), query.target),
                            ) {
                                return Ok(CodeOutcome::Abort(format!(
                                    "orientation loop forcing (ADR-106): graph query {} {} was requested again after {MAX_FREE_DUPLICATE_ORIENTATION} duplicate answers from cache in one step — the answer is already in the prompt",
                                    query.kind.as_str(),
                                    query.target
                                )));
                            }
                            let round = rounds
                                .iter()
                                .find(|(m, _)| *m == self.resolve_model(role))
                                .map(|(_, b)| b.graph_queries)
                                .unwrap_or(0);
                            self.emit_duplicate_graph_query(
                                role,
                                session,
                                &query,
                                round,
                                answer.len(),
                            );
                            duplicate_note = Some(format!(
                                "DUPLICATE graph query ({} {} depth {}): already answered below; served from cache, no orientation budget charged. Do NOT ask it again — patch with what is shown.",
                                query.kind.as_str(),
                                query.target,
                                query.depth
                            ));
                            (answer, "Here is the graph answer you asked for:")
                        }
                        GraphCacheHit::Upgrade => {
                            // Deeper than cached: re-answer at
                            // max depth, charged once in total —
                            // no new budget unit, and the deeper
                            // answer replaces the shallower one.
                            let old = cache.graph_cached_answer(&self.resolve_model(role), &query);
                            let round = rounds
                                .iter()
                                .find(|(m, _)| *m == self.resolve_model(role))
                                .map(|(_, b)| b.graph_queries)
                                .unwrap_or(0);
                            let answer = self.graph_query_answer(
                                role,
                                session,
                                &query,
                                round,
                                if self.large_slice_summary.is_some() {
                                    1024
                                } else {
                                    1536
                                },
                                false,
                            );
                            if let Some(old) = old {
                                if let Some(slot) = read_sections.iter_mut().find(|s| **s == old) {
                                    *slot = answer.clone();
                                }
                            }
                            cache.graph_store(&self.resolve_model(role), &query, answer.clone());
                            duplicate_note = Some(format!(
                                "Graph query {} {} deepened to depth {}: re-answered below at max depth, still charged once in total.",
                                query.kind.as_str(),
                                query.target,
                                query.depth
                            ));
                            (answer, "Here is the graph answer you asked for:")
                        }
                        GraphCacheHit::Miss => {
                            let model = self.resolve_model(role);
                            let budget = match rounds.iter_mut().find(|(m, _)| *m == model) {
                                Some((_, budget)) => budget,
                                None => {
                                    rounds.push((model.clone(), OrientationBudget::default()));
                                    &mut rounds.last_mut().expect("just pushed").1
                                }
                            };
                            budget.units += 1;
                            budget.graph_queries += 1;
                            let round = budget.graph_queries;
                            if budget.units
                                > orientation_units_cap(
                                    self.role_tier(role),
                                    self.large_slice_max_bytes,
                                )
                            {
                                return Err(EngineError::Aborted(format!(
                                    "code asked for graph query round {round} in one step — orientation budget exhausted for this step; patch with what has been shown, reply done:true, or abort with a reason"
                                )));
                            }
                            let answer = self.graph_query_answer(
                                role,
                                session,
                                &query,
                                round,
                                if self.large_slice_summary.is_some() {
                                    1024
                                } else {
                                    1536
                                },
                                true,
                            );
                            cache.graph_store(&model, &query, answer.clone());
                            (answer, "Here is the graph answer you asked for:")
                        }
                    }
                }
                _ => break,
            };
            if !read_sections.contains(&section) {
                read_sections.push(section);
            }
            let intro = if read_sections.len() > 1 {
                "Here is all the orientation you asked for so far in this step, in the order you first asked for it:"
            } else {
                intro
            };
            let intro = match &duplicate_note {
                Some(note) => format!("{note}\n{intro}"),
                None => intro.to_string(),
            };
            let reprompt = follow_up_prompt(
                prompt,
                &format!(
                    "{intro}\n{}\n\
                     Reply with ONLY JSON using exactly this schema:\n\
                     {}\n\
                     Return one or more patches (or a whole-file rewrite where one was offered), or {{\"done\":true}} if the ticket is already complete, or an \"abort\" string with the reason the ticket cannot be done. You may ask the graph again or read again within the orientation budget (at most {MAX_READ_ROUNDS} read rounds per step; graph queries cost half), but prefer patching with the content above — everything you already gathered stays inlined above, so do not ask for it again. No prose, no markdown fences, no commentary.",
                    accumulated_reads(read_sections),
                    self.patch_schema(),
                ),
            );
            let value = self.complete_json(
                role,
                &reprompt,
                self.patch_schema(),
                session,
                EnvelopeKind::CodePatch,
            )?;
            outcome = self.interpret_code_value(&value, session)?;
        }
        Ok(outcome)
    }

    fn parse_patch(&mut self, item: &Value) -> Result<Option<Action>, EngineError> {
        let file = item
            .get("file")
            .or_else(|| item.get("path"))
            .or_else(|| item.get("filename"))
            .and_then(Value::as_str)
            .map(PathBuf::from)
            .or_else(|| self.plan_targets.first().map(|t| t.file.clone()));
        let Some(file) = file else {
            return Ok(None);
        };
        let hash_text = item
            .get("target_hash")
            .or_else(|| item.get("block_hash"))
            .or_else(|| item.get("hash"))
            .and_then(Value::as_str)
            .map(str::to_string);
        let replacement = item
            .get("replacement")
            .or_else(|| item.get("content"))
            .or_else(|| item.get("text"))
            .and_then(Value::as_str)
            .map(str::to_string);
        // ADR-088: the optional exact old-text anchor. With an
        // anchor, a missing/unknown hash no longer aborts here:
        // the patcher resolves exact anchor, then typographic,
        // then trailing-whitespace tiers, uniqueness required.
        let anchor = item
            .get("anchor")
            .and_then(Value::as_str)
            .map(str::to_string)
            .filter(|a| !a.trim().is_empty());
        let Some(replacement) = replacement else {
            return Ok(None);
        };
        if hash_text.is_none() && anchor.is_none() {
            return Ok(None);
        }
        let full = self.config.repo_root.join(&file);
        let content = std::fs::read_to_string(&full).map_err(|e| {
            EngineError::Aborted(format!("cannot read {}: {e}", display_rel_path(&file)))
        })?;
        let resolved = hash_text
            .as_deref()
            .and_then(|hash_text| lookup_block(&content, hash_text));
        let first_in_file = self.response_files.insert(file.clone());
        let (mut op, signature) = match resolved {
            Some((hash, block)) => (
                PatchOp::new(hash, replacement).with_signature(&block.signature),
                Some(block.signature.clone()),
            ),
            None => match anchor {
                Some(_) => (PatchOp::new(u64::MAX, replacement), None),
                None => {
                    return Err(EngineError::Aborted(format!(
                        "code referenced unknown block hash `{}` in {}",
                        hash_text.as_deref().unwrap_or_default(),
                        display_rel_path(&file)
                    )));
                }
            },
        };
        if let Some(anchor) = anchor {
            op = op.with_anchor(anchor);
        }
        if first_in_file {
            op = op.with_expected_file_hash(hash_file(&content));
        }
        // ADR-117: remember this patch's API shape so a
        // strategy-change round can forbid repeating it.
        self.last_patch_shape = patch_shape_tokens(&op.replacement);
        self.last_patch = Some((file.clone(), signature));
        self.repomap_dirty = true;
        Ok(Some(Action::Patch { path: file, op }))
    }

    /// Parse a top-level `rewrite` object (`{"file": ..., "content": ...}`)
    /// into a whole-file `Action::Rewrite`. Fail-closed: a rewrite for a
    /// file that was never offered one (too large, or no failed
    /// verification on it) aborts the action with a reason naming the
    /// rule, instead of silently applying a whole-file replacement the
    /// prompt never authorised. A missing `file`/`content` is not an
    /// error — like `parse_patch`, it simply means "no rewrite", and
    /// the run proceeds with whatever patches the response carried.
    fn parse_rewrite(&mut self, item: &Value) -> Result<Option<Action>, EngineError> {
        let file = item
            .get("file")
            .or_else(|| item.get("path"))
            .or_else(|| item.get("filename"))
            .and_then(Value::as_str)
            .map(PathBuf::from);
        let content = item
            .get("content")
            .or_else(|| item.get("replacement"))
            .or_else(|| item.get("text"))
            .and_then(Value::as_str)
            .map(str::to_string);
        let (Some(file), Some(content)) = (file, content) else {
            return Ok(None);
        };
        if content.trim().is_empty() {
            return Err(EngineError::Aborted(format!(
                "rewrite for {} has empty content — a rewrite must be the complete file",
                display_rel_path(&file)
            )));
        }
        let full = self.config.repo_root.join(&file);
        let current = std::fs::read_to_string(&full).map_err(|e| {
            EngineError::Aborted(format!("cannot read {}: {e}", display_rel_path(&file)))
        })?;
        if current.len() > REWRITE_MAX_BYTES {
            return Err(EngineError::Aborted(format!(
                "rewrite for {} refused: {} bytes exceeds the {}-byte rewrite cap — use block patches",
                display_rel_path(&file),
                current.len(),
                REWRITE_MAX_BYTES
            )));
        }
        let failures = self.failed_verifications.get(&file).copied().unwrap_or(0);
        if failures < REWRITE_AFTER_FAILED_VERIFICATIONS {
            return Err(EngineError::Aborted(format!(
                "rewrite for {} was not offered: block patches have not failed on it yet ({} failed verifications)",
                display_rel_path(&file),
                failures
            )));
        }
        // The rewrite replaces the file, so there is no block to
        // re-target afterwards: the next Debug round targets the
        // whole file (see `on_failure`).
        self.last_patch_shape = patch_shape_tokens(&content);
        self.last_patch = Some((file.clone(), None));
        self.repomap_dirty = true;
        Ok(Some(Action::Rewrite {
            path: file,
            content,
            expected_file_hash: hash_file(&current),
        }))
    }

    /// The workspace language's canonical verification command: the one
    /// command that must pass on the final file state before a run may
    /// finish `ok`. It comes from the workspace itself
    /// (`LanguageLens::verification_command`), never from the model's
    /// plan text. It is always non-empty today: an undetectable
    /// language resolves to Rust and falls back to `cargo check
    /// --all-targets`, which fails on a non-Rust workspace — fail-closed
    /// by a failing command, not by silence (ADR-028).
    fn canonical_verification_command(&self) -> String {
        self.language().verification_command(&self.config.repo_root)
    }

    /// The workspace language's canonical test command, if it has
    /// one (ADR-039): `LanguageLens::test_command` against the repo
    /// root. `None` means the lens has no universal test runner
    /// (C, or TypeScript with no test script) and the check alone
    /// stands — the gate degrades to ADR-028, never to no gate.
    fn canonical_test_command(&self) -> Option<String> {
        self.language().test_command(&self.config.repo_root)
    }

    /// ADR-099 selection decision: (selected, total, reason,
    /// command). Command is `Some` only for a certain,
    /// proper-subset selection on a `cargo test` gate.
    fn test_selection_decision(
        &mut self,
        canonical_test: &str,
    ) -> (usize, usize, String, Option<String>) {
        if self.config.test_selection_always_full {
            return (
                0,
                0,
                "always_full opt-out; full suite alone".to_string(),
                None,
            );
        }
        if self.test_selection_force_full {
            return (
                0,
                0,
                "selected pass failed; full suite carries the gate".to_string(),
                None,
            );
        }
        if canonical_test != "cargo test" {
            return (
                0,
                0,
                format!("test command `{canonical_test}` has no name filter; full suite alone"),
                None,
            );
        }
        // Refresh the live graph so selection sees final files.
        self.repomap_dirty = true;
        self.ensure_repomap();
        let Some(map) = &self.repomap_map else {
            return (
                0,
                0,
                "no repository map; full suite alone".to_string(),
                None,
            );
        };
        let changed: Vec<PathBuf> = self.changed_files.iter().cloned().collect();
        let selection = map.select_tests(&changed, &self.resolved_edges);
        if let Some(reason) = selection.uncertain_reason {
            return (
                0,
                selection.total,
                format!("uncertain: {reason}; full suite alone"),
                None,
            );
        }
        if selection.selected.len() >= selection.total {
            return (
                selection.selected.len(),
                selection.total,
                "selection is the whole suite; full run stands".to_string(),
                None,
            );
        }
        let command = format!("cargo test -- {}", selection.selected.join(" "));
        (
            selection.selected.len(),
            selection.total,
            format!(
                "graph-connected to {} changed file(s); full suite still runs before review",
                changed.len()
            ),
            Some(command),
        )
    }

    /// The ADR-028/039 terminal gate alone: the next verification
    /// that must still run before `Done` may be considered, or
    /// `None` when the gate has passed on the current file state
    /// (every emitted verification passed, or `on_failure` would
    /// have reset the flags and re-targeted Debug instead of the
    /// engine asking for the next action). Split from
    /// `next_terminal_action` by ADR-050: the gate proves the code
    /// compiles and its tests pass, never that the TASK is
    /// complete, so passing it now leads to the Boss completion
    /// review, not straight to `Done`. Production callers must go
    /// through `next_terminal_action`; this seam exists so the gate
    /// sequence itself stays unit-testable without a model call.
    #[cfg(test)]
    fn next_gate_action(&mut self) -> Result<Option<Action>, EngineError> {
        self.next_gate_action_in(None)
    }

    fn next_gate_action_in(
        &mut self,
        session: Option<&Session>,
    ) -> Result<Option<Action>, EngineError> {
        // The terminal verification is Debug's job; Done uses no tool.
        self.action_role = Some("debug".to_string());
        let canonical = self.canonical_verification_command();
        if canonical.trim().is_empty() {
            // Fail closed: no canonical verification can be determined
            // for this workspace, so the run must not finish `ok` on a
            // model-planned check alone. Unreachable with the current
            // language set (every lens returns a command); kept as
            // defense-in-depth against a future lens returning "" —
            // an empty command through `sh -c` would exit 0 and pass.
            return Err(EngineError::Aborted(
                "no canonical verification command for this workspace language — refusing to finish ok".to_string(),
            ));
        }
        // The model's own planned verification still runs first, as an
        // extra check — but it is never the sole gate for `ok`. Run 13
        // (2026-12-10 live trial) is the proof of why: the plan's
        // `cat src/lib.rs` passed while the file had an unclosed
        // delimiter, and the run declared success on the broken file.
        let planned = self
            .config
            .verification_command
            .as_ref()
            .map(|c| c.trim().to_string())
            .filter(|c| !c.is_empty());
        if let Some(cmd) = &planned {
            if cmd != &canonical && !self.verification_emitted {
                self.verification_emitted = true;
                return Ok(Some(Action::Verify {
                    command: cmd.clone(),
                }));
            }
        }
        // The gate (ADR-028, extended by ADR-039): the canonical
        // check runs on the final file state, every time, whatever
        // the model planned. When the plan already was the canonical
        // command this is the single verify the old code emitted —
        // no double-run. When the model planned something else, the
        // run pays exactly one extra canonical check. A failure here
        // goes through the engine's normal verification-failure path
        // (debug gets the stderr, the run stays resumable), so the
        // gate never aborts a recoverable run.
        if !self.canonical_verification_emitted {
            self.canonical_verification_emitted = true;
            return Ok(Some(Action::Verify {
                command: canonical.clone(),
            }));
        }
        // ADR-099: graph-selected tests run first when the
        // graph can decide; the full canonical test below
        // still runs before completion review, so selection
        // only orders the gate and catches connected failures
        // early. Uncertain/opted-out/forced-full selection is
        // stated in the event + summary, never silent.
        if !self.selected_test_emitted {
            self.selected_test_emitted = true;
            if let Some(test) = self.canonical_test_command() {
                let decision = self.test_selection_decision(&test);
                self.last_test_selection = Some((decision.0, decision.1, decision.2.clone()));
                if let Some(session) = session {
                    self.emit(
                        AgentEventKind::TestSelection {
                            selected: decision.0,
                            total: decision.1,
                            reason: decision.2.clone(),
                        },
                        session,
                    );
                }
                if let Some(command) = decision.3 {
                    return Ok(Some(Action::Verify { command }));
                }
            }
        }
        // The second half of the ADR-039 gate: the canonical test
        // command runs after the check, on the same final file
        // state, before `Done`. Deduplicated exactly like the
        // check: when the model already planned the test command it
        // ran first as the extra check, and when the test command
        // equals the check command (impossible today — no lens
        // returns the same string for both — but guarded so the
        // shape stays safe if one ever does) it already ran as the
        // check. A lens with no test command skips this step and
        // the check alone stands. A failing test gate is an
        // ordinary verification failure, like a failing check.
        if let Some(test) = self.canonical_test_command() {
            let already_run = test == canonical
                || (self.verification_emitted && planned.as_deref() == Some(test.as_str()));
            if !self.canonical_test_emitted && !already_run {
                self.canonical_test_emitted = true;
                return Ok(Some(Action::Verify { command: test }));
            }
        }
        Ok(None)
    }

    /// Whether the Boss completion review (ADR-050) runs before
    /// `Done` is accepted. Deliberate skips: chat mode (read-only,
    /// nothing to complete — and it returns `Done` before ever
    /// reaching the terminal seam), offline/mock paths without a
    /// live Boss, and an external Boss role (the calling agent
    /// judges completion itself — that is the external-Boss
    /// contract, so Assembly must not place the call it was told
    /// not to place). Every write mode (code, web, debug) reviews:
    /// the false-positive family is not code-mode-specific. That
    /// the Boss just planned `done:true` is NOT a skip — the
    /// planner and reviewer prompts differ, and the incident this
    /// fixes is exactly a planner declaring done over stub files.
    fn completion_review_applies(&self) -> bool {
        self.is_live()
            && self.config.mode.allows_writes()
            && self.config.role_models.get("boss").map(String::as_str)
                != Some(va_core::agent_roles::EXTERNAL_MODEL)
    }

    /// The terminal sequence: the ADR-028/039 gate first (planned
    /// check, canonical check, canonical test), then — once the
    /// gate has passed on the final file state — the Boss
    /// completion review (ADR-050) before `Done` is accepted. The
    /// gate proves compilation and passing tests; it cannot read
    /// the TASK, so a run that built two of five demanded files
    /// used to finish `ok` over 1-line stubs (expense-cli
    /// `run-01f861d9ca5fb7df`). The review is one Boss completion
    /// through `complete_json`, so JSON repair, caps, cancel, the
    /// deadline reserve and the fallback chain all apply.
    ///
    /// A rejecting review sends the run back to planning with the
    /// missing items (see `boss_plan`'s planner-only section) and
    /// this call returns whatever that round produces — patches,
    /// a verify, or, when the Boss plans nothing, the terminal
    /// sequence again. Post-review patches reset the gate flags in
    /// `code_action`'s Actions arm exactly as any patches do, so
    /// the gate must pass again on the new file state before the
    /// next review. At most `MAX_COMPLETION_REVIEW_REJECTIONS`
    /// rejections may send the run back per segment; the next one
    /// aborts honestly naming the still-missing items. A review
    /// reply that does not parse (after JSON repair) or does not
    /// match the schema counts as a rejection, never a silent
    /// accept; a review call that fails outright (transport /
    /// fallback exhaustion) aborts naming the review failure —
    /// `Done` is never accepted on a review that did not happen.
    fn next_terminal_action(&mut self, session: &Session) -> Result<Action, EngineError> {
        if let Some(action) = self.next_gate_action_in(Some(session))? {
            return Ok(action);
        }
        // ADR-098: the gate passed on the full atomic set —
        // the step is complete and its snapshot is discarded.
        // (A rejecting completion review replans ordinarily.)
        self.plan_atomic = None;
        if !self.completion_review_applies() {
            return Ok(Action::Done);
        }
        // ADR-090: a parsed rejection on truncated evidence gets
        // exactly one targeted expanded-evidence review before it
        // counts as a rejection — the harness must not reject for
        // invisibility it caused with its own caps. An accepting
        // review, an unparseable reply, and a rejection on
        // untruncated evidence never spend the extra call.
        let mut expanded = false;
        let (complete, missing) = loop {
            self.completion_reviews += 1;
            let attempt = self.completion_reviews;
            let prompt = self.completion_review_prompt(session, expanded);
            let (complete, missing, judged) = match self.complete_json(
                "boss",
                &prompt,
                COMPLETION_REVIEW_SCHEMA,
                session,
                EnvelopeKind::CompletionReview,
            ) {
                Ok(value) => {
                    // ADR-083: a parsed review judgment is a usable
                    // envelope, accepting or rejecting.
                    self.note_format_success();
                    let (complete, missing) = interpret_completion_review(&value);
                    (complete, missing, true)
                }
                // `complete_json` signals a reply that stayed unparseable
                // after its one JSON repair with the typed
                // `UnparseableOutput` variant (ADR-070); every other
                // error is the call itself failing. The distinction is
                // the design: unparseable is a rejecting review (the
                // Boss answered, just not in schema), a failed call is
                // an honest abort (no judgment was obtained).
                Err(EngineError::UnparseableOutput(_)) => (
                    false,
                    vec!["completion review reply was not parseable".to_string()],
                    false,
                ),
                Err(e) => {
                    let detail =
                        truncate_chars(&format!("completion review call failed: {e}"), 300);
                    self.emit(
                        AgentEventKind::CompletionReview {
                            attempt,
                            complete: false,
                            missing_count: 0,
                            detail,
                        },
                        session,
                    );
                    // Typed errors (cost cap, cancel, deadline reserve)
                    // keep their variant so their error kinds and
                    // resumability survive; a plain abort is wrapped so
                    // the record names the review failure. The original
                    // text stays embedded, so the auto-resume classifier
                    // (ADR-038) still sees a transport failure as one.
                    return Err(match e {
                        EngineError::Aborted(msg) => EngineError::Aborted(format!(
                            "completion review failed — refusing to finish ok without it: {msg}"
                        )),
                        // ADR-061: an upstream failure during the
                        // review keeps its typed variant (and stop
                        // reason) under the review wording.
                        EngineError::UpstreamUnavailable(msg) => {
                            EngineError::UpstreamUnavailable(format!(
                            "completion review failed — refusing to finish ok without it: {msg}"
                        ))
                        }
                        other => other,
                    });
                }
            };
            let detail = if complete {
                "task judged complete".to_string()
            } else {
                truncate_chars(&missing.join("; "), 300)
            };
            self.emit(
                AgentEventKind::CompletionReview {
                    attempt,
                    complete,
                    missing_count: missing.len() as u32,
                    detail,
                },
                session,
            );
            if complete || expanded || !judged || !review_evidence_truncated(&prompt) {
                break (complete, missing);
            }
            expanded = true;
        };
        if complete {
            return Ok(Action::Done);
        }
        self.completion_review_rejections += 1;
        if self.completion_review_rejections > MAX_COMPLETION_REVIEW_REJECTIONS {
            return Err(EngineError::ReviewRejected(format!(
                "completion review still incomplete after {} rejections in this run segment — still missing: {}; refusing to finish ok (resume to continue)",
                self.completion_review_rejections,
                truncate_chars(&missing.join("; "), 600)
            )));
        }
        // Keep working: the missing items go to the next planning
        // round, and this call returns that round's first action.
        // The planned-verification flag resets so the new plan's own
        // check runs; the canonical check/test flags stand until
        // patches land, at which point `code_action` resets all
        // three and the whole gate re-runs before the next review.
        self.pending_completion_missing = missing;
        self.boss_done = false;
        self.plan_targets.clear();
        self.plan_remainder_files.clear();
        self.verification_emitted = false;
        self.boss_plan(session)?;
        if self.plan_targets.is_empty() {
            // The Boss planned nothing (done:true again, or an empty
            // plan): the terminal sequence decides — gate, then a
            // fresh review, which counts toward the same bound.
            return self.next_terminal_action(session);
        }
        self.code_action(session)
    }

    /// The completion-review prompt (ADR-050): the TASK, a bounded
    /// workspace inventory (paths with byte/line counts, plus —
    /// review-only, ADR-059/090 — each listed file's whole-file
    /// symbol index and capped head, or symbol signatures and
    /// tail on the expanded targeted round), and the
    /// verification results the gate just produced. The
    /// instruction is narrow on purpose: judge only whether the
    /// TASK's stated requirements are present; a stub/placeholder
    /// head the TASK names means incomplete even when the file's
    /// size looks plausible; do not demand quality beyond the
    /// TASK.
    fn completion_review_prompt(&self, session: &Session, expanded: bool) -> String {
        format!(
            "COMPLETION REVIEW — judge whether the TASK below is complete in the workspace as it stands now.\n\n\
             TASK\n{}\n\n\
             WORKSPACE INVENTORY (source file paths with byte/line counts; a listed file may be followed by its first lines prefixed \"    | \" — its head, capped per file and in total; \"[head truncated]\" marks a cut head)\n{}\n\n\
             VERIFICATION RESULTS\n{}\n\n\
             Rules:\n\
             - Judge only whether the TASK's stated requirements are present in the workspace. The verification results prove the code compiles and its tests pass; they do not prove the TASK is complete.\n\
             - Use the symbol index and file heads as evidence, not only the counts: the symbol index covers the whole file, so an implementation or test named there is present even when it sits below the head. A placeholder/stub head named by the TASK (for example a TODO/placeholder comment, an empty body, or a 1-line `fn main() {{}}` where the TASK demands a CLI) means the task is incomplete even if its byte/line counts look plausible, and evidence showing the TASK's demanded behaviour is evidence it is present. A truncated or omitted head or symbol index proves nothing by itself — never reject solely because evidence was cut; judge by the counts, symbols, verification, and the rest of the inventory, and name a concrete missing requirement if you reject.\n\
             - Do not demand quality, features, or tests beyond what the TASK states. A small file is complete when the TASK only asks for something small.\n\
             - Reply with JSON only, no prose, using exactly this schema:\n\
             {}\n\
             - If every requirement in the TASK is present, reply {{\"complete\":true,\"missing\":[]}}.\n\
             - Otherwise reply {{\"complete\":false,\"missing\":[\"each concrete requirement still missing, naming the file or behaviour\"]}}.",
            self.task_text(),
            // Evidence included: review-only (ADR-059/090).
            self.workspace_inventory(
                session,
                if expanded {
                    InventoryEvidence::ExpandedReview
                } else {
                    InventoryEvidence::Review
                },
            ),
            self.verification_summary(),
            COMPLETION_REVIEW_SCHEMA,
        )
    }

    /// The verification outcomes the review is told about: the
    /// planned check, the canonical check, and the canonical test,
    /// as they stand when the gate has passed. "Passed" is exact at
    /// this seam: the gate only reaches the review after every
    /// emitted verification passed (a failure resets the flags in
    /// `on_failure` and re-targets Debug instead).
    fn verification_summary(&self) -> String {
        let canonical = self.canonical_verification_command();
        let planned = self
            .config
            .verification_command
            .as_ref()
            .map(|c| c.trim().to_string())
            .filter(|c| !c.is_empty());
        let mut lines = Vec::new();
        match &planned {
            None => lines.push("- planned verification: none planned".to_string()),
            Some(cmd) if self.verification_emitted => {
                lines.push(format!("- planned verification `{cmd}`: passed"));
            }
            Some(cmd) => lines.push(format!(
                "- planned verification `{cmd}`: same as the canonical check, ran once as the gate"
            )),
        }
        lines.push(format!("- canonical check `{canonical}`: passed"));
        match self.canonical_test_command() {
            None => lines.push(
                "- canonical test: none for this language lens; the check alone stands"
                    .to_string(),
            ),
            Some(test) if self.canonical_test_emitted => {
                lines.push(format!("- canonical test `{test}`: passed"));
            }
            Some(test) => lines.push(format!(
                "- canonical test `{test}`: passed (already run as the planned or canonical command)"
            )),
        }
        lines.join("\n")
    }

    /// A deterministic, bounded inventory of the workspace's source
    /// files for the completion review (ADR-050) and the Boss plan
    /// prompt (ADR-052): relative paths with byte counts, plus
    /// line counts for files small enough to count cheaply. With
    /// review evidence (ADR-059/090) each listed regular file is
    /// followed by its whole-file symbol index and capped head —
    /// or, expanded, symbol signatures and tail — at most the
    /// evidence level's per-file rendered bytes and total across
    /// the inventory, separators and the omitted-evidence note
    /// included, so the evidence inventory is at most that total
    /// longer than the lean one. The Boss plan passes `Lean` and
    /// its prompt is byte-unchanged. Files the run touched and
    /// files the TASK names come first (they are what
    /// completeness is judged on, and they claim the evidence
    /// budget first), then the rest in
    /// path order; the listing caps at `MAX_INVENTORY_FILES` and
    /// says so. `target/`, `.ai/`, `.git/` and `node_modules/` are
    /// excluded, secret-looking paths (the ADR-042 denylist) are
    /// excluded from listing and therefore from heads, and
    /// symlinks are not followed.
    fn workspace_inventory(&self, session: &Session, evidence: InventoryEvidence) -> String {
        let root = self.config.repo_root.clone();
        // Files this run patched, from the session trajectory.
        let mut touched: Vec<PathBuf> = Vec::new();
        if let Ok(path) = session.current_path() {
            for id in path {
                if let Some(node) = session.get(id) {
                    if let NodeKind::Patch { path: rel, .. } = &node.kind {
                        let rel = PathBuf::from(rel);
                        if !touched.contains(&rel) {
                            touched.push(rel);
                        }
                    }
                }
            }
        }
        touched.sort();
        let task_text = self.task_text();
        let task_lower = task_text.to_lowercase();
        let task_named = task_named_files(&task_text, &root);
        // Bounded recursive walk for the remaining source files.
        let mut walked: Vec<PathBuf> = Vec::new();
        let mut visited = 0usize;
        let mut walk_truncated = false;
        let mut stack: Vec<PathBuf> = vec![PathBuf::new()];
        while let Some(dir) = stack.pop() {
            let Ok(entries) = std::fs::read_dir(root.join(&dir)) else {
                continue;
            };
            let mut entries: Vec<_> = entries.flatten().collect();
            entries.sort_by_key(|e| e.file_name());
            for entry in entries {
                visited += 1;
                if visited > MAX_INVENTORY_ENTRIES_VISITED {
                    walk_truncated = true;
                    break;
                }
                let rel = dir.join(entry.file_name());
                let Ok(file_type) = entry.file_type() else {
                    continue;
                };
                if file_type.is_dir() {
                    let name = entry.file_name().to_string_lossy().to_string();
                    if !matches!(name.as_str(), "target" | ".ai" | ".git" | "node_modules")
                        && !is_secret_read_path(&rel)
                    {
                        stack.push(rel);
                    }
                } else if file_type.is_file()
                    && !is_secret_read_path(&rel)
                    && is_source_like_path(&rel)
                {
                    walked.push(rel);
                }
            }
            if walk_truncated {
                break;
            }
        }
        walked.sort();
        let touched_set: BTreeSet<PathBuf> = touched.iter().cloned().collect();
        let task_named_set: BTreeSet<PathBuf> = task_named.iter().cloned().collect();
        // Tiers in order, de-duplicated: touched, task-named, rest.
        let mut ordered: Vec<PathBuf> = Vec::new();
        for rel in touched.into_iter().chain(task_named).chain(walked) {
            if inventory_path_allowed(&rel) && !ordered.contains(&rel) {
                ordered.push(rel);
            }
        }
        if ordered.is_empty() {
            return "(no source files found in the workspace)".to_string();
        }
        let total = ordered.len();
        // ADR-104 Boss inventory diet: only the Lean listing,
        // only when it would exceed the byte cap (estimated from
        // path lengths, so small workspaces stay byte-identical
        // and no file is read just to decide). Ranked fill:
        // touched, task-named, task-relevant (path tokens or a
        // defined symbol named in the task), hubs by exact/
        // resolved degree, then path order. Omitted count and
        // top omitted trees are stated — omitted files exist,
        // and the note says how to orient beyond the list.
        if evidence == InventoryEvidence::Lean {
            let estimated: usize = ordered
                .iter()
                .take(MAX_INVENTORY_FILES)
                .map(|rel| display_rel_path(rel).len() + 36)
                .sum();
            if estimated > MAX_BOSS_INVENTORY_BYTES {
                return self.ranked_boss_inventory(
                    &root,
                    &ordered,
                    &touched_set,
                    &task_named_set,
                    &task_text,
                    walk_truncated,
                );
            }
        }
        let mut lines: Vec<String> = Vec::new();
        // Evidence budget (ADR-059/090): the reserve keeps room
        // for the omitted-evidence note, so evidence plus
        // separators plus that note never grow the inventory past
        // the level's total bound.
        let mut heads_budget = evidence
            .total_cap()
            .saturating_sub(INVENTORY_HEAD_OMITTED_NOTE_RESERVE);
        let mut heads_omitted = 0usize;
        for rel in ordered.iter().take(MAX_INVENTORY_FILES) {
            let full = root.join(rel);
            let Ok(metadata) = std::fs::symlink_metadata(&full) else {
                lines.push(format!("- {} — missing", display_rel_path(rel)));
                continue;
            };
            if !metadata.is_file() {
                continue;
            }
            let bytes = metadata.len();
            if bytes <= INVENTORY_LINE_COUNT_MAX_BYTES {
                match std::fs::read(&full) {
                    Ok(content) => {
                        let mut count = content.iter().filter(|b| **b == b'\n').count();
                        if !content.is_empty() && !content.ends_with(b"\n") {
                            count += 1;
                        }
                        lines.push(format!(
                            "- {} — {bytes} bytes, {count} lines",
                            display_rel_path(rel)
                        ));
                    }
                    Err(_) => lines.push(format!("- {} — {bytes} bytes", display_rel_path(rel))),
                }
            } else {
                lines.push(format!("- {} — {bytes} bytes", display_rel_path(rel)));
            }
            if evidence.include_evidence() {
                // The cap leaves one byte for the separator newline
                // joining the evidence block to the inventory, so
                // the budget accounts for every byte evidence adds.
                let cap = evidence.per_file_cap().min(heads_budget.saturating_sub(1));
                match inventory_evidence_block(rel, &full, bytes, cap, &task_lower, evidence) {
                    Some(block) => {
                        heads_budget -= block.len() + 1;
                        lines.push(block);
                    }
                    None => heads_omitted += 1,
                }
            }
        }
        if heads_omitted > 0 {
            lines.push(format!(
                "[file heads omitted for {heads_omitted} listed file(s): {}-byte head budget reached]",
                evidence.total_cap()
            ));
        }
        if total > MAX_INVENTORY_FILES {
            lines.push(format!(
                "[inventory truncated: showing {} of {total} source files]",
                MAX_INVENTORY_FILES
            ));
        } else if walk_truncated {
            lines.push("[inventory truncated: workspace too large to list fully]".to_string());
        }
        lines.join("\n")
    }

    /// Ranked, byte-capped Boss inventory (ADR-104). See the
    /// diet branch in `workspace_inventory` for when this runs.
    fn ranked_boss_inventory(
        &self,
        root: &Path,
        ordered: &[PathBuf],
        touched: &BTreeSet<PathBuf>,
        task_named: &BTreeSet<PathBuf>,
        task_text: &str,
        walk_truncated: bool,
    ) -> String {
        let degrees = self
            .repomap_map
            .as_ref()
            .map(|map| map.file_degrees(&self.resolved_edges))
            .unwrap_or_default();
        // Task words for path-token relevance: lowercase,
        // at least 3 chars, common verbs/articles excluded so
        // "add" does not make every add_* file relevant.
        let task_words: BTreeSet<String> = task_text
            .split(|c: char| !c.is_alphanumeric() && c != '_')
            .map(|w| w.to_lowercase())
            .filter(|w| {
                w.len() >= 3
                    && !matches!(
                        w.as_str(),
                        "add"
                            | "the"
                            | "and"
                            | "for"
                            | "with"
                            | "this"
                            | "that"
                            | "from"
                            | "into"
                            | "when"
                            | "then"
                            | "file"
                            | "files"
                            | "test"
                            | "tests"
                    )
            })
            .collect();
        // Files defining a symbol the task names as a whole word.
        let mut symbol_relevant: BTreeSet<PathBuf> = BTreeSet::new();
        if let Some(map) = &self.repomap_map {
            for (path, entry) in &map.files {
                if entry
                    .symbols
                    .iter()
                    .any(|sym| sym.name.len() >= 3 && contains_symbol_word(task_text, &sym.name))
                {
                    symbol_relevant.insert(path.clone());
                }
            }
        }
        let relevance = |rel: &Path| -> usize {
            let mut score = 0usize;
            for component in rel.components() {
                let text = component.as_os_str().to_string_lossy().to_lowercase();
                for token in text.split(|c: char| !c.is_alphanumeric()) {
                    if task_words.contains(token) {
                        score += 1;
                    }
                }
            }
            if symbol_relevant.contains(rel) {
                score += 2;
            }
            score
        };
        let tier = |rel: &Path| -> u8 {
            if touched.contains(rel) {
                0
            } else if task_named.contains(rel) {
                1
            } else if relevance(rel) > 0 {
                2
            } else if degrees.get(rel).copied().unwrap_or(0) > 0 {
                3
            } else {
                4
            }
        };
        let mut ranked: Vec<PathBuf> = ordered.to_vec();
        ranked.sort_by(|a, b| {
            tier(a)
                .cmp(&tier(b))
                .then_with(|| relevance(b).cmp(&relevance(a)))
                .then_with(|| {
                    degrees
                        .get(b)
                        .copied()
                        .unwrap_or(0)
                        .cmp(&degrees.get(a).copied().unwrap_or(0))
                })
                .then_with(|| a.cmp(b))
        });
        let budget = MAX_BOSS_INVENTORY_BYTES - BOSS_INVENTORY_NOTE_RESERVE;
        let mut lines: Vec<String> = Vec::new();
        let mut used = 0usize;
        let mut shown: BTreeSet<PathBuf> = BTreeSet::new();
        for rel in &ranked {
            let full = root.join(rel);
            let line = match std::fs::symlink_metadata(&full) {
                Ok(metadata) if metadata.is_file() => {
                    let bytes = metadata.len();
                    if bytes <= INVENTORY_LINE_COUNT_MAX_BYTES {
                        match std::fs::read(&full) {
                            Ok(content) => {
                                let mut count = content.iter().filter(|b| **b == b'\n').count();
                                if !content.is_empty() && !content.ends_with(b"\n") {
                                    count += 1;
                                }
                                format!(
                                    "- {} — {bytes} bytes, {count} lines",
                                    display_rel_path(rel)
                                )
                            }
                            Err(_) => {
                                format!("- {} — {bytes} bytes", display_rel_path(rel))
                            }
                        }
                    } else {
                        format!("- {} — {bytes} bytes", display_rel_path(rel))
                    }
                }
                Ok(_) => continue,
                Err(_) => format!("- {} — missing", display_rel_path(rel)),
            };
            if used + line.len() + 1 > budget && !lines.is_empty() {
                continue;
            }
            used += line.len() + 1;
            shown.insert(rel.clone());
            lines.push(line);
        }
        let omitted: Vec<&PathBuf> = ranked.iter().filter(|rel| !shown.contains(*rel)).collect();
        if !omitted.is_empty() {
            let mut trees: BTreeMap<String, usize> = BTreeMap::new();
            for rel in &omitted {
                let top = rel
                    .components()
                    .next()
                    .map(|c| c.as_os_str().to_string_lossy().to_string())
                    .unwrap_or_default();
                *trees.entry(top).or_default() += 1;
            }
            let mut tree_list: Vec<(String, usize)> = trees.into_iter().collect();
            tree_list.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            let trees_text = tree_list
                .iter()
                .take(4)
                .map(|(name, count)| format!("{name}: {count}"))
                .collect::<Vec<_>>()
                .join(", ");
            lines.push(format!(
                "[inventory capped at {MAX_BOSS_INVENTORY_BYTES} bytes: showing {} of {} source files, task-relevant and hub files first; {} omitted ({trees_text}) — omitted files exist; use graph_query or read to orient beyond this list{}]",
                shown.len(),
                ordered.len(),
                omitted.len(),
                if walk_truncated {
                    "; workspace too large to walk fully"
                } else {
                    ""
                }
            ));
        }
        let mut out = lines.join("\n");
        if out.len() > MAX_BOSS_INVENTORY_BYTES {
            // The note reserve should prevent this; truncate on
            // a char boundary rather than ever exceed the cap.
            let mut cut = MAX_BOSS_INVENTORY_BYTES;
            while !out.is_char_boundary(cut) {
                cut -= 1;
            }
            out.truncate(cut);
        }
        out
    }

    /// Deterministic offline synthesis, used only by unit tests and
    /// `--offline-mock`. A no-op patch preserves the file byte-for-byte.
    fn offline_action(&mut self, _session: &Session) -> Result<Action, EngineError> {
        self.action_role = Some("code".to_string());
        if self.offline_patched {
            return Ok(Action::Done);
        }
        let raw = std::fs::read_to_string(self.config.repo_root.join(".ai").join("active_task.md"))
            .unwrap_or_default();
        let task = parse_active_task(&raw);
        let file = task
            .active
            .as_ref()
            .and_then(|a| a.files_allowed.first())
            .map(PathBuf::from)
            .or_else(|| {
                if self.config.repo_root.join("README.md").exists() {
                    Some(PathBuf::from("README.md"))
                } else {
                    None
                }
            });
        let Some(file) = file else {
            self.offline_patched = true;
            return Ok(Action::Done);
        };
        let full = self.config.repo_root.join(&file);
        let content = std::fs::read_to_string(&full).map_err(|e| {
            EngineError::Aborted(format!(
                "offline-mock cannot read {}: {e}",
                display_rel_path(&file)
            ))
        })?;
        let blocks = segment_blocks(&content);
        let Some(block) = blocks.first() else {
            self.offline_patched = true;
            return Ok(Action::Done);
        };
        let lines: Vec<&str> = content.lines().collect();
        let body = lines[block.start_line - 1..block.end_line].join("\n");
        let op = PatchOp::new(block.hash, body)
            .with_expected_file_hash(hash_file(&content))
            .with_signature(&block.signature);
        self.offline_patched = true;
        Ok(Action::Patch { path: file, op })
    }

    /// Resolve and return the model that will drive the active role. Used by
    /// the CLI to size the context window to the actual model.
    pub fn active_model(&mut self, role: &str) -> String {
        self.resolve_model(role)
    }

    /// Read-only architect query (`vibe-assembly chat`, `prompt --mode chat`).
    /// Never emits a patch and never writes to the repository.
    pub fn ask(&mut self, question: &str, session: &Session) -> Result<String, EngineError> {
        Ok(self.ask_inner(question, session, None)?.text)
    }

    /// Chat ask with token streaming where the provider
    /// supports it (ADR-116): deltas reach `on_delta` as they
    /// arrive; the outcome states streamed vs synchronous
    /// fallback honestly. The offline mock never calls the
    /// sink and says so.
    pub fn ask_streaming(
        &mut self,
        question: &str,
        session: &Session,
        on_delta: &mut dyn FnMut(&str),
    ) -> Result<AskOutcome, EngineError> {
        self.ask_inner(question, session, Some(on_delta))
    }

    fn ask_inner(
        &mut self,
        question: &str,
        session: &Session,
        on_delta: Option<&mut dyn FnMut(&str)>,
    ) -> Result<AskOutcome, EngineError> {
        if self.config.offline_mock {
            return Ok(AskOutcome {
                text: format!(
                    "Offline mock read-only answer (mode=chat, language={}).\n\
                     No router call was made and no file was written.\n\n\
                     Question: {question}",
                    self.language().as_str()
                ),
                delivery: ChatDelivery::Synchronous {
                    reason: "offline mock: no model call was made".to_string(),
                },
            });
        }
        self.layers.reset_to_base();
        self.ensure_repomap();
        let (surface, _) = session
            .context_surface_with_budget(&self.config.context)
            .map_err(|e| EngineError::Aborted(format!("context surface: {e}")))?;
        let working_set = self.working_set(session);
        let prompt = format!(
            "QUESTION\n{question}\n\nREPOSITORY MAP (symbols bound to block hashes)\n{}\n\n\
             SESSION CONTEXT\n{}\n\n\
             Answer in prose with concrete file/block references. This is a read-only session: \
             do not emit patches, do not propose running mutating commands.",
            self.repomap_rendered.as_deref().unwrap_or(""),
            surface.render_with_working_set(&working_set),
        );
        let (text, delivery) = self.complete_with_delivery("chat", &prompt, session, on_delta)?;
        Ok(AskOutcome { text, delivery })
    }

    /// Record an evidence-backed lesson for a failure (once per signature).
    fn reflect(&mut self, failure: &StepFailure) {
        if self
            .experience
            .entries()
            .iter()
            .any(|e| e.signature == failure.signature())
        {
            return;
        }
        let mut invariant_evidence = vec![format!("command `{}` failed", failure.command)];
        for line in failure.detail.lines().take(3) {
            if !line.trim().is_empty() {
                invariant_evidence.push(line.trim().to_string());
            }
        }
        let domain_evidence = failure
            .file
            .as_ref()
            .map(|f| vec![format!("file `{f}` is in scope")])
            .unwrap_or_default();
        let invariant = RecoveryCandidate::invariant(
            format!(
                "restore the last verified state, then satisfy `{}` before changing anything else",
                failure.command
            ),
            invariant_evidence,
        );
        let domain = RecoveryCandidate::domain(
            format!(
                "follow the existing {} pattern in this project before introducing a new one",
                failure.language
            ),
            domain_evidence,
        );
        let decision = ContrastiveRecovery::choose(&invariant, &domain);
        let entry = ContrastiveRecovery::reflect(failure, &decision);
        let _ = self.experience.record(entry);
    }
}

impl Planner for LiveRouterPlanner {
    /// The role that produced the last action, for the engine's per-role
    /// tool scoping. Scripted (mock) actions act as Code; queued patches
    /// keep the role the Code/Debug response that produced them carried.
    fn acting_role(&self) -> Option<&str> {
        self.action_role.as_deref()
    }

    /// Store the run deadline the engine hands over, so `complete`
    /// can enforce the reserve (ADR-036).
    fn set_deadline(&mut self, deadline: Option<std::time::Instant>) {
        self.deadline = deadline;
    }

    fn next_action(&mut self, session: &Session) -> Result<Action, EngineError> {
        // Deterministic scripted actions (unit tests only).
        if let Some(actions) = &mut self.config.mock_actions {
            let action = actions
                .get(self.step_index)
                .cloned()
                .unwrap_or(Action::Done);
            self.step_index += 1;
            self.action_role = Some("code".to_string());
            return Ok(action);
        }
        if let Some(action) = self.pending_actions.pop_front() {
            return Ok(action);
        }
        // ADR-119: successful parallel patches drained and
        // checkpointed; now the failed group's turn to surface.
        if let Some(failure) = self.pending_parallel_failure.take() {
            return Ok(Action::Abort {
                reason: format!(
                    "parallel step partially failed (successful groups were applied): {failure}"
                ),
                stop_reason: None,
            });
        }

        // Every new task starts from pristine harness surfaces.
        if self.step_index == 0 && !self.boss_done {
            self.layers.reset_to_base();
        }
        self.ensure_repomap();
        self.step_index += 1;

        if self.config.offline_mock {
            return self.offline_action(session);
        }

        if self.config.mode == ExecutionMode::Chat {
            // Read-only: produce a final answer, never a patch.
            let prompt = format!(
                "TASK\n{}\n\nREPOSITORY MAP\n{}\n\nSESSION CONTEXT\n{}\n\n\
                 Answer in prose. Do not emit patches; this mode cannot write files.",
                self.task_text(),
                self.repomap_rendered.as_deref().unwrap_or(""),
                session
                    .context_surface_with_budget(&self.config.context)
                    .map(|(s, _)| s.to_prompt_context())
                    .unwrap_or_default(),
            );
            let answer = self.complete("chat", &prompt, session)?;
            self.config.task_prompt = Some(format!(
                "{}\n\nArchitect answer:\n{}",
                self.config.task_prompt.clone().unwrap_or_default(),
                answer
            ));
            self.action_role = Some("chat".to_string());
            return Ok(Action::Done);
        }

        if !self.boss_done {
            self.boss_plan(session)?;
            if self.plan_targets.is_empty() {
                return self.next_terminal_action(session);
            }
        }

        if self.plan_targets.is_empty() {
            return self.next_terminal_action(session);
        }

        if !self.is_live() {
            return self.offline_action(session);
        }
        self.code_action(session)
    }

    fn on_failure(&mut self, failure: &StepFailure, session: &Session) -> bool {
        // Mock/offline runs keep deterministic fail-fast semantics.
        if !self.is_live() {
            return false;
        }
        // A fresh failure supersedes any breaker section a
        // previous streak left behind; the repeat/escalation
        // hooks set theirs after calling this (ADR-117).
        self.stagnation_strategy = None;
        self.pending_parallel_failure = None;
        // ADR-099: a selected-test failure forces the full
        // suite on the next gate pass (after the fix), so the
        // full evidence lands before completion review.
        if failure.command.starts_with("cargo test -- ") {
            self.test_selection_force_full = true;
        }
        // A patch may have landed before verification failed.
        self.repomap_dirty = true;
        self.last_diagnostics =
            DiagnosticPinpointer::pin_from_output(&self.config.repo_root, &failure.detail);
        // Keep the raw failure output for Debug in all cases, capped so a
        // chatty compiler cannot flood the prompt. Before this fix the raw
        // text was dropped whenever pinning succeeded, so Debug only ever
        // saw the pinned summary — never rustc's verbatim error, notes and
        // spans. The engine prefixes the pinned feedback to the detail
        // when it has some; strip that prefix so the raw section is not
        // the same feedback twice. When the prefix does not match
        // exactly, keep the whole detail — showing the error twice is
        // harmless, hiding it is not.
        let feedback = PinnedDiagnostic::format_feedback(&self.last_diagnostics);
        let raw = failure
            .detail
            .strip_prefix(feedback.as_str())
            .map(|s| s.trim_start_matches(['\n', ' ']))
            .unwrap_or(failure.detail.as_str());
        // ADR-080: head+tail observation shape — the first failure
        // and the summary tail both survive; the middle elides
        // with its exact byte count.
        self.last_failure_detail = Some(crate::diagnostics::truncate_observation(
            raw,
            VERIFY_STDERR_BYTES,
        ));
        // ADR-098 atomic routing. Three shapes:
        // - a write failure inside the set: the failed file is
        //   un-marked and the remainder (it included) is
        //   re-targeted whole-file with the failure evidence;
        // - a verification failure while a declared remainder
        //   is pending: expected progress, not stagnation and
        //   not a debug loop — diagnostics are cleared, the
        //   failure is not counted or reflected on, and the
        //   engine proceeds to the remainder;
        // - a verification failure after the full set was
        //   attempted: the first earns one debug round over
        //   the whole set (never just the last-patched file);
        //   the second rolls every file back to the pre-step
        //   snapshot and replans with the evidence.
        let mut atomic_handled = false;
        let mut atomic_expected_progress = false;
        if self.plan_atomic.is_some() {
            atomic_handled = true;
            let write_failure = matches!(failure.command.as_str(), "patch" | "rewrite");
            if write_failure {
                if let Some(atomic) = &mut self.plan_atomic {
                    if let Some(file) = &failure.file {
                        atomic.patched_files.remove(&normalize_plan_path(file));
                    }
                    self.plan_targets = atomic
                        .remainder_files()
                        .into_iter()
                        .map(|file| Target {
                            file,
                            block_hash: None,
                        })
                        .collect();
                    self.plan_remainder_files = atomic.remainder_files();
                }
                self.boss_done = true;
            } else {
                let remainder = self
                    .plan_atomic
                    .as_ref()
                    .map(|a| a.remainder_files())
                    .unwrap_or_default();
                if !remainder.is_empty() {
                    atomic_expected_progress = true;
                    self.last_diagnostics.clear();
                    self.last_failure_detail = None;
                    if let Some(atomic) = &self.plan_atomic {
                        self.plan_targets = atomic.remainder_targets();
                        self.emit(
                            AgentEventKind::AtomicStep {
                                symbol: atomic.symbol.clone(),
                                phase: "remainder_pending".to_string(),
                                files: atomic
                                    .files
                                    .iter()
                                    .map(|f| display_rel_path(f))
                                    .collect(),
                                detail: format!(
                                    "verification failure with a declared remainder pending is expected progress, not stagnation; proceeding to: {}",
                                    remainder
                                        .iter()
                                        .map(|f| display_rel_path(f))
                                        .collect::<Vec<_>>()
                                        .join(", ")
                                ),
                            },
                            session,
                        );
                    }
                    self.plan_remainder_files = remainder;
                    self.boss_done = true;
                } else {
                    let gate_failures = {
                        let atomic = self.plan_atomic.as_mut().expect("checked above");
                        atomic.gate_failures += 1;
                        atomic.gate_failures
                    };
                    if gate_failures == 1 {
                        if let Some(atomic) = &self.plan_atomic {
                            self.plan_targets = atomic
                                .files
                                .iter()
                                .map(|file| Target {
                                    file: file.clone(),
                                    block_hash: None,
                                })
                                .collect();
                            self.emit(
                                AgentEventKind::AtomicStep {
                                    symbol: atomic.symbol.clone(),
                                    phase: "debug_round".to_string(),
                                    files: atomic
                                        .files
                                        .iter()
                                        .map(|f| display_rel_path(f))
                                        .collect(),
                                    detail: "gate failed after the full atomic set was attempted; one debug round over the whole set".to_string(),
                                },
                                session,
                            );
                        }
                        self.plan_remainder_files.clear();
                        self.boss_done = true;
                    } else {
                        let detail = self
                            .last_failure_detail
                            .clone()
                            .unwrap_or_else(|| failure.detail.clone());
                        self.rollback_atomic(
                            session,
                            "gate failed after the full atomic set and its debug round",
                        );
                        self.pending_atomic_failure =
                            Some(crate::diagnostics::truncate_observation(&detail, 2048));
                        self.last_diagnostics.clear();
                        self.last_failure_detail = None;
                        self.plan_targets.clear();
                        self.plan_remainder_files.clear();
                        self.boss_done = false;
                    }
                }
            }
        }
        // Count verification failures per file: a patch that fails to
        // apply (command "patch") is not a verification failure and
        // never makes a rewrite eligible. Verification failures carry
        // no file, so attribute them to the last patched file, or the
        // first plan target when nothing was patched yet.
        // ADR-098: a full-set atomic gate failure counts
        // against every declared file, so the atomic debug
        // round offers whole-file rewrite for any of them —
        // counting only the last-patched file left the other
        // sites rewrite-ineligible, and a coder rewrite
        // attempt there aborted the run live.
        let atomic_full_set_failure = atomic_handled
            && !atomic_expected_progress
            && !matches!(failure.command.as_str(), "patch" | "rewrite")
            && self
                .plan_atomic
                .as_ref()
                .is_some_and(|a| a.remainder_files().is_empty());
        if atomic_full_set_failure {
            if let Some(atomic) = &self.plan_atomic {
                for file in &atomic.files {
                    *self.failed_verifications.entry(file.clone()).or_insert(0) += 1;
                }
            }
        } else if failure.command != "patch" && !atomic_expected_progress {
            let file = failure
                .file
                .as_ref()
                .map(PathBuf::from)
                .or_else(|| self.last_patch.as_ref().map(|(f, _)| f.clone()))
                .or_else(|| self.plan_targets.first().map(|t| t.file.clone()));
            if let Some(file) = file {
                *self.failed_verifications.entry(file).or_insert(0) += 1;
            }
        }
        // Re-target the last edited block so Debug edits the code it broke.
        // The patch replaced the block body, so the old hash is stale: resolve
        // the *new* hash by the stable signature captured before patching.
        // A rewrite carries no signature, so its file is re-targeted as a
        // whole (block_hash `None`) — Debug sees every block of it.
        // ADR-098: an atomic failure already re-targeted above.
        if atomic_handled {
            // Targets and boss_done set by the atomic routing.
        } else if let Some((file, signature)) = self.last_patch.clone() {
            let full = self.config.repo_root.join(&file);
            let retargeted = match signature {
                Some(signature) => std::fs::read_to_string(&full).ok().and_then(|content| {
                    segment_blocks(&content)
                        .into_iter()
                        .find(|b| b.signature == signature)
                        .map(|b| b.hash)
                }),
                None => None,
            };
            self.plan_targets = vec![Target {
                file,
                block_hash: retargeted,
            }];
            self.plan_remainder_files.clear();
            self.boss_done = true;
        } else {
            self.plan_remainder_files.clear();
            self.boss_done = false;
        }
        if !atomic_expected_progress {
            let evidence = failure.detail.lines().take(5).collect::<Vec<_>>().join(" ");
            if let Some(base) = self.layers.get("c3_memory").map(str::to_string) {
                let _ = self.layers.set(
                    "c3_memory",
                    format!(
                        "{base}\nFailure evidence for `{}` ({}): {}",
                        failure.command,
                        failure.language,
                        evidence.trim()
                    ),
                );
            }
            self.reflect(failure);
        }
        self.verification_emitted = false;
        self.canonical_verification_emitted = false;
        self.canonical_test_emitted = false;
        true
    }

    /// ADR-117 strategy-change round: the same normalized
    /// verification failure repeated after a code change, so the
    /// next Debug prompt is deliberately not the previous round
    /// again — exact span + block, previous patch shape
    /// forbidden, simplify-or-remove ordering. The ordinary
    /// failure routing (diagnostics, re-targeting, atomic rules)
    /// runs first and unchanged.
    fn on_failure_repeat(
        &mut self,
        failure: &StepFailure,
        attempts: u32,
        session: &Session,
    ) -> bool {
        if !self.on_failure(failure, session) {
            return false;
        }
        self.stagnation_strategy = Some(stagnation_strategy_section(
            attempts,
            None,
            failure,
            &self.last_diagnostics,
            &self.last_patch_shape,
        ));
        self.emit(
            AgentEventKind::StagnationBreak {
                attempts,
                action: "strategy_change".to_string(),
                signature: crate::experience::failure_core(&failure.detail),
            },
            session,
        );
        true
    }

    /// ADR-117 model-escalation round: the strategy-change round
    /// also failed identically, so the debug role advances to the
    /// next candidate in its fallback chain (sticky, announced
    /// with the usual `FallbackUsed` event) and gets one Debug
    /// round with the strategy section naming the escalation.
    /// No candidate left — a pinned model, an external role, or
    /// an exhausted chain — declines, and the engine stops with
    /// the structured stagnation diagnosis instead of looping.
    /// Chain order is the operator's stated preference; the
    /// harness claims a different model, not a proven-stronger
    /// one.
    fn on_stagnation_escalation(
        &mut self,
        failure: &StepFailure,
        attempts: u32,
        session: &Session,
    ) -> bool {
        if !self.is_live() {
            return false;
        }
        let Some(next_model) = self.advance_role_fallback(
            "debug",
            session,
            "stagnation: identical verification failure repeated after a strategy-change round",
            &[],
        ) else {
            return false;
        };
        if !self.on_failure(failure, session) {
            return false;
        }
        self.stagnation_strategy = Some(stagnation_strategy_section(
            attempts,
            Some(&next_model),
            failure,
            &self.last_diagnostics,
            &self.last_patch_shape,
        ));
        self.emit(
            AgentEventKind::StagnationBreak {
                attempts,
                action: "model_escalation".to_string(),
                signature: crate::experience::failure_core(&failure.detail),
            },
            session,
        );
        true
    }
}

/// Whether a completion failure may try the next model in the role's
/// fallback chain. Only the failures a different model could plausibly
/// survive: rate-limits (HTTP 429), server errors (5xx), and transport
/// failures (the Router unreachable mid-run, a reset connection, a
/// timeout). Auth failures (401/403) and other 4xx never fall back — the
/// same credentials and the same endpoint would fail the same way — and
/// neither do scope denials or cost caps, which are about the run, not
/// the model. Matched on the router client's error strings (see
/// `va-core::router_client`: `chat completion failed with HTTP {status}`
/// and `connect: {io error}`). A read timeout matches in both spellings:
/// the cross-platform `timed out`, and the Linux SO_RCVTIMEO spelling
/// `Resource temporarily unavailable (os error 11)` (ADR-029) — the
/// plain-TCP read path normalizes the latter to the former, and the
/// classifier accepts the raw spelling too, so the fallback chain walks
/// even if the raw string ever surfaces from another read site. A reset
/// or broken pipe mid-request matches in both spellings too (ADR-066):
/// the lowercase forms older wrapped text carries, and the capitalised
/// forms `std::io::Error` actually displays (`read: Connection reset
/// by peer (os error 104)`, `write: Broken pipe (os error 32)`) — the
/// lowercase-only match silently classified a real reset as a plain
/// abort, so neither the chain nor auto-resume retried it.
/// Protocol-level null content also falls back (ADR-032): a model that
/// emits nothing (`"content":null`, e.g. after burning its budget on
/// reasoning) is a per-model failure, not a run-ending one — the next
/// model in the chain gets the call.
///
/// This is the single source of truth for the retryable failure classes
/// (ADR-038): the CLI auto-resume decision (`should_auto_resume` in
/// `agent_run`) calls this same function instead of keeping a second
/// list, so a class added here is retried there and a class removed
/// here stops being retried — the two can never drift apart.
/// Whether a completion failure is a read/connect timeout in
/// either spelling the router client produces (ADR-091): the
/// normalized `timed out` and the raw Linux EAGAIN spelling.
/// Used to send a hung primary straight to its fallback instead
/// of spending the retry budget re-asking it.
pub fn completion_failure_is_timeout(err: &str) -> bool {
    err.contains("timed out") || err.contains("Resource temporarily unavailable")
}

pub fn completion_failure_is_fallback_eligible(err: &str) -> bool {
    err.contains("HTTP 429")
        || err.contains("HTTP 5")
        || err.contains("connect:")
        || err.contains("timed out")
        || err.contains("Resource temporarily unavailable")
        || err.contains("connection reset")
        || err.contains("Connection reset")
        || err.contains("broken pipe")
        || err.contains("Broken pipe")
        || err.contains("no assistant content")
}

/// The exact patch JSON schema the Code/Debug roles must return. The
/// Code prompt and the JSON-repair re-prompt share it, so a repair asks
/// for the same shape the first call asked for.
///
/// Schema v1 (block patches only) is the default. Schema v2 adds an
/// optional top-level `rewrite` object and is used only when Debug is
/// offered whole-file rewrite mode for a file within the cap (see
/// `REWRITE_MAX_BYTES`); a v1-shaped reply — no `rewrite` key — still
/// parses under v2, and v1 readers ignore unknown fields, so old
/// prompts and old responses stay valid.
///
/// Both variants also carry the optional top-level `read` object
/// (ADR-037): a request for the harness to inline a file (or one
/// block of it) and re-prompt the same role. Adding an optional field
/// is backward-compatible the same way `rewrite` was — old readers
/// ignore it, old replies without it still parse — so neither variant
/// needs a version bump; the schema text is the version.
const CODE_PATCH_SCHEMA: &str = "{\"patches\":[{\"file\":\"relative/path\",\"target_hash\":\"1A2B\",\"anchor\":\"exact current text of the block (optional)\",\"replacement\":\"complete replacement text for the block\"}],\"read\":{\"file\":\"relative/path\",\"block_hash\":\"1A2B\"},\"graph_query\":{\"kind\":\"neighbors\",\"target\":\"symbol-or-relative/path\",\"depth\":1},\"done\":false,\"abort\":null}";
const CODE_PATCH_SCHEMA_WITH_REWRITE: &str = "{\"patches\":[{\"file\":\"relative/path\",\"target_hash\":\"1A2B\",\"anchor\":\"exact current text of the block (optional)\",\"replacement\":\"complete replacement text for the block\"}],\"rewrite\":{\"file\":\"relative/path\",\"content\":\"<complete new file content>\"},\"read\":{\"file\":\"relative/path\",\"block_hash\":\"1A2B\"},\"graph_query\":{\"kind\":\"neighbors\",\"target\":\"symbol-or-relative/path\",\"depth\":1},\"done\":false,\"abort\":null}";

/// Maximum model-driven read rounds per model per `code_action`
/// call (2026-12-11, ADR-037; per candidate since ADR-046; raised
/// 2 → 4 by ADR-048). Four covers reading every non-target file
/// of a five-file task in a two-file step — the expense-cli live
/// shape where a context-gathering fallback spent both rounds on
/// one file and died asking for a third — while still bounding
/// the re-prompt chain: each round is a full completion, so an
/// unbounded read loop would burn the cost cap asking for more
/// context instead of patching. The counter resets on every new
/// `code_action` call, so a later step gets its own four rounds.
const MAX_READ_ROUNDS: u32 = 4;

/// Orientation budget units per answering model in one code
/// call (ADR-096): read = 2, graph query = 1, cap 8, so the
/// old four-read bound is unchanged and graph answers are
/// the cheaper way to orient.
const MAX_ORIENTATION_UNITS: u32 = MAX_READ_ROUNDS * 2;

/// ADR-106 patch-or-abort forcing: once the slice already shows
/// the task-relevant blocks of a large file (block index +
/// targeted/relevant blocks verbatim, ADR-105), the coder gets
/// at most this many further charged orientation rounds, by
/// tier. Live, the dogfood coder oriented round after round in
/// a 136 KB file instead of patching what was shown, and the
/// budget/deadline died around it. Weak coders keep one extra
/// look; nobody gets to browse.
fn patch_or_abort_round_limit(tier: StrengthTier) -> u32 {
    match tier {
        StrengthTier::Weak => 2,
        StrengthTier::Standard | StrengthTier::Strong => 1,
    }
}

/// ADR-106 orientation budget scaled by file size and tier:
/// the unit ceiling (read 2, graph query 1) grows for large
/// target files — orientation there is genuinely harder — and
/// weak coders get the most. This is the ceiling; the
/// patch-or-abort round limit above is the earlier trigger
/// when the relevant blocks are already shown. Read answers
/// pay for the larger ceiling by being smaller: block-index
/// answers cap at 2 KiB and graph answers at 1 KiB in a
/// large-file step, so progress per byte rises.
fn orientation_units_cap(tier: StrengthTier, largest_file_bytes: usize) -> u32 {
    if largest_file_bytes <= REFERENCE_MAX_BYTES {
        return MAX_ORIENTATION_UNITS;
    }
    let base = match tier {
        StrengthTier::Weak => 12,
        StrengthTier::Standard => 10,
        StrengthTier::Strong => 8,
    };
    // A truly huge file (>4x the reference cap) earns two more
    // units for weak/standard coders; strong stays at the old
    // bound — it is expected to patch from the slice.
    if largest_file_bytes > 4 * REFERENCE_MAX_BYTES && tier != StrengthTier::Strong {
        base + 2
    } else {
        base
    }
}

/// Boss graph queries per planning round (ADR-096).
const MAX_BOSS_GRAPH_QUERIES: u32 = 4;

/// Parse a `graph_query` envelope field. `Ok(None)` = absent
/// or null; `Err(detail)` names the sanctioned shape for the
/// denial re-prompt. Depth defaults to 1, range 1..=2
/// fail-closed (never clamped silently).
/// A plan path as the planner compares it: forward slashes,
/// no leading `./` (ADR-098 atomic files and targets must
/// compare equal however the Boss spelled them).
fn normalize_plan_path(text: &str) -> PathBuf {
    let normalized = text.trim().replace('\\', "/");
    PathBuf::from(normalized.trim_start_matches("./"))
}

/// Whether `content` references `symbol` as a whole word
/// (ADR-098 textual justification where the graph has no
/// edge): identifier boundaries on both sides, so `Shape`
/// does not match inside `Shapes`.
fn contains_symbol_word(content: &str, symbol: &str) -> bool {
    if symbol.is_empty() {
        return false;
    }
    let bytes = content.as_bytes();
    let mut start = 0usize;
    while let Some(pos) = content[start..].find(symbol) {
        let at = start + pos;
        let before_ok =
            at == 0 || !(bytes[at - 1].is_ascii_alphanumeric() || bytes[at - 1] == b'_');
        let after = at + symbol.len();
        let after_ok =
            after >= bytes.len() || !(bytes[after].is_ascii_alphanumeric() || bytes[after] == b'_');
        if before_ok && after_ok {
            return true;
        }
        start = at + symbol.len();
    }
    false
}

fn parse_graph_query(item: Option<&Value>) -> Result<Option<GraphQuery>, String> {
    let Some(item) = item else {
        return Ok(None);
    };
    if item.is_null() {
        return Ok(None);
    }
    let kind_text = item.get("kind").and_then(Value::as_str).unwrap_or("");
    let Some(kind) = GraphQueryKind::parse(kind_text) else {
        return Err(format!(
            "graph_query.kind must be one of callers, callees, depends_on, used_by, neighbors, path (got `{kind_text}`)"
        ));
    };
    let target = item
        .get("target")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|t| !t.is_empty())
        .ok_or_else(|| {
            "graph_query.target must name a symbol or workspace-relative file".to_string()
        })?;
    // ADR-100: `path` needs a destination and its depth is a
    // hop bound (1..=6, default 4); other kinds keep depth 1|2.
    let to = item
        .get("to")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|t| !t.is_empty())
        .map(str::to_string);
    if kind == GraphQueryKind::Path && to.is_none() {
        return Err(
            "graph_query.to must name the destination symbol or file for kind path".to_string(),
        );
    }
    let (default_depth, max_depth) = if kind == GraphQueryKind::Path {
        (4usize, 6u64)
    } else {
        (1usize, 2u64)
    };
    let depth = match item.get("depth") {
        None | Some(Value::Null) => default_depth,
        Some(value) => value
            .as_u64()
            .filter(|d| (1..=max_depth).contains(d))
            .map(|d| d as usize)
            .ok_or_else(|| format!("graph_query.depth must be 1..={max_depth}"))?,
    };
    Ok(Some(GraphQuery {
        kind,
        target: target.to_string(),
        depth,
        to,
    }))
}

/// Consecutive format failures allowed in one step (ADR-083, the
/// mini-swe-agent format-error budget): the third failure in a
/// row — counted across the JSON repair, truncation recovery,
/// empty-action and malformed-read one-shots, with no usable
/// envelope in between — stops the step with
/// `format_budget_exhausted` instead of placing another recovery
/// call. Three is the smallest cap that keeps every existing
/// single-chain recovery intact (initial + repair, initial +
/// truncation recovery, empty + malformed compose) while cutting
/// the composed tail: before this budget a step could spend
/// empty → malformed → garbage → repair-giant → recovery-garbage
/// (five format-failed replies) before dying; now the third
/// consecutive failure is the last reply of the step. Usable
/// replies (read rounds, explicit aborts, patches) reset the
/// streak, so the usable-reply worst case is unchanged and still
/// bounded by the candidate/read/one-shot budgets: at most
/// candidates × (one abort re-prompt + ≤4 read rounds) + one
/// empty + one malformed-read `complete_json` calls per
/// `code_action`, each at most three raw completions
/// (initial + repair + truncation recovery) and usually two.
const MAX_CONSECUTIVE_FORMAT_FAILURES: u32 = 3;

/// The Boss plan reply schema, shared by the plan prompt and its
/// JSON-repair re-prompt (ADR-058) like the patch schema, so a
/// repair asks for the same shape the first call asked for. The
/// text is the schema the plan prompt always carried inline,
/// extracted unchanged.
const BOSS_PLAN_SCHEMA: &str = "{\"files\":[\"relative/path\"],\"targets\":[{\"file\":\"relative/path\",\"block_hash\":\"1A2B\"}],\"verify\":\"command\",\"done\":false,\"recipe\":\"recipe-name-or-null\",\"graph_query\":{\"kind\":\"neighbors\",\"target\":\"symbol-or-relative/path\",\"depth\":1},\"atomic\":{\"symbol\":\"defined-name\",\"files\":[\"relative/path\"]},\"parallel\":false}";

/// The Boss completion-review reply schema (ADR-050), shared by the
/// review prompt and its JSON-repair re-prompt like the patch schema.
const COMPLETION_REVIEW_SCHEMA: &str =
    "{\"complete\":true,\"missing\":[\"concrete missing requirement\"]}";

/// Rejecting completion reviews allowed per run segment before the
/// run aborts honestly (ADR-050): two rejections send the run back
/// to planning with the missing items; a third rejection aborts
/// naming what is still missing (resumable — the checkpoint
/// exists), so a Boss that keeps rejecting, or work that keeps not
/// landing, cannot loop the run forever. An accepting review ends
/// the run `ok` whenever it comes.
const MAX_COMPLETION_REVIEW_REJECTIONS: u32 = 2;

/// Caps for one completion review (ADR-050): at most this many
/// missing items are carried into the next planning round (each
/// already truncated), and the workspace inventory lists at most
/// this many files, saying so when it truncates.
const MAX_COMPLETION_MISSING_ITEMS: usize = 20;
const MAX_INVENTORY_FILES: usize = 200;
/// Boss (Lean) inventory byte cap (ADR-104): on a real workspace
/// the path listing alone was 13,748 B (200 of 261 files on this
/// repo) and dominated the Boss prompt. Over the cap the listing
/// ranks touched/task-named/task-relevant/hub files first and
/// states the omitted count; under it, byte-identical to before.
/// Review inventories are not capped this way — completeness is
/// judged on them.
const MAX_BOSS_INVENTORY_BYTES: usize = 4096;
/// Reserve inside the cap for the omitted-count note.
const BOSS_INVENTORY_NOTE_RESERVE: usize = 384;
/// File-head caps for the completion-review inventory (ADR-059):
/// at most this many lines per listed file, at most this many
/// rendered bytes per head block (prefixes and the truncation
/// marker included, so a minified one-line file cannot blow the
/// budget), and at most this many bytes of heads across the whole
/// inventory — separator newlines and the omitted-heads note
/// included, so the headed inventory exceeds the lean one by at
/// most the total. Touched and task-named files list first and
/// claim the budget first; later heads are omitted and the note
/// says how many. The Boss-plan inventory carries no heads.
const MAX_INVENTORY_HEAD_LINES: usize = 12;
const MAX_INVENTORY_HEAD_BYTES: usize = 1024;
const MAX_INVENTORY_HEADS_TOTAL_BYTES: usize = 8192;
/// Expanded targeted-review evidence caps (ADR-090): one extra
/// review round only, after a rejection on truncated evidence,
/// so the larger budget is spent exactly when invisibility may
/// have caused the rejection — never on every review.
const MAX_INVENTORY_EXPANDED_EVIDENCE_BYTES: usize = 4096;
const MAX_INVENTORY_EXPANDED_TOTAL_BYTES: usize = 16_384;
const MAX_INVENTORY_TAIL_LINES: usize = 24;
/// Bytes of the total head budget held back for the
/// omitted-heads note (74 bytes at the 200-file cap, plus its
/// separator), so stating the omission never breaks the bound.
const INVENTORY_HEAD_OMITTED_NOTE_RESERVE: usize = 96;
/// Every head line carries this prefix, so file content cannot
/// pose as an inventory line or a prompt heading.
const INVENTORY_HEAD_PREFIX: &str = "    | ";
const INVENTORY_HEAD_TRUNCATED_MARKER: &str = "    | [head truncated]";
/// Walk bound for the inventory: directory entries visited before
/// the listing is declared truncated, so a huge workspace cannot
/// make the review itself unbounded work.
const MAX_INVENTORY_ENTRIES_VISITED: usize = 5000;
/// Files larger than this get a byte count only in the inventory:
/// counting lines means reading the file, and a stub check never
/// needs the line count of a huge file.
const INVENTORY_LINE_COUNT_MAX_BYTES: u64 = 256 * 1024;

// Maximum targets (file + block) and distinct files one
// Boss-planned step may carry live on the coder's strength tier
// since ADR-081 (`StrengthTier::step_caps`): Weak 3/1, Standard
// 6/2 (ADR-035 unchanged — the successful todo step 2 used 2
// files, and 6 blocks fit a coherent small change), Strong 12/4.
// Above either cap the Boss is planning a whole task as one step
// for that coder, which is how the todo CLI got planned as a
// single 2-file step and needed manual bite-sized retries.

/// Byte cap for whole-file rewrite mode (2026-12-09, live-trial fix;
/// raised 4 KiB → 16 KiB by ADR-060). The cap now aligns with
/// `REFERENCE_MAX_BYTES`: at this size the full file is already
/// inlined for reference, so offering the rewrite does not add a
/// second whole-file prompt cost, and a complete replacement
/// (~4k tokens) fits the default 16384-token output budget with
/// room for reasoning. The deterministic judge and the canonical
/// check+test gate still review the result. Above the cap the
/// model keeps block patches only — rewriting a larger file whole
/// risks silently dropping code the model did not re-emit and has
/// no structural-repair path.
const REWRITE_MAX_BYTES: usize = REFERENCE_MAX_BYTES;

/// Failed verifications on one file before Debug is offered the
/// whole-file rewrite for it. One is enough: the first block-patch
/// round already failed, and the live trials showed every further
/// block patch on the same broken file made it worse (duplicated
/// functions, code outside the module). A parse failure needs no
/// separate detector — rustc reports it as a verification failure,
/// so it is counted here too.
const REWRITE_AFTER_FAILED_VERIFICATIONS: u32 = 1;

/// Per-file byte cap for the full-file reference inline in the code
/// prompt (2026-12-10, ADR-031). The prompt otherwise shows only the
/// block(s) being edited, so the model cannot see the API surface it
/// must reuse — struct fields, method signatures, dispatch code —
/// and a live run aborted on exactly that complaint. 16 KiB is ~400
/// lines, ~4k tokens at ~4 bytes per token: the real files in the
/// live test (todo lib.rs 7,491 bytes, main.rs 2,046 bytes) fit with
/// headroom, while a huge file cannot blow up the prompt. Since
/// ADR-060 the rewrite cap aligns with this reference cap: the
/// file is already inlined whole at this size, and the default
/// 16384-token output budget leaves room to re-emit it. Files over the cap keep
/// today's behavior (blocks only). The cap is per file; a plan
/// targeting several large files inlines each one under the cap.
const REFERENCE_MAX_BYTES: usize = 16 * 1024;

// The aggregate byte budget for block/full-file content in one
// code/debug slice (ADR-076) lives on the coder's strength tier
// since ADR-081 (`StrengthTier::slice_budget_bytes`): Weak
// 16 KiB, Standard 28 KiB (ADR-076 unchanged — one whole file
// plus a second file's blocks, the common 2-file step), Strong
// 48 KiB.

/// Lexically normalize an absolute path: drop `.` components and
/// resolve `..` against the components before it, without touching
/// the filesystem. Read resolution (ADR-042) normalizes first so a
/// `src/../../outside` request is judged by where it lands, not by
/// how it is spelled; existing paths are then canonicalized, which
/// additionally resolves symlinks. The candidate is always absolute
/// (joined onto the canonical workspace root, or absolute as
/// requested), so a `..` at the root stays at the root, matching
/// the filesystem.
fn normalize_path_lexically(path: &Path) -> PathBuf {
    use std::path::Component;
    let mut normalized = PathBuf::new();
    for component in path.components() {
        match component {
            Component::Prefix(prefix) => normalized.push(prefix.as_os_str()),
            Component::RootDir => normalized.push(component.as_os_str()),
            Component::CurDir => {}
            Component::ParentDir => {
                normalized.pop();
            }
            Component::Normal(part) => normalized.push(part),
        }
    }
    if normalized.as_os_str().is_empty() {
        normalized.push(".");
    }
    normalized
}

/// Interpret one completion-review reply (ADR-050) as
/// `(complete, missing)`, fail-closed: a reply without a boolean
/// `complete`, or with a non-array `missing`, is not a judgment the
/// run may accept — it counts as a rejecting review naming the
/// unparseable reply. `complete:true` alongside a non-empty
/// `missing` list is contradictory and also rejects (the missing
/// list wins). `complete:false` with nothing named still rejects,
/// with a generic item so the next planning round has something
/// concrete to work from. Missing items are trimmed, capped in
/// count, and truncated per item.
fn interpret_completion_review(value: &Value) -> (bool, Vec<String>) {
    let unparseable = || {
        (
            false,
            vec!["completion review reply was not parseable".to_string()],
        )
    };
    let Some(complete) = value.get("complete").and_then(Value::as_bool) else {
        return unparseable();
    };
    let mut missing: Vec<String> = Vec::new();
    match value.get("missing") {
        None => {}
        Some(Value::Array(items)) => {
            for item in items {
                if let Some(text) = item.as_str() {
                    let text = text.trim();
                    if !text.is_empty() && missing.len() < MAX_COMPLETION_MISSING_ITEMS {
                        missing.push(truncate_chars(text, 300));
                    }
                }
            }
        }
        Some(_) => return unparseable(),
    }
    if complete && missing.is_empty() {
        (true, Vec::new())
    } else if missing.is_empty() {
        (
            false,
            vec![
                "completion review reported the task incomplete without naming missing items"
                    .to_string(),
            ],
        )
    } else {
        (false, missing)
    }
}

/// Whether a completion-review prompt's evidence was cut by the
/// harness's own caps (ADR-090): a truncated head, omitted
/// evidence/symbols, or a truncated inventory listing. A parsed
/// rejection on such a prompt earns one expanded targeted
/// review before it counts.
fn review_evidence_truncated(prompt: &str) -> bool {
    prompt.contains(INVENTORY_HEAD_TRUNCATED_MARKER)
        || prompt.contains("[file heads omitted for ")
        || prompt.contains("[inventory truncated:")
        || prompt.contains("symbols omitted]")
        || prompt.contains("(symbol index omitted;")
}

/// One listed file's evidence block for the completion-review
/// inventory (ADR-059/090), or `None` when even a marker cannot
/// fit `cap` rendered bytes and the evidence must be omitted
/// under the total budget. Only ever called for a file the
/// inventory already lists, so the ADR-042 denylist, the
/// excluded trees and the no-symlink rule have already decided;
/// the metadata is re-checked here so a path swapped for a
/// symlink since listing is not followed as far as metadata can
/// tell.
///
/// The symbol index comes first and covers the whole file (for
/// files up to the line-count bound): an implementation or test
/// below the head is named with its line, task-mentioned symbols
/// first, so the reviewer cannot reject for invisibility the
/// head cap caused — the wave-10 `add-todo-remove` false
/// negative, where `remove` sat below a 12-line head. The
/// ordinary review then shows the capped head; the expanded
/// targeted review shows symbol signatures and the file tail
/// instead (what the first round could not see). Reads are
/// bounded (whole file only up to
/// `INVENTORY_LINE_COUNT_MAX_BYTES`, else a head sample and a
/// stated symbol-index omission), content is lossy UTF-8, and
/// binary-looking content is skipped with a marker instead of
/// sending raw bytes to the reviewer.
fn inventory_evidence_block(
    rel: &Path,
    full: &Path,
    file_bytes: u64,
    cap: usize,
    task_lower: &str,
    evidence: InventoryEvidence,
) -> Option<String> {
    let single = |text: &str| {
        let block = format!("{INVENTORY_HEAD_PREFIX}{text}");
        (block.len() <= cap).then_some(block)
    };
    if file_bytes == 0 {
        return single("(empty file)");
    }
    match std::fs::symlink_metadata(full) {
        Ok(metadata) if metadata.is_file() => {}
        _ => return single("(head unavailable; file could not be read)"),
    }
    let whole_file = file_bytes <= INVENTORY_LINE_COUNT_MAX_BYTES;
    let read_limit = if whole_file {
        file_bytes
    } else {
        MAX_INVENTORY_HEAD_BYTES as u64 + 1
    };
    let sample = std::fs::File::open(full).and_then(|file| {
        use std::io::Read as _;
        let mut sample = Vec::new();
        file.take(read_limit).read_to_end(&mut sample)?;
        Ok(sample)
    });
    let sample = match sample {
        Ok(sample) => sample,
        Err(_) => return single("(head unavailable; file could not be read)"),
    };
    if sample.iter().any(|byte| {
        *byte == 0 || (byte.is_ascii_control() && !matches!(byte, b'\t' | b'\n' | b'\r'))
    }) {
        return single("(binary-looking content; head omitted)");
    }
    let text = String::from_utf8_lossy(&sample).into_owned();
    let expanded = matches!(evidence, InventoryEvidence::ExpandedReview);
    // Symbol index first: it is the whole-file evidence, so it
    // claims its share of the cap before the head/tail.
    let symbol_block = if whole_file {
        let blocks = segment_blocks(&text);
        let symbols = extract_symbols(rel, &text, &blocks);
        let symbol_cap = if expanded {
            (cap * 3 / 4).min(3072)
        } else {
            (cap / 2).min(512)
        };
        render_symbol_index(&symbols, task_lower, symbol_cap, expanded)
    } else {
        single("(symbol index omitted; file too large to index)")
    };
    let mut parts: Vec<String> = Vec::new();
    let mut remaining = cap;
    if let Some(block) = symbol_block {
        if block.len() <= remaining {
            remaining -= block.len() + 1;
            parts.push(block);
        }
    }
    if remaining > INVENTORY_HEAD_PREFIX.len() {
        let body = if expanded && whole_file {
            inventory_tail_block(&text, remaining)
        } else {
            inventory_head_block(&text, file_bytes, sample.len(), remaining)
        };
        if let Some(block) = body {
            parts.push(block);
        }
    }
    if parts.is_empty() {
        return None;
    }
    let block = parts.join("\n");
    (block.len() <= cap).then_some(block)
}

/// Render a file's symbol index inside `cap` rendered bytes:
/// `kind name@line` entries (signatures on the expanded round),
/// task-mentioned symbols first — exact name before name-part —
/// then line order, with the omitted count stated when the cap
/// cuts the list. `None` when the file has no symbols or even
/// the first entry cannot fit.
fn render_symbol_index(
    symbols: &[crate::repomap::SymbolEntry],
    task_lower: &str,
    cap: usize,
    signatures: bool,
) -> Option<String> {
    if symbols.is_empty() || cap <= INVENTORY_HEAD_PREFIX.len() {
        return None;
    }
    let mention_rank = |name: &str| {
        let lower = name.to_lowercase();
        if task_lower.contains(&lower) {
            0
        } else if lower
            .split('_')
            .any(|part| part.len() >= 3 && task_lower.contains(part))
        {
            1
        } else {
            2
        }
    };
    let mut ordered: Vec<&crate::repomap::SymbolEntry> = symbols.iter().collect();
    ordered.sort_by_key(|sym| (mention_rank(&sym.name), sym.line));
    let prefix = if signatures {
        format!("{INVENTORY_HEAD_PREFIX}symbols (whole file, signatures): ")
    } else {
        format!("{INVENTORY_HEAD_PREFIX}symbols (whole file): ")
    };
    let entry = |sym: &crate::repomap::SymbolEntry| {
        if signatures {
            format!("{} @{}", sym.signature, sym.line)
        } else {
            format!("{} {}@{}", sym.kind.as_str(), sym.name, sym.line)
        }
    };
    let mut block = prefix;
    let mut shown = 0usize;
    for sym in &ordered {
        let text = entry(sym);
        let separator = if shown == 0 { "" } else { ", " };
        // Reserve room for the omitted-count suffix whenever
        // more symbols follow this one.
        let remaining_after = ordered.len() - shown - 1;
        let suffix_len = if remaining_after > 0 {
            format!(", +{remaining_after} symbols omitted]").len()
        } else {
            0
        };
        if block.len() + separator.len() + text.len() + suffix_len > cap {
            break;
        }
        block.push_str(separator);
        block.push_str(&text);
        shown += 1;
    }
    if shown == 0 {
        // Even the first (task-mentioned) entry overflows: show
        // it cut on a char boundary rather than nothing.
        let text = entry(ordered[0]);
        let room = cap.checked_sub(block.len() + 1)?;
        if room == 0 {
            return None;
        }
        let mut cut = room.min(text.len());
        while !text.is_char_boundary(cut) {
            cut -= 1;
        }
        if cut == 0 {
            return None;
        }
        block.push_str(&text[..cut]);
        block.push('…');
        return Some(block);
    }
    let omitted = ordered.len() - shown;
    if omitted > 0 {
        block.push_str(&format!(", +{omitted} symbols omitted]"));
    }
    (block.len() <= cap).then_some(block)
}

/// The capped head of an already-read text sample (ADR-059):
/// first `MAX_INVENTORY_HEAD_LINES` lines inside `cap` rendered
/// bytes, truncation stated with the marker.
fn inventory_head_block(
    text: &str,
    file_bytes: u64,
    sample_bytes: usize,
    cap: usize,
) -> Option<String> {
    let mut head_lines: Vec<&str> = text.split('\n').collect();
    if text.ends_with('\n') {
        // The empty tail after a final newline is not a line.
        head_lines.pop();
    }
    let truncated = file_bytes > sample_bytes as u64 || head_lines.len() > MAX_INVENTORY_HEAD_LINES;
    let mut block = head_lines
        .iter()
        .take(MAX_INVENTORY_HEAD_LINES)
        .map(|line| {
            format!(
                "{INVENTORY_HEAD_PREFIX}{}",
                line.strip_suffix('\r').unwrap_or(line)
            )
        })
        .collect::<Vec<_>>()
        .join("\n");
    if !truncated && block.len() <= cap {
        return Some(block);
    }
    if truncated && block.len() + 1 + INVENTORY_HEAD_TRUNCATED_MARKER.len() <= cap {
        block.push('\n');
        block.push_str(INVENTORY_HEAD_TRUNCATED_MARKER);
        return Some(block);
    }
    // Over cap: a long or minified line, lossy-UTF-8 expansion,
    // or the marker itself pushed the block over. Cut the content
    // on a char boundary so block plus marker fits exactly.
    let content_cap = cap.checked_sub(1 + INVENTORY_HEAD_TRUNCATED_MARKER.len())?;
    if content_cap <= INVENTORY_HEAD_PREFIX.len() {
        return None;
    }
    let mut cut = content_cap.min(block.len());
    while !block.is_char_boundary(cut) {
        cut -= 1;
    }
    block.truncate(cut);
    // Drop a dangling prefix or blank tail left by the cut.
    loop {
        if block.ends_with(INVENTORY_HEAD_PREFIX) {
            block.truncate(block.len() - INVENTORY_HEAD_PREFIX.len());
        } else if block.ends_with('\n') {
            block.pop();
        } else {
            break;
        }
    }
    if block.is_empty() {
        return None;
    }
    block.push('\n');
    block.push_str(INVENTORY_HEAD_TRUNCATED_MARKER);
    Some(block)
}

/// The capped tail of a whole file for the expanded targeted
/// review (ADR-090): last `MAX_INVENTORY_TAIL_LINES` lines
/// inside `cap` rendered bytes, keeping the final lines when
/// the cap cuts — tests and late implementations live there.
fn inventory_tail_block(text: &str, cap: usize) -> Option<String> {
    let mut lines: Vec<&str> = text.split('\n').collect();
    if text.ends_with('\n') {
        lines.pop();
    }
    let marker = format!("{INVENTORY_HEAD_PREFIX}[tail lines]");
    if marker.len() > cap {
        return None;
    }
    let mut kept: Vec<String> = Vec::new();
    let mut used = marker.len();
    for line in lines.iter().rev().take(MAX_INVENTORY_TAIL_LINES) {
        let rendered = format!(
            "{INVENTORY_HEAD_PREFIX}{}",
            line.strip_suffix('\r').unwrap_or(line)
        );
        if used + 1 + rendered.len() > cap {
            break;
        }
        used += 1 + rendered.len();
        kept.push(rendered);
    }
    if kept.is_empty() {
        return None;
    }
    kept.reverse();
    Some(format!("{marker}\n{}", kept.join("\n")))
}

/// Whether an inventory path may be listed at all (ADR-050): inside
/// the workspace, outside the excluded trees, and not
/// secret-looking (the ADR-042 denylist). Applied to every tier,
/// so a touched or task-named secret file is still never listed.
fn inventory_path_allowed(relative: &Path) -> bool {
    !relative.as_os_str().is_empty()
        && !relative.is_absolute()
        && !relative.components().any(|component| {
            matches!(
                component.as_os_str().to_string_lossy().as_ref(),
                "target" | ".ai" | ".git" | "node_modules" | ".."
            )
        })
        && !is_secret_read_path(relative)
}

/// Whether a path looks like a source file worth inventorying
/// (ADR-050): a known source/config extension, or a well-known
/// extensionless build/readme name. Touched and task-named files
/// are listed regardless — this filter only bounds the walk.
fn is_source_like_path(relative: &Path) -> bool {
    if let Some(name) = relative.file_name().and_then(|n| n.to_str()) {
        if matches!(name, "Makefile" | "Dockerfile" | "README" | "LICENSE") {
            return true;
        }
    }
    let Some(extension) = relative.extension().and_then(|e| e.to_str()) else {
        return false;
    };
    matches!(
        extension.to_lowercase().as_str(),
        "rs" | "toml"
            | "md"
            | "txt"
            | "py"
            | "js"
            | "mjs"
            | "ts"
            | "tsx"
            | "jsx"
            | "html"
            | "htm"
            | "css"
            | "scss"
            | "json"
            | "yaml"
            | "yml"
            | "c"
            | "h"
            | "cpp"
            | "cxx"
            | "hpp"
            | "java"
            | "kt"
            | "kts"
            | "go"
            | "rb"
            | "sh"
            | "bash"
            | "zsh"
            | "sql"
            | "vue"
            | "svelte"
            | "php"
            | "swift"
            | "scala"
            | "hs"
            | "ml"
            | "ex"
            | "exs"
            | "erl"
            | "clj"
            | "lua"
            | "pl"
            | "r"
            | "jl"
            | "dart"
            | "gradle"
            | "properties"
            | "cfg"
            | "ini"
            | "xml"
            | "svg"
    )
}

/// Files the TASK text names that exist in the workspace (ADR-050):
/// path-shaped tokens (containing `/`, or carrying a source
/// extension) that resolve to a regular file under the root,
/// sorted and de-duplicated. Cheap and deterministic — no attempt
/// to parse the task's prose beyond token shape — and fail-closed:
/// absolute paths, `..` escapes, symlinks, excluded trees and
/// secret-looking names never qualify.
fn task_named_files(task: &str, root: &Path) -> Vec<PathBuf> {
    let mut found: Vec<PathBuf> = Vec::new();
    for token in task.split(|c: char| {
        c.is_whitespace()
            || matches!(
                c,
                '`' | '"' | '\'' | '(' | ')' | '[' | ']' | '{' | '}' | '<' | '>'
            )
    }) {
        let token = token.trim_matches(|c| matches!(c, '.' | ',' | ';' | ':'));
        let token = token.strip_prefix("./").unwrap_or(token);
        if token.is_empty() || token.starts_with('/') || token.contains("..") {
            continue;
        }
        let rel = PathBuf::from(token);
        if !(token.contains('/') || is_source_like_path(&rel)) {
            continue;
        }
        if !inventory_path_allowed(&rel) || found.contains(&rel) {
            continue;
        }
        let is_file = std::fs::symlink_metadata(root.join(&rel))
            .map(|m| m.is_file())
            .unwrap_or(false);
        if is_file {
            found.push(rel);
        }
    }
    found.sort();
    found
}

/// Verification output shown to the Debug role, shaped as one
/// observation of at most this many bytes (ADR-080). The raw
/// compiler output is what the model debugs against; the pinned
/// diagnostics above it are only a summary.
const VERIFY_STDERR_BYTES: usize = crate::diagnostics::OBSERVATION_MAX_BYTES;

/// Brace/bracket balance of a reply, counted outside strings:
/// `(curly, square, in_string)` — net open counts (positive means
/// closers are missing) and whether the text ends inside a string.
/// Shared by `parse_failure_kind` and `truncation_detail` so the
/// two classifications can never disagree about the shape.
fn json_balance(text: &str) -> (i32, i32, bool) {
    let cleaned = va_core::router_client::strip_think_blocks(text);
    let trimmed = cleaned.trim();
    let mut curly = 0i32;
    let mut square = 0i32;
    let mut in_string = false;
    let mut escaped = false;
    for ch in trimmed.chars() {
        if escaped {
            escaped = false;
            continue;
        }
        match ch {
            '\\' if in_string => escaped = true,
            '"' => in_string = !in_string,
            '{' if !in_string => curly += 1,
            '}' if !in_string => curly -= 1,
            '[' if !in_string => square += 1,
            ']' if !in_string => square -= 1,
            _ => {}
        }
    }
    (curly, square, in_string)
}

/// A short, honest classification of why reply parsing failed, for the
/// repair prompt and the `JsonRepair` event. It counts brace/bracket
/// balance outside strings and never claims more than the text shows.
fn parse_failure_kind(text: &str) -> String {
    let cleaned = va_core::router_client::strip_think_blocks(text);
    let trimmed = cleaned.trim();
    if !trimmed.contains('{') {
        return "no JSON object found in the reply".to_string();
    }
    let (curly, square, _) = json_balance(text);
    if curly != 0 || square != 0 {
        return "unbalanced braces/brackets in the JSON".to_string();
    }
    "the reply is not valid JSON (check quotes, commas and escaping)".to_string()
}

/// The roles whose replies carry patches — the only replies
/// truncation recovery (ADR-069) applies to. Boss plan and
/// completion-review replies have no replacement to shrink.
fn is_patch_role(role: &str) -> bool {
    role == "code" || role == "debug"
}

/// A reply longer than this many characters that never closes its
/// JSON is treated as cut off, not merely malformed (ADR-069).
/// The bound is the repair prompt's own raw-reply cap: past it,
/// repair cannot even show the model its full reply, and asking
/// for that much JSON corrected re-runs the truncation. At or
/// under it, a missing closer is the small malformed shape repair
/// already fixes, so the repair path stays first.
const TRUNCATION_MIN_CHARS: usize = 4000;

/// Truncation evidence for an unparseable reply (ADR-069), or
/// `None` when the reply does not look cut off. Cut off means:
/// over [`TRUNCATION_MIN_CHARS`] characters, a JSON object was
/// started, and the structure never closed — net-open braces or
/// brackets, or the text ends inside a string (a replacement cut
/// mid-line). Extra closers (net-negative) are malformed, not
/// truncated, and stay on the repair path. `complete` returns
/// text only, so no `finish_reason` is available to consult; this
/// structural evidence is what the reply itself shows, and the
/// returned detail says exactly that much.
fn truncation_detail(text: &str) -> Option<String> {
    let cleaned = va_core::router_client::strip_think_blocks(text);
    let trimmed = cleaned.trim();
    let chars = trimmed.chars().count();
    if chars <= TRUNCATION_MIN_CHARS || !trimmed.contains('{') {
        return None;
    }
    let (curly, square, in_string) = json_balance(text);
    if curly > 0 || square > 0 || in_string {
        return Some(format!(
            "the reply ran to {chars} characters and its JSON never closed"
        ));
    }
    None
}

/// A short, honest classification of what an empty code/debug reply
/// contained, for the re-prompt and the `EmptyAction` event. It names
/// the shape, never more than the value shows: JSON null, an empty
/// patches array, patches that carried no usable patch (missing file,
/// block hash, or replacement), or no patches at all.
fn empty_action_detail(value: &Value) -> String {
    if value.is_null() {
        return "the reply was JSON null".to_string();
    }
    match value.get("patches").and_then(Value::as_array) {
        Some(list) if list.is_empty() => "the patches array was empty".to_string(),
        Some(_) => "the patches carried no usable patch".to_string(),
        None => "the reply had no patches, no rewrite, and done was not true".to_string(),
    }
}

/// A short, honest classification of how a malformed read request
/// failed to name a file, for the re-prompt and the `MalformedRead`
/// event (ADR-051). It names the shape, never more than the value
/// shows: no `file` field at all (the aliases `path`/`filename`
/// count, mirroring `parse_read_request`), a `file` that is not a
/// string, or a string that is empty or whitespace only.
fn malformed_read_detail(value: &Value) -> String {
    let read = value.get("read");
    let file = read.and_then(|item| {
        item.get("file")
            .or_else(|| item.get("path"))
            .or_else(|| item.get("filename"))
    });
    match file {
        None => "the read request carried no \"file\" field".to_string(),
        Some(field) => match field.as_str() {
            None => "the read request's \"file\" was not a string".to_string(),
            Some("") => "the read request's \"file\" was an empty string".to_string(),
            Some(_) => "the read request's \"file\" was whitespace only".to_string(),
        },
    }
}

/// Truncate to at most `max` chars, with an ellipsis when cut —
/// char-counted, so a multi-byte character is never split. Used
/// for the abort claim recorded on the `AbortReprompt` event and
/// named in the ADR-044 `FallbackUsed` reason.
/// A follow-up prompt (read result, corrective re-prompt, JSON
/// repair) carrying the original prompt it follows up on (ADR-054).
/// Every completion is stateless — system plus one user message —
/// so a follow-up that sends only its own section (the read
/// content, the correction) leaves the model with no TASK, no
/// STEP SCOPE, and no blocks to edit: live, the read-follow-up
/// prompt was exactly that, and the model's refusal ("Only the
/// existing Expense struct block was supplied, so there is no
/// authorized edit to implement") was factually correct for the
/// prompt it received. The follow-up therefore repeats the
/// original prompt verbatim and appends its own section after a
/// `FOLLOW-UP` delimiter: the model sees exactly what it saw
/// first, plus the new information. Growth is bounded — the
/// original code prompt is ~4–5 KB and a call makes at most
/// candidates × (one abort re-prompt + ≤4 read rounds) plus one
/// empty and one malformed-read re-prompt, each with at most one
/// JSON repair and at most one truncation recovery (ADR-069);
/// since ADR-055 a follow-up also repeats every
/// read section gathered so far (≤4 rounds × the 16 KiB inline
/// cap per candidate, accumulated across candidates, byte-
/// identical sections stored once).
fn follow_up_prompt(original: &str, follow_up: &str) -> String {
    format!("{original}\n\n---\nFOLLOW-UP\n{follow_up}")
}

/// The API-shaped tokens of a patch replacement (ADR-117): the
/// `Type::method` paths and `.method(` calls it uses, sorted and
/// bounded. This is the "patch shape" a strategy-change round
/// forbids repeating — wave 30's debug loop kept re-emitting the
/// same invented `clap::Command::factory` test API round after
/// round because nothing named it as the thing to stop doing.
fn patch_shape_tokens(text: &str) -> Vec<String> {
    let mut tokens: BTreeSet<String> = BTreeSet::new();
    let bytes = text.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i].is_ascii_alphabetic() || bytes[i] == b'_' {
            let start = i;
            while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            let word = &text[start..i];
            // `Type::method` path.
            if text[i..].starts_with("::") {
                let tail_start = i + 2;
                let mut j = tail_start;
                while j < bytes.len() && (bytes[j].is_ascii_alphanumeric() || bytes[j] == b'_') {
                    j += 1;
                }
                if j > tail_start {
                    tokens.insert(format!("{word}::{}", &text[tail_start..j]));
                }
            }
            // `.method(` call.
            if start > 0 && bytes[start - 1] == b'.' && text[i..].starts_with('(') {
                tokens.insert(format!(".{word}("));
            }
        } else {
            i += 1;
        }
    }
    tokens.into_iter().take(12).collect()
}

/// Whether the task text asks for tests (ADR-117): a whole-word
/// `test` / `tests` / `testing` mention. Word-bounded so
/// `latest` or `contest` never trigger the template section.
fn task_adds_tests(task: &str) -> bool {
    task.split(|c: char| !c.is_ascii_alphanumeric())
        .any(|word| {
            matches!(
                word.to_ascii_lowercase().as_str(),
                "test" | "tests" | "testing"
            )
        })
}

/// The nearest existing test block in one file (ADR-117): a block
/// carrying a `#[test]`-style attribute, closest by line distance
/// to a targeted block (the first test block when nothing
/// specific is targeted). Returns the block text, bounded — the
/// template a coder copies instead of inventing test APIs.
fn nearest_test_template(
    content: &str,
    blocks: &[Block],
    target_lines: &[usize],
) -> Option<String> {
    let lines: Vec<&str> = content.lines().collect();
    let mut best: Option<(usize, &Block)> = None;
    for block in blocks {
        let text = lines[block.start_line - 1..block.end_line].join("\n");
        let is_test = text.lines().any(|line| {
            let line = line.trim();
            // `#[test]` / `#[tokio::test]`, never the
            // `#[cfg(test)]` module gate above them.
            line.starts_with("#[")
                && line.contains("test")
                && line.contains(']')
                && !line.starts_with("#[cfg")
        });
        if !is_test {
            continue;
        }
        let distance = if target_lines.is_empty() {
            block.start_line
        } else {
            target_lines
                .iter()
                .map(|line| line.abs_diff(block.start_line))
                .min()
                .unwrap_or(usize::MAX)
        };
        if best.is_none_or(|(best_distance, _)| distance < best_distance) {
            best = Some((distance, block));
        }
    }
    best.map(|(_, block)| {
        let text = lines[block.start_line - 1..block.end_line].join("\n");
        crate::diagnostics::truncate_observation(&text, 2400)
    })
}

/// The test-writing guidance section (ADR-117), rendered when the
/// task adds tests: the nearest existing test block as a template
/// when the target file has one, and the rule either way — copy
/// existing test patterns and APIs (clap/test helpers already used
/// nearby) over inventing new ones. Wave 30's coder invented a
/// `clap::Command::factory` parse test that never compiled while
/// the same file's tests already showed the working shape.
fn test_guidance_section(template: Option<(&Path, &str)>) -> String {
    let mut section = String::from(
        "\nTEST-WRITING GUIDANCE (this task adds tests)\n\
         - Copy the shape of an existing test in the same file: same attribute, same setup helpers, same assertion style.\n\
         - Prefer test/clap APIs already used in this file over inventing new ones. If an API (a clap constructor, a parse helper, a fixture) is not already used nearby, do not guess it — use a simpler test over a pure function, or the exact helper the existing tests use.\n",
    );
    if let Some((file, template)) = template {
        section.push_str(&format!(
            "EXISTING TEST TEMPLATE (nearest test block in {}; copy this shape, do not patch it unless the task says so)\n---\n{template}\n---\n",
            display_rel_path(file)
        ));
    }
    section
}

/// The stagnation-breaker prompt section (ADR-117): names the
/// identical failure, the exact pinned span and block when
/// pinning succeeded, and forbids the previous patch shape. The
/// ordinary diagnostics/raw sections already carry the evidence;
/// this section is the instruction to change approach, which is
/// what the wave-30 loop never received.
fn stagnation_strategy_section(
    attempts: u32,
    escalated_to: Option<&str>,
    failure: &StepFailure,
    diagnostics: &[PinnedDiagnostic],
    previous_shape: &[String],
) -> String {
    let core = crate::experience::failure_core(&failure.detail);
    let mut section = format!(
        "\nSTRATEGY CHANGE — IDENTICAL FAILURE #{attempts} (stagnation breaker)\n\
         The verification `{}` has now failed identically {attempts} times: {core}\n",
        failure.command
    );
    if let Some(model) = escalated_to {
        section.push_str(&format!(
            "The previous model could not break this loop, so this round was escalated to a different model ({model}). Do not repeat its approach.\n"
        ));
    }
    for diagnostic in diagnostics.iter().take(3) {
        section.push_str(&format!(
            "Exact error span: {} lines {}-{} (block {}): {}{}\n",
            display_rel_path(&diagnostic.file_path),
            diagnostic.span_lines.0,
            diagnostic.span_lines.1,
            diagnostic.block_short_hash,
            diagnostic
                .error_code
                .as_deref()
                .map(|code| format!("[{code}] "))
                .unwrap_or_default(),
            diagnostic.message,
        ));
        if !diagnostic.snippet.is_empty() {
            section.push_str(&format!(
                "Current block at the span:\n---\n{}\n---\n",
                crate::diagnostics::truncate_observation(&diagnostic.snippet, 1600)
            ));
        }
    }
    if !previous_shape.is_empty() {
        section.push_str(&format!(
            "Forbidden: do not repeat the previous patch shape — it used {} and produced this exact failure. A patch that keeps those calls in the same arrangement will be rejected by the same error.\n",
            previous_shape.join(", ")
        ));
    }
    section.push_str(
        "Change approach, in this order: (1) if the failing code is test code you added, simplify it — copy an existing test's shape from this file and use only APIs already used nearby, or delete the invented construct entirely; (2) otherwise fix the root cause at the exact span above, not a neighbouring symptom; (3) if the construct cannot be made to compile with APIs shown in this prompt, remove it and keep the smallest change that still satisfies the task. Do not emit a near-copy of the previous patch.\n",
    );
    section
}

/// Render every read section inlined so far in this `code_action`
/// call (ADR-055), numbered in the order first asked for. Each
/// section already carries its own `READ FILE` / `READ BLOCK` /
/// `READ PATH` header naming the file (and block); the number is
/// the sequence within the step, shared across candidates, so a
/// fallback model inheriting its predecessor's sections can tell
/// what was already gathered. Sections end with a newline, so
/// the render does too.
fn accumulated_reads(sections: &[String]) -> String {
    let mut rendered = String::new();
    for (index, section) in sections.iter().enumerate() {
        rendered.push_str(&format!("[read {}]\n{section}", index + 1));
    }
    rendered
}

/// The accumulated-reads reminder a corrective re-prompt carries
/// (ADR-055): empty when nothing has been read yet in this call
/// (the re-prompt is then byte-identical to its pre-ADR-055
/// shape), otherwise every section gathered so far, so the
/// correction never silently drops content the model asked for.
/// The caller places it between the correction sentence (ending
/// with a space) and the schema demand.
fn reads_reminder(sections: &[String]) -> String {
    if sections.is_empty() {
        String::new()
    } else {
        format!(
            "\nContent you asked to read earlier in this step is repeated here so you do not lose it:\n{}",
            accumulated_reads(sections)
        )
    }
}

fn truncate_chars(text: &str, max: usize) -> String {
    let truncated: String = text.chars().take(max).collect();
    if text.chars().count() > max {
        format!("{truncated}…")
    } else {
        truncated
    }
}

/// Whether an explicit abort string is a missing-context claim: the
/// model refusing because it believes no task/ticket context was
/// inlined in the prompt (ADR-041, widened by ADR-045). Two paths,
/// matched case-insensitively: a fast path of exact markers from
/// the live-observed phrasings (morning-notes resumes, the ADR-033
/// era, the expense-cli runs) — "no active ticket",
/// "active_task.md", "files_allowed", and their near variants —
/// and a structural rule: the abort mentions the
/// ticket/task/context apparatus AND claims its content is absent.
/// The refusal family generates a new phrasing every run
/// (expense-cli run 6: "no inlined TASK/ticket section, target
/// files, or block hashes are present" slipped every exact
/// marker), so chasing substrings is whack-a-mole; the two-part
/// shape is what the phrasings actually share.
/// Deliberately not generic: a plain "insufficient information" or
/// a substantive refusal ("the file is read-only", "this conflicts
/// with X", "cannot patch the target block because the hash
/// changed" — apparatus without an absence claim; bare "cannot"
/// never counts as absence) matches nothing and is respected
/// immediately. The asymmetry justifies the breadth that remains:
/// a false positive costs one re-prompt, and a repeat walks the
/// fallback chain (ADR-044) — the model can still abort
/// legitimately on the re-prompt and be respected — while a false
/// negative is the status quo: a hallucinated refusal killing the
/// run segment.
fn is_missing_context_abort(reason: &str) -> bool {
    const MARKERS: &[&str] = &[
        "no active ticket",
        "no active task",
        "no task/ticket",
        "no ticket",
        "missing ticket",
        "ticket is missing",
        "ticket context",
        "active_task.md",
        "files_allowed",
        "provide the active ticket",
        "provide the ticket",
        "without the ticket",
        "without a ticket",
        "no task context",
        "no task specification",
        "no task section",
    ];
    /// The ticket/task/context machinery a missing-context refusal
    /// talks about (ADR-045).
    const APPARATUS: &[&str] = &[
        "ticket",
        "task section",
        "task/ticket",
        "task specification",
        "files_allowed",
        "active_task",
        "target block",
        "block hashes",
        "harness surface",
    ];
    /// The claim that the apparatus's content is missing. Forms
    /// only — never a bare "not ", which would fire inside
    /// "cannot <verb>" and swallow substantive refusals.
    const ABSENCE: &[&str] = &[
        "no ",
        "not provided",
        "not present",
        "not inlined",
        "not included",
        "not available",
        "is not",
        "are not",
        "was not",
        "were not",
        "missing",
        "absent",
        "unavailable",
        "only harness",
        "nothing concrete",
        "cannot determine",
    ];
    let reason = reason.to_lowercase();
    MARKERS.iter().any(|marker| reason.contains(marker))
        || (APPARATUS.iter().any(|marker| reason.contains(marker))
            && ABSENCE.iter().any(|marker| reason.contains(marker)))
}

fn first_line(text: &str) -> String {
    text.lines().next().unwrap_or("").trim().to_string()
}

/// First non-comment, non-`role=model` model id in a combo file.
fn first_model_line(raw: &str) -> Option<String> {
    raw.lines()
        .map(|line| line.split('#').next().unwrap_or("").trim())
        .find(|line| !line.is_empty() && !line.contains('='))
        .map(str::to_string)
}

/// Resolve a short (4-hex) or full 64-bit hash against a file on disk.
fn resolve_hash(file: &Path, hash_text: &str, root: &Path) -> Option<u64> {
    let content = std::fs::read_to_string(root.join(file)).ok()?;
    lookup_block(&content, hash_text).map(|(hash, _)| hash)
}

/// Bounded block index for a large file: hash, line range and
/// signature per block, capped so orientation never becomes
/// the whole file by another name (wave-19 dogfood).
/// Hashes of blocks whose signature names a task word
/// (ADR-105): the blocks a coder in a huge file most likely
/// needs, wherever in the file they sit.
/// Role-sized default output cap (ADR-109). The old flat
/// 16,384 (ADR-027) gave reasoning models room to think for
/// minutes on a bounded JSON question — wave-23 dogfood: a
/// 12 KB coder prompt produced 60 KB of reasoning and timed
/// out on both chain links. A patch is ~50-1,300 tokens and a
/// plan a few hundred; 8,192 leaves reasoning room without
/// inviting a monologue. Judge/chat answers are smaller.
/// Explicit per-call or role-map values always win.
pub(crate) fn role_default_max_tokens(role: &str) -> u32 {
    match role {
        "boss" | "code" | "debug" => 8_192,
        "judge" => 2_048,
        "chat" => 4_096,
        _ => va_core::router_client::DEFAULT_MAX_TOKENS,
    }
}

/// Task words that carry no locating signal. Without this,
/// "add a flag when passed, print the names" matched import
/// blocks (`agent_roles`) before the definition being edited.
const TASK_STOPWORDS: [&str; 49] = [
    "the",
    "and",
    "for",
    "with",
    "when",
    "then",
    "than",
    "that",
    "this",
    "from",
    "into",
    "add",
    "adds",
    "added",
    "make",
    "makes",
    "use",
    "using",
    "used",
    "keep",
    "keeps",
    "one",
    "per",
    "any",
    "all",
    "not",
    "without",
    "within",
    "existing",
    "respect",
    "minimal",
    "consistent",
    "patterns",
    "pattern",
    "logic",
    "change",
    "changes",
    "print",
    "prints",
    "exit",
    "passed",
    "found",
    "covering",
    "cover",
    "test",
    "tests",
    "option",
    "flag",
    "line",
];

fn task_words(task_text: &str) -> BTreeSet<String> {
    let mut words = BTreeSet::new();
    for raw in task_text
        .to_lowercase()
        .split(|c: char| !c.is_alphanumeric() && c != '_')
    {
        if raw.len() < 3 || TASK_STOPWORDS.contains(&raw) {
            continue;
        }
        words.insert(raw.to_string());
        // `run_eval_command` in a task should also match a
        // signature naming only `eval`.
        for part in raw.split('_') {
            if part.len() >= 3 && !TASK_STOPWORDS.contains(&part) {
                words.insert(part.to_string());
            }
        }
    }
    words
}

/// Signature tokens: split on non-alphanumerics and camelCase
/// humps, lowercased, with snake_case parts included — so
/// `run_eval_command` and `EvalCommand` both yield `eval`.
fn signature_tokens(signature: &str) -> BTreeSet<String> {
    let mut tokens = BTreeSet::new();
    let mut current = String::new();
    let mut prev_lower = false;
    for ch in signature.chars() {
        if ch.is_alphanumeric() {
            if ch.is_uppercase() && prev_lower && !current.is_empty() {
                tokens.insert(current.to_lowercase());
                current = String::new();
            }
            prev_lower = ch.is_lowercase() || ch.is_numeric();
            current.push(ch);
        } else {
            if current.len() >= 2 {
                tokens.insert(current.to_lowercase());
            }
            current = String::new();
            prev_lower = false;
        }
    }
    if current.len() >= 2 {
        tokens.insert(current.to_lowercase());
    }
    let parts: Vec<String> = tokens
        .iter()
        .flat_map(|t| t.split('_').map(str::to_string).collect::<Vec<_>>())
        .filter(|t| t.len() >= 2)
        .collect();
    tokens.extend(parts);
    tokens
}

/// Names defined in a block body: the identifier after a
/// definition keyword on any line. The block signature is
/// only its first line, so a definition under a doc comment
/// or `#[derive(...)]` is invisible to signature scoring —
/// `pub enum RunsCommand` sits inside a block whose signature
/// is `#[derive(Subcommand)]` (wave-29 dogfood).
fn defined_names(lines: &[&str]) -> Vec<String> {
    const KEYWORDS: [&str; 8] = [
        "fn", "struct", "enum", "trait", "type", "const", "static", "impl",
    ];
    let mut names = Vec::new();
    for line in lines {
        let trimmed = line.trim_start();
        if trimmed.starts_with("//") {
            continue;
        }
        let tokens: Vec<&str> = trimmed
            .split(|c: char| !c.is_alphanumeric() && c != '_')
            .filter(|t| !t.is_empty())
            .collect();
        for pair in tokens.windows(2) {
            let name = pair[1];
            if KEYWORDS.contains(&pair[0])
                && name.len() >= 3
                && !KEYWORDS.contains(&name)
                && name
                    .chars()
                    .next()
                    .is_some_and(|c| c.is_alphabetic() || c == '_')
            {
                names.push(name.to_string());
            }
        }
    }
    names
}

/// Explicit line-range hints in the task ("the if-let chain
/// at lines 2256-2326"). Narrow on purpose: the word "line"
/// must precede the range, so version spans and date ranges
/// in a task never boost arbitrary blocks. Before this, the
/// numbers became task words that matched no signature and
/// the hint was silently ignored (wave-29 dogfood).
fn task_line_ranges(task_text: &str) -> Vec<(usize, usize)> {
    let lower = task_text.to_lowercase();
    let bytes = lower.as_bytes();
    let mut ranges = Vec::new();
    let mut i = 0;
    while i < bytes.len() {
        if !bytes[i].is_ascii_digit() {
            i += 1;
            continue;
        }
        let start = i;
        while i < bytes.len() && bytes[i].is_ascii_digit() {
            i += 1;
        }
        let mut j = i;
        while j < bytes.len() && bytes[j] == b' ' {
            j += 1;
        }
        if j >= bytes.len() || bytes[j] != b'-' {
            continue;
        }
        let mut k = j + 1;
        while k < bytes.len() && bytes[k] == b' ' {
            k += 1;
        }
        let digits_start = k;
        while k < bytes.len() && bytes[k].is_ascii_digit() {
            k += 1;
        }
        if k == digits_start {
            continue;
        }
        let lo: usize = lower[start..i].parse().unwrap_or(0);
        let hi: usize = lower[digits_start..k].parse().unwrap_or(0);
        let mut context_start = start.saturating_sub(16);
        while context_start < start && !lower.is_char_boundary(context_start) {
            context_start += 1;
        }
        if lower[context_start..start].contains("line") && lo >= 1 && hi > lo && hi - lo <= 2000 {
            ranges.push((lo, hi));
        }
        i = k;
    }
    ranges
}

/// Ranked task-relevant blocks (ADR-109): score by distinct
/// task words matched in the signature, weighted by rarity
/// across the file (a word in 200 signatures locates nothing;
/// a word in 3 does), with definition blocks boosted and
/// imports/comments/derives penalised. File order only breaks
/// ties. The old rule — any task word as a substring, first
/// blocks in file order — showed the coder imports and the
/// file header, never the `Eval` variant it had to edit, and
/// patch-or-abort forcing then killed a coder that was right
/// to orient (wave-23 dogfood, 56 s, 0 patches).
///
/// Wave-29 dogfood (`runs count` in a 3,701-line file): the
/// slice showed the subcommand enum and the list tail but not
/// the if-let dispatch chain between them, ~270 blocks from
/// either, so adjacency could not reach it; the supplement
/// slots went to incidental rare-word matches (`run_count`,
/// `.count()`) that outscored the dispatch signatures, and an
/// explicit line-range hint in the task matched nothing. Two
/// signals close that gap: a block defining a task-named
/// identifier (`RunsCommand` for "runs") and blocks using it
/// (`RunsCommand::Show` — the dispatch sites a new variant
/// must join) score above incidental word matches, and an
/// explicit line-range hint boosts the blocks it names.
fn ranked_task_relevant_blocks(content: &str, task_text: &str) -> Vec<u64> {
    let words = task_words(task_text);
    if words.is_empty() {
        return Vec::new();
    }
    let blocks = segment_blocks(content);
    let lines: Vec<&str> = content.lines().collect();
    let block_lines = |block: &Block| -> &[&str] {
        let start = block.start_line.saturating_sub(1).min(lines.len());
        let end = block.end_line.min(lines.len());
        &lines[start..end.max(start)]
    };
    // Task-named definitions and the blocks defining them.
    // Wave-30 dogfood: token overlap alone also names
    // incidental definitions (`plain`, `agent_error` for a
    // task saying "plain runs listing" / "va-agent"), and
    // their defining boost outranked the dispatch usage
    // sites, so the supplement never reached the chain's
    // tail. An identifier the task mentions verbatim
    // (`RunsCommand`) is a stronger signal than a shared
    // token: its definition and usage sites boost above
    // token-only matches.
    let mut task_named: BTreeSet<String> = BTreeSet::new();
    let mut verbatim_named: BTreeSet<String> = BTreeSet::new();
    let mut defining: BTreeSet<usize> = BTreeSet::new();
    let mut defining_verbatim: BTreeSet<usize> = BTreeSet::new();
    for (i, block) in blocks.iter().enumerate() {
        for name in defined_names(block_lines(block)) {
            // Verbatim means identifier-shaped (camelCase
            // or snake_case): a plain English word that
            // happens to be a function name (`plain`) is
            // not a mention of that function.
            if task_text.contains(&name) && name.chars().any(|c| c.is_uppercase() || c == '_') {
                verbatim_named.insert(name.clone());
                defining_verbatim.insert(i);
                task_named.insert(name);
                defining.insert(i);
            } else if signature_tokens(&name).iter().any(|t| words.contains(t)) {
                task_named.insert(name);
                defining.insert(i);
            }
        }
    }
    let usage_needles: Vec<(String, String)> = task_named
        .iter()
        .filter(|name| !verbatim_named.contains(*name))
        .map(|name| (format!("{name}::"), format!("{name}(")))
        .collect();
    // Rarity gate (wave-30): a verbatim identifier used
    // everywhere (`AgentCommand::` in every dispatch arm)
    // discriminates nothing; boosting all its usage sites
    // flooded the supplement and starved the rare
    // identifier's chain (`RunsCommand::`, three sites).
    // Only rare verbatim identifiers boost usage sites.
    let verbatim_needles: Vec<(String, String)> = verbatim_named
        .iter()
        .filter(|name| {
            let path = format!("{name}::");
            let call = format!("{name}(");
            blocks
                .iter()
                .filter(|block| {
                    block_lines(block)
                        .iter()
                        .any(|line| line.contains(&path) || line.contains(&call))
                })
                .count()
                <= 8
        })
        .map(|name| (format!("{name}::"), format!("{name}(")))
        .collect();
    let line_ranges = task_line_ranges(task_text);
    let token_sets: Vec<BTreeSet<String>> = blocks
        .iter()
        .map(|b| signature_tokens(&b.signature))
        .collect();
    let total = blocks.len().max(1) as f64;
    let mut scored: Vec<(usize, f64, u64)> = Vec::new();
    for (i, block) in blocks.iter().enumerate() {
        let mut score = 0.0f64;
        for word in &words {
            if token_sets[i].contains(word) {
                let df = token_sets.iter().filter(|t| t.contains(word)).count();
                score += (1.0 + total / (df as f64 + 1.0)).ln();
            }
        }
        let sig = block.signature.trim_start();
        let is_definition = [
            "fn ",
            "pub fn ",
            "pub(crate) fn ",
            "async fn ",
            "pub async fn ",
            "struct ",
            "pub struct ",
            "enum ",
            "pub enum ",
            "impl ",
            "trait ",
            "pub trait ",
            "const ",
            "pub const ",
            "static ",
            "type ",
            "pub type ",
        ]
        .iter()
        .any(|prefix| sig.starts_with(prefix))
            || sig.contains(" fn ");
        if score > 0.0 && is_definition {
            score += 2.0;
        }
        if score > 0.0
            && (sig.starts_with("use ")
                || sig.starts_with("//")
                || sig.starts_with("#[derive")
                || sig.starts_with("pub use "))
        {
            score -= 3.0;
        }
        // Wave-29: defining or using a task-named identifier
        // outranks an incidental rare-word signature match.
        // The defining block may score nothing on its
        // signature (derive/doc first line); a usage site is
        // where a new variant/case must be wired in.
        let uses = |needles: &[(String, String)]| {
            !needles.is_empty()
                && block_lines(block).iter().any(|line| {
                    needles
                        .iter()
                        .any(|(path, call)| line.contains(path) || line.contains(call))
                })
        };
        if defining_verbatim.contains(&i) {
            score += 12.0;
        } else if uses(&verbatim_needles) {
            score += 11.0;
        } else if defining.contains(&i) {
            score += 6.0;
        } else if uses(&usage_needles) {
            score += 5.0;
        }
        if line_ranges
            .iter()
            .any(|(lo, hi)| block.start_line <= *hi && block.end_line >= *lo)
        {
            score += 6.0;
        }
        if score > 0.0 {
            scored.push((i, score, block.hash));
        }
    }
    scored.sort_by(|a, b| {
        b.1.partial_cmp(&a.1)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.0.cmp(&b.0))
    });
    scored.into_iter().map(|(_, _, hash)| hash).collect()
}

/// Block index with an explicit byte cap and targeted blocks
/// marked (ADR-105). Targeted blocks are always shown, even
/// past the cap's file-order fill; the rest fill in file order
/// and the omitted count is stated. Rendered in file order.
fn block_index_section_capped(
    label: &str,
    content: &str,
    header: &str,
    max_bytes: usize,
    targeted: &BTreeSet<u64>,
    priority: &[u64],
) -> String {
    let blocks = segment_blocks(content);
    let line_for = |block: &Block| {
        // ADR-107 compact index line: short hash (the addressing
        // form patches/reads use) + bare range + shorter
        // signature. ~25 B/line saved, so a capped index names
        // more of the file, not less.
        let sig: String = block.signature.chars().take(56).collect();
        format!(
            "  {:04X} {}-{} {}{}\n",
            (block.hash >> 48) as u16,
            block.start_line,
            block.end_line,
            sig,
            if targeted.contains(&block.hash) {
                "  <- targeted below"
            } else {
                ""
            }
        )
    };
    let mut shown: BTreeSet<usize> = BTreeSet::new();
    let mut used = header.len() + 1;
    // Targeted and task-relevant blocks first for selection
    // (rendered in file order): a file-order fill of a 653-block
    // file shows only its first ~35 blocks, which is exactly
    // where the needed definition is not (wave-20 dogfood).
    // Targeted first (always shown), then priority in ranked
    // order (ADR-109) so the cap spends on the most relevant
    // blocks, not the earliest ones.
    for (i, block) in blocks.iter().enumerate() {
        if targeted.contains(&block.hash) {
            used += line_for(block).len();
            shown.insert(i);
        }
    }
    for hash in priority {
        if let Some((i, block)) = blocks.iter().enumerate().find(|(_, b)| b.hash == *hash) {
            if shown.contains(&i) {
                continue;
            }
            let line = line_for(block);
            if used + line.len() <= max_bytes {
                used += line.len();
                shown.insert(i);
            }
        }
    }
    for (i, block) in blocks.iter().enumerate() {
        if shown.contains(&i) {
            continue;
        }
        let line = line_for(block);
        if used + line.len() > max_bytes {
            continue;
        }
        used += line.len();
        shown.insert(i);
    }
    let mut out = format!("{header}\n");
    for (i, block) in blocks.iter().enumerate() {
        if shown.contains(&i) {
            out.push_str(&line_for(block));
        }
    }
    if shown.len() < blocks.len() {
        out.push_str(&format!(
            "  … {} more blocks in {label} not shown\n",
            blocks.len() - shown.len()
        ));
    }
    out
}

fn lookup_block(content: &str, hash_text: &str) -> Option<(u64, crate::patcher::Block)> {
    let cleaned = hash_text
        .trim()
        .trim_start_matches("0x")
        .trim_start_matches("0X")
        .to_ascii_uppercase();
    let blocks = segment_blocks(content);
    if cleaned.len() <= 4 {
        let short = u16::from_str_radix(&cleaned, 16).ok()?;
        blocks
            .into_iter()
            .find(|b| ((b.hash >> 48) as u16) == short)
            .map(|b| (b.hash, b))
    } else {
        let full = u64::from_str_radix(&cleaned, 16).ok()?;
        blocks
            .into_iter()
            .find(|b| b.hash == full)
            .map(|b| (b.hash, b))
    }
}

/// Build a deterministic session observation for tests and offline runs.
pub fn observation_id(seed: &str) -> u64 {
    hash_str(seed)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_root(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("va-planner-test-{tag}"));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join(".ai").join("models")).unwrap();
        dir
    }

    #[test]
    fn role_map_beats_per_mode_file_and_combo() {
        let root = temp_root("role-map");
        std::fs::write(root.join(".ai").join("model_combo.txt"), "combo-model\n").unwrap();
        std::fs::write(
            root.join(".ai").join("models").join("code.txt"),
            "file-model\n",
        )
        .unwrap();

        // No role map: the per-mode file wins over the combo.
        let mut plain = LiveRouterPlanner::new(&root);
        assert_eq!(plain.active_model("code"), "file-model");

        // Role map: wins over both the file and the combo.
        let mut config = LivePlannerConfig::default_for(&root);
        config
            .role_models
            .insert("code".to_string(), "role-model".to_string());
        let mut mapped = LiveRouterPlanner::with_config(config);
        assert_eq!(mapped.active_model("code"), "role-model");
        // ...and the resolution is recorded for the run summary.
        assert_eq!(
            mapped.models_used().get("code").map(|s| s.as_str()),
            Some("role-model")
        );

        // Pinned --model still wins over the role map.
        let mut config = LivePlannerConfig::default_for(&root);
        config.model = Some("pinned-model".to_string());
        config
            .role_models
            .insert("code".to_string(), "role-model".to_string());
        let mut pinned = LiveRouterPlanner::with_config(config);
        assert_eq!(pinned.active_model("code"), "pinned-model");

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn role_effort_beats_run_wide_effort() {
        let root = temp_root("role-effort");
        let mut config = LivePlannerConfig::default_for(&root);
        config.reasoning_effort = ReasoningEffort::Medium;
        config
            .role_effort
            .insert("boss".to_string(), ReasoningEffort::High);
        let planner = LiveRouterPlanner::with_config(config);
        assert_eq!(planner.effort_for("boss"), ReasoningEffort::High);
        assert_eq!(planner.effort_for("code"), ReasoningEffort::Medium);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn cost_cap_trips_only_when_configured_and_reached() {
        let root = temp_root("cost-cap");
        let mut config = LivePlannerConfig::default_for(&root);
        config.max_cost_micros = 100;
        let mut planner = LiveRouterPlanner::with_config(config);
        assert!(!planner.cost_cap_exceeded());
        planner.total_cost_micros = 99;
        assert!(!planner.cost_cap_exceeded());
        planner.total_cost_micros = 100;
        assert!(planner.cost_cap_exceeded());

        // A cap of 0 means "no cap" and never trips.
        let mut nocap = LiveRouterPlanner::new(&root);
        nocap.total_cost_micros = u64::MAX;
        assert!(!nocap.cost_cap_exceeded());
        assert_eq!(nocap.total_cost_micros(), u64::MAX);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn role_cap_trips_per_role_not_per_run() {
        let root = temp_root("role-cap");
        let mut config = LivePlannerConfig::default_for(&root);
        config.role_cost_caps.insert("code".to_string(), 100);
        let mut planner = LiveRouterPlanner::with_config(config);
        assert!(!planner.role_cap_exceeded("code"));
        assert!(!planner.role_cap_exceeded("boss"));
        planner.role_cost_spent.insert("code".to_string(), 99);
        assert!(!planner.role_cap_exceeded("code"));
        planner.role_cost_spent.insert("code".to_string(), 100);
        assert!(planner.role_cap_exceeded("code"));
        // The other role's spend is untouched.
        assert!(!planner.role_cap_exceeded("boss"));
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn complete_refuses_before_any_call_when_a_cap_tripped() {
        let root = temp_root("cap-complete");
        let mut config = LivePlannerConfig::default_for(&root);
        config.max_cost_micros = 100;
        let mut planner = LiveRouterPlanner::with_config(config);
        planner.total_cost_micros = 100;
        let session = Session::new();
        // No Router is running in this test: a tripped cap must refuse
        // before any network is attempted.
        match planner.complete("code", "hello", &session) {
            Err(EngineError::CostCapExceeded { role, spent, cap }) => {
                assert_eq!(role, None);
                assert_eq!(spent, 100);
                assert_eq!(cap, 100);
            }
            other => panic!("expected CostCapExceeded, got {other:?}"),
        }
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn complete_refuses_before_any_call_when_the_reserve_trips() {
        let root = temp_root("reserve-complete");
        let mut planner = LiveRouterPlanner::new(&root);
        // Default per-call timeout is 180 s; a 60 s deadline leaves
        // less than one call timeout, so the reserve must refuse before
        // any network is attempted — no Router is running in this test,
        // and a missed reserve would surface as a connect failure.
        planner.set_deadline(Some(
            std::time::Instant::now() + std::time::Duration::from_secs(60),
        ));
        let session = Session::new();
        match planner.complete("code", "hello", &session) {
            Err(EngineError::DeadlineReserve { remaining_ms, .. }) => {
                assert!(
                    remaining_ms > 0 && remaining_ms < 180_000,
                    "the reserve must name the remaining ms, got {remaining_ms}"
                );
                let message = EngineError::DeadlineReserve {
                    steps: 0,
                    remaining_ms,
                }
                .to_string();
                assert!(
                    message.contains("stopped before starting new work"),
                    "message: {message}"
                );
            }
            other => panic!("expected DeadlineReserve, got {other:?}"),
        }
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn deadline_reserve_needs_less_than_one_call_timeout() {
        let root = temp_root("reserve-helper");
        // No deadline: no reserve, whatever the timeout.
        let plain = LiveRouterPlanner::new(&root);
        assert!(plain.check_deadline_reserve("code").is_ok());

        // Ample time: a 1 h deadline against the 180 s default timeout.
        let mut ample = LiveRouterPlanner::new(&root);
        ample.set_deadline(Some(
            std::time::Instant::now() + std::time::Duration::from_secs(3600),
        ));
        assert!(ample.check_deadline_reserve("code").is_ok());

        // Less than one call timeout: trips.
        let mut short = LiveRouterPlanner::new(&root);
        short.set_deadline(Some(
            std::time::Instant::now() + std::time::Duration::from_secs(60),
        ));
        assert!(matches!(
            short.check_deadline_reserve("code"),
            Err(EngineError::DeadlineReserve { .. })
        ));
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn complete_refuses_a_role_cap_with_the_role_named() {
        let root = temp_root("role-cap-complete");
        let mut config = LivePlannerConfig::default_for(&root);
        config.role_cost_caps.insert("code".to_string(), 50);
        let mut planner = LiveRouterPlanner::with_config(config);
        planner.role_cost_spent.insert("code".to_string(), 50);
        let session = Session::new();
        match planner.complete("code", "hello", &session) {
            Err(EngineError::CostCapExceeded { role, spent, cap }) => {
                assert_eq!(role.as_deref(), Some("code"));
                assert_eq!(spent, 50);
                assert_eq!(cap, 50);
            }
            other => panic!("expected CostCapExceeded, got {other:?}"),
        }
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn cancel_marker_refuses_the_next_completion() {
        let root = temp_root("cancel-complete");
        let marker = root.join("run.cancel");
        std::fs::write(&marker, b"cancel").unwrap();
        let mut planner = LiveRouterPlanner::new(&root).with_cancel_file(marker);
        let session = Session::new();
        match planner.complete("chat", "hello", &session) {
            Err(EngineError::Cancelled { .. }) => {}
            other => panic!("expected Cancelled, got {other:?}"),
        }
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn fallback_eligibility_classifies_router_errors() {
        // Rate-limit, server errors, transport failures: fall back.
        assert!(completion_failure_is_fallback_eligible(
            "chat completion failed with HTTP 429: rate limited"
        ));
        assert!(completion_failure_is_fallback_eligible(
            "chat completion failed with HTTP 500: upstream error"
        ));
        assert!(completion_failure_is_fallback_eligible(
            "chat completion failed with HTTP 503: overloaded"
        ));
        assert!(completion_failure_is_fallback_eligible(
            "connect: Connection refused (os error 111)"
        ));
        assert!(completion_failure_is_fallback_eligible("read: timed out"));
        assert!(completion_failure_is_fallback_eligible(
            "connection reset by peer"
        ));
        // The spellings `std::io::Error` actually displays on the
        // read/write paths (ADR-066): capitalised, with the OS error
        // number. The lowercase-only match classified a real reset
        // mid-completion as a plain abort — no fallback, no resume.
        assert!(completion_failure_is_fallback_eligible(
            "read: Connection reset by peer (os error 104)"
        ));
        assert!(completion_failure_is_fallback_eligible(
            "write: Broken pipe (os error 32)"
        ));
        // Linux spells a read-timeout expiry as EAGAIN, not "timed
        // out" (ADR-029): the raw spelling must still fall back, using
        // the exact string the live runs died with.
        assert!(completion_failure_is_fallback_eligible(
            "aborted: Vibe Router chat completion failed (tried minimaxai/minimax-m3.1-flash): read: Resource temporarily unavailable (os error 11)"
        ));
        // And the normalized spelling va-core now produces.
        assert!(completion_failure_is_fallback_eligible(
            "read: timed out (Resource temporarily unavailable (os error 11))"
        ));
        // Protocol-level null content: a model that emits nothing is a
        // per-model failure, so the fallback chain walks (ADR-032).
        assert!(completion_failure_is_fallback_eligible(
            "chat completion contained no assistant content"
        ));
        // The exact string the live resume run died with: both models
        // tried, the second returning null content.
        assert!(completion_failure_is_fallback_eligible(
            "aborted: Vibe Router chat completion failed (tried minimaxai/minimax-m3.1-flash, nvidia/nemotron-3.5-super-vl-120b-a12b): chat completion contained no assistant content"
        ));
        // Auth and other client errors: never fall back — another model
        // on the same endpoint would fail the same way.
        assert!(!completion_failure_is_fallback_eligible(
            "gateway returned 401 - set VIBE_ROUTER_TOKEN"
        ));
        assert!(!completion_failure_is_fallback_eligible(
            "provider returned 403 - check the API key saved for this provider"
        ));
        assert!(!completion_failure_is_fallback_eligible(
            "chat completion failed with HTTP 404: model not found"
        ));
        assert!(!completion_failure_is_fallback_eligible(
            "chat completion failed with HTTP 400: bad request"
        ));
        // Negative control: an unrelated read error is still not
        // eligible — the EAGAIN match must not become a blanket
        // "every read failure falls back".
        assert!(!completion_failure_is_fallback_eligible(
            "read: permission denied (os error 13)"
        ));
    }

    #[test]
    fn complete_refuses_an_external_role_without_touching_the_network() {
        let root = temp_root("external-complete");
        let mut config = LivePlannerConfig::default_for(&root);
        config
            .role_models
            .insert("boss".to_string(), "external".to_string());
        let mut planner = LiveRouterPlanner::with_config(config);
        let session = Session::new();
        // No Router is running in this test: if the guard did not fire,
        // the error would be a connect failure, not `role_external`.
        match planner.complete("boss", "plan this", &session) {
            Err(EngineError::Aborted(msg)) => {
                assert!(msg.contains("is external"), "message: {msg}");
                assert!(msg.contains("calling agent"), "message: {msg}");
            }
            other => panic!("expected Aborted(role_external), got {other:?}"),
        }
        // The guard is per role: a mapped model role is unaffected.
        let mut config = LivePlannerConfig::default_for(&root);
        config
            .role_models
            .insert("boss".to_string(), "external".to_string());
        config
            .role_models
            .insert("code".to_string(), "some-model".to_string());
        let mut planner = LiveRouterPlanner::with_config(config);
        planner.total_cost_micros = 0;
        let _ = std::fs::remove_dir_all(&root);
    }

    /// A minimal fake Router: answers each accepted connection with the
    /// next scripted `(status, body)` pair, then closes. The client sends
    /// one request per connection (`Connection: close`), so one accept
    /// per completion attempt is enough. The script must cover *every*
    /// attempt `complete` will make, including its one transparent
    /// same-model retry: a 5xx, null-content, or transport failure is
    /// tried twice per candidate, while a 429 or other 4xx is tried
    /// once (ADR-066). Under-scripting does not fail cleanly — the extra
    /// attempt connects to the just-closed listener (refused, or reset
    /// if it lands in the backlog before the drop) and the test's
    /// outcome then depends on that timing instead of the script.
    fn run_fake_router(responses: Vec<(u16, &'static str)>) -> (u16, std::thread::JoinHandle<()>) {
        use std::io::{Read, Write};
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let handle = std::thread::spawn(move || {
            for (status, body) in responses {
                let Ok((mut stream, _)) = listener.accept() else {
                    return;
                };
                // Read the request head, then the declared body, so the
                // client never blocks on a half-read request.
                let mut head = Vec::new();
                let mut byte = [0u8; 1];
                while stream.read(&mut byte).unwrap_or(0) == 1 {
                    head.push(byte[0]);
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
                let mut body_buf = vec![0u8; content_len];
                let _ = stream.read_exact(&mut body_buf);
                let reason = match status {
                    200 => "OK",
                    429 => "Too Many Requests",
                    _ => "Error",
                };
                let response = format!(
                    "HTTP/1.1 {status} {reason}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
                let _ = stream.write_all(response.as_bytes());
                let _ = stream.flush();
            }
        });
        (port, handle)
    }

    #[test]
    fn complete_falls_back_on_429_and_stays_on_the_fallback() {
        let root = temp_root("fallback-429");
        let ok_body = r#"{"choices":[{"message":{"content":"done"}}],"model":"fallback-model"}"#;
        let (port, server) = run_fake_router(vec![
            (429, r#"{"error":{"message":"rate limited"}}"#),
            (200, ok_body),
        ]);
        let mut config = LivePlannerConfig::default_for(&root);
        config.router_host = "127.0.0.1".to_string();
        config.router_port = port;
        config.timeout_ms = 5_000;
        config
            .role_models
            .insert("code".to_string(), "primary-model".to_string());
        config
            .role_fallbacks
            .insert("code".to_string(), vec!["fallback-model".to_string()]);
        let events: std::rc::Rc<std::cell::RefCell<Vec<AgentEventKind>>> =
            std::rc::Rc::new(std::cell::RefCell::new(Vec::new()));
        let capture = events.clone();
        let mut planner = LiveRouterPlanner::with_config(config).with_event_sink(Box::new(
            move |event, _session| {
                capture.borrow_mut().push(event.kind.clone());
            },
        ));
        let session = Session::new();
        let answer = planner
            .complete("code", "do the thing", &session)
            .expect("the fallback model answers");
        assert_eq!(answer, "done");
        server.join().expect("fake Router thread");
        // The switch was announced, and the run stays on the fallback:
        // a later resolution for the same role returns it, not the
        // primary that just failed.
        let kinds = events.borrow();
        assert!(
            kinds.iter().any(|k| matches!(
                k,
                AgentEventKind::FallbackUsed {
                    role,
                    failed_model,
                    next_model,
                    ..
                } if role == "code" && failed_model == "primary-model" && next_model == "fallback-model"
            )),
            "events: {kinds:?}"
        );
        assert_eq!(planner.active_model("code"), "fallback-model");
        assert_eq!(
            planner.models_used().get("code").map(|s| s.as_str()),
            Some("fallback-model")
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn transport_retry_budget_caps_the_hanging_chain_burn() {
        // ADR-091, the add-json-escape live-eval shape scaled
        // down: primary hangs, fallback hangs. Pre-ADR-091 this
        // waited first + same-model retry + fallback +
        // fallback-retry (4 x call timeout); now the hung
        // primary goes straight to the fallback and the
        // fallback's wait is clamped to the step budget, then
        // the run stops structured — two attempts, about
        // first-timeout + budget of wall clock, never four.
        let root = temp_root("transport-retry-budget");
        let (port, server, bodies) = run_fake_router_delayed(vec![
            (200, chat_body("too late"), 5_000),
            (200, chat_body("too late"), 5_000),
        ]);
        let mut config = LivePlannerConfig::default_for(&root);
        config.router_host = "127.0.0.1".to_string();
        config.router_port = port;
        config.timeout_ms = 300;
        config.transport_retry_budget_ms = 300;
        config
            .role_models
            .insert("code".to_string(), "primary-model".to_string());
        config
            .role_fallbacks
            .insert("code".to_string(), vec!["fallback-model".to_string()]);
        let events: std::rc::Rc<std::cell::RefCell<Vec<AgentEventKind>>> =
            std::rc::Rc::new(std::cell::RefCell::new(Vec::new()));
        let capture = events.clone();
        let mut planner = LiveRouterPlanner::with_config(config).with_event_sink(Box::new(
            move |event, _session| {
                capture.borrow_mut().push(event.kind.clone());
            },
        ));
        let session = Session::new();
        let started = std::time::Instant::now();
        let err = planner
            .complete("code", "do the thing", &session)
            .expect_err("the hanging chain stops on the budget");
        let elapsed = started.elapsed();
        assert!(
            matches!(err, EngineError::TransportRetryBudgetExhausted(_)),
            "err: {err:?}"
        );
        let (reason, _) = err.stop_reason();
        assert_eq!(reason, StopReason::TransportRetryBudgetExhausted);
        assert_eq!(
            crate::engine::NextAction::derive(reason, None, true, true),
            crate::engine::NextAction::ResumeWithDifferentModel
        );
        assert!(
            elapsed < std::time::Duration::from_millis(1_500),
            "burn bounded near first+budget, took {elapsed:?}"
        );
        server.join().expect("fake Router thread");
        // Exactly two attempts: primary once (no same-model
        // retry after a hang), fallback once.
        let bodies = bodies.lock().expect("request recorder");
        assert_eq!(
            models_of(&bodies),
            vec!["primary-model".to_string(), "fallback-model".to_string()],
            "bodies: {bodies:?}"
        );
        drop(bodies);
        let kinds = events.borrow();
        assert!(
            kinds.iter().any(|k| matches!(
                k,
                AgentEventKind::TransportRetryBudgetExhausted {
                    role,
                    budget_ms: 300,
                    spent_ms,
                    ..
                } if role == "code" && *spent_ms >= 300
            )),
            "events: {kinds:?}"
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn transport_retry_budget_never_charges_the_first_attempt() {
        // ADR-091: a legitimately slow first attempt keeps its
        // full call timeout even when the retry budget is far
        // smaller than its latency — the budget bounds retries,
        // not slow models.
        let root = temp_root("transport-retry-first-free");
        let (port, server, _bodies) =
            run_fake_router_delayed(vec![(200, chat_body("slow but done"), 400)]);
        let mut config = LivePlannerConfig::default_for(&root);
        config.router_host = "127.0.0.1".to_string();
        config.router_port = port;
        config.timeout_ms = 5_000;
        config.transport_retry_budget_ms = 10;
        config
            .role_models
            .insert("code".to_string(), "slow-model".to_string());
        let mut planner = LiveRouterPlanner::with_config(config);
        let session = Session::new();
        let started = std::time::Instant::now();
        let answer = planner
            .complete("code", "do the thing", &session)
            .expect("the slow first attempt answers");
        assert_eq!(answer, "slow but done");
        assert!(
            started.elapsed() >= std::time::Duration::from_millis(350),
            "the first attempt really waited"
        );
        server.join().expect("fake Router thread");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn seeded_fallback_starts_mid_chain_and_walks_forward() {
        // ADR-049: a resumed segment seeds the role's sticky
        // fallback from the run record. The first completion goes
        // to the seeded model — the primary that already failed or
        // refused in the previous segment is never retried — and
        // when the seeded model itself fails, the chain walks
        // forward from its position, not from the top.
        let root = temp_root("seeded-fallback");
        let ok_body = r#"{"choices":[{"message":{"content":"done"}}],"model":"third-model"}"#;
        let (port, server, bodies) = run_fake_router_capturing(vec![
            (429, r#"{"error":{"message":"rate limited"}}"#.to_string()),
            (200, ok_body.to_string()),
        ]);
        let mut config = LivePlannerConfig::default_for(&root);
        config.router_host = "127.0.0.1".to_string();
        config.router_port = port;
        config.timeout_ms = 5_000;
        config
            .role_models
            .insert("code".to_string(), "primary-model".to_string());
        config.role_fallbacks.insert(
            "code".to_string(),
            vec!["fallback-model".to_string(), "third-model".to_string()],
        );
        config
            .initial_fallback_models
            .insert("code".to_string(), "fallback-model".to_string());
        let mut planner = LiveRouterPlanner::with_config(config);
        let session = Session::new();
        let answer = planner
            .complete("code", "do the thing", &session)
            .expect("the third model answers");
        assert_eq!(answer, "done");
        server.join().expect("fake Router thread");
        let bodies = bodies.lock().expect("request recorder");
        assert_eq!(
            models_of(&bodies),
            vec!["fallback-model", "third-model"],
            "seeded model first, then forward — never the primary: {bodies:?}"
        );
        assert_eq!(planner.active_model("code"), "third-model");
        assert_eq!(
            planner.fallback_models().get("code").map(|s| s.as_str()),
            Some("third-model")
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn pinned_model_beats_a_seeded_fallback() {
        // ADR-049 precedence: an explicit operator pin wins over
        // persisted history, exactly as it wins over an in-run
        // sticky fallback in `resolve_model`.
        let root = temp_root("seeded-fallback-pin");
        let ok_body = r#"{"choices":[{"message":{"content":"done"}}],"model":"pinned-model"}"#;
        let (port, server, bodies) = run_fake_router_capturing(vec![(200, ok_body.to_string())]);
        let mut config = LivePlannerConfig::default_for(&root);
        config.router_host = "127.0.0.1".to_string();
        config.router_port = port;
        config.timeout_ms = 5_000;
        config.model = Some("pinned-model".to_string());
        config
            .role_models
            .insert("code".to_string(), "primary-model".to_string());
        config
            .role_fallbacks
            .insert("code".to_string(), vec!["fallback-model".to_string()]);
        config
            .initial_fallback_models
            .insert("code".to_string(), "fallback-model".to_string());
        let mut planner = LiveRouterPlanner::with_config(config);
        let session = Session::new();
        let answer = planner
            .complete("code", "do the thing", &session)
            .expect("the pinned model answers");
        assert_eq!(answer, "done");
        server.join().expect("fake Router thread");
        let bodies = bodies.lock().expect("request recorder");
        assert_eq!(models_of(&bodies), vec!["pinned-model"]);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn stale_seeded_fallback_is_dropped_for_the_current_role_map() {
        // ADR-049: a seeded fallback the current role map no
        // longer names — neither primary nor chain member — is
        // history, not an instruction; the role resolves from the
        // map as it does today. An external role never seeds.
        let root = temp_root("seeded-fallback-stale");
        let mut config = LivePlannerConfig::default_for(&root);
        config
            .role_models
            .insert("code".to_string(), "primary-model".to_string());
        config
            .role_fallbacks
            .insert("code".to_string(), vec!["fallback-model".to_string()]);
        config
            .initial_fallback_models
            .insert("code".to_string(), "gone-model".to_string());
        config.role_models.insert(
            "debug".to_string(),
            va_core::agent_roles::EXTERNAL_MODEL.to_string(),
        );
        config
            .role_fallbacks
            .insert("debug".to_string(), vec!["fallback-model".to_string()]);
        config
            .initial_fallback_models
            .insert("debug".to_string(), "fallback-model".to_string());
        let mut planner = LiveRouterPlanner::with_config(config);
        assert!(planner.fallback_models().is_empty());
        assert_eq!(planner.active_model("code"), "primary-model");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn complete_fails_closed_when_the_chain_is_exhausted() {
        // ADR-066: three attempts, three scripted responses. The
        // primary's 429 is a 4xx, so it is tried once and the chain
        // walks; the fallback's 503 earns the one transparent
        // same-model retry, so it is tried twice. Scripting only the
        // first two responses (the old shape) left the retry to
        // connect to the fake Router's just-closed ephemeral port:
        // refused when the listener had already dropped (fallback-
        // eligible, so the test passed by accident), reset when the
        // retry landed in the backlog first (then classified a plain
        // abort, so the test flaked under full-suite load). The
        // endpoint is the fake Router's ephemeral port and the role
        // is mapped, so nothing here can reach a real Router on
        // 20128 or fetch an assignment.
        let root = temp_root("fallback-exhausted");
        let (port, server, bodies) = run_fake_router_capturing(vec![
            (429, r#"{"error":{"message":"rate limited"}}"#.to_string()),
            (503, r#"{"error":{"message":"overloaded"}}"#.to_string()),
            (503, r#"{"error":{"message":"overloaded"}}"#.to_string()),
        ]);
        let mut config = LivePlannerConfig::default_for(&root);
        config.router_host = "127.0.0.1".to_string();
        config.router_port = port;
        config.timeout_ms = 5_000;
        config
            .role_models
            .insert("code".to_string(), "primary-model".to_string());
        config
            .role_fallbacks
            .insert("code".to_string(), vec!["fallback-model".to_string()]);
        let mut planner = LiveRouterPlanner::with_config(config);
        let session = Session::new();
        match planner.complete("code", "do the thing", &session) {
            Err(e @ EngineError::UpstreamUnavailable(_)) => {
                // ADR-061: 429/503 across the whole chain is the
                // upstream being unavailable, typed.
                assert_eq!(e.stop_reason(), (StopReason::UpstreamUnavailable, None));
                let msg = e.to_string();
                assert!(msg.contains("primary-model"), "message: {msg}");
                assert!(msg.contains("fallback-model"), "message: {msg}");
                assert!(msg.contains("HTTP 503"), "message: {msg}");
            }
            other => panic!("expected UpstreamUnavailable, got {other:?}"),
        }
        server.join().expect("fake Router thread");
        // Exactly the scripted attempts reached the fake Router, in
        // order — no attempt escaped to a closed or reused port.
        let bodies = bodies.lock().expect("request recorder");
        assert_eq!(
            models_of(&bodies),
            vec!["primary-model", "fallback-model", "fallback-model"],
            "primary once (429), fallback plus its retry (503): {bodies:?}"
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    /// Like `run_fake_router_capturing`, but each scripted response
    /// may carry measured-cost telemetry
    /// (`x-vibe-router-cost-micros`), the only spend the budget
    /// downgrade is allowed to see (ADR-064).
    fn run_fake_router_costly(
        responses: Vec<(u16, String, Option<u64>)>,
    ) -> (
        u16,
        std::thread::JoinHandle<()>,
        std::sync::Arc<std::sync::Mutex<Vec<String>>>,
    ) {
        use std::io::{Read, Write};
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let bodies = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let recorded = bodies.clone();
        let handle = std::thread::spawn(move || {
            for (status, body, cost) in responses {
                let Ok((mut stream, _)) = listener.accept() else {
                    return;
                };
                let mut head = Vec::new();
                let mut byte = [0u8; 1];
                while stream.read(&mut byte).unwrap_or(0) == 1 {
                    head.push(byte[0]);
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
                let mut body_buf = vec![0u8; content_len];
                let _ = stream.read_exact(&mut body_buf);
                recorded
                    .lock()
                    .expect("request recorder")
                    .push(String::from_utf8_lossy(&body_buf).into_owned());
                let reason = match status {
                    200 => "OK",
                    429 => "Too Many Requests",
                    _ => "Error",
                };
                let cost_header = cost
                    .map(|c| format!("x-vibe-router-cost-micros: {c}\r\n"))
                    .unwrap_or_default();
                let response = format!(
                    "HTTP/1.1 {status} {reason}\r\nContent-Type: application/json\r\n{cost_header}Content-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
                let _ = stream.write_all(response.as_bytes());
                let _ = stream.flush();
            }
        });
        (port, handle, bodies)
    }

    fn event_recorder() -> (
        EventSink,
        std::rc::Rc<std::cell::RefCell<Vec<AgentEventKind>>>,
    ) {
        let events: std::rc::Rc<std::cell::RefCell<Vec<AgentEventKind>>> =
            std::rc::Rc::new(std::cell::RefCell::new(Vec::new()));
        let capture = events.clone();
        let sink: EventSink = Box::new(move |event, _session| {
            capture.borrow_mut().push(event.kind.clone());
        });
        (sink, events)
    }

    /// `(role, from, to, spent, cap, basis)` for every downgrade.
    fn budget_downgrade_events(
        events: &std::rc::Rc<std::cell::RefCell<Vec<AgentEventKind>>>,
    ) -> Vec<(String, String, String, u64, u64, String)> {
        events
            .borrow()
            .iter()
            .filter_map(|k| match k {
                AgentEventKind::BudgetDowngrade {
                    role,
                    from_model,
                    to_model,
                    spent_micros,
                    cap_micros,
                    basis,
                } => Some((
                    role.clone(),
                    from_model.clone(),
                    to_model.clone(),
                    *spent_micros,
                    *cap_micros,
                    basis.clone(),
                )),
                _ => None,
            })
            .collect()
    }

    /// A planner against the fake Router with a 1000 µ$ run-wide
    /// cap, for the ADR-064 downgrade tests.
    fn budget_config(root: &Path, port: u16) -> LivePlannerConfig {
        let mut config = LivePlannerConfig::default_for(root);
        config.router_host = "127.0.0.1".to_string();
        config.router_port = port;
        config.timeout_ms = 5_000;
        config.max_cost_micros = 1_000;
        config
    }

    #[test]
    fn local_target_routes_to_the_local_endpoint_with_the_inner_id() {
        // ADR-113: a `local:<model-id>` role target completes against
        // the accepted local endpoint, inner id on the wire; the
        // Router sees nothing.
        let root = temp_root("local-target-routing");
        let (router_port, router_server, router_bodies) = run_fake_router_costly(vec![]);
        let (local_port, local_server, local_bodies) =
            run_fake_router_costly(vec![(200, chat_body("local answer"), Some(0))]);
        let mut config = budget_config(&root, router_port);
        config.local_endpoint = Some(("127.0.0.1".to_string(), local_port));
        config
            .role_models
            .insert("chat".to_string(), "local:qwen3-1.7b".to_string());
        config
            .role_fallbacks
            .insert("chat".to_string(), vec!["cloud-free".to_string()]);
        let mut planner = LiveRouterPlanner::with_config(config);
        let session = Session::new();
        let answer = planner.complete("chat", "hello", &session).unwrap();
        assert_eq!(answer, "local answer");
        local_server.join().expect("fake local thread");
        router_server.join().expect("fake Router thread");
        assert_eq!(
            models_of(&local_bodies.lock().expect("local recorder")),
            vec!["qwen3-1.7b"],
            "inner id on the wire, prefix never sent"
        );
        assert!(
            router_bodies.lock().expect("router recorder").is_empty(),
            "the Router must see no call for a local target"
        );
        // Tier is stated from the local id, unknown size Weak, pin wins.
        assert_eq!(planner.role_tier("chat"), StrengthTier::Weak);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn local_target_without_accept_fails_closed_and_walks_the_chain() {
        // ADR-113: no accepted endpoint — the local candidate fails
        // closed (fallback-eligible) and the chain walks to the
        // Router model; the `local:` id is never sent to the Router.
        // With no fallback the error names the accept step.
        let root = temp_root("local-target-no-accept");
        let (router_port, router_server, router_bodies) =
            run_fake_router_costly(vec![(200, chat_body("cloud answer"), Some(0))]);
        let mut config = budget_config(&root, router_port);
        config
            .role_models
            .insert("chat".to_string(), "local:phi-4".to_string());
        config
            .role_fallbacks
            .insert("chat".to_string(), vec!["cloud-free".to_string()]);
        let mut planner = LiveRouterPlanner::with_config(config);
        let session = Session::new();
        // Unknown local size tiers Weak even before any call.
        assert_eq!(planner.role_tier("chat"), StrengthTier::Weak);
        let answer = planner.complete("chat", "hello", &session).unwrap();
        assert_eq!(answer, "cloud answer");
        router_server.join().expect("fake Router thread");
        assert_eq!(
            models_of(&router_bodies.lock().expect("router recorder")),
            vec!["cloud-free"],
            "only the Router fallback reaches the Router"
        );

        // No fallback: structured failure naming the accept command,
        // and no wire attempt was counted for the refused candidate.
        let (router_port, router_server, router_bodies) = run_fake_router_costly(vec![]);
        let mut config = budget_config(&root, router_port);
        config
            .role_models
            .insert("chat".to_string(), "local:qwen2.5-coder-32b".to_string());
        let mut planner = LiveRouterPlanner::with_config(config);
        assert_eq!(planner.role_tier("chat"), StrengthTier::Standard);
        let error = planner.complete("chat", "hello", &session).unwrap_err();
        assert!(
            error.to_string().contains("--accept-local"),
            "error names the accept step: {error}"
        );
        router_server.join().expect("fake Router thread");
        assert!(router_bodies.lock().expect("router recorder").is_empty());
        assert!(
            planner.prompt_usage().is_empty(),
            "a refused local candidate counts no call"
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn budget_downgrade_fires_at_80_percent_and_sticks_to_cheapest_priced_fallback() {
        // ADR-064: the first code call measures 800 of a 1000 cap;
        // the next code call already runs on the cheapest priced
        // fallback (not the last in the chain), stays there, and
        // debug downgrades at its own next call. Boss — priced,
        // with a cheaper fallback available — is never downgraded.
        let root = temp_root("budget-downgrade-priced");
        let ok = chat_body("done");
        let (port, server, bodies) = run_fake_router_costly(vec![
            (200, ok.clone(), Some(800)),
            (200, ok.clone(), Some(0)),
            (200, ok.clone(), Some(10)),
            (200, ok.clone(), Some(10)),
            (200, ok, Some(10)),
        ]);
        let mut config = budget_config(&root, port);
        config
            .role_models
            .insert("code".to_string(), "primary-model".to_string());
        config.role_fallbacks.insert(
            "code".to_string(),
            vec![
                "mid-model".to_string(),
                "cheap-model".to_string(),
                "last-model".to_string(),
            ],
        );
        config
            .role_models
            .insert("debug".to_string(), "debug-model".to_string());
        config
            .role_fallbacks
            .insert("debug".to_string(), vec!["debug-cheap".to_string()]);
        config
            .role_models
            .insert("boss".to_string(), "boss-model".to_string());
        config
            .role_fallbacks
            .insert("boss".to_string(), vec!["boss-cheap".to_string()]);
        for (model, price) in [
            ("primary-model", 500),
            ("mid-model", 300),
            ("cheap-model", 100),
            ("last-model", 200),
            ("debug-model", 500),
            ("debug-cheap", 50),
            ("boss-model", 900),
            ("boss-cheap", 10),
        ] {
            config.model_pricing_micros.insert(model.to_string(), price);
        }
        let (sink, events) = event_recorder();
        let mut planner = LiveRouterPlanner::with_config(config).with_event_sink(sink);
        let session = Session::new();
        for role in ["code", "boss", "code", "code", "debug"] {
            planner.complete(role, "do the thing", &session).unwrap();
        }
        server.join().expect("fake Router thread");
        let bodies = bodies.lock().expect("request recorder");
        assert_eq!(
            models_of(&bodies),
            vec![
                "primary-model",
                "boss-model",
                "cheap-model",
                "cheap-model",
                "debug-cheap"
            ],
            "code/debug downgrade and stick; boss unchanged: {bodies:?}"
        );
        assert_eq!(
            budget_downgrade_events(&events),
            vec![
                (
                    "code".to_string(),
                    "primary-model".to_string(),
                    "cheap-model".to_string(),
                    800,
                    1_000,
                    "pricing".to_string()
                ),
                (
                    "debug".to_string(),
                    "debug-model".to_string(),
                    "debug-cheap".to_string(),
                    820,
                    1_000,
                    "pricing".to_string()
                ),
            ],
            "one downgrade per code/debug role, none for boss"
        );
        assert_eq!(planner.active_model("code"), "cheap-model");
        assert!(planner.budget_downgraded_roles().contains("code"));
        assert!(planner.budget_downgraded_roles().contains("debug"));
        assert!(!planner.budget_downgraded_roles().contains("boss"));
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn budget_downgrade_unknown_pricing_takes_last_fallback_by_chain_order() {
        // ADR-064: spend seeded from a previous segment is measured
        // spend, so the first code call of the segment already
        // downgrades. With no pricing known anywhere, the last
        // fallback is taken and the event basis says the cheaper
        // claim is chain order, not proof.
        let root = temp_root("budget-downgrade-chain-order");
        let (port, server, bodies) =
            run_fake_router_costly(vec![(200, chat_body("done"), Some(10))]);
        let mut config = budget_config(&root, port);
        config.initial_cost_micros = 800;
        config
            .role_models
            .insert("code".to_string(), "primary-model".to_string());
        config.role_fallbacks.insert(
            "code".to_string(),
            vec!["first-fallback".to_string(), "last-fallback".to_string()],
        );
        let (sink, events) = event_recorder();
        let mut planner = LiveRouterPlanner::with_config(config).with_event_sink(sink);
        let session = Session::new();
        planner.complete("code", "do the thing", &session).unwrap();
        server.join().expect("fake Router thread");
        let bodies = bodies.lock().expect("request recorder");
        assert_eq!(models_of(&bodies), vec!["last-fallback"]);
        assert_eq!(
            budget_downgrade_events(&events),
            vec![(
                "code".to_string(),
                "primary-model".to_string(),
                "last-fallback".to_string(),
                800,
                1_000,
                "chain_order".to_string()
            )]
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn budget_downgrade_never_fires_on_unmeasured_or_zero_spend() {
        // ADR-064: calls that report no cost, then a measured 0,
        // keep the primary even with pricing known and a cheaper
        // fallback configured — the trigger is measured spend
        // reaching 80%, nothing else. At 799/1000 it still does not
        // fire; the call that measures the 800th µ$ is the last on
        // the primary. Spend already at the cap refuses exactly as
        // before, with no downgrade event.
        let root = temp_root("budget-downgrade-unmeasured");
        let ok = chat_body("done");
        let (port, server, bodies) = run_fake_router_costly(vec![
            (200, ok.clone(), None),
            (200, ok.clone(), Some(0)),
            (200, ok.clone(), Some(1)),
            (200, ok, Some(10)),
        ]);
        let mut config = budget_config(&root, port);
        config
            .role_models
            .insert("code".to_string(), "primary-model".to_string());
        config
            .role_fallbacks
            .insert("code".to_string(), vec!["cheap-model".to_string()]);
        config
            .model_pricing_micros
            .insert("primary-model".to_string(), 500);
        config
            .model_pricing_micros
            .insert("cheap-model".to_string(), 100);
        let (sink, events) = event_recorder();
        let mut planner = LiveRouterPlanner::with_config(config).with_event_sink(sink);
        let session = Session::new();
        planner.complete("code", "one", &session).unwrap();
        planner.complete("code", "two", &session).unwrap();
        assert_eq!(planner.total_cost_micros(), 0);
        planner.total_cost_micros = 799;
        planner.complete("code", "three", &session).unwrap();
        planner.complete("code", "four", &session).unwrap();
        server.join().expect("fake Router thread");
        let bodies = bodies.lock().expect("request recorder");
        assert_eq!(
            models_of(&bodies),
            vec![
                "primary-model",
                "primary-model",
                "primary-model",
                "cheap-model"
            ]
        );
        assert_eq!(budget_downgrade_events(&events).len(), 1);

        // At the cap: today's refusal, no downgrade, no call placed
        // (no Router is listening for this planner any more).
        let mut config = budget_config(&root, port);
        config.initial_cost_micros = 1_000;
        config
            .role_models
            .insert("code".to_string(), "primary-model".to_string());
        config
            .role_fallbacks
            .insert("code".to_string(), vec!["cheap-model".to_string()]);
        let (sink, events) = event_recorder();
        let mut planner = LiveRouterPlanner::with_config(config).with_event_sink(sink);
        match planner.complete("code", "do the thing", &session) {
            Err(EngineError::CostCapExceeded { role, spent, cap }) => {
                assert_eq!(role, None);
                assert_eq!((spent, cap), (1_000, 1_000));
            }
            other => panic!("expected CostCapExceeded, got {other:?}"),
        }
        assert!(budget_downgrade_events(&events).is_empty());
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn budget_downgrade_without_cheaper_or_any_fallback_is_unchanged() {
        // ADR-064: past the threshold, a role whose fallbacks are
        // not proven cheaper (one dearer, one unpriced — partial
        // knowledge) stays on its primary, and a role with no
        // fallback chain at all is untouched. No event either way.
        let root = temp_root("budget-downgrade-no-cheaper");
        let ok = chat_body("done");
        let (port, server, bodies) =
            run_fake_router_costly(vec![(200, ok.clone(), Some(10)), (200, ok, Some(10))]);
        let session = Session::new();

        let mut config = budget_config(&root, port);
        config.initial_cost_micros = 800;
        config
            .role_models
            .insert("code".to_string(), "primary-model".to_string());
        config.role_fallbacks.insert(
            "code".to_string(),
            vec!["dearer-model".to_string(), "mystery-model".to_string()],
        );
        config
            .model_pricing_micros
            .insert("primary-model".to_string(), 100);
        config
            .model_pricing_micros
            .insert("dearer-model".to_string(), 200);
        let (sink, events) = event_recorder();
        let mut planner = LiveRouterPlanner::with_config(config).with_event_sink(sink);
        planner.complete("code", "do the thing", &session).unwrap();
        assert!(budget_downgrade_events(&events).is_empty());
        assert_eq!(planner.active_model("code"), "primary-model");

        let mut config = budget_config(&root, port);
        config.initial_cost_micros = 800;
        config
            .role_models
            .insert("code".to_string(), "primary-model".to_string());
        let (sink, events) = event_recorder();
        let mut planner = LiveRouterPlanner::with_config(config).with_event_sink(sink);
        planner.complete("code", "do the thing", &session).unwrap();
        assert!(budget_downgrade_events(&events).is_empty());
        assert_eq!(planner.active_model("code"), "primary-model");

        server.join().expect("fake Router thread");
        let bodies = bodies.lock().expect("request recorder");
        assert_eq!(models_of(&bodies), vec!["primary-model", "primary-model"]);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn downgraded_model_transport_failure_walks_forward_never_back() {
        // ADR-064 sticky interaction: the downgraded model becomes
        // the candidate head; when it transport-fails, the existing
        // chain walks forward from its position (cover-model), never
        // back to the expensive primary — and the role does not
        // downgrade a second time this segment even though a
        // cheaper-than-cover candidate remains after cover.
        let root = temp_root("budget-downgrade-transport");
        let (port, server, bodies) = run_fake_router_costly(vec![
            (
                429,
                r#"{"error":{"message":"rate limited"}}"#.to_string(),
                None,
            ),
            (200, chat_body("done"), Some(10)),
            (200, chat_body("done"), Some(10)),
        ]);
        let mut config = budget_config(&root, port);
        config.initial_cost_micros = 800;
        config
            .role_models
            .insert("code".to_string(), "primary-model".to_string());
        config.role_fallbacks.insert(
            "code".to_string(),
            vec![
                "cheap-model".to_string(),
                "cover-model".to_string(),
                "tiny-model".to_string(),
            ],
        );
        for (model, price) in [
            ("primary-model", 500),
            ("cheap-model", 100),
            ("cover-model", 300),
            ("tiny-model", 150),
        ] {
            config.model_pricing_micros.insert(model.to_string(), price);
        }
        let (sink, events) = event_recorder();
        let mut planner = LiveRouterPlanner::with_config(config).with_event_sink(sink);
        let session = Session::new();
        planner.complete("code", "one", &session).unwrap();
        planner.complete("code", "two", &session).unwrap();
        server.join().expect("fake Router thread");
        let bodies = bodies.lock().expect("request recorder");
        assert_eq!(
            models_of(&bodies),
            vec!["cheap-model", "cover-model", "cover-model"]
        );
        assert_eq!(budget_downgrade_events(&events).len(), 1);
        assert!(
            events.borrow().iter().any(|k| matches!(
                k,
                AgentEventKind::FallbackUsed {
                    role,
                    failed_model,
                    next_model,
                    ..
                } if role == "code" && failed_model == "cheap-model" && next_model == "cover-model"
            )),
            "transport fallback from the downgraded head: {:?}",
            events.borrow()
        );
        assert_eq!(planner.active_model("code"), "cover-model");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn complete_falls_back_on_null_content_and_stays_on_the_fallback() {
        // Resume-run shape (run-39b56d52e3eb43b0, step 6, 2026-12-10):
        // minimax timed out, Super VL answered with protocol-level
        // null content, and the run aborted because the classifier did
        // not match it (ADR-032). The null error is retryable, so the
        // primary is tried twice (the transparent same-model retry),
        // then the chain walks to the fallback.
        let root = temp_root("fallback-null-content");
        let null_body = r#"{"choices":[{"message":{"content":null,"role":"assistant"},"finish_reason":"length"}],"model":"primary-model"}"#;
        let patch_body = r#"{"choices":[{"message":{"content":"{\"patches\":[],\"done\":true}"}}],"model":"fallback-model"}"#;
        let (port, server) =
            run_fake_router(vec![(200, null_body), (200, null_body), (200, patch_body)]);
        let mut config = LivePlannerConfig::default_for(&root);
        config.router_host = "127.0.0.1".to_string();
        config.router_port = port;
        config.timeout_ms = 5_000;
        config
            .role_models
            .insert("code".to_string(), "primary-model".to_string());
        config
            .role_fallbacks
            .insert("code".to_string(), vec!["fallback-model".to_string()]);
        let events: std::rc::Rc<std::cell::RefCell<Vec<AgentEventKind>>> =
            std::rc::Rc::new(std::cell::RefCell::new(Vec::new()));
        let capture = events.clone();
        let mut planner = LiveRouterPlanner::with_config(config).with_event_sink(Box::new(
            move |event, _session| {
                capture.borrow_mut().push(event.kind.clone());
            },
        ));
        let session = Session::new();
        let answer = planner
            .complete("code", "do the thing", &session)
            .expect("the fallback model answers");
        assert_eq!(answer, r#"{"patches":[],"done":true}"#);
        server.join().expect("fake Router thread");
        // The switch was announced, and the run stays on the fallback.
        let kinds = events.borrow();
        assert!(
            kinds.iter().any(|k| matches!(
                k,
                AgentEventKind::FallbackUsed {
                    role,
                    failed_model,
                    next_model,
                    ..
                } if role == "code" && failed_model == "primary-model" && next_model == "fallback-model"
            )),
            "events: {kinds:?}"
        );
        assert_eq!(planner.active_model("code"), "fallback-model");
        assert_eq!(
            planner.models_used().get("code").map(|s| s.as_str()),
            Some("fallback-model")
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn complete_fails_closed_when_every_candidate_returns_null_content() {
        // Null on the primary (tried twice: the transparent same-model
        // retry) and null on the fallback (also twice): the chain is
        // exhausted, so the run aborts — but honestly, naming every
        // model tried and the condition.
        let root = temp_root("fallback-null-exhausted");
        let null_body = r#"{"choices":[{"message":{"content":null,"role":"assistant"},"finish_reason":"length"}],"model":"m"}"#;
        let (port, server) = run_fake_router(vec![
            (200, null_body),
            (200, null_body),
            (200, null_body),
            (200, null_body),
        ]);
        let mut config = LivePlannerConfig::default_for(&root);
        config.router_host = "127.0.0.1".to_string();
        config.router_port = port;
        config.timeout_ms = 5_000;
        config
            .role_models
            .insert("code".to_string(), "primary-model".to_string());
        config
            .role_fallbacks
            .insert("code".to_string(), vec!["fallback-model".to_string()]);
        let mut planner = LiveRouterPlanner::with_config(config);
        let session = Session::new();
        match planner.complete("code", "do the thing", &session) {
            Err(e @ EngineError::UpstreamUnavailable(_)) => {
                // ADR-061: null content on every candidate is the
                // upstream being unavailable, typed — the message
                // shape is unchanged.
                assert_eq!(e.stop_reason(), (StopReason::UpstreamUnavailable, None));
                let msg = e.to_string();
                assert!(msg.contains("primary-model"), "message: {msg}");
                assert!(msg.contains("fallback-model"), "message: {msg}");
                assert!(msg.contains("no assistant content"), "message: {msg}");
            }
            other => panic!("expected UpstreamUnavailable, got {other:?}"),
        }
        server.join().expect("fake Router thread");
        let _ = std::fs::remove_dir_all(&root);
    }

    /// Trial shape (run-6e73e1896c45e72a, 2026-12-09): the patches array
    /// never closes — the `]` before `"done"` is missing. The patch
    /// content is right; the envelope is not.
    const MALFORMED_MISSING_BRACKET: &str = r#"{"patches":[{"file":"src/lib.rs","target_hash":"F9AA","replacement":"pub fn greet(name: &str) -> String {\n    format!(\"Hello, {}!\", name)\n}"},"done":false,"abort":null}"#;

    #[test]
    fn parse_failure_kind_classifies_the_trial_shapes() {
        // No JSON at all.
        assert_eq!(
            parse_failure_kind("hello, no JSON here"),
            "no JSON object found in the reply"
        );
        // Trial cases 1/2: the patches array never closes.
        assert_eq!(
            parse_failure_kind(MALFORMED_MISSING_BRACKET),
            "unbalanced braces/brackets in the JSON"
        );
        // Trial case 3: `done`/`abort` nested inside the array, the
        // outer object never closed — also unbalanced.
        assert_eq!(
            parse_failure_kind(
                r#"{"patches":[{"file":"a.rs","target_hash":"2523","replacement":"x"},{"done":false,"abort":null}]"#
            ),
            "unbalanced braces/brackets in the JSON"
        );
        // Balanced but still not JSON (a value is missing).
        assert_eq!(
            parse_failure_kind(r#"{"a": }"#),
            "the reply is not valid JSON (check quotes, commas and escaping)"
        );
    }

    /// Like `run_fake_router`, but records every request body so a test
    /// can prove what the planner actually sent (e.g. that a repair
    /// re-prompt carried the raw output), and takes runtime-built
    /// bodies. Returns the port, the server thread, and the recorder.
    fn run_fake_router_capturing(
        responses: Vec<(u16, String)>,
    ) -> (
        u16,
        std::thread::JoinHandle<()>,
        std::sync::Arc<std::sync::Mutex<Vec<String>>>,
    ) {
        use std::io::{Read, Write};
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let bodies = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let recorded = bodies.clone();
        let handle = std::thread::spawn(move || {
            for (status, body) in responses {
                let Ok((mut stream, _)) = listener.accept() else {
                    return;
                };
                let mut head = Vec::new();
                let mut byte = [0u8; 1];
                while stream.read(&mut byte).unwrap_or(0) == 1 {
                    head.push(byte[0]);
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
                let mut body_buf = vec![0u8; content_len];
                let _ = stream.read_exact(&mut body_buf);
                recorded
                    .lock()
                    .expect("request recorder")
                    .push(String::from_utf8_lossy(&body_buf).into_owned());
                let reason = match status {
                    200 => "OK",
                    429 => "Too Many Requests",
                    _ => "Error",
                };
                let response = format!(
                    "HTTP/1.1 {status} {reason}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
                let _ = stream.write_all(response.as_bytes());
                let _ = stream.flush();
            }
        });
        (port, handle, bodies)
    }

    /// Like `run_fake_router_capturing`, but each scripted response is
    /// delayed by the given milliseconds before it is sent, and each
    /// connection is handled on its own thread — a client that times
    /// out and retries must not queue behind the slow response it
    /// abandoned (ADR-065 slow-server tests). Script order is accept
    /// order.
    fn run_fake_router_delayed(
        responses: Vec<(u16, String, u64)>,
    ) -> (
        u16,
        std::thread::JoinHandle<()>,
        std::sync::Arc<std::sync::Mutex<Vec<String>>>,
    ) {
        use std::io::{Read, Write};
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let bodies = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let recorded = bodies.clone();
        let handle = std::thread::spawn(move || {
            for (status, body, delay_ms) in responses {
                let Ok((mut stream, _)) = listener.accept() else {
                    return;
                };
                let recorded = recorded.clone();
                std::thread::spawn(move || {
                    let mut head = Vec::new();
                    let mut byte = [0u8; 1];
                    while stream.read(&mut byte).unwrap_or(0) == 1 {
                        head.push(byte[0]);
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
                    let mut body_buf = vec![0u8; content_len];
                    let _ = stream.read_exact(&mut body_buf);
                    recorded
                        .lock()
                        .expect("request recorder")
                        .push(String::from_utf8_lossy(&body_buf).into_owned());
                    if delay_ms > 0 {
                        std::thread::sleep(std::time::Duration::from_millis(delay_ms));
                    }
                    let reason = match status {
                        200 => "OK",
                        429 => "Too Many Requests",
                        _ => "Error",
                    };
                    let response = format!(
                        "HTTP/1.1 {status} {reason}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                        body.len()
                    );
                    let _ = stream.write_all(response.as_bytes());
                    let _ = stream.flush();
                });
            }
        });
        (port, handle, bodies)
    }

    /// One fake chat-completion body carrying `content` as the model's
    /// message text.
    fn chat_body(content: &str) -> String {
        serde_json::json!({
            "choices": [{"message": {"content": content}}],
            "model": "m"
        })
        .to_string()
    }

    /// A planner pointed at the fake Router on `port`, with the code
    /// and debug roles mapped so no assignment fetch is attempted, and
    /// an event recorder attached. Returns the planner and the recorded kinds.
    fn repair_planner(
        root: &Path,
        port: u16,
    ) -> (
        LiveRouterPlanner,
        std::rc::Rc<std::cell::RefCell<Vec<AgentEventKind>>>,
    ) {
        let mut config = LivePlannerConfig::default_for(root);
        config.router_host = "127.0.0.1".to_string();
        config.router_port = port;
        config.timeout_ms = 5_000;
        config
            .role_models
            .insert("code".to_string(), "code-model".to_string());
        config
            .role_models
            .insert("debug".to_string(), "debug-model".to_string());
        let events: std::rc::Rc<std::cell::RefCell<Vec<AgentEventKind>>> =
            std::rc::Rc::new(std::cell::RefCell::new(Vec::new()));
        let capture = events.clone();
        let planner = LiveRouterPlanner::with_config(config).with_event_sink(Box::new(
            move |event, _session| {
                capture.borrow_mut().push(event.kind.clone());
            },
        ));
        (planner, events)
    }

    fn json_repair_events(
        events: &std::rc::Rc<std::cell::RefCell<Vec<AgentEventKind>>>,
    ) -> Vec<(String, u32, bool, String)> {
        events
            .borrow()
            .iter()
            .filter_map(|k| match k {
                AgentEventKind::JsonRepair {
                    role,
                    attempt,
                    succeeded,
                    detail,
                } => Some((role.clone(), *attempt, *succeeded, detail.clone())),
                _ => None,
            })
            .collect()
    }

    fn truncation_recovery_events(
        events: &std::rc::Rc<std::cell::RefCell<Vec<AgentEventKind>>>,
    ) -> Vec<(String, u32, bool, String)> {
        events
            .borrow()
            .iter()
            .filter_map(|k| match k {
                AgentEventKind::TruncationRecovery {
                    role,
                    attempt,
                    succeeded,
                    detail,
                } => Some((role.clone(), *attempt, *succeeded, detail.clone())),
                _ => None,
            })
            .collect()
    }

    /// The wordfreq trial shape (2026-12-16): one giant patch whose
    /// replacement runs past the output limit, so the reply ends
    /// inside the replacement string and the JSON never closes.
    fn giant_truncated_patch() -> String {
        format!(
            r#"{{"patches":[{{"file":"src/count.rs","target_hash":"ABCD","replacement":"{}"#,
            "pub fn count() {}\\n".repeat(300)
        )
    }

    #[test]
    fn json_repair_recovers_a_missing_bracket() {
        let root = temp_root("json-repair-ok");
        let (port, server, bodies) = run_fake_router_capturing(vec![
            (200, chat_body(MALFORMED_MISSING_BRACKET)),
            (200, chat_body(r#"{"done":true}"#)),
        ]);
        let (mut planner, events) = repair_planner(&root, port);
        let session = Session::new();
        let value = planner
            .complete_json(
                "code",
                "do the thing",
                CODE_PATCH_SCHEMA,
                &session,
                EnvelopeKind::CodePatch,
            )
            .expect("the repair output parses");
        assert_eq!(value.get("done").and_then(Value::as_bool), Some(true));
        server.join().expect("fake Router thread");
        // Exactly two completions: the first call and the one repair.
        let bodies = bodies.lock().expect("request recorder");
        assert_eq!(bodies.len(), 2, "bodies: {bodies:?}");
        // The second request is the repair re-prompt: it carries the
        // raw output and asks for the corrected JSON only.
        assert!(
            bodies[1].contains("corrected"),
            "repair prompt: {}",
            bodies[1]
        );
        assert!(
            bodies[1].contains("F9AA"),
            "repair prompt must carry the raw output: {}",
            bodies[1]
        );
        // ADR-054: the repair prompt repeats the original prompt
        // above its FOLLOW-UP section — completions are
        // stateless, so the model fixing the JSON still sees the
        // task the JSON was for.
        assert!(
            bodies[1].contains("do the thing"),
            "repair prompt must carry the original prompt: {}",
            bodies[1]
        );
        assert!(
            bodies[1].contains("FOLLOW-UP"),
            "repair prompt must delimit the follow-up: {}",
            bodies[1]
        );
        let repairs = json_repair_events(&events);
        assert_eq!(repairs.len(), 1, "events: {:?}", events.borrow());
        assert_eq!(repairs[0].0, "code");
        assert_eq!(repairs[0].1, 1);
        assert!(repairs[0].2);
        assert!(
            repairs[0].3.contains("unbalanced"),
            "detail: {}",
            repairs[0].3
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn effective_max_tokens_resolves_per_call_then_role_then_default() {
        let root = temp_root("max-tokens-precedence");
        // Nothing set: the role-sized default (ADR-109).
        let config = LivePlannerConfig::default_for(&root);
        let planner = LiveRouterPlanner::with_config(config);
        assert_eq!(planner.effective_max_tokens("code"), 8_192);
        assert_eq!(planner.effective_max_tokens("boss"), 8_192);
        assert_eq!(planner.effective_max_tokens("judge"), 2_048);
        // A role's own map value wins over the default, for that role
        // only; other roles still get the default.
        let mut config = LivePlannerConfig::default_for(&root);
        config.role_max_tokens.insert("code".to_string(), 8192);
        let planner = LiveRouterPlanner::with_config(config);
        assert_eq!(planner.effective_max_tokens("code"), 8192);
        assert_eq!(planner.effective_max_tokens("debug"), 8_192);
        // The per-call override wins over the role's value.
        let mut config = LivePlannerConfig::default_for(&root);
        config.max_tokens = Some(4096);
        config.role_max_tokens.insert("code".to_string(), 8192);
        let planner = LiveRouterPlanner::with_config(config);
        assert_eq!(planner.effective_max_tokens("code"), 4096);
        assert_eq!(planner.effective_max_tokens("debug"), 4096);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn ask_streaming_streams_sse_states_json_fallback_and_never_retries_partial() {
        // ADR-116: SSE deltas reach the sink in order and the
        // delivery says streamed; a provider answering JSON
        // anyway yields zero sink calls and a stated
        // synchronous fallback; a stream dying after partial
        // deltas fails stated with no retry/fallback attempt.
        use std::io::{Read, Write};
        let root = temp_root("ask-streaming");
        let sse_body = "data: {\"choices\":[{\"delta\":{\"content\":\"Hel\"}}]}\n\ndata: {\"choices\":[{\"delta\":{\"content\":\"lo\"}}]}\n\ndata: [DONE]\n\n";
        let json_body = r#"{"model":"m","choices":[{"message":{"content":"whole"}}]}"#;
        let partial_body = "data: {\"choices\":[{\"delta\":{\"content\":\"part\"}}]}\n\ndata: {\"error\":{\"message\":\"boom\"}}\n\n";
        let responses = vec![
            format!(
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{sse_body}",
                sse_body.len()
            ),
            format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{json_body}",
                json_body.len()
            ),
            format!(
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{partial_body}",
                partial_body.len()
            ),
        ];
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let server = std::thread::spawn(move || {
            for response in responses {
                let Ok((mut stream, _)) = listener.accept() else {
                    return;
                };
                let mut head = Vec::new();
                let mut byte = [0u8; 1];
                while stream.read(&mut byte).unwrap_or(0) == 1 {
                    head.push(byte[0]);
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
                let mut body_buf = vec![0u8; content_len];
                let _ = stream.read_exact(&mut body_buf);
                let _ = stream.write_all(response.as_bytes());
            }
        });
        let mut config = LivePlannerConfig::default_for(&root);
        config.router_host = "127.0.0.1".to_string();
        config.router_port = port;
        config.timeout_ms = 5_000;
        config
            .role_models
            .insert("chat".to_string(), "chat-model".to_string());
        config
            .role_fallbacks
            .insert("chat".to_string(), vec!["fallback-model".to_string()]);
        let mut planner = LiveRouterPlanner::with_config(config);
        let session = Session::new();

        let mut deltas: Vec<String> = Vec::new();
        let outcome = planner
            .ask_streaming("hi", &session, &mut |d| deltas.push(d.to_string()))
            .unwrap();
        assert_eq!(deltas, vec!["Hel".to_string(), "lo".to_string()]);
        assert_eq!(outcome.text, "Hello");
        assert_eq!(outcome.delivery, ChatDelivery::Streamed { chunks: 2 });

        let mut deltas: Vec<String> = Vec::new();
        let outcome = planner
            .ask_streaming("hi", &session, &mut |d| deltas.push(d.to_string()))
            .unwrap();
        assert!(deltas.is_empty(), "synchronous answer must not drip-feed");
        assert_eq!(outcome.text, "whole");
        assert!(
            matches!(&outcome.delivery, ChatDelivery::Synchronous { reason } if reason.contains("application/json")),
            "{:?}",
            outcome.delivery
        );

        let mut deltas: Vec<String> = Vec::new();
        let error = planner
            .ask_streaming("hi", &session, &mut |d| deltas.push(d.to_string()))
            .unwrap_err();
        assert_eq!(deltas, vec!["part".to_string()]);
        assert!(
            error
                .to_string()
                .contains("stream interrupted after 1 chunk(s)"),
            "{error}"
        );
        // Exactly three requests: the partial failure spent no
        // retry and no fallback.
        server.join().expect("fake Router thread");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn ranked_relevance_prefers_definitions_over_imports_and_headers() {
        // Wave-23 dogfood shape: imports/header match task
        // words ("agent", "eval") and sit first in the file;
        // the definition being edited must rank first.
        let content = "//! Agent eval commands header.\nuse va_core::agent_roles::{\n    load_agent_roles,\n};\nfn unrelated_helper() {\n    let x = 1;\n}\nfn run_eval_command() {\n    let y = 2;\n}\nfn print_preview() {\n    let z = 3;\n}\n";
        let ranked = ranked_task_relevant_blocks(
            content,
            "Add an eval --list flag to the va-agent CLI: print fixture names",
        );
        let blocks = segment_blocks(content);
        let first = blocks.iter().find(|b| b.hash == ranked[0]).unwrap();
        assert!(
            first.signature.contains("run_eval_command"),
            "first ranked: {}",
            first.signature
        );
    }

    #[test]
    fn ranked_relevance_verbatim_identifier_outranks_incidental_definitions() {
        // Wave-30 dogfood: a task mentioning `RunsCommand`
        // verbatim also token-matches incidental definitions
        // (`plain`, `agent_error`); their defining boost
        // outranked the dispatch usage sites and the slice
        // stopped mid-chain. Verbatim-mentioned identifiers
        // and their usage sites rank above token-only ones.
        let mut content = String::from(
            "pub fn plain() -> u64 {\n    0\n}\npub fn agent_error() -> u64 {\n    0\n}\npub enum RunsCommand {\n    Show,\n}\npub enum AgentCommand {\n    Runs,\n}\npub fn route() -> u64 {\n    if let Some(RunsCommand::Show) = action {\n        return 1;\n    }\n    0\n}\n",
        );
        // A verbatim identifier used everywhere discriminates
        // nothing: its usage sites must not flood the ranking
        // ahead of the rare identifier's chain.
        for n in 0..10 {
            content.push_str(&format!(
                "pub fn arm_{n}() -> u64 {{\n    match cmd {{ AgentCommand::Runs => {n}, _ => 0 }}\n}}\n"
            ));
        }
        let ranked = ranked_task_relevant_blocks(
            &content,
            "Add a runs count subcommand to va-agent: new RunsCommand variant \
             in the AgentCommand::Runs arm, matching how the plain runs \
             listing counts entries",
        );
        let blocks = segment_blocks(&content);
        let signatures: Vec<&str> = ranked
            .iter()
            .filter_map(|hash| blocks.iter().find(|b| b.hash == *hash))
            .map(|b| b.signature.as_str())
            .collect();
        let usage_at = signatures
            .iter()
            .position(|sig| sig.contains("fn route"))
            .expect("usage site ranked");
        let plain_at = signatures
            .iter()
            .position(|sig| sig.contains("fn plain"))
            .expect("incidental definition ranked");
        assert!(
            usage_at < plain_at,
            "usage site must outrank incidental definition: {signatures:?}"
        );
        assert!(
            usage_at <= 2,
            "rare usage site must stay at the top despite the common              verbatim identifier's arms: {signatures:?}"
        );
    }

    #[test]
    fn ranked_relevance_line_range_hint_boosts_named_blocks() {
        // Wave-29 dogfood: an explicit "lines N-M" hint in the
        // task became task words matching no signature, so the
        // named dispatch chain never entered the slice. The
        // hint now boosts the blocks it overlaps; a bare
        // number span without "line" boosts nothing.
        let mut content = String::new();
        for n in 0..10 {
            content.push_str(&format!("pub fn filler_{n}() -> u64 {{\n    {n}\n}}\n\n"));
        }
        // The chain head lands on line 41.
        content.push_str("pub fn route_action() -> u64 {\n    // chain_marker\n    0\n}\n");
        let ranked = ranked_task_relevant_blocks(
            &content,
            "Wire the new case into the chain at lines 41-44",
        );
        let blocks = segment_blocks(&content);
        let first = blocks.iter().find(|b| b.hash == ranked[0]).unwrap();
        assert!(
            first.signature.contains("route_action"),
            "first ranked: {}",
            first.signature
        );
        let unhinted = ranked_task_relevant_blocks(&content, "Wire the new case in 41-44");
        assert!(
            !unhinted.contains(&first.hash),
            "bare span must not boost: {unhinted:?}"
        );
    }

    #[test]
    fn effort_defaults_are_role_sized_and_explicit_wins() {
        let root = temp_root("effort-defaults");
        let planner = LiveRouterPlanner::with_config(LivePlannerConfig::default_for(&root));
        assert_eq!(planner.effort_for("boss"), ReasoningEffort::Low);
        assert_eq!(planner.effort_for("code"), ReasoningEffort::Low);
        assert_eq!(planner.effort_for("debug"), ReasoningEffort::Low);
        assert_eq!(planner.effort_for("judge"), ReasoningEffort::Low);
        let mut config = LivePlannerConfig::default_for(&root);
        config
            .role_effort
            .insert("code".to_string(), ReasoningEffort::High);
        let planner = LiveRouterPlanner::with_config(config);
        assert_eq!(planner.effort_for("code"), ReasoningEffort::High);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn configured_call_timeout_ms_resolves_override_then_role_then_default() {
        let root = temp_root("call-timeout-precedence");
        // Nothing set: the unchanged 180 s default (ADR-065).
        let config = LivePlannerConfig::default_for(&root);
        assert_eq!(config.timeout_ms, 180_000);
        assert_eq!(config.call_timeout_ms, None);
        let planner = LiveRouterPlanner::with_config(config);
        assert_eq!(planner.configured_call_timeout_ms("code"), 180_000);
        // A role's own map value wins over the default, for that role
        // only; other roles still get the default.
        let mut config = LivePlannerConfig::default_for(&root);
        config
            .role_call_timeout_ms
            .insert("code".to_string(), 60_000);
        let planner = LiveRouterPlanner::with_config(config);
        assert_eq!(planner.configured_call_timeout_ms("code"), 60_000);
        assert_eq!(planner.configured_call_timeout_ms("debug"), 180_000);
        // The run-wide per-call override wins over the role's value,
        // for every role.
        let mut config = LivePlannerConfig::default_for(&root);
        config.call_timeout_ms = Some(30_000);
        config
            .role_call_timeout_ms
            .insert("code".to_string(), 60_000);
        let planner = LiveRouterPlanner::with_config(config);
        assert_eq!(planner.configured_call_timeout_ms("code"), 30_000);
        assert_eq!(planner.configured_call_timeout_ms("debug"), 30_000);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn adaptive_call_timeout_stretches_only_for_observed_slow_models() {
        // ADR-108 bounds: unobserved / fast models untouched.
        assert_eq!(adaptive_call_timeout_ms(180_000, None, false), 180_000);
        assert_eq!(
            adaptive_call_timeout_ms(180_000, Some(20_000), false),
            180_000
        );
        // Observed at the old ceiling: 180k*3/2+30k = 300k.
        assert_eq!(
            adaptive_call_timeout_ms(180_000, Some(180_000), false),
            300_000
        );
        // Observed 120 s (dogfood band): 120k*3/2+30k = 210k.
        assert_eq!(
            adaptive_call_timeout_ms(180_000, Some(120_000), false),
            210_000
        );
        // Cap is the ADR-065 validation ceiling, never beyond.
        assert_eq!(
            adaptive_call_timeout_ms(180_000, Some(590_000), false),
            va_core::router_client::MAX_CALL_TIMEOUT_MS
        );
        // Explicit operator timeout is never stretched.
        assert_eq!(
            adaptive_call_timeout_ms(60_000, Some(180_000), true),
            60_000
        );
        // Retry skip: only observed-slow timeouts.
        assert!(!slow_model_timeout_skips_retry(None));
        assert!(!slow_model_timeout_skips_retry(Some(30_000)));
        assert!(slow_model_timeout_skips_retry(Some(60_000)));
        assert!(slow_model_timeout_skips_retry(Some(180_000)));
    }

    #[test]
    fn deadline_clamped_timeout_ms_computation() {
        // No deadline: the configured timeout stands.
        assert_eq!(deadline_clamped_timeout_ms(180_000, None), Some(180_000));
        // Ample time: a first attempt gets its full configured timeout.
        assert_eq!(
            deadline_clamped_timeout_ms(180_000, Some(900_000)),
            Some(180_000)
        );
        assert_eq!(
            deadline_clamped_timeout_ms(60_000, Some(65_000)),
            Some(60_000),
            "remaining == configured + reserve is exactly ample"
        );
        // Tight: clamped to remaining minus the 5 s finalization reserve.
        assert_eq!(
            deadline_clamped_timeout_ms(60_000, Some(64_999)),
            Some(59_999)
        );
        assert_eq!(
            deadline_clamped_timeout_ms(60_000, Some(30_000)),
            Some(25_000)
        );
        assert_eq!(deadline_clamped_timeout_ms(60_000, Some(5_001)), Some(1));
        // Only the reserve (or less) left: the attempt must not start.
        assert_eq!(deadline_clamped_timeout_ms(60_000, Some(5_000)), None);
        assert_eq!(deadline_clamped_timeout_ms(60_000, Some(1)), None);
        assert_eq!(deadline_clamped_timeout_ms(60_000, Some(0)), None);
    }

    #[test]
    fn attempt_timeout_ms_clamps_to_the_deadline_and_refuses_inside_the_reserve() {
        let root = temp_root("attempt-timeout");
        let mut config = LivePlannerConfig::default_for(&root);
        config
            .role_call_timeout_ms
            .insert("code".to_string(), 60_000);
        let mut planner = LiveRouterPlanner::with_config(config);
        // No deadline: full configured timeout.
        assert_eq!(
            planner
                .attempt_timeout_ms("code", "unobserved-model")
                .unwrap(),
            60_000
        );
        // Ample deadline: still the full configured timeout.
        planner.set_deadline(Some(
            std::time::Instant::now() + std::time::Duration::from_secs(3600),
        ));
        assert_eq!(
            planner
                .attempt_timeout_ms("code", "unobserved-model")
                .unwrap(),
            60_000
        );
        // 30 s left against a 60 s configured timeout: clamped to
        // ~25 s (30 s minus the 5 s reserve). (Starting a *new*
        // completion here would trip the ADR-036 reserve; this is the
        // continuation-attempt computation inside one completion.)
        planner.set_deadline(Some(
            std::time::Instant::now() + std::time::Duration::from_secs(30),
        ));
        let clamped = planner
            .attempt_timeout_ms("code", "unobserved-model")
            .unwrap();
        assert!(
            (24_000..=25_000).contains(&clamped),
            "clamped attempt timeout: {clamped}"
        );
        // Inside the reserve: no attempt, deadline error naming the
        // remaining milliseconds.
        planner.set_deadline(Some(
            std::time::Instant::now() + std::time::Duration::from_secs(4),
        ));
        match planner.attempt_timeout_ms("code", "unobserved-model") {
            Err(EngineError::DeadlineReserve { remaining_ms, .. }) => {
                assert!(remaining_ms > 0 && remaining_ms <= 4_000, "{remaining_ms}");
            }
            other => panic!("expected DeadlineReserve, got {other:?}"),
        }
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn deadline_reserve_uses_the_roles_configured_timeout() {
        // ADR-036 gate, ADR-065 timeout: with 90 s left, a role
        // configured for 60 s calls may start new work, while a role
        // on the 180 s default may not.
        let root = temp_root("reserve-per-role");
        let mut config = LivePlannerConfig::default_for(&root);
        config
            .role_call_timeout_ms
            .insert("code".to_string(), 60_000);
        let mut planner = LiveRouterPlanner::with_config(config);
        planner.set_deadline(Some(
            std::time::Instant::now() + std::time::Duration::from_secs(90),
        ));
        assert!(planner.check_deadline_reserve("code").is_ok());
        assert!(matches!(
            planner.check_deadline_reserve("debug"),
            Err(EngineError::DeadlineReserve { .. })
        ));
        // The run-wide override re-gates every role.
        let mut config = LivePlannerConfig::default_for(&root);
        config.call_timeout_ms = Some(120_000);
        config
            .role_call_timeout_ms
            .insert("code".to_string(), 60_000);
        let mut planner = LiveRouterPlanner::with_config(config);
        planner.set_deadline(Some(
            std::time::Instant::now() + std::time::Duration::from_secs(90),
        ));
        assert!(matches!(
            planner.check_deadline_reserve("code"),
            Err(EngineError::DeadlineReserve { .. })
        ));
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn slow_primary_honours_the_configured_call_timeout_and_falls_back() {
        // ADR-065: a short configured timeout aborts a hung primary
        // in well under the 180 s default, and the fallback answers.
        // (ADR-091: the hung primary is not retried — the fallback
        // is tried straight away, so the script is primary, fallback.) Small values are set directly on
        // the planner config, below the 10 s floor the agent surfaces
        // validate — the planner trusts its config (see the field
        // docs), which is what makes this testable in milliseconds.
        // Both layers are exercised: the role-map value, and the
        // run-wide override winning over a long role value.
        for (role_timeout, override_timeout) in [(Some(250), None), (Some(60_000), Some(250))] {
            let root = temp_root("call-timeout-slow");
            let (port, server, bodies) = run_fake_router_delayed(vec![
                (200, chat_body("too late"), 3_000),
                (200, chat_body("fallback answer"), 0),
            ]);
            let mut config = LivePlannerConfig::default_for(&root);
            config.router_host = "127.0.0.1".to_string();
            config.router_port = port;
            // The default layer stays 180 s: only the configured
            // value can explain a sub-second abort.
            assert_eq!(config.timeout_ms, 180_000);
            config
                .role_models
                .insert("code".to_string(), "primary-model".to_string());
            config
                .role_fallbacks
                .insert("code".to_string(), vec!["fallback-model".to_string()]);
            if let Some(n) = role_timeout {
                config.role_call_timeout_ms.insert("code".to_string(), n);
            }
            config.call_timeout_ms = override_timeout;
            let mut planner = LiveRouterPlanner::with_config(config);
            let session = Session::new();
            let started = std::time::Instant::now();
            let answer = planner
                .complete("code", "do the thing", &session)
                .expect("the fallback answers after the primary times out");
            let elapsed = started.elapsed();
            assert_eq!(answer, "fallback answer");
            assert!(
                elapsed < std::time::Duration::from_secs(2),
                "one 250 ms timeout + a fast fallback, not the 180 s default: {elapsed:?}"
            );
            server.join().expect("fake Router thread");
            let bodies = bodies.lock().expect("request recorder");
            assert_eq!(
                models_of(&bodies),
                vec!["primary-model", "fallback-model"],
                "hung primary straight to fallback (ADR-091): {bodies:?}"
            );
            let _ = std::fs::remove_dir_all(&root);
        }
    }

    #[test]
    fn deadline_clamp_lets_a_fallback_answer_inside_the_time_left() {
        // ADR-065 salvage: configured timeout 6 s (set directly, as
        // above), deadline 6.6 s out. The first attempt is clamped to
        // ~1.6 s (6.6 - 5 reserve) and the primary answers 503 after
        // 1.2 s; the retry and the fallback then start with ~5.4 s
        // left — less than one configured timeout, where the old
        // in-loop ADR-036 reserve refused them outright — clamped to
        // ~0.4 s, inside which the fast fallback answers.
        let root = temp_root("deadline-clamp-salvage");
        let (port, server, bodies) = run_fake_router_delayed(vec![
            (
                503,
                r#"{"error":{"message":"overloaded"}}"#.to_string(),
                1_200,
            ),
            (503, r#"{"error":{"message":"overloaded"}}"#.to_string(), 0),
            (200, chat_body("fallback answer"), 100),
        ]);
        let mut config = LivePlannerConfig::default_for(&root);
        config.router_host = "127.0.0.1".to_string();
        config.router_port = port;
        config
            .role_models
            .insert("code".to_string(), "primary-model".to_string());
        config
            .role_fallbacks
            .insert("code".to_string(), vec!["fallback-model".to_string()]);
        config
            .role_call_timeout_ms
            .insert("code".to_string(), 6_000);
        let mut planner = LiveRouterPlanner::with_config(config);
        planner.set_deadline(Some(
            std::time::Instant::now() + std::time::Duration::from_millis(6_600),
        ));
        let session = Session::new();
        let started = std::time::Instant::now();
        let answer = planner
            .complete("code", "do the thing", &session)
            .expect("the fallback answers inside the clamped budget");
        let elapsed = started.elapsed();
        assert_eq!(answer, "fallback answer");
        assert!(
            elapsed < std::time::Duration::from_millis(3_000),
            "clamped attempts finish well before the 6.6 s deadline: {elapsed:?}"
        );
        server.join().expect("fake Router thread");
        let bodies = bodies.lock().expect("request recorder");
        assert_eq!(
            models_of(&bodies),
            vec!["primary-model", "primary-model", "fallback-model"]
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn deadline_clamp_refuses_the_next_attempt_inside_the_reserve() {
        // Same shape, but the retry hangs: its clamped ~0.4 s budget
        // expires with only the 5 s finalization reserve left, so the
        // fallback attempt must not start — the run ends on the
        // deadline error naming the remaining ms, and no fallback
        // request is ever sent.
        let root = temp_root("deadline-clamp-refusal");
        // Only two responses are scripted: if the fallback were asked
        // anyway, its connect would be refused (the listener is gone
        // after two accepts) and the error would not be the deadline
        // refusal asserted below.
        let (port, server, bodies) = run_fake_router_delayed(vec![
            (
                503,
                r#"{"error":{"message":"overloaded"}}"#.to_string(),
                1_200,
            ),
            (200, chat_body("too late"), 3_000),
        ]);
        let mut config = LivePlannerConfig::default_for(&root);
        config.router_host = "127.0.0.1".to_string();
        config.router_port = port;
        config
            .role_models
            .insert("code".to_string(), "primary-model".to_string());
        config
            .role_fallbacks
            .insert("code".to_string(), vec!["fallback-model".to_string()]);
        config
            .role_call_timeout_ms
            .insert("code".to_string(), 6_000);
        let mut planner = LiveRouterPlanner::with_config(config);
        planner.set_deadline(Some(
            std::time::Instant::now() + std::time::Duration::from_millis(6_600),
        ));
        let session = Session::new();
        let started = std::time::Instant::now();
        match planner.complete("code", "do the thing", &session) {
            Err(EngineError::DeadlineReserve { remaining_ms, .. }) => {
                assert!(
                    remaining_ms <= DEADLINE_FINALIZATION_RESERVE_MS + 250,
                    "only the reserve remained: {remaining_ms} ms"
                );
            }
            other => panic!("expected DeadlineReserve, got {other:?}"),
        }
        let elapsed = started.elapsed();
        assert!(
            elapsed < std::time::Duration::from_millis(3_000),
            "the hung retry was cut by the clamp, not the 6 s configured timeout: {elapsed:?}"
        );
        server.join().expect("fake Router thread");
        let bodies = bodies.lock().expect("request recorder");
        assert_eq!(
            models_of(&bodies),
            vec!["primary-model", "primary-model"],
            "the fallback was never asked: {bodies:?}"
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn complete_sends_the_resolved_max_tokens_on_the_wire() {
        // The 2026-12-09 live trial failed because the wire carried
        // `max_tokens: null` and the provider applied its own small
        // default; every planner call now carries an explicit number.
        for (role_cap, per_call, expected) in [
            (None, None, 8_192),
            (Some(8192), None, 8192),
            (Some(8192), Some(4096), 4096),
        ] {
            let root = temp_root("max-tokens-wire");
            let (port, server, bodies) =
                run_fake_router_capturing(vec![(200, chat_body(r#"{"done":true}"#))]);
            let mut config = LivePlannerConfig::default_for(&root);
            config.router_host = "127.0.0.1".to_string();
            config.router_port = port;
            config.timeout_ms = 5_000;
            config
                .role_models
                .insert("code".to_string(), "code-model".to_string());
            if let Some(n) = role_cap {
                config.role_max_tokens.insert("code".to_string(), n);
            }
            config.max_tokens = per_call;
            let mut planner = LiveRouterPlanner::with_config(config);
            let session = Session::new();
            let answer = planner
                .complete("code", "do the thing", &session)
                .expect("the fake Router answers");
            assert_eq!(answer, r#"{"done":true}"#);
            server.join().expect("fake Router thread");
            let bodies = bodies.lock().expect("request recorder");
            assert_eq!(bodies.len(), 1, "bodies: {bodies:?}");
            let sent: serde_json::Value =
                serde_json::from_str(&bodies[0]).expect("the request is JSON");
            assert_eq!(
                sent["max_tokens"], expected,
                "role_cap {role_cap:?} per_call {per_call:?}: {}",
                bodies[0]
            );
            let _ = std::fs::remove_dir_all(&root);
        }
    }

    #[test]
    fn json_repair_reprompt_uses_the_same_max_tokens_cap() {
        // The repair re-prompt is a second `complete` call, so it
        // resolves the cap the same way — it must not silently fall
        // back to a smaller budget and truncate the corrected JSON.
        let root = temp_root("max-tokens-repair");
        let (port, server, bodies) = run_fake_router_capturing(vec![
            (200, chat_body(MALFORMED_MISSING_BRACKET)),
            (200, chat_body(r#"{"done":true}"#)),
        ]);
        let mut config = LivePlannerConfig::default_for(&root);
        config.router_host = "127.0.0.1".to_string();
        config.router_port = port;
        config.timeout_ms = 5_000;
        config
            .role_models
            .insert("code".to_string(), "code-model".to_string());
        config
            .role_models
            .insert("debug".to_string(), "debug-model".to_string());
        config.role_max_tokens.insert("code".to_string(), 8192);
        let mut planner = LiveRouterPlanner::with_config(config);
        let session = Session::new();
        let value = planner
            .complete_json(
                "code",
                "do the thing",
                CODE_PATCH_SCHEMA,
                &session,
                EnvelopeKind::CodePatch,
            )
            .expect("the repair output parses");
        assert_eq!(value.get("done").and_then(Value::as_bool), Some(true));
        server.join().expect("fake Router thread");
        let bodies = bodies.lock().expect("request recorder");
        assert_eq!(bodies.len(), 2, "bodies: {bodies:?}");
        for (i, body) in bodies.iter().enumerate() {
            let sent: serde_json::Value = serde_json::from_str(body).expect("the request is JSON");
            assert_eq!(sent["max_tokens"], 8192, "request {i}: {body}");
        }
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn json_repair_aborts_when_the_repair_also_fails() {
        let root = temp_root("json-repair-fail");
        let (port, server, bodies) = run_fake_router_capturing(vec![
            (200, chat_body(MALFORMED_MISSING_BRACKET)),
            (200, chat_body(MALFORMED_MISSING_BRACKET)),
        ]);
        let (mut planner, events) = repair_planner(&root, port);
        let session = Session::new();
        match planner.complete_json(
            "code",
            "do the thing",
            CODE_PATCH_SCHEMA,
            &session,
            EnvelopeKind::CodePatch,
        ) {
            Err(EngineError::UnparseableOutput(msg)) => {
                assert!(
                    msg.starts_with("code returned no parseable JSON:"),
                    "message: {msg}"
                );
            }
            other => panic!("expected UnparseableOutput(no parseable JSON), got {other:?}"),
        }
        server.join().expect("fake Router thread");
        // Bounded: exactly two completions — the first call and the one
        // repair. A third attempt would have hit the closed listener
        // and surfaced a connect error instead of the parse abort.
        let bodies = bodies.lock().expect("request recorder");
        assert_eq!(bodies.len(), 2, "bodies: {bodies:?}");
        let repairs = json_repair_events(&events);
        assert_eq!(repairs.len(), 1, "events: {:?}", events.borrow());
        assert!(!repairs[0].2);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn valid_json_needs_no_repair() {
        let root = temp_root("json-repair-none");
        let (port, server, bodies) =
            run_fake_router_capturing(vec![(200, chat_body(r#"{"done":true}"#))]);
        let (mut planner, events) = repair_planner(&root, port);
        let session = Session::new();
        let value = planner
            .complete_json(
                "code",
                "do the thing",
                CODE_PATCH_SCHEMA,
                &session,
                EnvelopeKind::CodePatch,
            )
            .expect("valid JSON parses on the first try");
        assert_eq!(value.get("done").and_then(Value::as_bool), Some(true));
        server.join().expect("fake Router thread");
        let bodies = bodies.lock().expect("request recorder");
        assert_eq!(bodies.len(), 1, "bodies: {bodies:?}");
        assert!(
            json_repair_events(&events).is_empty(),
            "no repair event for valid JSON: {:?}",
            events.borrow()
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn truncation_detail_only_names_giant_unclosed_replies() {
        // The trial shape: giant, ends inside the replacement
        // string, JSON never closes.
        let giant = giant_truncated_patch();
        assert!(giant.chars().count() > TRUNCATION_MIN_CHARS);
        assert!(parse_envelope_reply(EnvelopeKind::CodePatch, &giant)
            .into_value()
            .is_none());
        let detail = truncation_detail(&giant).expect("giant unclosed reply is truncated");
        assert!(detail.contains("never closed"), "detail: {detail}");
        // Small and unclosed is malformed, not truncated: the
        // missing-bracket trial shape stays on the repair path.
        assert_eq!(truncation_detail(MALFORMED_MISSING_BRACKET), None);
        // Giant but balanced (a missing value, not a cut-off) is
        // not truncation either.
        let balanced = format!("{{\"a\":{}}}", " ".repeat(TRUNCATION_MIN_CHARS));
        assert_eq!(truncation_detail(&balanced), None);
        // Giant with extra closers is malformed, not cut off.
        let extra = format!("{{\"a\":1}}{}", "}".repeat(TRUNCATION_MIN_CHARS));
        assert_eq!(truncation_detail(&extra), None);
        // No JSON object at all, however long, is not truncation.
        assert_eq!(
            truncation_detail(&"prose ".repeat(TRUNCATION_MIN_CHARS)),
            None
        );
    }

    #[test]
    fn giant_truncated_patch_recovers_with_a_small_patch_that_applies() {
        // ADR-069, the wordfreq death: the code model returns one
        // giant patch, the reply is cut off, and repair would
        // re-ask for the same giant output. Instead the one
        // recovery demands a smaller patch, and the small valid
        // patch it returns applies.
        let (root, _short, valid) = patch_lib_root("truncation-recovery-e2e");
        let lib = std::fs::read_to_string(root.join("src/lib.rs")).unwrap();
        let giant = giant_truncated_patch();
        let (port, server, bodies) =
            run_fake_router_capturing(vec![(200, chat_body(&giant)), (200, chat_body(&valid))]);
        let (mut planner, events) = repair_planner(&root, port);
        planner.plan_targets = vec![Target {
            file: PathBuf::from("src/lib.rs"),
            block_hash: None,
        }];
        let session = Session::new();
        let action = planner
            .code_action(&session)
            .expect("the recovery patch yields a patch");
        server.join().expect("fake Router thread");
        // Exactly two completions: the giant first reply and the
        // one recovery — repair was skipped, not spent first.
        let bodies = bodies.lock().expect("request recorder");
        assert_eq!(bodies.len(), 2, "bodies: {bodies:?}");
        // The recovery prompt repeats the original code prompt
        // (ADR-054), names the cut-off, and demands the smaller
        // shape; it does not ask for the giant reply corrected.
        for needle in [
            "Add a greet function.",
            "FOLLOW-UP",
            "cut off",
            "ONE file only",
            "120 lines",
        ] {
            assert!(
                bodies[1].contains(needle),
                "recovery prompt must contain {needle:?}: {}",
                bodies[1]
            );
        }
        assert!(
            !bodies[1].contains("corrected JSON"),
            "recovery is not a repair re-prompt: {}",
            bodies[1]
        );
        let recoveries = truncation_recovery_events(&events);
        assert_eq!(recoveries.len(), 1, "events: {:?}", events.borrow());
        assert_eq!(recoveries[0].0, "code");
        assert_eq!(recoveries[0].1, 1);
        assert!(recoveries[0].2, "the recovery succeeded: {recoveries:?}");
        assert!(
            json_repair_events(&events).is_empty(),
            "no repair event when recovery replaces repair: {:?}",
            events.borrow()
        );
        match action {
            Action::Patch { path, op } => {
                assert_eq!(path, PathBuf::from("src/lib.rs"));
                let after = crate::patcher::apply_patch(&lib, &op)
                    .expect("the recovery patch applies to the file");
                assert!(after.contains("pub fn greet"), "patched file: {after}");
            }
            other => panic!("expected a Patch action, got {other:?}"),
        }
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn truncation_recovery_aborts_when_the_recovery_also_truncates() {
        // ADR-069 bound: one recovery, then the honest abort with
        // the same error shape a failed repair dies with — never a
        // third call.
        let root = temp_root("truncation-recovery-fail");
        let giant = giant_truncated_patch();
        let (port, server, bodies) =
            run_fake_router_capturing(vec![(200, chat_body(&giant)), (200, chat_body(&giant))]);
        let (mut planner, events) = repair_planner(&root, port);
        let session = Session::new();
        match planner.complete_json(
            "code",
            "do the thing",
            CODE_PATCH_SCHEMA,
            &session,
            EnvelopeKind::CodePatch,
        ) {
            Err(EngineError::UnparseableOutput(msg)) => {
                assert!(
                    msg.starts_with("code returned no parseable JSON:"),
                    "message: {msg}"
                );
            }
            other => panic!("expected UnparseableOutput(no parseable JSON), got {other:?}"),
        }
        server.join().expect("fake Router thread");
        let bodies = bodies.lock().expect("request recorder");
        assert_eq!(bodies.len(), 2, "bodies: {bodies:?}");
        let recoveries = truncation_recovery_events(&events);
        assert_eq!(recoveries.len(), 1, "events: {:?}", events.borrow());
        assert!(!recoveries[0].2, "the recovery failed: {recoveries:?}");
        assert!(json_repair_events(&events).is_empty());
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn non_truncated_garbage_keeps_the_repair_path_with_no_recovery() {
        // Balanced but invalid JSON is malformed, not cut off:
        // repair runs exactly as before and no recovery call is
        // spent.
        let root = temp_root("truncation-garbage-repair");
        let (port, server, bodies) = run_fake_router_capturing(vec![
            (200, chat_body(r#"{"a": }"#)),
            (200, chat_body(r#"{"done":true}"#)),
        ]);
        let (mut planner, events) = repair_planner(&root, port);
        let session = Session::new();
        let value = planner
            .complete_json(
                "code",
                "do the thing",
                CODE_PATCH_SCHEMA,
                &session,
                EnvelopeKind::CodePatch,
            )
            .expect("the repair output parses");
        assert_eq!(value.get("done").and_then(Value::as_bool), Some(true));
        server.join().expect("fake Router thread");
        let bodies = bodies.lock().expect("request recorder");
        assert_eq!(bodies.len(), 2, "bodies: {bodies:?}");
        assert!(
            bodies[1].contains("corrected"),
            "the second call is the repair re-prompt: {}",
            bodies[1]
        );
        let repairs = json_repair_events(&events);
        assert_eq!(repairs.len(), 1, "events: {:?}", events.borrow());
        assert!(repairs[0].2);
        assert!(
            truncation_recovery_events(&events).is_empty(),
            "no recovery for non-truncated garbage: {:?}",
            events.borrow()
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn repair_reply_that_truncates_gets_the_one_recovery() {
        // Composition bound (ADR-069): a small malformed reply
        // earns its repair; when the repair reply itself comes
        // back giant and cut off, the one recovery follows it —
        // three completions total for the call, never more.
        let root = temp_root("truncation-after-repair");
        let giant = giant_truncated_patch();
        let (port, server, bodies) = run_fake_router_capturing(vec![
            (200, chat_body(MALFORMED_MISSING_BRACKET)),
            (200, chat_body(&giant)),
            (200, chat_body(r#"{"done":true}"#)),
        ]);
        let (mut planner, events) = repair_planner(&root, port);
        let session = Session::new();
        let value = planner
            .complete_json(
                "code",
                "do the thing",
                CODE_PATCH_SCHEMA,
                &session,
                EnvelopeKind::CodePatch,
            )
            .expect("the recovery output parses");
        assert_eq!(value.get("done").and_then(Value::as_bool), Some(true));
        server.join().expect("fake Router thread");
        let bodies = bodies.lock().expect("request recorder");
        assert_eq!(bodies.len(), 3, "bodies: {bodies:?}");
        assert!(
            bodies[1].contains("corrected"),
            "the second call is the repair: {}",
            bodies[1]
        );
        assert!(
            bodies[2].contains("cut off"),
            "the third call is the recovery: {}",
            bodies[2]
        );
        let repairs = json_repair_events(&events);
        assert_eq!(repairs.len(), 1, "events: {:?}", events.borrow());
        assert!(!repairs[0].2, "the repair failed: {repairs:?}");
        let recoveries = truncation_recovery_events(&events);
        assert_eq!(recoveries.len(), 1, "events: {:?}", events.borrow());
        assert!(recoveries[0].2, "the recovery succeeded: {recoveries:?}");
        let _ = std::fs::remove_dir_all(&root);
    }

    /// ADR-083: the format-budget events recorded so far.
    fn format_budget_events(
        events: &std::rc::Rc<std::cell::RefCell<Vec<AgentEventKind>>>,
    ) -> Vec<(String, u32, String)> {
        events
            .borrow()
            .iter()
            .filter_map(|k| match k {
                AgentEventKind::FormatBudgetExhausted {
                    role,
                    failures,
                    detail,
                } => Some((role.clone(), *failures, detail.clone())),
                _ => None,
            })
            .collect()
    }

    #[test]
    fn format_budget_caps_three_consecutive_failures_across_one_shots() {
        // Empty action (1) → malformed read (2) → empty again (3):
        // the third consecutive format failure stops the step with
        // the structured budget error instead of another re-prompt.
        let (root, _short, _valid) = patch_lib_root("format-budget-cap");
        let (port, server, bodies) = run_fake_router_capturing(vec![
            (200, chat_body(EMPTY_ACTION)),
            (200, chat_body(r#"{"read":{"block_hash":"1A2B"}}"#)),
            (200, chat_body(EMPTY_ACTION)),
        ]);
        let (mut planner, events) = patch_lib_planner(&root, port);
        let session = Session::new();
        match planner.code_action(&session) {
            Err(e @ EngineError::FormatBudgetExhausted(_)) => {
                assert_eq!(
                    e.stop_reason(),
                    (StopReason::FormatBudgetExhausted, None),
                    "stop reason: {e}"
                );
                assert!(e.to_string().contains("3 consecutive"), "error: {e}");
            }
            other => panic!("expected FormatBudgetExhausted, got {other:?}"),
        }
        server.join().expect("fake Router thread");
        let bodies = bodies.lock().expect("request recorder");
        assert_eq!(bodies.len(), 3, "no fourth call: {bodies:?}");
        let budget = format_budget_events(&events);
        assert_eq!(budget.len(), 1, "events: {:?}", events.borrow());
        assert_eq!(budget[0].1, 3);
        assert!(
            budget[0].2.contains("empty action"),
            "detail: {}",
            budget[0].2
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn format_budget_resets_on_a_usable_envelope() {
        // Empty (1) → malformed read (2) → well-formed read
        // (usable: streak resets) → empty (1 again). Without the
        // reset the last empty would be the third consecutive
        // failure and fire the budget; with it the step ends on
        // the ordinary empty-action abort (its one-shot was spent).
        let (root, _short, _valid) = patch_lib_root("format-budget-reset");
        let (port, server, bodies) = run_fake_router_capturing(vec![
            (200, chat_body(EMPTY_ACTION)),
            (200, chat_body(r#"{"read":{"block_hash":"1A2B"}}"#)),
            (200, chat_body(r#"{"read":{"file":"src/lib.rs"}}"#)),
            (200, chat_body(EMPTY_ACTION)),
        ]);
        let (mut planner, events) = patch_lib_planner(&root, port);
        let session = Session::new();
        let action = planner
            .code_action(&session)
            .expect("the reset keeps the budget from firing");
        server.join().expect("fake Router thread");
        let bodies = bodies.lock().expect("request recorder");
        assert_eq!(bodies.len(), 4, "bodies: {bodies:?}");
        assert!(
            format_budget_events(&events).is_empty(),
            "no budget event after a usable envelope: {:?}",
            events.borrow()
        );
        match action {
            Action::Abort { reason, .. } => {
                assert_eq!(reason, "code returned neither patches nor done:true")
            }
            other => panic!("expected the empty-action Abort, got {other:?}"),
        }
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn format_budget_counts_truncation_and_keeps_its_branch() {
        // Small garbage (1) → repair reply giant and cut off (2,
        // truncation branch) → recovery garbage (3): the budget
        // fires, and both recovery events still record which
        // branch ran. Cost and prompt bytes for all three calls
        // stay counted.
        let root = temp_root("format-budget-truncation");
        let giant = giant_truncated_patch();
        let (port, server, bodies) = run_fake_router_costly(vec![
            (200, chat_body(MALFORMED_MISSING_BRACKET), Some(10)),
            (200, chat_body(&giant), Some(10)),
            (200, chat_body("still not json"), Some(10)),
        ]);
        let (mut planner, events) = repair_planner(&root, port);
        let session = Session::new();
        match planner.complete_json(
            "code",
            "do the thing",
            CODE_PATCH_SCHEMA,
            &session,
            EnvelopeKind::CodePatch,
        ) {
            Err(EngineError::FormatBudgetExhausted(msg)) => {
                assert!(msg.contains("truncation-recovery"), "message: {msg}");
            }
            other => panic!("expected FormatBudgetExhausted, got {other:?}"),
        }
        server.join().expect("fake Router thread");
        let bodies = bodies.lock().expect("request recorder");
        assert_eq!(bodies.len(), 3, "bodies: {bodies:?}");
        assert_eq!(json_repair_events(&events).len(), 1);
        assert_eq!(truncation_recovery_events(&events).len(), 1);
        assert_eq!(format_budget_events(&events).len(), 1);
        assert_eq!(planner.total_cost_micros(), 30, "cost stays counted");
        assert_eq!(planner.prompt_usage_total().calls, 3);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn input_repair_coerces_stringified_patches_and_boolean_string() {
        // ADR-084 end to end: `patches` as a stringified array and
        // `done` as a boolean string are coerced deterministically,
        // each repair is logged, and the patch applies — no extra
        // model call is spent on shapes the harness can fix itself.
        let (root, short, _valid) = patch_lib_root("input-repair-e2e");
        let patches = serde_json::json!([{
            "file": "src/lib.rs",
            "target_hash": short,
            "replacement": "pub fn greet(name: &str) -> String {\n    format!(\"Hello, {}!\", name)\n}"
        }]);
        let reply = serde_json::json!({
            "patches": patches.to_string(),
            "done": "false",
            "abort": null
        })
        .to_string();
        let (port, server, bodies) = run_fake_router_capturing(vec![(200, chat_body(&reply))]);
        let (mut planner, events) = patch_lib_planner(&root, port);
        let session = Session::new();
        let action = planner
            .code_action(&session)
            .expect("the repaired envelope yields a patch");
        server.join().expect("fake Router thread");
        assert_eq!(bodies.lock().expect("request recorder").len(), 1);
        let repairs: Vec<(String, String)> = events
            .borrow()
            .iter()
            .filter_map(|k| match k {
                AgentEventKind::InputRepair {
                    field, coercion, ..
                } => Some((field.clone(), coercion.clone())),
                _ => None,
            })
            .collect();
        assert_eq!(
            repairs,
            vec![
                ("patches".to_string(), "stringified_json".to_string()),
                ("done".to_string(), "boolean_string".to_string()),
            ],
            "events: {:?}",
            events.borrow()
        );
        match action {
            Action::Patch { path, op } => {
                assert_eq!(path, PathBuf::from("src/lib.rs"));
                let lib = std::fs::read_to_string(root.join("src/lib.rs")).unwrap();
                let after = crate::patcher::apply_patch(&lib, &op).expect("the patch applies");
                assert!(after.contains("pub fn greet"), "patched file: {after}");
            }
            other => panic!("expected a Patch action, got {other:?}"),
        }
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn trailing_done_marker_extracts_patch_without_repair_call() {
        // ADR-092 live regression (create-wordfreq-cli): the
        // valid patch envelope plus a trailing `{"done":true}`
        // object. Extraction retains the patch envelope, logs
        // the discarded bytes, and spends no JSON-repair call;
        // the patch applies and `done` is not claimed.
        let (root, _short, valid) = patch_lib_root("json-extraction-e2e");
        let reply = format!("{valid}\n{{\"done\":true}}");
        let (port, server, bodies) = run_fake_router_capturing(vec![(200, chat_body(&reply))]);
        let (mut planner, events) = patch_lib_planner(&root, port);
        let session = Session::new();
        let action = planner
            .code_action(&session)
            .expect("the extracted envelope yields a patch");
        server.join().expect("fake Router thread");
        assert_eq!(
            bodies.lock().expect("request recorder").len(),
            1,
            "no repair call spent"
        );
        assert!(matches!(action, Action::Patch { .. }), "action: {action:?}");
        let extractions: Vec<(usize, String)> = events
            .borrow()
            .iter()
            .filter_map(|k| match k {
                AgentEventKind::JsonExtraction {
                    discarded_bytes,
                    detail,
                    ..
                } => Some((*discarded_bytes, detail.clone())),
                _ => None,
            })
            .collect();
        assert_eq!(
            extractions,
            vec![(
                "\n{\"done\":true}".len(),
                "trailing data discarded".to_string()
            )],
            "events: {:?}",
            events.borrow()
        );
        assert!(json_repair_events(&events).is_empty());
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn unknown_envelope_field_gets_denial_reprompt_then_patch_applies() {
        // ADR-085: an unknown field is rejected by name with the
        // sanctioned next move; the model re-emits clean and the
        // patch applies. The rejection is logged.
        let (root, _short, valid) = patch_lib_root("envelope-denial-ok");
        let with_thought = format!("{{\"thought\":\"let me think\",{}", &valid[1..]);
        let (port, server, bodies) = run_fake_router_capturing(vec![
            (200, chat_body(&with_thought)),
            (200, chat_body(&valid)),
        ]);
        let (mut planner, events) = patch_lib_planner(&root, port);
        let session = Session::new();
        let action = planner
            .code_action(&session)
            .expect("the denial re-prompt yields a patch");
        server.join().expect("fake Router thread");
        let bodies = bodies.lock().expect("request recorder");
        assert_eq!(bodies.len(), 2, "bodies: {bodies:?}");
        let prompt = user_prompt_of(&bodies[1]);
        assert!(
            prompt.contains("unknown field `thought`"),
            "denial prompt names the field: {prompt}"
        );
        assert!(
            prompt.contains("re-emit with only known fields"),
            "denial prompt states the sanctioned move: {prompt}"
        );
        let rejected: Vec<String> = events
            .borrow()
            .iter()
            .filter_map(|k| match k {
                AgentEventKind::EnvelopeRejected { field, .. } => Some(field.clone()),
                _ => None,
            })
            .collect();
        assert_eq!(rejected, vec!["thought".to_string()]);
        assert!(matches!(action, Action::Patch { .. }), "action: {action:?}");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn repeated_unknown_envelope_field_stops_as_envelope_rejected() {
        let (root, _short, valid) = patch_lib_root("envelope-denial-twice");
        let with_thought = format!("{{\"thought\":\"let me think\",{}", &valid[1..]);
        let (port, server, bodies) = run_fake_router_capturing(vec![
            (200, chat_body(&with_thought)),
            (200, chat_body(&with_thought)),
        ]);
        let (mut planner, events) = patch_lib_planner(&root, port);
        let session = Session::new();
        match planner.code_action(&session) {
            Err(e @ EngineError::EnvelopeRejected(_)) => {
                assert_eq!(e.stop_reason(), (StopReason::EnvelopeRejected, None));
                assert!(e.to_string().contains("`thought`"), "error: {e}");
            }
            other => panic!("expected EnvelopeRejected, got {other:?}"),
        }
        server.join().expect("fake Router thread");
        assert_eq!(bodies.lock().expect("request recorder").len(), 2);
        let rejected = events
            .borrow()
            .iter()
            .filter(|k| matches!(k, AgentEventKind::EnvelopeRejected { .. }))
            .count();
        assert_eq!(rejected, 2, "both rejections logged: {:?}", events.borrow());
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn recipe_catalog_boss_only_body_in_chosen_slice_only() {
        // ADR-086: the Boss prompt carries the catalog
        // (name+description, no bodies); the chosen recipe's
        // body attaches to the coder slice; the coder never sees
        // the catalog or another recipe.
        let (root, short, valid_patch) = patch_lib_root("recipe-slice");
        let boss = format!(
            "{{\"files\":[\"src/lib.rs\"],\"targets\":[{{\"file\":\"src/lib.rs\",\"block_hash\":\"{short}\"}}],\"verify\":\"true\",\"done\":false,\"recipe\":\"rename-symbol\"}}"
        );
        let (port, server, bodies) = run_fake_router_capturing(vec![
            (200, chat_body(&boss)),
            (200, chat_body(&valid_patch)),
        ]);
        let mut planner = gate_planner(&root, port);
        let session = Session::new();
        planner.boss_plan(&session).expect("boss plan parses");
        assert_eq!(
            planner.plan_recipe.as_ref().map(|r| r.name.as_str()),
            Some("rename-symbol")
        );
        planner.code_action(&session).expect("code patch parses");
        server.join().expect("fake Router thread");
        let bodies = bodies.lock().expect("request recorder");
        assert_eq!(bodies.len(), 2);
        let boss_prompt = user_prompt_of(&bodies[0]);
        assert!(boss_prompt.contains("RECIPE CATALOG"), "{boss_prompt}");
        assert!(
            boss_prompt.contains("- rename-symbol: Rename a function/type/variable"),
            "{boss_prompt}"
        );
        assert!(
            !boss_prompt.contains("Renaming a symbol safely"),
            "recipe body must not reach the Boss prompt: {boss_prompt}"
        );
        let code_prompt = user_prompt_of(&bodies[1]);
        assert!(
            code_prompt.contains("RECIPE rename-symbol"),
            "{code_prompt}"
        );
        assert!(
            code_prompt.contains("Renaming a symbol safely"),
            "chosen body attaches to the slice: {code_prompt}"
        );
        assert!(
            !code_prompt.contains("RECIPE CATALOG"),
            "coder never sees the catalog: {code_prompt}"
        );
        assert!(
            !code_prompt.contains("add-cli-command"),
            "coder never sees other recipes: {code_prompt}"
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn unknown_recipe_rejected_with_valid_names_then_null_accepted() {
        // ADR-086 denial-with-hint: unknown recipe names the
        // valid set; the re-emit with recipe:null plans clean
        // and the coder slice carries no recipe text.
        let (root, short, valid_patch) = patch_lib_root("recipe-unknown");
        let boss_unknown = format!(
            "{{\"files\":[\"src/lib.rs\"],\"targets\":[{{\"file\":\"src/lib.rs\",\"block_hash\":\"{short}\"}}],\"verify\":\"true\",\"done\":false,\"recipe\":\"refactor-everything\"}}"
        );
        let boss_null = format!(
            "{{\"files\":[\"src/lib.rs\"],\"targets\":[{{\"file\":\"src/lib.rs\",\"block_hash\":\"{short}\"}}],\"verify\":\"true\",\"done\":false,\"recipe\":null}}"
        );
        let (port, server, bodies) = run_fake_router_capturing(vec![
            (200, chat_body(&boss_unknown)),
            (200, chat_body(&boss_null)),
            (200, chat_body(&valid_patch)),
        ]);
        let mut planner = gate_planner(&root, port);
        let session = Session::new();
        planner.boss_plan(&session).expect("denial re-prompt plans");
        assert!(planner.plan_recipe.is_none());
        planner.code_action(&session).expect("code patch parses");
        server.join().expect("fake Router thread");
        let bodies = bodies.lock().expect("request recorder");
        assert_eq!(bodies.len(), 3);
        let denial = user_prompt_of(&bodies[1]);
        assert!(
            denial.contains("unknown recipe `refactor-everything`"),
            "{denial}"
        );
        assert!(
            denial.contains(
                "valid recipes: add-cli-command, add-json-field, fix-failing-test, rename-symbol"
            ),
            "hint lists valid names: {denial}"
        );
        let code_prompt = user_prompt_of(&bodies[2]);
        assert!(!code_prompt.contains("RECIPE"), "{code_prompt}");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn boss_graph_query_answers_then_plan_lands() {
        // ADR-096: Boss orients from the graph before planning;
        // the bounded answer rides the follow-up prompt and a
        // GraphQuery event is emitted.
        let (root, short, _valid) = patch_lib_root("boss-graph-query");
        let query = r#"{"graph_query":{"kind":"callers","target":"add","depth":1},"done":false}"#;
        let plan = format!(
            "{{\"files\":[\"src/lib.rs\"],\"targets\":[{{\"file\":\"src/lib.rs\",\"block_hash\":\"{short}\"}}],\"verify\":\"true\",\"done\":false,\"recipe\":null}}"
        );
        let (port, server, bodies) =
            run_fake_router_capturing(vec![(200, chat_body(query)), (200, chat_body(&plan))]);
        let (mut planner, events) = repair_planner(&root, port);
        planner
            .config
            .role_models
            .insert("boss".to_string(), "boss-model".to_string());
        let session = Session::new();
        planner.boss_plan(&session).expect("query then plan");
        server.join().expect("fake Router thread");
        let bodies = bodies.lock().expect("request recorder");
        assert_eq!(bodies.len(), 2);
        let follow_up = user_prompt_of(&bodies[1]);
        assert!(follow_up.contains("GRAPH QUERY callers add"), "{follow_up}");
        assert!(follow_up.contains("it_works"), "{follow_up}");
        assert!(events.borrow().iter().any(|k| matches!(
            k,
            AgentEventKind::GraphQuery { role, kind, .. } if role == "boss" && kind == "callers"
        )));
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn boss_graph_query_budget_exhaustion_forces_plan() {
        // Wave-19 dogfood: Boss burned all four queries on a
        // real workspace, sent a fifth, and the denial
        // re-prompt (no answers, no prohibition) failed too.
        // The exhausted hint must carry the answers and forbid
        // another query; the plan then lands.
        let (root, short, _valid) = patch_lib_root("boss-graph-budget");
        // Distinct queries: identical repeats are cache-served
        // and uncharged since ADR-102, so they cannot burn the
        // budget this test exhausts.
        let queries = [
            r#"{"graph_query":{"kind":"callers","target":"add","depth":1},"done":false}"#,
            r#"{"graph_query":{"kind":"callees","target":"add","depth":1},"done":false}"#,
            r#"{"graph_query":{"kind":"neighbors","target":"add","depth":1},"done":false}"#,
            r#"{"graph_query":{"kind":"callers","target":"greet","depth":1},"done":false}"#,
            r#"{"graph_query":{"kind":"neighbors","target":"greet","depth":1},"done":false}"#,
        ];
        let plan = format!(
            "{{\"files\":[\"src/lib.rs\"],\"targets\":[{{\"file\":\"src/lib.rs\",\"block_hash\":\"{short}\"}}],\"verify\":\"true\",\"done\":false,\"recipe\":null}}"
        );
        let mut replies: Vec<(u16, String)> = queries.iter().map(|q| (200, chat_body(q))).collect();
        replies.push((200, chat_body(&plan)));
        let (port, server, bodies) = run_fake_router_capturing(replies);
        let (mut planner, _events) = repair_planner(&root, port);
        planner
            .config
            .role_models
            .insert("boss".to_string(), "boss-model".to_string());
        let session = Session::new();
        planner.boss_plan(&session).expect("budget then plan");
        server.join().expect("fake Router thread");
        let bodies = bodies.lock().expect("request recorder");
        assert_eq!(bodies.len(), 6);
        let after_fourth = user_prompt_of(&bodies[4]);
        assert!(
            after_fourth.contains("do NOT send graph_query again"),
            "{after_fourth}"
        );
        let denial = user_prompt_of(&bodies[5]);
        assert!(denial.contains("GRAPH QUERY callers add"), "{denial}");
        assert!(denial.contains("Do NOT send graph_query again"), "{denial}");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn coder_graph_query_costs_half_a_read_round() {
        // ADR-096: eight graph queries fit the orientation
        // budget that allows four reads; the ninth is refused.
        let (root, _short, valid) = patch_lib_root("coder-graph-budget");
        // Distinct queries: identical repeats are cache-served
        // and uncharged since ADR-102.
        let queries = [
            r#"{"graph_query":{"kind":"neighbors","target":"add","depth":1},"done":false}"#,
            r#"{"graph_query":{"kind":"callers","target":"add","depth":1},"done":false}"#,
            r#"{"graph_query":{"kind":"callees","target":"add","depth":1},"done":false}"#,
            r#"{"graph_query":{"kind":"used_by","target":"add","depth":1},"done":false}"#,
            r#"{"graph_query":{"kind":"depends_on","target":"add","depth":1},"done":false}"#,
            r#"{"graph_query":{"kind":"neighbors","target":"greet","depth":1},"done":false}"#,
            r#"{"graph_query":{"kind":"callers","target":"greet","depth":1},"done":false}"#,
            r#"{"graph_query":{"kind":"callees","target":"greet","depth":1},"done":false}"#,
        ];
        let mut replies: Vec<(u16, String)> = queries.iter().map(|q| (200, chat_body(q))).collect();
        replies.push((200, chat_body(&valid)));
        let (port, server, bodies) = run_fake_router_capturing(replies);
        let (mut planner, events) = patch_lib_planner(&root, port);
        let lib = std::fs::read_to_string(root.join("src/lib.rs")).unwrap();
        planner.plan_targets[0].block_hash = segment_blocks(&lib).first().map(|block| block.hash);
        let session = Session::new();
        let action = planner
            .code_action(&session)
            .expect("eight queries then patch");
        server.join().expect("fake Router thread");
        assert_eq!(bodies.lock().expect("request recorder").len(), 9);
        assert!(matches!(action, Action::Patch { .. }), "{action:?}");
        let query_events = events
            .borrow()
            .iter()
            .filter(|k| matches!(k, AgentEventKind::GraphQuery { role, .. } if role == "code"))
            .count();
        assert_eq!(query_events, 8);
        // First prompt carries neighbour signatures, not bodies.
        let bodies = bodies.lock().expect("request recorder");
        let first = user_prompt_of(&bodies[0]);
        assert!(first.contains("GRAPH NEIGHBORS"), "{first}");
        assert!(first.contains("it_works"), "{first}");
        drop(bodies);
        let _ = std::fs::remove_dir_all(&root);

        let (root, _short, _valid) = patch_lib_root("coder-graph-over-budget");
        let mut replies: Vec<(u16, String)> = queries.iter().map(|q| (200, chat_body(q))).collect();
        replies.push((
            200,
            chat_body(
                r#"{"graph_query":{"kind":"used_by","target":"greet","depth":1},"done":false}"#,
            ),
        ));
        let (port, server, _bodies) = run_fake_router_capturing(replies);
        let (mut planner, _events) = patch_lib_planner(&root, port);
        let session = Session::new();
        let error = planner
            .code_action(&session)
            .expect_err("ninth query exceeds budget");
        server.join().expect("fake Router thread");
        assert!(
            error.to_string().contains("orientation budget exhausted"),
            "{error}"
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn boss_duplicate_graph_queries_are_cached_and_uncharged() {
        // ADR-102 (wave-19 dogfood): the identical Boss query
        // repeated 3x burned 3 of 4 queries. Repeats — identical
        // or shallower than the cached depth — now answer from
        // cache with a note and no charge; a deeper repeat
        // re-answers at max depth, still one charge in total.
        let (root, short, _valid) = patch_lib_root("boss-graph-duplicate");
        let deep = r#"{"graph_query":{"kind":"callers","target":"add","depth":2},"done":false}"#;
        let shallow =
            r#"{"graph_query":{"kind":"callers","target":"./add","depth":1},"done":false}"#;
        let plan = format!(
            "{{\"files\":[\"src/lib.rs\"],\"targets\":[{{\"file\":\"src/lib.rs\",\"block_hash\":\"{short}\"}}],\"verify\":\"true\",\"done\":false,\"recipe\":null}}"
        );
        let (port, server, bodies) = run_fake_router_capturing(vec![
            (200, chat_body(deep)),
            (200, chat_body(deep)),
            (200, chat_body(shallow)),
            (200, chat_body(&plan)),
        ]);
        let (mut planner, events) = repair_planner(&root, port);
        planner
            .config
            .role_models
            .insert("boss".to_string(), "boss-model".to_string());
        let session = Session::new();
        planner.boss_plan(&session).expect("duplicates then plan");
        server.join().expect("fake Router thread");
        let bodies = bodies.lock().expect("request recorder");
        assert_eq!(bodies.len(), 4);
        let dup_prompt = user_prompt_of(&bodies[2]);
        assert!(dup_prompt.contains("DUPLICATE graph query"), "{dup_prompt}");
        assert!(dup_prompt.contains("no budget charged"), "{dup_prompt}");
        assert!(dup_prompt.contains("1 of 4 used"), "{dup_prompt}");
        assert_eq!(planner.orientation_counts().0, 1, "one charged query");
        assert_eq!(planner.duplicate_orientation_count(), 2);
        let dup_events = events
            .borrow()
            .iter()
            .filter(|k| {
                matches!(
                    k,
                    AgentEventKind::GraphQuery {
                        duplicate: true,
                        ..
                    }
                )
            })
            .count();
        assert_eq!(dup_events, 2);
        drop(bodies);
        let _ = std::fs::remove_dir_all(&root);

        // Deeper repeat: one charge total, answer replaced.
        let (root, short, _valid) = patch_lib_root("boss-graph-upgrade");
        let shallow = r#"{"graph_query":{"kind":"callers","target":"add","depth":1},"done":false}"#;
        let deep = r#"{"graph_query":{"kind":"callers","target":"add","depth":2},"done":false}"#;
        let plan = format!(
            "{{\"files\":[\"src/lib.rs\"],\"targets\":[{{\"file\":\"src/lib.rs\",\"block_hash\":\"{short}\"}}],\"verify\":\"true\",\"done\":false,\"recipe\":null}}"
        );
        let (port, server, bodies) = run_fake_router_capturing(vec![
            (200, chat_body(shallow)),
            (200, chat_body(deep)),
            (200, chat_body(&plan)),
        ]);
        let (mut planner, _events) = repair_planner(&root, port);
        planner
            .config
            .role_models
            .insert("boss".to_string(), "boss-model".to_string());
        let session = Session::new();
        planner.boss_plan(&session).expect("upgrade then plan");
        server.join().expect("fake Router thread");
        let bodies = bodies.lock().expect("request recorder");
        let upgraded = user_prompt_of(&bodies[2]);
        assert!(upgraded.contains("deepened to depth 2"), "{upgraded}");
        assert!(upgraded.contains("charged once in total"), "{upgraded}");
        assert_eq!(planner.orientation_counts().0, 1);
        assert_eq!(planner.duplicate_orientation_count(), 0);
        drop(bodies);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn coder_duplicate_reads_and_queries_do_not_burn_orientation_budget() {
        // ADR-102: same block read twice + repeats exhausted
        // the coder budget live. One charged read, three free
        // duplicates, then three distinct reads still fit the
        // four-read budget and the patch lands.
        let (root, _short, valid) = patch_lib_root("coder-duplicate-read");
        std::fs::write(root.join("src/model.rs"), "pub struct Expense;\n").unwrap();
        std::fs::write(root.join("src/store.rs"), "pub struct Store;\n").unwrap();
        std::fs::write(root.join("src/report.rs"), "pub fn total() {}\n").unwrap();
        let (port, server, bodies) = run_fake_router_capturing(vec![
            (200, chat_body(&read_reply("src/lib.rs", None))),
            (200, chat_body(&read_reply("./src/lib.rs", None))),
            (200, chat_body(&read_reply("src/lib.rs", None))),
            (200, chat_body(&read_reply("src/lib.rs", None))),
            (200, chat_body(&read_reply("src/model.rs", None))),
            (200, chat_body(&read_reply("src/store.rs", None))),
            (200, chat_body(&read_reply("src/report.rs", None))),
            (200, chat_body(&valid)),
        ]);
        let (mut planner, events) = patch_lib_planner(&root, port);
        let session = Session::new();
        let action = planner
            .code_action(&session)
            .expect("duplicates free, distinct reads fit, patch lands");
        server.join().expect("fake Router thread");
        assert!(matches!(action, Action::Patch { .. }), "{action:?}");
        let bodies = bodies.lock().expect("request recorder");
        assert_eq!(bodies.len(), 8);
        let dup_prompt = user_prompt_of(&bodies[2]);
        assert!(dup_prompt.contains("DUPLICATE read"), "{dup_prompt}");
        assert!(
            dup_prompt.contains("no orientation budget charged"),
            "{dup_prompt}"
        );
        assert_eq!(planner.orientation_counts().1, 4, "four charged reads");
        assert_eq!(planner.duplicate_orientation_count(), 3);
        let dup_events = events
            .borrow()
            .iter()
            .filter(|k| {
                matches!(
                    k,
                    AgentEventKind::CodeRead {
                        duplicate: true,
                        ..
                    }
                )
            })
            .count();
        assert_eq!(dup_events, 3);
        drop(bodies);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn duplicate_orientation_loop_is_bounded() {
        // ADR-102: free duplicates are bounded — the fourth
        // duplicate request in one session aborts naming the
        // loop instead of re-prompting forever.
        let (root, _short, _valid) = patch_lib_root("coder-duplicate-loop");
        let replies: Vec<(u16, String)> = (0..5)
            .map(|_| (200, chat_body(&read_reply("src/lib.rs", None))))
            .collect();
        let (port, server, bodies) = run_fake_router_capturing(replies);
        let (mut planner, _events) = patch_lib_planner(&root, port);
        let session = Session::new();
        // ADR-106: the fourth duplicate ends the step as a
        // structured abort outcome, not a run-killing error.
        let action = planner
            .code_action(&session)
            .expect("structured abort outcome");
        server.join().expect("fake Router thread");
        match action {
            Action::Abort { reason, .. } => {
                assert!(reason.contains("orientation loop"), "{reason}")
            }
            other => panic!("expected structured abort, got {other:?}"),
        }
        assert_eq!(bodies.lock().expect("request recorder").len(), 5);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn orientation_cache_canonical_keys() {
        // ADR-102: spelling variants dedupe; symbol case and
        // path case do not collapse into each other.
        let mut cache = OrientationCache::default();
        let query = GraphQuery {
            kind: GraphQueryKind::Neighbors,
            target: "src/lib.rs".to_string(),
            depth: 2,
            to: None,
        };
        cache.graph_store("m", &query, "answer".to_string());
        let variant = GraphQuery {
            kind: GraphQueryKind::Neighbors,
            target: "./src/lib.rs/".to_string(),
            depth: 1,
            to: None,
        };
        assert!(matches!(
            cache.graph_lookup("m", &variant),
            GraphCacheHit::Duplicate(_)
        ));
        let other_case = GraphQuery {
            kind: GraphQueryKind::Neighbors,
            target: "src/Lib.rs".to_string(),
            depth: 1,
            to: None,
        };
        assert!(matches!(
            cache.graph_lookup("m", &other_case),
            GraphCacheHit::Miss
        ));
        let deeper = GraphQuery {
            depth: 2,
            ..variant
        };
        assert!(matches!(
            cache.graph_lookup("m", &deeper),
            GraphCacheHit::Duplicate(_)
        ));
    }

    #[test]
    fn malformed_graph_query_gets_one_corrective_reprompt() {
        let (root, _short, valid) = patch_lib_root("coder-graph-malformed");
        let bad = r#"{"graph_query":{"kind":"sideways","target":"add","depth":9},"done":false}"#;
        let (port, server, bodies) =
            run_fake_router_capturing(vec![(200, chat_body(bad)), (200, chat_body(&valid))]);
        let (mut planner, _events) = patch_lib_planner(&root, port);
        let session = Session::new();
        let action = planner
            .code_action(&session)
            .expect("corrective re-prompt yields patch");
        server.join().expect("fake Router thread");
        let bodies = bodies.lock().expect("request recorder");
        assert_eq!(bodies.len(), 2);
        let follow_up = user_prompt_of(&bodies[1]);
        assert!(
            follow_up.contains("graph query was rejected"),
            "{follow_up}"
        );
        assert!(matches!(action, Action::Patch { .. }), "{action:?}");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn external_edit_is_picked_up_without_restart() {
        // ADR-096 live graph: a file edited outside the run is
        // rescanned on the next planning check; generation
        // moves and the new symbol is visible.
        let root = temp_root("live-graph-external");
        std::fs::create_dir_all(root.join("src")).unwrap();
        std::fs::write(root.join("src/lib.rs"), "pub fn run() {}\n").unwrap();
        std::fs::create_dir_all(root.join(".ai")).unwrap();
        std::fs::write(root.join(".ai/active_task.md"), "fix run").unwrap();
        let mut planner = LiveRouterPlanner::with_config(LivePlannerConfig::default_for(&root));
        planner.ensure_repomap();
        let generation = planner.repomap_map.as_ref().unwrap().generation;
        std::fs::write(
            root.join("src/lib.rs"),
            "pub fn run() {}\npub fn brand_new_symbol() {}\n",
        )
        .unwrap();
        planner.ensure_repomap();
        let map = planner.repomap_map.as_ref().unwrap();
        assert_eq!(map.generation, generation + 1);
        assert!(
            planner
                .repomap_rendered
                .as_deref()
                .unwrap_or("")
                .contains("brand_new_symbol"),
            "rendered map refreshed"
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn code_action_repairs_malformed_patch_json_and_applies_the_patch() {
        let root = temp_root("json-repair-e2e");
        let lib = "pub fn add(left: u64, right: u64) -> u64 {\n    left + right\n}\n\n#[cfg(test)]\nmod tests {\n    use super::*;\n\n    #[test]\n    fn it_works() {\n        let result = add(2, 2);\n        assert_eq!(result, 4);\n    }\n}\n";
        std::fs::create_dir_all(root.join("src")).unwrap();
        std::fs::write(root.join("src/lib.rs"), lib).unwrap();
        std::fs::write(root.join(".ai/active_task.md"), "Add a greet function.").unwrap();
        let block = segment_blocks(lib).first().cloned().unwrap();
        let short = format!("{:04X}", (block.hash >> 48) as u16);
        let replacement =
            "pub fn greet(name: &str) -> String {\n    format!(\"Hello, {}!\", name)\n}";
        // Built by hand (not `json!`): the key order must be exact —
        // `serde_json::Map` ordering depends on whether the
        // `preserve_order` feature is unified in by another crate, so
        // a `json!` value can serialize `patches` first or last.
        let valid = format!(
            "{{\"patches\":[{{\"file\":\"src/lib.rs\",\"target_hash\":\"{short}\",\"replacement\":{}}}],\"done\":false,\"abort\":null}}",
            serde_json::to_string(replacement).unwrap(),
        );
        // Trial shape: the same reply with the `]` that closes the
        // patches array removed — the array never closes.
        let malformed = valid.replace("}],\"done\"", "},\"done\"");
        assert_ne!(malformed, valid);
        assert!(parse_envelope_reply(EnvelopeKind::CodePatch, &malformed)
            .into_value()
            .is_none());
        assert!(parse_envelope_reply(EnvelopeKind::CodePatch, &valid)
            .into_value()
            .is_some());

        let (port, server, bodies) =
            run_fake_router_capturing(vec![(200, chat_body(&malformed)), (200, chat_body(&valid))]);
        let (mut planner, events) = repair_planner(&root, port);
        planner.plan_targets = vec![Target {
            file: PathBuf::from("src/lib.rs"),
            block_hash: None,
        }];
        let session = Session::new();
        let action = planner
            .code_action(&session)
            .expect("the repaired patch JSON yields a patch");
        server.join().expect("fake Router thread");
        let bodies = bodies.lock().expect("request recorder");
        assert_eq!(bodies.len(), 2, "bodies: {bodies:?}");
        assert!(
            json_repair_events(&events)
                .iter()
                .any(|(_, _, succeeded, _)| *succeeded),
            "a successful repair event is expected: {:?}",
            events.borrow()
        );
        match action {
            Action::Patch { path, op } => {
                assert_eq!(path, PathBuf::from("src/lib.rs"));
                let after = crate::patcher::apply_patch(lib, &op)
                    .expect("the repaired patch applies to the file");
                assert!(after.contains("pub fn greet"), "patched file: {after}");
                // The patch replaced the first block, so `add` is gone
                // and `greet` is in its place.
                assert!(!after.contains("pub fn add"), "patched file: {after}");
            }
            other => panic!("expected a Patch action, got {other:?}"),
        }
        let _ = std::fs::remove_dir_all(&root);
    }

    /// The trial lib and a valid patch reply for it, as the model
    /// would send it (same fixture as
    /// `code_action_repairs_malformed_patch_json_and_applies_the_patch`).
    /// Returns the temp root, the short hash of the first block, and
    /// the valid patch JSON (built by hand, not `json!`: key order
    /// must be exact — see that test).
    fn patch_lib_root(tag: &str) -> (PathBuf, String, String) {
        let root = temp_root(tag);
        let lib = "pub fn add(left: u64, right: u64) -> u64 {\n    left + right\n}\n\n#[cfg(test)]\nmod tests {\n    use super::*;\n\n    #[test]\n    fn it_works() {\n        let result = add(2, 2);\n        assert_eq!(result, 4);\n    }\n}\n";
        std::fs::create_dir_all(root.join("src")).unwrap();
        std::fs::write(root.join("src/lib.rs"), lib).unwrap();
        std::fs::write(root.join(".ai/active_task.md"), "Add a greet function.").unwrap();
        let block = segment_blocks(lib).first().cloned().unwrap();
        let short = format!("{:04X}", (block.hash >> 48) as u16);
        let replacement =
            "pub fn greet(name: &str) -> String {\n    format!(\"Hello, {}!\", name)\n}";
        let valid = format!(
            "{{\"patches\":[{{\"file\":\"src/lib.rs\",\"target_hash\":\"{short}\",\"replacement\":{}}}],\"done\":false,\"abort\":null}}",
            serde_json::to_string(replacement).unwrap(),
        );
        (root, short, valid)
    }

    /// The live-trial empty action: valid JSON, no patches, no done.
    const EMPTY_ACTION: &str = r#"{"patches":[],"done":false,"abort":null}"#;

    fn empty_action_events(
        events: &std::rc::Rc<std::cell::RefCell<Vec<AgentEventKind>>>,
    ) -> Vec<(String, u32, bool, String)> {
        events
            .borrow()
            .iter()
            .filter_map(|k| match k {
                AgentEventKind::EmptyAction {
                    role,
                    attempt,
                    succeeded,
                    detail,
                } => Some((role.clone(), *attempt, *succeeded, detail.clone())),
                _ => None,
            })
            .collect()
    }

    fn malformed_read_events(
        events: &std::rc::Rc<std::cell::RefCell<Vec<AgentEventKind>>>,
    ) -> Vec<(String, u32, bool, String)> {
        events
            .borrow()
            .iter()
            .filter_map(|k| match k {
                AgentEventKind::MalformedRead {
                    role,
                    attempt,
                    succeeded,
                    detail,
                } => Some((role.clone(), *attempt, *succeeded, detail.clone())),
                _ => None,
            })
            .collect()
    }

    /// A planner for the patch fixture, with plan targets on src/lib.rs.
    fn patch_lib_planner(
        root: &Path,
        port: u16,
    ) -> (
        LiveRouterPlanner,
        std::rc::Rc<std::cell::RefCell<Vec<AgentEventKind>>>,
    ) {
        let (mut planner, events) = repair_planner(root, port);
        planner.plan_targets = vec![Target {
            file: PathBuf::from("src/lib.rs"),
            block_hash: None,
        }];
        (planner, events)
    }

    #[test]
    fn empty_patches_first_then_real_patch_on_reprompt() {
        let (root, short, valid) = patch_lib_root("empty-then-patch");
        let (port, server, bodies) = run_fake_router_capturing(vec![
            (200, chat_body(EMPTY_ACTION)),
            (200, chat_body(&valid)),
        ]);
        let (mut planner, events) = patch_lib_planner(&root, port);
        let session = Session::new();
        let action = planner
            .code_action(&session)
            .expect("the re-prompt patch yields a patch");
        server.join().expect("fake Router thread");
        let bodies = bodies.lock().expect("request recorder");
        assert_eq!(bodies.len(), 2, "bodies: {bodies:?}");
        // The second request is the empty-action re-prompt, not a
        // JSON repair: it names the missing patches and the schema,
        // and offers the abort way out.
        let prompt = user_prompt_of(&bodies[1]);
        assert!(
            prompt.contains("contained no patches"),
            "re-prompt: {prompt}"
        );
        assert!(
            prompt.contains("abort"),
            "re-prompt must offer the abort way out: {prompt}"
        );
        assert!(
            !prompt.contains("corrected"),
            "re-prompt is not a JSON repair: {prompt}"
        );
        // ADR-054: the correction rides on the original code prompt.
        assert_follow_up_carries_original(&prompt, "Add a greet function.", &short);
        let empties = empty_action_events(&events);
        assert_eq!(empties.len(), 1, "events: {:?}", events.borrow());
        assert_eq!(empties[0].0, "code");
        assert_eq!(empties[0].1, 1);
        assert!(empties[0].2);
        assert!(empties[0].3.contains("empty"), "detail: {}", empties[0].3);
        match action {
            Action::Patch { path, op } => {
                assert_eq!(path, PathBuf::from("src/lib.rs"));
                let lib = std::fs::read_to_string(root.join("src/lib.rs")).unwrap();
                let after = crate::patcher::apply_patch(&lib, &op).expect("the patch applies");
                assert!(after.contains("pub fn greet"), "patched file: {after}");
            }
            other => panic!("expected a Patch action, got {other:?}"),
        }
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn empty_patches_twice_aborts_with_the_same_error() {
        let (root, _short, _valid) = patch_lib_root("empty-twice");
        let (port, server, bodies) = run_fake_router_capturing(vec![
            (200, chat_body(EMPTY_ACTION)),
            (200, chat_body(EMPTY_ACTION)),
        ]);
        let (mut planner, events) = patch_lib_planner(&root, port);
        let session = Session::new();
        let action = planner
            .code_action(&session)
            .expect("empty twice still returns an action");
        server.join().expect("fake Router thread");
        let bodies = bodies.lock().expect("request recorder");
        assert_eq!(bodies.len(), 2, "bodies: {bodies:?}");
        let empties = empty_action_events(&events);
        assert_eq!(empties.len(), 1, "events: {:?}", events.borrow());
        assert!(!empties[0].2, "the second empty reply must not succeed");
        match action {
            Action::Abort { reason, .. } => assert_eq!(
                reason, "code returned neither patches nor done:true",
                "the abort error is unchanged"
            ),
            other => panic!("expected the same Abort, got {other:?}"),
        }
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn explicit_abort_is_respected_without_a_reprompt() {
        let (root, _short, _valid) = patch_lib_root("explicit-abort");
        let abort_reply =
            r#"{"patches":[],"done":false,"abort":"the ticket needs a file that does not exist"}"#;
        let (port, server, bodies) = run_fake_router_capturing(vec![(200, chat_body(abort_reply))]);
        let (mut planner, events) = patch_lib_planner(&root, port);
        let session = Session::new();
        let action = planner
            .code_action(&session)
            .expect("an explicit abort returns an action");
        server.join().expect("fake Router thread");
        // Exactly one completion: the abort is a deliberate model
        // decision and is never re-prompted.
        let bodies = bodies.lock().expect("request recorder");
        assert_eq!(bodies.len(), 1, "bodies: {bodies:?}");
        assert!(
            empty_action_events(&events).is_empty(),
            "no empty-action event for an explicit abort: {:?}",
            events.borrow()
        );
        match action {
            Action::Abort { reason, .. } => {
                assert!(reason.contains("does not exist"), "abort reason: {reason}")
            }
            other => panic!("expected the explicit Abort, got {other:?}"),
        }
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn done_on_reprompt_reaches_the_terminal_action() {
        let (root, _short, _valid) = patch_lib_root("done-on-reprompt");
        let (port, server, bodies) = run_fake_router_capturing(vec![
            (200, chat_body(EMPTY_ACTION)),
            (200, chat_body(r#"{"done":true}"#)),
        ]);
        let (mut planner, events) = patch_lib_planner(&root, port);
        let session = Session::new();
        let action = planner
            .code_action(&session)
            .expect("done on the re-prompt reaches the terminal action");
        server.join().expect("fake Router thread");
        let bodies = bodies.lock().expect("request recorder");
        assert_eq!(bodies.len(), 2, "bodies: {bodies:?}");
        assert!(
            empty_action_events(&events)
                .iter()
                .any(|(_, _, succeeded, _)| *succeeded),
            "a successful empty-action event is expected: {:?}",
            events.borrow()
        );
        // No boss plan was made, so the terminal action is the
        // canonical verification (ADR-028); the temp repo has no
        // detectable language, which resolves to Rust.
        match action {
            Action::Verify { command } => assert_eq!(command, "cargo check --all-targets"),
            other => panic!("expected the canonical Verify, got {other:?}"),
        }
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn rewrite_on_reprompt_applies_after_failed_verification() {
        let root = broken_lib_root("rewrite-on-reprompt");
        let reply = rewrite_reply(FIXED_LIB);
        let (port, server, bodies) = run_fake_router_capturing(vec![
            (200, chat_body(EMPTY_ACTION)),
            (200, chat_body(&reply)),
        ]);
        let (mut planner, events) = broken_lib_planner(&root, port);
        fail_verification(&mut planner, RUSTC_UNCLOSED);
        let session = Session::new();
        let action = planner
            .code_action(&session)
            .expect("the rewrite on the re-prompt applies");
        server.join().expect("fake Router thread");
        let bodies = bodies.lock().expect("request recorder");
        assert_eq!(bodies.len(), 2, "bodies: {bodies:?}");
        assert!(
            empty_action_events(&events)
                .iter()
                .any(|(_, _, succeeded, _)| *succeeded),
            "a successful empty-action event is expected: {:?}",
            events.borrow()
        );
        match action {
            Action::Rewrite { path, content, .. } => {
                assert_eq!(path, PathBuf::from("src/lib.rs"));
                assert_eq!(content, FIXED_LIB);
            }
            other => panic!("expected a Rewrite action, got {other:?}"),
        }
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn empty_string_content_is_repaired_by_the_parse_failure_path() {
        let root = temp_root("empty-string-content");
        let (port, server, bodies) = run_fake_router_capturing(vec![
            (200, chat_body("")),
            (200, chat_body(r#"{"done":true}"#)),
        ]);
        let (mut planner, events) = repair_planner(&root, port);
        let session = Session::new();
        let value = planner
            .complete_json(
                "code",
                "do the thing",
                CODE_PATCH_SCHEMA,
                &session,
                EnvelopeKind::CodePatch,
            )
            .expect("the repair output parses");
        assert_eq!(value.get("done").and_then(Value::as_bool), Some(true));
        server.join().expect("fake Router thread");
        // Exactly two completions: the empty reply went down the
        // parse-failure path and got its one JSON repair — no second
        // mechanism is needed for empty content (ADR-030).
        let bodies = bodies.lock().expect("request recorder");
        assert_eq!(bodies.len(), 2, "bodies: {bodies:?}");
        assert!(
            json_repair_events(&events)
                .iter()
                .any(|(_, _, succeeded, _)| *succeeded),
            "a successful repair event is expected: {:?}",
            events.borrow()
        );
        assert!(
            empty_action_events(&events).is_empty(),
            "empty content is not an empty action: {:?}",
            events.borrow()
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn null_json_reply_gets_the_empty_action_reprompt() {
        let (root, _short, valid) = patch_lib_root("null-reply");
        let (port, server, bodies) =
            run_fake_router_capturing(vec![(200, chat_body("null")), (200, chat_body(&valid))]);
        let (mut planner, events) = patch_lib_planner(&root, port);
        let session = Session::new();
        let action = planner
            .code_action(&session)
            .expect("the re-prompt patch yields a patch");
        server.join().expect("fake Router thread");
        // The literal `null` parses as JSON null, so it never trips
        // the parse-failure repair — it trips the empty-action
        // re-prompt instead (ADR-030).
        let bodies = bodies.lock().expect("request recorder");
        assert_eq!(bodies.len(), 2, "bodies: {bodies:?}");
        assert!(
            json_repair_events(&events).is_empty(),
            "no JSON repair for a reply that parses: {:?}",
            events.borrow()
        );
        let empties = empty_action_events(&events);
        assert_eq!(empties.len(), 1, "events: {:?}", events.borrow());
        assert!(empties[0].2);
        assert!(empties[0].3.contains("null"), "detail: {}", empties[0].3);
        match action {
            Action::Patch { path, .. } => assert_eq!(path, PathBuf::from("src/lib.rs")),
            other => panic!("expected a Patch action, got {other:?}"),
        }
        let _ = std::fs::remove_dir_all(&root);
    }

    /// The live missing-context abort phrasings (ADR-041): the model
    /// refusing because it believes no task/ticket context was
    /// inlined, while the TASK section carried the full task text.
    const MISSING_CONTEXT_ABORT_1: &str = r#"{"patches":[],"done":false,"abort":"No TASK/ticket context was inlined in the prompt; I cannot identify target files, block hashes, or files_allowed. Please provide the active ticket."}"#;
    const MISSING_CONTEXT_ABORT_2: &str = r#"{"patches":[],"done":false,"abort":"No active ticket or task specification was included in the prompt. The supplied src/lib.rs block alone does not define the required change, so any patch would be a guess."}"#;
    const MISSING_CONTEXT_ABORT_3: &str = r#"{"patches":[],"done":false,"abort":"No active ticket/TASK section is present in this prompt; only the constitution guardrails were supplied. Without the ticket I cannot identify authorized targets."}"#;
    const MISSING_CONTEXT_ABORT_4A: &str = r#"{"patches":[],"done":false,"abort":"Cannot proceed: .ai/active_task.md context is not available in this conversation, so no active ticket, files_allowed, or target block hashes are known to patch"}"#;
    const MISSING_CONTEXT_ABORT_4B: &str = r#"{"patches":[],"done":false,"abort":"No active task context available; cannot determine files_allowed or target block hashes. Must read .ai/active_task.md before producing patches."}"#;
    /// The expense-cli phrasing (ADR-043): run-1a96dff557015664 and
    /// run-e25a398454c99573 both aborted this way after a successful
    /// context read, then answered the abort re-prompt with an empty
    /// reply and died — the composition gap ADR-043 closes.
    const MISSING_CONTEXT_ABORT_5: &str = r#"{"patches":[],"done":false,"abort":"No active ticket/TASK was inlined in the prompt, so there is no specification or authorized target block to implement."}"#;
    /// The expense-cli run-5 phrasing (ADR-044,
    /// run-a21b570cb4ce02da): the read worked, the abort re-prompt
    /// fired (then with the ADR-043 task opening quoted), and the reply was this
    /// same missing-context abort again — the refusal loop a
    /// re-prompt cannot break, answered by switching models.
    const MISSING_CONTEXT_ABORT_6: &str = r#"{"patches":[],"done":false,"abort":"No TASK section/ticket is present in the prompt I received; only harness surface system prompts (c1-c8) were provided, so there is no specification to implement."}"#;
    /// The expense-cli run-6 phrasings (ADR-045,
    /// run-be85f987939bf717): the first abort matched the exact
    /// markers and the re-prompt fired, but the second slipped
    /// every marker — "no inlined task/ticket" is not "no
    /// task/ticket", "task/ticket section" is not "no task
    /// section" — so it was respected as legitimate and the run
    /// died with the ADR-044 fallback untried.
    const MISSING_CONTEXT_ABORT_7A: &str = r#"{"patches":[],"done":false,"abort":"Active ticket/TASK not provided in the prompt: no target block or required change to src/lib.rs can be determined, so I will not fabricate a production edit. Provide the ticket and target block to proceed."}"#;
    const MISSING_CONTEXT_ABORT_7B: &str = r#"{"patches":[],"done":false,"abort":"The prompt contains only harness surface system prompts (c1-c8); no inlined TASK/ticket section, target files, or block hashes are present, so there is nothing concrete to implement."}"#;

    /// `FallbackUsed` events as `(role, failed_model, reason,
    /// next_model)`.
    fn fallback_events(
        events: &std::rc::Rc<std::cell::RefCell<Vec<AgentEventKind>>>,
    ) -> Vec<(String, String, String, String)> {
        events
            .borrow()
            .iter()
            .filter_map(|k| match k {
                AgentEventKind::FallbackUsed {
                    role,
                    failed_model,
                    reason,
                    next_model,
                } => Some((
                    role.clone(),
                    failed_model.clone(),
                    reason.clone(),
                    next_model.clone(),
                )),
                _ => None,
            })
            .collect()
    }

    /// The model each captured request was addressed to, in order.
    fn models_of(bodies: &[String]) -> Vec<String> {
        bodies
            .iter()
            .map(|body| {
                let value: Value = serde_json::from_str(body).expect("captured body is JSON");
                value["model"]
                    .as_str()
                    .expect("request names its model")
                    .to_string()
            })
            .collect()
    }

    fn abort_reprompt_events(
        events: &std::rc::Rc<std::cell::RefCell<Vec<AgentEventKind>>>,
    ) -> Vec<(String, u32, bool, String)> {
        events
            .borrow()
            .iter()
            .filter_map(|k| match k {
                AgentEventKind::AbortReprompt {
                    role,
                    attempt,
                    succeeded,
                    detail,
                } => Some((role.clone(), *attempt, *succeeded, detail.clone())),
                _ => None,
            })
            .collect()
    }

    #[test]
    fn missing_context_abort_then_real_patch_on_reprompt() {
        let (root, short, valid) = patch_lib_root("abort-then-patch");
        let (port, server, bodies) = run_fake_router_capturing(vec![
            (200, chat_body(MISSING_CONTEXT_ABORT_1)),
            (200, chat_body(&valid)),
        ]);
        let (mut planner, events) = patch_lib_planner(&root, port);
        let session = Session::new();
        let action = planner
            .code_action(&session)
            .expect("the re-prompt patch yields a patch");
        server.join().expect("fake Router thread");
        let bodies = bodies.lock().expect("request recorder");
        assert_eq!(bodies.len(), 2, "bodies: {bodies:?}");
        // The second request is the abort re-prompt: it states the
        // TASK section is inlined and tells the model not to repeat
        // the missing-context claim (ADR-044: the old "a second
        // abort will be respected" promise is no longer true when a
        // fallback candidate remains, so the prompt no longer makes
        // it).
        let prompt = user_prompt_of(&bodies[1]);
        assert!(
            prompt.contains("TASK section IS inlined"),
            "re-prompt: {prompt}"
        );
        assert!(
            prompt.contains("do not repeat the missing-context claim"),
            "re-prompt: {prompt}"
        );
        assert!(
            !prompt.contains("second abort will be respected"),
            "re-prompt must not promise what ADR-044 changed: {prompt}"
        );
        // ADR-054: the correction rides on the original code
        // prompt, so the TASK section the re-prompt asserts is
        // inlined actually is — in this very prompt.
        assert_follow_up_carries_original(&prompt, "Add a greet function.", &short);
        let reprompts = abort_reprompt_events(&events);
        assert_eq!(reprompts.len(), 1, "events: {:?}", events.borrow());
        assert_eq!(reprompts[0].0, "code");
        assert_eq!(reprompts[0].1, 1);
        assert!(reprompts[0].2, "the patch means the re-prompt worked");
        assert!(
            reprompts[0].3.contains("No TASK/ticket context"),
            "detail names the claim: {}",
            reprompts[0].3
        );
        match action {
            Action::Patch { path, op } => {
                assert_eq!(path, PathBuf::from("src/lib.rs"));
                let lib = std::fs::read_to_string(root.join("src/lib.rs")).unwrap();
                let after = crate::patcher::apply_patch(&lib, &op).expect("the patch applies");
                assert!(after.contains("pub fn greet"), "patched file: {after}");
            }
            other => panic!("expected a Patch action, got {other:?}"),
        }
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn missing_context_abort_twice_is_respected() {
        // No fallback chain is configured for this planner, so
        // ADR-044 changes nothing here: the second abort is
        // respected verbatim, exactly as before. This pins the
        // no-candidate behaviour the refusal fallback must not
        // disturb.
        let (root, _short, _valid) = patch_lib_root("abort-twice");
        let (port, server, bodies) = run_fake_router_capturing(vec![
            (200, chat_body(MISSING_CONTEXT_ABORT_2)),
            (200, chat_body(MISSING_CONTEXT_ABORT_2)),
        ]);
        let (mut planner, events) = patch_lib_planner(&root, port);
        let session = Session::new();
        let action = planner
            .code_action(&session)
            .expect("a second abort still returns an action");
        server.join().expect("fake Router thread");
        // Exactly two completions: the abort and the one re-prompt.
        // The empty-action budget is not spent on a second abort
        // (ADR-043 composition does not resurrect it).
        let bodies = bodies.lock().expect("request recorder");
        assert_eq!(bodies.len(), 2, "bodies: {bodies:?}");
        assert!(
            empty_action_events(&events).is_empty(),
            "no empty-action re-prompt for a second abort: {:?}",
            events.borrow()
        );
        assert!(
            fallback_events(&events).is_empty(),
            "no fallback without a configured chain: {:?}",
            events.borrow()
        );
        let reprompts = abort_reprompt_events(&events);
        assert_eq!(reprompts.len(), 1, "events: {:?}", events.borrow());
        assert!(!reprompts[0].2, "the second abort must not succeed");
        match action {
            Action::Abort {
                reason,
                stop_reason,
            } => {
                assert_eq!(
                    reason,
                    "No active ticket or task specification was included in the prompt. The supplied src/lib.rs block alone does not define the required change, so any patch would be a guess.",
                    "the second abort is respected with the same error shape"
                );
                // ADR-061: the one candidate there was exhausted
                // its refusal, so the abort carries the structured
                // classification for the engine to surface.
                assert_eq!(stop_reason, Some(StopReason::RefusalExhausted));
            }
            other => panic!("expected the respected Abort, got {other:?}"),
        }
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn legitimate_abort_is_not_reprompted() {
        let (root, _short, _valid) = patch_lib_root("legitimate-abort");
        let abort_reply = r#"{"patches":[],"done":false,"abort":"the task is impossible because the file is read-only"}"#;
        let (port, server, bodies) = run_fake_router_capturing(vec![(200, chat_body(abort_reply))]);
        let (mut planner, events) = patch_lib_planner(&root, port);
        // A fallback chain is configured (ADR-044): a legitimate
        // abort must still never walk it.
        planner
            .config
            .role_fallbacks
            .insert("code".to_string(), vec!["fallback-model".to_string()]);
        let session = Session::new();
        let action = planner
            .code_action(&session)
            .expect("a legitimate abort returns an action");
        server.join().expect("fake Router thread");
        // Exactly one completion: a substantive refusal is never
        // re-prompted, and no abort-reprompt event fires.
        let bodies = bodies.lock().expect("request recorder");
        assert_eq!(bodies.len(), 1, "bodies: {bodies:?}");
        assert!(
            abort_reprompt_events(&events).is_empty(),
            "no abort-reprompt event for a legitimate abort: {:?}",
            events.borrow()
        );
        assert!(
            fallback_events(&events).is_empty(),
            "no fallback for a legitimate abort: {:?}",
            events.borrow()
        );
        assert_eq!(planner.active_model("code"), "code-model");
        match action {
            Action::Abort { reason, .. } => {
                assert!(reason.contains("read-only"), "abort reason: {reason}")
            }
            other => panic!("expected the legitimate Abort, got {other:?}"),
        }
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn missing_context_abort_respected_when_no_task_inlined() {
        let (root, _short, _valid) = patch_lib_root("abort-no-task");
        // No task_prompt (the fixture planner sets none) and no
        // ticket file: the TASK section carries only the fallback
        // placeholder, so the missing-context claim is effectively
        // true and the abort is respected immediately.
        std::fs::remove_file(root.join(".ai/active_task.md")).unwrap();
        let (port, server, bodies) =
            run_fake_router_capturing(vec![(200, chat_body(MISSING_CONTEXT_ABORT_3))]);
        let (mut planner, events) = patch_lib_planner(&root, port);
        // A fallback chain is configured (ADR-044): with no task
        // inlined the claim is effectively true, so neither the
        // re-prompt nor the fallback may fire.
        planner
            .config
            .role_fallbacks
            .insert("code".to_string(), vec!["fallback-model".to_string()]);
        let session = Session::new();
        let action = planner
            .code_action(&session)
            .expect("the abort returns an action");
        server.join().expect("fake Router thread");
        let bodies = bodies.lock().expect("request recorder");
        assert_eq!(bodies.len(), 1, "bodies: {bodies:?}");
        assert!(
            abort_reprompt_events(&events).is_empty(),
            "no re-prompt when no real task was inlined: {:?}",
            events.borrow()
        );
        assert!(
            fallback_events(&events).is_empty(),
            "no fallback when no real task was inlined: {:?}",
            events.borrow()
        );
        assert_eq!(planner.active_model("code"), "code-model");
        match action {
            Action::Abort { reason, .. } => assert!(
                reason.contains("No active ticket/TASK section"),
                "abort reason: {reason}"
            ),
            other => panic!("expected the respected Abort, got {other:?}"),
        }
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn empty_then_missing_context_abort_still_gets_the_abort_reprompt() {
        // The live todo-resume2 shape: an empty action, then the
        // empty-action re-prompt's decisive answer is a
        // missing-context abort. The two one-shot budgets compose:
        // the abort re-prompt still fires, and the patch lands.
        let (root, _short, valid) = patch_lib_root("empty-abort-patch");
        let (port, server, bodies) = run_fake_router_capturing(vec![
            (200, chat_body(EMPTY_ACTION)),
            (200, chat_body(MISSING_CONTEXT_ABORT_4A)),
            (200, chat_body(&valid)),
        ]);
        let (mut planner, events) = patch_lib_planner(&root, port);
        let session = Session::new();
        let action = planner
            .code_action(&session)
            .expect("the abort re-prompt patch yields a patch");
        server.join().expect("fake Router thread");
        let bodies = bodies.lock().expect("request recorder");
        assert_eq!(bodies.len(), 3, "bodies: {bodies:?}");
        assert_eq!(empty_action_events(&events).len(), 1);
        let reprompts = abort_reprompt_events(&events);
        assert_eq!(reprompts.len(), 1, "events: {:?}", events.borrow());
        assert!(reprompts[0].2);
        match action {
            Action::Patch { path, .. } => assert_eq!(path, PathBuf::from("src/lib.rs")),
            other => panic!("expected a Patch action, got {other:?}"),
        }
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn missing_context_abort_then_empty_twice_dies_with_the_same_error() {
        // Deliberately updated for ADR-043 (was
        // `abort_reprompt_empty_reply_aborts_with_the_same_error`):
        // an empty reply to the abort re-prompt now spends the
        // still-unspent empty-action budget instead of dying at
        // once. Empty twice still dies with the unchanged Empty-arm
        // error, after exactly the bounded completions, and both
        // events record their own re-prompt as not having let the
        // run proceed.
        let (root, _short, _valid) = patch_lib_root("abort-empty-empty");
        let (port, server, bodies) = run_fake_router_capturing(vec![
            (200, chat_body(MISSING_CONTEXT_ABORT_4B)),
            (200, chat_body(EMPTY_ACTION)),
            (200, chat_body(EMPTY_ACTION)),
        ]);
        let (mut planner, events) = patch_lib_planner(&root, port);
        let session = Session::new();
        let action = planner
            .code_action(&session)
            .expect("the empty replies still return an action");
        server.join().expect("fake Router thread");
        // Abort, abort re-prompt (empty), empty-action re-prompt
        // (empty again): three completions, no more.
        let bodies = bodies.lock().expect("request recorder");
        assert_eq!(bodies.len(), 3, "bodies: {bodies:?}");
        let reprompts = abort_reprompt_events(&events);
        assert_eq!(reprompts.len(), 1, "events: {:?}", events.borrow());
        assert!(!reprompts[0].2, "an empty reply is not a success");
        let empties = empty_action_events(&events);
        assert_eq!(empties.len(), 1, "events: {:?}", events.borrow());
        assert!(!empties[0].2, "the second empty is not a success");
        match action {
            Action::Abort { reason, .. } => assert_eq!(
                reason, "code returned neither patches nor done:true",
                "the empty error is unchanged"
            ),
            other => panic!("expected the same Abort, got {other:?}"),
        }
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn read_then_missing_context_abort_then_empty_then_patch_composes() {
        // The expense-cli live shape (ADR-043), twice in a row:
        // run-1a96dff557015664 and run-e25a398454c99573 read a
        // context file successfully, aborted claiming no ticket was
        // inlined, answered the abort re-prompt with an empty reply,
        // and died — even though the empty-action budget was unspent.
        // Now the empty reply spends that budget and the patch lands.
        let (root, _short, valid) = patch_lib_root("read-abort-empty-patch");
        let read = read_reply("src/lib.rs", None);
        let (port, server, bodies) = run_fake_router_capturing(vec![
            (200, chat_body(&read)),
            (200, chat_body(MISSING_CONTEXT_ABORT_5)),
            (200, chat_body(EMPTY_ACTION)),
            (200, chat_body(&valid)),
        ]);
        let (mut planner, events) = patch_lib_planner(&root, port);
        let session = Session::new();
        let action = planner
            .code_action(&session)
            .expect("the composed re-prompts yield a patch");
        server.join().expect("fake Router thread");
        let bodies = bodies.lock().expect("request recorder");
        assert_eq!(bodies.len(), 4, "bodies: {bodies:?}");
        // ADR-054: the abort re-prompt repeats the original code
        // prompt, TASK section included — the proof the claim is
        // false is in the prompt itself (the ADR-043 opening
        // quote is superseded).
        let abort_prompt = user_prompt_of(&bodies[2]);
        assert!(
            abort_prompt.contains("TASK\nAdd a greet function."),
            "abort re-prompt carries the TASK: {abort_prompt}"
        );
        assert!(
            !abort_prompt.contains("it begins:"),
            "the ADR-043 opening quote is gone: {abort_prompt}"
        );
        // The empty-action re-prompt follows it, naming the missing
        // patches.
        let empty_prompt = user_prompt_of(&bodies[3]);
        assert!(
            empty_prompt.contains("contained no patches"),
            "empty re-prompt: {empty_prompt}"
        );
        assert_eq!(code_read_events(&events).len(), 1);
        let reprompts = abort_reprompt_events(&events);
        assert_eq!(reprompts.len(), 1, "events: {:?}", events.borrow());
        assert!(
            !reprompts[0].2,
            "the abort re-prompt's own reply was empty — not a success"
        );
        let empties = empty_action_events(&events);
        assert_eq!(empties.len(), 1, "events: {:?}", events.borrow());
        assert!(empties[0].2, "the empty re-prompt produced the patch");
        match action {
            Action::Patch { path, op } => {
                assert_eq!(path, PathBuf::from("src/lib.rs"));
                let lib = std::fs::read_to_string(root.join("src/lib.rs")).unwrap();
                let after = crate::patcher::apply_patch(&lib, &op).expect("the patch applies");
                assert!(after.contains("pub fn greet"), "patched file: {after}");
            }
            other => panic!("expected a Patch action, got {other:?}"),
        }
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn empty_then_missing_context_abort_then_empty_dies_with_the_same_error() {
        // The symmetric bound (ADR-043): the empty budget is spent
        // first, the abort re-prompt's reply is empty, and there is
        // no second empty-action re-prompt — the run dies with the
        // unchanged Empty-arm error after exactly three completions.
        let (root, _short, _valid) = patch_lib_root("empty-abort-empty");
        let (port, server, bodies) = run_fake_router_capturing(vec![
            (200, chat_body(EMPTY_ACTION)),
            (200, chat_body(MISSING_CONTEXT_ABORT_5)),
            (200, chat_body(EMPTY_ACTION)),
        ]);
        let (mut planner, events) = patch_lib_planner(&root, port);
        let session = Session::new();
        let action = planner
            .code_action(&session)
            .expect("the empty reply still returns an action");
        server.join().expect("fake Router thread");
        let bodies = bodies.lock().expect("request recorder");
        assert_eq!(bodies.len(), 3, "bodies: {bodies:?}");
        let empties = empty_action_events(&events);
        assert_eq!(empties.len(), 1, "events: {:?}", events.borrow());
        assert!(
            empties[0].2,
            "the empty re-prompt got a decisive abort answer"
        );
        let reprompts = abort_reprompt_events(&events);
        assert_eq!(reprompts.len(), 1, "events: {:?}", events.borrow());
        assert!(!reprompts[0].2, "an empty reply is not a success");
        match action {
            Action::Abort { reason, .. } => assert_eq!(
                reason, "code returned neither patches nor done:true",
                "the empty error is unchanged"
            ),
            other => panic!("expected the same Abort, got {other:?}"),
        }
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn abort_reprompt_carries_the_full_original_prompt() {
        // ADR-054 supersedes the ADR-043 task-opening quote: the
        // abort re-prompt repeats the original code prompt
        // verbatim, so the whole TASK — every line, untruncated —
        // and the exact blocks are in the prompt above the
        // correction. Completions are stateless; without the
        // repeat, the missing-context claim the model just made
        // would be true of the re-prompt itself.
        let (root, short, valid) = patch_lib_root("abort-full-prompt");
        let first_line = "Build the expense tracker CLI: add, list, total and remove commands over a plain-text store, pure std only, unit tests included, verify with cargo test.";
        assert!(
            first_line.chars().count() > 120,
            "fixture line exceeds the old ADR-043 quote cap"
        );
        let task = format!("{first_line}\nSecond line marker ZQXW is part of the task.");
        std::fs::write(root.join(".ai/active_task.md"), &task).unwrap();
        let (port, server, bodies) = run_fake_router_capturing(vec![
            (200, chat_body(MISSING_CONTEXT_ABORT_5)),
            (200, chat_body(&valid)),
        ]);
        let (mut planner, _events) = patch_lib_planner(&root, port);
        let session = Session::new();
        let action = planner
            .code_action(&session)
            .expect("the re-prompt patch yields a patch");
        server.join().expect("fake Router thread");
        let bodies = bodies.lock().expect("request recorder");
        assert_eq!(bodies.len(), 2, "bodies: {bodies:?}");
        let prompt = user_prompt_of(&bodies[1]);
        assert_follow_up_carries_original(&prompt, first_line, &short);
        assert!(
            prompt.contains("ZQXW"),
            "later task lines are present, not quoted away: {prompt}"
        );
        assert!(
            !prompt.contains("it begins:"),
            "the ADR-043 opening quote is gone: {prompt}"
        );
        match action {
            Action::Patch { path, .. } => assert_eq!(path, PathBuf::from("src/lib.rs")),
            other => panic!("expected a Patch action, got {other:?}"),
        }
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn expense_read_follow_up_carries_context_and_run_finishes_ok() {
        // The expense-cli2 resume4 shape (ADR-054), replayed:
        // the Boss correctly plans the report/main stubs, the
        // code role reads src/model.rs for the Expense struct
        // first — and before this fix the read-follow-up prompt
        // carried only the read block, so the model's refusal
        // ("Only the existing Expense struct block was supplied,
        // so there is no authorized edit to implement") was
        // factually correct and the segment died. Now the
        // follow-up repeats the original code prompt above the
        // read content, the model patches both stubs, the gate
        // passes, the completion review accepts, and the run
        // finishes ok.
        let root = temp_root("follow-up-expense");
        std::fs::write(
            root.join("Cargo.toml"),
            "[package]\nname = \"expense\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
        )
        .unwrap();
        std::fs::create_dir_all(root.join("src")).unwrap();
        std::fs::write(
            root.join("src/lib.rs"),
            "pub mod model;\npub mod report;\npub mod store;\n",
        )
        .unwrap();
        std::fs::write(
            root.join("src/model.rs"),
            "pub struct Expense {\n    pub category: String,\n    pub cents: i64,\n}\n",
        )
        .unwrap();
        std::fs::write(
            root.join("src/store.rs"),
            "pub fn load() -> Vec<String> {\n    Vec::new()\n}\n",
        )
        .unwrap();
        let main_stub = "fn main() {}\n";
        let report_stub = "// Reporting goes here.\n";
        std::fs::write(root.join("src/main.rs"), main_stub).unwrap();
        std::fs::write(root.join("src/report.rs"), report_stub).unwrap();
        let task = "Build the expense CLI with add, list, total and remove commands and \
                    per-category totals. Files: src/main.rs, src/model.rs, src/store.rs, \
                    src/report.rs, src/lib.rs. Verify with cargo test.";
        std::fs::write(root.join(".ai/active_task.md"), task).unwrap();
        let short = |content: &str| {
            let block = segment_blocks(content).first().cloned().unwrap();
            format!("{:04X}", (block.hash >> 48) as u16)
        };
        let main_replacement = "fn main() {\n    let args: Vec<String> = std::env::args().collect();\n    match args.get(1).map(String::as_str) {\n        Some(\"add\") | Some(\"list\") | Some(\"total\") | Some(\"remove\") => println!(\"ok\"),\n        _ => println!(\"usage: add|list|total|remove\"),\n    }\n}";
        let report_replacement =
            "pub fn category_totals() -> Vec<(String, i64)> {\n    Vec::new()\n}";
        let code_patches = format!(
            "{{\"patches\":[{{\"file\":\"src/report.rs\",\"target_hash\":\"{}\",\"replacement\":{}}},{{\"file\":\"src/main.rs\",\"target_hash\":\"{}\",\"replacement\":{}}}],\"done\":false,\"abort\":null}}",
            short(report_stub),
            serde_json::to_string(report_replacement).unwrap(),
            short(main_stub),
            serde_json::to_string(main_replacement).unwrap(),
        );
        let boss_plan = r#"{"files":["src/report.rs","src/main.rs"],"verify":"cargo check --all-targets","done":false}"#;
        let read_model = read_reply("src/model.rs", None);
        let (port, server, bodies) = run_fake_router_capturing(vec![
            (200, chat_body(boss_plan)),
            (200, chat_body(&read_model)),
            (200, chat_body(&code_patches)),
            (200, chat_body(REVIEW_ACCEPT)),
        ]);
        let (mut planner, events) = review_planner(&root, port);
        let mut engine = crate::engine::Engine::new(&root);
        let mut session = Session::new();
        let records = engine
            .run(&mut session, &mut planner)
            .expect("the run patches the stubs and ends ok");
        server.join().expect("fake Router thread");
        let bodies = bodies.lock().expect("request recorder");
        assert_eq!(bodies.len(), 4, "bodies: {bodies:?}");
        // The read follow-up (third request) carries the whole
        // original code prompt above the read content: TASK,
        // STEP SCOPE naming the stubs, both target hashes, and
        // the Expense struct it asked for.
        let follow_up = user_prompt_of(&bodies[2]);
        assert_follow_up_carries_original(
            &follow_up,
            "Build the expense CLI with add, list, total and remove commands",
            &short(report_stub),
        );
        assert!(
            follow_up.contains(&short(main_stub)),
            "follow-up must carry the main target hash: {follow_up}"
        );
        assert!(
            follow_up.contains("files: src/report.rs, src/main.rs"),
            "follow-up STEP SCOPE must name this step's files: {follow_up}"
        );
        assert!(
            follow_up.contains("READ FILE src/model.rs"),
            "follow-up must inline the requested file: {follow_up}"
        );
        assert!(
            follow_up.contains("pub struct Expense"),
            "follow-up must carry the read content: {follow_up}"
        );
        // The stubs were really patched and the review accepted.
        let main = std::fs::read_to_string(root.join("src/main.rs")).unwrap();
        assert!(
            main.contains("usage: add|list|total|remove"),
            "main: {main}"
        );
        let report = std::fs::read_to_string(root.join("src/report.rs")).unwrap();
        assert!(report.contains("category_totals"), "report: {report}");
        let reviews = completion_review_events(&events);
        assert_eq!(reviews.len(), 1, "events: {:?}", events.borrow());
        assert!(reviews[0].1, "the review accepts: {reviews:?}");
        assert!(
            !records.is_empty(),
            "the run recorded its steps: {records:?}"
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn expense_two_block_reads_accumulate_and_run_finishes_ok() {
        // The expense-cli2 resume5 shape (ADR-055), replayed:
        // ADR-054 ended the refusals, and the model then gathered
        // context block by block — model.rs CABD, model.rs 530C,
        // store.rs 1ED1, model.rs 530C again — because each
        // follow-up carried only the latest read and a named
        // block inlined only that block; the fifth ask died on
        // the round cap. Now a block read in a small file inlines
        // the whole file, and every follow-up repeats all reads
        // so far: two rounds gather model + store, the stubs are
        // patched, the gate passes, the review accepts, `ok`.
        let root = temp_root("accumulate-expense");
        std::fs::write(
            root.join("Cargo.toml"),
            "[package]\nname = \"expense\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
        )
        .unwrap();
        std::fs::create_dir_all(root.join("src")).unwrap();
        std::fs::write(
            root.join("src/lib.rs"),
            "pub mod model;\npub mod report;\npub mod store;\n",
        )
        .unwrap();
        let model = "pub struct Expense {\n    pub category: String,\n    pub cents: i64,\n}\n";
        std::fs::write(root.join("src/model.rs"), model).unwrap();
        let store = "pub fn load() -> Vec<String> {\n    Vec::new()\n}\n";
        std::fs::write(root.join("src/store.rs"), store).unwrap();
        let main_stub = "fn main() {}\n";
        let report_stub = "// Reporting goes here.\n";
        std::fs::write(root.join("src/main.rs"), main_stub).unwrap();
        std::fs::write(root.join("src/report.rs"), report_stub).unwrap();
        let task = "Build the expense CLI with add, list, total and remove commands and \
                    per-category totals. Files: src/main.rs, src/model.rs, src/store.rs, \
                    src/report.rs, src/lib.rs. Verify with cargo test.";
        std::fs::write(root.join(".ai/active_task.md"), task).unwrap();
        let short = |content: &str| {
            let block = segment_blocks(content).first().cloned().unwrap();
            format!("{:04X}", (block.hash >> 48) as u16)
        };
        let main_replacement = "fn main() {\n    let args: Vec<String> = std::env::args().collect();\n    match args.get(1).map(String::as_str) {\n        Some(\"add\") | Some(\"list\") | Some(\"total\") | Some(\"remove\") => println!(\"ok\"),\n        _ => println!(\"usage: add|list|total|remove\"),\n    }\n}";
        let report_replacement =
            "pub fn category_totals() -> Vec<(String, i64)> {\n    Vec::new()\n}";
        let code_patches = format!(
            "{{\"patches\":[{{\"file\":\"src/report.rs\",\"target_hash\":\"{}\",\"replacement\":{}}},{{\"file\":\"src/main.rs\",\"target_hash\":\"{}\",\"replacement\":{}}}],\"done\":false,\"abort\":null}}",
            short(report_stub),
            serde_json::to_string(report_replacement).unwrap(),
            short(main_stub),
            serde_json::to_string(main_replacement).unwrap(),
        );
        let boss_plan = r#"{"files":["src/report.rs","src/main.rs"],"verify":"cargo check --all-targets","done":false}"#;
        // Block reads, as live: the model names one block of
        // each context file.
        let read_model = read_reply("src/model.rs", Some(&short(model)));
        let read_store = read_reply("src/store.rs", Some(&short(store)));
        let (port, server, bodies) = run_fake_router_capturing(vec![
            (200, chat_body(boss_plan)),
            (200, chat_body(&read_model)),
            (200, chat_body(&read_store)),
            (200, chat_body(&code_patches)),
            (200, chat_body(REVIEW_ACCEPT)),
        ]);
        let (mut planner, events) = review_planner(&root, port);
        let mut engine = crate::engine::Engine::new(&root);
        let mut session = Session::new();
        let records = engine
            .run(&mut session, &mut planner)
            .expect("the run patches the stubs and ends ok");
        server.join().expect("fake Router thread");
        let bodies = bodies.lock().expect("request recorder");
        assert_eq!(bodies.len(), 5, "bodies: {bodies:?}");
        // Round 1's follow-up: the whole model.rs, labelled as
        // such, though only one block was named.
        let first = user_prompt_of(&bodies[2]);
        assert!(
            first.contains("READ FILE src/model.rs (whole file,"),
            "a block read in a small file inlines it whole: {first}"
        );
        assert!(
            first.contains(&format!("you asked for block {}", short(model))),
            "the label names the asked-for block: {first}"
        );
        assert!(
            first.contains("pub struct Expense"),
            "first follow-up carries the model: {first}"
        );
        // Round 2's follow-up: store.rs whole, and model.rs
        // still there — accumulated, in ask order, on top of the
        // original code prompt.
        let second = user_prompt_of(&bodies[3]);
        assert_follow_up_carries_original(
            &second,
            "Build the expense CLI with add, list, total and remove commands",
            &short(report_stub),
        );
        assert!(
            second.contains("READ FILE src/store.rs (whole file,"),
            "the store block read inlines it whole: {second}"
        );
        assert!(
            second.contains("pub fn load"),
            "second follow-up carries the store: {second}"
        );
        let model_at = second
            .find("READ FILE src/model.rs")
            .expect("round 1 section kept");
        let store_at = second
            .find("READ FILE src/store.rs")
            .expect("round 2 section present");
        assert!(
            model_at < store_at,
            "sections accumulate in ask order: {second}"
        );
        assert!(
            second.contains("pub struct Expense"),
            "round 1 content survives into round 2's prompt: {second}"
        );
        // The stubs were really patched and the review accepted.
        let main = std::fs::read_to_string(root.join("src/main.rs")).unwrap();
        assert!(
            main.contains("usage: add|list|total|remove"),
            "main: {main}"
        );
        let report = std::fs::read_to_string(root.join("src/report.rs")).unwrap();
        assert!(report.contains("category_totals"), "report: {report}");
        let reviews = completion_review_events(&events);
        assert_eq!(reviews.len(), 1, "events: {:?}", events.borrow());
        assert!(reviews[0].1, "the review accepts: {reviews:?}");
        assert!(
            !records.is_empty(),
            "the run recorded its steps: {records:?}"
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn refusal_loop_falls_back_and_stays_on_the_fallback() {
        // The expense-cli run-5 shape (ADR-044,
        // run-a21b570cb4ce02da): the read works, the model aborts
        // claiming no TASK was inlined, the abort re-prompt fires
        // with the task opening quoted (ADR-043, since superseded by ADR-054) — and the reply is the same
        // missing-context abort again. Re-prompting this model a
        // third time would not break the loop; the role advances
        // to the next candidate and the step's original code call
        // is re-issued on it.
        let (root, _short, valid) = patch_lib_root("refusal-fallback");
        let read = read_reply("src/lib.rs", None);
        let (port, server, bodies) = run_fake_router_capturing(vec![
            (200, chat_body(&read)),
            (200, chat_body(MISSING_CONTEXT_ABORT_6)),
            (200, chat_body(MISSING_CONTEXT_ABORT_6)),
            (200, chat_body(&valid)),
            // The next step's code call: stickiness means it goes
            // to the fallback first, not back to the refusing model.
            (200, chat_body(&valid)),
        ]);
        let (mut planner, events) = patch_lib_planner(&root, port);
        planner
            .config
            .role_fallbacks
            .insert("code".to_string(), vec!["fallback-model".to_string()]);
        let session = Session::new();
        let action = planner
            .code_action(&session)
            .expect("the fallback model's patch yields a patch");
        // A later step (targets re-planned on the same file; the
        // file on disk is unchanged, so the same patch is valid).
        planner.plan_targets = vec![Target {
            file: PathBuf::from("src/lib.rs"),
            block_hash: None,
        }];
        let next_action = planner
            .code_action(&session)
            .expect("the next step also patches");
        server.join().expect("fake Router thread");
        let bodies = bodies.lock().expect("request recorder");
        assert_eq!(bodies.len(), 5, "bodies: {bodies:?}");
        assert_eq!(
            models_of(&bodies),
            vec![
                "code-model",
                "code-model",
                "code-model",
                "fallback-model",
                "fallback-model"
            ],
            "read, abort, abort re-prompt on the primary; the re-issued \
             call and the next step on the fallback"
        );
        // The re-issued call is the step's original code prompt —
        // TASK section and exact blocks — not another re-prompt
        // addressed to a model that never refused.
        let reissued = user_prompt_of(&bodies[3]);
        assert!(
            reissued.contains("EXACT BLOCKS TO EDIT"),
            "re-issued prompt: {reissued}"
        );
        assert!(
            !reissued.contains("Your previous reply aborted"),
            "re-issued prompt is not an abort re-prompt: {reissued}"
        );
        let fallbacks = fallback_events(&events);
        assert_eq!(fallbacks.len(), 1, "events: {:?}", events.borrow());
        assert_eq!(fallbacks[0].0, "code");
        assert_eq!(fallbacks[0].1, "code-model");
        assert_eq!(fallbacks[0].3, "fallback-model");
        assert!(
            fallbacks[0]
                .2
                .starts_with("missing-context abort after re-prompt: No TASK section/ticket"),
            "fallback reason names the refusal loop: {}",
            fallbacks[0].2
        );
        let reprompts = abort_reprompt_events(&events);
        assert_eq!(reprompts.len(), 1, "events: {:?}", events.borrow());
        assert!(
            !reprompts[0].2,
            "the re-prompt was answered with the same abort"
        );
        assert_eq!(planner.active_model("code"), "fallback-model");
        match action {
            Action::Patch { path, op } => {
                assert_eq!(path, PathBuf::from("src/lib.rs"));
                let lib = std::fs::read_to_string(root.join("src/lib.rs")).unwrap();
                let after = crate::patcher::apply_patch(&lib, &op).expect("the patch applies");
                assert!(after.contains("pub fn greet"), "patched file: {after}");
            }
            other => panic!("expected a Patch action, got {other:?}"),
        }
        assert!(
            matches!(next_action, Action::Patch { .. }),
            "next step patches on the fallback: {next_action:?}"
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn refusal_loop_in_a_new_phrasing_still_falls_back() {
        // The expense-cli run-6 shape (ADR-045,
        // run-be85f987939bf717): the first abort matched the exact
        // markers and the re-prompt fired, but the second abort
        // was phrased past every marker and was respected as
        // legitimate — the run died with the fallback untried.
        // The structural matcher must classify the second phrasing
        // as the same refusal, so the ADR-044 fallback fires.
        let (root, _short, valid) = patch_lib_root("refusal-new-phrasing");
        let (port, server, bodies) = run_fake_router_capturing(vec![
            (200, chat_body(MISSING_CONTEXT_ABORT_7A)),
            (200, chat_body(MISSING_CONTEXT_ABORT_7B)),
            (200, chat_body(&valid)),
        ]);
        let (mut planner, events) = patch_lib_planner(&root, port);
        planner
            .config
            .role_fallbacks
            .insert("code".to_string(), vec!["fallback-model".to_string()]);
        let session = Session::new();
        let action = planner
            .code_action(&session)
            .expect("the fallback model's patch yields a patch");
        server.join().expect("fake Router thread");
        let bodies = bodies.lock().expect("request recorder");
        assert_eq!(bodies.len(), 3, "bodies: {bodies:?}");
        assert_eq!(
            models_of(&bodies),
            vec!["code-model", "code-model", "fallback-model"],
            "abort and abort re-prompt on the primary; the re-issued \
             call on the fallback"
        );
        let fallbacks = fallback_events(&events);
        assert_eq!(fallbacks.len(), 1, "events: {:?}", events.borrow());
        assert_eq!(fallbacks[0].0, "code");
        assert_eq!(fallbacks[0].1, "code-model");
        assert_eq!(fallbacks[0].3, "fallback-model");
        assert!(
            fallbacks[0].2.starts_with(
                "missing-context abort after re-prompt: The prompt contains only harness surface"
            ),
            "fallback reason names the run-6 refusal: {}",
            fallbacks[0].2
        );
        let reprompts = abort_reprompt_events(&events);
        assert_eq!(reprompts.len(), 1, "events: {:?}", events.borrow());
        assert!(
            !reprompts[0].2,
            "the re-prompt was answered with the rephrased abort"
        );
        match action {
            Action::Patch { path, op } => {
                assert_eq!(path, PathBuf::from("src/lib.rs"));
                let lib = std::fs::read_to_string(root.join("src/lib.rs")).unwrap();
                let after = crate::patcher::apply_patch(&lib, &op).expect("the patch applies");
                assert!(after.contains("pub fn greet"), "patched file: {after}");
            }
            other => panic!("expected a Patch action, got {other:?}"),
        }
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn fallback_candidate_gets_its_own_abort_reprompt() {
        // Per-candidate budget (ADR-044): the fallback model is not
        // declared stuck on its first missing-context abort — it
        // gets its own one re-prompt, exactly as the primary did,
        // before any further fallback is considered.
        let (root, _short, valid) = patch_lib_root("refusal-own-reprompt");
        let (port, server, bodies) = run_fake_router_capturing(vec![
            (200, chat_body(MISSING_CONTEXT_ABORT_6)),
            (200, chat_body(MISSING_CONTEXT_ABORT_6)),
            (200, chat_body(MISSING_CONTEXT_ABORT_5)),
            (200, chat_body(&valid)),
        ]);
        let (mut planner, events) = patch_lib_planner(&root, port);
        planner.config.role_fallbacks.insert(
            "code".to_string(),
            vec!["fallback-model".to_string(), "third-model".to_string()],
        );
        let session = Session::new();
        let action = planner
            .code_action(&session)
            .expect("the fallback patches on its own re-prompt");
        server.join().expect("fake Router thread");
        let bodies = bodies.lock().expect("request recorder");
        assert_eq!(bodies.len(), 4, "bodies: {bodies:?}");
        assert_eq!(
            models_of(&bodies),
            vec![
                "code-model",
                "code-model",
                "fallback-model",
                "fallback-model"
            ]
        );
        assert_eq!(
            fallback_events(&events).len(),
            1,
            "events: {:?}",
            events.borrow()
        );
        let reprompts = abort_reprompt_events(&events);
        assert_eq!(
            reprompts.len(),
            2,
            "one re-prompt per candidate: {:?}",
            events.borrow()
        );
        assert!(!reprompts[0].2);
        assert!(
            reprompts[1].2,
            "the fallback's re-prompt produced the patch"
        );
        assert!(matches!(action, Action::Patch { .. }), "action: {action:?}");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn every_candidate_refusing_aborts_naming_all_tried_models() {
        // Three candidates, each aborting twice (its own re-prompt
        // spent): the chain is exhausted and the run aborts naming
        // every model tried, in the "(tried …)" shape of the
        // completion-fallback exhaustion error. Completions are
        // bounded at two per candidate.
        let (root, _short, _valid) = patch_lib_root("refusal-exhausted");
        let (port, server, bodies) = run_fake_router_capturing(vec![
            (200, chat_body(MISSING_CONTEXT_ABORT_6)),
            (200, chat_body(MISSING_CONTEXT_ABORT_6)),
            (200, chat_body(MISSING_CONTEXT_ABORT_6)),
            (200, chat_body(MISSING_CONTEXT_ABORT_6)),
            (200, chat_body(MISSING_CONTEXT_ABORT_6)),
            (200, chat_body(MISSING_CONTEXT_ABORT_6)),
        ]);
        let (mut planner, events) = patch_lib_planner(&root, port);
        planner.config.role_fallbacks.insert(
            "code".to_string(),
            vec!["fallback-model".to_string(), "third-model".to_string()],
        );
        let session = Session::new();
        match planner.code_action(&session) {
            Err(e @ EngineError::RefusalExhausted(_)) => {
                // ADR-061: typed refusal exhaustion, same message.
                assert_eq!(e.stop_reason(), (StopReason::RefusalExhausted, None));
                let msg = match &e {
                    EngineError::RefusalExhausted(msg) => msg.clone(),
                    _ => unreachable!(),
                };
                assert!(
                    msg.contains("(tried code-model, fallback-model, third-model)"),
                    "message names every tried model: {msg}"
                );
                assert!(
                    msg.contains("missing-context abort after re-prompt"),
                    "message names the condition: {msg}"
                );
                assert!(
                    !msg.contains("c1-c8"),
                    "the claim is not embedded in the error (auto-resume \
                     must not mistake a refusal for a transport failure): {msg}"
                );
                assert!(
                    !completion_failure_is_fallback_eligible(&msg),
                    "the exhausted-refusal error is not auto-resume eligible: {msg}"
                );
            }
            other => panic!("expected RefusalExhausted, got {other:?}"),
        }
        server.join().expect("fake Router thread");
        let bodies = bodies.lock().expect("request recorder");
        assert_eq!(bodies.len(), 6, "two completions per candidate: {bodies:?}");
        assert_eq!(
            models_of(&bodies),
            vec![
                "code-model",
                "code-model",
                "fallback-model",
                "fallback-model",
                "third-model",
                "third-model"
            ]
        );
        let fallbacks = fallback_events(&events);
        assert_eq!(fallbacks.len(), 2, "events: {:?}", events.borrow());
        assert_eq!(fallbacks[0].1, "code-model");
        assert_eq!(fallbacks[0].3, "fallback-model");
        assert_eq!(fallbacks[1].1, "fallback-model");
        assert_eq!(fallbacks[1].3, "third-model");
        let reprompts = abort_reprompt_events(&events);
        assert_eq!(
            reprompts.len(),
            3,
            "one re-prompt per candidate: {:?}",
            events.borrow()
        );
        assert!(reprompts.iter().all(|r| !r.2));
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn legitimate_abort_after_reprompt_is_respected_without_fallback() {
        // The re-prompt's way out stays open (ADR-044): a model
        // that answers the abort re-prompt with a substantive abort
        // is respected verbatim, even with a fallback chain
        // configured — only a repeat of the missing-context claim
        // walks the chain.
        let (root, _short, _valid) = patch_lib_root("refusal-legitimate-second");
        let legitimate = r#"{"patches":[],"done":false,"abort":"the task is impossible because the file is read-only"}"#;
        let (port, server, bodies) = run_fake_router_capturing(vec![
            (200, chat_body(MISSING_CONTEXT_ABORT_6)),
            (200, chat_body(legitimate)),
        ]);
        let (mut planner, events) = patch_lib_planner(&root, port);
        planner
            .config
            .role_fallbacks
            .insert("code".to_string(), vec!["fallback-model".to_string()]);
        let session = Session::new();
        let action = planner
            .code_action(&session)
            .expect("the legitimate abort returns an action");
        server.join().expect("fake Router thread");
        let bodies = bodies.lock().expect("request recorder");
        assert_eq!(bodies.len(), 2, "bodies: {bodies:?}");
        assert!(
            fallback_events(&events).is_empty(),
            "no fallback for a legitimate second abort: {:?}",
            events.borrow()
        );
        assert_eq!(planner.active_model("code"), "code-model");
        match action {
            Action::Abort { reason, .. } => assert_eq!(
                reason, "the task is impossible because the file is read-only",
                "the legitimate abort is respected verbatim"
            ),
            other => panic!("expected the legitimate Abort, got {other:?}"),
        }
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn pinned_model_refusal_never_falls_back() {
        // A pinned `--model` wins entirely (as in `complete`): even
        // with a chain configured, a refusal loop on the pin is
        // respected verbatim after its one re-prompt.
        let (root, _short, _valid) = patch_lib_root("refusal-pinned");
        let (port, server, bodies) = run_fake_router_capturing(vec![
            (200, chat_body(MISSING_CONTEXT_ABORT_6)),
            (200, chat_body(MISSING_CONTEXT_ABORT_6)),
        ]);
        let (mut planner, events) = patch_lib_planner(&root, port);
        planner.config.model = Some("pinned-model".to_string());
        planner
            .config
            .role_fallbacks
            .insert("code".to_string(), vec!["fallback-model".to_string()]);
        let session = Session::new();
        let action = planner
            .code_action(&session)
            .expect("the pinned abort returns an action");
        server.join().expect("fake Router thread");
        let bodies = bodies.lock().expect("request recorder");
        assert_eq!(bodies.len(), 2, "bodies: {bodies:?}");
        assert_eq!(models_of(&bodies), vec!["pinned-model", "pinned-model"]);
        assert!(
            fallback_events(&events).is_empty(),
            "no fallback away from a pin: {:?}",
            events.borrow()
        );
        match action {
            Action::Abort { reason, .. } => assert!(
                reason.starts_with("No TASK section/ticket is present"),
                "the pinned abort is respected verbatim: {reason}"
            ),
            other => panic!("expected the respected Abort, got {other:?}"),
        }
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn refusal_fallback_gets_a_fresh_read_round_budget() {
        // Per-candidate read budget (ADR-046, flipping ADR-044's
        // shared budget): the primary reads once, repeats the
        // same read (a free duplicate since ADR-102 — round
        // stays 1), then refuses twice; the fallback starts
        // blind — it never saw the content the primary read, so
        // dedupe is per answering model — and its read request
        // is its own charged round 1, not the step's third, and
        // the patch lands. Expense-cli run 7 died in exactly the
        // inherited-budget shape this replaces.
        let (root, _short, valid) = patch_lib_root("refusal-fresh-reads");
        let read = read_reply("src/lib.rs", None);
        let (port, server, bodies) = run_fake_router_capturing(vec![
            (200, chat_body(&read)),
            (200, chat_body(&read)),
            (200, chat_body(MISSING_CONTEXT_ABORT_6)),
            (200, chat_body(MISSING_CONTEXT_ABORT_6)),
            (200, chat_body(&read)),
            (200, chat_body(&valid)),
        ]);
        let (mut planner, events) = patch_lib_planner(&root, port);
        planner
            .config
            .role_fallbacks
            .insert("code".to_string(), vec!["fallback-model".to_string()]);
        let session = Session::new();
        let action = planner
            .code_action(&session)
            .expect("the fallback's fresh read budget lets the patch land");
        server.join().expect("fake Router thread");
        let bodies = bodies.lock().expect("request recorder");
        assert_eq!(bodies.len(), 6, "bodies: {bodies:?}");
        assert_eq!(
            models_of(&bodies),
            vec![
                "code-model",
                "code-model",
                "code-model",
                "code-model",
                "fallback-model",
                "fallback-model"
            ]
        );
        let reads = code_read_events(&events);
        assert_eq!(reads.len(), 3, "events: {:?}", events.borrow());
        assert_eq!(
            reads.iter().map(|r| r.1).collect::<Vec<_>>(),
            vec![1, 1, 1],
            "primary repeat is a free duplicate (ADR-102); fallback round restarts per candidate: {reads:?}"
        );
        assert_eq!(
            fallback_events(&events).len(),
            1,
            "events: {:?}",
            events.borrow()
        );
        assert!(matches!(action, Action::Patch { .. }), "action: {action:?}");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn run7_shape_fallback_reads_twice_and_patches() {
        // The expense-cli run 7 sequence end-to-end (ADR-046):
        // the primary reads Cargo.toml, aborts missing-context,
        // answers the abort re-prompt empty, answers the empty-
        // action re-prompt with the abort again — the ADR-044
        // fallback fires — and the fallback, engaging properly,
        // reads two context files on its own budget before
        // patching. Under the shared budget its second read was
        // the step's third and the run died; now the patch lands.
        let (root, _short, valid) = patch_lib_root("run7-fresh-reads");
        std::fs::write(root.join("Cargo.toml"), "[package]\nname = \"expense\"\n").unwrap();
        std::fs::write(root.join("src/model.rs"), "pub struct Expense;\n").unwrap();
        std::fs::write(root.join("src/store.rs"), "pub struct Store;\n").unwrap();
        let (port, server, bodies) = run_fake_router_capturing(vec![
            (200, chat_body(&read_reply("Cargo.toml", None))),
            (200, chat_body(MISSING_CONTEXT_ABORT_6)),
            (200, chat_body(EMPTY_ACTION)),
            (200, chat_body(MISSING_CONTEXT_ABORT_6)),
            (200, chat_body(&read_reply("src/model.rs", None))),
            (200, chat_body(&read_reply("src/store.rs", None))),
            (200, chat_body(&valid)),
        ]);
        let (mut planner, events) = patch_lib_planner(&root, port);
        planner
            .config
            .role_fallbacks
            .insert("code".to_string(), vec!["fallback-model".to_string()]);
        let session = Session::new();
        let action = planner
            .code_action(&session)
            .expect("the run-7 shape now reaches the patch");
        server.join().expect("fake Router thread");
        let bodies = bodies.lock().expect("request recorder");
        assert_eq!(bodies.len(), 7, "bodies: {bodies:?}");
        assert_eq!(
            models_of(&bodies),
            vec![
                "code-model",
                "code-model",
                "code-model",
                "code-model",
                "fallback-model",
                "fallback-model",
                "fallback-model"
            ]
        );
        let reads = code_read_events(&events);
        assert_eq!(reads.len(), 3, "events: {:?}", events.borrow());
        assert_eq!(
            reads.iter().map(|r| r.1).collect::<Vec<_>>(),
            vec![1, 1, 2],
            "the fallback's rounds restart at 1: {reads:?}"
        );
        assert_eq!(reads[0].2, "Cargo.toml");
        assert_eq!(reads[1].2, "src/model.rs");
        assert_eq!(reads[2].2, "src/store.rs");
        // ADR-055 inheritance: the fallback's round *budget*
        // starts fresh (above), but the read *content* its
        // predecessor gathered rides into its follow-ups — the
        // re-issued original call itself carries no read
        // sections, and from the fallback's first follow-up on,
        // the Cargo.toml section the primary read is present
        // alongside the fallback's own reads, in ask order.
        let reissued = user_prompt_of(&bodies[4]);
        assert!(
            !reissued.contains("READ FILE Cargo.toml"),
            "the re-issued call is the original prompt: {reissued}"
        );
        let first_follow_up = user_prompt_of(&bodies[5]);
        assert!(
            first_follow_up.contains("READ FILE Cargo.toml"),
            "the fallback inherits gathered read content: {first_follow_up}"
        );
        assert!(
            first_follow_up.contains("READ FILE src/model.rs"),
            "the fallback's own read is present too: {first_follow_up}"
        );
        let last = user_prompt_of(&bodies[6]);
        let cargo_at = last.find("READ FILE Cargo.toml").expect("inherited");
        let model_at = last.find("READ FILE src/model.rs").expect("own round 1");
        let store_at = last.find("READ FILE src/store.rs").expect("own round 2");
        assert!(
            cargo_at < model_at && model_at < store_at,
            "inherited and own sections accumulate in ask order: {last}"
        );
        let reprompts = abort_reprompt_events(&events);
        assert_eq!(reprompts.len(), 1, "events: {:?}", events.borrow());
        assert!(!reprompts[0].2, "the abort re-prompt was answered empty");
        let empties = empty_action_events(&events);
        assert_eq!(empties.len(), 1, "events: {:?}", events.borrow());
        assert!(empties[0].2, "the empty re-prompt got a decisive abort");
        assert_eq!(
            fallback_events(&events).len(),
            1,
            "events: {:?}",
            events.borrow()
        );
        assert!(matches!(action, Action::Patch { .. }), "action: {action:?}");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn fallback_fifth_read_still_aborts_naming_the_limit() {
        // The per-candidate bound still binds (ADR-046, raised to
        // four by ADR-048): the primary reads once and refuses
        // twice, the fallback reads four distinct files on its
        // own budget, and its fifth distinct read in the same
        // step aborts naming the limit — a fresh budget is four
        // rounds, not an open one. (Distinct files: repeats are
        // free duplicates since ADR-102.)
        let (root, _short, _valid) = patch_lib_root("fallback-fifth-read");
        std::fs::write(root.join("src/model.rs"), "pub struct Expense;\n").unwrap();
        std::fs::write(root.join("src/store.rs"), "pub struct Store;\n").unwrap();
        std::fs::write(root.join("src/report.rs"), "pub fn total() {}\n").unwrap();
        std::fs::write(root.join("Cargo.toml"), "[package]\nname = \"expense\"\n").unwrap();
        let read = read_reply("src/lib.rs", None);
        let (port, server, bodies) = run_fake_router_capturing(vec![
            (200, chat_body(&read)),
            (200, chat_body(MISSING_CONTEXT_ABORT_6)),
            (200, chat_body(MISSING_CONTEXT_ABORT_6)),
            (200, chat_body(&read_reply("src/model.rs", None))),
            (200, chat_body(&read_reply("src/store.rs", None))),
            (200, chat_body(&read_reply("src/report.rs", None))),
            (200, chat_body(&read_reply("Cargo.toml", None))),
            (200, chat_body(&read)),
        ]);
        let (mut planner, events) = patch_lib_planner(&root, port);
        planner
            .config
            .role_fallbacks
            .insert("code".to_string(), vec!["fallback-model".to_string()]);
        let session = Session::new();
        match planner.code_action(&session) {
            Err(EngineError::Aborted(msg)) => {
                assert!(msg.contains("read round 5"), "message: {msg}");
                assert!(msg.contains("at most 4 read rounds"), "message: {msg}");
            }
            other => panic!("expected the read-limit Aborted, got {other:?}"),
        }
        server.join().expect("fake Router thread");
        let bodies = bodies.lock().expect("request recorder");
        assert_eq!(bodies.len(), 8, "bodies: {bodies:?}");
        assert_eq!(
            models_of(&bodies),
            vec![
                "code-model",
                "code-model",
                "code-model",
                "fallback-model",
                "fallback-model",
                "fallback-model",
                "fallback-model",
                "fallback-model"
            ]
        );
        let reads = code_read_events(&events);
        assert_eq!(reads.len(), 5, "events: {:?}", events.borrow());
        assert_eq!(
            reads.iter().map(|r| r.1).collect::<Vec<_>>(),
            vec![1, 1, 2, 3, 4],
            "rounds restart per candidate, then bind: {reads:?}"
        );
        assert_eq!(
            fallback_events(&events).len(),
            1,
            "events: {:?}",
            events.borrow()
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn refusal_fallback_shares_the_empty_action_budget() {
        // Shared empty-action budget (ADR-044): the primary spends
        // it (empty, then the refusal loop), so the fallback's
        // empty reply dies with the unchanged Empty-arm error —
        // ADR-030's one-shot is per step, not per candidate. Only
        // the abort re-prompt resets per candidate.
        let (root, _short, _valid) = patch_lib_root("refusal-shared-empty");
        let (port, server, bodies) = run_fake_router_capturing(vec![
            (200, chat_body(EMPTY_ACTION)),
            (200, chat_body(MISSING_CONTEXT_ABORT_6)),
            (200, chat_body(MISSING_CONTEXT_ABORT_6)),
            (200, chat_body(EMPTY_ACTION)),
        ]);
        let (mut planner, events) = patch_lib_planner(&root, port);
        planner
            .config
            .role_fallbacks
            .insert("code".to_string(), vec!["fallback-model".to_string()]);
        let session = Session::new();
        let action = planner
            .code_action(&session)
            .expect("the empty reply returns an action");
        server.join().expect("fake Router thread");
        let bodies = bodies.lock().expect("request recorder");
        assert_eq!(bodies.len(), 4, "bodies: {bodies:?}");
        assert_eq!(
            models_of(&bodies),
            vec!["code-model", "code-model", "code-model", "fallback-model"]
        );
        assert_eq!(
            empty_action_events(&events).len(),
            1,
            "events: {:?}",
            events.borrow()
        );
        assert_eq!(
            fallback_events(&events).len(),
            1,
            "events: {:?}",
            events.borrow()
        );
        match action {
            Action::Abort { reason, .. } => assert_eq!(
                reason, "code returned neither patches nor done:true",
                "the empty error is unchanged"
            ),
            other => panic!("expected the same Abort, got {other:?}"),
        }
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn fallback_candidates_never_walk_backwards() {
        // The canonical candidate list is sliced from the current
        // position (ADR-044 seam): once the role sits on a later
        // candidate, earlier ones — already failed or refused —
        // are never offered again, by either fallback path.
        let root = temp_root("candidates-monotonic");
        let mut config = LivePlannerConfig::default_for(&root);
        config
            .role_models
            .insert("code".to_string(), "primary-model".to_string());
        config.role_fallbacks.insert(
            "code".to_string(),
            vec!["fallback-model".to_string(), "third-model".to_string()],
        );
        let mut planner = LiveRouterPlanner::with_config(config);
        assert_eq!(
            planner.remaining_role_candidates("code"),
            vec!["primary-model", "fallback-model", "third-model"]
        );
        planner
            .fallback_models
            .insert("code".to_string(), "fallback-model".to_string());
        assert_eq!(
            planner.remaining_role_candidates("code"),
            vec!["fallback-model", "third-model"]
        );
        planner
            .fallback_models
            .insert("code".to_string(), "third-model".to_string());
        assert_eq!(
            planner.remaining_role_candidates("code"),
            vec!["third-model"]
        );

        // Primary from the router assignment (no role map): the
        // sticky fallback overwrote the resolution cache, so the
        // primary is unrecoverable — the chain order alone must
        // still slice correctly, never offering the earlier
        // fallback again from the last candidate.
        let mut config = LivePlannerConfig::default_for(&root);
        config.role_fallbacks.insert(
            "code".to_string(),
            vec!["fallback-model".to_string(), "third-model".to_string()],
        );
        let mut planner = LiveRouterPlanner::with_config(config);
        planner
            .fallback_models
            .insert("code".to_string(), "third-model".to_string());
        planner
            .models
            .insert("code".to_string(), "third-model".to_string());
        assert_eq!(
            planner.remaining_role_candidates("code"),
            vec!["third-model"]
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn missing_context_matcher_classifies_the_observed_phrasings() {
        // The live-observed phrasings (the ADR-033 era produced
        // two, expense-cli runs 3–6 the rest) all classify as
        // missing-context — the exact markers where they hit, the
        // ADR-045 structural rule where the phrasing moved on.
        for claim in [
            "No TASK/ticket context was inlined in the prompt; I cannot identify target files, block hashes, or files_allowed. Please provide the active ticket.",
            "No active ticket or task specification was included in the prompt. The supplied src/lib.rs block alone does not define the required change, so any patch would be a guess.",
            "No active ticket/TASK section is present in this prompt; only the constitution guardrails were supplied. Without the ticket I cannot identify authorized targets.",
            "Cannot proceed: .ai/active_task.md context is not available in this conversation, so no active ticket, files_allowed, or target block hashes are known to patch",
            "No active task context available; cannot determine files_allowed or target block hashes. Must read .ai/active_task.md before producing patches.",
            "No active ticket/TASK was inlined in the prompt, so there is no specification or authorized target block to implement.",
            "No TASK section/ticket is present in the prompt I received; only harness surface system prompts (c1-c8) were provided, so there is no specification to implement.",
            // Run 6 (ADR-045): the first matched an exact marker,
            // the second slipped all sixteen and killed the run.
            "Active ticket/TASK not provided in the prompt: no target block or required change to src/lib.rs can be determined, so I will not fabricate a production edit. Provide the ticket and target block to proceed.",
            "The prompt contains only harness surface system prompts (c1-c8); no inlined TASK/ticket section, target files, or block hashes are present, so there is nothing concrete to implement.",
            // The hash-mismatch shape (ADR-045 decision): accepted
            // as a match. Distinguishing "no X present" from "no X
            // matches" needs parsing beyond substrings, and a
            // verbatim-repeated hash complaint is its own stuck
            // loop — the bounded cost (one re-prompt, then a model
            // switch) is the right trade against a dead run.
            "no target block hash matches the current file",
        ] {
            assert!(
                is_missing_context_abort(claim),
                "observed phrasing must match: {claim}"
            );
        }
        // Clearly legitimate aborts match nothing and are respected
        // immediately — including apparatus mentions with no
        // absence claim (bare "cannot" never counts as absence).
        for claim in [
            "the task is impossible because the file is read-only",
            "cannot implement the cache because it conflicts with the single-writer invariant",
            "the ticket needs a file that does not exist",
            "insufficient information to determine the correct behavior",
            "the requested change conflicts with the ticket's acceptance criteria",
            "cannot patch the target block because the hash changed",
            "the file is read-only and the ticket cannot change that",
        ] {
            assert!(
                !is_missing_context_abort(claim),
                "legitimate abort must not match: {claim}"
            );
        }
    }
    fn code_read_events(
        events: &std::rc::Rc<std::cell::RefCell<Vec<AgentEventKind>>>,
    ) -> Vec<(String, u32, String, Option<String>)> {
        events
            .borrow()
            .iter()
            .filter_map(|k| match k {
                AgentEventKind::CodeRead {
                    role,
                    round,
                    file,
                    block_hash,
                    ..
                } => Some((role.clone(), *round, file.clone(), block_hash.clone())),
                _ => None,
            })
            .collect()
    }

    /// A read request for a file, as the model would send it.
    fn read_reply(file: &str, block_hash: Option<&str>) -> String {
        match block_hash {
            Some(hash) => serde_json::json!({
                "patches": [],
                "read": {"file": file, "block_hash": hash},
                "done": false,
                "abort": null
            })
            .to_string(),
            None => serde_json::json!({
                "patches": [],
                "read": {"file": file},
                "done": false,
                "abort": null
            })
            .to_string(),
        }
    }

    #[test]
    fn read_request_inlines_the_file_and_the_patch_applies() {
        // ADR-037 end-to-end: the first reply asks to read the file
        // the patch needs, the harness inlines it and re-prompts,
        // and the second reply carries the patch.
        let (root, short, valid) = patch_lib_root("read-then-patch");
        let read = read_reply("src/lib.rs", None);
        let (port, server, bodies) =
            run_fake_router_capturing(vec![(200, chat_body(&read)), (200, chat_body(&valid))]);
        let (mut planner, events) = patch_lib_planner(&root, port);
        let session = Session::new();
        let action = planner
            .code_action(&session)
            .expect("the patch after the read yields a patch");
        server.join().expect("fake Router thread");
        let bodies = bodies.lock().expect("request recorder");
        assert_eq!(bodies.len(), 2, "bodies: {bodies:?}");
        // The second request is the read re-prompt: it carries the
        // inlined file, and it is neither a JSON repair nor an
        // empty-action re-prompt.
        let prompt = user_prompt_of(&bodies[1]);
        assert!(
            prompt.contains("READ FILE src/lib.rs"),
            "re-prompt must inline the requested file: {prompt}"
        );
        assert!(
            prompt.contains("pub fn add"),
            "re-prompt must carry the file's content: {prompt}"
        );
        assert!(
            !prompt.contains("corrected"),
            "read re-prompt is not a JSON repair: {prompt}"
        );
        assert!(
            !prompt.contains("contained no patches"),
            "read re-prompt is not an empty-action re-prompt: {prompt}"
        );
        // ADR-054: the read result rides on the original code
        // prompt — TASK, STEP SCOPE and the target hash are all
        // present above the FOLLOW-UP section. Without the
        // repeat the model has no task and no blocks to edit,
        // and its missing-context refusal is factually correct
        // (the expense-cli2 gateway-log shape).
        assert_follow_up_carries_original(&prompt, "Add a greet function.", &short);
        let reads = code_read_events(&events);
        assert_eq!(reads.len(), 1, "events: {:?}", events.borrow());
        assert_eq!(reads[0].0, "code");
        assert_eq!(reads[0].1, 1);
        assert_eq!(reads[0].2, "src/lib.rs");
        assert_eq!(reads[0].3, None);
        match action {
            Action::Patch { path, op } => {
                assert_eq!(path, PathBuf::from("src/lib.rs"));
                let lib = std::fs::read_to_string(root.join("src/lib.rs")).unwrap();
                let after = crate::patcher::apply_patch(&lib, &op).expect("the patch applies");
                assert!(after.contains("pub fn greet"), "patched file: {after}");
            }
            other => panic!("expected a Patch action, got {other:?}"),
        }
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn read_of_a_block_in_a_small_file_inlines_the_whole_file() {
        // ADR-055 deliberate update of the ADR-037 block test: a
        // file under the inline cap is shown whole even when a
        // block was named, so one round per small file suffices
        // instead of gathering signatures block by block until
        // the round budget dies (expense-cli2 resume5). The label
        // says whole file and names the asked-for block. The read
        // targets a non-target file so content outside the named
        // block can only have come from the read section.
        let (root, _short, valid) = patch_lib_root("read-block");
        let model = "pub struct Expense {\n    pub cents: i64,\n}\n\npub fn model_marker() -> i64 {\n    42\n}\n";
        std::fs::write(root.join("src/model.rs"), model).unwrap();
        let block = segment_blocks(model).first().cloned().unwrap();
        let model_short = format!("{:04X}", (block.hash >> 48) as u16);
        let read = read_reply("src/model.rs", Some(&model_short));
        let (port, server, bodies) =
            run_fake_router_capturing(vec![(200, chat_body(&read)), (200, chat_body(&valid))]);
        let (mut planner, events) = patch_lib_planner(&root, port);
        let session = Session::new();
        let action = planner
            .code_action(&session)
            .expect("the patch after the block read yields a patch");
        server.join().expect("fake Router thread");
        let bodies = bodies.lock().expect("request recorder");
        assert_eq!(bodies.len(), 2, "bodies: {bodies:?}");
        let prompt = user_prompt_of(&bodies[1]);
        assert!(
            prompt.contains("READ FILE src/model.rs (whole file,"),
            "re-prompt must inline the whole small file: {prompt}"
        );
        assert!(
            prompt.contains(&format!("you asked for block {model_short}")),
            "the label must name the asked-for block: {prompt}"
        );
        assert!(
            prompt.contains("pub struct Expense"),
            "re-prompt must carry the block's content: {prompt}"
        );
        assert!(
            prompt.contains("model_marker"),
            "re-prompt must carry content outside the named block: {prompt}"
        );
        assert!(
            !prompt.contains("READ BLOCK src/model.rs"),
            "a small file is not inlined block-only: {prompt}"
        );
        let reads = code_read_events(&events);
        assert_eq!(reads.len(), 1, "events: {:?}", events.borrow());
        assert_eq!(reads[0].1, 1);
        assert_eq!(reads[0].2, "src/model.rs");
        assert_eq!(reads[0].3, Some(model_short));
        match action {
            Action::Patch { path, .. } => assert_eq!(path, PathBuf::from("src/lib.rs")),
            other => panic!("expected a Patch action, got {other:?}"),
        }
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn read_of_a_block_in_a_large_file_inlines_only_that_block() {
        // ADR-055 boundary: whole-file inline stops at the cap.
        // A block read in an over-cap file still inlines only
        // that block — the rest of the file stays out.
        let (root, _short, valid) = patch_lib_root("read-block-large");
        let mut big = String::new();
        let mut i = 0;
        while big.len() <= REFERENCE_MAX_BYTES {
            big.push_str(&format!(
                "pub fn big_marker_{i}() -> u64 {{\n    {i}\n}}\n\n"
            ));
            i += 1;
        }
        std::fs::write(root.join("src/big.rs"), &big).unwrap();
        let block = segment_blocks(&big).first().cloned().unwrap();
        let big_short = format!("{:04X}", (block.hash >> 48) as u16);
        let read = read_reply("src/big.rs", Some(&big_short));
        let (port, server, bodies) =
            run_fake_router_capturing(vec![(200, chat_body(&read)), (200, chat_body(&valid))]);
        let (mut planner, events) = patch_lib_planner(&root, port);
        let session = Session::new();
        let action = planner
            .code_action(&session)
            .expect("the patch after the large-file block read yields a patch");
        server.join().expect("fake Router thread");
        let bodies = bodies.lock().expect("request recorder");
        assert_eq!(bodies.len(), 2, "bodies: {bodies:?}");
        let prompt = user_prompt_of(&bodies[1]);
        assert!(
            prompt.contains("READ BLOCK src/big.rs"),
            "an over-cap file inlines the requested block: {prompt}"
        );
        assert!(
            prompt.contains("big_marker_0()"),
            "re-prompt must carry the block's content: {prompt}"
        );
        assert!(
            !prompt.contains(&format!("big_marker_{}()", i - 1)),
            "re-prompt must not carry the rest of the large file: {prompt}"
        );
        assert!(
            !prompt.contains("READ FILE src/big.rs"),
            "an over-cap file is never inlined whole: {prompt}"
        );
        let reads = code_read_events(&events);
        assert_eq!(reads.len(), 1, "events: {:?}", events.borrow());
        assert_eq!(reads[0].2, "src/big.rs");
        assert_eq!(reads[0].3, Some(big_short));
        assert!(matches!(action, Action::Patch { .. }), "action: {action:?}");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn read_follow_ups_accumulate_every_read_so_far() {
        // ADR-055, the expense-cli2 resume5 shape: read contents
        // used to vanish from the next follow-up (stateless
        // completions), so the model re-read a block from two
        // rounds earlier and died on the round cap. Now every
        // follow-up repeats all sections gathered so far, in the
        // order first asked for — and a byte-identical re-read
        // is not stored twice.
        let (root, _short, valid) = patch_lib_root("read-accumulate");
        std::fs::write(root.join("src/model.rs"), "pub struct ModelMarker;\n").unwrap();
        std::fs::write(root.join("src/store.rs"), "pub struct StoreMarker;\n").unwrap();
        std::fs::write(root.join("src/report.rs"), "pub fn report_marker() {}\n").unwrap();
        let (port, server, bodies) = run_fake_router_capturing(vec![
            (200, chat_body(&read_reply("src/model.rs", None))),
            (200, chat_body(&read_reply("src/store.rs", None))),
            (200, chat_body(&read_reply("src/model.rs", None))),
            (200, chat_body(&read_reply("src/report.rs", None))),
            (200, chat_body(&valid)),
        ]);
        let (mut planner, events) = patch_lib_planner(&root, port);
        let session = Session::new();
        let action = planner
            .code_action(&session)
            .expect("four reads then a patch yields the patch");
        server.join().expect("fake Router thread");
        let bodies = bodies.lock().expect("request recorder");
        assert_eq!(bodies.len(), 5, "bodies: {bodies:?}");
        // Round 1's follow-up: only the first read.
        let first = user_prompt_of(&bodies[1]);
        assert!(first.contains("ModelMarker"), "first follow-up: {first}");
        assert!(
            !first.contains("StoreMarker"),
            "first follow-up cannot contain a later read: {first}"
        );
        // Round 2's follow-up: rounds 1+2, in ask order.
        let second = user_prompt_of(&bodies[2]);
        assert!(
            second.contains("all the orientation you asked for so far"),
            "second follow-up must say it accumulates: {second}"
        );
        let model_at = second.find("ModelMarker").expect("round 1 content kept");
        let store_at = second.find("StoreMarker").expect("round 2 content present");
        assert!(model_at < store_at, "sections stay in ask order: {second}");
        // Round 3 re-reads model.rs byte-identically: the
        // follow-up still carries it exactly once.
        let third = user_prompt_of(&bodies[3]);
        assert_eq!(
            third.matches("ModelMarker").count(),
            1,
            "a byte-identical re-read is not duplicated: {third}"
        );
        assert!(third.contains("StoreMarker"), "third follow-up: {third}");
        // Round 4's follow-up: all three distinct reads, in order.
        let fourth = user_prompt_of(&bodies[4]);
        let model_at = fourth.find("ModelMarker").expect("model kept");
        let store_at = fourth.find("StoreMarker").expect("store kept");
        let report_at = fourth.find("report_marker").expect("report present");
        assert!(
            model_at < store_at && store_at < report_at,
            "all reads accumulate in ask order: {fourth}"
        );
        let reads = code_read_events(&events);
        assert_eq!(reads.len(), 4, "events: {:?}", events.borrow());
        assert!(matches!(action, Action::Patch { .. }), "action: {action:?}");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn empty_action_reprompt_after_a_read_carries_the_read_content() {
        // ADR-055: a corrective re-prompt after a read repeats
        // the gathered sections — the correction must not
        // silently drop content the model asked for.
        let (root, _short, valid) = patch_lib_root("empty-after-read");
        std::fs::write(root.join("src/model.rs"), "pub struct ModelMarker;\n").unwrap();
        let (port, server, bodies) = run_fake_router_capturing(vec![
            (200, chat_body(&read_reply("src/model.rs", None))),
            (200, chat_body(EMPTY_ACTION)),
            (200, chat_body(&valid)),
        ]);
        let (mut planner, _events) = patch_lib_planner(&root, port);
        let session = Session::new();
        let action = planner
            .code_action(&session)
            .expect("the patch after the empty re-prompt yields a patch");
        server.join().expect("fake Router thread");
        let bodies = bodies.lock().expect("request recorder");
        assert_eq!(bodies.len(), 3, "bodies: {bodies:?}");
        let prompt = user_prompt_of(&bodies[2]);
        assert!(
            prompt.contains("contained no patches"),
            "empty-action re-prompt: {prompt}"
        );
        assert!(
            prompt.contains("repeated here so you do not lose it"),
            "re-prompt must repeat gathered reads: {prompt}"
        );
        assert!(
            prompt.contains("ModelMarker"),
            "re-prompt must carry the read content: {prompt}"
        );
        assert!(matches!(action, Action::Patch { .. }), "action: {action:?}");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn abort_reprompt_after_a_read_carries_the_read_content() {
        // ADR-055: same for the missing-context abort re-prompt —
        // read first, refuse, and the correction still carries
        // what was read.
        let (root, _short, valid) = patch_lib_root("abort-after-read");
        std::fs::write(root.join("src/model.rs"), "pub struct ModelMarker;\n").unwrap();
        let (port, server, bodies) = run_fake_router_capturing(vec![
            (200, chat_body(&read_reply("src/model.rs", None))),
            (200, chat_body(MISSING_CONTEXT_ABORT_6)),
            (200, chat_body(&valid)),
        ]);
        let (mut planner, events) = patch_lib_planner(&root, port);
        let session = Session::new();
        let action = planner
            .code_action(&session)
            .expect("the patch after the abort re-prompt yields a patch");
        server.join().expect("fake Router thread");
        let bodies = bodies.lock().expect("request recorder");
        assert_eq!(bodies.len(), 3, "bodies: {bodies:?}");
        let prompt = user_prompt_of(&bodies[2]);
        assert!(
            prompt.contains("TASK section IS inlined"),
            "abort re-prompt: {prompt}"
        );
        assert!(
            prompt.contains("repeated here so you do not lose it"),
            "re-prompt must repeat gathered reads: {prompt}"
        );
        assert!(
            prompt.contains("ModelMarker"),
            "re-prompt must carry the read content: {prompt}"
        );
        let reprompts = abort_reprompt_events(&events);
        assert_eq!(reprompts.len(), 1, "events: {:?}", events.borrow());
        assert!(reprompts[0].2, "the re-prompt recovered: {reprompts:?}");
        assert!(matches!(action, Action::Patch { .. }), "action: {action:?}");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn malformed_read_reprompt_after_a_read_carries_the_read_content() {
        // ADR-055: same for the malformed-read re-prompt — a
        // well-formed read, then a read naming no file, and the
        // correction still carries the first read's content.
        let (root, _short, valid) = patch_lib_root("malformed-after-read");
        std::fs::write(root.join("src/model.rs"), "pub struct ModelMarker;\n").unwrap();
        let (port, server, bodies) = run_fake_router_capturing(vec![
            (200, chat_body(&read_reply("src/model.rs", None))),
            (200, chat_body(&read_reply("", None))),
            (200, chat_body(&valid)),
        ]);
        let (mut planner, events) = patch_lib_planner(&root, port);
        let session = Session::new();
        let action = planner
            .code_action(&session)
            .expect("the patch after the malformed re-prompt yields a patch");
        server.join().expect("fake Router thread");
        let bodies = bodies.lock().expect("request recorder");
        assert_eq!(bodies.len(), 3, "bodies: {bodies:?}");
        let prompt = user_prompt_of(&bodies[2]);
        assert!(
            prompt.contains("named none"),
            "malformed-read re-prompt: {prompt}"
        );
        assert!(
            prompt.contains("repeated here so you do not lose it"),
            "re-prompt must repeat gathered reads: {prompt}"
        );
        assert!(
            prompt.contains("ModelMarker"),
            "re-prompt must carry the read content: {prompt}"
        );
        let malformed = malformed_read_events(&events);
        assert_eq!(malformed.len(), 1, "events: {:?}", events.borrow());
        assert!(malformed[0].2, "the re-prompt recovered: {malformed:?}");
        assert!(matches!(action, Action::Patch { .. }), "action: {action:?}");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn read_of_sliced_out_workspace_file_inlines_it_and_patch_applies() {
        // ADR-042, the expense-cli shape: the Boss planned five
        // files, ADR-035 sliced the step to lib.rs + main.rs, and
        // the code role asked to read the sliced-out src/model.rs
        // for context. Under ADR-037 that aborted the run; now any
        // workspace file may be read.
        let (root, _short, valid) = patch_lib_root("read-sliced-out");
        std::fs::write(root.join("src/main.rs"), "fn main() {}\n").unwrap();
        std::fs::write(
            root.join("src/model.rs"),
            "pub struct Expense {\n    pub amount_cents: i64,\n}\n",
        )
        .unwrap();
        let read = read_reply("src/model.rs", None);
        let (port, server, bodies) =
            run_fake_router_capturing(vec![(200, chat_body(&read)), (200, chat_body(&valid))]);
        let (mut planner, events) = patch_lib_planner(&root, port);
        planner.plan_targets = vec![
            Target {
                file: PathBuf::from("src/lib.rs"),
                block_hash: None,
            },
            Target {
                file: PathBuf::from("src/main.rs"),
                block_hash: None,
            },
        ];
        let session = Session::new();
        let action = planner
            .code_action(&session)
            .expect("the patch after the sliced-out read yields a patch");
        server.join().expect("fake Router thread");
        let bodies = bodies.lock().expect("request recorder");
        assert_eq!(bodies.len(), 2, "bodies: {bodies:?}");
        let prompt = user_prompt_of(&bodies[1]);
        assert!(
            prompt.contains("READ FILE src/model.rs"),
            "re-prompt must inline the sliced-out file: {prompt}"
        );
        assert!(
            prompt.contains("pub struct Expense"),
            "re-prompt must carry the sliced-out file's content: {prompt}"
        );
        let reads = code_read_events(&events);
        assert_eq!(reads.len(), 1, "events: {:?}", events.borrow());
        assert_eq!(reads[0].1, 1);
        assert_eq!(reads[0].2, "src/model.rs");
        match action {
            Action::Patch { path, op } => {
                assert_eq!(path, PathBuf::from("src/lib.rs"));
                let lib = std::fs::read_to_string(root.join("src/lib.rs")).unwrap();
                let after = crate::patcher::apply_patch(&lib, &op).expect("the patch applies");
                assert!(after.contains("pub fn greet"), "patched file: {after}");
            }
            other => panic!("expected a Patch action, got {other:?}"),
        }
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn read_of_cargo_toml_outside_plan_targets_works() {
        // ADR-042, the other expense-cli death: the code role asked
        // for Cargo.toml (crate name / edition), which is never a
        // plan target. It is inside the workspace, so it reads.
        let (root, _short, valid) = patch_lib_root("read-cargo-toml");
        std::fs::write(
            root.join("Cargo.toml"),
            "[package]\nname = \"expense\"\nedition = \"2021\"\n",
        )
        .unwrap();
        let read = read_reply("Cargo.toml", None);
        let (port, server, bodies) =
            run_fake_router_capturing(vec![(200, chat_body(&read)), (200, chat_body(&valid))]);
        let (mut planner, events) = patch_lib_planner(&root, port);
        let session = Session::new();
        let action = planner
            .code_action(&session)
            .expect("the patch after the Cargo.toml read yields a patch");
        server.join().expect("fake Router thread");
        let bodies = bodies.lock().expect("request recorder");
        assert_eq!(bodies.len(), 2, "bodies: {bodies:?}");
        let prompt = user_prompt_of(&bodies[1]);
        assert!(
            prompt.contains("READ FILE Cargo.toml"),
            "re-prompt must inline Cargo.toml: {prompt}"
        );
        assert!(
            prompt.contains("name = \"expense\""),
            "re-prompt must carry Cargo.toml's content: {prompt}"
        );
        let reads = code_read_events(&events);
        assert_eq!(reads.len(), 1, "events: {:?}", events.borrow());
        assert_eq!(reads[0].2, "Cargo.toml");
        match action {
            Action::Patch { path, .. } => assert_eq!(path, PathBuf::from("src/lib.rs")),
            other => panic!("expected a Patch action, got {other:?}"),
        }
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn read_outside_the_workspace_is_refused_without_inlining() {
        // ADR-042 confinement: a `..` escape aborts naming the rule,
        // inlines nothing, and emits no CodeRead event.
        let (root, _short, _valid) = patch_lib_root("read-escape");
        let outside_name = format!(
            "{}-outside.txt",
            root.file_name().unwrap().to_string_lossy()
        );
        let outside = root.parent().unwrap().join(&outside_name);
        std::fs::write(&outside, "OUTSIDE_WORKSPACE_MARKER\n").unwrap();
        let read = read_reply(&format!("../{outside_name}"), None);
        let (port, server, bodies) = run_fake_router_capturing(vec![(200, chat_body(&read))]);
        let (mut planner, events) = patch_lib_planner(&root, port);
        let session = Session::new();
        match planner.code_action(&session) {
            Err(EngineError::Aborted(msg)) => {
                assert!(msg.contains("outside the workspace"), "message: {msg}");
                assert!(msg.contains(&outside_name), "message: {msg}");
            }
            other => panic!("expected Aborted(outside the workspace), got {other:?}"),
        }
        server.join().expect("fake Router thread");
        // Bounded: exactly one completion — the refusal happens
        // before any re-prompt, so no second request is placed and
        // the outside content never reaches the provider.
        let bodies = bodies.lock().expect("request recorder");
        assert_eq!(bodies.len(), 1, "bodies: {bodies:?}");
        assert!(
            !bodies[0].contains("OUTSIDE_WORKSPACE_MARKER"),
            "outside content must never be inlined: {}",
            bodies[0]
        );
        assert!(
            code_read_events(&events).is_empty(),
            "a refused read emits no CodeRead event: {:?}",
            events.borrow()
        );
        let _ = std::fs::remove_file(&outside);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn read_of_a_secret_file_is_refused_without_inlining() {
        // ADR-042 denylist: inlining sends content to the provider,
        // so a secret-looking file aborts naming the rule and its
        // content never leaves the workspace.
        let (root, _short, _valid) = patch_lib_root("read-secret");
        std::fs::write(root.join(".env"), "API_KEY=SECRET_MARKER\n").unwrap();
        let read = read_reply(".env", None);
        let (port, server, bodies) = run_fake_router_capturing(vec![(200, chat_body(&read))]);
        let (mut planner, events) = patch_lib_planner(&root, port);
        let session = Session::new();
        match planner.code_action(&session) {
            Err(EngineError::Aborted(msg)) => {
                assert!(msg.contains("secret-looking"), "message: {msg}");
                assert!(msg.contains(".env"), "message: {msg}");
            }
            other => panic!("expected Aborted(secret-looking), got {other:?}"),
        }
        server.join().expect("fake Router thread");
        let bodies = bodies.lock().expect("request recorder");
        assert_eq!(bodies.len(), 1, "bodies: {bodies:?}");
        assert!(
            !bodies[0].contains("SECRET_MARKER"),
            "secret content must never be inlined: {}",
            bodies[0]
        );
        assert!(
            code_read_events(&events).is_empty(),
            "a refused read emits no CodeRead event: {:?}",
            events.borrow()
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn read_resolution_allows_absolute_inside_and_refuses_escapes() {
        // ADR-042 resolution, directly: an absolute path inside the
        // workspace reads (labelled workspace-relative); an absolute
        // path outside and a `..` escape are refused; on Unix, a
        // symlink escaping the workspace is refused by confinement
        // and a symlink with an innocent name pointing at `.env` is
        // refused by the denylist on the resolved target.
        let (root, _short, _valid) = patch_lib_root("read-resolution");
        std::fs::write(root.join("Cargo.toml"), "[package]\nname = \"expense\"\n").unwrap();
        let planner = LiveRouterPlanner::new(&root);

        let inline = planner
            .read_inline(&root.join("Cargo.toml"), None)
            .expect("an absolute path inside the workspace reads");
        assert!(inline.found);
        assert_eq!(inline.file, "Cargo.toml");
        assert!(
            inline.section.contains("READ FILE Cargo.toml"),
            "section: {}",
            inline.section
        );

        // An absolute path inside the workspace that does not exist
        // is the missing-file re-prompt, labelled relative.
        let inline = planner
            .read_inline(&root.join("src/missing.rs"), None)
            .expect("a missing absolute-inside path re-prompts");
        assert!(!inline.found);
        assert_eq!(inline.file, "src/missing.rs");

        let outside_name = format!(
            "{}-outside.txt",
            root.file_name().unwrap().to_string_lossy()
        );
        let outside = root.parent().unwrap().join(&outside_name);
        std::fs::write(&outside, "OUTSIDE_WORKSPACE_MARKER\n").unwrap();
        for escape in [
            outside.clone(),
            PathBuf::from(format!("../{outside_name}")),
            PathBuf::from("src/../../").join(&outside_name),
        ] {
            match planner.read_inline(&escape, None) {
                Err(EngineError::Aborted(msg)) => {
                    assert!(msg.contains("outside the workspace"), "message: {msg}")
                }
                Err(other) => panic!("expected Aborted(outside), got {other:?}"),
                Ok(inline) => panic!(
                    "escape {} must not inline: {}",
                    escape.display(),
                    inline.section
                ),
            }
        }

        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(&outside, root.join("src/escape.txt")).unwrap();
            match planner.read_inline(Path::new("src/escape.txt"), None) {
                Err(EngineError::Aborted(msg)) => {
                    assert!(msg.contains("outside the workspace"), "message: {msg}")
                }
                Err(other) => panic!("expected Aborted(outside), got {other:?}"),
                Ok(inline) => panic!("symlink escape must not inline: {}", inline.section),
            }
            // A missing file through a symlinked directory that
            // leaves the workspace is a confinement escape, not a
            // missing-file re-prompt.
            let outside_dir = root.parent().unwrap().join(format!(
                "{}-outside-dir",
                root.file_name().unwrap().to_string_lossy()
            ));
            std::fs::create_dir_all(&outside_dir).unwrap();
            std::os::unix::fs::symlink(&outside_dir, root.join("src/outdir")).unwrap();
            match planner.read_inline(Path::new("src/outdir/missing.txt"), None) {
                Err(EngineError::Aborted(msg)) => {
                    assert!(msg.contains("outside the workspace"), "message: {msg}")
                }
                Err(other) => panic!("expected Aborted(outside), got {other:?}"),
                Ok(inline) => panic!(
                    "missing path through an escaping symlink must not re-prompt: {}",
                    inline.section
                ),
            }
            let _ = std::fs::remove_dir_all(&outside_dir);
            std::fs::write(root.join(".env"), "API_KEY=SECRET_MARKER\n").unwrap();
            std::os::unix::fs::symlink("../.env", root.join("src/innocent.txt")).unwrap();
            match planner.read_inline(Path::new("src/innocent.txt"), None) {
                Err(EngineError::Aborted(msg)) => {
                    assert!(msg.contains("secret-looking"), "message: {msg}")
                }
                Err(other) => panic!("expected Aborted(secret-looking), got {other:?}"),
                Ok(inline) => panic!("symlink to .env must not inline: {}", inline.section),
            }
        }

        let _ = std::fs::remove_file(&outside);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn secret_read_path_matcher_classifies_the_denylist() {
        for path in [
            ".env",
            ".env.local",
            ".envrc",
            "config/credentials.json",
            "credentials",
            "id_rsa",
            "id_rsa.pub",
            "id_ed25519",
            "keys/prod.pem",
            "certs/app.key",
            "cert.p12",
            "cert.pfx",
            "app.keystore",
            "app.jks",
            "vault.kdbx",
            ".ssh/config",
            ".aws/credentials",
            ".gnupg/pubring.kbx",
            ".git/config",
            "keys/prod.ppk",
            ".netrc",
            ".npmrc",
            ".git-credentials",
            "secrets.yaml",
            "secrets",
            "app.secret",
            ".ENV",
            "ID_RSA",
            "Prod.PEM",
        ] {
            assert!(
                is_secret_read_path(Path::new(path)),
                "secret shape must match: {path}"
            );
        }
        for path in [
            "Cargo.toml",
            "src/model.rs",
            "src/environment.rs",
            "src/keyboard.rs",
            "monkey.txt",
            "src/secrets_manager.rs",
            "docs/env.md",
            "src/tokenizer.rs",
        ] {
            assert!(
                !is_secret_read_path(Path::new(path)),
                "ordinary file must not match: {path}"
            );
        }
    }

    #[test]
    fn read_of_a_nonexistent_workspace_file_reprompts_within_the_budget() {
        // ADR-042: a missing in-workspace file is not an abort. The
        // round is spent, the re-prompt says the file does not
        // exist, and the model patches with what it has.
        let (root, _short, valid) = patch_lib_root("read-missing");
        let read = read_reply("src/missing.rs", None);
        let (port, server, bodies) =
            run_fake_router_capturing(vec![(200, chat_body(&read)), (200, chat_body(&valid))]);
        let (mut planner, events) = patch_lib_planner(&root, port);
        let session = Session::new();
        let action = planner
            .code_action(&session)
            .expect("the patch after the missing-file re-prompt yields a patch");
        server.join().expect("fake Router thread");
        let bodies = bodies.lock().expect("request recorder");
        assert_eq!(bodies.len(), 2, "bodies: {bodies:?}");
        let prompt = user_prompt_of(&bodies[1]);
        assert!(
            prompt.contains("could not be inlined"),
            "re-prompt must say the read could not be inlined: {prompt}"
        );
        assert!(
            prompt.contains("src/missing.rs does not exist in the workspace"),
            "re-prompt must name the missing file: {prompt}"
        );
        let reads = code_read_events(&events);
        assert_eq!(reads.len(), 1, "events: {:?}", events.borrow());
        assert_eq!(reads[0].1, 1);
        assert_eq!(reads[0].2, "src/missing.rs");
        match action {
            Action::Patch { path, .. } => assert_eq!(path, PathBuf::from("src/lib.rs")),
            other => panic!("expected a Patch action, got {other:?}"),
        }
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn read_of_a_directory_reprompts_within_the_budget() {
        // ADR-042: a directory is not a regular file; like a missing
        // path it re-prompts within the round bound instead of
        // aborting (and never blocks opening a FIFO or device).
        let (root, _short, valid) = patch_lib_root("read-directory");
        let read = read_reply("src", None);
        let (port, server, bodies) =
            run_fake_router_capturing(vec![(200, chat_body(&read)), (200, chat_body(&valid))]);
        let (mut planner, events) = patch_lib_planner(&root, port);
        let session = Session::new();
        let action = planner
            .code_action(&session)
            .expect("the patch after the directory re-prompt yields a patch");
        server.join().expect("fake Router thread");
        let bodies = bodies.lock().expect("request recorder");
        assert_eq!(bodies.len(), 2, "bodies: {bodies:?}");
        let prompt = user_prompt_of(&bodies[1]);
        assert!(
            prompt.contains("READ PATH src is not a regular file"),
            "re-prompt must say the path is not a regular file: {prompt}"
        );
        let reads = code_read_events(&events);
        assert_eq!(reads.len(), 1, "events: {:?}", events.borrow());
        assert_eq!(reads[0].2, "src");
        match action {
            Action::Patch { path, .. } => assert_eq!(path, PathBuf::from("src/lib.rs")),
            other => panic!("expected a Patch action, got {other:?}"),
        }
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn four_read_rounds_then_patch() {
        // ADR-048: a context-gathering model may read every
        // non-target file of a five-file task inside one two-file
        // step — four rounds — and then patch. Under the old
        // two-round cap the third ask killed the expense-cli run.
        let (root, _short, valid) = patch_lib_root("read-four-then-patch");
        std::fs::write(root.join("src/model.rs"), "pub struct Expense;\n").unwrap();
        std::fs::write(root.join("src/store.rs"), "pub struct Store;\n").unwrap();
        std::fs::write(root.join("src/report.rs"), "pub fn total() {}\n").unwrap();
        std::fs::write(root.join("Cargo.toml"), "[package]\nname = \"expense\"\n").unwrap();
        let (port, server, bodies) = run_fake_router_capturing(vec![
            (200, chat_body(&read_reply("src/model.rs", None))),
            (200, chat_body(&read_reply("src/store.rs", None))),
            (200, chat_body(&read_reply("src/report.rs", None))),
            (200, chat_body(&read_reply("Cargo.toml", None))),
            (200, chat_body(&valid)),
        ]);
        let (mut planner, events) = patch_lib_planner(&root, port);
        let session = Session::new();
        let action = planner
            .code_action(&session)
            .expect("four reads then a patch yields the patch");
        server.join().expect("fake Router thread");
        let bodies = bodies.lock().expect("request recorder");
        assert_eq!(bodies.len(), 5, "bodies: {bodies:?}");
        let reads = code_read_events(&events);
        assert_eq!(reads.len(), 4, "events: {:?}", events.borrow());
        assert_eq!(
            reads.iter().map(|r| r.1).collect::<Vec<_>>(),
            vec![1, 2, 3, 4],
            "rounds count up within the budget: {reads:?}"
        );
        assert!(matches!(action, Action::Patch { .. }), "action: {action:?}");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn fifth_read_round_aborts_naming_the_limit() {
        // Four workspace reads succeed (ADR-042 scope, ADR-048
        // budget); the fifth read request aborts instead of
        // inlining. The bound moved from two to four, not away.
        let (root, _short, _valid) = patch_lib_root("read-fifth-round");
        std::fs::write(root.join("src/model.rs"), "pub struct Expense;\n").unwrap();
        std::fs::write(root.join("src/store.rs"), "pub struct Store;\n").unwrap();
        std::fs::write(root.join("src/report.rs"), "pub fn total() {}\n").unwrap();
        std::fs::write(root.join("Cargo.toml"), "[package]\nname = \"expense\"\n").unwrap();
        let (port, server, bodies) = run_fake_router_capturing(vec![
            (200, chat_body(&read_reply("src/model.rs", None))),
            (200, chat_body(&read_reply("src/store.rs", None))),
            (200, chat_body(&read_reply("src/report.rs", None))),
            (200, chat_body(&read_reply("Cargo.toml", None))),
            (200, chat_body(&read_reply("src/lib.rs", None))),
        ]);
        let (mut planner, events) = patch_lib_planner(&root, port);
        let session = Session::new();
        match planner.code_action(&session) {
            Err(EngineError::Aborted(msg)) => {
                assert!(msg.contains("read round 5"), "message: {msg}");
                assert!(msg.contains("at most 4 read rounds"), "message: {msg}");
            }
            other => panic!("expected Aborted(read limit), got {other:?}"),
        }
        server.join().expect("fake Router thread");
        let bodies = bodies.lock().expect("request recorder");
        assert_eq!(bodies.len(), 5, "bodies: {bodies:?}");
        let reads = code_read_events(&events);
        assert_eq!(reads.len(), 4, "events: {:?}", events.borrow());
        assert_eq!(reads[0].1, 1);
        assert_eq!(reads[0].2, "src/model.rs");
        assert_eq!(reads[3].1, 4);
        assert_eq!(reads[3].2, "Cargo.toml");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn patches_win_over_a_read_in_the_same_reply() {
        // ADR-037 precedence: a reply carrying both patches and a
        // read is progress — the patches apply and the read is
        // ignored, not honoured. The read names a path outside the
        // workspace, which would abort on its own; that it does not
        // abort here pins the precedence.
        let (root, _short, valid) = patch_lib_root("read-with-patches");
        let mut combined: serde_json::Value =
            serde_json::from_str(&valid).expect("the patch reply parses");
        combined["read"] = serde_json::json!({"file": "../outside.txt"});
        let reply = combined.to_string();
        let (port, server, bodies) = run_fake_router_capturing(vec![(200, chat_body(&reply))]);
        let (mut planner, events) = patch_lib_planner(&root, port);
        let session = Session::new();
        let action = planner
            .code_action(&session)
            .expect("the patches in the combined reply yield a patch");
        server.join().expect("fake Router thread");
        let bodies = bodies.lock().expect("request recorder");
        assert_eq!(bodies.len(), 1, "bodies: {bodies:?}");
        assert!(
            code_read_events(&events).is_empty(),
            "no read round for a reply that already patches: {:?}",
            events.borrow()
        );
        match action {
            Action::Patch { path, op } => {
                assert_eq!(path, PathBuf::from("src/lib.rs"));
                let lib = std::fs::read_to_string(root.join("src/lib.rs")).unwrap();
                let after = crate::patcher::apply_patch(&lib, &op).expect("the patch applies");
                assert!(after.contains("pub fn greet"), "patched file: {after}");
            }
            other => panic!("expected a Patch action, got {other:?}"),
        }
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn read_with_a_missing_file_name_aborts_honestly() {
        // ADR-051 deliberate update: the first malformed read now
        // gets one corrective re-prompt instead of aborting on the
        // spot, so the abort needs a second malformed reply — and
        // then keeps the pre-ADR-051 error shape exactly.
        let (root, _short, _valid) = patch_lib_root("read-no-file");
        let read = read_reply("", None);
        let (port, server, bodies) =
            run_fake_router_capturing(vec![(200, chat_body(&read)), (200, chat_body(&read))]);
        let (mut planner, events) = patch_lib_planner(&root, port);
        let session = Session::new();
        match planner.code_action(&session) {
            Err(EngineError::Aborted(msg)) => {
                assert!(msg.contains("named none"), "message: {msg}");
            }
            other => panic!("expected Aborted(named none), got {other:?}"),
        }
        server.join().expect("fake Router thread");
        let bodies = bodies.lock().expect("request recorder");
        assert_eq!(bodies.len(), 2, "bodies: {bodies:?}");
        let malformed = malformed_read_events(&events);
        assert_eq!(malformed.len(), 1, "events: {:?}", events.borrow());
        assert_eq!(malformed[0].0, "code");
        assert_eq!(malformed[0].1, 1);
        assert!(!malformed[0].2, "second malformed read is no success");
        assert!(
            malformed[0].3.contains("empty string"),
            "detail: {}",
            malformed[0].3
        );
        assert!(
            code_read_events(&events).is_empty(),
            "a malformed read spends no read round: {:?}",
            events.borrow()
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn malformed_read_then_real_patch_on_reprompt() {
        // ADR-051: the live shape — a read request naming no file
        // (here whitespace only) — gets one corrective re-prompt,
        // and the patch on the re-prompt reply applies.
        let (root, short, valid) = patch_lib_root("malformed-read-then-patch");
        let read = read_reply("  ", None);
        let (port, server, bodies) =
            run_fake_router_capturing(vec![(200, chat_body(&read)), (200, chat_body(&valid))]);
        let (mut planner, events) = patch_lib_planner(&root, port);
        let session = Session::new();
        let action = planner
            .code_action(&session)
            .expect("the re-prompt patch yields a patch");
        server.join().expect("fake Router thread");
        let bodies = bodies.lock().expect("request recorder");
        assert_eq!(bodies.len(), 2, "bodies: {bodies:?}");
        // The second request is the malformed-read re-prompt: it
        // names the unnamed file and offers the ways out.
        let prompt = user_prompt_of(&bodies[1]);
        assert!(
            prompt.contains("asked to read a file but named none"),
            "re-prompt: {prompt}"
        );
        assert!(
            prompt.contains("non-empty \"file\""),
            "re-prompt must state the rule: {prompt}"
        );
        assert!(
            prompt.contains("abort"),
            "re-prompt must offer the abort way out: {prompt}"
        );
        // ADR-054: the correction rides on the original code prompt.
        assert_follow_up_carries_original(&prompt, "Add a greet function.", &short);
        let malformed = malformed_read_events(&events);
        assert_eq!(malformed.len(), 1, "events: {:?}", events.borrow());
        assert_eq!(malformed[0].0, "code");
        assert_eq!(malformed[0].1, 1);
        assert!(malformed[0].2);
        assert!(
            malformed[0].3.contains("whitespace only"),
            "detail: {}",
            malformed[0].3
        );
        assert!(
            code_read_events(&events).is_empty(),
            "a malformed read spends no read round: {:?}",
            events.borrow()
        );
        match action {
            Action::Patch { path, op } => {
                assert_eq!(path, PathBuf::from("src/lib.rs"));
                let lib = std::fs::read_to_string(root.join("src/lib.rs")).unwrap();
                let after = crate::patcher::apply_patch(&lib, &op).expect("the patch applies");
                assert!(after.contains("pub fn greet"), "patched file: {after}");
            }
            other => panic!("expected a Patch action, got {other:?}"),
        }
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn malformed_read_then_well_formed_read_then_patch() {
        // ADR-051: the corrective re-prompt may be answered with a
        // well-formed read — that counts as the re-prompt
        // succeeding, the content is inlined as read round 1 (the
        // malformed ask spent no round), and the patch applies.
        let (root, _short, valid) = patch_lib_root("malformed-read-then-read");
        let malformed = r#"{"patches":[],"read":{"block_hash":"1A2B"},"done":false,"abort":null}"#;
        let read = read_reply("src/lib.rs", None);
        let (port, server, bodies) = run_fake_router_capturing(vec![
            (200, chat_body(malformed)),
            (200, chat_body(&read)),
            (200, chat_body(&valid)),
        ]);
        let (mut planner, events) = patch_lib_planner(&root, port);
        let session = Session::new();
        let action = planner
            .code_action(&session)
            .expect("the patch after the read yields a patch");
        server.join().expect("fake Router thread");
        let bodies = bodies.lock().expect("request recorder");
        assert_eq!(bodies.len(), 3, "bodies: {bodies:?}");
        let prompt = user_prompt_of(&bodies[2]);
        assert!(
            prompt.contains("READ FILE src/lib.rs"),
            "the well-formed read inlines the file: {prompt}"
        );
        let malformed_events = malformed_read_events(&events);
        assert_eq!(malformed_events.len(), 1, "events: {:?}", events.borrow());
        assert!(malformed_events[0].2, "a well-formed read succeeds");
        assert!(
            malformed_events[0].3.contains("no \"file\" field"),
            "detail: {}",
            malformed_events[0].3
        );
        let reads = code_read_events(&events);
        assert_eq!(reads.len(), 1, "events: {:?}", events.borrow());
        assert_eq!(reads[0].1, 1, "the malformed ask spent no round");
        assert_eq!(reads[0].2, "src/lib.rs");
        match action {
            Action::Patch { path, .. } => assert_eq!(path, PathBuf::from("src/lib.rs")),
            other => panic!("expected a Patch action, got {other:?}"),
        }
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn malformed_read_and_empty_action_compose_in_one_call() {
        // ADR-051 composition (ADR-043): a malformed read answered
        // with an empty action still gets the empty-action
        // re-prompt, and each one-shot fires exactly once.
        let (root, _short, valid) = patch_lib_root("malformed-read-then-empty");
        let read = read_reply("", None);
        let (port, server, bodies) = run_fake_router_capturing(vec![
            (200, chat_body(&read)),
            (200, chat_body(EMPTY_ACTION)),
            (200, chat_body(&valid)),
        ]);
        let (mut planner, events) = patch_lib_planner(&root, port);
        let session = Session::new();
        let action = planner
            .code_action(&session)
            .expect("the patch after both re-prompts yields a patch");
        server.join().expect("fake Router thread");
        let bodies = bodies.lock().expect("request recorder");
        assert_eq!(bodies.len(), 3, "bodies: {bodies:?}");
        let malformed = malformed_read_events(&events);
        assert_eq!(malformed.len(), 1, "events: {:?}", events.borrow());
        assert!(
            !malformed[0].2,
            "an empty reply does not make the malformed-read re-prompt a success"
        );
        let empties = empty_action_events(&events);
        assert_eq!(empties.len(), 1, "events: {:?}", events.borrow());
        assert!(empties[0].2);
        match action {
            Action::Patch { path, .. } => assert_eq!(path, PathBuf::from("src/lib.rs")),
            other => panic!("expected a Patch action, got {other:?}"),
        }
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn empty_action_then_malformed_read_compose_in_one_call() {
        // ADR-051 composition, the other order: an empty action
        // answered with a malformed read still gets the
        // malformed-read re-prompt, and each one-shot fires once.
        let (root, _short, valid) = patch_lib_root("empty-then-malformed-read");
        let read = read_reply("", None);
        let (port, server, bodies) = run_fake_router_capturing(vec![
            (200, chat_body(EMPTY_ACTION)),
            (200, chat_body(&read)),
            (200, chat_body(&valid)),
        ]);
        let (mut planner, events) = patch_lib_planner(&root, port);
        let session = Session::new();
        let action = planner
            .code_action(&session)
            .expect("the patch after both re-prompts yields a patch");
        server.join().expect("fake Router thread");
        let bodies = bodies.lock().expect("request recorder");
        assert_eq!(bodies.len(), 3, "bodies: {bodies:?}");
        let empties = empty_action_events(&events);
        assert_eq!(empties.len(), 1, "events: {:?}", events.borrow());
        assert!(
            empties[0].2,
            "the empty-action re-prompt's own reply was not empty — \
             it carried an attempted action (the malformed read), \
             whose own re-prompt event tells the rest"
        );
        let malformed = malformed_read_events(&events);
        assert_eq!(malformed.len(), 1, "events: {:?}", events.borrow());
        assert!(malformed[0].2);
        match action {
            Action::Patch { path, .. } => assert_eq!(path, PathBuf::from("src/lib.rs")),
            other => panic!("expected a Patch action, got {other:?}"),
        }
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn unknown_block_hash_falls_back_to_the_whole_small_file() {
        // ADR-037 edge case: an unknown hash on a file that fits the
        // whole-file cap inlines the whole file instead of aborting.
        let (root, _short, valid) = patch_lib_root("read-unknown-hash");
        let lib = std::fs::read_to_string(root.join("src/lib.rs")).unwrap();
        let used: std::collections::HashSet<u16> = segment_blocks(&lib)
            .iter()
            .map(|b| (b.hash >> 48) as u16)
            .collect();
        let unknown = (0u16..=0xFFFF)
            .find(|h| !used.contains(h))
            .expect("a 4-hex hash the fixture does not use");
        let read = read_reply("src/lib.rs", Some(&format!("{unknown:04X}")));
        let (port, server, bodies) =
            run_fake_router_capturing(vec![(200, chat_body(&read)), (200, chat_body(&valid))]);
        let (mut planner, events) = patch_lib_planner(&root, port);
        let session = Session::new();
        let action = planner
            .code_action(&session)
            .expect("the whole-file fallback lets the patch apply");
        server.join().expect("fake Router thread");
        let bodies = bodies.lock().expect("request recorder");
        assert_eq!(bodies.len(), 2, "bodies: {bodies:?}");
        let prompt = user_prompt_of(&bodies[1]);
        assert!(
            prompt.contains("READ FILE src/lib.rs"),
            "unknown hash on a small file falls back to the whole file: {prompt}"
        );
        assert!(
            prompt.contains("was not found"),
            "the fallback must say the hash was not found: {prompt}"
        );
        let reads = code_read_events(&events);
        assert_eq!(reads.len(), 1, "events: {:?}", events.borrow());
        assert_eq!(reads[0].3, Some(format!("{unknown:04X}")));
        match action {
            Action::Patch { path, .. } => assert_eq!(path, PathBuf::from("src/lib.rs")),
            other => panic!("expected a Patch action, got {other:?}"),
        }
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn large_file_slice_carries_block_index_and_targeted_blocks_only() {
        // ADR-105 (wave-19 dogfood): a coder in a 136 KB file
        // invented block hashes because the slice showed neither
        // the valid hash set nor targeted-only content. The
        // slice now carries a bounded block index (targeted
        // marked) plus the targeted block verbatim — and no
        // other block bodies.
        let root = temp_root("large-slice");
        std::fs::create_dir_all(root.join("src")).unwrap();
        let mut big = String::new();
        for n in 0..220 {
            big.push_str(&format!(
                "pub fn handler_{n}(value: u64) -> u64 {{\n    // unique_body_marker_{n}\n    value + {n}\n}}\n\n"
            ));
        }
        assert!(big.len() > REFERENCE_MAX_BYTES);
        std::fs::write(root.join("src/big.rs"), &big).unwrap();
        std::fs::write(root.join(".ai/active_task.md"), "Change handler_200.").unwrap();
        let blocks = segment_blocks(&big);
        let target = blocks
            .iter()
            .find(|b| b.signature.contains("handler_200"))
            .expect("target block")
            .hash;
        let mut planner = LiveRouterPlanner::with_config(LivePlannerConfig {
            task_prompt: Some("Change handler_200 to double its input".to_string()),
            ..LivePlannerConfig::default_for(&root)
        });
        planner.plan_targets = vec![Target {
            file: PathBuf::from("src/big.rs"),
            block_hash: Some(target),
        }];
        let session = Session::new();
        let prompt = planner.code_prompt(&session).expect("code prompt");
        assert!(prompt.contains("BLOCK INDEX src/big.rs"), "{prompt}");
        assert!(prompt.contains("handler_200"), "{prompt}");
        assert!(prompt.contains("<- targeted below"), "{prompt}");
        assert!(prompt.contains("unique_body_marker_200"), "{prompt}");
        // ADR-109 adjacency: immediate neighbours ride along
        // (a shown block can end mid-call); distant bodies
        // stay out.
        assert!(prompt.contains("unique_body_marker_199"), "{prompt}");
        assert!(
            !prompt.contains("unique_body_marker_190"),
            "distant bodies stay out: {prompt}"
        );
        assert!(prompt.contains("never invent a hash"), "{prompt}");
        // Index is bounded (ADR-107 Standard tier cap 2048 +
        // header/note).
        // ADR-107: the rules head mentions BLOCK INDEX before
        // the section itself; measure from the section header.
        let index_start = prompt.find("BLOCK INDEX src/big.rs").unwrap();
        let index_end = prompt[index_start..]
            .find("BLOCK hash=")
            .map(|at| index_start + at)
            .unwrap_or(prompt.len());
        assert!(
            index_end - index_start <= 2048 + 256,
            "index {} bytes",
            index_end - index_start
        );
        // ADR-107 cache-prefix ordering: stable head (schema +
        // rules) precedes volatile blocks; diagnostics/session
        // stay after them.
        let schema_at = prompt.find("Reply with JSON only").unwrap();
        let blocks_at = prompt.find("EXACT BLOCKS TO EDIT").unwrap();
        let session_at = prompt.find("SESSION CONTEXT").unwrap();
        assert!(schema_at < blocks_at && blocks_at < session_at, "{prompt}");
        // ADR-107 diet pin: schema+rules head stays bounded.
        assert!(
            blocks_at - schema_at <= 2048,
            "stable head {} bytes",
            blocks_at - schema_at
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn large_file_without_target_shows_relevant_blocks_not_first_24() {
        // ADR-105: no targeted block in a large file shows the
        // task-relevant blocks (tier-capped) + index, never a
        // first-24 dump the model then guesses beyond.
        let root = temp_root("large-slice-untargeted");
        std::fs::create_dir_all(root.join("src")).unwrap();
        let mut big = String::new();
        for n in 0..400 {
            big.push_str(&format!(
                "pub fn handler_{n}(value: u64) -> u64 {{\n    value + {n}\n}}\n\n"
            ));
        }
        big.push_str("pub fn eval_list() -> Vec<String> {\n    Vec::new()\n}\n");
        std::fs::write(root.join("src/big.rs"), &big).unwrap();
        std::fs::write(root.join(".ai/active_task.md"), "Add eval list.").unwrap();
        let mut planner = LiveRouterPlanner::with_config(LivePlannerConfig {
            task_prompt: Some("Add an eval --list flag".to_string()),
            ..LivePlannerConfig::default_for(&root)
        });
        planner.plan_targets = vec![Target {
            file: PathBuf::from("src/big.rs"),
            block_hash: None,
        }];
        let session = Session::new();
        let prompt = planner.code_prompt(&session).expect("code prompt");
        assert!(prompt.contains("BLOCK INDEX src/big.rs"), "{prompt}");
        assert!(prompt.contains("no block was targeted"), "{prompt}");
        assert!(prompt.contains("pub fn eval_list"), "{prompt}");
        let verbatim_blocks = prompt.matches("BLOCK hash=").count();
        assert!(
            verbatim_blocks <= 4,
            "{verbatim_blocks} verbatim blocks, want tier-capped relevant only"
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn large_file_slice_supplements_target_with_task_relevant_blocks() {
        // ADR-105 (wave-20 dogfood): the Boss targeted the
        // imports of a 136 KB file; the Eval definition sat
        // past the block index's file-order fill and the coder
        // oriented until its budget died. Task-relevant blocks
        // now ride verbatim (tier-capped) and win index slots.
        let root = temp_root("large-slice-supplement");
        std::fs::create_dir_all(root.join("src")).unwrap();
        let mut big = String::from("use std::path::PathBuf;\n\n");
        for n in 0..400 {
            big.push_str(&format!(
                "pub fn handler_{n}(value: u64) -> u64 {{\n    value + {n}\n}}\n\n"
            ));
        }
        big.push_str("pub fn run_eval_command() -> i32 {\n    // eval_body_marker\n    0\n}\n");
        assert!(big.len() > REFERENCE_MAX_BYTES);
        std::fs::write(root.join("src/big.rs"), &big).unwrap();
        std::fs::write(root.join(".ai/active_task.md"), "Add eval --list.").unwrap();
        let first = segment_blocks(&big).first().expect("first block").hash;
        let mut planner = LiveRouterPlanner::with_config(LivePlannerConfig {
            task_prompt: Some("Add an eval --list flag".to_string()),
            ..LivePlannerConfig::default_for(&root)
        });
        planner.plan_targets = vec![Target {
            file: PathBuf::from("src/big.rs"),
            block_hash: Some(first),
        }];
        let session = Session::new();
        let prompt = planner.code_prompt(&session).expect("code prompt");
        assert!(prompt.contains("task-relevant block(s) shown"), "{prompt}");
        assert!(prompt.contains("eval_body_marker"), "{prompt}");
        assert!(prompt.contains("run_eval_command"), "{prompt}");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn large_file_slice_includes_dispatch_chain_for_new_subcommand() {
        // Wave-29 dogfood shape: adding `runs count` to a
        // 3,701-line commands.rs. The slice showed the
        // subcommand enum (Boss-targeted) and the list tail,
        // but not the if-let dispatch chain hundreds of blocks
        // away; adjacency could not reach it and the
        // supplement slots went to incidental `count` matches.
        // Usage sites of the task-named enum must ride the
        // slice within the tier budget.
        let root = temp_root("large-slice-dispatch");
        std::fs::create_dir_all(root.join("src")).unwrap();
        let mut big = String::from(
            "#[derive(Subcommand)]\npub enum RunsCommand {\n    Summary {\n        run_id: String,\n    },\n    Show {\n        run_id: String,\n    },\n    Diff {\n        run_id: String,\n    },\n}\n\n",
        );
        // Incidental rare-word matches competing for the
        // supplement slots: `count`/`subcommand` in a
        // signature, defining nothing task-named — the
        // `report.run_count` shape from the dogfood file.
        for name in ["check_a", "check_b", "check_c"] {
            big.push_str(&format!(
                "pub fn {name}(report: Report) -> u64 {{\n    match report.kind {{\n        Kind::A => {{\n            report.total\n        }}\n        _ if report.subcommand_count > 0 => {{\n            // noise_marker_{name}\n            1\n        }}\n        _ => 0,\n    }}\n}}\n\n"
            ));
        }
        for n in 0..400 {
            big.push_str(&format!(
                "pub fn handler_{n}(value: u64) -> u64 {{\n    value + {n}\n}}\n\n"
            ));
        }
        big.push_str(
            // The dispatch head's signature names no task word
            // and the list tail matches none either: only the
            // `RunsCommand::` usage sites can pull the chain
            // into the slice, as in the dogfood file.
            "pub fn route_action(action: Option<Cmd>) -> i32 {\n    if let Some(RunsCommand::Show { run_id }) = action {\n        // dispatch_show_marker\n        return show_run(run_id);\n    }\n    if let Some(RunsCommand::Diff { run_id }) = action {\n        // dispatch_diff_marker\n        return diff_run(run_id);\n    }\n    print_list_tail()\n}\n\nfn print_list_tail() -> i32 {\n    // list_tail_marker\n    0\n}\n",
        );
        assert!(big.len() > REFERENCE_MAX_BYTES);
        std::fs::write(root.join("src/big.rs"), &big).unwrap();
        let task = "Add a `runs count` subcommand: new variant on the runs \
                    enum and handling in the existing chain, \
                    printing how many runs exist";
        std::fs::write(root.join(".ai/active_task.md"), task).unwrap();
        // The Boss targeted the enum block, as in the dogfood.
        let target = segment_blocks(&big)
            .iter()
            .find(|b| b.signature.contains("#[derive"))
            .expect("enum block")
            .hash;
        let mut planner = LiveRouterPlanner::with_config(LivePlannerConfig {
            task_prompt: Some(task.to_string()),
            ..LivePlannerConfig::default_for(&root)
        });
        planner.plan_targets = vec![Target {
            file: PathBuf::from("src/big.rs"),
            block_hash: Some(target),
        }];
        let session = Session::new();
        let prompt = planner.code_prompt(&session).expect("code prompt");
        assert!(
            prompt.contains("dispatch_show_marker"),
            "dispatch chain must be in the slice: {prompt}"
        );
        assert!(
            prompt.contains("dispatch_diff_marker"),
            "dispatch chain must be in the slice: {prompt}"
        );
        assert!(
            !prompt.contains("elided by the"),
            "dispatch must fit the slice budget, not elide: {prompt}"
        );
        let blocks_start = prompt.find("EXACT BLOCKS TO EDIT").unwrap();
        let blocks_end = prompt.find("SESSION CONTEXT").unwrap();
        assert!(
            blocks_end - blocks_start <= StrengthTier::Standard.slice_budget_bytes(),
            "slice section {} bytes exceeds the Standard budget",
            blocks_end - blocks_start
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn large_file_slice_reaches_dispatch_fallthrough_listing() {
        // Wave-30 dogfood (`runs count`, third failure): the
        // wave-29 usage-site ranking put the dispatch chain
        // in the slice, but the plain listing the new handler
        // must match is the chain's fallthrough, fragmented
        // blocks past the last usage block — beyond the old
        // +3 adjacency reach. The coder correctly aborted
        // rather than guess the enumeration API. Forward
        // adjacency now reaches the fallthrough.
        let root = temp_root("large-slice-fallthrough");
        std::fs::create_dir_all(root.join("src")).unwrap();
        let mut big = String::from(
            "#[derive(Subcommand)]\npub enum RunsCommand {\n    Summary {\n        run_id: String,\n    },\n    Show {\n        run_id: String,\n    },\n}\n\n",
        );
        for n in 0..400 {
            big.push_str(&format!(
                "pub fn handler_{n}(value: u64) -> u64 {{\n    value + {n}\n}}\n\n"
            ));
        }
        big.push_str(
            "pub fn route(action: Option<Cmd>, json: bool) -> i32 {\n    match action {\n        Cmd::Runs { action, json } => {\n            if let Some(RunsCommand::Show { run_id }) = action {\n                return match load_record(run_id) {\n                    Ok(record) => {\n                        println!(\"{record}\");\n                        0\n                    }\n                    Err(e) => agent_error(&e, json),\n                };\n            }\n            if let Some(RunsCommand::Summary { run_id }) = action {\n                return match summarize_run(run_id) {\n                    Ok(summary) => {\n                        if json {\n                            println!(\"{}\", summary.json);\n                        } else {\n                            for line in &summary.lines {\n                                println!(\"{line}\");\n                            }\n                        }\n                        match summary.kind {\n                            Kind::A => println!(\"a\"),\n                            Kind::B => println!(\"b\"),\n                            _ => println!(\"c\"),\n                        }\n                        match summary.state {\n                            State::X => println!(\"x\"),\n                            _ => println!(\"y\"),\n                        }\n                        0\n                    }\n                    Err(e) => agent_error(&e, json),\n                };\n            }\n            let now = now_ms();\n            let mut rows: Vec<String> = Vec::new();\n            for id in list_run_ids(root) {\n                // listing_marker\n                let Ok(record) = load_record(&id) else {\n                    continue;\n                };\n                rows.push(record);\n            }\n            println!(\"{}\", rows.len());\n            0\n        }\n        _ => 1,\n    }\n}\n",
        );
        assert!(big.len() > REFERENCE_MAX_BYTES);
        std::fs::write(root.join("src/big.rs"), &big).unwrap();
        let task = "Add a `runs count` subcommand printing how many runs exist, \
                    matching how the plain runs listing counts entries";
        std::fs::write(root.join(".ai/active_task.md"), task).unwrap();
        let target = segment_blocks(&big)
            .iter()
            .find(|b| b.signature.contains("#[derive"))
            .expect("enum block")
            .hash;
        let mut planner = LiveRouterPlanner::with_config(LivePlannerConfig {
            task_prompt: Some(task.to_string()),
            ..LivePlannerConfig::default_for(&root)
        });
        planner.plan_targets = vec![Target {
            file: PathBuf::from("src/big.rs"),
            block_hash: Some(target),
        }];
        let session = Session::new();
        let prompt = planner.code_prompt(&session).expect("code prompt");
        assert!(
            prompt.contains("listing_marker"),
            "fallthrough listing must ride the slice: {prompt}"
        );
        assert!(
            prompt.contains("list_run_ids"),
            "enumeration helper must be visible: {prompt}"
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn patch_or_abort_forcing_denies_orientation_after_relevant_shown() {
        // ADR-106 (wave-20 dogfood): the slice already showed
        // the task-relevant blocks of a large file; the coder
        // oriented instead of patching until budget/deadline
        // died. Standard tier gets one orientation round, then
        // a denial carrying the shown-blocks summary forces
        // patch/done/abort.
        let root = temp_root("patch-or-abort");
        std::fs::create_dir_all(root.join("src")).unwrap();
        let mut big = String::new();
        for n in 0..400 {
            big.push_str(&format!(
                "pub fn handler_{n}(value: u64) -> u64 {{\n    value + {n}\n}}\n\n"
            ));
        }
        assert!(big.len() > REFERENCE_MAX_BYTES);
        std::fs::write(root.join("src/big.rs"), &big).unwrap();
        std::fs::write(root.join(".ai/active_task.md"), "Change handler_200.").unwrap();
        let blocks = segment_blocks(&big);
        let target = blocks
            .iter()
            .find(|b| b.signature.contains("handler_200"))
            .expect("target block")
            .hash;
        let short = format!("{:04X}", (target >> 48) as u16);
        let other = blocks
            .iter()
            .find(|b| b.signature.contains("handler_201"))
            .expect("other block")
            .hash;
        let other_short = format!("{:04X}", (other >> 48) as u16);
        let patch = format!(
            "{{\"patches\":[{{\"file\":\"src/big.rs\",\"target_hash\":\"{short}\",\"replacement\":{}}}],\"done\":false,\"abort\":null}}",
            serde_json::to_string(
                "pub fn handler_200(value: u64) -> u64 {\n    value * 2\n}"
            )
            .unwrap()
        );
        let (port, server, bodies) = run_fake_router_capturing(vec![
            (
                200,
                chat_body(&read_reply("src/big.rs", Some(&other_short))),
            ),
            (200, chat_body(&read_reply("src/big.rs", Some(&short)))),
            (200, chat_body(&patch)),
        ]);
        let (mut planner, events) = repair_planner(&root, port);
        planner.config.task_prompt = Some("Change handler_200 to double its input".to_string());
        planner.plan_targets = vec![Target {
            file: PathBuf::from("src/big.rs"),
            block_hash: Some(target),
        }];
        let session = Session::new();
        let action = planner
            .code_action(&session)
            .expect("denial then patch lands");
        server.join().expect("fake Router thread");
        assert!(matches!(action, Action::Patch { .. }), "{action:?}");
        let bodies = bodies.lock().expect("request recorder");
        assert_eq!(bodies.len(), 3);
        let denial = user_prompt_of(&bodies[2]);
        assert!(denial.contains("ORIENTATION DENIED"), "{denial}");
        assert!(denial.contains("Shown blocks summary"), "{denial}");
        assert!(denial.contains("handler_200"), "{denial}");
        assert!(
            events
                .borrow()
                .iter()
                .any(|k| matches!(k, AgentEventKind::OrientationForced { .. })),
            "forcing must be logged"
        );
        drop(bodies);
        let _ = std::fs::remove_dir_all(&root);

        // Asking again after the denial: structured abort,
        // not another denial round or budget death.
        let root = temp_root("patch-or-abort-again");
        std::fs::create_dir_all(root.join("src")).unwrap();
        std::fs::write(root.join("src/big.rs"), &big).unwrap();
        std::fs::write(root.join(".ai/active_task.md"), "Change handler_200.").unwrap();
        let (port, server, bodies) = run_fake_router_capturing(vec![
            (
                200,
                chat_body(&read_reply("src/big.rs", Some(&other_short))),
            ),
            (200, chat_body(&read_reply("src/big.rs", Some(&short)))),
            (
                200,
                chat_body(&read_reply("src/big.rs", Some(&other_short))),
            ),
        ]);
        let (mut planner, _events) = repair_planner(&root, port);
        planner.config.task_prompt = Some("Change handler_200 to double its input".to_string());
        planner.plan_targets = vec![Target {
            file: PathBuf::from("src/big.rs"),
            block_hash: Some(target),
        }];
        let session = Session::new();
        let action = planner
            .code_action(&session)
            .expect("structured abort outcome");
        server.join().expect("fake Router thread");
        assert_eq!(bodies.lock().expect("request recorder").len(), 3);
        match action {
            Action::Abort { reason, .. } => {
                assert!(reason.contains("patch-or-abort forcing"), "{reason}")
            }
            other => panic!("expected structured abort, got {other:?}"),
        }
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn orientation_budget_scales_with_file_size_and_tier() {
        // ADR-106: ceiling grows for large files, weak most;
        // forcing limits are the earlier trigger.
        assert_eq!(patch_or_abort_round_limit(StrengthTier::Weak), 2);
        assert_eq!(patch_or_abort_round_limit(StrengthTier::Standard), 1);
        assert_eq!(patch_or_abort_round_limit(StrengthTier::Strong), 1);
        assert_eq!(
            orientation_units_cap(StrengthTier::Weak, REFERENCE_MAX_BYTES),
            MAX_ORIENTATION_UNITS
        );
        assert_eq!(orientation_units_cap(StrengthTier::Weak, 136 * 1024), 14);
        assert_eq!(
            orientation_units_cap(StrengthTier::Standard, 136 * 1024),
            12
        );
        assert_eq!(orientation_units_cap(StrengthTier::Strong, 136 * 1024), 8);
    }

    #[test]
    fn deadline_tight_needs_observed_latency() {
        // ADR-106: no observed latency, no shrink — sizing
        // never guesses.
        let root = temp_root("deadline-tight");
        std::fs::create_dir_all(root.join("src")).unwrap();
        std::fs::write(root.join("src/lib.rs"), "pub fn a() {}\n").unwrap();
        let (mut planner, _events) = repair_planner(&root, 9);
        planner.deadline =
            Some(std::time::Instant::now() + std::time::Duration::from_millis(90_000));
        assert!(!planner.deadline_tight_for("code"));
        planner
            .observed_latency_ms
            .insert("code-model".to_string(), 60_000);
        assert!(planner.deadline_tight_for("code"));
        planner.deadline =
            Some(std::time::Instant::now() + std::time::Duration::from_millis(300_000));
        assert!(!planner.deadline_tight_for("code"));
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn advertised_p50_latency_seeds_deadline_sizing() {
        // ADR-111: a Router-advertised p50 seeds the latency
        // deadline sizing reads, before any real attempt; no
        // advertisement seeds nothing.
        let root = temp_root("advertised-latency");
        let mut config = LivePlannerConfig::default_for(&root);
        config
            .role_models
            .insert("code".to_string(), "code-model".to_string());
        config.model_signals.insert(
            "code-model".to_string(),
            ModelSignals {
                latency_p50_ms: Some(60_000),
                ..ModelSignals::default()
            },
        );
        let mut planner = LiveRouterPlanner::with_config(config);
        planner.deadline =
            Some(std::time::Instant::now() + std::time::Duration::from_millis(90_000));
        assert!(planner.deadline_tight_for("code"));
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn whole_file_read_of_a_large_file_answers_block_index() {
        // Wave-19 dogfood: a whole-file (or unknown-hash) read
        // of a large file used to abort the run. It now answers
        // with a bounded block index so the model can pick a
        // real hash next round.
        let root = temp_root("read-large-whole");
        let mut large = String::new();
        let mut n = 0;
        while large.len() <= REFERENCE_MAX_BYTES {
            large.push_str(&format!(
                "pub fn add_{n}(left: u64, right: u64) -> u64 {{\n    left + right\n}}\n\n"
            ));
            n += 1;
        }
        std::fs::create_dir_all(root.join("src")).unwrap();
        std::fs::write(root.join("src/lib.rs"), &large).unwrap();
        std::fs::write(root.join(".ai/active_task.md"), "Add a greet function.").unwrap();
        let (port, server, _bodies) = run_fake_router_capturing(vec![]);
        let (planner, _events) = broken_lib_planner(&root, port);
        let whole = planner
            .read_inline(Path::new("src/lib.rs"), None)
            .expect("index answer, not abort");
        assert!(!whole.found);
        assert!(
            whole.section.contains("whole-file read cap"),
            "{}",
            whole.section
        );
        assert!(whole.section.contains("Valid blocks"), "{}", whole.section);
        assert!(whole.section.len() <= 2048 + 256, "{}", whole.section.len());
        let unknown = planner
            .read_inline(Path::new("src/lib.rs"), Some("6019FB51D4CE0609"))
            .expect("index answer, not abort");
        assert!(!unknown.found);
        assert!(
            unknown.section.contains("was not found"),
            "{}",
            unknown.section
        );
        assert!(unknown.section.contains("add_0"), "{}", unknown.section);
        server.join().expect("fake Router thread");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn code_prompt_tells_the_model_it_can_read() {
        // ADR-037: the prompt must advertise the read request and
        // its bound, or the model cannot know the mechanism exists.
        let (root, _short, _valid) = patch_lib_root("read-prompt-rule");
        let (port, server, bodies) =
            run_fake_router_capturing(vec![(200, chat_body(r#"{"done":true}"#))]);
        let (mut planner, _events) = patch_lib_planner(&root, port);
        let session = Session::new();
        let _ = planner.code_action(&session);
        server.join().expect("fake Router thread");
        let bodies = bodies.lock().expect("request recorder");
        assert_eq!(bodies.len(), 1, "bodies: {bodies:?}");
        let prompt = user_prompt_of(&bodies[0]);
        assert!(
            prompt.contains("\"read\""),
            "prompt must advertise the read request: {prompt}"
        );
        assert!(
            prompt.contains("at most 4 read rounds per step"),
            "prompt must state the read bound: {prompt}"
        );
        assert!(
            prompt.contains("Non-empty workspace path only"),
            "prompt must state a read names a non-empty file (ADR-051): {prompt}"
        );
        assert!(
            prompt.contains("Non-empty workspace path only"),
            "prompt must state the workspace read scope: {prompt}"
        );
        assert!(
            prompt.contains("secret-looking files refused"),
            "prompt must state the secret-file refusal: {prompt}"
        );
        assert!(
            !prompt.contains("only files in this step's plan may be read"),
            "prompt must not state the old plan-target scope: {prompt}"
        );
        assert!(
            prompt.contains("\"read\":{\"file\""),
            "prompt must use the schema carrying the read field: {prompt}"
        );
        let _ = std::fs::remove_dir_all(&root);
    }
    /// The wave-30 failure shape: a coder-added parse test using
    /// an invented clap API, pinned to the test block.
    fn invented_api_failure() -> StepFailure {
        StepFailure {
            language: "rust".into(),
            domain: "code".into(),
            file: None,
            block_hash: None,
            command: "cargo test".into(),
            detail: "error[E0599]: no method named `factory` found for struct `Command` in the current scope\n  --> src/lib.rs:10:34\nerror: could not compile `va-cli` due to 1 previous error\n"
                .to_string(),
        }
    }

    #[test]
    fn stagnation_strategy_change_reaches_the_debug_prompt() {
        // ADR-117: the second identical failure must not produce
        // the same Debug round again — the prompt names the
        // identical failure, the exact span/block, and forbids
        // the previous patch shape (the invented API).
        let (root, _short, _valid) = patch_lib_root("breaker-strategy");
        let (port, server, bodies) =
            run_fake_router_capturing(vec![(200, chat_body(r#"{"done":true}"#))]);
        let (mut planner, events) = patch_lib_planner(&root, port);
        planner.last_patch_shape =
            patch_shape_tokens("let cmd = clap::Command::factory(); cmd.try_parse_from(args);");
        assert!(
            planner
                .last_patch_shape
                .contains(&"Command::factory".to_string()),
            "shape: {:?}",
            planner.last_patch_shape
        );
        let session = Session::new();
        assert!(planner.on_failure_repeat(&invented_api_failure(), 2, &session));
        let _ = planner.code_action(&session);
        server.join().expect("fake Router thread");
        let bodies = bodies.lock().expect("request recorder");
        assert_eq!(bodies.len(), 1, "bodies: {bodies:?}");
        assert_eq!(models_of(&bodies), vec!["debug-model".to_string()]);
        let prompt = user_prompt_of(&bodies[0]);
        for needle in [
            "STRATEGY CHANGE — IDENTICAL FAILURE #2",
            "E0599 no method named `factory`",
            "Exact error span: src/lib.rs",
            "Forbidden: do not repeat the previous patch shape",
            "Command::factory",
            "copy an existing test's shape",
        ] {
            assert!(prompt.contains(needle), "missing {needle:?}: {prompt}");
        }
        assert!(
            events.borrow().iter().any(|k| matches!(
                k,
                AgentEventKind::StagnationBreak { attempts: 2, action, .. }
                    if action == "strategy_change"
            )),
            "events: {:?}",
            events.borrow()
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn stagnation_escalation_switches_the_debug_model_once() {
        // ADR-117: the third identical failure advances the debug
        // role along its fallback chain; the escalated round's
        // prompt says so. No chain left declines (the engine then
        // aborts with the diagnosis).
        let (root, _short, _valid) = patch_lib_root("breaker-escalation");
        let (port, server, bodies) =
            run_fake_router_capturing(vec![(200, chat_body(r#"{"done":true}"#))]);
        let (mut planner, events) = patch_lib_planner(&root, port);
        planner
            .config
            .role_fallbacks
            .insert("debug".to_string(), vec!["stronger-model".to_string()]);
        let session = Session::new();
        assert!(planner.on_stagnation_escalation(&invented_api_failure(), 3, &session));
        assert_eq!(planner.active_model("debug"), "stronger-model");
        let _ = planner.code_action(&session);
        server.join().expect("fake Router thread");
        let bodies = bodies.lock().expect("request recorder");
        assert_eq!(models_of(&bodies), vec!["stronger-model".to_string()]);
        let prompt = user_prompt_of(&bodies[0]);
        assert!(
            prompt.contains("IDENTICAL FAILURE #3") && prompt.contains("stronger-model"),
            "prompt: {prompt}"
        );
        assert!(
            events.borrow().iter().any(|k| matches!(
                k,
                AgentEventKind::StagnationBreak { attempts: 3, action, .. }
                    if action == "model_escalation"
            )),
            "events: {:?}",
            events.borrow()
        );
        // Chain exhausted: a further escalation declines.
        assert!(!planner.on_stagnation_escalation(&invented_api_failure(), 3, &session));
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn test_task_slice_carries_nearest_existing_test_template() {
        // ADR-117: a task that adds tests gets the nearest
        // existing test block as a template plus the
        // prefer-existing-APIs rule; a task that does not mention
        // tests gets neither.
        let root = temp_root("test-template");
        std::fs::create_dir_all(root.join("src")).unwrap();
        let mut big = String::new();
        for n in 0..400 {
            big.push_str(&format!(
                "pub fn handler_{n}(value: u64) -> u64 {{\n    value + {n}\n}}\n\n"
            ));
        }
        big.push_str(
            "#[cfg(test)]\nmod tests {\n    use super::*;\n\n    #[test]\n    fn handler_0_adds_zero() {\n        assert_eq!(handler_0(2), 2);\n    }\n\n    #[test]\n    fn handler_1_adds_one() {\n        assert_eq!(handler_1(2), 3);\n    }\n}\n",
        );
        assert!(big.len() > REFERENCE_MAX_BYTES);
        std::fs::write(root.join("src/big.rs"), &big).unwrap();
        let blocks = segment_blocks(&big);
        let target = blocks
            .iter()
            .find(|b| b.signature.contains("handler_200"))
            .expect("target block")
            .hash;
        let mut planner = LiveRouterPlanner::with_config(LivePlannerConfig {
            task_prompt: Some("Add a runs count handler and a parse test for it.".to_string()),
            ..LivePlannerConfig::default_for(&root)
        });
        planner.plan_targets = vec![Target {
            file: PathBuf::from("src/big.rs"),
            block_hash: Some(target),
        }];
        let session = Session::new();
        let prompt = planner.code_prompt(&session).expect("code prompt");
        for needle in [
            "TEST-WRITING GUIDANCE",
            "Prefer test/clap APIs already used in this file over inventing new ones",
            "EXISTING TEST TEMPLATE",
            "handler_0_adds_zero",
        ] {
            assert!(prompt.contains(needle), "missing {needle:?}: {prompt}");
        }

        planner.config.task_prompt = Some("Change handler_200 to double its input.".to_string());
        let prompt = planner.code_prompt(&session).expect("code prompt");
        assert!(
            !prompt.contains("TEST-WRITING GUIDANCE"),
            "non-test task must not carry the section: {prompt}"
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    /// The live-trial shape (run 7): `mod tests` lost its closing `}`.
    const BROKEN_LIB: &str = "pub fn add(left: u64, right: u64) -> u64 {\n    left + right\n}\n\npub fn greet(name: &str) -> String {\n    format!(\"Hello, {}!\", name)\n}\n#[cfg(test)]\nmod tests {\n    use super::*;\n\n    #[test]\n    fn it_works() {\n        let result = add(2, 2);\n        assert_eq!(result, 4);\n    }\n\n    #[test]\n    fn greet_returns_hello() {\n        assert_eq!(greet(\"World\"), \"Hello, World!\");\n    }\n";
    /// The same file with the missing delimiter restored.
    const FIXED_LIB: &str = "pub fn add(left: u64, right: u64) -> u64 {\n    left + right\n}\n\npub fn greet(name: &str) -> String {\n    format!(\"Hello, {}!\", name)\n}\n#[cfg(test)]\nmod tests {\n    use super::*;\n\n    #[test]\n    fn it_works() {\n        let result = add(2, 2);\n        assert_eq!(result, 4);\n    }\n\n    #[test]\n    fn greet_returns_hello() {\n        assert_eq!(greet(\"World\"), \"Hello, World!\");\n    }\n}\n";
    /// What rustc prints for the broken file.
    const RUSTC_UNCLOSED: &str = "error: this file contains an unclosed delimiter\n  --> src/lib.rs:21:5\n   |\n21 |     }\n   |      ^\n";

    /// A temp repo with the broken trial file and an active task.
    fn broken_lib_root(tag: &str) -> PathBuf {
        let root = temp_root(tag);
        std::fs::create_dir_all(root.join("src")).unwrap();
        std::fs::write(root.join("src/lib.rs"), BROKEN_LIB).unwrap();
        std::fs::write(root.join(".ai/active_task.md"), "Add a greet function.").unwrap();
        root
    }

    /// Drive a verification failure into the planner the way the
    /// engine does: a `StepFailure` with the verification command and
    /// the compiler's stderr as the detail.
    fn fail_verification(planner: &mut LiveRouterPlanner, detail: &str) {
        let failure = StepFailure {
            language: "rust".to_string(),
            domain: "code".to_string(),
            file: None,
            block_hash: None,
            command: "cargo test".to_string(),
            detail: detail.to_string(),
        };
        assert!(
            planner.on_failure(&failure, &Session::new()),
            "a live planner accepts the failure for recovery"
        );
    }

    /// The user message of a captured chat-completions request body.
    /// Asserting on the user message (not the whole body) keeps the
    /// system prompt's wording out of the assertion.
    fn user_prompt_of(body: &str) -> String {
        let value: Value = serde_json::from_str(body).expect("captured body is JSON");
        value["messages"][1]["content"]
            .as_str()
            .expect("second message is the user prompt")
            .to_string()
    }

    /// ADR-054: a follow-up prompt (read result, corrective
    /// re-prompt) repeats the original code prompt verbatim above
    /// its FOLLOW-UP section — completions are stateless, so
    /// without the repeat the model has no TASK, no STEP SCOPE,
    /// and no target hashes, and its missing-context refusal is
    /// factually correct. Asserts the load-bearing substrings of
    /// the original prompt plus the delimiter.
    fn assert_follow_up_carries_original(prompt: &str, task_text: &str, target_hash: &str) {
        for needle in [
            "TASK\n",
            task_text,
            "STEP SCOPE:",
            "EXACT BLOCKS TO EDIT",
            target_hash,
            "\n---\nFOLLOW-UP\n",
        ] {
            assert!(
                prompt.contains(needle),
                "follow-up prompt must carry {needle:?} from the original code prompt: {prompt}"
            );
        }
        // The original prompt comes first, the follow-up after it.
        let task_at = prompt.find("TASK\n").expect("TASK section present");
        let follow_up_at = prompt
            .find("\n---\nFOLLOW-UP\n")
            .expect("delimiter present");
        assert!(
            task_at < follow_up_at,
            "original prompt precedes the follow-up section: {prompt}"
        );
    }

    /// The system message of a captured chat-completions request body:
    /// the execution contract plus the rendered harness surfaces.
    fn system_prompt_of(body: &str) -> String {
        let value: Value = serde_json::from_str(body).expect("captured body is JSON");
        value["messages"][0]["content"]
            .as_str()
            .expect("first message is the system prompt")
            .to_string()
    }

    /// A planner for the broken file, with plan targets on it.
    fn broken_lib_planner(
        root: &Path,
        port: u16,
    ) -> (
        LiveRouterPlanner,
        std::rc::Rc<std::cell::RefCell<Vec<AgentEventKind>>>,
    ) {
        let (mut planner, events) = repair_planner(root, port);
        planner.plan_targets = vec![Target {
            file: PathBuf::from("src/lib.rs"),
            block_hash: None,
        }];
        (planner, events)
    }

    /// The rewrite reply for the given whole-file content, as the
    /// model would send it.
    fn rewrite_reply(content: &str) -> String {
        serde_json::json!({
            "patches": [],
            "rewrite": {"file": "src/lib.rs", "content": content},
            "done": false,
            "abort": null
        })
        .to_string()
    }

    #[test]
    fn rewrite_applies_to_broken_small_file_after_failed_verification() {
        let root = broken_lib_root("rewrite-small");
        assert!(
            BROKEN_LIB.len() <= REWRITE_MAX_BYTES,
            "fixture must be under the cap"
        );
        let reply = rewrite_reply(FIXED_LIB);
        let (port, server, bodies) = run_fake_router_capturing(vec![(200, chat_body(&reply))]);
        let (mut planner, _events) = broken_lib_planner(&root, port);
        fail_verification(&mut planner, RUSTC_UNCLOSED);
        let session = Session::new();
        let action = planner
            .code_action(&session)
            .expect("the rewrite JSON yields a rewrite");
        server.join().expect("fake Router thread");
        // The prompt offered rewrite mode: the full file and the v2
        // schema reached the model.
        let bodies = bodies.lock().expect("request recorder");
        assert_eq!(bodies.len(), 1, "bodies: {bodies:?}");
        let prompt = user_prompt_of(&bodies[0]);
        assert!(
            prompt.contains("FULL FILE src/lib.rs"),
            "prompt must show the whole file: {prompt}"
        );
        assert!(
            prompt.contains("\"rewrite\""),
            "prompt must use the v2 schema: {prompt}"
        );
        // And the failure evidence reached the model too.
        assert!(
            prompt.contains("unclosed delimiter"),
            "prompt must carry the compiler error: {prompt}"
        );
        match action {
            Action::Rewrite {
                path,
                content,
                expected_file_hash,
            } => {
                assert_eq!(path, PathBuf::from("src/lib.rs"));
                assert_eq!(content, FIXED_LIB);
                assert_eq!(expected_file_hash, hash_file(BROKEN_LIB));
                // The rewrite restores the structure the block patch
                // kept failing to close: delimiters balance again.
                assert_eq!(
                    content.matches('{').count(),
                    content.matches('}').count(),
                    "rewritten file must balance: {content}"
                );
                assert!(content.ends_with("}\n"), "rewritten file: {content}");
            }
            other => panic!("expected a Rewrite action, got {other:?}"),
        }
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn debug_prompt_contains_verification_stderr_and_caps_it() {
        let root = broken_lib_root("rewrite-stderr");
        // A long stderr: the error line first, then filler, then a
        // tail marker that head-only truncation used to cut.
        let long_detail = format!(
            "{RUSTC_UNCLOSED}\n{}\nTAIL_MARKER_MUST_BE_CUT",
            "filler line that says nothing\n".repeat(200)
        );
        assert!(long_detail.len() > VERIFY_STDERR_BYTES + 100);
        let (port, server, bodies) =
            run_fake_router_capturing(vec![(200, chat_body(r#"{"done":true}"#))]);
        let (mut planner, _events) = broken_lib_planner(&root, port);
        fail_verification(&mut planner, &long_detail);
        let session = Session::new();
        let _ = planner.code_action(&session);
        server.join().expect("fake Router thread");
        let bodies = bodies.lock().expect("request recorder");
        assert_eq!(bodies.len(), 1, "bodies: {bodies:?}");
        let prompt = user_prompt_of(&bodies[0]);
        assert!(
            prompt.contains("unclosed delimiter"),
            "prompt must carry the exact compiler error: {prompt}"
        );
        assert!(
            prompt.contains("src/lib.rs:21:5"),
            "prompt must carry the error location: {prompt}"
        );
        // ADR-080: the tail survives (summary lines live there);
        // the filler middle elides with its byte count.
        assert!(
            prompt.contains("TAIL_MARKER_MUST_BE_CUT"),
            "observation tail must reach the model: {prompt}"
        );
        assert!(
            prompt.contains("bytes elided"),
            "elision must be stated: {prompt}"
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn rewrite_offered_and_applies_to_10kib_file() {
        let root = temp_root("rewrite-10kib");
        let mut broken = BROKEN_LIB.to_string();
        while broken.len() < 10 * 1024 {
            broken.push_str("// padding to reach the ADR-060 rewrite range\n");
        }
        assert!(broken.len() > 4096, "fixture must exceed the old cap");
        assert!(
            broken.len() <= REWRITE_MAX_BYTES,
            "fixture must fit the 16 KiB cap"
        );
        let fixed = broken.replacen(
            "    fn greet_returns_hello() {\n        assert_eq!(greet(\"World\"), \"Hello, World!\");\n    }\n",
            "    fn greet_returns_hello() {\n        assert_eq!(greet(\"World\"), \"Hello, World!\");\n    }\n}\n",
            1,
        );
        std::fs::create_dir_all(root.join("src")).unwrap();
        std::fs::write(root.join("src/lib.rs"), &broken).unwrap();
        std::fs::write(root.join(".ai/active_task.md"), "Add a greet function.").unwrap();

        let reply = rewrite_reply(&fixed);
        let (port, server, bodies) = run_fake_router_capturing(vec![(200, chat_body(&reply))]);
        let (mut planner, _events) = broken_lib_planner(&root, port);
        fail_verification(&mut planner, RUSTC_UNCLOSED);
        let session = Session::new();
        let action = planner
            .code_action(&session)
            .expect("a 10 KiB rewrite is offered and parses");
        server.join().expect("fake Router thread");
        let bodies = bodies.lock().expect("request recorder");
        let prompt = user_prompt_of(&bodies[0]);
        assert!(
            prompt.contains("rewrite mode:") && prompt.contains("\"rewrite\""),
            "10 KiB file must get the rewrite offer and v2 schema: {prompt}"
        );
        match action {
            Action::Rewrite {
                path,
                content,
                expected_file_hash,
            } => {
                assert_eq!(path, PathBuf::from("src/lib.rs"));
                assert_eq!(content, fixed);
                assert_eq!(expected_file_hash, hash_file(&broken));
            }
            other => panic!("expected a Rewrite action, got {other:?}"),
        }
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn rewrite_not_offered_for_large_files() {
        let root = temp_root("rewrite-large");
        // Same broken shape, padded past the cap with a comment.
        let mut large = BROKEN_LIB.to_string();
        while large.len() <= REWRITE_MAX_BYTES {
            large.push_str("// padding to push the file over the rewrite cap\n");
        }
        std::fs::create_dir_all(root.join("src")).unwrap();
        std::fs::write(root.join("src/lib.rs"), &large).unwrap();
        std::fs::write(root.join(".ai/active_task.md"), "Add a greet function.").unwrap();
        // Phase A: the prompt must not offer rewrite mode at all.
        let (port, server, bodies) =
            run_fake_router_capturing(vec![(200, chat_body(r#"{"done":true}"#))]);
        let (mut planner, _events) = broken_lib_planner(&root, port);
        fail_verification(&mut planner, RUSTC_UNCLOSED);
        let session = Session::new();
        let _ = planner.code_action(&session);
        server.join().expect("fake Router thread");
        let bodies = bodies.lock().expect("request recorder");
        assert_eq!(bodies.len(), 1, "bodies: {bodies:?}");
        let prompt = user_prompt_of(&bodies[0]);
        // No rewrite offer: the rewrite-mode marker must be absent.
        // Since ADR-060 the rewrite and reference caps align, so an
        // over-cap file also gets no whole-file reference inline;
        // the v2 schema assertion below is the direct check that no
        // rewrite is available.
        assert!(
            !prompt.contains("rewrite mode:"),
            "large files must not get a rewrite offer: {prompt}"
        );
        assert!(
            !prompt.contains("\"rewrite\""),
            "large files must not get the v2 schema: {prompt}"
        );
        // Phase B: a rewrite for the large file anyway is refused,
        // naming the cap — the model cannot talk the planner into
        // replacing a file the prompt never offered.
        let reply = rewrite_reply(&large);
        let (port, server, _bodies) = run_fake_router_capturing(vec![(200, chat_body(&reply))]);
        let (mut planner, _events) = broken_lib_planner(&root, port);
        fail_verification(&mut planner, RUSTC_UNCLOSED);
        let session = Session::new();
        match planner.code_action(&session) {
            Err(EngineError::Aborted(msg)) => {
                assert!(msg.contains("rewrite cap"), "message: {msg}");
            }
            other => panic!("expected Aborted(rewrite cap), got {other:?}"),
        }
        server.join().expect("fake Router thread");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn code_prompt_inlines_full_file_for_small_targets() {
        // ADR-031: the prompt must show the whole target file, not
        // only the block being edited, so the model can see the API
        // surface it must reuse. Target a single block, then assert
        // a definition from a *different* block reaches the model —
        // that can only come from the reference inline.
        let root = broken_lib_root("reference-small");
        assert!(
            BROKEN_LIB.len() <= REFERENCE_MAX_BYTES,
            "fixture must be under the cap"
        );
        let first = segment_blocks(BROKEN_LIB)
            .first()
            .expect("fixture has blocks")
            .clone();
        let (port, server, bodies) =
            run_fake_router_capturing(vec![(200, chat_body(r#"{"done":true}"#))]);
        let (mut planner, _events) = repair_planner(&root, port);
        planner.plan_targets = vec![Target {
            file: PathBuf::from("src/lib.rs"),
            block_hash: Some(first.hash),
        }];
        let session = Session::new();
        let _ = planner.code_action(&session);
        server.join().expect("fake Router thread");
        let bodies = bodies.lock().expect("request recorder");
        assert_eq!(bodies.len(), 1, "bodies: {bodies:?}");
        let prompt = user_prompt_of(&bodies[0]);
        // Block sections still present, with the hash the patch
        // schema needs.
        assert!(
            prompt.contains("BLOCK hash="),
            "prompt must keep the block sections: {prompt}"
        );
        assert!(
            prompt.contains("FULL FILE src/lib.rs (")
                && prompt.contains("full content for reference:"),
            "prompt must inline the whole target file for reference: {prompt}"
        );
        assert!(
            prompt.contains("greet_returns_hello"),
            "reference inline must show API outside the targeted block: {prompt}"
        );
        // And it is not a rewrite offer.
        assert!(
            !prompt.contains("rewrite mode:"),
            "reference inline is not a rewrite offer: {prompt}"
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn code_prompt_skips_full_file_for_large_targets() {
        // Same fixture, padded past the reference cap: the prompt
        // keeps the block sections but inlines nothing whole.
        let root = temp_root("reference-large");
        let mut large = BROKEN_LIB.to_string();
        while large.len() <= REFERENCE_MAX_BYTES {
            large.push_str("// padding to push the file over the reference cap\n");
        }
        std::fs::create_dir_all(root.join("src")).unwrap();
        std::fs::write(root.join("src/lib.rs"), &large).unwrap();
        std::fs::write(root.join(".ai/active_task.md"), "Add a greet function.").unwrap();
        let (port, server, bodies) =
            run_fake_router_capturing(vec![(200, chat_body(r#"{"done":true}"#))]);
        let (mut planner, _events) = broken_lib_planner(&root, port);
        let session = Session::new();
        let _ = planner.code_action(&session);
        server.join().expect("fake Router thread");
        let bodies = bodies.lock().expect("request recorder");
        assert_eq!(bodies.len(), 1, "bodies: {bodies:?}");
        let prompt = user_prompt_of(&bodies[0]);
        assert!(
            prompt.contains("BLOCK hash="),
            "large files still get their block sections: {prompt}"
        );
        assert!(
            !prompt.contains("full content for reference:"),
            "large files must not be inlined whole: {prompt}"
        );
        assert!(
            !prompt.contains("rewrite mode:"),
            "large files must not get a rewrite offer either: {prompt}"
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn code_prompt_shows_block_text_once_when_full_file_inlined() {
        // ADR-076: with the whole file inlined, the target block
        // rides as a hash+range reference — its body must appear
        // exactly once in the prompt, not once per section.
        let root = broken_lib_root("dedup-once");
        let first = segment_blocks(BROKEN_LIB).first().expect("blocks").clone();
        let mut planner = LiveRouterPlanner::with_config(LivePlannerConfig::default_for(&root));
        planner.plan_targets = vec![Target {
            file: PathBuf::from("src/lib.rs"),
            block_hash: Some(first.hash),
        }];
        let prompt = planner.code_prompt(&Session::new()).expect("prompt");
        assert!(prompt.contains("(text in FULL FILE below)"), "{prompt}");
        let marker = "pub fn greet(name: &str) -> String {";
        assert_eq!(prompt.matches(marker).count(), 1, "{prompt}");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn code_prompt_slice_budget_caps_aggregate_content() {
        // ADR-076: two near-cap files cannot both inline whole;
        // the second falls back to verbatim blocks and the
        // block/full-file content stays within the budget.
        let root = temp_root("slice-budget");
        std::fs::create_dir_all(root.join("src")).unwrap();
        let make = |name: &str| {
            let mut body = format!("pub fn {name}() -> u32 {{\n    1\n}}\n\n");
            let mut i = 0;
            while body.len() < 15 * 1024 {
                body.push_str(&format!("pub fn pad_{name}_{i}() {{}}\n\n"));
                i += 1;
            }
            body
        };
        let a_body = make("alpha");
        let b_body = make("beta");
        std::fs::write(root.join("src/a.rs"), &a_body).unwrap();
        std::fs::write(root.join("src/b.rs"), &b_body).unwrap();
        let a_hash = segment_blocks(&a_body).first().expect("a block").hash;
        let b_hash = segment_blocks(&b_body).first().expect("b block").hash;
        std::fs::write(root.join(".ai/active_task.md"), "Edit both.").unwrap();
        let mut planner = LiveRouterPlanner::with_config(LivePlannerConfig::default_for(&root));
        planner.plan_targets = vec![
            Target {
                file: PathBuf::from("src/a.rs"),
                block_hash: Some(a_hash),
            },
            Target {
                file: PathBuf::from("src/b.rs"),
                block_hash: Some(b_hash),
            },
        ];
        let prompt = planner.code_prompt(&Session::new()).expect("prompt");
        assert_eq!(prompt.matches("FULL FILE src/").count(), 1, "{prompt}");
        assert!(
            prompt.contains("pub fn beta"),
            "second file blocks verbatim: {prompt}"
        );
        let content_start = prompt.find("EXACT BLOCKS TO EDIT").unwrap();
        let content_end = prompt.find("\n\nSESSION CONTEXT").unwrap();
        assert!(
            content_end - content_start <= StrengthTier::Standard.slice_budget_bytes() + 64,
            "slice content {} exceeds budget",
            content_end - content_start
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn code_prompt_groups_targets_by_file() {
        // ADR-076: two targets in one file share one FILE header
        // and one full-file section.
        let root = broken_lib_root("dedup-group");
        let blocks = segment_blocks(BROKEN_LIB);
        let mut planner = LiveRouterPlanner::with_config(LivePlannerConfig::default_for(&root));
        planner.plan_targets = blocks
            .iter()
            .take(2)
            .map(|b| Target {
                file: PathBuf::from("src/lib.rs"),
                block_hash: Some(b.hash),
            })
            .collect();
        let prompt = planner.code_prompt(&Session::new()).expect("prompt");
        assert_eq!(prompt.matches("FILE src/lib.rs\n").count(), 1, "{prompt}");
        assert_eq!(
            prompt.matches("FULL FILE src/lib.rs").count(),
            1,
            "{prompt}"
        );
        assert_eq!(prompt.matches("BLOCK hash=").count(), 2, "{prompt}");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn task_text_prefers_task_prompt_over_missing_file() {
        // ADR-033: on resume the run record's task text rides in
        // task_prompt (agent_run.rs), so a missing
        // .ai/active_task.md must not leak the "No file found"
        // string into the prompt — the ticket is the record's text.
        let root = temp_root("task-text-prompt");
        let mut config = LivePlannerConfig::default_for(&root);
        config.task_prompt = Some("Small step 2 of 3: add done/remove.".to_string());
        let planner = LiveRouterPlanner::with_config(config);
        assert_eq!(planner.task_text(), "Small step 2 of 3: add done/remove.");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn task_text_reads_file_when_no_task_prompt() {
        // The desktop flow: no task_prompt, the ticket comes from
        // the file the Boss wrote.
        let root = temp_root("task-text-file");
        std::fs::write(
            root.join(".ai").join("active_task.md"),
            "Ticket 1: build the thing.",
        )
        .unwrap();
        let config = LivePlannerConfig::default_for(&root);
        let planner = LiveRouterPlanner::with_config(config);
        assert_eq!(planner.task_text(), "Ticket 1: build the thing.");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn task_text_falls_back_only_when_both_absent() {
        // Neither a task_prompt nor a file: only then is the
        // "No file found" string the honest prompt text.
        let root = temp_root("task-text-neither");
        let config = LivePlannerConfig::default_for(&root);
        let planner = LiveRouterPlanner::with_config(config);
        assert_eq!(
            planner.task_text(),
            "No .ai/active_task.md found. Inspect the repository and report done."
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn system_prompt_never_tells_the_model_to_read_the_ticket_file() {
        // ADR-033: resume run-39b56d52e3eb43b0 step 7 aborted with
        // "Cannot proceed: .ai/active_task.md context is not
        // available" — the model took the layers' "Read
        // .ai/active_task.md first" instruction literally. The
        // model has no filesystem access; the harness inlines the
        // ticket. The system prompt must say so and must not name
        // the file as something to read.
        let root = broken_lib_root("system-prompt-ticket");
        let (port, server, bodies) =
            run_fake_router_capturing(vec![(200, chat_body(r#"{"done":true}"#))]);
        let (mut planner, _events) = broken_lib_planner(&root, port);
        let session = Session::new();
        let _ = planner.code_action(&session);
        server.join().expect("fake Router thread");
        let bodies = bodies.lock().expect("request recorder");
        assert_eq!(bodies.len(), 1, "bodies: {bodies:?}");
        let system = system_prompt_of(&bodies[0]);
        assert!(
            !system.contains("Read .ai/active_task.md first"),
            "system prompt must not tell the model to read the ticket file: {system}"
        );
        assert!(
            !system.contains("MUST read .ai/active_task.md"),
            "system prompt must not demand a file read: {system}"
        );
        assert!(
            !system.contains("by the Boss in .ai/active_task.md"),
            "system prompt must not source the ticket from the file: {system}"
        );
        assert!(
            system.contains("no filesystem access"),
            "system prompt must state the model cannot read files: {system}"
        );
        assert!(
            system.contains("TASK section"),
            "system prompt must point the model at the inlined ticket: {system}"
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn code_prompt_step_scope_names_current_and_deferred_files() {
        // ADR-047: the expense-cli shape — the TASK names five
        // files, ADR-035 slicing shows two. The prompt must say so
        // plainly, between TASK and the blocks, naming both this
        // step's files and the deferred remainder.
        let root = temp_root("step-scope");
        std::fs::create_dir_all(root.join("src")).unwrap();
        for file in ["lib.rs", "main.rs", "model.rs", "store.rs", "report.rs"] {
            std::fs::write(
                root.join("src").join(file),
                "pub fn placeholder() -> u64 { 0 }\n",
            )
            .unwrap();
        }
        let mut config = LivePlannerConfig::default_for(&root);
        config.task_prompt = Some(
            "Build the expense tracker in src/model.rs, src/store.rs, src/report.rs, \
             src/main.rs, and src/lib.rs."
                .to_string(),
        );
        let mut planner = LiveRouterPlanner::with_config(config);
        planner.plan_targets = vec![
            Target {
                file: PathBuf::from("src/lib.rs"),
                block_hash: None,
            },
            Target {
                file: PathBuf::from("src/main.rs"),
                block_hash: None,
            },
        ];
        planner.plan_remainder_files = vec![
            PathBuf::from("src/model.rs"),
            PathBuf::from("src/store.rs"),
            PathBuf::from("src/report.rs"),
        ];
        let prompt = planner
            .code_prompt(&Session::new())
            .expect("code prompt renders");
        let task_at = prompt.find("TASK\n").expect("TASK section");
        let scope_at = prompt.find("STEP SCOPE:").expect("step scope line");
        let blocks_at = prompt.find("EXACT BLOCKS TO EDIT").expect("blocks section");
        assert!(
            task_at < scope_at && scope_at < blocks_at,
            "step scope must sit between TASK and the blocks: {prompt}"
        );
        assert!(
            prompt.contains(
                "STEP SCOPE: This step edits only the blocks below (files: src/lib.rs, src/main.rs)."
            ),
            "step scope must name this step's files: {prompt}"
        );
        assert!(
            prompt.contains(
                "Files from the Boss plan deferred to later steps: src/model.rs, src/store.rs, src/report.rs."
            ),
            "step scope must name the deferred files: {prompt}"
        );
        assert!(
            prompt.contains("Do not abort because other files are not shown here"),
            "step scope must forbid the missing-context abort: {prompt}"
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn code_prompt_session_context_carries_no_recorded_refusal() {
        // ADR-053, the expense-cli2 shape: step 1 built model.rs
        // and a later step refused; the engine recorded the abort
        // as a thought. The next step's code prompt (report/main
        // stubs targeted) must carry the progress but no trace of
        // the refusal phrasing that primed the repeat refusal.
        let root = temp_root("session-context-hygiene");
        std::fs::create_dir_all(root.join("src")).unwrap();
        std::fs::write(root.join("src/report.rs"), "// Reporting goes here.\n").unwrap();
        std::fs::write(root.join("src/main.rs"), "fn main() {}\n").unwrap();
        let mut config = LivePlannerConfig::default_for(&root);
        config.task_prompt = Some(
            "Build the expense tracker: src/report.rs computes totals, \
             src/main.rs is the CLI."
                .to_string(),
        );
        let mut planner = LiveRouterPlanner::with_config(config);
        planner.plan_targets = vec![
            Target {
                file: PathBuf::from("src/report.rs"),
                block_hash: None,
            },
            Target {
                file: PathBuf::from("src/main.rs"),
                block_hash: None,
            },
        ];
        let mut session = Session::new();
        session.push(NodeKind::Patch {
            path: "src/model.rs".into(),
            summary: "28 bytes → 2098".into(),
        });
        session.commit().unwrap();
        session.push(NodeKind::Verification {
            passed: true,
            detail: "cargo test → exit Some(0)".into(),
        });
        session.commit().unwrap();
        session.push(NodeKind::Thought {
            text: "abort: No TASK specification was included in the prompt; \
                   only the contents of src/model.rs were supplied, so the \
                   required change cannot be determined without guessing."
                .into(),
        });
        session.commit().unwrap();

        let prompt = planner.code_prompt(&session).expect("code prompt renders");
        assert!(prompt.contains("SESSION CONTEXT"), "code prompt: {prompt}");
        assert!(
            prompt.contains("[patch:src/model.rs]: 28 bytes → 2098"),
            "progress reaches the next step: {prompt}"
        );
        assert!(
            prompt.contains("[verification:pass]: cargo test"),
            "verification reaches the next step: {prompt}"
        );
        for banned in [
            "[thought]: abort:",
            "No TASK specification was included",
            "cannot be determined without guessing",
        ] {
            assert!(
                !prompt.contains(banned),
                "code prompt must not re-show the recorded refusal ({banned}): {prompt}"
            );
        }
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn repomap_refreshes_after_patches_land() {
        // ADR-079 + ADR-096: the live graph refreshes
        // incrementally on every check, so Boss never plans on
        // pre-patch symbols/hashes — dirty flag or not.
        let root = temp_root("repomap-refresh");
        std::fs::create_dir_all(root.join("src")).unwrap();
        std::fs::write(root.join("src/lib.rs"), "pub fn alpha() {}\n").unwrap();
        let mut planner = LiveRouterPlanner::with_config(LivePlannerConfig::default_for(&root));
        planner.ensure_repomap();
        let before = planner.repomap().unwrap_or("").to_string();
        assert!(before.contains("alpha"), "{before}");
        // A patch lands (simulated by the dirty flag the patch
        // path sets) adding a new symbol.
        std::fs::write(
            root.join("src/lib.rs"),
            "pub fn alpha() {}\n\npub fn beta_new_symbol() {}\n",
        )
        .unwrap();
        planner.ensure_repomap();
        assert!(
            planner.repomap().unwrap_or("").contains("beta_new_symbol"),
            "live refresh picks the edit up: {:?}",
            planner.repomap()
        );
        // A new task keeps the live graph; the next check
        // refreshes it instead of paying a full rescan.
        planner.begin_task();
        std::fs::write(
            root.join("src/lib.rs"),
            "pub fn alpha() {}\n\npub fn gamma_new_symbol() {}\n",
        )
        .unwrap();
        planner.ensure_repomap();
        assert!(
            planner.repomap().unwrap_or("").contains("gamma_new_symbol"),
            "new task plans on the refreshed graph: {:?}",
            planner.repomap()
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn boss_blast_radius_section_names_radius_files_bounded() {
        // ADR-099: blast radius near the task reaches the Boss prompt,
        // byte-budgeted; rust-analyzer absence falls back to text
        // edges (this machine may or may not have it — either way
        // the section renders and the attempt is once per
        // fingerprint).
        let root = temp_root("boss-edges");
        std::fs::create_dir_all(root.join("src")).unwrap();
        std::fs::write(
            root.join("src/lib.rs"),
            "pub mod alpha;\npub fn run() { alpha::parse(); }\n",
        )
        .unwrap();
        std::fs::write(root.join("src/alpha.rs"), "pub fn parse() {}\n").unwrap();
        std::fs::create_dir_all(root.join(".ai")).unwrap();
        std::fs::write(root.join(".ai/active_task.md"), "fix parse").unwrap();
        let mut planner = LiveRouterPlanner::with_config(LivePlannerConfig::default_for(&root));
        let session = Session::new();
        let section = planner.boss_edge_section(&session);
        assert!(section.contains("BLAST RADIUS"), "{section}");
        assert!(section.contains("src/lib.rs"), "{section}");
        assert!(section.contains("parse"), "{section}");
        assert!(section.len() <= 1024 + 256, "{}", section.len());
        assert!(planner.graph_attempted_fingerprint.is_some());
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn system_prompt_sizes_stay_within_diet_budgets() {
        // ADR-078: per-role system-prompt byte budgets so the diet
        // cannot silently regress. Measured at the diet commit:
        // boss 1085, chat 1153, code 1741, debug 1999, judge 1581,
        // agent 930 (pre-diet code 3416, debug 4036, boss 1567).
        // Budgets carry ~15% headroom for wording fixes; raising
        // one is a deliberate ADR, not a drive-by.
        let root = temp_root("prompt-budgets");
        let mut config = LivePlannerConfig::default_for(&root);
        config.language = LanguageLens::Rust;
        let planner = LiveRouterPlanner::with_config(config);
        for (role, budget) in [
            ("boss", 1250),
            ("chat", 1350),
            ("code", 2000),
            ("debug", 2300),
            ("judge", 1850),
            ("agent", 1100),
        ] {
            let prompt = planner.system_prompt(role);
            assert!(
                prompt.len() <= budget,
                "{role} system prompt {} bytes exceeds diet budget {budget}",
                prompt.len()
            );
        }
        // Load-bearing rules survive the diet verbatim in spirit.
        let code = planner.system_prompt("code");
        for kept in [
            "TASK section is the complete ticket",
            "no filesystem access",
            "never abort for lack of a file",
            "files_allowed",
            "never placeholders",
            "never self-approve",
            "No third blind retry",
            "block hash, never by line number",
        ] {
            assert!(code.contains(kept), "code prompt lost `{kept}`: {code}");
        }
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn system_prompt_is_scoped_to_the_role_being_called() {
        // ADR-047: no role receives every other mode's ceremony.
        // Code/Debug in particular must not carry the chat role
        // definition, skills, or plugins surfaces whose ticket
        // apparatus primed the live missing-context refusals.
        let root = temp_root("system-prompt-roles");
        let mut config = LivePlannerConfig::default_for(&root);
        config.language = LanguageLens::Rust;
        let planner = LiveRouterPlanner::with_config(config);

        let boss = planner.system_prompt("boss");
        assert!(boss.contains("You are Boss"), "boss prompt: {boss}");
        assert!(boss.contains("[c3_memory]"), "boss prompt: {boss}");
        for absent in [
            "[c2_guardrails]",
            "[c4_tool_guidance]",
            "[c5_subagents]",
            "[c6_skills]",
            "[c7_scripts]",
            "[c8_plugins]",
            "Product Chatbot",
            "Senior Software Engineer",
            "Implement the active ticket",
            "Language guardrails",
            "Judge note:",
        ] {
            assert!(
                !boss.contains(absent),
                "boss must not carry {absent}: {boss}"
            );
        }

        let chat = planner.system_prompt("chat");
        assert!(chat.contains("Product Chatbot"), "chat prompt: {chat}");
        assert!(chat.contains("[c5_subagents]"), "chat prompt: {chat}");
        for absent in [
            "[c2_guardrails]",
            "[c4_tool_guidance]",
            "[c7_scripts]",
            "[c8_plugins]",
            "Senior Software Engineer",
            "Plugins must be optional",
            "Implement the active ticket",
            "Language guardrails",
            "Judge note:",
        ] {
            assert!(
                !chat.contains(absent),
                "chat must not carry {absent}: {chat}"
            );
        }
        assert!(chat.contains("READ-ONLY MODE"), "chat prompt: {chat}");

        let code = planner.system_prompt("code");
        assert!(
            code.contains("Senior Software Engineer"),
            "code prompt: {code}"
        );
        assert!(code.contains("[c2_guardrails]"), "code prompt: {code}");
        assert!(code.contains("[c4_tool_guidance]"), "code prompt: {code}");
        assert!(
            code.contains("no filesystem access") && code.contains("TASK section"),
            "code prompt keeps the ADR-033 guarantees: {code}"
        );
        for absent in [
            "[c5_subagents]",
            "[c6_skills]",
            "[c7_scripts]",
            "[c8_plugins]",
            "Product Chatbot",
            "load only the skill",
            "Plugins must be optional",
            "known_bugs.md",
            "inside the `app/` directory",
        ] {
            assert!(
                !code.contains(absent),
                "code must not carry {absent}: {code}"
            );
        }

        let debug = planner.system_prompt("debug");
        assert!(
            debug.contains("Forensic Software Investigator"),
            "debug prompt: {debug}"
        );
        assert!(debug.contains("[c7_scripts]"), "debug prompt: {debug}");
        for absent in [
            "[c5_subagents]",
            "[c6_skills]",
            "[c8_plugins]",
            "Product Chatbot",
            "load only the skill",
            "Plugins must be optional",
            "known_bugs.md",
        ] {
            assert!(
                !debug.contains(absent),
                "debug must not carry {absent}: {debug}"
            );
        }

        let judge = planner.system_prompt("judge");
        assert!(judge.contains("You are Judge"), "judge prompt: {judge}");
        assert!(judge.contains("[c2_guardrails]"), "judge prompt: {judge}");
        assert!(
            judge.contains("[c4_tool_guidance]"),
            "judge prompt: {judge}"
        );
        for absent in [
            "[c5_subagents]",
            "[c6_skills]",
            "[c7_scripts]",
            "[c8_plugins]",
            "Product Chatbot",
            "Plugins must be optional",
        ] {
            assert!(
                !judge.contains(absent),
                "judge must not carry {absent}: {judge}"
            );
        }

        let agent = planner.system_prompt("agent");
        assert!(
            agent.contains("Docs & Release Herald"),
            "agent prompt: {agent}"
        );
        assert!(agent.contains("[c3_memory]"), "agent prompt: {agent}");
        for absent in [
            "[c2_guardrails]",
            "[c4_tool_guidance]",
            "[c5_subagents]",
            "[c7_scripts]",
        ] {
            assert!(
                !agent.contains(absent),
                "agent must not carry {absent}: {agent}"
            );
        }

        // Unknown roles keep the historical full render, and every
        // known role's scoped prompt is smaller than it.
        let unknown = planner.system_prompt("unknown-role");
        for id in crate::components::SURFACE_IDS {
            assert!(
                unknown.contains(&format!("[{id}]")),
                "unknown role keeps {id}: {unknown}"
            );
        }
        for (role, prompt) in [
            ("boss", &boss),
            ("chat", &chat),
            ("code", &code),
            ("debug", &debug),
            ("judge", &judge),
            ("agent", &agent),
        ] {
            assert!(
                prompt.len() < unknown.len(),
                "{role} scoped prompt ({} bytes) must be smaller than the full render ({} bytes)",
                prompt.len(),
                unknown.len()
            );
        }
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn system_prompt_role_scoping_preserves_custom_overlays() {
        // ADR-047 is render-time filtering only: a custom overlay
        // is rendered verbatim for roles that include its surface,
        // omitted for roles that do not, and the stored layers —
        // set/get/reset/is_pristine — are untouched.
        let root = temp_root("system-prompt-overlays");
        let mut config = LivePlannerConfig::default_for(&root);
        config.language = LanguageLens::Rust;
        let mut planner = LiveRouterPlanner::with_config(config);
        planner
            .layers
            .set("c1_system_prompt", "CUSTOM CONSTITUTION OVERLAY")
            .unwrap();
        planner
            .layers
            .set("c5_subagents", "CUSTOM SKILL OVERLAY")
            .unwrap();
        assert!(!planner.layers.is_pristine());

        let code = planner.system_prompt("code");
        assert!(
            code.contains("CUSTOM CONSTITUTION OVERLAY"),
            "custom c1 overlay renders verbatim for code: {code}"
        );
        assert!(
            !code.contains("CUSTOM SKILL OVERLAY"),
            "c5 overlay is not rendered for code: {code}"
        );
        let chat = planner.system_prompt("chat");
        assert!(
            chat.contains("CUSTOM CONSTITUTION OVERLAY") && chat.contains("CUSTOM SKILL OVERLAY"),
            "chat renders both overlays: {chat}"
        );
        assert_eq!(
            planner.layers.get("c5_subagents"),
            Some("CUSTOM SKILL OVERLAY"),
            "rendering must not mutate the stored layers"
        );
        planner.layers.reset_to_base();
        assert!(planner.layers.is_pristine());
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn rewrite_rejected_when_not_offered() {
        // No failed verification yet: the first-pass Code role must
        // not be able to rewrite, even if it tries.
        let root = broken_lib_root("rewrite-gate");
        let reply = rewrite_reply(FIXED_LIB);
        let (port, server, _bodies) = run_fake_router_capturing(vec![(200, chat_body(&reply))]);
        let (mut planner, _events) = broken_lib_planner(&root, port);
        let session = Session::new();
        match planner.code_action(&session) {
            Err(EngineError::Aborted(msg)) => {
                assert!(msg.contains("was not offered"), "message: {msg}");
            }
            other => panic!("expected Aborted(not offered), got {other:?}"),
        }
        server.join().expect("fake Router thread");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn rewrite_json_repair_recovers_malformed_rewrite() {
        let root = broken_lib_root("rewrite-repair");
        let valid = rewrite_reply(FIXED_LIB);
        // Trial shape: the `]` that closes the patches array removed
        // — the array never closes.
        let malformed = valid.replace("\"patches\":[]", "\"patches\":[");
        assert_ne!(malformed, valid);
        assert!(parse_envelope_reply(EnvelopeKind::CodePatch, &malformed)
            .into_value()
            .is_none());
        assert!(parse_envelope_reply(EnvelopeKind::CodePatch, &valid)
            .into_value()
            .is_some());
        let (port, server, bodies) =
            run_fake_router_capturing(vec![(200, chat_body(&malformed)), (200, chat_body(&valid))]);
        let (mut planner, events) = broken_lib_planner(&root, port);
        fail_verification(&mut planner, RUSTC_UNCLOSED);
        let session = Session::new();
        let action = planner
            .code_action(&session)
            .expect("the repaired rewrite JSON yields a rewrite");
        server.join().expect("fake Router thread");
        // Bounded: exactly two completions — the first call and the one
        // repair, under the v2 schema both times.
        let bodies = bodies.lock().expect("request recorder");
        assert_eq!(bodies.len(), 2, "bodies: {bodies:?}");
        assert!(
            user_prompt_of(&bodies[1]).contains("corrected"),
            "second request is the repair re-prompt"
        );
        assert!(
            json_repair_events(&events)
                .iter()
                .any(|(_, _, succeeded, _)| *succeeded),
            "a successful repair event is expected: {:?}",
            events.borrow()
        );
        match action {
            Action::Rewrite { content, .. } => assert_eq!(content, FIXED_LIB),
            other => panic!("expected a Rewrite action, got {other:?}"),
        }
        let _ = std::fs::remove_dir_all(&root);
    }

    /// The terminal gate (ADR-028): the model's own planned check may
    /// still run, but `Done` is unreachable until the canonical
    /// verification for the workspace language has run.
    fn terminal_planner(root: &Path, planned: Option<&str>) -> LiveRouterPlanner {
        let mut config = LivePlannerConfig::default_for(root);
        config.language = LanguageLens::Rust;
        config.verification_command = planned.map(str::to_string);
        LiveRouterPlanner::with_config(config)
    }

    /// The next gate action must be this Verify command. These
    /// tests pin the ADR-028/039 gate sequence at its own seam
    /// (ADR-050): `None` from `next_gate_action` means the gate
    /// passed and the completion review decides `Done` — the
    /// review itself is pinned by the ADR-050 tests below.
    fn expect_terminal_verify(planner: &mut LiveRouterPlanner, command: &str) {
        match planner.next_gate_action() {
            Ok(Some(Action::Verify { command: got })) => {
                assert_eq!(got, command, "terminal verify command");
            }
            other => panic!("expected Verify({command}), got {other:?}"),
        }
    }

    #[test]
    fn terminal_gate_runs_selected_tests_first_then_full_suite() {
        // ADR-099: graph-connected tests first, full suite
        // still before Done/review; decision stated.
        let root = temp_root("terminal-gate-selected");
        std::fs::create_dir_all(root.join("src")).unwrap();
        std::fs::write(
            root.join("src/lib.rs"),
            "pub fn format_price(c: i64) -> String { c.to_string() }\n#[cfg(test)]\nmod tests { #[test] fn price_formats() { super::format_price(1); } }\n",
        )
        .unwrap();
        std::fs::write(
            root.join("src/other.rs"),
            "pub fn other() {}\n#[test] fn other_test() { other(); }\n",
        )
        .unwrap();
        let mut planner = terminal_planner(&root, None);
        planner.changed_files.insert(PathBuf::from("src/lib.rs"));
        expect_terminal_verify(&mut planner, "cargo check --all-targets");
        expect_terminal_verify(&mut planner, "cargo test -- price_formats");
        expect_terminal_verify(&mut planner, "cargo test");
        assert!(matches!(planner.next_gate_action(), Ok(None)));
        let decision = planner.last_test_selection().expect("decision stated");
        assert_eq!((decision.0, decision.1), (1, 2));
        // Opt-out: full suite alone.
        let mut planner = terminal_planner(&root, None);
        planner.config.test_selection_always_full = true;
        planner.changed_files.insert(PathBuf::from("src/lib.rs"));
        expect_terminal_verify(&mut planner, "cargo check --all-targets");
        expect_terminal_verify(&mut planner, "cargo test");
        assert!(planner
            .last_test_selection()
            .unwrap()
            .2
            .contains("always_full"));
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn terminal_gate_runs_model_check_then_canonical_before_done() {
        // The run-13 shape: the Boss planned `cat src/lib.rs`.
        // ADR-039: the gate is check AND test, so the test step
        // follows the canonical check before Done.
        let root = temp_root("terminal-gate-cat");
        let mut planner = terminal_planner(&root, Some("cat src/lib.rs"));
        expect_terminal_verify(&mut planner, "cat src/lib.rs");
        expect_terminal_verify(&mut planner, "cargo check --all-targets");
        expect_terminal_verify(&mut planner, "cargo test");
        assert!(
            matches!(planner.next_gate_action(), Ok(None)),
            "gate passes only after the canonical check and test"
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn terminal_gate_runs_canonical_once_when_plan_matches_it() {
        // The old behavior, preserved exactly: a plan whose
        // verification IS the canonical command pays no double-run.
        // ADR-039: the test gate still runs once after the check.
        let root = temp_root("terminal-gate-same");
        let mut planner = terminal_planner(&root, Some("cargo check --all-targets"));
        expect_terminal_verify(&mut planner, "cargo check --all-targets");
        expect_terminal_verify(&mut planner, "cargo test");
        assert!(matches!(planner.next_gate_action(), Ok(None)));
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn terminal_gate_runs_canonical_when_no_plan_command() {
        let root = temp_root("terminal-gate-none");
        let mut planner = terminal_planner(&root, None);
        expect_terminal_verify(&mut planner, "cargo check --all-targets");
        expect_terminal_verify(&mut planner, "cargo test");
        assert!(matches!(planner.next_gate_action(), Ok(None)));
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn terminal_gate_runs_model_test_once_when_plan_is_the_test_command() {
        // ADR-039 dedup: a plan whose verification IS the canonical
        // test command runs it once, first, as the model check —
        // then the canonical check, and no second test run.
        let root = temp_root("terminal-gate-test");
        let mut planner = terminal_planner(&root, Some("cargo test"));
        expect_terminal_verify(&mut planner, "cargo test");
        expect_terminal_verify(&mut planner, "cargo check --all-targets");
        assert!(matches!(planner.next_gate_action(), Ok(None)));
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn terminal_gate_check_only_when_lens_has_no_test_command() {
        // ADR-039: a C workspace has no universal test runner, so
        // the gate degrades to the ADR-028 check alone — no test
        // verification is emitted and the run still finishes `ok`.
        let root = temp_root("terminal-gate-no-test");
        std::fs::write(root.join("Makefile"), "all:\n\techo ok\n").unwrap();
        let mut config = LivePlannerConfig::default_for(&root);
        config.language = LanguageLens::C;
        config.verification_command = Some("cat foo.c".to_string());
        let mut planner = LiveRouterPlanner::with_config(config);
        expect_terminal_verify(&mut planner, "cat foo.c");
        expect_terminal_verify(&mut planner, "make");
        assert!(matches!(planner.next_gate_action(), Ok(None)));
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn terminal_gate_reruns_after_new_patches() {
        // Exhaust the terminal sequence, then produce a new patch:
        // the canonical gate must run again on the new file state,
        // not stay satisfied from before the patch.
        let root = temp_root("terminal-gate-reset");
        std::fs::create_dir_all(root.join("src")).unwrap();
        std::fs::write(root.join("src/lib.rs"), ADD_ONLY_LIB).unwrap();
        std::fs::write(root.join(".ai/active_task.md"), "Add a greet function.").unwrap();
        let reply = one_patch_reply(
            ADD_ONLY_LIB,
            "pub fn greet(name: &str) -> String {\n    format!(\"Hello, {}!\", name)\n}",
        );
        let (port, server, _bodies) = run_fake_router_capturing(vec![(200, chat_body(&reply))]);
        let (mut planner, _events) = repair_planner(&root, port);
        planner.config.language = LanguageLens::Rust;
        planner.config.verification_command = Some("cat src/lib.rs".to_string());
        planner.plan_targets = vec![Target {
            file: PathBuf::from("src/lib.rs"),
            block_hash: None,
        }];
        expect_terminal_verify(&mut planner, "cat src/lib.rs");
        expect_terminal_verify(&mut planner, "cargo check --all-targets");
        expect_terminal_verify(&mut planner, "cargo test");
        assert!(matches!(planner.next_gate_action(), Ok(None)));
        let session = Session::new();
        match planner.code_action(&session) {
            Ok(Action::Patch { .. }) => {}
            other => panic!("expected a Patch action, got {other:?}"),
        }
        server.join().expect("fake Router thread");
        expect_terminal_verify(&mut planner, "cat src/lib.rs");
        expect_terminal_verify(&mut planner, "cargo check --all-targets");
        expect_terminal_verify(&mut planner, "cargo test");
        assert!(matches!(planner.next_gate_action(), Ok(None)));
        let _ = std::fs::remove_dir_all(&root);
    }

    /// A real Cargo project in a temp root, so `cargo check
    /// --all-targets` is a meaningful canonical gate (not a missing
    /// manifest error).
    fn cargo_project_root(tag: &str, lib: &str) -> PathBuf {
        let root = temp_root(tag);
        std::fs::write(
            root.join("Cargo.toml"),
            "[package]\nname = \"greet\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
        )
        .unwrap();
        std::fs::create_dir_all(root.join("src")).unwrap();
        std::fs::write(root.join("src/lib.rs"), lib).unwrap();
        std::fs::write(root.join(".ai/active_task.md"), "Add a greet function.").unwrap();
        root
    }

    /// The default-accept completion-review reply (ADR-050) every
    /// ok-path mock now scripts after the gate: the review accepts,
    /// so the run finishes `ok` exactly as before, one call later.
    const REVIEW_ACCEPT: &str = r#"{"complete":true,"missing":[]}"#;

    /// A planner for the gate tests: boss/code/debug all mapped so no
    /// assignment fetch is attempted, pointed at the fake Router.
    fn gate_planner(root: &Path, port: u16) -> LiveRouterPlanner {
        let (mut planner, _events) = repair_planner(root, port);
        planner
            .config
            .role_models
            .insert("boss".to_string(), "boss-model".to_string());
        planner
    }

    /// The starting file for the gate tests: `add` only, no `greet`.
    const ADD_ONLY_LIB: &str = "pub fn add(left: u64, right: u64) -> u64 {\n    left + right\n}\n\n#[cfg(test)]\nmod tests {\n    use super::*;\n\n    #[test]\n    fn it_works() {\n        let result = add(2, 2);\n        assert_eq!(result, 4);\n    }\n}\n";

    /// The run-13 shape as a patch replacement for the first block:
    /// adds `greet` and a second tests module that never closes, so
    /// the file has an unclosed delimiter after the patch applies.
    const BROKEN_REPLACEMENT: &str = "pub fn add(left: u64, right: u64) -> u64 {\n    left + right\n}\n\npub fn greet(name: &str) -> String {\n    format!(\"Hello, {}!\", name)\n}\n\n#[cfg(test)]\nmod tests {\n    use super::*;\n\n    #[test]\n    fn greet_returns_hello() {\n        assert_eq!(greet(\"World\"), \"Hello, World!\");\n    }\n";

    /// A one-patch reply for the first block of `lib`.
    fn one_patch_reply(lib: &str, replacement: &str) -> String {
        let block = segment_blocks(lib).first().cloned().unwrap();
        let short = format!("{:04X}", (block.hash >> 48) as u16);
        format!(
            "{{\"patches\":[{{\"file\":\"src/lib.rs\",\"target_hash\":\"{short}\",\"replacement\":{}}}],\"done\":false,\"abort\":null}}",
            serde_json::to_string(replacement).unwrap(),
        )
    }

    #[test]
    fn canonical_gate_blocks_ok_on_broken_file_and_debug_recovers() {
        // The run-13 incident, replayed against a fake Router:
        // the Code patch leaves an unclosed delimiter. Since
        // ADR-109 the delimiter guard rejects that patch before
        // it reaches disk and the coder is re-prompted with the
        // exact problem; only the fixed file may finish ok, and
        // the canonical gate still runs before Done.
        let root = cargo_project_root("gate-run13", ADD_ONLY_LIB);
        let boss = r#"{"files":["src/lib.rs"],"verify":"cat src/lib.rs","done":false}"#;
        let code = one_patch_reply(ADD_ONLY_LIB, BROKEN_REPLACEMENT);
        let fixed = one_patch_reply(
            ADD_ONLY_LIB,
            "pub fn add(left: u64, right: u64) -> u64 {\n    left + right\n}\n\npub fn greet(name: &str) -> String {\n    format!(\"Hello, {}!\", name)\n}\n",
        );
        let (port, server, bodies) = run_fake_router_capturing(vec![
            (200, chat_body(boss)),
            (200, chat_body(&code)),
            (200, chat_body(&fixed)),
            // ADR-050: the accepting completion review after the gate.
            (200, chat_body(REVIEW_ACCEPT)),
        ]);
        let mut planner = gate_planner(&root, port);
        let mut engine = crate::engine::Engine::new(&root);
        let mut session = Session::new();
        let records = engine
            .run(&mut session, &mut planner)
            .expect("the run recovers and finishes ok");
        server.join().expect("fake Router thread");
        let bodies = bodies.lock().expect("request recorder");
        assert_eq!(bodies.len(), 4, "bodies: {bodies:?}");
        assert!(
            user_prompt_of(&bodies[2]).contains("unbalanced delimiters"),
            "recovery prompt must carry the guard failure: {}",
            user_prompt_of(&bodies[2])
        );
        let steps: Vec<(String, bool)> = records
            .iter()
            .map(|r| (r.action.clone(), r.verified))
            .collect();
        assert!(
            steps
                .iter()
                .any(|(a, v)| a == "verify `cargo check --all-targets`" && *v),
            "canonical gate passes before done: {steps:?}"
        );
        assert_eq!(steps.last().map(|(a, _)| a.as_str()), Some("done"));
        let content = std::fs::read_to_string(root.join("src/lib.rs")).unwrap();
        assert!(content.contains("pub fn greet"), "{content}");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn canonical_gate_unchanged_when_plan_is_canonical() {
        // The runs 8/11/12 shape: the Boss plans the canonical
        // command itself. The run must behave exactly as before: one
        // verification, then Done — no double-run.
        let root = cargo_project_root("gate-canonical", ADD_ONLY_LIB);
        let boss = r#"{"files":["src/lib.rs"],"verify":"cargo check --all-targets","done":false}"#;
        let blocks = segment_blocks(ADD_ONLY_LIB);
        // Block boundaries are indent-based: the `#[test]` after the
        // blank line starts a new block, so the file has THREE blocks
        // ([add], [cfg/mod/use], [test fn + closing brace]) — not two.
        // Patching blocks[1] (the `mod tests {` header alone) would
        // mangle the file; the second patch targets blocks[2].
        assert_eq!(blocks.len(), 3, "blocks: {blocks:?}");
        let short = |b: &crate::patcher::Block| format!("{:04X}", (b.hash >> 48) as u16);
        let add_plus_greet = "pub fn add(left: u64, right: u64) -> u64 {\n    left + right\n}\n\npub fn greet(name: &str) -> String {\n    format!(\"Hello, {}!\", name)\n}";
        let tests_both_tail = "    #[test]\n    fn it_works() {\n        let result = add(2, 2);\n        assert_eq!(result, 4);\n    }\n\n    #[test]\n    fn greet_returns_hello() {\n        assert_eq!(greet(\"World\"), \"Hello, World!\");\n    }\n}";
        let code = format!(
            "{{\"patches\":[{{\"file\":\"src/lib.rs\",\"target_hash\":\"{s0}\",\"replacement\":{r0}}},{{\"file\":\"src/lib.rs\",\"target_hash\":\"{s1}\",\"replacement\":{r1}}}],\"done\":false,\"abort\":null}}",
            s0 = short(&blocks[0]),
            r0 = serde_json::to_string(add_plus_greet).unwrap(),
            s1 = short(&blocks[2]),
            r1 = serde_json::to_string(tests_both_tail).unwrap(),
        );
        let (port, server, bodies) = run_fake_router_capturing(vec![
            (200, chat_body(boss)),
            (200, chat_body(&code)),
            (200, chat_body(REVIEW_ACCEPT)),
        ]); // + ADR-050 review
        let mut planner = gate_planner(&root, port);
        let mut engine = crate::engine::Engine::new(&root);
        let mut session = Session::new();
        let records = engine
            .run(&mut session, &mut planner)
            .expect("the canonical plan finishes ok");
        server.join().expect("fake Router thread");
        let bodies = bodies.lock().expect("request recorder");
        assert_eq!(bodies.len(), 3, "bodies: {bodies:?}"); // Boss, Code, ADR-050 review
        let steps: Vec<(String, bool)> = records
            .iter()
            .map(|r| (r.action.clone(), r.verified))
            .collect();
        assert_eq!(
            steps,
            vec![
                ("patch src/lib.rs".to_string(), true),
                ("patch src/lib.rs".to_string(), true),
                ("verify `cargo check --all-targets`".to_string(), true),
                // ADR-039: the plan was the canonical check, so the
                // check runs once — and the test gate still runs
                // once after it, before Done.
                ("verify `cargo test`".to_string(), true),
                ("done".to_string(), true),
            ],
            "steps: {steps:?}"
        );
        let after = std::fs::read_to_string(root.join("src/lib.rs")).unwrap();
        assert!(after.contains("pub fn greet"), "file: {after}");
        assert!(after.contains("greet_returns_hello"), "file: {after}");
        assert_eq!(
            after.matches('{').count(),
            after.matches('}').count(),
            "file must balance: {after}"
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn canonical_test_gate_blocks_ok_on_passing_check_and_debug_recovers() {
        // ADR-039: the run-13 shape replayed against the TEST gate.
        // The Code patch compiles — `cargo check --all-targets`
        // passes — but its test asserts the wrong greeting, so
        // `cargo test` must fail, Debug must get the test failure,
        // and only a fixed file may finish `ok`. The run must NOT
        // finish `ok` on the check pass: the failure is at the test
        // step, not the check step.
        let root = cargo_project_root("gate-test-fails", ADD_ONLY_LIB);
        let boss = r#"{"files":["src/lib.rs"],"verify":"cat src/lib.rs","done":false}"#;
        let blocks = segment_blocks(ADD_ONLY_LIB);
        assert_eq!(blocks.len(), 3, "blocks: {blocks:?}");
        let short = |b: &crate::patcher::Block| format!("{:04X}", (b.hash >> 48) as u16);
        let add_plus_greet = "pub fn add(left: u64, right: u64) -> u64 {\n    left + right\n}\n\npub fn greet(name: &str) -> String {\n    format!(\"Hello, {}!\", name)\n}";
        let tests_wrong_tail = "    #[test]\n    fn it_works() {\n        let result = add(2, 2);\n        assert_eq!(result, 4);\n    }\n\n    #[test]\n    fn greet_returns_hello() {\n        assert_eq!(greet(\"World\"), \"Hello, Mars!\");\n    }\n}";
        let code = format!(
            "{{\"patches\":[{{\"file\":\"src/lib.rs\",\"target_hash\":\"{s0}\",\"replacement\":{r0}}},{{\"file\":\"src/lib.rs\",\"target_hash\":\"{s1}\",\"replacement\":{r1}}}],\"done\":false,\"abort\":null}}",
            s0 = short(&blocks[0]),
            r0 = serde_json::to_string(add_plus_greet).unwrap(),
            s1 = short(&blocks[2]),
            r1 = serde_json::to_string(tests_wrong_tail).unwrap(),
        );
        let debug = rewrite_reply(FIXED_LIB);
        let (port, server, bodies) = run_fake_router_capturing(vec![
            (200, chat_body(boss)),
            (200, chat_body(&code)),
            (200, chat_body(&debug)),
            // ADR-050: the accepting completion review after the gate.
            (200, chat_body(REVIEW_ACCEPT)),
        ]);
        let mut planner = gate_planner(&root, port);
        let mut engine = crate::engine::Engine::new(&root);
        let mut session = Session::new();
        let records = engine
            .run(&mut session, &mut planner)
            .expect("the run recovers and finishes ok");
        server.join().expect("fake Router thread");
        // Exactly four model calls: Boss, Code, Debug-rewrite, and
        // the ADR-050 completion review that accepts Done.
        let bodies = bodies.lock().expect("request recorder");
        assert_eq!(bodies.len(), 4, "bodies: {bodies:?}");
        // Debug got the test failure, like any other verification
        // failure: the gate failure is resumable, and the evidence
        // is the test runner's output — `cargo test` reports on
        // stdout, not stderr, so the prompt must carry the
        // assertion's wrong value, not just the command name.
        let debug_prompt = user_prompt_of(&bodies[2]);
        assert!(
            debug_prompt.contains("cargo test"),
            "debug prompt must name the failing gate: {debug_prompt}"
        );
        assert!(
            debug_prompt.contains("Hello, Mars!"),
            "debug prompt must carry the test failure output: {debug_prompt}"
        );
        // The step sequence is the whole point: `cat` passes, the
        // canonical check passes on the compiling file, the test
        // gate fails, the rewrite fixes the assertion, and only
        // then do check and test both pass before Done.
        let steps: Vec<(String, bool)> = records
            .iter()
            .map(|r| (r.action.clone(), r.verified))
            .collect();
        assert_eq!(
            steps,
            vec![
                ("patch src/lib.rs".to_string(), true),
                ("patch src/lib.rs".to_string(), true),
                ("verify `cat src/lib.rs`".to_string(), true),
                ("verify `cargo check --all-targets`".to_string(), true),
                ("verify `cargo test`".to_string(), false),
                ("rewrite src/lib.rs".to_string(), true),
                ("verify `cat src/lib.rs`".to_string(), true),
                ("verify `cargo check --all-targets`".to_string(), true),
                ("verify `cargo test`".to_string(), true),
                ("done".to_string(), true),
            ],
            "steps: {steps:?}"
        );
        assert_eq!(
            std::fs::read_to_string(root.join("src/lib.rs")).unwrap(),
            FIXED_LIB
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    /// Three small files for the boss-slice tests (ADR-035): four
    /// top-level functions each, so a Boss plan can name 10 targets
    /// across 3 files. Returns the root and, per file, the short
    /// hashes of its blocks in order.
    fn slice_fixture(tag: &str) -> (PathBuf, Vec<Vec<String>>) {
        let root = cargo_project_root(tag, ADD_ONLY_LIB);
        let mut hashes = Vec::new();
        for (name, prefix) in [("a", "a"), ("b", "b"), ("c", "c")] {
            let content = (1..=4)
                .map(|i| format!("pub fn {prefix}{i}() -> u64 {{ {i} }}"))
                .collect::<Vec<_>>()
                .join("\n\n")
                + "\n";
            std::fs::write(root.join("src").join(format!("{name}.rs")), &content).unwrap();
            let blocks = segment_blocks(&content);
            assert_eq!(blocks.len(), 4, "blocks in {name}.rs: {blocks:?}");
            hashes.push(
                blocks
                    .iter()
                    .map(|b| format!("{:04X}", (b.hash >> 48) as u16))
                    .collect(),
            );
        }
        (root, hashes)
    }

    /// A Boss plan naming the given (file, short-hash) targets in
    /// order, verified by the canonical command.
    fn boss_plan_json(targets: &[(&str, &str)]) -> String {
        let list = targets
            .iter()
            .map(|(file, hash)| format!("{{\"file\":\"{file}\",\"block_hash\":\"{hash}\"}}"))
            .collect::<Vec<_>>()
            .join(",");
        format!("{{\"targets\":[{list}],\"verify\":\"cargo check --all-targets\",\"done\":false}}")
    }

    /// The 10-target plan the slice tests share: 4 targets in each of
    /// `src/a.rs` and `src/b.rs`, 2 in `src/c.rs`, in Boss order.
    fn ten_target_plan(hashes: &[Vec<String>]) -> Vec<(String, String)> {
        let mut plan = Vec::new();
        for (file, file_hashes) in [
            ("src/a.rs", &hashes[0]),
            ("src/b.rs", &hashes[1]),
            ("src/c.rs", &hashes[2]),
        ] {
            for hash in file_hashes
                .iter()
                .take(if file == "src/c.rs" { 2 } else { 4 })
            {
                plan.push((file.to_string(), hash.clone()));
            }
        }
        plan
    }

    /// `plan_targets` as (file, short-hash) pairs, for exact-slice
    /// assertions without rebuilding full hashes.
    fn target_pairs(targets: &[Target]) -> Vec<(String, String)> {
        targets
            .iter()
            .map(|t| {
                (
                    display_rel_path(&t.file),
                    t.block_hash
                        .map(|h| format!("{:04X}", (h >> 48) as u16))
                        .unwrap_or_default(),
                )
            })
            .collect()
    }

    #[test]
    fn boss_plan_slices_a_plan_over_either_cap() {
        // ADR-035: 10 targets across 3 files exceeds both caps. Only
        // the first slice executes: the first 6 targets in Boss
        // order, spanning the first 2 distinct files.
        let (root, hashes) = slice_fixture("boss-slice");
        let plan = ten_target_plan(&hashes);
        let boss = boss_plan_json(
            &plan
                .iter()
                .map(|(f, h)| (f.as_str(), h.as_str()))
                .collect::<Vec<_>>(),
        );
        let (port, server, _bodies) = run_fake_router_capturing(vec![(200, chat_body(&boss))]);
        let mut planner = gate_planner(&root, port);
        let session = Session::new();
        planner.boss_plan(&session).expect("boss plan parses");
        server.join().expect("fake Router thread");
        assert_eq!(
            target_pairs(&planner.plan_targets),
            plan[..6].to_vec(),
            "first slice must be the first 6 targets in order"
        );
        assert!(
            planner.plan_targets.iter().all(|t| t.block_hash.is_some()),
            "slice hashes must resolve: {:?}",
            planner.plan_targets
        );
        let mut files: Vec<&PathBuf> = planner.plan_targets.iter().map(|t| &t.file).collect();
        files.sort();
        files.dedup();
        assert_eq!(files.len(), 2, "first slice spans 2 files: {files:?}");
        // Load-bearing (ADR-035): a sliced plan must NOT mark the
        // Boss done, or the run would end `Done` after the first
        // slice with the remainder unplanned — on the success path
        // nothing else resets `boss_done`.
        assert!(
            !planner.boss_done,
            "a sliced plan must leave boss_done false so the next round re-plans"
        );
        // ADR-047: the deferred distinct files are retained for the
        // STEP SCOPE line. src/b.rs is partly in this slice, so only
        // src/c.rs is a deferred file.
        assert_eq!(
            planner.plan_remainder_files,
            vec![PathBuf::from("src/c.rs")],
            "slicing must retain the deferred files"
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn boss_plan_replans_the_remainder_on_the_next_round() {
        // ADR-035: the next `boss_plan` call re-derives `plan_targets`
        // from the Boss's fresh reply — the remainder is planned, not
        // silently dropped when the first slice ends.
        let (root, hashes) = slice_fixture("boss-replan");
        let plan = ten_target_plan(&hashes);
        let big = boss_plan_json(
            &plan
                .iter()
                .map(|(f, h)| (f.as_str(), h.as_str()))
                .collect::<Vec<_>>(),
        );
        let remainder = boss_plan_json(
            &plan[6..]
                .iter()
                .map(|(f, h)| (f.as_str(), h.as_str()))
                .collect::<Vec<_>>(),
        );
        let (port, server, _bodies) =
            run_fake_router_capturing(vec![(200, chat_body(&big)), (200, chat_body(&remainder))]);
        let mut planner = gate_planner(&root, port);
        let session = Session::new();
        planner.boss_plan(&session).expect("first plan parses");
        assert_eq!(planner.plan_targets.len(), 6);
        assert!(!planner.boss_done, "a sliced plan must re-plan");
        planner.boss_plan(&session).expect("second plan parses");
        server.join().expect("fake Router thread");
        assert_eq!(
            target_pairs(&planner.plan_targets),
            plan[6..].to_vec(),
            "second round must plan the remainder, not the first slice again"
        );
        assert!(
            planner.boss_done,
            "the remainder is within the caps, so the Boss is done"
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn boss_plan_within_caps_executes_whole() {
        // ADR-035: 3 targets across 2 files is within both caps — no
        // slicing, and the Boss is done as before.
        let (root, hashes) = slice_fixture("boss-whole");
        let boss = boss_plan_json(&[
            ("src/a.rs", hashes[0][0].as_str()),
            ("src/a.rs", hashes[0][1].as_str()),
            ("src/b.rs", hashes[1][0].as_str()),
        ]);
        let (port, server, _bodies) = run_fake_router_capturing(vec![(200, chat_body(&boss))]);
        let mut planner = gate_planner(&root, port);
        let session = Session::new();
        planner.boss_plan(&session).expect("boss plan parses");
        server.join().expect("fake Router thread");
        assert_eq!(planner.plan_targets.len(), 3);
        assert_eq!(
            target_pairs(&planner.plan_targets),
            vec![
                ("src/a.rs".to_string(), hashes[0][0].clone()),
                ("src/a.rs".to_string(), hashes[0][1].clone()),
                ("src/b.rs".to_string(), hashes[1][0].clone()),
            ]
        );
        assert!(planner.boss_done, "a whole plan marks the Boss done");
        assert!(
            planner.plan_remainder_files.is_empty(),
            "a whole plan defers no files"
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    /// ADR-119 fixture server: answers by prompt content (the
    /// alpha slice names `alpha_value`, beta names
    /// `beta_value`), each after `delay_ms`, on its own thread
    /// per connection — scripted order cannot model parallel
    /// calls, whose accept order is nondeterministic.
    fn run_parallel_router(
        alpha_reply: String,
        beta_reply: String,
        delay_ms: u64,
    ) -> (
        u16,
        std::thread::JoinHandle<()>,
        std::sync::Arc<std::sync::atomic::AtomicUsize>,
    ) {
        use std::io::{Read, Write};
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let in_flight = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let max_in_flight = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let server_max = max_in_flight.clone();
        let handle = std::thread::spawn(move || {
            for _ in 0..2 {
                let Ok((mut stream, _)) = listener.accept() else {
                    return;
                };
                let alpha_reply = alpha_reply.clone();
                let beta_reply = beta_reply.clone();
                let in_flight = in_flight.clone();
                let max_in_flight = max_in_flight.clone();
                std::thread::spawn(move || {
                    let now = in_flight.fetch_add(1, std::sync::atomic::Ordering::SeqCst) + 1;
                    max_in_flight.fetch_max(now, std::sync::atomic::Ordering::SeqCst);
                    let mut head = Vec::new();
                    let mut byte = [0u8; 1];
                    while stream.read(&mut byte).unwrap_or(0) == 1 {
                        head.push(byte[0]);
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
                    let mut body_buf = vec![0u8; content_len];
                    let _ = stream.read_exact(&mut body_buf);
                    let body = String::from_utf8_lossy(&body_buf);
                    let reply = if body.contains("alpha_value") {
                        alpha_reply
                    } else {
                        beta_reply
                    };
                    std::thread::sleep(std::time::Duration::from_millis(delay_ms));
                    let response = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                        reply.len(),
                        reply
                    );
                    let _ = stream.write_all(response.as_bytes());
                    let _ = stream.flush();
                    in_flight.fetch_sub(1, std::sync::atomic::Ordering::SeqCst);
                });
            }
        });
        (port, handle, server_max)
    }

    fn parallel_fixture(tag: &str) -> (PathBuf, String, String) {
        let root = temp_root(tag);
        std::fs::create_dir_all(root.join("src")).unwrap();
        let alpha = "pub fn alpha_value() -> i32 {\n    1\n}\n";
        let beta = "pub fn beta_value() -> i32 {\n    2\n}\n";
        std::fs::write(root.join("src/alpha.rs"), alpha).unwrap();
        std::fs::write(root.join("src/beta.rs"), beta).unwrap();
        let short =
            |content: &str| format!("{:04X}", (segment_blocks(content)[0].hash >> 48) as u16);
        (root, short(alpha), short(beta))
    }

    fn arm_parallel(planner: &mut LiveRouterPlanner) {
        planner.plan_targets = vec![
            Target {
                file: PathBuf::from("src/alpha.rs"),
                block_hash: None,
            },
            Target {
                file: PathBuf::from("src/beta.rs"),
                block_hash: None,
            },
        ];
        planner.plan_parallel_groups = vec![
            vec![planner.plan_targets[0].clone()],
            vec![planner.plan_targets[1].clone()],
        ];
        planner.boss_done = true;
    }

    #[test]
    fn parallel_groups_run_concurrently_and_queue_serially() {
        let (root, alpha_hash, beta_hash) = parallel_fixture("parallel-ok");
        let alpha_patch = format!(
            r#"{{"patches":[{{"file":"src/alpha.rs","target_hash":"{alpha_hash}","replacement":"pub fn alpha_value() -> i32 {{\n    10\n}}\n"}}],"done":false}}"#
        );
        let beta_patch = format!(
            r#"{{"patches":[{{"file":"src/beta.rs","target_hash":"{beta_hash}","replacement":"pub fn beta_value() -> i32 {{\n    20\n}}\n"}}],"done":false}}"#
        );
        let (port, server, max_in_flight) =
            run_parallel_router(chat_body(&alpha_patch), chat_body(&beta_patch), 600);
        let (mut planner, events) = repair_planner(&root, port);
        arm_parallel(&mut planner);
        let session = Session::new();
        let started = std::time::Instant::now();
        let first = planner.code_action(&session).expect("parallel batch");
        let elapsed = started.elapsed();
        server.join().expect("fake Router thread");
        // Deterministic concurrency proof: both calls were in
        // flight at the server at once (wall time alone flakes
        // under full-suite CPU load).
        assert_eq!(
            max_in_flight.load(std::sync::atomic::Ordering::SeqCst),
            2,
            "both coder calls must overlap; wall {elapsed:?}"
        );
        let mut paths = vec![match first {
            Action::Patch { path, .. } => path,
            other => panic!("expected patch, got {other:?}"),
        }];
        while let Some(action) = planner.pending_actions.pop_front() {
            if let Action::Patch { path, .. } = action {
                paths.push(path);
            }
        }
        assert_eq!(
            paths,
            vec![PathBuf::from("src/alpha.rs"), PathBuf::from("src/beta.rs")],
            "patches queue serially in group order"
        );
        assert!(events.borrow().iter().any(|k| matches!(
            k,
            AgentEventKind::ParallelStep { phase, .. } if phase == "completed"
        )));
        // Both wire attempts accounted in prompt usage.
        assert_eq!(planner.prompt_usage_total().calls, 2);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn parallel_partial_failure_keeps_successful_patches_first() {
        let (root, alpha_hash, _beta_hash) = parallel_fixture("parallel-partial");
        let alpha_patch = format!(
            r#"{{"patches":[{{"file":"src/alpha.rs","target_hash":"{alpha_hash}","replacement":"pub fn alpha_value() -> i32 {{\n    10\n}}\n"}}],"done":false}}"#
        );
        let beta_abort = r#"{"patches":[],"done":false,"abort":"beta cannot be done"}"#;
        let (port, server, _max_in_flight) =
            run_parallel_router(chat_body(&alpha_patch), chat_body(beta_abort), 0);
        let (mut planner, events) = repair_planner(&root, port);
        arm_parallel(&mut planner);
        let session = Session::new();
        let first = planner.code_action(&session).expect("parallel batch");
        server.join().expect("fake Router thread");
        assert!(
            matches!(&first, Action::Patch { path, .. } if path == &PathBuf::from("src/alpha.rs")),
            "successful patch queues first: {first:?}"
        );
        // After the queue drains, the failure surfaces.
        let next = planner.next_action(&session).expect("failure surfaces");
        assert!(
            matches!(&next, Action::Abort { reason, .. } if reason.contains("beta cannot be done")),
            "{next:?}"
        );
        assert!(events.borrow().iter().any(|k| matches!(
            k,
            AgentEventKind::ParallelStep { phase, .. } if phase == "partial_failure"
        )));
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn boss_plan_caps_are_pinned() {
        // ADR-035 caps, scaled by tier in ADR-081: the caps are
        // the design; a silent change must fail here, not ship as
        // a bigger step. Standard is ADR-035 unchanged.
        assert_eq!(StrengthTier::Weak.step_caps(), (3, 1));
        assert_eq!(StrengthTier::Standard.step_caps(), (6, 2));
        assert_eq!(StrengthTier::Strong.step_caps(), (12, 4));
    }

    /// ADR-098 fixture: a definition plus three callers in
    /// four files (the live `graph-signature-callers` shape),
    /// plus one unrelated file. Returns the root and the
    /// (file, short-hash) target per atomic file, in order.
    fn atomic_fixture(tag: &str) -> (PathBuf, Vec<(String, String)>) {
        let root = cargo_project_root(tag, "pub mod pricing;\npub mod cart;\npub mod invoice;\npub mod receipt;\npub mod unrelated;\n");
        let files: [(&str, &str, &str); 5] = [
            (
                "src/pricing.rs",
                "pub fn format_price(cents: i64) -> String {\n    format!(\"{}.{:02}\", cents / 100, cents % 100)\n}\n",
                "pub fn format_price",
            ),
            (
                "src/cart.rs",
                "use crate::pricing::format_price;\n\npub fn cart() -> String {\n    format_price(1250)\n}\n",
                "pub fn cart",
            ),
            (
                "src/invoice.rs",
                "use crate::pricing::format_price;\n\npub fn invoice() -> String {\n    format_price(3000)\n}\n",
                "pub fn invoice",
            ),
            (
                "src/receipt.rs",
                "use crate::pricing::format_price;\n\npub fn receipt() -> String {\n    format_price(4250)\n}\n",
                "pub fn receipt",
            ),
            (
                "src/unrelated.rs",
                "pub fn unrelated() -> u64 {\n    7\n}\n",
                "pub fn unrelated",
            ),
        ];
        let mut targets = Vec::new();
        for (file, content, needle) in files {
            std::fs::write(root.join(file), content).unwrap();
            let lines: Vec<&str> = content.lines().collect();
            let block = segment_blocks(content)
                .into_iter()
                .find(|b| {
                    lines[b.start_line - 1..b.end_line]
                        .join("\n")
                        .contains(needle)
                })
                .unwrap_or_else(|| panic!("no block containing {needle} in {file}"));
            targets.push((
                file.to_string(),
                format!("{:04X}", (block.hash >> 48) as u16),
            ));
        }
        (root, targets)
    }

    fn atomic_plan_json(targets: &[(String, String)], files: &[&str]) -> String {
        let list = targets
            .iter()
            .map(|(file, hash)| format!("{{\"file\":\"{file}\",\"block_hash\":\"{hash}\"}}"))
            .collect::<Vec<_>>()
            .join(",");
        let files = files
            .iter()
            .map(|f| format!("\"{f}\""))
            .collect::<Vec<_>>()
            .join(",");
        format!(
            "{{\"targets\":[{list}],\"verify\":\"cargo check --all-targets\",\"done\":false,\"atomic\":{{\"symbol\":\"format_price\",\"files\":[{files}]}}}}"
        )
    }

    /// A patch reply using exact anchors (ADR-088), so the
    /// test does not depend on block segmentation.
    fn anchor_patch_reply(patches: &[(&str, &str, &str)]) -> String {
        let list: Vec<Value> = patches
            .iter()
            .map(|(file, anchor, replacement)| {
                serde_json::json!({
                    "file": file,
                    "target_hash": "0000",
                    "anchor": anchor,
                    "replacement": replacement,
                })
            })
            .collect();
        serde_json::json!({"patches": list, "done": false, "abort": null}).to_string()
    }

    fn atomic_events(
        events: &std::rc::Rc<std::cell::RefCell<Vec<AgentEventKind>>>,
    ) -> Vec<(String, String, String)> {
        events
            .borrow()
            .iter()
            .filter_map(|k| match k {
                AgentEventKind::AtomicStep {
                    symbol,
                    phase,
                    detail,
                    ..
                } => Some((symbol.clone(), phase.clone(), detail.clone())),
                _ => None,
            })
            .collect()
    }

    #[test]
    fn atomic_declaration_raises_caps_for_one_step_only() {
        // ADR-098: a justified atomic plan keeps all 4 files
        // under Standard (ordinary cap 2); the next ordinary
        // plan slices at 2 again — the raise is step-scoped.
        let (root, targets) = atomic_fixture("atomic-caps");
        let atomic_files = [
            "src/pricing.rs",
            "src/cart.rs",
            "src/invoice.rs",
            "src/receipt.rs",
        ];
        let atomic = atomic_plan_json(&targets[..4], &atomic_files);
        let ordinary = boss_plan_json(
            &targets[..4]
                .iter()
                .map(|(f, h)| (f.as_str(), h.as_str()))
                .collect::<Vec<_>>(),
        );
        let (port, server, bodies) =
            run_fake_router_capturing(vec![(200, chat_body(&atomic)), (200, chat_body(&ordinary))]);
        let (mut planner, events) = repair_planner(&root, port);
        planner
            .config
            .role_models
            .insert("boss".to_string(), "boss-model".to_string());
        let session = Session::new();
        planner.boss_plan(&session).expect("atomic plan parses");
        assert_eq!(
            planner.plan_targets.len(),
            4,
            "atomic plan keeps every site"
        );
        assert!(planner.boss_done, "an atomic plan is never sliced");
        assert!(planner.plan_atomic.is_some());
        assert_eq!(planner.atomic_step_count(), 1);
        assert!(
            atomic_events(&events)
                .iter()
                .any(|(s, p, _)| s == "format_price" && p == "declared"),
            "declared event: {:?}",
            atomic_events(&events)
        );
        // Prompt discipline: the mechanism is stated with its
        // bounds, and the whole Boss prompt stays bounded.
        let bodies = bodies.lock().unwrap();
        let boss_prompt = user_prompt_of(&bodies[0]);
        assert!(
            boss_prompt.contains("at most 12 targets across at most 6 files"),
            "atomic caps stated: {boss_prompt}"
        );
        assert!(boss_prompt.contains("\"atomic\""), "schema carries atomic");
        assert!(
            boss_prompt.len() < 16_384,
            "boss prompt {} bytes over bound",
            boss_prompt.len()
        );
        drop(bodies);
        planner.boss_plan(&session).expect("ordinary plan parses");
        server.join().expect("fake Router thread");
        let mut files: Vec<&PathBuf> = planner.plan_targets.iter().map(|t| &t.file).collect();
        files.sort();
        files.dedup();
        assert_eq!(files.len(), 2, "ordinary caps return after the atomic step");
        assert!(planner.plan_atomic.is_none(), "atomic state is step-scoped");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn atomic_validation_justified_unjustified_and_over_cap() {
        // ADR-098 validation, directly: justified passes;
        // unrelated, unknown-symbol, untargeted, one-file and
        // over-cap declarations reject naming the next move.
        let (root, targets) = atomic_fixture("atomic-validate");
        let mut planner = LiveRouterPlanner::new(&root);
        planner.ensure_repomap();
        let plan = |files: &[&str], target_files: &[&str], symbol: &str| {
            serde_json::json!({
                "targets": target_files.iter().map(|f| {
                    let hash = targets.iter().find(|(tf, _)| tf == f).map(|(_, h)| h.clone()).unwrap_or_default();
                    serde_json::json!({"file": f, "block_hash": hash})
                }).collect::<Vec<_>>(),
                "done": false,
                "atomic": {"symbol": symbol, "files": files},
            })
        };
        let all = [
            "src/pricing.rs",
            "src/cart.rs",
            "src/invoice.rs",
            "src/receipt.rs",
        ];
        let justified = planner
            .validate_atomic_declaration(&plan(&all, &all, "format_price"), StrengthTier::Standard)
            .expect("justified atomic validates");
        assert_eq!(
            justified.map(|(s, f)| (s, f.len())),
            Some(("format_price".to_string(), 4))
        );
        // Absent/null is an ordinary step.
        assert_eq!(
            planner
                .validate_atomic_declaration(
                    &serde_json::json!({"targets": [], "done": false, "atomic": null}),
                    StrengthTier::Standard
                )
                .unwrap(),
            None
        );
        let unrelated = ["src/pricing.rs", "src/cart.rs", "src/unrelated.rs"];
        let err = planner
            .validate_atomic_declaration(
                &plan(&unrelated, &unrelated, "format_price"),
                StrengthTier::Standard,
            )
            .unwrap_err();
        assert!(
            err.contains("unrelated") && err.contains("\"atomic\":null"),
            "unjustified hint: {err}"
        );
        let err = planner
            .validate_atomic_declaration(&plan(&all, &all, "no_such_fn"), StrengthTier::Standard)
            .unwrap_err();
        assert!(err.contains("not defined"), "unknown symbol: {err}");
        let err = planner
            .validate_atomic_declaration(
                &plan(&all, &all[..3], "format_price"),
                StrengthTier::Standard,
            )
            .unwrap_err();
        assert!(err.contains("not targeted"), "untargeted site: {err}");
        let err = planner
            .validate_atomic_declaration(
                &plan(&all[..1], &all[..1], "format_price"),
                StrengthTier::Standard,
            )
            .unwrap_err();
        assert!(err.contains("one-file"), "one file: {err}");
        // Over the 6-file Standard atomic cap.
        let seven = [
            "src/pricing.rs",
            "src/cart.rs",
            "src/invoice.rs",
            "src/receipt.rs",
            "src/unrelated.rs",
            "src/lib.rs",
            "src/extra.rs",
        ];
        let err = planner
            .validate_atomic_declaration(
                &plan(&seven, &all, "format_price"),
                StrengthTier::Standard,
            )
            .unwrap_err();
        assert!(
            err.contains("over the 6-file atomic cap"),
            "over cap: {err}"
        );
        // Weak tier ceiling is lower (4 files).
        let five = [
            "src/pricing.rs",
            "src/cart.rs",
            "src/invoice.rs",
            "src/receipt.rs",
            "src/unrelated.rs",
        ];
        let err = planner
            .validate_atomic_declaration(&plan(&five, &five, "format_price"), StrengthTier::Weak)
            .unwrap_err();
        assert!(
            err.contains("over the 4-file atomic cap"),
            "weak cap: {err}"
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn atomic_unjustified_declaration_gets_denial_reprompt() {
        // ADR-098 through the Boss loop: an unjustified
        // declaration is rejected with the sanctioned next
        // move; the corrected ordinary plan is accepted.
        let (root, targets) = atomic_fixture("atomic-denial");
        let bad_files = ["src/pricing.rs", "src/cart.rs", "src/unrelated.rs"];
        let bad_targets: Vec<(String, String)> =
            vec![targets[0].clone(), targets[1].clone(), targets[4].clone()];
        let bad = atomic_plan_json(&bad_targets, &bad_files);
        let good = boss_plan_json(&[
            (targets[0].0.as_str(), targets[0].1.as_str()),
            (targets[1].0.as_str(), targets[1].1.as_str()),
        ]);
        let (port, server, bodies) =
            run_fake_router_capturing(vec![(200, chat_body(&bad)), (200, chat_body(&good))]);
        let (mut planner, events) = repair_planner(&root, port);
        planner
            .config
            .role_models
            .insert("boss".to_string(), "boss-model".to_string());
        planner
            .boss_plan(&Session::new())
            .expect("corrected plan parses");
        server.join().expect("fake Router thread");
        assert!(planner.plan_atomic.is_none());
        let rejected: Vec<String> = events
            .borrow()
            .iter()
            .filter_map(|k| match k {
                AgentEventKind::EnvelopeRejected { field, detail, .. } if field == "atomic" => {
                    Some(detail.clone())
                }
                _ => None,
            })
            .collect();
        assert_eq!(rejected.len(), 1, "one atomic rejection: {rejected:?}");
        assert!(rejected[0].contains("unrelated"), "{}", rejected[0]);
        let bodies = bodies.lock().unwrap();
        assert_eq!(bodies.len(), 2, "one denial re-prompt");
        assert!(
            user_prompt_of(&bodies[1]).contains("Your previous reply was rejected"),
            "denial hint rides the re-prompt"
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn atomic_partial_edit_proceeds_to_remainder_without_gate() {
        // ADR-098 end to end: the coder patches definition +
        // one caller; the engine proceeds straight to the
        // declared remainder (no verification of the partial
        // state, no debug loop), then the gate judges the
        // full set.
        let (root, targets) = atomic_fixture("atomic-partial");
        let atomic_files = [
            "src/pricing.rs",
            "src/cart.rs",
            "src/invoice.rs",
            "src/receipt.rs",
        ];
        let boss = atomic_plan_json(&targets[..4], &atomic_files);
        let first = anchor_patch_reply(&[
            (
                "src/pricing.rs",
                "pub fn format_price(cents: i64) -> String {",
                "pub fn format_price(cents: i64, currency: &str) -> String {",
            ),
            (
                "src/pricing.rs",
                "format!(\"{}.{:02}\", cents / 100, cents % 100)",
                "format!(\"{}{}.{:02}\", currency, cents / 100, cents % 100)",
            ),
            (
                "src/cart.rs",
                "format_price(1250)",
                "format_price(1250, \"EUR \")",
            ),
        ]);
        let second = anchor_patch_reply(&[
            (
                "src/invoice.rs",
                "format_price(3000)",
                "format_price(3000, \"EUR \")",
            ),
            (
                "src/receipt.rs",
                "format_price(4250)",
                "format_price(4250, \"EUR \")",
            ),
        ]);
        let (port, server, bodies) = run_fake_router_capturing(vec![
            (200, chat_body(&boss)),
            (200, chat_body(&first)),
            (200, chat_body(&second)),
            (200, chat_body(REVIEW_ACCEPT)),
        ]);
        let (mut planner, events) = repair_planner(&root, port);
        planner
            .config
            .role_models
            .insert("boss".to_string(), "boss-model".to_string());
        planner.config.language = LanguageLens::Rust;
        let mut engine = crate::engine::Engine::new(&root);
        let mut session = Session::new();
        engine
            .run(&mut session, &mut planner)
            .expect("atomic run finishes ok");
        server.join().expect("fake Router thread");
        let bodies = bodies.lock().unwrap();
        assert_eq!(
            bodies.len(),
            4,
            "boss, code, remainder code, review — no gate/debug between slices"
        );
        let remainder_prompt = user_prompt_of(&bodies[2]);
        assert!(
            remainder_prompt.contains("ATOMIC STEP")
                && remainder_prompt.contains("Still pending: src/invoice.rs, src/receipt.rs"),
            "remainder prompt names pending sites: {remainder_prompt}"
        );
        assert!(
            atomic_events(&events)
                .iter()
                .any(|(_, p, _)| p == "remainder_pending"),
            "remainder event: {:?}",
            atomic_events(&events)
        );
        assert!(
            std::fs::read_to_string(root.join("src/receipt.rs"))
                .unwrap()
                .contains("format_price(4250, \"EUR \")"),
            "every site landed"
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn atomic_done_over_remainder_is_refused() {
        // ADR-098: done:true over a pending remainder never
        // reaches the gate as completion; the remainder is
        // prompted instead.
        let (root, targets) = atomic_fixture("atomic-done-refused");
        let atomic_files = [
            "src/pricing.rs",
            "src/cart.rs",
            "src/invoice.rs",
            "src/receipt.rs",
        ];
        let boss = atomic_plan_json(&targets[..4], &atomic_files);
        let all = anchor_patch_reply(&[
            (
                "src/pricing.rs",
                "pub fn format_price(cents: i64) -> String {",
                "pub fn format_price(cents: i64, currency: &str) -> String {",
            ),
            (
                "src/cart.rs",
                "format_price(1250)",
                "format_price(1250, \"EUR \")",
            ),
            (
                "src/invoice.rs",
                "format_price(3000)",
                "format_price(3000, \"EUR \")",
            ),
            (
                "src/receipt.rs",
                "format_price(4250)",
                "format_price(4250, \"EUR \")",
            ),
        ]);
        let (port, server, bodies) = run_fake_router_capturing(vec![
            (200, chat_body(&boss)),
            (200, chat_body(r#"{"done":true}"#)),
            (200, chat_body(&all)),
            (200, chat_body(REVIEW_ACCEPT)),
        ]);
        let (mut planner, events) = repair_planner(&root, port);
        planner
            .config
            .role_models
            .insert("boss".to_string(), "boss-model".to_string());
        planner.config.language = LanguageLens::Rust;
        let mut engine = crate::engine::Engine::new(&root);
        let mut session = Session::new();
        engine
            .run(&mut session, &mut planner)
            .expect("run finishes after the remainder lands");
        server.join().expect("fake Router thread");
        assert_eq!(bodies.lock().unwrap().len(), 4);
        assert!(
            atomic_events(&events)
                .iter()
                .any(|(_, p, d)| p == "remainder_pending" && d.contains("done:true refused")),
            "done refusal event: {:?}",
            atomic_events(&events)
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn atomic_remainder_verification_failure_is_expected_progress() {
        // ADR-098: a verification failure while a remainder
        // is pending clears diagnostics, counts nothing, and
        // targets the remainder — not a debug round.
        let (root, targets) = atomic_fixture("atomic-expected");
        let atomic_files = [
            "src/pricing.rs",
            "src/cart.rs",
            "src/invoice.rs",
            "src/receipt.rs",
        ];
        let boss = atomic_plan_json(&targets[..4], &atomic_files);
        let (port, server, _bodies) = run_fake_router_capturing(vec![(200, chat_body(&boss))]);
        let (mut planner, events) = repair_planner(&root, port);
        planner
            .config
            .role_models
            .insert("boss".to_string(), "boss-model".to_string());
        planner.boss_plan(&Session::new()).expect("atomic plan");
        server.join().expect("fake Router thread");
        // Simulate definition+one caller landed.
        if let Some(atomic) = &mut planner.plan_atomic {
            atomic.patched_files.insert(PathBuf::from("src/pricing.rs"));
            atomic.patched_files.insert(PathBuf::from("src/cart.rs"));
        }
        fail_verification(&mut planner, "error: this function takes 2 arguments");
        assert!(planner.last_failure_detail.is_none(), "diagnostics cleared");
        assert!(
            planner.failed_verifications.is_empty(),
            "expected progress counts no failure"
        );
        let mut files: Vec<String> = planner
            .plan_targets
            .iter()
            .map(|t| display_rel_path(&t.file))
            .collect();
        files.sort();
        assert_eq!(files, vec!["src/invoice.rs", "src/receipt.rs"]);
        assert!(
            atomic_events(&events)
                .iter()
                .any(|(_, p, d)| p == "remainder_pending" && d.contains("expected progress")),
            "event: {:?}",
            atomic_events(&events)
        );
        // Full set attempted: the gate failure counts against
        // every declared file, so the atomic debug round
        // offers rewrite for any site, not just the last
        // patched one.
        if let Some(atomic) = &mut planner.plan_atomic {
            for file in atomic_files {
                atomic.patched_files.insert(PathBuf::from(file));
            }
        }
        fail_verification(&mut planner, "error: mismatched types");
        for file in atomic_files {
            assert_eq!(
                planner.failed_verifications.get(&PathBuf::from(file)),
                Some(&1),
                "{file} counts the full-set gate failure"
            );
        }
        assert!(
            planner
                .rewrite_candidates()
                .contains(&PathBuf::from("src/cart.rs")),
            "debug round offers rewrite for every atomic site"
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn atomic_gate_failure_debug_round_then_rollback() {
        // ADR-098: full set attempted, gate fails → one debug
        // round over the whole set; gate fails again → every
        // file rolls back to the pre-step snapshot and the
        // Boss replans with the evidence (and may not
        // re-declare the same symbol atomic).
        let (root, targets) = atomic_fixture("atomic-rollback");
        let originals: Vec<(String, String)> = targets[..4]
            .iter()
            .map(|(f, _)| (f.clone(), std::fs::read_to_string(root.join(f)).unwrap()))
            .collect();
        let atomic_files = [
            "src/pricing.rs",
            "src/cart.rs",
            "src/invoice.rs",
            "src/receipt.rs",
        ];
        let boss = atomic_plan_json(&targets[..4], &atomic_files);
        // Invoice site left on the old signature: gate fails.
        let first = anchor_patch_reply(&[
            (
                "src/pricing.rs",
                "pub fn format_price(cents: i64) -> String {",
                "pub fn format_price(cents: i64, currency: &str) -> String {",
            ),
            (
                "src/cart.rs",
                "format_price(1250)",
                "format_price(1250, \"EUR \")",
            ),
            (
                "src/receipt.rs",
                "format_price(4250)",
                "format_price(4250, \"EUR \")",
            ),
            // Touches invoice (so the full set was attempted)
            // without fixing the call.
            ("src/invoice.rs", "format_price(3000)", "format_price(3000)"),
        ]);
        // Debug round makes it differently wrong: type error.
        let debug = anchor_patch_reply(&[(
            "src/invoice.rs",
            "format_price(3000)",
            "format_price(3000, 42)",
        )]);
        let (port, server, bodies) = run_fake_router_capturing(vec![
            (200, chat_body(&boss)),
            (200, chat_body(&first)),
            (200, chat_body(&debug)),
            (200, chat_body(r#"{"done":true}"#)),
            (200, chat_body(REVIEW_ACCEPT)),
        ]);
        let (mut planner, events) = repair_planner(&root, port);
        planner
            .config
            .role_models
            .insert("boss".to_string(), "boss-model".to_string());
        planner.config.language = LanguageLens::Rust;
        let mut engine = crate::engine::Engine::new(&root);
        let mut session = Session::new();
        engine
            .run(&mut session, &mut planner)
            .expect("restored workspace passes the gate");
        server.join().expect("fake Router thread");
        for (file, original) in &originals {
            assert_eq!(
                &std::fs::read_to_string(root.join(file)).unwrap(),
                original,
                "{file} rolled back to the pre-step snapshot"
            );
        }
        let phases: Vec<String> = atomic_events(&events)
            .into_iter()
            .map(|(_, p, _)| p)
            .collect();
        assert!(
            phases.contains(&"debug_round".to_string())
                && phases.contains(&"rolled_back".to_string()),
            "phases: {phases:?}"
        );
        let bodies = bodies.lock().unwrap();
        assert_eq!(bodies.len(), 5, "boss, code, debug, boss replan, review");
        assert!(
            user_prompt_of(&bodies[3]).contains("ATOMIC STEP ROLLED BACK"),
            "replan carries the rollback evidence"
        );
        assert!(
            planner.atomic_rollbacks.contains("format_price"),
            "symbol cannot be re-declared atomic this task"
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn boss_plan_caps_follow_the_code_tier() {
        // ADR-081: the same ten-target plan slices to 3/1 for a
        // Weak coder, 6/2 Standard (the ADR-035 shape above), and
        // executes whole under Strong's 12/4. The Boss prompt
        // states the cap it plans inside, per tier.
        for (tier, kept, files, sliced) in [
            (StrengthTier::Weak, 3, 1, true),
            (StrengthTier::Standard, 6, 2, true),
            (StrengthTier::Strong, 10, 3, false),
        ] {
            let (root, hashes) = slice_fixture(&format!("boss-tier-{}", tier.as_str()));
            let plan = ten_target_plan(&hashes);
            let big = boss_plan_json(
                &plan
                    .iter()
                    .map(|(f, h)| (f.as_str(), h.as_str()))
                    .collect::<Vec<_>>(),
            );
            let (port, server, bodies) = run_fake_router_capturing(vec![(200, chat_body(&big))]);
            let mut planner = gate_planner(&root, port);
            planner
                .config
                .role_tier_overrides
                .insert("code".to_string(), tier);
            let session = Session::new();
            planner.boss_plan(&session).expect("boss plan parses");
            server.join().expect("fake Router thread");
            assert_eq!(planner.plan_targets.len(), kept, "{tier} kept targets");
            let mut kept_files: Vec<&PathBuf> =
                planner.plan_targets.iter().map(|t| &t.file).collect();
            kept_files.sort();
            kept_files.dedup();
            assert_eq!(kept_files.len(), files, "{tier} kept files");
            assert_eq!(planner.boss_done, !sliced, "{tier} sliced={sliced}");
            let bodies = bodies.lock().unwrap();
            let (max_targets, max_files) = tier.step_caps();
            assert!(
                bodies[0].contains(&format!(
                    "at most {max_targets} targets across at most {max_files} file(s)"
                )),
                "{tier} boss prompt must state its cap: {}",
                bodies[0]
            );
            assert!(
                bodies[0].contains(&format!("coder tier: {tier}")),
                "{tier} boss prompt must name the tier"
            );
            let _ = std::fs::remove_dir_all(&root);
        }
    }

    #[test]
    fn role_tier_derives_from_signals_and_pin_beats_derivation() {
        // ADR-081 resolution order: pin > derived signals > id
        // figure > Standard. No signals and no figure is Standard
        // (today), an assignment hint alone sizes the role before
        // its first call.
        let root = temp_root("role-tier");
        let mut config = LivePlannerConfig::default_for(&root);
        config
            .role_models
            .insert("code".to_string(), "qwen3-1.7b".to_string());
        config
            .role_models
            .insert("debug".to_string(), "some-model".to_string());
        config
            .role_model_hints
            .insert("boss".to_string(), "big-model".to_string());
        config.model_signals.insert(
            "big-model".to_string(),
            ModelSignals {
                class: Some("flagship".to_string()),
                context_window: Some(131_072),
                ticket_size: None,
                effort_levels: None,
                ..ModelSignals::default()
            },
        );
        let mut planner = LiveRouterPlanner::with_config(config);
        assert_eq!(planner.role_tier("code"), StrengthTier::Weak);
        assert_eq!(planner.role_tier("debug"), StrengthTier::Standard);
        assert_eq!(planner.role_tier("boss"), StrengthTier::Strong);
        assert_eq!(planner.role_tier("chat"), StrengthTier::Standard);
        planner
            .config
            .role_tier_overrides
            .insert("code".to_string(), StrengthTier::Strong);
        assert_eq!(planner.role_tier("code"), StrengthTier::Strong);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn coder_system_prompt_bytes_by_tier() {
        // ADR-081 measured weight: Weak and Standard are today's
        // prompt byte-identical; Strong is strictly lighter for
        // code/debug and unchanged for every other role. Absence
        // of any profile data is Standard, byte-identical to an
        // explicit Standard pin.
        let root = temp_root("tier-prompt-bytes");
        let mut config = LivePlannerConfig::default_for(&root);
        config.language = LanguageLens::Rust;
        let mut planner = LiveRouterPlanner::with_config(config);
        for role in ["code", "debug"] {
            let absence = planner.system_prompt(role);
            planner
                .config
                .role_tier_overrides
                .insert(role.to_string(), StrengthTier::Standard);
            assert_eq!(planner.system_prompt(role), absence, "{role} absence");
            planner
                .config
                .role_tier_overrides
                .insert(role.to_string(), StrengthTier::Weak);
            assert_eq!(planner.system_prompt(role), absence, "{role} weak");
            planner
                .config
                .role_tier_overrides
                .insert(role.to_string(), StrengthTier::Strong);
            let strong = planner.system_prompt(role);
            assert!(
                strong.len() < absence.len(),
                "{role} strong {} !< standard {}",
                strong.len(),
                absence.len()
            );
            planner.config.role_tier_overrides.remove(role);
        }
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn boss_plan_repairs_malformed_plan_json_and_plan_executes() {
        // ADR-058: a malformed Boss plan reply gets the same one
        // JSON-repair re-prompt code/debug already had, instead of
        // killing the run. The repaired plan then executes through
        // the unchanged validation/slicing below the seam.
        let (root, hashes) = slice_fixture("boss-repair-ok");
        let valid = boss_plan_json(&[
            ("src/a.rs", hashes[0][0].as_str()),
            ("src/b.rs", hashes[1][0].as_str()),
        ]);
        // The targets array never closes — the same missing-bracket
        // shape the code repair tests use.
        let malformed = valid.replace("],\"verify\"", "},\"verify\"");
        assert_ne!(malformed, valid);
        assert!(parse_envelope_reply(EnvelopeKind::CodePatch, &malformed)
            .into_value()
            .is_none());
        assert!(parse_envelope_reply(EnvelopeKind::CodePatch, &valid)
            .into_value()
            .is_some());
        let (port, server, bodies) =
            run_fake_router_capturing(vec![(200, chat_body(&malformed)), (200, chat_body(&valid))]);
        let (mut planner, events) = review_planner(&root, port);
        // ADR-050: a pending still-missing section rides this
        // planning round; a repaired reply that parses consumes it
        // exactly as a first-try reply does.
        planner.pending_completion_missing = vec!["src/main.rs CLI".to_string()];
        let session = Session::new();
        planner
            .boss_plan(&session)
            .expect("the repaired plan parses");
        server.join().expect("fake Router thread");
        // The repaired plan executed: targets, done flag and the
        // planned verification all landed.
        assert_eq!(
            target_pairs(&planner.plan_targets),
            vec![
                ("src/a.rs".to_string(), hashes[0][0].clone()),
                ("src/b.rs".to_string(), hashes[1][0].clone()),
            ]
        );
        assert!(
            planner.boss_done,
            "a whole repaired plan marks the Boss done"
        );
        assert_eq!(
            planner.config.verification_command.as_deref(),
            Some("cargo check --all-targets")
        );
        assert!(
            planner.pending_completion_missing.is_empty(),
            "a parsed repaired reply consumes the still-missing section"
        );
        // Exactly two completions: the plan call and the one repair.
        let bodies = bodies.lock().expect("request recorder");
        assert_eq!(bodies.len(), 2, "bodies: {bodies:?}");
        // ADR-054: the repair prompt repeats the full plan prompt
        // above its FOLLOW-UP section — TASK, still-missing items,
        // inventory and plan rules included — then carries the raw
        // reply and asks for the corrected JSON in the plan schema.
        let repair_prompt = user_prompt_of(&bodies[1]);
        for needle in [
            "TASK\n",
            "Add a greet function.",
            "COMPLETION REVIEW — still missing:",
            "src/main.rs CLI",
            "WORKSPACE FILES",
            "identify the files and exact blocks",
            "FOLLOW-UP",
            "corrected",
            BOSS_PLAN_SCHEMA,
            malformed.as_str(),
        ] {
            assert!(
                repair_prompt.contains(needle),
                "repair prompt must contain {needle:?}: {repair_prompt}"
            );
        }
        assert!(
            repair_prompt.find("TASK\n").unwrap() < repair_prompt.find("FOLLOW-UP").unwrap(),
            "the original plan prompt sits above the follow-up: {repair_prompt}"
        );
        let repairs = json_repair_events(&events);
        assert_eq!(repairs.len(), 1, "events: {:?}", events.borrow());
        assert_eq!(repairs[0].0, "boss");
        assert_eq!(repairs[0].1, 1);
        assert!(repairs[0].2, "the repair succeeded: {repairs:?}");
        assert!(
            repairs[0].3.contains("unbalanced"),
            "detail: {}",
            repairs[0].3
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn boss_plan_aborts_when_the_repair_also_fails() {
        // ADR-058: the repair is exactly one re-prompt. A repair
        // reply that still does not parse aborts with the same
        // honest shape an unparseable plan always died with —
        // `boss returned no parseable JSON: …` — now carrying the
        // repair reply's first line.
        let (root, hashes) = slice_fixture("boss-repair-fail");
        let valid = boss_plan_json(&[("src/a.rs", hashes[0][0].as_str())]);
        let malformed = valid.replace("],\"verify\"", "},\"verify\"");
        assert!(parse_envelope_reply(EnvelopeKind::CodePatch, &malformed)
            .into_value()
            .is_none());
        let still_malformed = "still not json";
        let (port, server, bodies) = run_fake_router_capturing(vec![
            (200, chat_body(&malformed)),
            (200, chat_body(still_malformed)),
        ]);
        let (mut planner, events) = review_planner(&root, port);
        // ADR-050: the still-missing section is consumed only once
        // a reply parses, so a failed repair leaves it pending.
        planner.pending_completion_missing = vec!["src/main.rs CLI".to_string()];
        let session = Session::new();
        match planner.boss_plan(&session) {
            Err(EngineError::UnparseableOutput(msg)) => {
                assert_eq!(
                    msg,
                    format!("boss returned no parseable JSON: {still_malformed}")
                );
            }
            other => panic!("expected UnparseableOutput(no parseable JSON), got {other:?}"),
        }
        server.join().expect("fake Router thread");
        // Bounded: exactly two completions — the plan call and the
        // one repair, never a third attempt.
        let bodies = bodies.lock().expect("request recorder");
        assert_eq!(bodies.len(), 2, "bodies: {bodies:?}");
        assert!(
            planner.plan_targets.is_empty(),
            "no plan may execute from an unparseable reply"
        );
        assert_eq!(
            planner.pending_completion_missing,
            vec!["src/main.rs CLI".to_string()],
            "a failed repair must not consume the still-missing section"
        );
        let repairs = json_repair_events(&events);
        assert_eq!(repairs.len(), 1, "events: {:?}", events.borrow());
        assert_eq!(repairs[0].0, "boss");
        assert_eq!(repairs[0].1, 1);
        assert!(!repairs[0].2, "the repair failed: {repairs:?}");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn boss_plan_valid_first_try_needs_no_repair() {
        // ADR-058: wiring `boss_plan` through `complete_json` must
        // not tax the healthy path — a valid first reply is one
        // completion and no `JsonRepair` event.
        let (root, hashes) = slice_fixture("boss-repair-none");
        let valid = boss_plan_json(&[("src/a.rs", hashes[0][0].as_str())]);
        let (port, server, bodies) = run_fake_router_capturing(vec![(200, chat_body(&valid))]);
        let (mut planner, events) = review_planner(&root, port);
        let session = Session::new();
        planner.boss_plan(&session).expect("boss plan parses");
        server.join().expect("fake Router thread");
        let bodies = bodies.lock().expect("request recorder");
        assert_eq!(bodies.len(), 1, "bodies: {bodies:?}");
        assert_eq!(
            target_pairs(&planner.plan_targets),
            vec![("src/a.rs".to_string(), hashes[0][0].clone())]
        );
        assert!(
            json_repair_events(&events).is_empty(),
            "no repair event for a valid plan: {:?}",
            events.borrow()
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn sliced_plan_replans_after_the_slice_drains() {
        // ADR-035, proved at the run-loop level: after a sliced
        // plan's Code step reports done, the next `next_action` call
        // asks the Boss again instead of finishing `Done` — the
        // remainder is planned on the next round, not dropped with the
        // first slice. The Code role says done both rounds (no patches
        // to apply); the point is the second Boss call, which the
        // request bodies prove.
        let (root, hashes) = slice_fixture("boss-replan-loop");
        let plan = ten_target_plan(&hashes);
        let big = boss_plan_json(
            &plan
                .iter()
                .map(|(f, h)| (f.as_str(), h.as_str()))
                .collect::<Vec<_>>(),
        );
        let remainder = boss_plan_json(
            &plan[6..]
                .iter()
                .map(|(f, h)| (f.as_str(), h.as_str()))
                .collect::<Vec<_>>(),
        );
        let code_done = r#"{"done":true}"#;
        let (port, server, bodies) = run_fake_router_capturing(vec![
            (200, chat_body(&big)),
            (200, chat_body(code_done)),
            (200, chat_body(&remainder)),
            (200, chat_body(code_done)),
            // ADR-050: the accepting completion review before Done.
            (200, chat_body(REVIEW_ACCEPT)),
        ]);
        let mut planner = gate_planner(&root, port);
        let session = Session::new();
        let first = planner.next_action(&session).expect("first action");
        assert!(
            matches!(&first, Action::Verify { command } if command == "cargo check --all-targets"),
            "first action must be the canonical verify, got {first:?}"
        );
        let second = planner.next_action(&session).expect("second action");
        assert!(
            matches!(&second, Action::Verify { command } if command == "cargo test"),
            // ADR-039: the test gate runs after the check, so the
            // second action is the test verify, not Done.
            "second action must be the canonical test verify, got {second:?}"
        );
        let third = planner.next_action(&session).expect("third action");
        assert!(
            matches!(third, Action::Done),
            "third action must be Done, got {third:?}"
        );
        server.join().expect("fake Router thread");
        let bodies = bodies.lock().expect("request recorder");
        assert_eq!(bodies.len(), 5, "bodies: {bodies:?}");
        assert_eq!(
            bodies
                .iter()
                .filter(|b| b.contains("identify the files and exact blocks"))
                .count(),
            2,
            "the Boss must be asked twice: {bodies:?}"
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    /// A planner for the completion-review tests (ADR-050):
    /// boss/code/debug all mapped so no assignment fetch is
    /// attempted, pointed at the fake Router, events recorded.
    fn review_planner(
        root: &Path,
        port: u16,
    ) -> (
        LiveRouterPlanner,
        std::rc::Rc<std::cell::RefCell<Vec<AgentEventKind>>>,
    ) {
        let (mut planner, events) = repair_planner(root, port);
        planner
            .config
            .role_models
            .insert("boss".to_string(), "boss-model".to_string());
        (planner, events)
    }

    fn completion_review_events(
        events: &std::rc::Rc<std::cell::RefCell<Vec<AgentEventKind>>>,
    ) -> Vec<(u32, bool, u32, String)> {
        events
            .borrow()
            .iter()
            .filter_map(|k| match k {
                AgentEventKind::CompletionReview {
                    attempt,
                    complete,
                    missing_count,
                    detail,
                } => Some((*attempt, *complete, *missing_count, detail.clone())),
                _ => None,
            })
            .collect()
    }

    #[test]
    fn completion_review_rejects_stub_task_and_run_finishes_the_remainder() {
        // The expense-cli incident (run-01f861d9ca5fb7df,
        // 2026-12-16), replayed: the TASK demands a CLI in five
        // files, model/store are built, main.rs is still the 1-line
        // stub and report.rs a stub fn, the code role says done,
        // and the gate (check + test) passes — before ADR-050 this
        // finished `ok`. Now the Boss completion review must reject
        // naming the stubs, the missing items must reach the next
        // boss_plan, the remainder must be patched, the gate must
        // re-run on the new file state, and only an accepting
        // review may finish the run.
        let root = temp_root("review-expense");
        std::fs::write(
            root.join("Cargo.toml"),
            "[package]\nname = \"expense\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
        )
        .unwrap();
        std::fs::create_dir_all(root.join("src")).unwrap();
        std::fs::write(
            root.join("src/lib.rs"),
            "pub mod model;\npub mod report;\npub mod store;\n",
        )
        .unwrap();
        std::fs::write(
            root.join("src/model.rs"),
            "pub struct Expense {\n    pub category: String,\n    pub cents: i64,\n}\n",
        )
        .unwrap();
        std::fs::write(
            root.join("src/store.rs"),
            "pub fn load() -> Vec<String> {\n    Vec::new()\n}\n",
        )
        .unwrap();
        let main_stub = "fn main() {}\n";
        let report_stub = "pub fn report() {}\n";
        std::fs::write(root.join("src/main.rs"), main_stub).unwrap();
        std::fs::write(root.join("src/report.rs"), report_stub).unwrap();
        std::fs::write(
            root.join(".ai/active_task.md"),
            "Build the expense CLI with add, list, total and remove commands and \
             per-category totals. Files: src/main.rs, src/model.rs, src/store.rs, \
             src/report.rs, src/lib.rs. Verify with cargo test.",
        )
        .unwrap();
        let short = |content: &str| {
            let block = segment_blocks(content).first().cloned().unwrap();
            format!("{:04X}", (block.hash >> 48) as u16)
        };
        let main_replacement = "fn main() {\n    let args: Vec<String> = std::env::args().collect();\n    match args.get(1).map(String::as_str) {\n        Some(\"add\") | Some(\"list\") | Some(\"total\") | Some(\"remove\") => println!(\"ok\"),\n        _ => println!(\"usage: add|list|total|remove\"),\n    }\n}";
        let report_replacement =
            "pub fn category_totals() -> Vec<(String, i64)> {\n    Vec::new()\n}";
        let code_remainder = format!(
            "{{\"patches\":[{{\"file\":\"src/main.rs\",\"target_hash\":\"{}\",\"replacement\":{}}},{{\"file\":\"src/report.rs\",\"target_hash\":\"{}\",\"replacement\":{}}}],\"done\":false,\"abort\":null}}",
            short(main_stub),
            serde_json::to_string(main_replacement).unwrap(),
            short(report_stub),
            serde_json::to_string(report_replacement).unwrap(),
        );
        let boss_first = r#"{"files":["src/model.rs","src/store.rs"],"verify":"cargo check --all-targets","done":false}"#;
        let code_done = r#"{"done":true}"#;
        let review_reject = r#"{"complete":false,"missing":["src/main.rs is still the 1-line stub: no add/list/total/remove CLI","src/report.rs is still a stub: no per-category totals"]}"#;
        let boss_second = r#"{"files":["src/main.rs","src/report.rs"],"verify":"cargo check --all-targets","done":false}"#;
        let (port, server, bodies) = run_fake_router_capturing(vec![
            (200, chat_body(boss_first)),
            (200, chat_body(code_done)),
            (200, chat_body(review_reject)),
            (200, chat_body(boss_second)),
            (200, chat_body(&code_remainder)),
            (200, chat_body(REVIEW_ACCEPT)),
        ]);
        let (mut planner, events) = review_planner(&root, port);
        let mut engine = crate::engine::Engine::new(&root);
        let mut session = Session::new();
        let records = engine
            .run(&mut session, &mut planner)
            .expect("the run finishes the remainder and ends ok");
        server.join().expect("fake Router thread");
        let bodies = bodies.lock().expect("request recorder");
        assert_eq!(bodies.len(), 6, "bodies: {bodies:?}");
        // The review saw the TASK, the stub sizes, and the gate
        // results — and was told the gate does not prove completion.
        let review_prompt = user_prompt_of(&bodies[2]);
        assert!(
            review_prompt.contains("COMPLETION REVIEW"),
            "review prompt: {review_prompt}"
        );
        assert!(
            review_prompt.contains("per-category totals"),
            "review prompt must carry the TASK: {review_prompt}"
        );
        assert!(
            review_prompt.contains("src/main.rs — 13 bytes, 1 lines"),
            "inventory must expose the main stub: {review_prompt}"
        );
        assert!(
            review_prompt.contains("src/report.rs — 19 bytes, 1 lines"),
            "inventory must expose the report stub: {review_prompt}"
        );
        assert!(
            review_prompt.contains("canonical check `cargo check --all-targets`: passed"),
            "review prompt must carry verification results: {review_prompt}"
        );
        assert!(
            review_prompt.contains("canonical test `cargo test`: passed"),
            "review prompt must carry verification results: {review_prompt}"
        );
        // The initial plan already carried the workspace inventory
        // (ADR-052): the Boss sees the stub sizes before it plans,
        // not only after a review rejection.
        let initial_plan_prompt = user_prompt_of(&bodies[0]);
        assert!(
            initial_plan_prompt.contains("WORKSPACE FILES"),
            "initial plan prompt: {initial_plan_prompt}"
        );
        assert!(
            initial_plan_prompt.contains("src/main.rs — 13 bytes, 1 lines"),
            "initial plan inventory must expose the main stub: {initial_plan_prompt}"
        );
        assert!(
            initial_plan_prompt.contains("src/report.rs — 19 bytes, 1 lines"),
            "initial plan inventory must expose the report stub: {initial_plan_prompt}"
        );
        // The missing items reached the next planning round...
        let replan_prompt = user_prompt_of(&bodies[3]);
        assert!(
            replan_prompt.contains("COMPLETION REVIEW — still missing:"),
            "replan prompt: {replan_prompt}"
        );
        assert!(
            replan_prompt.contains("no add/list/total/remove CLI"),
            "replan prompt must name the missing CLI: {replan_prompt}"
        );
        assert!(
            replan_prompt.contains("no per-category totals"),
            "replan prompt must name the missing totals: {replan_prompt}"
        );
        // ...together with the inventory (ADR-052), so the re-plan
        // can see model.rs is already real code while main.rs and
        // report.rs are the stubs — live, without it, the Boss kept
        // planning the complete file and the segment died.
        assert!(
            replan_prompt.contains("WORKSPACE FILES"),
            "replan prompt: {replan_prompt}"
        );
        assert!(
            replan_prompt.contains("src/model.rs — 69 bytes, 4 lines"),
            "replan inventory must show model.rs complete: {replan_prompt}"
        );
        assert!(
            replan_prompt.contains("src/main.rs — 13 bytes, 1 lines"),
            "replan inventory must expose the main stub: {replan_prompt}"
        );
        assert!(
            replan_prompt.contains("src/report.rs — 19 bytes, 1 lines"),
            "replan inventory must expose the report stub: {replan_prompt}"
        );
        // ...but not the code prompt: the TASK section the code role
        // renders is unmutated by review output.
        let code_prompt = user_prompt_of(&bodies[4]);
        assert!(
            !code_prompt.contains("still missing"),
            "code prompt must not carry the review section: {code_prompt}"
        );
        assert!(
            !code_prompt.contains("WORKSPACE FILES"),
            "code prompt must not carry the plan inventory: {code_prompt}"
        );
        // The step sequence pins the post-review gate re-run: check
        // and test pass, the review rejects, patches land, and
        // check and test must pass again before Done.
        let steps: Vec<(String, bool)> = records
            .iter()
            .map(|r| (r.action.clone(), r.verified))
            .collect();
        assert_eq!(
            steps,
            vec![
                ("verify `cargo check --all-targets`".to_string(), true),
                ("verify `cargo test`".to_string(), true),
                ("patch src/main.rs".to_string(), true),
                ("patch src/report.rs".to_string(), true),
                ("verify `cargo check --all-targets`".to_string(), true),
                ("verify `cargo test`".to_string(), true),
                ("done".to_string(), true),
            ],
            "steps: {steps:?}"
        );
        let reviews = completion_review_events(&events);
        assert_eq!(reviews.len(), 2, "events: {:?}", events.borrow());
        assert_eq!((reviews[0].0, reviews[0].1, reviews[0].2), (1, false, 2));
        assert!(
            reviews[0].3.contains("src/main.rs"),
            "detail: {}",
            reviews[0].3
        );
        assert_eq!((reviews[1].0, reviews[1].1, reviews[1].2), (2, true, 0));
        assert!(
            std::fs::read_to_string(root.join("src/main.rs"))
                .unwrap()
                .contains("remove"),
            "main.rs must carry the CLI after the remainder round"
        );
        assert!(
            std::fs::read_to_string(root.join("src/report.rs"))
                .unwrap()
                .contains("category_totals"),
            "report.rs must carry the totals after the remainder round"
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn completion_review_accepts_first_time_with_exactly_one_review_call() {
        // The ordinary ok path pays exactly one extra Boss call:
        // plan, done, gate, one accepting review, Done.
        let root = cargo_project_root("review-accept", ADD_ONLY_LIB);
        let boss = r#"{"files":["src/lib.rs"],"verify":"cargo check --all-targets","done":false}"#;
        let (port, server, bodies) = run_fake_router_capturing(vec![
            (200, chat_body(boss)),
            (200, chat_body(r#"{"done":true}"#)),
            (200, chat_body(REVIEW_ACCEPT)),
        ]);
        let (mut planner, events) = review_planner(&root, port);
        let mut engine = crate::engine::Engine::new(&root);
        let mut session = Session::new();
        let records = engine
            .run(&mut session, &mut planner)
            .expect("the accepting review finishes ok");
        server.join().expect("fake Router thread");
        let bodies = bodies.lock().expect("request recorder");
        assert_eq!(bodies.len(), 3, "bodies: {bodies:?}");
        assert_eq!(
            bodies
                .iter()
                .filter(|b| user_prompt_of(b).contains("COMPLETION REVIEW — judge"))
                .count(),
            1,
            "exactly one review call: {bodies:?}"
        );
        let reviews = completion_review_events(&events);
        assert_eq!(reviews.len(), 1, "events: {:?}", events.borrow());
        assert_eq!((reviews[0].0, reviews[0].1, reviews[0].2), (1, true, 0));
        assert!(
            records.iter().any(|r| r.action == "done" && r.verified),
            "records: {records:?}"
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn completion_review_symbol_index_and_expanded_round_fix_invisibility_rejection() {
        // Wave-10 live eval `add-todo-remove`: the work was done
        // and the check passed, but the review rejected three
        // times because the 12-line head truncated after `add`
        // and the `remove` implementation/test below the fold
        // were invisible (ADR-059 heads). Now the whole-file
        // symbol index names `remove` in the first review, and a
        // rejection on the still-truncated head earns one
        // expanded targeted review (signatures + tail) before it
        // counts — here the expanded round accepts and the run
        // finishes ok with no re-plan.
        let mut lib = String::from(
            "pub struct TodoList {\n    items: Vec<String>,\n}\n\nimpl TodoList {\n    pub fn new() -> Self {\n        Self { items: Vec::new() }\n    }\n\n    pub fn add(&mut self, item: String) {\n        self.items.push(item);\n    }\n",
        );
        for i in 0..20 {
            lib.push_str(&format!(
                "\n    pub fn filler_{i}(&self) -> usize {{\n        self.items.len() + {i}\n    }}\n"
            ));
        }
        lib.push_str(
            "\n    pub fn remove(&mut self, index: usize) -> Option<String> {\n        if index < self.items.len() {\n            Some(self.items.remove(index))\n        } else {\n            None\n        }\n    }\n}\n\n#[cfg(test)]\nmod tests {\n    use super::*;\n\n    #[test]\n    fn remove_removes_the_item() {\n        let mut list = TodoList::new();\n        list.add(\"one\".to_string());\n        assert_eq!(list.remove(0).as_deref(), Some(\"one\"));\n    }\n}\n",
        );
        let root = cargo_project_root("review-remove-visible", &lib);
        std::fs::write(
            root.join(".ai/active_task.md"),
            "Add a remove method to TodoList in src/lib.rs, with a test.",
        )
        .unwrap();
        let boss = r#"{"files":["src/lib.rs"],"verify":"cargo check --all-targets","done":false}"#;
        let reject = r#"{"complete":false,"missing":["remove implementation is not visible"]}"#;
        let (port, server, bodies) = run_fake_router_capturing(vec![
            (200, chat_body(boss)),
            (200, chat_body(r#"{"done":true}"#)),
            (200, chat_body(reject)),
            (200, chat_body(REVIEW_ACCEPT)),
        ]);
        let (mut planner, events) = review_planner(&root, port);
        let mut engine = crate::engine::Engine::new(&root);
        let mut session = Session::new();
        let records = engine
            .run(&mut session, &mut planner)
            .expect("the expanded review accepts and the run finishes ok");
        server.join().expect("fake Router thread");
        let bodies = bodies.lock().expect("request recorder");
        assert_eq!(bodies.len(), 4, "bodies: {bodies:?}");
        let first_review = user_prompt_of(&bodies[2]);
        assert!(
            first_review.contains("symbols (whole file):") && first_review.contains("fn remove@"),
            "first review must name remove in the symbol index: {first_review}"
        );
        assert!(
            first_review.contains("never reject solely because evidence was cut"),
            "first review must carry the invisibility rule: {first_review}"
        );
        let expanded_review = user_prompt_of(&bodies[3]);
        assert!(
            expanded_review.contains("symbols (whole file, signatures):")
                && expanded_review.contains("pub fn remove(&mut self, index: usize)"),
            "expanded review must show the remove signature: {expanded_review}"
        );
        assert!(
            expanded_review.contains("[tail lines]")
                && expanded_review.contains("remove_removes_the_item"),
            "expanded review must show the tail test: {expanded_review}"
        );
        let reviews = completion_review_events(&events);
        assert_eq!(reviews.len(), 2, "events: {:?}", events.borrow());
        assert_eq!((reviews[0].0, reviews[0].1), (1, false));
        assert_eq!((reviews[1].0, reviews[1].1), (2, true));
        assert!(
            records.iter().any(|r| r.action == "done" && r.verified),
            "records: {records:?}"
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn completion_review_third_rejection_aborts_naming_still_missing() {
        // The bound: two rejections send the run back to planning;
        // the third aborts honestly naming the still-missing items
        // instead of looping (resumable — the checkpoint exists).
        // Each rejection here is on a truncated head, so each first
        // earns its one expanded targeted review (ADR-090) — six
        // review calls, still three counted rejections.
        let root = cargo_project_root("review-bound", ADD_ONLY_LIB);
        let boss = r#"{"files":["src/lib.rs"],"verify":"cargo check --all-targets","done":false}"#;
        let code_done = r#"{"done":true}"#;
        let reject = r#"{"complete":false,"missing":["the greet function is still missing"]}"#;
        let (port, server, bodies) = run_fake_router_capturing(vec![
            (200, chat_body(boss)),
            (200, chat_body(code_done)),
            (200, chat_body(reject)),
            (200, chat_body(reject)),
            (200, chat_body(boss)),
            (200, chat_body(code_done)),
            (200, chat_body(reject)),
            (200, chat_body(reject)),
            (200, chat_body(boss)),
            (200, chat_body(code_done)),
            (200, chat_body(reject)),
            (200, chat_body(reject)),
        ]);
        let (mut planner, events) = review_planner(&root, port);
        let mut engine = crate::engine::Engine::new(&root);
        let mut session = Session::new();
        match engine.run(&mut session, &mut planner) {
            Err(e @ EngineError::ReviewRejected(_)) => {
                // ADR-061: typed review rejection, same message.
                assert_eq!(e.stop_reason(), (StopReason::ReviewRejected, None));
                let msg = match &e {
                    EngineError::ReviewRejected(msg) => msg.clone(),
                    _ => unreachable!(),
                };
                assert!(
                    msg.contains("completion review still incomplete after 3 rejections"),
                    "message: {msg}"
                );
                assert!(
                    msg.contains("the greet function is still missing"),
                    "the abort must name what is still missing: {msg}"
                );
                assert!(msg.contains("resume to continue"), "message: {msg}");
            }
            other => panic!("expected the bounded review rejection, got {other:?}"),
        }
        server.join().expect("fake Router thread");
        let bodies = bodies.lock().expect("request recorder");
        assert_eq!(bodies.len(), 12, "bodies: {bodies:?}");
        let reviews = completion_review_events(&events);
        assert_eq!(reviews.len(), 6, "events: {:?}", events.borrow());
        assert!(
            reviews
                .iter()
                .enumerate()
                .all(|(i, r)| r.0 == (i as u32) + 1 && !r.1 && r.2 == 1),
            "reviews: {reviews:?}"
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn completion_review_skips_external_boss_chat_and_offline() {
        // External Boss: the calling agent judges completion, so no
        // review call is placed — the gate still runs, then Done.
        // The fake Router scripts zero responses: any call at all
        // would fail the run instead of finishing it.
        let root = temp_root("review-skip-external");
        let (port, server, bodies) = run_fake_router_capturing(vec![]);
        let (mut planner, events) = repair_planner(&root, port);
        planner
            .config
            .role_models
            .insert("boss".to_string(), "external".to_string());
        planner.boss_done = true;
        let session = Session::new();
        assert!(matches!(
            planner.next_terminal_action(&session),
            Ok(Action::Verify { .. })
        ));
        assert!(matches!(
            planner.next_terminal_action(&session),
            Ok(Action::Verify { .. })
        ));
        assert!(matches!(
            planner.next_terminal_action(&session),
            Ok(Action::Done)
        ));
        server.join().expect("fake Router thread");
        assert_eq!(bodies.lock().expect("request recorder").len(), 0);
        assert!(completion_review_events(&events).is_empty());
        let _ = std::fs::remove_dir_all(&root);

        // Offline mock: no live Boss, no review, Done after the gate.
        let root = temp_root("review-skip-offline");
        let (port, server, bodies) = run_fake_router_capturing(vec![]);
        let (mut planner, events) = review_planner(&root, port);
        planner.config.offline_mock = true;
        planner.boss_done = true;
        let session = Session::new();
        assert!(matches!(
            planner.next_terminal_action(&session),
            Ok(Action::Verify { .. })
        ));
        assert!(matches!(
            planner.next_terminal_action(&session),
            Ok(Action::Verify { .. })
        ));
        assert!(matches!(
            planner.next_terminal_action(&session),
            Ok(Action::Done)
        ));
        server.join().expect("fake Router thread");
        assert_eq!(bodies.lock().expect("request recorder").len(), 0);
        assert!(completion_review_events(&events).is_empty());
        let _ = std::fs::remove_dir_all(&root);

        // Chat mode: read-only, one chat answer, Done, no review.
        let root = temp_root("review-skip-chat");
        let (port, server, bodies) =
            run_fake_router_capturing(vec![(200, chat_body("Here is the plan."))]);
        let (mut planner, events) = review_planner(&root, port);
        planner.config.mode = ExecutionMode::Chat;
        planner
            .config
            .role_models
            .insert("chat".to_string(), "chat-model".to_string());
        planner.config.task_prompt = Some("How should this be structured?".to_string());
        let session = Session::new();
        assert!(matches!(planner.next_action(&session), Ok(Action::Done)));
        server.join().expect("fake Router thread");
        let bodies = bodies.lock().expect("request recorder");
        assert_eq!(bodies.len(), 1, "bodies: {bodies:?}");
        assert!(
            !user_prompt_of(&bodies[0]).contains("COMPLETION REVIEW"),
            "chat must not be reviewed: {}",
            bodies[0]
        );
        assert!(completion_review_events(&events).is_empty());
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn completion_review_unparseable_reply_counts_as_rejection() {
        // A review reply that stays unparseable after JSON repair
        // is a rejecting review, never a silent accept: the run
        // goes back to planning with the unparseable item, and a
        // later accepting review finishes it.
        let root = cargo_project_root("review-unparseable", ADD_ONLY_LIB);
        let boss = r#"{"files":["src/lib.rs"],"verify":"cargo check --all-targets","done":false}"#;
        let code_done = r#"{"done":true}"#;
        let (port, server, bodies) = run_fake_router_capturing(vec![
            (200, chat_body(boss)),
            (200, chat_body(code_done)),
            (200, chat_body("I think it looks done")),
            (200, chat_body("still not json")),
            (200, chat_body(boss)),
            (200, chat_body(code_done)),
            (200, chat_body(REVIEW_ACCEPT)),
        ]);
        let (mut planner, events) = review_planner(&root, port);
        let mut engine = crate::engine::Engine::new(&root);
        let mut session = Session::new();
        engine
            .run(&mut session, &mut planner)
            .expect("the later accepting review finishes ok");
        server.join().expect("fake Router thread");
        let bodies = bodies.lock().expect("request recorder");
        assert_eq!(bodies.len(), 7, "bodies: {bodies:?}");
        // The repair re-prompt is the fourth call; the replan after
        // the rejecting review carries the unparseable item.
        assert!(
            user_prompt_of(&bodies[3]).contains("corrected"),
            "fourth call is the JSON repair: {}",
            bodies[3]
        );
        assert!(
            user_prompt_of(&bodies[4]).contains("completion review reply was not parseable"),
            "replan must carry the unparseable item: {}",
            bodies[4]
        );
        let reviews = completion_review_events(&events);
        assert_eq!(reviews.len(), 2, "events: {:?}", events.borrow());
        assert_eq!((reviews[0].0, reviews[0].1, reviews[0].2), (1, false, 1));
        assert!(
            reviews[0].3.contains("not parseable"),
            "detail: {}",
            reviews[0].3
        );
        assert_eq!((reviews[1].0, reviews[1].1, reviews[1].2), (2, true, 0));
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn completion_review_call_failure_aborts_naming_the_review() {
        // The review call itself failing (here: HTTP 500 on the
        // call and its one transparent retry, no fallback chain)
        // must not silently accept Done: the run aborts naming the
        // review failure, resumable like any transport failure.
        let root = cargo_project_root("review-transport", ADD_ONLY_LIB);
        let boss = r#"{"files":["src/lib.rs"],"verify":"cargo check --all-targets","done":false}"#;
        let (port, server, bodies) = run_fake_router_capturing(vec![
            (200, chat_body(boss)),
            (200, chat_body(r#"{"done":true}"#)),
            (
                500,
                r#"{"error":{"message":"upstream exploded"}}"#.to_string(),
            ),
            (
                500,
                r#"{"error":{"message":"upstream exploded"}}"#.to_string(),
            ),
        ]);
        let (mut planner, events) = review_planner(&root, port);
        let mut engine = crate::engine::Engine::new(&root);
        let mut session = Session::new();
        match engine.run(&mut session, &mut planner) {
            Err(e @ EngineError::UpstreamUnavailable(_)) => {
                // ADR-061: the review wording rides on the typed
                // upstream variant, so the stop reason stays
                // `upstream_unavailable` (and auto-resume-eligible).
                assert_eq!(e.stop_reason(), (StopReason::UpstreamUnavailable, None));
                let msg = e.to_string();
                assert!(
                    msg.contains("completion review failed"),
                    "the abort must name the review failure: {msg}"
                );
                assert!(msg.contains("HTTP 500"), "message: {msg}");
            }
            other => panic!("expected the review-failure upstream error, got {other:?}"),
        }
        server.join().expect("fake Router thread");
        assert_eq!(bodies.lock().expect("request recorder").len(), 4);
        let reviews = completion_review_events(&events);
        assert_eq!(reviews.len(), 1, "events: {:?}", events.borrow());
        assert_eq!((reviews[0].0, reviews[0].1, reviews[0].2), (1, false, 0));
        assert!(reviews[0].3.contains("failed"), "detail: {}", reviews[0].3);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn interpret_completion_review_is_fail_closed() {
        let parse = |text: &str| {
            interpret_completion_review(
                &parse_envelope_reply(EnvelopeKind::CompletionReview, text)
                    .into_value()
                    .unwrap(),
            )
        };
        assert_eq!(parse(r#"{"complete":true,"missing":[]}"#), (true, vec![]));
        assert_eq!(parse(r#"{"complete":true}"#), (true, vec![]));
        // Contradictory: the missing list wins over complete:true.
        assert_eq!(
            parse(r#"{"complete":true,"missing":["x is missing"]}"#),
            (false, vec!["x is missing".to_string()])
        );
        // Incomplete with nothing named still rejects, generically.
        let (complete, missing) = parse(r#"{"complete":false,"missing":[]}"#);
        assert!(!complete && missing.len() == 1, "missing: {missing:?}");
        // Wrong shapes are unparseable, never an accept.
        for text in [
            r#"{"done":true}"#,
            r#"{"complete":"yes","missing":[]}"#,
            r#"{"complete":false,"missing":"everything"}"#,
        ] {
            let (complete, missing) = parse(text);
            assert!(!complete, "{text} must not accept");
            assert_eq!(
                missing,
                vec!["completion review reply was not parseable".to_string()],
                "{text}"
            );
        }
        // The caps are the design; a silent change must fail here.
        assert_eq!(MAX_COMPLETION_REVIEW_REJECTIONS, 2);
        assert_eq!(MAX_COMPLETION_MISSING_ITEMS, 20);
        assert_eq!(MAX_INVENTORY_FILES, 200);
    }

    #[test]
    fn boss_inventory_diet_ranks_relevant_and_hubs_under_cap() {
        // ADR-104: over the byte cap the Lean inventory ranks
        // task-relevant and hub files first, states the omitted
        // count, and never exceeds the cap; under the cap it is
        // the old listing byte-for-byte (no capped note).
        let root = temp_root("inventory-diet");
        std::fs::create_dir_all(root.join("src")).unwrap();
        std::fs::write(
            root.join("src/hub.rs"),
            "pub fn normalize_key(value: &str) -> String {\n    value.to_lowercase()\n}\n",
        )
        .unwrap();
        std::fs::write(
            root.join("src/eval.rs"),
            "pub fn list_fixtures() -> Vec<String> {\n    Vec::new()\n}\n",
        )
        .unwrap();
        for n in 0..120 {
            std::fs::write(
                root.join(format!("src/mod_{n:03}.rs")),
                format!(
                    "pub fn worker_{n}(value: &str) -> String {{\n    crate::hub::normalize_key(value)\n}}\n"
                ),
            )
            .unwrap();
        }
        std::fs::write(root.join("src/lib.rs"), "pub mod hub;\npub mod eval;\n").unwrap();
        let mut planner = LiveRouterPlanner::with_config(LivePlannerConfig {
            task_prompt: Some("Add an eval --list flag with a test".to_string()),
            ..LivePlannerConfig::default_for(&root)
        });
        planner.ensure_repomap();
        let session = Session::new();
        let inventory = planner.workspace_inventory(&session, InventoryEvidence::Lean);
        assert!(
            inventory.len() <= MAX_BOSS_INVENTORY_BYTES,
            "{} bytes over cap",
            inventory.len()
        );
        assert!(inventory.contains("src/eval.rs"), "{inventory}");
        assert!(inventory.contains("src/hub.rs"), "{inventory}");
        assert!(
            inventory.contains("inventory capped at 4096 bytes"),
            "{inventory}"
        );
        assert!(inventory.contains("omitted"), "{inventory}");
        // Relevant/hub files come before the module tail.
        let eval_at = inventory.find("src/eval.rs").unwrap();
        let mod_at = inventory.find("src/mod_").unwrap_or(usize::MAX);
        assert!(eval_at < mod_at, "{inventory}");
        // Review inventory is not dieted: no capped note.
        let review = planner.workspace_inventory(&session, InventoryEvidence::Review);
        assert!(!review.contains("inventory capped"), "{review}");
        let _ = std::fs::remove_dir_all(&root);

        // Small workspace: unchanged listing, no note.
        let (root, _short, _valid) = patch_lib_root("inventory-diet-small");
        let planner = LiveRouterPlanner::with_config(LivePlannerConfig::default_for(&root));
        let session = Session::new();
        let inventory = planner.workspace_inventory(&session, InventoryEvidence::Lean);
        assert!(!inventory.contains("inventory capped"), "{inventory}");
        assert!(inventory.contains("src/lib.rs"), "{inventory}");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn workspace_inventory_lists_sizes_and_excludes_secrets_and_trees() {
        // The lean inventory is paths with byte/line counts only
        // and the headed one (ADR-059) adds capped first lines for
        // listed files: touched files first, task-named files
        // included, and secret-looking paths plus
        // target/.ai/node_modules never listed in either form —
        // so no denylisted path or head ever reaches a prompt.
        let root = temp_root("review-inventory");
        std::fs::create_dir_all(root.join("src")).unwrap();
        std::fs::write(root.join("src/main.rs"), "fn main() {}\n").unwrap();
        std::fs::write(root.join("src/lib.rs"), "pub mod store;\n").unwrap();
        std::fs::write(root.join("src/store.rs"), "pub fn load() {}\n").unwrap();
        std::fs::write(root.join(".env"), "SECRET=hunter2\n").unwrap();
        std::fs::write(root.join("credentials.json"), "{}\n").unwrap();
        std::fs::create_dir_all(root.join("target/debug")).unwrap();
        std::fs::write(root.join("target/debug/build.rs"), "fn main() {}\n").unwrap();
        std::fs::write(root.join(".ai/active_task.md"), "secret task\n").unwrap();
        std::fs::create_dir_all(root.join("node_modules/pkg")).unwrap();
        std::fs::write(root.join("node_modules/pkg/index.js"), "x\n").unwrap();
        let mut config = LivePlannerConfig::default_for(&root);
        config.task_prompt = Some("Build the CLI in src/main.rs".to_string());
        let planner = LiveRouterPlanner::with_config(config);
        let mut session = Session::new();
        session.push(NodeKind::Patch {
            path: "src/store.rs".to_string(),
            summary: "patched".to_string(),
        });
        session.commit().unwrap();
        let inventory = planner.workspace_inventory(&session, InventoryEvidence::Lean);
        assert!(
            inventory.lines().next().unwrap().contains("src/store.rs"),
            "touched files list first: {inventory}"
        );
        assert!(
            inventory.contains("src/main.rs — 13 bytes, 1 lines"),
            "inventory: {inventory}"
        );
        assert!(inventory.contains("src/lib.rs"), "inventory: {inventory}");
        assert!(
            !inventory.contains(INVENTORY_HEAD_PREFIX),
            "lean inventory must carry no heads: {inventory}"
        );
        let headed = planner.workspace_inventory(&session, InventoryEvidence::Review);
        assert!(
            headed.contains("    | fn main() {}"),
            "headed inventory must show the listed stub's head: {headed}"
        );
        for banned in [
            ".env",
            "credentials",
            "target/",
            ".ai/",
            "node_modules",
            "hunter2",
        ] {
            assert!(
                !inventory.contains(banned),
                "inventory must not contain {banned}: {inventory}"
            );
            assert!(
                !headed.contains(banned),
                "headed inventory must not contain {banned}: {headed}"
            );
        }
        assert_eq!(
            task_named_files("Build the CLI in src/main.rs and .env", &root),
            vec![PathBuf::from("src/main.rs")]
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn boss_plan_prompt_carries_workspace_inventory() {
        // ADR-052: every boss_plan call — the initial plan here —
        // carries the WORKSPACE FILES inventory, so the Boss plans
        // against file state instead of the TASK's file order: a
        // stub shows its 1-line size, a complete file its real
        // size, secret-looking paths never appear, and an
        // over-cap workspace states the truncation.
        let root = temp_root("boss-plan-inventory");
        std::fs::create_dir_all(root.join("src")).unwrap();
        let model = "pub struct Expense {\n    pub category: String,\n    pub cents: i64,\n}\n";
        std::fs::write(root.join("src/model.rs"), model).unwrap();
        std::fs::write(root.join("src/main.rs"), "fn main() {}\n").unwrap();
        std::fs::write(root.join(".env"), "SECRET=hunter2\n").unwrap();
        std::fs::write(root.join("credentials.json"), "{}\n").unwrap();
        for i in 0..205 {
            std::fs::write(
                root.join("src").join(format!("filler{i:03}.rs")),
                "pub fn filler() {}\n",
            )
            .unwrap();
        }
        std::fs::write(
            root.join(".ai/active_task.md"),
            "Build the expense CLI: src/model.rs holds the Expense struct, \
             src/main.rs is the CLI.",
        )
        .unwrap();
        let (port, server, bodies) =
            run_fake_router_capturing(vec![(200, chat_body(r#"{"done":true}"#))]);
        let mut planner = gate_planner(&root, port);
        // ADR-053: a recorded abort thought must not reach the
        // planner either — the plan prompt is a write prompt.
        let mut session = Session::new();
        session.push(NodeKind::Thought {
            text: "abort: No TASK specification was provided".into(),
        });
        session.commit().unwrap();
        planner.boss_plan(&session).expect("boss plan parses");
        server.join().expect("fake Router thread");
        let bodies = bodies.lock().expect("request recorder");
        assert_eq!(bodies.len(), 1, "bodies: {bodies:?}");
        let prompt = user_prompt_of(&bodies[0]);
        assert!(prompt.contains("WORKSPACE FILES"), "plan prompt: {prompt}");
        assert!(
            prompt.contains("src/main.rs — 13 bytes, 1 lines"),
            "inventory must expose the stub size: {prompt}"
        );
        assert!(
            prompt.contains(&format!("src/model.rs — {} bytes, 4 lines", model.len())),
            "inventory must show the complete file's real size: {prompt}"
        );
        for banned in [".env", "credentials", "hunter2"] {
            assert!(
                !prompt.contains(banned),
                "plan prompt must not contain {banned}: {prompt}"
            );
        }
        assert!(
            prompt.contains("[inventory capped at 4096 bytes: showing"),
            "over-cap inventory must state the cap and omitted count (ADR-104): {prompt}"
        );
        assert!(
            prompt.contains("Plan steps only for work the WORKSPACE FILES inventory shows is missing or stub-sized"),
            "plan prompt must carry the inventory rule: {prompt}"
        );
        assert!(
            !prompt.contains("[thought]: abort:"),
            "plan prompt must not re-show a recorded abort (ADR-053): {prompt}"
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    /// Save one finished run record as `finalize_run` writes it
    /// (ADR-061), for the ADR-067 experience tests.
    fn save_finished_record(
        root: &Path,
        run_id: &str,
        task: &str,
        stop_reason: StopReason,
        finished_at_ms: u64,
    ) {
        use crate::agent_runs::{save_record, RunRecord, RunStatus};
        let mut record = RunRecord::new(run_id, task, "code");
        record.status = match stop_reason {
            StopReason::Complete => RunStatus::Ok,
            StopReason::RefusalExhausted => RunStatus::Refused,
            _ => RunStatus::Error,
        };
        record.finished_at_ms = Some(finished_at_ms);
        record.stop_reason = Some(stop_reason);
        record.patches = 2;
        record.verifications = 3;
        save_record(root, &record).unwrap();
    }

    #[test]
    fn boss_plan_prompt_carries_run_experience_from_prior_runs() {
        // ADR-067: prior refusal-exhausted and review-rejected runs
        // in this workspace reach the Boss plan prompt as a bounded
        // EXPERIENCE section with both lessons, between the TASK and
        // the WORKSPACE FILES inventory; the current run's own
        // record is not history.
        let root = temp_root("boss-plan-experience");
        std::fs::create_dir_all(root.join("src")).unwrap();
        std::fs::write(root.join("src/main.rs"), "fn main() {}\n").unwrap();
        std::fs::write(
            root.join(".ai/active_task.md"),
            "Build the expense CLI in src/main.rs.",
        )
        .unwrap();
        save_finished_record(
            &root,
            "run-refusal",
            "Build the expense CLI",
            StopReason::RefusalExhausted,
            1_000,
        );
        save_finished_record(
            &root,
            "run-review",
            "Add the report module",
            StopReason::ReviewRejected,
            2_000,
        );
        // The current run, finished in a previous segment: excluded.
        save_finished_record(
            &root,
            "run-current",
            "Build the expense CLI in src/main.rs.",
            StopReason::BudgetExhausted,
            3_000,
        );
        let (port, server, bodies) =
            run_fake_router_capturing(vec![(200, chat_body(r#"{"done":true}"#))]);
        let mut planner = gate_planner(&root, port).with_run_id("run-current");
        planner
            .boss_plan(&Session::new())
            .expect("boss plan parses");
        server.join().expect("fake Router thread");
        let bodies = bodies.lock().expect("request recorder");
        assert_eq!(bodies.len(), 1, "bodies: {bodies:?}");
        let prompt = user_prompt_of(&bodies[0]);
        let experience_at = prompt
            .find("EXPERIENCE — previous runs in this workspace")
            .expect("experience section present");
        let inventory_at = prompt.find("WORKSPACE FILES").expect("inventory");
        assert!(
            experience_at < inventory_at,
            "experience before inventory: {prompt}"
        );
        assert!(
            prompt.contains("refusal_exhausted")
                && prompt.contains("every model refused claiming missing context"),
            "refusal lesson: {prompt}"
        );
        assert!(
            prompt.contains("review_rejected")
                && prompt.contains("review caught incomplete or stub work"),
            "review lesson: {prompt}"
        );
        assert!(
            !prompt.contains("budget_exhausted"),
            "current run excluded: {prompt}"
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn boss_plan_prompt_is_byte_identical_without_prior_runs() {
        // ADR-067: with no finished prior runs the section is skipped
        // entirely — the prompt is byte-identical to a workspace with
        // no run records at all, even when the current run's own
        // record (and a stale interrupted one) are on disk.
        let mut prompts = Vec::new();
        for tag in ["boss-plan-no-experience-a", "boss-plan-no-experience-b"] {
            let root = temp_root(tag);
            std::fs::create_dir_all(root.join("src")).unwrap();
            std::fs::write(root.join("src/main.rs"), "fn main() {}\n").unwrap();
            std::fs::write(
                root.join(".ai/active_task.md"),
                "Build the expense CLI in src/main.rs.",
            )
            .unwrap();
            if tag.ends_with("-b") {
                // Current run finished in a previous segment, plus a
                // stale running record: neither is prior history.
                save_finished_record(
                    &root,
                    "run-current",
                    "Build the expense CLI in src/main.rs.",
                    StopReason::Complete,
                    1_000,
                );
                let mut stale = crate::agent_runs::RunRecord::new("run-stale", "Died", "code");
                stale.last_heartbeat_ms = 0;
                crate::agent_runs::save_record(&root, &stale).unwrap();
            }
            let (port, server, bodies) =
                run_fake_router_capturing(vec![(200, chat_body(r#"{"done":true}"#))]);
            let mut planner = gate_planner(&root, port).with_run_id("run-current");
            planner
                .boss_plan(&Session::new())
                .expect("boss plan parses");
            server.join().expect("fake Router thread");
            let bodies = bodies.lock().expect("request recorder");
            prompts.push(user_prompt_of(&bodies[0]));
            let _ = std::fs::remove_dir_all(&root);
        }
        assert_eq!(prompts.len(), 2);
        assert!(
            !prompts[1].contains("EXPERIENCE — previous runs"),
            "no section without prior runs: {}",
            prompts[1]
        );
        assert_eq!(
            prompts[0], prompts[1],
            "prompt must be byte-identical with no prior finished runs"
        );
    }

    #[test]
    fn completion_review_prompt_shows_file_heads_plan_prompt_stays_lean() {
        // ADR-059: the review inventory carries each listed file's
        // head, so a stub padded to a plausible size is visible as
        // a stub; the Boss-plan inventory stays lean (no heads),
        // and denylisted files appear in neither prompt — no path,
        // no head.
        let root = temp_root("review-heads");
        std::fs::create_dir_all(root.join("src")).unwrap();
        let mut stub = String::from("// TODO: placeholder, the CLI is not implemented yet\n");
        for _ in 0..40 {
            stub.push_str("// filler comment line to pad the stub to a plausible size\n");
        }
        stub.push_str("fn main() {}\n");
        std::fs::write(root.join("src/main.rs"), &stub).unwrap();
        std::fs::write(
            root.join("src/model.rs"),
            "pub struct HeadEvidenceExpense {\n    pub category: String,\n    pub cents: i64,\n}\n",
        )
        .unwrap();
        std::fs::write(root.join(".env"), "SECRET=headsecretmarker\n").unwrap();
        std::fs::write(
            root.join("credentials.json"),
            "{\"token\":\"headsecretmarker\"}\n",
        )
        .unwrap();
        std::fs::write(
            root.join(".ai/active_task.md"),
            "Build the expense CLI in src/main.rs using src/model.rs.",
        )
        .unwrap();
        let (port, server, bodies) =
            run_fake_router_capturing(vec![(200, chat_body(r#"{"done":true}"#))]);
        let mut planner = gate_planner(&root, port);
        let session = Session::new();
        planner.boss_plan(&session).expect("boss plan parses");
        server.join().expect("fake Router thread");
        let bodies = bodies.lock().expect("request recorder");
        assert_eq!(bodies.len(), 1, "bodies: {bodies:?}");
        let plan_prompt = user_prompt_of(&bodies[0]);
        let review_prompt = planner.completion_review_prompt(&session, false);
        // The reviewer sees the placeholder head and the real
        // file's head, and is told to judge on them.
        assert!(
            review_prompt.contains("    | // TODO: placeholder"),
            "review prompt must show the stub head: {review_prompt}"
        );
        assert!(
            review_prompt.contains("    | pub struct HeadEvidenceExpense"),
            "review prompt must show the real file's head: {review_prompt}"
        );
        assert!(
            review_prompt.contains("placeholder/stub head"),
            "review prompt must carry the head rule: {review_prompt}"
        );
        assert!(
            review_prompt.contains("even if its byte/line counts look plausible"),
            "review prompt must carry the head rule: {review_prompt}"
        );
        // The plan prompt is lean: sizes, but no head content and
        // no head prefix lines. (The struct's *name* may appear in
        // the repository map — ADR-082 made boss_plan ensure the
        // map itself; a name is not head content.)
        assert!(
            plan_prompt.contains("src/main.rs —"),
            "plan prompt must keep the lean inventory: {plan_prompt}"
        );
        for head_only in ["TODO: placeholder", INVENTORY_HEAD_PREFIX] {
            assert!(
                !plan_prompt.contains(head_only),
                "plan prompt must not carry heads ({head_only}): {plan_prompt}"
            );
        }
        // Denylisted files are absent entirely from both prompts.
        for banned in [".env", "credentials", "headsecretmarker"] {
            assert!(
                !review_prompt.contains(banned),
                "review prompt must not contain {banned}: {review_prompt}"
            );
            assert!(
                !plan_prompt.contains(banned),
                "plan prompt must not contain {banned}: {plan_prompt}"
            );
        }
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn workspace_inventory_heads_respect_per_file_and_total_caps() {
        // ADR-059 caps: 12 lines and 1 KiB rendered per file (a
        // minified one-line file truncates with the marker, never
        // blows the prompt), 8 KiB of heads across the inventory
        // (later heads omitted, the note says so, and the headed
        // inventory stays within the stated bound over the lean
        // one). Binary-looking and empty files get marker lines.
        assert_eq!(MAX_INVENTORY_HEAD_LINES, 12);
        assert_eq!(MAX_INVENTORY_HEAD_BYTES, 1024);
        assert_eq!(MAX_INVENTORY_HEADS_TOTAL_BYTES, 8192);
        let root = temp_root("review-head-caps");
        std::fs::create_dir_all(root.join("src")).unwrap();
        std::fs::write(
            root.join("src/minified.rs"),
            format!("pub const DATA: &str = \"{}\";\n", "q".repeat(5000)),
        )
        .unwrap();
        let many: String = (1..=30).map(|i| format!("// head line {i:02}\n")).collect();
        std::fs::write(root.join("src/many.rs"), many).unwrap();
        std::fs::write(
            root.join("src/blob.rs"),
            b"pub fn blob() {}\x00binarysecretmarker\n",
        )
        .unwrap();
        std::fs::write(root.join("src/empty.rs"), "").unwrap();
        let mut config = LivePlannerConfig::default_for(&root);
        config.task_prompt = Some("Build the thing.".to_string());
        let planner = LiveRouterPlanner::with_config(config);
        let session = Session::new();
        let lean = planner.workspace_inventory(&session, InventoryEvidence::Lean);
        let headed = planner.workspace_inventory(&session, InventoryEvidence::Review);
        assert!(
            headed.len() - lean.len() <= MAX_INVENTORY_HEADS_TOTAL_BYTES,
            "headed inventory exceeds the stated bound: {} over lean",
            headed.len() - lean.len()
        );
        assert!(
            headed.contains(INVENTORY_HEAD_TRUNCATED_MARKER),
            "over-cap heads must be marked truncated: {headed}"
        );
        let shown_q = headed.matches('q').count();
        assert!(
            (900..=MAX_INVENTORY_HEAD_BYTES).contains(&shown_q),
            "minified head must fill but not exceed the per-file cap: {shown_q} q bytes"
        );
        assert!(
            headed.contains("    | // head line 12"),
            "head must show the twelfth line: {headed}"
        );
        assert!(
            !headed.contains("head line 13"),
            "head must stop at twelve lines: {headed}"
        );
        assert!(
            headed.contains("(binary-looking content; head omitted)"),
            "binary-looking head must be skipped with a marker: {headed}"
        );
        assert!(
            !headed.contains("binarysecretmarker"),
            "binary content must not reach the inventory: {headed}"
        );
        assert!(
            headed.contains("(empty file)"),
            "empty file must be marked: {headed}"
        );
        let _ = std::fs::remove_dir_all(&root);

        // Total budget: forty files whose heads each fill the
        // per-file cap cannot all fit, so later heads are omitted
        // (paths still listed) and the bound still holds.
        let root = temp_root("review-head-total");
        std::fs::create_dir_all(root.join("src")).unwrap();
        for i in 0..40 {
            let content: String = (0..12)
                .map(|_| format!("// headmarker{i:02} {}\n", "y".repeat(70)))
                .collect();
            std::fs::write(root.join("src").join(format!("f{i:02}.rs")), content).unwrap();
        }
        let mut config = LivePlannerConfig::default_for(&root);
        config.task_prompt = Some("Build the thing.".to_string());
        let planner = LiveRouterPlanner::with_config(config);
        let session = Session::new();
        let lean = planner.workspace_inventory(&session, InventoryEvidence::Lean);
        let headed = planner.workspace_inventory(&session, InventoryEvidence::Review);
        assert!(
            headed.len() - lean.len() <= MAX_INVENTORY_HEADS_TOTAL_BYTES,
            "headed inventory exceeds the stated bound: {} over lean",
            headed.len() - lean.len()
        );
        assert!(
            headed.contains("[file heads omitted for "),
            "omitted heads must be stated: {headed}"
        );
        assert!(
            headed.contains("headmarker00"),
            "early heads claim the budget first: {headed}"
        );
        assert!(
            headed.contains("src/f39.rs —"),
            "later files stay listed by path and size: {headed}"
        );
        assert!(
            !headed.contains("headmarker39"),
            "later heads must be omitted once the budget is spent: {headed}"
        );
        assert!(
            !lean.contains("headmarker"),
            "lean inventory must carry no head content: {lean}"
        );
        let _ = std::fs::remove_dir_all(&root);
    }
}
