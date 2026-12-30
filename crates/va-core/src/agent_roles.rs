//! Agent role map: which model (and reasoning effort) drives each planner
//! role when an external agent drives Assembly.
//!
//! The file is `.ai/agent_roles.json`, schema version 3:
//!
//! ```json
//! {
//!   "version": 3,
//!   "roles": {
//!     "boss":  { "model": "external" },
//!     "code":  { "model": "claude-sonnet-4.6", "fallbacks": ["qwen3-coder:free", "deepseek-chat"] },
//!     "debug": { "model": "deepseek-r1:free", "max_cost_micros": 500000, "max_tokens": 8192, "call_timeout_ms": 60000, "tools": { "patch": false, "verify": false } }
//!   },
//!   "limits": {
//!     "max_steps": 50,
//!     "max_cost_micros": 1000000,
//!     "run_timeout_ms": 900000,
//!     "max_depth": 1
//!   }
//! }
//! ```
//!
//! Everything is fail-closed: an unknown role key, an unknown effort, an
//! empty model id, an out-of-range limit, or an unknown top-level key is a
//! hard error, never a silent fallback. An absent file is not an error —
//! it means "no overrides; resolve as before".
//!
//! Version 1 files still read: a v1 role entry has no per-role cap and no
//! tool scope, so the run-wide cap and the role's default scope apply.
//! Version 2 adds, per role, an optional `max_cost_micros` (0 = no
//! per-role cap; the run-wide cap still applies) and an optional `tools`
//! scope (`patch` = apply file patches, `verify` = run verification /
//! shell commands; a missing key in `tools` means the role default).
//! Version 3 adds three things. First, a role's `model` may be the literal
//! `"external"`: the calling agent does that role itself (it IS the Boss,
//! or it drives that role some other way), so Assembly never calls a
//! model for it — a run step that would need that role's model fails
//! closed with `role_external`, and validation skips the role entirely.
//! Second, a role may declare an ordered `fallbacks` list: when the
//! primary model fails with a rate-limit / unreachable / 5xx-class error
//! (or a per-model 4xx shape: model-not-found 404, 413 size/TPM cap,
//! upstream-relayed 403 — ADR-199), the run tries the next model in
//! the list and only fails closed when the chain is exhausted.
//! At pre-flight a candidate this Router does not advertise is
//! dropped from the effective chain (stated, never silent) when a
//! later candidate is advertised; a role with no advertised
//! candidate refuses before spend. Router auth failures (401 and
//! the 403 token hint), scope
//! denials and cost caps never fall back. An external role cannot have fallbacks
//! (there is no model call to fail). Third, a role may declare an
//! optional `max_tokens` output cap for its model calls (ADR-027):
//! validated 1..=131072, it wins over the 16384 default for that role
//! only, and a per-call `--max-tokens` / `max_tokens` override wins over
//! it. Effort is untouched by this: effort says how much a model thinks,
//! max_tokens caps how much it may output in total. A role may likewise
//! declare an optional `call_timeout_ms` per-call completion timeout
//! (ADR-065): validated 10000..=600000, it wins over the 180000 ms
//! default for that role only, and a per-call `--call-timeout-ms` /
//! `call_timeout_ms` override wins over it for every role. It is an
//! additive optional field inside schema version 3 (no version bump):
//! maps written before it parse unchanged, and it is written only when
//! set. A role may likewise pin a strength `tier`
//! (`weak|standard|strong`, ADR-081) that overrides the tier derived
//! from Router-advertised signals for step sizing and harness weight;
//! same additive-optional shape, fail-closed on an unknown slug. A
//! A role may likewise declare an optional `temperature`
//! (ADR-141): a number 0..=2 with at most three decimals, stored
//! as milli-units. It wins over the per-model wire-contract
//! registry for every candidate in the role's chain; absent, the
//! registry decides (which may omit the field so the model
//! default applies). Same additive-optional shape. A role's
//! `model` (or a fallback) may also be `local:<model-id>`
//! (ADR-113): the role targets the accepted Vibe Local endpoint
//! instead of the Router, with the tier stated from the model id
//! (unknown size is Weak). The prefix is the target statement — a
//! plain id always means the Router — and a local target routes only
//! after the user accepted the local-node offer
//! (`.ai/local_node.json`); without that accept it fails closed and
//! is never sent to the Router.
//!
//! `max_cost_micros: 0` in `limits` means "no cost cap" (the historical
//! behaviour, still honoured when an operator sets it explicitly); the
//! DEFAULT is a real cap — see [`DEFAULT_MAX_COST_MICROS`]. `max_depth`
//! bounds Assembly-in-Assembly recursion (see [`AGENT_DEPTH_ENV`]).

use std::collections::BTreeMap;
use std::path::Path;

use serde_json::Value;

use crate::knowledge::Role;
use crate::local_node::{is_local_model, local_model_id, LOCAL_MODEL_PREFIX};
use crate::model_profile::StrengthTier;
use crate::modes::ReasoningEffort;
use crate::router_client::{validate_call_timeout_ms, validate_max_tokens, GatewayModel};
use crate::sandbox::SandboxMode;

/// File name (inside `.ai/`) holding the agent role map.
pub const AGENT_ROLES_FILE: &str = "agent_roles.json";
/// The schema version this build writes. Version 1 files still read
/// (they carry no per-role caps or tool scopes); version 2 files still
/// read (they carry no external roles or fallbacks).
pub const AGENT_ROLES_VERSION: u32 = 3;
/// The `model` value that marks a role as caller-supplied: the outer
/// agent does this role itself, so Assembly never calls a model for it.
/// Reserved: no real model id is exactly `external`.
pub const EXTERNAL_MODEL: &str = "external";
/// Maximum fallback models per role. A longer chain is a runaway in
/// disguise: every failed candidate costs a full completion attempt
/// (up to the 180 s planner timeout) before the next one is tried.
pub const MAX_FALLBACKS: usize = 5;

/// Environment variable carrying the Assembly nesting depth. `0` (or
/// absent) means "called directly by an outer agent"; each agent run sets
/// it to depth + 1 for its children, so a run started from inside a run
/// can be refused before it spends anything. This stops accidental
/// agent -> Assembly -> agent -> Assembly loops; it is a guardrail, not a
/// sandbox — a caller that deliberately clears the variable can evade it.
pub const AGENT_DEPTH_ENV: &str = "VIBE_ASSEMBLY_DEPTH";

/// Default step cap for an agent run (matches the engine default).
pub const DEFAULT_MAX_STEPS: u32 = 50;
/// Default run wall-clock deadline: 15 minutes. Deliberately longer than
/// the 180 s per-call planner timeout, so a multi-step run is not cut
/// short by its own deadline.
pub const DEFAULT_RUN_TIMEOUT_MS: u64 = 900_000;
/// Default recursion depth: one Assembly run per agent call chain.
pub const DEFAULT_MAX_DEPTH: u32 = 1;
/// Default run-wide spend cap: $1.00 (1,000,000 micro-dollars) per run.
/// A real, conservative cap — an agent run that only uses free Router
/// models never notices it, and a runaway paid run stops after a dollar
/// instead of an unbounded bill. An operator who wants no cap sets
/// `max_cost_micros: 0` explicitly; the default is deliberately NOT 0.
/// The owner tunes this number (ADR-024).
pub const DEFAULT_MAX_COST_MICROS: u64 = 1_000_000;
/// Default per-step transport-retry wall-clock budget (ADR-091):
/// same-model retries and fallback candidates together may wait
/// at most this long in one step. Wave 82: a first attempt with
/// untried fallbacks behind it is capped at its fair share of
/// this budget (45 s at defaults with 4 candidates) and charged
/// only when it fails, so one hung primary cannot burn the
/// whole budget before the chain runs; a successful first
/// attempt and a single-candidate first attempt stay uncharged
/// at the full per-call timeout. 180 s equals one default call
/// timeout: worst case one hanging chain waits about one budget
/// in total instead of first + retry + fallback +
/// fallback-retry (720 s, the wave-10 live-eval burn).
pub const DEFAULT_TRANSPORT_RETRY_BUDGET_MS: u64 = 180_000;
/// Bounds for an explicit `transport_retry_budget_ms` limit,
/// enforced fail-closed on read like `call_timeout_ms`.
pub const MIN_TRANSPORT_RETRY_BUDGET_MS: u64 = 10_000;
pub const MAX_TRANSPORT_RETRY_BUDGET_MS: u64 = 600_000;

/// Hard bounds for the limits, enforced on read. `max_steps` above 1000
/// is a runaway; a run deadline above one hour is a runaway; a depth
/// above 5 is a loop wearing a config file.
const MAX_STEPS_LIMIT: u32 = 1_000;
const MAX_RUN_TIMEOUT_MS: u64 = 3_600_000;
const MAX_DEPTH_LIMIT: u32 = 5;

/// What a role is allowed to do inside the engine loop (ADR-024).
/// `patch` gates applying file patches (the write); `verify` gates
/// running verification / shell commands (the only shell — and the only
/// network path beyond the Router itself — a role has). Reading the
/// repository map and asking the model are not gated: a role that cannot
/// read cannot do anything at all. There is no separate `network` bit on
/// purpose: every model call goes through the Router, which every role
/// needs, so the network-adjacent capability is the shell, gated by
/// `verify`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RoleScope {
    pub patch: bool,
    pub verify: bool,
}

impl RoleScope {
    pub const fn new(patch: bool, verify: bool) -> Self {
        Self { patch, verify }
    }

    /// The read-only scope: no writes, no shell.
    pub const fn read_only() -> Self {
        Self {
            patch: false,
            verify: false,
        }
    }

    /// The scope a role gets when its map entry says nothing about tools.
    /// Boss plans but never touches the disk or a shell; Code writes but
    /// never runs a shell; Debug writes and runs verification commands
    /// (that is its job); Judge only ever reads; Agent writes release
    /// notes but runs no shell; Chat only ever reads; Finder only ever
    /// ranks search candidates (ADR-146) — search-only by construction.
    pub fn default_for(role: &Role) -> Self {
        match role {
            Role::Boss => Self::read_only(),
            Role::Code => Self::new(true, false),
            Role::Debug => Self::new(true, true),
            Role::Judge => Self::read_only(),
            Role::Agent => Self::new(true, false),
            Role::Chat => Self::read_only(),
            Role::Finder => Self::read_only(),
        }
    }
}

/// One role's model assignment.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RoleModel {
    /// Model id, or [`EXTERNAL_MODEL`] when the caller does this role.
    pub model: String,
    pub effort: ReasoningEffort,
    /// Per-role spend cap in micro-dollars, when set. `None` means "no
    /// per-role cap" (the run-wide cap still applies); `Some(0)` also
    /// means no per-role cap.
    pub max_cost_micros: Option<u64>,
    /// Per-role tool scope override, when set. `None` means the role's
    /// default scope (see [`RoleScope::default_for`]).
    pub tools: Option<RoleScope>,
    /// Ordered fallback models, tried in order when the primary fails
    /// with a rate-limit / unreachable / 5xx-class error. Empty means
    /// "no fallback: a failed primary fails the run". Never set on an
    /// external role (there is no model call to fail).
    pub fallbacks: Vec<String>,
    /// Per-role output cap in tokens for this role's model calls, when
    /// set. `None` means the run default applies (see
    /// [`crate::router_client::DEFAULT_MAX_TOKENS`]); a per-call
    /// override wins over this value. Validated 1..=131072 on read.
    pub max_tokens: Option<u32>,
    /// Per-role per-call completion timeout in milliseconds for this
    /// role's model calls, when set (ADR-065). `None` means the run
    /// default applies (see
    /// [`crate::router_client::DEFAULT_CHAT_TIMEOUT_MS`], 180 s); a
    /// per-call override wins over this value. Validated
    /// 10000..=600000 on read. Inert on an external role (no model
    /// call is placed), exactly like `max_tokens`.
    pub call_timeout_ms: Option<u64>,
    /// Operator-pinned strength tier for this role's model
    /// (ADR-081): step sizing and harness weight follow it instead
    /// of the tier derived from Router-advertised signals. `None`
    /// means derive (and, with no signals at all, today's Standard
    /// behaviour). Written only when set, like `call_timeout_ms`.
    pub tier: Option<StrengthTier>,
    /// Operator temperature for this role's model calls, in
    /// milli-units (700 = 0.7), when set (ADR-141). Wins over
    /// the per-model wire-contract registry for every candidate
    /// in the chain; `None` means the registry decides, which
    /// may omit the field so the model default applies.
    /// Validated 0..=2000 on read. Milli-units keep the struct
    /// `Eq` and the JSON round-trip exact.
    pub temperature_milli: Option<u32>,
}

impl RoleModel {
    pub fn new(model: impl Into<String>) -> Self {
        Self {
            model: model.into(),
            effort: ReasoningEffort::Auto,
            max_cost_micros: None,
            tools: None,
            fallbacks: Vec::new(),
            max_tokens: None,
            call_timeout_ms: None,
            tier: None,
            temperature_milli: None,
        }
    }

    /// Whether this assignment is caller-supplied: the outer agent does
    /// this role, so Assembly must never call a model for it.
    pub fn is_external(&self) -> bool {
        self.model == EXTERNAL_MODEL
    }

    /// The inner model id when this assignment targets the accepted
    /// Vibe Local endpoint (`local:<model-id>`, ADR-113).
    pub fn local_model_id(&self) -> Option<&str> {
        local_model_id(&self.model)
    }

    /// Whether this assignment targets the local endpoint.
    pub fn is_local(&self) -> bool {
        self.local_model_id().is_some()
    }

    /// The effective tool scope for this assignment: the explicit override
    /// when present, else the role's default.
    pub fn scope_for(&self, role: &Role) -> RoleScope {
        // ADR-146: Finder is search-only by construction, not by
        // configuration — a `tools` override cannot widen it.
        if matches!(role, Role::Finder) {
            return RoleScope::read_only();
        }
        self.tools.unwrap_or_else(|| RoleScope::default_for(role))
    }
}

/// Spending and recursion bounds for agent runs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AgentLimits {
    pub max_steps: u32,
    /// Micro-dollars; 0 = no cap.
    pub max_cost_micros: u64,
    /// Wall-clock deadline for one run, milliseconds.
    pub run_timeout_ms: u64,
    /// Maximum `VIBE_ASSEMBLY_DEPTH` an agent run tolerates.
    pub max_depth: u32,
    /// Per-step transport-retry wall-clock budget, milliseconds
    /// (ADR-091). Additive optional limit: absent means the
    /// default; written only when non-default.
    pub transport_retry_budget_ms: u64,
    /// Gate-execution confinement (ADR-095): `limits.sandbox_mode`
    /// (`read-only|workspace-write|danger-full-access`), default
    /// workspace-write. Additive optional, written only when
    /// non-default, fail-closed on an unknown slug.
    pub sandbox_mode: SandboxMode,
    /// Graph test selection opt-out (ADR-099):
    /// `limits.test_selection` (`graph|always_full`), default
    /// graph. Additive optional, written only when
    /// `always_full`, fail-closed on an unknown slug.
    pub test_selection_always_full: bool,
    /// Pre-existing failing tests the gate must not blame on
    /// the change (ADR-109): `limits.known_failing_tests`
    /// (array of test names). A `cargo test` gate whose only
    /// failures are these names passes with the fact stated.
    /// Additive optional, written only when non-empty.
    pub known_failing_tests: Vec<String>,
    /// Gate baseline auto-detection opt-out (ADR-118):
    /// `limits.baseline` (`auto|off`), default auto. When auto
    /// and no `known_failing_tests` are declared, an agent run
    /// runs the canonical check+test gate once before its first
    /// patch and excludes the failures already present. Additive
    /// optional, written only when `off`, fail-closed on an
    /// unknown slug.
    pub baseline_off: bool,
    /// Cargo workspace packages the canonical gate may skip
    /// while they are untouched (ADR-154):
    /// `limits.gate_exclude_packages` (array of package names).
    /// A heavy member (a GUI crate and its dependency graph)
    /// otherwise makes every cold baseline/gate compile it.
    /// Exclusion is scope, not silence: a patch touching an
    /// excluded package (or any Cargo manifest) expands the
    /// terminal gate back to the whole workspace, and an
    /// unknown package name drops the exclusion entirely.
    /// Additive optional, written only when non-empty.
    pub gate_exclude_packages: Vec<String>,
}

impl Default for AgentLimits {
    fn default() -> Self {
        Self {
            max_steps: DEFAULT_MAX_STEPS,
            max_cost_micros: DEFAULT_MAX_COST_MICROS,
            run_timeout_ms: DEFAULT_RUN_TIMEOUT_MS,
            max_depth: DEFAULT_MAX_DEPTH,
            transport_retry_budget_ms: DEFAULT_TRANSPORT_RETRY_BUDGET_MS,
            sandbox_mode: SandboxMode::default(),
            test_selection_always_full: false,
            known_failing_tests: Vec::new(),
            baseline_off: false,
            gate_exclude_packages: Vec::new(),
        }
    }
}

/// The parsed role map plus limits.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct AgentRoles {
    /// Keyed by canonical role slug (`boss`, `code`, `debug`, `judge`,
    /// `agent`, `chat`).
    pub roles: BTreeMap<String, RoleModel>,
    pub limits: AgentLimits,
}

impl AgentRoles {
    pub fn model_for(&self, role: &str) -> Option<&RoleModel> {
        let parsed = Role::parse(role)?;
        self.roles.get(parsed.as_str())
    }

    /// The per-role spend cap for a role, when the map sets one.
    pub fn role_cap(&self, role: &str) -> Option<u64> {
        self.model_for(role)
            .and_then(|m| m.max_cost_micros)
            .filter(|c| *c > 0)
    }

    /// The per-role output cap for a role, when the map sets one.
    pub fn role_max_tokens(&self, role: &str) -> Option<u32> {
        self.model_for(role).and_then(|m| m.max_tokens)
    }

    /// The per-role per-call completion timeout for a role, when the
    /// map sets one (ADR-065).
    pub fn role_call_timeout_ms(&self, role: &str) -> Option<u64> {
        self.model_for(role).and_then(|m| m.call_timeout_ms)
    }

    /// The operator-pinned strength tier for a role, when the map
    /// sets one (ADR-081). Beats any derived tier.
    pub fn role_tier(&self, role: &str) -> Option<StrengthTier> {
        self.model_for(role).and_then(|m| m.tier)
    }

    /// The operator temperature for a role in milli-units, when
    /// the map sets one (ADR-141).
    pub fn role_temperature_milli(&self, role: &str) -> Option<u32> {
        self.model_for(role).and_then(|m| m.temperature_milli)
    }

    /// The effective tool scope for a role: the map's override when set,
    /// else the role's default. Unmapped roles get their default too —
    /// the scope only matters once the role acts.
    pub fn role_scope(&self, role: &str) -> RoleScope {
        match Role::parse(role) {
            Some(parsed) => self
                .roles
                .get(parsed.as_str())
                .map(|m| m.scope_for(&parsed))
                .unwrap_or_else(|| RoleScope::default_for(&parsed)),
            None => RoleScope::read_only(),
        }
    }

    /// Every role's effective tool scope, keyed by role name.
    /// Engine surfaces install this map whole: registration of a
    /// restriction in the role map and enforcement in the engine
    /// are separate decisions, and a surface that omits the map
    /// silently widens every restricted role (ADR-620).
    pub fn tool_scopes(&self) -> BTreeMap<String, RoleScope> {
        Role::all()
            .iter()
            .map(|role| (role.as_str().to_string(), self.role_scope(role.as_str())))
            .collect()
    }

    /// Set a role's model and effort, preserving any per-role cap, tool
    /// scope, output cap, call timeout and fallback chain the entry
    /// already has (the caller did not mention them). Setting the
    /// model to
    /// [`EXTERNAL_MODEL`] clears the fallback chain: an external role
    /// makes no model calls, so there is nothing to fall back from.
    pub fn set_role(&mut self, role: Role, model: impl Into<String>, effort: ReasoningEffort) {
        let model = model.into();
        let existing = self.roles.get(role.as_str());
        let fallbacks = if model == EXTERNAL_MODEL {
            Vec::new()
        } else {
            existing.map(|e| e.fallbacks.clone()).unwrap_or_default()
        };
        let entry = RoleModel {
            model,
            effort,
            max_cost_micros: existing.and_then(|e| e.max_cost_micros),
            tools: existing.and_then(|e| e.tools),
            fallbacks,
            max_tokens: existing.and_then(|e| e.max_tokens),
            call_timeout_ms: existing.and_then(|e| e.call_timeout_ms),
            tier: existing.and_then(|e| e.tier),
            temperature_milli: existing.and_then(|e| e.temperature_milli),
        };
        self.roles.insert(role.as_str().to_string(), entry);
    }

    /// Replace a role's fallback chain (an empty list clears it). The
    /// caller must have validated the ids (non-empty, no whitespace, no
    /// duplicates, none equal to the primary); `parse_agent_roles`
    /// re-checks on the round-trip before anything lands on disk.
    pub fn set_fallbacks(&mut self, role: Role, fallbacks: Vec<String>) {
        if let Some(entry) = self.roles.get_mut(role.as_str()) {
            entry.fallbacks = fallbacks;
        }
    }
}

/// Parse and validate the role-map document. Strict: any deviation from
/// the schema is an error naming the offending field.
pub fn parse_agent_roles(text: &str) -> Result<AgentRoles, String> {
    // ADR-380: one leading BOM is the Windows-editor shape,
    // stripped as the markdown and combo parsers strip it;
    // the duplicate-key census reads the same stripped text.
    let text = crate::router::strip_one_bom(text);
    let value: Value =
        serde_json::from_str(text).map_err(|e| format!("invalid {AGENT_ROLES_FILE}: {e}"))?;
    // ADR-252: a repeated role/model/limit last-wins parsed,
    // silently discarding the first assignment written.
    if crate::router_client::has_duplicate_keys(text) {
        return Err(format!(
            "invalid {AGENT_ROLES_FILE}: duplicate JSON key; send each field once"
        ));
    }
    let obj = value
        .as_object()
        .ok_or_else(|| format!("invalid {AGENT_ROLES_FILE}: top level must be an object"))?;

    for key in obj.keys() {
        if !matches!(key.as_str(), "version" | "roles" | "limits") {
            return Err(format!(
                "invalid {AGENT_ROLES_FILE}: unknown top-level key `{key}`"
            ));
        }
    }

    let version = obj.get("version").and_then(|v| v.as_u64()).ok_or_else(|| {
        format!("invalid {AGENT_ROLES_FILE}: `version` is required and must be a number")
    })?;
    // Version 1 files still read: their role entries carry no per-role
    // cap or tool scope, so the run-wide cap and the role defaults apply.
    // Version 2 files still read: they carry no external roles or
    // fallbacks.
    if version != 1 && version != 2 && version != u64::from(AGENT_ROLES_VERSION) {
        return Err(format!(
            "invalid {AGENT_ROLES_FILE}: unsupported version {version} (expected 1, 2 or {AGENT_ROLES_VERSION})"
        ));
    }

    let mut out = AgentRoles::default();

    if let Some(roles) = obj.get("roles") {
        let roles_obj = roles
            .as_object()
            .ok_or_else(|| format!("invalid {AGENT_ROLES_FILE}: `roles` must be an object"))?;
        for (key, entry) in roles_obj {
            let role = Role::parse(key).ok_or_else(|| {
                format!("invalid {AGENT_ROLES_FILE}: unknown role `{key}` (expected boss|code|debug|judge|agent|chat|finder)")
            })?;
            // Role keys normalize (case, the `hermes` alias),
            // so `Boss` beside `boss` — or `hermes` beside
            // `agent` — is one role written twice; the second
            // used to silently overwrite the first (ADR-182).
            if out.roles.contains_key(role.as_str()) {
                return Err(format!(
                    "invalid {AGENT_ROLES_FILE}: role `{}` is written twice (key `{key}` duplicates an earlier entry)",
                    role.as_str()
                ));
            }
            let entry_obj = entry.as_object().ok_or_else(|| {
                format!("invalid {AGENT_ROLES_FILE}: role `{key}` must be an object")
            })?;
            for ekey in entry_obj.keys() {
                let v3_only = matches!(
                    ekey.as_str(),
                    "fallbacks" | "max_tokens" | "call_timeout_ms" | "tier" | "temperature"
                );
                // `max_cost_micros`/`tools` are version 2
                // additions (module doc); a v1 file carrying
                // them used to apply them silently (ADR-182).
                let v2_only = matches!(ekey.as_str(), "max_cost_micros" | "tools");
                let known = matches!(ekey.as_str(), "model" | "effort")
                    || (version >= 2 && v2_only)
                    || (version == u64::from(AGENT_ROLES_VERSION) && v3_only);
                if !known {
                    return Err(format!(
                        "invalid {AGENT_ROLES_FILE}: unknown key `{ekey}` in role `{key}`{}",
                        if v2_only && version < 2 {
                            " (needs schema version 2)"
                        } else if ekey == "fallbacks" {
                            " (fallbacks need schema version 3)"
                        } else if ekey == "max_tokens" {
                            " (max_tokens needs schema version 3)"
                        } else if ekey == "call_timeout_ms" {
                            " (call_timeout_ms needs schema version 3)"
                        } else if ekey == "tier" {
                            " (tier needs schema version 3)"
                        } else if ekey == "temperature" {
                            " (temperature needs schema version 3)"
                        } else {
                            ""
                        }
                    ));
                }
            }
            let model = entry_obj
                .get("model")
                .and_then(|v| v.as_str())
                .ok_or_else(|| {
                    format!("invalid {AGENT_ROLES_FILE}: role `{key}` needs a `model` string")
                })?;
            let model = model.trim();
            if model.is_empty() {
                return Err(format!(
                    "invalid {AGENT_ROLES_FILE}: role `{key}` has an empty `model`"
                ));
            }
            if !crate::allocator::usable_model_id(model) {
                return Err(format!(
                    "invalid {AGENT_ROLES_FILE}: role `{key}` model `{model}` contains whitespace or invisible/direction characters"
                ));
            }
            // The `external` marker is a version 3 feature: an older file
            // that happens to say it gets a clear error, not a confusing
            // "unknown model" at validation time.
            let is_external = model == EXTERNAL_MODEL;
            if is_external && version != u64::from(AGENT_ROLES_VERSION) {
                return Err(format!(
                    "invalid {AGENT_ROLES_FILE}: role `{key}` uses the `external` marker, which needs schema version {AGENT_ROLES_VERSION}"
                ));
            }
            // A `local:<model-id>` target (ADR-113) is likewise a
            // version 3 feature, and the inner id must be a real model
            // id: `local:` alone names nothing and fails closed here,
            // not at completion time.
            if model.starts_with(LOCAL_MODEL_PREFIX) {
                if version != u64::from(AGENT_ROLES_VERSION) {
                    return Err(format!(
                        "invalid {AGENT_ROLES_FILE}: role `{key}` uses a `local:` target, which needs schema version {AGENT_ROLES_VERSION}"
                    ));
                }
                if local_model_id(model).is_none() {
                    return Err(format!(
                        "invalid {AGENT_ROLES_FILE}: role `{key}` model `{model}` is not a valid local target (expected `local:<model-id>`)"
                    ));
                }
            }
            let effort = match entry_obj.get("effort") {
                Some(v) => {
                    let s = v.as_str().ok_or_else(|| {
                        format!(
                            "invalid {AGENT_ROLES_FILE}: role `{key}` `effort` must be a string"
                        )
                    })?;
                    s.parse::<ReasoningEffort>()
                        .map_err(|e| format!("invalid {AGENT_ROLES_FILE}: role `{key}`: {e}"))?
                }
                None => ReasoningEffort::Auto,
            };
            let max_cost_micros = match entry_obj.get("max_cost_micros") {
                Some(v) => Some(v.as_u64().ok_or_else(|| {
                    format!(
                        "invalid {AGENT_ROLES_FILE}: role `{key}` `max_cost_micros` must be a non-negative integer"
                    )
                })?),
                None => None,
            };
            // Per-role output cap (ADR-027): validated fail-closed
            // against the same bounds as every other max_tokens input.
            // A non-integer (including a negative number, which JSON
            // parses as signed) is a schema error, not a silent default.
            let max_tokens = match entry_obj.get("max_tokens") {
                Some(v) => {
                    let n = v.as_u64().ok_or_else(|| {
                        format!(
                            "invalid {AGENT_ROLES_FILE}: role `{key}` `max_tokens` must be a non-negative integer"
                        )
                    })?;
                    let n = u32::try_from(n).map_err(|_| {
                        format!(
                            "invalid {AGENT_ROLES_FILE}: role `{key}` `max_tokens` must be 1..={}",
                            crate::router_client::MAX_MAX_TOKENS
                        )
                    })?;
                    Some(
                        validate_max_tokens(n)
                            .map_err(|e| format!("invalid {AGENT_ROLES_FILE}: role `{key}` {e}"))?,
                    )
                }
                None => None,
            };
            // Per-role per-call completion timeout (ADR-065): validated
            // fail-closed against the same bounds as every other
            // call_timeout_ms input. A non-integer (including a negative
            // number, which JSON parses as signed) is a schema error,
            // not a silent default; out-of-range is never clamped.
            let call_timeout_ms = match entry_obj.get("call_timeout_ms") {
                Some(v) => {
                    let n = v.as_u64().ok_or_else(|| {
                        format!(
                            "invalid {AGENT_ROLES_FILE}: role `{key}` `call_timeout_ms` must be a non-negative integer"
                        )
                    })?;
                    Some(
                        validate_call_timeout_ms(n)
                            .map_err(|e| format!("invalid {AGENT_ROLES_FILE}: role `{key}` {e}"))?,
                    )
                }
                None => None,
            };
            // Operator-pinned strength tier (ADR-081): one of the
            // three slugs, fail-closed — a typo is a schema error,
            // never a silent Standard.
            let tier = match entry_obj.get("tier") {
                Some(v) => {
                    let s = v.as_str().ok_or_else(|| {
                        format!("invalid {AGENT_ROLES_FILE}: role `{key}` `tier` must be a string")
                    })?;
                    Some(
                        s.parse::<StrengthTier>()
                            .map_err(|e| format!("invalid {AGENT_ROLES_FILE}: role `{key}` {e}"))?,
                    )
                }
                None => None,
            };
            // Operator temperature (ADR-141): a number 0..=2
            // with at most three decimals, stored as milli-units
            // so the round-trip is exact. Out of range or finer
            // precision is a schema error, never clamped/rounded
            // silently.
            let temperature_milli = match entry_obj.get("temperature") {
                Some(v) => {
                    let n = v.as_f64().ok_or_else(|| {
                        format!(
                            "invalid {AGENT_ROLES_FILE}: role `{key}` `temperature` must be a number 0..=2"
                        )
                    })?;
                    let milli = (n * 1000.0).round();
                    if !n.is_finite()
                        || !(0.0..=2.0).contains(&n)
                        || (milli / 1000.0 - n).abs() > 1e-9
                    {
                        return Err(format!(
                            "invalid {AGENT_ROLES_FILE}: role `{key}` `temperature` must be 0..=2 with at most three decimals"
                        ));
                    }
                    Some(milli as u32)
                }
                None => None,
            };
            let tools = match entry_obj.get("tools") {
                Some(v) => {
                    let tools_obj = v.as_object().ok_or_else(|| {
                        format!(
                            "invalid {AGENT_ROLES_FILE}: role `{key}` `tools` must be an object"
                        )
                    })?;
                    let mut scope = RoleScope::default_for(&role);
                    for (tkey, tval) in tools_obj {
                        let flag = tval.as_bool().ok_or_else(|| {
                            format!(
                                "invalid {AGENT_ROLES_FILE}: role `{key}` `tools.{tkey}` must be a boolean"
                            )
                        })?;
                        match tkey.as_str() {
                            "patch" => scope.patch = flag,
                            "verify" => scope.verify = flag,
                            other => {
                                return Err(format!(
                                    "invalid {AGENT_ROLES_FILE}: unknown tool `{other}` in role `{key}` (expected patch|verify)"
                                ));
                            }
                        }
                    }
                    Some(scope)
                }
                None => None,
            };
            let fallbacks = match entry_obj.get("fallbacks") {
                Some(v) => {
                    let arr = v.as_array().ok_or_else(|| {
                        format!(
                            "invalid {AGENT_ROLES_FILE}: role `{key}` `fallbacks` must be an array of model ids"
                        )
                    })?;
                    if arr.len() > MAX_FALLBACKS {
                        return Err(format!(
                            "invalid {AGENT_ROLES_FILE}: role `{key}` has {} fallbacks (max {MAX_FALLBACKS})",
                            arr.len()
                        ));
                    }
                    let mut list = Vec::with_capacity(arr.len());
                    for item in arr {
                        let id = item.as_str().ok_or_else(|| {
                            format!(
                                "invalid {AGENT_ROLES_FILE}: role `{key}` `fallbacks` entries must be strings"
                            )
                        })?;
                        let id = id.trim();
                        if id.is_empty() {
                            return Err(format!(
                                "invalid {AGENT_ROLES_FILE}: role `{key}` has an empty fallback model"
                            ));
                        }
                        if !crate::allocator::usable_model_id(id) {
                            return Err(format!(
                                "invalid {AGENT_ROLES_FILE}: role `{key}` fallback `{id}` contains whitespace or invisible/direction characters"
                            ));
                        }
                        if id.starts_with(LOCAL_MODEL_PREFIX) && local_model_id(id).is_none() {
                            return Err(format!(
                                "invalid {AGENT_ROLES_FILE}: role `{key}` fallback `{id}` is not a valid local target (expected `local:<model-id>`)"
                            ));
                        }
                        // `external` is a primary-role marker,
                        // never a model a chain can fall back to
                        // (ADR-182); it used to ride to the
                        // Router as a literal model id.
                        if id == EXTERNAL_MODEL {
                            return Err(format!(
                                "invalid {AGENT_ROLES_FILE}: role `{key}` fallback `external` is not a model; external marks the primary role only"
                            ));
                        }
                        if id == model {
                            return Err(format!(
                                "invalid {AGENT_ROLES_FILE}: role `{key}` fallback `{id}` duplicates the primary model"
                            ));
                        }
                        if list.iter().any(|m: &String| m == id) {
                            return Err(format!(
                                "invalid {AGENT_ROLES_FILE}: role `{key}` fallback `{id}` is listed twice"
                            ));
                        }
                        list.push(id.to_string());
                    }
                    // An external role makes no model calls, so a fallback
                    // chain on it is a contradiction, not a spare.
                    if is_external && !list.is_empty() {
                        return Err(format!(
                            "invalid {AGENT_ROLES_FILE}: role `{key}` is external and cannot have fallbacks"
                        ));
                    }
                    list
                }
                None => Vec::new(),
            };
            out.roles.insert(
                role.as_str().to_string(),
                RoleModel {
                    model: model.to_string(),
                    effort,
                    max_cost_micros,
                    tools,
                    fallbacks,
                    max_tokens,
                    call_timeout_ms,
                    tier,
                    temperature_milli,
                },
            );
        }
    }

    if let Some(limits) = obj.get("limits") {
        let limits_obj = limits
            .as_object()
            .ok_or_else(|| format!("invalid {AGENT_ROLES_FILE}: `limits` must be an object"))?;
        for (key, v) in limits_obj {
            if key == "test_selection" {
                if version != u64::from(AGENT_ROLES_VERSION) {
                    return Err(format!(
                        "invalid {AGENT_ROLES_FILE}: `test_selection` needs schema version {AGENT_ROLES_VERSION}"
                    ));
                }
                let s = v.as_str().ok_or_else(|| {
                    format!("invalid {AGENT_ROLES_FILE}: `test_selection` must be a string")
                })?;
                out.limits.test_selection_always_full = match s {
                    "graph" => false,
                    "always_full" => true,
                    other => {
                        return Err(format!(
                            "invalid {AGENT_ROLES_FILE}: unknown test_selection `{other}` (expected graph|always_full)"
                        ))
                    }
                };
                continue;
            }
            if key == "baseline" {
                if version != u64::from(AGENT_ROLES_VERSION) {
                    return Err(format!(
                        "invalid {AGENT_ROLES_FILE}: `baseline` needs schema version {AGENT_ROLES_VERSION}"
                    ));
                }
                let s = v.as_str().ok_or_else(|| {
                    format!("invalid {AGENT_ROLES_FILE}: `baseline` must be a string")
                })?;
                out.limits.baseline_off = match s {
                    "auto" => false,
                    "off" => true,
                    other => {
                        return Err(format!(
                            "invalid {AGENT_ROLES_FILE}: unknown baseline `{other}` (expected auto|off)"
                        ))
                    }
                };
                continue;
            }
            if key == "known_failing_tests" {
                if version != u64::from(AGENT_ROLES_VERSION) {
                    return Err(format!(
                        "invalid {AGENT_ROLES_FILE}: `known_failing_tests` needs schema version {AGENT_ROLES_VERSION}"
                    ));
                }
                let arr = v.as_array().ok_or_else(|| {
                    format!(
                        "invalid {AGENT_ROLES_FILE}: `known_failing_tests` must be an array of test names"
                    )
                })?;
                if arr.len() > 512 {
                    return Err(format!(
                        "invalid {AGENT_ROLES_FILE}: `known_failing_tests` names more than 512 tests"
                    ));
                }
                let mut names: Vec<String> = Vec::new();
                for item in arr {
                    // Stored trimmed and deduplicated
                    // (ADR-182): a padded name could never
                    // match a real test, so the exclusion the
                    // operator declared silently never applied.
                    let name = item
                        .as_str()
                        .map(str::trim)
                        .filter(|n| !n.is_empty() && n.len() <= 512)
                        .ok_or_else(|| {
                            format!(
                                "invalid {AGENT_ROLES_FILE}: `known_failing_tests` entries must be non-empty strings"
                            )
                        })?;
                    if !names.iter().any(|n| n == name) {
                        names.push(name.to_string());
                    }
                }
                out.limits.known_failing_tests = names;
                continue;
            }
            if key == "gate_exclude_packages" {
                if version != u64::from(AGENT_ROLES_VERSION) {
                    return Err(format!(
                        "invalid {AGENT_ROLES_FILE}: `gate_exclude_packages` needs schema version {AGENT_ROLES_VERSION}"
                    ));
                }
                let arr = v.as_array().ok_or_else(|| {
                    format!(
                        "invalid {AGENT_ROLES_FILE}: `gate_exclude_packages` must be an array of package names"
                    )
                })?;
                if arr.len() > 64 {
                    return Err(format!(
                        "invalid {AGENT_ROLES_FILE}: `gate_exclude_packages` names more than 64 packages"
                    ));
                }
                let mut names: Vec<String> = Vec::new();
                for item in arr {
                    // Package names only, never shell text: the
                    // names ride into the canonical gate command
                    // verbatim, so anything outside cargo's own
                    // name charset fails closed here.
                    let name = item
                        .as_str()
                        .filter(|n| {
                            !n.is_empty()
                                && n.len() <= 64
                                && n.chars()
                                    .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
                        })
                        .ok_or_else(|| {
                            format!(
                                "invalid {AGENT_ROLES_FILE}: `gate_exclude_packages` entries must be cargo package names (letters, digits, `-`, `_`)"
                            )
                        })?;
                    if !names.iter().any(|n| n == name) {
                        names.push(name.to_string());
                    }
                }
                out.limits.gate_exclude_packages = names;
                continue;
            }
            if key == "sandbox_mode" {
                if version != u64::from(AGENT_ROLES_VERSION) {
                    return Err(format!(
                        "invalid {AGENT_ROLES_FILE}: `sandbox_mode` needs schema version {AGENT_ROLES_VERSION}"
                    ));
                }
                let s = v.as_str().ok_or_else(|| {
                    format!("invalid {AGENT_ROLES_FILE}: `sandbox_mode` must be a string")
                })?;
                out.limits.sandbox_mode = s
                    .parse::<SandboxMode>()
                    .map_err(|e| format!("invalid {AGENT_ROLES_FILE}: {e}"))?;
                continue;
            }
            let n = v.as_u64().ok_or_else(|| {
                format!("invalid {AGENT_ROLES_FILE}: limit `{key}` must be a non-negative integer")
            })?;
            match key.as_str() {
                "max_steps" => {
                    if n == 0 || n > u64::from(MAX_STEPS_LIMIT) {
                        return Err(format!(
                            "invalid {AGENT_ROLES_FILE}: `max_steps` must be 1..={MAX_STEPS_LIMIT}"
                        ));
                    }
                    out.limits.max_steps = u32::try_from(n).map_err(|_| {
                        format!(
                            "invalid {AGENT_ROLES_FILE}: `max_steps` must be 1..={MAX_STEPS_LIMIT}"
                        )
                    })?;
                }
                "max_cost_micros" => out.limits.max_cost_micros = n,
                "run_timeout_ms" => {
                    if !(1_000..=MAX_RUN_TIMEOUT_MS).contains(&n) {
                        return Err(format!(
                            "invalid {AGENT_ROLES_FILE}: `run_timeout_ms` must be 1000..={MAX_RUN_TIMEOUT_MS}"
                        ));
                    }
                    out.limits.run_timeout_ms = n;
                }
                "transport_retry_budget_ms" => {
                    if version != u64::from(AGENT_ROLES_VERSION) {
                        return Err(format!(
                            "invalid {AGENT_ROLES_FILE}: `transport_retry_budget_ms` needs schema version {AGENT_ROLES_VERSION}"
                        ));
                    }
                    if !(MIN_TRANSPORT_RETRY_BUDGET_MS..=MAX_TRANSPORT_RETRY_BUDGET_MS).contains(&n)
                    {
                        return Err(format!(
                            "invalid {AGENT_ROLES_FILE}: `transport_retry_budget_ms` must be {MIN_TRANSPORT_RETRY_BUDGET_MS}..={MAX_TRANSPORT_RETRY_BUDGET_MS}"
                        ));
                    }
                    out.limits.transport_retry_budget_ms = n;
                }
                "max_depth" => {
                    if n < 1 || n > u64::from(MAX_DEPTH_LIMIT) {
                        return Err(format!(
                            "invalid {AGENT_ROLES_FILE}: `max_depth` must be 1..={MAX_DEPTH_LIMIT}"
                        ));
                    }
                    out.limits.max_depth = u32::try_from(n).map_err(|_| {
                        format!(
                            "invalid {AGENT_ROLES_FILE}: `max_depth` must be 1..={MAX_DEPTH_LIMIT}"
                        )
                    })?;
                }
                other => {
                    return Err(format!(
                        "invalid {AGENT_ROLES_FILE}: unknown limit `{other}`"
                    ))
                }
            }
        }
    }

    Ok(out)
}

/// The role map as a JSON document (roles + limits), shared by the MCP
/// tool and the CLI so the two surfaces cannot drift.
pub fn to_json(roles: &AgentRoles) -> Value {
    serde_json::from_str(&serialize_agent_roles(roles)).unwrap_or(Value::Null)
}

/// Serialize the role map in canonical form (sorted roles, stable keys).
/// The effort is always written, even when `auto`: an explicit value is
/// easier for an operator (or an agent) to read and to diff than an
/// absent one. Per-role caps, output caps, call timeouts and tool
/// scopes are written only when set, so a plain map stays minimal.
pub fn serialize_agent_roles(roles: &AgentRoles) -> String {
    let mut roles_json = serde_json::Map::new();
    for (role, entry) in &roles.roles {
        let mut e = serde_json::Map::new();
        e.insert("model".to_string(), Value::String(entry.model.clone()));
        e.insert(
            "effort".to_string(),
            Value::String(entry.effort.as_str().to_string()),
        );
        if let Some(cap) = entry.max_cost_micros {
            e.insert("max_cost_micros".to_string(), Value::from(cap));
        }
        if let Some(n) = entry.max_tokens {
            e.insert("max_tokens".to_string(), Value::from(n));
        }
        if let Some(n) = entry.call_timeout_ms {
            e.insert("call_timeout_ms".to_string(), Value::from(n));
        }
        if let Some(tier) = entry.tier {
            e.insert("tier".to_string(), Value::String(tier.as_str().to_string()));
        }
        if let Some(milli) = entry.temperature_milli {
            // Milli-units back to the exact decimal the operator
            // wrote (700 -> 0.7, 0 -> 0).
            let value = if milli == 0 {
                Value::from(0)
            } else {
                serde_json::Number::from_f64(f64::from(milli) / 1000.0)
                    .map(Value::Number)
                    .unwrap_or(Value::Null)
            };
            e.insert("temperature".to_string(), value);
        }
        if let Some(tools) = entry.tools {
            let mut t = serde_json::Map::new();
            t.insert("patch".to_string(), Value::Bool(tools.patch));
            t.insert("verify".to_string(), Value::Bool(tools.verify));
            e.insert("tools".to_string(), Value::Object(t));
        }
        if !entry.fallbacks.is_empty() {
            e.insert(
                "fallbacks".to_string(),
                Value::Array(
                    entry
                        .fallbacks
                        .iter()
                        .map(|m| Value::String(m.clone()))
                        .collect(),
                ),
            );
        }
        roles_json.insert(role.clone(), Value::Object(e));
    }
    let mut limits = serde_json::Map::new();
    limits.insert("max_steps".to_string(), Value::from(roles.limits.max_steps));
    limits.insert(
        "max_cost_micros".to_string(),
        Value::from(roles.limits.max_cost_micros),
    );
    limits.insert(
        "run_timeout_ms".to_string(),
        Value::from(roles.limits.run_timeout_ms),
    );
    limits.insert("max_depth".to_string(), Value::from(roles.limits.max_depth));
    if roles.limits.sandbox_mode != SandboxMode::default() {
        limits.insert(
            "sandbox_mode".to_string(),
            Value::String(roles.limits.sandbox_mode.as_str().to_string()),
        );
    }
    if roles.limits.test_selection_always_full {
        limits.insert(
            "test_selection".to_string(),
            Value::String("always_full".to_string()),
        );
    }
    if roles.limits.baseline_off {
        limits.insert("baseline".to_string(), Value::String("off".to_string()));
    }
    if !roles.limits.known_failing_tests.is_empty() {
        limits.insert(
            "known_failing_tests".to_string(),
            Value::Array(
                roles
                    .limits
                    .known_failing_tests
                    .iter()
                    .map(|n| Value::String(n.clone()))
                    .collect(),
            ),
        );
    }
    if !roles.limits.gate_exclude_packages.is_empty() {
        limits.insert(
            "gate_exclude_packages".to_string(),
            Value::Array(
                roles
                    .limits
                    .gate_exclude_packages
                    .iter()
                    .map(|n| Value::String(n.clone()))
                    .collect(),
            ),
        );
    }
    if roles.limits.transport_retry_budget_ms != DEFAULT_TRANSPORT_RETRY_BUDGET_MS {
        limits.insert(
            "transport_retry_budget_ms".to_string(),
            Value::from(roles.limits.transport_retry_budget_ms),
        );
    }
    let mut root = serde_json::Map::new();
    root.insert("version".to_string(), Value::from(AGENT_ROLES_VERSION));
    root.insert("roles".to_string(), Value::Object(roles_json));
    root.insert("limits".to_string(), Value::Object(limits));
    serde_json::to_string_pretty(&Value::Object(root)).unwrap_or_default()
}

fn roles_path(root: &Path) -> std::path::PathBuf {
    root.join(".ai").join(AGENT_ROLES_FILE)
}

/// Refuse a stated role map that cannot bind where it sits
/// (ADR-417): a map at the workspace root, or under a
/// hyphen, case-variant, or backup json name inside `.ai/`,
/// in the shapes a cold agent guesses first. The load
/// judged only the canonical path, so those stated models
/// read as absent and doctor certified defaults, even
/// beside a coherent canonical map read as the whole. The
/// scan covers the two flat shapes only, bounded per
/// directory like the experience scan; a nested document
/// and an unrelated stray state no role map. A missing
/// directory states nothing, and a `.ai` wearing a
/// plain-file or symlink shape keeps the canonical read
/// refusal that owns it.
fn refuse_misplaced_agent_roles_files(root: &Path) -> Result<(), String> {
    const ROLE_MAP_DIR_MAX_ENTRIES: usize = 8_192;
    fn cannot_bind(name: &str, in_ai: bool) -> bool {
        if in_ai && name == AGENT_ROLES_FILE {
            return false;
        }
        let lower = name.to_ascii_lowercase();
        ["agent_roles.json", "agent-roles.json"].iter().any(|stem| {
            lower == *stem || lower.starts_with(&format!("{stem}.")) || lower == format!("{stem}~")
        })
    }
    let mut unknown: Vec<String> = Vec::new();
    for (dir, in_ai) in [(root.to_path_buf(), false), (root.join(".ai"), true)] {
        if in_ai {
            match std::fs::symlink_metadata(&dir) {
                Ok(meta) if meta.is_dir() && !meta.file_type().is_symlink() => {}
                _ => continue,
            }
        }
        let entries = match std::fs::read_dir(&dir) {
            Ok(entries) => entries,
            Err(error) if !in_ai && error.kind() == std::io::ErrorKind::NotFound => {
                continue;
            }
            Err(error) => {
                return Err(format!(
                    "cannot judge stated role maps in {}: {error}; \
                     fix it or move it aside and retry",
                    dir.display()
                ));
            }
        };
        let mut scanned = 0usize;
        for entry in entries {
            scanned += 1;
            if scanned > ROLE_MAP_DIR_MAX_ENTRIES {
                return Err(format!(
                    "{} holds more than {ROLE_MAP_DIR_MAX_ENTRIES} entries; \
                     refusing to judge it as role-map state",
                    dir.display()
                ));
            }
            let entry = entry.map_err(|error| {
                format!(
                    "cannot judge stated role maps in {}: {error}; \
                     fix it or move it aside and retry",
                    dir.display()
                )
            })?;
            let name = entry.file_name().to_string_lossy().into_owned();
            if cannot_bind(&name, in_ai) {
                unknown.push(if in_ai { format!(".ai/{name}") } else { name });
            }
        }
    }
    if unknown.is_empty() {
        return Ok(());
    }
    unknown.sort();
    let shown = unknown
        .iter()
        .take(8)
        .map(|name| format!("`{name}`"))
        .collect::<Vec<_>>()
        .join(", ");
    let more = if unknown.len() > 8 {
        format!(" and {} more", unknown.len() - 8)
    } else {
        String::new()
    };
    Err(format!(
        "role map file(s) that cannot bind {shown}{more}; the per-role \
         model map lives in .ai/agent_roles.json; move the stated file \
         there, or remove it to use defaults"
    ))
}

/// Load the role map for a workspace root. `Ok(None)` when the file is
/// absent (no overrides). A present-but-invalid file is an error.
pub fn load_agent_roles(root: &Path) -> Result<Option<AgentRoles>, String> {
    refuse_misplaced_agent_roles_files(root)?;
    // ADR-212: bounded regular-file read; a symlinked .ai or
    // roles file must not route roles from outside state.
    match crate::router::read_ai_text(root, AGENT_ROLES_FILE, 1024 * 1024) {
        Ok(Some(text)) => parse_agent_roles(&text).map(Some),
        Ok(None) => Ok(None),
        Err(reason) => Err(reason),
    }
}

/// The engine tool policy for a workspace: every role's tool
/// scope plus the sandbox mode, from the role map when present
/// and from defaults when absent. A present-but-invalid role
/// map refuses, so no engine surface can run unrestricted
/// beside a restriction it failed to read (ADR-620).
pub fn engine_tool_policy(
    root: &Path,
) -> Result<(BTreeMap<String, RoleScope>, SandboxMode), String> {
    let roles = load_agent_roles(root)?.unwrap_or_default();
    Ok((roles.tool_scopes(), roles.limits.sandbox_mode))
}

/// Persist the role map atomically.
pub fn save_agent_roles(root: &Path, roles: &AgentRoles) -> Result<(), String> {
    let path = roles_path(root);
    if !root.join(".ai").is_dir() {
        // Cold-drive (ADR-154): a bare "No such file or
        // directory" left the caller guessing; name the fix.
        return Err(format!(
            "cannot write {}: workspace is not initialised (no .ai/ directory under {}); run `vibe-assembly-agent init <name>` in the parent directory first, or start inside a Vibe Assembly workspace",
            path.display(),
            root.display()
        ));
    }
    crate::router::write_ai_text(
        root,
        AGENT_ROLES_FILE,
        &serialize_agent_roles(roles),
        1024 * 1024,
    )
}

/// One role's validation outcome against a live Router model list.
/// External roles produce no entry at all: there is no model to check.
/// Fallbacks get their own variants so a caller can tell a bad primary
/// from a bad fallback in the chain.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RoleValidation {
    /// The model is advertised by the Router.
    Ok { role: String, model: String },
    /// The model is not in the advertised list.
    UnknownModel { role: String, model: String },
    /// A fallback model is advertised by the Router.
    OkFallback { role: String, model: String },
    /// A fallback model is not in the advertised list.
    UnknownFallback { role: String, model: String },
}

/// Check every mapped role (and every fallback in its chain) against the
/// Router's advertised models. Returns one entry per checked model, in
/// role order, primaries before their fallbacks. External roles are
/// skipped: the caller supplies them, so there is nothing to validate.
/// Local targets (`local:<model-id>`, ADR-113) are skipped too: the
/// Router does not advertise them, and judging them against its list
/// would refuse a valid local role — they validate against the local
/// catalogue instead (see [`local_role_targets`]).
pub fn validate_against_router(
    roles: &AgentRoles,
    advertised: &[GatewayModel],
) -> Vec<RoleValidation> {
    let ids: std::collections::HashSet<&str> = advertised.iter().map(|m| m.id.as_str()).collect();
    let mut out = Vec::new();
    for (role, entry) in &roles.roles {
        if entry.is_external() {
            continue;
        }
        if !entry.is_local() {
            if ids.contains(entry.model.as_str()) {
                out.push(RoleValidation::Ok {
                    role: role.clone(),
                    model: entry.model.clone(),
                });
            } else {
                out.push(RoleValidation::UnknownModel {
                    role: role.clone(),
                    model: entry.model.clone(),
                });
            }
        }
        for fallback in &entry.fallbacks {
            if is_local_model(fallback) {
                continue;
            }
            if ids.contains(fallback.as_str()) {
                out.push(RoleValidation::OkFallback {
                    role: role.clone(),
                    model: fallback.clone(),
                });
            } else {
                out.push(RoleValidation::UnknownFallback {
                    role: role.clone(),
                    model: fallback.clone(),
                });
            }
        }
    }
    out
}

/// Every local target in the map (ADR-113), in role order, primaries
/// before fallbacks: `(role, inner model id, is_fallback)`. Doctor and
/// run pre-flight validate these against the accepted node's live
/// catalogue — the Router list never judges a local target.
pub fn local_role_targets(roles: &AgentRoles) -> Vec<(String, String, bool)> {
    let mut out = Vec::new();
    for (role, entry) in &roles.roles {
        if entry.is_external() {
            continue;
        }
        if let Some(inner) = entry.local_model_id() {
            out.push((role.clone(), inner.to_string(), false));
        }
        for fallback in &entry.fallbacks {
            if let Some(inner) = local_model_id(fallback) {
                out.push((role.clone(), inner.to_string(), true));
            }
        }
    }
    out
}

/// One local target's validation against the accepted node.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LocalValidation {
    pub role: String,
    /// The full `local:<model-id>` target as written in the map.
    pub model: String,
    pub fallback: bool,
    pub ok: bool,
    /// The stated tier when ok; the exact problem when not.
    pub reason: String,
}

/// Validate every local target in the map against the accepted Vibe
/// Local node's live catalogue (ADR-113), probing it once. No local
/// targets means no probe and an empty list. A target is ok only
/// when the offer was accepted, the node answers, and it advertises
/// the inner model id.
pub fn validate_local_targets(root: &Path, roles: &AgentRoles) -> Vec<LocalValidation> {
    let targets = local_role_targets(roles);
    if targets.is_empty() {
        return Vec::new();
    }
    let node = crate::local_node::accepted_local_node(root, 400);
    targets
        .into_iter()
        .map(|(role, inner, fallback)| {
            let (ok, reason) = match &node {
                Some(node) if node.models.iter().any(|m| m == &inner) => {
                    (true, crate::local_node::local_tier_statement(&inner))
                }
                Some(node) => (
                    false,
                    format!(
                        "accepted Vibe Local does not advertise `{inner}` (it serves: {})",
                        if node.models.is_empty() {
                            "no models".to_string()
                        } else {
                            node.models.join(", ")
                        }
                    ),
                ),
                None => (
                    false,
                    "no accepted Vibe Local node is answering (run `vibe-assembly-agent doctor --accept-local` with Vibe Local running)".to_string(),
                ),
            };
            LocalValidation {
                role,
                model: format!("{LOCAL_MODEL_PREFIX}{inner}"),
                fallback,
                ok,
                reason,
            }
        })
        .collect()
}

/// Free-model detection: a `local:` target is zero-cost by
/// construction (ADR-113); Router ids are free by the `:free` suffix
/// (OpenRouter free tier) or membership in the Router's `daily-free` /
/// `free` combo.
pub fn is_free_model(id: &str, advertised: &[GatewayModel]) -> bool {
    if is_local_model(id) {
        return true;
    }
    if id.ends_with(":free") {
        return true;
    }
    if id == "daily-free" || id == "free" {
        return true;
    }
    advertised.iter().any(|m| {
        (m.id == "daily-free" || m.id == "free")
            && m.members
                .as_ref()
                .is_some_and(|members| members.iter().any(|member| member == id))
    })
}

/// Parse one [`AGENT_DEPTH_ENV`] value (ADR-205). Absent or
/// empty/whitespace counts as 0 (outside any run); a set but
/// malformed value is an error, never 0: the guardrail reading
/// a corrupted depth as "not nested" is exactly the fail-open
/// shape that lets Assembly-in-Assembly recursion run away.
/// Decimal digits only, so `+1`, ` 1x`, and `-1` name
/// themselves instead of being guessed at. (Still a guardrail,
/// not a sandbox: a caller can unset the variable.)
pub fn parse_depth(value: Option<&str>) -> Result<u32, String> {
    let Some(raw) = value.map(str::trim).filter(|v| !v.is_empty()) else {
        return Ok(0);
    };
    if raw.bytes().all(|b| b.is_ascii_digit()) {
        if let Ok(depth) = raw.parse::<u32>() {
            return Ok(depth);
        }
    }
    Err(format!(
        "invalid {AGENT_DEPTH_ENV} `{raw}`: expected a nesting depth (decimal digits);          refusing to read a malformed depth as not nested"
    ))
}

/// Current Assembly nesting depth from the environment, or why
/// the set value cannot be trusted (ADR-205).
pub fn resolve_current_depth() -> Result<u32, String> {
    match std::env::var_os(AGENT_DEPTH_ENV) {
        None => Ok(0),
        Some(value) => match value.into_string() {
            Ok(text) => parse_depth(Some(&text)),
            Err(_) => Err(format!(
                "invalid {AGENT_DEPTH_ENV}: value is not valid UTF-8; refusing to read a                  malformed depth as not nested"
            )),
        },
    }
}

/// Current Assembly nesting depth for display: a malformed
/// value reads as `u32::MAX` (certainly nested), never 0.
pub fn current_depth() -> u32 {
    resolve_current_depth().unwrap_or(u32::MAX)
}

/// Refuse the run when the nesting depth already reached the configured
/// maximum, or when the depth value itself is malformed
/// (ADR-205). Returns the depth value the run must set for its
/// children.
pub fn check_depth(max_depth: u32) -> Result<u32, String> {
    let depth = resolve_current_depth()?;
    if depth >= max_depth {
        return Err(format!(
            "refusing nested Assembly run: {AGENT_DEPTH_ENV}={depth} reached max_depth={max_depth} (an agent run may not start another Assembly run)"
        ));
    }
    Ok(depth + 1)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn valid_doc() -> &'static str {
        r#"{
          "version": 1,
          "roles": {
            "boss": { "model": "gpt-5.2", "effort": "high" },
            "code": { "model": "claude-sonnet-4.6" },
            "debug": { "model": "deepseek-r1:free", "effort": "low" }
          },
          "limits": { "max_steps": 30, "max_cost_micros": 500000, "run_timeout_ms": 600000, "max_depth": 2 }
        }"#
    }

    #[test]
    fn parses_a_full_document() {
        let parsed = parse_agent_roles(valid_doc()).unwrap();
        assert_eq!(parsed.roles.len(), 3);
        assert_eq!(parsed.roles["boss"].model, "gpt-5.2");
        assert_eq!(parsed.roles["boss"].effort, ReasoningEffort::High);
        assert_eq!(parsed.roles["code"].effort, ReasoningEffort::Auto);
        assert_eq!(parsed.limits.max_steps, 30);
        assert_eq!(parsed.limits.max_cost_micros, 500_000);
        assert_eq!(parsed.limits.run_timeout_ms, 600_000);
        assert_eq!(parsed.limits.max_depth, 2);
    }

    #[test]
    fn finder_role_parses_with_read_only_default_scope() {
        // ADR-146: finder is a first-class role in the map, and
        // its default scope is search-only (no patch, no verify)
        // even when the entry says nothing about tools.
        let parsed = parse_agent_roles(
            r#"{"version": 3, "roles": {"finder": {"model": "cheap-search-model"}}}"#,
        )
        .unwrap();
        assert_eq!(parsed.roles["finder"].model, "cheap-search-model");
        let scope = parsed.role_scope("finder");
        assert!(!scope.patch && !scope.verify);
        // Even an explicit tools override cannot widen Finder.
        let widened = parse_agent_roles(
            r#"{"version": 3, "roles": {"finder": {"model": "m", "tools": {"patch": true, "verify": true}}}}"#,
        )
        .unwrap();
        let scope = widened.role_scope("finder");
        assert!(!scope.patch && !scope.verify);
        assert_eq!(Role::parse("finder"), Some(Role::Finder));
    }

    #[test]
    fn version_two_adds_per_role_caps_and_tool_scopes() {
        let parsed = parse_agent_roles(
            r#"{"version": 2, "roles": {
                "boss": {"model": "gpt-5.2", "max_cost_micros": 500000, "tools": {"patch": false, "verify": false}},
                "code": {"model": "claude-sonnet-4.6", "tools": {"patch": true}},
                "debug": {"model": "deepseek-r1:free"}
            }}"#,
        )
        .unwrap();
        assert_eq!(parsed.roles["boss"].max_cost_micros, Some(500_000));
        assert_eq!(parsed.roles["boss"].tools, Some(RoleScope::read_only()));
        // A partial `tools` object fills the missing key from the role
        // default (code defaults to verify=false).
        assert_eq!(
            parsed.roles["code"].tools,
            Some(RoleScope::new(true, false))
        );
        assert_eq!(parsed.roles["debug"].max_cost_micros, None);
        assert_eq!(parsed.roles["debug"].tools, None);
        // Defaults and helpers agree with the explicit values.
        assert_eq!(parsed.role_cap("boss"), Some(500_000));
        assert_eq!(parsed.role_cap("debug"), None);
        assert_eq!(parsed.role_scope("boss"), RoleScope::read_only());
        assert_eq!(parsed.role_scope("debug"), RoleScope::new(true, true));
        assert_eq!(parsed.role_scope("judge"), RoleScope::read_only());
        // Round-trip through the writer keeps the entries and upgrades
        // the document to the current version (3).
        let reparsed = parse_agent_roles(&serialize_agent_roles(&parsed)).unwrap();
        assert_eq!(parsed, reparsed);
        assert!(serialize_agent_roles(&parsed).contains("\"version\": 3"));
    }

    #[test]
    fn version_one_still_reads_with_defaults() {
        let parsed =
            parse_agent_roles(r#"{"version": 1, "roles": {"boss": {"model": "gpt-5.2"}}}"#)
                .unwrap();
        assert_eq!(parsed.roles["boss"].max_cost_micros, None);
        assert_eq!(parsed.roles["boss"].tools, None);
        assert_eq!(parsed.role_scope("boss"), RoleScope::read_only());
    }

    #[test]
    fn version_three_adds_external_roles_and_fallback_chains() {
        let parsed = parse_agent_roles(
            r#"{"version": 3, "roles": {
                "boss": {"model": "external"},
                "code": {"model": "claude-sonnet-4.6", "fallbacks": ["qwen3-coder:free", "deepseek-chat"]},
                "debug": {"model": "deepseek-r1:free"}
            }}"#,
        )
        .unwrap();
        assert!(parsed.roles["boss"].is_external());
        assert!(parsed.roles["code"].fallbacks == vec!["qwen3-coder:free", "deepseek-chat"]);
        assert!(parsed.roles["debug"].fallbacks.is_empty());
        assert!(!parsed.roles["code"].is_external());
        // Round-trip through the writer keeps version 3 and the new keys.
        let reparsed = parse_agent_roles(&serialize_agent_roles(&parsed)).unwrap();
        assert_eq!(parsed, reparsed);
        assert!(serialize_agent_roles(&parsed).contains("\"version\": 3"));
        assert!(serialize_agent_roles(&parsed).contains("\"external\""));
    }

    #[test]
    fn version_three_adds_per_role_max_tokens() {
        let parsed = parse_agent_roles(
            r#"{"version": 3, "roles": {
                "boss": {"model": "gpt-5.2", "max_tokens": 8192},
                "code": {"model": "claude-sonnet-4.6"},
                "debug": {"model": "deepseek-r1:free", "max_tokens": 131072}
            }}"#,
        )
        .unwrap();
        assert_eq!(parsed.roles["boss"].max_tokens, Some(8192));
        assert_eq!(parsed.roles["code"].max_tokens, None);
        assert_eq!(parsed.roles["debug"].max_tokens, Some(131_072));
        assert_eq!(parsed.role_max_tokens("boss"), Some(8192));
        assert_eq!(parsed.role_max_tokens("code"), None);
        assert_eq!(parsed.role_max_tokens("missing"), None);
        // Round-trip through the writer keeps the values.
        let reparsed = parse_agent_roles(&serialize_agent_roles(&parsed)).unwrap();
        assert_eq!(parsed, reparsed);
        assert!(serialize_agent_roles(&parsed).contains("\"max_tokens\": 8192"));
        // A map without the key stays minimal: no max_tokens written.
        let plain = parse_agent_roles(
            r#"{"version": 3, "roles": {"code": {"model": "claude-sonnet-4.6"}}}"#,
        )
        .unwrap();
        assert!(!serialize_agent_roles(&plain).contains("max_tokens"));
    }

    #[test]
    fn version_three_rejects_bad_max_tokens() {
        for (doc, needle) in [
            // Zero is not "unlimited": an unset value means the default.
            (
                r#"{"version": 3, "roles": {"code": {"model": "x", "max_tokens": 0}}}"#,
                "max_tokens must be 1..=131072",
            ),
            // Above the bound is an error, never a silent clamp.
            (
                r#"{"version": 3, "roles": {"code": {"model": "x", "max_tokens": 131073}}}"#,
                "max_tokens must be 1..=131072",
            ),
            (
                r#"{"version": 3, "roles": {"code": {"model": "x", "max_tokens": 4294967296}}}"#,
                "`max_tokens` must be 1..=131072",
            ),
            // A negative number fails at the schema layer, not as a
            // silently reinterpreted value.
            (
                r#"{"version": 3, "roles": {"code": {"model": "x", "max_tokens": -1}}}"#,
                "must be a non-negative integer",
            ),
            // A non-integer is a schema error too.
            (
                r#"{"version": 3, "roles": {"code": {"model": "x", "max_tokens": "8192"}}}"#,
                "must be a non-negative integer",
            ),
            // max_tokens is a version 3 feature.
            (
                r#"{"version": 2, "roles": {"code": {"model": "x", "max_tokens": 8192}}}"#,
                "max_tokens needs schema version 3",
            ),
            (
                r#"{"version": 1, "roles": {"code": {"model": "x", "max_tokens": 8192}}}"#,
                "max_tokens needs schema version 3",
            ),
        ] {
            let err = parse_agent_roles(doc).unwrap_err();
            assert!(err.contains(needle), "doc {doc} -> {err}");
        }
    }

    #[test]
    fn version_three_adds_per_role_temperature() {
        let parsed = parse_agent_roles(
            r#"{"version": 3, "roles": {
                "boss": {"model": "qwen/qwen4-35b-a3b", "temperature": 0.7},
                "code": {"model": "x", "temperature": 0},
                "debug": {"model": "y", "temperature": 2}
            }}"#,
        )
        .unwrap();
        assert_eq!(parsed.role_temperature_milli("boss"), Some(700));
        assert_eq!(parsed.role_temperature_milli("code"), Some(0));
        assert_eq!(parsed.role_temperature_milli("debug"), Some(2000));
        assert_eq!(parsed.role_temperature_milli("judge"), None);
        let written = serialize_agent_roles(&parsed);
        assert!(written.contains("\"temperature\": 0.7"), "{written}");
        assert!(written.contains("\"temperature\": 0"), "{written}");
        // Round-trip is exact.
        assert_eq!(parse_agent_roles(&written).unwrap(), parsed);
        // A map without the key stays minimal.
        let plain =
            parse_agent_roles(r#"{"version": 3, "roles": {"code": {"model": "x"}}}"#).unwrap();
        assert!(!serialize_agent_roles(&plain).contains("temperature"));
    }

    #[test]
    fn version_three_rejects_bad_temperature() {
        for bad in ["-0.1", "2.1", "0.1234", "\"warm\"", "true"] {
            let text = format!(
                r#"{{"version": 3, "roles": {{"code": {{"model": "x", "temperature": {bad}}}}}}}"#
            );
            assert!(
                parse_agent_roles(&text).is_err(),
                "temperature {bad} must fail"
            );
        }
        // v2 files do not know the key.
        assert!(parse_agent_roles(
            r#"{"version": 2, "roles": {"code": {"model": "x", "temperature": 0.7}}}"#
        )
        .is_err());
    }

    #[test]
    fn set_role_preserves_per_role_max_tokens() {
        let mut roles = parse_agent_roles(
            r#"{"version": 3, "roles": {"code": {"model": "a", "max_tokens": 8192}}}"#,
        )
        .unwrap();
        roles.set_role(Role::Code, "b", ReasoningEffort::Auto);
        assert_eq!(roles.roles["code"].model, "b");
        assert_eq!(roles.roles["code"].max_tokens, Some(8192));
    }

    #[test]
    fn version_three_adds_per_role_call_timeout_ms() {
        // ADR-065: optional per-role per-call timeout inside schema v3.
        let parsed = parse_agent_roles(
            r#"{"version": 3, "roles": {
                "boss": {"model": "gpt-5.2", "call_timeout_ms": 60000},
                "code": {"model": "claude-sonnet-4.6"},
                "debug": {"model": "deepseek-r1:free", "call_timeout_ms": 600000}
            }}"#,
        )
        .unwrap();
        assert_eq!(parsed.roles["boss"].call_timeout_ms, Some(60_000));
        assert_eq!(parsed.roles["code"].call_timeout_ms, None);
        assert_eq!(parsed.roles["debug"].call_timeout_ms, Some(600_000));
        assert_eq!(parsed.role_call_timeout_ms("boss"), Some(60_000));
        assert_eq!(parsed.role_call_timeout_ms("code"), None);
        assert_eq!(parsed.role_call_timeout_ms("missing"), None);
        // Round-trip through the writer keeps the values.
        let reparsed = parse_agent_roles(&serialize_agent_roles(&parsed)).unwrap();
        assert_eq!(parsed, reparsed);
        assert!(serialize_agent_roles(&parsed).contains("\"call_timeout_ms\": 60000"));
        // A map without the key stays minimal: no call_timeout_ms
        // written, and a pre-ADR-065 v3 map parses unchanged.
        let plain = parse_agent_roles(
            r#"{"version": 3, "roles": {"code": {"model": "claude-sonnet-4.6", "max_tokens": 8192}}}"#,
        )
        .unwrap();
        assert_eq!(plain.roles["code"].call_timeout_ms, None);
        assert!(!serialize_agent_roles(&plain).contains("call_timeout_ms"));
        // set_role preserves it, like max_tokens.
        let mut roles = parsed;
        roles.set_role(Role::Boss, "other-model", ReasoningEffort::Auto);
        assert_eq!(roles.roles["boss"].call_timeout_ms, Some(60_000));
    }

    #[test]
    fn version_three_rejects_bad_call_timeout_ms() {
        for (doc, needle) in [
            // Zero is not "no timeout": an unset value means the default.
            (
                r#"{"version": 3, "roles": {"code": {"model": "x", "call_timeout_ms": 0}}}"#,
                "call_timeout_ms must be 10000..=600000",
            ),
            // Seconds typed into a milliseconds field: refused, not
            // reinterpreted or clamped up to the floor.
            (
                r#"{"version": 3, "roles": {"code": {"model": "x", "call_timeout_ms": 180}}}"#,
                "call_timeout_ms must be 10000..=600000",
            ),
            (
                r#"{"version": 3, "roles": {"code": {"model": "x", "call_timeout_ms": 9999}}}"#,
                "call_timeout_ms must be 10000..=600000",
            ),
            // Above the bound is an error, never a silent clamp.
            (
                r#"{"version": 3, "roles": {"code": {"model": "x", "call_timeout_ms": 600001}}}"#,
                "call_timeout_ms must be 10000..=600000",
            ),
            (
                r#"{"version": 3, "roles": {"code": {"model": "x", "call_timeout_ms": -1}}}"#,
                "must be a non-negative integer",
            ),
            (
                r#"{"version": 3, "roles": {"code": {"model": "x", "call_timeout_ms": "60000"}}}"#,
                "must be a non-negative integer",
            ),
            // call_timeout_ms is a version 3 feature.
            (
                r#"{"version": 2, "roles": {"code": {"model": "x", "call_timeout_ms": 60000}}}"#,
                "call_timeout_ms needs schema version 3",
            ),
            (
                r#"{"version": 1, "roles": {"code": {"model": "x", "call_timeout_ms": 60000}}}"#,
                "call_timeout_ms needs schema version 3",
            ),
        ] {
            let err = parse_agent_roles(doc).unwrap_err();
            assert!(err.contains(needle), "doc {doc} -> {err}");
        }
        // The boundary values parse.
        for ok in [10_000, 600_000] {
            let doc = format!(
                r#"{{"version": 3, "roles": {{"code": {{"model": "x", "call_timeout_ms": {ok}}}}}}}"#
            );
            assert_eq!(
                parse_agent_roles(&doc).unwrap().roles["code"].call_timeout_ms,
                Some(ok)
            );
        }
    }

    #[test]
    fn transport_retry_budget_limit_parses_bounds_and_round_trips() {
        // ADR-091: absent means the 180 s default and stays absent
        // from the serialized map (old documents unchanged); an
        // explicit value round-trips; out-of-range and pre-v3
        // documents fail closed.
        let plain =
            parse_agent_roles(r#"{"version": 3, "roles": {"code": {"model": "x"}}}"#).unwrap();
        assert_eq!(
            plain.limits.transport_retry_budget_ms,
            DEFAULT_TRANSPORT_RETRY_BUDGET_MS
        );
        assert!(
            !serialize_agent_roles(&plain).contains("transport_retry_budget_ms"),
            "{}",
            serialize_agent_roles(&plain)
        );
        let doc = r#"{"version": 3, "roles": {"code": {"model": "x"}},
            "limits": {"transport_retry_budget_ms": 60000}}"#;
        let parsed = parse_agent_roles(doc).unwrap();
        assert_eq!(parsed.limits.transport_retry_budget_ms, 60_000);
        let serialized = serialize_agent_roles(&parsed);
        assert!(
            serialized.contains("\"transport_retry_budget_ms\": 60000"),
            "{serialized}"
        );
        assert_eq!(parse_agent_roles(&serialized).unwrap(), parsed);
        for (doc, needle) in [
            (
                r#"{"version": 3, "roles": {}, "limits": {"transport_retry_budget_ms": 9999}}"#,
                "transport_retry_budget_ms` must be 10000..=600000",
            ),
            (
                r#"{"version": 3, "roles": {}, "limits": {"transport_retry_budget_ms": 600001}}"#,
                "transport_retry_budget_ms` must be 10000..=600000",
            ),
            (
                r#"{"version": 2, "roles": {}, "limits": {"transport_retry_budget_ms": 60000}}"#,
                "needs schema version 3",
            ),
        ] {
            let err = parse_agent_roles(doc).unwrap_err();
            assert!(err.contains(needle), "doc {doc} -> {err}");
        }
        for ok in [10_000, 600_000] {
            let doc = format!(
                r#"{{"version": 3, "roles": {{}}, "limits": {{"transport_retry_budget_ms": {ok}}}}}"#
            );
            assert_eq!(
                parse_agent_roles(&doc)
                    .unwrap()
                    .limits
                    .transport_retry_budget_ms,
                ok
            );
        }
    }

    #[test]
    fn version_three_adds_per_role_tier_pin() {
        // ADR-081: the pin parses, round-trips through the
        // serializer, and survives set_role; an unset tier stays
        // absent from the serialized map.
        let doc = r#"{"version": 3, "roles": {
            "code": {"model": "x", "tier": "weak"},
            "debug": {"model": "y", "tier": "strong"},
            "boss": {"model": "z"}}}"#;
        let mut roles = parse_agent_roles(doc).unwrap();
        assert_eq!(roles.role_tier("code"), Some(StrengthTier::Weak));
        assert_eq!(roles.role_tier("debug"), Some(StrengthTier::Strong));
        assert_eq!(roles.role_tier("boss"), None);
        let serialized = serialize_agent_roles(&roles);
        assert!(serialized.contains("\"tier\": \"weak\""), "{serialized}");
        assert!(serialized.contains("\"tier\": \"strong\""), "{serialized}");
        let reparsed = parse_agent_roles(&serialized).unwrap();
        assert_eq!(reparsed, roles);
        roles.set_role(Role::Code, "other", ReasoningEffort::Auto);
        assert_eq!(roles.role_tier("code"), Some(StrengthTier::Weak));
    }

    #[test]
    fn limits_sandbox_mode_parses_round_trips_and_fails_closed() {
        let doc = r#"{"version": 3, "roles": {"code": {"model": "x"}},
            "limits": {"sandbox_mode": "read-only"}}"#;
        let roles = parse_agent_roles(doc).unwrap();
        assert_eq!(roles.limits.sandbox_mode, SandboxMode::ReadOnly);
        let serialized = serialize_agent_roles(&roles);
        assert!(
            serialized.contains("\"sandbox_mode\": \"read-only\""),
            "{serialized}"
        );
        assert_eq!(parse_agent_roles(&serialized).unwrap(), roles);
        // Default stays absent from the serialized map.
        let plain = parse_agent_roles(r#"{"version": 3, "roles": {}}"#).unwrap();
        assert_eq!(plain.limits.sandbox_mode, SandboxMode::WorkspaceWrite);
        assert!(!serialize_agent_roles(&plain).contains("sandbox_mode"));
        for bad in [
            r#"{"version": 3, "roles": {}, "limits": {"sandbox_mode": "full"}}"#,
            r#"{"version": 3, "roles": {}, "limits": {"sandbox_mode": 1}}"#,
            r#"{"version": 2, "roles": {}, "limits": {"sandbox_mode": "read-only"}}"#,
        ] {
            assert!(parse_agent_roles(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn limits_test_selection_parses_round_trips_and_fails_closed() {
        let doc = r#"{"version": 3, "roles": {},
            "limits": {"test_selection": "always_full"}}"#;
        let roles = parse_agent_roles(doc).unwrap();
        assert!(roles.limits.test_selection_always_full);
        let serialized = serialize_agent_roles(&roles);
        assert!(
            serialized.contains("\"test_selection\": \"always_full\""),
            "{serialized}"
        );
        assert_eq!(parse_agent_roles(&serialized).unwrap(), roles);
        let plain = parse_agent_roles(r#"{"version": 3, "roles": {}}"#).unwrap();
        assert!(!plain.limits.test_selection_always_full);
        assert!(!serialize_agent_roles(&plain).contains("test_selection"));
        for bad in [
            r#"{"version": 3, "roles": {}, "limits": {"test_selection": "some"}}"#,
            r#"{"version": 3, "roles": {}, "limits": {"test_selection": 1}}"#,
            r#"{"version": 2, "roles": {}, "limits": {"test_selection": "graph"}}"#,
        ] {
            assert!(parse_agent_roles(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn limits_baseline_parses_round_trips_and_fails_closed() {
        let doc = r#"{"version": 3, "roles": {},
            "limits": {"baseline": "off"}}"#;
        let roles = parse_agent_roles(doc).unwrap();
        assert!(roles.limits.baseline_off);
        let serialized = serialize_agent_roles(&roles);
        assert!(serialized.contains("\"baseline\": \"off\""), "{serialized}");
        assert_eq!(parse_agent_roles(&serialized).unwrap(), roles);
        let plain = parse_agent_roles(r#"{"version": 3, "roles": {}}"#).unwrap();
        assert!(!plain.limits.baseline_off);
        assert!(!serialize_agent_roles(&plain).contains("baseline"));
        let auto =
            parse_agent_roles(r#"{"version": 3, "roles": {}, "limits": {"baseline": "auto"}}"#)
                .unwrap();
        assert!(!auto.limits.baseline_off);
        for bad in [
            r#"{"version": 3, "roles": {}, "limits": {"baseline": "some"}}"#,
            r#"{"version": 3, "roles": {}, "limits": {"baseline": 1}}"#,
            r#"{"version": 2, "roles": {}, "limits": {"baseline": "off"}}"#,
        ] {
            assert!(parse_agent_roles(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn limits_gate_exclude_packages_parses_round_trips_and_fails_closed() {
        let doc = r#"{"version": 3, "roles": {},
            "limits": {"gate_exclude_packages": ["va-desktop", "va-desktop"]}}"#;
        let roles = parse_agent_roles(doc).unwrap();
        assert_eq!(roles.limits.gate_exclude_packages, vec!["va-desktop"]);
        let serialized = serialize_agent_roles(&roles);
        assert!(
            serialized.contains("\"gate_exclude_packages\""),
            "{serialized}"
        );
        assert_eq!(parse_agent_roles(&serialized).unwrap(), roles);
        let plain = parse_agent_roles(r#"{"version": 3, "roles": {}}"#).unwrap();
        assert!(plain.limits.gate_exclude_packages.is_empty());
        assert!(!serialize_agent_roles(&plain).contains("gate_exclude_packages"));
        for bad in [
            r#"{"version": 3, "roles": {}, "limits": {"gate_exclude_packages": "va-desktop"}}"#,
            r#"{"version": 3, "roles": {}, "limits": {"gate_exclude_packages": [""]}}"#,
            r#"{"version": 3, "roles": {}, "limits": {"gate_exclude_packages": ["a; rm -rf ."]}}"#,
            r#"{"version": 3, "roles": {}, "limits": {"gate_exclude_packages": ["a b"]}}"#,
            r#"{"version": 2, "roles": {}, "limits": {"gate_exclude_packages": ["va-desktop"]}}"#,
        ] {
            assert!(parse_agent_roles(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn version_three_rejects_bad_tier() {
        for (doc, needle) in [
            (
                r#"{"version": 3, "roles": {"code": {"model": "x", "tier": "huge"}}}"#,
                "unknown tier `huge`",
            ),
            (
                r#"{"version": 3, "roles": {"code": {"model": "x", "tier": 3}}}"#,
                "`tier` must be a string",
            ),
            (
                r#"{"version": 2, "roles": {"code": {"model": "x", "tier": "weak"}}}"#,
                "tier needs schema version 3",
            ),
        ] {
            let err = parse_agent_roles(doc).unwrap_err();
            assert!(err.contains(needle), "doc {doc} -> {err}");
        }
    }

    #[test]
    fn version_three_rejects_bad_external_and_fallback_combinations() {
        for (doc, needle) in [
            // Fallbacks are a version 3 feature.
            (
                r#"{"version": 2, "roles": {"code": {"model": "x", "fallbacks": ["y"]}}}"#,
                "fallbacks need schema version 3",
            ),
            // The external marker is a version 3 feature too.
            (
                r#"{"version": 1, "roles": {"boss": {"model": "external"}}}"#,
                "needs schema version 3",
            ),
            (
                r#"{"version": 2, "roles": {"boss": {"model": "external"}}}"#,
                "needs schema version 3",
            ),
            // An external role makes no model calls, so it cannot have a
            // chain to fall back from.
            (
                r#"{"version": 3, "roles": {"boss": {"model": "external", "fallbacks": ["y"]}}}"#,
                "cannot have fallbacks",
            ),
            // A fallback equal to the primary is a no-op, not a chain.
            (
                r#"{"version": 3, "roles": {"code": {"model": "x", "fallbacks": ["x"]}}}"#,
                "duplicates the primary",
            ),
            // The same fallback twice is a config mistake, not a chain.
            (
                r#"{"version": 3, "roles": {"code": {"model": "x", "fallbacks": ["y", "y"]}}}"#,
                "listed twice",
            ),
            // Six fallbacks is over the cap.
            (
                r#"{"version": 3, "roles": {"code": {"model": "x", "fallbacks": ["a", "b", "c", "d", "e", "f"]}}}"#,
                "max 5",
            ),
            (
                r#"{"version": 3, "roles": {"code": {"model": "x", "fallbacks": "y"}}}"#,
                "must be an array",
            ),
            (
                r#"{"version": 3, "roles": {"code": {"model": "x", "fallbacks": [""]}}}"#,
                "empty fallback",
            ),
            (
                r#"{"version": 3, "roles": {"code": {"model": "x", "fallbacks": ["a b"]}}}"#,
                "contains whitespace",
            ),
        ] {
            let err = parse_agent_roles(doc).unwrap_err();
            assert!(err.contains(needle), "doc {doc} -> {err}");
        }
    }

    #[test]
    fn set_role_preserves_fallbacks_but_clears_them_on_external() {
        let mut roles = parse_agent_roles(
            r#"{"version": 3, "roles": {"code": {"model": "a", "fallbacks": ["b", "c"]}}}"#,
        )
        .unwrap();
        roles.set_role(Role::Code, "d", ReasoningEffort::Auto);
        assert_eq!(roles.roles["code"].fallbacks, vec!["b", "c"]);
        roles.set_role(Role::Code, EXTERNAL_MODEL, ReasoningEffort::Auto);
        assert!(roles.roles["code"].is_external());
        assert!(roles.roles["code"].fallbacks.is_empty());
        roles.set_fallbacks(Role::Code, vec!["z".to_string()]);
        assert_eq!(roles.roles["code"].fallbacks, vec!["z"]);
    }

    #[test]
    fn local_targets_parse_validate_and_skip_the_router() {
        // ADR-113: `local:<model-id>` is a first-class role target;
        // the Router list never judges it, and the local catalogue
        // list is what doctor/pre-flight check instead.
        let roles = parse_agent_roles(
            r#"{"version":3,"roles":{"chat":{"model":"local:qwen3-1.7b","fallbacks":["cloud-free","local:phi-4"]},"code":{"model":"cloud-free"}}}"#,
        )
        .unwrap();
        let chat = roles.roles.get("chat").unwrap();
        assert!(chat.is_local());
        assert_eq!(chat.local_model_id(), Some("qwen3-1.7b"));
        assert_eq!(
            local_role_targets(&roles),
            vec![
                ("chat".to_string(), "qwen3-1.7b".to_string(), false),
                ("chat".to_string(), "phi-4".to_string(), true),
            ]
        );
        // Router validation sees only the plain ids.
        let advertised = vec![GatewayModel {
            id: "cloud-free".to_string(),
            ..Default::default()
        }];
        let results = validate_against_router(&roles, &advertised);
        assert_eq!(results.len(), 2, "{results:?}");
        assert!(results.iter().all(|v| matches!(
            v,
            RoleValidation::Ok { .. } | RoleValidation::OkFallback { .. }
        )));
        // Local is zero-cost by construction.
        assert!(is_free_model("local:qwen3-1.7b", &[]));
        // Round-trip keeps the prefix verbatim.
        let reparsed = parse_agent_roles(&serialize_agent_roles(&roles)).unwrap();
        assert_eq!(reparsed, roles);

        // Fail-closed shapes: empty inner id, and the marker in an
        // older schema version.
        for bad in [
            r#"{"version":3,"roles":{"chat":{"model":"local:"}}}"#,
            r#"{"version":3,"roles":{"chat":{"model":"cloud","fallbacks":["local:"]}}}"#,
            r#"{"version":2,"roles":{"chat":{"model":"local:qwen3-1.7b"}}}"#,
        ] {
            assert!(parse_agent_roles(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn router_validation_skips_external_and_checks_fallbacks() {
        let roles = parse_agent_roles(
            r#"{"version": 3, "roles": {
                "boss": {"model": "external"},
                "code": {"model": "claude-sonnet-4.6", "fallbacks": ["qwen3-coder:free", "nope-model"]},
                "debug": {"model": "ghost"}
            }}"#,
        )
        .unwrap();
        let advertised = vec![
            GatewayModel {
                id: "claude-sonnet-4.6".to_string(),
                effort_levels: None,
                members: None,
                price_micros: None,
                ..Default::default()
            },
            GatewayModel {
                id: "qwen3-coder:free".to_string(),
                effort_levels: None,
                members: None,
                price_micros: None,
                ..Default::default()
            },
        ];
        let results = validate_against_router(&roles, &advertised);
        // No entry for the external boss; code primary ok, first fallback
        // ok, second fallback unknown; debug primary unknown.
        assert_eq!(results.len(), 4);
        assert!(matches!(results[0], RoleValidation::Ok { .. }));
        assert!(matches!(results[1], RoleValidation::OkFallback { .. }));
        assert!(matches!(results[2], RoleValidation::UnknownFallback { .. }));
        assert!(matches!(results[3], RoleValidation::UnknownModel { .. }));
    }

    #[test]
    fn default_cost_cap_is_one_dollar_not_unlimited() {
        assert_eq!(DEFAULT_MAX_COST_MICROS, 1_000_000);
        assert_eq!(AgentLimits::default().max_cost_micros, 1_000_000);
    }

    #[test]
    fn minimal_document_uses_defaults() {
        let parsed = parse_agent_roles(r#"{"version": 1}"#).unwrap();
        assert!(parsed.roles.is_empty());
        assert_eq!(parsed.limits, AgentLimits::default());
    }

    #[test]
    fn hermes_alias_normalizes_to_agent() {
        let parsed =
            parse_agent_roles(r#"{"version": 1, "roles": {"hermes": {"model": "x"}}}"#).unwrap();
        assert!(parsed.roles.contains_key("agent"));
        assert!(!parsed.roles.contains_key("hermes"));
    }

    #[test]
    fn malformed_shapes_that_used_to_apply_silently_now_refuse() {
        // ADR-182 hostile config shapes.
        for (doc, needle) in [
            // One role, two spellings: second overwrote first.
            (
                r#"{"version": 3, "roles": {"Boss": {"model": "a"}, "boss": {"model": "b"}}}"#,
                "written twice",
            ),
            (
                r#"{"version": 3, "roles": {"hermes": {"model": "a"}, "agent": {"model": "b"}}}"#,
                "written twice",
            ),
            // `external` as a fallback rode to the Router.
            (
                r#"{"version": 3, "roles": {"code": {"model": "a", "fallbacks": ["external"]}}}"#,
                "not a model",
            ),
            // Version 2 keys in a version 1 file applied.
            (
                r#"{"version": 1, "roles": {"code": {"model": "a", "tools": {"patch": false}}}}"#,
                "needs schema version 2",
            ),
            (
                r#"{"version": 1, "roles": {"code": {"model": "a", "max_cost_micros": 5}}}"#,
                "needs schema version 2",
            ),
        ] {
            let error = parse_agent_roles(doc).unwrap_err();
            assert!(error.contains(needle), "{doc} -> {error}");
        }
        // Padded/duplicate known-failing names normalize so
        // the declared exclusion can actually match.
        let parsed = parse_agent_roles(
            r#"{"version": 3, "limits": {"known_failing_tests": ["  test_a ", "test_a", "test_b"]}}"#,
        )
        .unwrap();
        assert_eq!(
            parsed.limits.known_failing_tests,
            vec!["test_a".to_string(), "test_b".to_string()]
        );
    }

    #[test]
    fn rejects_unknown_role_unknown_effort_empty_model_and_stray_keys() {
        for (doc, needle) in [
            (
                r#"{"version": 1, "roles": {"boss2": {"model": "x"}}}"#,
                "unknown role",
            ),
            (
                r#"{"version": 1, "roles": {"boss": {"model": "x", "effort": "ultra"}}}"#,
                "unknown effort",
            ),
            (
                r#"{"version": 1, "roles": {"boss": {"model": "  "}}}"#,
                "empty `model`",
            ),
            (
                r#"{"version": 1, "roles": {"boss": {"model": "a b"}}}"#,
                "whitespace",
            ),
            (
                r#"{"version": 1, "roles": {"boss": {"model": "x", "provider": "y"}}}"#,
                "unknown key",
            ),
            (
                r#"{"version": 2, "roles": {"boss": {"model": "x", "tools": {"shell": true}}}}"#,
                "unknown tool",
            ),
            (
                r#"{"version": 2, "roles": {"boss": {"model": "x", "tools": {"patch": "yes"}}}}"#,
                "must be a boolean",
            ),
            (
                r#"{"version": 2, "roles": {"boss": {"model": "x", "max_cost_micros": -1}}}"#,
                "non-negative integer",
            ),
            (
                r#"{"version": 1, "surprise": true}"#,
                "unknown top-level key",
            ),
            (r#"{"version": 4}"#, "unsupported version"),
            (r#"{"roles": {}}"#, "`version` is required"),
            (r#"{"version": 1, "limits": {"max_steps": 0}}"#, "max_steps"),
            (
                r#"{"version": 1, "limits": {"max_steps": 1001}}"#,
                "max_steps",
            ),
            (r#"{"version": 1, "limits": {"max_depth": 9}}"#, "max_depth"),
            (
                r#"{"version": 1, "limits": {"run_timeout_ms": 10}}"#,
                "run_timeout_ms",
            ),
            (
                r#"{"version": 1, "limits": {"surprise": 1}}"#,
                "unknown limit",
            ),
        ] {
            let err = parse_agent_roles(doc).unwrap_err();
            assert!(err.contains(needle), "doc {doc} -> {err}");
        }
    }

    #[test]
    fn serialize_round_trips() {
        let parsed = parse_agent_roles(valid_doc()).unwrap();
        let reparsed = parse_agent_roles(&serialize_agent_roles(&parsed)).unwrap();
        assert_eq!(parsed, reparsed);
        // The effort is always written, even when `auto`.
        assert!(serialize_agent_roles(&parsed).contains("\"effort\": \"auto\""));
    }

    #[test]
    fn save_and_load_round_trip() {
        let dir =
            std::env::temp_dir().join(format!("va_agent_roles_roundtrip-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join(".ai")).unwrap();
        assert!(load_agent_roles(&dir).unwrap().is_none());
        let parsed = parse_agent_roles(valid_doc()).unwrap();
        save_agent_roles(&dir, &parsed).unwrap();
        assert_eq!(load_agent_roles(&dir).unwrap().unwrap(), parsed);
        let _ = std::fs::remove_dir_all(&dir);
        // Uninitialised workspace: the error names the fix,
        // never a bare OS error (ADR-154 cold-drive).
        std::fs::create_dir_all(&dir).unwrap();
        let err = save_agent_roles(&dir, &parsed).unwrap_err();
        assert!(err.contains("not initialised"), "{err}");
        assert!(err.contains("init"), "{err}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn engine_tool_policy_binds_restrictions_and_refuses_invalid_map() {
        // ADR-620: registration in the role map must reach
        // every engine surface; absent map means defaults, a
        // stated restriction binds, an invalid map refuses
        // instead of running unrestricted.
        let dir = std::env::temp_dir().join(format!(
            "va_agent_roles_policy-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join(".ai")).unwrap();
        let (scopes, sandbox) = engine_tool_policy(&dir).unwrap();
        assert_eq!(scopes["code"], RoleScope::new(true, false));
        assert_eq!(scopes["boss"], RoleScope::read_only());
        assert_eq!(sandbox, SandboxMode::default());
        std::fs::write(
            dir.join(".ai/agent_roles.json"),
            r#"{"version":3,"roles":{"code":{"model":"m","tools":{"patch":false,"verify":false}}},"limits":{"sandbox_mode":"read-only"}}"#,
        )
        .unwrap();
        let (scopes, sandbox) = engine_tool_policy(&dir).unwrap();
        assert_eq!(scopes["code"], RoleScope::read_only());
        assert_eq!(sandbox, SandboxMode::ReadOnly);
        std::fs::write(dir.join(".ai/agent_roles.json"), "not json").unwrap();
        assert!(engine_tool_policy(&dir).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn load_refuses_misplaced_role_map_instead_of_defaults() {
        // ADR-417: a stated role map at the workspace root, or
        // under a hyphen, case-variant, or backup name inside
        // `.ai/`, used to load as absent, so doctor certified
        // defaults while the stated models never bound, even
        // beside a coherent canonical map read as the whole.
        let dir =
            std::env::temp_dir().join(format!("va_agent_roles_misplaced-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join(".ai")).unwrap();
        let parsed = parse_agent_roles(valid_doc()).unwrap();
        save_agent_roles(&dir, &parsed).unwrap();
        std::fs::write(dir.join(".ai/notes.txt"), "stray").unwrap();
        assert_eq!(load_agent_roles(&dir).unwrap().unwrap(), parsed);
        for (stated, shown) in [
            ("agent_roles.json", "`agent_roles.json`"),
            (".ai/agent-roles.json", "`.ai/agent-roles.json`"),
            (".ai/Agent_Roles.JSON", "`.ai/Agent_Roles.JSON`"),
            (".ai/agent_roles.json.bak", "`.ai/agent_roles.json.bak`"),
        ] {
            // On a case-insensitive filesystem a case-variant
            // name inside .ai/ is the canonical file itself.
            if cfg!(windows)
                && stated.to_ascii_lowercase().starts_with(".ai/")
                && stated != stated.to_ascii_lowercase()
                && !stated.contains('-')
                && !stated.contains(".bak")
            {
                continue;
            }
            std::fs::write(dir.join(stated), valid_doc()).unwrap();
            let err = load_agent_roles(&dir).unwrap_err();
            assert!(err.contains(shown), "{stated} -> {err}");
            assert!(err.contains(".ai/agent_roles.json"), "{stated} -> {err}");
            std::fs::remove_file(dir.join(stated)).unwrap();
        }
        // A folder wearing a misplaced name states a map too.
        std::fs::create_dir(dir.join(".ai/agent-roles.json")).unwrap();
        assert!(load_agent_roles(&dir).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn router_validation_flags_unknown_models() {
        let roles = parse_agent_roles(valid_doc()).unwrap();
        let advertised = vec![
            GatewayModel {
                id: "gpt-5.2".to_string(),
                effort_levels: None,
                members: None,
                price_micros: None,
                ..Default::default()
            },
            GatewayModel {
                id: "claude-sonnet-4.6".to_string(),
                effort_levels: None,
                members: None,
                price_micros: None,
                ..Default::default()
            },
        ];
        let results = validate_against_router(&roles, &advertised);
        assert_eq!(results.len(), 3);
        assert!(matches!(results[0], RoleValidation::Ok { .. }));
        assert!(matches!(results[1], RoleValidation::Ok { .. }));
        assert!(matches!(results[2], RoleValidation::UnknownModel { .. }));
    }

    #[test]
    fn free_detection_covers_suffix_and_combo_membership() {
        let advertised = vec![
            GatewayModel {
                id: "daily-free".to_string(),
                effort_levels: None,
                members: Some(vec!["some-model".to_string()]),
                price_micros: None,
                ..Default::default()
            },
            GatewayModel {
                id: "other:free".to_string(),
                effort_levels: None,
                members: None,
                price_micros: None,
                ..Default::default()
            },
        ];
        assert!(is_free_model("other:free", &advertised));
        assert!(is_free_model("daily-free", &advertised));
        assert!(is_free_model("some-model", &advertised));
        assert!(!is_free_model("gpt-5.2", &advertised));
    }

    /// Save the ambient depth and restore it on drop (ADR-369):
    /// the old shape removed the variable inline between asserts,
    /// so a panic leaked the planted value into the rest of the
    /// process and a passing run destroyed an ambient depth the
    /// suite was started under. No other va-core test reads the
    /// variable, so no lock is taken; the guard is panic safety
    /// and ambient preservation, not mutual exclusion.
    struct DepthEnvGuard {
        previous: Option<std::ffi::OsString>,
    }

    impl DepthEnvGuard {
        fn capture() -> Self {
            Self {
                previous: std::env::var_os(AGENT_DEPTH_ENV),
            }
        }

        fn set(&self, value: &str) {
            std::env::set_var(AGENT_DEPTH_ENV, value);
        }

        fn remove(&self) {
            std::env::remove_var(AGENT_DEPTH_ENV);
        }
    }

    impl Drop for DepthEnvGuard {
        fn drop(&mut self) {
            match &self.previous {
                Some(value) => std::env::set_var(AGENT_DEPTH_ENV, value),
                None => std::env::remove_var(AGENT_DEPTH_ENV),
            }
        }
    }

    #[test]
    fn depth_check_refuses_at_the_limit() {
        let depth_env = DepthEnvGuard::capture();
        depth_env.set("1");
        assert!(check_depth(1).is_err());
        assert_eq!(check_depth(2).unwrap(), 2);
        depth_env.remove();
        assert_eq!(check_depth(1).unwrap(), 1);
        // ADR-205: a malformed depth refuses, never reads as 0.
        depth_env.set("garbage");
        let err = check_depth(5).unwrap_err();
        assert!(err.contains("VIBE_ASSEMBLY_DEPTH"), "{err}");
        assert_eq!(current_depth(), u32::MAX);
    }

    #[test]
    fn depth_parse_is_fail_closed() {
        assert_eq!(parse_depth(None), Ok(0));
        assert_eq!(parse_depth(Some("")), Ok(0));
        assert_eq!(parse_depth(Some("  ")), Ok(0));
        assert_eq!(parse_depth(Some("0")), Ok(0));
        assert_eq!(parse_depth(Some(" 2 ")), Ok(2));
        for bad in ["garbage", "+1", "-1", "1.0", "99999999999999999999"] {
            assert!(parse_depth(Some(bad)).is_err(), "{bad:?}");
        }
    }
}
