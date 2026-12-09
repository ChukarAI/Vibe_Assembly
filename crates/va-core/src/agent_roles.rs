//! Agent role map: which model (and reasoning effort) drives each planner
//! role when an external agent drives Assembly.
//!
//! The file is `.ai/agent_roles.json`, schema version 2:
//!
//! ```json
//! {
//!   "version": 2,
//!   "roles": {
//!     "boss":  { "model": "gpt-5.2", "effort": "high", "max_cost_micros": 500000, "tools": { "patch": false, "verify": false } },
//!     "code":  { "model": "claude-sonnet-4.6" },
//!     "debug": { "model": "deepseek-r1:free" }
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
//!
//! `max_cost_micros: 0` in `limits` means "no cost cap" (the historical
//! behaviour, still honoured when an operator sets it explicitly); the
//! DEFAULT is a real cap — see [`DEFAULT_MAX_COST_MICROS`]. `max_depth`
//! bounds Assembly-in-Assembly recursion (see [`AGENT_DEPTH_ENV`]).

use std::collections::BTreeMap;
use std::path::Path;

use serde_json::Value;

use crate::knowledge::Role;
use crate::modes::ReasoningEffort;
use crate::router_client::GatewayModel;
use crate::runtime::AtomicStateSync;

/// File name (inside `.ai/`) holding the agent role map.
pub const AGENT_ROLES_FILE: &str = "agent_roles.json";
/// The schema version this build writes. Version 1 files still read
/// (they carry no per-role caps or tool scopes).
pub const AGENT_ROLES_VERSION: u32 = 2;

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
    /// notes but runs no shell; Chat only ever reads.
    pub fn default_for(role: &Role) -> Self {
        match role {
            Role::Boss => Self::read_only(),
            Role::Code => Self::new(true, false),
            Role::Debug => Self::new(true, true),
            Role::Judge => Self::read_only(),
            Role::Agent => Self::new(true, false),
            Role::Chat => Self::read_only(),
        }
    }
}

/// One role's model assignment.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RoleModel {
    pub model: String,
    pub effort: ReasoningEffort,
    /// Per-role spend cap in micro-dollars, when set. `None` means "no
    /// per-role cap" (the run-wide cap still applies); `Some(0)` also
    /// means no per-role cap.
    pub max_cost_micros: Option<u64>,
    /// Per-role tool scope override, when set. `None` means the role's
    /// default scope (see [`RoleScope::default_for`]).
    pub tools: Option<RoleScope>,
}

impl RoleModel {
    pub fn new(model: impl Into<String>) -> Self {
        Self {
            model: model.into(),
            effort: ReasoningEffort::Auto,
            max_cost_micros: None,
            tools: None,
        }
    }

    /// The effective tool scope for this assignment: the explicit override
    /// when present, else the role's default.
    pub fn scope_for(&self, role: &Role) -> RoleScope {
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
}

impl Default for AgentLimits {
    fn default() -> Self {
        Self {
            max_steps: DEFAULT_MAX_STEPS,
            max_cost_micros: DEFAULT_MAX_COST_MICROS,
            run_timeout_ms: DEFAULT_RUN_TIMEOUT_MS,
            max_depth: DEFAULT_MAX_DEPTH,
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

    /// Set a role's model and effort, preserving any per-role cap and tool
    /// scope the entry already has (the caller did not mention them).
    pub fn set_role(&mut self, role: Role, model: impl Into<String>, effort: ReasoningEffort) {
        let existing = self.roles.get(role.as_str());
        let entry = RoleModel {
            model: model.into(),
            effort,
            max_cost_micros: existing.and_then(|e| e.max_cost_micros),
            tools: existing.and_then(|e| e.tools),
        };
        self.roles.insert(role.as_str().to_string(), entry);
    }
}

/// Parse and validate the role-map document. Strict: any deviation from
/// the schema is an error naming the offending field.
pub fn parse_agent_roles(text: &str) -> Result<AgentRoles, String> {
    let value: Value =
        serde_json::from_str(text).map_err(|e| format!("invalid {AGENT_ROLES_FILE}: {e}"))?;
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
    if version != 1 && version != u64::from(AGENT_ROLES_VERSION) {
        return Err(format!(
            "invalid {AGENT_ROLES_FILE}: unsupported version {version} (expected 1 or {AGENT_ROLES_VERSION})"
        ));
    }

    let mut out = AgentRoles::default();

    if let Some(roles) = obj.get("roles") {
        let roles_obj = roles
            .as_object()
            .ok_or_else(|| format!("invalid {AGENT_ROLES_FILE}: `roles` must be an object"))?;
        for (key, entry) in roles_obj {
            let role = Role::parse(key).ok_or_else(|| {
                format!("invalid {AGENT_ROLES_FILE}: unknown role `{key}` (expected boss|code|debug|judge|agent|chat)")
            })?;
            let entry_obj = entry.as_object().ok_or_else(|| {
                format!("invalid {AGENT_ROLES_FILE}: role `{key}` must be an object")
            })?;
            for ekey in entry_obj.keys() {
                if !matches!(
                    ekey.as_str(),
                    "model" | "effort" | "max_cost_micros" | "tools"
                ) {
                    return Err(format!(
                        "invalid {AGENT_ROLES_FILE}: unknown key `{ekey}` in role `{key}`"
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
            if model.chars().any(char::is_whitespace) {
                return Err(format!(
                    "invalid {AGENT_ROLES_FILE}: role `{key}` model `{model}` contains whitespace"
                ));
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
            out.roles.insert(
                role.as_str().to_string(),
                RoleModel {
                    model: model.to_string(),
                    effort,
                    max_cost_micros,
                    tools,
                },
            );
        }
    }

    if let Some(limits) = obj.get("limits") {
        let limits_obj = limits
            .as_object()
            .ok_or_else(|| format!("invalid {AGENT_ROLES_FILE}: `limits` must be an object"))?;
        for (key, v) in limits_obj {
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
                    out.limits.max_steps = n as u32;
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
                "max_depth" => {
                    if n < 1 || n > u64::from(MAX_DEPTH_LIMIT) {
                        return Err(format!(
                            "invalid {AGENT_ROLES_FILE}: `max_depth` must be 1..={MAX_DEPTH_LIMIT}"
                        ));
                    }
                    out.limits.max_depth = n as u32;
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
/// absent one. Per-role caps and tool scopes are written only when set,
/// so a plain map stays minimal.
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
        if let Some(tools) = entry.tools {
            let mut t = serde_json::Map::new();
            t.insert("patch".to_string(), Value::Bool(tools.patch));
            t.insert("verify".to_string(), Value::Bool(tools.verify));
            e.insert("tools".to_string(), Value::Object(t));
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
    let mut root = serde_json::Map::new();
    root.insert("version".to_string(), Value::from(AGENT_ROLES_VERSION));
    root.insert("roles".to_string(), Value::Object(roles_json));
    root.insert("limits".to_string(), Value::Object(limits));
    serde_json::to_string_pretty(&Value::Object(root)).unwrap_or_default()
}

fn roles_path(root: &Path) -> std::path::PathBuf {
    root.join(".ai").join(AGENT_ROLES_FILE)
}

/// Load the role map for a workspace root. `Ok(None)` when the file is
/// absent (no overrides). A present-but-invalid file is an error.
pub fn load_agent_roles(root: &Path) -> Result<Option<AgentRoles>, String> {
    let path = roles_path(root);
    match std::fs::read_to_string(&path) {
        Ok(text) => parse_agent_roles(&text).map(Some),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(format!("cannot read {}: {e}", path.display())),
    }
}

/// Persist the role map atomically.
pub fn save_agent_roles(root: &Path, roles: &AgentRoles) -> Result<(), String> {
    let path = roles_path(root);
    AtomicStateSync::write_atomic(&path, serialize_agent_roles(roles).as_bytes())
        .map_err(|e| format!("cannot write {}: {e}", path.display()))
}

/// One role's validation outcome against a live Router model list.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RoleValidation {
    /// The model is advertised by the Router.
    Ok { role: String, model: String },
    /// The model is not in the advertised list.
    UnknownModel { role: String, model: String },
}

/// Check every mapped role against the Router's advertised models.
/// Returns one entry per mapped role, in role order.
pub fn validate_against_router(
    roles: &AgentRoles,
    advertised: &[GatewayModel],
) -> Vec<RoleValidation> {
    let ids: std::collections::HashSet<&str> = advertised.iter().map(|m| m.id.as_str()).collect();
    roles
        .roles
        .iter()
        .map(|(role, entry)| {
            if ids.contains(entry.model.as_str()) {
                RoleValidation::Ok {
                    role: role.clone(),
                    model: entry.model.clone(),
                }
            } else {
                RoleValidation::UnknownModel {
                    role: role.clone(),
                    model: entry.model.clone(),
                }
            }
        })
        .collect()
}

/// Free-model detection for Router-advertised ids: the `:free` suffix
/// (OpenRouter free tier) or membership in the Router's `daily-free` /
/// `free` combo.
pub fn is_free_model(id: &str, advertised: &[GatewayModel]) -> bool {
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

/// Current Assembly nesting depth from the environment. Absent or
/// unparseable counts as 0 (outside any run); see the [`AGENT_DEPTH_ENV`]
/// note — this is a guardrail, not a sandbox.
pub fn current_depth() -> u32 {
    std::env::var(AGENT_DEPTH_ENV)
        .ok()
        .and_then(|v| v.parse::<u32>().ok())
        .unwrap_or(0)
}

/// Refuse the run when the nesting depth already reached the configured
/// maximum. Returns the depth value the run must set for its children.
pub fn check_depth(max_depth: u32) -> Result<u32, String> {
    let depth = current_depth();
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
        // Round-trip through the writer keeps version 2 and the new keys.
        let reparsed = parse_agent_roles(&serialize_agent_roles(&parsed)).unwrap();
        assert_eq!(parsed, reparsed);
        assert!(serialize_agent_roles(&parsed).contains("\"version\": 2"));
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
            (r#"{"version": 3}"#, "unsupported version"),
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
        let dir = std::env::temp_dir().join("va_agent_roles_roundtrip");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join(".ai")).unwrap();
        assert!(load_agent_roles(&dir).unwrap().is_none());
        let parsed = parse_agent_roles(valid_doc()).unwrap();
        save_agent_roles(&dir, &parsed).unwrap();
        assert_eq!(load_agent_roles(&dir).unwrap().unwrap(), parsed);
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
            },
            GatewayModel {
                id: "claude-sonnet-4.6".to_string(),
                effort_levels: None,
                members: None,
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
            },
            GatewayModel {
                id: "other:free".to_string(),
                effort_levels: None,
                members: None,
            },
        ];
        assert!(is_free_model("other:free", &advertised));
        assert!(is_free_model("daily-free", &advertised));
        assert!(is_free_model("some-model", &advertised));
        assert!(!is_free_model("gpt-5.2", &advertised));
    }

    #[test]
    fn depth_check_refuses_at_the_limit() {
        // SAFETY: single-threaded test mutating process env; the crate has
        // no other test touching this variable.
        std::env::set_var(AGENT_DEPTH_ENV, "1");
        assert!(check_depth(1).is_err());
        assert_eq!(check_depth(2).unwrap(), 2);
        std::env::remove_var(AGENT_DEPTH_ENV);
        assert_eq!(check_depth(1).unwrap(), 1);
    }
}
