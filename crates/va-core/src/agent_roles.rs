//! Agent role map: which model (and reasoning effort) drives each planner
//! role when an external agent drives Assembly.
//!
//! The file is `.ai/agent_roles.json`, schema version 1:
//!
//! ```json
//! {
//!   "version": 1,
//!   "roles": {
//!     "boss":  { "model": "gpt-5.2", "effort": "high" },
//!     "code":  { "model": "claude-sonnet-4.6" },
//!     "debug": { "model": "deepseek-r1:free" }
//!   },
//!   "limits": {
//!     "max_steps": 50,
//!     "max_cost_micros": 0,
//!     "run_timeout_ms": 900000,
//!     "max_depth": 1
//!   }
//! }
//! ```
//!
//! Everything is fail-closed: an unknown role key, an unknown effort, an
//! empty model id, an out-of-range limit, or an unknown top-level key is a
//! hard error, never a silent fallback. An absent file is not an error —
//! it means "no overrides; resolve as before". `max_cost_micros: 0` means
//! "no cost cap" (the historical behaviour); any other value is enforced
//! by the live planner before every completion. `max_depth` bounds
//! Assembly-in-Assembly recursion (see [`AGENT_DEPTH_ENV`]).

use std::collections::BTreeMap;
use std::path::Path;

use serde_json::Value;

use crate::knowledge::Role;
use crate::modes::ReasoningEffort;
use crate::router_client::GatewayModel;
use crate::runtime::AtomicStateSync;

/// File name (inside `.ai/`) holding the agent role map.
pub const AGENT_ROLES_FILE: &str = "agent_roles.json";
/// The only schema version this build reads or writes.
pub const AGENT_ROLES_VERSION: u32 = 1;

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

/// Hard bounds for the limits, enforced on read. `max_steps` above 1000
/// is a runaway; a run deadline above one hour is a runaway; a depth
/// above 5 is a loop wearing a config file.
const MAX_STEPS_LIMIT: u32 = 1_000;
const MAX_RUN_TIMEOUT_MS: u64 = 3_600_000;
const MAX_DEPTH_LIMIT: u32 = 5;

/// One role's model assignment.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RoleModel {
    pub model: String,
    pub effort: ReasoningEffort,
}

impl RoleModel {
    pub fn new(model: impl Into<String>) -> Self {
        Self {
            model: model.into(),
            effort: ReasoningEffort::Auto,
        }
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
            max_cost_micros: 0,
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

    pub fn set_role(&mut self, role: Role, model: impl Into<String>, effort: ReasoningEffort) {
        self.roles.insert(
            role.as_str().to_string(),
            RoleModel {
                model: model.into(),
                effort,
            },
        );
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
    if version != u64::from(AGENT_ROLES_VERSION) {
        return Err(format!(
            "invalid {AGENT_ROLES_FILE}: unsupported version {version} (expected {AGENT_ROLES_VERSION})"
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
                if !matches!(ekey.as_str(), "model" | "effort") {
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
            out.roles.insert(
                role.as_str().to_string(),
                RoleModel {
                    model: model.to_string(),
                    effort,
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
/// absent one.
pub fn serialize_agent_roles(roles: &AgentRoles) -> String {
    let mut roles_json = serde_json::Map::new();
    for (role, entry) in &roles.roles {
        let mut e = serde_json::Map::new();
        e.insert("model".to_string(), Value::String(entry.model.clone()));
        e.insert(
            "effort".to_string(),
            Value::String(entry.effort.as_str().to_string()),
        );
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
                r#"{"version": 1, "surprise": true}"#,
                "unknown top-level key",
            ),
            (r#"{"version": 2}"#, "unsupported version"),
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
