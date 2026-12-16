//! `agent doctor`: the pre-flight check for the agent surface (ADR-024).
//!
//! Every check reports pass / warn / fail with a fix. The checks run
//! against the live Router pool when reachable; when the Router is down
//! the model checks report unvalidated instead of inventing an answer.
//! Exit 0 when nothing fails, 1 when any check fails; warnings never
//! fail the run.

use std::path::Path;

use serde::Serialize;
use va_core::agent_roles::{load_agent_roles, validate_against_router, AgentRoles};
use va_core::local_node::{local_endpoint, probe_vibe_local};
use va_core::router_client::{fetch_v1_models_detailed_default, GatewayModel};

/// One pre-flight check.
#[derive(Debug, Clone, Serialize)]
pub struct DoctorCheck {
    pub name: &'static str,
    /// `pass` | `warn` | `fail`.
    pub status: &'static str,
    pub detail: String,
    /// What to do about it, when there is something to do.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub fix: Option<String>,
}

impl DoctorCheck {
    fn pass(name: &'static str, detail: impl Into<String>) -> Self {
        Self {
            name,
            status: "pass",
            detail: detail.into(),
            fix: None,
        }
    }

    fn warn(name: &'static str, detail: impl Into<String>, fix: impl Into<String>) -> Self {
        Self {
            name,
            status: "warn",
            detail: detail.into(),
            fix: Some(fix.into()),
        }
    }

    fn fail(name: &'static str, detail: impl Into<String>, fix: impl Into<String>) -> Self {
        Self {
            name,
            status: "fail",
            detail: detail.into(),
            fix: Some(fix.into()),
        }
    }
}

/// Run every check. The Router is fetched at most once and the result
/// shared between the checks that need it.
pub fn run_doctor_checks(root: &Path) -> Vec<DoctorCheck> {
    let mut checks = Vec::new();

    // 1. Workspace initialised.
    let ai = root.join(".ai");
    if ai.is_dir() {
        checks.push(DoctorCheck::pass(
            "workspace_initialised",
            format!(".ai/ exists at {}", root.display()),
        ));
    } else {
        checks.push(DoctorCheck::fail(
            "workspace_initialised",
            format!("no .ai/ directory under {}", root.display()),
            "run `vibe-assembly-agent init <name>` in the parent directory, or start the agent inside a Vibe Assembly workspace",
        ));
        // Without .ai/ the role-map check reads defaults; the rest still
        // runs so the operator gets the full picture in one pass.
    }

    // 2. Role map parses (or is absent, which is a valid default).
    let roles: AgentRoles = match load_agent_roles(root) {
        Ok(Some(r)) => {
            checks.push(DoctorCheck::pass(
                "role_map_valid",
                format!(
                    ".ai/agent_roles.json parses ({} role(s) mapped, cap {} µ$)",
                    r.roles.len(),
                    r.limits.max_cost_micros
                ),
            ));
            r
        }
        Ok(None) => {
            checks.push(DoctorCheck::pass(
                "role_map_valid",
                "no .ai/agent_roles.json — defaults apply",
            ));
            AgentRoles::default()
        }
        Err(e) => {
            checks.push(DoctorCheck::fail(
                "role_map_valid",
                format!(".ai/agent_roles.json does not parse: {e}"),
                "edit .ai/agent_roles.json (see `agent roles --json` for the schema) or delete it to use defaults",
            ));
            AgentRoles::default()
        }
    };

    // 3. Caps set. The default run-wide cap is $1.00; an explicit 0
    // means unlimited spend, which is worth a warning, not silence.
    if roles.limits.max_cost_micros == 0 {
        checks.push(DoctorCheck::warn(
            "caps_set",
            "run-wide cost cap is 0 (unlimited spend)",
            "set a cap: `agent roles-set --max-cost-micros 1000000` ($1.00) or edit .ai/agent_roles.json limits",
        ));
    } else {
        checks.push(DoctorCheck::pass(
            "caps_set",
            format!(
                "run-wide cost cap {} µ$ (${:.2})",
                roles.limits.max_cost_micros,
                roles.limits.max_cost_micros as f64 / 1_000_000.0
            ),
        ));
    }

    // 4. Depth sane: the parser guarantees 1..=5, and a run already
    // nested in this process is worth knowing about.
    let depth = std::env::var(va_core::agent_roles::AGENT_DEPTH_ENV)
        .ok()
        .and_then(|v| v.parse::<u32>().ok())
        .unwrap_or(0);
    if depth >= roles.limits.max_depth {
        checks.push(DoctorCheck::warn(
            "depth_sane",
            format!(
                "VIBE_ASSEMBLY_DEPTH is {depth} and max_depth is {} — a run started here would be refused as nested",
                roles.limits.max_depth
            ),
            "run the agent outside the nested call, or raise max_depth in .ai/agent_roles.json limits (1..=5)",
        ));
    } else {
        checks.push(DoctorCheck::pass(
            "depth_sane",
            format!(
                "max_depth {} (current nesting {depth})",
                roles.limits.max_depth
            ),
        ));
    }

    // 5 + 6. Router reachable, and every mapped model resolvable
    // against its live pool. One fetch, shared.
    let advertised: Result<Vec<GatewayModel>, String> =
        fetch_v1_models_detailed_default(900).map_err(|e| e.to_string());
    match &advertised {
        Ok(list) => {
            checks.push(DoctorCheck::pass(
                "router_reachable",
                format!("GET /v1/models answered ({} model(s))", list.len()),
            ));
            let results = validate_against_router(&roles, list);
            let unknown: Vec<String> = results
                .iter()
                .filter_map(|v| match v {
                    va_core::agent_roles::RoleValidation::UnknownModel { role, model } => {
                        Some(format!("role `{role}` → `{model}`"))
                    }
                    va_core::agent_roles::RoleValidation::UnknownFallback { role, model } => {
                        Some(format!("role `{role}` fallback → `{model}`"))
                    }
                    va_core::agent_roles::RoleValidation::Ok { .. }
                    | va_core::agent_roles::RoleValidation::OkFallback { .. } => None,
                })
                .collect();
            // External roles need no model, so they are not counted here.
            let checked = results.len();
            if unknown.is_empty() {
                checks.push(DoctorCheck::pass(
                    "models_resolvable",
                    format!(
                        "all {checked} mapped model(s) and fallback(s) are advertised{}",
                        if roles.roles.values().any(|e| e.is_external()) {
                            " (external roles need no model)"
                        } else {
                            ""
                        }
                    ),
                ));
            } else {
                checks.push(DoctorCheck::fail(
                    "models_resolvable",
                    format!("not advertised by the Router: {}", unknown.join(", ")),
                    "pick a model from `agent models` and update the role map with `agent roles-set --role <role> --model <id>` (or --fallbacks for a chain entry)",
                ));
            }
        }
        Err(e) => {
            checks.push(DoctorCheck::fail(
                "router_reachable",
                format!("GET /v1/models failed: {e}"),
                "start the Router (`vibe-assembly-agent up`) or set VIBE_ROUTER_URL or VIBE_ROUTER_HOST/VIBE_ROUTER_PORT; use --offline-mock for runs that must not touch the Router",
            ));
            checks.push(DoctorCheck::warn(
                "models_resolvable",
                "cannot validate mapped models while the Router is unreachable",
                "fix router_reachable first, then re-run `agent doctor`",
            ));
        }
    }

    // 7. Vibe Local reachable (info-only: local models are optional).
    let (host, port) = local_endpoint();
    if probe_vibe_local(&host, port, 300).is_some() {
        checks.push(DoctorCheck::pass(
            "vibe_local_reachable",
            format!("Vibe Local answers at {host}:{port}"),
        ));
    } else {
        checks.push(DoctorCheck::warn(
            "vibe_local_reachable",
            format!("no Vibe Local at {host}:{port} — local models unavailable"),
            "start Vibe Local (`vibe-assembly-agent up` spawns it when found), or ignore this if the Router serves every model",
        ));
    }

    checks
}
