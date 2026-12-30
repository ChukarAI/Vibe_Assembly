//! `agent doctor`: the pre-flight check for the agent surface (ADR-024).
//!
//! Every check reports pass / warn / fail with a fix. The checks run
//! against the live Router pool when reachable; when the Router is down
//! the model checks report unvalidated instead of inventing an answer.
//! Exit 0 when nothing fails, 1 when any check fails; warnings never
//! fail the run.
//!
//! Plain doctor never sends a completion: it proves a mapped model is
//! *advertised*, not that it *answers*. `doctor --probe` (ADR-063)
//! closes that gap with one tiny completion per mapped model; it is
//! opt-in precisely because it spends (a little) and waits (bounded).
//! Since ADR-141 the probe sends the wire a run sends — the resolved
//! temperature (role-map operator value, else the per-model
//! wire-contract registry, which may omit the field) and the resolved
//! effort (ADR-109 role default, coerced per model) — and demands the
//! exact JSON envelope shape, failing loud with the exact mismatch
//! (reasoning-only, prose, truncated) before a run burns budget on a
//! candidate that answers in a shape the planner cannot use.

use std::path::Path;
use std::time::{Duration, Instant};

use serde::Serialize;
use va_core::agent_roles::{
    load_agent_roles, local_role_targets, validate_against_router, AgentRoles,
};
use va_core::local_node::{
    clear_local_offer, load_local_offer, local_health_label, local_model_id, local_offer_decision,
    local_tier_statement, local_token, probe_vibe_local, resolve_discovery_port,
    resolve_local_offer_target, save_local_offer, LocalNodeStatus, LocalOfferDecision,
    LocalOfferRecord, LocalOfferState, DEFAULT_LOCAL_HOST, DEFAULT_LOCAL_PORT,
};
use va_core::modes::{LanguageLens, ReasoningEffort};
use va_core::router_client::{
    chat_completion, fetch_assignment, fetch_v1_models_detailed_default, resolve_models_timeout_ms,
    resolve_router_endpoint, ChatMessage, GatewayModel, RequestContext, RouterAssignment,
    RouterAuth, RouterEndpoint, RouterStatus,
};
use va_core::wire_contract::{
    classify_probe_reply, probe_prompt, resolve_temperature, wire_contract_for, ProbeShape,
};
use va_harness::baseline::resolve_gate_scope;
use va_harness::live_planner::completion_failure_is_fallback_eligible;

/// ADR-388: the stated run environment a run binds,
/// judged where readiness is certified. The execution
/// surfaces refuse a malformed VIBE_ASSEMBLY_PROFILE,
/// VIBE_ASSEMBLY_EDIT_FORMAT, or
/// VIBE_ROUTER_MODELS_TIMEOUT_MS by name (ADR-207/387),
/// but both doctors and `up` reported healthy over the
/// same values. Returns one named error per malformed
/// variable, empty when every stated value binds (absent
/// and blank count as unset, each resolver's own rule).
/// The agent doctor passes `include_models_timeout`
/// false: its router check already fails that variable,
/// and one verdict per variable is enough.
pub fn stated_run_env_errors(include_models_timeout: bool) -> Vec<String> {
    let mut errors = Vec::new();
    if let Err(e) = va_core::runtime::resolve_profile_env() {
        errors.push(e);
    }
    if let Err(e) = va_harness::edit_format::validate_edit_format_env() {
        errors.push(e);
    }
    if include_models_timeout {
        if let Err(e) = resolve_models_timeout_ms(None) {
            errors.push(e);
        }
    }
    errors
}

/// ADR-415: the stated prompt registries a run binds,
/// judged where readiness is certified. The Boss catalog
/// discovery refuses a stated recipe that cannot bind
/// (ADR-410) and the coder slice refuses a stated rule
/// that cannot bind (ADR-409), but both doctors and `up`
/// reported healthy or ready over the same files, so the
/// first refusal arrived only after the operator trusted
/// the pre-flight. Returns one named error per registry
/// that cannot bind, empty when every stated rule and
/// recipe binds (absent registries are the defaults).
/// A missing or non-directory `.ai` states no registry
/// this census can judge: the workspace checks own that
/// shape, and naming it again per registry would bury
/// the one verdict that matters.
pub fn stated_prompt_registry_errors(root: &Path) -> Vec<String> {
    let ai = root.join(".ai");
    match std::fs::symlink_metadata(&ai) {
        Ok(meta) if meta.is_dir() && !meta.file_type().is_symlink() => {}
        _ => return Vec::new(),
    }
    let mut errors = Vec::new();
    if let Err(error) = va_harness::rules::discover_rules(root) {
        errors.push(error);
    }
    if let Err(error) = va_harness::recipes::discover_recipes(root) {
        errors.push(error);
    }
    errors
}

/// ADR-419: the stated core contract files, judged where
/// readiness is certified. Every reader judged only the
/// canonical `.ai/` path, so a ticket, state, or
/// configuration file stated at the workspace root or
/// under a hyphen, case-variant, or backup name inside
/// `.ai/` read as absent beside coherent canonical files
/// and both doctors certified those files as the whole.
/// Returns one named error per stated file that cannot
/// bind, empty when every stated core contract file binds
/// where it sits.
pub fn stated_core_contract_errors(root: &Path) -> Vec<String> {
    va_core::state::misplaced_core_contract_files(root)
        .into_iter()
        .map(|(_, error)| error)
        .collect()
}

/// ADR-628: the stated role tool scopes, judged where
/// readiness is certified. The engine refuses every
/// write-mode run up front when the debug scope states
/// verify=false (ADR-627), because the terminal gate
/// verification runs as debug, but both doctors and `up`
/// certified the same workspace healthy and ready, so the
/// first refusal arrived only after the operator trusted
/// the pre-flight. The judge is the preview's own
/// (`role_scope("debug").verify`): an absent map or entry
/// keeps the default verify=true, and a map that does not
/// parse is already failed by the role-map check, so this
/// census stays silent for it — one verdict per file.
/// Restricted but runnable scopes (a patch=false coder, a
/// verify-only debug) are not flagged: those runs finish.
pub fn stated_role_scope_errors(root: &Path) -> Vec<String> {
    match load_agent_roles(root) {
        Ok(Some(roles)) if !roles.role_scope("debug").verify => vec![
            "role `debug` has verify=false in its .ai/agent_roles.json tool scope, but the terminal gate verification runs as debug, so every write-mode run is refused before planning and can never finish ok (ADR-627)"
                .to_string(),
        ],
        _ => Vec::new(),
    }
}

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

/// The local-node facts one doctor pass works from (ADR-113): the
/// probed node (if any), the persisted offer answer (or why it could
/// not be read), and the endpoint that was probed. Gathered once in
/// [`run_doctor_checks`] so tests can drive every offer state without
/// a node on the machine.
#[derive(Debug, Clone)]
pub struct LocalDoctorState {
    pub node: Option<LocalNodeStatus>,
    pub record: Result<Option<LocalOfferRecord>, String>,
    pub host: String,
    pub port: u16,
    /// Why the environment-resolved endpoint cannot be used
    /// (ADR-205), when no recorded answer supplied the target.
    /// Doctor fails naming the variable instead of probing the
    /// default endpoint a typo pointed away from (ADR-360).
    pub endpoint_error: Option<String>,
    /// Why the stated LAN discovery port cannot be used
    /// (ADR-360), when `VIBE_LOCAL_DISCOVERY_PORT` is set but
    /// malformed. Discovery is consulted whether or not a
    /// local offer was recorded, so this is gathered always;
    /// the human doctor already fails the same value
    /// (ADR-357) and this surface never checked it at all.
    pub discovery_error: Option<String>,
}

impl LocalDoctorState {
    /// Probe the workspace's offer target and read its record.
    pub fn gather(root: &Path) -> Self {
        let record = load_local_offer(root);
        let (host, port, endpoint_error) = match &record {
            Ok(Some(record)) => (record.host.clone(), record.port, None),
            _ => match va_core::local_node::resolve_local_endpoint() {
                Ok((host, port)) => (host, port, None),
                Err(e) => (String::new(), 0, Some(e)),
            },
        };
        let node = if endpoint_error.is_none() {
            probe_vibe_local(&host, port, 300)
        } else {
            None
        };
        Self {
            node,
            record,
            host,
            port,
            endpoint_error,
            discovery_error: resolve_discovery_port().err(),
        }
    }

    /// No node, no answer: the normal optional case.
    pub fn absent() -> Self {
        Self {
            node: None,
            record: Ok(None),
            host: DEFAULT_LOCAL_HOST.to_string(),
            port: DEFAULT_LOCAL_PORT,
            endpoint_error: None,
            discovery_error: None,
        }
    }
}

/// An explicit answer to the local-node offer (ADR-113), from
/// `doctor --accept-local | --decline-local | --reset-local-offer`
/// (or the MCP `local_offer` argument). Doctor is otherwise
/// read-only; these flags are the one deliberate write, and only on
/// the operator's explicit ask.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LocalOfferAction {
    Accept,
    Decline,
    Reset,
}

impl LocalOfferAction {
    /// Parse the MCP/CLI slug, fail-closed.
    pub fn parse(text: &str) -> Result<Self, String> {
        match text.trim().to_ascii_lowercase().as_str() {
            "accept" => Ok(LocalOfferAction::Accept),
            "decline" => Ok(LocalOfferAction::Decline),
            "reset" => Ok(LocalOfferAction::Reset),
            other => Err(format!(
                "unknown local offer action `{other}` (expected accept|decline|reset)"
            )),
        }
    }
}

/// Apply one offer answer and state what happened. Accept requires a
/// detected node — accepting an absent endpoint would record a
/// provider that was never seen, so it fails closed and records
/// nothing. Decline records even when no node answers today: the
/// operator said no, and a later detection stays quiet. Reset
/// forgets the answer so the next detection offers again.
pub fn apply_local_offer_action(root: &Path, action: LocalOfferAction) -> Result<String, String> {
    match action {
        LocalOfferAction::Reset => {
            clear_local_offer(root)?;
            Ok(
                "local-node offer reset — the next detected Vibe Local will be offered again"
                    .to_string(),
            )
        }
        LocalOfferAction::Accept => {
            let (host, port) = resolve_local_offer_target(root)?;
            let node = probe_vibe_local(&host, port, 400).ok_or_else(|| {
                format!(
                    "no Vibe Local detected at {host}:{port} — start it first; nothing was recorded"
                )
            })?;
            let record = LocalOfferRecord::for_node(LocalOfferState::Accepted, &node);
            save_local_offer(root, &record)?;
            Ok(format!(
                "Vibe Local added as a provider ({}) — its models join the pool and `local:<model-id>` role targets route to it",
                local_health_label(Some(&node))
            ))
        }
        LocalOfferAction::Decline => {
            let (host, port) = resolve_local_offer_target(root)?;
            let node = probe_vibe_local(&host, port, 300);
            let record = match &node {
                Some(node) => LocalOfferRecord::for_node(LocalOfferState::Declined, node),
                None => LocalOfferRecord {
                    state: LocalOfferState::Declined,
                    host,
                    port,
                    model: None,
                },
            };
            save_local_offer(root, &record)?;
            Ok(
                "Vibe Local declined — remembered for this workspace; reset with `doctor --reset-local-offer` to be offered again"
                    .to_string(),
            )
        }
    }
}

/// Run every check. This path makes no completion calls, ever
/// (ADR-063): the only Router traffic is `GET /v1/models` and
/// `GET /v1/assignment` (ADR-181), each bounded by the resolved
/// models-fetch timeout (ADR-073): `models_timeout_ms` (CLI
/// `--models-timeout-ms` / MCP `models_timeout_ms`) wins over
/// `VIBE_ROUTER_MODELS_TIMEOUT_MS`, which wins over the 900 ms
/// default. A malformed override makes no call and fails the
/// `router_reachable` check naming the bad value — doctor reports
/// configuration problems as checks, it does not abort the report.
pub fn run_doctor_checks(root: &Path, models_timeout_ms: Option<u64>) -> Vec<DoctorCheck> {
    let (advertised, assignment) = match resolve_models_timeout_ms(models_timeout_ms) {
        Ok(timeout_ms) => {
            let advertised = fetch_v1_models_detailed_default(timeout_ms);
            // ADR-181: assignment is what an unmapped run actually
            // resolves through; a models list alone proved a
            // catalogue, not role assignment or observed readiness.
            let assignment = match resolve_router_endpoint() {
                Ok(endpoint) => fetch_assignment(
                    &endpoint.host,
                    endpoint.port,
                    &endpoint.assignment_path,
                    &RouterAuth::discover(Some(root)),
                    timeout_ms.max(900),
                ),
                Err(e) => RouterAssignment::offline(format!("invalid router endpoint: {e}")),
            };
            (advertised, assignment)
        }
        Err(e) => (
            Err(format!(
                "invalid models timeout: {e} (no Router call was made)"
            )),
            RouterAssignment::offline("no Router call was made (invalid models timeout)"),
        ),
    };
    run_doctor_checks_with_assignment(
        root,
        &advertised,
        &assignment,
        &LocalDoctorState::gather(root),
    )
}

/// The `router_assignment` check (ADR-181): assignment answered,
/// every assigned role's status stated, and observed-readiness
/// evidence surfaced — `ready` beside `never_observed` and a last
/// upstream error is a warning with the probe as the fix, never a
/// silent pass. An unusable assignment while the catalogue answers
/// fails: an unmapped run resolves through assignment, so doctor
/// must not call that workspace ready. ADR-544: a catalogue-only
/// gateway (`/v1/models` answered, assignment did not) warns
/// instead of passing as a live assignment — the old shape
/// certified `GET /v1/assignment answered` over a local
/// auto-combo the assignment endpoint never stated, while the
/// human doctor called the same gateway offline.
fn router_assignment_check(assignment: &RouterAssignment, models_ok: bool) -> DoctorCheck {
    if assignment.is_catalogue_only() {
        let detail = assignment
            .detail
            .clone()
            .unwrap_or_else(|| "assignment did not answer".to_string());
        return DoctorCheck::warn(
            "router_assignment",
            format!(
                "catalogue only: {detail}; this is not assignment-grade readiness"
            ),
            "pin every role with `vibe-assembly-agent roles-set --role <role> --model <id>` from `vibe-assembly-agent models --json`, or point VIBE_ROUTER_URL / VIBE_ROUTER_HOST+VIBE_ROUTER_PORT at a Router that answers GET /v1/assignment; prove completions with `vibe-assembly-agent doctor --probe --json` before a live task",
        );
    }
    if assignment.status != RouterStatus::Live {
        let detail = assignment
            .detail
            .clone()
            .unwrap_or_else(|| "assignment did not answer".to_string());
        let fix = "point VIBE_ROUTER_URL / VIBE_ROUTER_HOST+VIBE_ROUTER_PORT at a Router that answers GET /v1/assignment (or pin every role with `vibe-assembly-agent roles-set`), then re-run `vibe-assembly-agent doctor --json`";
        return if models_ok {
            DoctorCheck::fail(
                "router_assignment",
                format!("assignment unusable while /v1/models answers: {detail}"),
                fix,
            )
        } else {
            DoctorCheck::warn(
                "router_assignment",
                format!("assignment not checked against a live Router: {detail}"),
                fix,
            )
        };
    }
    let mut warnings: Vec<String> = assignment
        .roles
        .iter()
        .filter_map(|role| role.readiness_warning())
        .collect();
    // ADR-193: coder seats on the exact Boss model make the
    // subscription-saving mechanism minimal. Exact equality
    // only, no identity guessing.
    if let Some(boss) = assignment.roles.iter().find(|r| r.mode == "boss") {
        let same: Vec<&str> = assignment
            .roles
            .iter()
            .filter(|r| r.mode != "boss" && r.model == boss.model)
            .map(|r| r.mode.as_str())
            .collect();
        if !same.is_empty() {
            warnings.push(format!(
                "{} seat(s) run the Boss model ({}) — subscription saving is minimal for those seats; point them at cheap/free Router coders",
                same.join(", "),
                boss.model
            ));
        }
    }
    for role in &assignment.roles {
        if let Some(status) = &role.status {
            if status != "ready" {
                warnings.push(format!(
                    "role `{}` ({}) status is `{status}`, not ready",
                    role.mode, role.model
                ));
            }
        }
    }
    let summary = assignment
        .roles
        .iter()
        .map(|role| {
            format!(
                "{}={} [{}]",
                role.mode,
                role.model,
                role.class.as_deref().unwrap_or("class unstated")
            )
        })
        .collect::<Vec<_>>()
        .join(", ");
    if warnings.is_empty() {
        DoctorCheck::pass(
            "router_assignment",
            format!(
                "GET /v1/assignment answered ({} role(s): {summary}); no readiness warning stated",
                assignment.roles.len()
            ),
        )
    } else {
        DoctorCheck::warn(
            "router_assignment",
            format!(
                "assignment answered ({summary}) with warnings: {}",
                warnings.join("; ")
            ),
            "prove completions before a live run: `vibe-assembly-agent doctor --probe --json` (one tiny completion per assigned model); if it fails, fix the upstream key/quota for the named model, then re-probe",
        )
    }
}

/// [`run_doctor_checks`] with the fetches already done, so tests can
/// drive the plain checks without a Router.
#[cfg(test)]
fn run_doctor_checks_with(
    root: &Path,
    advertised: &Result<Vec<GatewayModel>, String>,
    local: &LocalDoctorState,
) -> Vec<DoctorCheck> {
    // Test seam: a live assignment with no readiness warning, so
    // existing check assertions keep their meaning.
    let assignment = RouterAssignment {
        status: RouterStatus::Live,
        source: "test".to_string(),
        roles: Vec::new(),
        recommended_ticket_sizes: Default::default(),
        detail: None,
        telemetry: Default::default(),
        catalogue_models: Vec::new(),
    };
    run_doctor_checks_with_assignment(root, advertised, &assignment, local)
}

/// The workspace marker check (ADR-332): a real `.ai`
/// directory passes; an existing marker of any other shape (a
/// regular file, a symlink, a dangling link) fails naming the
/// shape and the fix, because every state surface refuses it
/// (ADR-212) and `init .` refuses to overwrite it, so the old
/// `is_dir()` pass for a symlinked `.ai` contradicted the
/// role-map refusal beside it and prescribed an `init .` that
/// could only refuse. Absence keeps the init guidance.
fn workspace_initialised_check(root: &Path) -> DoctorCheck {
    let ai = root.join(".ai");
    match std::fs::symlink_metadata(&ai) {
        Ok(meta) if meta.is_dir() && !meta.file_type().is_symlink() => DoctorCheck::pass(
            "workspace_initialised",
            format!(".ai/ exists at {}", root.display()),
        ),
        Ok(_) => DoctorCheck::fail(
            "workspace_initialised",
            format!(
                ".ai under {} exists but is not a real directory (a file or a symlink); state surfaces refuse it",
                root.display()
            ),
            "move the existing .ai aside and run `vibe-assembly-agent init .` here, or restore a real .ai/ directory; a symlinked .ai is never followed",
        ),
        Err(_) => match va_core::state::broken_ai_marker(root) {
            // ADR-500: a case-variant marker at or above
            // the stated root is stated state that cannot
            // bind, not an absent workspace to init over.
            Some((marker, shape)) => {
                let fix = if shape == va_core::state::AI_MARKER_CASE_VARIANT_SHAPE {
                    format!(
                        "rename {} to `.ai` in its directory to bind the stated workspace, then re-run `vibe-assembly-agent doctor --json`; `init` refuses beside the stated marker",
                        marker.display()
                    )
                } else {
                    format!(
                        "inspect {}; move it aside or remove it, then run `vibe-assembly-agent init .` in its directory, then re-run `vibe-assembly-agent doctor --json`",
                        marker.display()
                    )
                };
                DoctorCheck::fail(
                    "workspace_initialised",
                    format!(
                        "broken .ai marker at {}: it is {shape}, so no workspace binds at or above {}",
                        marker.display(),
                        root.display()
                    ),
                    fix,
                )
            }
            _ => DoctorCheck::fail(
                "workspace_initialised",
                format!("no .ai/ directory under {}", root.display()),
                "run `vibe-assembly-agent init .` here to initialise this directory, or `init <name>` in the parent directory, or start the agent inside a Vibe Assembly workspace",
            ),
        },
    }
}

fn run_doctor_checks_with_assignment(
    root: &Path,
    advertised: &Result<Vec<GatewayModel>, String>,
    assignment: &RouterAssignment,
    local: &LocalDoctorState,
) -> Vec<DoctorCheck> {
    let mut checks = Vec::new();

    // 1. Workspace initialised.
    checks.push(workspace_initialised_check(root));
    // Without .ai/ the role-map check reads defaults; the rest still
    // runs so the operator gets the full picture in one pass.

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
                "no .ai/agent_roles.json — no per-role overrides; each role model resolves at run time (Router assignment, then .ai/model_combo.txt); pin one with `vibe-assembly-agent roles-set --role boss --model <id>`",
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

    // 2b. Stated offline model files bind (ADR-379): the
    // combo and knowledge table a run resolves through are
    // judged by their strict loaders, the way the role map
    // above already was. An absent file passes; a stated file
    // that cannot bind fails by name instead of leaving
    // doctor green over a workspace `models` refuses.
    for check in va_core::router::model_file_checks(root) {
        let judged = match (check.name, check.ok) {
            ("model_combo_valid", true) => DoctorCheck::pass("model_combo_valid", check.detail),
            ("model_combo_valid", false) => {
                DoctorCheck::fail("model_combo_valid", check.detail, check.fix)
            }
            ("model_knowledge_valid", true) => {
                DoctorCheck::pass("model_knowledge_valid", check.detail)
            }
            ("model_knowledge_valid", false) => {
                DoctorCheck::fail("model_knowledge_valid", check.detail, check.fix)
            }
            // ADR-421: rides only when a stated per-mode
            // pin cannot bind.
            _ => DoctorCheck::fail("stated_per_mode_model_files", check.detail, check.fix),
        };
        checks.push(judged);
    }

    // 2c. Stated run environment binds (ADR-388): a
    // malformed profile or edit-format value fails here
    // by name, the way the run itself refuses it; the
    // models timeout already fails the router check
    // below. The check rides only when a stated value
    // cannot bind, so a clean report keeps its shape.
    let run_env_errors = stated_run_env_errors(false);
    if !run_env_errors.is_empty() {
        checks.push(DoctorCheck::fail(
            "stated_run_environment",
            run_env_errors.join("; "),
            "fix or unset the named variable, then re-run `vibe-assembly-agent doctor --json`",
        ));
    }

    // 2d. Stated prompt registries bind (ADR-415): a rule
    // or recipe that cannot bind fails here by name, the
    // way discovery refuses it in a run. The check rides
    // only when a stated registry cannot bind, so a clean
    // report keeps its shape.
    let prompt_registry_errors = stated_prompt_registry_errors(root);
    if !prompt_registry_errors.is_empty() {
        checks.push(DoctorCheck::fail(
            "stated_prompt_registries",
            prompt_registry_errors.join("; "),
            "fix the named rule or recipe file so it sits directly in .ai/rules/ or .ai/recipes/ with a .md suffix and valid frontmatter, or remove it, then re-run `vibe-assembly-agent doctor --json`",
        ));
    }

    // 2e. Stated core contract files bind (ADR-419): a
    // ticket, state, or configuration file that cannot
    // bind where it sits fails here by name. The check
    // rides only when a stated file cannot bind, so a
    // clean report keeps its shape.
    let core_contract_errors = stated_core_contract_errors(root);
    if !core_contract_errors.is_empty() {
        checks.push(DoctorCheck::fail(
            "stated_core_contract_files",
            core_contract_errors.join("; "),
            "move each named file to the .ai/ name its detail states, or remove it, then re-run `vibe-assembly-agent doctor --json`",
        ));
    }

    // 2f. Stated session trajectory binds (ADR-484): a
    // trajectory stated where no loader binds it fails
    // here by name, the way the checked session surfaces
    // refuse it (ADR-482). The check rides only when a
    // stated trajectory cannot bind, so a clean report
    // keeps its shape.
    if let Some(error) = va_core::state::misplaced_session_file_error(root) {
        checks.push(DoctorCheck::fail(
            "stated_session_trajectory",
            error,
            "move the stated trajectory to .ai/session.jsonl, or remove it, then re-run `vibe-assembly-agent doctor --json`",
        ));
    }

    // 2g. Current-state singletons stated once (ADR-499):
    // a second Blockers or Active Milestone statement was
    // dropped by the first-statement reader while this
    // doctor certified the workspace. The check rides
    // only on the failure, so a clean report keeps its
    // shape.
    if let Some(error) = va_core::state::current_state_singleton_error(root) {
        checks.push(DoctorCheck::fail(
            "current_state_singletons",
            error,
            "edit .ai/current_state.md so each singleton is stated once, then re-run `vibe-assembly-agent doctor --json`",
        ));
    }

    // 2h. Ticket contract binds (ADR-503): a violated or
    // missing .ai/active_task.md was certified here while
    // status and the human doctor refused it, because this
    // doctor judged every census beside the contract the
    // relay protocol resumes from. The check rides only
    // on the failure, so a clean report keeps its shape.
    if let Some(error) = va_core::state::ticket_contract_error(root) {
        checks.push(DoctorCheck::fail(
            "ticket_contract_consistent",
            error,
            "fix .ai/active_task.md as the detail names (or restore it), then re-run `vibe-assembly-agent doctor --json`",
        ));
    }

    // 2i. Stated role scopes can finish a run (ADR-628):
    // a debug verify=false scope dooms every write-mode
    // run at the terminal gate (ADR-627) while this
    // doctor certified the workspace. The check rides
    // only on the failure, so a clean report keeps its
    // shape.
    let role_scope_errors = stated_role_scope_errors(root);
    if !role_scope_errors.is_empty() {
        checks.push(DoctorCheck::fail(
            "stated_role_scopes",
            role_scope_errors.join("; "),
            "set debug tools.verify=true in .ai/agent_roles.json (or remove the tools restriction), then re-run `vibe-assembly-agent doctor --json`",
        ));
    }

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
    // ADR-205: a malformed depth warns naming the value; it
    // never reads as 0 (not nested) while check_depth refuses.
    let depth = match va_core::agent_roles::resolve_current_depth() {
        Ok(depth) => depth,
        Err(e) => {
            checks.push(DoctorCheck::warn(
                "depth_sane",
                format!("{e} — a run started here would be refused"),
                "unset VIBE_ASSEMBLY_DEPTH or set it to the real nesting depth, then re-run `vibe-assembly-agent doctor --json`",
            ));
            u32::MAX
        }
    };
    if depth == u32::MAX {
        // Already warned above; do not also claim the limit.
    } else if depth >= roles.limits.max_depth {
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

    // 4b. Gate scope (ADR-154): which cargo members the
    // canonical gate skips while untouched, stated before a
    // run spends its deadline discovering it. The full
    // workspace is the default; narrowing comes only from the
    // workspace's default-members or the operator's
    // limits.gate_exclude_packages.
    let scope = resolve_gate_scope(root, &roles.limits.gate_exclude_packages);
    if scope.note.is_empty() {
        checks.push(DoctorCheck::pass(
            "gate_scope",
            "canonical gate covers the full workspace (no excluded packages; workspace default-members or limits.gate_exclude_packages can skip a heavy member while untouched)",
        ));
    } else {
        checks.push(DoctorCheck::pass("gate_scope", scope.note.clone()));
    }

    // 4c. Gate toolchain resolves for gate children
    // (ADR-168) and answers when run (ADR-171): the
    // canonical gate runs through `sh -c` with the scrubbed
    // child PATH, so what matters is not what this shell
    // resolves but what a gate child would. A launcher with
    // a minimal PATH (MCP host, systemd, cron) stranded
    // cargo in wave 81 while doctor said nothing, and a
    // broken rustup shim resolves fine while every gate
    // command dies on it, so resolution alone is not proof.
    checks.push(gate_toolchain_check(
        root,
        va_core::tool_on_child_path,
        va_core::tool_shadow_on_child_path,
        |path, tool, command| {
            probe_gate_tool(path, tool, command, root, GATE_TOOL_PROBE_TIMEOUT_MS)
        },
    ));

    // 5 + 6. Router reachable, and every mapped model resolvable
    // against its live pool. One fetch, shared.
    match advertised {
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
            // ADR-617: an answered-but-refused Router names
            // its own fix here too, not "start your Router".
            let fix = va_core::agent_errors::router_answered_fix(e).unwrap_or_else(|| {
                "start your Vibe Router, or point VIBE_ROUTER_URL / VIBE_ROUTER_HOST+VIBE_ROUTER_PORT at a running one (`up` only probes — it spawns a `vibe-router` binary installed beside Assembly when one is present, it cannot start a Router you do not have); use --offline-mock for a run that must not touch the Router".to_string()
            });
            checks.push(DoctorCheck::fail(
                "router_reachable",
                format!("GET /v1/models failed: {e}"),
                format!(
                    "{fix}; for a slow or non-local Router raise the models-fetch timeout (--models-timeout-ms or VIBE_ROUTER_MODELS_TIMEOUT_MS, 100..=30000, default 900)"
                ),
            ));
            checks.push(DoctorCheck::warn(
                "models_resolvable",
                "cannot validate mapped models while the Router is unreachable",
                "fix router_reachable first, then re-run `vibe-assembly-agent doctor`",
            ));
        }
    }

    // 6b. Router assignment + observed readiness (ADR-181).
    checks.push(router_assignment_check(assignment, advertised.is_ok()));

    // 7. Vibe Local health + offer state (ADR-113). Local models are
    // optional: absence is a pass with the fact stated, never a
    // warning and never offer spam. A detected node with no recorded
    // answer is the one offer; a decline is remembered and stays a
    // pass; an accepted node that stopped answering warns, because
    // local roles now depend on it.
    let health = local_health_label(local.node.as_ref());
    // ADR-360: a stated local configuration that cannot bind
    // fails, the verdict the human doctor gives the same
    // values (ADR-357). The old warning left failed:false and
    // next_action run_task over a typo the operator stated,
    // while absence of the optional node stays a pass below.
    if let Some(e) = &local.endpoint_error {
        checks.push(DoctorCheck::fail(
            "vibe_local_reachable",
            format!("local endpoint configuration is invalid: {e} (no probe was made)"),
            "fix or unset VIBE_LOCAL_HOST / VIBE_LOCAL_PORT, then re-run `vibe-assembly-agent doctor --json`",
        ));
    } else {
        match &local.record {
        // ADR-481: a recorded offer answer that cannot
        // bind fails, the verdict stated local environment
        // values earned in ADR-360; the old warning left
        // failed:false over stated consent no loader could
        // bind. Absence of the optional node stays a pass
        // below, and an accepted node not answering or an
        // unanswered offer stays a warning.
        Err(e) => checks.push(DoctorCheck::fail(
            "vibe_local_reachable",
            format!("{health} · offer record unreadable: {e}"),
            "move or remove the named offer record, or reset it with `vibe-assembly-agent doctor --reset-local-offer` (local routing stays off and no offer is made until then)",
        )),
        Ok(record) => {
            match local_offer_decision(local.node.is_some(), record.as_ref()) {
                LocalOfferDecision::Absent => {
                    if record
                        .as_ref()
                        .is_some_and(|r| r.state == LocalOfferState::Accepted)
                    {
                        checks.push(DoctorCheck::warn(
                            "vibe_local_reachable",
                            format!(
                                "accepted Vibe Local at {}:{} is not answering — local roles will fail over or refuse",
                                local.host, local.port
                            ),
                            "start Vibe Local, or reset the offer with `vibe-assembly-agent doctor --reset-local-offer`",
                        ));
                    } else if record.is_some() {
                        checks.push(DoctorCheck::pass(
                            "vibe_local_reachable",
                            format!("{health} · offer declined (remembered)"),
                        ));
                    } else {
                        checks.push(DoctorCheck::pass("vibe_local_reachable", health));
                    }
                }
                LocalOfferDecision::Offer => checks.push(DoctorCheck::warn(
                    "vibe_local_reachable",
                    format!("Vibe Local detected · {health} · not yet a provider"),
                    "add it with `vibe-assembly-agent doctor --accept-local`, or decline with `--decline-local` (remembered; Assembly runs fully without it)",
                )),
                LocalOfferDecision::Accepted => checks.push(DoctorCheck::pass(
                    "vibe_local_reachable",
                    format!("{health} · provider (accepted)"),
                )),
                LocalOfferDecision::Declined => checks.push(DoctorCheck::pass(
                    "vibe_local_reachable",
                    format!("{health} · offer declined (remembered)"),
                )),
            }
        }
        }
    }

    // 7b. LAN discovery configuration (ADR-360): a stated
    // VIBE_LOCAL_DISCOVERY_PORT that cannot bind fails by
    // name, mirroring the human doctor (ADR-357). The check
    // appears only on that failure, like local_models_resolvable
    // below: a usable or unset port states nothing extra, and
    // discovery itself stays optional.
    if let Some(e) = &local.discovery_error {
        checks.push(DoctorCheck::fail(
            "lan_discovery",
            format!("LAN discovery configuration is invalid: {e} (discovery skipped)"),
            "fix or unset VIBE_LOCAL_DISCOVERY_PORT, then re-run `vibe-assembly-agent doctor --json`",
        ));
    }

    // 8. Local role targets resolve against the accepted catalogue
    // (ADR-113) — only when the map names any, so a workspace without
    // local roles sees no extra check. The stated tier rides along:
    // a local role's strength is part of its health.
    let targets = local_role_targets(&roles);
    if !targets.is_empty() {
        let accepted = matches!(
            &local.record,
            Ok(Some(record)) if record.state == LocalOfferState::Accepted
        );
        let mut problems: Vec<String> = Vec::new();
        let mut stated: Vec<String> = Vec::new();
        for (role, inner, fallback) in &targets {
            stated.push(format!(
                "role `{role}`{} → local:{inner} ({})",
                if *fallback { " fallback" } else { "" },
                local_tier_statement(inner)
            ));
            match &local.node {
                Some(node) if accepted && node.models.iter().any(|m| m == inner) => {}
                Some(node) if accepted => problems.push(format!(
                    "role `{role}` targets `local:{inner}`, which the accepted node does not advertise (it serves: {})",
                    if node.models.is_empty() {
                        "no models".to_string()
                    } else {
                        node.models.join(", ")
                    }
                )),
                _ => problems.push(format!(
                    "role `{role}` targets `local:{inner}` but no accepted Vibe Local node is answering"
                )),
            }
        }
        if problems.is_empty() {
            checks.push(DoctorCheck::pass(
                "local_models_resolvable",
                stated.join("; "),
            ));
        } else {
            checks.push(DoctorCheck::fail(
                "local_models_resolvable",
                problems.join("; "),
                "start Vibe Local and accept it (`vibe-assembly-agent doctor --accept-local`), load the named model, or map the role to a Router model",
            ));
        }
    }

    checks
}

/// The gate tools this workspace's canonical gate needs, as
/// `(gate command, tool)` in command order, deduplicated by
/// tool. Derived from the auto-resolved language lens's own
/// verification/test commands, never from every manifest
/// present: a polyglot tree (Cargo.toml beside package.json)
/// gates on cargo alone, and the Python gate runs `python`,
/// not `python3`. No gate manifest at all means no canonical
/// gate to resolve tools for.
fn gate_tools_for(root: &Path) -> Vec<(String, String)> {
    const MANIFESTS: &[&str] = &[
        "Cargo.toml",
        "go.mod",
        "pyproject.toml",
        "requirements.txt",
        "setup.py",
        "package.json",
        "tsconfig.json",
        "CMakeLists.txt",
        "Makefile",
        "meson.build",
    ];
    if !MANIFESTS
        .iter()
        .any(|manifest| root.join(manifest).is_file())
    {
        return Vec::new();
    }
    let lens = LanguageLens::Auto.resolve(root);
    let mut commands = vec![lens.verification_command(root)];
    if let Some(test) = lens.test_command(root) {
        commands.push(test);
    }
    let mut tools: Vec<(String, String)> = Vec::new();
    for command in commands {
        let tool = command.split_whitespace().next().map(str::to_string);
        if let Some(tool) = tool {
            if !tools.iter().any(|(_, seen)| seen == &tool) {
                tools.push((command, tool));
            }
        }
    }
    tools
}

/// Wall-clock bound for one gate-tool version probe
/// (ADR-171). Measured on the wave-86 host: cargo 185 ms,
/// node 212 ms, cmake 303 ms, npm/npx ~1.9 s — the slowest
/// canonical gate tools by an order of magnitude. 10 s
/// leaves 5x headroom over npm on a loaded host while a
/// hung tool still cannot hold doctor hostage; at most two
/// tools gate a workspace, so the worst case is bounded
/// and stated in the timeout failure itself.
const GATE_TOOL_PROBE_TIMEOUT_MS: u64 = 10_000;

/// The version invocation for a canonical gate tool. `go`
/// is the one exception: it takes a subcommand (`go
/// version`), and `go --version` is an unknown-flag error
/// on a healthy install. Every other canonical gate tool
/// (cargo, python, pytest, npx, node, npm, cmake, make,
/// cc) answers `--version`.
fn gate_tool_version_args(tool: &str) -> &'static [&'static str] {
    if tool == "go" {
        &["version"]
    } else {
        &["--version"]
    }
}

/// First non-empty line of probe output, bounded and with
/// control characters flattened: doctor output is read by
/// agents, and a broken tool's output is untrusted text.
fn probe_first_line(stdout: &str, stderr: &str) -> Option<String> {
    const MAX: usize = 160;
    let line = stdout
        .lines()
        .chain(stderr.lines())
        .map(str::trim)
        .find(|line| !line.is_empty())?;
    let flattened: String = line
        .chars()
        .map(|c| if c.is_control() { ' ' } else { c })
        .collect();
    if flattened.chars().count() <= MAX {
        Some(flattened)
    } else {
        Some(format!(
            "{}…",
            flattened.chars().take(MAX).collect::<String>()
        ))
    }
}

/// Drain one probe pipe on a thread, keeping only the first
/// bytes: a tool that spews cannot deadlock doctor on a
/// full pipe buffer, and the kept prefix is all the
/// classification and the stated line ever read.
fn spawn_capped_reader<R: std::io::Read + Send + 'static>(
    mut pipe: R,
) -> std::sync::mpsc::Receiver<String> {
    const KEEP: usize = 8192;
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let mut kept: Vec<u8> = Vec::new();
        let mut chunk = [0u8; 4096];
        loop {
            match va_core::process::read_retry_interrupted(&mut pipe, &mut chunk) {
                Ok(0) | Err(_) => break,
                Ok(n) => {
                    if kept.len() < KEEP {
                        let take = (KEEP - kept.len()).min(n);
                        kept.extend_from_slice(&chunk[..take]);
                    }
                }
            }
        }
        let _ = tx.send(String::from_utf8_lossy(&kept).into_owned());
    });
    rx
}

/// Run one resolved gate tool's version command the way a
/// gate child would meet it (ADR-171): the resolved path
/// itself, the workspace root as cwd (a rustup shim reads
/// the workspace's pinned toolchain there, so a pin that is
/// not installed fails here exactly as at the gate), and
/// the scrubbed child environment gate commands run with
/// (ADR-087/168), so HOME/CARGO_HOME/RUSTUP_HOME/PATH are
/// the gate's, not this shell's. Bounded by `timeout_ms`;
/// a tool that outlives the bound is killed with its whole
/// process group (ADR-233), never waited on, and a
/// grandchild still holding the pipes after an answered
/// exit is killed the same way before collection retries. `Ok` carries the version line the tool answered
/// with; `Err` carries the failure with its remediation —
/// the ADR-169 did-not-run classifier's, when the output is
/// one of its measured shapes (broken rustup shim, missing
/// loader library, …), so doctor and the gate name the
/// same fix for the same breakage.
fn probe_gate_tool(
    path: &Path,
    tool: &str,
    command: &str,
    root: &Path,
    timeout_ms: u64,
) -> Result<String, String> {
    let version_call = format!("{tool} {}", gate_tool_version_args(tool).join(" "));
    let repair = format!(
        "repair or reinstall `{tool}` for this user, or point the PATH of the process that launched Assembly at a working install, then restart that process (for MCP, restart the server) and re-run `vibe-assembly-agent doctor`"
    );
    let mut cmd = std::process::Command::new(path);
    cmd.args(gate_tool_version_args(tool))
        .current_dir(root)
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped());
    va_core::scrub_env(&mut cmd);
    // Doctor proves, it does not install: in a workspace
    // pinning an uninstalled toolchain, a bare `cargo
    // --version` makes the rustup shim download it
    // (measured shape: with auto-install off it fails fast
    // with `toolchain '...' is not installed`, which the
    // ADR-169 classifier already names). The download is
    // the operator's decision, prompted by the remediation,
    // never a pre-flight side effect. Set after scrubbing,
    // explicitly, for this probe only; gate children keep
    // rustup's own default.
    cmd.env("RUSTUP_AUTO_INSTALL", "0");
    va_core::quiet_command(&mut cmd);
    // ADR-233: own process group, so the deadline kill
    // reaches grandchildren too. This probe was the last
    // hand-rolled deadline killing only the direct child:
    // a backgrounded grandchild outlived the stated kill,
    // and one holding the pipes past an answered exit was
    // read as the tool printing nothing.
    va_core::own_process_group(&mut cmd);
    // ADR-176 (CI-measured): ETXTBSY is transient — a tool
    // binary being written/replaced (or a just-written script
    // still open in a parallel process) refuses exec for
    // milliseconds, and doctor called that a broken install
    // needing repair. Retry the spawn briefly inside the
    // probe bound; a tool still busy after that fails with
    // the same classified shape as before.
    let mut spawn_attempt = 0;
    let spawned = loop {
        match cmd.spawn() {
            Ok(child) => break Ok(child),
            Err(e) if cfg!(unix) && e.raw_os_error() == Some(26) && spawn_attempt < 40 => {
                spawn_attempt += 1;
                std::thread::sleep(Duration::from_millis(25));
            }
            Err(e) => break Err(e),
        }
    };
    let mut child = spawned.map_err(|e| {
        let shape = match e.kind() {
            std::io::ErrorKind::PermissionDenied => {
                "it is not executable by this user (permission denied)"
            }
            std::io::ErrorKind::NotFound => {
                "its interpreter or loader is missing (the file exists, what it needs to start does not)"
            }
            _ => "the operating system refused to start it",
        };
        format!(
            "`{tool}` (gate `{command}`) resolves for gate children at {} but cannot start: {shape} ({e}); {repair}",
            path.display()
        )
    })?;
    // ADR-234: a terminating signal to doctor kills the
    // probe tree instead of orphaning it.
    let _tree_guard = va_core::guard_child_tree(&child);
    let stdout_rx = child.stdout.take().map(spawn_capped_reader);
    let stderr_rx = child.stderr.take().map(spawn_capped_reader);
    let started = Instant::now();
    let deadline = started
        .checked_add(Duration::from_millis(timeout_ms))
        .unwrap_or_else(|| started + Duration::from_secs(3600));
    let status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break Some(status),
            Ok(None) => {
                if Instant::now() >= deadline {
                    va_core::kill_child_tree(&mut child);
                    let _ = child.wait();
                    break None;
                }
                std::thread::sleep(Duration::from_millis(10));
            }
            Err(e) => {
                // ADR-233: a wait failure is not a licence
                // to leave the tree running.
                va_core::kill_child_tree(&mut child);
                let _ = child.wait();
                return Err(format!(
                    "`{tool}` (gate `{command}`) resolves for gate children at {} but doctor could not wait on `{version_call}` ({e}); {repair}",
                    path.display()
                ));
            }
        }
    };
    // Readers finish when the pipes close. A grandchild that
    // inherited a pipe (npm spawning node) can hold one open
    // past the child's death, so collection is bounded too.
    // ADR-233: a pipe still held after the grace means a
    // grandchild of this probe is still alive; a version
    // probe has no legitimate long-lived offspring, so the
    // group is killed and collection retried — the reader
    // then reaches EOF with whatever the tool printed,
    // instead of the probe reporting an answered tool as
    // silent and leaving the grandchild running.
    // One shared grace for both pipes: collecting them
    // sequentially at 500 ms each gave a grandchild a
    // full second of life after the tool exited.
    let collect = |stdout: &mut Option<String>, stderr: &mut Option<String>| {
        let grace_end = Instant::now() + Duration::from_millis(500);
        for (slot, rx) in [(stdout, &stdout_rx), (stderr, &stderr_rx)] {
            if slot.is_none() {
                if let Some(rx) = rx {
                    let remaining = grace_end.saturating_duration_since(Instant::now());
                    *slot = rx.recv_timeout(remaining).ok();
                }
            }
        }
    };
    let mut stdout = None;
    let mut stderr = None;
    collect(&mut stdout, &mut stderr);
    if stdout.is_none() || stderr.is_none() {
        va_core::kill_child_tree(&mut child);
        let _ = child.wait();
        collect(&mut stdout, &mut stderr);
    }
    let stdout = stdout.unwrap_or_default();
    let stderr = stderr.unwrap_or_default();
    let Some(status) = status else {
        return Err(format!(
            "`{tool}` (gate `{command}`) resolves for gate children at {} but `{version_call}` did not answer within {timeout_ms} ms and was killed; a gate command would hang the same way; {repair}",
            path.display()
        ));
    };
    if status.success() {
        return match probe_first_line(&stdout, &stderr) {
            Some(line) => Ok(line),
            None => Err(format!(
                "`{tool}` (gate `{command}`) resolves for gate children at {} and `{version_call}` exited 0 but printed nothing, so doctor cannot prove it answers; {repair}",
                path.display()
            )),
        };
    }
    let first = probe_first_line(&stdout, &stderr)
        .map(|line| format!(": {line}"))
        .unwrap_or_default();
    match va_harness::baseline::gate_did_not_run(&stdout, &stderr) {
        Some(did) => Err(format!(
            "`{tool}` (gate `{command}`) resolves for gate children at {} but `{version_call}` failed ({status}){first}; {}",
            path.display(),
            did.remediation
        )),
        None => Err(format!(
            "`{tool}` (gate `{command}`) resolves for gate children at {} but `{version_call}` failed ({status}){first}; the gate command would fail the same way; {repair}",
            path.display()
        )),
    }
}

/// ADR-168 doctor check, executed since ADR-171: every gate
/// tool the workspace's canonical gate needs must resolve
/// on the child PATH gate commands run with AND answer its
/// version command when run as a gate child would run it.
/// Resolution is stated with the exact path and the version
/// line; a tool found only through the appended toolchain
/// directories says so, because that is the wave-81 shape
/// working as designed, not luck. An unresolvable or
/// unanswering tool fails with the remediation naming the
/// launching process / toolchain install as the fix site.
fn gate_toolchain_check(
    root: &Path,
    resolve: impl Fn(&str) -> Option<std::path::PathBuf>,
    shadow: impl Fn(&str) -> Option<std::path::PathBuf>,
    probe: impl Fn(&Path, &str, &str) -> Result<String, String>,
) -> DoctorCheck {
    let tools = gate_tools_for(root);
    if tools.is_empty() {
        return DoctorCheck::pass(
            "gate_toolchain",
            "no gate manifest at the workspace root, so no canonical gate toolchain to resolve",
        );
    }
    let inherited: Vec<std::path::PathBuf> = std::env::var_os("PATH")
        .map(|path| std::env::split_paths(&path).collect())
        .unwrap_or_default();
    let mut stated: Vec<String> = Vec::new();
    let mut missing: Vec<String> = Vec::new();
    for (command, tool) in &tools {
        match resolve(tool) {
            Some(path) => {
                // ADR-171: resolved is not answered. A broken
                // rustup shim (or a loader-broken install, a
                // dead interpreter) resolves on the child
                // PATH and then kills every gate command;
                // doctor runs the version probe so that
                // breakage fails here, with its remediation,
                // instead of after a run's deadline.
                match probe(&path, tool, command) {
                    Ok(version) => {
                        let via_appended = path
                            .parent()
                            .is_some_and(|dir| !inherited.iter().any(|entry| entry == dir));
                        stated.push(format!(
                            "`{tool}` (gate `{command}`) resolves for gate children at {} and answers `{version}`{}",
                            path.display(),
                            if via_appended {
                                " (not on this process's PATH; the appended toolchain bin directory covers it)"
                            } else {
                                ""
                            }
                        ));
                    }
                    Err(failure) => missing.push(failure),
                }
            }
            // ADR-169: unresolved but a non-executable
            // namesake sits on the PATH: the gate shell
            // reports permission denied, and the fix is that
            // file's permission, not an install. (With a
            // working install later on the PATH the shell
            // skips the namesake, measured dash+bash, so a
            // resolved tool passes above regardless.)
            None => match shadow(tool) {
                Some(shadow_path) => missing.push(format!(
                    "`{tool}` (gate `{command}`) exists at {} but is not executable, and no working install follows it on the gate PATH, so the gate shell reports permission denied; fix its execute permission or ownership, or point the PATH of the process that launched Assembly at a working install, then restart that process (for MCP, restart the server)",
                    shadow_path.display()
                )),
                None => missing.push(format!(
                    "`{tool}` (gate `{command}`): {}",
                    va_core::tool_not_found_remediation(tool)
                )),
            },
        }
    }
    if missing.is_empty() {
        DoctorCheck::pass("gate_toolchain", stated.join("; "))
    } else {
        DoctorCheck::fail(
            "gate_toolchain",
            missing.join("; "),
            "fix the toolchain install or the environment of the process that launches Assembly (its PATH/HOME/CARGO_HOME/RUSTUP_HOME), restart it (for MCP, restart the server), then re-run `vibe-assembly-agent doctor`",
        )
    }
}

/// Default per-call probe timeout: 30 s. Generous for a cold free-tier
/// model answering two words, short enough that a dead model cannot
/// hold a pre-flight hostage the way the 180 s planner timeout would.
pub const PROBE_DEFAULT_TIMEOUT_MS: u64 = 30_000;
/// Fail-closed bounds for an explicit probe timeout. Below 100 ms no
/// real model can answer, so the value is certainly a mistake; above
/// five minutes the probe has stopped being a pre-flight.
pub const PROBE_MIN_TIMEOUT_MS: u64 = 100;
pub const PROBE_MAX_TIMEOUT_MS: u64 = 300_000;
/// Output cap for the probe completion. A ceiling, not a target: the
/// model stops after the tiny envelope and spends nothing extra, but
/// a reasoning model needs room to think before it answers — too
/// small a cap comes back reasoning-only/truncated and would fail a
/// healthy model (ADR-141 shape probe).
const PROBE_MAX_TOKENS: u32 = 1024;

/// Validate an explicit probe timeout (fail-closed, never clamped).
pub fn validate_probe_timeout_ms(value: u64) -> Result<u64, String> {
    if !(PROBE_MIN_TIMEOUT_MS..=PROBE_MAX_TIMEOUT_MS).contains(&value) {
        return Err(format!(
            "probe timeout must be {PROBE_MIN_TIMEOUT_MS}..={PROBE_MAX_TIMEOUT_MS} ms"
        ));
    }
    Ok(value)
}

/// One probed model's outcome.
#[derive(Debug, Clone, Serialize)]
pub struct ProbeModelResult {
    pub model: String,
    pub ok: bool,
    pub latency_ms: u64,
    /// Temperature sent on the probe wire (ADR-141): the role-map
    /// operator value when set, else the per-model registry row.
    /// `null` means the field was omitted and the model default
    /// decided — exactly what a run would send.
    pub temperature: Option<f64>,
    /// Where that temperature came from, in auditable words
    /// (measured row, operator value, or unmeasured legacy).
    pub temperature_source: &'static str,
    /// True when a measured/stated registry row backs this model;
    /// false is the fail-closed unknown (legacy wire, labelled).
    pub contract_known: bool,
    /// `reasoning_effort` value sent, after ADR-109 role sizing
    /// and per-model coercion; `null` when omitted, as in a run.
    pub effort_wire: Option<&'static str>,
    /// Reply-shape verdict (ADR-141): `ok` (exact JSON envelope),
    /// `mismatch` (answered in an unusable shape; `error` names
    /// it), or `unanswered` (transport/auth failure, no shape to
    /// judge).
    pub shape: &'static str,
    /// Model id the gateway echoed, when present. Reported, not
    /// judged: a router may legitimately serve an alias.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub served_model: Option<String>,
    /// Reasoning wire field the reply carried beside (or instead
    /// of) final content, when seen.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_field_seen: Option<&'static str>,
    /// ADR-061 vocabulary: `upstream_unavailable` for the
    /// fallback-eligible classes (429 / 5xx / transport / timeout /
    /// null content), `shape_mismatch` when the candidate answered
    /// in a shape a run cannot use (ADR-141), `other` for
    /// everything else (auth, other 4xx, malformed replies).
    /// Present only on failure.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error_class: Option<&'static str>,
    /// The failure in words, bounded and credential-scrubbed.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

/// One mapped role's probe outcome.
#[derive(Debug, Clone, Serialize)]
pub struct RoleProbe {
    pub role: String,
    /// `pass` (primary answered, fallback answered too when present),
    /// `warn` (exactly one of primary/first-fallback answered — the
    /// role can run, but its cover or its first choice is dead),
    /// `fail` (nothing that could serve the role answered), or
    /// `skipped` (external role: the caller supplies it).
    pub status: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub primary: Option<ProbeModelResult>,
    /// The first fallback only: the chain's head is the cover a run
    /// would actually reach first, and probing the whole chain would
    /// multiply the spend for models a run rarely touches.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub fallback: Option<ProbeModelResult>,
}

/// The whole `--probe` report (ADR-063).
#[derive(Debug, Clone, Serialize)]
pub struct DoctorProbe {
    pub timeout_ms: u64,
    pub roles: Vec<RoleProbe>,
    /// True when any role's primary and first fallback both failed
    /// (or the probe could not run at all — see `note`).
    pub failed: bool,
    /// Why nothing (or nothing more) was probed, when that needs
    /// saying: no roles mapped, an unparseable role map, or a
    /// malformed Router endpoint override.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
}

/// Classify a probe failure in ADR-061's vocabulary, reusing the one
/// fallback-eligibility classifier a run's chain walk uses — a probe
/// failure a fallback could survive is exactly `upstream_unavailable`.
fn probe_error_class(error: &str) -> &'static str {
    if error.starts_with("shape mismatch:") {
        "shape_mismatch"
    } else if completion_failure_is_fallback_eligible(error) {
        "upstream_unavailable"
    } else {
        "other"
    }
}

/// Bound an error string for the report: an upstream body can be
/// arbitrarily large, and doctor output is read by agents.
fn bound_error(error: &str) -> String {
    const MAX: usize = 300;
    if error.chars().count() <= MAX {
        return error.to_string();
    }
    let truncated: String = error.chars().take(MAX).collect();
    format!("{truncated}…")
}

/// One probe completion: (role, model, configured effort,
/// operator temperature milli-units) -> shape verdict (ADR-141).
type ProbeCompleter<'a> =
    dyn FnMut(&str, &str, ReasoningEffort, Option<u32>) -> Result<ProbeShape, String> + 'a;

/// Probe every mapped role through `complete`.
///
/// The first fallback is probed **always**, not only when the primary
/// fails: the fallback is insurance, and insurance discovered dead at
/// the moment the primary dies mid-run is no insurance at all. The
/// cost of always is one tiny completion per fallback (at most six
/// roles, so at most twelve calls), paid only when an operator
/// explicitly asks for `--probe`; the cost of only-on-failure is a
/// silently dead chain. Calls are sequential: parallel probes would
/// race a free tier's rate limit and manufacture 429 failures a real
/// run — which calls one model at a time — would never see.
fn probe_roles(
    roles: &AgentRoles,
    timeout_ms: u64,
    complete: &mut ProbeCompleter<'_>,
) -> DoctorProbe {
    let mut report = DoctorProbe {
        timeout_ms,
        roles: Vec::new(),
        failed: false,
        note: None,
    };
    if roles.roles.is_empty() {
        report.note = Some(
            "no roles mapped in .ai/agent_roles.json — nothing to probe (the allocator and Router decide unmapped roles)"
                .to_string(),
        );
        return report;
    }
    let mut probe_one = |role: &str,
                         model: &str,
                         effort: ReasoningEffort,
                         operator_temperature_milli: Option<u32>| {
        // The wire facts are resolved before the call so the
        // report states them even when the candidate never answers.
        let contract = wire_contract_for(model);
        let temperature = resolve_temperature(operator_temperature_milli, model);
        let temperature_source = if operator_temperature_milli.is_some() {
            "operator value from the role map"
        } else {
            contract.temperature_source
        };
        let effort_wire = ReasoningEffort::role_default(role, effort)
            .resolve_for_model(model, false)
            .0;
        let started = Instant::now();
        let outcome = complete(role, model, effort, operator_temperature_milli);
        let latency_ms = started.elapsed().as_millis() as u64;
        let base = ProbeModelResult {
            model: model.to_string(),
            ok: false,
            latency_ms,
            temperature,
            temperature_source,
            contract_known: contract.known,
            effort_wire,
            shape: "unanswered",
            served_model: None,
            reasoning_field_seen: None,
            error_class: None,
            error: None,
        };
        match outcome {
            Ok(shape) => ProbeModelResult {
                ok: true,
                shape: "ok",
                served_model: shape.served_model,
                reasoning_field_seen: shape.reasoning_field_seen,
                ..base
            },
            Err(e) => {
                let class = probe_error_class(&e);
                ProbeModelResult {
                    shape: if class == "shape_mismatch" {
                        "mismatch"
                    } else {
                        "unanswered"
                    },
                    error_class: Some(class),
                    error: Some(bound_error(&e)),
                    ..base
                }
            }
        }
    };
    for (role, entry) in &roles.roles {
        if entry.is_external() {
            report.roles.push(RoleProbe {
                role: role.clone(),
                status: "skipped",
                primary: None,
                fallback: None,
            });
            continue;
        }
        let primary = probe_one(role, &entry.model, entry.effort, entry.temperature_milli);
        let fallback = entry
            .fallbacks
            .first()
            .map(|model| probe_one(role, model, entry.effort, entry.temperature_milli));
        let status = match (&primary, &fallback) {
            (p, None) if p.ok => "pass",
            (p, Some(f)) if p.ok && f.ok => "pass",
            (p, Some(f)) if p.ok != f.ok => "warn",
            _ => "fail",
        };
        if status == "fail" {
            report.failed = true;
        }
        report.roles.push(RoleProbe {
            role: role.clone(),
            status,
            primary: Some(primary),
            fallback,
        });
    }
    report
}

/// Run `call` with a hard wall-clock bound. `chat_completion`
/// draws from one total exchange budget (ADR-184/231), but
/// name resolution inside it is the system resolver's
/// unbounded call and the WinHTTP phases each carry their
/// own timeout; the probe's promise is that one call never
/// holds doctor longer than the timeout, so the call runs
/// on a thread and the wait is bounded here. On timeout the
/// thread is detached — its own budget still ends it, and
/// process exit ends it regardless.
fn call_bounded<T, F>(timeout_ms: u64, call: F) -> Result<T, String>
where
    T: Send + 'static,
    F: FnOnce() -> Result<T, String> + Send + 'static,
{
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let _ = tx.send(call());
    });
    match rx.recv_timeout(Duration::from_millis(timeout_ms)) {
        Ok(result) => result,
        Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
            Err(format!("probe timed out after {timeout_ms} ms"))
        }
        Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => {
            Err("probe call ended without a result".to_string())
        }
    }
}

/// Probe the mapped roles against one resolved endpoint. Split from
/// [`run_doctor_probe`] so tests can point it at a mock Router without
/// mutating the process environment.
fn probe_roles_at(
    roles: &AgentRoles,
    timeout_ms: u64,
    endpoint: &RouterEndpoint,
    auth: &RouterAuth,
    local: Option<(String, u16)>,
) -> DoctorProbe {
    // Credentials are scrubbed from any error text before it can reach
    // the report: an upstream that echoes request headers in its error
    // body must not turn doctor output into a credential leak.
    let secrets: Vec<String> = [auth.bearer.clone(), auth.api_key.clone()]
        .into_iter()
        .flatten()
        .filter(|s| !s.is_empty())
        .collect();
    let endpoint = endpoint.clone();
    let auth = auth.clone();
    let mut complete = move |role: &str,
                             model: &str,
                             effort: ReasoningEffort,
                             operator_temperature_milli: Option<u32>| {
        let endpoint = endpoint.clone();
        let auth = auth.clone();
        let local = local.clone();
        let secrets = secrets.clone();
        let role = role.to_string();
        let model = model.to_string();
        call_bounded(timeout_ms, move || {
            let ctx = RequestContext {
                role: Some(role.clone()),
                node_id: None,
                call_id: None,
                profile: Some("doctor-probe".to_string()),
                is_retry: false,
                // ADR-141: the effort a run resolves (ADR-109 role
                // sizing), not the raw map value — probing `auto`
                // while a run sends `low` would verify a wire no
                // run ever sends. Per-model coercion happens in
                // the client, as in a run.
                reasoning_effort: ReasoningEffort::role_default(&role, effort),
            };
            let messages = [ChatMessage::user(probe_prompt())];
            // ADR-141: the temperature a run resolves for this
            // candidate (operator value, else registry row, which
            // may omit the field) — never a probe-only constant.
            let temperature = resolve_temperature(operator_temperature_milli, &model);
            // The same completion path a run uses (ADR-057): the one
            // resolved endpoint, discovered auth, the resolved wire
            // contract — only the prompt, the output cap, and the
            // timeout differ.
            // A `local:` target probes the accepted local endpoint
            // with the inner id (ADR-113); without an accepted node
            // it fails closed here and is never sent to the Router.
            let completion = match local_model_id(&model) {
                Some(inner) => match &local {
                    Some((host, port)) => chat_completion(
                        host,
                        *port,
                        "/v1/chat/completions",
                        &RouterAuth {
                            bearer: local_token(),
                            api_key: None,
                        },
                        &ctx,
                        inner,
                        &messages,
                        temperature,
                        Some(PROBE_MAX_TOKENS),
                        timeout_ms,
                    ),
                    None => Err(format!(
                        "connect: local target `{model}` has no accepted Vibe Local endpoint — run `vibe-assembly-agent doctor --accept-local` with Vibe Local running"
                    )),
                },
                None => chat_completion(
                    &endpoint.host,
                    endpoint.port,
                    &endpoint.chat_path,
                    &auth,
                    &ctx,
                    &model,
                    &messages,
                    temperature,
                    Some(PROBE_MAX_TOKENS),
                    timeout_ms,
                ),
            }
            .map_err(|e| scrub_secrets(&e, &secrets))?;
            // ADR-141: answering is not enough — the reply must
            // be the exact JSON envelope shape a run parses, or
            // the probe fails loud with the exact mismatch.
            classify_probe_reply(&wire_contract_for(&model), &completion)
        })
    };
    probe_roles(roles, timeout_ms, &mut complete)
}

/// Replace every credential occurrence in `text` with `[redacted]`.
fn scrub_secrets(text: &str, secrets: &[String]) -> String {
    let mut out = text.to_string();
    for secret in secrets {
        out = out.replace(secret.as_str(), "[redacted]");
    }
    out
}

/// `doctor --probe` (ADR-063, shape contract ADR-141): prove each
/// mapped non-external role's primary and first fallback actually
/// answer in the exact JSON envelope shape, on the wire a run
/// sends, one tiny completion each, against the ADR-057 resolved
/// endpoint. A probe that cannot
/// run at all (unparseable role map, malformed endpoint override)
/// reports `failed` with the reason in `note` and sends nothing —
/// fail-closed, in-band, like every other doctor check.
pub fn run_doctor_probe(root: &Path, timeout_ms: u64) -> DoctorProbe {
    let cannot_probe = |note: String| DoctorProbe {
        timeout_ms,
        roles: Vec::new(),
        failed: true,
        note: Some(note),
    };
    if let Err(e) = validate_probe_timeout_ms(timeout_ms) {
        return cannot_probe(e);
    }
    let roles = match load_agent_roles(root) {
        Ok(Some(r)) => r,
        Ok(None) => AgentRoles::default(),
        Err(e) => {
            return cannot_probe(format!(
                "cannot probe: .ai/agent_roles.json does not parse: {e}"
            ))
        }
    };
    // A map whose probed candidates are all external/local never
    // calls the Router (ADR-113), so a malformed Router override
    // does not block its probe; the default endpoint value is then
    // never used, exactly as in the planner.
    let router_needed = roles.roles.values().any(|entry| {
        !entry.is_external()
            && (local_model_id(&entry.model).is_none()
                || entry
                    .fallbacks
                    .first()
                    .is_some_and(|f| local_model_id(f).is_none()))
    });
    let endpoint = match resolve_router_endpoint() {
        Ok(endpoint) => endpoint,
        Err(e) if router_needed => {
            return cannot_probe(format!(
                "cannot probe: invalid router endpoint: {e} — fix or unset the named VIBE_ROUTER_* variable; no completion was sent"
            ))
        }
        Err(_) => va_core::router_client::RouterEndpoint::default_endpoint(),
    };
    let auth = RouterAuth::discover(Some(root));
    let local =
        va_core::local_node::accepted_local_node(root, 400).map(|node| (node.host, node.port));
    if roles.roles.is_empty() {
        // ADR-181: a fresh workspace has no role map, and the old
        // probe proved nothing there while doctor said run_task.
        // An unmapped run resolves through Router assignment, so
        // probe exactly those assigned models (deduped: boss/code/
        // debug often share one). No assignment = the probe fails
        // closed with the fix, never a silent pass.
        let assignment = fetch_assignment(
            &endpoint.host,
            endpoint.port,
            &endpoint.assignment_path,
            &auth,
            5_000,
        );
        // ADR-544: a catalogue-only gateway's local
        // auto-combo is probeable, stated as what it is;
        // only a verdict with no usable roles fails closed.
        if !assignment.has_usable_roles() {
            // ADR-617: answered-but-refused names its fix.
            let detail = assignment.detail.as_deref().unwrap_or("offline");
            let fix = va_core::agent_errors::router_answered_fix(detail)
                .unwrap_or_else(|| "start your Router or point VIBE_ROUTER_URL at one".to_string());
            return cannot_probe(format!(
                "cannot probe: no roles mapped in .ai/agent_roles.json and no usable Router assignment ({detail}); {fix}, or pin roles with `vibe-assembly-agent roles-set --role boss --model <id>`, then re-run `vibe-assembly-agent doctor --probe --json`"
            ));
        }
        let probed = assignment_probe_roles(&assignment);
        let mut report = probe_roles_at(&probed, timeout_ms, &endpoint, &auth, local);
        report.note = Some(if assignment.is_catalogue_only() {
            format!(
                "no roles mapped in .ai/agent_roles.json — probed the {} distinct model(s) the local auto-combo picks from the catalogue (GET /v1/models answered; GET /v1/assignment did not, so this proves completions, not a Router assignment)",
                probed.roles.len()
            )
        } else {
            format!(
                "no roles mapped in .ai/agent_roles.json — probed the {} distinct model(s) Router assignment resolves unmapped roles to",
                probed.roles.len()
            )
        });
        return report;
    }
    probe_roles_at(&roles, timeout_ms, &endpoint, &auth, local)
}

/// The role map an unmapped run effectively uses (ADR-181): one
/// entry per distinct assigned model, keyed by the first role the
/// assignment gives it, so a shared boss/code/debug model is
/// probed once, not three times against a free tier.
fn assignment_probe_roles(assignment: &RouterAssignment) -> AgentRoles {
    let mut seen: Vec<String> = Vec::new();
    let mut roles = serde_json::Map::new();
    for role in &assignment.roles {
        if seen.contains(&role.model) {
            continue;
        }
        seen.push(role.model.clone());
        roles.insert(
            role.mode.clone(),
            serde_json::json!({ "model": role.model }),
        );
    }
    let doc = serde_json::json!({ "version": 3, "roles": roles }).to_string();
    va_core::agent_roles::parse_agent_roles(&doc).unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Read, Write};
    use std::sync::{Arc, Mutex};

    #[test]
    fn workspace_marker_shape_fails_closed_in_doctor() {
        // ADR-332: doctor judged the marker by `is_dir()`, so a
        // symlinked `.ai` passed workspace_initialised while
        // the role-map check beside it refused the same shape,
        // and a regular-file marker prescribed an `init .`
        // that refuses any existing `.ai`. The shape itself is
        // the failure now, with the move-aside fix named.
        let root = std::env::temp_dir().join(format!("va-adr332-doctor-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        let absent = workspace_initialised_check(&root);
        assert_eq!(absent.status, "fail");
        assert!(
            absent.detail.contains("no .ai/ directory"),
            "{}",
            absent.detail
        );
        std::fs::write(root.join(".ai"), "not a directory").unwrap();
        let file = workspace_initialised_check(&root);
        assert_eq!(file.status, "fail");
        assert!(
            file.detail.contains("not a real directory"),
            "{}",
            file.detail
        );
        assert!(
            file.fix
                .as_deref()
                .unwrap_or("")
                .contains("move the existing .ai aside"),
            "{file:?}"
        );
        std::fs::remove_file(root.join(".ai")).unwrap();
        #[cfg(unix)]
        {
            let outside = root.join("outside-ai");
            std::fs::create_dir_all(&outside).unwrap();
            std::os::unix::fs::symlink(&outside, root.join(".ai")).unwrap();
            let linked = workspace_initialised_check(&root);
            assert_eq!(linked.status, "fail");
            assert!(
                linked.detail.contains("not a real directory"),
                "{}",
                linked.detail
            );
            std::fs::remove_file(root.join(".ai")).unwrap();
        }
        std::fs::create_dir_all(root.join(".ai")).unwrap();
        assert_eq!(workspace_initialised_check(&root).status, "pass");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn gate_toolchain_check_states_resolution_or_names_the_fix() {
        // ADR-168: a Cargo workspace whose cargo does not
        // resolve for gate children fails doctor with the
        // remediation; a resolved cargo passes with its path;
        // no manifest is a stated pass, never silence.
        let root = std::env::temp_dir().join(format!("va-adr168-doctor-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();

        let answers = |_: &Path, tool: &str, _: &str| Ok(format!("{tool} 1.0.0"));
        let bare = gate_toolchain_check(&root, |_| None, |_| None, answers);
        assert_eq!(bare.status, "pass");
        assert!(bare.detail.contains("no gate manifest"), "{}", bare.detail);

        std::fs::write(root.join("Cargo.toml"), "[package]\n").unwrap();
        let missing = gate_toolchain_check(&root, |_| None, |_| None, answers);
        assert_eq!(missing.status, "fail");
        assert!(missing.detail.contains("`cargo`"), "{}", missing.detail);
        assert!(
            missing.detail.contains("$HOME/.cargo/bin"),
            "{}",
            missing.detail
        );
        assert!(
            missing.fix.as_deref().unwrap_or("").contains("restart"),
            "{missing:?}"
        );

        // Polyglot tree: the canonical gate is cargo alone, so
        // npm is never demanded.
        std::fs::write(root.join("package.json"), "{}\n").unwrap();
        let found = gate_toolchain_check(
            &root,
            |tool| {
                assert_eq!(tool, "cargo");
                Some(
                    std::path::PathBuf::from("/home/op")
                        .join(".cargo")
                        .join("bin")
                        .join("cargo"),
                )
            },
            |_| None,
            answers,
        );
        assert_eq!(found.status, "pass");
        let resolved = std::path::PathBuf::from("/home/op")
            .join(".cargo")
            .join("bin")
            .join("cargo");
        assert!(
            found.detail.contains(&resolved.display().to_string()),
            "{}",
            found.detail
        );
        assert!(
            found.detail.contains("answers `cargo 1.0.0`"),
            "{}",
            found.detail
        );
        // ADR-169: unresolved with a non-executable namesake
        // on the PATH fails doctor naming permission as the
        // fix; resolved behind a namesake passes, because
        // the gate shell skips it (measured dash+bash).
        let shadow_path = std::path::PathBuf::from("/home/op")
            .join("bin")
            .join("cargo");
        let shadowed =
            gate_toolchain_check(&root, |_| None, |_| Some(shadow_path.clone()), answers);
        assert_eq!(shadowed.status, "fail", "{}", shadowed.detail);
        assert!(
            shadowed.detail.contains("is not executable"),
            "{}",
            shadowed.detail
        );
        assert!(
            shadowed.detail.contains("permission denied"),
            "{}",
            shadowed.detail
        );
        let resolved_behind_shadow = gate_toolchain_check(
            &root,
            |_| {
                Some(
                    std::path::PathBuf::from("/home/op")
                        .join(".cargo")
                        .join("bin")
                        .join("cargo"),
                )
            },
            |_| Some(shadow_path.clone()),
            answers,
        );
        assert_eq!(
            resolved_behind_shadow.status, "pass",
            "{}",
            resolved_behind_shadow.detail
        );
        let _ = std::fs::remove_dir_all(&root);

        // The Python gate runs `python` (and `pytest` when
        // signalled), never `python3`: doctor checks the
        // tools the gate actually invokes.
        let py_root =
            std::env::temp_dir().join(format!("va-adr168-doctor-py-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&py_root);
        std::fs::create_dir_all(&py_root).unwrap();
        std::fs::write(py_root.join("pyproject.toml"), "[project]\n").unwrap();
        let python = gate_toolchain_check(
            &py_root,
            |tool| match tool {
                "python" => Some(std::path::PathBuf::from("/usr/bin/python")),
                _ => None,
            },
            |_| None,
            answers,
        );
        assert_eq!(python.status, "pass", "{}", python.detail);
        assert!(python.detail.contains("`python`"), "{}", python.detail);
        let _ = std::fs::remove_dir_all(&py_root);
    }

    #[test]
    fn gate_toolchain_check_fails_a_resolved_tool_that_does_not_answer() {
        // ADR-171: resolution is not proof. A resolved tool
        // whose version probe fails (the broken rustup shim
        // shape) fails doctor with the probe's remediation,
        // never a pass stating only the path.
        let root = std::env::temp_dir().join(format!("va-adr171-doctor-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        std::fs::write(root.join("Cargo.toml"), "[package]\n").unwrap();
        let broken = gate_toolchain_check(
            &root,
            |_| {
                Some(
                    std::path::PathBuf::from("/home/op")
                        .join(".cargo")
                        .join("bin")
                        .join("cargo"),
                )
            },
            |_| None,
            |_, _, _| {
                Err(
                    "`cargo` resolves but `cargo --version` failed; run `rustup default stable`"
                        .to_string(),
                )
            },
        );
        assert_eq!(broken.status, "fail", "{}", broken.detail);
        assert!(
            broken.detail.contains("rustup default stable"),
            "{}",
            broken.detail
        );
        assert!(
            broken.fix.as_deref().unwrap_or("").contains("RUSTUP_HOME"),
            "{broken:?}"
        );
        // `go` takes a subcommand; every other canonical
        // gate tool answers `--version`.
        assert_eq!(gate_tool_version_args("go"), &["version"]);
        for tool in [
            "cargo", "python", "pytest", "npx", "node", "npm", "cmake", "make", "cc",
        ] {
            assert_eq!(gate_tool_version_args(tool), &["--version"], "{tool}");
        }
        let _ = std::fs::remove_dir_all(&root);
    }

    #[cfg(unix)]
    #[test]
    fn gate_tool_probe_executes_bounds_and_classifies() {
        // ADR-171, real execution: an answering tool returns
        // its version line; the measured broken-rustup-shim
        // output classifies through ADR-169 and names the
        // rustup remediation; a missing interpreter fails at
        // spawn naming the shape; a hung tool is killed at
        // the bound, not waited on.
        use std::os::unix::fs::PermissionsExt;
        let root = std::env::temp_dir().join(format!("va-adr171-probe-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        let write_tool = |name: &str, body: &str| {
            let path = root.join(name);
            std::fs::write(&path, body).unwrap();
            std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).unwrap();
            path
        };

        let healthy = write_tool("cargo", "#!/bin/sh\necho 'cargo 1.100.0 (fake)'\n");
        let answered =
            probe_gate_tool(&healthy, "cargo", "cargo check --all-targets", &root, 5_000).unwrap();
        assert_eq!(answered, "cargo 1.100.0 (fake)");

        // Measured wave-85 shape: the real rustup shim with
        // an empty RUSTUP_HOME exits 1 with this text.
        let shim = write_tool(
            "cargo-shim",
            "#!/bin/sh\necho \"error: rustup could not choose a version of cargo to run, because one wasn't specified explicitly, and no default is configured.\" >&2\nexit 1\n",
        );
        let failure =
            probe_gate_tool(&shim, "cargo", "cargo check --all-targets", &root, 5_000).unwrap_err();
        assert!(failure.contains("could not choose a version"), "{failure}");
        assert!(failure.contains("rustup default stable"), "{failure}");

        let dead_interpreter = write_tool("cargo-dead", "#!/nonexistent/va171-interp\necho hi\n");
        let failure = probe_gate_tool(
            &dead_interpreter,
            "cargo",
            "cargo check --all-targets",
            &root,
            5_000,
        )
        .unwrap_err();
        assert!(failure.contains("cannot start"), "{failure}");
        assert!(failure.contains("interpreter"), "{failure}");

        let silent = write_tool("cargo-silent", "#!/bin/sh\nexit 0\n");
        let failure = probe_gate_tool(&silent, "cargo", "cargo check --all-targets", &root, 5_000)
            .unwrap_err();
        assert!(failure.contains("printed nothing"), "{failure}");

        // ADR-176 (CI-measured ETXTBSY): a tool still open for
        // writing refuses exec transiently; the probe retries
        // inside its bound instead of calling the install
        // broken. The writer closes after 150 ms, well inside
        // the retry window.
        let busy = write_tool("cargo-busy", "#!/bin/sh\necho 'cargo 1.100.0 (busy)'\n");
        let writer = std::fs::OpenOptions::new().write(true).open(&busy).unwrap();
        let closer = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(150));
            drop(writer);
        });
        let answered =
            probe_gate_tool(&busy, "cargo", "cargo check --all-targets", &root, 5_000).unwrap();
        assert_eq!(answered, "cargo 1.100.0 (busy)");
        closer.join().unwrap();

        let hung = write_tool("cargo-hung", "#!/bin/sh\nsleep 30\n");
        let started = Instant::now();
        let failure =
            probe_gate_tool(&hung, "cargo", "cargo check --all-targets", &root, 300).unwrap_err();
        assert!(
            failure.contains("did not answer within 300 ms"),
            "{failure}"
        );
        assert!(
            started.elapsed() < Duration::from_secs(5),
            "probe outlived its bound: {:?}",
            started.elapsed()
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[cfg(unix)]
    #[test]
    fn gate_tool_probe_kills_grandchildren_it_spawned() {
        // ADR-233: the probe was the last hand-rolled
        // deadline that killed only the direct child. A
        // tool whose version command backgrounds a
        // grandchild and then hangs left that grandchild
        // running past the stated kill (it wrote its marker
        // a second later); a tool that answered and exited
        // while its grandchild held the pipes was read as
        // "printed nothing" because collection gave up
        // before EOF, and the grandchild still lived. Both
        // shapes must end with the whole process group
        // dead and, for the answering tool, its version
        // line read.
        use std::os::unix::fs::PermissionsExt;
        let root = std::env::temp_dir().join(format!("va-adr233-probe-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        let write_tool = |name: &str, body: &str| {
            let path = root.join(name);
            std::fs::write(&path, body).unwrap();
            std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).unwrap();
            path
        };

        let hung_marker = root.join("hung-grandchild-ran");
        let hung = write_tool(
            "cargo-hung-tree",
            &format!(
                "#!/bin/sh\n(sleep 1; touch {}) &\nsleep 30\n",
                hung_marker.display()
            ),
        );
        let failure =
            probe_gate_tool(&hung, "cargo", "cargo check --all-targets", &root, 300).unwrap_err();
        assert!(
            failure.contains("did not answer within 300 ms"),
            "{failure}"
        );

        let answered_marker = root.join("answered-grandchild-ran");
        let answered = write_tool(
            "cargo-answered-tree",
            &format!(
                "#!/bin/sh\necho 'cargo 1.100.0 (fake)'\n(sleep 1; touch {}) &\nexit 0\n",
                answered_marker.display()
            ),
        );
        let line = probe_gate_tool(
            &answered,
            "cargo",
            "cargo check --all-targets",
            &root,
            5_000,
        )
        .unwrap();
        assert_eq!(line, "cargo 1.100.0 (fake)");

        // Long enough for either surviving grandchild to
        // write its marker (1 s after its spawn).
        std::thread::sleep(Duration::from_millis(1_600));
        assert!(
            !hung_marker.exists(),
            "grandchild of a timed-out probe survived the kill"
        );
        assert!(
            !answered_marker.exists(),
            "grandchild of an answered probe outlived the probe"
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    fn roles_from(doc: &str) -> AgentRoles {
        va_core::agent_roles::parse_agent_roles(doc).unwrap()
    }

    /// A mock Router: answers each connection with the next scripted
    /// `(status, body)`, recording every request head + body. One
    /// accept per call, matching the client's `Connection: close`.
    fn run_mock_router(
        responses: Vec<(u16, String)>,
    ) -> (u16, std::thread::JoinHandle<()>, Arc<Mutex<Vec<String>>>) {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let seen: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
        let seen_in_thread = seen.clone();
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
                seen_in_thread
                    .lock()
                    .unwrap()
                    .push(format!("{head_text}{}", String::from_utf8_lossy(&body_buf)));
                let reason = match status {
                    200 => "OK",
                    401 => "Unauthorized",
                    503 => "Service Unavailable",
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
        (port, handle, seen)
    }

    fn endpoint_at(port: u16) -> RouterEndpoint {
        RouterEndpoint {
            host: "127.0.0.1".to_string(),
            port,
            assignment_path: "/v1/assignment".to_string(),
            chat_path: "/v1/chat/completions".to_string(),
            models_path: "/v1/models".to_string(),
        }
    }

    fn ok_body() -> String {
        r#"{"choices":[{"message":{"content":"{\"ok\":true}"}}],"model":"m"}"#.to_string()
    }

    #[test]
    fn probe_healthy_model_reports_ok_and_latency() {
        let roles = roles_from(r#"{"version":3,"roles":{"code":{"model":"healthy-model"}}}"#);
        let (port, server, seen) = run_mock_router(vec![(200, ok_body())]);
        let report = probe_roles_at(
            &roles,
            5_000,
            &endpoint_at(port),
            &RouterAuth::default(),
            None,
        );
        server.join().unwrap();
        assert!(!report.failed, "{report:?}");
        assert_eq!(report.roles.len(), 1);
        assert_eq!(report.roles[0].status, "pass");
        let primary = report.roles[0].primary.as_ref().unwrap();
        assert!(primary.ok);
        assert_eq!(primary.model, "healthy-model");
        assert!(primary.error_class.is_none());
        // Latency is measured and reported (a local mock answers in
        // well under the timeout; the value itself is not asserted
        // beyond being present in the serialized report).
        let json = serde_json::to_value(&report).unwrap();
        assert!(json["roles"][0]["primary"]["latency_ms"].is_u64());
        // The wire request is the tiny probe: right path, model,
        // prompt, and small output cap.
        let requests = seen.lock().unwrap();
        assert_eq!(requests.len(), 1);
        assert!(
            requests[0].starts_with("POST /v1/chat/completions"),
            "{}",
            requests[0]
        );
        assert!(requests[0].contains("healthy-model"), "{}", requests[0]);
        assert!(requests[0].contains("exactly this JSON"), "{}", requests[0]);
        assert!(
            requests[0].contains("\"max_tokens\":1024"),
            "{}",
            requests[0]
        );
        // ADR-141 wire facts: unknown model keeps the labelled
        // legacy temperature, code-role auto effort sizes to low,
        // and the exact envelope shape passed.
        assert_eq!(primary.temperature, Some(0.2));
        assert!(!primary.contract_known);
        assert!(primary.temperature_source.contains("unmeasured"));
        assert_eq!(primary.effort_wire, Some("low"));
        assert_eq!(primary.shape, "ok");
        assert_eq!(primary.served_model.as_deref(), Some("m"));
        assert!(
            requests[0].contains("\"temperature\":0.2"),
            "{}",
            requests[0]
        );
        assert!(
            requests[0].contains("\"reasoning_effort\":\"low\""),
            "{}",
            requests[0]
        );
    }

    #[test]
    fn probe_qwen4_omits_temperature_and_operator_value_wins() {
        // ADR-141: the measured Qwen4 row omits `temperature` on
        // the probe wire exactly as a run does; an operator value
        // in the role map overrides the row.
        let roles = roles_from(r#"{"version":3,"roles":{"code":{"model":"qwen/qwen4-35b-a3b"}}}"#);
        let (port, server, seen) = run_mock_router(vec![(200, ok_body())]);
        let report = probe_roles_at(
            &roles,
            5_000,
            &endpoint_at(port),
            &RouterAuth::default(),
            None,
        );
        server.join().unwrap();
        assert!(!report.failed, "{report:?}");
        let primary = report.roles[0].primary.as_ref().unwrap();
        assert_eq!(primary.temperature, None);
        assert!(primary.contract_known);
        assert!(primary.temperature_source.contains("measured"));
        let requests = seen.lock().unwrap();
        assert!(
            !requests[0].contains("\"temperature\""),
            "omitted temperature must not ride the wire: {}",
            requests[0]
        );
        drop(requests);

        let roles = roles_from(
            r#"{"version":3,"roles":{"code":{"model":"qwen/qwen4-35b-a3b","temperature":0.7}}}"#,
        );
        let (port, server, seen) = run_mock_router(vec![(200, ok_body())]);
        let report = probe_roles_at(
            &roles,
            5_000,
            &endpoint_at(port),
            &RouterAuth::default(),
            None,
        );
        server.join().unwrap();
        assert!(!report.failed, "{report:?}");
        let primary = report.roles[0].primary.as_ref().unwrap();
        assert_eq!(primary.temperature, Some(0.7));
        assert!(primary.temperature_source.contains("operator"));
        let requests = seen.lock().unwrap();
        assert!(
            requests[0].contains("\"temperature\":0.7"),
            "{}",
            requests[0]
        );
    }

    #[test]
    fn probe_shape_mismatch_fails_loud_with_exact_reason() {
        // ADR-141: answering in prose is not answering in shape.
        let roles = roles_from(r#"{"version":3,"roles":{"code":{"model":"prose-model"}}}"#);
        let (port, server, _seen) = run_mock_router(vec![(
            200,
            r#"{"choices":[{"message":{"content":"Sure, here you go!"}}],"model":"m"}"#.to_string(),
        )]);
        let report = probe_roles_at(
            &roles,
            5_000,
            &endpoint_at(port),
            &RouterAuth::default(),
            None,
        );
        server.join().unwrap();
        assert!(report.failed, "a shape mismatch with no fallback fails");
        let primary = report.roles[0].primary.as_ref().unwrap();
        assert!(!primary.ok);
        assert_eq!(primary.shape, "mismatch");
        assert_eq!(primary.error_class, Some("shape_mismatch"));
        let error = primary.error.as_deref().unwrap();
        assert!(error.contains("shape mismatch"), "{error}");
        assert!(error.contains("Sure, here you go!"), "{error}");

        // Reasoning-only is named with its wire field, not
        // mistaken for a transport failure.
        let (port, server, _seen) = run_mock_router(vec![(
            200,
            r#"{"choices":[{"message":{"content":null,"reasoning_content":"thinking hard"}}],"model":"m"}"#
                .to_string(),
        )]);
        let report = probe_roles_at(
            &roles,
            5_000,
            &endpoint_at(port),
            &RouterAuth::default(),
            None,
        );
        server.join().unwrap();
        assert!(report.failed);
        let primary = report.roles[0].primary.as_ref().unwrap();
        assert_eq!(primary.shape, "mismatch");
        assert_eq!(primary.error_class, Some("shape_mismatch"));
        let error = primary.error.as_deref().unwrap();
        assert!(error.contains("reasoning-only"), "{error}");
        assert!(error.contains("reasoning_content"), "{error}");
    }

    #[test]
    fn probe_dead_model_reports_error_class() {
        // 503 is fallback-eligible: upstream_unavailable (ADR-061).
        let roles = roles_from(r#"{"version":3,"roles":{"code":{"model":"dead-model"}}}"#);
        let (port, server, _seen) = run_mock_router(vec![(
            503,
            r#"{"error":{"message":"overloaded"}}"#.to_string(),
        )]);
        let report = probe_roles_at(
            &roles,
            5_000,
            &endpoint_at(port),
            &RouterAuth::default(),
            None,
        );
        server.join().unwrap();
        assert!(report.failed, "no fallback: a dead primary fails the probe");
        assert_eq!(report.roles[0].status, "fail");
        let primary = report.roles[0].primary.as_ref().unwrap();
        assert!(!primary.ok);
        assert_eq!(primary.error_class, Some("upstream_unavailable"));
        assert!(primary.error.as_ref().unwrap().contains("HTTP 503"));

        // 401 is not fallback-eligible: the upstream answered, the
        // credentials are wrong — `other`, with the detail in words.
        let (port, server, _seen) = run_mock_router(vec![(
            401,
            r#"{"error":{"message":"bad key"}}"#.to_string(),
        )]);
        let report = probe_roles_at(
            &roles,
            5_000,
            &endpoint_at(port),
            &RouterAuth::default(),
            None,
        );
        server.join().unwrap();
        assert!(report.failed);
        let primary = report.roles[0].primary.as_ref().unwrap();
        assert_eq!(primary.error_class, Some("other"));
        assert!(primary.error.as_ref().unwrap().contains("401"));
    }

    #[test]
    fn probe_fallback_always_probed_and_covers_a_dead_primary() {
        let roles = roles_from(
            r#"{"version":3,"roles":{"code":{"model":"dead-model","fallbacks":["spare-model"]},"boss":{"model":"external"}}}"#,
        );
        // Boss is external (skipped, no call); code's primary dies,
        // its first fallback answers.
        let (port, server, seen) = run_mock_router(vec![
            (503, r#"{"error":{"message":"overloaded"}}"#.to_string()),
            (200, ok_body()),
        ]);
        let report = probe_roles_at(
            &roles,
            5_000,
            &endpoint_at(port),
            &RouterAuth::default(),
            None,
        );
        server.join().unwrap();
        assert!(!report.failed, "the fallback covers the role: {report:?}");
        let boss = report.roles.iter().find(|r| r.role == "boss").unwrap();
        assert_eq!(boss.status, "skipped");
        assert!(boss.primary.is_none());
        let code = report.roles.iter().find(|r| r.role == "code").unwrap();
        assert_eq!(code.status, "warn", "covered, but the first choice is dead");
        assert!(!code.primary.as_ref().unwrap().ok);
        assert!(code.fallback.as_ref().unwrap().ok);
        assert_eq!(seen.lock().unwrap().len(), 2, "external roles send nothing");

        // Primary healthy, fallback dead: the fallback is still probed
        // (always, not only on primary failure) and the dead insurance
        // surfaces as a warning, not silence and not a failure.
        let (port, server, seen) = run_mock_router(vec![
            (200, ok_body()),
            (503, r#"{"error":{"message":"overloaded"}}"#.to_string()),
        ]);
        let report = probe_roles_at(
            &roles,
            5_000,
            &endpoint_at(port),
            &RouterAuth::default(),
            None,
        );
        server.join().unwrap();
        assert!(!report.failed);
        let code = report.roles.iter().find(|r| r.role == "code").unwrap();
        assert_eq!(code.status, "warn");
        assert!(code.primary.as_ref().unwrap().ok);
        assert!(!code.fallback.as_ref().unwrap().ok);
        assert_eq!(seen.lock().unwrap().len(), 2);

        // Both dead: the role fails, and so does the probe.
        let (port, server, _seen) = run_mock_router(vec![
            (503, r#"{"error":{"message":"overloaded"}}"#.to_string()),
            (503, r#"{"error":{"message":"overloaded"}}"#.to_string()),
        ]);
        let report = probe_roles_at(
            &roles,
            5_000,
            &endpoint_at(port),
            &RouterAuth::default(),
            None,
        );
        server.join().unwrap();
        assert!(report.failed);
        let code = report.roles.iter().find(|r| r.role == "code").unwrap();
        assert_eq!(code.status, "fail");
    }

    #[test]
    fn probe_timeout_bounds_the_call_and_validates_fail_closed() {
        // The hard bound: a call that would take 2 s is reported as a
        // timeout at the configured bound, classified upstream.
        let started = Instant::now();
        let result: Result<(), String> = call_bounded(100, || {
            std::thread::sleep(Duration::from_millis(2_000));
            Ok(())
        });
        let error = result.unwrap_err();
        assert!(error.contains("timed out"), "{error}");
        assert_eq!(probe_error_class(&error), "upstream_unavailable");
        assert!(
            started.elapsed() < Duration::from_millis(1_000),
            "the bound, not the call, decides when doctor returns"
        );
        // Fail-closed validation: out-of-range is an error, never a clamp.
        assert_eq!(validate_probe_timeout_ms(30_000), Ok(30_000));
        assert!(validate_probe_timeout_ms(0).is_err());
        assert!(validate_probe_timeout_ms(99).is_err());
        assert!(validate_probe_timeout_ms(300_001).is_err());
    }

    #[test]
    fn probe_never_prints_credentials() {
        // An upstream echoing the bearer token in its error body must
        // not leak it into the report.
        let roles = roles_from(r#"{"version":3,"roles":{"code":{"model":"m"}}}"#);
        let (port, server, _seen) = run_mock_router(vec![(
            503,
            r#"{"error":{"message":"rejected Bearer secret-token-value"}}"#.to_string(),
        )]);
        let auth = RouterAuth {
            bearer: Some("secret-token-value".to_string()),
            api_key: Some("secret-api-key".to_string()),
        };
        let report = probe_roles_at(&roles, 5_000, &endpoint_at(port), &auth, None);
        server.join().unwrap();
        let json = serde_json::to_string(&report).unwrap();
        assert!(!json.contains("secret-token-value"), "{json}");
        assert!(!json.contains("secret-api-key"), "{json}");
        assert!(json.contains("[redacted]"), "{json}");
    }

    fn local_state(
        node: Option<LocalNodeStatus>,
        record: Result<Option<LocalOfferRecord>, String>,
    ) -> LocalDoctorState {
        LocalDoctorState {
            node,
            record,
            host: "127.0.0.1".to_string(),
            port: 20129,
            endpoint_error: None,
            discovery_error: None,
        }
    }

    fn detected_node() -> LocalNodeStatus {
        LocalNodeStatus {
            host: "127.0.0.1".to_string(),
            port: 20129,
            endpoint: "http://127.0.0.1:20129".to_string(),
            reachable: true,
            models: vec!["qwen3-1.7b".to_string()],
            backend: Some("vulkan".to_string()),
            device: None,
            lan: false,
            latency_ms: Some(3),
        }
    }

    fn doctor_root(tag: &str, roles_doc: &str) -> std::path::PathBuf {
        let root = std::env::temp_dir().join(format!(
            "va-doctor-{tag}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos()
        ));
        std::fs::create_dir_all(root.join(".ai")).unwrap();
        std::fs::write(root.join(".ai").join("agent_roles.json"), roles_doc).unwrap();
        root
    }

    #[test]
    fn doctor_local_env_error_fails_and_names_the_variable() {
        // ADR-205 named the variable with no probe and no
        // invented endpoint, but only as a warning: doctor
        // exited 0 and said run_task over configuration the
        // operator had stated wrong, while the human doctor
        // fails the same values (ADR-357). A stated local
        // configuration that cannot bind fails this check too.
        let root = doctor_root(
            "local-env-error",
            r#"{"version":3,"roles":{"code":{"model":"healthy-model"}}}"#,
        );
        let advertised = Ok(vec![GatewayModel {
            id: "healthy-model".to_string(),
            ..Default::default()
        }]);
        let mut state = local_state(None, Ok(None));
        state.host = String::new();
        state.port = 0;
        state.endpoint_error =
            Some("invalid VIBE_LOCAL_PORT `2013O`: expected a port number".to_string());
        let checks = run_doctor_checks_with(&root, &advertised, &state);
        let local = checks
            .iter()
            .find(|c| c.name == "vibe_local_reachable")
            .unwrap();
        assert_eq!(local.status, "fail", "{checks:?}");
        assert!(local.detail.contains("VIBE_LOCAL_PORT"), "{}", local.detail);
        assert!(local.detail.contains("no probe"), "{}", local.detail);
    }

    #[test]
    fn doctor_discovery_env_error_fails_and_names_the_variable() {
        // ADR-360: the agent doctor never checked
        // VIBE_LOCAL_DISCOVERY_PORT at all, so a malformed
        // stated value silently disabled discovery (the
        // sentinel port 0) while doctor reported no failure;
        // the human doctor fails the same value (ADR-357).
        let root = doctor_root(
            "discovery-env-error",
            r#"{"version":3,"roles":{"code":{"model":"healthy-model"}}}"#,
        );
        let advertised = Ok(vec![GatewayModel {
            id: "healthy-model".to_string(),
            ..Default::default()
        }]);

        // Discovery error alone: its own failed check naming
        // the variable, the optional local node still a pass.
        let mut state = local_state(None, Ok(None));
        state.discovery_error =
            Some("invalid VIBE_LOCAL_DISCOVERY_PORT `bogus`: expected a port number".to_string());
        let checks = run_doctor_checks_with(&root, &advertised, &state);
        let discovery = checks.iter().find(|c| c.name == "lan_discovery").unwrap();
        assert_eq!(discovery.status, "fail", "{checks:?}");
        assert!(
            discovery.detail.contains("VIBE_LOCAL_DISCOVERY_PORT"),
            "{}",
            discovery.detail
        );
        assert!(
            discovery
                .fix
                .as_deref()
                .is_some_and(|fix| fix.contains("VIBE_LOCAL_DISCOVERY_PORT")),
            "{discovery:?}"
        );
        let local = checks
            .iter()
            .find(|c| c.name == "vibe_local_reachable")
            .unwrap();
        assert_eq!(local.status, "pass", "{checks:?}");

        // Both stated values wrong: both checks fail, neither
        // masks the other.
        state.host = String::new();
        state.port = 0;
        state.endpoint_error =
            Some("invalid VIBE_LOCAL_PORT `2013O`: expected a port number".to_string());
        let checks = run_doctor_checks_with(&root, &advertised, &state);
        for name in ["vibe_local_reachable", "lan_discovery"] {
            let check = checks.iter().find(|c| c.name == name).unwrap();
            assert_eq!(check.status, "fail", "{name}: {checks:?}");
        }

        // Survivor: no stated error, no discovery check at
        // all, absence of the optional node stays a pass.
        let checks = run_doctor_checks_with(&root, &advertised, &LocalDoctorState::absent());
        assert!(
            checks.iter().all(|c| c.name != "lan_discovery"),
            "usable discovery states nothing extra: {checks:?}"
        );
        let local = checks
            .iter()
            .find(|c| c.name == "vibe_local_reachable")
            .unwrap();
        assert_eq!(local.status, "pass", "{checks:?}");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn doctor_local_offer_states_are_honest_and_never_spam() {
        // ADR-113 item 4: no local node => no error, no offer, normal
        // operation. The check passes and states the optional fact.
        let root = doctor_root(
            "local-absent",
            r#"{"version":3,"roles":{"code":{"model":"healthy-model"}}}"#,
        );
        let advertised = Ok(vec![GatewayModel {
            id: "healthy-model".to_string(),
            ..Default::default()
        }]);
        let checks = run_doctor_checks_with(&root, &advertised, &LocalDoctorState::absent());
        let local = checks
            .iter()
            .find(|c| c.name == "vibe_local_reachable")
            .unwrap();
        assert_eq!(local.status, "pass", "{checks:?}");
        assert!(local.detail.contains("optional"), "{}", local.detail);
        assert!(local.fix.is_none(), "absence offers nothing: {local:?}");
        assert!(
            checks.iter().all(|c| c.name != "local_models_resolvable"),
            "no local targets, no extra check: {checks:?}"
        );

        // Detected, no answer: the one offer, with both answers named.
        let checks = run_doctor_checks_with(
            &root,
            &advertised,
            &local_state(Some(detected_node()), Ok(None)),
        );
        let local = checks
            .iter()
            .find(|c| c.name == "vibe_local_reachable")
            .unwrap();
        assert_eq!(local.status, "warn");
        assert!(
            local.detail.contains("3 ms"),
            "health badge: {}",
            local.detail
        );
        assert!(local.detail.contains("qwen3-1.7b"), "{}", local.detail);
        assert!(
            local.detail.contains("weak"),
            "stated tier: {}",
            local.detail
        );
        let fix = local.fix.as_deref().unwrap();
        assert!(fix.contains("--accept-local"), "{fix}");
        assert!(fix.contains("--decline-local"), "{fix}");

        // Declined: remembered, quiet pass, health still stated.
        let declined = LocalOfferRecord::for_node(LocalOfferState::Declined, &detected_node());
        let checks = run_doctor_checks_with(
            &root,
            &advertised,
            &local_state(Some(detected_node()), Ok(Some(declined))),
        );
        let local = checks
            .iter()
            .find(|c| c.name == "vibe_local_reachable")
            .unwrap();
        assert_eq!(local.status, "pass");
        assert!(
            local.detail.contains("declined (remembered)"),
            "{}",
            local.detail
        );
        assert!(local.fix.is_none());

        // Accepted but down: warn, because local roles depend on it.
        let accepted = LocalOfferRecord::for_node(LocalOfferState::Accepted, &detected_node());
        let checks =
            run_doctor_checks_with(&root, &advertised, &local_state(None, Ok(Some(accepted))));
        let local = checks
            .iter()
            .find(|c| c.name == "vibe_local_reachable")
            .unwrap();
        assert_eq!(local.status, "warn");
        assert!(local.detail.contains("not answering"), "{}", local.detail);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn doctor_local_targets_resolve_against_the_local_catalogue() {
        let root = doctor_root(
            "local-targets",
            r#"{"version":3,"roles":{"chat":{"model":"local:qwen3-1.7b"}}}"#,
        );
        // Router down does not fail a local role: models_resolvable
        // warns about the Router, local check judges the local list.
        let advertised: Result<Vec<GatewayModel>, String> = Err("down".to_string());
        let accepted = LocalOfferRecord::for_node(LocalOfferState::Accepted, &detected_node());
        let checks = run_doctor_checks_with(
            &root,
            &advertised,
            &local_state(Some(detected_node()), Ok(Some(accepted))),
        );
        let local = checks
            .iter()
            .find(|c| c.name == "local_models_resolvable")
            .unwrap();
        assert_eq!(local.status, "pass", "{checks:?}");
        assert!(local.detail.contains("weak · 1.7B"), "{}", local.detail);

        // Not accepted: the local target fails with the accept fix.
        let checks = run_doctor_checks_with(
            &root,
            &advertised,
            &local_state(Some(detected_node()), Ok(None)),
        );
        let local = checks
            .iter()
            .find(|c| c.name == "local_models_resolvable")
            .unwrap();
        assert_eq!(local.status, "fail");
        assert!(local.fix.as_deref().unwrap().contains("--accept-local"));
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn apply_local_offer_action_persists_and_fails_closed() {
        let root = doctor_root("local-apply", r#"{"version":3,"roles":{}}"#);
        // Decline with no node answering still records the answer.
        // (The offer target here is the default endpoint; whether a
        // node answers on it in the sandbox, the record must land.)
        let message = apply_local_offer_action(&root, LocalOfferAction::Decline).unwrap();
        assert!(message.contains("declined"), "{message}");
        let record = load_local_offer(&root).unwrap().unwrap();
        assert_eq!(record.state, LocalOfferState::Declined);
        // Reset forgets it.
        apply_local_offer_action(&root, LocalOfferAction::Reset).unwrap();
        assert_eq!(load_local_offer(&root).unwrap(), None);
        // Slug parsing is fail-closed.
        assert_eq!(
            LocalOfferAction::parse("accept"),
            Ok(LocalOfferAction::Accept)
        );
        assert!(LocalOfferAction::parse("maybe").is_err());
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn probe_local_target_completes_on_the_local_endpoint() {
        // ADR-113: --probe sends a local target to the local endpoint
        // with the inner id; the Router mock must see nothing, and
        // without an accepted endpoint the probe fails closed.
        let roles = roles_from(r#"{"version":3,"roles":{"chat":{"model":"local:qwen3-1.7b"}}}"#);
        let (local_port, local_server, local_seen) = run_mock_router(vec![(200, ok_body())]);
        let report = probe_roles_at(
            &roles,
            5_000,
            &endpoint_at(1),
            &RouterAuth::default(),
            Some(("127.0.0.1".to_string(), local_port)),
        );
        local_server.join().unwrap();
        assert!(!report.failed, "{report:?}");
        let requests = local_seen.lock().unwrap();
        assert_eq!(requests.len(), 1);
        assert!(requests[0].contains("qwen3-1.7b"), "{}", requests[0]);
        assert!(!requests[0].contains("local:qwen3"), "{}", requests[0]);
        drop(requests);

        let report = probe_roles_at(&roles, 5_000, &endpoint_at(1), &RouterAuth::default(), None);
        assert!(report.failed, "no accepted endpoint fails closed");
        let primary = report.roles[0].primary.as_ref().unwrap();
        assert!(primary.error.as_deref().unwrap().contains("--accept-local"));
    }

    #[test]
    fn router_assignment_check_warns_on_unproven_readiness() {
        // ADR-181: ready + never_observed + last error warns with
        // the probe as fix; unusable assignment beside a live
        // catalogue fails; beside a dead catalogue it warns (the
        // router_reachable fail already carries the verdict).
        let assignment = va_core::router_client::parse_assignment(
            r#"{"roles":{"boss":{"model":"big","class":"flagship","status":"ready",
                "readiness":{"basis":"never_observed","last_error_status":403,
                             "last_success_age_secs":null,"retry_after_secs":null}},
               "chat":{"model":"tiny","class":"fast","status":"cooling"}}}"#,
        )
        .unwrap();
        let check = router_assignment_check(&assignment, true);
        assert_eq!(check.name, "router_assignment");
        assert_eq!(check.status, "warn", "{check:?}");
        assert!(check.detail.contains("HTTP 403"), "{}", check.detail);
        assert!(check.detail.contains("cooling"), "{}", check.detail);
        assert!(
            check
                .fix
                .as_deref()
                .unwrap_or("")
                .contains("doctor --probe"),
            "{check:?}"
        );
        let offline = RouterAssignment::offline("gateway unreachable: refused");
        assert_eq!(router_assignment_check(&offline, true).status, "fail");
        assert_eq!(router_assignment_check(&offline, false).status, "warn");
        // ADR-544: catalogue-only warns stating what
        // answered and what is missing; it never passes as
        // a live assignment.
        let catalogue = va_core::router_client::assignment_from_models(
            &["model-a".to_string(), "model-b".to_string()],
            "Universal Gateway (/v1/models fallback)",
        );
        assert!(!catalogue.is_live());
        assert_eq!(catalogue.verdict(), "catalogue_only");
        let check = router_assignment_check(&catalogue, true);
        assert_eq!(check.status, "warn", "{check:?}");
        assert!(check.detail.contains("catalogue only"), "{}", check.detail);
        assert!(check.detail.contains("GET /v1/models"), "{}", check.detail);
        assert!(
            check.detail.contains("GET /v1/assignment"),
            "{}",
            check.detail
        );
        assert!(
            !check.detail.contains("assignment answered"),
            "{}",
            check.detail
        );
        // Probe synthesis dedupes a shared boss/code/debug model.
        let shared = va_core::router_client::parse_assignment(
            r#"{"roles":{"boss":{"model":"same"},"code":{"model":"same"},
                         "debug":{"model":"same"},"chat":{"model":"tiny"}}}"#,
        )
        .unwrap();
        // ADR-193: coder seats on the Boss model warn that the
        // subscription saving is minimal for those seats.
        let shared_check = router_assignment_check(&shared, true);
        assert_eq!(shared_check.status, "warn", "{shared_check:?}");
        assert!(
            shared_check
                .detail
                .contains("subscription saving is minimal"),
            "{}",
            shared_check.detail
        );
        assert!(
            shared_check.detail.contains("code, debug"),
            "{}",
            shared_check.detail
        );
        let probed = assignment_probe_roles(&shared);
        assert_eq!(probed.roles.len(), 2, "{probed:?}");
        assert!(probed.roles.values().any(|r| r.model == "same"));
        assert!(probed.roles.values().any(|r| r.model == "tiny"));
    }

    #[test]
    fn plain_doctor_makes_no_completion_calls() {
        // Plain doctor's whole Router surface is the one model list:
        // driven with that list already fetched, the checks pass with
        // no probe entries — there is no completer on this path at all.
        let root = std::env::temp_dir().join(format!(
            "va-doctor-plain-no-completions-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(root.join(".ai")).unwrap();
        std::fs::write(
            root.join(".ai").join("agent_roles.json"),
            r#"{"version":3,"roles":{"code":{"model":"healthy-model"}}}"#,
        )
        .unwrap();
        // ADR-503: the fixture is a whole workspace, ticket
        // contract included; a missing active_task.md beside
        // a stated .ai/ fails the doctor by name now.
        std::fs::write(
            root.join(".ai").join("active_task.md"),
            "## Status Snapshot\n- **current_ticket:** none\n- **completed_tickets:** none\n- **remaining_tickets:** none\n\n## Active Ticket\n- **id:** none\n\n## Queue\n| order | id | title | status | effort | depends_on |\n|------:|----|-------|--------|--------|------------|\n",
        )
        .unwrap();
        let advertised = Ok(vec![GatewayModel {
            id: "healthy-model".to_string(),
            effort_levels: None,
            members: None,
            price_micros: None,
            ..Default::default()
        }]);
        let checks = run_doctor_checks_with(&root, &advertised, &LocalDoctorState::absent());
        assert!(checks.iter().all(|c| c.status != "fail"), "{checks:?}");
        assert!(
            checks.iter().all(|c| !c.name.contains("probe")),
            "plain doctor has no probe checks: {checks:?}"
        );
        let _ = std::fs::remove_dir_all(&root);
    }
}
