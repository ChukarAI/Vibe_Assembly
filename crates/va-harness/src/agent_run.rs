//! One agent-driven task run: the shared implementation behind the MCP
//! `vibe_assembly_run_task` tool and the CLI `agent run` command.
//!
//! Contract, in order:
//! 1. The caller supplies a task and a mode; `.ai/agent_roles.json`
//!    supplies the per-role models and the limits (a per-call override map
//!    may replace individual roles for this run only).
//! 2. Recursion guard: a run refuses when `VIBE_ASSEMBLY_DEPTH` already
//!    reached `max_depth` (see `va_core::agent_roles::check_depth`).
//! 3. Pre-flight (skipped for `--offline-mock`): the Router must answer
//!    `GET /v1/models`; otherwise the run refuses with
//!    `router_unreachable` before any engine work, and every mapped model
//!    is checked against the advertised list.
//! 4. Chat mode is a single read-only ask; every other mode runs the full
//!    Observe → Think → Patch → Verify → Debug → Judge loop with the
//!    engine's step cap, a wall-clock deadline, and the planner's cost cap.
//! 5. The result is a plain struct, serialized identically by both
//!    surfaces — status, models actually used, counters, cost, duration,
//!    and files touched. Nothing about a run is reported as success when
//!    it was not.

use std::collections::BTreeMap;
use std::path::Path;
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};

use va_core::agent_roles::{
    check_depth, load_agent_roles, validate_against_router, AgentRoles, RoleModel, AGENT_DEPTH_ENV,
};
use va_core::knowledge::context_window_tokens;
use va_core::modes::{ExecutionMode, LanguageLens, ReasoningEffort};
use va_core::router_client::fetch_v1_models_detailed_default;
use va_core::runtime::AtomicStateSync;

use crate::engine::{Engine, EngineError, StagnationPolicy};
use crate::live_planner::{LivePlannerConfig, LiveRouterPlanner};
use crate::session::{ContextWindowConfig, NodeKind, Session};

/// What an agent asks Assembly to do.
#[derive(Debug, Clone)]
pub struct AgentRunRequest {
    /// Task text. Empty tasks are refused.
    pub task: String,
    pub mode: ExecutionMode,
    /// Ephemeral per-role overrides for this run only (canonical role slug
    /// -> model + effort). They win over the file map and are never saved.
    pub role_overrides: BTreeMap<String, RoleModel>,
    pub max_steps: Option<u32>,
    pub run_timeout_ms: Option<u64>,
    pub max_cost_micros: Option<u64>,
    pub offline_mock: bool,
    /// Run-wide reasoning effort; a role map entry wins for its role.
    pub effort: ReasoningEffort,
}

impl Default for AgentRunRequest {
    fn default() -> Self {
        Self {
            task: String::new(),
            mode: ExecutionMode::Code,
            role_overrides: BTreeMap::new(),
            max_steps: None,
            run_timeout_ms: None,
            max_cost_micros: None,
            offline_mock: false,
            effort: ReasoningEffort::Auto,
        }
    }
}

/// The run result, serialized identically by the MCP tool and the CLI.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AgentRunResult {
    /// `ok` | `stagnation` | `error` | `router_unreachable` | `refused`.
    pub status: String,
    pub mode: String,
    /// Models assigned to each role for this run: the models the run
    /// resolved live where it called them, plus the role map's assignment
    /// for roles the run never resolved (in an offline-mock run nothing
    /// is resolved live, so the map is the assignment).
    pub models_used: BTreeMap<String, String>,
    pub steps: u32,
    pub patches: u32,
    pub verifications: u32,
    pub judge_rejections: u32,
    /// Cumulative Router spend, micro-dollars (0 when offline/mock).
    pub cost_micros: u64,
    /// Wall-clock milliseconds for the run.
    pub duration_ms: u64,
    /// Workspace-relative files the run patched.
    pub files_touched: Vec<String>,
    /// Chat-mode answer, when present.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub answer: Option<String>,
    /// Human-readable failure detail, when the status is not `ok`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    /// Stagnation asked for a speculative-tournament escalation.
    pub escalate_tournament: bool,
}

impl AgentRunResult {
    fn refused(mode: &str, error: impl Into<String>) -> Self {
        Self {
            status: "refused".to_string(),
            mode: mode.to_string(),
            models_used: BTreeMap::new(),
            steps: 0,
            patches: 0,
            verifications: 0,
            judge_rejections: 0,
            cost_micros: 0,
            duration_ms: 0,
            files_touched: Vec::new(),
            answer: None,
            error: Some(error.into()),
            escalate_tournament: false,
        }
    }
}

/// Restores `VIBE_ASSEMBLY_DEPTH` to its previous value when dropped, so
/// a run never leaks a raised depth into the calling process.
struct EnvDepthGuard {
    previous: Option<String>,
}

impl EnvDepthGuard {
    fn raise(child_depth: u32) -> Self {
        let previous = std::env::var(AGENT_DEPTH_ENV).ok();
        std::env::set_var(AGENT_DEPTH_ENV, child_depth.to_string());
        Self { previous }
    }
}

impl Drop for EnvDepthGuard {
    fn drop(&mut self) {
        match &self.previous {
            Some(value) => std::env::set_var(AGENT_DEPTH_ENV, value),
            None => std::env::remove_var(AGENT_DEPTH_ENV),
        }
    }
}

/// Run one agent task. Never panics on bad input: every refusal is a
/// structured result with `status` != `ok`.
pub fn run_agent_task(root: &Path, req: AgentRunRequest) -> AgentRunResult {
    let started = Instant::now();
    let mode = req.mode;
    if req.task.trim().is_empty() {
        let mut r = AgentRunResult::refused(mode.as_str(), "empty task");
        r.duration_ms = started.elapsed().as_millis() as u64;
        return r;
    }

    // 1. Role map (file) + per-call overrides. An invalid file refuses
    // the run: silently ignoring an operator's explicit map would be the
    // opposite of fail-closed.
    let file_roles = match load_agent_roles(root) {
        Ok(r) => r.unwrap_or_default(),
        Err(e) => {
            let mut r = AgentRunResult::refused(mode.as_str(), e);
            r.duration_ms = started.elapsed().as_millis() as u64;
            return r;
        }
    };
    let mut roles = AgentRoles {
        roles: file_roles.roles,
        limits: file_roles.limits,
    };
    for (key, entry) in &req.role_overrides {
        let Some(role) = va_core::knowledge::Role::parse(key) else {
            let mut r = AgentRunResult::refused(
                mode.as_str(),
                format!("unknown role `{key}` in per-call overrides"),
            );
            r.duration_ms = started.elapsed().as_millis() as u64;
            return r;
        };
        // Effort-only override (empty model): keep the file map's model
        // for the role; refuse when the map has none either.
        let model = if entry.model.trim().is_empty() {
            match roles.roles.get(role.as_str()) {
                Some(m) => m.model.clone(),
                None => {
                    let mut r = AgentRunResult::refused(
                        mode.as_str(),
                        format!("role `{key}` has an effort override but no model in the role map"),
                    );
                    r.duration_ms = started.elapsed().as_millis() as u64;
                    return r;
                }
            }
        } else {
            entry.model.clone()
        };
        roles.set_role(role, model, entry.effort);
    }
    if let Some(n) = req.max_steps {
        if n == 0 || n > 1_000 {
            let mut r =
                AgentRunResult::refused(mode.as_str(), "max_steps must be 1..=1000".to_string());
            r.duration_ms = started.elapsed().as_millis() as u64;
            return r;
        }
        roles.limits.max_steps = n;
    }
    if let Some(ms) = req.run_timeout_ms {
        if !(1_000..=3_600_000).contains(&ms) {
            let mut r = AgentRunResult::refused(
                mode.as_str(),
                "run_timeout_ms must be 1000..=3600000".to_string(),
            );
            r.duration_ms = started.elapsed().as_millis() as u64;
            return r;
        }
        roles.limits.run_timeout_ms = ms;
    }
    if let Some(cap) = req.max_cost_micros {
        roles.limits.max_cost_micros = cap;
    }

    // 2. Recursion guard. On success the depth is raised for this
    // process, so verification commands and tools spawned by the run
    // inherit it (the sandbox env whitelist passes the variable through).
    let child_depth = match check_depth(roles.limits.max_depth) {
        Ok(d) => d,
        Err(e) => {
            let mut r = AgentRunResult::refused(mode.as_str(), e);
            r.duration_ms = started.elapsed().as_millis() as u64;
            return r;
        }
    };
    // The raised depth lives only for this run: the guard restores the
    // previous value on every return path. Without it, a long-lived MCP
    // server process would refuse every run after the first as "nested".
    let _depth_guard = EnvDepthGuard::raise(child_depth);

    // 3. Pre-flight + model validation against the live Router list.
    if !req.offline_mock {
        match fetch_v1_models_detailed_default(900) {
            Ok(advertised) => {
                let bad: Vec<String> = validate_against_router(&roles, &advertised)
                    .into_iter()
                    .filter_map(|v| match v {
                        va_core::agent_roles::RoleValidation::UnknownModel {
                            role,
                            model,
                        } => Some(format!("role `{role}` maps to `{model}`, which the Router does not advertise")),
                        va_core::agent_roles::RoleValidation::Ok { .. } => None,
                    })
                    .collect();
                if !bad.is_empty() {
                    let mut r = AgentRunResult::refused(mode.as_str(), bad.join("; "));
                    r.duration_ms = started.elapsed().as_millis() as u64;
                    return r;
                }
            }
            Err(e) => {
                let r = AgentRunResult {
                    status: "router_unreachable".to_string(),
                    mode: mode.as_str().to_string(),
                    models_used: BTreeMap::new(),
                    steps: 0,
                    patches: 0,
                    verifications: 0,
                    judge_rejections: 0,
                    cost_micros: 0,
                    duration_ms: started.elapsed().as_millis() as u64,
                    files_touched: Vec::new(),
                    answer: None,
                    error: Some(format!(
                        "Vibe Router did not answer GET /v1/models: {e} (is the Router running? set VIBE_ROUTER_HOST/VIBE_ROUTER_PORT, or run with offline_mock)"
                    )),
                    escalate_tournament: false,
                };
                return r;
            }
        }
    }

    // 4. Build the planner from the merged map.
    let mut config = LivePlannerConfig::default_for(root);
    config.mode = mode;
    config.language = LanguageLens::Auto;
    config.task_prompt = Some(req.task.clone());
    config.offline_mock = req.offline_mock;
    config.reasoning_effort = req.effort;
    config.max_cost_micros = roles.limits.max_cost_micros;
    for (role, entry) in &roles.roles {
        config.role_models.insert(role.clone(), entry.model.clone());
        if entry.effort != ReasoningEffort::Auto {
            config.role_effort.insert(role.clone(), entry.effort);
        }
    }
    let mut planner = LiveRouterPlanner::with_config(config);
    planner.begin_task();

    // Models the run used, per role: live resolutions first, the role
    // map's assignment for anything the run never resolved (notably the
    // whole map in an offline-mock run, where no live call happens).
    let models_used = |planner: &LiveRouterPlanner| -> BTreeMap<String, String> {
        let mut used = planner.models_used().clone();
        for (role, entry) in &roles.roles {
            used.entry(role.clone())
                .or_insert_with(|| entry.model.clone());
        }
        used
    };

    let mut session = Session::new();
    session.push(NodeKind::Prompt {
        role: "user".to_string(),
        text: req.task.clone(),
    });
    let _ = session.commit();

    let probe_role = if mode == ExecutionMode::Chat {
        "chat"
    } else {
        "code"
    };
    let active_model = if req.offline_mock {
        "offline-mock".to_string()
    } else {
        planner.active_model(probe_role)
    };
    let context = ContextWindowConfig::new(context_window_tokens(&active_model));

    // 5a. Chat mode: one read-only ask.
    if mode == ExecutionMode::Chat {
        return match planner.ask(&req.task, &session) {
            Ok(answer) => {
                persist_session(root, &session);
                AgentRunResult {
                    status: "ok".to_string(),
                    mode: mode.as_str().to_string(),
                    models_used: models_used(&planner),
                    steps: 1,
                    patches: 0,
                    verifications: 0,
                    judge_rejections: 0,
                    cost_micros: planner.total_cost_micros(),
                    duration_ms: started.elapsed().as_millis() as u64,
                    files_touched: Vec::new(),
                    answer: Some(va_core::router_client::strip_think_blocks(&answer)),
                    error: None,
                    escalate_tournament: false,
                }
            }
            Err(e) => AgentRunResult {
                status: "error".to_string(),
                mode: mode.as_str().to_string(),
                models_used: models_used(&planner),
                steps: 0,
                patches: 0,
                verifications: 0,
                judge_rejections: 0,
                cost_micros: planner.total_cost_micros(),
                duration_ms: started.elapsed().as_millis() as u64,
                files_touched: Vec::new(),
                answer: None,
                error: Some(e.to_string()),
                escalate_tournament: false,
            },
        };
    }

    // 5b. Every other mode: the full engine loop.
    let mut engine = Engine::new(root)
        .with_max_steps(roles.limits.max_steps)
        .with_profile(mode, LanguageLens::Auto)
        .with_context_window(context)
        .with_stagnation_policy(StagnationPolicy::EscalateTournament)
        .with_deadline(Duration::from_millis(roles.limits.run_timeout_ms));
    let result = engine.run(&mut session, &mut planner);
    let stats = engine.stats().clone();
    persist_session(root, &session);
    let mut files_touched: Vec<String> = engine
        .working_set()
        .iter()
        .map(|w| w.path.clone())
        .collect();
    files_touched.sort();
    files_touched.dedup();
    let base = AgentRunResult {
        status: "ok".to_string(),
        mode: mode.as_str().to_string(),
        models_used: models_used(&planner),
        steps: stats.steps,
        patches: stats.patches_applied,
        verifications: stats.verifications_run,
        judge_rejections: stats.judge_rejections,
        cost_micros: planner.total_cost_micros(),
        duration_ms: started.elapsed().as_millis() as u64,
        files_touched,
        answer: None,
        error: None,
        escalate_tournament: false,
    };
    match result {
        Ok(_) => base,
        Err(EngineError::StagnationDetected {
            signature,
            attempts,
            escalate_tournament,
        }) => AgentRunResult {
            status: "stagnation".to_string(),
            error: Some(format!(
                "stagnation detected after {attempts} identical failures ({signature})"
            )),
            escalate_tournament,
            ..base
        },
        Err(e) => AgentRunResult {
            status: "error".to_string(),
            error: Some(e.to_string()),
            ..base
        },
    }
}

fn persist_session(root: &Path, session: &Session) {
    let path = root.join(".ai").join("session.jsonl");
    let _ = AtomicStateSync::write_atomic(&path, session.to_jsonl().as_bytes());
}

#[cfg(test)]
mod tests {
    use super::*;
    use va_core::agent_roles::parse_agent_roles;

    // Run tests share one process and one environment: the depth test
    // mutates `VIBE_ASSEMBLY_DEPTH`, so every test that runs a task takes
    // this lock for its whole duration — otherwise a mock run executing
    // while the depth variable is raised would be refused spuriously.
    static ENV_GUARD: std::sync::Mutex<()> = std::sync::Mutex::new(());

    fn temp_root(tag: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("va-agent-run-test-{tag}"));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join(".ai")).unwrap();
        dir
    }

    #[test]
    fn empty_task_is_refused_not_executed() {
        let _guard = ENV_GUARD.lock().unwrap_or_else(|e| e.into_inner());
        let root = temp_root("empty");
        let result = run_agent_task(
            &root,
            AgentRunRequest {
                task: "   ".to_string(),
                mode: ExecutionMode::Code,
                ..Default::default()
            },
        );
        assert_eq!(result.status, "refused");
        assert_eq!(result.steps, 0);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn unknown_override_role_is_refused() {
        let _guard = ENV_GUARD.lock().unwrap_or_else(|e| e.into_inner());
        let root = temp_root("bad-role");
        let mut overrides = BTreeMap::new();
        overrides.insert("wizard".to_string(), RoleModel::new("some-model"));
        let result = run_agent_task(
            &root,
            AgentRunRequest {
                task: "do a thing".to_string(),
                mode: ExecutionMode::Code,
                role_overrides: overrides,
                offline_mock: true,
                ..Default::default()
            },
        );
        assert_eq!(result.status, "refused");
        assert!(result.error.unwrap().contains("unknown role"));
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn invalid_role_file_refuses_the_run() {
        let _guard = ENV_GUARD.lock().unwrap_or_else(|e| e.into_inner());
        let root = temp_root("bad-file");
        std::fs::write(
            root.join(".ai").join("agent_roles.json"),
            r#"{"version": 1, "roles": {"boss": {"model": ""}}}"#,
        )
        .unwrap();
        let result = run_agent_task(
            &root,
            AgentRunRequest {
                task: "do a thing".to_string(),
                mode: ExecutionMode::Code,
                offline_mock: true,
                ..Default::default()
            },
        );
        assert_eq!(result.status, "refused");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn offline_mock_chat_run_returns_an_answer() {
        let _guard = ENV_GUARD.lock().unwrap_or_else(|e| e.into_inner());
        let root = temp_root("mock-chat");
        let result = run_agent_task(
            &root,
            AgentRunRequest {
                task: "what does this repo do?".to_string(),
                mode: ExecutionMode::Chat,
                offline_mock: true,
                ..Default::default()
            },
        );
        assert_eq!(result.status, "ok");
        assert!(result.answer.is_some());
        assert_eq!(result.cost_micros, 0);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn offline_mock_code_run_applies_the_role_map() {
        let _guard = ENV_GUARD.lock().unwrap_or_else(|e| e.into_inner());
        let root = temp_root("mock-code");
        let roles = parse_agent_roles(
            r#"{"version": 1, "roles": {"code": {"model": "mapped-code-model"}}}"#,
        )
        .unwrap();
        va_core::agent_roles::save_agent_roles(&root, &roles).unwrap();
        let result = run_agent_task(
            &root,
            AgentRunRequest {
                task: "add nothing".to_string(),
                mode: ExecutionMode::Code,
                offline_mock: true,
                ..Default::default()
            },
        );
        assert_eq!(result.status, "ok", "error: {:?}", result.error);
        assert_eq!(
            result.models_used.get("code").map(|s| s.as_str()),
            Some("mapped-code-model")
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn depth_guard_refuses_a_nested_run() {
        let _guard = ENV_GUARD.lock().unwrap_or_else(|e| e.into_inner());
        let root = temp_root("depth");
        std::env::set_var(AGENT_DEPTH_ENV, "1");
        let result = run_agent_task(
            &root,
            AgentRunRequest {
                task: "do a thing".to_string(),
                mode: ExecutionMode::Chat,
                offline_mock: true,
                ..Default::default()
            },
        );
        // Restore before asserting: a panic here must not leak the raised
        // depth into the next test in this process.
        std::env::remove_var(AGENT_DEPTH_ENV);
        assert_eq!(result.status, "refused");
        assert!(result.error.unwrap().contains("nested Assembly run"));
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn consecutive_runs_do_not_leak_the_raised_depth() {
        // Regression guard: a run raises VIBE_ASSEMBLY_DEPTH for its own
        // children, then restores it. In a long-lived MCP server process
        // the second run would otherwise be refused as "nested".
        let _guard = ENV_GUARD.lock().unwrap_or_else(|e| e.into_inner());
        let root = temp_root("twice");
        for _ in 0..2 {
            let result = run_agent_task(
                &root,
                AgentRunRequest {
                    task: "Say hello in one sentence.".to_string(),
                    mode: ExecutionMode::Chat,
                    offline_mock: true,
                    ..Default::default()
                },
            );
            assert_eq!(result.status, "ok", "error: {:?}", result.error);
        }
        assert!(
            std::env::var(AGENT_DEPTH_ENV).is_err(),
            "the depth variable must be restored after a run"
        );
        let _ = std::fs::remove_dir_all(&root);
    }
}
