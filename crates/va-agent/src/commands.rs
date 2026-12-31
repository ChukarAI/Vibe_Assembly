//! The agent version's command surface (ADR-024).
//!
//! The same commands the MCP server exposes, over the CLI. `va-cli`
//! delegates its `agent` group and its `mcp` subcommand here, so the two
//! binaries cannot drift: every behaviour lives in this module (or in
//! `va-harness`, which both binaries share).

use std::path::{Path, PathBuf};
use std::process::ExitCode;

use clap::Subcommand;
use va_core::agent_errors::{
    invalid_models_timeout, invalid_router_endpoint,
    router_unreachable as router_unreachable_error, unknown_role as unknown_role_error, AgentError,
};
use va_core::agent_roles::{
    load_agent_roles, parse_agent_roles, save_agent_roles, serialize_agent_roles,
    to_json as agent_roles_json, validate_against_router, validate_local_targets, AgentRoles,
    RoleModel, RoleScope, RoleValidation,
};
use va_core::bootstrap;
use va_core::knowledge::Role;
use va_core::local_node::{
    discover_lan_workers, host_port_authority, load_local_offer, probe_vibe_local,
    resolve_discovery_port, resolve_local_endpoint, LocalNodeStatus,
};
use va_core::model_recommend::{metadata_for, recommend};
use va_core::modes::{ExecutionMode, ReasoningEffort};
use va_core::router_client::{
    fetch_v1_models_detailed_default, resolve_models_timeout_ms, resolve_router_endpoint,
    RouterAuth, RouterEndpoint,
};
use va_harness::agent_events::EventSink;
use va_harness::agent_plan::{
    bounded_plan_document, cancel_plan, create_plan, load_plan, parse_plan_file,
    preview_plan_steps, run_plan, submit_plan_step_outcome, PlanStepOutcome,
};
use va_harness::agent_run::{
    preview_agent_run, result_from_record, resume_agent_run, run_agent_task_with_sink,
    should_auto_resume_with_stop_reason, AgentRunRequest, AgentRunResult, ResumeRequest,
};
use va_harness::agent_runs::{
    boss_backfill, bounded_event_tail, bounded_run_document, bounded_run_result, bounded_runs_list,
    bounded_savings_meter, derive_run_next_action, floored_run_state, load_record, now_ms,
    queue_steer, read_events, read_run_lock, request_cancel, run_diff, savings_meter,
    scan_run_records, state_bounded_events, steer_status, summarize_run, CancelOutcome, RunRecord,
    RunSummary, SteerKind,
};
use va_harness::eval::{load_fixtures, render_human, run_eval, EvalOptions};
use va_harness::receipt::cost_label;
use va_harness::repomap::{
    render_explore_text, render_orient_text, ExploreDoc, OrientDoc, OrientRequest, RepoMap,
};

// ADR-227: fail-closed prints for both binaries (the
// human CLI delegates its agent group here); see
// va_core::process::print_stdout / print_stderr.
use va_core::{va_eprintln as eprintln, va_print as print, va_println as println};

use crate::doctor::{
    apply_local_offer_action, run_doctor_checks, run_doctor_probe, LocalOfferAction,
    PROBE_DEFAULT_TIMEOUT_MS,
};

/// Terminal styling for the agent commands. The agent binary runs plain
/// (agents parse output); the human CLI builds one from its `Palette`
/// so its `agent` output keeps its colours.
#[derive(Debug, Clone, Copy)]
pub struct Style {
    pub bold: &'static str,
    pub reset: &'static str,
    pub dim: &'static str,
    pub green: &'static str,
    pub red: &'static str,
    pub yellow: &'static str,
}

impl Style {
    /// No styling at all: what the agent binary uses.
    pub const fn plain() -> Self {
        Self {
            bold: "",
            reset: "",
            dim: "",
            green: "",
            red: "",
            yellow: "",
        }
    }
}

/// One planner role's glyph (same mapping as the human CLI's renderer).
pub fn role_icon(role: &str) -> &'static str {
    match role {
        "boss" => "👑",
        "chat" => "💬",
        "code" => "💻",
        "debug" => "🐞",
        // "hermes" is the legacy name of the docs mode, renamed to Agent.
        "agent" | "hermes" => "📣",
        _ => "•",
    }
}

/// `patch` / `verify` as a short label (`read-only`, `patch`, `verify`,
/// `patch+verify`).
pub fn scope_label(scope: RoleScope) -> String {
    match (scope.patch, scope.verify) {
        (false, false) => "read-only".to_string(),
        (true, false) => "patch".to_string(),
        (false, true) => "verify".to_string(),
        (true, true) => "patch+verify".to_string(),
    }
}

/// Split one stated comma list (ADR-469). An empty value
/// states no entries (the documented clear for
/// --fallbacks/--tools/--gate-exclude-packages), but an
/// empty entry inside a stated list (`x,,y`, `,x`, `x,`,
/// and above all the separator-only `,,`) refuses by name
/// instead of dropping silently: `,,` used to clear the
/// stored fallback chain, tool scope, and gate exclusion
/// at exit 0, although only an empty value states a clear.
fn comma_list_entries<'a>(flag: &str, value: &'a str) -> Result<Vec<&'a str>, String> {
    if value.trim().is_empty() {
        return Ok(Vec::new());
    }
    let mut entries = Vec::new();
    for part in value.split(',') {
        let entry = part.trim();
        if entry.is_empty() {
            return Err(format!(
                "{flag} states an empty entry in `{value}`; separate entries with single commas and name every entry"
            ));
        }
        entries.push(entry);
    }
    Ok(entries)
}

/// Parse a `--fallbacks` flag: comma list of model ids. An empty value
/// clears the chain. Each id must be one usable model token
/// (ADR-386: no whitespace or invisible/direction characters);
/// duplicates are rejected here (the strict parser re-checks them
/// against the primary on the round-trip before anything lands on disk).
pub fn parse_fallbacks_flag(s: &str) -> Result<Vec<String>, String> {
    let mut list = Vec::new();
    for id in comma_list_entries("--fallbacks", s)? {
        if !va_core::allocator::usable_model_id(id) {
            return Err(format!(
                "fallback model `{id}` contains whitespace or invisible/direction characters in --fallbacks"
            ));
        }
        if list.iter().any(|m: &String| m == id) {
            return Err(format!("fallback model `{id}` is listed twice"));
        }
        list.push(id.to_string());
    }
    Ok(list)
}

/// Parse a `--tools` flag: comma list of `patch` and/or `verify`;
/// `none` (or empty) means read-only. ADR-293: `none` stated
/// beside a grant is a contradiction about the safety scope,
/// not a no-op: it refuses whole instead of silently widening
/// the role past the read-only half of the statement.
pub fn parse_tools_flag(s: &str) -> Result<RoleScope, String> {
    let mut patch = false;
    let mut verify = false;
    let mut none = false;
    for part in comma_list_entries("--tools", s)? {
        match part {
            "none" => none = true,
            "patch" => patch = true,
            "verify" => verify = true,
            other => {
                return Err(format!(
                    "unknown tool `{other}` in --tools (expected patch|verify|none)"
                ))
            }
        }
    }
    if none && (patch || verify) {
        return Err(
            "`none` cannot be combined with `patch`/`verify` in --tools; state the scope once"
                .to_string(),
        );
    }
    Ok(RoleScope::new(patch, verify))
}

/// Parse a `--gate-exclude-packages` flag: comma list of
/// cargo package names. An empty value clears the list;
/// names are validated fail-closed by the strict
/// round-trip parse in roles-set (ADR-154).
pub fn parse_gate_exclude_flag(s: &str) -> Result<Vec<String>, String> {
    Ok(comma_list_entries("--gate-exclude-packages", s)?
        .into_iter()
        .map(str::to_string)
        .collect())
}

/// An unknown role, with the closest known role suggested.
pub fn unknown_role_message(input: &str) -> String {
    unknown_role_error(input).to_string()
}

/// A plain failure: JSON document when `--json`, human line otherwise.
/// ADR-450: the JSON document carries the top-level next_action
/// pair every agent surface promises, so a caller that stated
/// `--json` switches on `inspect` and reads the stated remedy in
/// the detail instead of parsing the bare error prose.
pub fn agent_error(message: &str, json: bool) -> ExitCode {
    agent_error_with_action(message, json, "inspect")
}

/// A stated-argument refusal (ADR-452): the caller named a value
/// or flag shape it can correct (an unknown role, a missing
/// task, mutually exclusive flags), so the JSON document names
/// `fix_arguments`, the same action the structured twin derives
/// from its unknown_/invalid_/empty_ code and the human CLI
/// derives from its exit-2 refusals. The plain boundary used to
/// say `inspect` for these too, so the cold agent had to parse
/// the prose to learn it should fix its arguments instead of
/// inspecting runtime state. Exit code stays 1, as on the
/// structured surface; only the label was wrong.
pub fn agent_refuse_arguments(message: &str, json: bool) -> ExitCode {
    agent_error_with_action(message, json, "fix_arguments")
}

fn agent_error_with_action(message: &str, json: bool, next_action: &str) -> ExitCode {
    if json {
        println!(
            "{}",
            serde_json::json!({
                "status": "error",
                "error": message,
                "next_action": next_action,
                "next_action_detail": message,
            })
        );
    } else {
        eprintln!("❌ {message}");
    }
    ExitCode::from(1)
}

/// A structured failure (`AgentError`): the full `{"error": {...}}`
/// document when `--json`, the Display form otherwise.
pub fn agent_error_structured(err: &AgentError, json: bool) -> ExitCode {
    if json {
        println!(
            "{}",
            serde_json::to_string_pretty(&err.to_json()).unwrap_or_default()
        );
    } else {
        eprintln!("❌ {err}");
    }
    ExitCode::from(1)
}

/// The resolved Router endpoint (ADR-057), or the structured refusal
/// for a malformed `VIBE_ROUTER_*` override. Commands that talk to
/// the Router resolve first, so a typo refuses before any call
/// instead of silently probing the default Router.
fn resolved_router_endpoint(json: bool) -> Result<RouterEndpoint, ExitCode> {
    resolve_router_endpoint()
        .map_err(|e| agent_error_structured(&invalid_router_endpoint(&e), json))
}

/// The resolved models-fetch timeout (ADR-073), or the structured
/// refusal for a malformed override. Precedence: the command's
/// `--models-timeout-ms` flag (where the command has one) →
/// `VIBE_ROUTER_MODELS_TIMEOUT_MS` → the 900 ms default. Commands
/// resolve before fetching, so a typo refuses before any call
/// instead of reading as an unreachable Router.
fn resolved_models_timeout_ms(flag_ms: Option<u64>, json: bool) -> Result<u64, ExitCode> {
    resolve_models_timeout_ms(flag_ms)
        .map_err(|e| agent_error_structured(&invalid_models_timeout(&e), json))
}

/// Per-call Router credentials from CLI flags: `None` when neither flag
/// was given (the run then uses the environment-discovered auth). The
/// values live in process memory only for the run's duration — they are
/// never written to disk, logs, or the registry. ADR-347: a stated
/// empty credential refuses instead of discarding silently, which
/// left the run on environment auth the caller meant to override.
fn router_auth_from_flags(
    token: &Option<String>,
    api_key: &Option<String>,
    offline_mock: bool,
) -> Result<Option<RouterAuth>, String> {
    for (flag, value) in [("--router-token", token), ("--router-api-key", api_key)] {
        if value.as_deref().is_some_and(|v| v.trim().is_empty()) {
            return Err(format!(
                "{flag} is empty; pass a non-empty credential, or drop {flag} to use the environment-discovered auth"
            ));
        }
        // ADR-353: the offline mock never calls the Router, so
        // a stated credential beside it was discarded at exit 0
        // while the caller believed the override had bound.
        // The value itself is never echoed.
        if offline_mock && value.is_some() {
            return Err(format!(
                "{flag} would be ignored beside --offline-mock (the offline mock never calls the Router); drop {flag} or drop --offline-mock"
            ));
        }
    }
    Ok(match (token, api_key) {
        (None, None) => None,
        _ => Some(RouterAuth {
            bearer: token.clone(),
            api_key: api_key.clone(),
        }),
    })
}

/// Parse repeatable `--role-model role=model` flags into overrides.
fn parse_role_models(
    role_model: &[String],
) -> Result<std::collections::BTreeMap<String, RoleModel>, String> {
    let mut overrides = std::collections::BTreeMap::new();
    for item in role_model {
        let Some((role_name, model_id)) = item.split_once('=') else {
            return Err(format!("--role-model `{item}` must be `role=model`"));
        };
        let Some(role) = Role::parse(role_name.trim()) else {
            return Err(format!(
                "unknown role `{}` in --role-model",
                role_name.trim()
            ));
        };
        if model_id.trim().is_empty() {
            return Err(format!("empty model in --role-model `{item}`"));
        }
        // ADR-386: the override is a stated model identity;
        // whitespace or invisible/direction characters make
        // it a different model than the one it renders as.
        if !va_core::allocator::usable_model_id(model_id.trim()) {
            return Err(format!(
                "model in --role-model `{item}` contains whitespace or invisible/direction characters; pass one model id token"
            ));
        }
        // ADR-260: a repeated role last-wins, silently
        // dropping the first model stated (case and
        // legacy-alias spellings canonicalise to one role).
        if overrides
            .insert(role.as_str().to_string(), RoleModel::new(model_id.trim()))
            .is_some()
        {
            return Err(format!(
                "duplicate --role-model for role `{}`; send each role once",
                role.as_str()
            ));
        }
    }
    Ok(overrides)
}

/// Print a dry-run preview and map it to an exit code: 0 when the run
/// would proceed, 3 when the preview refuses it, 1 on hard errors
/// (handled by the caller, not here).
fn print_preview(preview: &va_harness::agent_run::AgentRunPreview, json: bool) -> ExitCode {
    if json {
        println!(
            "{}",
            serde_json::to_string_pretty(preview).unwrap_or_default()
        );
    } else {
        println!();
        println!(" dry-run preview — nothing was executed or written");
        println!("   mode: {}", preview.mode);
        println!("   task: {}", preview.task_preview);
        if preview.task_truncated {
            println!("   (task truncated to 500 chars)");
        }
        for role in &preview.roles {
            let fallbacks = if role.fallbacks.is_empty() {
                String::new()
            } else {
                format!(" (fallbacks: {})", role.fallbacks.join(" → "))
            };
            let cap = role
                .role_cap_micros
                .map(|c| format!(" · cap {c} µ$"))
                .unwrap_or_default();
            let external = if role.external { " [external]" } else { "" };
            println!(
                "   {}: {}{}{} · tools: {}{}{} · max_tokens {} · call_timeout_ms {}",
                role.role,
                if role.model.is_empty() {
                    "(no model mapped)"
                } else {
                    &role.model
                },
                fallbacks,
                external,
                if role.tools.patch {
                    "patch"
                } else {
                    "read-only"
                },
                if role.tools.verify { "+verify" } else { "" },
                cap,
                role.max_tokens,
                role.call_timeout_ms,
            );
        }
        println!(
            "   limits: {} steps · {} µ$ · {} ms · depth {}",
            preview.max_steps, preview.max_cost_micros, preview.run_timeout_ms, preview.max_depth
        );
        match preview.estimated_cost_micros {
            Some(c) => println!(
                "   estimated cost: {c} µ$ ({})",
                preview.cost_estimate_basis
            ),
            None => println!(
                "   estimated cost: unknown ({})",
                preview.cost_estimate_basis
            ),
        }
        for v in &preview.models_validated {
            println!("   validate {}={}: {}", v.role, v.model, v.status);
        }
        if preview.files.known {
            println!("   files: known — none ({})", preview.files.note);
        } else {
            println!("   files: unknown — {}", preview.files.note);
        }
        println!(
            "   would call models: {}",
            if preview.would_call_models {
                "yes"
            } else {
                "no"
            }
        );
        if let Some(refusal) = &preview.refusal {
            println!("   ✗ would NOT run: {} — {}", refusal.code, refusal.message);
            println!("     fix: {}", refusal.fix);
        } else {
            println!("   ✓ would run");
        }
        println!();
    }
    if preview.would_run {
        ExitCode::SUCCESS
    } else {
        ExitCode::from(3)
    }
}

/// Cut a kept detail prefix by up to `chunk` bytes on a
/// char boundary, always making progress while bytes
/// remain (ADR-637, the ADR-636 human-status cut).
fn cut_detail_prefix(text: &str, keep: usize, chunk: usize) -> usize {
    let mut next = keep.saturating_sub(chunk.max(1));
    while next > 0 && !text.is_char_boundary(next) {
        next -= 1;
    }
    if next == keep && keep > 0 {
        next = text[..keep]
            .char_indices()
            .next_back()
            .map(|(index, _)| index)
            .unwrap_or(0);
    }
    next
}

/// Render one human plan surface bounded by default
/// (ADR-637): a rendering whose exact printed text fits
/// RUNS_LIST_MAX_BYTES, or an explicit full rendering, is
/// byte-identical to the unbounded rendering. A larger
/// one sheds its largest detail text first in chunks,
/// re-ranking after each chunk exactly as the ADR-631
/// document bound does, so no single step's text is
/// emptied while another keeps kilobytes; each detail
/// keeps its prefix and the caller's render states every
/// omission counted with the exact retrieval named. The
/// header identity, step identities/states, counters, and
/// next action are never shed; if they alone exceeded
/// the budget the rendering states the omission and stays
/// over, rather than drop the next move.
fn render_bounded_plan_human(
    texts: &[&str],
    full: bool,
    render: impl Fn(&[usize], bool) -> String,
) -> String {
    let exact_keeps: Vec<usize> = texts.iter().map(|text| text.len()).collect();
    let exact = render(&exact_keeps, false);
    if full || exact.len() <= RUNS_LIST_MAX_BYTES {
        return exact;
    }
    let mut keeps = exact_keeps;
    loop {
        let current = render(&keeps, true);
        if current.len() <= RUNS_LIST_MAX_BYTES {
            return current;
        }
        let needed = current.len() - RUNS_LIST_MAX_BYTES;
        let largest = keeps.iter().copied().max().unwrap_or(0);
        if largest == 0 {
            return current;
        }
        let chunk = needed.min((largest / 4).max(1024));
        let which = keeps.iter().position(|keep| *keep == largest).unwrap_or(0);
        keeps[which] = cut_detail_prefix(texts[which], keeps[which], chunk);
    }
}

/// The human plan record, bounded by default (ADR-637):
/// step tasks shed largest first, every step's identity
/// and state stated, omission counted, exact retrieval
/// named.
fn render_plan_record_human(
    plan: &va_harness::agent_plan::PlanRecord,
    next_detail: &str,
    full: bool,
) -> String {
    let texts: Vec<&str> = plan.steps.iter().map(|step| step.task.as_str()).collect();
    render_bounded_plan_human(&texts, full, |keeps, bounded| {
        let mut text = String::from("\n");
        text.push_str(&format!(
            " plan {} — {:?} · {} step(s)\n",
            plan.plan_id,
            plan.status,
            plan.steps.len()
        ));
        for (step, keep) in plan.steps.iter().zip(keeps) {
            text.push_str(&format!(
                "   {} [{}] {:?} — {}\n",
                step.id,
                step.role,
                step.status,
                &step.task[..*keep]
            ));
        }
        if bounded {
            let omitted: usize = plan
                .steps
                .iter()
                .zip(keeps)
                .map(|(step, keep)| step.task.len() - keep)
                .sum();
            let stated = if omitted > 0 {
                format!("{omitted} step task byte(s) omitted")
            } else {
                "no detail sheddable".to_string()
            };
            text.push_str(&format!(
                "  [... {stated} to fit {RUNS_LIST_MAX_BYTES} bytes; exact plan: `vibe-assembly-agent plan-status {} --full` ...]\n",
                plan.plan_id
            ));
        }
        text.push_str(&format!("   next: {next_detail}\n\n"));
        text
    })
}

/// The human plan result, bounded by default (ADR-637):
/// step errors and the plan error shed largest first,
/// every step's identity and state stated, omission
/// counted, exact retrieval named (the plan record holds
/// every shed error whole).
fn render_plan_result_human(
    result: &va_harness::agent_plan::PlanRunResult,
    next_detail: &str,
    full: bool,
) -> String {
    let mut texts: Vec<&str> = result
        .steps
        .iter()
        .map(|step| step.error.as_deref().unwrap_or(""))
        .collect();
    texts.push(result.error.as_deref().unwrap_or(""));
    render_bounded_plan_human(&texts, full, |keeps, bounded| {
        let mut text = String::from("\n");
        text.push_str(&format!(
            " plan {} — {:?} · {} step(s) · {} µ$\n",
            result.plan_id,
            result.status,
            result.steps.len(),
            result.total_cost_micros
        ));
        for (step, keep) in result.steps.iter().zip(keeps) {
            let mark = match step.status {
                va_harness::agent_plan::PlanStepStatus::Done => "✓",
                va_harness::agent_plan::PlanStepStatus::Failed => "✗",
                va_harness::agent_plan::PlanStepStatus::NeedsCaller => "○",
                va_harness::agent_plan::PlanStepStatus::Skipped => "–",
                va_harness::agent_plan::PlanStepStatus::Pending => "·",
            };
            let suffix = match &step.error {
                Some(error) => format!(" — {}", &error[..*keep]),
                None => String::new(),
            };
            text.push_str(&format!(
                "   {} {} [{}] {:?}{}\n",
                mark, step.step_id, step.role, step.status, suffix
            ));
        }
        if let Some(error) = &result.error {
            let keep = keeps[result.steps.len()];
            text.push_str(&format!("   error: {}\n", &error[..keep]));
        }
        if bounded {
            let step_omitted: usize = result
                .steps
                .iter()
                .zip(keeps)
                .map(|(step, keep)| step.error.as_deref().map_or(0, |error| error.len() - keep))
                .sum();
            let plan_omitted = result
                .error
                .as_deref()
                .map_or(0, |error| error.len() - keeps[result.steps.len()]);
            let mut parts: Vec<String> = Vec::new();
            if step_omitted > 0 {
                parts.push(format!("{step_omitted} step error byte(s) omitted"));
            }
            if plan_omitted > 0 {
                parts.push(format!("{plan_omitted} plan error byte(s) omitted"));
            }
            let stated = if parts.is_empty() {
                "no detail sheddable".to_string()
            } else {
                parts.join(", ")
            };
            text.push_str(&format!(
                "  [... {stated} to fit {RUNS_LIST_MAX_BYTES} bytes; exact plan: `vibe-assembly-agent plan-status {} --full` ...]\n",
                result.plan_id
            ));
        }
        text.push_str(&format!("   next: {next_detail}\n\n"));
        text
    })
}

/// The human plan preview, bounded by default (ADR-637):
/// cost bases and refusal messages shed largest first,
/// every step's identity and verdict stated, omission
/// counted, exact retrieval named.
fn render_plan_preview_human(
    previews: &[va_harness::agent_plan::PlanStepPreview],
    full: bool,
) -> String {
    let texts: Vec<&str> = previews
        .iter()
        .map(|step| match &step.preview {
            Some(preview) if preview.would_run => preview.cost_estimate_basis.as_str(),
            Some(preview) => preview
                .refusal
                .as_ref()
                .map(|refusal| refusal.message.as_str())
                .unwrap_or(""),
            None => "",
        })
        .collect();
    render_bounded_plan_human(&texts, full, |keeps, bounded| {
        let mut text = String::from("\n plan dry-run preview — nothing was created or executed\n");
        for (step, keep) in previews.iter().zip(keeps) {
            if step.needs_caller {
                text.push_str(&format!(
                    "   {} [{}] {} — needs caller\n",
                    step.step_id, step.role, step.mode
                ));
            } else if let Some(preview) = &step.preview {
                if preview.would_run {
                    text.push_str(&format!(
                        "   {} [{}] {} — would run ({})\n",
                        step.step_id,
                        step.role,
                        step.mode,
                        &preview.cost_estimate_basis[..*keep]
                    ));
                } else {
                    let message = preview
                        .refusal
                        .as_ref()
                        .map(|refusal| &refusal.message[..*keep])
                        .unwrap_or("refused");
                    text.push_str(&format!(
                        "   {} [{}] {} — would NOT run: {}\n",
                        step.step_id, step.role, step.mode, message
                    ));
                }
            }
        }
        if bounded {
            let omitted: usize = texts
                .iter()
                .zip(keeps)
                .map(|(detail, keep)| detail.len() - keep)
                .sum();
            let stated = if omitted > 0 {
                format!("{omitted} preview detail byte(s) omitted")
            } else {
                "no detail sheddable".to_string()
            };
            text.push_str(&format!(
                "  [... {stated} to fit {RUNS_LIST_MAX_BYTES} bytes; exact preview: re-run `vibe-assembly-agent plan-preview --full` with the same --file/--steps ...]\n"
            ));
        }
        text.push('\n');
        text
    })
}

/// Print a plan's state after a plan command and map it to an exit
/// code: 0 for done / awaiting-caller / pending (all normal pauses),
/// 1 for a failed plan. Both surfaces are bounded by
/// default to 8192 bytes with any omission counted
/// (ADR-637); `--full` prints the exact result.
fn print_plan_result(
    result: &va_harness::agent_plan::PlanRunResult,
    json: bool,
    full: bool,
) -> ExitCode {
    let (next_action, next_detail) = result.next_action();
    if json {
        let mut doc = serde_json::to_value(result).unwrap_or_default();
        doc["next_action"] = serde_json::json!(next_action);
        doc["next_action_detail"] = serde_json::json!(next_detail);
        let doc = if full {
            doc
        } else {
            bounded_plan_document(
                doc,
                &format!(
                    "vibe-assembly-agent plan-status {} --json --full returns the exact plan record holding every shed step detail; re-running with --json --full returns the exact result document",
                    result.plan_id
                ),
            )
        };
        println!("{}", serde_json::to_string_pretty(&doc).unwrap_or_default());
    } else {
        print!("{}", render_plan_result_human(result, &next_detail, full));
    }
    match result.status {
        va_harness::agent_plan::PlanStatus::Failed => ExitCode::from(1),
        _ => ExitCode::SUCCESS,
    }
}

/// ADR-474: judge a stated input file before any read. The
/// agent surface handed every caller-named input straight to
/// the reader: `run --file .env` took a secret file as the
/// task text, persisted it in the run registry, session, and
/// event log, and would send it to the Router model on a
/// live run, and a plan file, roles file, offline script, or
/// fixtures directory under a secret name or inside `.ai/`
/// bound the same way, while blocks, patch, and sync already
/// refused those shapes (ADR-472, ADR-473). The judgement
/// mirrors the sync bundle reader: the canonical target
/// judged root-relative inside the workspace, so an
/// innocent-named symlink alias to a secret or state file
/// refuses as the file it resolves to, and by its final name
/// outside it; a missing secret-looking path refuses the
/// same way, so the refusal is no existence oracle. `None`
/// means an ordinary input, which reads as before.
fn stated_input_file_error(root: &Path, file: &Path, what: &str) -> Option<String> {
    fn inside_ai_tree(path: &Path) -> bool {
        path.components().any(|component| {
            let lowered = component.as_os_str().to_string_lossy().to_lowercase();
            let base = lowered.split(':').next().unwrap_or("");
            base.trim_end_matches(['.', ' ']) == ".ai"
        })
    }
    let canonical_destination = file.canonicalize().ok().or_else(|| {
        let parent = file
            .parent()
            .filter(|parent| !parent.as_os_str().is_empty())?;
        let name = file.file_name()?;
        parent.canonicalize().ok().map(|parent| parent.join(name))
    });
    let (secret, state) = match &canonical_destination {
        Some(destination) => match root.canonicalize() {
            Ok(canonical_root) => match destination.strip_prefix(&canonical_root) {
                Ok(relative) => (
                    va_harness::is_secret_path(relative),
                    relative
                        .components()
                        .next()
                        .is_some_and(|component| component.as_os_str().eq_ignore_ascii_case(".ai")),
                ),
                Err(_) => (
                    destination
                        .file_name()
                        .is_some_and(|name| va_harness::is_secret_path(Path::new(name)))
                        || (file.is_relative() && va_harness::is_secret_path(file)),
                    inside_ai_tree(destination) || (file.is_relative() && inside_ai_tree(file)),
                ),
            },
            Err(_) => (
                destination
                    .file_name()
                    .is_some_and(|name| va_harness::is_secret_path(Path::new(name))),
                inside_ai_tree(destination),
            ),
        },
        // Nothing canonical to judge (a missing path under a
        // missing parent): the stated spelling binds.
        None => {
            if file.is_relative() {
                (va_harness::is_secret_path(file), inside_ai_tree(file))
            } else {
                (
                    file.file_name()
                        .is_some_and(|name| va_harness::is_secret_path(Path::new(name))),
                    inside_ai_tree(file),
                )
            }
        }
    };
    if state {
        return Some(format!(
            "{what} {} is inside .ai/, the workspace agent-state tree; refusing to read state files as a {what}, choose an ordinary {what} outside .ai/",
            file.display()
        ));
    }
    if secret {
        return Some(format!(
            "{what} {} matches the ADR-042 secret denylist and is never read as a {what}; choose an ordinary {what} outside secret-looking locations",
            file.display()
        ));
    }
    None
}

/// Read plan steps from `--file` or `--steps` (exactly one). A bare
/// JSON array is accepted as shorthand for `{"steps": [...]}`.
fn read_plan_input(
    root: &Path,
    file: Option<&Path>,
    steps: Option<&str>,
    json: bool,
) -> Result<Vec<va_harness::agent_plan::PlanStepRecord>, ExitCode> {
    let (text, source) = match (file, steps) {
        (Some(f), None) => {
            if let Some(error) = stated_input_file_error(root, f, "plan file") {
                return Err(agent_refuse_arguments(&error, json));
            }
            match va_core::router::read_operator_text(f, va_core::router::SOURCE_MAX_BYTES) {
                Ok(text) => (text, format!("plan file {}", f.display())),
                Err(e) => {
                    return Err(agent_error(
                        &format!("cannot read {}: {e}", f.display()),
                        json,
                    ))
                }
            }
        }
        (None, Some(s)) => (s.to_string(), "--steps".to_string()),
        (Some(_), Some(_)) => {
            return Err(agent_refuse_arguments(
                "pass exactly one of --file or --steps",
                json,
            ));
        }
        (None, None) => {
            return Err(agent_refuse_arguments(
                "pass --file <path> or --steps '<json>'",
                json,
            ));
        }
    };
    let value: serde_json::Value = match serde_json::from_str(&text) {
        Ok(v) => v,
        Err(e) => {
            return Err(agent_refuse_arguments(
                &format!("{source} is not valid JSON: {e}"),
                json,
            ))
        }
    };
    // ADR-253: a repeated steps list or step field last-wins
    // parsed, discarding the first plan written.
    if va_core::router_client::has_duplicate_keys(&text) {
        return Err(agent_refuse_arguments(
            &format!("{source} repeats a field (duplicate JSON key); send each field once"),
            json,
        ));
    }
    // A bare array is accepted as shorthand for {"steps": [...]}.
    let value = match &value {
        serde_json::Value::Array(_) => serde_json::json!({ "steps": value }),
        _ => value,
    };
    parse_plan_file(&value).map_err(|e| agent_error_structured(&e, json))
}

/// Print a persisted plan record (plan-create / plan-status /
/// plan-cancel). Both surfaces are bounded by default to
/// 8192 bytes with any omission counted (ADR-637);
/// `--full` prints the exact record.
fn print_plan_record(
    plan: &va_harness::agent_plan::PlanRecord,
    json: bool,
    full: bool,
) -> ExitCode {
    let (next_action, next_detail) = plan.next_action();
    if json {
        let mut doc = serde_json::to_value(plan).unwrap_or_default();
        doc["next_action"] = serde_json::json!(next_action);
        doc["next_action_detail"] = serde_json::json!(next_detail);
        let doc = if full {
            doc
        } else {
            bounded_plan_document(
                doc,
                &format!(
                    "vibe-assembly-agent plan-status {} --json --full returns the exact plan record",
                    plan.plan_id
                ),
            )
        };
        println!("{}", serde_json::to_string_pretty(&doc).unwrap_or_default());
    } else {
        print!("{}", render_plan_record_human(plan, &next_detail, full));
    }
    ExitCode::SUCCESS
}

/// The live event sink for `--stream-jsonl`: one compact JSON line per
/// event, flushed immediately. `None` when streaming is off.
pub fn stream_sink(stream: bool) -> Option<EventSink> {
    if !stream {
        return None;
    }
    Some(Box::new(|event, _session| {
        // ADR-227: the print itself flushes, fail-closed.
        println!("{}", event.to_json_line());
    }))
}

/// Print a run's terminal result and map its status to an exit code.
/// When streaming, the result is one more compact JSON line (the event
/// stream already carried the terminal `run_finished` event); otherwise
/// `--json` prints it pretty and the human form prints a summary.
/// The JSON result document is bounded by default to 8192
/// pretty-printed bytes (ADR-633, same bound as MCP
/// run_task/resume) with any omission counted, and the human
/// summary is bounded by default to the same 8192 printed
/// bytes (ADR-635); `--full` is the caller's own budget
/// decision and prints either form exactly, and a small
/// result is byte-identical either way.
pub fn finish_run(
    result: &AgentRunResult,
    mode: ExecutionMode,
    json: bool,
    streamed: bool,
    full: bool,
    style: &Style,
) -> ExitCode {
    if json {
        // A result inside the budget (or an explicit --full)
        // prints exactly as before, field order included;
        // only a bounded document goes through the Value
        // form the omission accounting lives in.
        let pretty = serde_json::to_string_pretty(result).unwrap_or_default();
        if full || pretty.len() <= va_harness::agent_runs::RUN_DOCUMENT_MAX_BYTES {
            if streamed {
                println!("{}", serde_json::to_string(result).unwrap_or_default());
            } else {
                println!("{pretty}");
            }
        } else {
            let doc = bounded_run_result(
                serde_json::to_value(result).unwrap_or_default(),
                &format!(
                    "re-run with --json --full for the exact result document; `vibe-assembly-agent status {} --json --full` returns the exact record document, `logs {} --tail <n> --json` the exact events",
                    result.run_id, result.run_id
                ),
                &format!(
                    "vibe-assembly-agent logs {} --tail <n> --json returns exactly that many events",
                    result.run_id
                ),
            );
            if streamed {
                println!("{}", serde_json::to_string(&doc).unwrap_or_default());
            } else {
                println!("{}", serde_json::to_string_pretty(&doc).unwrap_or_default());
            }
        }
    } else {
        let (stdout, stderr) = render_run_summary_human(result, mode, style, full);
        print!("{stdout}");
        if let Some(stderr) = stderr {
            eprintln!("{stderr}");
        }
    }
    match result.status.as_str() {
        "ok" => ExitCode::SUCCESS,
        "stagnation" => ExitCode::from(3),
        _ => ExitCode::from(1),
    }
}

/// Render the human run summary, bounded by default
/// (ADR-635): a summary whose exact printed text (stdout
/// plus the stderr error line) fits RUNS_LIST_MAX_BYTES, or
/// an explicit full summary, renders byte-identical to the
/// unbounded summary. A larger one sheds its largest detail
/// first in chunks, re-ranking after each chunk exactly as
/// the ADR-631 document bound does, so no single field is
/// emptied while another keeps kilobytes: the files list
/// keeps its newest entries (oldest omitted) and the error
/// keeps its prefix. The answer is never shed (ADR-633: no
/// later read retrieves it exactly, so a chat answer larger
/// than the budget stays over rather than truncating the
/// deliverable), and neither are the header, the identity,
/// or the structured ending: a bounded summary states the
/// run id, stop_reason, resumable, and next_action with its
/// detail, counts every omission, and names the exact
/// retrieval for the shed error/files. A result with no run
/// id (a pre-start refusal) has no exact later retrieval
/// for its error, so nothing is shed from it either.
fn render_run_summary_human(
    result: &AgentRunResult,
    mode: ExecutionMode,
    style: &Style,
    full: bool,
) -> (String, Option<String>) {
    let error_text = result.error.as_deref().unwrap_or("unknown error");
    // (error prefix bytes kept, first files index kept,
    // state the omission) -> (stdout, stderr line).
    let render = |error_keep: usize,
                  files_from: usize,
                  bounded: bool|
     -> (String, Option<String>) {
        let mut stdout = String::from("\n");
        let mut stderr = None;
        match result.status.as_str() {
            "ok" => stdout.push_str(&format!(
                " {}✓ {} run complete: {} step(s) · {} patch(es) · {} verification(s) · cost {} · {} ms{}\n",
                style.green,
                mode.label(),
                result.steps,
                result.patches,
                result.verifications,
                cost_label(
                    result.cost_state,
                    result.measured_cost_micros,
                    result.unknown_cost_calls,
                    result.model_calls.unwrap_or(0),
                ),
                result.duration_ms,
                style.reset
            )),
            other => {
                stderr = Some(format!(
                    " {}✗ {} run {other}: {}{}",
                    style.red,
                    mode.label(),
                    &error_text[..error_keep],
                    style.reset
                ));
            }
        }
        if result.auto_resume_attempts > 0 {
            stdout.push_str(&format!(
                " {}auto-resumed {} time(s) after retryable failure(s){}\n",
                style.dim, result.auto_resume_attempts, style.reset
            ));
        }
        if let Some(answer) = &result.answer {
            stdout.push_str(answer);
            stdout.push('\n');
        }
        if files_from < result.files_touched.len() {
            stdout.push_str(&format!(
                " {}files:{} {}\n",
                style.dim,
                style.reset,
                result.files_touched[files_from..].join(", ")
            ));
        }
        if bounded {
            let mut parts: Vec<String> = Vec::new();
            if files_from > 0 {
                parts.push(format!("{files_from} file(s) omitted"));
            }
            let error_omitted = error_text.len() - error_keep;
            if error_omitted > 0 {
                parts.push(format!("{error_omitted} error byte(s) omitted"));
            }
            stdout.push_str(&format!(
                "  [... {} to fit {RUNS_LIST_MAX_BYTES} bytes; exact error/files: `vibe-assembly-agent status {} --json --full` ...]\n",
                parts.join(", "),
                result.run_id
            ));
            stdout.push_str(&format!(
                "  run {} · stop reason: {}{} · resumable: {} · next action: {} — {}\n",
                result.run_id,
                result.stop_reason,
                match result.budget_kind {
                    Some(kind) => format!(" ({kind})"),
                    None => String::new(),
                },
                if result.resumable { "yes" } else { "no" },
                result.next_action,
                result.next_action_detail
            ));
        }
        stdout.push('\n');
        (stdout, stderr)
    };
    let printed_len = |(stdout, stderr): &(String, Option<String>)| -> usize {
        stdout.len() + stderr.as_ref().map_or(0, |line| line.len() + 1)
    };
    let exact = render(error_text.len(), 0, false);
    if full || result.run_id.is_empty() || printed_len(&exact) <= RUNS_LIST_MAX_BYTES {
        return exact;
    }
    let mut error_keep = error_text.len();
    let mut files_from = 0usize;
    loop {
        let current = render(error_keep, files_from, true);
        let total = printed_len(&current);
        if total <= RUNS_LIST_MAX_BYTES {
            return current;
        }
        let needed = total - RUNS_LIST_MAX_BYTES;
        // Only a stated error on a non-ok result is printed,
        // so only that error is sheddable detail.
        let error_size = if result.status == "ok" || result.error.is_none() {
            0
        } else {
            error_keep
        };
        let files_size: usize = result.files_touched[files_from..]
            .iter()
            .map(|file| file.len() + 2)
            .sum();
        if error_size == 0 && files_from >= result.files_touched.len() {
            // Nothing sheddable left (the answer and the
            // structured ending stay whole): state the
            // omission and stay over.
            return current;
        }
        // Shed a chunk of the largest detail, then
        // re-rank, as in bounded_document (ADR-631).
        let chunk = needed.min((error_size.max(files_size) / 4).max(1024));
        if files_size >= error_size && files_from < result.files_touched.len() {
            let mut shed = 0usize;
            while files_from < result.files_touched.len() && shed < chunk {
                shed += result.files_touched[files_from].len() + 2;
                files_from += 1;
            }
        } else if error_size > 0 {
            let mut cut = error_keep.saturating_sub(chunk.max(1));
            while cut > 0 && !error_text.is_char_boundary(cut) {
                cut -= 1;
            }
            if cut == error_keep {
                cut = error_text[..error_keep]
                    .char_indices()
                    .next_back()
                    .map(|(index, _)| index)
                    .unwrap_or(0);
            }
            error_keep = cut;
        } else {
            // Files remain but measured smaller than a
            // zero error cannot happen; shed one file to
            // guarantee progress.
            files_from += 1;
        }
    }
}

/// The human story for `agent runs show <run-id>` (ADR-040): the
/// same `summarize_run` digest, told as a story instead of a compact
/// digest — status, what the run did, what it cost, how long it took,
/// what failed, and what is left open. Read-only; built from the
/// record and the summary, never from a second log reader. Counts
/// that come from the event log (repairs, reads, deadline warnings)
/// are labelled as such when the log is missing or truncated, so a
/// missing log reads as an undercount, not a zero.
fn format_run_story(record: &RunRecord, summary: &RunSummary) -> String {
    let mut lines: Vec<String> = Vec::new();
    lines.push(format!(
        "run {} — {} ({})",
        record.run_id, summary.status, record.mode
    ));
    lines.push(format!("  task: {}", record.task));
    lines.push(format!(
        "  {} steps · {} patches · {} verifications · {} judge rejections",
        summary.steps, summary.patches, summary.verifications, summary.judge_rejections
    ));
    // ADR-143: measured/partial/unknown — never a fake $0.
    lines.push(format!(
        "  cost: {}",
        cost_label(
            summary.cost_state,
            summary.measured_cost_micros,
            summary.unknown_cost_calls,
            summary.model_calls.unwrap_or(0),
        )
    ));
    if !summary.cost_by_role.is_empty() {
        let parts: Vec<String> = summary
            .cost_by_role
            .iter()
            .map(|(role, spent)| format!("{role} {spent} µ$"))
            .collect();
        lines.push(format!("  cost by role: {}", parts.join(", ")));
    }
    // ADR-111: calls / prompt bytes / per-role latency, or the
    // stated unknown for a run recorded before usage existed.
    match (
        &summary.usage_by_role,
        summary.model_calls,
        summary.prompt_bytes,
    ) {
        (Some(by_role), Some(calls), Some(prompt)) => {
            lines.push(format!(
                "  model calls: {calls} · prompt {prompt} B · completion {} B",
                summary.completion_bytes.unwrap_or(0)
            ));
            if !by_role.is_empty() {
                let parts: Vec<String> = by_role
                    .iter()
                    .map(|(role, usage)| match usage.mean_latency_ms() {
                        Some(mean) => format!(
                            "{role} {} calls, {} B prompt, avg {mean} ms (max {} ms)",
                            usage.calls,
                            usage.prompt_bytes(),
                            usage.latency_ms_max
                        ),
                        None => format!(
                            "{role} {} calls, {} B prompt, latency unknown",
                            usage.calls,
                            usage.prompt_bytes()
                        ),
                    })
                    .collect();
                lines.push(format!("  usage by role: {}", parts.join("; ")));
            }
        }
        _ => lines.push("  model calls: unknown (usage not recorded for this run)".to_string()),
    }
    if summary.models_used.is_empty() {
        lines.push("  models: none resolved".to_string());
    } else {
        let parts: Vec<String> = summary
            .models_used
            .iter()
            .map(|(role, model)| format!("{role}={model}"))
            .collect();
        lines.push(format!("  models: {}", parts.join(", ")));
    }
    if summary.files_touched.is_empty() {
        lines.push("  files touched: none".to_string());
    } else {
        lines.push(format!(
            "  files touched ({}): {}",
            summary.files_touched.len(),
            summary.files_touched.join(", ")
        ));
    }
    lines.push(format!("  duration: {} ms", summary.duration_ms));
    lines.push(match summary.budget_kind {
        Some(kind) => format!("  stop reason: {} ({kind})", summary.stop_reason),
        None => format!("  stop reason: {}", summary.stop_reason),
    });
    // ADR-072: the structured next action and its concrete
    // command, the same derivation the summary JSON and the
    // terminal event carry.
    lines.push(format!(
        "  next action: {} — {}",
        summary.next_action, summary.next_action_detail
    ));
    if summary.fallbacks_used > 0 {
        lines.push(format!(
            "  fallbacks: {} ({})",
            summary.fallbacks_used,
            summary.fallback_detail.join("; ")
        ));
    }
    if summary.json_repairs > 0 {
        lines.push(format!("  json repairs: {}", summary.json_repairs));
    }
    if summary.json_extractions > 0 {
        lines.push(format!("  json extractions: {}", summary.json_extractions));
    }
    if summary.truncation_recoveries > 0 {
        lines.push(format!(
            "  truncation recoveries: {}",
            summary.truncation_recoveries
        ));
    }
    if summary.empty_actions > 0 {
        lines.push(format!(
            "  empty-action re-prompts: {}",
            summary.empty_actions
        ));
    }
    if summary.malformed_reads > 0 {
        lines.push(format!(
            "  malformed-read re-prompts: {}",
            summary.malformed_reads
        ));
    }
    if summary.code_reads > 0 {
        lines.push(format!("  code reads: {}", summary.code_reads));
    }
    if summary.deadline_warnings > 0 {
        lines.push(format!(
            "  deadline warnings: {}",
            summary.deadline_warnings
        ));
    }
    if summary.completion_reviews > 0 {
        lines.push(format!(
            "  completion reviews: {}",
            summary.completion_reviews
        ));
    }
    if summary.scope_denials > 0 {
        lines.push(format!("  scope denials: {}", summary.scope_denials));
    }
    if summary.cost_exceeded_events > 0 {
        lines.push(format!(
            "  cost-cap trips: {}",
            summary.cost_exceeded_events
        ));
    }
    if summary.resumes > 0 {
        lines.push(format!("  resumed {} time(s)", summary.resumes));
    }
    if let Some(error) = &summary.error {
        lines.push(format!(
            "  error{}: {error}",
            match &summary.error_kind {
                Some(kind) => format!(" ({kind})"),
                None => String::new(),
            }
        ));
    }
    // ADR-143: per-slice receipts — model, calls, prompt
    // bytes, latency, gate evidence, outcome, honest cost,
    // and any quota/rate-limit signal the upstream stated.
    if !summary.slice_receipts.is_empty() {
        lines.push(format!(
            "  slice receipts ({}):",
            summary.slice_receipts.len()
        ));
        for receipt in summary.slice_receipts.iter().take(20) {
            let models = if receipt.models.is_empty() {
                "no model calls".to_string()
            } else {
                receipt.models.join(", ")
            };
            let gate = match (&receipt.gate_command, &receipt.gate_tree) {
                (Some(command), Some(tree)) => {
                    format!(" · gate `{command}` tree {}", &tree[..tree.len().min(12)])
                }
                (None, Some(tree)) => {
                    format!(" · gate tree {}", &tree[..tree.len().min(12)])
                }
                (Some(command), None) => format!(
                    " · gate `{command}` {}",
                    match receipt.gate_passed {
                        Some(true) => "passed (no tree evidence)",
                        Some(false) => "failed",
                        None => "ran",
                    }
                ),
                (None, None) => String::new(),
            };
            lines.push(format!(
                "    slice {}: {} · {} · {} call(s) · {} B prompt · {} ms · cost {}{}",
                receipt.step,
                receipt.outcome,
                models,
                receipt.calls,
                receipt.prompt_bytes,
                receipt.latency_ms_total,
                receipt.cost_label(),
                gate
            ));
            for signal in &receipt.quota_signals {
                lines.push(format!(
                    "      quota signal: {} {} — {}",
                    signal.model, signal.kind, signal.detail
                ));
            }
        }
        if summary.slice_receipts.len() > 20 {
            lines.push(format!(
                "    …and {} more (full receipts in --json)",
                summary.slice_receipts.len() - 20
            ));
        }
    }
    if summary.unreceipted_calls > 0 {
        lines.push(format!(
            "  unreceipted calls: {} (segment died before its slice receipted)",
            summary.unreceipted_calls
        ));
    }
    if !summary.quota_signals.is_empty() && summary.slice_receipts.is_empty() {
        for signal in &summary.quota_signals {
            lines.push(format!(
                "  quota signal: {} {} — {}",
                signal.model, signal.kind, signal.detail
            ));
        }
    }
    // A resumable status with no usable checkpoint: say why, not
    // just "no" — the operator needs to know resume would refuse.
    let status_resumable = matches!(
        summary.status.as_str(),
        "interrupted" | "cancelled" | "error"
    );
    lines.push(format!(
        "  resumable: {}",
        if summary.resumable {
            format!("yes — agent resume {}", record.run_id)
        } else if status_resumable {
            "no — no checkpoint was saved".to_string()
        } else {
            "no".to_string()
        }
    ));
    if summary.open_items.is_empty() {
        lines.push("  open items: none — run finished".to_string());
    } else {
        lines.push("  open items:".to_string());
        for item in &summary.open_items {
            lines.push(format!("    - {item}"));
        }
    }
    // Honest limits: the repair/read/deadline counts come from the
    // event log, so a missing or truncated log undercounts them.
    if summary.events_seen == 0 {
        lines.push(
            "  note: no event log was recorded for this run — the repair, read and deadline counts above may undercount (they come from the log, not the record)".to_string(),
        );
    } else if summary.events_skipped > 0 {
        lines.push(format!(
            "  note: {} malformed line(s) were skipped in the event log — the counts above may undercount",
            summary.events_skipped
        ));
    }
    cap_one_page_receipt(lines)
}

/// One-page human run receipt bounds (ADR-493, wave 408):
/// the `runs show` story never exceeds one page; lines past
/// the cap are omitted and counted, with the machine digest
/// named for the full record. The next-action line always
/// survives the cap, and the cost line (unknown stays
/// unknown, never $0) sits near the top by construction.
pub const RECEIPT_MAX_LINES: usize = 40;
pub const RECEIPT_MAX_BYTES: usize = 4096;

fn cap_one_page_receipt(lines: Vec<String>) -> String {
    let total_bytes: usize = lines.iter().map(|line| line.len() + 1).sum();
    if lines.len() <= RECEIPT_MAX_LINES && total_bytes <= RECEIPT_MAX_BYTES {
        return lines.join("\n");
    }
    let next_action = lines
        .iter()
        .find(|line| line.trim_start().starts_with("next action:"))
        .cloned();
    let mut kept: Vec<String> = Vec::new();
    let mut used = 0usize;
    for line in &lines {
        if Some(line) == next_action.as_ref() {
            continue;
        }
        if kept.len() + 2 >= RECEIPT_MAX_LINES || used + line.len() + 1 > RECEIPT_MAX_BYTES - 256 {
            break;
        }
        used += line.len() + 1;
        kept.push(line.clone());
    }
    let omitted = lines.len() - kept.len() - usize::from(next_action.is_some());
    kept.push(format!(
        "  [... one-page receipt: {omitted} line(s) omitted to fit {RECEIPT_MAX_LINES} lines / {RECEIPT_MAX_BYTES} bytes; full record: `vibe-assembly-agent runs summary <run-id> --json --full` ...]"
    ));
    if let Some(line) = next_action {
        kept.push(line);
    }
    kept.join("\n")
}

/// Human runs-list budget (ADR-632): the same 8192 bytes
/// the JSON list states, counted on the exact printed
/// text including its blank lines.
pub const RUNS_LIST_MAX_BYTES: usize = 8192;

/// Render the human runs list, bounded by default
/// (ADR-632): a list whose exact printed text fits
/// RUNS_LIST_MAX_BYTES (or an explicit full list) renders
/// byte-identical to the unbounded list. A larger one
/// sheds oldest run rows first by created_at_ms (rows are
/// id-sorted, so array order is not age; the newest row
/// always survives while any row does), then unreadable
/// lines from the tail, counting every omission in one
/// line that names the exact full retrieval. The
/// registry/lock/next-action lines always survive.
fn render_runs_list_human(
    rows: &[serde_json::Value],
    unreadable: &[va_harness::agent_runs::UnreadableRunRecord],
    registry_error: Option<&str>,
    locked_by: Option<&str>,
    next: (&str, &str),
    full: bool,
    full_retrieval: &str,
) -> String {
    // (kind, created_at_ms, line): kind 0 = run row,
    // 1 = unreadable, 2 = fixed.
    let mut lines: Vec<(u8, u64, String)> = Vec::new();
    for row in rows {
        lines.push((
            0,
            row["created_at_ms"].as_u64().unwrap_or(0),
            format!(
                " {} {:<22} {:<11} {} step(s) · cost {}",
                row["run_id"].as_str().unwrap_or("?"),
                row["mode"].as_str().unwrap_or("?"),
                row["status"].as_str().unwrap_or("?"),
                row["steps"].as_u64().unwrap_or(0),
                row["cost_label"].as_str().unwrap_or("unknown")
            ),
        ));
    }
    for record in unreadable {
        lines.push((
            1,
            0,
            format!(
                " ⚠ run {} could not be read ({}): {}",
                record.run_id, record.code, record.message
            ),
        ));
    }
    if let Some(error) = registry_error {
        lines.push((2, 0, format!(" ⚠ run registry could not be read: {error}")));
    }
    if let Some(holder) = locked_by {
        lines.push((2, 0, format!("  workspace locked by run {holder}")));
    }
    lines.push((2, 0, format!("   next action: {} — {}", next.0, next.1)));
    let render = |lines: &[(u8, u64, String)], omission: Option<&str>| -> String {
        let mut text = String::from("\n");
        let mut stated = false;
        for (kind, _, line) in lines {
            if *kind == 2 && !stated {
                if let Some(note) = omission {
                    text.push_str(note);
                    text.push('\n');
                }
                stated = true;
            }
            text.push_str(line);
            text.push('\n');
        }
        text.push('\n');
        text
    };
    if full || render(&lines, None).len() <= RUNS_LIST_MAX_BYTES {
        return render(&lines, None);
    }
    // Shed in one pass over the oldest-first order,
    // tracking the exact printed length, so a registry at
    // the scan cap never renders per shed row.
    let note_for = |omitted_runs: usize, omitted_unreadable: usize| -> String {
        let mut parts: Vec<String> = Vec::new();
        if omitted_runs > 0 {
            parts.push(format!("{omitted_runs} older run(s) omitted"));
        }
        if omitted_unreadable > 0 {
            parts.push(format!("{omitted_unreadable} unreadable record(s) omitted"));
        }
        format!(
            "  [... {} to fit {RUNS_LIST_MAX_BYTES} bytes; full list: `{full_retrieval}` ...]",
            parts.join(", ")
        )
    };
    let mut current_len = render(&lines, None).len();
    let mut shed_order: Vec<usize> = lines
        .iter()
        .enumerate()
        .filter(|(_, (kind, _, _))| *kind == 0)
        .map(|(index, _)| index)
        .collect();
    shed_order.sort_by_key(|&index| lines[index].1);
    // The newest row survives while any row does.
    shed_order.pop();
    shed_order.extend(
        lines
            .iter()
            .enumerate()
            .filter(|(_, (kind, _, _))| *kind == 1)
            .map(|(index, _)| index)
            .rev(),
    );
    let mut omitted_runs = 0usize;
    let mut omitted_unreadable = 0usize;
    let mut shed: Vec<bool> = vec![false; lines.len()];
    for index in shed_order {
        if current_len + note_for(omitted_runs, omitted_unreadable).len() < RUNS_LIST_MAX_BYTES {
            break;
        }
        shed[index] = true;
        current_len -= lines[index].2.len() + 1;
        if lines[index].0 == 0 {
            omitted_runs += 1;
        } else {
            omitted_unreadable += 1;
        }
    }
    let kept: Vec<(u8, u64, String)> = lines
        .into_iter()
        .enumerate()
        .filter(|(index, _)| !shed[*index])
        .map(|(_, line)| line)
        .collect();
    // Nothing sheddable left still renders with the
    // omission stated, staying over rather than dropping
    // the newest run or the next move.
    render(&kept, Some(&note_for(omitted_runs, omitted_unreadable)))
}

/// Render the human savings meter, bounded by default
/// (ADR-634): a meter whose exact printed text fits
/// RUNS_LIST_MAX_BYTES (or an explicit full meter) renders
/// byte-identical to the unbounded meter. A larger one
/// sheds oldest entry lines first by finished_at_ms (the
/// newest entry always survives while any entry does),
/// counting the omission in one line that names the exact
/// full retrieval. The label line (whole-period totals and
/// run count) and the baseline method always survive, so
/// the bounded meter never reads as a smaller period.
fn render_savings_human(
    meter: &va_harness::agent_runs::SavingsMeter,
    full: bool,
    full_retrieval: &str,
) -> String {
    let header = format!(
        "{}\nbaseline method: {}\n",
        meter.label(),
        meter.baseline_method
    );
    let entry_lines: Vec<(u64, String)> = meter
        .entries
        .iter()
        .map(|entry| {
            (
                entry.finished_at_ms,
                format!(
                    "  {} {} · {}\n",
                    entry.run_id,
                    entry.status,
                    entry.savings.label()
                ),
            )
        })
        .collect();
    let render = |kept: &[bool], omission: Option<&str>| -> String {
        let mut text = header.clone();
        for (index, (_, line)) in entry_lines.iter().enumerate() {
            if kept[index] {
                text.push_str(line);
            }
        }
        if let Some(note) = omission {
            text.push_str(note);
            text.push('\n');
        }
        text
    };
    let all_kept = vec![true; entry_lines.len()];
    if full || render(&all_kept, None).len() <= RUNS_LIST_MAX_BYTES {
        return render(&all_kept, None);
    }
    let note_for = |omitted: usize| -> String {
        format!(
            "  [... {omitted} older entr{} omitted to fit {RUNS_LIST_MAX_BYTES} bytes; full meter: `{full_retrieval}` ...]",
            if omitted == 1 { "y" } else { "ies" }
        )
    };
    // Shed in one pass over the oldest-first order,
    // tracking the exact printed length, so a registry at
    // the scan cap never renders per shed entry.
    let mut current_len = render(&all_kept, None).len();
    let mut shed_order: Vec<usize> = (0..entry_lines.len()).collect();
    shed_order.sort_by_key(|&index| entry_lines[index].0);
    // The newest entry survives while any entry does.
    shed_order.pop();
    let mut omitted = 0usize;
    let mut kept = all_kept;
    for index in shed_order {
        if current_len + note_for(omitted).len() < RUNS_LIST_MAX_BYTES {
            break;
        }
        kept[index] = false;
        current_len -= entry_lines[index].1.len();
        omitted += 1;
    }
    // Nothing sheddable left still renders with the
    // omission stated, staying over rather than dropping
    // the newest entry or the totals.
    render(&kept, Some(&note_for(omitted)))
}

/// The fields the human `status` prints, gathered so the
/// bounded renderer below is testable without a registry.
struct HumanStatus<'a> {
    run_id: &'a str,
    status: &'a str,
    task: &'a str,
    current_step: u32,
    patches: u32,
    verifications: u32,
    cost_label: String,
    elapsed_ms: u64,
    steering_queued: usize,
    steering_pending: Option<usize>,
    steering_error: Option<&'a str>,
    current_action: Option<&'a str>,
    models: Vec<String>,
    error: Option<&'a str>,
    resumes: u32,
    stop_reason: String,
    next_action: String,
    next_action_detail: &'a str,
}

/// Render the human status, bounded by default (ADR-636):
/// a status whose exact printed text fits
/// RUNS_LIST_MAX_BYTES, or an explicit full status,
/// renders byte-identical to the unbounded status. A
/// larger one sheds its largest detail first in chunks,
/// re-ranking after each chunk exactly as the ADR-631
/// document bound does, so no single field is emptied
/// while another keeps kilobytes: task, error, current
/// action, and steering error keep their prefixes and the
/// models list keeps its first entries. The header
/// identity, counters, stop reason, and next action with
/// its detail are never shed; every omission is counted
/// in one line naming the exact full retrieval.
fn render_status_human(status: &HumanStatus<'_>, style: &Style, full: bool) -> String {
    let task = status.task;
    let error = status.error.unwrap_or("");
    let current = status.current_action.unwrap_or("");
    let steering_error = status.steering_error.unwrap_or("");
    // (task keep, error keep, current keep, steering keep,
    // models kept, state the omission) -> printed text.
    let render = |keeps: (usize, usize, usize, usize, usize), bounded: bool| -> String {
        let (task_keep, error_keep, current_keep, steering_keep, models_keep) = keeps;
        let mut text = String::from("\n");
        text.push_str(&format!(
            " {}run {}{}  {}·  {}{}\n",
            style.bold, status.run_id, style.reset, style.dim, status.status, style.reset
        ));
        text.push_str(&format!("   task: {}\n", &task[..task_keep]));
        text.push_str(&format!(
            "   step {} · {} patch(es) · {} verification(s) · cost {} · {} ms\n",
            status.current_step,
            status.patches,
            status.verifications,
            status.cost_label,
            status.elapsed_ms
        ));
        match (status.steering_pending, status.steering_error) {
            (_, Some(_)) => text.push_str(&format!(
                "   steering: unreadable ({})\n",
                &steering_error[..steering_keep]
            )),
            (Some(pending), None) if status.steering_queued > 0 => {
                text.push_str(&format!(
                    "   steering: {} queued, {} pending\n",
                    status.steering_queued, pending
                ));
            }
            _ => {}
        }
        if status.current_action.is_some() {
            text.push_str(&format!("   current: {}\n", &current[..current_keep]));
        }
        if models_keep > 0 {
            text.push_str(&format!(
                "   models: {}\n",
                status.models[..models_keep].join(", ")
            ));
        }
        if status.error.is_some() {
            text.push_str(&format!("   error: {}\n", &error[..error_keep]));
        }
        if status.resumes > 0 {
            text.push_str(&format!("   resumed {} time(s)\n", status.resumes));
        }
        if bounded {
            let mut parts: Vec<String> = Vec::new();
            if task_keep < task.len() {
                parts.push(format!("{} task byte(s) omitted", task.len() - task_keep));
            }
            if error_keep < error.len() {
                parts.push(format!(
                    "{} error byte(s) omitted",
                    error.len() - error_keep
                ));
            }
            if current_keep < current.len() {
                parts.push(format!(
                    "{} current-action byte(s) omitted",
                    current.len() - current_keep
                ));
            }
            if steering_keep < steering_error.len() {
                parts.push(format!(
                    "{} steering-error byte(s) omitted",
                    steering_error.len() - steering_keep
                ));
            }
            if models_keep < status.models.len() {
                parts.push(format!(
                    "{} model(s) omitted",
                    status.models.len() - models_keep
                ));
            }
            let stated = if parts.is_empty() {
                "no detail sheddable".to_string()
            } else {
                parts.join(", ")
            };
            text.push_str(&format!(
                "  [... {stated} to fit {RUNS_LIST_MAX_BYTES} bytes; exact status: `vibe-assembly-agent status {} --full` ...]\n",
                status.run_id
            ));
        }
        text.push_str(&format!("   stop reason: {}\n", status.stop_reason));
        text.push_str(&format!(
            "   next action: {} — {}\n",
            status.next_action, status.next_action_detail
        ));
        text.push('\n');
        text
    };
    let exact = render(
        (
            task.len(),
            error.len(),
            current.len(),
            steering_error.len(),
            status.models.len(),
        ),
        false,
    );
    if full || exact.len() <= RUNS_LIST_MAX_BYTES {
        return exact;
    }
    let mut keeps = (
        task.len(),
        error.len(),
        current.len(),
        steering_error.len(),
        status.models.len(),
    );
    // Cut a kept prefix by up to `chunk` bytes on a char
    // boundary, always making progress while bytes remain.
    let cut = |text: &str, keep: usize, chunk: usize| -> usize {
        let mut next = keep.saturating_sub(chunk.max(1));
        while next > 0 && !text.is_char_boundary(next) {
            next -= 1;
        }
        if next == keep {
            next = text[..keep]
                .char_indices()
                .next_back()
                .map(|(index, _)| index)
                .unwrap_or(0);
        }
        next
    };
    loop {
        let current_text = render(keeps, true);
        if current_text.len() <= RUNS_LIST_MAX_BYTES {
            return current_text;
        }
        let needed = current_text.len() - RUNS_LIST_MAX_BYTES;
        let models_size: usize = status.models[..keeps.4]
            .iter()
            .map(|model| model.len() + 2)
            .sum();
        let sizes = [keeps.0, keeps.1, keeps.2, keeps.3, models_size];
        let largest = sizes.iter().copied().max().unwrap_or(0);
        if largest == 0 {
            // Nothing sheddable left (the identity and
            // structured ending stay whole): state the
            // omission and stay over.
            return current_text;
        }
        let chunk = needed.min((largest / 4).max(1024));
        // Shed a chunk of the largest detail, then
        // re-rank, as in bounded_document (ADR-631).
        let which = sizes.iter().position(|size| *size == largest).unwrap_or(0);
        match which {
            0 => keeps.0 = cut(task, keeps.0, chunk),
            1 => keeps.1 = cut(error, keeps.1, chunk),
            2 => keeps.2 = cut(current, keeps.2, chunk),
            3 => keeps.3 = cut(steering_error, keeps.3, chunk),
            _ => {
                let mut shed = 0usize;
                while keeps.4 > 0 && shed < chunk {
                    keeps.4 -= 1;
                    shed += status.models[keeps.4].len() + 2;
                }
            }
        }
    }
}

/// Drive one resume plus up to `max_auto_resumes` automatic retries
/// (ADR-038). `result` is the first (in-process) resume; `retry`
/// performs one further attempt — in the real handler it spawns a
/// plain-resume child and rebuilds the result from the run record.
/// A `None` return means the attempt could not run at all (child
/// failed to spawn, record unreadable, or the child was refused and
/// the record did not move — see the `resumes` guard in the handler):
/// the loop stops and the last result stands, with no attempt counted.
/// Returns the final result and how many automatic attempts ran. The
/// loop is bounded twice: by the `max_auto_resumes`
/// cap, and by the child being a plain resume (no `--auto-resume`
/// flag passed down), so a retry can never itself auto-resume.
fn run_with_auto_resume<F>(
    mut result: AgentRunResult,
    max_auto_resumes: u8,
    mut retry: F,
) -> (AgentRunResult, u32)
where
    F: FnMut() -> Option<AgentRunResult>,
{
    let mut attempts = 0u32;
    while attempts < u32::from(max_auto_resumes)
        && should_auto_resume_with_stop_reason(
            result.error.as_deref(),
            result.error_kind.as_deref(),
            result.stop_reason,
        )
    {
        match retry() {
            Some(next) => {
                result = next;
                attempts += 1;
            }
            None => break,
        }
    }
    (result, attempts)
}

/// Spawn a plain `resume` of this same invocation (ADR-038): the
/// current executable with this process's own arguments minus the
/// `--auto-resume` flag, so the child is a plain resume — no
/// recursion — with a fresh deadline, and its stdio silenced: the
/// parent reports the final result, and the run record (not the
/// child's stdout) is the source of truth afterwards. Returns false
/// when the child could not be spawned; the exit code is ignored —
/// the record decides.
fn spawn_plain_resume_child() -> bool {
    let Ok(exe) = std::env::current_exe() else {
        return false;
    };
    // ADR-225: replay the raw argv. `env::args()` panics on a
    // non-UTF-8 argument, and a non-UTF-8 `--root` path is a
    // legitimate invocation clap already accepted (PathBuf), so
    // the retry spawn must not be the place it crashes.
    let args = strip_auto_resume_flag(std::env::args_os().skip(1));
    std::process::Command::new(exe)
        .args(&args)
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .status()
        .is_ok()
}

/// Drop the `--auto-resume` flag (both `--auto-resume N` and
/// `--auto-resume=N` spellings) from an argument list, so a spawned
/// child replays the same invocation as a plain resume (ADR-038).
/// Every other argument is passed through untouched, in order,
/// byte for byte (ADR-225): arguments are `OsString`, never
/// decoded, so a non-UTF-8 path survives the replay. Everything
/// after a bare `--` is positional by clap's contract, so a run
/// id literally spelled `--auto-resume` there is data, not the
/// flag, and is kept (with the `--` itself).
fn strip_auto_resume_flag(
    args: impl IntoIterator<Item = std::ffi::OsString>,
) -> Vec<std::ffi::OsString> {
    let mut out = Vec::new();
    let mut skip_next = false;
    let mut positional_only = false;
    for arg in args {
        if skip_next {
            skip_next = false;
            continue;
        }
        if !positional_only {
            if arg == "--" {
                positional_only = true;
            } else if arg == "--auto-resume" {
                skip_next = true;
                continue;
            } else if arg
                .to_str()
                .is_some_and(|text| text.starts_with("--auto-resume="))
            {
                continue;
            }
        }
        out.push(arg);
    }
    out
}

/// Create a new Vibe Assembly workspace for agent use: the same
/// `init_workspace` the human CLI uses, plus the model-combo seed.
/// The exact next command after `init`, as one copy-pasteable line.
/// Doctor discovers the workspace upward from the current directory,
/// so running it in the parent (where `init` was invoked) fails the
/// workspace check — the `cd` is part of the instruction, not a guess
/// left to a first-time user (ADR-152).
pub fn init_next_command(target: &Path, name: &str, doctor_command: &str) -> String {
    let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    init_next_command_from(target, name, &cwd, doctor_command)
}

/// ADR-376: the next command enters the directory init
/// actually created. A stated --root binds creation
/// (ADR-346), so `init demo --root ../b` from a sibling
/// directory must prescribe `cd "../b/demo"`, never the bare
/// `cd demo` where no demo exists, and `init . --root ../c`
/// must enter that directory instead of doctoring here.
/// The plain shape (target directly under the cwd, a root
/// naming the cwd included) keeps the short exact command,
/// and in-place init in the cwd keeps doctor alone
/// (ADR-163). The stated target is double-quoted so a path
/// with spaces still enters as one argument.
fn init_next_command_from(target: &Path, name: &str, cwd: &Path, doctor_command: &str) -> String {
    // Components drop a trailing `.` (`../c/.` reads back as
    // `../c`) while keeping `..` and the root as stated.
    let mut clean: PathBuf = target.components().collect();
    if clean.as_os_str().is_empty() {
        clean = PathBuf::from(".");
    }
    let same_dir = |a: &Path, b: &Path| match (a.canonicalize(), b.canonicalize()) {
        (Ok(a), Ok(b)) => a == b,
        _ => a == b,
    };
    if bootstrap::is_current_dir_init(name) {
        if same_dir(&clean, cwd) {
            doctor_command.to_string()
        } else {
            format!("cd \"{}\" && {doctor_command}", clean.display())
        }
    } else if clean
        .parent()
        .is_some_and(|parent| parent.as_os_str().is_empty() || same_dir(parent, cwd))
    {
        format!("cd {name} && {doctor_command}")
    } else {
        format!("cd \"{}\" && {doctor_command}", clean.display())
    }
}

/// The doctor command `init --json` prescribes (ADR-544):
/// exactly one `--json`, whether or not the caller's
/// doctor command already carries it. The agent binary
/// passes `vibe-assembly-agent doctor --json` and the old
/// shape appended a second flag (`doctor --json --json`).
fn init_doctor_json_command(doctor_command: &str) -> String {
    let trimmed = doctor_command.trim_end();
    if trimmed.ends_with("--json") {
        trimmed.to_string()
    } else {
        format!("{trimmed} --json")
    }
}

pub fn run_init(
    target: &Path,
    name: &str,
    template: Option<&str>,
    templates_dir: Option<&Path>,
    doctor_command: &str,
    json: bool,
) -> ExitCode {
    // ADR-179: an explicit `--templates-dir` that does not exist
    // refuses instead of being silently ignored.
    if let Some(dir) = templates_dir {
        if !dir.is_dir() {
            let message = format!(
                "--templates-dir '{}' is not an existing directory",
                dir.display()
            );
            if json {
                println!(
                    "{}",
                    serde_json::json!({
                        "status": "error",
                        "error": message,
                        "next_action": "fix_arguments",
                        "next_action_detail": "point --templates-dir at the directory holding your templates, or omit it to use ./templates or the shipped starters (planner, todo, website); nothing was written",
                    })
                );
            } else {
                eprintln!(
                    "❌ {message}. next_action: point it at the directory holding your templates, or omit it to use ./templates or the shipped starters (planner, todo, website); nothing was written."
                );
            }
            return ExitCode::from(1);
        }
    }
    // ADR-362: no stated dir stays unstated, so the shipped
    // starters resolve from the binary when ./templates does
    // not hold the name; a stated dir binds alone.
    match bootstrap::init_workspace(target, name, template, templates_dir) {
        Ok(()) => {
            seed_model_combo(target);
            if json {
                // Cold-drive: init was the one agent subcommand
                // without --json, so the structured flow broke at
                // step one with a clap error and no next_action.
                println!(
                    "{}",
                    serde_json::json!({
                        "status": "ok",
                        "workspace": target.display().to_string(),
                        "next_action": "doctor",
                        "next_action_detail": format!(
                            "pre-flight it: {}",
                            // ADR-492: the caller stated --json,
                            // so the prescribed next command
                            // keeps the JSON shape instead of
                            // dropping the chain into prose.
                            init_next_command(
                                target,
                                name,
                                &init_doctor_json_command(doctor_command),
                            )
                        ),
                    })
                );
                return ExitCode::SUCCESS;
            }
            if bootstrap::is_current_dir_init(name) {
                println!(
                    "✅ Initialised Vibe Assembly workspace in {}",
                    target.display()
                );
            } else {
                println!("✅ Created Vibe Assembly workspace at {}", target.display());
            }
            println!(
                "   Next: `{}` to pre-flight it.",
                init_next_command(target, name, doctor_command)
            );
            ExitCode::SUCCESS
        }
        Err(e) => {
            // ADR-452: a stated name or template the caller can
            // correct names fix_arguments, not inspect; an
            // existing directory or a write failure is runtime
            // state and stays inspect. The name and template
            // shapes re-derive from the same predicates
            // init_workspace refused on, and a template the
            // stated dir does not hold is the one refusal whose
            // shape only the error states.
            let stated_argument = (!bootstrap::is_current_dir_init(name)
                && !bootstrap::is_safe_project_name(name))
                || template.is_some_and(|t| !bootstrap::is_safe_project_name(t))
                || (e.starts_with("Template '") && e.contains("' not found"));
            if json {
                // Both literals stated whole: the README
                // vocabulary guard reads the produced values
                // from these documents.
                let doc = if stated_argument {
                    serde_json::json!({
                        "status": "error",
                        "error": e.to_string(),
                        "next_action": "fix_arguments",
                        "next_action_detail": "fix the cause above, then re-run init",
                    })
                } else {
                    serde_json::json!({
                        "status": "error",
                        "error": e.to_string(),
                        "next_action": "inspect",
                        "next_action_detail": "fix the cause above, then re-run init",
                    })
                };
                println!("{doc}");
            } else {
                eprintln!("❌ {e}");
            }
            ExitCode::from(1)
        }
    }
}

/// Whether an agent command needs an existing workspace (ADR-163).
/// Workspace-bound commands run against `.ai/` state; run outside
/// a workspace they used to silently create `.ai/agent_runs` in
/// whatever directory the caller stood in (wave-67 rehearsal).
/// Discovery commands stay usable anywhere: doctor reports the
/// missing workspace as a check, roles/models/recommend read
/// defaults or the Router, eval builds its own attempt workspaces.
pub fn agent_command_requires_workspace(action: &AgentCommand) -> bool {
    match action {
        AgentCommand::Roles { .. }
        | AgentCommand::RolesValidate { .. }
        | AgentCommand::Models { .. }
        | AgentCommand::Doctor { .. }
        | AgentCommand::Eval { .. }
        | AgentCommand::Recommend { .. } => false,
        AgentCommand::RolesSet { .. }
        | AgentCommand::Run { .. }
        | AgentCommand::PlanCreate { .. }
        | AgentCommand::PlanPreview { .. }
        | AgentCommand::PlanRun { .. }
        | AgentCommand::PlanStep { .. }
        | AgentCommand::PlanStatus { .. }
        | AgentCommand::PlanCancel { .. }
        | AgentCommand::Runs { .. }
        | AgentCommand::Status { .. }
        | AgentCommand::Logs { .. }
        | AgentCommand::Resume { .. }
        | AgentCommand::Cancel { .. }
        | AgentCommand::Steer { .. }
        | AgentCommand::Orient { .. }
        | AgentCommand::Explore { .. }
        | AgentCommand::PriorArt { .. }
        | AgentCommand::IncidentRecord { .. }
        | AgentCommand::IncidentList { .. }
        | AgentCommand::ArchiveBaseline { .. } => true,
    }
}

/// The `--json` flag of an agent command, for refusal rendering.
pub fn agent_command_json(action: &AgentCommand) -> bool {
    match action {
        AgentCommand::Roles { json }
        | AgentCommand::RolesSet { json, .. }
        | AgentCommand::RolesValidate { json }
        | AgentCommand::Models { json, .. }
        | AgentCommand::Run { json, .. }
        | AgentCommand::PlanCreate { json, .. }
        | AgentCommand::PlanPreview { json, .. }
        | AgentCommand::PlanRun { json, .. }
        | AgentCommand::PlanStep { json, .. }
        | AgentCommand::PlanStatus { json, .. }
        | AgentCommand::PlanCancel { json, .. }
        | AgentCommand::Status { json, .. }
        | AgentCommand::Logs { json, .. }
        | AgentCommand::Resume { json, .. }
        | AgentCommand::Cancel { json, .. }
        | AgentCommand::Steer { json, .. }
        | AgentCommand::Doctor { json, .. }
        | AgentCommand::Eval { json, .. }
        | AgentCommand::Recommend { json, .. }
        | AgentCommand::Orient { json, .. }
        | AgentCommand::Explore { json, .. }
        | AgentCommand::PriorArt { json, .. }
        | AgentCommand::IncidentRecord { json, .. }
        | AgentCommand::IncidentList { json }
        | AgentCommand::ArchiveBaseline { json, .. } => *json,
        AgentCommand::Runs { action, json, .. } => {
            *json
                || matches!(
                    action,
                    Some(RunsCommand::Summary { json: true, .. })
                        | Some(RunsCommand::Diff { json: true, .. })
                )
        }
    }
}

/// Refusal for a workspace-bound agent command outside a workspace
/// (ADR-163): creates nothing, names the exact fix.
pub fn no_workspace_refusal(start: &Path, action: &AgentCommand) -> ExitCode {
    // ADR-477: a broken `.ai` marker (file, symlink,
    // dangling symlink) is named with inspect as the next
    // action; reading it as absent prescribed an `init .`
    // that then refused over the same marker.
    if let Some((marker, shape)) = va_core::state::broken_ai_marker(start) {
        let error = format!(
            "broken .ai marker at {}: it is {shape}, so no workspace binds at or above {}; not a Vibe Assembly workspace",
            marker.display(),
            start.display()
        );
        // ADR-500: a case-variant marker binds by rename,
        // not by moving the stated state aside for a fresh
        // seed beside it.
        let detail = if shape == va_core::state::AI_MARKER_CASE_VARIANT_SHAPE {
            format!(
                "rename {} to `.ai` in its directory to bind the stated workspace, then retry; or move it aside and run `vibe-assembly-agent init .` in its directory for a fresh workspace; `init` refuses beside the stated marker and nothing was created",
                marker.display()
            )
        } else {
            format!(
                "inspect {}; move it aside or remove it, then run `vibe-assembly-agent init .` in its directory to initialise a workspace, or cd into an existing workspace; `init` refuses while the marker sits there and nothing was created",
                marker.display()
            )
        };
        if agent_command_json(action) {
            println!(
                "{}",
                serde_json::json!({
                    "status": "error",
                    "error": error,
                    "next_action": "inspect",
                    "next_action_detail": detail,
                })
            );
        } else {
            eprintln!("❌ {error}");
            eprintln!("   Fix: {detail}");
        }
        return ExitCode::from(1);
    }
    let detail = format!(
        "run `vibe-assembly-agent init .` in {} to initialise it in place, or `init <name>` for a new directory, then retry; nothing was created",
        start.display()
    );
    if agent_command_json(action) {
        println!(
            "{}",
            serde_json::json!({
                "status": "error",
                "error": format!("no .ai/ directory found at or above {}; not a Vibe Assembly workspace", start.display()),
                "next_action": "init_workspace",
                "next_action_detail": detail,
            })
        );
    } else {
        eprintln!(
            "❌ No .ai/ directory found at or above {}. Not a Vibe Assembly workspace?",
            start.display()
        );
        eprintln!("   Fix: {detail}.");
    }
    ExitCode::from(1)
}

/// Machine-readable form of the human CLI's `doctor` (ADR-163):
/// the human surface was the one doctor with no `--json`, so a
/// script or agent driving it had to parse ✔/✘ prose. Same
/// next_action vocabulary as the agent doctor.
pub fn human_doctor_report(
    root: &Path,
    checks: &[(&str, String, String)],
    router_verdict: &str,
    router_detail: Option<&str>,
    offer_message: Option<&str>,
) -> serde_json::Value {
    // ADR-544: a check is pass | warn | fail, like the
    // agent doctor. A missing Router is a warning, not a
    // pass: the old shape reported ok:true, failures:0,
    // failed:false, exit 0 with no Router at all, so a
    // machine caller read all-green over a workspace no
    // live run could use. The exit contract is unchanged
    // (warnings alone still exit 0; only fail checks exit
    // 2), but ok/status/warnings now state the warning.
    let failures = checks
        .iter()
        .filter(|(status, _, _)| *status == "fail")
        .count();
    let warnings = checks
        .iter()
        .filter(|(status, _, _)| *status == "warn")
        .count();
    let router_live = router_verdict == "live_assignment";
    let (next_action, next_action_detail) = if failures > 0 {
        (
            "fix_doctor_checks".to_string(),
            format!(
                "{failures} check(s) failed; fix the ok:false items above, then re-run `vibe-assembly doctor --json`"
            ),
        )
    } else if router_verdict == "catalogue_only" {
        (
            "pin_roles_or_start_router".to_string(),
            "workspace files are healthy and a gateway catalogue answered (GET /v1/models), but GET /v1/assignment did not return a usable role map, so this is not assignment-grade readiness: pin roles with `vibe-assembly agent roles-set --role <role> --model <id>` from `vibe-assembly agent models --json`, or point VIBE_ROUTER_URL at a Router that answers GET /v1/assignment, then re-run `vibe-assembly doctor --json`; `vibe-assembly run --offline-mock` works now"
                .to_string(),
        )
    } else if !router_live {
        // ADR-617: a Router that answered but refused names
        // its own fix; only silence prescribes starting one.
        // The next_action code stays `start_router` for
        // machine callers, as ADR-616 kept its code.
        let detail = router_detail
            .and_then(va_core::agent_errors::router_answered_fix)
            .map(|fix| {
                format!(
                    "workspace files are healthy but the Router answered and refused: {fix}, then re-run `vibe-assembly doctor --json`; `vibe-assembly run --offline-mock` works now"
                )
            })
            .unwrap_or_else(|| {
                "workspace files are healthy but no Router answered: start your Vibe Router or set VIBE_ROUTER_URL, then re-run `vibe-assembly doctor --json`; `vibe-assembly run --offline-mock` works now"
                    .to_string()
            });
        ("start_router".to_string(), detail)
    } else {
        (
            "run_task".to_string(),
            "workspace is healthy and a Router answered: `vibe-assembly prompt \"<task>\"` runs one task"
                .to_string(),
        )
    };
    let mut doc = serde_json::json!({
        "root": root.display().to_string(),
        "status": if failures > 0 { "failed" } else if warnings > 0 { "warn" } else { "ok" },
        "checks": checks.iter().map(|(status, name, detail)| serde_json::json!({
            "name": name,
            "ok": *status == "pass",
            "status": status,
            "detail": detail,
        })).collect::<Vec<_>>(),
        "failures": failures,
        "warnings": warnings,
        "failed": failures > 0,
        "router_live": router_live,
        "router_verdict": router_verdict,
        "next_action": next_action,
        "next_action_detail": next_action_detail,
    });
    if let Some(message) = offer_message {
        doc["local_offer"] = serde_json::Value::String(message.to_string());
    }
    doc
}

/// Subcommands of `agent runs`.
#[derive(Subcommand)]
pub enum RunsCommand {
    /// Show one run's compact digest: what happened, what failed, what
    /// is left open, models used, cost, files touched
    Summary {
        /// Run id (run-...)
        run_id: String,
        /// Emit machine-readable JSON
        #[arg(long)]
        json: bool,
        /// Emit the Boss backfill instead: compact JSON
        /// bounded to 2048 bytes, dropped detail counted,
        /// full receipt named (ADR-622; refuses beside
        /// --full)
        #[arg(long)]
        boss: bool,
        /// Emit the exact summary document unbounded
        /// (default --json bounds it to 8192
        /// pretty-printed bytes with any omission counted
        /// in document_omitted; ADR-631)
        #[arg(long)]
        full: bool,
    },
    /// Show one run as a one-page human receipt (at most 40
    /// lines / 4096 bytes, omissions counted, ADR-493):
    /// status, steps, patches, verifications, repairs,
    /// models, cost (unknown stays unknown, never $0),
    /// duration, the final error, and what is left open
    /// (ADR-040)
    Show {
        /// Run id (run-...)
        run_id: String,
    },
    /// Unified diff of what the run changed in the workspace
    /// (ADR-062): first-touch before-images against current file
    /// content, bounded, with unavailable files named
    Diff {
        /// Run id (run-...)
        run_id: String,
        /// Emit machine-readable JSON (diff + notes + counts)
        #[arg(long)]
        json: bool,
    },
    /// Cumulative subscription-savings meter (ADR-193): measured
    /// Boss/coder byte split per terminal run plus the labelled
    /// savings estimate, local records only (bounded by
    /// default to 8192 bytes keeping the newest entries,
    /// totals always stated, any omission counted; ADR-634)
    Savings {
        /// Period: 7, 30, or all (days)
        #[arg(long, default_value = "30")]
        period: String,
        /// Emit machine-readable JSON
        #[arg(long)]
        json: bool,
        /// Emit the exact savings meter unbounded (default
        /// bounds it to 8192 bytes keeping the newest
        /// entries, any omission counted in
        /// document_omitted / the human omission line;
        /// ADR-634)
        #[arg(long)]
        full: bool,
    },
}

#[derive(Subcommand)]
pub enum AgentCommand {
    /// Show the effective per-role model map and limits
    Roles {
        /// Emit machine-readable JSON
        #[arg(long)]
        json: bool,
    },
    /// Set one role's model (and optional effort) and/or run limits
    RolesSet {
        /// Planner role: boss | code | debug | judge | agent | chat | finder
        #[arg(long)]
        role: Option<String>,
        /// Model id for the role
        #[arg(long)]
        model: Option<String>,
        /// Mark the role as caller-supplied (`model: "external"`): the
        /// outer agent does this role itself, so Assembly never calls a
        /// model for it. Mutually exclusive with --model; clears any
        /// fallback chain on the role.
        #[arg(long)]
        external: bool,
        /// Ordered fallback models for the --role being set: comma list
        /// of model ids, tried in order when the primary fails with a
        /// rate-limit / unreachable / 5xx-class error. An empty value
        /// clears the chain. The role must already have a model (or get
        /// one with --model in the same call); an external role cannot
        /// have fallbacks.
        #[arg(long)]
        fallbacks: Option<String>,
        /// Reasoning effort: auto | minimal | low | medium | high | xhigh
        #[arg(long)]
        effort: Option<String>,
        /// Step cap for agent runs (1..=1000)
        #[arg(long)]
        max_steps: Option<u32>,
        /// Spend cap in micro-dollars (0 = no cap)
        #[arg(long)]
        max_cost_micros: Option<u64>,
        /// Run wall-clock deadline in milliseconds (1000..=3600000)
        #[arg(long)]
        run_timeout_ms: Option<u64>,
        /// Maximum Assembly nesting depth (1..=5)
        #[arg(long)]
        max_depth: Option<u32>,
        /// Per-step transport-retry wall-clock budget in
        /// milliseconds (10000..=600000, default 180000): how long
        /// same-model retries and fallback candidates together may
        /// wait in one step after a transport failure. Each
        /// attempt with untried fallbacks behind it, the first
        /// included, is capped at its fair share of this budget
        /// (180000 / 4 candidates = 45000 ms at defaults), so one
        /// hung model cannot starve the chain; raise the budget
        /// to raise every share. A refused connect to a local
        /// endpoint (a restarting gateway) waits inside this
        /// budget for the endpoint to accept again instead of
        /// aborting at once. Raise it after a
        /// transport_retry_budget_exhausted stop, then resume
        /// (ADR-151)
        #[arg(long)]
        transport_retry_budget_ms: Option<u64>,
        /// Cargo workspace packages the canonical gate may skip
        /// while untouched (ADR-154): comma list of package
        /// names, e.g. a heavy GUI crate whose cold compile
        /// eats the run deadline. A patch touching an excluded
        /// package (or any Cargo manifest) expands the terminal
        /// gate back to the full workspace. An empty value
        /// clears the list
        #[arg(long)]
        gate_exclude_packages: Option<String>,
        /// Per-role spend cap in micro-dollars for the --role being set
        /// (0 = no per-role cap; the run-wide cap still applies)
        #[arg(long)]
        role_cap_micros: Option<u64>,
        /// Per-role output cap in tokens for the --role being set
        /// (1..=131072; wins over the 16384 default for that role only)
        #[arg(long)]
        max_tokens: Option<u32>,
        /// Per-role per-call completion timeout in milliseconds for
        /// the --role being set (10000..=600000; wins over the
        /// 180000 default for that role only)
        #[arg(long)]
        call_timeout_ms: Option<u64>,
        /// Per-role tool scope for the --role being set: comma list of
        /// `patch` and/or `verify` (`none` = read-only)
        #[arg(long)]
        tools: Option<String>,
        /// Emit machine-readable JSON
        #[arg(long)]
        json: bool,
    },
    /// Validate the role map against the Router's live model list
    RolesValidate {
        /// Emit machine-readable JSON
        #[arg(long)]
        json: bool,
    },
    /// List the models the configured Vibe Router advertises
    Models {
        /// Emit machine-readable JSON
        #[arg(long)]
        json: bool,
        /// Only list free models
        #[arg(long)]
        free_only: bool,
        /// Timeout in milliseconds for the GET /v1/models fetch
        /// (100..=30000, default 900; wins over
        /// VIBE_ROUTER_MODELS_TIMEOUT_MS). Raise it for a slow or
        /// non-local Router.
        #[arg(long, value_parser = clap::value_parser!(u64).range(100..=30_000))]
        models_timeout_ms: Option<u64>,
    },
    /// Run one task through the loop with the role map applied
    Run {
        /// Task text
        #[arg(long)]
        task: Option<String>,
        /// Read the task text from a file (never a secret-looking or .ai/ state file, symlink included)
        #[arg(long)]
        file: Option<PathBuf>,
        /// Execution mode: code | web | chat | debug
        #[arg(long, default_value = "code")]
        mode: String,
        /// Step cap for this run (1..=1000)
        #[arg(long)]
        max_steps: Option<u32>,
        /// Wall-clock deadline in milliseconds (1000..=3600000)
        #[arg(long)]
        run_timeout_ms: Option<u64>,
        /// Spend cap in micro-dollars (0 = no cap)
        #[arg(long)]
        max_cost_micros: Option<u64>,
        /// Per-call output cap in tokens for every model call in this
        /// run (1..=131072): wins over the role map's per-role value,
        /// which wins over the 16384 default. A reasoning model that
        /// burns its budget on thinking truncates its JSON reply, so
        /// raise this for reasoning models; a model that stops early
        /// spends nothing extra.
        #[arg(long)]
        max_tokens: Option<u32>,
        /// Per-call completion timeout in milliseconds for every model
        /// call in this run (10000..=600000): wins over the role map's
        /// per-role value, which wins over the 180000 default. A hung
        /// call is aborted at this bound and the fallback chain tried;
        /// near the run deadline each attempt is clamped to the time
        /// left minus a 5 s finalization reserve.
        #[arg(long)]
        call_timeout_ms: Option<u64>,
        /// Deterministic offline no-op smoke run (does NOT implement the task); never calls the Router
        #[arg(long)]
        offline_mock: bool,
        /// Ephemeral per-role override for this run only, `role=model`
        /// (repeatable; effort-only overrides are not supported here —
        /// set effort in the role map)
        #[arg(long)]
        role_model: Vec<String>,
        /// Stream run events as JSONL on stdout while the run executes
        #[arg(long)]
        stream_jsonl: bool,
        /// Caller-supplied run id: 1..=80 letters, digits, `-` or `_` (refused when invalid or already exists)
        #[arg(long)]
        run_id: Option<String>,
        /// Preview only: show what the run WOULD do (roles, models,
        /// cost estimate, files) without executing anything, writing
        /// anything, or calling any model. Exit 0 when the run would
        /// proceed, 3 when the preview refuses it, 1 on hard errors.
        #[arg(long)]
        dry_run: bool,
        /// Router bearer token for THIS run only (sent as
        /// `Authorization: Bearer`). Overrides the environment-discovered
        /// auth; never written to disk, logs, or the registry. Prefer
        /// `VIBE_ROUTER_TOKEN` on shared machines (a flag is visible in
        /// the process list).
        #[arg(long)]
        router_token: Option<String>,
        /// Router API key for THIS run only (sent as `X-API-Key`).
        /// Same handling as --router-token; prefer `VIBE_ROUTER_API_KEY`
        /// on shared machines.
        #[arg(long)]
        router_api_key: Option<String>,
        /// How long to wait (ms, 0..=3600000) for the workspace run lock
        /// when another agent run is active, before refusing with
        /// `workspace_busy`. Default 0: refuse at once.
        #[arg(long)]
        wait_ms: Option<u64>,
        /// Emit machine-readable JSON (errors as JSON too); the result
        /// document is bounded by default to 8192 pretty-printed bytes
        /// with any omission counted in document_omitted (ADR-633)
        #[arg(long)]
        json: bool,
        /// Print the exact result unbounded: the JSON
        /// document with --json, the human summary without
        /// (default bounds either to 8192 bytes with any
        /// omission counted; ADR-633/635; refuses beside
        /// --dry-run)
        #[arg(long)]
        full: bool,
    },
    /// Create a plan: an ordered list of steps for an external Boss to
    /// drive one by one (`plan-run` executes them; steps for an
    /// external role pause the plan as needs-caller)
    PlanCreate {
        /// Plan file: JSON `{"steps": [{"role": "code", "task": "..."}]}` (never a secret-looking or .ai/ state file, symlink included)
        #[arg(long)]
        file: Option<PathBuf>,
        /// Inline plan steps as a JSON array (alternative to --file)
        #[arg(long)]
        steps: Option<String>,
        /// Emit machine-readable JSON (errors as JSON too); the
        /// plan record is bounded by default to 8192 bytes on
        /// either surface with any omission counted (ADR-637)
        #[arg(long)]
        json: bool,
        /// Print the exact plan record unbounded (default
        /// bounds it to 8192 bytes with any omission counted;
        /// ADR-637)
        #[arg(long)]
        full: bool,
    },
    /// Preview a plan's steps without creating or executing anything:
    /// per-step dry-run previews (external steps preview as needs-caller)
    PlanPreview {
        /// Plan file: JSON `{"steps": [{"role": "code", "task": "..."}]}` (never a secret-looking or .ai/ state file, symlink included)
        #[arg(long)]
        file: Option<PathBuf>,
        /// Inline plan steps as a JSON array (alternative to --file)
        #[arg(long)]
        steps: Option<String>,
        /// Step cap for each model step preview (1..=1000)
        #[arg(long)]
        max_steps: Option<u32>,
        /// Wall-clock deadline in milliseconds for each model step preview
        /// (1000..=3600000)
        #[arg(long)]
        run_timeout_ms: Option<u64>,
        /// Spend cap in micro-dollars for each model step preview
        /// (0 = no cap)
        #[arg(long)]
        max_cost_micros: Option<u64>,
        /// Per-call output cap in tokens for each model step preview
        /// (1..=131072; same precedence as `run --max-tokens`)
        #[arg(long)]
        max_tokens: Option<u32>,
        /// Per-call completion timeout in milliseconds for each model
        /// step preview (10000..=600000; same precedence as
        /// `run --call-timeout-ms`)
        #[arg(long)]
        call_timeout_ms: Option<u64>,
        /// Deterministic offline no-op smoke preview (does NOT implement the task);
        /// never calls the Router
        #[arg(long)]
        offline_mock: bool,
        /// Ephemeral per-role override for the previews, `role=model`
        /// (repeatable)
        #[arg(long)]
        role_model: Vec<String>,
        /// Router bearer token for the previews only (same handling as
        /// `run --router-token`)
        #[arg(long)]
        router_token: Option<String>,
        /// Router API key for the previews only (same handling as
        /// `run --router-api-key`)
        #[arg(long)]
        router_api_key: Option<String>,
        /// How long to wait (ms, 0..=3600000) for the workspace run lock
        /// (a preview never takes it, so a stated wait above 0 refuses)
        #[arg(long)]
        wait_ms: Option<u64>,
        /// Emit machine-readable JSON (errors as JSON too); the
        /// preview is bounded by default to 8192 bytes on
        /// either surface with any omission counted (ADR-637)
        #[arg(long)]
        json: bool,
        /// Print the exact preview unbounded (default bounds
        /// it to 8192 bytes with any omission counted;
        /// ADR-637)
        #[arg(long)]
        full: bool,
    },
    /// Run a plan step by step (each model step is its own run)
    PlanRun {
        /// Plan id (plan-...)
        plan_id: String,
        /// Execute exactly one step, then pause (the plan stays open)
        #[arg(long)]
        only_next: bool,
        /// Stream plan events as JSONL on stdout while the plan executes
        #[arg(long)]
        stream_jsonl: bool,
        /// Step cap for each model step (1..=1000)
        #[arg(long)]
        max_steps: Option<u32>,
        /// Wall-clock deadline in milliseconds for each model step
        /// (1000..=3600000)
        #[arg(long)]
        run_timeout_ms: Option<u64>,
        /// Spend cap in micro-dollars for each model step (0 = no cap)
        #[arg(long)]
        max_cost_micros: Option<u64>,
        /// Per-call output cap in tokens for each model step
        /// (1..=131072; same precedence as `run --max-tokens`)
        #[arg(long)]
        max_tokens: Option<u32>,
        /// Per-call completion timeout in milliseconds for each model
        /// step (10000..=600000; same precedence as
        /// `run --call-timeout-ms`)
        #[arg(long)]
        call_timeout_ms: Option<u64>,
        /// Deterministic offline no-op smoke steps (do NOT implement the task); never calls
        /// the Router
        #[arg(long)]
        offline_mock: bool,
        /// Ephemeral per-role override for this plan's model steps,
        /// `role=model` (repeatable)
        #[arg(long)]
        role_model: Vec<String>,
        /// Router bearer token for THIS plan's model steps only (same
        /// handling as `run --router-token`)
        #[arg(long)]
        router_token: Option<String>,
        /// Router API key for THIS plan's model steps only (same handling
        /// as `run --router-api-key`)
        #[arg(long)]
        router_api_key: Option<String>,
        /// How long to wait (ms, 0..=3600000) for the workspace run lock
        /// when another agent run is active, before a model step refuses
        /// with `workspace_busy`. Default 0: refuse at once.
        #[arg(long)]
        wait_ms: Option<u64>,
        /// Emit machine-readable JSON (errors as JSON too); the
        /// plan result is bounded by default to 8192 bytes on
        /// either surface with any omission counted (ADR-637)
        #[arg(long)]
        json: bool,
        /// Print the exact plan result unbounded (default
        /// bounds it to 8192 bytes with any omission counted;
        /// ADR-637)
        #[arg(long)]
        full: bool,
    },
    /// Submit the caller's outcome for a plan's needs-caller step
    PlanStep {
        /// Plan id (plan-...)
        plan_id: String,
        /// Outcome status: ok (the caller performed the step) or failed
        #[arg(long, default_value = "ok")]
        status: String,
        /// One line saying what the caller did
        #[arg(long)]
        summary: Option<String>,
        /// Files the caller touched, comma-separated
        #[arg(long)]
        files_touched: Option<String>,
        /// What the step cost the caller, in micro-dollars, when known
        #[arg(long)]
        cost_micros: Option<u64>,
        /// Emit machine-readable JSON (errors as JSON too); the
        /// plan result is bounded by default to 8192 bytes on
        /// either surface with any omission counted (ADR-637)
        #[arg(long)]
        json: bool,
        /// Print the exact plan result unbounded (default
        /// bounds it to 8192 bytes with any omission counted;
        /// ADR-637)
        #[arg(long)]
        full: bool,
    },
    /// Show one plan's state and per-step results (bounded
    /// by default to 8192 bytes on either surface with any
    /// omission counted; ADR-637)
    PlanStatus {
        /// Plan id (plan-...)
        plan_id: String,
        /// Emit machine-readable JSON
        #[arg(long)]
        json: bool,
        /// Print the exact plan record unbounded (default
        /// bounds it to 8192 bytes with any omission counted;
        /// ADR-637)
        #[arg(long)]
        full: bool,
    },
    /// Cancel a plan (remaining steps become skipped;
    /// record bounded by default to 8192 bytes on either
    /// surface with any omission counted; ADR-637)
    PlanCancel {
        /// Plan id (plan-...)
        plan_id: String,
        /// Why the plan is being cancelled
        #[arg(long, default_value = "cancelled by the caller")]
        reason: String,
        /// Emit machine-readable JSON
        #[arg(long)]
        json: bool,
        /// Print the exact plan record unbounded (default
        /// bounds it to 8192 bytes with any omission counted;
        /// ADR-637)
        #[arg(long)]
        full: bool,
    },
    /// List known runs (id, status, steps, cost; bounded by
    /// default to 8192 bytes keeping the newest runs, any
    /// omission counted; ADR-632)
    Runs {
        /// Subcommand: `summary <run-id>` shows one run's compact digest
        #[command(subcommand)]
        action: Option<RunsCommand>,
        /// Only list failed runs in this deterministic failure
        /// category (ADR-157): transport | envelope | protocol |
        /// stagnation_identical | gate_pressure | gate_failure |
        /// scope | slice_coverage | budget | review_reject |
        /// criterion_unmet | cancelled | unclassified
        #[arg(long)]
        failure_category: Option<String>,
        /// Emit machine-readable JSON
        #[arg(long)]
        json: bool,
        /// Emit the exact runs list unbounded (default bounds
        /// it to 8192 bytes keeping the newest runs, any
        /// omission counted in document_omitted / the human
        /// omission line; ADR-632; list only, refuses beside
        /// a subcommand)
        #[arg(long)]
        full: bool,
    },
    /// Show one run's state, current step, cost, elapsed, and models used
    /// (bounded by default to 8192 bytes on both surfaces
    /// with any omission counted; ADR-631/636)
    Status {
        /// Run id (run-...)
        run_id: String,
        /// Emit machine-readable JSON
        #[arg(long)]
        json: bool,
        /// Emit the exact status unbounded (default bounds
        /// either surface to 8192 bytes with any omission
        /// counted; ADR-631/636)
        #[arg(long)]
        full: bool,
    },
    /// Replay one run's event log (bounded by default to
    /// the newest events fitting 8192 pretty-printed
    /// bytes, omission counted; ADR-630)
    Logs {
        /// Run id (run-...)
        run_id: String,
        /// Only the last N events, exactly, unbounded
        #[arg(long)]
        tail: Option<usize>,
        /// Emit machine-readable JSON (a bare event array
        /// for a complete clean log, or an object stating
        /// malformed_lines_skipped and/or the bounded-tail
        /// omission counts)
        #[arg(long)]
        json: bool,
    },
    /// Resume a run from its last checkpoint
    Resume {
        /// Run id (run-...)
        run_id: String,
        /// Step cap for the resumed segment (1..=1000)
        #[arg(long)]
        max_steps: Option<u32>,
        /// Wall-clock deadline in milliseconds (1000..=3600000)
        #[arg(long)]
        run_timeout_ms: Option<u64>,
        /// Spend cap in micro-dollars (0 = no cap)
        #[arg(long)]
        max_cost_micros: Option<u64>,
        /// Per-call output cap in tokens for the resumed segment
        /// (1..=131072; same precedence as `run --max-tokens`)
        #[arg(long)]
        max_tokens: Option<u32>,
        /// Per-call completion timeout in milliseconds for the resumed
        /// segment (10000..=600000; same precedence as
        /// `run --call-timeout-ms`)
        #[arg(long)]
        call_timeout_ms: Option<u64>,
        /// Stream run events as JSONL on stdout while the run executes
        #[arg(long)]
        stream_jsonl: bool,
        /// Router bearer token for THIS resume only (same handling as
        /// `run --router-token`)
        #[arg(long)]
        router_token: Option<String>,
        /// Router API key for THIS resume only (same handling as
        /// `run --router-api-key`)
        #[arg(long)]
        router_api_key: Option<String>,
        /// How long to wait (ms, 0..=3600000) for the workspace run lock
        /// when another agent run is active, before refusing with
        /// `workspace_busy`. Default 0: refuse at once.
        #[arg(long)]
        wait_ms: Option<u64>,
        /// Automatically resume again (0..=3 extra attempts) when the
        /// resume ends on a retryable failure — transport/timeout/5xx/
        /// null-content (ADR-038). Default 0: a plain resume, no retry.
        #[arg(long, value_parser = clap::value_parser!(u8).range(0..=3), default_value_t = 0)]
        auto_resume: u8,
        /// Emit machine-readable JSON (errors as JSON too); the result
        /// document is bounded by default to 8192 pretty-printed bytes
        /// with any omission counted in document_omitted (ADR-633)
        #[arg(long)]
        json: bool,
        /// Print the exact result unbounded: the JSON
        /// document with --json, the human summary without
        /// (default bounds either to 8192 bytes with any
        /// omission counted; ADR-633/635)
        #[arg(long)]
        full: bool,
    },
    /// Cancel a running run by id
    Cancel {
        /// Run id (run-...)
        run_id: String,
        /// Emit machine-readable JSON
        #[arg(long)]
        json: bool,
    },
    /// Queue a follow-up or clarification answer for a running run;
    /// it is applied once at the next step boundary (ADR-619)
    Steer {
        /// Run id (run-...)
        run_id: String,
        /// follow_up | clarification
        #[arg(long, default_value = "follow_up")]
        kind: String,
        /// Bounded operator message (1..=4096 bytes)
        #[arg(long)]
        message: String,
        /// Caller idempotency id; retrying the same id and message
        /// returns the original sequence and queues nothing twice
        #[arg(long)]
        message_id: Option<String>,
        /// Emit machine-readable JSON
        #[arg(long)]
        json: bool,
    },
    /// Pre-flight check for the agent surface (role map, models, caps, Router)
    Doctor {
        /// Also prove each mapped role's primary and first fallback
        /// model actually answer: one tiny completion ("Reply with
        /// OK") per model, sequential, external roles skipped
        /// (ADR-063). Plain doctor makes no completion calls. Exit is
        /// nonzero when any role's primary and fallback both fail.
        #[arg(long)]
        probe: bool,
        /// Per-call probe timeout in milliseconds (100..=300000,
        /// default 30000); only valid together with --probe
        #[arg(long, requires = "probe", value_parser = clap::value_parser!(u64).range(100..=300_000))]
        probe_timeout_ms: Option<u64>,
        /// Timeout in milliseconds for the plain checks'
        /// GET /v1/models fetch (100..=30000, default 900; wins over
        /// VIBE_ROUTER_MODELS_TIMEOUT_MS). Raise it for a slow or
        /// non-local Router. Does not bound --probe completions
        /// (that is --probe-timeout-ms).
        #[arg(long, value_parser = clap::value_parser!(u64).range(100..=30_000))]
        models_timeout_ms: Option<u64>,
        /// Add the detected Vibe Local node as a provider (ADR-113):
        /// records the accept in `.ai/local_node.json`, then reports.
        /// Fails closed when no node is detected. Plain doctor only
        /// ever offers — it never adds a provider silently.
        #[arg(long, conflicts_with_all = ["decline_local", "reset_local_offer"])]
        accept_local: bool,
        /// Decline the Vibe Local offer and remember it (ADR-113):
        /// detection stays quiet until `--reset-local-offer`.
        #[arg(long, conflicts_with_all = ["accept_local", "reset_local_offer"])]
        decline_local: bool,
        /// Forget the recorded local-node answer (ADR-113): the next
        /// detected node is offered again.
        #[arg(long, conflicts_with_all = ["accept_local", "decline_local"])]
        reset_local_offer: bool,
        /// Emit machine-readable JSON
        #[arg(long)]
        json: bool,
    },
    /// Run the harness eval (ADR-075): fixed fixtures with
    /// deterministic checks through the real engine, reporting pass
    /// rate, steps, model calls, prompt bytes, and stop reasons.
    /// Exit is nonzero when any attempt fails its check.
    Eval {
        /// Fixtures directory (one subdirectory per fixture; never a secret-looking or .ai/ directory)
        #[arg(long, default_value = "eval/fixtures")]
        fixtures: PathBuf,
        /// Attempts per fixture
        #[arg(long, default_value_t = 1, value_parser = clap::value_parser!(u32).range(1..=100))]
        repeat: u32,
        /// Only run these fixtures (comma list of fixture names)
        #[arg(long)]
        only: Option<String>,
        /// Role map file (agent_roles.json shape; never a
        /// secret-looking or .ai/ state file, symlink included);
        /// defaults to the workspace `.ai/agent_roles.json`,
        /// else built-in defaults
        #[arg(long)]
        roles: Option<PathBuf>,
        /// Offline scripted replies: a JSON array of model reply
        /// contents served by a local fake Router, in order, fresh
        /// per attempt. No network, no real model; verifies the
        /// runner itself. Never a secret-looking or .ai/ state
        /// file, symlink included.
        #[arg(long)]
        offline_script: Option<PathBuf>,
        /// Keep attempt workspaces on disk for inspection
        #[arg(long)]
        keep_workspaces: bool,
        /// Also write the full JSON report to this file (a previous eval report rewrites in place; any other existing file, a secret path, and a path inside .ai/ refuse before any attempt runs)
        #[arg(long)]
        out: Option<PathBuf>,
        /// Emit machine-readable JSON
        #[arg(long)]
        json: bool,
    },
    /// Recommend models for one role from the live Router pool
    Recommend {
        /// Planner role: boss | code | debug | judge | agent | chat | finder
        role: String,
        /// How many recommendations to show (1..=500, default 5)
        #[arg(long, default_value_t = 5)]
        top: usize,
        /// Emit machine-readable JSON
        #[arg(long)]
        json: bool,
    },
    /// Cheap exploration (ADR-490): a byte-budgeted module
    /// map plus hub symbols, without reading file contents,
    /// before orienting on a task. Read-only; writes
    /// nothing. Switch on the document's next_action:
    /// orient | light_entry | raise_budget | inspect.
    Explore {
        /// Explicit byte budget for the summary rows
        /// (256..=65536); refused outside the range, never
        /// defaulted or clamped
        #[arg(long)]
        budget_bytes: usize,
        /// Emit machine-readable JSON (the exploration
        /// document: modules, hubs, omissions, next_action)
        #[arg(long)]
        json: bool,
    },
    /// Boss orientation (ADR-422): reveal the ranked
    /// file/symbol map for a task in receipted chunks inside
    /// an explicit total byte budget, before cutting a slice.
    /// Read-only; writes nothing. Step 0 states only --query
    /// and --budget-bytes; to expand, pass the previous
    /// document's seen_ids as repeated --seen-id, its receipt
    /// cumulative_bytes as --spent-bytes, and --step one higher.
    /// Switch on the document's next_action:
    /// expand | cut_slice | budget_exhausted.
    Orient {
        /// Task or question to orient on (non-empty, at most
        /// 4096 bytes; naming a symbol seeds its ranking)
        #[arg(long)]
        query: String,
        /// Explicit total byte budget for the whole
        /// orientation (256..=1048576); cumulative spend
        /// across steps never exceeds it
        #[arg(long)]
        budget_bytes: usize,
        /// Per-step chunk bound (256..=65536, no larger than
        /// --budget-bytes; default the smaller of
        /// --budget-bytes and 8192)
        #[arg(long)]
        step_bytes: Option<usize>,
        /// Expansion step (0..=1000, default 0)
        #[arg(long, default_value_t = 0)]
        step: usize,
        /// Previous receipt cumulative_bytes (default 0);
        /// a stated spend below the seen entries' own
        /// reveal cost refuses as an incoherent receipt
        /// instead of revealing past the budget (ADR-435)
        #[arg(long, default_value_t = 0)]
        spent_bytes: usize,
        /// Entry id already revealed (repeatable; pass the
        /// previous document's seen_ids verbatim)
        #[arg(long = "seen-id")]
        seen_ids: Vec<String>,
        /// File already read elsewhere to exclude whole
        /// (repeatable; each must bind to a scanned file)
        #[arg(long = "seen-file")]
        seen_files: Vec<PathBuf>,
        /// Emit machine-readable JSON (the orientation
        /// document: entries, separated exact/ambiguous
        /// edges, receipt, next_action)
        #[arg(long)]
        json: bool,
    },
    /// Prior-art gate (ADR-425): before implementing an idea
    /// or wave, search the archive (experience, decisions,
    /// changelog, known bugs, incidents) for what was already
    /// tried. Read-only; switch on next_action:
    /// read_precedent | proceed | seed_archive |
    /// search_truncated_sources (a source past the
    /// per-source document cap states itself in
    /// sources_truncated, and a no-match searched prefix
    /// never certifies proceed, ADR-441). A stated
    /// decisions, changelog, or known-bugs record inside
    /// `.ai/` under a case-variant, hyphen, or backup name,
    /// or a known-bugs record at the root, refuses by name
    /// instead of reading as an absent source (ADR-432),
    /// and a recorded incident store that cannot state
    /// itself coherently refuses by name instead of
    /// precedent read from dropped stated lines
    /// (ADR-434).
    PriorArt {
        /// The idea or wave to check (non-empty, at most 4096
        /// bytes; name its own words)
        #[arg(long)]
        query: String,
        /// Emit machine-readable JSON (the prior-art document:
        /// status, ranked matches, sources, next_action)
        #[arg(long)]
        json: bool,
    },
    /// Incident knowledge base (ADR-427): record one failure
    /// with symptom, root cause, verified fix, and regression
    /// guard, searchable through prior-art so the same bug is
    /// never debugged twice. A duplicate signature
    /// refuses, and a recorded store that cannot state
    /// itself coherently (duplicate signature or field,
    /// a stated line no reader binds, an impossible
    /// date) refuses by name on load, list, record, and
    /// prior-art instead of dropping stated lines
    /// (ADR-434).
    IncidentRecord {
        /// Stable short name, unique in the store
        #[arg(long)]
        signature: String,
        /// What was observed
        #[arg(long)]
        symptom: String,
        /// Why it happened, diagnosed
        #[arg(long)]
        root_cause: String,
        /// The fix that was verified
        #[arg(long)]
        verified_fix: String,
        /// The test or check that keeps it from returning
        #[arg(long)]
        regression_guard: String,
        /// Emit machine-readable JSON
        #[arg(long)]
        json: bool,
    },
    /// List recorded incidents (ADR-427), newest first.
    IncidentList {
        /// Emit machine-readable JSON
        #[arg(long)]
        json: bool,
    },
    /// Archive-as-baseline (ADR-429): fingerprint the archive
    /// plus environment; a canary is owed only on drift.
    /// --record writes the baseline; without it, read-only.
    /// A stated baseline at the root or under an underscore
    /// or backup name refuses by name (ADR-431), as does a
    /// stated archive source that cannot bind (ADR-432),
    /// and a recorded baseline that cannot state itself
    /// coherently refuses instead of certifying no drift
    /// (ADR-433), as does an incident store or lesson
    /// file that cannot state itself coherently instead
    /// of recording or certifying no drift (ADR-440).
    ArchiveBaseline {
        /// Record the current archive as the baseline
        #[arg(long)]
        record: bool,
        /// Emit machine-readable JSON
        #[arg(long)]
        json: bool,
    },
}

/// One Boss orientation document for `root` (ADR-422),
/// shared by the agent command and the human CLI `orient` so
/// the two surfaces cannot drift. Read-only: the scan writes
/// nothing and the receipt rides in the document.
pub fn orient_doc(root: &Path, request: &OrientRequest) -> Result<OrientDoc, String> {
    RepoMap::scan(root).orient(request)
}

/// One cheap exploration document for `root` (ADR-490),
/// shared by the agent command and the human CLI `explore`
/// so the two surfaces cannot drift. Read-only.
pub fn explore_doc(root: &Path, budget_bytes: usize) -> Result<ExploreDoc, String> {
    RepoMap::scan(root).explore(budget_bytes)
}

/// Print one exploration document in the asked shape.
pub fn print_explore_doc(doc: &ExploreDoc, json: bool) {
    if json {
        println!("{}", serde_json::to_string_pretty(doc).unwrap_or_default());
    } else {
        print!("{}", render_explore_text(doc));
    }
}

/// Print one archive-baseline document (ADR-429).
pub fn print_archive_baseline_doc(doc: &va_harness::prior_art::ArchiveBaselineDoc, json: bool) {
    if json {
        println!("{}", serde_json::to_string_pretty(doc).unwrap_or_default());
    } else {
        print!(
            "{}",
            va_harness::prior_art::render_archive_baseline_text(doc)
        );
    }
}

/// Print one incident document in the asked shape (ADR-427).
pub fn print_incident_doc(doc: &va_harness::incident::IncidentDoc, json: bool) {
    if json {
        println!("{}", serde_json::to_string_pretty(doc).unwrap_or_default());
    } else {
        print!("{}", va_harness::incident::render_incident_text(doc));
    }
}

/// Print one prior-art document in the asked shape
/// (ADR-425), shared by the agent command and the human CLI.
pub fn print_prior_art_doc(doc: &va_harness::prior_art::PriorArtDoc, json: bool) {
    if json {
        println!("{}", serde_json::to_string_pretty(doc).unwrap_or_default());
    } else {
        print!("{}", va_harness::prior_art::render_prior_art_text(doc));
    }
}

/// Print one orientation document in the asked shape: the
/// JSON document, or the human rendering of the same facts.
pub fn print_orient_doc(doc: &OrientDoc, json: bool) {
    if json {
        println!("{}", serde_json::to_string_pretty(doc).unwrap_or_default());
    } else {
        print!("{}", render_orient_text(doc));
    }
}

/// ADR-349: a relative path argument beside a stated
/// `--root` resolves under that root, never the cwd (the
/// shared va-core rule the human CLI applies, so the two
/// binaries cannot drift).
fn resolve_stated(stated_root: Option<&Path>, path: &Path) -> PathBuf {
    va_core::state::resolve_under_stated_root(stated_root, path)
}

fn resolve_stated_opt(stated_root: Option<&Path>, path: Option<&Path>) -> Option<PathBuf> {
    path.map(|p| resolve_stated(stated_root, p))
}

/// Fixtures dir resolution for `agent eval`: as given when it
/// exists (cwd-relative or absolute), else under the workspace
/// root when that exists, else as given so the error names the
/// path the operator actually asked for.
fn resolve_fixtures_dir(root: &Path, fixtures_dir: &Path) -> PathBuf {
    if fixtures_dir.exists() {
        return fixtures_dir.to_path_buf();
    }
    let under_root = root.join(fixtures_dir);
    if under_root.exists() {
        return under_root;
    }
    fixtures_dir.to_path_buf()
}

/// `agent eval` (ADR-075): load fixtures, resolve the role map,
/// run the eval, print the human summary or the JSON report, and
/// exit nonzero when any attempt failed its deterministic check —
/// so CI and baseline scripts can gate on it.
#[allow(clippy::too_many_arguments)]
fn run_eval_command(
    root: &Path,
    stated_root: Option<&Path>,
    fixtures_dir: &Path,
    repeat: u32,
    only: Option<&str>,
    roles_file: Option<&Path>,
    offline_script_file: Option<&Path>,
    keep_workspaces: bool,
    out: Option<&Path>,
    json: bool,
) -> ExitCode {
    // Cold-drive (wave 70): `eval` from outside the repo root
    // died with a bare "cannot read fixtures dir eval/fixtures"
    // — no fix, and the relative default ignored `--root`. A
    // fixtures path that does not exist relative to the cwd
    // but does under the workspace root resolves there; when
    // neither exists the error names the exact fix.
    // ADR-350: a stated --only naming no fixture filtered
    // to zero and died naming the fixtures dir; refuse the
    // empty flag itself, before loading anything.
    let only_names: Vec<String> = match only {
        Some(only) => match comma_list_entries("--only", only) {
            Ok(names) if names.is_empty() => {
                return agent_refuse_arguments(
                    "--only is empty; name at least one fixture, or drop --only to run all fixtures",
                    json,
                );
            }
            Ok(names) => names.into_iter().map(str::to_string).collect(),
            Err(e) => return agent_refuse_arguments(&e, json),
        },
        None => Vec::new(),
    };
    // ADR-349: beside a stated --root the fixtures bind to
    // that root even when a cwd copy exists; the cwd-first
    // fallback is only for the rootless invocation.
    let fixtures_dir = match stated_root {
        Some(_) => resolve_stated(stated_root, fixtures_dir),
        None => resolve_fixtures_dir(root, fixtures_dir),
    };
    let roles_file = resolve_stated_opt(stated_root, roles_file);
    let offline_script_file = resolve_stated_opt(stated_root, offline_script_file);
    let out = resolve_stated_opt(stated_root, out);
    // ADR-471: the stated report destination binds before
    // fixtures load or any attempt runs. `--out` used to
    // overwrite whatever file the caller named, first as
    // the per-attempt checkpoint and again as the final
    // report, a `.env` secret and a path inside `.ai/`
    // included, after the attempts had already burned; the
    // destination judgement ADR-470 shared for diagram
    // export never reached this writer. An existing file
    // rewrites only when it is a previous eval report,
    // checkpoint shape included; anything else at the path
    // is the caller's data.
    if let Some(out_path) = out.as_deref() {
        if let Some(error) = va_harness::operator_out_destination_error(
            root,
            out_path,
            "eval report",
            "eval-report.json",
        ) {
            return agent_refuse_arguments(&error, json);
        }
        if out_path.symlink_metadata().is_ok() {
            let previous_report =
                va_core::router::read_operator_text(out_path, va_core::router::SOURCE_MAX_BYTES)
                    .ok()
                    .and_then(|text| serde_json::from_str::<serde_json::Value>(&text).ok())
                    .is_some_and(|doc| {
                        doc.get("fixtures").is_some_and(|v| v.is_array())
                            && doc.get("fixture_count").is_some_and(|v| v.is_u64())
                            && doc.get("run_count").is_some_and(|v| v.is_u64())
                            && doc.get("passes").is_some_and(|v| v.is_u64())
                            && doc.get("pass_rate").is_some_and(|v| v.is_number())
                    });
            if !previous_report {
                return agent_refuse_arguments(
                    &format!(
                        "--out {} already exists and is not an eval report; refusing to overwrite it, choose a new path for the eval report or remove the file first",
                        out_path.display()
                    ),
                    json,
                );
            }
        }
    }
    // ADR-474: stated eval inputs bind before fixtures load
    // or any attempt runs, like the --out destination above.
    for (input, what) in [
        (Some(fixtures_dir.as_path()), "fixtures directory"),
        (roles_file.as_deref(), "roles file"),
        (offline_script_file.as_deref(), "offline script"),
    ] {
        if let Some(input) = input {
            if let Some(error) = stated_input_file_error(root, input, what) {
                // The workspace default roles file lives in
                // .ai/ by design; naming it stated refuses,
                // and the remedy is dropping the flag.
                let error = if what == "roles file" && error.contains(".ai/") {
                    format!("{error}, or drop --roles to use the workspace default")
                } else {
                    error
                };
                return agent_refuse_arguments(&error, json);
            }
        }
    }
    let mut fixtures = match load_fixtures(&fixtures_dir) {
        Ok(fixtures) => fixtures,
        Err(e) => {
            return agent_error(
                &format!(
                    "{e}; fix: run from the repository root (where eval/fixtures lives) or pass --fixtures <path-to-fixtures-dir>"
                ),
                json,
            )
        }
    };
    if only.is_some() {
        let wanted: Vec<&str> = only_names.iter().map(String::as_str).collect();
        for name in &wanted {
            if !fixtures.iter().any(|f| f.name == *name) {
                return agent_refuse_arguments(
                    &format!(
                        "unknown fixture `{name}` under {} (have: {})",
                        fixtures_dir.display(),
                        fixtures
                            .iter()
                            .map(|f| f.name.as_str())
                            .collect::<Vec<_>>()
                            .join(", ")
                    ),
                    json,
                );
            }
        }
        fixtures.retain(|f| wanted.contains(&f.name.as_str()));
    }
    let roles = match roles_file.as_deref() {
        Some(path) => match va_core::router::read_operator_text(path, 1024 * 1024)
            .map_err(|e| format!("cannot read roles file {}: {e}", path.display()))
            .and_then(|text| parse_agent_roles(&text))
        {
            Ok(roles) => roles,
            Err(e) => return agent_error(&e, json),
        },
        None => match load_agent_roles(root) {
            Ok(roles) => roles.unwrap_or_default(),
            Err(e) => return agent_error(&e, json),
        },
    };
    let offline_script = match offline_script_file.as_deref() {
        Some(path) => {
            let parsed =
                va_core::router::read_operator_text(path, va_core::router::SOURCE_MAX_BYTES)
                    .map_err(|e| format!("cannot read offline script {}: {e}", path.display()))
                    .and_then(|text| {
                        serde_json::from_str::<Vec<String>>(&text).map_err(|e| {
                            format!(
                            "invalid offline script {} (want a JSON array of reply strings): {e}",
                            path.display()
                        )
                        })
                    });
            match parsed {
                Ok(script) => Some(script),
                Err(e) => return agent_error(&e, json),
            }
        }
        None => None,
    };
    let mut options = EvalOptions::new(roles);
    options.repeats = repeat;
    options.offline_script = offline_script;
    options.keep_workspaces = keep_workspaces;
    // ADR-158: --out doubles as the per-attempt checkpoint, so
    // a crash mid-eval keeps every finished attempt.
    options.checkpoint_path = out.clone();
    let report = match run_eval(&fixtures, &options) {
        Ok(report) => report,
        Err(e) => return agent_error(&e, json),
    };
    if let Some(path) = out.as_deref() {
        let text = serde_json::to_string_pretty(&report).unwrap_or_default();
        if let Err(e) = va_core::router::write_operator_text(path, &text) {
            return agent_error(
                &format!("cannot write eval report {}: {e}", path.display()),
                json,
            );
        }
    }
    if json {
        println!(
            "{}",
            serde_json::to_string_pretty(&report).unwrap_or_default()
        );
    } else {
        print!("{}", render_human(&report));
    }
    if report.passes == report.run_count {
        ExitCode::SUCCESS
    } else {
        ExitCode::from(1)
    }
}

/// Agent-facing surface (ADR-024). Every subcommand is scriptable:
/// `--json` prints a machine-readable document and errors as JSON too.
#[allow(clippy::too_many_lines)]
pub fn run_agent(
    root: &Path,
    stated_root: Option<&Path>,
    action: &AgentCommand,
    style: &Style,
) -> ExitCode {
    match action {
        AgentCommand::Roles { json } => {
            let loaded = match load_agent_roles(root) {
                Ok(r) => r,
                Err(e) => return agent_error(&e, *json),
            };
            let (roles, file_exists) = match loaded {
                Some(r) => (r, true),
                None => (AgentRoles::default(), false),
            };
            if *json {
                let mut doc = agent_roles_json(&roles);
                doc["file_exists"] = serde_json::json!(file_exists);
                println!("{}", serde_json::to_string_pretty(&doc).unwrap_or_default());
                return ExitCode::SUCCESS;
            }
            if !file_exists {
                println!("○ No .ai/agent_roles.json — defaults apply (no overrides).");
            }
            println!();
            println!(
                " {}🤖 AGENT ROLES{}  {}·  {}{}",
                style.bold,
                style.reset,
                style.dim,
                if file_exists {
                    ".ai/agent_roles.json"
                } else {
                    "defaults"
                },
                style.reset
            );
            println!();
            for (role, entry) in &roles.roles {
                let mut extras = String::new();
                if entry.is_external() {
                    extras.push_str(" · caller-supplied (no model call)");
                }
                if !entry.fallbacks.is_empty() {
                    extras.push_str(&format!(" · fallback: {}", entry.fallbacks.join(" → ")));
                }
                if let Some(cap) = entry.max_cost_micros {
                    extras.push_str(&format!(" · cap {cap} µ$"));
                }
                if let Some(n) = entry.max_tokens {
                    extras.push_str(&format!(" · max_tokens {n}"));
                }
                if let Some(n) = entry.call_timeout_ms {
                    extras.push_str(&format!(" · call_timeout_ms {n}"));
                }
                if let Some(tools) = entry.tools {
                    extras.push_str(&format!(" · tools {}", scope_label(tools)));
                }
                println!(
                    " {} {:<7} → {}{:<28}{} {}· {}{}{}",
                    role_icon(role),
                    role,
                    style.bold,
                    entry.model,
                    style.reset,
                    style.dim,
                    entry.effort.as_str(),
                    style.reset,
                    extras
                );
            }
            if roles.roles.is_empty() {
                println!(
                    " {}(no roles mapped — the allocator and Router decide){}",
                    style.dim, style.reset
                );
            }
            println!();
            println!(
                " {}limits:{} steps {} · cost cap {} µ$ · deadline {} ms · depth {} · transport retry budget {} ms",
                style.dim,
                style.reset,
                roles.limits.max_steps,
                roles.limits.max_cost_micros,
                roles.limits.run_timeout_ms,
                roles.limits.max_depth,
                roles.limits.transport_retry_budget_ms
            );
            if !roles.limits.gate_exclude_packages.is_empty() {
                println!(
                    " {}gate excludes:{} {} (untouched only; touching one expands the gate to the full workspace)",
                    style.dim,
                    style.reset,
                    roles.limits.gate_exclude_packages.join(", ")
                );
            }
            println!();
            ExitCode::SUCCESS
        }
        AgentCommand::RolesSet {
            role,
            model,
            external,
            fallbacks,
            effort,
            max_steps,
            max_cost_micros,
            run_timeout_ms,
            max_depth,
            transport_retry_budget_ms,
            gate_exclude_packages,
            role_cap_micros,
            max_tokens,
            call_timeout_ms,
            tools,
            json,
        } => {
            // ADR-343: a stated --role / --effort binds or
            // refuses. Beside a limit-only change both used to
            // drop silently (a bogus role, a bogus effort, and
            // a real effort nobody applied) while the file
            // saved at exit 0.
            if let Some(role_name) = role.as_deref() {
                if Role::parse(role_name).is_none() {
                    return agent_refuse_arguments(&unknown_role_message(role_name), *json);
                }
                let addresses_role = model.is_some()
                    || *external
                    || fallbacks.is_some()
                    || role_cap_micros.is_some()
                    || max_tokens.is_some()
                    || call_timeout_ms.is_some()
                    || tools.is_some();
                if !addresses_role {
                    return agent_refuse_arguments(
                        "--role would be ignored beside limit-only flags; pass --model / --external or a role-scoped flag (--fallbacks, --role-cap-micros, --max-tokens, --call-timeout-ms, --tools), or drop --role",
                        *json,
                    );
                }
            }
            if let Some(effort_text) = effort.as_deref() {
                if let Err(e) = effort_text.parse::<ReasoningEffort>() {
                    return agent_refuse_arguments(&e, *json);
                }
                if model.is_none() && !*external {
                    return agent_refuse_arguments(
                        "--effort applies only together with --model / --external and would be ignored here; pass --role with --model, or drop --effort",
                        *json,
                    );
                }
            }
            let mut roles = match load_agent_roles(root) {
                Ok(r) => r.unwrap_or_default(),
                Err(e) => return agent_error(&e, *json),
            };
            let mut changed = false;
            if *external && model.is_some() {
                return agent_refuse_arguments(
                    "--external and --model are mutually exclusive",
                    *json,
                );
            }
            // Only a model (or the external marker) assigns the role:
            // a bare --role with --fallbacks / --tools / --role-cap-micros
            // addresses the entry those flags then act on, and must not
            // demand a --model first.
            if model.is_some() || *external {
                let Some(role_name) = role.as_deref() else {
                    return agent_refuse_arguments(
                        "--role is required together with --model / --external",
                        *json,
                    );
                };
                let Some(parsed) = Role::parse(role_name) else {
                    return agent_refuse_arguments(&unknown_role_message(role_name), *json);
                };
                let wanted = match effort.as_deref() {
                    Some(s) => match s.parse::<ReasoningEffort>() {
                        Ok(e) => e,
                        Err(e) => return agent_refuse_arguments(&e, *json),
                    },
                    // Unspecified effort preserves the role's current one.
                    None => roles
                        .roles
                        .get(parsed.as_str())
                        .map(|e| e.effort)
                        .unwrap_or(ReasoningEffort::Auto),
                };
                if *external {
                    roles.set_role(parsed, va_core::agent_roles::EXTERNAL_MODEL, wanted);
                } else {
                    let Some(model_id) = model.as_deref() else {
                        return agent_refuse_arguments(
                            "--model is required together with --role",
                            *json,
                        );
                    };
                    roles.set_role(parsed, model_id.trim(), wanted);
                }
                changed = true;
            }
            if let Some(fallbacks) = fallbacks {
                let Some(role_name) = role.as_deref() else {
                    return agent_refuse_arguments(
                        "--role is required together with --fallbacks",
                        *json,
                    );
                };
                let Some(parsed) = Role::parse(role_name) else {
                    return agent_refuse_arguments(&unknown_role_message(role_name), *json);
                };
                let list = match parse_fallbacks_flag(fallbacks) {
                    Ok(l) => l,
                    Err(e) => return agent_refuse_arguments(&e, *json),
                };
                let Some(entry) = roles.roles.get_mut(parsed.as_str()) else {
                    return agent_error(
                        &format!("role `{role_name}` has no model yet — pass --model too"),
                        *json,
                    );
                };
                if entry.is_external() {
                    return agent_error(
                        &format!("role `{role_name}` is external and cannot have fallbacks"),
                        *json,
                    );
                }
                entry.fallbacks = list;
                changed = true;
            }
            if let Some(n) = max_steps {
                roles.limits.max_steps = *n;
                changed = true;
            }
            if let Some(n) = max_cost_micros {
                roles.limits.max_cost_micros = *n;
                changed = true;
            }
            if let Some(n) = run_timeout_ms {
                roles.limits.run_timeout_ms = *n;
                changed = true;
            }
            if let Some(n) = max_depth {
                roles.limits.max_depth = *n;
                changed = true;
            }
            if let Some(n) = transport_retry_budget_ms {
                // Range enforced fail-closed by the strict
                // round-trip parse below (ADR-091/151).
                roles.limits.transport_retry_budget_ms = *n;
                changed = true;
            }
            if let Some(list) = gate_exclude_packages {
                // Names validated fail-closed by the strict
                // round-trip parse below (ADR-154).
                roles.limits.gate_exclude_packages = match parse_gate_exclude_flag(list) {
                    Ok(names) => names,
                    Err(e) => return agent_refuse_arguments(&e, *json),
                };
                changed = true;
            }
            if let Some(cap) = role_cap_micros {
                let Some(role_name) = role.as_deref() else {
                    return agent_refuse_arguments(
                        "--role is required together with --role-cap-micros",
                        *json,
                    );
                };
                let Some(parsed) = Role::parse(role_name) else {
                    return agent_refuse_arguments(&unknown_role_message(role_name), *json);
                };
                let Some(entry) = roles.roles.get_mut(parsed.as_str()) else {
                    return agent_error(
                        &format!("role `{role_name}` has no model yet — pass --model too"),
                        *json,
                    );
                };
                entry.max_cost_micros = Some(*cap);
                changed = true;
            }
            if let Some(n) = max_tokens {
                let Some(role_name) = role.as_deref() else {
                    return agent_refuse_arguments(
                        "--role is required together with --max-tokens",
                        *json,
                    );
                };
                let Some(parsed) = Role::parse(role_name) else {
                    return agent_refuse_arguments(&unknown_role_message(role_name), *json);
                };
                let Some(entry) = roles.roles.get_mut(parsed.as_str()) else {
                    return agent_error(
                        &format!("role `{role_name}` has no model yet — pass --model too"),
                        *json,
                    );
                };
                // The round-trip parse below validates the value
                // (1..=131072, fail-closed); storing it unchecked here
                // keeps this block parallel to --role-cap-micros.
                entry.max_tokens = Some(*n);
                changed = true;
            }
            if let Some(n) = call_timeout_ms {
                let Some(role_name) = role.as_deref() else {
                    return agent_refuse_arguments(
                        "--role is required together with --call-timeout-ms",
                        *json,
                    );
                };
                let Some(parsed) = Role::parse(role_name) else {
                    return agent_refuse_arguments(&unknown_role_message(role_name), *json);
                };
                let Some(entry) = roles.roles.get_mut(parsed.as_str()) else {
                    return agent_error(
                        &format!("role `{role_name}` has no model yet — pass --model too"),
                        *json,
                    );
                };
                // The round-trip parse below validates the value
                // (10000..=600000, fail-closed); storing it unchecked
                // here keeps this block parallel to --max-tokens.
                entry.call_timeout_ms = Some(*n);
                changed = true;
            }
            if let Some(tools) = tools {
                let Some(role_name) = role.as_deref() else {
                    return agent_refuse_arguments(
                        "--role is required together with --tools",
                        *json,
                    );
                };
                let Some(parsed) = Role::parse(role_name) else {
                    return agent_refuse_arguments(&unknown_role_message(role_name), *json);
                };
                let scope = match parse_tools_flag(tools) {
                    Ok(s) => s,
                    Err(e) => return agent_refuse_arguments(&e, *json),
                };
                let Some(entry) = roles.roles.get_mut(parsed.as_str()) else {
                    return agent_error(
                        &format!("role `{role_name}` has no model yet — pass --model too"),
                        *json,
                    );
                };
                entry.tools = Some(scope);
                changed = true;
            }
            if !changed {
                return agent_refuse_arguments(
                    "nothing to set: pass --role/--model or a limit flag",
                    *json,
                );
            }
            // Round-trip through the strict parser: the file that lands on
            // disk is guaranteed valid by construction.
            let checked = match parse_agent_roles(&serialize_agent_roles(&roles)) {
                Ok(r) => r,
                Err(e) => return agent_refuse_arguments(&e, *json),
            };
            if let Err(e) = save_agent_roles(root, &checked) {
                return agent_error(&e, *json);
            }
            if *json {
                let mut doc = agent_roles_json(&checked);
                doc["file_exists"] = serde_json::json!(true);
                println!("{}", serde_json::to_string_pretty(&doc).unwrap_or_default());
            } else {
                println!("✅ Saved .ai/agent_roles.json");
            }
            ExitCode::SUCCESS
        }
        AgentCommand::RolesValidate { json } => {
            let loaded = match load_agent_roles(root) {
                Ok(r) => r,
                Err(e) => return agent_error(&e, *json),
            };
            let Some(roles) = loaded else {
                if *json {
                    println!(
                        "{}",
                        serde_json::json!({
                            "file_exists": false,
                            "note": "no .ai/agent_roles.json; defaults apply, nothing to validate; Router not checked",
                            "router_reachable": null,
                            "results": [],
                        })
                    );
                } else {
                    println!("○ No .ai/agent_roles.json — defaults apply, nothing to validate.");
                }
                return ExitCode::SUCCESS;
            };
            if let Err(code) = resolved_router_endpoint(*json) {
                return code;
            }
            let models_timeout_ms = match resolved_models_timeout_ms(None, *json) {
                Ok(timeout_ms) => timeout_ms,
                Err(code) => return code,
            };
            match fetch_v1_models_detailed_default(models_timeout_ms) {
                Ok(advertised) => {
                    let results = validate_against_router(&roles, &advertised);
                    // ADR-113: local targets validate against the
                    // accepted catalogue, never the Router list.
                    let local_results = validate_local_targets(root, &roles);
                    let unknown = results
                        .iter()
                        .filter(|r| {
                            matches!(
                                r,
                                RoleValidation::UnknownModel { .. }
                                    | RoleValidation::UnknownFallback { .. }
                            )
                        })
                        .count()
                        + local_results.iter().filter(|r| !r.ok).count();
                    if *json {
                        let mut entries: Vec<serde_json::Value> = results
                            .iter()
                            .map(|v| match v {
                                RoleValidation::Ok { role, model } => serde_json::json!({"role": role, "model": model, "status": "ok"}),
                                RoleValidation::UnknownModel { role, model } => serde_json::json!({"role": role, "model": model, "status": "unknown", "reason": "not advertised by the Router"}),
                                RoleValidation::OkFallback { role, model } => serde_json::json!({"role": role, "model": model, "fallback": true, "status": "ok"}),
                                RoleValidation::UnknownFallback { role, model } => serde_json::json!({"role": role, "model": model, "fallback": true, "status": "unknown", "reason": "fallback not advertised by the Router"}),
                            })
                            .collect();
                        entries.extend(local_results.iter().map(|v| {
                            serde_json::json!({"role": v.role, "model": v.model, "fallback": v.fallback, "status": if v.ok { "local" } else { "unknown" }, "reason": v.reason})
                        }));
                        println!(
                            "{}",
                            serde_json::json!({
                                "file_exists": true,
                                "router_reachable": true,
                                "results": entries,
                            })
                        );
                    } else {
                        for v in &results {
                            match v {
                                RoleValidation::Ok { role, model } => {
                                    println!(
                                        " {}✓ {:<7} → {}{}",
                                        style.green, role, model, style.reset
                                    )
                                }
                                RoleValidation::UnknownModel { role, model } => println!(
                                    " {}✗ {:<7} → {} (not advertised by the Router){}",
                                    style.red, role, model, style.reset
                                ),
                                RoleValidation::OkFallback { role, model } => {
                                    println!(
                                        " {}✓ {:<7} ↪ {} (fallback){}",
                                        style.green, role, model, style.reset
                                    )
                                }
                                RoleValidation::UnknownFallback { role, model } => println!(
                                    " {}✗ {:<7} ↪ {} (fallback not advertised by the Router){}",
                                    style.red, role, model, style.reset
                                ),
                            }
                        }
                        for v in &local_results {
                            if v.ok {
                                println!(
                                    " {}✓ {:<7} → {} (local · {}){}",
                                    style.green, v.role, v.model, v.reason, style.reset
                                );
                            } else {
                                println!(
                                    " {}✗ {:<7} → {} ({}){}",
                                    style.red, v.role, v.model, v.reason, style.reset
                                );
                            }
                        }
                    }
                    if unknown > 0 {
                        ExitCode::from(1)
                    } else {
                        ExitCode::SUCCESS
                    }
                }
                Err(e) => {
                    if *json {
                        let entries: Vec<serde_json::Value> = roles
                            .roles
                            .iter()
                            .map(|(role, entry)| {
                                if entry.is_external() {
                                    serde_json::json!({"role": role, "model": entry.model, "status": "external", "reason": "caller-supplied; no Router validation needed"})
                                } else if entry.is_local() {
                                    // ADR-113: a local role does not
                                    // need the Router; judge it
                                    // against the local catalogue.
                                    let v = validate_local_targets(root, &roles)
                                        .into_iter()
                                        .find(|v| &v.role == role && !v.fallback);
                                    match v {
                                        Some(v) => serde_json::json!({"role": role, "model": entry.model, "status": if v.ok { "local" } else { "unknown" }, "reason": v.reason}),
                                        None => serde_json::json!({"role": role, "model": entry.model, "status": "unvalidated", "reason": "local target could not be validated"}),
                                    }
                                } else {
                                    serde_json::json!({"role": role, "model": entry.model, "status": "unvalidated", "reason": format!("Router unreachable: {e}")})
                                }
                            })
                            .collect();
                        println!(
                            "{}",
                            serde_json::json!({
                                "file_exists": true,
                                "router_reachable": false,
                                "results": entries,
                            })
                        );
                    } else {
                        println!(
                            " {}⚠ Router unreachable ({e}): {} role(s) unvalidated.{}",
                            style.yellow,
                            roles.roles.len(),
                            style.reset
                        );
                    }
                    ExitCode::SUCCESS
                }
            }
        }
        AgentCommand::Models {
            json,
            free_only,
            models_timeout_ms,
        } => {
            let endpoint = match resolved_router_endpoint(*json) {
                Ok(endpoint) => endpoint,
                Err(code) => return code,
            };
            let models_timeout_ms = match resolved_models_timeout_ms(*models_timeout_ms, *json) {
                Ok(timeout_ms) => timeout_ms,
                Err(code) => return code,
            };
            let advertised = match fetch_v1_models_detailed_default(models_timeout_ms) {
                Ok(m) => m,
                Err(e) => {
                    return agent_error_structured(&router_unreachable_error(&e.to_string()), *json)
                }
            };
            let (host, port) = (endpoint.host.clone(), endpoint.port);
            let mut entries: Vec<serde_json::Value> = Vec::new();
            for m in &advertised {
                let meta = metadata_for(m, &advertised);
                if *free_only && !meta.free {
                    continue;
                }
                entries.push(serde_json::to_value(&meta).unwrap_or_else(|_| {
                    serde_json::json!({
                        "id": m.id,
                        "effort_levels": m.effort_levels,
                        "members": m.members,
                        "free": meta.free,
                        "is_combo": meta.is_combo,
                    })
                }));
            }
            let total = entries.len();
            let free_count = entries
                .iter()
                .filter(|e| e["free"].as_bool() == Some(true))
                .count();
            if *json {
                println!(
                    "{}",
                    serde_json::json!({
                        "router": format!("{host}:{port}"),
                        // ADR-544: this lists the advertised
                        // catalogue; it claims no assignment
                        // verdict (doctor/up state that).
                        "source": "GET /v1/models catalogue (assignment not checked here; `vibe-assembly-agent doctor --json` states the assignment verdict)",
                        "total": total,
                        "free_count": free_count,
                        "models": entries,
                    })
                );
                return ExitCode::SUCCESS;
            }
            println!();
            println!(
                " {}🤖 ROUTER MODELS{}  {}·  {}:{}  {}({} free){}",
                style.bold, style.reset, style.dim, host, port, style.dim, free_count, style.reset
            );
            println!();
            for e in &entries {
                let id = e["id"].as_str().unwrap_or("?");
                let free = e["free"].as_bool().unwrap_or(false);
                let combo = e["is_combo"].as_bool().unwrap_or(false);
                println!(
                    " {} {}{}{}",
                    if free { "🆓" } else { "  " },
                    id,
                    if combo { "  (combo)" } else { "" },
                    if free { "  · free" } else { "" }
                );
            }
            println!();
            ExitCode::SUCCESS
        }
        AgentCommand::Run {
            task,
            file,
            mode,
            max_steps,
            run_timeout_ms,
            max_cost_micros,
            max_tokens,
            call_timeout_ms,
            offline_mock,
            role_model,
            stream_jsonl,
            run_id,
            dry_run,
            router_token,
            router_api_key,
            wait_ms,
            json,
            full,
        } => {
            // ADR-635: --full is the exact result on either
            // surface (JSON document with --json, human
            // summary without); beside a preview it would
            // drop silently, so it refuses there.
            if *full && *dry_run {
                return agent_refuse_arguments(
                    "`--full` would be ignored beside `--dry-run` (a preview returns no run result to bound); drop --full or drop --dry-run",
                    *json,
                );
            }
            // ADR-343: a preview streams no run events; the
            // combination used to drop --stream-jsonl and print
            // the preview document at exit 0.
            if *dry_run && *stream_jsonl {
                return agent_refuse_arguments(
                    "--stream-jsonl would be ignored beside --dry-run (a preview streams no run events); drop --stream-jsonl or drop --dry-run",
                    *json,
                );
            }
            // ADR-349: --file beside a stated --root reads
            // the root's task file, not the cwd decoy.
            let file = resolve_stated_opt(stated_root, file.as_deref());
            let task_text = match (task.as_deref(), file.as_deref()) {
                (Some(t), None) => t.to_string(),
                (None, Some(f)) => {
                    if let Some(error) = stated_input_file_error(root, f, "task file") {
                        return agent_refuse_arguments(&error, *json);
                    }
                    match va_core::router::read_operator_text(f, va_core::router::SOURCE_MAX_BYTES)
                    {
                        Ok(t) => t,
                        Err(e) => {
                            return agent_error(&format!("cannot read {}: {e}", f.display()), *json)
                        }
                    }
                }
                (Some(_), Some(_)) => {
                    return agent_refuse_arguments("pass exactly one of --task or --file", *json);
                }
                (None, None) => {
                    return agent_refuse_arguments("pass --task <text> or --file <path>", *json)
                }
            };
            let mode = match mode.parse::<ExecutionMode>() {
                Ok(m) => m,
                Err(e) => return agent_refuse_arguments(&e, *json),
            };
            let overrides = match parse_role_models(role_model) {
                Ok(o) => o,
                Err(e) => return agent_refuse_arguments(&e, *json),
            };
            let router_auth =
                match router_auth_from_flags(router_token, router_api_key, *offline_mock) {
                    Ok(auth) => auth,
                    Err(e) => return agent_refuse_arguments(&e, *json),
                };
            let req = AgentRunRequest {
                task: task_text,
                mode,
                role_overrides: overrides,
                max_steps: *max_steps,
                run_timeout_ms: *run_timeout_ms,
                max_cost_micros: *max_cost_micros,
                max_tokens: *max_tokens,
                call_timeout_ms: *call_timeout_ms,
                offline_mock: *offline_mock,
                effort: ReasoningEffort::Auto,
                run_id: run_id.clone(),
                router_auth,
                wait_ms: wait_ms.unwrap_or(0),
            };
            if *dry_run {
                return match preview_agent_run(root, &req) {
                    Ok(preview) => print_preview(&preview, *json),
                    Err(e) => agent_error_structured(&e, *json),
                };
            }
            let sink = stream_sink(*stream_jsonl);
            let result = run_agent_task_with_sink(root, req, sink);
            finish_run(&result, mode, *json, *stream_jsonl, *full, style)
        }
        AgentCommand::PlanCreate {
            file,
            steps,
            json,
            full,
        } => {
            let file = resolve_stated_opt(stated_root, file.as_deref());
            let steps = match read_plan_input(root, file.as_deref(), steps.as_deref(), *json) {
                Ok(s) => s,
                Err(code) => return code,
            };
            match create_plan(root, steps) {
                Ok(plan) => print_plan_record(&plan, *json, *full),
                Err(e) => agent_error_structured(&e, *json),
            }
        }
        AgentCommand::PlanPreview {
            file,
            steps,
            max_steps,
            run_timeout_ms,
            max_cost_micros,
            max_tokens,
            call_timeout_ms,
            offline_mock,
            role_model,
            router_token,
            router_api_key,
            wait_ms,
            json,
            full,
        } => {
            let file = resolve_stated_opt(stated_root, file.as_deref());
            let steps = match read_plan_input(root, file.as_deref(), steps.as_deref(), *json) {
                Ok(s) => s,
                Err(code) => return code,
            };
            let overrides = match parse_role_models(role_model) {
                Ok(o) => o,
                Err(e) => return agent_refuse_arguments(&e, *json),
            };
            let router_auth =
                match router_auth_from_flags(router_token, router_api_key, *offline_mock) {
                    Ok(auth) => auth,
                    Err(e) => return agent_refuse_arguments(&e, *json),
                };
            let base = AgentRunRequest {
                task: String::new(),
                mode: ExecutionMode::Code,
                role_overrides: overrides,
                max_steps: *max_steps,
                run_timeout_ms: *run_timeout_ms,
                max_cost_micros: *max_cost_micros,
                max_tokens: *max_tokens,
                call_timeout_ms: *call_timeout_ms,
                offline_mock: *offline_mock,
                effort: ReasoningEffort::Auto,
                run_id: None,
                router_auth,
                wait_ms: wait_ms.unwrap_or(0),
            };
            match preview_plan_steps(root, &steps, &base) {
                Ok(previews) => {
                    if *json {
                        let doc =
                            serde_json::json!({ "dry_run": true, "steps": previews });
                        let doc = if *full {
                            doc
                        } else {
                            bounded_plan_document(
                                doc,
                                "re-run vibe-assembly-agent plan-preview with the same --file/--steps and --json --full for the exact preview document",
                            )
                        };
                        println!(
                            "{}",
                            serde_json::to_string_pretty(&doc).unwrap_or_default()
                        );
                        ExitCode::SUCCESS
                    } else {
                        let any_refusal = previews.iter().any(|step| {
                            !step.needs_caller
                                && step
                                    .preview
                                    .as_ref()
                                    .is_some_and(|preview| !preview.would_run)
                        });
                        print!("{}", render_plan_preview_human(&previews, *full));
                        if any_refusal {
                            ExitCode::from(3)
                        } else {
                            ExitCode::SUCCESS
                        }
                    }
                }
                Err(e) => agent_error_structured(&e, *json),
            }
        }
        AgentCommand::PlanRun {
            plan_id,
            only_next,
            stream_jsonl,
            max_steps,
            run_timeout_ms,
            max_cost_micros,
            max_tokens,
            call_timeout_ms,
            offline_mock,
            role_model,
            router_token,
            router_api_key,
            wait_ms,
            json,
            full,
        } => {
            let overrides = match parse_role_models(role_model) {
                Ok(o) => o,
                Err(e) => return agent_refuse_arguments(&e, *json),
            };
            let router_auth =
                match router_auth_from_flags(router_token, router_api_key, *offline_mock) {
                    Ok(auth) => auth,
                    Err(e) => return agent_refuse_arguments(&e, *json),
                };
            let base = AgentRunRequest {
                task: String::new(),
                mode: ExecutionMode::Code,
                role_overrides: overrides,
                max_steps: *max_steps,
                run_timeout_ms: *run_timeout_ms,
                max_cost_micros: *max_cost_micros,
                max_tokens: *max_tokens,
                call_timeout_ms: *call_timeout_ms,
                offline_mock: *offline_mock,
                effort: ReasoningEffort::Auto,
                run_id: None,
                router_auth,
                wait_ms: wait_ms.unwrap_or(0),
            };
            let sink = stream_sink(*stream_jsonl);
            match run_plan(root, plan_id, &base, *only_next, sink) {
                Ok(result) => print_plan_result(&result, *json, *full),
                Err(e) => agent_error_structured(&e, *json),
            }
        }
        AgentCommand::PlanStep {
            plan_id,
            status,
            summary,
            files_touched,
            cost_micros,
            json,
            full,
        } => {
            // ADR-350: a stated empty summary or file list
            // falsifies the outcome record; refuse naming the
            // flag. The harness guard covers the MCP twin,
            // where an omitted list and an empty one differ.
            if summary.as_deref().is_some_and(|s| s.trim().is_empty()) {
                return agent_refuse_arguments(
                    "--summary is empty; state what the caller did, or drop --summary",
                    *json,
                );
            }
            let touched_files: Vec<String> = match files_touched.as_deref() {
                Some(csv) => match comma_list_entries("--files-touched", csv) {
                    Ok(files) if files.is_empty() => {
                        return agent_refuse_arguments(
                            "--files-touched is empty; list the files touched, or drop --files-touched",
                            *json,
                        );
                    }
                    Ok(files) => files.into_iter().map(str::to_string).collect(),
                    Err(e) => return agent_refuse_arguments(&e, *json),
                },
                None => Vec::new(),
            };
            let outcome = PlanStepOutcome {
                status: Some(status.clone()),
                summary: summary.clone(),
                files_touched: touched_files,
                cost_micros: *cost_micros,
            };
            match submit_plan_step_outcome(root, plan_id, outcome) {
                Ok(result) => print_plan_result(&result, *json, *full),
                Err(e) => agent_error_structured(&e, *json),
            }
        }
        AgentCommand::PlanStatus {
            plan_id,
            json,
            full,
        } => match load_plan(root, plan_id) {
            Ok(plan) => print_plan_record(&plan, *json, *full),
            Err(e) => agent_error_structured(&e, *json),
        },
        AgentCommand::PlanCancel {
            plan_id,
            reason,
            json,
            full,
        } => match cancel_plan(root, plan_id, reason) {
            Ok(plan) => print_plan_record(&plan, *json, *full),
            Err(e) => agent_error_structured(&e, *json),
        },
        AgentCommand::Runs {
            action,
            failure_category,
            json,
            full,
        } => {
            // ADR-632: --full binds only the runs list;
            // beside a subcommand it would drop silently
            // (summary carries its own --full), so it
            // refuses naming the choice.
            if *full && action.is_some() {
                let sub_json = match action {
                    Some(RunsCommand::Summary { json, .. })
                    | Some(RunsCommand::Diff { json, .. })
                    | Some(RunsCommand::Savings { json, .. }) => *json,
                    _ => false,
                };
                return agent_refuse_arguments(
                    "`--full` binds the runs list only and would be ignored beside `runs summary|show|diff|savings`; drop --full or drop the subcommand (`runs summary <run-id> --json --full` is the exact summary document, `runs savings --full` the exact savings meter)",
                    *json || sub_json,
                );
            }
            // ADR-343: the list filter binds only to the list;
            // beside summary/show/diff/savings it used to drop
            // silently, and an outer --json beside the prose
            // `show` story printed prose at exit 0.
            if failure_category.is_some() && action.is_some() {
                let sub_json = match action {
                    Some(RunsCommand::Summary { json, .. })
                    | Some(RunsCommand::Diff { json, .. })
                    | Some(RunsCommand::Savings { json, .. }) => *json,
                    _ => false,
                };
                return agent_refuse_arguments(
                    "--failure-category filters the runs list only and would be ignored beside `runs summary|show|diff|savings`; drop --failure-category or drop the subcommand",
                    *json || sub_json,
                );
            }
            if *json && matches!(action, Some(RunsCommand::Show { .. })) {
                return agent_refuse_arguments(
                    "`runs show` prints the human story and has no --json shape; use `runs summary <run-id> --json` for the machine-readable digest, or drop --json",
                    true,
                );
            }
            // ADR-157: a filter typo fails closed naming the
            // vocabulary — an empty list would read as "no such
            // failures", which is a different claim.
            let category_filter = match failure_category {
                Some(text) => match va_harness::failure::FailureCategory::parse(text) {
                    Some(category) => Some(category),
                    None => {
                        return agent_refuse_arguments(
                            &format!(
                                "unknown failure category `{text}` (want one of: {})",
                                va_harness::failure::FailureCategory::vocabulary()
                            ),
                            *json,
                        )
                    }
                },
                None => None,
            };
            if let Some(RunsCommand::Show { run_id }) = action {
                return match load_record(root, run_id) {
                    Ok(record) => match summarize_run(root, run_id) {
                        Ok(summary) => {
                            println!("{}", format_run_story(&record, &summary));
                            ExitCode::SUCCESS
                        }
                        Err(e) => agent_error_structured(&e, *json),
                    },
                    Err(e) => agent_error_structured(&e, *json),
                };
            }
            if let Some(RunsCommand::Diff {
                run_id,
                json: diff_json,
            }) = action
            {
                return match run_diff(root, run_id) {
                    Ok(result) => {
                        if *diff_json || *json {
                            println!(
                                "{}",
                                serde_json::to_string_pretty(&result).unwrap_or_default()
                            );
                        } else {
                            print!("{}", result.diff);
                            if !result.diff.is_empty() && !result.diff.ends_with('\n') {
                                println!();
                            }
                            for note in &result.notes {
                                eprintln!("# {note}");
                            }
                            if result.diff.is_empty() && result.notes.is_empty() {
                                eprintln!("# no changes recorded for this run");
                            }
                        }
                        ExitCode::SUCCESS
                    }
                    Err(e) => agent_error_structured(&e, *diff_json || *json),
                };
            }
            if let Some(RunsCommand::Summary {
                run_id,
                json: summary_json,
                boss,
                full,
            }) = action
            {
                // ADR-631: --boss and --full state opposite
                // budgets, and --full binds only the JSON
                // document; either beside the wrong surface
                // refuses instead of dropping silently.
                if *boss && *full {
                    return agent_refuse_arguments(
                        "`--boss` and `--full` state opposite budgets for `runs summary`; drop --boss for the exact digest or drop --full for the bounded Boss backfill",
                        *summary_json || *json,
                    );
                }
                if *full && !*summary_json && !*json {
                    return agent_refuse_arguments(
                        "`--full` binds the JSON summary document and would be ignored beside the human digest lines; add --json for the exact document or drop --full",
                        false,
                    );
                }
                return match summarize_run(root, run_id) {
                    Ok(summary) => {
                        if *boss {
                            println!(
                                "{}",
                                serde_json::to_string_pretty(&boss_backfill(&summary))
                                    .unwrap_or_default()
                            );
                        } else if *summary_json || *json {
                            // ADR-631: default JSON summary
                            // bounded, omission counted;
                            // --full exact and unbounded.
                            let doc =
                                serde_json::to_value(&summary).unwrap_or_default();
                            let doc = if *full {
                                doc
                            } else {
                                bounded_run_document(
                                    doc,
                                    &format!(
                                        "vibe-assembly-agent runs summary {run_id} --json --full returns the exact summary document"
                                    ),
                                )
                            };
                            println!(
                                "{}",
                                serde_json::to_string_pretty(&doc).unwrap_or_default()
                            );
                        } else {
                            for line in &summary.lines {
                                println!("{line}");
                            }
                        }
                        ExitCode::SUCCESS
                    }
                    Err(e) => agent_error_structured(&e, *summary_json || *json),
                };
            }
            if let Some(RunsCommand::Savings {
                period,
                json: savings_json,
                full: savings_full,
            }) = action
            {
                let period_days = match period.as_str() {
                    "7" => Some(7),
                    "30" => Some(30),
                    "all" => None,
                    other => {
                        return agent_refuse_arguments(
                            &format!("unknown savings period `{other}` (want 7, 30, or all)"),
                            *savings_json || *json,
                        )
                    }
                };
                let meter = savings_meter(root, period_days, now_ms());
                if *savings_json || *json {
                    // ADR-634: default JSON meter bounded
                    // keeping the newest entries (totals
                    // stay), omission counted; --full exact.
                    // A meter inside the budget (or explicit
                    // full) prints the struct itself, so its
                    // field order stays byte-identical to
                    // the pre-ADR-634 document; only a
                    // bounded meter prints the Value form.
                    let doc = serde_json::to_value(&meter).unwrap_or_default();
                    let bounded = if *savings_full {
                        doc.clone()
                    } else {
                        bounded_savings_meter(
                            doc.clone(),
                            &format!(
                                "vibe-assembly-agent runs savings --period {period} --json --full returns the exact savings meter"
                            ),
                        )
                    };
                    if bounded == doc {
                        println!(
                            "{}",
                            serde_json::to_string_pretty(&meter).unwrap_or_default()
                        );
                    } else {
                        println!(
                            "{}",
                            serde_json::to_string_pretty(&bounded).unwrap_or_default()
                        );
                    }
                } else {
                    // ADR-634: the human meter is bounded
                    // the same way, omission counted in one
                    // line; --full renders it exactly.
                    print!(
                        "{}",
                        render_savings_human(
                            &meter,
                            *savings_full,
                            &format!(
                                "vibe-assembly-agent runs savings --period {period} --full"
                            ),
                        )
                    );
                }
                return ExitCode::SUCCESS;
            }
            let now = now_ms();
            let mut rows: Vec<serde_json::Value> = Vec::new();
            // ADR-391: a listed record the loader refuses is
            // stated beside the rows, never dropped: the list
            // used to read as an empty registry at exit 0
            // while `status <id>` refused the same record.
            let scan = scan_run_records(root);
            let records = &scan.records;
            let unreadable = &scan.unreadable;
            for record in records {
                // ADR-151: same structured next move as MCP list.
                let (stop_reason, budget_kind, resumable, next_action, detail) =
                    derive_run_next_action(root, record, now);
                let failure_category = record.terminal_failure_category(now);
                if let Some(wanted) = category_filter {
                    if failure_category != Some(wanted) {
                        continue;
                    }
                }
                // ADR-557/559: the row counters and cost
                // honesty floor at the same stated
                // sources the digest floors at, never the
                // record verbatim beside a digest stating
                // more.
                let (counters, honesty) = floored_run_state(root, record);
                let cost_state = honesty.cost_state;
                let measured_cost_micros = honesty.measured_cost_micros;
                rows.push(serde_json::json!({
                    "run_id": record.run_id,
                    "mode": record.mode,
                    "status": record.effective_status(now).as_str(),
                    "stop_reason": stop_reason.as_str(),
                    "budget_kind": budget_kind.map(|k| k.as_str()),
                    "failure_category": failure_category.map(|c| c.as_str()),
                    "resumable": resumable,
                    "next_action": next_action.as_str(),
                    "next_action_detail": detail,
                    "steps": counters.steps,
                    "cost_micros": counters.cost_micros,
                    // ADR-143: cost_micros alone is a measured
                    // floor at best; the state says how much
                    // is actually known.
                    "cost_state": cost_state.as_str(),
                    "measured_cost_micros": measured_cost_micros,
                    "unknown_cost_calls": honesty.unknown_cost_calls,
                    "cost_label": cost_label(
                        cost_state,
                        measured_cost_micros,
                        honesty.unknown_cost_calls,
                        honesty.model_calls,
                    ),
                    "created_at_ms": record.created_at_ms,
                    "resumes": record.resumes,
                }));
            }
            // The workspace run lock: which run holds it, if any (one
            // lock per workspace, so it is a list-level field, not a
            // per-row one).
            let locked_by = read_run_lock(root).map(|info| info.run_id);
            // ADR-160 cold-drive: an empty list carried no
            // next move, so a fresh agent had to guess between
            // doctor/run/plan. The list itself now says it.
            let (list_next_action, list_next_detail) = runs_list_next_action(
                rows.is_empty(),
                category_filter.is_some(),
                unreadable.len(),
                scan.registry_error.is_some(),
            );
            if *json {
                let mut doc = serde_json::json!({
                    "runs": rows,
                    "savings_30d": savings_meter(root, Some(30), now),
                    "locked_by": locked_by,
                    "next_action": list_next_action,
                    "next_action_detail": list_next_detail,
                });
                if !unreadable.is_empty() {
                    doc["unreadable_runs"] = serde_json::json!(unreadable);
                }
                if let Some(error) = &scan.registry_error {
                    doc["registry_error"] = serde_json::json!(error);
                }
                // ADR-632: the default JSON list is
                // bounded keeping the newest runs (the
                // embedded savings entries shed first),
                // omission counted; --full exact.
                let doc = if *full {
                    doc
                } else {
                    let retrieval = match category_filter {
                        Some(category) => format!(
                            "vibe-assembly-agent runs --failure-category {category} --json --full returns the exact runs list"
                        ),
                        None => "vibe-assembly-agent runs --json --full returns the exact runs list"
                            .to_string(),
                    };
                    bounded_runs_list(doc, &retrieval)
                };
                println!("{doc}");
            } else if rows.is_empty() && unreadable.is_empty() && scan.registry_error.is_none() {
                match category_filter {
                    Some(category) => {
                        println!("○ No runs with failure category {category} in this workspace.")
                    }
                    None => println!("○ No runs yet in this workspace."),
                }
                if let Some(holder) = &locked_by {
                    println!("  (workspace locked by run {holder})");
                }
                println!("   next action: {list_next_action} — {list_next_detail}");
            } else {
                // ADR-632: the human list is bounded the
                // same way, omission counted in one line;
                // --full renders it exactly.
                let retrieval = match category_filter {
                    Some(category) => {
                        format!("vibe-assembly-agent runs --failure-category {category} --full")
                    }
                    None => "vibe-assembly-agent runs --full".to_string(),
                };
                print!(
                    "{}",
                    render_runs_list_human(
                        &rows,
                        unreadable,
                        scan.registry_error.as_deref(),
                        locked_by.as_deref(),
                        (list_next_action, &list_next_detail),
                        *full,
                        &retrieval,
                    )
                );
            }
            ExitCode::SUCCESS
        }
        AgentCommand::Status { run_id, json, full } => {
            // ADR-636: --full prints the exact status on
            // either surface; the default human status is
            // bounded like the JSON document (ADR-631).
            let record = match load_record(root, run_id) {
                Ok(r) => r,
                Err(e) => return agent_error_structured(&e, *json),
            };
            // ADR-151: status carries the structured next move
            // on both surfaces, same derivation as summary/MCP.
            let now = now_ms();
            let (stop_reason, budget_kind, resumable, next_action, next_action_detail) =
                derive_run_next_action(root, &record, now);
            // ADR-557/559: status states the floored
            // counters and cost honesty the digest
            // states, not the record verbatim beside a
            // log stating more; the record file is
            // untouched.
            let (counters, honesty) = floored_run_state(root, &record);
            let cost_state = honesty.cost_state;
            let measured_cost_micros = honesty.measured_cost_micros;
            if *json {
                let mut doc = serde_json::to_value(&record).unwrap_or_default();
                doc["steps"] = serde_json::json!(counters.steps);
                // ADR-589: the current pair floors
                // together at the last finished step.
                doc["current_step"] = serde_json::json!(counters.current_step);
                doc["current_action"] = serde_json::json!(counters.current_action);
                doc["patches"] = serde_json::json!(counters.patches);
                doc["verifications"] = serde_json::json!(counters.verifications);
                doc["judge_rejections"] = serde_json::json!(counters.judge_rejections);
                doc["cost_micros"] = serde_json::json!(counters.cost_micros);
                doc["duration_ms"] = serde_json::json!(counters.duration_ms);
                doc["files_touched"] = serde_json::json!(counters.files_touched);
                doc["cost_state"] = serde_json::json!(cost_state.as_str());
                match measured_cost_micros {
                    Some(measured) => doc["measured_cost_micros"] = serde_json::json!(measured),
                    None => {
                        if let Some(object) = doc.as_object_mut() {
                            object.remove("measured_cost_micros");
                        }
                    }
                }
                match honesty.unknown_cost_calls {
                    Some(unknown) => doc["unknown_cost_calls"] = serde_json::json!(unknown),
                    None => {
                        if let Some(object) = doc.as_object_mut() {
                            object.remove("unknown_cost_calls");
                        }
                    }
                }
                doc["cost_by_role"] = serde_json::json!(honesty.cost_by_role);
                // ADR-587: status states the floored
                // models the digest states.
                doc["models_used"] = serde_json::json!(honesty.models_used);
                match &honesty.usage_by_role {
                    Some(usage) => doc["usage_by_role"] = serde_json::json!(usage),
                    None => {
                        if let Some(object) = doc.as_object_mut() {
                            object.remove("usage_by_role");
                        }
                    }
                }
                let steering = steer_status(root, run_id);
                doc["steer_queued"] = serde_json::json!(steering.queued);
                doc["steer_pending"] = serde_json::json!(steering.pending);
                doc["steer_error"] = serde_json::json!(steering.error);
                doc["effective_status"] = serde_json::json!(record.effective_status(now).as_str());
                doc["stop_reason"] = serde_json::json!(stop_reason.as_str());
                doc["budget_kind"] = serde_json::json!(budget_kind.map(|k| k.as_str()));
                doc["failure_category"] =
                    serde_json::json!(record.terminal_failure_category(now).map(|c| c.as_str()));
                doc["resumable"] = serde_json::json!(resumable);
                doc["next_action"] = serde_json::json!(next_action.as_str());
                doc["next_action_detail"] = serde_json::json!(next_action_detail);
                // ADR-631: default JSON status bounded,
                // omission counted; --full exact.
                let doc = if *full {
                    doc
                } else {
                    bounded_run_document(
                        doc,
                        &format!(
                            "vibe-assembly-agent status {run_id} --json --full returns the exact status document"
                        ),
                    )
                };
                println!("{}", serde_json::to_string_pretty(&doc).unwrap_or_default());
            } else {
                let status = record.effective_status(now);
                let elapsed = record
                    .finished_at_ms
                    .unwrap_or_else(now_ms)
                    .saturating_sub(record.created_at_ms);
                let steering = steer_status(root, run_id);
                // ADR-636: the human status is bounded the
                // same way, omission counted in one line;
                // --full renders it exactly.
                print!(
                    "{}",
                    render_status_human(
                        &HumanStatus {
                            run_id,
                            status: status.as_str(),
                            task: &record.task,
                            current_step: counters.current_step,
                            patches: counters.patches,
                            verifications: counters.verifications,
                            cost_label: cost_label(
                                cost_state,
                                measured_cost_micros,
                                honesty.unknown_cost_calls,
                                honesty.model_calls,
                            ),
                            elapsed_ms: elapsed,
                            steering_queued: steering.queued,
                            steering_pending: steering.pending,
                            steering_error: steering.error.as_deref(),
                            current_action: counters.current_action.as_deref(),
                            models: honesty
                                .models_used
                                .iter()
                                .map(|(role, model)| format!("{role}={model}"))
                                .collect(),
                            error: record.error.as_deref(),
                            resumes: record.resumes,
                            stop_reason: stop_reason.to_string(),
                            next_action: next_action.to_string(),
                            next_action_detail: &next_action_detail,
                        },
                        style,
                        *full,
                    )
                );
            }
            ExitCode::SUCCESS
        }
        AgentCommand::Logs { run_id, tail, json } => {
            let (events, skipped) = match read_events(root, run_id) {
                Ok(v) => v,
                Err(e) => return agent_error_structured(&e, *json),
            };
            // ADR-630: an explicit --tail is honoured
            // exactly; the default read is bounded to the
            // newest events that fit the byte budget, with
            // the omission counted on every surface.
            let (events, bounded) = match tail {
                Some(n) => {
                    let total = events.len();
                    (
                        events.into_iter().skip(total.saturating_sub(*n)).collect(),
                        None,
                    )
                }
                None => {
                    let tail = bounded_event_tail(events);
                    let shown = tail.events.clone();
                    (shown, Some(tail))
                }
            };
            if *json {
                // ADR-390: a clean complete log keeps the
                // bare event array; malformed lines and/or a
                // bounded tail state the omission in the
                // document itself, with the same field names
                // the MCP logs result carries, so a JSON
                // caller never reads a truncated log as a
                // complete one.
                let dropped = bounded.as_ref().map(|tail| tail.dropped).unwrap_or(0);
                if skipped > 0 || dropped > 0 {
                    let mut doc = serde_json::json!({
                        "run_id": run_id,
                        "events": events,
                        "malformed_lines_skipped": skipped,
                    });
                    if let Some(tail) = &bounded {
                        state_bounded_events(
                            &mut doc,
                            tail,
                            &format!(
                                "vibe-assembly-agent logs {run_id} --tail <n> --json returns exactly that many events"
                            ),
                        );
                    }
                    println!("{}", serde_json::to_string_pretty(&doc).unwrap_or_default());
                } else {
                    println!(
                        "{}",
                        serde_json::to_string_pretty(&events).unwrap_or_default()
                    );
                }
            } else {
                for event in &events {
                    println!("{}", event.to_json_line());
                }
                if let Some(tail) = &bounded {
                    if tail.dropped > 0 {
                        eprintln!(
                            "({} older event(s) omitted to fit {} bytes; {} of {} shown; --tail <n> returns exactly that many)",
                            tail.dropped,
                            va_harness::agent_runs::EVENT_TAIL_MAX_BYTES,
                            tail.events.len(),
                            tail.total
                        );
                    }
                }
                if skipped > 0 {
                    eprintln!("({skipped} malformed log line(s) skipped)");
                }
            }
            ExitCode::SUCCESS
        }
        AgentCommand::Resume {
            run_id,
            max_steps,
            run_timeout_ms,
            max_cost_micros,
            max_tokens,
            call_timeout_ms,
            stream_jsonl,
            router_token,
            router_api_key,
            wait_ms,
            auto_resume,
            json,
            full,
        } => {
            // ADR-635: --full is the exact result on either
            // surface (JSON document with --json, human
            // summary without).
            let mode = match load_record(root, run_id) {
                Ok(r) => match r.mode.parse::<ExecutionMode>() {
                    Ok(m) => m,
                    Err(e) => {
                        return agent_error(
                            &format!("run record {run_id} has an unknown mode: {e}"),
                            *json,
                        )
                    }
                },
                Err(e) => return agent_error_structured(&e, *json),
            };
            let router_auth = match router_auth_from_flags(router_token, router_api_key, false) {
                Ok(auth) => auth,
                Err(e) => return agent_error(&e, *json),
            };
            let sink = stream_sink(*stream_jsonl);
            let first = resume_agent_run(
                root,
                run_id,
                ResumeRequest {
                    max_steps: *max_steps,
                    run_timeout_ms: *run_timeout_ms,
                    max_cost_micros: *max_cost_micros,
                    max_tokens: *max_tokens,
                    call_timeout_ms: *call_timeout_ms,
                    router_auth,
                    wait_ms: wait_ms.unwrap_or(0),
                },
                sink,
            );
            // Auto-resume (ADR-038): the first attempt runs in-process
            // above; each retry spawns a plain `resume` child and the
            // parent re-reads the run record for the outcome.
            let (mut result, attempts) = run_with_auto_resume(first, *auto_resume, || {
                // Snapshot the resume count first: a child that is
                // refused (step cap reached, run no longer resumable)
                // or dies before resuming leaves the record untouched,
                // and the parent must not mistake the previous
                // attempt's retryable error for the child's outcome —
                // without this guard a refused child counts as a
                // phantom attempt and the loop re-spawns on stale data
                // until the cap. `resumes` increments exactly once per
                // real resume, before any work runs, so it is the
                // signal that the child actually resumed.
                let before = load_record(root, run_id).ok().map(|r| r.resumes);
                if !spawn_plain_resume_child() {
                    return None;
                }
                let record = load_record(root, run_id).ok()?;
                match before {
                    Some(n) if record.resumes <= n => None,
                    _ => Some(result_from_record(root, &record)),
                }
            });
            result.auto_resume_attempts = attempts;
            finish_run(&result, mode, *json, *stream_jsonl, *full, style)
        }
        AgentCommand::Cancel { run_id, json } => match request_cancel(root, run_id) {
            Ok(CancelOutcome::Requested) => {
                if *json {
                    println!(
                        "{}",
                        serde_json::json!({"run_id": run_id, "cancelled": false, "status": "requested", "detail": "cancel marker written; the run stops at the next step boundary"})
                    );
                } else {
                    println!(
                        "○ Cancel requested for {run_id} — it stops at the next step boundary."
                    );
                }
                ExitCode::SUCCESS
            }
            Ok(CancelOutcome::FinalizedCancelled) => {
                if *json {
                    println!(
                        "{}",
                        serde_json::json!({"run_id": run_id, "cancelled": true, "status": "cancelled", "detail": "the run's process is presumed dead; the stale run was finalized as cancelled"})
                    );
                } else {
                    println!("✓ {run_id} was stale and is now finalized as cancelled.");
                }
                ExitCode::SUCCESS
            }
            Err(e) => agent_error_structured(&e, *json),
        },
        AgentCommand::Steer {
            run_id,
            kind,
            message,
            message_id,
            json,
        } => match SteerKind::parse(kind) {
            None => agent_error_with_action(
                "invalid steer kind; pass --kind follow_up or --kind clarification; nothing was queued",
                *json,
                "fix_arguments",
            ),
            Some(kind) => match queue_steer(root, run_id, kind, message, message_id.as_deref()) {
                Ok(outcome) => {
                    if *json {
                        println!(
                            "{}",
                            serde_json::json!({
                                "run_id": run_id,
                                "status": if outcome.duplicate { "already_queued" } else { "queued" },
                                "duplicate": outcome.duplicate,
                                "pending": outcome.pending,
                                "message": outcome.message,
                                "next_action": "inspect_run",
                                "next_action_detail": "the message applies once at the next step boundary; inspect with `agent status <run-id>`",
                            })
                        );
                    } else {
                        println!(
                            "✓ Steer {} for {run_id} at seq {} — applies at the next step boundary.",
                            if outcome.duplicate { "already queued" } else { "queued" },
                            outcome.message.seq
                        );
                    }
                    ExitCode::SUCCESS
                }
                Err(e) => agent_error_structured(&e, *json),
            },
        },
        AgentCommand::Doctor {
            probe,
            probe_timeout_ms,
            models_timeout_ms,
            accept_local,
            decline_local,
            reset_local_offer,
            json,
        } => {
            // ADR-113: an explicit offer answer is applied first, so
            // the checks below report the state the operator just
            // chose. A failed apply (accept with no node detected)
            // refuses before any check runs and records nothing.
            let offer_action = if *accept_local {
                Some(LocalOfferAction::Accept)
            } else if *decline_local {
                Some(LocalOfferAction::Decline)
            } else if *reset_local_offer {
                Some(LocalOfferAction::Reset)
            } else {
                None
            };
            let offer_message = match offer_action {
                Some(action) => match apply_local_offer_action(root, action) {
                    Ok(message) => Some(message),
                    Err(e) => return agent_error(&e, *json),
                },
                None => None,
            };
            let checks = run_doctor_checks(root, *models_timeout_ms);
            // ADR-063: --probe adds the per-role completion proof on
            // top of the plain checks; without it, doctor's output
            // and exit code are exactly as before.
            let probe_report = if *probe {
                Some(run_doctor_probe(
                    root,
                    probe_timeout_ms.unwrap_or(PROBE_DEFAULT_TIMEOUT_MS),
                ))
            } else {
                None
            };
            let failed = checks.iter().any(|c| c.status == "fail")
                || probe_report.as_ref().is_some_and(|p| p.failed);
            // ADR-159 cold-drive: doctor was the one surface in
            // the init -> doctor -> run flow with no next_action;
            // a passing doctor left the caller guessing the run
            // command from help.
            let (next_action, next_detail) =
                doctor_next_action(&checks, probe_report.as_ref().map(|p| p.failed));
            if *json {
                let mut doc = serde_json::json!({
                    "checks": checks,
                    "failed": failed,
                    "next_action": next_action,
                    "next_action_detail": next_detail,
                });
                if let Some(message) = &offer_message {
                    doc["local_offer"] = serde_json::Value::String(message.clone());
                }
                if let Some(report) = &probe_report {
                    doc["probe"] = serde_json::to_value(report).unwrap_or_default();
                }
                println!("{doc}");
            } else {
                println!();
                if let Some(message) = &offer_message {
                    println!(" ✓ local offer — {message}");
                    println!();
                }
                for check in &checks {
                    let mark = match check.status {
                        "pass" => "✓",
                        "warn" => "⚠",
                        _ => "✗",
                    };
                    println!(" {} {} — {}", mark, check.name, check.detail);
                    if let Some(fix) = &check.fix {
                        println!("     fix: {fix}");
                    }
                }
                if let Some(report) = &probe_report {
                    println!();
                    println!(
                        " probe — one tiny completion per model (timeout {} ms)",
                        report.timeout_ms
                    );
                    if let Some(note) = &report.note {
                        println!(" {} {}", if report.failed { "✗" } else { "⚠" }, note);
                    }
                    for role in &report.roles {
                        let mark = match role.status {
                            "pass" => "✓",
                            "warn" => "⚠",
                            "skipped" => "○",
                            _ => "✗",
                        };
                        if role.status == "skipped" {
                            println!(
                                " {} {} — external, skipped (caller-supplied)",
                                mark, role.role
                            );
                            continue;
                        }
                        for (label, result) in
                            [("primary", &role.primary), ("fallback", &role.fallback)]
                        {
                            if let Some(result) = result {
                                if result.ok {
                                    println!(
                                        " {} {} {} `{}` ok ({} ms)",
                                        mark, role.role, label, result.model, result.latency_ms
                                    );
                                } else {
                                    println!(
                                        " {} {} {} `{}` fail ({} ms, {}): {}",
                                        mark,
                                        role.role,
                                        label,
                                        result.model,
                                        result.latency_ms,
                                        result.error_class.unwrap_or("other"),
                                        result.error.as_deref().unwrap_or("unknown error")
                                    );
                                }
                            }
                        }
                    }
                }
                println!();
                println!("   next action: {next_action} — {next_detail}");
            }
            if failed {
                ExitCode::from(1)
            } else {
                ExitCode::SUCCESS
            }
        }
        AgentCommand::Eval {
            fixtures,
            repeat,
            only,
            roles,
            offline_script,
            keep_workspaces,
            out,
            json,
        } => run_eval_command(
            root,
            stated_root,
            fixtures,
            *repeat,
            only.as_deref(),
            roles.as_deref(),
            offline_script.as_deref(),
            *keep_workspaces,
            out.as_deref(),
            *json,
        ),
        AgentCommand::Orient {
            query,
            budget_bytes,
            step_bytes,
            step,
            spent_bytes,
            seen_ids,
            seen_files,
            json,
        } => {
            let request = OrientRequest {
                query: query.clone(),
                budget_bytes: *budget_bytes,
                step_bytes: *step_bytes,
                step: *step,
                spent_bytes: *spent_bytes,
                seen_ids: seen_ids.clone(),
                seen_files: seen_files.clone(),
            };
            match orient_doc(root, &request) {
                Ok(doc) => {
                    print_orient_doc(&doc, *json);
                    ExitCode::SUCCESS
                }
                // ADR-465: every orient refusal states an
                // argument the caller can correct (the query,
                // the budgets, the receipt shape, a seen file
                // that does not bind), as the human CLI and MCP
                // twins already label it; nothing here reads
                // archive state that could fail instead.
                Err(message) => agent_refuse_arguments(&message, *json),
            }
        }
        AgentCommand::Explore { budget_bytes, json } => match explore_doc(root, *budget_bytes) {
            Ok(doc) => {
                print_explore_doc(&doc, *json);
                ExitCode::SUCCESS
            }
            Err(message) => agent_refuse_arguments(&message, *json),
        },
        AgentCommand::PriorArt { query, json } => {
            // ADR-465: a stated query that cannot bind
            // refuses as fix_arguments before the archive is
            // read; archive state failures below stay inspect.
            if let Err(message) = va_harness::prior_art::validate_prior_art_query(query) {
                return agent_refuse_arguments(&message, *json);
            }
            match va_harness::prior_art::prior_art(root, query) {
                Ok(doc) => {
                    print_prior_art_doc(&doc, *json);
                    ExitCode::SUCCESS
                }
                Err(message) => agent_error(&message, *json),
            }
        }
        AgentCommand::IncidentRecord {
            signature,
            symptom,
            root_cause,
            verified_fix,
            regression_guard,
            json,
        } => {
            let entry = va_harness::incident::IncidentEntry {
                date: va_harness::incident::today(),
                signature: signature.clone(),
                symptom: symptom.clone(),
                root_cause: root_cause.clone(),
                verified_fix: verified_fix.clone(),
                regression_guard: regression_guard.clone(),
            };
            // ADR-465: a stated incident field that cannot
            // bind refuses as fix_arguments before the store
            // is read; store state failures (a duplicate
            // signature, an incoherent store) stay inspect.
            if let Err(message) = va_harness::incident::validate_incident_shape(&entry) {
                return agent_refuse_arguments(&message, *json);
            }
            match va_harness::incident::record_incident(root, entry) {
                Ok(recorded) => {
                    let total = va_harness::incident::load_incidents(root)
                        .map(|entries| entries.len())
                        .unwrap_or(0);
                    print_incident_doc(
                        &va_harness::incident::IncidentDoc {
                            status: "recorded".to_string(),
                            total,
                            entries: vec![recorded],
                            next_action: "search_prior_art".to_string(),
                            next_action_detail: "the incident is searchable through prior-art now; the next matching symptom names this fix and guard instead of debugging twice".to_string(),
                        },
                        *json,
                    );
                    ExitCode::SUCCESS
                }
                Err(message) => agent_error(&message, *json),
            }
        }
        AgentCommand::IncidentList { json } => match va_harness::incident::list_incidents(root) {
            Ok(doc) => {
                print_incident_doc(&doc, *json);
                ExitCode::SUCCESS
            }
            Err(message) => agent_error(&message, *json),
        },
        AgentCommand::ArchiveBaseline { record, json } => {
            match va_harness::prior_art::archive_baseline(root, *record) {
                Ok(doc) => {
                    print_archive_baseline_doc(&doc, *json);
                    ExitCode::SUCCESS
                }
                Err(message) => agent_error(&message, *json),
            }
        }
        AgentCommand::Recommend { role, top, json } => {
            // ADR-343: the stated count binds in the same
            // 1..=500 range the MCP twin enforces; --top 0
            // used to return an empty ranking at exit 0.
            if !(1..=500).contains(top) {
                return agent_refuse_arguments(
                    &format!(
                        "--top must be in 1..=500, got {top}; the bound is refused, not clamped"
                    ),
                    *json,
                );
            }
            let Some(parsed) = Role::parse(role) else {
                return agent_refuse_arguments(&unknown_role_message(role), *json);
            };
            // An external role needs no recommendation: the caller does
            // the role, so there is no model to pick. (No Router call is
            // made for this answer.)
            if let Ok(Some(mapped)) = load_agent_roles(root) {
                if mapped
                    .roles
                    .get(parsed.as_str())
                    .is_some_and(|e| e.is_external())
                {
                    if *json {
                        println!(
                            "{}",
                            serde_json::json!({
                                "role": role,
                                "external": true,
                                "recommendations": [],
                                "note": "role is external — the caller supplies this role, so no model recommendation applies",
                            })
                        );
                    } else {
                        println!(
                            "○ Role `{role}` is external — the caller supplies it, so no model recommendation applies."
                        );
                    }
                    return ExitCode::SUCCESS;
                }
            }
            if let Err(code) = resolved_router_endpoint(*json) {
                return code;
            }
            let models_timeout_ms = match resolved_models_timeout_ms(None, *json) {
                Ok(timeout_ms) => timeout_ms,
                Err(code) => return code,
            };
            let advertised = match fetch_v1_models_detailed_default(models_timeout_ms) {
                Ok(m) => m,
                Err(e) => {
                    return agent_error_structured(&router_unreachable_error(&e.to_string()), *json)
                }
            };
            let recs = recommend(&parsed, &advertised, *top);
            if *json {
                println!(
                    "{}",
                    serde_json::json!({
                        "role": role,
                        "recommendations": recs,
                    })
                );
            } else {
                println!();
                println!(
                    " {}recommendations for {}{}  {}·  {} model(s) in the live pool{}",
                    style.bold,
                    role,
                    style.reset,
                    style.dim,
                    advertised.len(),
                    style.reset
                );
                println!();
                for rec in &recs {
                    println!(
                        " {}. {} {}{}",
                        rec.rank,
                        rec.id,
                        if rec.free { "· free" } else { "" },
                        match rec.context_tokens_curated {
                            Some(n) => format!(" · ~{n} ctx"),
                            None => String::new(),
                        }
                    );
                    for reason in &rec.reasons {
                        println!("    · {reason}");
                    }
                }
                println!();
            }
            ExitCode::SUCCESS
        }
    }
}

/// What `doctor` tells its caller to do next (ADR-159): the
/// first failing check's fix when one failed, the exact first
/// run command when every check passed. A probe failure with
/// passing checks names the probe, not a guessed check.
/// ADR-160: the list-level next move for `runs` (cold-drive:
/// init -> doctor said run_task, then an empty `runs --json`
/// said nothing and the agent had to guess).
pub fn runs_list_next_action(
    empty: bool,
    filtered: bool,
    unreadable: usize,
    registry_unreadable: bool,
) -> (&'static str, String) {
    // ADR-395: a registry that cannot be listed is not a
    // fresh workspace, filtered or not; the fix is the
    // directory shape stated in registry_error.
    if registry_unreadable {
        return (
            "inspect_run",
            "the run registry could not be read and is stated in registry_error; replace .ai/agent_runs with a real directory inside the workspace (or remove the file or link blocking it), then list again".to_string(),
        );
    }
    // ADR-391: unreadable records are runs the registry
    // holds, so the list never reads as a fresh workspace
    // beside them, filtered or not (a corrupt record's
    // failure category is unknown, not absent).
    if unreadable > 0 {
        return (
            "inspect_run",
            format!(
                "{unreadable} run record(s) could not be read and are stated in unreadable_runs with the refusal for each (a misplaced record file names the path that cannot bind): fix the record or move it aside, then list again"
            ),
        );
    }
    match (empty, filtered) {
        (true, false) => (
            "run_task",
            "no runs yet: `vibe-assembly-agent run --task \"<task>\"` runs one task through the loop; `vibe-assembly-agent doctor --json` pre-flights the workspace first".to_string(),
        ),
        (true, true) => (
            "list_runs",
            "no failed runs in that category: `vibe-assembly-agent runs --json` lists every run with its failure_category".to_string(),
        ),
        (false, _) => (
            "inspect_run",
            "`vibe-assembly-agent runs summary <run-id> --json` digests one run; each row's next_action names its own next move".to_string(),
        ),
    }
}

/// `probe_failed`: `None` = probe not run, `Some(failed)` = it ran.
pub fn doctor_next_action(
    checks: &[crate::doctor::DoctorCheck],
    probe_failed: Option<bool>,
) -> (String, String) {
    if let Some(check) = checks.iter().find(|c| c.status == "fail") {
        let fix = check.fix.clone().unwrap_or_else(|| check.detail.clone());
        // ADR-165: a missing workspace is the init_workspace
        // refusal vocabulary (ADR-163), not a generic check fix,
        // on every surface that derives from these checks.
        if check.name == "workspace_initialised" {
            // ADR-500: only a genuinely absent marker
            // prescribes init; a stated marker that cannot
            // bind (broken shape or case variant) is
            // inspected and renamed or moved aside first,
            // never init over the stated state.
            if check.detail.starts_with("no .ai/ directory") {
                return (
                    "init_workspace".to_string(),
                    format!("{fix}; then re-run `vibe-assembly-agent doctor --json`"),
                );
            }
            return (
                "inspect".to_string(),
                format!("{fix}; then re-run `vibe-assembly-agent doctor --json`"),
            );
        }
        return (
            "fix_doctor_check".to_string(),
            format!(
                "check `{}` failed: {fix}; then re-run `vibe-assembly-agent doctor --json`",
                check.name
            ),
        );
    }
    if probe_failed == Some(true) {
        return (
            "fix_doctor_probe".to_string(),
            "checks pass but a role probe completion failed; see the probe report above, fix that model/endpoint, then re-run `vibe-assembly-agent doctor --probe --json`"
                .to_string(),
        );
    }
    // ADR-181: assignment readiness unproven (never observed /
    // not ready) and no probe has run yet — the next move is the
    // probe, not a live task that discovers it mid-run. A passed
    // probe is the proof, so it clears this even while the
    // Router's own readiness record still lags.
    if probe_failed.is_none() {
        if let Some(check) = checks
            .iter()
            .find(|c| c.name == "router_assignment" && c.status == "warn")
        {
            // ADR-544: catalogue-only warns with its own
            // detail; calling it an answered assignment
            // would restate the contradiction in prose.
            let detail = if check.detail.starts_with("catalogue only") {
                "catalogue only: GET /v1/models answered but GET /v1/assignment did not return a usable role map (see the router_assignment check), so this is not assignment-grade readiness; pin roles with `vibe-assembly-agent roles-set`, or prove completions with `vibe-assembly-agent doctor --probe --json` before a live task, or run `--offline-mock` now"
            } else {
                "assignment answered but completion readiness is unproven (see the router_assignment check); prove it with `vibe-assembly-agent doctor --probe --json` before a live task, or run `--offline-mock` now"
            };
            return ("doctor_probe".to_string(), detail.to_string());
        }
    }
    (
        "run_task".to_string(),
        "workspace is ready: `vibe-assembly-agent run --task \"<task>\"` runs one task through the loop; `vibe-assembly-agent plan-create --help` starts a multi-step plan instead"
            .to_string(),
    )
}

/// What `up` tells a first-time caller to do next (ADR-152).
/// `ready: true` alone read as "live runs will work" even with no
/// Router and no local node; the honest split is `live_ready`
/// plus a named next action. ADR-181: `router_live` means the
/// assignment endpoint answered with a usable role map — a bare
/// TCP listener on the port (any process) used to read as a live
/// Router while doctor failed on the same endpoint. ADR-544:
/// `catalogue_only` (GET /v1/models answered, assignment did
/// not) is its own verdict, never `none_live`, and outside a
/// workspace the next move is `init_workspace` (or `inspect`
/// for a broken `.ai` marker) ahead of every endpoint
/// verdict: prescribing doctor, a first task, or
/// offline-mock in an empty directory sent a stranger into
/// refusals that named no init. Stated verdicts, one per
/// fix branch; bundling them into a struct would hide which
/// verdict each branch reads.
#[allow(clippy::too_many_arguments)]
pub fn up_next_action(
    router_live: bool,
    tcp_answering_unusable: bool,
    local_live: bool,
    local_config_invalid: bool,
    run_config_invalid: bool,
    prompt_registries_invalid: bool,
    core_contract_invalid: bool,
    per_mode_model_files_invalid: bool,
    local_offer_record_invalid: bool,
    model_files_invalid: bool,
    ticket_contract_invalid: bool,
    current_state_singletons_invalid: bool,
    session_trajectory_invalid: bool,
    role_scopes_invalid: bool,
    workspace_present: bool,
    broken_marker: bool,
    catalogue_only: bool,
) -> (&'static str, &'static str) {
    // ADR-382: a stated VIBE_LOCAL_* value that cannot bind is
    // the first fix, ahead of every endpoint verdict. Both
    // doctors already fail it (ADR-357/360); `up` dropped it,
    // so a malformed discovery port read as discovery that ran
    // and found nothing, and a malformed local port left the
    // next action naming only the Router. The variable itself
    // is named in the vibe_local / lan_discovery detail.
    // ADR-388: a stated run-environment value that cannot
    // bind is the first fix, ahead of every endpoint
    // verdict; execution refuses it by name (ADR-387), so
    // `up` must not certify readiness over it. The
    // variable itself is named in the run_environment
    // detail.
    // ADR-415: a stated rule or recipe that cannot bind
    // is a first fix too, ahead of every endpoint
    // verdict; discovery refuses it in a run (ADR-409/410),
    // so `up` must not certify readiness over it. The
    // stated files are named in the prompt_registries
    // detail.
    // ADR-419: a stated core contract file that cannot
    // bind is a first fix too, ahead of every endpoint
    // verdict; status states it as a violation and both
    // doctors fail it, so `up` must not certify readiness
    // over it. The stated files are named in the
    // core_contract_files detail.
    // ADR-421: a stated per-mode model pin that cannot
    // bind is a first fix too, ahead of every endpoint
    // verdict; a completion that would consult it refuses
    // by name, so `up` must not certify readiness over
    // it. The stated files are named in the
    // per_mode_model_files detail.
    // ADR-483: a recorded local-node offer answer that
    // cannot bind is a first fix too, ahead of every
    // endpoint verdict; both doctors fail it (ADR-481),
    // no offer is made and no local routing starts over
    // it, so `up` must not certify readiness over stated
    // consent no loader can bind. The stated file is
    // named in the local_offer_record detail.
    // ADR-502: a stated model file that cannot bind is a
    // first fix too, ahead of every endpoint verdict; both
    // doctors fail a garbage combo, knowledge table, or
    // role map (ADR-379) and `models` refuses the
    // workspace, so `up` must not certify readiness over
    // it. The stated files are named in the model_files
    // detail.
    // ADR-503: a violated or missing ticket contract is
    // a first fix too, ahead of every endpoint verdict;
    // status exits 2 on it and both doctors fail it, so
    // `up` must not certify readiness over the contract
    // the relay protocol resumes from. The violation is
    // named in the ticket_contract detail.
    // ADR-505: a current-state singleton stated twice and
    // a session trajectory stated where no loader binds
    // it are first fixes too, ahead of every endpoint
    // verdict; status exits 2 on the singleton ambiguity,
    // both doctors fail each shape (ADR-499, ADR-484), so
    // `up` must not certify readiness over stated state
    // no surface binds whole. The stated field and file
    // are named in the current_state_singletons and
    // stated_session_trajectory details.
    // ADR-628: a stated debug verify=false tool scope is
    // a first fix too, ahead of every endpoint verdict;
    // the engine refuses every write-mode run over it
    // before planning (ADR-627) and both doctors fail
    // it, so `up` must not certify readiness over a
    // scope no write run can finish under. The stated
    // restriction is named in the role_scopes detail.
    if broken_marker {
        (
            "inspect",
            "a stated .ai marker cannot bind as a workspace (named in the workspace detail): inspect it, move it aside or rename it to .ai as the detail states, then run `vibe-assembly-agent init .` here (human CLI: `vibe-assembly init .`) or cd into an existing workspace; no task can run here until a workspace binds",
        )
    } else if !workspace_present {
        (
            "init_workspace",
            "no Vibe Assembly workspace here: run `vibe-assembly-agent init .` in this directory to initialise it in place (human CLI: `vibe-assembly init .`), or `vibe-assembly-agent init <name>` then `cd <name>`, or cd into an existing workspace; then re-run `up`; no task can run here until a workspace exists, and nothing was created",
        )
    } else if core_contract_invalid {
        (
            "fix_core_contract_files",
            "a stated core contract file cannot bind where it sits (named in the core_contract_files detail): move each named file to the .ai/ name its detail states, or remove it, then re-run `up`; the stated ticket, state, or configuration never binds until then",
        )
    } else if ticket_contract_invalid {
        (
            "fix_ticket_contract",
            "the ticket contract does not bind (named in the ticket_contract detail): fix .ai/active_task.md as the detail names, or restore it, then re-run `up`; status and both doctors refuse the workspace until then",
        )
    } else if current_state_singletons_invalid {
        (
            "fix_current_state_singletons",
            "a current-state singleton is stated more than once (named in the current_state_singletons detail): edit .ai/current_state.md so each singleton is stated once, then re-run `up`; status and both doctors refuse the workspace until then",
        )
    } else if session_trajectory_invalid {
        (
            "fix_session_trajectory",
            "a stated session trajectory cannot bind where it sits (named in the stated_session_trajectory detail): move the named file to .ai/session.jsonl, or remove it, then re-run `up`; both doctors refuse the workspace until then",
        )
    } else if model_files_invalid {
        (
            "fix_model_files",
            "a stated model file cannot bind (named in the model_files detail): fix the named .ai/model_combo.txt, .ai/model_knowledge.json, or .ai/agent_roles.json, or delete it to use the defaults its detail states, then re-run `up`; both doctors fail it and `models` refuses the workspace until then",
        )
    } else if role_scopes_invalid {
        (
            "fix_role_scopes",
            "a stated role tool scope cannot finish a write-mode run (named in the role_scopes detail): set debug tools.verify=true in .ai/agent_roles.json (or remove the tools restriction), then re-run `up`; both doctors fail it and every write-mode run refuses before planning until then",
        )
    } else if per_mode_model_files_invalid {
        (
            "fix_per_mode_model_files",
            "a stated per-mode model pin cannot bind (named in the per_mode_model_files detail): fix the named file so it names one model id in .ai/models/<mode>.txt or .ai/model_<mode>.txt, or remove it, then re-run `up`; a completion that would consult it refuses by name until then",
        )
    } else if prompt_registries_invalid {
        (
            "fix_prompt_registries",
            "a stated rule or recipe cannot bind (named in the prompt_registries detail): fix the named file so it sits directly in .ai/rules/ or .ai/recipes/ with a .md suffix and valid frontmatter, or remove it, then re-run `up`; a run refuses it by name until then",
        )
    } else if run_config_invalid {
        (
            "fix_run_configuration",
            "a stated run-environment value cannot bind (named in the run_environment detail): fix or unset that variable, then re-run `up`; a run refuses it by name until then",
        )
    } else if local_offer_record_invalid {
        (
            "fix_local_offer_record",
            "the recorded local-node offer answer cannot bind (named in the local_offer_record detail): move or remove the named file, or reset it with `doctor --reset-local-offer`, then re-run `up`; no offer is made and no local routing starts until then",
        )
    } else if local_config_invalid {
        (
            "fix_local_configuration",
            "a stated VIBE_LOCAL_* value cannot bind (named in the vibe_local / lan_discovery detail): fix or unset that variable, then re-run `up`; `run --offline-mock` works now with no endpoint",
        )
    } else if router_live {
        (
            "none_live",
            "Router assignment answered — run `vibe-assembly-agent doctor --json`, then a first task",
        )
    } else if catalogue_only {
        (
            "pin_roles_or_start_router",
            "a gateway catalogue answered (GET /v1/models) but GET /v1/assignment did not return a usable role map, so this is not assignment-grade readiness: pin every role with `vibe-assembly-agent roles-set --role <role> --model <id>` from `vibe-assembly-agent models --json`, or point VIBE_ROUTER_URL / VIBE_ROUTER_HOST+VIBE_ROUTER_PORT at a Router that answers GET /v1/assignment, then re-run `up`; `run --offline-mock` works now",
        )
    } else if tcp_answering_unusable {
        (
            "fix_router_endpoint",
            "something answers TCP on the Router port but GET /v1/assignment is unusable — it is not a working Router (or needs auth): check what listens there, start your Vibe Router, or point VIBE_ROUTER_URL / VIBE_ROUTER_HOST+VIBE_ROUTER_PORT at one; `run --offline-mock` works now",
        )
    } else if local_live {
        (
            "accept_local_or_start_router",
            "no Router, but Vibe Local answered — accept it with `vibe-assembly-agent doctor --accept-local`, or start your Router / point VIBE_ROUTER_URL at one",
        )
    } else {
        (
            "start_router_or_offline_mock",
            "no model endpoint answered: start your Vibe Router or point VIBE_ROUTER_URL / VIBE_ROUTER_HOST+VIBE_ROUTER_PORT at a running one (`up` only probes — it spawns a `vibe-router` binary installed beside Assembly when present, it cannot start a Router you do not have); `run --offline-mock` works now with no endpoint",
        )
    }
}

/// Where `up` may auto-spawn a companion binary from
/// (ADR-215): beside the Assembly executable, or in the
/// portable install layout under that same directory —
/// never from the workspace. The old candidate list also
/// named `<workspace>/portable_data/bin/vibe-router`,
/// `<workspace>/portable_data/bin/vibe-local`, and
/// workspace-relative sibling builds
/// (`../Vibe_Router/target/release/…`), so a stranger
/// checkout (or an extracted archive planting the sibling)
/// got arbitrary code execution from a health/probe command
/// that reads as read-only. A candidate whose canonical
/// path lands inside the workspace root is refused even
/// when it sits beside the executable (Assembly dropped
/// into the checkout, or a symlink pointing in): the
/// workspace is seeded input, the install directory is the
/// operator's. Honest limit: a portable install whose
/// workspace root is the install root itself no longer
/// auto-spawns; start the companion manually there.
fn companion_candidates(exe_dir: Option<&Path>, name: &str) -> Vec<PathBuf> {
    let Some(dir) = exe_dir else {
        return Vec::new();
    };
    vec![
        dir.join(format!("{name}.exe")),
        dir.join(name),
        dir.join("portable_data")
            .join("bin")
            .join(format!("{name}.exe")),
        dir.join("portable_data").join("bin").join(name),
    ]
}

fn trusted_companion(root: &Path, candidates: &[PathBuf]) -> Option<PathBuf> {
    let canonical_root = root.canonicalize().unwrap_or_else(|_| root.to_path_buf());
    candidates.iter().find_map(|candidate| {
        let canonical = candidate.canonicalize().ok()?;
        if canonical.starts_with(&canonical_root) {
            return None;
        }
        let meta = std::fs::metadata(&canonical).ok()?;
        if !meta.is_file() {
            return None;
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            if meta.permissions().mode() & 0o111 == 0 {
                return None;
            }
        }
        Some(canonical)
    })
}

fn installed_companion(root: &Path, name: &str) -> Option<PathBuf> {
    let exe_dir = std::env::current_exe()
        .ok()
        .and_then(|exe| exe.parent().map(Path::to_path_buf));
    trusted_companion(root, &companion_candidates(exe_dir.as_deref(), name))
}

pub fn run_up(root: &Path, profile: Option<&str>, json: bool, style: &Style) -> ExitCode {
    use std::net::{TcpStream, ToSocketAddrs};
    use std::time::Duration;

    // ADR-179: an unknown `--profile` refuses instead of being
    // silently passed to a spawned Router / ignored.
    if let Some(value) = profile {
        if let Err(e) = value.parse::<va_core::runtime::HardwareProfile>() {
            let _ = agent_refuse_arguments(&e, json);
            return ExitCode::from(2);
        }
    }

    let router = match resolved_router_endpoint(json) {
        Ok(router) => router,
        Err(code) => return code,
    };
    let addr_str = router.authority();
    let endpoint = format!("http://{addr_str}{}", router.assignment_path);
    let is_alive = addr_str
        .to_socket_addrs()
        .ok()
        .and_then(|mut a| a.next())
        .map(|addr| TcpStream::connect_timeout(&addr, Duration::from_millis(200)).is_ok())
        .unwrap_or(false);

    let mut started = false;
    if !is_alive {
        // ADR-215: install-directory companions only; a
        // workspace-seeded binary is never executed by `up`.
        let router_bin = installed_companion(root, "vibe-router");
        if let Some(bin) = router_bin {
            let prof = profile.unwrap_or("auto");
            // ADR-230: a spawned daemon inherits nothing:
            // holding this process's stdout/stderr/stdin it
            // would write over the terminal after `up`
            // returns, hold an MCP pipe open past EOF, and
            // read keystrokes meant for the operator.
            let mut companion = std::process::Command::new(bin);
            companion.arg("serve").arg("--profile").arg(prof);
            va_core::null_stdio(&mut companion);
            let _ = companion.spawn();

            for _ in 0..25 {
                std::thread::sleep(Duration::from_millis(100));
                if addr_str
                    .to_socket_addrs()
                    .ok()
                    .and_then(|mut a| a.next())
                    .map(|addr| {
                        TcpStream::connect_timeout(&addr, Duration::from_millis(100)).is_ok()
                    })
                    .unwrap_or(false)
                {
                    started = true;
                    break;
                }
            }
        }
    }

    let auth = va_core::router_client::RouterAuth::discover(Some(root));
    let final_alive = addr_str
        .to_socket_addrs()
        .ok()
        .and_then(|mut a| a.next())
        .map(|addr| TcpStream::connect_timeout(&addr, Duration::from_millis(200)).is_ok())
        .unwrap_or(false);

    // ADR-181: TCP liveness is not Router liveness. Verify the
    // assignment endpoint answers with a usable role map before
    // claiming live_ready; the detail rides along either way.
    // ADR-544: the shared verdict budget, and catalogue-only
    // is its own verdict — a gateway answering /v1/models
    // without an assignment never claims live_ready.
    let assignment = if final_alive {
        Some(va_core::router_client::fetch_assignment(
            &router.host,
            router.port,
            &router.assignment_path,
            &auth,
            va_core::router_client::ASSIGNMENT_PROBE_TIMEOUT_MS,
        ))
    } else {
        None
    };
    let router_live = assignment.as_ref().is_some_and(|a| a.is_live());
    let catalogue_only = assignment.as_ref().is_some_and(|a| a.is_catalogue_only());
    let router_verdict = assignment
        .as_ref()
        .map(|a| a.verdict())
        .unwrap_or("offline");
    let tcp_unusable = final_alive && !router_live && !catalogue_only;
    // ADR-544: `up` in an empty directory prescribed doctor
    // or a first task, both of which refuse there. Judge
    // workspace presence here; ready/live_ready below never
    // imply a task can run where no workspace binds.
    let broken_marker = va_core::state::broken_ai_marker(root);
    let workspace_present =
        broken_marker.is_none() && va_core::state::Workspace::discover(root).is_some();

    let (local_node, spawned_local) = ensure_vibe_local(root);
    // ADR-382: judge the stated local configuration here, not
    // through the sentinel wrappers. A malformed discovery
    // port discovers nothing and is named, never read as a
    // discovery that ran and found no workers; a malformed
    // local endpoint already states itself in vibe_local, and
    // both now bind the verdict and the next action.
    let local_config_error = resolve_local_endpoint().err();
    let (lan_workers, discovery_error) = match resolve_discovery_port() {
        Ok(port) => (discover_lan_workers(port, 200), None),
        Err(e) => (Vec::new(), Some(e)),
    };
    let local_config_invalid = local_config_error.is_some() || discovery_error.is_some();
    // ADR-388: judge the stated run environment the same
    // way, through the one census both doctors use.
    let run_env_errors = crate::doctor::stated_run_env_errors(true);
    let run_config_invalid = !run_env_errors.is_empty();
    // ADR-415: judge the stated prompt registries the
    // same way, through the one census both doctors use.
    let prompt_registry_errors = crate::doctor::stated_prompt_registry_errors(root);
    let prompt_registries_invalid = !prompt_registry_errors.is_empty();
    // ADR-419: judge the stated core contract files the
    // same way, through the one census both doctors use.
    let core_contract_errors = crate::doctor::stated_core_contract_errors(root);
    let core_contract_invalid = !core_contract_errors.is_empty();
    // ADR-421: judge the stated per-mode model pins the
    // same way, through the one census both doctors use.
    let per_mode_model_errors = va_core::router::per_mode_model_errors(root);
    let per_mode_model_files_invalid = !per_mode_model_errors.is_empty();
    // ADR-483: judge the recorded local-node offer answer
    // the same way, through the one loader both doctors
    // use (ADR-481). Absence of the optional node and a
    // coherent answer bind; a record that cannot bind is
    // stated consent, never a plain offline node.
    let local_offer_record_error = load_local_offer(root).err();
    let local_offer_record_invalid = local_offer_record_error.is_some();
    // ADR-502: judge the stated model files the same way,
    // through the one census both doctors use (ADR-379):
    // the combo and knowledge table through
    // model_file_checks (its per-mode check is already
    // censused above, never counted twice) and the role
    // map through its loader. Absence of any of the three
    // is the default; a stated file that cannot bind is
    // stated model state, never a ready workspace.
    let mut model_file_errors: Vec<String> = va_core::router::model_file_checks(root)
        .into_iter()
        .filter(|check| {
            !check.ok && matches!(check.name, "model_combo_valid" | "model_knowledge_valid")
        })
        .map(|check| format!("{}; {}", check.detail, check.fix))
        .collect();
    if let Err(e) = load_agent_roles(root) {
        model_file_errors.push(format!(
            ".ai/agent_roles.json does not parse: {e}; edit .ai/agent_roles.json (see `agent roles --json` for the schema) or delete it to use defaults"
        ));
    }
    let model_files_invalid = !model_file_errors.is_empty();
    // ADR-503: judge the ticket contract the same way,
    // through the one judgement the agent doctor uses: a
    // violated or missing .ai/active_task.md beside a
    // stated .ai/ is stated work no relay can resume,
    // never a ready workspace.
    let ticket_contract_error = va_core::state::ticket_contract_error(root);
    let ticket_contract_invalid = ticket_contract_error.is_some();
    // ADR-505: judge the stated current-state singletons
    // and the stated session trajectory the same way,
    // through the one judgement both doctors use
    // (ADR-499, ADR-484): a singleton stated twice is
    // stated state no surface binds whole, and a
    // trajectory stated where no loader binds it is
    // stated history the next session read refuses,
    // never a ready workspace.
    let current_state_singleton_error = va_core::state::current_state_singleton_error(root);
    let current_state_singletons_invalid = current_state_singleton_error.is_some();
    let session_trajectory_error = va_core::state::misplaced_session_file_error(root);
    let session_trajectory_invalid = session_trajectory_error.is_some();
    // ADR-628: judge the stated role tool scopes the
    // same way, through the one census both doctors use:
    // a debug verify=false scope refuses every write-mode
    // run before planning (ADR-627), never a ready
    // workspace.
    let role_scope_errors = crate::doctor::stated_role_scope_errors(root);
    let role_scopes_invalid = !role_scope_errors.is_empty();
    let config_invalid = local_config_invalid
        || run_config_invalid
        || prompt_registries_invalid
        || core_contract_invalid
        || per_mode_model_files_invalid
        || local_offer_record_invalid
        || model_files_invalid
        || ticket_contract_invalid
        || current_state_singletons_invalid
        || session_trajectory_invalid
        || role_scopes_invalid;
    let (next_action, next_action_detail) = up_next_action(
        router_live,
        tcp_unusable,
        local_node.is_some(),
        local_config_invalid,
        run_config_invalid,
        prompt_registries_invalid,
        core_contract_invalid,
        per_mode_model_files_invalid,
        local_offer_record_invalid,
        model_files_invalid,
        ticket_contract_invalid,
        current_state_singletons_invalid,
        session_trajectory_invalid,
        role_scopes_invalid,
        workspace_present,
        broken_marker.is_some(),
        catalogue_only,
    );
    // ADR-618: something answering TCP with an answered-but-
    // refused assignment detail (401 credential, 5xx, wrong
    // service) names its own fix; only an unclassified
    // listener keeps the check-what-listens wording. The
    // next_action code stays `fix_router_endpoint`.
    let answered_fix = if tcp_unusable && next_action == "fix_router_endpoint" {
        assignment
            .as_ref()
            .and_then(|a| a.detail.as_deref())
            .and_then(va_core::agent_errors::router_answered_fix)
    } else {
        None
    };
    let next_action_detail = match &answered_fix {
        Some(fix) => format!(
            "the Router answered but refused the assignment request: {fix}, then re-run `up`"
        ),
        None => next_action_detail.to_string(),
    };

    if json {
        let mut payload = serde_json::json!({
            "status": if router_live { "live" } else if catalogue_only { "catalogue_only" } else { "offline" },
            "router_verdict": router_verdict,
            "workspace_present": workspace_present,
            "endpoint": endpoint,
            "spawned_router": started,
            "has_auth": !auth.is_empty(),
            "ready": workspace_present,
            "live_ready": workspace_present && (router_live || local_node.is_some()),
            "router_assignment": assignment.as_ref().map(|a| serde_json::json!({
                "status": if router_live { "live" } else if catalogue_only { "catalogue_only" } else { "offline" },
                "verdict": a.verdict(),
                "source": a.source,
                "detail": a.detail,
                "catalogue_models": a.catalogue_models.len(),
                "roles": a.roles.iter().map(|r| serde_json::json!({
                    "role": r.mode,
                    "model": r.model,
                    "class": r.class,
                    "status": r.status,
                    "readiness_warning": r.readiness_warning(),
                })).collect::<Vec<_>>(),
            })).unwrap_or_else(|| serde_json::json!({
                "status": "not_checked",
                "detail": "nothing answers TCP on the Router port",
                "roles": [],
            })),
            "next_action": next_action,
            "next_action_detail": next_action_detail,
            "mode": if router_live { "vibe-link" } else if catalogue_only { "catalogue-only" } else { "standalone-offline" },
            "vibe_local": local_node.as_ref().map(|node| serde_json::json!({
                "status": "live",
                "endpoint": node.endpoint,
                "backend": node.backend,
                "device": node.device,
                "models": node.models,
                "spawned": spawned_local,
            })).unwrap_or_else(|| match resolve_local_endpoint() {
                Ok((host, port)) => serde_json::json!({
                    "status": "offline",
                    "endpoint": format!("http://{}", host_port_authority(&host, port)),
                    "spawned": spawned_local,
                }),
                // ADR-205: a malformed VIBE_LOCAL_* value states
                // itself; no default endpoint is invented.
                Err(e) => serde_json::json!({
                    "status": "invalid_configuration",
                    "detail": e,
                    "spawned": spawned_local,
                }),
            }),
            "lan_workers": lan_workers.iter().map(|w| serde_json::json!({
                "host": w.host,
                "port": w.port,
                "endpoint": w.endpoint,
                "backend": w.backend,
                "device": w.device,
                "models": w.models,
            })).collect::<Vec<_>>()
        });
        // ADR-544: the workspace verdict rides when no
        // workspace binds, naming the broken marker shape
        // or the absence the init guidance answers.
        if !workspace_present {
            payload["workspace"] = serde_json::json!({
                "status": if broken_marker.is_some() { "broken_marker" } else { "absent" },
                "detail": match &broken_marker {
                    Some((marker, shape)) => format!(
                        "broken .ai marker at {}: it is {shape}, so no workspace binds at or above {}",
                        marker.display(),
                        root.display()
                    ),
                    None => format!(
                        "no .ai/ directory found at or above {}; not a Vibe Assembly workspace",
                        root.display()
                    ),
                },
            });
        }
        // ADR-382: the discovery verdict rides only when a
        // stated value cannot bind, the doctor lan_discovery
        // shape; a clean report keeps its exact payload.
        if let Some(error) = &discovery_error {
            payload["lan_discovery"] = serde_json::json!({
                "status": "invalid_configuration",
                "detail": error,
            });
        }
        // ADR-388: the run-environment verdict rides only
        // when a stated value cannot bind, the lan_discovery
        // shape; a clean report keeps its exact payload.
        if run_config_invalid {
            payload["run_environment"] = serde_json::json!({
                "status": "invalid_configuration",
                "detail": run_env_errors.join("; "),
            });
        }
        // ADR-415: the prompt-registry verdict rides only
        // when a stated rule or recipe cannot bind, the
        // run_environment shape; a clean report keeps its
        // exact payload.
        if prompt_registries_invalid {
            payload["prompt_registries"] = serde_json::json!({
                "status": "invalid_configuration",
                "detail": prompt_registry_errors.join("; "),
            });
        }
        // ADR-419: the core-contract verdict rides only
        // when a stated file cannot bind, the
        // prompt_registries shape; a clean report keeps
        // its exact payload.
        if core_contract_invalid {
            payload["core_contract_files"] = serde_json::json!({
                "status": "invalid_configuration",
                "detail": core_contract_errors.join("; "),
            });
        }
        // ADR-421: the per-mode pin verdict rides only
        // when a stated pin cannot bind, the
        // core_contract_files shape; a clean report keeps
        // its exact payload.
        if per_mode_model_files_invalid {
            payload["per_mode_model_files"] = serde_json::json!({
                "status": "invalid_configuration",
                "detail": per_mode_model_errors.join("; "),
            });
        }
        // ADR-483: the offer-record verdict rides only when
        // the recorded answer cannot bind, the
        // per_mode_model_files shape; a clean report keeps
        // its exact payload.
        if let Some(error) = &local_offer_record_error {
            payload["local_offer_record"] = serde_json::json!({
                "status": "invalid_configuration",
                "detail": error,
            });
        }
        // ADR-502: the model-file verdict rides only when
        // a stated combo, knowledge table, or role map
        // cannot bind, the local_offer_record shape; a
        // clean report keeps its exact payload.
        if model_files_invalid {
            payload["model_files"] = serde_json::json!({
                "status": "invalid_configuration",
                "detail": model_file_errors.join("; "),
            });
        }
        // ADR-503: the ticket-contract verdict rides only
        // when the contract cannot bind, the model_files
        // shape; a clean report keeps its exact payload.
        if let Some(error) = &ticket_contract_error {
            payload["ticket_contract"] = serde_json::json!({
                "status": "invalid_configuration",
                "detail": error,
            });
        }
        // ADR-505: the singleton and trajectory verdicts
        // ride only when a stated shape cannot bind, the
        // ticket_contract shape; a clean report keeps its
        // exact payload.
        if let Some(error) = &current_state_singleton_error {
            payload["current_state_singletons"] = serde_json::json!({
                "status": "invalid_configuration",
                "detail": error,
            });
        }
        if let Some(error) = &session_trajectory_error {
            payload["stated_session_trajectory"] = serde_json::json!({
                "status": "invalid_configuration",
                "detail": error,
            });
        }
        // ADR-628: the role-scope verdict rides only when
        // a stated scope dooms every write-mode run, the
        // stated_session_trajectory shape; a clean report
        // keeps its exact payload.
        if role_scopes_invalid {
            payload["role_scopes"] = serde_json::json!({
                "status": "invalid_configuration",
                "detail": role_scope_errors.join("; "),
            });
        }
        println!(
            "{}",
            serde_json::to_string_pretty(&payload).unwrap_or_default()
        );
        return if config_invalid {
            ExitCode::from(1)
        } else {
            ExitCode::SUCCESS
        };
    }

    println!();
    println!(
        " {}⚡ VIBE ASSEMBLY {}{}  {}·  {}{}",
        style.bold,
        if config_invalid || !workspace_present {
            "NOT READY"
        } else {
            "READY"
        },
        style.reset,
        style.dim,
        root.display(),
        style.reset
    );
    if router_live {
        println!(
            "   {}Router:{}     {}🟢 LIVE ({}){}",
            style.dim, style.reset, style.green, endpoint, style.reset
        );
        let (auth_message, auth_color) = if auth.is_empty() {
            (
                "Open local mode (no token configured; set VIBE_ROUTER_TOKEN if router auth is enabled)",
                style.yellow,
            )
        } else {
            ("Authenticated (token configured)", style.green)
        };
        println!(
            "   {}Auth:{}       {}{}{}",
            style.dim, style.reset, auth_color, auth_message, style.reset
        );
        println!(
            "   {}Synergy:{}    {}Vibe-Link active (cost telemetry + failure failover){}",
            style.dim, style.reset, style.green, style.reset
        );
    } else if catalogue_only {
        println!(
            "   {}Router:{}     {}⚠ Catalogue only at {} — GET /v1/models answered but GET /v1/assignment did not; not assignment-grade readiness{}",
            style.dim, style.reset, style.yellow, endpoint, style.reset
        );
    } else if tcp_unusable && answered_fix.is_some() {
        // ADR-618: an answered refusal is not "not a working
        // Router"; the Next line names the binding fix.
        println!(
            "   {}Router:{}     {}⚠ Router answered at {} but refused the assignment request{}",
            style.dim, style.reset, style.yellow, endpoint, style.reset
        );
    } else if tcp_unusable {
        println!("   {}Router:{}     {}⚠ Something answers TCP at {} but assignment is unusable — not a working Router{}", style.dim, style.reset, style.yellow, endpoint, style.reset);
    } else {
        println!(
            "   {}Router:{}     {}⚠ Standalone mode (router offline - offline defaults ready){}",
            style.dim, style.reset, style.yellow, style.reset
        );
    }
    if !workspace_present {
        println!(
            "   {}Workspace:{}  {}⚠ No Vibe Assembly workspace here — no task can run until one is initialised{}",
            style.dim, style.reset, style.yellow, style.reset
        );
    }
    if let Some(node) = &local_node {
        let backend = node.backend.as_deref().unwrap_or("cpu");
        println!(
            "   {}Local:{}      {}🟢 LIVE ({}, {}, {} model(s), $0/local){}",
            style.dim,
            style.reset,
            style.green,
            node.endpoint,
            backend,
            node.models.len(),
            style.reset
        );
    } else {
        match resolve_local_endpoint() {
            Ok((host, port)) => println!(
                "   {}Local:{}      {}⚠ Vibe Local offline ({host}:{port}){}",
                style.dim, style.reset, style.yellow, style.reset
            ),
            Err(e) => println!(
                "   {}Local:{}      {}⚠ Vibe Local configuration invalid: {e}{}",
                style.dim, style.reset, style.yellow, style.reset
            ),
        }
    }
    if !lan_workers.is_empty() {
        let listed = lan_workers
            .iter()
            .map(|w| {
                format!(
                    "{}:{} ({})",
                    w.host,
                    w.port,
                    w.backend.as_deref().unwrap_or("cpu")
                )
            })
            .collect::<Vec<_>>()
            .join(", ");
        println!(
            "   {}LAN workers:{} {}🟢 {} Pocket Worker(s): {}{}",
            style.dim,
            style.reset,
            style.green,
            lan_workers.len(),
            listed,
            style.reset
        );
    }
    if let Some(error) = &discovery_error {
        println!(
            "   {}LAN discovery:{} {}⚠ configuration invalid: {error}{}",
            style.dim, style.reset, style.yellow, style.reset
        );
    }
    if run_config_invalid {
        println!(
            "   {}Run environment:{} {}⚠ configuration invalid: {}{}",
            style.dim,
            style.reset,
            style.yellow,
            run_env_errors.join("; "),
            style.reset
        );
    }
    if prompt_registries_invalid {
        println!(
            "   {}Prompt registries:{} {}⚠ configuration invalid: {}{}",
            style.dim,
            style.reset,
            style.yellow,
            prompt_registry_errors.join("; "),
            style.reset
        );
    }
    if core_contract_invalid {
        println!(
            "   {}Core contract files:{} {}⚠ configuration invalid: {}{}",
            style.dim,
            style.reset,
            style.yellow,
            core_contract_errors.join("; "),
            style.reset
        );
    }
    if per_mode_model_files_invalid {
        println!(
            "   {}Per-mode model files:{} {}⚠ configuration invalid: {}{}",
            style.dim,
            style.reset,
            style.yellow,
            per_mode_model_errors.join("; "),
            style.reset
        );
    }
    if let Some(error) = &local_offer_record_error {
        println!(
            "   {}Local offer record:{} {}⚠ offer record unreadable: {error} (move or remove the named file, or reset with `doctor --reset-local-offer`){}",
            style.dim, style.reset, style.yellow, style.reset
        );
    }
    if model_files_invalid {
        println!(
            "   {}Model files:{} {}⚠ configuration invalid: {}{}",
            style.dim,
            style.reset,
            style.yellow,
            model_file_errors.join("; "),
            style.reset
        );
    }
    if let Some(error) = &ticket_contract_error {
        println!(
            "   {}Ticket contract:{} {}⚠ configuration invalid: {error}{}",
            style.dim, style.reset, style.yellow, style.reset
        );
    }
    if let Some(error) = &current_state_singleton_error {
        println!(
            "   {}Current state:{} {}⚠ configuration invalid: {error}{}",
            style.dim, style.reset, style.yellow, style.reset
        );
    }
    if let Some(error) = &session_trajectory_error {
        println!(
            "   {}Session trajectory:{} {}⚠ configuration invalid: {error}{}",
            style.dim, style.reset, style.yellow, style.reset
        );
    }
    if role_scopes_invalid {
        println!(
            "   {}Role scopes:{} {}⚠ configuration invalid: {}{}",
            style.dim,
            style.reset,
            style.yellow,
            role_scope_errors.join("; "),
            style.reset
        );
    }
    if !router_live || config_invalid || !workspace_present {
        println!(
            "   {}Next:{}       {}{}{}",
            style.dim, style.reset, style.yellow, next_action_detail, style.reset
        );
    }
    println!();
    if config_invalid {
        ExitCode::from(1)
    } else {
        ExitCode::SUCCESS
    }
}

/// Probe Vibe Local; when offline, try to spawn `vibe-local serve` from
/// the install directory (ADR-215) and wait briefly for the port to open.
fn ensure_vibe_local(root: &Path) -> (Option<LocalNodeStatus>, bool) {
    use std::net::{TcpStream, ToSocketAddrs};
    use std::time::Duration;

    // ADR-205: malformed VIBE_LOCAL_* spawns nothing and
    // probes nothing; `up` states the reason.
    let Ok((host, port)) = resolve_local_endpoint() else {
        return (None, false);
    };
    if let Some(node) = probe_vibe_local(&host, port, 300) {
        return (Some(node), false);
    }

    // Only a loopback node can be spawned by this machine; a remote
    // VIBE_LOCAL_HOST must be started by its own operator.
    if !matches!(host.as_str(), "127.0.0.1" | "localhost" | "::1") {
        return (None, false);
    }

    // ADR-215: install-directory companions only.
    let Some(bin) = installed_companion(root, "vibe-local") else {
        return (None, false);
    };
    let mut command = std::process::Command::new(bin);
    command.arg("serve");
    // Honor a non-default VIBE_LOCAL_PORT; the node defaults to 20129.
    if port != va_core::local_node::DEFAULT_LOCAL_PORT {
        command.arg("--port").arg(port.to_string());
    }
    va_core::null_stdio(&mut command);
    if command.spawn().is_err() {
        return (None, false);
    }

    let addr_str = format!("{host}:{port}");
    for _ in 0..25 {
        std::thread::sleep(Duration::from_millis(100));
        let open = addr_str
            .to_socket_addrs()
            .ok()
            .and_then(|mut a| a.next())
            .map(|addr| TcpStream::connect_timeout(&addr, Duration::from_millis(100)).is_ok())
            .unwrap_or(false);
        if open {
            return (probe_vibe_local(&host, port, 300), true);
        }
    }
    (None, true)
}

const DEFAULT_MODEL_COMBO: &str = "\
# Vibe Assembly offline model fallback (auto-combo seed)
# One model id/alias per line; comments and `role=model` overrides are ignored
# by the allocator. The router maps these aliases when it is online.
gpt-4o-mini
claude-3-5-sonnet
deepseek-chat
gemini-2.0-flash
";

/// Seed `.ai/model_combo.txt` from the example, or a sensible default.
/// Seed `.ai/model_combo.txt` from the example (or the built-in default)
/// when it does not exist yet. Public so the human CLI's `run --auto-combo`
/// path can use the same seed as the agent `init`.
pub fn seed_model_combo(root: &Path) {
    // ADR-214: seeded state only through the bounded
    // symlink-refusing .ai boundary. The old shape read the
    // example through any symlink and, because a dangling
    // combo symlink fails `exists()`, plain-wrote through it
    // to wherever it pointed, outside the workspace.
    match va_core::router::read_ai_text(root, "model_combo.txt", va_core::router::MAX_COMBO_BYTES) {
        Ok(Some(_)) => return,
        Ok(None) => {}
        Err(_) => return,
    }
    let body = va_core::router::read_ai_text(
        root,
        "model_combo.example.txt",
        va_core::router::MAX_COMBO_BYTES,
    )
    .ok()
    .flatten()
    .unwrap_or_else(|| DEFAULT_MODEL_COMBO.to_string());
    let _ = va_core::router::write_ai_text(
        root,
        "model_combo.txt",
        &body,
        va_core::router::MAX_COMBO_BYTES,
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;
    use std::collections::BTreeMap;
    use va_core::modes::ExecutionMode;
    use va_harness::agent_events::{AgentEvent, AgentEventKind};
    use va_harness::agent_run::{run_agent_task, AgentRunRequest};
    use va_harness::agent_runs::{
        append_event, load_record, save_checkpoint_session, save_record, RunRecord, RunStatus,
    };
    use va_harness::session::Session;

    use crate::TEST_RUN_GUARD as RUN_GUARD;

    #[test]
    fn steer_command_parses_with_exact_defaults() {
        #[derive(clap::Parser)]
        struct SteerCli {
            #[command(subcommand)]
            cmd: AgentCommand,
        }
        let cli = SteerCli::try_parse_from([
            "vibe-assembly-agent",
            "steer",
            "run-1",
            "--message",
            "prefer the smaller patch",
            "--json",
        ])
        .unwrap();
        match cli.cmd {
            AgentCommand::Steer {
                run_id,
                kind,
                message,
                message_id,
                json,
            } => {
                assert_eq!(run_id, "run-1");
                assert_eq!(kind, "follow_up");
                assert_eq!(message, "prefer the smaller patch");
                assert_eq!(message_id, None);
                assert!(json);
            }
            _ => panic!("expected steer command"),
        }
    }

    #[test]
    fn duplicate_role_model_flags_fail_closed() {
        // ADR-260: a repeated --role-model for one role
        // last-wins, silently dropping the first model stated
        // (case and legacy-alias spellings included).
        for flags in [
            vec!["boss=model-a".to_string(), "boss=model-b".to_string()],
            vec!["boss=model-a".to_string(), "BOSS=model-b".to_string()],
            vec!["agent=model-a".to_string(), "hermes=model-b".to_string()],
        ] {
            let error = parse_role_models(&flags).unwrap_err();
            assert!(error.contains("duplicate"), "{flags:?}: {error}");
        }
        let ok =
            parse_role_models(&["boss=model-a".to_string(), "code=model-b".to_string()]).unwrap();
        assert_eq!(ok.len(), 2);
        assert_eq!(ok["boss"].model, "model-a");
    }

    #[test]
    fn contradictory_tools_flag_fail_closed() {
        // ADR-293: `none` stated beside a grant silently
        // widened the role scope past the read-only the
        // operator stated first (or last), so `--tools
        // none,patch` saved a patching role. A contradiction
        // about the safety scope refuses whole instead of
        // guessing which half was meant.
        for flags in [
            "none,patch",
            "patch,none",
            "none,verify",
            "verify,none",
            "none,patch,verify",
            " patch , none ",
        ] {
            let error = parse_tools_flag(flags).unwrap_err();
            assert!(error.contains("none"), "{flags}: {error}");
        }
        // Survivors: each plain statement parses as written,
        // a repeated grant states the same fact twice, and
        // empty/none alone stay read-only.
        assert_eq!(parse_tools_flag("").unwrap(), RoleScope::read_only());
        assert_eq!(parse_tools_flag("none").unwrap(), RoleScope::read_only());
        assert_eq!(
            parse_tools_flag("none,none").unwrap(),
            RoleScope::read_only()
        );
        assert_eq!(
            parse_tools_flag("patch").unwrap(),
            RoleScope::new(true, false)
        );
        assert_eq!(
            parse_tools_flag("verify,patch").unwrap(),
            RoleScope::new(true, true)
        );
        assert_eq!(
            parse_tools_flag("patch,patch").unwrap(),
            RoleScope::new(true, false)
        );
        assert!(parse_tools_flag("bogus").is_err());
    }

    fn temp_root(tag: &str) -> PathBuf {
        // Unique per call and per process: a tag-only root is
        // shared by concurrent test processes, and the remove
        // below would delete it under the other process.
        static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let dir = std::env::temp_dir().join(format!(
            "va-auto-resume-test-{tag}-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join(".ai")).unwrap();
        dir
    }

    #[cfg(unix)]
    #[test]
    fn seed_model_combo_never_writes_through_dangling_symlink() {
        // ADR-214: a dangling combo symlink used to fail
        // `exists()` and then receive the seed write outside
        // the workspace; a symlinked example was read whole.
        let root = temp_root("seed-symlink");
        let outside = std::env::temp_dir().join(format!("va-seed-outside-{}", std::process::id()));
        let _ = std::fs::remove_file(&outside);
        std::os::unix::fs::symlink(&outside, root.join(".ai/model_combo.txt")).unwrap();
        seed_model_combo(&root);
        assert!(!outside.exists(), "seed wrote through dangling symlink");
        assert!(
            std::fs::symlink_metadata(root.join(".ai/model_combo.txt"))
                .unwrap()
                .file_type()
                .is_symlink(),
            "seed must leave the seeded symlink untouched"
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[cfg(unix)]
    #[test]
    fn companion_spawn_never_trusts_the_workspace() {
        // ADR-215: `up` executed `<workspace>/portable_data/
        // bin/vibe-router`, the workspace-relative sibling
        // build, and any exe-dir candidate canonicalising
        // into the checkout. Candidates now come only from
        // the install directory, and a canonical path inside
        // the workspace is refused however it was named.
        use std::os::unix::fs::PermissionsExt;
        let root = temp_root("companion-root");
        let install = temp_root("companion-install");
        let plant = |path: &Path| {
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(path, "#!/bin/sh\n").unwrap();
            std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o755)).unwrap();
        };
        // Seeded in the workspace, in both old shapes.
        plant(&root.join("portable_data/bin/vibe-router"));
        plant(&root.join("vibe-router"));
        // The candidate list never names the workspace.
        let candidates = companion_candidates(Some(&install), "vibe-router");
        assert!(
            candidates.iter().all(|c| c.starts_with(&install)),
            "{candidates:?}"
        );
        assert_eq!(trusted_companion(&root, &candidates), None);
        // An install-dir symlink into the workspace refuses.
        std::os::unix::fs::symlink(
            root.join("portable_data/bin/vibe-router"),
            install.join("vibe-router"),
        )
        .unwrap();
        assert_eq!(trusted_companion(&root, &candidates), None);
        // A real install-dir binary outside the workspace is
        // the one trusted shape (portable layout included).
        std::fs::remove_file(install.join("vibe-router")).unwrap();
        plant(&install.join("portable_data/bin/vibe-router"));
        assert_eq!(
            trusted_companion(&root, &candidates),
            Some(
                install
                    .join("portable_data/bin/vibe-router")
                    .canonicalize()
                    .unwrap()
            )
        );
        // Assembly dropped into the checkout: its own
        // directory is inside the root, so nothing beside it
        // is trusted either.
        let inside = companion_candidates(Some(&root), "vibe-router");
        assert_eq!(trusted_companion(&root, &inside), None);
        let _ = std::fs::remove_dir_all(&root);
        let _ = std::fs::remove_dir_all(&install);
    }

    /// A terminal result with the given error text/kind, for driving
    /// the loop without a run.
    fn scripted_result(
        status: &str,
        error: Option<&str>,
        error_kind: Option<&str>,
    ) -> AgentRunResult {
        AgentRunResult {
            status: status.to_string(),
            mode: "code".to_string(),
            run_id: "run-test".to_string(),
            models_used: BTreeMap::new(),
            steps: 0,
            patches: 0,
            verifications: 0,
            judge_rejections: 0,
            cost_micros: 0,
            duration_ms: 0,
            files_touched: Vec::new(),
            answer: None,
            error: error.map(str::to_string),
            error_kind: error_kind.map(str::to_string),
            stop_reason: va_harness::engine::StopReason::Other,
            budget_kind: None,
            failure_category: None,
            resumable: false,
            next_action: va_harness::engine::NextAction::Inspect,
            next_action_detail: "inspect the error, fix the cause, then start a fresh run"
                .to_string(),
            estimated_cost_micros: None,
            cost_estimate_basis: None,
            escalate_tournament: false,
            auto_resume_attempts: 0,
            model_calls: None,
            prompt_bytes: None,
            usage_by_role: None,
            cost_state: va_harness::receipt::CostState::Unknown,
            measured_cost_micros: None,
            unknown_cost_calls: None,
        }
    }

    fn retryable_result() -> AgentRunResult {
        scripted_result("error", Some("read: timed out"), Some("error"))
    }

    fn ok_result() -> AgentRunResult {
        scripted_result("ok", None, None)
    }

    fn abort_result() -> AgentRunResult {
        scripted_result(
            "error",
            Some("aborted: the ticket needs a file that does not exist"),
            Some("error"),
        )
    }

    #[test]
    fn auto_resume_retries_twice_then_succeeds() {
        // The loop test the brief asks for: fail twice on a retryable
        // error, then succeed. No subprocess is spawned here — the
        // retry closure is the seam the real handler fills with
        // spawn-a-plain-resume-child + reload-the-record, and the
        // scripted closure stands in for two child attempts that each
        // wrote a retryable failure, then one that succeeded.
        let mut scripted = vec![retryable_result(), ok_result()].into_iter();
        let (result, attempts) = run_with_auto_resume(retryable_result(), 3, || scripted.next());
        assert_eq!(result.status, "ok");
        assert_eq!(attempts, 2);
        assert!(scripted.next().is_none(), "no further retry was made");
    }

    #[test]
    fn auto_resume_does_not_retry_an_explicit_abort() {
        let mut calls = 0;
        let (result, attempts) = run_with_auto_resume(abort_result(), 3, || {
            calls += 1;
            Some(ok_result())
        });
        assert_eq!(attempts, 0);
        assert_eq!(calls, 0, "an explicit abort must not spawn a retry");
        assert_eq!(
            result.error.as_deref(),
            Some("aborted: the ticket needs a file that does not exist")
        );
    }

    #[test]
    fn auto_resume_zero_is_plain_resume() {
        let mut calls = 0;
        let (result, attempts) = run_with_auto_resume(retryable_result(), 0, || {
            calls += 1;
            Some(ok_result())
        });
        assert_eq!(attempts, 0);
        assert_eq!(calls, 0, "N=0 must not retry even a retryable error");
        assert_eq!(result.status, "error");
    }

    #[test]
    fn auto_resume_stops_when_a_retry_cannot_run() {
        // The retry closure returns None when the child could not be
        // spawned or the record could not be re-read: the loop stops
        // and the last result stands, with no attempt counted.
        let (result, attempts) = run_with_auto_resume(retryable_result(), 3, || None);
        assert_eq!(attempts, 0);
        assert_eq!(result.status, "error");
        assert_eq!(result.error.as_deref(), Some("read: timed out"));
    }

    #[test]
    fn auto_resume_stops_at_the_cap() {
        let mut calls = 0;
        let (result, attempts) = run_with_auto_resume(retryable_result(), 3, || {
            calls += 1;
            Some(retryable_result())
        });
        assert_eq!(attempts, 3, "at most N additional attempts");
        assert_eq!(calls, 3);
        assert_eq!(result.status, "error", "still failing after the cap");
    }

    #[test]
    fn strip_auto_resume_flag_drops_both_spellings() {
        let os = |items: &[&str]| {
            items
                .iter()
                .map(std::ffi::OsString::from)
                .collect::<Vec<_>>()
        };
        assert_eq!(
            strip_auto_resume_flag(os(&[
                "agent",
                "resume",
                "run-1",
                "--auto-resume",
                "2",
                "--json"
            ])),
            os(&["agent", "resume", "run-1", "--json"])
        );
        assert_eq!(
            strip_auto_resume_flag(os(&[
                "resume",
                "run-1",
                "--auto-resume=3",
                "--max-steps",
                "5"
            ])),
            os(&["resume", "run-1", "--max-steps", "5"])
        );
        assert_eq!(
            strip_auto_resume_flag(os(&["resume", "run-1"])),
            os(&["resume", "run-1"])
        );
        // ADR-225: after a bare `--` the spelling is a positional
        // run id, not the flag; it and the separator survive.
        assert_eq!(
            strip_auto_resume_flag(os(&["resume", "--auto-resume", "2", "--", "--auto-resume"])),
            os(&["resume", "--", "--auto-resume"])
        );
    }

    #[cfg(unix)]
    #[test]
    fn strip_auto_resume_flag_keeps_non_utf8_arguments_byte_exact() {
        // ADR-225: a non-UTF-8 `--root` path is accepted by clap
        // (PathBuf); the auto-resume replay used `env::args()`,
        // which panics on it. The strip must carry the bytes
        // through untouched and still drop the flag.
        use std::os::unix::ffi::OsStringExt;
        let root = std::ffi::OsString::from_vec(b"/tmp/ws-\xff".to_vec());
        let args = vec![
            std::ffi::OsString::from("--root"),
            root.clone(),
            std::ffi::OsString::from("resume"),
            std::ffi::OsString::from("run-1"),
            std::ffi::OsString::from("--auto-resume=2"),
        ];
        assert_eq!(
            strip_auto_resume_flag(args),
            vec![
                std::ffi::OsString::from("--root"),
                root,
                std::ffi::OsString::from("resume"),
                std::ffi::OsString::from("run-1"),
            ]
        );
    }

    /// A minimal Parser around the real subcommand enum, so the
    /// `--auto-resume` range is tested at parse time exactly as the
    /// binaries parse it.
    #[derive(clap::Parser)]
    struct TestCli {
        #[command(subcommand)]
        cmd: AgentCommand,
    }

    fn parse_resume_auto_resume(args: &[&str]) -> Result<u8, clap::Error> {
        let mut full = vec!["va"];
        full.extend_from_slice(args);
        let cli = TestCli::try_parse_from(full)?;
        match cli.cmd {
            AgentCommand::Resume { auto_resume, .. } => Ok(auto_resume),
            _ => panic!("expected a resume subcommand"),
        }
    }

    #[test]
    fn resume_rejects_auto_resume_above_three_at_parse_time() {
        let err = parse_resume_auto_resume(&["resume", "run-1", "--auto-resume", "4"]).unwrap_err();
        assert_eq!(err.kind(), clap::error::ErrorKind::ValueValidation);
        assert_eq!(
            parse_resume_auto_resume(&["resume", "run-1", "--auto-resume", "3"]).unwrap(),
            3
        );
        assert_eq!(
            parse_resume_auto_resume(&["resume", "run-1"]).unwrap(),
            0,
            "no flag means plain resume"
        );
    }

    #[test]
    fn call_timeout_ms_flag_parses_on_every_run_surface() {
        // ADR-065: --call-timeout-ms on run / plan-preview / plan-run /
        // resume (run-wide override) and roles-set (per-role). The
        // 10000..=600000 range is validated in the harness / role-map
        // parser as a structured invalid_limit refusal, exactly like
        // --max-tokens, so an out-of-range value still parses here.
        let cli =
            TestCli::try_parse_from(["va", "run", "--task", "x", "--call-timeout-ms", "30000"])
                .unwrap();
        match cli.cmd {
            AgentCommand::Run {
                call_timeout_ms, ..
            } => assert_eq!(call_timeout_ms, Some(30_000)),
            _ => panic!("expected a run subcommand"),
        }
        let cli = TestCli::try_parse_from([
            "va",
            "plan-preview",
            "--steps",
            "[]",
            "--call-timeout-ms",
            "30000",
        ])
        .unwrap();
        match cli.cmd {
            AgentCommand::PlanPreview {
                call_timeout_ms, ..
            } => assert_eq!(call_timeout_ms, Some(30_000)),
            _ => panic!("expected a plan-preview subcommand"),
        }
        let cli =
            TestCli::try_parse_from(["va", "plan-run", "plan-1", "--call-timeout-ms", "30000"])
                .unwrap();
        match cli.cmd {
            AgentCommand::PlanRun {
                call_timeout_ms, ..
            } => assert_eq!(call_timeout_ms, Some(30_000)),
            _ => panic!("expected a plan-run subcommand"),
        }
        let cli = TestCli::try_parse_from(["va", "resume", "run-1", "--call-timeout-ms", "30000"])
            .unwrap();
        match cli.cmd {
            AgentCommand::Resume {
                call_timeout_ms, ..
            } => assert_eq!(call_timeout_ms, Some(30_000)),
            _ => panic!("expected a resume subcommand"),
        }
        let cli = TestCli::try_parse_from([
            "va",
            "roles-set",
            "--role",
            "code",
            "--model",
            "m",
            "--call-timeout-ms",
            "60000",
        ])
        .unwrap();
        match cli.cmd {
            AgentCommand::RolesSet {
                call_timeout_ms, ..
            } => assert_eq!(call_timeout_ms, Some(60_000)),
            _ => panic!("expected a roles-set subcommand"),
        }
        // No flag: no override, the role map / default decides.
        let cli = TestCli::try_parse_from(["va", "run", "--task", "x"]).unwrap();
        match cli.cmd {
            AgentCommand::Run {
                call_timeout_ms, ..
            } => assert_eq!(call_timeout_ms, None),
            _ => panic!("expected a run subcommand"),
        }
    }

    #[test]
    fn doctor_probe_flags_parse_fail_closed() {
        // Plain doctor: no probe, no timeout — unchanged surface.
        let cli = TestCli::try_parse_from(["va", "doctor"]).unwrap();
        match cli.cmd {
            AgentCommand::Doctor {
                probe,
                probe_timeout_ms,
                models_timeout_ms,
                json,
                ..
            } => {
                assert!(!probe);
                assert_eq!(probe_timeout_ms, None);
                assert_eq!(models_timeout_ms, None);
                assert!(!json);
            }
            _ => panic!("expected a doctor subcommand"),
        }
        // --probe with an explicit timeout parses.
        let cli = TestCli::try_parse_from([
            "va",
            "doctor",
            "--probe",
            "--probe-timeout-ms",
            "5000",
            "--json",
        ])
        .unwrap();
        match cli.cmd {
            AgentCommand::Doctor {
                probe,
                probe_timeout_ms,
                models_timeout_ms,
                json,
                ..
            } => {
                assert!(probe);
                assert_eq!(probe_timeout_ms, Some(5_000));
                assert_eq!(models_timeout_ms, None);
                assert!(json);
            }
            _ => panic!("expected a doctor subcommand"),
        }
        // A timeout without --probe, and out-of-range timeouts, are
        // refused at parse time — never silently ignored or clamped.
        assert!(TestCli::try_parse_from(["va", "doctor", "--probe-timeout-ms", "5000"]).is_err());
        assert!(
            TestCli::try_parse_from(["va", "doctor", "--probe", "--probe-timeout-ms", "99"])
                .is_err()
        );
        assert!(TestCli::try_parse_from([
            "va",
            "doctor",
            "--probe",
            "--probe-timeout-ms",
            "300001"
        ])
        .is_err());
    }

    #[test]
    fn doctor_local_offer_flags_parse_and_conflict() {
        // ADR-113: exactly one explicit answer at a time.
        for (flag, want) in [
            ("--accept-local", (true, false, false)),
            ("--decline-local", (false, true, false)),
            ("--reset-local-offer", (false, false, true)),
        ] {
            let cli = TestCli::try_parse_from(["va", "doctor", flag]).unwrap();
            match cli.cmd {
                AgentCommand::Doctor {
                    accept_local,
                    decline_local,
                    reset_local_offer,
                    ..
                } => assert_eq!(
                    (accept_local, decline_local, reset_local_offer),
                    want,
                    "{flag}"
                ),
                _ => panic!("expected a doctor subcommand"),
            }
        }
        assert!(
            TestCli::try_parse_from(["va", "doctor", "--accept-local", "--decline-local"]).is_err()
        );
        assert!(TestCli::try_parse_from([
            "va",
            "doctor",
            "--decline-local",
            "--reset-local-offer"
        ])
        .is_err());
    }

    #[test]
    fn models_timeout_flag_parses_fail_closed_on_doctor_and_models() {
        // ADR-073: --models-timeout-ms on doctor and models; absent
        // means no override (environment, then the 900 ms default).
        let cli = TestCli::try_parse_from(["va", "doctor", "--models-timeout-ms", "5000"]).unwrap();
        match cli.cmd {
            AgentCommand::Doctor {
                models_timeout_ms, ..
            } => assert_eq!(models_timeout_ms, Some(5_000)),
            _ => panic!("expected a doctor subcommand"),
        }
        let cli = TestCli::try_parse_from(["va", "models", "--models-timeout-ms", "5000"]).unwrap();
        match cli.cmd {
            AgentCommand::Models {
                models_timeout_ms, ..
            } => assert_eq!(models_timeout_ms, Some(5_000)),
            _ => panic!("expected a models subcommand"),
        }
        let cli = TestCli::try_parse_from(["va", "models"]).unwrap();
        match cli.cmd {
            AgentCommand::Models {
                models_timeout_ms, ..
            } => assert_eq!(models_timeout_ms, None),
            _ => panic!("expected a models subcommand"),
        }
        // Out-of-range and malformed values are refused at parse
        // time — never silently clamped or defaulted.
        for argv in [
            vec!["va", "doctor", "--models-timeout-ms", "99"],
            vec!["va", "doctor", "--models-timeout-ms", "30001"],
            vec!["va", "models", "--models-timeout-ms", "99"],
            vec!["va", "models", "--models-timeout-ms", "30001"],
            vec!["va", "models", "--models-timeout-ms", "5s"],
            vec!["va", "models", "--models-timeout-ms", "-5"],
        ] {
            assert!(TestCli::try_parse_from(argv.clone()).is_err(), "{argv:?}");
        }
    }

    #[test]
    fn resume_with_auto_resume_zero_runs_plain_resume_once() {
        // Handler-level: a real mock run, capped at 1 step so it ends
        // in error and is resumable, resumed through `run_agent` with
        // `--auto-resume 0` — exactly one resume, no child spawned.
        let _guard = RUN_GUARD.lock().unwrap_or_else(|e| e.into_inner());
        let root = temp_root("handler-zero");
        std::fs::write(root.join("README.md"), "# Title\n\nSome text.\n").unwrap();
        let first = run_agent_task(
            &root,
            AgentRunRequest {
                task: "add nothing".to_string(),
                mode: ExecutionMode::Code,
                offline_mock: true,
                max_steps: Some(1),
                ..Default::default()
            },
        );
        assert_eq!(first.status, "error", "error: {:?}", first.error);
        let run_id = first.run_id.clone();
        let _ = run_agent(
            &root,
            None,
            &AgentCommand::Resume {
                run_id: run_id.clone(),
                max_steps: Some(5),
                run_timeout_ms: None,
                max_cost_micros: None,
                max_tokens: None,
                call_timeout_ms: None,
                stream_jsonl: false,
                router_token: None,
                router_api_key: None,
                wait_ms: None,
                auto_resume: 0,
                json: true,
                full: false,
            },
            &Style::plain(),
        );
        let record = load_record(&root, &run_id).unwrap();
        assert_eq!(record.resumes, 1, "exactly one resume, no auto-retry");
        assert_eq!(
            record.status,
            va_harness::agent_runs::RunStatus::Ok,
            "the resumed run completed"
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn one_page_receipt_caps_lines_and_bytes_and_keeps_unknown_cost() {
        // ADR-493, wave 408: the human receipt fits one page
        // (40 lines / 4096 bytes), omissions are counted with
        // the full-record command named, the next-action line
        // survives, and unknown cost stays unknown, not $0.
        let mut lines: Vec<String> = vec![
            "run run-x — ok (code)".to_string(),
            "  cost: unknown (3 call(s) unpriced — not $0)".to_string(),
        ];
        for index in 0..80 {
            lines.push(format!("  detail line {index} {}", "x".repeat(80)));
        }
        lines.push("  next action: none_complete — done".to_string());
        let page = cap_one_page_receipt(lines);
        assert!(page.lines().count() <= RECEIPT_MAX_LINES, "{page}");
        assert!(page.len() <= RECEIPT_MAX_BYTES, "{} bytes", page.len());
        assert!(page.contains("one-page receipt:"), "{page}");
        assert!(
            page.contains("runs summary <run-id> --json --full"),
            "{page}"
        );
        assert!(page.contains("next action: none_complete"), "{page}");
        assert!(
            page.contains("unknown (3 call(s) unpriced — not $0)"),
            "{page}"
        );
        assert!(!page.contains("cost: 0"), "{page}");
        // A short story passes through untouched.
        let short = cap_one_page_receipt(vec!["run a".to_string(), "  cost: 5 µ$".to_string()]);
        assert_eq!(short, "run a\n  cost: 5 µ$");
    }

    #[test]
    fn human_runs_list_bounded_keeps_newest_and_counts_omitted() {
        // ADR-632: the human runs list grew with the
        // registry unbounded (seeded fixture on the shipped
        // binary: 201 runs, 20,058 bytes). The default
        // renders inside 8192 bytes keeping the newest rows
        // by created_at_ms (id order reverses age here),
        // omission counted with the full retrieval named;
        // a small list and an explicit full list render
        // byte-identical to the unbounded list.
        let rows: Vec<serde_json::Value> = (0..200u64)
            .map(|i| {
                serde_json::json!({
                    "run_id": format!("run-list-{:03}", 199 - i),
                    "mode": "code",
                    "status": "ok",
                    "steps": 1,
                    "cost_label": "0 µ$ (measured: no wire calls)",
                    "created_at_ms": 1_700_000_000_000u64 + i * 1000,
                })
            })
            .collect();
        let bounded = render_runs_list_human(
            &rows,
            &[],
            None,
            None,
            ("inspect_run", "inspect a run"),
            false,
            "vibe-assembly-agent runs --full",
        );
        assert!(
            bounded.len() <= RUNS_LIST_MAX_BYTES,
            "bounded human list {} bytes over budget",
            bounded.len()
        );
        assert!(bounded.contains("run-list-000"), "newest kept: {bounded}");
        assert!(!bounded.contains("run-list-199"), "oldest shed: {bounded}");
        let kept = bounded.matches("step(s)").count();
        assert!(kept > 0 && kept < 200, "{bounded}");
        assert!(
            bounded.contains(&format!("{} older run(s) omitted", 200 - kept)),
            "{bounded}"
        );
        assert!(
            bounded.contains("vibe-assembly-agent runs --full"),
            "{bounded}"
        );
        assert!(bounded.contains("next action: inspect_run"), "{bounded}");
        // Full is exact and a small list is untouched.
        let full = render_runs_list_human(
            &rows,
            &[],
            None,
            None,
            ("inspect_run", "inspect a run"),
            true,
            "vibe-assembly-agent runs --full",
        );
        assert_eq!(full.matches("step(s)").count(), 200);
        assert!(!full.contains("omitted"), "{full}");
        let small = render_runs_list_human(
            &rows[..2],
            &[],
            None,
            None,
            ("inspect_run", "inspect a run"),
            false,
            "vibe-assembly-agent runs --full",
        );
        assert_eq!(
            small,
            render_runs_list_human(
                &rows[..2],
                &[],
                None,
                None,
                ("inspect_run", "inspect a run"),
                true,
                "vibe-assembly-agent runs --full",
            )
        );
    }

    #[test]
    fn human_savings_meter_bounded_keeps_newest_and_counts_omitted() {
        // ADR-634: the human savings meter grew with the
        // registry unbounded (seeded fixture on the shipped
        // binary: 201 runs, 48,015 bytes). The default
        // renders inside 8192 bytes keeping the newest
        // entries by finished_at_ms (id order reverses age
        // here), the whole-period label and baseline always
        // stated, omission counted with the full retrieval
        // named; a small meter and an explicit full meter
        // render byte-identical to the unbounded meter.
        use va_harness::agent_runs::{SavingsEntry, SavingsMeter};
        use va_harness::receipt::SavingsEstimate;
        let entry = |i: u64| SavingsEntry {
            run_id: format!("run-sav-{:03}", 199 - i),
            status: "ok".to_string(),
            finished_at_ms: 1_700_000_000_000 + i * 1000,
            savings: SavingsEstimate::from_split(1, 1000, 100, 2, 8000, 200),
        };
        let meter = SavingsMeter {
            period: "all".to_string(),
            entries: (0..200u64).map(entry).collect(),
            excluded_unknown_usage: 0,
            excluded_unreadable_records: 0,
            registry_error: None,
            totals: SavingsEstimate::from_split(200, 200_000, 20_000, 400, 1_600_000, 40_000),
            baseline_method: "context-transfer proxy".to_string(),
            kind: "estimate".to_string(),
        };
        let retrieval = "vibe-assembly-agent runs savings --period all --full";
        let bounded = render_savings_human(&meter, false, retrieval);
        assert!(
            bounded.len() <= RUNS_LIST_MAX_BYTES,
            "bounded human meter {} bytes over budget",
            bounded.len()
        );
        assert!(bounded.contains("run-sav-000"), "newest kept: {bounded}");
        assert!(!bounded.contains("run-sav-199"), "oldest shed: {bounded}");
        let kept = bounded.matches("boss/coder split").count();
        assert!(kept > 0 && kept < 200, "{bounded}");
        assert!(
            bounded.contains(&format!("{} older entries omitted", 200 - kept)),
            "{bounded}"
        );
        assert!(bounded.contains(retrieval), "{bounded}");
        // The label still states the whole period.
        assert!(bounded.contains("(200 run(s)"), "{bounded}");
        assert!(bounded.contains("baseline method:"), "{bounded}");
        // Full is exact and a small meter is untouched.
        let full = render_savings_human(&meter, true, retrieval);
        assert_eq!(full.matches("boss/coder split").count(), 200);
        assert!(!full.contains("omitted"), "{full}");
        let mut small = meter.clone();
        small.entries.truncate(2);
        assert_eq!(
            render_savings_human(&small, false, retrieval),
            render_savings_human(&small, true, retrieval)
        );
    }

    #[test]
    fn human_run_summary_bounded_keeps_newest_files_and_counts_omitted() {
        // ADR-635: the human run summary printed the whole
        // error and files list unbounded (fixture at the
        // ADR-631 scale, measured on the shipped code:
        // 2,400-byte error beside 200 files = 10,831 printed
        // bytes, against human status 7,598 on the same
        // scale). The default now renders inside 8192
        // printed bytes keeping the newest files, counting
        // the omission and naming the exact retrieval, with
        // identity/stop_reason/resumable/next_action stated;
        // a small summary and an explicit full summary render
        // byte-identical to the unbounded summary.
        let mut result = scripted_result("error", Some(&"e".repeat(2400)), None);
        result.files_touched = (0..200)
            .map(|i| format!("crates/va-harness/src/module_{i:03}_file.rs"))
            .collect();
        result.stop_reason = va_harness::engine::StopReason::VerificationFailed;
        result.resumable = true;
        result.next_action = va_harness::engine::NextAction::FixTaskThenResume;
        result.next_action_detail =
            "fix the failing gate, then run `vibe-assembly-agent resume run-test`".to_string();
        let style = Style::plain();
        let printed = |(stdout, stderr): &(String, Option<String>)| {
            stdout.len() + stderr.as_ref().map_or(0, |line| line.len() + 1)
        };
        let bounded = render_run_summary_human(&result, ExecutionMode::Code, &style, false);
        assert!(
            printed(&bounded) <= RUNS_LIST_MAX_BYTES,
            "bounded human summary {} bytes over budget",
            printed(&bounded)
        );
        assert!(
            bounded.0.contains("module_199"),
            "newest kept: {}",
            bounded.0
        );
        assert!(
            !bounded.0.contains("module_000"),
            "oldest shed: {}",
            bounded.0
        );
        let kept = bounded.0.matches("module_").count();
        assert!(kept > 0 && kept < 200, "{}", bounded.0);
        assert!(
            bounded
                .0
                .contains(&format!("{} file(s) omitted", 200 - kept)),
            "{}",
            bounded.0
        );
        assert!(
            bounded
                .0
                .contains("vibe-assembly-agent status run-test --json --full"),
            "{}",
            bounded.0
        );
        assert!(
            bounded.0.contains(
                "run run-test · stop reason: verification_failed · resumable: yes · next action: fix_task_then_resume"
            ),
            "{}",
            bounded.0
        );
        // The error prefix survives whole at this scale:
        // the files list is the largest detail and sheds
        // first.
        assert!(bounded
            .1
            .as_deref()
            .unwrap_or_default()
            .contains(&"e".repeat(2400)));
        // Full is exact and a small summary is untouched.
        let full = render_run_summary_human(&result, ExecutionMode::Code, &style, true);
        assert!(printed(&full) > RUNS_LIST_MAX_BYTES);
        assert_eq!(full.0.matches("module_").count(), 200);
        assert!(!full.0.contains("omitted"), "{}", full.0);
        let mut small = result.clone();
        small.error = Some("boom".to_string());
        small.files_touched.truncate(2);
        assert_eq!(
            render_run_summary_human(&small, ExecutionMode::Code, &style, false),
            render_run_summary_human(&small, ExecutionMode::Code, &style, true)
        );
    }

    #[test]
    fn human_run_summary_never_sheds_answer_or_unretrievable_error() {
        // ADR-635: the answer has no exact later retrieval
        // (ADR-633), so a chat answer larger than the budget
        // stays whole and over, with only the retrievable
        // files shed and counted; a pre-start refusal (no
        // run id) likewise keeps its whole error, since no
        // status read can retrieve it.
        let style = Style::plain();
        let mut result = scripted_result("ok", None, None);
        result.answer = Some("a".repeat(12_000));
        result.files_touched = (0..200)
            .map(|i| format!("crates/va-harness/src/module_{i:03}_file.rs"))
            .collect();
        let bounded = render_run_summary_human(&result, ExecutionMode::Chat, &style, false);
        assert!(bounded.0.contains(&"a".repeat(12_000)), "answer whole");
        assert_eq!(bounded.0.matches("module_").count(), 0, "{}", bounded.0);
        assert!(bounded.0.contains("200 file(s) omitted"), "{}", bounded.0);
        assert!(bounded.0.len() > RUNS_LIST_MAX_BYTES, "stays over, stated");
        let mut refused = scripted_result("refused", Some(&"x".repeat(12_000)), None);
        refused.run_id = String::new();
        assert_eq!(
            render_run_summary_human(&refused, ExecutionMode::Code, &style, false),
            render_run_summary_human(&refused, ExecutionMode::Code, &style, true)
        );
    }

    #[test]
    fn human_status_bounded_sheds_largest_detail_and_counts_omitted() {
        // ADR-636: the human status printed the whole
        // task, error, and models list unbounded (seeded
        // fixture on the shipped binary: 9,600-byte task,
        // 4,800-byte error, 20 long model entries =
        // 17,346 bytes, against the human summary 3,467
        // and run story 344 on the same record, so this
        // residual was the larger measured loss). The
        // default now renders inside 8192 bytes shedding
        // largest detail first, counting every omission
        // and naming the exact retrieval, with identity,
        // counters, stop reason, and next action stated;
        // a small status and an explicit full status
        // render byte-identical to the unbounded status.
        let task = "t".repeat(9600);
        let error = "e".repeat(4800);
        let status = HumanStatus {
            run_id: "run-551fixture",
            status: "error",
            task: &task,
            current_step: 3,
            patches: 1,
            verifications: 1,
            cost_label: "0 µ$ (measured: no wire calls)".to_string(),
            elapsed_ms: 1000,
            steering_queued: 0,
            steering_pending: None,
            steering_error: None,
            current_action: Some("done"),
            models: (0..20)
                .map(|i| format!("role{i:02}={}", "m".repeat(120)))
                .collect(),
            error: Some(&error),
            resumes: 0,
            stop_reason: "verification_failed".to_string(),
            next_action: "fix_task_then_resume".to_string(),
            next_action_detail: "fix the failing gate, then resume",
        };
        let style = Style::plain();
        let bounded = render_status_human(&status, &style, false);
        assert!(
            bounded.len() <= RUNS_LIST_MAX_BYTES,
            "bounded human status {} bytes over budget",
            bounded.len()
        );
        assert!(bounded.contains("run run-551fixture"), "{bounded}");
        assert!(bounded.contains("step 3 · 1 patch(es)"), "{bounded}");
        assert!(bounded.contains("task byte(s) omitted"), "{bounded}");
        assert!(
            bounded.contains("vibe-assembly-agent status run-551fixture --full"),
            "{bounded}"
        );
        assert!(
            bounded.contains("stop reason: verification_failed"),
            "{bounded}"
        );
        assert!(
            bounded.contains("next action: fix_task_then_resume"),
            "{bounded}"
        );
        // Full is exact and a small status is untouched.
        let full = render_status_human(&status, &style, true);
        assert!(full.len() > RUNS_LIST_MAX_BYTES);
        assert!(full.contains(&task), "full task whole");
        assert!(full.contains(&error), "full error whole");
        assert!(!full.contains("omitted"), "{full}");
        let small = HumanStatus {
            task: "fix the thing",
            error: Some("boom"),
            models: vec!["code=model-a".to_string()],
            ..HumanStatus {
                run_id: status.run_id,
                status: status.status,
                task: status.task,
                current_step: status.current_step,
                patches: status.patches,
                verifications: status.verifications,
                cost_label: status.cost_label.clone(),
                elapsed_ms: status.elapsed_ms,
                steering_queued: 0,
                steering_pending: None,
                steering_error: None,
                current_action: status.current_action,
                models: Vec::new(),
                error: None,
                resumes: 0,
                stop_reason: status.stop_reason.clone(),
                next_action: status.next_action.clone(),
                next_action_detail: status.next_action_detail,
            }
        };
        assert_eq!(
            render_status_human(&small, &style, false),
            render_status_human(&small, &style, true)
        );
    }

    #[test]
    fn human_status_bounded_sheds_models_tail_and_counts_omitted() {
        // ADR-636: when the models list is the largest
        // detail it sheds from the tail, counted, while
        // the first entries and the structured ending
        // survive; a next-action detail larger than the
        // budget is never shed, so that status stays over
        // with the omission stated rather than truncating
        // the exact next move.
        let style = Style::plain();
        let base = |models: Vec<String>, detail: &'static str| HumanStatus {
            run_id: "run-models",
            status: "ok",
            task: "fix the thing",
            current_step: 1,
            patches: 1,
            verifications: 1,
            cost_label: "0 µ$ (measured: no wire calls)".to_string(),
            elapsed_ms: 10,
            steering_queued: 0,
            steering_pending: None,
            steering_error: None,
            current_action: Some("done"),
            models,
            error: None,
            resumes: 0,
            stop_reason: "completed".to_string(),
            next_action: "none_complete".to_string(),
            next_action_detail: detail,
        };
        let models: Vec<String> = (0..200)
            .map(|i| format!("role{i:03}={}", "m".repeat(60)))
            .collect();
        let bounded = render_status_human(&base(models, "nothing left"), &style, false);
        assert!(
            bounded.len() <= RUNS_LIST_MAX_BYTES,
            "bounded human status {} bytes over budget",
            bounded.len()
        );
        assert!(bounded.contains("role000="), "first kept: {bounded}");
        assert!(!bounded.contains("role199="), "tail shed: {bounded}");
        let kept = bounded.matches("role").count();
        assert!(kept > 0 && kept < 200, "{bounded}");
        assert!(
            bounded.contains(&format!("{} model(s) omitted", 200 - kept)),
            "{bounded}"
        );
        let detail: &'static str = Box::leak("d".repeat(12_000).into_boxed_str());
        let over = render_status_human(&base(Vec::new(), detail), &style, false);
        assert!(over.contains(detail), "next move whole");
        assert!(over.len() > RUNS_LIST_MAX_BYTES, "stays over, stated");
        assert!(over.contains("task byte(s) omitted"), "{over}");
    }

    #[test]
    fn human_plan_surfaces_bounded_shed_largest_detail_and_count_omitted() {
        // ADR-637: the human plan record printed every
        // step task unbounded (seeded 50-step fixture on
        // the shipped binary: 21,513 bytes), the human
        // result every step error, and the human preview
        // every cost basis/refusal message. Each default
        // now fits 8192 printed bytes shedding largest
        // detail first, with every step's identity/state
        // and the next action stated, every omission
        // counted, and the exact retrieval named; a small
        // surface and an explicit full surface render
        // byte-identical to the unbounded surface.
        use va_harness::agent_plan::{
            PlanRecord, PlanRunResult, PlanStatus, PlanStepPreview, PlanStepRecord, PlanStepResult,
            PlanStepStatus,
        };
        let task = "t".repeat(389);
        let plan = PlanRecord {
            plan_id: "plan-552fixture".to_string(),
            status: PlanStatus::Pending,
            steps: (1..=50)
                .map(|i| PlanStepRecord {
                    id: format!("step-{i}"),
                    role: "code".to_string(),
                    task: task.clone(),
                    mode: None,
                    status: PlanStepStatus::Pending,
                    run_id: None,
                    cost_micros: 0,
                    files_touched: Vec::new(),
                    error: None,
                    error_kind: None,
                    outcome_summary: None,
                })
                .collect(),
            created_at_ms: 1,
            finished_at_ms: None,
            total_cost_micros: 0,
            files_touched: Vec::new(),
            error: None,
            error_kind: None,
        };
        let (_, detail) = plan.next_action();
        let bounded = render_plan_record_human(&plan, &detail, false);
        assert!(
            bounded.len() <= RUNS_LIST_MAX_BYTES,
            "bounded human plan record {} bytes over budget",
            bounded.len()
        );
        assert!(bounded.contains("plan plan-552fixture"), "{bounded}");
        assert!(bounded.contains("step-1 [code] Pending"), "{bounded}");
        assert!(bounded.contains("step-50 [code] Pending"), "{bounded}");
        assert!(bounded.contains("step task byte(s) omitted"), "{bounded}");
        assert!(
            bounded.contains("vibe-assembly-agent plan-status plan-552fixture --full"),
            "{bounded}"
        );
        assert!(bounded.contains(&format!("next: {detail}")), "{bounded}");
        let full = render_plan_record_human(&plan, &detail, true);
        assert!(full.len() > RUNS_LIST_MAX_BYTES);
        assert_eq!(full.matches(&task).count(), 50, "full tasks whole");
        assert!(!full.contains("omitted"), "{full}");
        // Result: step errors and the plan error shed,
        // identities and the next move stated.
        let result = PlanRunResult {
            plan_id: "plan-552fixture".to_string(),
            status: PlanStatus::Failed,
            steps: (1..=50)
                .map(|i| PlanStepResult {
                    step_id: format!("step-{i}"),
                    role: "code".to_string(),
                    status: if i == 50 {
                        PlanStepStatus::Failed
                    } else {
                        PlanStepStatus::Done
                    },
                    run_id: None,
                    cost_micros: 100,
                    files_touched: Vec::new(),
                    error: Some("e".repeat(400)),
                    error_kind: None,
                })
                .collect(),
            total_cost_micros: 5000,
            files_touched: Vec::new(),
            error: Some("p".repeat(1200)),
            error_kind: None,
        };
        let (_, detail) = result.next_action();
        let bounded = render_plan_result_human(&result, &detail, false);
        assert!(
            bounded.len() <= RUNS_LIST_MAX_BYTES,
            "bounded human plan result {} bytes over budget",
            bounded.len()
        );
        assert!(bounded.contains("step-50 [code] Failed"), "{bounded}");
        assert!(bounded.contains("error byte(s) omitted"), "{bounded}");
        assert!(
            bounded.contains("vibe-assembly-agent plan-status plan-552fixture --full"),
            "{bounded}"
        );
        let full = render_plan_result_human(&result, &detail, true);
        assert!(full.contains(&"p".repeat(1200)), "full error whole");
        assert!(!full.contains("omitted"), "{full}");
        // Preview: cost bases shed, verdicts stated.
        let previews: Vec<PlanStepPreview> = (1..=50)
            .map(|i| PlanStepPreview {
                step_id: format!("step-{i}"),
                role: "code".to_string(),
                task: task.clone(),
                mode: "code".to_string(),
                needs_caller: false,
                preview: Some(va_harness::agent_run::AgentRunPreview {
                    dry_run: true,
                    would_run: true,
                    mode: "code".to_string(),
                    task_preview: task.clone(),
                    task_truncated: false,
                    roles: Vec::new(),
                    max_steps: 50,
                    max_cost_micros: 0,
                    run_timeout_ms: 0,
                    max_depth: 1,
                    estimated_cost_micros: Some(0),
                    cost_estimate_basis: "b".repeat(400),
                    models_validated: Vec::new(),
                    files: va_harness::agent_run::PreviewFiles {
                        known: false,
                        files: Vec::new(),
                        note: String::new(),
                    },
                    would_call_models: false,
                    refusal: None,
                }),
            })
            .collect();
        let bounded = render_plan_preview_human(&previews, false);
        assert!(
            bounded.len() <= RUNS_LIST_MAX_BYTES,
            "bounded human plan preview {} bytes over budget",
            bounded.len()
        );
        assert!(
            bounded.contains("step-50 [code] code — would run"),
            "{bounded}"
        );
        assert!(
            bounded.contains("preview detail byte(s) omitted"),
            "{bounded}"
        );
        assert!(bounded.contains("plan-preview --full"), "{bounded}");
        let full = render_plan_preview_human(&previews, true);
        assert_eq!(full.matches(&"b".repeat(400)).count(), 50);
        assert!(!full.contains("omitted"), "{full}");
        // A small plan renders byte-identical either way.
        let mut small = plan.clone();
        small.steps.truncate(1);
        small.steps[0].task = "fix it".to_string();
        assert_eq!(
            render_plan_record_human(&small, &detail, false),
            render_plan_record_human(&small, &detail, true)
        );
    }

    #[test]
    fn runs_show_story_contains_status_steps_and_error() {
        let root = temp_root("show-failed");
        let mut record = RunRecord::new("run-show", "fix the thing", "code");
        record.status = RunStatus::Error;
        record.steps = 4;
        record.patches = 2;
        record.verifications = 1;
        record.cost_micros = 420;
        record.duration_ms = 1234;
        record.error = Some("cost cap exceeded for role `code`".to_string());
        record.error_kind = Some("cost_cap_exceeded".to_string());
        record.finished_at_ms = Some(record.started_at_ms);
        save_record(&root, &record).unwrap();
        {
            let mut session = Session::new();
            session.push(va_harness::session::NodeKind::Prompt {
                role: "user".to_string(),
                text: "fix the thing".to_string(),
            });
            session.commit().unwrap();
            save_checkpoint_session(&root, "run-show", &session).unwrap();
        }
        let summary = summarize_run(&root, "run-show").unwrap();
        let story = format_run_story(&record, &summary);
        assert!(story.contains("run run-show — error"), "{story}");
        assert!(story.contains("4 steps"), "{story}");
        assert!(
            story.contains("cost cap exceeded for role `code`"),
            "{story}"
        );
        assert!(story.contains("duration: 1234 ms"), "{story}");
        // ADR-061: runs show names the structured stop reason —
        // here derived from the stored error kind, since this
        // record predates the stored field.
        assert!(
            story.contains("stop reason: budget_exhausted (cost)"),
            "{story}"
        );
        // ADR-072: runs show renders the structured next action
        // with its concrete command (cost-cap death + checkpoint
        // = raise the cap, then resume this run id).
        assert!(
            story.contains("next action: raise_budget_then_resume — "),
            "{story}"
        );
        assert!(
            story.contains("vibe-assembly-agent resume run-show --max-cost-micros"),
            "{story}"
        );
        assert!(story.contains("resumable: yes"), "{story}");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn runs_show_story_surfaces_slice_receipts_and_unknown_cost() {
        // ADR-143: runs show prints per-slice receipts and
        // states unknown cost instead of a fake $0.
        use va_harness::receipt::{CostState, QuotaSignal, SliceReceipt};
        let root = temp_root("show-receipts");
        let mut record = RunRecord::new("run-show-receipts", "do a thing", "code");
        record.status = RunStatus::Error;
        record.error = Some("boom".to_string());
        record.finished_at_ms = Some(record.started_at_ms);
        save_record(&root, &record).unwrap();
        append_event(
            &root,
            "run-show-receipts",
            &AgentEvent::new(
                "run-show-receipts",
                1,
                10,
                AgentEventKind::ModelCall {
                    call_id: None,
                    role: "code".into(),
                    model: "coder:free".into(),
                    system_bytes: 100,
                    user_bytes: 900,
                    completion_bytes: 0,
                    latency_ms: 300,
                    succeeded: false,
                },
            ),
        );
        append_event(
            &root,
            "run-show-receipts",
            &AgentEvent::new(
                "run-show-receipts",
                1,
                11,
                AgentEventKind::SliceReceipt {
                    receipt: SliceReceipt {
                        step: 1,
                        action: "unfinished".into(),
                        outcome: "failed".into(),
                        models: vec!["coder:free".into()],
                        calls: 1,
                        failed_calls: 1,
                        prompt_bytes: 1_000,
                        completion_bytes: 0,
                        boss_calls: 0,
                        boss_prompt_bytes: 0,
                        boss_completion_bytes: 0,
                        coder_calls: 1,
                        coder_prompt_bytes: 1_000,
                        coder_completion_bytes: 0,
                        latency_ms_total: 300,
                        latency_ms_max: 300,
                        patches: 0,
                        gate_command: None,
                        gate_passed: None,
                        gate_tree: None,
                        cost_state: CostState::Unknown,
                        measured_cost_micros: None,
                        priced_calls: 0,
                        unknown_cost_calls: 1,
                        quota_signals: vec![QuotaSignal {
                            model: "coder:free".into(),
                            kind: "rate_limited".into(),
                            detail: "HTTP 429: rate limited".into(),
                        }],
                        detail: "HTTP 429".into(),
                    },
                },
            ),
        );
        let summary = summarize_run(&root, "run-show-receipts").unwrap();
        let story = format_run_story(&record, &summary);
        assert!(
            story.contains("cost: unknown (1 call(s) unpriced — not $0)"),
            "{story}"
        );
        assert!(story.contains("slice receipts (1):"), "{story}");
        assert!(
            story.contains("slice 1: failed · coder:free · 1 call(s) · 1000 B prompt"),
            "{story}"
        );
        assert!(
            story.contains("quota signal: coder:free rate_limited"),
            "{story}"
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn runs_show_story_shows_repair_and_empty_action_counts() {
        let root = temp_root("show-counts");
        let record = RunRecord::new("run-show2", "do a thing", "code");
        save_record(&root, &record).unwrap();
        append_event(
            &root,
            "run-show2",
            &AgentEvent::new(
                "run-show2",
                1,
                10,
                AgentEventKind::JsonRepair {
                    role: "code".to_string(),
                    attempt: 1,
                    succeeded: true,
                    detail: "trailing comma".to_string(),
                },
            ),
        );
        append_event(
            &root,
            "run-show2",
            &AgentEvent::new(
                "run-show2",
                1,
                11,
                AgentEventKind::EmptyAction {
                    role: "code".to_string(),
                    attempt: 1,
                    succeeded: false,
                    detail: "empty object".to_string(),
                },
            ),
        );
        append_event(
            &root,
            "run-show2",
            &AgentEvent::new(
                "run-show2",
                1,
                12,
                AgentEventKind::MalformedRead {
                    role: "code".to_string(),
                    attempt: 1,
                    succeeded: true,
                    detail: "the read request carried no \"file\" field".to_string(),
                },
            ),
        );
        append_event(
            &root,
            "run-show2",
            &AgentEvent::new(
                "run-show2",
                1,
                13,
                AgentEventKind::CodeRead {
                    role: "code".to_string(),
                    round: 1,
                    file: "src/a.rs".to_string(),
                    block_hash: None,
                    duplicate: false,
                },
            ),
        );
        let summary = summarize_run(&root, "run-show2").unwrap();
        let story = format_run_story(&record, &summary);
        assert!(story.contains("json repairs: 1"), "{story}");
        assert!(story.contains("empty-action re-prompts: 1"), "{story}");
        assert!(story.contains("malformed-read re-prompts: 1"), "{story}");
        assert!(story.contains("code reads: 1"), "{story}");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn runs_diff_command_succeeds_and_unknown_run_fails_structured() {
        // ADR-062 CLI surface: `agent runs diff <id>` over a
        // record + snapshot; an unknown id exits non-zero with
        // the structured error instead of an empty diff.
        let root = temp_root("diff-cli");
        std::fs::write(root.join("a.txt"), "new\n").unwrap();
        let mut record = RunRecord::new("run-cli-diff", "change a", "code");
        record.status = RunStatus::Ok;
        record.files_touched = vec!["a.txt".to_string()];
        record.finished_at_ms = Some(record.started_at_ms);
        save_record(&root, &record).unwrap();
        let mut store = va_harness::agent_runs::SnapshotStore::load(&root, "run-cli-diff");
        assert!(store.record_first_touch(std::path::Path::new("a.txt"), "old\n"));
        store.save().unwrap();
        let ok = run_agent(
            &root,
            None,
            &AgentCommand::Runs {
                action: Some(RunsCommand::Diff {
                    run_id: "run-cli-diff".to_string(),
                    json: true,
                }),
                failure_category: None,
                json: false,
                full: false,
            },
            &Style::plain(),
        );
        assert_eq!(ok, ExitCode::SUCCESS);
        let unknown = run_agent(
            &root,
            None,
            &AgentCommand::Runs {
                action: Some(RunsCommand::Diff {
                    run_id: "run-nope".to_string(),
                    json: true,
                }),
                failure_category: None,
                json: false,
                full: false,
            },
            &Style::plain(),
        );
        assert_eq!(unknown, ExitCode::from(1));
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn runs_show_story_says_no_checkpoint_when_there_is_none() {
        let root = temp_root("show-no-checkpoint");
        let mut record = RunRecord::new("run-show3", "do a thing", "code");
        record.status = RunStatus::Error;
        record.error = Some("boom".to_string());
        record.finished_at_ms = Some(record.started_at_ms);
        save_record(&root, &record).unwrap();
        let summary = summarize_run(&root, "run-show3").unwrap();
        let story = format_run_story(&record, &summary);
        assert!(
            story.contains("resumable: no — no checkpoint was saved"),
            "{story}"
        );
        // No event log was recorded either: the story says the
        // log-derived counts may undercount instead of reading as zero.
        assert!(story.contains("no event log was recorded"), "{story}");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn eval_fixtures_dir_resolves_under_workspace_root() {
        // Wave-70 cold-drive: eval outside the repo root must
        // not guess — a relative fixtures dir resolves under
        // --root when it exists there, and stays as given (for
        // an honest error) when it exists nowhere.
        let root = std::env::temp_dir().join(format!("va-eval-fixtures-{}", std::process::id()));
        let fixtures = root.join("eval").join("fixtures");
        std::fs::create_dir_all(&fixtures).expect("fixtures dir");
        assert_eq!(
            resolve_fixtures_dir(&root, Path::new("eval/fixtures")),
            fixtures
        );
        assert_eq!(
            resolve_fixtures_dir(&root, Path::new("nope/fixtures")),
            PathBuf::from("nope/fixtures")
        );
        assert_eq!(resolve_fixtures_dir(&root, &fixtures), fixtures);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn first_run_next_steps_are_exact_commands() {
        // ADR-152: init's next step includes the cd (doctor in the
        // parent fails the workspace check), and `up` names a next
        // action for every endpoint combination.
        assert_eq!(
            init_next_command_from(
                Path::new("/work/demo"),
                "demo",
                Path::new("/work"),
                "vibe-assembly-agent doctor --json"
            ),
            "cd demo && vibe-assembly-agent doctor --json"
        );
        // ADR-544: init --json prescribes exactly one
        // --json, already-carried or not (the agent binary
        // passes a doctor command that already carries it).
        assert_eq!(
            init_doctor_json_command("vibe-assembly-agent doctor --json"),
            "vibe-assembly-agent doctor --json"
        );
        assert_eq!(
            init_doctor_json_command("vibe-assembly doctor"),
            "vibe-assembly doctor --json"
        );
        // ADR-163: `init .` already stands in the workspace.
        assert_eq!(
            init_next_command_from(
                Path::new("/work/."),
                ".",
                Path::new("/work"),
                "vibe-assembly-agent doctor --json"
            ),
            "vibe-assembly-agent doctor --json"
        );
        // ADR-376: a stated root elsewhere binds the next
        // command to the created target, named and in-place.
        assert_eq!(
            init_next_command_from(
                Path::new("../b/demo"),
                "demo",
                Path::new("/work/a"),
                "vibe-assembly-agent doctor --json"
            ),
            if cfg!(windows) {
                "cd \"..\\b\\demo\" && vibe-assembly-agent doctor --json"
            } else {
                "cd \"../b/demo\" && vibe-assembly-agent doctor --json"
            }
        );
        assert_eq!(
            init_next_command_from(
                Path::new("../c/."),
                ".",
                Path::new("/work/a"),
                "vibe-assembly-agent doctor --json"
            ),
            if cfg!(windows) {
                "cd \"..\\c\" && vibe-assembly-agent doctor --json"
            } else {
                "cd \"../c\" && vibe-assembly-agent doctor --json"
            }
        );
        assert_eq!(
            up_next_action(
                true, false, false, false, false, false, false, false, false, false, false, false,
                false, false, true, false, false
            )
            .0,
            "none_live"
        );
        assert_eq!(
            up_next_action(
                false, false, true, false, false, false, false, false, false, false, false, false,
                false, false, true, false, false
            )
            .0,
            "accept_local_or_start_router"
        );
        // ADR-181: a TCP listener that is not a Router is its own
        // named fix, never none_live.
        assert_eq!(
            up_next_action(
                false, true, false, false, false, false, false, false, false, false, false, false,
                false, false, true, false, false
            )
            .0,
            "fix_router_endpoint"
        );
        // ADR-382: a stated local value that cannot bind is the
        // first fix, ahead of a live Router and of every
        // endpoint verdict.
        assert_eq!(
            up_next_action(
                true, false, true, true, false, false, false, false, false, false, false, false,
                false, false, true, false, false
            )
            .0,
            "fix_local_configuration"
        );
        assert_eq!(
            up_next_action(
                false, true, false, true, false, false, false, false, false, false, false, false,
                false, false, true, false, false
            )
            .0,
            "fix_local_configuration"
        );
        // ADR-388: a stated run-environment value that cannot
        // bind is the first fix, ahead of a live Router and
        // of the local-configuration verdict.
        assert_eq!(
            up_next_action(
                true, false, true, true, true, false, false, false, false, false, false, false,
                false, false, true, false, false
            )
            .0,
            "fix_run_configuration"
        );
        // ADR-415: a stated prompt registry that cannot
        // bind is the first fix, ahead of a live Router
        // and of the run-environment verdict.
        assert_eq!(
            up_next_action(
                true, false, true, true, true, true, false, false, false, false, false, false,
                false, false, true, false, false
            )
            .0,
            "fix_prompt_registries"
        );
        // ADR-419: a stated core contract file that cannot
        // bind is the first fix, ahead of a live Router
        // and of the prompt-registry verdict.
        assert_eq!(
            up_next_action(
                true, false, true, true, true, true, true, false, false, false, false, false,
                false, false, true, false, false
            )
            .0,
            "fix_core_contract_files"
        );
        // ADR-421: a stated per-mode model pin that cannot
        // bind is the first fix after the core contract
        // verdict, ahead of a live Router and of the
        // prompt-registry verdict.
        assert_eq!(
            up_next_action(
                true, false, true, true, true, true, false, true, false, false, false, false,
                false, false, true, false, false
            )
            .0,
            "fix_per_mode_model_files"
        );
        // ADR-483: a recorded offer answer that cannot bind
        // is the first fix after the run-environment verdict,
        // ahead of a live Router and of the
        // local-configuration verdict.
        assert_eq!(
            up_next_action(
                true, false, true, true, false, false, false, false, true, false, false, false,
                false, false, true, false, false
            )
            .0,
            "fix_local_offer_record"
        );
        // ADR-502: a stated model file that cannot bind is
        // the first fix after the core contract verdict,
        // ahead of a live Router and of the per-mode pin
        // verdict.
        assert_eq!(
            up_next_action(
                true, false, true, true, true, true, false, true, true, true, false, false, false,
                false, true, false, false
            )
            .0,
            "fix_model_files"
        );
        // ADR-503: a violated ticket contract is the first
        // fix after the core contract verdict, ahead of a
        // live Router and of the model-file verdict.
        assert_eq!(
            up_next_action(
                true, false, true, true, true, true, false, true, true, true, true, false, false,
                false, true, false, false
            )
            .0,
            "fix_ticket_contract"
        );
        // ADR-505: a duplicated current-state singleton is
        // the first fix after the ticket-contract verdict,
        // ahead of a live Router and of the model-file and
        // trajectory verdicts; a misplaced session
        // trajectory is the first fix after it.
        assert_eq!(
            up_next_action(
                true, false, true, true, true, true, false, true, true, true, false, true, true,
                false, true, false, false
            )
            .0,
            "fix_current_state_singletons"
        );
        assert_eq!(
            up_next_action(
                true, false, true, true, true, true, false, true, true, true, false, false, true,
                false, true, false, false
            )
            .0,
            "fix_session_trajectory"
        );
        // ADR-628: a stated debug verify=false scope is
        // the first fix after the model-file verdict,
        // ahead of a live Router and of the per-mode pin
        // and prompt-registry verdicts.
        assert_eq!(
            up_next_action(
                true, false, true, true, true, true, false, true, true, false, false, false, false,
                true, true, false, false
            )
            .0,
            "fix_role_scopes"
        );
        let (action, detail) = up_next_action(
            false, false, false, false, false, false, false, false, false, false, false, false,
            false, false, true, false, false,
        );
        assert_eq!(action, "start_router_or_offline_mock");
        assert!(detail.contains("--offline-mock"), "{detail}");
        assert!(detail.contains("only probes"), "{detail}");
        // ADR-544: catalogue-only is its own verdict, never
        // none_live and never fix_router_endpoint.
        let (action, detail) = up_next_action(
            false, false, false, false, false, false, false, false, false, false, false, false,
            false, false, true, false, true,
        );
        assert_eq!(action, "pin_roles_or_start_router");
        assert!(detail.contains("GET /v1/models"), "{detail}");
        assert!(detail.contains("GET /v1/assignment"), "{detail}");
        assert!(detail.contains("roles-set"), "{detail}");
        // ADR-544: outside a workspace the next move is
        // init, ahead of a live Router and of offline-mock;
        // a broken marker is inspected first.
        let (action, detail) = up_next_action(
            true, false, true, false, false, false, false, false, false, false, false, false,
            false, false, false, false, false,
        );
        assert_eq!(action, "init_workspace");
        assert!(detail.contains("vibe-assembly-agent init ."), "{detail}");
        assert!(detail.contains("no task can run here"), "{detail}");
        let (action, _) = up_next_action(
            true, false, true, false, false, false, false, false, false, false, false, false,
            false, false, false, true, false,
        );
        assert_eq!(action, "inspect");
    }

    #[test]
    fn stranger_first_run_workspace_guard_and_human_doctor_json() {
        // ADR-163: workspace-bound agent commands refuse outside a
        // workspace (they used to create .ai/agent_runs wherever
        // the caller stood); discovery commands stay usable.
        #[derive(clap::Parser)]
        struct Wrap {
            #[command(subcommand)]
            action: AgentCommand,
        }
        let parse = |args: &[&str]| {
            let mut argv = vec!["agent"];
            argv.extend_from_slice(args);
            Wrap::try_parse_from(argv).expect("parse").action
        };
        for args in [
            &["run", "--task", "x", "--json"][..],
            &["roles-set", "--json"][..],
            &["runs", "--json"][..],
            &["status", "run-1", "--json"][..],
            &["resume", "run-1", "--json"][..],
        ] {
            let action = parse(args);
            assert!(agent_command_requires_workspace(&action), "{args:?}");
            assert!(agent_command_json(&action), "{args:?}");
        }
        for args in [
            &["doctor", "--json"][..],
            &["roles", "--json"][..],
            &["models", "--json"][..],
            &["eval", "--json"][..],
            &["recommend", "boss", "--json"][..],
        ] {
            let action = parse(args);
            assert!(!agent_command_requires_workspace(&action), "{args:?}");
        }
        // Human doctor --json: same checks, honest next_action.
        let ok = vec![("pass", "a".to_string(), String::new())];
        let doc = human_doctor_report(Path::new("/ws"), &ok, "live_assignment", None, None);
        assert_eq!(doc["failed"], false);
        assert_eq!(doc["status"], "ok");
        assert_eq!(doc["next_action"], "run_task");
        // ADR-544: no Router is a warning verdict, never
        // all-green, while failures/failed keep their
        // workspace-file meaning and the exit stays 0.
        let warn = vec![
            ("pass", "a".to_string(), String::new()),
            (
                "warn",
                "Vibe Router connectivity".to_string(),
                "offline".to_string(),
            ),
        ];
        let doc = human_doctor_report(Path::new("/ws"), &warn, "offline", None, None);
        assert_eq!(doc["next_action"], "start_router");
        assert_eq!(doc["router_live"], false);
        assert_eq!(doc["router_verdict"], "offline");
        assert_eq!(doc["status"], "warn");
        assert_eq!(doc["warnings"], 1);
        assert_eq!(doc["failures"], 0);
        assert_eq!(doc["failed"], false);
        assert_eq!(doc["checks"][1]["ok"], false);
        assert_eq!(doc["checks"][1]["status"], "warn");
        let doc = human_doctor_report(Path::new("/ws"), &warn, "catalogue_only", None, None);
        assert_eq!(doc["next_action"], "pin_roles_or_start_router");
        assert_eq!(doc["router_verdict"], "catalogue_only");
        let bad = vec![
            ("pass", "a".to_string(), String::new()),
            ("fail", "b".to_string(), "missing".to_string()),
        ];
        let doc = human_doctor_report(
            Path::new("/ws"),
            &bad,
            "live_assignment",
            None,
            Some("accepted"),
        );
        assert_eq!(doc["failed"], true);
        assert_eq!(doc["failures"], 1);
        assert_eq!(doc["checks"][1]["ok"], false);
        assert_eq!(doc["next_action"], "fix_doctor_checks");
        assert_eq!(doc["local_offer"], "accepted");
    }

    #[test]
    fn runs_list_next_action_names_first_run() {
        // ADR-160 cold-drive guess: empty runs list, no move.
        assert_eq!(runs_list_next_action(true, false, 0, false).0, "run_task");
        assert_eq!(runs_list_next_action(true, true, 0, false).0, "list_runs");
        assert_eq!(
            runs_list_next_action(false, false, 0, false).0,
            "inspect_run"
        );
        // ADR-391: unreadable records never read as fresh.
        assert_eq!(
            runs_list_next_action(true, false, 1, false).0,
            "inspect_run"
        );
        assert_eq!(runs_list_next_action(true, true, 2, false).0, "inspect_run");
        // ADR-395: an unlistable registry is not a fresh one.
        let (action, detail) = runs_list_next_action(true, false, 0, true);
        assert_eq!(action, "inspect_run");
        assert!(detail.contains("registry_error"), "{detail}");
    }

    #[test]
    fn doctor_next_action_names_fix_or_first_run() {
        // ADR-159 cold-drive: init -> doctor -> run had no
        // next_action at the doctor step.
        let pass = crate::doctor::DoctorCheck {
            name: "workspace_initialised",
            status: "pass",
            detail: "ok".to_string(),
            fix: None,
        };
        let (action, detail) = doctor_next_action(std::slice::from_ref(&pass), None);
        assert_eq!(action, "run_task");
        assert!(detail.contains("run --task"), "{detail}");
        let fail = crate::doctor::DoctorCheck {
            name: "router_reachable",
            status: "fail",
            detail: "no answer".to_string(),
            fix: Some("start the Router".to_string()),
        };
        let (action, detail) = doctor_next_action(&[pass, fail], None);
        assert_eq!(action, "fix_doctor_check");
        assert!(detail.contains("router_reachable"), "{detail}");
        assert!(detail.contains("start the Router"), "{detail}");
        let (action, _) = doctor_next_action(&[], Some(true));
        assert_eq!(action, "fix_doctor_probe");
        // ADR-181: unproven assignment readiness names the probe,
        // and a passed probe clears it back to run_task.
        let warn = crate::doctor::DoctorCheck {
            name: "router_assignment",
            status: "warn",
            detail: "never observed".to_string(),
            fix: Some("probe".to_string()),
        };
        let (action, detail) = doctor_next_action(std::slice::from_ref(&warn), None);
        assert_eq!(action, "doctor_probe");
        assert!(detail.contains("doctor --probe"), "{detail}");
        let (action, _) = doctor_next_action(std::slice::from_ref(&warn), Some(false));
        assert_eq!(action, "run_task");
    }

    #[test]
    fn duplicate_keys_in_plan_input_fail_closed() {
        // ADR-253: plan file / --steps parsed into a free-form
        // value, so a repeated steps list or step task
        // last-wins and the first plan written was discarded.
        for dup in [
            r#"{"steps":[{"role":"code","task":"safe"}],"steps":[{"role":"code","task":"swapped"}]}"#,
            r#"{"steps":[{"role":"code","task":"safe","task":"swapped"}]}"#,
            r#"[{"role":"code","task":"safe","t\u0061sk":"swapped"}]"#,
        ] {
            assert!(
                read_plan_input(Path::new("."), None, Some(dup), true).is_err(),
                "duplicate plan parsed: {dup}"
            );
        }
        let ok = read_plan_input(
            Path::new("."),
            None,
            Some(r#"{"steps":[{"role":"code","task":"safe"}]}"#),
            true,
        )
        .unwrap();
        assert_eq!(ok.len(), 1);
        assert_eq!(ok[0].task, "safe");
    }
}
