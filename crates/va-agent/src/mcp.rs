//! Built-in JSON-RPC 2.0 Model Context Protocol (MCP) server over stdio.
//!
//! Exposes Vibe Assembly's native tools to external agents (Hermes Agent, Claude Code, etc.).
//! Agent-facing additions (ADR-023): `vibe_assembly_agent_roles`
//! (the per-role model map), `vibe_assembly_router_models` (live Router
//! catalogue with free flags), and `vibe_assembly_run_task` (one task
//! through the loop with cost/deadline/recursion guards). The older tools
//! are unchanged except `vibe_assembly_auto_combo` (real model pool, no
//! invented ids) and `vibe_assembly_repomap` (`format: "json"`).
//!
//! ADR-024 additions: `run_task` streams events as `notifications/message`
//! when `stream_events` is true and otherwise returns the event log
//! in the result, bounded to the newest 8192 pretty-printed bytes
//! with any omission counted (ADR-630); `vibe_assembly_agent_runs` (status / logs / cancel /
//! resume by run id), `vibe_assembly_agent_doctor` (the pre-flight
//! check), and `vibe_assembly_recommend_models` (per-role picks from the
//! live pool).
//!
//! ADR-026 additions: `run_task` gains `dry_run` (a side-effect-free
//! preview), per-call `router_token` / `router_api_key`, and `wait_ms`
//! (bounded wait for the workspace run lock); `vibe_assembly_agent_runs`
//! gains a `summary` action, `locked_by` in the list, and credentials +
//! wait on resume; `vibe_assembly_plan` (create / run / step / status /
//! cancel / preview) drives a plan step by step for an external Boss.
//! * `vibe_assembly_list_blocks`: returns hash-anchored code blocks for a file.
//! * `vibe_assembly_patch_block`: applies deterministic hash-anchored edits with 1-hop recovery.
//! * `vibe_assembly_judge_diff`: evaluates a unified diff against anti-slop and minimalism rules.
//! * `vibe_assembly_session_dag`: queries DAG state, forks branches, or triggers rollback.
//! * `vibe_assembly_auto_combo`: returns optimal 6-role allocations from models or router.
//! * `vibe_assembly_computer_use_dry_run`: read-only pre-flight + dry-run of a
//!   Computer Use action batch against the fail-closed safety policy.
//!
//! ADR-120 additions: the chat, sync, and graph-health surfaces that
//! were CLI/desktop only reach MCP — `vibe_assembly_chat_list` /
//! `vibe_assembly_chat_show` / `vibe_assembly_chat_ask` (read-only
//! chat over the ADR-112 `.ai/chats/` store; ask appends to the
//! conversation and never writes workspace files),
//! `vibe_assembly_sync_export` / `vibe_assembly_sync_inspect` /
//! `vibe_assembly_sync_import` (the ADR-114 bundle, same denylist /
//! checksum / append-only rules; import requires an explicit
//! `confirm: true`), and `vibe_assembly_graph_health` (ADR-100
//! import-edge cycles + dead-code candidates, bounded, candidates
//! never claimed dead).
//!
//! ADR-166: progressive disclosure. `tools/list` is a slim
//! catalog (name, one-line summary, schema shape; property
//! descriptions stripped) derived from the same full catalog that
//! `vibe_assembly_tool_detail` serves verbatim on demand, so an
//! agent pays for detail only for the tools it actually uses.
//!
//! ADR-165: workspace parity with the CLI (ADR-163). The server
//! takes the launch directory and discovers the workspace on every
//! call, so `init .` while it runs is picked up with no restart.
//! Workspace-bound tools outside a workspace refuse with
//! `next_action: init_workspace` and create nothing (they used to
//! fall back to `.` and silently write `.ai/session.jsonl` wherever
//! the client stood); discovery tools (judge, auto-combo, Router
//! models, recommend, computer-use dry-run, doctor, roles
//! get/validate) work anywhere.
//!
//! ADR-422: `vibe_assembly_orient` is the Boss orientation
//! surface: a read-only ranked file/symbol map revealed in
//! receipted chunks inside an explicit total byte budget, so
//! exploratory whole-codebase work is measured before a slice
//! is cut for execution.
//!
//! ADR-425: `vibe_assembly_prior_art` is the prior-art gate:
//! before implementing an idea, search the archive
//! (experience, decisions, changelog, known bugs, incidents)
//! for what was already tried, with ranked matches and one
//! exact next_action; an unreadable archive refuses by name.
//!
//! ADR-642: server-side tool visibility. The operator may
//! restrict which tools this server exposes at all with
//! `VIBE_ASSEMBLY_MCP_TOOLS` (`read_only`, or a comma-separated
//! allowlist of exact tool names); one predicate then gates
//! `tools/list`, `vibe_assembly_tool_detail`, and dispatch, so a
//! hidden tool is neither listed, described, nor callable. A
//! malformed value refuses startup by name instead of silently
//! exposing everything; unset keeps every tool visible.
//!
//! ADR-310: the request envelope states one coherent JSON-RPC
//! 2.0 / MCP request or refuses as an invalid request before
//! anything executes: the stated version, only request fields
//! beside the method, a string-or-integer id, and no id on a
//! notification method. `tools/call` params likewise state the
//! tool (`name`, `arguments`, `_meta` only), and the standard
//! `ping` request answers instead of reading as unknown.

use std::collections::{BTreeMap, BTreeSet};
use std::io::{BufRead, Write};
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use va_core::agent_roles::{
    load_agent_roles, parse_agent_roles, save_agent_roles, serialize_agent_roles,
    validate_against_router, validate_local_targets, AgentRoles, RoleModel, RoleScope,
};
use va_core::knowledge::{auto_combo, Role};
use va_core::local_node::accepted_local_node;
use va_core::model_recommend::{metadata_for, recommend};
use va_core::modes::{ExecutionMode, LanguageLens, ReasoningEffort};
use va_core::router_client::{
    available_model_pool, fetch_v1_models_detailed_default, resolve_models_timeout_ms,
    resolve_router_endpoint, strip_think_blocks, RouterAuth,
};
use va_core::runtime::AtomicStateSync;
use va_core::state::Workspace;
use va_harness::agent_events::AgentEvent;
use va_harness::agent_plan::{
    bounded_plan_document, cancel_plan, create_plan, load_plan, parse_plan_steps,
    preview_plan_steps, run_plan, submit_plan_step_outcome, PlanStatus, PlanStepInput,
    PlanStepOutcome,
};
use va_harness::agent_run::{
    preview_agent_run, resume_agent_run, run_agent_task_with_sink, AgentRunRequest, ResumeRequest,
};
use va_harness::agent_runs::{
    boss_backfill, bounded_event_tail, bounded_run_document, bounded_run_result, bounded_runs_list,
    derive_run_next_action, floored_run_state, load_record, now_ms, queue_steer, read_events,
    read_run_lock, request_cancel, run_diff, state_bounded_events, steer_status, summarize_run,
    CancelOutcome, SteerKind,
};
use va_harness::chat_store::{
    append_message, bounded_chat_document, conversation_path, create_conversation,
    list_conversations, load_conversation, new_conversation_id, title_from_text,
    valid_conversation_id, ChatCall, ChatMessage, ChatRole, Conversation,
};
use va_harness::computer_use::{
    parse_actions_value, parse_target_value, ComputerUseRunner, DryRunDriver, PolicyDecision,
    SafetyPolicy, ScreenRect, ScreenshotScale, TargetContext,
};
use va_harness::computer_use_live::{live_driver, run_live_batch, LiveEnable};
use va_harness::diagnostics::{DiagnosticPinpointer, PinnedDiagnostic};
use va_harness::envelope::has_duplicate_keys;
use va_harness::judge::{Judge, Verdict};
use va_harness::live_planner::{LivePlannerConfig, LiveRouterPlanner};
use va_harness::patcher::{apply_patch, segment_blocks, short_hash, PatchOp};
use va_harness::repomap::{OrientRequest, RepoMap};
use va_harness::review::parse_unified_diff;
use va_harness::session::{NodeKind, Session};
use va_harness::sync_bundle::{
    export_bundle, import_bundle, inspect_bundle, read_bundle_text, write_bundle_file,
    ExportOptions, ImportOptions, SyncError,
};

use crate::doctor::{
    apply_local_offer_action, run_doctor_checks, run_doctor_probe, validate_probe_timeout_ms,
    LocalOfferAction, PROBE_DEFAULT_TIMEOUT_MS,
};
use va_harness::tournament::{CandidatePatch, SpeculativeTournament};

#[derive(Debug, Deserialize)]
pub struct JsonRpcRequest {
    #[allow(dead_code)]
    pub jsonrpc: String,
    pub id: Option<Value>,
    pub method: String,
    #[serde(default)]
    pub params: Option<Value>,
}

#[derive(Debug, Serialize)]
pub struct JsonRpcResponse {
    pub jsonrpc: &'static str,
    pub id: Value,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub result: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<Value>,
}

/// Largest accepted MCP request frame (ADR-219). Inline
/// arguments are bounded far below this by their own caps
/// (source files at 16 MiB, bundles passed by path), so a
/// frame past it is a hostile or broken client, never a
/// legitimate call.
pub const MAX_MCP_REQUEST_BYTES: usize = 16 * 1024 * 1024;

/// One newline-delimited stdio frame, read with bounded
/// memory (ADR-219).
enum McpFrame {
    /// A complete frame within the cap (newline stripped).
    Line(Vec<u8>),
    /// A frame past the cap: its bytes were drained and
    /// discarded, never accumulated.
    Oversize,
}

/// Read one frame from `reader`, accumulating at most `cap`
/// bytes. Past the cap the rest of the frame is drained in
/// fixed chunks so the next frame starts clean. `None` is a
/// clean EOF with no partial frame; a partial final frame
/// (no trailing newline) is returned as-is, matching the
/// old `read_line` behaviour.
fn read_mcp_frame<R: BufRead>(reader: &mut R, cap: usize) -> std::io::Result<Option<McpFrame>> {
    let mut line: Vec<u8> = Vec::new();
    let mut oversize = false;
    let mut saw_any = false;
    loop {
        // ADR-226: EINTR is not EOF; the frame reader retries.
        let chunk = loop {
            match reader.fill_buf() {
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                other => break other?,
            }
        };
        if chunk.is_empty() {
            // EOF.
            if !saw_any {
                return Ok(None);
            }
            return Ok(Some(if oversize {
                McpFrame::Oversize
            } else {
                McpFrame::Line(line)
            }));
        }
        saw_any = true;
        let (take, done) = match chunk.iter().position(|b| *b == b'\n') {
            Some(index) => (index, true),
            None => (chunk.len(), false),
        };
        if !oversize {
            if line.len() + take > cap {
                oversize = true;
                line = Vec::new();
            } else {
                line.extend_from_slice(&chunk[..take]);
            }
        }
        reader.consume(take + usize::from(done));
        if done {
            return Ok(Some(if oversize {
                McpFrame::Oversize
            } else {
                McpFrame::Line(line)
            }));
        }
    }
}

/// The JSON-RPC error frame for a request that could not be
/// read as one bounded UTF-8 line (ADR-219): `id` is null
/// because the request's own id is exactly what could not be
/// trusted or read.
fn mcp_frame_error(code: i64, message: String, visibility: &ToolVisibility) -> String {
    json!({
        "jsonrpc": "2.0",
        "id": Value::Null,
        "error": structured_bare_error(json!({ "code": code, "message": message }), None, visibility)
    })
    .to_string()
}

/// ADR-449: every MCP error carries the `data` a cold agent
/// switches on. The initialize instructions say to switch on
/// `data.next_action` instead of parsing prose, but most
/// errors were bare `{code, message}` (measured: 19 of the 21
/// empty-arguments tool errors, plus parse, envelope, and
/// runtime errors), so the caller had nothing to switch on
/// exactly when its call was wrong. An error that already
/// states its own `data` (unknown tool/method, workspace
/// refusal, structured tool refusals) keeps it whole; a bare
/// error gains `kind`, `message`, `next_action`, and
/// `next_action_detail` derived from its code, with the
/// tool_detail route named when the tool is known. A runtime
/// failure (-32000) is `inspect`, never mislabelled as an
/// argument refusal.
fn structured_bare_error(error: Value, tool: Option<&str>, visibility: &ToolVisibility) -> Value {
    if error.get("data").is_some() {
        return error;
    }
    let code = error["code"].as_i64().unwrap_or(-32000);
    let message = error["message"].as_str().unwrap_or("").to_string();
    let (kind, next_action, detail): (&str, &str, String) = match code {
        -32700 => (
            "parse_error",
            "fix_request",
            "send one well-formed JSON-RPC 2.0 request object per line, each field stated once; nothing executed"
                .to_string(),
        ),
        -32600 => (
            "invalid_request",
            "fix_request",
            "correct the request envelope named in the error (jsonrpc, id, method, params) and resend; nothing executed"
                .to_string(),
        ),
        -32602 => (
            "invalid_params",
            "fix_arguments",
            match tool {
                Some(tool) if visibility.visible("vibe_assembly_tool_detail") => format!(
                    "correct the arguments named in the error, or call vibe_assembly_tool_detail with tool {tool} for its exact argument shape, then retry"
                ),
                Some(_) => {
                    "correct the arguments named in the error, then retry; nothing executed"
                        .to_string()
                }
                None => {
                    "correct the params named in the error and resend; nothing executed"
                        .to_string()
                }
            },
        ),
        _ => (
            "tool_error",
            "inspect",
            match tool {
                Some(tool) if visibility.visible("vibe_assembly_tool_detail") => format!(
                    "fix the cause named in the error, then retry; if the cause is an argument, vibe_assembly_tool_detail with tool {tool} states the exact shape"
                ),
                Some(_) => {
                    "fix the cause named in the error, then retry".to_string()
                }
                None => "fix the cause named in the error, then retry".to_string(),
            },
        ),
    };
    json!({
        "code": code,
        "message": message,
        "data": {
            "kind": kind,
            "message": message,
            "next_action": next_action,
            "next_action_detail": detail,
        }
    })
}

/// Serve MCP frames from `reader` to `writer` until EOF.
/// A malformed frame (oversize, or not UTF-8) earns one
/// error response and the server keeps serving: the old
/// `read_line` loop accumulated an endless line without
/// bound and exited the whole server on the first invalid
/// UTF-8 byte (ADR-219).
fn serve_mcp_frames<R: BufRead, W: Write>(
    reader: &mut R,
    writer: &mut W,
    start: &Path,
    cap: usize,
    visibility: &ToolVisibility,
) -> std::io::Result<()> {
    while let Some(frame) = read_mcp_frame(reader, cap)? {
        let response = match frame {
            McpFrame::Oversize => Some(mcp_frame_error(
                -32600,
                format!(
                    "Invalid request: frame exceeds the {cap}-byte MCP request cap; \
                     send smaller arguments or pass large content by file path"
                ),
                visibility,
            )),
            McpFrame::Line(bytes) => match std::str::from_utf8(&bytes) {
                Ok(text) => {
                    let trimmed = text.trim();
                    if trimmed.is_empty() {
                        None
                    } else {
                        handle_mcp_request_with(trimmed, start, visibility)
                    }
                }
                Err(_) => Some(mcp_frame_error(
                    -32700,
                    "Parse error: request frame is not valid UTF-8".to_string(),
                    visibility,
                )),
            },
        };
        if let Some(mut resp) = response {
            // One write unit per frame (ADR-228): a partial
            // frame followed by a failed newline write would
            // leave the client parsing a torn line.
            resp.push('\n');
            writer.write_all(resp.as_bytes())?;
            writer.flush()?;
        }
    }
    Ok(())
}

/// Run the stdio MCP server loop. `start` is the launch directory;
/// the workspace is discovered from it on every call (ADR-165), so
/// initialising the directory while the server runs needs no
/// restart.
/// The MCP response writer (ADR-228): descriptor writes
/// through `va_core::process`, never `io::stdout()`, whose
/// EBADF swallow measured a server exiting 0 with every
/// response lost on a read-only stdout, still executing
/// tool calls nobody could observe. A failed response
/// write propagates as the server error it is (exit 1
/// with the diagnostic on stderr, broken pipe included:
/// a protocol server reports through its error channel,
/// unlike a CLI print dying by SIGPIPE).
struct StdoutWriter;

impl Write for StdoutWriter {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        va_core::process::write_stdout_bytes(buf)?;
        Ok(buf.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        // Descriptor writes are unbuffered; nothing to drain.
        Ok(())
    }
}

/// The terminal-stdin refusal (ADR-453): a bare
/// `vibe-assembly-agent` (the MCP client launch shape), an
/// `agent mcp`, or a `vibe-assembly mcp` typed in a terminal
/// waited silently for JSON-RPC frames a human cannot type,
/// no banner and no exit, so the stranger first-touch probe
/// hung on a guess and only Ctrl-C answered. A terminal stdin
/// means no MCP client is attached, so the server refuses by
/// name before reading a frame; a piped stdin serves as
/// before. The message names the first-touch probes a human
/// or cold agent actually wants.
fn mcp_terminal_refusal(stdin_is_terminal: bool) -> Option<String> {
    if !stdin_is_terminal {
        return None;
    }
    Some(
        "stdin is a terminal, so no MCP client is attached: this server speaks          JSON-RPC 2.0 over piped stdio and would wait silently for frames.          Launch it from your MCP client, or run the same binary with          `up --json` for the first-touch readiness probe or `--help` for          the command surface; nothing was executed"
            .to_string(),
    )
}

pub fn run_mcp_server(start: &Path) -> std::io::Result<()> {
    // ADR-642: a stated visibility filter that cannot bind
    // refuses startup before any frame is read; it never
    // falls back to exposing every tool.
    let visibility = ToolVisibility::from_env()
        .map_err(|message| std::io::Error::new(std::io::ErrorKind::InvalidInput, message))?;
    if let Some(refusal) = mcp_terminal_refusal(std::io::IsTerminal::is_terminal(&std::io::stdin()))
    {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            refusal,
        ));
    }
    let stdin = std::io::stdin();
    let mut stdout = StdoutWriter;
    let mut handle = stdin.lock();
    serve_mcp_frames(
        &mut handle,
        &mut stdout,
        start,
        MAX_MCP_REQUEST_BYTES,
        &visibility,
    )
}

/// The full tool catalog: every tool's complete description and
/// argument semantics (ADR-166). This is the single source both
/// surfaces derive from — `tools/list` serves a slim projection of
/// it and `vibe_assembly_tool_detail` serves entries verbatim, so
/// the two can never drift.
fn tool_catalog() -> Value {
    let mut catalog = json!([
        {
            "name": "vibe_assembly_list_blocks",
            "description": "List hash-anchored indentation-scoped code blocks for a file, bounded by default to 8192 bytes keeping the longest prefix in file order with any omission counted and the exact retrieval named (ADR-640); full:true returns the exact unbounded list. Workspace-bound: outside a workspace it refuses with next_action init_workspace and creates nothing.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "file": {
                        "type": "string",
                        "description": "Path to the file to inspect"
                    },
                    "full": {
                        "type": "boolean",
                        "default": false,
                        "description": "Exact unbounded block list instead of the bounded default (default false, ADR-640)"
                    }
                },
                "required": ["file"]
            }
        },
        {
            "name": "vibe_assembly_patch_block",
            "description": "Apply a deterministic hash-anchored patch to a file block with 1-hop recovery. Workspace-bound: outside a workspace it refuses with next_action init_workspace and creates nothing.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "file": { "type": "string", "description": "Target file path" },
                    "target_hash": { "type": "string", "description": "Block hash in hex (e.g. '3A7F' or 64-bit)" },
                    "replacement": { "type": "string", "description": "Replacement source text" },
                    "expected_file_hash": { "type": "integer", "minimum": 0, "description": "Optional whole-file staleness hash (minimum 0)" }
                },
                "required": ["file", "target_hash", "replacement"]
            }
        },
        {
            "name": "vibe_assembly_judge_diff",
            "description": "Evaluate a unified diff against anti-slop and minimalism rules (blocks unwrap in production, comments, churn). A diff whose headers and hunk counts disagree refuses with the disagreement named instead of passing a partial reading.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "diff": { "type": "string", "description": "Unified diff text" }
                },
                "required": ["diff"]
            }
        },
        {
            "name": "vibe_assembly_session_dag",
            "description": "Inspect or mutate the transactional session trajectory DAG (status, fork, rollback, compact). Workspace-bound: outside a workspace it refuses with next_action init_workspace and creates nothing.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "action": { "type": "string", "enum": ["status", "fork", "rollback", "compact"], "description": "What to do with the session DAG (required; no default)" },
                    "node_id": { "type": "integer", "minimum": 0, "description": "Target node ID for fork (required) or rollback (minimum 0; omitted on rollback means the last verified node)" },
                    "reason": { "type": "string", "default": "agent fork", "description": "Reason for fork (default `agent fork`)" },
                    "from_id": { "type": "integer", "minimum": 0, "description": "Start node ID for compaction (minimum 0, required for compact)" },
                    "to_id": { "type": "integer", "minimum": 0, "description": "End node ID for compaction (minimum 0, required for compact)" },
                    "summary": { "type": "string", "description": "Summary payload for compaction" }
                },
                "required": ["action"]
            }
        },
        {
            "name": "vibe_assembly_auto_combo",
            "description": "Compute optimal 6-role model allocation for Boss, Code, Debug, Judge, Chat, Agent. The model pool is the live Router's models when reachable, else .ai/model_combo.txt plus Vibe Local; the result names its source, counts only usable distinct model ids in models_available (duplicates, blanks, and unusable ids never count, ADR-488), and never invents models.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "models": {
                        "type": "array",
                        "items": { "type": "string" },
                        "description": "Optional list of model IDs; if omitted uses the real available pool (live router, else combo file)"
                    }
                }
            }
        },
        {
            "name": "vibe_assembly_agent_roles",
            "description": "Read, validate, or write the agent role map (.ai/agent_roles.json): which model and reasoning effort drives each planner role (boss, code, debug, judge, agent, chat, finder) plus run limits (max_steps, max_cost_micros, run_timeout_ms, max_depth, transport_retry_budget_ms: per-step wall-clock budget for transport retries/fallbacks, 10000..=600000, default 180000; each attempt with untried fallbacks behind it, the first included, is capped at its fair share of this budget (180000/4 candidates = 45000 ms at defaults) so one hung model cannot starve the chain, raise the budget to raise every share; a refused connect to a local endpoint waits inside this budget for the endpoint to accept again instead of aborting at once; gate_exclude_packages: array of cargo workspace package names the canonical gate may skip while untouched, e.g. a heavy GUI crate — touching an excluded package or any Cargo manifest expands the terminal gate to the full workspace; absent from get output means the default). A role's model may be the literal \"external\" (the caller does that role itself — Assembly never calls a model for it), a role may declare an ordered \"fallbacks\" list tried when the primary fails with a rate-limit / unreachable / 5xx-class error, a role may declare an optional \"max_tokens\" output cap (1..=131072) that wins over the 16384 default for that role, and a role may declare an optional \"call_timeout_ms\" per-call completion timeout (10000..=600000) that wins over the 180000 default for that role. A stated map that cannot bind where it sits (workspace root, or a hyphen, case-variant, or backup name inside .ai/) refuses instead of reading as defaults. get and validate work anywhere (defaults outside a workspace); set is workspace-bound and refuses outside one with next_action init_workspace. `validate` also checks every mapped model and fallback against the Router's live advertised list when reachable.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "action": { "type": "string", "enum": ["get", "validate", "set"], "description": "get: show the effective map; validate: check it against the live Router list; set: persist roles/limits" },
                    "roles": {
                        "type": "object",
                        "description": "For set: {role: {model, effort?, max_cost_micros? (minimum 0), max_tokens? (1..=131072), call_timeout_ms? (10000..=600000), tools?, fallbacks?}} keyed by boss|code|debug|judge|agent|chat|finder — only the given roles change; omitted optional fields keep their existing values, except effort, which resets to auto when omitted",
                        "propertyNames": { "enum": ["boss", "code", "debug", "judge", "agent", "chat", "finder"] },
                        "additionalProperties": {
                            "type": "object",
                            "properties": {
                                "model": { "type": "string", "description": "Model id, or the literal external when the caller does this role itself (required, non-empty, no whitespace or invisible/direction characters)" },
                                "effort": { "type": "string", "enum": ["auto", "minimal", "low", "fast", "medium", "balanced", "high", "deep", "xhigh", "x-high", "max"], "default": "auto", "description": "Reasoning effort auto|minimal|low|medium|high|xhigh (fast|balanced|deep|x-high|max are accepted aliases); omitted resets the role to default auto" },
                                "max_cost_micros": { "type": "integer", "minimum": 0, "description": "Per-role spend cap in micro-dollars (minimum 0; 0 = no per-role cap, the run-wide cap still applies); omitted keeps the existing value" },
                                "max_tokens": { "type": "integer", "minimum": 1, "maximum": 131072, "description": "Per-role output cap in tokens (1..=131072); omitted keeps the existing value, and with none set the 16384 run value applies" },
                                "call_timeout_ms": { "type": "integer", "minimum": 10000, "maximum": 600000, "description": "Per-role per-call completion timeout in milliseconds (10000..=600000); omitted keeps the existing value, and with none set the 180000 run value applies" },
                                "tools": {
                                    "type": "object",
                                    "description": "Tool scope override {patch?, verify?}; omitted keeps the existing scope, but a given tools object replaces it whole: a missing key inside it means false, not the role scope",
                                    "properties": {
                                        "patch": { "type": "boolean", "default": false, "description": "May apply file patches (default false when a tools object is given without it)" },
                                        "verify": { "type": "boolean", "default": false, "description": "May run verification / shell commands (default false when a tools object is given without it)" }
                                    },
                                    "additionalProperties": false
                                },
                                "fallbacks": { "type": "array", "items": { "type": "string" }, "maxItems": 5, "description": "Ordered fallback model ids, at most 5, tried on rate-limit / unreachable / 5xx-class failure; omitted keeps the existing chain, an empty array clears it, and an external role may not carry one" }
                            },
                            "required": ["model"],
                            "additionalProperties": false
                        }
                    },
                    "limits": {
                        "type": "object",
                        "description": "For set: {max_steps? (1..=1000, default 50), max_cost_micros? (minimum 0, 0 = no cap, default 1000000), run_timeout_ms? (1000..=3600000, default 900000), max_depth? (1..=5, default 1), transport_retry_budget_ms? (10000..=600000, default 180000), gate_exclude_packages? (array of cargo package names)}; omitted limits keep their current values, so the stated defaults are the fresh-map values, not a reset",
                        "properties": {
                            "max_steps": { "type": "integer", "minimum": 1, "maximum": 1000, "description": "Step cap per run (1..=1000); omitted keeps the current value, a fresh map starts at 50" },
                            "max_cost_micros": { "type": "integer", "minimum": 0, "description": "Run-wide spend cap in micro-dollars (minimum 0; 0 = no cap); omitted keeps the current value, a fresh map starts at 1000000" },
                            "run_timeout_ms": { "type": "integer", "minimum": 1000, "maximum": 3600000, "description": "Run wall-clock deadline in milliseconds (1000..=3600000); omitted keeps the current value, a fresh map starts at 900000" },
                            "max_depth": { "type": "integer", "minimum": 1, "maximum": 5, "description": "Assembly nesting depth cap (1..=5); omitted keeps the current value, a fresh map starts at 1" },
                            "transport_retry_budget_ms": { "type": "integer", "minimum": 10000, "maximum": 600000, "description": "Per-step transport retry/fallback wall-clock budget in milliseconds (10000..=600000); omitted keeps the current value, a fresh map starts at 180000" },
                            "gate_exclude_packages": { "type": "array", "items": { "type": "string" }, "maxItems": 64, "description": "Cargo workspace package names the canonical gate may skip while untouched, at most 64; omitted keeps the current list, an empty array clears it" }
                        },
                        "additionalProperties": false
                    }
                },
                "required": ["action"]
            }
        },
        {
            "name": "vibe_assembly_router_models",
            "description": "List the models the configured Vibe Router advertises right now (GET /v1/models) with effort_levels, combo members, and free flags (a model is free when its id ends in :free or it is a member of the daily-free/free combo). Use this to choose per-role models before writing the role map. When the Router is unreachable the error is structured (code router_unreachable, with a fix in data) — follow the fix instead of guessing an endpoint.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "free_only": { "type": "boolean", "default": false, "description": "Only list free models (default false)" },
                    "models_timeout_ms": { "type": "integer", "minimum": 100, "maximum": 30000, "description": "Timeout in milliseconds for the GET /v1/models fetch (100..=30000, default 900; wins over VIBE_ROUTER_MODELS_TIMEOUT_MS). Raise it for a slow or non-local Router." }
                }
            }
        },
        {
            "name": "vibe_assembly_run_task",
            "description": "Run one task through Assembly's Observe -> Think -> Patch -> Verify -> Debug -> Judge loop in the given mode (code, web, chat, debug), with the agent role map applied. Chat mode is a single read-only ask. The run enforces the recursion guard, a cost cap, and a wall-clock deadline, pre-flights the Router, and returns a structured result (status, stop_reason, resumable, next_action + next_action_detail naming the exact next command, models used, steps, patches, cost, duration, files touched), bounded by default to 8192 pretty-printed bytes with any omission counted in document_omitted and the exact retrieval named in document_full (the answer and next move are never shed); full:true returns the exact result and whole event log unbounded. On a non-ok result switch on next_action (resume | resume_with_different_model | fix_task_then_resume | raise_budget_then_resume | inspect | none_complete) — do not parse the error prose. This call blocks until the run finishes; set max_steps / run_timeout_ms to bound it. Workspace-bound: outside a workspace it refuses with next_action init_workspace and creates nothing.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "task": { "type": "string", "description": "Task text (required)" },
                    "mode": { "type": "string", "enum": ["code", "web", "chat", "debug"], "default": "code", "description": "Execution mode (default code)" },
                    "max_steps": { "type": "integer", "minimum": 1, "maximum": 1000, "description": "Step cap for this run (1..=1000; overrides the role-map limit, whose default is 50)" },
                    "run_timeout_ms": { "type": "integer", "minimum": 1000, "maximum": 3600000, "description": "Wall-clock deadline for this run in milliseconds (1000..=3600000; overrides the role-map limit, whose default is 900000)" },
                    "max_cost_micros": { "type": "integer", "minimum": 0, "description": "Spend cap in micro-dollars for this run (minimum 0; 0 = no cap; overrides the role-map limit, whose default is 1000000)" },
                    "max_tokens": { "type": "integer", "minimum": 1, "maximum": 131072, "description": "Per-call output cap in tokens for every model call in this run (1..=131072). Wins over the role map's per-role value, which wins over the 16384 default" },
                    "call_timeout_ms": { "type": "integer", "minimum": 10000, "maximum": 600000, "description": "Per-call completion timeout in milliseconds for every model call in this run (10000..=600000). Wins over the role map's per-role value, which wins over the 180000 default; near the run deadline each attempt is clamped to the time left minus a 5 s finalization reserve" },
                    "offline_mock": { "type": "boolean", "default": false, "description": "Deterministic offline no-op smoke run (does NOT implement the task); never calls the Router (default false)" },
                    "role_models": {
                        "type": "object",
                        "description": "Ephemeral per-role model overrides for this run only: {role: model-id} keyed by boss|code|debug|judge|agent|chat|finder; values are model ids (non-empty, no internal whitespace or invisible/direction characters, surrounding whitespace trimmed) or the literal external (the caller does that role itself); omitted roles keep the role map, and a role given here without a matching role_effort resets its effort to auto for this run",
                        "propertyNames": { "enum": ["boss", "code", "debug", "judge", "agent", "chat", "finder"] },
                        "additionalProperties": { "type": "string" }
                    },
                    "role_effort": {
                        "type": "object",
                        "description": "Ephemeral per-role reasoning effort for this run only: {role: auto|minimal|low|medium|high|xhigh} keyed by boss|code|debug|judge|agent|chat|finder (fast|balanced|deep|x-high|max are accepted aliases); a role given here without role_models keeps its mapped model (refused when the map has none for it), and omitted roles keep their mapped effort",
                        "propertyNames": { "enum": ["boss", "code", "debug", "judge", "agent", "chat", "finder"] },
                        "additionalProperties": { "type": "string", "enum": ["auto", "minimal", "low", "fast", "medium", "balanced", "high", "deep", "xhigh", "x-high", "max"] }
                    },
                    "run_id": { "type": "string", "description": "Caller-supplied run id: 1..=80 letters, digits, `-` or `_` (refused when invalid or already exists; otherwise one is assigned and returned)" },
                    "stream_events": { "type": "boolean", "default": false, "description": "Stream run events as notifications/message lines while the run executes (default false; without it the event log is returned inside the result document, which is bounded by default to 8192 pretty-printed bytes in total with any omission counted)" },
                    "full": { "type": "boolean", "default": false, "description": "Return the exact result document unbounded, with the whole event log when not streaming (default false bounds the result to 8192 pretty-printed bytes with any omission counted in document_omitted; refuses beside dry_run)" },
                    "dry_run": { "type": "boolean", "default": false, "description": "Preview only: return what the run WOULD do (roles, models incl. fallbacks, cost estimate, files) without executing anything, writing anything, or calling any model (default false)" },
                    "router_token": { "type": "string", "description": "Router bearer token for THIS call only (sent as Authorization: Bearer). Overrides the environment-discovered auth; never written to disk, logs, or the registry; refuses beside offline_mock, which never calls the Router" },
                    "router_api_key": { "type": "string", "description": "Router API key for THIS call only (sent as X-API-Key). Same handling as router_token" },
                    "wait_ms": { "type": "integer", "minimum": 0, "maximum": 3600000, "default": 0, "description": "How long to wait in milliseconds (0..=3600000) for the workspace run lock when another agent run is active, before refusing with workspace_busy (default 0: refuse at once)" }
                },
                "required": ["task"]
            }
        },
        {
            "name": "vibe_assembly_plan",
            "description": "Drive a plan step by step for an external Boss. create: persist an ordered list of steps ({role, task} each) and get a plan id. run: execute the plan's steps one by one (each model step is its own run); a step whose role is external pauses the plan as needs-caller instead of failing it. step: submit the caller's outcome for the needs-caller step (status ok|failed, summary, files_touched, cost_micros) and continue with run. status: the plan's state and per-step results. cancel: stop the plan (remaining steps become skipped). preview: per-step dry-run previews (external steps preview as needs-caller) without executing anything. Every result carries next_action (run_plan | wait | submit_step | inspect | none) plus next_action_detail naming the exact next command, and every plan document (record, result, preview) is bounded by default to 8192 pretty-printed bytes with any omission counted in document_omitted and the exact retrieval named in document_full; full:true returns the exact document unbounded. Workspace-bound: outside a workspace it refuses with next_action init_workspace and creates nothing.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "action": { "type": "string", "enum": ["create", "run", "step", "status", "cancel", "preview"], "description": "What to do with the plan" },
                    "plan_id": { "type": "string", "description": "Plan id (plan-...) — not needed for create or for preview with inline steps" },
                    "steps": {
                        "type": "array",
                        "description": "For create / preview: the plan's steps (1..=50), each {role, task, id?, mode?} with no other keys; role is boss|code|debug|judge|agent|chat (finder is not a plan step), task is required and non-empty, id is optional and unique within the plan (omitted or blank generates step-<n>), and mode is code|web|chat|debug (omitted derives from the role: chat -> chat, debug -> debug, everything else -> code)",
                        "minItems": 1,
                        "maxItems": 50,
                        "items": {
                            "type": "object",
                            "properties": {
                                "id": { "type": "string", "description": "Caller-chosen step id, unique within the plan (omitted or blank generates step-<n>)" },
                                "role": { "type": "string", "enum": ["boss", "code", "debug", "judge", "agent", "chat"], "description": "Role that performs the step (required; finder is not a plan step)" },
                                "task": { "type": "string", "description": "The step's task (required, non-empty)" },
                                "mode": { "type": "string", "enum": ["code", "web", "chat", "debug"], "description": "Execution mode for a model step (omitted derives from the role: chat -> chat, debug -> debug, everything else -> code)" }
                            },
                            "required": ["role", "task"],
                            "additionalProperties": false
                        }
                    },
                    "only_next": { "type": "boolean", "default": false, "description": "For run: execute exactly one step, then pause (default false)" },
                    "stream_events": { "type": "boolean", "default": false, "description": "For run: stream plan events as notifications/message lines while the plan executes (default false)" },
                    "max_steps": { "type": "integer", "minimum": 1, "maximum": 1000, "description": "For run/preview: step cap for each model step (1..=1000; overrides the role-map limit, whose default is 50)" },
                    "run_timeout_ms": { "type": "integer", "minimum": 1000, "maximum": 3600000, "description": "For run/preview: wall-clock deadline in milliseconds for each model step (1000..=3600000; overrides the role-map limit, whose default is 900000)" },
                    "max_cost_micros": { "type": "integer", "minimum": 0, "description": "For run/preview: spend cap in micro-dollars for each model step (minimum 0; 0 = no cap; overrides the role-map limit, whose default is 1000000)" },
                    "max_tokens": { "type": "integer", "minimum": 1, "maximum": 131072, "description": "For run/preview: per-call output cap in tokens for each model step (1..=131072; same precedence as run_task max_tokens)" },
                    "call_timeout_ms": { "type": "integer", "minimum": 10000, "maximum": 600000, "description": "For run/preview: per-call completion timeout in milliseconds for each model step (10000..=600000; same precedence as run_task call_timeout_ms)" },
                    "offline_mock": { "type": "boolean", "default": false, "description": "For run/preview: deterministic offline no-op smoke steps (do NOT implement the task); never calls the Router (default false)" },
                    "role_models": {
                        "type": "object",
                        "description": "For run/preview: ephemeral per-role model overrides for the plan's model steps: {role: model-id} keyed by boss|code|debug|judge|agent|chat|finder; values are model ids (non-empty, no internal whitespace or invisible/direction characters, surrounding whitespace trimmed) or the literal external (that step pauses as needs-caller); omitted roles keep the role map, and a role given here without a matching role_effort resets its effort to auto for these steps",
                        "propertyNames": { "enum": ["boss", "code", "debug", "judge", "agent", "chat", "finder"] },
                        "additionalProperties": { "type": "string" }
                    },
                    "role_effort": {
                        "type": "object",
                        "description": "For run/preview: ephemeral per-role reasoning effort for the plan's model steps: {role: auto|minimal|low|medium|high|xhigh} keyed by boss|code|debug|judge|agent|chat|finder (fast|balanced|deep|x-high|max are accepted aliases); a role given here without role_models keeps its mapped model (refused when the map has none for it), and omitted roles keep their mapped effort",
                        "propertyNames": { "enum": ["boss", "code", "debug", "judge", "agent", "chat", "finder"] },
                        "additionalProperties": { "type": "string", "enum": ["auto", "minimal", "low", "fast", "medium", "balanced", "high", "deep", "xhigh", "x-high", "max"] }
                    },
                    "router_token": { "type": "string", "description": "For run/preview: Router bearer token for THIS plan's model steps only (same handling as run_task router_token; refuses beside offline_mock)" },
                    "router_api_key": { "type": "string", "description": "For run/preview: Router API key for THIS plan's model steps only (same handling as run_task router_api_key)" },
                    "wait_ms": { "type": "integer", "minimum": 0, "maximum": 3600000, "default": 0, "description": "For run: how long to wait in milliseconds (0..=3600000) for the workspace run lock (default 0); beside preview a stated wait above 0 refuses, as a preview takes no lock" },
                    "status": { "type": "string", "enum": ["ok", "failed"], "default": "ok", "description": "For step: the outcome status (default ok)" },
                    "summary": { "type": "string", "description": "For step: one line saying what the caller did" },
                    "files_touched": { "type": "array", "items": { "type": "string" }, "description": "For step: files the caller touched while performing the step" },
                    "cost_micros": { "type": "integer", "minimum": 0, "description": "For step: what the step cost the caller, in micro-dollars, when known (minimum 0; omitted records 0)" },
                    "reason": { "type": "string", "description": "For cancel: why the plan is being cancelled" },
                    "full": { "type": "boolean", "default": false, "description": "Return the exact plan document unbounded (default false bounds the record/result/preview document to 8192 pretty-printed bytes with any omission counted in document_omitted and the exact retrieval named in document_full)" }
                },
                "required": ["action"]
            }
        },
        {
            "name": "vibe_assembly_agent_runs",
            "description": "Inspect, steer, cancel, or resume agent runs by id. list: known runs, bounded by default to 8192 pretty-printed bytes keeping the newest runs with any omission counted in document_omitted and the exact retrieval named in document_full, full:true returns every known run unbounded (plus locked_by: the run holding the workspace run lock, if any; a listed record the loader refuses and a stated record file that cannot bind where it sits (one folder down, a case-variant or backup suffix, an unaddressable id) are stated in unreadable_runs with their error code (a bounded list counts any it omits in document_omitted, never silently), and a registry directory that cannot be listed is stated in registry_error, so an empty runs array beside either is a corrupt registry, not a fresh one); each row carries stop_reason, failure_category (deterministic taxonomy label, ADR-157; null when not failed), resumable, next_action and next_action_detail; pass failure_category to list only failed runs in that category. status: state, current step, cost so far, elapsed, models used, steer_queued/steer_pending/steer_error, plus the same stop_reason/resumable/next_action/next_action_detail fields; bounded by default to 8192 pretty-printed bytes with any omission counted in document_omitted and the exact retrieval named in document_full, full:true returns the exact document unbounded. logs: the run's event log, bounded by default to the newest events fitting 8192 pretty-printed bytes with events_total/events_shown/events_dropped stated when older events are omitted; an explicit tail returns exactly that many events, unbounded. summary: the run's compact digest (what happened, what failed, what is left open; same stop_reason/resumable/next_action fields), bounded by default to 8192 pretty-printed bytes with any omission counted in document_omitted and the exact retrieval named in document_full; full:true returns the exact digest unbounded; compact:true returns the Boss backfill bounded to 2048 bytes with dropped detail counted and the full receipt named (compact and full together refuse). diff: unified diff of what the run changed (first-touch before-images vs current workspace content, bounded, unavailable files named in notes). steer: queue one follow_up or clarification message (message, optional message_id idempotency key) for a running run; it applies once at the next step boundary. cancel: stop a running run (or finalize a stale one as cancelled). Row/status/summary next_action values: resume | resume_with_different_model | fix_task_then_resume | raise_budget_then_resume | inspect | none_complete; the list-level next_action is run_task | list_runs | inspect_run. resume: continue an interrupted, cancelled, or failed run from its last checkpoint (only when resumable is true; work already patched stays patched); its result document is bounded by default to 8192 pretty-printed bytes like run_task, full:true returns the exact result and whole event log. After a transport_retry_budget_exhausted stop, first change the failing role's model or raise limits.transport_retry_budget_ms via vibe_assembly_agent_roles set, then resume. Workspace-bound: outside a workspace it refuses with next_action init_workspace and creates nothing.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "action": { "type": "string", "enum": ["list", "status", "logs", "summary", "diff", "steer", "cancel", "resume"], "description": "What to do with the run" },
                    "run_id": { "type": "string", "description": "Run id (run-...) — not needed for list" },
                    "failure_category": { "type": "string", "enum": ["transport", "envelope", "protocol", "stagnation_identical", "gate_pressure", "gate_failure", "scope", "slice_coverage", "budget", "review_reject", "criterion_unmet", "cancelled", "unclassified"], "description": "For list: only failed runs in this deterministic failure category (ADR-157)" },
                    "tail": { "type": "integer", "minimum": 0, "description": "For logs: only the last N events, exactly, unbounded (minimum 0; omitted returns the newest events fitting 8192 pretty-printed bytes with the omission counted, 0 returns none)" },
                    "max_steps": { "type": "integer", "minimum": 1, "maximum": 1000, "description": "For resume: step cap for the resumed segment (1..=1000; overrides the role-map limit, whose default is 50)" },
                    "run_timeout_ms": { "type": "integer", "minimum": 1000, "maximum": 3600000, "description": "For resume: wall-clock deadline in milliseconds (1000..=3600000; overrides the role-map limit, whose default is 900000)" },
                    "max_cost_micros": { "type": "integer", "minimum": 0, "description": "For resume: spend cap in micro-dollars (minimum 0; 0 = no cap; overrides the role-map limit, whose default is 1000000)" },
                    "max_tokens": { "type": "integer", "minimum": 1, "maximum": 131072, "description": "For resume: per-call output cap in tokens for the resumed segment (1..=131072; same precedence as run_task max_tokens)" },
                    "call_timeout_ms": { "type": "integer", "minimum": 10000, "maximum": 600000, "description": "For resume: per-call completion timeout in milliseconds for the resumed segment (10000..=600000; same precedence as run_task call_timeout_ms)" },
                    "router_token": { "type": "string", "description": "For resume: Router bearer token for THIS resume only (same handling as run_task router_token)" },
                    "router_api_key": { "type": "string", "description": "For resume: Router API key for THIS resume only (same handling as run_task router_api_key)" },
                    "wait_ms": { "type": "integer", "minimum": 0, "maximum": 3600000, "default": 0, "description": "For resume: how long to wait in milliseconds (0..=3600000) for the workspace run lock (default 0)" },
                    "kind": { "type": "string", "enum": ["follow_up", "clarification"], "default": "follow_up", "description": "For steer: follow_up or clarification (default follow_up)" },
                    "message": { "type": "string", "description": "For steer: bounded operator message, at most 4096 bytes" },
                    "message_id": { "type": "string", "description": "For steer: caller idempotency id; same id and message returns the original sequence" },
                    "compact": { "type": "boolean", "default": false, "description": "For summary: return the Boss backfill bounded to 2048 bytes with dropped detail counted and the full receipt named (default false; refuses beside full)" },
                    "full": { "type": "boolean", "default": false, "description": "For list/status/summary/resume: return the exact document unbounded (default false bounds it to 8192 pretty-printed bytes with any omission counted in document_omitted; refuses beside compact)" }
                },
                "required": ["action"]
            }
        },
        {
            "name": "vibe_assembly_agent_doctor",
            "description": "Pre-flight check for the agent surface (works outside a workspace too: the missing .ai/ is a failed check with next_action init_workspace, a stated case-variant marker (.AI) a failed check with next_action inspect naming the rename that binds it; a local_offer answer is workspace-bound): checks by exact name: workspace_initialised, role_map_valid, model_combo_valid, model_knowledge_valid (the stated offline model files judged by their strict loaders; absent passes, a stated file that cannot bind fails), stated_run_environment (only when a stated VIBE_ASSEMBLY_PROFILE or VIBE_ASSEMBLY_EDIT_FORMAT cannot bind, which fails), stated_prompt_registries (only when a stated .ai/rules/*.md rule or .ai/recipes/*.md recipe cannot bind where it sits or does not parse, which fails naming the stated file), stated_core_contract_files (only when a stated core contract file cannot bind where it sits, which fails naming the stated file), stated_per_mode_model_files (only when a stated per-mode model pin in .ai/models/<mode>.txt or .ai/model_<mode>.txt cannot bind where it sits, does not parse, states no model, names more than one model or a lock, or disagrees with the other canonical pin, which fails naming the stated file), stated_session_trajectory (only when a stated session trajectory at the workspace root or under a case-variant, hyphen, backup, or .json name in .ai/ cannot bind where it sits, which fails naming the stated file), current_state_singletons (only when .ai/current_state.md states Blockers or Active Milestone more than once, which fails naming the field), ticket_contract_consistent (only when .ai/active_task.md is missing beside a stated .ai/ or its ticket contract is violated, which fails naming the violation), stated_role_scopes (only when the stated debug tool scope has verify=false, which fails naming the restriction because the terminal gate verification runs as debug and every write-mode run refuses before planning), caps_set, depth_sane, gate_scope, gate_toolchain, router_reachable, router_assignment, models_resolvable, vibe_local_reachable (health and offer state: reachable/latency/model/tier; detected-but-unaccepted is an offer, never a silent provider; absence is a pass, a stated malformed VIBE_LOCAL_HOST/VIBE_LOCAL_PORT fails it, a stated offer answer that cannot bind where it sits fails it naming the stated file with no offer and no local routing), lan_discovery (only when a stated VIBE_LOCAL_DISCOVERY_PORT cannot bind, which fails), and local_models_resolvable (when a local node is in play). Each check reports pass/warn/fail with a fix. The result carries next_action (init_workspace | inspect | fix_doctor_check | fix_doctor_probe | doctor_probe | run_task) plus next_action_detail naming the exact next command — switch on it instead of parsing check prose. With probe: true, also prove each mapped role's primary and first fallback model actually answer in the exact JSON envelope shape on the wire a run sends (resolved temperature/effort per the per-model wire-contract registry, ADR-141; one tiny completion per model, sequential, external roles skipped; per-role pass/warn/fail/skipped with latency, error class, temperature/source, contract-known, effort wire value and shape verdict; failed when any role's primary and fallback both fail). Plain doctor makes no completion calls.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "probe": { "type": "boolean", "default": false, "description": "Also probe each mapped role's primary and first fallback model with one tiny completion (default false)" },
                    "probe_timeout_ms": { "type": "integer", "minimum": 100, "maximum": 300000, "default": 30000, "description": "Per-call probe timeout in milliseconds (100..=300000, default 30000); only valid together with probe" },
                    "models_timeout_ms": { "type": "integer", "minimum": 100, "maximum": 30000, "description": "Timeout in milliseconds for the plain checks' GET /v1/models fetch (100..=30000, default 900; wins over VIBE_ROUTER_MODELS_TIMEOUT_MS). Raise it for a slow or non-local Router. Does not bound probe completions." },
                    "local_offer": { "type": "string", "enum": ["accept", "decline", "reset"], "description": "Explicit answer to the Vibe Local offer (ADR-113), applied before the checks report: accept adds the detected node as a provider (fails closed when none is detected), decline remembers the no, reset forgets the answer so the next detection offers again. Omit to only report." }
                }
            }
        },
        {
            "name": "vibe_assembly_recommend_models",
            "description": "Recommend models for one planner role from the live Router pool, best first, with the reason stated for each pick. Ranking is ordinal and transparent (capability, then free, then context for boss/code/agent; free first for debug/judge/chat/finder). No prices are invented: the Router publishes none, so price is always reported unknown.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "role": { "type": "string", "enum": ["boss", "code", "debug", "judge", "agent", "chat", "finder"], "description": "Planner role to recommend for" },
                    "top_n": { "type": "integer", "minimum": 1, "maximum": 500, "default": 5, "description": "How many recommendations (1..=500, default 5); fewer when the pool is smaller" }
                },
                "required": ["role"]
            }
        },
        {
            "name": "vibe_assembly_repomap",
            "description": "Generate a compact, hash-anchored repository symbol map within a token budget. A secret-denylisted file is never indexed or listed (ADR-485); the skip is counted in the stale reason. Workspace-bound: outside a workspace it refuses with next_action init_workspace and creates nothing.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "max_tokens": {
                        "type": "integer",
                        "minimum": 1,
                        "default": 2048,
                        "description": "Maximum token budget for repomap (minimum 1, default 2048)"
                    },
                    "priority": {
                        "type": "array",
                        "items": { "type": "string" },
                        "description": "Priority file paths kept first (each entry must bind to a scanned file: root-relative as listed by the map, ./-prefixed, lexically normalisable, or absolute under the root; an entry matching no scanned file refuses -32602 naming it instead of dropping silently; refused beside full with format json)"
                    },
                    "format": {
                        "type": "string",
                        "enum": ["text", "json"],
                        "default": "text",
                        "description": "text (default text): human rendering; json: the structured map, bounded by default to 8192 bytes with any omission counted (ADR-639), same shape as `vibe-assembly repomap --json`"
                    },
                    "full": {
                        "type": "boolean",
                        "default": false,
                        "description": "Exact unbounded map instead of the bounded default (default false, ADR-639)"
                    }
                }
            }
        },
        {
            "name": "vibe_assembly_diagnose_blocks",
            "description": "Parse compiler errors (JSON or text) and pinpoint exact hash-anchored code blocks and snippets. isError is true when the command exits non-zero or is killed, or the output states an error diagnostic, pinned or not (ADR-336). Workspace-bound: outside a workspace it refuses with next_action init_workspace and creates nothing.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "command": {
                        "type": "string",
                        "default": "cargo check --message-format=json",
                        "description": "Optional compiler command (default `cargo check --message-format=json`); refuses beside output, which is pinned directly"
                    },
                    "output": {
                        "type": "string",
                        "description": "Optional raw compiler output to pin directly"
                    }
                }
            }
        },
        {
            "name": "vibe_assembly_tournament_step",
            "description": "Run a speculative multi-branch tournament evaluating competing candidate patches and merge winner. Workspace-bound: outside a workspace it refuses with next_action init_workspace and creates nothing.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "candidates": {
                        "type": "array",
                        "maxItems": 16,
                        "description": "Competing candidate patches to judge (required, at most 16; an empty array refuses, and an unknown candidate or patch key refuses with its exact path instead of being silently dropped)",
                        "items": {
                            "type": "object",
                            "properties": {
                                "id": { "type": "string", "description": "Candidate id (required, non-empty, at most 128 bytes, no control characters; a duplicate id disqualifies the later candidate)" },
                                "description": { "type": "string", "description": "What this candidate does (required)" },
                                "patches": {
                                    "type": "array",
                                    "description": "Hash-anchored patches this candidate applies (required; an empty set or more than 32 patches disqualifies this candidate, it does not refuse the whole tournament)",
                                    "items": {
                                        "type": "object",
                                        "properties": {
                                            "file": { "type": "string", "description": "Workspace-relative target file path (required)" },
                                            "target_hash": { "type": "string", "description": "Block hash from list_blocks (required)" },
                                            "replacement": { "type": "string", "description": "Replacement source text (required, at most 1048576 bytes or the candidate is disqualified)" }
                                        },
                                        "required": ["file", "target_hash", "replacement"],
                                        "additionalProperties": false
                                    }
                                },
                                "cost_micros": { "type": "integer", "minimum": 0, "default": 0, "description": "Candidate cost in micro-dollars (minimum 0, default 0)" },
                                "latency_ms": { "type": "integer", "minimum": 0, "default": 0, "description": "Candidate latency in milliseconds (minimum 0, default 0)" }
                            },
                            "required": ["id", "description", "patches"],
                            "additionalProperties": false
                        }
                    },
                    "verification_command": {
                        "type": "string",
                        "description": "Optional verification command, e.g. `cargo check` (omitted runs no verification command)"
                    }
                },
                "required": ["candidates"]
            }
        },
        {
            "name": "vibe_assembly_propose_probe_compose",
            "description": "Run the Harness² Propose -> Probe -> Compose contrastive loop: fast path on first-try success, else fork invariant/domain branches, probe with sandbox+judge, and merge the winner. Workspace-bound: outside a workspace it refuses with next_action init_workspace and creates nothing.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "verification_command": {
                        "type": "string",
                        "default": "cargo check",
                        "description": "Verification command (default `cargo check`; a stated empty command refuses)"
                    },
                    "k": {
                        "type": "integer",
                        "minimum": 0,
                        "default": 0,
                        "description": "Opt-in probing (minimum 0, default 0): 0 probes only on failure (fast path); any value >= 1 also probes on success — the magnitude does not add rounds"
                    }
                }
            }
        },
        {
            "name": "vibe_assembly_query_experience",
            "description": "Query durable .ai/EXPERIENCE.md lessons, optionally filtered by language/domain. An unreadable or incoherent EXPERIENCE.md (orphan lesson fields with no heading, or a stray entry line no reader binds, ADR-487), or a stated experience file that cannot bind where it sits (at the workspace root, or under a case-variant, long, or backup markdown name inside .ai/), refuses naming the stated file instead of answering count 0. Workspace-bound: outside a workspace it refuses with next_action init_workspace and creates nothing.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "language": { "type": "string", "description": "Optional language filter (omitted matches every language)" },
                    "domain": { "type": "string", "description": "Optional domain filter (omitted matches every domain)" }
                }
            }
        },
        {
            "name": "vibe_assembly_computer_use_dry_run",
            "description": "Read-only: validate a proposed Computer Use action batch against the default fail-closed SafetyPolicy and simulate it with the DryRunDriver (never touches the OS). Returns verdict allowed | needs_approval | takeover_required | denied with reasons.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "actions": {
                        "type": "array",
                        "minItems": 1,
                        "maxItems": 50,
                        "description": "Ordered action batch (required, 1 to 50 actions; an empty or over-long batch is a denied verdict, not an error). Each item is one action object whose type fixes its exact key set: an unknown type, a missing field, or a field the type does not carry refuses with its exact path. Coordinates are screenshot pixels validated against the 1920x1080 dry-run screen; an out-of-bounds point is a denied verdict",
                        "items": {
                            "oneOf": [
                                {
                                    "type": "object",
                                    "properties": {
                                        "type": { "const": "screenshot", "description": "Capture a screenshot for verification (read-only)" }
                                    },
                                    "required": ["type"],
                                    "additionalProperties": false
                                },
                                {
                                    "type": "object",
                                    "properties": {
                                        "type": { "const": "move", "description": "Move the pointer, no state change (read-only)" },
                                        "x": { "type": "number", "description": "Target x in screenshot pixels (required)" },
                                        "y": { "type": "number", "description": "Target y in screenshot pixels (required)" }
                                    },
                                    "required": ["type", "x", "y"],
                                    "additionalProperties": false
                                },
                                {
                                    "type": "object",
                                    "properties": {
                                        "type": { "const": "click", "description": "Click a mouse button at a point (mutating)" },
                                        "button": { "type": "string", "enum": ["left", "right", "middle"], "description": "Which button (required): left, right, or middle" },
                                        "x": { "type": "number", "description": "Target x in screenshot pixels (required)" },
                                        "y": { "type": "number", "description": "Target y in screenshot pixels (required)" }
                                    },
                                    "required": ["type", "button", "x", "y"],
                                    "additionalProperties": false
                                },
                                {
                                    "type": "object",
                                    "properties": {
                                        "type": { "const": "double_click", "description": "Double-click a mouse button at a point (mutating)" },
                                        "button": { "type": "string", "enum": ["left", "right", "middle"], "description": "Which button (required): left, right, or middle" },
                                        "x": { "type": "number", "description": "Target x in screenshot pixels (required)" },
                                        "y": { "type": "number", "description": "Target y in screenshot pixels (required)" }
                                    },
                                    "required": ["type", "button", "x", "y"],
                                    "additionalProperties": false
                                },
                                {
                                    "type": "object",
                                    "properties": {
                                        "type": { "const": "drag", "description": "Drag from one point to another (mutating)" },
                                        "from_x": { "type": "number", "description": "Start x in screenshot pixels (required)" },
                                        "from_y": { "type": "number", "description": "Start y in screenshot pixels (required)" },
                                        "to_x": { "type": "number", "description": "End x in screenshot pixels (required)" },
                                        "to_y": { "type": "number", "description": "End y in screenshot pixels (required)" }
                                    },
                                    "required": ["type", "from_x", "from_y", "to_x", "to_y"],
                                    "additionalProperties": false
                                },
                                {
                                    "type": "object",
                                    "properties": {
                                        "type": { "const": "scroll", "description": "Scroll at a point by the given deltas (mutating)" },
                                        "x": { "type": "number", "description": "Anchor x in screenshot pixels (required)" },
                                        "y": { "type": "number", "description": "Anchor y in screenshot pixels (required)" },
                                        "dx": { "type": "number", "description": "Horizontal scroll delta (required, may be negative, magnitude at most 100000 or the batch is denied)" },
                                        "dy": { "type": "number", "description": "Vertical scroll delta (required, may be negative, magnitude at most 100000 or the batch is denied)" }
                                    },
                                    "required": ["type", "x", "y", "dx", "dy"],
                                    "additionalProperties": false
                                },
                                {
                                    "type": "object",
                                    "properties": {
                                        "type": { "const": "keypress", "description": "Press a combination of keys (mutating)" },
                                        "keys": { "type": "array", "items": { "type": "string", "maxLength": 32 }, "minItems": 1, "maxItems": 16, "description": "Key names in order, e.g. [\"ctrl\", \"s\"] (required, 1 to 16 non-empty names of at most 32 chars, no control characters)" }
                                    },
                                    "required": ["type", "keys"],
                                    "additionalProperties": false
                                },
                                {
                                    "type": "object",
                                    "properties": {
                                        "type": { "const": "type", "description": "Type literal text (mutating)" },
                                        "text": { "type": "string", "minLength": 1, "maxLength": 100000, "description": "Text to type (required, non-empty, at most 100000 chars)" }
                                    },
                                    "required": ["type", "text"],
                                    "additionalProperties": false
                                },
                                {
                                    "type": "object",
                                    "properties": {
                                        "type": { "const": "wait", "description": "Wait, virtual in dry-run (read-only)" },
                                        "ms": { "type": "integer", "minimum": 0, "description": "Milliseconds to wait (required, minimum 0; a wait past the 60000 ms batch duration budget stops the batch unexecuted)" }
                                    },
                                    "required": ["type", "ms"],
                                    "additionalProperties": false
                                },
                                {
                                    "type": "object",
                                    "properties": {
                                        "type": { "const": "takeover", "description": "Hand control to the human (mutating session state, never auto-run)" },
                                        "reason": { "type": "string", "minLength": 1, "maxLength": 512, "description": "Why control is being handed over (required, non-empty, at most 512 chars)" }
                                    },
                                    "required": ["type", "reason"],
                                    "additionalProperties": false
                                }
                            ]
                        }
                    },
                    "target": {
                        "type": "object",
                        "description": "Optional target context; omitted means an unknown app with no title, which the default policy denies. When given, app_name, window_title, and is_password_or_payment are required and an unknown key refuses with its exact path (a typo'd is_password_or_payment must never read as false); domain and field_hint are optional and may be null",
                        "properties": {
                            "app_name": { "type": "string", "description": "Application name, matched case-insensitively against the allowlist (required when target is given)" },
                            "window_title": { "type": "string", "description": "Active window title (required when target is given; sensitive markers in it force takeover)" },
                            "domain": { "type": "string", "nullable": true, "description": "Domain of the target when it is a web surface (optional, may be null; a named domain outside the domain allowlist is denied)" },
                            "field_hint": { "type": "string", "nullable": true, "description": "Hint about the focused field, e.g. an accessibility label (optional, may be null; sensitive markers in it force takeover)" },
                            "is_password_or_payment": { "type": "boolean", "description": "True when the focused field is a password or payment field (required when target is given; true always requires human takeover)" }
                        },
                        "required": ["app_name", "window_title", "is_password_or_payment"],
                        "additionalProperties": false
                    },
                    "approved": {
                        "type": "boolean",
                        "default": false,
                        "description": "Whether a human approved this mutating batch (default false)"
                    },
                    "allowed_apps": {
                        "type": "array",
                        "items": { "type": "string" },
                        "description": "Optional app allowlist for this dry-run simulation only"
                    }
                },
                "required": ["actions"]
            }
        },
        {
            "name": "vibe_assembly_chat_list",
            "description": "List persisted chat conversations (.ai/chats/, ADR-112), newest activity first: id, title, created/updated ms, user turns, message count. Corrupt or misplaced conversation files (wrong suffix or folder) are named in `errors`, never silently dropped. The default document is bounded to 8192 pretty-printed bytes with any omission counted in document_omitted and the exact retrieval named in document_full (ADR-638); an explicit limit returns exactly that many rows unbounded, and full:true returns every conversation and error unbounded (refuses beside limit). Read-only. Workspace-bound: outside a workspace it refuses with next_action init_workspace and creates nothing.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "limit": { "type": "integer", "minimum": 1, "maximum": 500, "default": 50, "description": "Max conversations returned (1..=500, default 50); the total and any omission are stated. Omitted bounds the document to 8192 pretty-printed bytes (ADR-638); an explicit limit returns exactly that many rows unbounded and refuses beside full" },
                    "full": { "type": "boolean", "default": false, "description": "Return every conversation and error unbounded (default false bounds the default-limit document to 8192 pretty-printed bytes with any omission counted in document_omitted; refuses beside an explicit limit)" }
                }
            }
        },
        {
            "name": "vibe_assembly_chat_show",
            "description": "Show one persisted conversation by id: header plus messages in append order, each assistant reply carrying its model/latency/prompt-bytes call record when one was measured. The default document is bounded to 8192 pretty-printed bytes keeping the newest messages, with any omission counted in document_omitted and the exact retrieval named in document_full (ADR-638); an explicit tail returns exactly that many messages unbounded, and full:true returns the exact conversation unbounded (refuses beside tail). Unknown or corrupt ids fail closed with a structured error. Read-only. Workspace-bound: outside a workspace it refuses with next_action init_workspace and creates nothing.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "chat_id": { "type": "string", "description": "Conversation id from vibe_assembly_chat_list" },
                    "tail": { "type": "integer", "minimum": 1, "maximum": 1000, "description": "Only the last N messages (1..=1000), exactly and unbounded; omitted bounds the document to 8192 pretty-printed bytes keeping the newest messages (ADR-638); totals are stated either way; refuses beside full" },
                    "full": { "type": "boolean", "default": false, "description": "Return the exact conversation unbounded (default false bounds it to 8192 pretty-printed bytes with any omission counted in document_omitted; refuses beside tail)" }
                },
                "required": ["chat_id"]
            }
        },
        {
            "name": "vibe_assembly_chat_ask",
            "description": "Ask one read-only chat question (ADR-112, beta chat mode): appends the question and the answer to a conversation (a new one, or `chat_id` to continue an existing thread with its turns as context) and returns the answer with the model/latency/prompt-bytes call record when measured (null for the offline mock — unknown, never invented). Chat never writes workspace files; the only write is the conversation file. The role map's chat model/fallbacks/effort apply; an external chat role is refused (the caller does that role itself). A failed query persists a system notice in the thread, like the CLI, and returns a structured error naming the conversation. Workspace-bound: outside a workspace it refuses with next_action init_workspace and creates nothing.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "question": { "type": "string", "description": "The question (required, non-empty)" },
                    "chat_id": { "type": "string", "description": "Continue this existing conversation instead of starting a new one (unknown/corrupt ids refuse before any model call)" },
                    "offline_mock": { "type": "boolean", "default": false, "description": "Deterministic offline answer; never calls the Router (default false)" },
                    "max_tokens": { "type": "integer", "minimum": 1, "maximum": 131072, "description": "Output cap in tokens for this call (1..=131072; wins over the role map's chat value)" },
                    "call_timeout_ms": { "type": "integer", "minimum": 10000, "maximum": 600000, "description": "Completion timeout in milliseconds for this call (10000..=600000; wins over the role map's chat value)" },
                    "router_token": { "type": "string", "description": "Router bearer <redacted> for THIS call only (same handling as run_task router_token)" },
                    "router_api_key": { "type": "string", "description": "Router API key for THIS call only (same handling as run_task router_api_key)" }
                },
                "required": ["question"]
            }
        },
        {
            "name": "vibe_assembly_sync_export",
            "description": "Export a sync bundle (ADR-114, beta): the bundle is plaintext JSONL with no transport and no encryption, so move it only by a channel you trust; conversations, run records (metadata only), and a workspace manifest (paths/sizes/SHA-256) in one checksummed JSONL file at `path` (workspace-relative, confined to the workspace; secret-denied paths are never read or listed, and the bundle target itself may not be a secret path or inside .ai/). File contents travel only with include_contents: true (per-file/total caps stated in the report; contents carrying a secret shape - private-key block or known token prefix - are omitted and stated, and chat/run payloads carrying one are named in secret_shaped_warnings, never by value). The report states encryption: none and the exact plaintext_warning; the bundle file lands owner-only on Unix. Refuses to overwrite an existing bundle without force: true; a previous bundle at the destination is kept out of its own manifest and stated as excluded_destination. Returns the export report. Workspace-bound: outside a workspace it refuses with next_action init_workspace and creates nothing.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "path": { "type": "string", "description": "Bundle path inside the workspace (suggested suffix .va-sync.jsonl)" },
                    "include_contents": { "type": "boolean", "default": false, "description": "Carry workspace file contents, not just the manifest (default false)" },
                    "force": { "type": "boolean", "default": false, "description": "Overwrite an existing bundle file at `path` (default false)" }
                },
                "required": ["path"]
            }
        },
        {
            "name": "vibe_assembly_sync_inspect",
            "description": "Verify a sync bundle (ADR-114, beta; plaintext, no transport, no encryption) without importing: schema version and every entry + trailer checksum are checked, and the report states origin, section counts, whether contents are carried, encryption: none with the exact plaintext_warning (checksums are unkeyed: they detect corruption, not an editor who reseals them), and secret_shaped_warnings naming any secret-shaped material the bundle carries. Imports nothing. A corrupt, truncated, edited, or wrong-schema bundle fails closed with a structured error naming the line or entry. Workspace-bound: outside a workspace it refuses with next_action init_workspace and creates nothing.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "path": { "type": "string", "description": "Bundle path inside the workspace" }
                },
                "required": ["path"]
            }
        },
        {
            "name": "vibe_assembly_sync_import",
            "description": "Import a sync bundle (ADR-114, beta; plaintext, no transport, no encryption) into this workspace: append-only merge — new chats/runs are added, existing chats gain only messages they lack, conflicts are stated with the local side kept, nothing is ever overwritten, and re-importing the same bundle is a stated no-change. Workspace files are written only when the bundle carries contents AND apply_contents: true, and then only to paths that do not exist yet. Secret-denied or escaping manifest paths reject the whole bundle before any write. The report states encryption: none, the exact plaintext_warning, and secret_shaped_warnings; imported contents and chat files land owner-only on Unix. REQUIRES confirm: true — without it the call is refused and nothing is read or written; inspect first with vibe_assembly_sync_inspect. Workspace-bound: outside a workspace it refuses with next_action init_workspace and creates nothing.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "path": { "type": "string", "description": "Bundle path inside the workspace" },
                    "confirm": { "type": "boolean", "description": "Must be exactly true to import; anything else is a structured refusal" },
                    "apply_contents": { "type": "boolean", "default": false, "description": "Also write carried file contents to missing paths (default false; never overwrites)" }
                },
                "required": ["path", "confirm"]
            }
        },
        {
            "name": "vibe_assembly_graph_health",
            "description": "Graph health (ADR-100) over text edges: dependency cycles (strongly connected file sets over exact/resolved import edges) and dead-code CANDIDATES (zero exact/resolved inbound, not an entry point — candidates only, never claimed dead; macros, reflection, FFI, trait dispatch, and external callers are invisible to text edges). Ambiguous edges are counted, never given a target; per-candidate ambiguous inbound is stated. The default document is bounded to 8192 bytes with any omission counted and the exact retrieval named (ADR-641); full:true returns every cycle and candidate exact, and a stated max_cycles/max_candidates binds exactly that many, while full beside a stated count refuses. SCIP-resolved edges are not consulted. Workspace-bound: outside a workspace it refuses with next_action init_workspace and creates nothing.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "max_cycles": { "type": "integer", "minimum": 1, "maximum": 200, "default": 20, "description": "Max cycles returned (1..=200, default 20); a stated count binds exactly" },
                    "max_candidates": { "type": "integer", "minimum": 1, "maximum": 500, "default": 50, "description": "Max dead-code candidates returned (1..=500, default 50); a stated count binds exactly" },
                    "full": { "type": "boolean", "default": false, "description": "Exact unbounded health document instead of the bounded default (default false, ADR-641); refuses beside a stated max count" }
                }
            }
        },
        {
            "name": "vibe_assembly_explore",
            "description": "Cheap exploration (ADR-489): a byte-budgeted module map plus hub symbols for the workspace, without reading file contents into context, before orienting on a task. Read-only; writes nothing. The explicit budget_bytes (256..=65536, required) bounds the compact-JSON bytes of the shown module and hub rows (basis stated in the document); rows that do not fit are omitted and counted, never truncated, and an out-of-range budget refuses -32602 naming budget_bytes instead of being defaulted or clamped. Modules rank by symbol count; hubs rank by exact/resolved edge degree only, ambiguous edges are counted and never rank anything; the .ai/ contract is excluded. workspace_scale is small at or below 12 files and 120 symbols (recommended_entry light: skip explore/orient overhead and read the few files or run the task directly, ADR-491), standard above either bound (recommended_entry full). One exact next_action: orient (the map is revealed; call vibe_assembly_orient with a query and budget for the task files), light_entry (small workspace; the detail names the direct path), raise_budget (the budget cannot hold even the smallest module row), or inspect (no indexed source). Workspace-bound: outside a workspace it refuses with next_action init_workspace and creates nothing.",
            "description": "Cheap exploration (ADR-490): a byte-budgeted module map plus hub symbols for the workspace, without reading file contents into context, before orienting on a task. Read-only; writes nothing. The explicit budget_bytes (256..=65536, required) bounds the compact-JSON bytes of the shown module and hub rows (basis stated in the document); rows that do not fit are omitted and counted, never truncated, and an out-of-range budget refuses -32602 naming budget_bytes instead of being defaulted or clamped. Modules rank by symbol count; hubs rank by exact/resolved edge degree only, ambiguous edges are counted and never rank anything; the .ai/ contract is excluded. One exact next_action: orient (the map is revealed; call vibe_assembly_orient with a query and budget for the task files), raise_budget (the budget cannot hold even the smallest module row), or inspect (no indexed source). Workspace-bound: outside a workspace it refuses with next_action init_workspace and creates nothing.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "budget_bytes": { "type": "integer", "minimum": 256, "maximum": 65536, "description": "Explicit byte budget for the summary rows (required, 256..=65536); refused outside the range, never defaulted or clamped" }
                },
                "required": ["budget_bytes"]
            }
        },
        {
            "name": "vibe_assembly_orient",
            "description": "Boss orientation (ADR-422): understand first, then cut, then execute. Read-only; writes nothing. Step 0 (omit step/seen_ids/spent_bytes) reveals the top ranked file/symbol chunk for `query` inside the explicit total `budget_bytes`; ranking is personalized PageRank over exact/resolved edges only, seeded by task-mentioned and query-matched symbols, and ambiguous edges are labelled in a separate ambiguous_edges list (to_file null, candidates stated) and never decide ranking or inclusion. Each document carries a receipt (bytes_spent_this_step, cumulative_bytes never past budget_bytes, remaining_bytes, files/symbols revealed; basis stated in the receipt) and one exact next_action: expand | cut_slice | budget_exhausted. To expand, re-call with the same query and budget_bytes, step = previous step + 1, spent_bytes = previous receipt cumulative_bytes, and seen_ids = the previous document's seen_ids verbatim (a spent_bytes below the seen entries' own reveal cost refuses as an incoherent receipt, ADR-435); the next chunk reveals only entries not already seen (seen_files also excludes whole files already read elsewhere; each must bind to a scanned file). step_bytes bounds one chunk (default: the smaller of budget_bytes and 8192; a single first entry may exceed the chunk, never the total budget). Matcher (ADR-423, ADR-543): question stopwords never seed, a guarded abbreviation prefix binds authentication to auth.rs and protocol to proto.rs, each entry states match_strength (inverse document frequency to the 1.5 power over matched query tokens with filename/symbol evidence weights, rare tokens outweigh common ones), and a step reveals the strong band of unseen matches (at least 40% of the strongest unseen strength, only a strong task mention exempt, ADR-608) with weaker matches, test files (unless the query states a test token), and module re-export files left for the next expansion step, and match_confidence (high|low|none, basis stated with the measured numbers) decides padding: high confidence reveals matched entries without graph-rank padding, low/none widens the step chunk x2 automatically (receipt widened_from_step_bytes states it) and admits graph-rank entries. An empty repo answers status empty with next_action cut_slice and a detail saying no slice exists. Unknown, mistyped, or out-of-range arguments refuse -32602 naming the argument; nothing is defaulted or clamped silently. Workspace-bound: outside a workspace it refuses with next_action init_workspace and creates nothing.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "query": { "type": "string", "description": "Task or question to orient on (required, non-empty, at most 4096 bytes); naming a symbol seeds its ranking" },
                    "budget_bytes": { "type": "integer", "minimum": 256, "maximum": 1048576, "description": "Explicit total byte budget for the whole orientation (required, 256..=1048576); cumulative spend across steps never exceeds it" },
                    "step_bytes": { "type": "integer", "minimum": 256, "maximum": 65536, "description": "Per-step chunk bound (256..=65536, no larger than budget_bytes; default the smaller of budget_bytes and 8192)" },
                    "step": { "type": "integer", "minimum": 0, "maximum": 1000, "default": 0, "description": "Expansion step (0..=1000, default 0); step 0 states no seen_ids/spent_bytes, later steps state both from the previous document" },
                    "spent_bytes": { "type": "integer", "minimum": 0, "maximum": 1048576, "default": 0, "description": "Previous receipt cumulative_bytes (0..=1048576, default 0); must not exceed budget_bytes, and a stated spend below the seen entries' own reveal cost refuses as an incoherent receipt instead of revealing past the budget (ADR-435)" },
                    "seen_ids": { "type": "array", "items": { "type": "string" }, "description": "Entry ids already revealed: pass the previous document's seen_ids verbatim (at most 10000, each once; an id matching no current entry refuses)" },
                    "seen_files": { "type": "array", "items": { "type": "string" }, "description": "Files already read elsewhere to exclude whole (each must bind to a scanned file: root-relative as listed by repomap, ./-prefixed, lexically normalisable, or absolute under the root)" }
                },
                "required": ["query", "budget_bytes"]
            }
        },
        {
            "name": "vibe_assembly_prior_art",
            "description": "Prior-art gate (ADR-425): before implementing an idea or wave, search the workspace archive (experience lessons, decisions, changelog, known bugs, incidents) for what was already tried. Read-only; writes nothing. Returns status precedent_found | no_precedent | empty_archive | truncated_archive, ranked matches (source, file, title, matched tokens, strength, bounded excerpt), documents searched, sources searched, absent, and truncated stated (a source past the per-source document cap states itself in sources_truncated, and a no-match searched prefix answers truncated_archive with next_action search_truncated_sources instead of certifying proceed over documents never judged, ADR-441), and one exact next_action: read_precedent | proceed | seed_archive | search_truncated_sources. Question stopwords never seed; an empty or stopword-only query refuses naming query. An archive file that exists but cannot be read refuses naming the file instead of answering as an empty archive, and a stated decisions, changelog, or known-bugs record inside .ai/ under a case-variant, hyphen, or backup name, or a known-bugs record at the root, refuses by name instead of reading as an absent source (ADR-432), and a recorded incident store that cannot state itself coherently refuses by name instead of precedent read from dropped stated lines (ADR-434). Workspace-bound: outside a workspace it refuses with next_action init_workspace and creates nothing.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "query": { "type": "string", "description": "The idea or wave to check for precedent (required, non-empty, at most 4096 bytes); name its own words: mechanism, surface, or file" }
                },
                "required": ["query"]
            }
        },
        {
            "name": "vibe_assembly_record_incident",
            "description": "Incident knowledge base (ADR-427): record one failure with symptom, root_cause, verified_fix, and regression_guard under a unique signature in .ai/INCIDENTS.md, searchable through vibe_assembly_prior_art so the same bug is never debugged twice. A duplicate signature refuses naming the recorded entry; blank, padded, multi-line, or over-cap fields refuse naming the field; a stated incident store at the root or under a case-variant or backup name refuses by name instead of reading as zero incidents (ADR-430), and a recorded store that cannot state itself coherently (duplicate signature or field, a stated line no reader binds, an impossible date) refuses by name on load, list, record, and prior-art instead of dropping stated lines (ADR-434). Writes only .ai/INCIDENTS.md. Workspace-bound: outside a workspace it refuses with next_action init_workspace and creates nothing.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "signature": { "type": "string", "description": "Stable short name, unique in the store (required)" },
                    "symptom": { "type": "string", "description": "What was observed (required, one line)" },
                    "root_cause": { "type": "string", "description": "Why it happened, diagnosed (required, one line)" },
                    "verified_fix": { "type": "string", "description": "The fix that was verified (required, one line)" },
                    "regression_guard": { "type": "string", "description": "The test or check that keeps it from returning (required, one line)" }
                },
                "required": ["signature", "symptom", "root_cause", "verified_fix", "regression_guard"]
            }
        },
        {
            "name": "vibe_assembly_tool_detail",
            "description": "Load the full description and argument semantics for one or more tools by name (progressive disclosure, ADR-166): tools/list is a slim catalog (name, one-line summary, schema shape with property descriptions stripped but minimum/maximum/default kept), so call this before the first use of a tool, or whenever the summary leaves any doubt, instead of guessing argument meaning, ranges, defaults, or side effects. Pass `tool` (one name) or `tools` (array of names); returns the full catalog entries. An unknown name fails closed and lists every valid name. Works anywhere, inside or outside a workspace, and reads/writes nothing.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "tool": { "type": "string", "description": "One tool name, e.g. vibe_assembly_run_task" },
                    "tools": { "type": "array", "items": { "type": "string" }, "description": "Several tool names to load in one call" }
                }
            }
        }
    ]);
    // ADR-200: the live computer-use tool reuses the dry-run
    // actions/target schemas verbatim (cloned, never retyped) so
    // the two surfaces cannot drift; only the enable/allowlist
    // arguments and the physical-pixel semantics differ.
    if let Some(entries) = catalog.as_array_mut() {
        if let Some(dry) = entries
            .iter()
            .find(|e| e["name"].as_str() == Some("vibe_assembly_computer_use_dry_run"))
            .cloned()
        {
            let mut actions = dry["inputSchema"]["properties"]["actions"].clone();
            actions["description"] = json!("Ordered action batch (required, 1 to 50 actions; an empty or over-long batch is a denied verdict, not an error). Each item is one action object whose type fixes its exact key set. Coordinates are PHYSICAL screen pixels validated against the real display bounds; scroll dy/dx are wheel notches (positive dy scrolls down, live cap 1000 notches per axis); type/keypress never run on a password/payment target (takeover instead)");
            let target = dry["inputSchema"]["properties"]["target"].clone();
            entries.push(json!({
                "name": "vibe_assembly_computer_use_live",
                "description": "LIVE Computer Use (ADR-200): inject REAL OS mouse/keyboard input and capture real screenshots (Windows SendInput/GDI compile-checked only and unverified on a live Windows host, Linux X11/XTEST trial-verified on Xvfb only; macOS/Wayland fail closed). Dry-run is the default everywhere: this tool refuses unless enable_live is true AND allowed_apps is a non-empty allowlist, the actually-focused window must match target.app_name and the allowlist (unknown/mismatched focus denies with zero execution), and a password/payment target returns takeover_required with zero execution and zero screenshots. While live, .ai/computer_use_live.json states live then stopped, and a stated indicator or audit copy at the root or under a hyphen, case-variant, or backup name refuses by name instead of going stale; creating .ai/computer_use_stop halts between actions, and a stated stop at the root or under a hyphen, case-variant, suffixed, or backup name refuses by name instead of reading as no stop; every mutating action is receipted with before/after screenshot hashes in .ai/computer_use_audit.jsonl (typed text redacted). Returns verdict allowed | takeover_required | denied with the proven focused target and screen bounds. Workspace-bound: outside a workspace it refuses with next_action init_workspace and creates nothing.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "actions": actions,
                        "target": target,
                        "enable_live": {
                            "type": "boolean",
                            "default": false,
                            "description": "Explicit per-session enable for real OS input (required, must be true, default false; false or omitted refuses and nothing touches the OS)"
                        },
                        "allowed_apps": {
                            "type": "array",
                            "minItems": 1,
                            "items": { "type": "string" },
                            "description": "App allowlist for this live session (required, at least one; the focused app must match an entry exactly, case-insensitive)"
                        },
                        "allowed_domains": {
                            "type": "array",
                            "items": { "type": "string" },
                            "description": "Optional domain allowlist when the target names a domain"
                        },
                        "approver": {
                            "type": "string",
                            "description": "Who enabled live control, recorded in the audit log (optional)"
                        }
                    },
                    "required": ["actions", "target", "enable_live", "allowed_apps"]
                }
            }));
        }
    }
    // ADR-179: unknown arguments are refused server-side
    // (`validate_tool_args`), so the advertised schema says so.
    // ADR-621: registration, approval, and visibility are
    // separate decisions; every registered tool states its
    // machine-readable risk class from one table, so a
    // client's approval UI never has to parse prose to tell
    // a read-only tool from a destructive one.
    if let Some(entries) = catalog.as_array_mut() {
        for entry in entries {
            if let Some(schema) = entry.get_mut("inputSchema") {
                schema["additionalProperties"] = json!(false);
            }
            let name = entry["name"].as_str().unwrap_or("").to_string();
            entry["annotations"] = tool_annotations(&name);
        }
    }
    catalog
}

/// The one risk-class table (ADR-621): read-only, destructive,
/// idempotent, and open-world hints per registered tool.
/// Action-dependent tools carry their worst case
/// (`agent_roles` set, `agent_runs` cancel/resume,
/// `plan` run/step, `session_dag` rollback). An unknown or
/// newly registered tool defaults to non-read-only and
/// destructive, so registration can never silently claim
/// safety; the census test pins the read-only set by name.
fn tool_annotations(name: &str) -> Value {
    let (read_only, destructive, idempotent, open_world) = match name {
        // Pure workspace reads: no write, no shell, no network.
        "vibe_assembly_list_blocks"
        | "vibe_assembly_judge_diff"
        | "vibe_assembly_diagnose_blocks"
        | "vibe_assembly_explore"
        | "vibe_assembly_graph_health"
        | "vibe_assembly_orient"
        | "vibe_assembly_prior_art"
        | "vibe_assembly_query_experience"
        | "vibe_assembly_repomap"
        | "vibe_assembly_tool_detail"
        | "vibe_assembly_chat_list"
        | "vibe_assembly_chat_show"
        | "vibe_assembly_sync_inspect"
        | "vibe_assembly_computer_use_dry_run" => (true, false, true, false),
        // Reads that consult the live Router pool.
        "vibe_assembly_auto_combo"
        | "vibe_assembly_router_models"
        | "vibe_assembly_recommend_models" => (true, false, true, true),
        // Doctor writes nothing, but probe:true spends real
        // completions, so it is not idempotent.
        "vibe_assembly_agent_doctor" => (true, false, false, true),
        // Appends to the conversation and calls a model;
        // never writes workspace files.
        "vibe_assembly_chat_ask" => (false, false, false, true),
        // Append-only incident record.
        "vibe_assembly_record_incident" => (false, false, false, false),
        // Destructive workspace writes, closed world.
        "vibe_assembly_patch_block"
        | "vibe_assembly_session_dag"
        | "vibe_assembly_agent_roles"
        | "vibe_assembly_tournament_step"
        | "vibe_assembly_propose_probe_compose"
        | "vibe_assembly_sync_export"
        | "vibe_assembly_sync_import" => (false, true, false, false),
        // Destructive and open world: model spend, shell, or
        // real OS input.
        "vibe_assembly_run_task"
        | "vibe_assembly_plan"
        | "vibe_assembly_agent_runs"
        | "vibe_assembly_computer_use_live" => (false, true, false, true),
        _ => (false, true, false, true),
    };
    json!({
        "readOnlyHint": read_only,
        "destructiveHint": destructive,
        "idempotentHint": idempotent,
        "openWorldHint": open_world,
    })
}

/// Environment variable restricting which MCP tools this
/// server exposes (ADR-642). Absent or blank means every
/// registered tool; `read_only` means exactly the tools whose
/// ADR-621 risk class states `readOnlyHint`; anything else is
/// a comma-separated allowlist of exact tool names. A stated
/// value that cannot bind refuses startup by name, never a
/// silent fall back to all-visible (the ADR-207 shape).
pub const MCP_TOOLS_ENV: &str = "VIBE_ASSEMBLY_MCP_TOOLS";

/// The one visibility predicate (ADR-642): `tools/list`,
/// `vibe_assembly_tool_detail`, and dispatch all gate on
/// `visible`, so a hidden tool cannot stay callable or
/// describable behind an unlisted name.
#[derive(Debug, Clone, PartialEq, Eq)]
enum ToolVisibility {
    All,
    Only(BTreeSet<String>),
}

impl ToolVisibility {
    fn visible(&self, name: &str) -> bool {
        match self {
            ToolVisibility::All => true,
            ToolVisibility::Only(names) => names.contains(name),
        }
    }

    /// Resolve the stated environment value. `read_only`
    /// derives from the one risk-class table, so the preset
    /// can never drift from the hints clients already see.
    fn parse(value: Option<&std::ffi::OsStr>) -> Result<ToolVisibility, String> {
        let Some(value) = value else {
            return Ok(ToolVisibility::All);
        };
        let Some(text) = value.to_str() else {
            return Err(format!(
                "{MCP_TOOLS_ENV} is set to a non-UTF8 value; unset it, or set read_only or a comma-separated list of exact tool names; nothing was executed"
            ));
        };
        if text.trim().is_empty() {
            return Ok(ToolVisibility::All);
        }
        let catalog = tool_catalog();
        let registered: Vec<&str> = catalog
            .as_array()
            .map(|entries| entries.iter().filter_map(|e| e["name"].as_str()).collect())
            .unwrap_or_default();
        let stated: Vec<&str> = text.split(',').map(str::trim).collect();
        if stated == ["read_only"] {
            return Ok(ToolVisibility::Only(
                registered
                    .into_iter()
                    .filter(|name| tool_annotations(name)["readOnlyHint"].as_bool() == Some(true))
                    .map(str::to_string)
                    .collect(),
            ));
        }
        let mut names = BTreeSet::new();
        for name in stated {
            if name.is_empty() {
                return Err(format!(
                    "{MCP_TOOLS_ENV} states an empty tool name; state exact tool names separated by commas, read_only alone, or unset it; nothing was executed"
                ));
            }
            if name == "read_only" {
                return Err(format!(
                    "{MCP_TOOLS_ENV}: read_only must stand alone, not beside tool names; nothing was executed"
                ));
            }
            if !registered.contains(&name) {
                return Err(format!(
                    "{MCP_TOOLS_ENV} names `{}`, which is not a registered tool; valid names: {}; nothing was executed",
                    va_core::runtime::bounded_value_echo(name),
                    registered.join(", ")
                ));
            }
            if !names.insert(name.to_string()) {
                return Err(format!(
                    "{MCP_TOOLS_ENV} states `{name}` twice; state each tool once; nothing was executed"
                ));
            }
        }
        Ok(ToolVisibility::Only(names))
    }

    fn from_env() -> Result<ToolVisibility, String> {
        ToolVisibility::parse(std::env::var_os(MCP_TOOLS_ENV).as_deref())
    }
}

/// The refusal a hidden tool earns at dispatch and at tool
/// detail (ADR-642): machine-readable, naming the operator
/// fix, executing and describing nothing.
fn hidden_tool_error(name: &str) -> Value {
    let message =
        format!("tool `{name}` is hidden by this server's {MCP_TOOLS_ENV} visibility filter");
    json!({
        "code": -32601,
        "message": message,
        "data": {
            "kind": "tool_hidden",
            "message": message,
            "next_action": "list_tools",
            "next_action_detail": format!(
                "call tools/list for the tools this server exposes and use one of those; to enable `{name}` the operator must restart this server with {MCP_TOOLS_ENV} unset or naming it; nothing executed"
            ),
        }
    })
}

/// Fail-closed argument validation against the catalog schema
/// (ADR-179, nested since ADR-192, map keys since ADR-193,
/// discriminated items since ADR-197): an
/// unknown key, a wrong-typed value, an out-of-enum string, or a
/// number outside its stated minimum/maximum refuses with
/// `-32602` instead of being silently ignored while the tool runs
/// with defaults — a caller who typo'd `offline_mok` or passed
/// `max_steps: "5"` must not get a live run they did not ask for.
/// Validation recurses into nested object and array-item schemas
/// (`roles.<role>.max_tokens`, `limits.max_steps`,
/// `candidates[0].cost_micros`, `steps[0].role`), and a
/// `propertyNames` enum closes a map argument's key set
/// (`role_models.cod`, `role_effort.wizard`), so the
/// machine-readable ranges the slim catalog advertises are the
/// ranges enforced at nested depth, where no handler structured
/// error exists to preempt: top-level ranges and required keys
/// stay handler-owned, because several tools answer those with a
/// structured refusal document (`invalid_limit`,
/// `invalid_models_timeout`, `confirmation_required`) a caller
/// switches on, and a generic -32602 would erase it. Unknown
/// tools skip this (they
/// earn the unknown-tool error). Null semantics (ADR-198): a
/// top-level argument given as `null` counts as omitted (the
/// boundary strips it before any handler runs, so every handler
/// reads it the same way), but a nested `null` — inside an
/// object argument, a map value, or an array item — refuses
/// here with its exact path, exactly like a wrong type, unless
/// the schema states `"nullable": true` (only the computer-use
/// target's `domain`/`field_hint`). Before this, a nested null
/// slipped past the validator and reached whichever handler
/// happened to parse that shape, so `limits.max_steps: null`
/// and `roles.code.model: null` refused in handler prose with
/// no dotted path while `target.app_name: null` read as a
/// missing required field only by accident of its parser, and
/// an unknown key carrying `null` bypassed key closure
/// entirely — a typo the caller never heard about.
fn validate_tool_args(name: &str, args: &Value) -> Result<(), Value> {
    let catalog = tool_catalog();
    let Some(entry) = catalog
        .as_array()
        .and_then(|entries| entries.iter().find(|e| e["name"].as_str() == Some(name)))
    else {
        return Ok(());
    };
    if args.is_null() {
        return Ok(());
    }
    if !args.is_object() {
        return Err(json!({
            "code": -32602,
            "message": format!("arguments for {name} must be a JSON object"),
        }));
    }
    validate_arg_value(name, "", &entry["inputSchema"], args, 0)
}

/// One value against one schema node; `path` is the dotted
/// argument path (`limits.max_steps`) named in every refusal, so
/// a nested mistake points at the exact field, never at the
/// parent object the caller then has to guess inside.
fn validate_arg_value(
    name: &str,
    path: &str,
    spec: &Value,
    value: &Value,
    depth: usize,
) -> Result<(), Value> {
    let refuse = |message: String| json!({ "code": -32602, "message": message });
    if value.is_null() {
        // ADR-198: depth 0 is the arguments object, 1 a
        // top-level argument (null = omitted, stripped at the
        // boundary); deeper is nested, where null refuses with
        // its exact path unless the schema states nullable.
        if depth <= 1 || spec["nullable"].as_bool() == Some(true) {
            return Ok(());
        }
        return Err(refuse(format!(
            "argument `{path}` for {name} must not be null (omit it instead)"
        )));
    }
    if let Some(want) = spec["type"].as_str() {
        let ok = match want {
            "string" => value.is_string(),
            "boolean" => value.is_boolean(),
            // Every integer argument in the catalog is a
            // count/id/timeout: a negative value is a caller
            // error, not a silent default.
            "integer" => value.as_u64().is_some(),
            "number" => value.is_number(),
            "array" => value.is_array(),
            "object" => value.is_object(),
            _ => true,
        };
        if !ok {
            return Err(refuse(format!(
                "argument `{path}` for {name} must be of type {want}"
            )));
        }
    }
    if let Some(allowed) = spec["enum"].as_array() {
        if !allowed.contains(value) {
            let names: Vec<String> = allowed
                .iter()
                .filter_map(|v| v.as_str().map(str::to_string))
                .collect();
            return Err(refuse(format!(
                "argument `{path}` for {name} must be one of: {}",
                names.join(", ")
            )));
        }
    }
    if let Some(want) = spec.get("const") {
        if want != value {
            return Err(refuse(format!(
                "argument `{path}` for {name} must be {want}"
            )));
        }
    }
    // ADR-197: a discriminated item schema (the computer-use
    // action batch) states one variant per `type` value. Exactly
    // one variant must match; when none does, the refusal is the
    // matching-`type` variant's own error, so the caller reads the
    // exact missing/unknown field (`actions[0].button`) instead of
    // a generic oneOf mismatch they then have to guess inside. An
    // unknown `type` names every known value.
    if let Some(variants) = spec["oneOf"].as_array() {
        let mut matched = 0usize;
        let mut typed_error: Option<Value> = None;
        let mut known: Vec<String> = Vec::new();
        for variant in variants {
            if let Some(kind) = variant["properties"]["type"]["const"].as_str() {
                known.push(kind.to_string());
            }
            match validate_arg_value(name, path, variant, value, depth) {
                Ok(()) => matched += 1,
                Err(error) => {
                    let variant_kind = variant["properties"]["type"]["const"].as_str();
                    let given_kind = value.get("type").and_then(|v| v.as_str());
                    if variant_kind.is_some() && variant_kind == given_kind {
                        typed_error = Some(error);
                    }
                }
            }
        }
        if matched != 1 {
            if let Some(error) = typed_error {
                return Err(error);
            }
            return Err(refuse(format!(
                "argument `{path}.type` for {name} must be one of: {}",
                known.join(", ")
            )));
        }
        return Ok(());
    }
    // Depth 0 is the arguments object, 1 a top-level
    // argument (handler-owned ranges), 2+ a nested field.
    if depth > 1 {
        if let Some(text) = value.as_str() {
            let chars = text.chars().count() as u64;
            let lo = spec["minLength"].as_u64();
            let hi = spec["maxLength"].as_u64();
            if lo.is_some_and(|lo| chars < lo) || hi.is_some_and(|hi| chars > hi) {
                let range = match (lo, hi) {
                    (Some(lo), Some(hi)) => format!("{lo}..={hi} chars"),
                    (Some(lo), None) => format!("at least {lo} chars"),
                    (None, Some(hi)) => format!("at most {hi} chars"),
                    (None, None) => unreachable!("a bound fired, so a bound exists"),
                };
                return Err(refuse(format!(
                    "argument `{path}` for {name} must be {range} (got {chars})"
                )));
            }
        }
        if let Some(n) = value.as_u64() {
            let lo = spec["minimum"].as_u64();
            let hi = spec["maximum"].as_u64();
            if lo.is_some_and(|lo| n < lo) || hi.is_some_and(|hi| n > hi) {
                let range = match (lo, hi) {
                    (Some(lo), Some(hi)) => format!("{lo}..={hi}"),
                    (Some(lo), None) => format!("minimum {lo}"),
                    (None, Some(hi)) => format!("maximum {hi}"),
                    (None, None) => unreachable!("a bound fired, so a bound exists"),
                };
                return Err(refuse(format!(
                    "argument `{path}` for {name} must be {range} (got {n})"
                )));
            }
        }
    }
    if let Some(items) = value.as_array() {
        if let Some(max) = spec["maxItems"].as_u64().filter(|_| depth > 1) {
            if items.len() as u64 > max {
                return Err(refuse(format!(
                    "argument `{path}` for {name} carries {} items (maximum {max})",
                    items.len()
                )));
            }
        }
        if let Some(min) = spec["minItems"].as_u64().filter(|_| depth > 1) {
            if (items.len() as u64) < min {
                return Err(refuse(format!(
                    "argument `{path}` for {name} carries {} items (minimum {min})",
                    items.len()
                )));
            }
        }
        let item_spec = &spec["items"];
        if item_spec.is_object() {
            // The plain array-of-strings refusal keeps its exact
            // wording; richer item schemas recurse per element.
            if item_spec["properties"].is_object()
                || item_spec["minimum"].is_u64()
                || item_spec["oneOf"].is_array()
                || item_spec["maxLength"].is_u64()
            {
                for (idx, item) in items.iter().enumerate() {
                    validate_arg_value(
                        name,
                        &format!("{path}[{idx}]"),
                        item_spec,
                        item,
                        depth + 1,
                    )?;
                }
            } else if let Some(item_type) = item_spec["type"].as_str() {
                // ADR-198: name the exact item, so a null (or
                // wrong-typed) entry points at `files_touched[1]`,
                // not at the whole array the caller then guesses
                // inside.
                for (idx, item) in items.iter().enumerate() {
                    let bad = match item_type {
                        "string" => !item.is_string(),
                        "integer" => item.as_u64().is_none(),
                        "boolean" => !item.is_boolean(),
                        "object" => !item.is_object(),
                        _ => false,
                    };
                    if bad {
                        return Err(refuse(format!(
                            "argument `{path}[{idx}]` for {name} must be of type {item_type} (the array is {item_type} items; null is not an item, omit it)"
                        )));
                    }
                }
            }
        }
    }
    if let Some(given) = value.as_object() {
        let properties = spec["properties"].as_object();
        if let Some(required) = spec["required"].as_array().filter(|_| depth > 1) {
            for key in required.iter().filter_map(|v| v.as_str()) {
                if !given.contains_key(key) {
                    let at = if path.is_empty() {
                        key.to_string()
                    } else {
                        format!("{path}.{key}")
                    };
                    return Err(refuse(format!("argument `{at}` for {name} is required")));
                }
            }
        }
        for (key, child) in given {
            // ADR-198: no null skip here — key closure below
            // must fire for an unknown key even when its value
            // is null, and the recursion decides whether a
            // known key may be null at this depth.
            let child_path = if path.is_empty() {
                key.clone()
            } else {
                format!("{path}.{key}")
            };
            // ADR-193: a map argument (`role_models`,
            // `role_effort`, `roles`) closes its key set with a
            // `propertyNames` enum; an unknown role key refuses
            // here with its exact path instead of reaching a
            // handler that would run without the override the
            // caller thought they had set.
            if let Some(allowed) = spec["propertyNames"]["enum"].as_array() {
                if !allowed.iter().any(|v| v.as_str() == Some(key.as_str())) {
                    let known: Vec<&str> = allowed.iter().filter_map(|v| v.as_str()).collect();
                    return Err(refuse(format!(
                        "unknown argument `{child_path}` for {name} (known: {})",
                        known.join(", ")
                    )));
                }
            }
            if let Some(child_spec) = properties.and_then(|props| props.get(key)) {
                validate_arg_value(name, &child_path, child_spec, child, depth + 1)?;
            } else if spec["additionalProperties"].is_object() {
                // A map-shaped argument (`roles`): every value
                // answers to the one nested schema.
                validate_arg_value(
                    name,
                    &child_path,
                    &spec["additionalProperties"],
                    child,
                    depth + 1,
                )?;
            } else if spec["additionalProperties"].as_bool() == Some(false) {
                let mut known: Vec<&str> = properties
                    .map(|props| props.keys().map(String::as_str).collect())
                    .unwrap_or_default();
                known.sort_unstable();
                return Err(refuse(if path.is_empty() {
                    format!(
                        "unknown argument `{key}` for {name} (known: {})",
                        known.join(", ")
                    )
                } else {
                    format!(
                        "unknown argument `{child_path}` for {name} (known: {})",
                        known.join(", ")
                    )
                }));
            } else if child.is_null() && depth >= 1 {
                // ADR-198: a nested null under a schema that
                // states no shape for it still refuses with its
                // exact path instead of reaching a handler.
                return Err(refuse(format!(
                    "argument `{child_path}` for {name} must not be null (omit it instead)"
                )));
            }
            // No properties and no additionalProperties rule: a
            // free-form map value (`role_models.<role>` is a
            // plain string schema), whose handler owns any
            // semantics the schema cannot state. Since ADR-197
            // no catalog object argument is free-form: the last
            // two (tournament candidates, computer-use
            // actions/target) close their key sets above.
        }
    }
    Ok(())
}

/// One-line catalog summary per tool (ADR-166): what it does, the
/// trap a caller must not fall into, and `[workspace]` when the
/// tool refuses outside a workspace (the initialize instructions
/// define the marker). Anything longer belongs in the full
/// description, loaded on demand via `vibe_assembly_tool_detail`.
fn tool_summary(name: &str) -> &'static str {
    match name {
        "vibe_assembly_list_blocks" => {
            "List hash-anchored code blocks of a file (bounded; full:true exact). [workspace]"
        }
        "vibe_assembly_patch_block" => {
            "Patch one hash-anchored block (hash from list_blocks). [workspace]"
        }
        "vibe_assembly_judge_diff" => {
            "Judge a unified diff against anti-slop/minimalism rules."
        }
        "vibe_assembly_session_dag" => {
            "Session DAG: status|fork|rollback|compact. [workspace]"
        }
        "vibe_assembly_auto_combo" => {
            "Optimal 6-role model allocation from the real available pool."
        }
        "vibe_assembly_agent_roles" => {
            "Get/validate/set the role map and run limits; set is [workspace]. Load detail before set."
        }
        "vibe_assembly_router_models" => {
            "Live Router model list with free flags; pick role models from this."
        }
        "vibe_assembly_run_task" => {
            "Run a task through the full loop; blocks until done; switch on result next_action. Load detail first. [workspace]"
        }
        "vibe_assembly_plan" => {
            "External-Boss plan: create|run|step|status|cancel|preview. [workspace]"
        }
        "vibe_assembly_agent_runs" => {
            "Runs: list|status|logs|summary|diff|steer|cancel|resume; next_action decides. [workspace]"
        }
        "vibe_assembly_agent_doctor" => {
            "Pre-flight checks with fixes; probe:true also tests models with completions."
        }
        "vibe_assembly_recommend_models" => {
            "Ranked model picks for one role from the live pool, reasons stated."
        }
        "vibe_assembly_repomap" => {
            "Compact hash-anchored repo symbol map within a token budget. [workspace]"
        }
        "vibe_assembly_diagnose_blocks" => {
            "Pinpoint compiler errors to hash-anchored blocks. [workspace]"
        }
        "vibe_assembly_tournament_step" => {
            "Tournament over candidate patches; merges the winner. [workspace]"
        }
        "vibe_assembly_propose_probe_compose" => {
            "Propose-Probe-Compose loop over invariant/domain branches. [workspace]"
        }
        "vibe_assembly_query_experience" => {
            "Query durable .ai/EXPERIENCE.md lessons. [workspace]"
        }
        "vibe_assembly_computer_use_dry_run" => {
            "Dry-run a Computer Use batch against the fail-closed safety policy; never touches the OS."
        }
        "vibe_assembly_computer_use_live" => {
            "LIVE Computer Use: real OS input, only with enable_live:true + allowed_apps; focused window must match; sensitive targets take over. [workspace]"
        }
        "vibe_assembly_chat_list" => "List persisted chats, newest first. [workspace]",
        "vibe_assembly_chat_show" => "Show one persisted chat by id. [workspace]",
        "vibe_assembly_chat_ask" => {
            "Ask one read-only chat question; appends to the conversation, never writes workspace files. [workspace]"
        }
        "vibe_assembly_sync_export" => {
            "Export a checksummed sync bundle inside the workspace. [workspace]"
        }
        "vibe_assembly_sync_inspect" => {
            "Verify a sync bundle without importing. [workspace]"
        }
        "vibe_assembly_sync_import" => {
            "Import a sync bundle; requires confirm:true, inspect first. [workspace]"
        }
        "vibe_assembly_graph_health" => {
            "Import-edge cycles and dead-code candidates, never claimed dead (bounded; full:true exact). [workspace]"
        }
        "vibe_assembly_explore" => {
            "Cheap exploration: byte-budgeted module map plus hub symbols, no file contents; switch on next_action. [workspace]"
        }
        "vibe_assembly_orient" => {
            "Boss orientation: ranked map in receipted chunks inside an explicit byte budget; switch on next_action. [workspace]"
        }
        "vibe_assembly_prior_art" => {
            "Prior-art gate: search experience/decisions/changelog/known-bugs/incidents before implementing; switch on next_action. [workspace]"
        }
        "vibe_assembly_record_incident" => {
            "Record one incident (symptom, root cause, verified fix, regression guard) for prior-art search. [workspace]"
        }
        "vibe_assembly_tool_detail" => {
            "Full description and argument semantics for named tool(s); tools/list is slim, load detail before first use."
        }
        _ => "Load detail via vibe_assembly_tool_detail before use.",
    }
}

/// Strip every nested `description` from a schema value (ADR-166):
/// the slim catalog keeps names, types, enums, required, and the
/// machine-readable `minimum`/`maximum`/`default` argument
/// semantics (ADR-191) — the shape a caller needs to form a call
/// without guessing a range — while prose semantics load on
/// demand through `vibe_assembly_tool_detail`. Below the root
/// `inputSchema` (which keeps its `type: object`, as MCP
/// requires), a redundant `type: object` beside `properties` and
/// `type: array` beside `items` are elided (ADR-197): the shape
/// keys already state the type, and the bytes fund the exact
/// computer-use action variants every session now carries. The
/// enforced schema is the full catalog, never this projection.
fn strip_schema_descriptions(value: &mut Value) {
    fn strip(value: &mut Value, root: bool) {
        match value {
            Value::Object(map) => {
                map.remove("description");
                if !root {
                    let redundant = (map.get("type").and_then(|v| v.as_str()) == Some("object")
                        && map.contains_key("properties"))
                        || (map.get("type").and_then(|v| v.as_str()) == Some("array")
                            && map.contains_key("items"))
                        // ADR-619: a string enum states its
                        // type in every value; eliding the
                        // redundant type funds the steer
                        // action inside the slim budget.
                        || (map.get("type").and_then(|v| v.as_str()) == Some("string")
                            && map.contains_key("enum"));
                    if redundant {
                        map.remove("type");
                    }
                }
                for child in map.values_mut() {
                    strip(child, false);
                }
            }
            Value::Array(items) => {
                for child in items {
                    strip(child, false);
                }
            }
            _ => {}
        }
    }
    strip(value, true);
}

/// The slim `tools/list` projection (ADR-166): name, one-line
/// summary, schema shape. The full catalog taxed every agent
/// session ~29 KB before its first call; detail now loads only
/// for the tools actually used.
fn slim_tool_catalog(visibility: &ToolVisibility) -> Value {
    let mut tools = tool_catalog();
    // ADR-642: hidden tools are omitted, never listed.
    if let Some(entries) = tools.as_array_mut() {
        entries.retain(|entry| {
            entry["name"]
                .as_str()
                .is_some_and(|name| visibility.visible(name))
        });
    }
    if let Some(entries) = tools.as_array_mut() {
        for entry in entries {
            let name = entry["name"].as_str().unwrap_or("").to_string();
            entry["description"] = json!(tool_summary(&name));
            // ADR-621: the slim projection keeps every
            // non-default risk hint and elides the MCP
            // defaults (readOnly false, destructive true,
            // idempotent false, openWorld true), which state
            // nothing a client does not already assume.
            if let Some(annotations) = entry.get_mut("annotations").and_then(|a| a.as_object_mut())
            {
                for (key, default) in [
                    ("readOnlyHint", false),
                    ("destructiveHint", true),
                    ("idempotentHint", false),
                    ("openWorldHint", true),
                ] {
                    if annotations.get(key).and_then(|v| v.as_bool()) == Some(default) {
                        annotations.remove(key);
                    }
                }
            }
            if let Some(schema) = entry.get_mut("inputSchema") {
                strip_schema_descriptions(schema);
            }
        }
    }
    tools
}

/// The initialize instructions, byte-identical whenever
/// `vibe_assembly_tool_detail` is visible (ADR-642).
const MCP_INSTRUCTIONS: &str = "tools/list is a slim catalog (name, one-line summary, schema shape with machine-readable minimum/maximum/default where an argument has them): before the first use of a tool, or whenever a summary leaves any doubt about arguments, ranges, defaults, or side effects, call vibe_assembly_tool_detail with its name for the full description instead of guessing. Tools whose summary ends in [workspace] (plus vibe_assembly_agent_roles action set and vibe_assembly_agent_doctor with local_offer) need a Vibe Assembly workspace: outside one they refuse with next_action init_workspace and create nothing: run `vibe-assembly-agent init .` in the launch directory, then retry on this same server (no restart). Unmarked tools work anywhere. A top-level argument given as null counts as omitted; a nested null (inside an object, map, or array argument) refuses with its exact path unless the schema states nullable, so omit nested fields instead of nulling them. On any error, switch on data.next_action instead of parsing prose; every error carries it.";

/// Process a single JSON-RPC string, returning the serialized response (if not a notification).
/// `start` is the launch directory the workspace is discovered from.
pub fn handle_mcp_request(raw: &str, start: &Path) -> Option<String> {
    handle_mcp_request_with(raw, start, &ToolVisibility::All)
}

fn handle_mcp_request_with(raw: &str, start: &Path, visibility: &ToolVisibility) -> Option<String> {
    let frame_error = |id: Value, code: i64, message: String| {
        Some(
            json!({
                "jsonrpc": "2.0",
                "id": id,
                "error": structured_bare_error(
                    json!({ "code": code, "message": message }),
                    None,
                    visibility,
                )
            })
            .to_string(),
        )
    };
    let value: Value = match serde_json::from_str(raw) {
        Ok(v) => v,
        Err(e) => return frame_error(Value::Null, -32700, format!("Parse error: {e}")),
    };
    // Duplicate keys fail closed, never last-wins: `params` is
    // a free-form value, so a repeated tool `name` or argument
    // silently swapped what the caller asked for (the ADR-242
    // envelope census, MCP side).
    if has_duplicate_keys(raw) {
        return frame_error(
            Value::Null,
            -32700,
            "Parse error: duplicate object key in request; send each field once".to_string(),
        );
    }
    // ADR-310: the envelope must state one coherent JSON-RPC
    // 2.0 / MCP request before anything executes. Valid JSON
    // that is not a request object, another stated version,
    // response or unknown fields beside the method, an id no
    // response can be routed by (null, boolean, fractional,
    // array, object), or a notification method carrying an id
    // refuse as an invalid request naming the disagreement —
    // the old reader executed a `jsonrpc: "1.0"` frame and a
    // null-id tool call (unobservable by construction), and
    // answered a request-shaped notification with silence the
    // caller hung on. A refusal echoes the id when it is
    // routable (string or integer), else null.
    let Some(obj) = value.as_object() else {
        return frame_error(
            Value::Null,
            -32600,
            "Invalid request: frame must be one JSON-RPC request object (MCP has no batching)"
                .to_string(),
        );
    };
    let routable_id = obj
        .get("id")
        .filter(|id| id.is_string() || id.as_i64().is_some() || id.as_u64().is_some());
    let refuse = |message: String| {
        frame_error(
            routable_id.cloned().unwrap_or(Value::Null),
            -32600,
            format!("Invalid request: {message}"),
        )
    };
    for key in obj.keys() {
        if !matches!(key.as_str(), "jsonrpc" | "id" | "method" | "params") {
            return refuse(format!(
                "unknown field `{key}` beside the method; a request states only jsonrpc, id, method, and params"
            ));
        }
    }
    if obj.get("jsonrpc").and_then(Value::as_str) != Some("2.0") {
        return refuse(
            "`jsonrpc` must be the string \"2.0\"; this server speaks JSON-RPC 2.0 (MCP)"
                .to_string(),
        );
    }
    let Some(method) = obj
        .get("method")
        .and_then(Value::as_str)
        .filter(|m| !m.is_empty())
    else {
        return refuse("`method` must be a non-empty string naming the request".to_string());
    };
    if obj.contains_key("id") && routable_id.is_none() {
        return refuse(
            "`id` must be a string or an integer a response can be routed by; null, boolean, fractional, array, and object ids execute nothing"
                .to_string(),
        );
    }
    if method.starts_with("notifications/") && obj.contains_key("id") {
        return refuse(format!(
            "`{method}` is a notification and carries no id; drop the id, or send a request method"
        ));
    }
    let req = JsonRpcRequest {
        jsonrpc: "2.0".to_string(),
        id: obj.get("id").cloned(),
        method: method.to_string(),
        params: obj.get("params").cloned(),
    };

    let id = match req.id {
        Some(i) => i,
        None => {
            // Notification: no response required, and nothing
            // executes on a one-way frame.
            return None;
        }
    };

    // ADR-354: params beside the three parameter-light
    // methods bind or refuse before any of them answers;
    // `tools/call` params already refuse in
    // `tools_call_params`, and an unknown method keeps its
    // method-not-found answer whatever it states.
    if let Some(message) = method_params_refusal(&req.method, req.params.as_ref()) {
        return frame_error(id, -32602, message);
    }

    // ADR-642: the instructions name tool_detail only when
    // this server exposes it; the default text is unchanged.
    let instructions = if visibility.visible("vibe_assembly_tool_detail") {
        MCP_INSTRUCTIONS.to_string()
    } else {
        MCP_INSTRUCTIONS.replace(
            "call vibe_assembly_tool_detail with its name for the full description instead of guessing",
            "use only the tools tools/list states; a tool it does not list is not available on this server",
        )
    };
    let result = match req.method.as_str() {
        "initialize" => Ok(json!({
            "protocolVersion": "2024-11-05",
            "capabilities": {
                "tools": {}
            },
            "serverInfo": {
                "name": "vibe-assembly",
                "version": env!("CARGO_PKG_VERSION")
            },
            "instructions": instructions
        })),
        // The standard MCP liveness request; refusing it as an
        // unknown method told clients the server was broken.
        "ping" => Ok(json!({})),
        "tools/list" => Ok(json!({ "tools": slim_tool_catalog(visibility) })),
        "tools/call" => match tools_call_params(req.params.as_ref()) {
            Ok((tool_name, args)) => execute_tool(&tool_name, &args, start, visibility)
                .map_err(|error| structured_bare_error(error, Some(&tool_name), visibility)),
            Err(error) => Err(structured_bare_error(error, None, visibility)),
        },
        other => Err(unknown_method_error(other)),
    };

    let resp = match result {
        Ok(val) => JsonRpcResponse {
            jsonrpc: "2.0",
            id,
            result: Some(val),
            error: None,
        },
        Err(err) => JsonRpcResponse {
            jsonrpc: "2.0",
            id,
            result: None,
            error: Some(err),
        },
    };

    serde_json::to_string(&resp).ok()
}

/// ADR-354: params beside `initialize`, `ping`, and
/// `tools/list` bind or refuse. ADR-310 judged `tools/call`
/// params and left these three dropping theirs: a stated
/// pagination cursor received the first (only) catalog page
/// as if it had bound, a typo'd params key vanished, and a
/// mistyped `protocolVersion` negotiated as if honest.
/// Absent or null params count as omitted; `_meta` rides as
/// the MCP extension point but must be an object. A stated
/// protocol version of any value still negotiates (the
/// server answers with the version it speaks); only a
/// version that is not a non-empty string refuses. Nested
/// keys inside `capabilities` and `clientInfo` stay open:
/// both objects grow fields across protocol revisions.
fn method_params_refusal(method: &str, params: Option<&Value>) -> Option<String> {
    let allowed: &[&str] = match method {
        "initialize" => &["protocolVersion", "capabilities", "clientInfo", "_meta"],
        "ping" => &["_meta"],
        "tools/list" => &["cursor", "_meta"],
        _ => return None,
    };
    let params = match params {
        None | Some(Value::Null) => return None,
        Some(params) => params,
    };
    let Some(params) = params.as_object() else {
        return Some(format!(
            "{method} params must be an object; state only {}",
            allowed.join(", ")
        ));
    };
    for key in params.keys() {
        if !allowed.contains(&key.as_str()) {
            return Some(format!(
                "unknown {method} params field `{key}`; state only {}",
                allowed.join(", ")
            ));
        }
    }
    if let Some(meta) = params.get("_meta") {
        if !meta.is_object() {
            return Some(format!("{method} params `_meta` must be an object"));
        }
    }
    match method {
        "tools/list" => {
            if params.contains_key("cursor") {
                return Some(
                    "tools/list `cursor` would be ignored: the catalog is one complete page with no pagination; drop `cursor`"
                        .to_string(),
                );
            }
        }
        "initialize" => {
            if let Some(version) = params.get("protocolVersion") {
                if version.as_str().is_none_or(|v| v.trim().is_empty()) {
                    return Some(
                        "initialize params `protocolVersion` must be a non-empty string naming the protocol version the client speaks"
                            .to_string(),
                    );
                }
            }
            for field in ["capabilities", "clientInfo"] {
                if let Some(value) = params.get(field) {
                    if !value.is_object() {
                        return Some(format!("initialize params `{field}` must be an object"));
                    }
                }
            }
            if let Some(client_info) = params.get("clientInfo").and_then(Value::as_object) {
                for field in ["name", "version"] {
                    if let Some(value) = client_info.get(field) {
                        if !value.is_string() {
                            return Some(format!(
                                "initialize params `clientInfo.{field}` must be a string"
                            ));
                        }
                    }
                }
            }
        }
        _ => {}
    }
    None
}

/// ADR-310: `tools/call` params must state the tool they call.
/// A missing or mistyped `name` used to dispatch the empty
/// tool and earn an unknown-tool error naming nothing, and a
/// typo'd params key (`argument` for `arguments`) ran the tool
/// with no arguments at all. `_meta` rides as the MCP
/// extension point; `arguments` absent or null counts as
/// omitted (ADR-198), and a non-object `arguments` still
/// refuses in `validate_tool_args` naming the tool.
fn tools_call_params(params: Option<&Value>) -> Result<(String, Value), Value> {
    let refuse = |message: String| json!({ "code": -32602, "message": message });
    let Some(params) = params.and_then(Value::as_object) else {
        return Err(refuse(
            "tools/call params must be an object stating `name` and `arguments`".to_string(),
        ));
    };
    for key in params.keys() {
        if !matches!(key.as_str(), "name" | "arguments" | "_meta") {
            return Err(refuse(format!(
                "unknown tools/call params field `{key}`; state only `name`, `arguments`, and `_meta`"
            )));
        }
    }
    let Some(name) = params
        .get("name")
        .and_then(Value::as_str)
        .filter(|n| !n.is_empty())
    else {
        return Err(refuse(
            "tools/call params `name` must be the non-empty tool name string from tools/list"
                .to_string(),
        ));
    };
    let args = match params.get("arguments") {
        None | Some(Value::Null) => json!({}),
        Some(args) => args.clone(),
    };
    Ok((name.to_string(), args))
}

/// A structured `AgentError` as a JSON-RPC error object: the short
/// message stays in `message` (JSON-RPC shape), the full structured
/// error — code, fix, suggestions, alternatives — rides in `data`,
/// which is standard-compliant and additive.
fn agent_error_json(err: &va_core::agent_errors::AgentError) -> Value {
    let doc = err.to_json();
    json!({
        "code": -32602,
        "message": err.to_string(),
        "data": doc["error"],
    })
}

/// The optional MCP `models_timeout_ms` argument (ADR-073),
/// fail-closed like the CLI flag: a non-integer or out-of-range
/// value is an error, never a silent default. `None` means no
/// override — the environment, then the 900 ms default, decides at
/// resolution time.
fn models_timeout_arg(args: &Value) -> Result<Option<u64>, Value> {
    match args.get("models_timeout_ms") {
        None => Ok(None),
        Some(v) => {
            let value = v.as_u64().ok_or_else(|| {
                json!({"code": -32602, "message": "`models_timeout_ms` must be an integer number of milliseconds"})
            })?;
            va_core::router_client::validate_models_timeout_ms(value)
                .map(Some)
                .map_err(|e| agent_error_json(&va_core::agent_errors::invalid_models_timeout(&e)))
        }
    }
}

/// Resolve the effective models-fetch timeout for one MCP call
/// (ADR-073): the tool's `models_timeout_ms` argument where the
/// tool has one, else the environment, else 900 ms. A malformed
/// environment value is the structured `invalid_models_timeout`
/// refusal, before any Router call.
fn resolved_models_timeout_ms(override_ms: Option<u64>) -> Result<u64, Value> {
    resolve_models_timeout_ms(override_ms)
        .map_err(|e| agent_error_json(&va_core::agent_errors::invalid_models_timeout(&e)))
}

/// One run event as an MCP `notifications/message` line: the event
/// itself rides in `params.data` so a client can replay the stream.
fn mcp_event_notification(event: &AgentEvent) -> String {
    let data: Value = serde_json::from_str(&event.to_json_line()).unwrap_or(Value::Null);
    json!({
        "jsonrpc": "2.0",
        "method": "notifications/message",
        "params": { "level": "info", "data": data }
    })
    .to_string()
}

/// Per-call Router credentials from MCP params: `None` when neither
/// param was given (the run then uses the environment-discovered
/// auth). The values live in process memory only for the run's
/// duration — they are never written to disk, logs, or the registry,
/// and never echoed back in any output.
fn mcp_router_auth(args: &Value, offline_mock: bool) -> Result<Option<RouterAuth>, Value> {
    let mut stated: Vec<(&str, Option<String>)> = Vec::new();
    for arg in ["router_token", "router_api_key"] {
        let value = args
            .get(arg)
            .and_then(|v| v.as_str())
            .map(|s| s.to_string());
        if value.as_deref().is_some_and(|v| v.trim().is_empty()) {
            // ADR-353: an empty stated credential became an
            // empty bearer instead of refusing (ADR-347 twin).
            return Err(json!({
                "code": -32602,
                "message": format!("`{arg}` is empty; pass a non-empty credential, or drop `{arg}` to use the environment-discovered auth")
            }));
        }
        // ADR-353: the offline mock never calls the Router, so
        // a stated credential beside it was discarded at
        // success. The value itself is never echoed.
        if offline_mock && value.is_some() {
            return Err(json!({
                "code": -32602,
                "message": format!("`{arg}` would be ignored beside `offline_mock` (the offline mock never calls the Router); drop `{arg}` or drop `offline_mock`")
            }));
        }
        stated.push((arg, value));
    }
    let token = stated[0].1.clone();
    let api_key = stated[1].1.clone();
    Ok(match (token, api_key) {
        (None, None) => None,
        (t, k) => Some(RouterAuth {
            bearer: t,
            api_key: k,
        }),
    })
}

/// Parse `role_models` / `role_effort` MCP params into per-call role
/// overrides, shared by `run_task` and the plan tool's `run` /
/// `preview` actions. The catalog validator (ADR-193) already
/// refuses an unknown role key or a wrong-typed value with its
/// exact path; this handler re-checks fail-closed so the two
/// cannot drift, and owns what a schema cannot state: keys
/// canonicalise through `Role::parse` (so `agent` beside its
/// legacy `hermes` alias is one role written twice, refused
/// instead of one silently winning), and a model id must be
/// one usable token (ADR-386: non-empty, no internal
/// whitespace or invisible/direction characters; an empty string used
/// to leak the effort-only sentinel and silently keep the mapped
/// model). Surrounding whitespace is trimmed, like the CLI
/// `--role-model` flag and the roles `set` handler.
fn mcp_role_overrides(args: &Value) -> Result<BTreeMap<String, RoleModel>, Value> {
    let refuse = |message: String| json!({ "code": -32602, "message": message });
    let mut overrides: BTreeMap<String, RoleModel> = BTreeMap::new();
    for param in ["role_models", "role_effort"] {
        let Some(value) = args.get(param).filter(|v| !v.is_null()) else {
            continue;
        };
        let obj = value.as_object().ok_or_else(|| {
            refuse(format!(
                "argument `{param}` must be an object keyed by role"
            ))
        })?;
        // Canonical role -> the raw key that first claimed it in
        // this param, so a duplicate names both spellings.
        let mut seen: BTreeMap<&'static str, &str> = BTreeMap::new();
        for (key, v) in obj {
            let role = Role::parse(key).ok_or_else(|| {
                refuse(format!(
                    "unknown argument `{param}.{key}` (known: boss, code, debug, judge, agent, chat, finder)"
                ))
            })?;
            if let Some(first) = seen.insert(role.as_str(), key.as_str()) {
                return Err(refuse(format!(
                    "argument `{param}.{key}` duplicates `{param}.{first}` (both name role `{}`)",
                    role.as_str()
                )));
            }
            if param == "role_models" {
                let model = v.as_str().ok_or_else(|| {
                    refuse(format!(
                        "argument `role_models.{key}` must be a model id string"
                    ))
                })?;
                let model = model.trim();
                if !va_core::allocator::usable_model_id(model) {
                    return Err(refuse(format!(
                        "argument `role_models.{key}` must be a model id (non-empty, no internal whitespace or invisible/direction characters) or the literal external"
                    )));
                }
                overrides.insert(role.as_str().to_string(), RoleModel::new(model));
            } else {
                let s = v.as_str().ok_or_else(|| {
                    refuse(format!(
                        "argument `role_effort.{key}` must be an effort string"
                    ))
                })?;
                let effort = s
                    .parse::<ReasoningEffort>()
                    .map_err(|e| refuse(format!("argument `role_effort.{key}`: {e}")))?;
                overrides
                    .entry(role.as_str().to_string())
                    .or_insert_with(|| RoleModel::new(""))
                    .effort = effort;
            }
        }
    }
    Ok(overrides)
}

/// ADR-348: an action-dispatched tool refuses a stated argument
/// that belongs to another action instead of dropping it at
/// success. `owners` maps each scoped argument to the actions it
/// binds on; a null argument counts as omitted (ADR-198). The
/// refusal names the argument, the action asked for, and the
/// actions the argument belongs to, so the caller fixes the call
/// in one retry instead of guessing.
fn refuse_misplaced_action_args(
    tool: &str,
    action: &str,
    args: &Value,
    owners: &[(&str, &[&str])],
) -> Result<(), Value> {
    for (arg, actions) in owners {
        if actions.contains(&action) {
            continue;
        }
        if args.get(arg).is_some_and(|v| !v.is_null()) {
            return Err(json!({
                "code": -32602,
                "message": format!(
                    "`{arg}` does not apply to action `{action}` of {tool} and would be ignored; it belongs to action {} — drop `{arg}` or use that action",
                    actions.join("|")
                )
            }));
        }
    }
    Ok(())
}

/// Parse the optional per-call `max_tokens` MCP param. The value must
/// be a JSON integer that fits in u32; a float, a string, or a number
/// above u32::MAX is a -32602 error, not a silent truncation. The
/// 1..=131072 range itself is validated once, in `merge_roles` /
/// `resume_agent_run`, so the range message stays in one place.
fn mcp_max_tokens(args: &Value) -> Result<Option<u32>, Value> {
    match args.get("max_tokens") {
        Some(v) => {
            let n = v.as_u64().and_then(|n| u32::try_from(n).ok()).ok_or_else(|| {
                json!({"code": -32602, "message": "max_tokens must be an integer in 1..=131072"})
            })?;
            Ok(Some(n))
        }
        None => Ok(None),
    }
}

/// Parse the optional per-call `call_timeout_ms` MCP param (ADR-065).
/// The value must be a JSON integer; a float, a string, or a negative
/// number is a -32602 error, not a silent truncation. The
/// 10000..=600000 range itself is validated once, in `merge_roles` /
/// `resume_agent_run`, so the range message stays in one place.
fn mcp_call_timeout_ms(args: &Value) -> Result<Option<u64>, Value> {
    match args.get("call_timeout_ms") {
        Some(v) => {
            let n = v.as_u64().ok_or_else(|| {
                json!({"code": -32602, "message": "call_timeout_ms must be an integer in 10000..=600000"})
            })?;
            Ok(Some(n))
        }
        None => Ok(None),
    }
}

/// Parse the optional per-call `max_steps` MCP param. The value
/// must fit in u32: a truncating `as u32` cast turned 4294967297
/// into 1, silently bypassing the 1..=1000 range the run layer
/// enforces (ADR-191). The range itself stays validated in
/// `merge_roles` / `resume_agent_run`, so the structured
/// `invalid_limit` refusal shape is unchanged.
fn mcp_max_steps(args: &Value) -> Result<Option<u32>, Value> {
    match args.get("max_steps") {
        Some(v) => {
            let n = v.as_u64().and_then(|n| u32::try_from(n).ok()).ok_or_else(
                || json!({"code": -32602, "message": "max_steps must be an integer in 1..=1000"}),
            )?;
            Ok(Some(n))
        }
        None => Ok(None),
    }
}

/// Parse a plan's `steps` MCP param into validated step records.
fn mcp_plan_steps(args: &Value) -> Result<Vec<va_harness::agent_plan::PlanStepRecord>, Value> {
    let steps = args.get("steps").and_then(|v| v.as_array()).ok_or_else(|| {
        json!({"code": -32602, "message": "Missing required argument `steps` (array of {role, task} objects)"})
    })?;
    let inputs: Vec<PlanStepInput> = serde_json::from_value(Value::Array(steps.clone())).map_err(
        |e| json!({"code": -32602, "message": format!("`steps` is not a valid step list: {e}")}),
    )?;
    parse_plan_steps(inputs).map_err(|e| agent_error_json(&e))
}

/// Plan record/result JSON with the derived next move
/// (ADR-158): an external Boss never guesses the next call.
fn plan_doc<T: serde::Serialize>(value: &T, next: (&str, String)) -> Value {
    let mut doc = serde_json::to_value(value).unwrap_or(Value::Null);
    doc["next_action"] = json!(next.0);
    doc["next_action_detail"] = json!(next.1);
    doc
}

/// Plan record/result JSON bounded by default (ADR-637),
/// or exact when the caller stated full:true.
fn bounded_plan_doc<T: serde::Serialize>(
    value: &T,
    next: (&str, String),
    full: bool,
    full_retrieval: &str,
) -> Value {
    let doc = plan_doc(value, next);
    if full {
        doc
    } else {
        bounded_plan_document(doc, full_retrieval)
    }
}

/// One tool result carrying a JSON document as its text content.
fn tool_text(doc: &Value) -> Value {
    json!({
        "content": [{
            "type": "text",
            "text": serde_json::to_string_pretty(doc).unwrap_or_default()
        }],
        "isError": false
    })
}

/// The agent role map as a JSON document (roles + limits, no file I/O).
/// Shared with the CLI through `va_core::agent_roles::to_json` so the two
/// surfaces cannot drift.
fn agent_roles_json(roles: &AgentRoles) -> Value {
    va_core::agent_roles::to_json(roles)
}

/// Whether an MCP tool needs an existing workspace (ADR-165),
/// mirroring the CLI split (ADR-163): tools that read or write
/// `.ai/` state or workspace files are bound; pure, Router, and
/// reporting tools are discovery and work anywhere. Two tools are
/// split by argument, exactly like the CLI: `agent_roles` get and
/// validate are discovery, set writes the role map; `agent_doctor`
/// reports anywhere, but a `local_offer` answer is recorded under
/// `.ai/`. An unknown tool is not bound: it earns the unknown-tool
/// error, not an init instruction for a tool that does not exist.
fn mcp_tool_requires_workspace(name: &str, args: &Value) -> bool {
    match name {
        "vibe_assembly_judge_diff"
        | "vibe_assembly_auto_combo"
        | "vibe_assembly_router_models"
        | "vibe_assembly_recommend_models"
        | "vibe_assembly_computer_use_dry_run" => false,
        "vibe_assembly_agent_roles" => args.get("action").and_then(|v| v.as_str()) == Some("set"),
        "vibe_assembly_agent_doctor" => args.get("local_offer").is_some_and(|v| !v.is_null()),
        "vibe_assembly_list_blocks"
        | "vibe_assembly_patch_block"
        | "vibe_assembly_session_dag"
        | "vibe_assembly_run_task"
        | "vibe_assembly_agent_runs"
        | "vibe_assembly_plan"
        | "vibe_assembly_repomap"
        | "vibe_assembly_diagnose_blocks"
        | "vibe_assembly_tournament_step"
        | "vibe_assembly_propose_probe_compose"
        | "vibe_assembly_query_experience"
        | "vibe_assembly_computer_use_live"
        | "vibe_assembly_chat_list"
        | "vibe_assembly_chat_show"
        | "vibe_assembly_chat_ask"
        | "vibe_assembly_sync_export"
        | "vibe_assembly_sync_inspect"
        | "vibe_assembly_sync_import"
        | "vibe_assembly_graph_health"
        | "vibe_assembly_explore"
        | "vibe_assembly_orient"
        | "vibe_assembly_prior_art"
        | "vibe_assembly_record_incident" => true,
        _ => false,
    }
}

/// Refusal for a workspace-bound MCP tool outside a workspace
/// (ADR-165): the CLI's `next_action: init_workspace` vocabulary in
/// the structured-error shape, naming the exact fix. Nothing was
/// created, and the same server picks the workspace up on the next
/// call once it exists, so the retry needs no restart guess.
fn no_workspace_error(start: &Path, tool: &str) -> Value {
    // ADR-477: a broken `.ai` marker (file, symlink,
    // dangling symlink) is named with inspect as the next
    // action; reading it as absent prescribed an `init .`
    // that then refused over the same marker.
    if let Some((marker, shape)) = va_core::state::broken_ai_marker(start) {
        let message = format!(
            "broken .ai marker at {}: it is {shape}, so no workspace binds at or above {}; not a Vibe Assembly workspace",
            marker.display(),
            start.display()
        );
        // ADR-500: a case-variant marker binds by rename,
        // not by moving the stated state aside for a fresh
        // seed beside it.
        let detail = if shape == va_core::state::AI_MARKER_CASE_VARIANT_SHAPE {
            format!(
                "rename {} to `.ai` in its directory to bind the stated workspace, then retry {tool}; `init` refuses beside the stated marker, nothing was created, and this same server picks the workspace up on the next call (no restart)",
                marker.display()
            )
        } else {
            format!(
                "inspect {}; move it aside or remove it, then run `vibe-assembly-agent init .` in its directory to initialise a workspace, or start the MCP server in an existing workspace, then retry {tool}; `init` refuses while the marker sits there, nothing was created, and this same server picks the workspace up on the next call (no restart)",
                marker.display()
            )
        };
        return json!({
            "code": -32602,
            "message": message,
            "data": {
                "kind": "broken_marker",
                "message": message,
                "next_action": "inspect",
                "next_action_detail": detail,
            }
        });
    }
    let message = format!(
        "no .ai/ directory found at or above {}; not a Vibe Assembly workspace",
        start.display()
    );
    let detail = format!(
        "run `vibe-assembly-agent init .` in {} to initialise it in place, or `init <name>` for a new directory and start the MCP server there, then retry {tool}; nothing was created, and this same server picks the workspace up on the next call (no restart)",
        start.display()
    );
    json!({
        "code": -32602,
        "message": message,
        "data": {
            "kind": "no_workspace",
            "message": message,
            "next_action": "init_workspace",
            "next_action_detail": detail,
        }
    })
}

/// One integer argument of `vibe_assembly_orient`, fail-closed:
/// a non-integer, negative, or fractional value refuses naming
/// the argument instead of being truncated or defaulted. Range
/// coherence itself is judged once in `RepoMap::orient`, shared
/// with the CLI, so the two surfaces cannot drift.
fn mcp_orient_usize(
    args: &Value,
    key: &str,
    default: Option<usize>,
) -> Result<Option<usize>, Value> {
    match args.get(key) {
        None => Ok(default),
        Some(v) => v
            .as_u64()
            .and_then(|n| usize::try_from(n).ok())
            .map(Some)
            .ok_or_else(|| {
                json!({"code": -32602, "message": format!("`{key}` must be a non-negative integer; state it exactly or drop `{key}`")})
            }),
    }
}

/// One string-list argument of `vibe_assembly_orient`,
/// fail-closed: a non-array or a non-string entry refuses
/// naming the argument and index instead of dropping silently.
fn mcp_orient_string_list(args: &Value, key: &str) -> Result<Vec<String>, Value> {
    match args.get(key) {
        None => Ok(Vec::new()),
        Some(v) => {
            let items = v.as_array().ok_or_else(|| {
                json!({"code": -32602, "message": format!("`{key}` must be an array of strings")})
            })?;
            items
                .iter()
                .enumerate()
                .map(|(index, item)| {
                    item.as_str().map(str::to_string).ok_or_else(|| {
                        json!({"code": -32602, "message": format!("`{key}[{index}]` must be a string")})
                    })
                })
                .collect()
        }
    }
}

/// The workspace root a bound tool needs, refused with the same
/// `init_workspace` shape the central guard returns. The guard in
/// `execute_tool` fires first; this stays as the fail-closed
/// backstop inside each arm.
fn workspace_root<'a>(root: Option<&'a Path>, start: &Path, tool: &str) -> Result<&'a Path, Value> {
    root.ok_or_else(|| no_workspace_error(start, tool))
}

/// A structured tool refusal in the `agent_error_json` shape: the
/// JSON-RPC `message` for humans, `{kind, message, fix?}` in
/// `data` for callers that branch on it. `kind` is stable.
fn structured_error(kind: &str, message: String, fix: Option<&str>) -> Value {
    let mut data = json!({ "kind": kind, "message": message });
    if let Some(fix) = fix {
        data["fix"] = json!(fix);
    }
    json!({ "code": -32602, "message": message, "data": data })
}

/// ADR-447: the closest known spellings to a stated name
/// that binds nothing, by edit distance. A suggestion is
/// offered only when it is plausibly the intended spelling
/// (distance at most a quarter of the longer name, at least
/// 2); a name with no close neighbour suggests nothing
/// rather than guessing.
fn closest_names<'a>(stated: &str, known: &[&'a str]) -> Vec<&'a str> {
    fn edit_distance(a: &str, b: &str) -> usize {
        let a: Vec<char> = a.chars().collect();
        let b: Vec<char> = b.chars().collect();
        let mut previous: Vec<usize> = (0..=b.len()).collect();
        for (i, ca) in a.iter().enumerate() {
            let mut current = vec![i + 1];
            for (j, cb) in b.iter().enumerate() {
                let substitution = previous[j] + usize::from(ca != cb);
                current.push(substitution.min(previous[j + 1] + 1).min(current[j] + 1));
            }
            previous = current;
        }
        previous[b.len()]
    }
    let mut scored: Vec<(usize, &str)> = known
        .iter()
        .map(|name| (edit_distance(stated, name), *name))
        .filter(|(distance, name)| {
            *distance <= (stated.chars().count().max(name.chars().count()) / 4).max(2)
        })
        .collect();
    scored.sort();
    scored.truncate(3);
    scored.into_iter().map(|(_, name)| name).collect()
}

/// ADR-447: an unknown tool name at the tools/call dispatch
/// refuses with the closest known spelling, the valid set,
/// and a `list_tools` next_action, the same evidence
/// vibe_assembly_tool_detail already gave for an unknown
/// name (ADR-166) instead of a bare not-found a cold agent
/// must guess past.
fn unknown_tool_error(unknown: &str, visibility: &ToolVisibility) -> Value {
    let catalog = tool_catalog();
    let entries = catalog.as_array().cloned().unwrap_or_default();
    // ADR-642: suggestions and the valid set state visible
    // names only, so a typo near a hidden tool leaks nothing.
    let valid: Vec<&str> = entries
        .iter()
        .filter_map(|e| e["name"].as_str())
        .filter(|name| visibility.visible(name))
        .collect();
    let suggestions = closest_names(unknown, &valid);
    let message = if suggestions.is_empty() {
        format!("Unknown tool: {unknown}")
    } else {
        format!(
            "Unknown tool: {unknown}; did you mean {}?",
            suggestions.join(", ")
        )
    };
    json!({
        "code": -32601,
        "message": message,
        "data": {
            "kind": "unknown_tool",
            "message": message,
            "suggestions": suggestions,
            "fix": format!(
                "valid names: {}; copy one exactly from tools/list",
                valid.join(", ")
            ),
            "next_action": "list_tools",
            "next_action_detail": if visibility.visible("vibe_assembly_tool_detail") {
                "call tools/list for the catalog, or vibe_assembly_tool_detail with a valid name for its full description; nothing executed"
            } else {
                "call tools/list for the catalog this server exposes; nothing executed"
            },
        }
    })
}

/// ADR-447: an unknown method refuses with the closest
/// known method and the valid set instead of a bare
/// not-found.
fn unknown_method_error(unknown: &str) -> Value {
    let known = ["initialize", "ping", "tools/list", "tools/call"];
    let suggestions = closest_names(unknown, &known);
    let message = if suggestions.is_empty() {
        format!("Method not found: {unknown}")
    } else {
        format!(
            "Method not found: {unknown}; did you mean {}?",
            suggestions.join(", ")
        )
    };
    json!({
        "code": -32601,
        "message": message,
        "data": {
            "kind": "unknown_method",
            "message": message,
            "suggestions": suggestions,
            "fix": format!(
                "valid methods: {}; notifications carry no id and execute nothing",
                known.join(", ")
            ),
            "next_action": "call_known_method",
            "next_action_detail": "retry with a valid method name copied exactly; nothing executed",
        }
    })
}

/// A sync failure as a structured MCP error: `data` is exactly
/// the CLI `--json` error document (`{kind, message}`), so the
/// two surfaces cannot drift.
fn sync_error_json(error: &SyncError) -> Value {
    json!({
        "code": -32602,
        "message": error.to_string(),
        "data": { "kind": error.kind, "message": error.message },
    })
}

/// An optional boolean MCP argument, fail-closed like the doctor
/// `probe` flag: a non-boolean is an error, never a truthy guess.
fn mcp_bool_arg(args: &Value, key: &str) -> Result<bool, Value> {
    match args.get(key) {
        None => Ok(false),
        Some(v) => v.as_bool().ok_or_else(
            || json!({"code": -32602, "message": format!("`{key}` must be a boolean")}),
        ),
    }
}

/// An optional bounded-count MCP argument (`limit`, `tail`,
/// `max_cycles`, …): an integer inside `1..=max`, else a refusal
/// — never a silent clamp that hides how much was dropped.
fn mcp_bounded_count_arg(
    args: &Value,
    key: &str,
    default: usize,
    max: usize,
) -> Result<usize, Value> {
    match args.get(key) {
        None => Ok(default),
        Some(v) => {
            let n = v.as_u64().ok_or_else(|| {
                json!({"code": -32602, "message": format!("`{key}` must be an integer in 1..={max}")})
            })?;
            let n = usize::try_from(n).unwrap_or(usize::MAX);
            if n == 0 || n > max {
                return Err(
                    json!({"code": -32602, "message": format!("`{key}` must be an integer in 1..={max}")}),
                );
            }
            Ok(n)
        }
    }
}

/// Load one conversation for the chat tools, distinguishing the
/// three refusal shapes a caller branches on: a malformed id, an
/// id with no conversation behind it, and a corrupt file.
fn load_chat_for_tool(root: &Path, chat_id: &str) -> Result<Conversation, Value> {
    if !valid_conversation_id(chat_id) {
        return Err(structured_error(
            "invalid_chat_id",
            format!("invalid conversation id `{chat_id}`"),
            Some("pass an id from vibe_assembly_chat_list"),
        ));
    }
    let path = conversation_path(root, chat_id)
        .map_err(|e| structured_error("invalid_chat_id", e, None))?;
    if !path.exists() {
        return Err(structured_error(
            "unknown_chat",
            format!("no conversation `{chat_id}` in this workspace"),
            Some("list conversations with vibe_assembly_chat_list, or omit chat_id to start a new one"),
        ));
    }
    load_conversation(root, chat_id).map_err(|e| {
        structured_error(
            "corrupt_chat",
            e,
            Some(
                "fix or remove the corrupt conversation file; history is never partially invented",
            ),
        )
    })
}

/// One conversation as the chat tools state it (the CLI
/// `chat list|show --json` fields, plus the message count).
fn chat_summary_json(conversation: &Conversation) -> Value {
    json!({
        "id": conversation.id,
        "title": conversation.display_title(),
        "created_ms": conversation.created_ms,
        "updated_ms": conversation.updated_ms(),
        "user_turns": conversation.user_turns(),
        "messages": conversation.messages.len(),
        "workspace_id": conversation.workspace_id,
    })
}

/// The per-reply call record as chat_ask states it: the stored
/// fields plus the derived prompt-byte total and caption, so a
/// caller never re-derives observability numbers.
fn chat_call_json(call: &ChatCall) -> Value {
    json!({
        "role": call.role,
        "model": call.model,
        "system_bytes": call.system_bytes,
        "user_bytes": call.user_bytes,
        "prompt_bytes": call.prompt_bytes(),
        "completion_bytes": call.completion_bytes,
        "latency_ms": call.latency_ms,
        "succeeded": call.succeeded,
        "label": call.label(),
    })
}

/// Convert an MCP-supplied path to a workspace-relative path
/// (ADR-214). Relative spellings stay lexical so the confined
/// readers/writers below can judge symlinks themselves;
/// absolute spellings are accepted only when they name a path
/// under the lexical or canonical workspace root (a symlinked
/// checkout root must not make its own files "outside").
fn workspace_relative_path(path_arg: &str, root: &Path) -> Result<PathBuf, Value> {
    let bad = || json!({"code": -32602, "message": format!("path must stay inside the workspace: {path_arg}")});
    let path = PathBuf::from(path_arg);
    if path
        .components()
        .any(|c| matches!(c, std::path::Component::ParentDir))
    {
        return Err(bad());
    }
    if !path.is_absolute() {
        if path
            .components()
            .any(|c| matches!(c, std::path::Component::Prefix(_)))
            || path_arg.contains(':')
            || path.as_os_str().is_empty()
        {
            return Err(bad());
        }
        return Ok(path);
    }
    if let Ok(relative) = path.strip_prefix(root) {
        if !relative.as_os_str().is_empty() {
            return Ok(relative.to_path_buf());
        }
        return Err(bad());
    }
    let canonical_root = root.canonicalize().map_err(|_| bad())?;
    if let Ok(relative) = path.strip_prefix(&canonical_root) {
        if !relative.as_os_str().is_empty() {
            return Ok(relative.to_path_buf());
        }
        return Err(bad());
    }
    // Existing file under a symlinked spelling of the root, or
    // a not-yet-created file whose parent is spelled that way.
    if let Ok(canonical) = path.canonicalize() {
        if let Ok(relative) = canonical.strip_prefix(&canonical_root) {
            if !relative.as_os_str().is_empty() {
                return Ok(relative.to_path_buf());
            }
        }
        return Err(bad());
    }
    if let (Some(parent), Some(name)) = (path.parent(), path.file_name()) {
        if let Ok(canonical_parent) = parent.canonicalize() {
            if let Ok(relative) = canonical_parent.strip_prefix(&canonical_root) {
                return Ok(relative.join(name));
            }
        }
    }
    Err(bad())
}

fn secret_bundle_error(path_arg: &str) -> Value {
    structured_error(
        "secret_path",
        format!(
            "bundle path `{path_arg}` matches the ADR-042 secret denylist and is never read or written as a sync bundle"
        ),
        Some("choose a bundle path outside secret-looking locations, e.g. `sync.va-sync.jsonl`"),
    )
}

/// Resolve a sync bundle path for reading (inspect/import,
/// ADR-214): confined to the workspace, canonical target
/// secret-checked, so a parent symlink out of the workspace
/// or an innocent alias to `.env` reads nothing. An
/// in-workspace alias to an in-workspace bundle resolves by
/// design (ADR-213).
fn resolve_bundle_read_path(path_arg: &str, root: &Path) -> Result<PathBuf, Value> {
    let relative = workspace_relative_path(path_arg, root)?;
    if va_harness::is_secret_path(&relative) {
        return Err(secret_bundle_error(path_arg));
    }
    let canonical = va_core::router::resolve_workspace_file(root, &relative).map_err(|e| {
        sync_error_json(&SyncError {
            kind: "io".to_string(),
            message: format!("cannot read bundle {path_arg}: {e}"),
        })
    })?;
    let canonical_root = root.canonicalize().map_err(|e| {
        sync_error_json(&SyncError {
            kind: "io".to_string(),
            message: format!("cannot resolve workspace root {}: {e}", root.display()),
        })
    })?;
    let canonical_relative = canonical.strip_prefix(&canonical_root).map_err(|_| {
        json!({"code": -32602, "message": format!("path must stay inside the workspace: {path_arg}")})
    })?;
    if va_harness::is_secret_path(canonical_relative) {
        return Err(secret_bundle_error(path_arg));
    }
    Ok(canonical)
}

/// Resolve a sync bundle path for export (ADR-214): the
/// parent must resolve inside the workspace and outside
/// `.ai/`, the final component must not be a symlink, and
/// neither the requested nor the canonical spelling may be
/// secret-looking. The old lexical check let a symlinked
/// parent write the bundle outside the workspace (or into
/// `.ai/`) with a plain truncating write.
fn resolve_bundle_write_path(path_arg: &str, root: &Path) -> Result<PathBuf, Value> {
    let relative = workspace_relative_path(path_arg, root)?;
    if va_harness::is_secret_path(&relative) {
        return Err(secret_bundle_error(path_arg));
    }
    let target = va_core::router::workspace_write_target(root, &relative).map_err(|e| {
        structured_error(
            "invalid_bundle_path",
            format!("bundle path `{path_arg}` is not a confined workspace write target: {e}"),
            Some("choose a bundle path inside the workspace, e.g. `sync.va-sync.jsonl`"),
        )
    })?;
    let canonical_root = root.canonicalize().map_err(|e| {
        sync_error_json(&SyncError {
            kind: "io".to_string(),
            message: format!("cannot resolve workspace root {}: {e}", root.display()),
        })
    })?;
    let canonical_relative = target.strip_prefix(&canonical_root).map_err(|_| {
        json!({"code": -32602, "message": format!("path must stay inside the workspace: {path_arg}")})
    })?;
    if va_harness::is_secret_path(canonical_relative) {
        return Err(secret_bundle_error(path_arg));
    }
    if canonical_relative
        .components()
        .next()
        .is_some_and(|c| c.as_os_str() == ".ai")
    {
        return Err(structured_error(
            "invalid_bundle_path",
            format!("bundle path `{path_arg}` is inside .ai/, the workspace agent-state tree; export refuses to write there"),
            Some("choose a bundle path outside .ai/, e.g. `sync.va-sync.jsonl`"),
        ));
    }
    Ok(target)
}

/// Read one bundle file for inspect/import, with the CLI's
/// structured `io` / `corrupt_bundle` kinds.
fn read_bundle_for_tool(path: &Path) -> Result<String, Value> {
    read_bundle_text(path).map_err(|e| sync_error_json(&e))
}

/// Load the workspace session DAG for a tool (ADR-184). A
/// corrupt or unreadable `.ai/session.jsonl` is an error, not
/// an empty session: the old `unwrap_or_default` discarded
/// the recorded history and the tool then wrote the empty
/// session back over it.
fn load_mcp_session(root: &Path) -> Result<Session, Value> {
    // ADR-482: a stated trajectory that cannot bind where
    // it sits refuses by name instead of reading as an
    // empty session the tool would write back beside it.
    if let Some(error) = va_core::state::misplaced_session_file_error(root) {
        return Err(json!({"code": -32000, "message": error}));
    }
    // ADR-212: bounded regular-file read; a symlinked .ai or
    // session file, a FIFO, or an over-cap file is an error,
    // never followed or slurped.
    let session_path = root.join(".ai").join("session.jsonl");
    let raw = match va_core::router::read_ai_text(
        root,
        "session.jsonl",
        va_core::router::AI_SESSION_MAX_BYTES,
    ) {
        Ok(Some(raw)) => raw,
        Ok(None) => return Ok(Session::new()),
        Err(reason) => {
            return Err(
                json!({"code": -32000, "message": format!("cannot read {}: {reason}; fix or remove the file, nothing was overwritten", session_path.display())}),
            )
        }
    };
    Session::from_jsonl(&raw).map_err(|e| {
        json!({"code": -32000, "message": format!("{} is corrupt ({e}); fix or remove the file, nothing was overwritten", session_path.display())})
    })
}

/// Persist the MCP session DAG bounded and symlink-refusing
/// (ADR-212).
fn persist_mcp_session(root: &Path, session: &Session) -> Result<(), String> {
    va_core::router::write_ai_text(
        root,
        "session.jsonl",
        &session.to_jsonl(),
        va_core::router::AI_SESSION_MAX_BYTES,
    )
}

fn execute_tool(
    name: &str,
    args: &Value,
    start: &Path,
    visibility: &ToolVisibility,
) -> Result<Value, Value> {
    // ADR-642: dispatch gates on the same predicate as the
    // list and detail surfaces, before argument validation
    // can leak a hidden tool's schema. An unregistered name
    // keeps its unknown-tool answer below.
    if !visibility.visible(name)
        && tool_catalog()
            .as_array()
            .is_some_and(|entries| entries.iter().any(|e| e["name"].as_str() == Some(name)))
    {
        return Err(hidden_tool_error(name));
    }
    validate_tool_args(name, args)?;
    // ADR-198: a top-level argument given as null counts as
    // omitted — strip it here, once, so every handler reads it
    // that way. Before this, handlers that matched `Some(v)`
    // (max_tokens, models_timeout_ms, probe, target, …)
    // refused a top-level null while `and_then` handlers read
    // it as omitted, so the same call shape meant two things
    // depending on which tool received it. Nested nulls never
    // reach here: the validator refuses them with their exact
    // path (except schema-nullable target domain/field_hint,
    // whose parser already reads null as absent).
    let stripped;
    let args = match args.as_object() {
        Some(obj) if obj.values().any(|v| v.is_null()) => {
            stripped = Value::Object(
                obj.iter()
                    .filter(|(_, v)| !v.is_null())
                    .map(|(k, v)| (k.clone(), v.clone()))
                    .collect(),
            );
            &stripped
        }
        _ => args,
    };
    // ADR-165: discover per call, so `init .` while the server
    // runs is picked up on the next call; a bound tool outside a
    // workspace refuses before touching anything.
    let discovered = Workspace::discover(start);
    let root = discovered.as_deref();
    if root.is_none() && mcp_tool_requires_workspace(name, args) {
        return Err(no_workspace_error(start, name));
    }
    match name {
        "vibe_assembly_tool_detail" => {
            // ADR-166 progressive disclosure: serve full catalog
            // entries verbatim; unknown names fail closed with the
            // valid list so the caller never guesses a name.
            let mut wanted: Vec<String> = Vec::new();
            if let Some(tool) = args.get("tool") {
                let tool = tool.as_str().ok_or_else(
                    || json!({"code": -32602, "message": "`tool` must be a tool name string"}),
                )?;
                wanted.push(tool.to_string());
            }
            if let Some(tools) = args.get("tools") {
                let tools = tools.as_array().ok_or_else(|| {
                    json!({"code": -32602, "message": "`tools` must be an array of tool name strings"})
                })?;
                for tool in tools {
                    let tool = tool.as_str().ok_or_else(|| {
                        json!({"code": -32602, "message": "`tools` must be an array of tool name strings"})
                    })?;
                    wanted.push(tool.to_string());
                }
            }
            if wanted.is_empty() {
                return Err(structured_error(
                    "missing_tool_name",
                    "pass `tool` (one name) or `tools` (array of names)".to_string(),
                    Some(if visibility.visible("vibe_assembly_run_task") {
                        "e.g. {\"tool\": \"vibe_assembly_run_task\"}; names come from tools/list"
                    } else {
                        "pass one exact name from tools/list"
                    }),
                ));
            }
            let catalog = tool_catalog();
            // ADR-642: detail serves visible entries only, and
            // its valid-name list states visible names only.
            let entries: Vec<Value> = catalog
                .as_array()
                .cloned()
                .unwrap_or_default()
                .into_iter()
                .filter(|e| {
                    e["name"]
                        .as_str()
                        .is_some_and(|name| visibility.visible(name))
                })
                .collect();
            let valid: Vec<&str> = entries.iter().filter_map(|e| e["name"].as_str()).collect();
            let mut loaded: Vec<Value> = Vec::new();
            for name in &wanted {
                if !visibility.visible(name)
                    && catalog
                        .as_array()
                        .is_some_and(|all| all.iter().any(|e| e["name"].as_str() == Some(name)))
                {
                    return Err(hidden_tool_error(name));
                }
                match entries
                    .iter()
                    .find(|e| e["name"].as_str() == Some(name.as_str()))
                {
                    Some(entry) => loaded.push(entry.clone()),
                    None => {
                        return Err(structured_error(
                            "unknown_tool",
                            format!("no tool named `{name}`"),
                            Some(&format!(
                                "valid names: {}; copy one exactly from tools/list",
                                valid.join(", ")
                            )),
                        ));
                    }
                }
            }
            Ok(json!({
                "content": [{
                    "type": "text",
                    "text": serde_json::to_string(&json!({ "tools": loaded })).unwrap_or_default()
                }],
                "isError": false
            }))
        }
        "vibe_assembly_list_blocks" => {
            let file_str = args.get("file").and_then(|v| v.as_str()).ok_or_else(
                || json!({"code": -32602, "message": "Missing required argument `file`"}),
            )?;
            let full = match args.get("full") {
                None => false,
                Some(v) => v.as_bool().ok_or_else(|| {
                    json!({"code": -32602, "message": "`full` must be a boolean (default false: the bounded list, ADR-640)"})
                })?,
            };
            let r = workspace_root(root, start, name)?;
            let relative = workspace_relative_path(file_str, r)?;
            // ADR-214: confined, bounded, secret-refusing read;
            // a symlink escape or secret alias lists nothing.
            let content = va_harness::read_model_source(
                r,
                &relative,
                va_core::router::SOURCE_MAX_BYTES,
            )
            .map_err(
                |e| json!({"code": -32000, "message": format!("Cannot read file {file_str}: {e}")}),
            )?;
            let blocks = segment_blocks(&content);
            let items: Vec<Value> = blocks
                .iter()
                .map(|b| {
                    json!({
                        "start_line": b.start_line,
                        "end_line": b.end_line,
                        "short_hash": short_hash(b.hash),
                        "full_hash": b.hash,
                        "signature": b.signature
                    })
                })
                .collect();
            // ADR-640: bounded by default, exact beside
            // full:true; a small list stays the bare array.
            let document = if full {
                Value::Array(items)
            } else {
                va_harness::patcher::bounded_blocks_document(
                    Value::Array(items),
                    json!({ "file": relative.display().to_string() }),
                    "vibe_assembly_list_blocks with full:true",
                )
            };

            Ok(json!({
                "content": [{
                    "type": "text",
                    "text": serde_json::to_string_pretty(&document).unwrap_or_default()
                }],
                "isError": false
            }))
        }
        "vibe_assembly_patch_block" => {
            let file_str = args.get("file").and_then(|v| v.as_str()).ok_or_else(
                || json!({"code": -32602, "message": "Missing required argument `file`"}),
            )?;
            let target_str = args.get("target_hash").and_then(|v| v.as_str()).ok_or_else(|| {
                json!({"code": -32602, "message": "Missing required argument `target_hash`"})
            })?;
            let replacement = args.get("replacement").and_then(|v| v.as_str()).ok_or_else(|| {
                json!({"code": -32602, "message": "Missing required argument `replacement`"})
            })?;
            let expected_file_hash = args.get("expected_file_hash").and_then(|v| v.as_u64());

            let r = workspace_root(root, start, name)?;
            let relative = workspace_relative_path(file_str, r)?;
            // ADR-214: same confined secret-refusing read as
            // list_blocks, and the write target is validated
            // before anything is applied, so a symlinked
            // parent/final component patches nothing outside.
            let path = va_core::router::workspace_write_target(r, &relative).map_err(|e| {
                json!({"code": -32000, "message": format!("Cannot write file {file_str}: {e}")})
            })?;
            let content = va_harness::read_model_source(
                r,
                &relative,
                va_core::router::SOURCE_MAX_BYTES,
            )
            .map_err(
                |e| json!({"code": -32000, "message": format!("Cannot read file {file_str}: {e}")}),
            )?;

            let target_hash = parse_hash_val(target_str, &content).ok_or_else(
                || json!({"code": -32602, "message": format!("Invalid or ambiguous target hash: {target_str}")}),
            )?;

            let mut op = PatchOp::new(target_hash, replacement);
            if let Some(efh) = expected_file_hash {
                op = op.with_expected_file_hash(efh);
            }

            match apply_patch(&content, &op) {
                Ok(updated) => {
                    AtomicStateSync::write_atomic(&path, updated.as_bytes()).map_err(|e| {
                        json!({"code": -32000, "message": format!("Cannot write file {}: {e}", path.display())})
                    })?;
                    Ok(json!({
                        "content": [{
                            "type": "text",
                            "text": format!("Successfully patched {} ({} bytes)", path.display(), updated.len())
                        }],
                        "isError": false
                    }))
                }
                Err(e) => Ok(json!({
                    "content": [{
                        "type": "text",
                        "text": format!("Patch rejected: {e}")
                    }],
                    "isError": true
                })),
            }
        }
        "vibe_assembly_judge_diff" => {
            let diff = args.get("diff").and_then(|v| v.as_str()).ok_or_else(
                || json!({"code": -32602, "message": "Missing required argument `diff`"}),
            )?;

            // ADR-318: an incoherent diff refuses here
            // instead of reaching the judge as the partial
            // reading its headers happen to cover.
            let (lines, numbers) = parse_unified_diff(diff).map_err(
                |detail| json!({"code": -32602, "message": format!("Invalid `diff`: {detail}")}),
            )?;
            let judge = Judge::with_defaults();
            let verdict = judge.review(&lines, &numbers);

            let result_json = match verdict {
                Verdict::Pass => json!({
                    "verdict": "pass",
                    "findings": []
                }),
                Verdict::Reject(findings) => {
                    let feedback = Judge::feedback(&findings);
                    json!({
                        "verdict": "reject",
                        "feedback": feedback,
                        "findings": findings.iter().map(|f| format!("{f}")).collect::<Vec<_>>()
                    })
                }
            };

            Ok(json!({
                "content": [{
                    "type": "text",
                    "text": serde_json::to_string_pretty(&result_json).unwrap_or_default()
                }],
                "isError": false
            }))
        }
        "vibe_assembly_session_dag" => {
            // `action` is required in the schema; defaulting a
            // missing one to "status" made the advertised contract
            // a lie a caller could not see (ADR-191).
            let action = args.get("action").and_then(|v| v.as_str()).ok_or_else(
                || json!({"code": -32602, "message": "Missing required argument `action` (status|fork|rollback|compact)"}),
            )?;
            // ADR-351: the fourth action-dispatched tool joins
            // the ADR-348 boundary; a stated argument scoped to
            // another DAG action refuses instead of dropping.
            refuse_misplaced_action_args(
                name,
                action,
                args,
                &[
                    ("node_id", &["fork", "rollback"]),
                    ("reason", &["fork"]),
                    ("from_id", &["compact"]),
                    ("to_id", &["compact"]),
                    ("summary", &["compact"]),
                ],
            )?;
            let session_root = workspace_root(root, start, name)?;

            let mut session = load_mcp_session(session_root)?;

            match action {
                "status" => {
                    let path = session.current_path().unwrap_or_default();
                    let labels = session.kind_labels();
                    let cost = session.total_cost_micros();
                    let latency = session.total_latency_ms();

                    let status_val = json!({
                        "len": session.len(),
                        "head": session.head(),
                        "current_path": path,
                        "labels": labels,
                        "total_cost_micros": cost,
                        "total_latency_ms": latency
                    });

                    Ok(json!({
                        "content": [{
                            "type": "text",
                            "text": serde_json::to_string_pretty(&status_val).unwrap_or_default()
                        }],
                        "isError": false
                    }))
                }
                "fork" => {
                    let node_id = args.get("node_id").and_then(|v| v.as_u64()).ok_or_else(
                        || json!({"code": -32602, "message": "Missing `node_id` for fork"}),
                    )?;
                    let reason = args
                        .get("reason")
                        .and_then(|v| v.as_str())
                        .unwrap_or("agent fork");
                    let fork_id = session.fork(node_id, reason).map_err(
                        |e| json!({"code": -32000, "message": format!("Fork error: {e}")}),
                    )?;
                    // ADR-383: a mutation that could not persist
                    // is an error, never a success the next call
                    // cannot see (the tournament_step shape).
                    persist_mcp_session(session_root, &session).map_err(|e| {
                        json!({"code": -32000, "message": format!("fork ran but the session could not be persisted: {e}")})
                    })?;

                    Ok(json!({
                        "content": [{
                            "type": "text",
                            "text": format!("Forked at node {node_id} -> new fork node {fork_id}")
                        }],
                        "isError": false
                    }))
                }
                "rollback" => {
                    let to_id = args.get("node_id").and_then(|v| v.as_u64());
                    if let Some(id) = to_id {
                        session.rollback(id).map_err(
                            |e| json!({"code": -32000, "message": format!("Rollback error: {e}")}),
                        )?;
                    } else {
                        // ADR-383: an empty session has nothing to
                        // roll back to; Ok(None) answered "Rolled
                        // back; new head is None" at success and
                        // persisted an empty session.jsonl.
                        match session.rollback_to_last_verified() {
                            Ok(Some(_)) => {}
                            Ok(None) => {
                                return Err(
                                    json!({"code": -32000, "message": "the session is empty; there is no verified node to roll back to, run a task first"}),
                                );
                            }
                            Err(e) => {
                                return Err(
                                    json!({"code": -32000, "message": format!("Rollback to verified error: {e}")}),
                                );
                            }
                        }
                    }
                    persist_mcp_session(session_root, &session).map_err(|e| {
                        json!({"code": -32000, "message": format!("rollback ran but the session could not be persisted: {e}")})
                    })?;

                    Ok(json!({
                        "content": [{
                            "type": "text",
                            "text": format!("Rolled back; new head is {:?}", session.head())
                        }],
                        "isError": false
                    }))
                }
                "compact" => {
                    let from_id = args.get("from_id").and_then(|v| v.as_u64()).ok_or_else(
                        || json!({"code": -32602, "message": "Missing `from_id` for compact"}),
                    )?;
                    let to_id = args.get("to_id").and_then(|v| v.as_u64()).ok_or_else(
                        || json!({"code": -32602, "message": "Missing `to_id` for compact"}),
                    )?;
                    let summary = args.get("summary").and_then(|v| v.as_str()).ok_or_else(
                        || json!({"code": -32602, "message": "Missing `summary` for compact"}),
                    )?;

                    let mut surface = session.context_surface().map_err(|e| {
                        json!({"code": -32000, "message": format!("Context surface error: {e}")})
                    })?;
                    surface.compact_range(from_id, to_id, summary).map_err(
                        |e| json!({"code": -32000, "message": format!("Compaction error: {e}")}),
                    )?;
                    // Persist the compaction as a DAG node, exactly like the
                    // CLI; a surface-only compact was a silent no-op.
                    session.push(NodeKind::Compacted {
                        start: from_id,
                        end: to_id,
                        summary: summary.to_string(),
                    });
                    session.commit().map_err(|e| {
                        json!({"code": -32000, "message": format!("compaction not committed: {e}")})
                    })?;
                    persist_mcp_session(session_root, &session).map_err(|e| {
                        json!({"code": -32000, "message": format!("compaction ran but the session could not be persisted: {e}")})
                    })?;

                    Ok(json!({
                        "content": [{
                            "type": "text",
                            "text": format!("Compacted nodes {from_id}..{to_id}; surface now has {} items", surface.len())
                        }],
                        "isError": false
                    }))
                }
                other => Err(json!({
                    "code": -32602,
                    "message": format!("Unknown DAG action: {other}")
                })),
            }
        }
        "vibe_assembly_auto_combo" => {
            // The pool is the real available set: live Router models, else
            // the combo file plus Vibe Local. It used to fall back to a
            // hardcoded list of models the workspace may not have at all.
            let (models, source) = if let Some(arr) = args.get("models").and_then(|v| v.as_array())
            {
                let list: Vec<String> = arr
                    .iter()
                    .filter_map(|x| x.as_str().map(String::from))
                    .collect();
                (list, "caller-supplied".to_string())
            } else {
                available_model_pool(root.unwrap_or(start))
            };
            if models.is_empty() {
                // ADR-378: an invalid combo names itself here
                // instead of reading as a missing file.
                let message = if source.starts_with("invalid ") {
                    format!("No models available - {source}; fix the combo file (one model id per line, locks are `mode=model`) or start Vibe Router")
                } else {
                    "No models available - Vibe Router is offline, .ai/model_combo.txt is missing, and no Vibe Local node answered".to_string()
                };
                return Err(json!({"code": -32000, "message": message}));
            }

            let assignments = auto_combo(&models, 0.5);
            if assignments.is_empty() {
                // ADR-378: every stated id was unusable (blank,
                // whitespace-bearing, control, oversize); an
                // empty assignment map at success would read as
                // an allocation.
                return Err(
                    json!({"code": -32000, "message": "No usable model id in the stated models - a model id is one token with no whitespace; pass real model ids from the Router catalogue"}),
                );
            }
            let mut out_map = serde_json::Map::new();
            for a in assignments {
                out_map.insert(
                    a.role.as_str().to_string(),
                    json!({
                        "model": a.model,
                        "score": a.score
                    }),
                );
            }
            out_map.insert("source".to_string(), json!(source));
            // ADR-488: the count states the usable distinct
            // pool the allocation drew from, never the raw
            // stated list with its duplicates and unusable
            // ids counted as available models.
            out_map.insert(
                "models_available".to_string(),
                json!(va_core::knowledge::usable_distinct_models(&models).len()),
            );

            Ok(json!({
                "content": [{
                    "type": "text",
                    "text": serde_json::to_string_pretty(&out_map).unwrap_or_default()
                }],
                "isError": false
            }))
        }
        "vibe_assembly_agent_roles" => {
            // ADR-165: get/validate are discovery (defaults when no
            // workspace, like the CLI); set was refused by the guard
            // outside a workspace, so `r` is the workspace there.
            let r = root.unwrap_or(start);
            let action = args.get("action").and_then(|v| v.as_str()).unwrap_or("");
            refuse_misplaced_action_args(
                name,
                action,
                args,
                &[("roles", &["set"]), ("limits", &["set"])],
            )?;
            match action {
                "get" => {
                    let loaded =
                        load_agent_roles(r).map_err(|e| json!({"code": -32000, "message": e}))?;
                    let (roles, file_exists) = match loaded {
                        Some(roles) => (roles, true),
                        None => (AgentRoles::default(), false),
                    };
                    let mut out = agent_roles_json(&roles);
                    out["file_exists"] = json!(file_exists);
                    Ok(tool_text(&out))
                }
                "validate" => {
                    let loaded =
                        load_agent_roles(r).map_err(|e| json!({"code": -32000, "message": e}))?;
                    let Some(roles) = loaded else {
                        return Ok(tool_text(&json!({
                            "file_exists": false,
                            "note": "no .ai/agent_roles.json; defaults apply, nothing to validate; Router not checked",
                            "router_reachable": null,
                            "results": []
                        })));
                    };
                    if let Err(e) = resolve_router_endpoint() {
                        return Err(agent_error_json(
                            &va_core::agent_errors::invalid_router_endpoint(&e),
                        ));
                    }
                    let models_timeout_ms = resolved_models_timeout_ms(None)?;
                    match fetch_v1_models_detailed_default(models_timeout_ms) {
                        Ok(advertised) => {
                            let mut results: Vec<Value> =
                                validate_against_router(&roles, &advertised)
                                    .into_iter()
                                    .map(|v| match v {
                                        va_core::agent_roles::RoleValidation::Ok {
                                            role,
                                            model,
                                        } => json!({"role": role, "model": model, "status": "ok"}),
                                        va_core::agent_roles::RoleValidation::UnknownModel {
                                            role,
                                            model,
                                        } => json!({"role": role, "model": model, "status": "unknown", "reason": "not advertised by the Router"}),
                                        va_core::agent_roles::RoleValidation::OkFallback {
                                            role,
                                            model,
                                        } => json!({"role": role, "model": model, "fallback": true, "status": "ok"}),
                                        va_core::agent_roles::RoleValidation::UnknownFallback {
                                            role,
                                            model,
                                        } => json!({"role": role, "model": model, "fallback": true, "status": "unknown", "reason": "fallback not advertised by the Router"}),
                                    })
                                    .collect();
                            // ADR-113: local targets validate
                            // against the accepted catalogue.
                            results.extend(validate_local_targets(r, &roles).iter().map(|v| {
                                json!({"role": v.role, "model": v.model, "fallback": v.fallback, "status": if v.ok { "local" } else { "unknown" }, "reason": v.reason})
                            }));
                            Ok(tool_text(&json!({
                                "file_exists": true,
                                "router_reachable": true,
                                "results": results
                            })))
                        }
                        Err(e) => {
                            let results: Vec<Value> = roles
                                .roles
                                .iter()
                                .map(|(role, entry)| {
                                    if entry.is_external() {
                                        json!({"role": role, "model": entry.model, "status": "external", "reason": "caller-supplied; no Router validation needed"})
                                    } else if entry.is_local() {
                                        let v = validate_local_targets(r, &roles)
                                            .into_iter()
                                            .find(|v| &v.role == role && !v.fallback);
                                        match v {
                                            Some(v) => json!({"role": role, "model": entry.model, "status": if v.ok { "local" } else { "unknown" }, "reason": v.reason}),
                                            None => json!({"role": role, "model": entry.model, "status": "unvalidated", "reason": "local target could not be validated"}),
                                        }
                                    } else {
                                        json!({"role": role, "model": entry.model, "status": "unvalidated", "reason": format!("Router unreachable: {e}")})
                                    }
                                })
                                .collect();
                            Ok(tool_text(&json!({
                                "file_exists": true,
                                "router_reachable": false,
                                "results": results
                            })))
                        }
                    }
                }
                "set" => {
                    let mut roles = load_agent_roles(r)
                        .map_err(|e| json!({"code": -32000, "message": e}))?
                        .unwrap_or_default();
                    if let Some(obj) = args.get("roles").and_then(|v| v.as_object()) {
                        // Keys canonicalise through `Role::parse`,
                        // so `agent` beside its legacy `hermes`
                        // alias is one role written twice; refuse
                        // instead of the second silently winning
                        // (the file parser's ADR-182 rule, ADR-193
                        // on this surface).
                        let mut seen: BTreeMap<&'static str, &str> = BTreeMap::new();
                        for (key, entry) in obj {
                            let role = Role::parse(key).ok_or_else(|| {
                                json!({"code": -32602, "message": format!("unknown argument `roles.{key}` (known: boss, code, debug, judge, agent, chat, finder)")})
                            })?;
                            if let Some(first) = seen.insert(role.as_str(), key.as_str()) {
                                return Err(
                                    json!({"code": -32602, "message": format!("argument `roles.{key}` duplicates `roles.{first}` (both name role `{}`)", role.as_str())}),
                                );
                            }
                            let entry_obj = entry.as_object().ok_or_else(|| {
                                json!({"code": -32602, "message": format!("Role `{key}` must be an object with a `model` string")})
                            })?;
                            for ekey in entry_obj.keys() {
                                if !matches!(
                                    ekey.as_str(),
                                    "model"
                                        | "effort"
                                        | "max_cost_micros"
                                        | "max_tokens"
                                        | "call_timeout_ms"
                                        | "tools"
                                        | "fallbacks"
                                ) {
                                    return Err(
                                        json!({"code": -32602, "message": format!("Unknown key `{ekey}` in role `{key}` (expected model|effort|max_cost_micros|max_tokens|call_timeout_ms|tools|fallbacks)")}),
                                    );
                                }
                            }
                            let model = entry_obj
                                .get("model")
                                .and_then(|v| v.as_str())
                                .ok_or_else(|| {
                                    json!({"code": -32602, "message": format!("Role `{key}` needs a `model` string")})
                                })?;
                            let effort = match entry_obj.get("effort") {
                                Some(v) => {
                                    let s = v.as_str().ok_or_else(|| {
                                        json!({"code": -32602, "message": format!("Role `{key}` `effort` must be a string")})
                                    })?;
                                    s.parse::<ReasoningEffort>().map_err(|e| {
                                        json!({"code": -32602, "message": format!("Role `{key}`: {e}")})
                                    })?
                                }
                                None => ReasoningEffort::Auto,
                            };
                            roles.set_role(role, model.trim(), effort);
                            // Per-role cap, tool scope and fallback chain:
                            // set_role preserves the existing ones, so
                            // apply them after it. (The strict round-trip
                            // below rejects a chain on an external role,
                            // a chain entry equal to the primary, and
                            // duplicates.)
                            if let Some(chain) = entry_obj.get("fallbacks") {
                                let arr = chain.as_array().ok_or_else(|| {
                                    json!({"code": -32602, "message": format!("Role `{key}` `fallbacks` must be an array of model ids")})
                                })?;
                                let mut list = Vec::with_capacity(arr.len());
                                for item in arr {
                                    let id = item.as_str().ok_or_else(|| {
                                        json!({"code": -32602, "message": format!("Role `{key}` `fallbacks` entries must be strings")})
                                    })?;
                                    list.push(id.trim().to_string());
                                }
                                if let Some(entry) = roles.roles.get_mut(role.as_str()) {
                                    entry.fallbacks = list;
                                }
                            }
                            if let Some(cap) = entry_obj.get("max_cost_micros") {
                                let n = cap.as_u64().ok_or_else(|| {
                                    json!({"code": -32602, "message": format!("Role `{key}` `max_cost_micros` must be a non-negative integer")})
                                })?;
                                if let Some(entry) = roles.roles.get_mut(role.as_str()) {
                                    entry.max_cost_micros = Some(n);
                                }
                            }
                            if let Some(v) = entry_obj.get("max_tokens") {
                                // The strict round-trip below validates
                                // the value (1..=131072, fail-closed);
                                // storing it unchecked here keeps this
                                // block parallel to max_cost_micros. The
                                // u32 conversion is checked, never a
                                // truncating cast.
                                let n = v.as_u64().ok_or_else(|| {
                                    json!({"code": -32602, "message": format!("Role `{key}` `max_tokens` must be a non-negative integer")})
                                })?;
                                let n = u32::try_from(n).map_err(|_| {
                                    json!({"code": -32602, "message": format!("Role `{key}` `max_tokens` must be 1..=131072")})
                                })?;
                                if let Some(entry) = roles.roles.get_mut(role.as_str()) {
                                    entry.max_tokens = Some(n);
                                }
                            }
                            if let Some(v) = entry_obj.get("call_timeout_ms") {
                                // The strict round-trip below validates
                                // the value (10000..=600000,
                                // fail-closed); storing it unchecked
                                // here keeps this block parallel to
                                // max_tokens.
                                let n = v.as_u64().ok_or_else(|| {
                                    json!({"code": -32602, "message": format!("Role `{key}` `call_timeout_ms` must be a non-negative integer")})
                                })?;
                                if let Some(entry) = roles.roles.get_mut(role.as_str()) {
                                    entry.call_timeout_ms = Some(n);
                                }
                            }
                            if let Some(tools) = entry_obj.get("tools") {
                                let obj = tools.as_object().ok_or_else(|| {
                                    json!({"code": -32602, "message": format!("Role `{key}` `tools` must be an object {{patch, verify}}")})
                                })?;
                                let mut scope = RoleScope::read_only();
                                for (tkey, tval) in obj {
                                    let b = tval.as_bool().ok_or_else(|| {
                                        json!({"code": -32602, "message": format!("Role `{key}` `tools.{tkey}` must be a boolean")})
                                    })?;
                                    match tkey.as_str() {
                                        "patch" => scope.patch = b,
                                        "verify" => scope.verify = b,
                                        other => {
                                            return Err(
                                                json!({"code": -32602, "message": format!("Unknown tool `{other}` in role `{key}` (expected patch|verify)")}),
                                            );
                                        }
                                    }
                                }
                                if let Some(entry) = roles.roles.get_mut(role.as_str()) {
                                    entry.tools = Some(scope);
                                }
                            }
                        }
                    }
                    if let Some(obj) = args.get("limits").and_then(|v| v.as_object()) {
                        for (key, v) in obj {
                            // ADR-154: the one array-shaped limit;
                            // names are validated fail-closed by
                            // the strict round-trip parse below.
                            if key == "gate_exclude_packages" {
                                let arr = v.as_array().ok_or_else(|| {
                                    json!({"code": -32602, "message": "Limit `gate_exclude_packages` must be an array of package names"})
                                })?;
                                let mut names = Vec::new();
                                for item in arr {
                                    let name = item.as_str().ok_or_else(|| {
                                        json!({"code": -32602, "message": "Limit `gate_exclude_packages` entries must be package-name strings"})
                                    })?;
                                    names.push(name.to_string());
                                }
                                roles.limits.gate_exclude_packages = names;
                                continue;
                            }
                            let n = v.as_u64().ok_or_else(|| {
                                json!({"code": -32602, "message": format!("Limit `{key}` must be a non-negative integer")})
                            })?;
                            match key.as_str() {
                                // Checked, never truncating: an
                                // `as u32` cast turned 4294967297
                                // into 1 and the strict round-trip
                                // then blessed it (ADR-191).
                                "max_steps" => {
                                    roles.limits.max_steps =
                                        u32::try_from(n).map_err(|_| {
                                            json!({"code": -32602, "message": "Limit `max_steps` must be 1..=1000"})
                                        })?
                                }
                                "max_cost_micros" => roles.limits.max_cost_micros = n,
                                "run_timeout_ms" => roles.limits.run_timeout_ms = n,
                                "max_depth" => {
                                    roles.limits.max_depth =
                                        u32::try_from(n).map_err(|_| {
                                            json!({"code": -32602, "message": "Limit `max_depth` must be 1..=5"})
                                        })?
                                }
                                // ADR-151: the transport-death error
                                // tells the caller to raise this
                                // limit — it must be settable here,
                                // not only by hand-editing the file.
                                // Range (10000..=600000) is enforced
                                // fail-closed by the strict round-trip
                                // parse below.
                                "transport_retry_budget_ms" => {
                                    roles.limits.transport_retry_budget_ms = n
                                }
                                other => {
                                    return Err(
                                        json!({"code": -32602, "message": format!("Unknown limit `{other}` (expected max_steps|max_cost_micros|run_timeout_ms|max_depth|transport_retry_budget_ms|gate_exclude_packages)")}),
                                    );
                                }
                            }
                        }
                    }
                    // Round-trip through the strict parser: the file that
                    // lands on disk is guaranteed valid by construction.
                    let checked = parse_agent_roles(&serialize_agent_roles(&roles))
                        .map_err(|e| json!({"code": -32602, "message": e}))?;
                    save_agent_roles(r, &checked)
                        .map_err(|e| json!({"code": -32000, "message": e}))?;
                    let mut out = agent_roles_json(&checked);
                    out["file_exists"] = json!(true);
                    Ok(tool_text(&out))
                }
                _ => Err(
                    json!({"code": -32602, "message": "Invalid `action` (expected get|validate|set)"}),
                ),
            }
        }
        "vibe_assembly_router_models" => {
            let free_only = args
                .get("free_only")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            let endpoint = resolve_router_endpoint().map_err(|e| {
                agent_error_json(&va_core::agent_errors::invalid_router_endpoint(&e))
            })?;
            let models_timeout_ms = resolved_models_timeout_ms(models_timeout_arg(args)?)?;
            let advertised = fetch_v1_models_detailed_default(models_timeout_ms).map_err(|e| {
                agent_error_json(&va_core::agent_errors::router_unreachable(&e.to_string()))
            })?;
            let (host, port) = (endpoint.host.clone(), endpoint.port);
            let mut entries: Vec<Value> = Vec::new();
            for m in &advertised {
                let meta = metadata_for(m, &advertised);
                if free_only && !meta.free {
                    continue;
                }
                entries.push(serde_json::to_value(&meta).unwrap_or_else(|_| {
                    json!({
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
            Ok(tool_text(&json!({
                "router": format!("{host}:{port}"),
                "total": total,
                "free_count": free_count,
                "models": entries
            })))
        }
        "vibe_assembly_run_task" => {
            let r = workspace_root(root, start, name)?;
            let task = args
                .get("task")
                .and_then(|v| v.as_str())
                .ok_or_else(
                    || json!({"code": -32602, "message": "Missing required argument `task`"}),
                )?
                .to_string();
            let mode = args
                .get("mode")
                .and_then(|v| v.as_str())
                .unwrap_or("code")
                .parse::<ExecutionMode>()
                .map_err(|e| json!({"code": -32602, "message": e}))?;
            // Effort-only override: the model comes from the role map
            // (run_agent_task fills it in, and refuses when the map has
            // no model for the role either).
            let overrides = mcp_role_overrides(args)?;
            let run_id = args
                .get("run_id")
                .and_then(|v| v.as_str())
                .map(|s| s.to_string());
            let stream = args
                .get("stream_events")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            let offline_mock = args
                .get("offline_mock")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            let req = AgentRunRequest {
                task,
                mode,
                role_overrides: overrides,
                max_steps: mcp_max_steps(args)?,
                run_timeout_ms: args.get("run_timeout_ms").and_then(|v| v.as_u64()),
                max_cost_micros: args.get("max_cost_micros").and_then(|v| v.as_u64()),
                max_tokens: mcp_max_tokens(args)?,
                call_timeout_ms: mcp_call_timeout_ms(args)?,
                offline_mock,
                effort: ReasoningEffort::Auto,
                run_id,
                router_auth: mcp_router_auth(args, offline_mock)?,
                wait_ms: args.get("wait_ms").and_then(|v| v.as_u64()).unwrap_or(0),
            };
            // A dry-run preview is the answer, not a run: no lock, no
            // record, no model call. `isError` when the preview refuses.
            let dry_run = args
                .get("dry_run")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            // ADR-374: a preview streams no run events, so
            // stream_events beside dry_run refuses instead
            // of dropping at success, as the CLI refused
            // --stream-jsonl beside --dry-run in ADR-343.
            // A stated run_id or wait_ms beside the preview
            // refuses in preview_agent_run itself.
            if dry_run && stream {
                return Err(json!({
                    "code": -32602,
                    "message": "`stream_events` would be ignored beside `dry_run` (a preview streams no run events); drop `stream_events` or drop `dry_run`"
                }));
            }
            // ADR-633: full binds the run result document;
            // beside a preview there is no result, so it
            // refuses instead of dropping.
            let full = args.get("full").and_then(|v| v.as_bool()).unwrap_or(false);
            if dry_run && full {
                return Err(json!({
                    "code": -32602,
                    "message": "`full` would be ignored beside `dry_run` (a preview returns no run result to bound); drop `full` or drop `dry_run`"
                }));
            }
            if dry_run {
                let preview = preview_agent_run(r, &req).map_err(|e| agent_error_json(&e))?;
                let is_error = !preview.would_run;
                let text = serde_json::to_string_pretty(&preview).unwrap_or_default();
                return Ok(json!({
                    "content": [{ "type": "text", "text": text }],
                    "isError": is_error
                }));
            }
            // Streaming writes notifications/message lines straight to
            // stdout as the run emits them. The sink captures nothing, so
            // it satisfies the 'static bound on EventSink; the server is
            // single-threaded, so no line can interleave with the response.
            let sink = if stream {
                Some(Box::new(|event: &AgentEvent, _session: &Session| {
                    // ADR-228: a notification that cannot land
                    // ends the process fail-closed instead of
                    // letting the run mutate unseen; the sink
                    // has no error channel of its own.
                    let note = mcp_event_notification(event);
                    va_core::process::emit_stdout_bytes(format!("{note}\n").as_bytes());
                }) as va_harness::agent_events::EventSink)
            } else {
                None
            };
            let result = run_agent_task_with_sink(r, req, sink);
            let is_error = result.status != "ok";
            // Without streaming the caller still gets the story:
            // the result plus the run's event log. The whole
            // result document is bounded by default to 8192
            // pretty-printed bytes (ADR-633; the embedded log
            // tail-bounded first, ADR-630) with any omission
            // counted and the exact retrieval named; a small
            // result is byte-identical. full:true is the
            // caller's own budget decision: the exact result
            // and, without streaming, the whole event log.
            let mut doc = serde_json::to_value(&result).unwrap_or(Value::Null);
            if !stream {
                if let Ok((events, _)) = read_events(r, &result.run_id) {
                    if full {
                        doc["events"] = serde_json::to_value(&events).unwrap_or(Value::Null);
                    } else {
                        let tail = bounded_event_tail(events);
                        doc["events"] = serde_json::to_value(&tail.events).unwrap_or(Value::Null);
                        state_bounded_events(
                            &mut doc,
                            &tail,
                            "vibe_assembly_agent_runs action logs with an explicit tail returns exactly that many events; action summary with compact:true is the bounded digest",
                        );
                    }
                }
            }
            let doc = if full {
                doc
            } else {
                bounded_run_result(
                    doc,
                    "pass full:true on run_task for the exact result and whole event log; vibe_assembly_agent_runs action status/summary with full:true returns the exact record document, action logs with an explicit tail the exact events",
                    "vibe_assembly_agent_runs action logs with an explicit tail returns exactly that many events; action summary with compact:true is the bounded digest",
                )
            };
            let text = serde_json::to_string_pretty(&doc).unwrap_or_default();
            Ok(json!({
                "content": [{ "type": "text", "text": text }],
                "isError": is_error
            }))
        }
        "vibe_assembly_agent_runs" => {
            let r = workspace_root(root, start, name)?;
            let action = args.get("action").and_then(|v| v.as_str()).unwrap_or("");
            // ADR-348: a bogus action names the vocabulary
            // before any run_id is demanded, and an argument
            // scoped to another action refuses instead of
            // dropping (list beside run_id filtered nothing).
            if !matches!(
                action,
                "list" | "status" | "logs" | "summary" | "diff" | "steer" | "cancel" | "resume"
            ) {
                return Err(
                    json!({"code": -32602, "message": "Invalid `action` (expected list|status|logs|summary|diff|steer|cancel|resume)"}),
                );
            }
            refuse_misplaced_action_args(
                name,
                action,
                args,
                &[
                    (
                        "run_id",
                        &[
                            "status", "logs", "summary", "diff", "steer", "cancel", "resume",
                        ],
                    ),
                    ("failure_category", &["list"]),
                    ("tail", &["logs"]),
                    ("max_steps", &["resume"]),
                    ("run_timeout_ms", &["resume"]),
                    ("max_cost_micros", &["resume"]),
                    ("max_tokens", &["resume"]),
                    ("call_timeout_ms", &["resume"]),
                    ("router_token", &["resume"]),
                    ("router_api_key", &["resume"]),
                    ("wait_ms", &["resume"]),
                    ("kind", &["steer"]),
                    ("message", &["steer"]),
                    ("message_id", &["steer"]),
                    ("compact", &["summary"]),
                    ("full", &["list", "status", "summary", "resume"]),
                ],
            )?;
            if action == "list" {
                // ADR-157: a filter typo fails closed naming the
                // vocabulary, never an empty list that reads as
                // "no such failures".
                let category_filter = match args.get("failure_category") {
                    Some(value) => match value
                        .as_str()
                        .and_then(va_harness::failure::FailureCategory::parse)
                    {
                        Some(category) => Some(category),
                        None => {
                            return Err(json!({
                                "code": -32602,
                                "message": format!(
                                    "unknown failure_category `{}` (want one of: {})",
                                    value,
                                    va_harness::failure::FailureCategory::vocabulary()
                                )
                            }))
                        }
                    },
                    None => None,
                };
                let now = now_ms();
                let mut rows: Vec<Value> = Vec::new();
                // ADR-391: unreadable records are stated
                // beside the rows, never dropped, matching
                // the CLI list.
                let scan = va_harness::agent_runs::scan_run_records(r);
                for record in &scan.records {
                    // ADR-151: every row carries the structured
                    // next move, so a cold agent scanning the list
                    // never guesses which runs need a resume.
                    let (stop_reason, budget_kind, resumable, next_action, detail) =
                        derive_run_next_action(r, record, now);
                    let failure_category = record.terminal_failure_category(now);
                    if let Some(wanted) = category_filter {
                        if failure_category != Some(wanted) {
                            continue;
                        }
                    }
                    // ADR-557/559: the row counters and
                    // cost honesty floor at the same
                    // stated sources the digest floors
                    // at, never the record verbatim beside
                    // a digest stating more.
                    let (counters, honesty) = floored_run_state(r, record);
                    let cost_state = honesty.cost_state;
                    let measured_cost_micros = honesty.measured_cost_micros;
                    rows.push(json!({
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
                        // ADR-143: cost_micros is a measured
                        // floor at best; state says how much
                        // is known (unknown is never $0).
                        "cost_state": cost_state.as_str(),
                        "measured_cost_micros": measured_cost_micros,
                        "unknown_cost_calls": honesty.unknown_cost_calls,
                        "created_at_ms": record.created_at_ms,
                        "resumes": record.resumes,
                    }));
                }
                let locked_by = read_run_lock(r).map(|info| info.run_id);
                let mut doc = json!({ "runs": rows, "locked_by": locked_by });
                if !scan.unreadable.is_empty() {
                    doc["unreadable_runs"] = json!(scan.unreadable);
                }
                if let Some(error) = &scan.registry_error {
                    doc["registry_error"] = json!(error);
                }
                // ADR-632: the default list is bounded
                // keeping the newest runs, omission
                // counted; full:true is the caller's own
                // budget decision and returns it exactly.
                if args.get("full").and_then(|v| v.as_bool()) == Some(true) {
                    return Ok(tool_text(&doc));
                }
                let retrieval = if category_filter.is_some() {
                    "pass full:true with the same failure_category for the exact runs list"
                } else {
                    "pass full:true for the exact runs list"
                };
                return Ok(tool_text(&bounded_runs_list(doc, retrieval)));
            }
            let run_id = args
                .get("run_id")
                .and_then(|v| v.as_str())
                .ok_or_else(
                    || json!({"code": -32602, "message": "Missing required argument `run_id`"}),
                )?
                .to_string();
            match action {
                "status" => {
                    let record = load_record(r, &run_id).map_err(|e| agent_error_json(&e))?;
                    let mut doc = serde_json::to_value(&record).unwrap_or(Value::Null);
                    // ADR-557/559: status states the
                    // floored counters and cost honesty
                    // the digest states, not the record
                    // verbatim beside a log stating more;
                    // the record file is untouched.
                    let (counters, honesty) = floored_run_state(r, &record);
                    doc["steps"] = json!(counters.steps);
                    // ADR-589: the current pair floors
                    // together at the last finished step.
                    doc["current_step"] = json!(counters.current_step);
                    doc["current_action"] = json!(counters.current_action);
                    doc["patches"] = json!(counters.patches);
                    doc["verifications"] = json!(counters.verifications);
                    doc["judge_rejections"] = json!(counters.judge_rejections);
                    doc["cost_micros"] = json!(counters.cost_micros);
                    doc["duration_ms"] = json!(counters.duration_ms);
                    doc["files_touched"] = json!(counters.files_touched);
                    let cost_state = honesty.cost_state;
                    let measured_cost_micros = honesty.measured_cost_micros;
                    doc["cost_state"] = json!(cost_state.as_str());
                    match measured_cost_micros {
                        Some(measured) => doc["measured_cost_micros"] = json!(measured),
                        None => {
                            if let Some(object) = doc.as_object_mut() {
                                object.remove("measured_cost_micros");
                            }
                        }
                    }
                    match honesty.unknown_cost_calls {
                        Some(unknown) => doc["unknown_cost_calls"] = json!(unknown),
                        None => {
                            if let Some(object) = doc.as_object_mut() {
                                object.remove("unknown_cost_calls");
                            }
                        }
                    }
                    doc["cost_by_role"] = json!(honesty.cost_by_role);
                    // ADR-587: status states the floored
                    // models the digest states.
                    doc["models_used"] = json!(honesty.models_used);
                    match &honesty.usage_by_role {
                        Some(usage) => doc["usage_by_role"] = json!(usage),
                        None => {
                            if let Some(object) = doc.as_object_mut() {
                                object.remove("usage_by_role");
                            }
                        }
                    }
                    let now = now_ms();
                    let steering = steer_status(r, &run_id);
                    doc["steer_queued"] = json!(steering.queued);
                    doc["steer_pending"] = json!(steering.pending);
                    doc["steer_error"] = json!(steering.error);
                    doc["effective_status"] = json!(record.effective_status(now).as_str());
                    // ADR-151: status carries the same structured
                    // next move as summary/result — a cold agent
                    // must not guess that it lives elsewhere.
                    let (stop_reason, budget_kind, resumable, next_action, detail) =
                        derive_run_next_action(r, &record, now);
                    doc["stop_reason"] = json!(stop_reason.as_str());
                    doc["budget_kind"] = json!(budget_kind.map(|k| k.as_str()));
                    doc["failure_category"] =
                        json!(record.terminal_failure_category(now).map(|c| c.as_str()));
                    doc["resumable"] = json!(resumable);
                    doc["next_action"] = json!(next_action.as_str());
                    doc["next_action_detail"] = json!(detail);
                    // ADR-631: the default status document
                    // is bounded with any omission counted;
                    // full:true is the caller's own budget
                    // decision and returns it exactly.
                    if args.get("full").and_then(|v| v.as_bool()) == Some(true) {
                        Ok(tool_text(&doc))
                    } else {
                        Ok(tool_text(&bounded_run_document(
                            doc,
                            "pass full:true for the exact status document",
                        )))
                    }
                }
                "logs" => {
                    let (events, skipped) =
                        read_events(r, &run_id).map_err(|e| agent_error_json(&e))?;
                    // ADR-630: an explicit tail is honoured
                    // exactly; the default read is bounded to
                    // the newest events that fit the byte
                    // budget, omission counted in the document.
                    match args.get("tail").and_then(|v| v.as_u64()) {
                        Some(n) => {
                            let total = events.len();
                            let events: Vec<AgentEvent> = events
                                .into_iter()
                                .skip(
                                    total.saturating_sub(usize::try_from(n).unwrap_or(usize::MAX)),
                                )
                                .collect();
                            Ok(tool_text(&json!({
                                "run_id": run_id,
                                "events": events,
                                "malformed_lines_skipped": skipped,
                            })))
                        }
                        None => {
                            let tail = bounded_event_tail(events);
                            let mut doc = json!({
                                "run_id": run_id,
                                "events": tail.events,
                                "malformed_lines_skipped": skipped,
                            });
                            state_bounded_events(
                                &mut doc,
                                &tail,
                                "pass an explicit tail for exactly that many events",
                            );
                            Ok(tool_text(&doc))
                        }
                    }
                }
                "summary" => {
                    let compact = args.get("compact").and_then(|v| v.as_bool()) == Some(true);
                    let full = args.get("full").and_then(|v| v.as_bool()) == Some(true);
                    if compact && full {
                        return Err(json!({
                            "code": -32602,
                            "message": "`compact` and `full` state opposite budgets for summary; drop `compact` for the exact digest or drop `full` for the bounded Boss backfill"
                        }));
                    }
                    let summary = summarize_run(r, &run_id).map_err(|e| agent_error_json(&e))?;
                    if compact {
                        Ok(tool_text(&boss_backfill(&summary)))
                    } else if full {
                        Ok(tool_text(
                            &serde_json::to_value(&summary).unwrap_or(Value::Null),
                        ))
                    } else {
                        // ADR-631: default summary bounded
                        // like status, omission counted.
                        Ok(tool_text(&bounded_run_document(
                            serde_json::to_value(&summary).unwrap_or(Value::Null),
                            "pass full:true for the exact summary document",
                        )))
                    }
                }
                "diff" => {
                    let result = run_diff(r, &run_id).map_err(|e| agent_error_json(&e))?;
                    Ok(tool_text(
                        &serde_json::to_value(&result).unwrap_or(Value::Null),
                    ))
                }
                "steer" => {
                    let kind = match args.get("kind") {
                        None => SteerKind::FollowUp,
                        Some(value) => match value.as_str().and_then(SteerKind::parse) {
                            Some(kind) => kind,
                            None => {
                                return Err(
                                    json!({"code": -32602, "message": "Invalid `kind` (expected follow_up|clarification)"}),
                                )
                            }
                        },
                    };
                    let Some(message) = args.get("message").and_then(|v| v.as_str()) else {
                        return Err(
                            json!({"code": -32602, "message": "Missing required argument `message` for steer"}),
                        );
                    };
                    let message_id = match args.get("message_id") {
                        None => None,
                        Some(value) => match value.as_str() {
                            Some(id) => Some(id),
                            None => {
                                return Err(
                                    json!({"code": -32602, "message": "`message_id` must be a string"}),
                                )
                            }
                        },
                    };
                    match queue_steer(r, &run_id, kind, message, message_id) {
                        Ok(outcome) => Ok(tool_text(&json!({
                            "run_id": run_id,
                            "status": if outcome.duplicate { "already_queued" } else { "queued" },
                            "duplicate": outcome.duplicate,
                            "pending": outcome.pending,
                            "message": outcome.message,
                            "next_action": "inspect_run",
                            "next_action_detail": "the message applies once at the next step boundary; inspect with action status",
                        }))),
                        Err(e) => Err(agent_error_json(&e)),
                    }
                }
                "cancel" => match request_cancel(r, &run_id) {
                    Ok(CancelOutcome::Requested) => Ok(tool_text(&json!({
                        "run_id": run_id,
                        "cancelled": false,
                        "status": "requested",
                        "detail": "cancel marker written; the run stops at the next step boundary",
                    }))),
                    Ok(CancelOutcome::FinalizedCancelled) => Ok(tool_text(&json!({
                        "run_id": run_id,
                        "cancelled": true,
                        "status": "cancelled",
                        "detail": "the run's process is presumed dead; the stale run was finalized as cancelled",
                    }))),
                    Err(e) => Err(agent_error_json(&e)),
                },
                "resume" => {
                    let result = resume_agent_run(
                        r,
                        &run_id,
                        ResumeRequest {
                            max_steps: mcp_max_steps(args)?,
                            run_timeout_ms: args.get("run_timeout_ms").and_then(|v| v.as_u64()),
                            max_cost_micros: args.get("max_cost_micros").and_then(|v| v.as_u64()),
                            max_tokens: mcp_max_tokens(args)?,
                            call_timeout_ms: mcp_call_timeout_ms(args)?,
                            router_auth: mcp_router_auth(args, false)?,
                            wait_ms: args.get("wait_ms").and_then(|v| v.as_u64()).unwrap_or(0),
                        },
                        None,
                    );
                    let is_error = result.status != "ok";
                    let mut doc = serde_json::to_value(&result).unwrap_or(Value::Null);
                    // ADR-633: the whole resume result is
                    // bounded like run_task's (embedded log
                    // tail-bounded first, ADR-630), omission
                    // counted; full:true returns the exact
                    // result and whole event log.
                    let full = args.get("full").and_then(|v| v.as_bool()).unwrap_or(false);
                    if let Ok((events, _)) = read_events(r, &result.run_id) {
                        if full {
                            doc["events"] = serde_json::to_value(&events).unwrap_or(Value::Null);
                        } else {
                            let tail = bounded_event_tail(events);
                            doc["events"] =
                                serde_json::to_value(&tail.events).unwrap_or(Value::Null);
                            state_bounded_events(
                                &mut doc,
                                &tail,
                                "vibe_assembly_agent_runs action logs with an explicit tail returns exactly that many events; action summary with compact:true is the bounded digest",
                            );
                        }
                    }
                    let doc = if full {
                        doc
                    } else {
                        bounded_run_result(
                            doc,
                            "pass full:true on resume for the exact result and whole event log; action status/summary with full:true returns the exact record document, action logs with an explicit tail the exact events",
                            "vibe_assembly_agent_runs action logs with an explicit tail returns exactly that many events; action summary with compact:true is the bounded digest",
                        )
                    };
                    Ok(json!({
                        "content": [{ "type": "text", "text": serde_json::to_string_pretty(&doc).unwrap_or_default() }],
                        "isError": is_error
                    }))
                }
                _ => Err(
                    json!({"code": -32602, "message": "Invalid `action` (expected list|status|logs|summary|diff|steer|cancel|resume)"}),
                ),
            }
        }
        "vibe_assembly_plan" => {
            let r = workspace_root(root, start, name)?;
            let action = args.get("action").and_then(|v| v.as_str()).unwrap_or("");
            // ADR-348: scoped arguments refuse beside an action
            // they do not bind on; the run settings bind on
            // preview too (they shape each step preview), and
            // preview beside both plan_id and steps refuses
            // instead of previewing the stored plan while the
            // stated steps drop.
            refuse_misplaced_action_args(
                name,
                action,
                args,
                &[
                    ("plan_id", &["run", "step", "status", "cancel", "preview"]),
                    ("steps", &["create", "preview"]),
                    ("only_next", &["run"]),
                    ("stream_events", &["run"]),
                    ("max_steps", &["run", "preview"]),
                    ("run_timeout_ms", &["run", "preview"]),
                    ("max_cost_micros", &["run", "preview"]),
                    ("max_tokens", &["run", "preview"]),
                    ("call_timeout_ms", &["run", "preview"]),
                    ("offline_mock", &["run", "preview"]),
                    ("role_models", &["run", "preview"]),
                    ("role_effort", &["run", "preview"]),
                    ("router_token", &["run", "preview"]),
                    ("router_api_key", &["run", "preview"]),
                    ("wait_ms", &["run", "preview"]),
                    ("status", &["step"]),
                    ("summary", &["step"]),
                    ("files_touched", &["step"]),
                    ("cost_micros", &["step"]),
                    ("reason", &["cancel"]),
                    (
                        "full",
                        &["create", "run", "step", "status", "cancel", "preview"],
                    ),
                ],
            )?;
            if action == "preview"
                && args.get("plan_id").is_some_and(|v| !v.is_null())
                && args.get("steps").is_some_and(|v| !v.is_null())
            {
                return Err(
                    json!({"code": -32602, "message": "`steps` would be ignored beside `plan_id` in preview, which previews the stored plan; drop `steps` to preview the stored plan or drop `plan_id` to preview the stated steps"}),
                );
            }
            // The run-wide settings the plan's model steps inherit.
            let plan_base = |args: &Value| -> Result<AgentRunRequest, Value> {
                let offline_mock = args
                    .get("offline_mock")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false);
                Ok(AgentRunRequest {
                    task: String::new(),
                    mode: ExecutionMode::Code,
                    role_overrides: mcp_role_overrides(args)?,
                    max_steps: mcp_max_steps(args)?,
                    run_timeout_ms: args.get("run_timeout_ms").and_then(|v| v.as_u64()),
                    max_cost_micros: args.get("max_cost_micros").and_then(|v| v.as_u64()),
                    max_tokens: mcp_max_tokens(args)?,
                    call_timeout_ms: mcp_call_timeout_ms(args)?,
                    offline_mock,
                    effort: ReasoningEffort::Auto,
                    run_id: None,
                    router_auth: mcp_router_auth(args, offline_mock)?,
                    wait_ms: args.get("wait_ms").and_then(|v| v.as_u64()).unwrap_or(0),
                })
            };
            let plan_id_arg = || {
                args.get("plan_id")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| {
                        json!({"code": -32602, "message": "Missing required argument `plan_id`"})
                    })
                    .map(|s| s.to_string())
            };
            // ADR-637: every plan document is bounded by
            // default; full:true is the exact document.
            let full = args.get("full").and_then(|v| v.as_bool()).unwrap_or(false);
            match action {
                "create" => {
                    let steps = mcp_plan_steps(args)?;
                    let plan = create_plan(r, steps).map_err(|e| agent_error_json(&e))?;
                    let retrieval = format!(
                        "vibe_assembly_plan action=status plan_id={} full:true returns the exact plan record",
                        plan.plan_id
                    );
                    Ok(tool_text(&bounded_plan_doc(
                        &plan,
                        plan.next_action(),
                        full,
                        &retrieval,
                    )))
                }
                "run" => {
                    let plan_id = plan_id_arg()?;
                    let base = plan_base(args)?;
                    let only_next = args
                        .get("only_next")
                        .and_then(|v| v.as_bool())
                        .unwrap_or(false);
                    let stream = args
                        .get("stream_events")
                        .and_then(|v| v.as_bool())
                        .unwrap_or(false);
                    let sink = if stream {
                        Some(Box::new(|event: &AgentEvent, _session: &Session| {
                            // ADR-228: a notification that cannot land
                            // ends the process fail-closed instead of
                            // letting the run mutate unseen; the sink
                            // has no error channel of its own.
                            let note = mcp_event_notification(event);
                            va_core::process::emit_stdout_bytes(format!("{note}\n").as_bytes());
                        })
                            as va_harness::agent_events::EventSink)
                    } else {
                        None
                    };
                    let result = run_plan(r, &plan_id, &base, only_next, sink)
                        .map_err(|e| agent_error_json(&e))?;
                    let is_error = result.status == PlanStatus::Failed;
                    let retrieval = format!(
                        "vibe_assembly_plan action=status plan_id={} full:true returns the exact plan record holding every shed step detail; pass full:true on this call for the exact result document",
                        result.plan_id
                    );
                    let text = serde_json::to_string_pretty(&bounded_plan_doc(
                        &result,
                        result.next_action(),
                        full,
                        &retrieval,
                    ))
                    .unwrap_or_default();
                    Ok(json!({
                        "content": [{ "type": "text", "text": text }],
                        "isError": is_error
                    }))
                }
                "step" => {
                    let plan_id = plan_id_arg()?;
                    let outcome = PlanStepOutcome {
                        status: args
                            .get("status")
                            .and_then(|v| v.as_str())
                            .map(|s| s.to_string()),
                        summary: args
                            .get("summary")
                            .and_then(|v| v.as_str())
                            .map(|s| s.to_string()),
                        files_touched: args
                            .get("files_touched")
                            .and_then(|v| v.as_array())
                            .map(|arr| {
                                arr.iter()
                                    .filter_map(|s| s.as_str().map(|s| s.to_string()))
                                    .collect()
                            })
                            .unwrap_or_default(),
                        cost_micros: args.get("cost_micros").and_then(|v| v.as_u64()),
                    };
                    let result = submit_plan_step_outcome(r, &plan_id, outcome)
                        .map_err(|e| agent_error_json(&e))?;
                    let is_error = result.status == PlanStatus::Failed;
                    let retrieval = format!(
                        "vibe_assembly_plan action=status plan_id={} full:true returns the exact plan record holding every shed step detail; pass full:true on this call for the exact result document",
                        result.plan_id
                    );
                    let text = serde_json::to_string_pretty(&bounded_plan_doc(
                        &result,
                        result.next_action(),
                        full,
                        &retrieval,
                    ))
                    .unwrap_or_default();
                    Ok(json!({
                        "content": [{ "type": "text", "text": text }],
                        "isError": is_error
                    }))
                }
                "status" => {
                    let plan_id = plan_id_arg()?;
                    let plan = load_plan(r, &plan_id).map_err(|e| agent_error_json(&e))?;
                    let retrieval = format!(
                        "vibe_assembly_plan action=status plan_id={} full:true returns the exact plan record",
                        plan.plan_id
                    );
                    Ok(tool_text(&bounded_plan_doc(
                        &plan,
                        plan.next_action(),
                        full,
                        &retrieval,
                    )))
                }
                "cancel" => {
                    let plan_id = plan_id_arg()?;
                    let reason = args
                        .get("reason")
                        .and_then(|v| v.as_str())
                        .unwrap_or("cancelled by the caller");
                    let plan =
                        cancel_plan(r, &plan_id, reason).map_err(|e| agent_error_json(&e))?;
                    let retrieval = format!(
                        "vibe_assembly_plan action=status plan_id={} full:true returns the exact plan record",
                        plan.plan_id
                    );
                    Ok(tool_text(&bounded_plan_doc(
                        &plan,
                        plan.next_action(),
                        full,
                        &retrieval,
                    )))
                }
                "preview" => {
                    let (plan_id, steps) = match args.get("plan_id").and_then(|v| v.as_str()) {
                        Some(id) => {
                            let plan = load_plan(r, id).map_err(|e| agent_error_json(&e))?;
                            (Some(id.to_string()), plan.steps)
                        }
                        None => (None, mcp_plan_steps(args)?),
                    };
                    let base = plan_base(args)?;
                    let previews =
                        preview_plan_steps(r, &steps, &base).map_err(|e| agent_error_json(&e))?;
                    let retrieval = match &plan_id {
                        Some(id) => format!(
                            "vibe_assembly_plan action=preview plan_id={id} full:true returns the exact preview document"
                        ),
                        None => "vibe_assembly_plan action=preview with the same steps and full:true returns the exact preview document".to_string(),
                    };
                    let doc = json!({
                        "plan_id": plan_id,
                        "dry_run": true,
                        "steps": previews,
                    });
                    let doc = if full {
                        doc
                    } else {
                        bounded_plan_document(doc, &retrieval)
                    };
                    Ok(tool_text(&doc))
                }
                _ => Err(
                    json!({"code": -32602, "message": "Invalid `action` (expected create|run|step|status|cancel|preview)"}),
                ),
            }
        }
        "vibe_assembly_agent_doctor" => {
            // ADR-165: doctor reports anywhere (the missing
            // workspace is a failed check with next_action
            // init_workspace, like the CLI); only a local_offer
            // answer is bound, and the guard refused that outside.
            let r = root.unwrap_or(start);
            // ADR-063 probe arguments, fail-closed like the CLI flags:
            // a timeout without probe, a non-boolean probe, or an
            // out-of-range timeout is an error, never a silent default.
            let probe = match args.get("probe") {
                None => false,
                Some(v) => v.as_bool().ok_or_else(
                    || json!({"code": -32602, "message": "`probe` must be a boolean"}),
                )?,
            };
            let probe_timeout_ms = match args.get("probe_timeout_ms") {
                None => PROBE_DEFAULT_TIMEOUT_MS,
                Some(v) => {
                    if !probe {
                        return Err(
                            json!({"code": -32602, "message": "`probe_timeout_ms` is only valid together with `probe`: true"}),
                        );
                    }
                    let value = v.as_u64().ok_or_else(|| {
                        json!({"code": -32602, "message": "`probe_timeout_ms` must be an integer number of milliseconds"})
                    })?;
                    validate_probe_timeout_ms(value)
                        .map_err(|e| json!({"code": -32602, "message": e}))?
                }
            };
            let models_timeout_ms = models_timeout_arg(args)?;
            // ADR-113: an explicit offer answer applies before the
            // checks report the resulting state; a bad slug or an
            // accept with no node detected is an error, never a
            // silent no-op.
            let offer_message = match args.get("local_offer") {
                None => None,
                Some(v) => {
                    let slug = v.as_str().ok_or_else(|| {
                        json!({"code": -32602, "message": "`local_offer` must be a string (accept|decline|reset)"})
                    })?;
                    let action = LocalOfferAction::parse(slug)
                        .map_err(|e| json!({"code": -32602, "message": e}))?;
                    Some(
                        apply_local_offer_action(r, action)
                            .map_err(|e| json!({"code": -32602, "message": e}))?,
                    )
                }
            };
            let checks = run_doctor_checks(r, models_timeout_ms);
            let probe_report = if probe {
                Some(run_doctor_probe(r, probe_timeout_ms))
            } else {
                None
            };
            let failed = checks.iter().any(|c| c.status == "fail")
                || probe_report.as_ref().is_some_and(|p| p.failed);
            // ADR-165: same next_action the CLI doctor derives
            // (ADR-159); the MCP doc had checks only, so a caller
            // had to parse prose to learn the next step. Outside a
            // workspace that is init_workspace.
            let (next_action, next_detail) = crate::commands::doctor_next_action(
                &checks,
                probe_report.as_ref().map(|p| p.failed),
            );
            let mut doc = json!({
                "checks": checks,
                "failed": failed,
                "next_action": next_action,
                "next_action_detail": next_detail,
            });
            if let Some(message) = &offer_message {
                doc["local_offer"] = json!(message);
            }
            if let Some(report) = &probe_report {
                doc["probe"] = serde_json::to_value(report).unwrap_or_default();
            }
            Ok(tool_text(&doc))
        }
        "vibe_assembly_recommend_models" => {
            let role_name = args
                .get("role")
                .and_then(|v| v.as_str())
                .ok_or_else(
                    || json!({"code": -32602, "message": "Missing required argument `role`" }),
                )?
                .to_string();
            let Some(role) = Role::parse(&role_name) else {
                return Err(agent_error_json(&va_core::agent_errors::unknown_role(
                    &role_name,
                )));
            };
            // An external role needs no recommendation: the caller does
            // the role, so there is no model to pick.
            if let Some(r) = root {
                if let Ok(Some(mapped)) = load_agent_roles(r) {
                    if mapped
                        .roles
                        .get(role.as_str())
                        .is_some_and(|e| e.is_external())
                    {
                        return Ok(tool_text(&json!({
                            "role": role_name,
                            "external": true,
                            "recommendations": [],
                            "note": "role is external — the caller supplies this role, so no model recommendation applies",
                        })));
                    }
                }
            }
            // Bounded like every other count argument, and
            // validated before any Router fetch: top_n 0 silently
            // returned an empty list and an unbounded value was a
            // guess the description never stated (ADR-191).
            let top_n = mcp_bounded_count_arg(args, "top_n", 5, 500)?;
            resolve_router_endpoint().map_err(|e| {
                agent_error_json(&va_core::agent_errors::invalid_router_endpoint(&e))
            })?;
            let models_timeout_ms = resolved_models_timeout_ms(None)?;
            let advertised = fetch_v1_models_detailed_default(models_timeout_ms).map_err(|e| {
                agent_error_json(&va_core::agent_errors::router_unreachable(&e.to_string()))
            })?;
            let recs = recommend(&role, &advertised, top_n);
            Ok(tool_text(&json!({
                "role": role_name,
                "recommendations": recs,
            })))
        }
        "vibe_assembly_repomap" => {
            let budget = match args.get("max_tokens") {
                None => 2048,
                Some(v) => {
                    let n = v.as_u64().filter(|n| *n >= 1).ok_or_else(|| {
                        json!({"code": -32602, "message": "`max_tokens` must be an integer >= 1 (default 2048)"})
                    })?;
                    usize::try_from(n).unwrap_or(usize::MAX)
                }
            };
            let priority_files: Vec<PathBuf> = args
                .get("priority")
                .and_then(|v| v.as_array())
                .map(|arr| {
                    arr.iter()
                        .filter_map(|s| s.as_str().map(PathBuf::from))
                        .collect()
                })
                .unwrap_or_default();

            let format = args
                .get("format")
                .and_then(|v| v.as_str())
                .unwrap_or("text");
            let full = match args.get("full") {
                None => false,
                Some(v) => v.as_bool().ok_or_else(|| {
                    json!({"code": -32602, "message": "`full` must be a boolean (default false: the bounded document, ADR-639)"})
                })?,
            };
            // ADR-342: a stated bound binds or refuses.
            // ADR-639: the structured map is bounded by
            // default and full:true is the exact read, so a
            // stated priority binds in the bounded document
            // (kept first) and refuses only beside full with
            // format json, where it would be ignored.
            if format == "json" && args.get("max_tokens").is_some() {
                return Err(
                    json!({"code": -32602, "message": "`max_tokens` bounds the text rendering only and would be ignored with format json; drop `max_tokens` or use format text"}),
                );
            }
            if full && args.get("max_tokens").is_some() {
                return Err(
                    json!({"code": -32602, "message": "`max_tokens` would be ignored beside full:true, which renders the exact unbounded map; drop `max_tokens` or drop `full`"}),
                );
            }
            if format == "json" && full && !priority_files.is_empty() {
                return Err(
                    json!({"code": -32602, "message": "`priority` would be ignored beside full:true with format json, which returns the full structured map; drop `priority` or drop `full` to keep priority files first in the bounded document"}),
                );
            }
            if format != "text" && format != "json" {
                return Err(
                    json!({"code": -32602, "message": "Invalid `format` (expected text|json)"}),
                );
            }
            let r = workspace_root(root, start, name)?;
            let repomap = RepoMap::scan(r);
            // ADR-359: a stated priority binds to a scanned
            // file or refuses by name, the same boundary the
            // CLI --priority binds at (ADR-356). This twin used
            // to drop unmatched entries in the render filter
            // and return the unprioritised map at success.
            let priority_files = match repomap.bind_priority_files(&priority_files, "`priority`") {
                Ok(bound) => bound,
                Err(message) => {
                    return Err(json!({"code": -32602, "message": message}));
                }
            };
            if format == "json" {
                // Structured map, same shape as
                // `vibe-assembly repomap --json`: bounded by
                // default, exact beside full:true (ADR-639).
                let document = if full {
                    serde_json::to_value(&repomap).unwrap_or(Value::Null)
                } else {
                    repomap.bounded_json_document(
                        &priority_files,
                        "vibe_assembly_repomap with format json and full:true",
                    )
                };
                return Ok(tool_text(&document));
            }
            let rendered = repomap
                .render_within_budget(if full { usize::MAX } else { budget }, &priority_files);

            Ok(json!({
                "content": [{
                    "type": "text",
                    "text": rendered
                }],
                "isError": false
            }))
        }
        "vibe_assembly_diagnose_blocks" => {
            // ADR-351: command beside output refuses instead of
            // the documented silent ignore; the caller stated
            // both a command to run and output to pin, and only
            // one can bind.
            if args.get("command").is_some_and(|v| !v.is_null())
                && args.get("output").is_some_and(|v| !v.is_null())
            {
                return Err(
                    json!({"code": -32602, "message": "`command` would be ignored beside `output`, which is pinned directly; drop `command` to pin the stated output or drop `output` to run the command"}),
                );
            }
            let r = workspace_root(root, start, name)?;
            let (output_text, exit) = if let Some(raw) = args.get("output").and_then(|v| v.as_str())
            {
                (
                    raw.to_string(),
                    va_harness::diagnostics::DiagnoseExit::NotRun,
                )
            } else {
                let cmd = args
                    .get("command")
                    .and_then(|v| v.as_str())
                    .unwrap_or("cargo check --message-format=json");
                // ADR-215: scrubbed env, deadline, capped
                // capture, never a bare shell slurp.
                let (text, code) = va_harness::diagnostics::run_diagnose_command(r, cmd)
                    .map_err(|e| json!({"code": -32000, "message": e}))?;
                (text, va_harness::diagnostics::DiagnoseExit::Ran(code))
            };

            // ADR-336: a failing command or a stated error
            // diagnostic is an error result, never a clean
            // "no diagnostics" beside a discarded exit code.
            let outcome = DiagnosticPinpointer::diagnose_outcome(r, &output_text, exit);
            let feedback = PinnedDiagnostic::format_feedback(&outcome.pinned);
            let text = if !outcome.failed {
                if feedback.is_empty() {
                    "No compiler diagnostics found on code blocks.".to_string()
                } else {
                    feedback
                }
            } else if feedback.is_empty() {
                let stated = match exit {
                    va_harness::diagnostics::DiagnoseExit::Ran(Some(code)) => {
                        format!("diagnose command exited {code}")
                    }
                    va_harness::diagnostics::DiagnoseExit::Ran(None) => {
                        "diagnose command was killed at its deadline".to_string()
                    }
                    va_harness::diagnostics::DiagnoseExit::NotRun => {
                        "supplied output states error diagnostics".to_string()
                    }
                };
                format!(
                    "{stated}; {} error diagnostic(s), none pinned to a workspace block. Output:\n{}",
                    outcome.error_diagnostics,
                    va_harness::diagnostics::truncate_observation(
                        &output_text,
                        va_harness::diagnostics::OBSERVATION_MAX_BYTES,
                    )
                )
            } else if outcome.unpinned_error_diagnostics > 0 {
                // ADR-444: pinned feedback beside unpinned
                // errors is not the whole failure; state the
                // unpinned count and the bounded output.
                format!(
                    "{feedback}\n{} error diagnostic(s) pinned no workspace block. Output:\n{}",
                    outcome.unpinned_error_diagnostics,
                    va_harness::diagnostics::truncate_observation(
                        &output_text,
                        va_harness::diagnostics::OBSERVATION_MAX_BYTES,
                    )
                )
            } else {
                feedback
            };

            Ok(json!({
                "content": [{
                    "type": "text",
                    "text": text
                }],
                "isError": outcome.failed
            }))
        }
        "vibe_assembly_tournament_step" => {
            let r = workspace_root(root, start, name)?;
            let candidates_val = args
                .get("candidates")
                .and_then(|v| v.as_array())
                .ok_or_else(
                    || json!({"code": -32602, "message": "Missing required argument `candidates`"}),
                )?;

            // ADR-184: required fields are required. Defaulting
            // a missing id to "cand" manufactured duplicate ids,
            // and an unparseable target_hash became hash 0.
            let mut candidates = Vec::new();
            for c_val in candidates_val {
                let id = c_val
                    .get("id")
                    .and_then(|v| v.as_str())
                    .filter(|v| !v.trim().is_empty())
                    .ok_or_else(
                        || json!({"code": -32602, "message": "Candidate missing non-empty `id`"}),
                    )?
                    .to_string();
                let description = c_val
                    .get("description")
                    .and_then(|v| v.as_str())
                    .ok_or_else(
                        || json!({"code": -32602, "message": "Candidate missing `description`"}),
                    )?
                    .to_string();
                let patches_val = c_val.get("patches").and_then(|v| v.as_array()).ok_or_else(
                    || json!({"code": -32602, "message": "Candidate missing `patches` array"}),
                )?;

                let mut patches = Vec::new();
                for p_val in patches_val {
                    let file_str = p_val.get("file").and_then(|v| v.as_str()).ok_or_else(
                        || json!({"code": -32602, "message": "Patch missing `file`"}),
                    )?;
                    let target_str = p_val
                        .get("target_hash")
                        .and_then(|v| v.as_str())
                        .ok_or_else(
                            || json!({"code": -32602, "message": "Patch missing `target_hash`"}),
                        )?;
                    let replacement = p_val
                        .get("replacement")
                        .and_then(|v| v.as_str())
                        .ok_or_else(
                            || json!({"code": -32602, "message": "Patch missing `replacement`"}),
                        )?;

                    let file_path = PathBuf::from(file_str);
                    // ADR-214: only a confined, bounded,
                    // non-secret workspace source resolves a
                    // short hash; anything else stays
                    // unresolved instead of reading through a
                    // symlink escape or secret alias. The
                    // tournament re-validates before any write.
                    let content = va_harness::read_model_source(
                        r,
                        &file_path,
                        va_core::router::SOURCE_MAX_BYTES,
                    )
                    .unwrap_or_default();
                    let target_hash = parse_hash_val(target_str, &content).ok_or_else(|| {
                        json!({"code": -32602, "message": format!("Patch target_hash `{target_str}` does not resolve to one block in `{file_str}`")})
                    })?;
                    let op = PatchOp::new(target_hash, replacement);
                    patches.push((file_path, op));
                }

                let optional_u64 = |key: &str| -> Result<u64, Value> {
                    match c_val.get(key) {
                        None => Ok(0),
                        Some(v) => v.as_u64().ok_or_else(|| {
                            json!({"code": -32602, "message": format!("Candidate `{key}` must be a non-negative integer")})
                        }),
                    }
                };
                candidates.push(CandidatePatch {
                    id,
                    description,
                    patches,
                    cost_micros: optional_u64("cost_micros")?,
                    latency_ms: optional_u64("latency_ms")?,
                });
            }

            let mut session = load_mcp_session(r)?;

            let mut tournament = SpeculativeTournament::new(r);
            match args.get("verification_command") {
                None => {}
                Some(v) => {
                    let cmd = v.as_str().filter(|c| !c.trim().is_empty()).ok_or_else(|| {
                        json!({"code": -32602, "message": "`verification_command` must be a non-empty string"})
                    })?;
                    tournament = tournament.with_verification_command(cmd);
                }
            }

            let outcome = tournament.run(&mut session, &candidates).map_err(
                |e| json!({"code": -32000, "message": format!("Tournament failed: {e}")}),
            )?;

            persist_mcp_session(r, &session).map_err(|e| {
                json!({"code": -32000, "message": format!("step ran but the session could not be persisted: {e}")})
            })?;

            Ok(json!({
                "content": [{
                    "type": "text",
                    "text": serde_json::to_string_pretty(&outcome).unwrap_or_default()
                }],
                "isError": false
            }))
        }
        "vibe_assembly_propose_probe_compose" => {
            let r = workspace_root(root, start, name)?;
            let k =
                usize::try_from(args.get("k").and_then(|v| v.as_u64()).unwrap_or(0)).unwrap_or(1);
            // ADR-384: a stated empty verification command
            // refuses by name, the tournament_step shape; it
            // used to run the empty shell and record a passed
            // verification node on the fast path.
            if let Some(stated) = args.get("verification_command") {
                if stated.as_str().is_none_or(|c| c.trim().is_empty()) {
                    return Err(
                        json!({"code": -32602, "message": "`verification_command` must be a non-empty string; omit it for the default `cargo check`"}),
                    );
                }
            }
            let command = args
                .get("verification_command")
                .and_then(|v| v.as_str())
                .unwrap_or("cargo check")
                .to_string();

            let mut session = load_mcp_session(r)?;

            let mut verifier = va_harness::recursive::SandboxJudgeVerifier::new(r);
            let recursive = va_harness::recursive::RecursiveLoop::new(
                r,
                va_harness::recursive::RecursiveConfig { k },
            );
            let outcome = recursive.execute_step(&mut session, &mut verifier, &command, &[], None);
            persist_mcp_session(r, &session).map_err(|e| {
                json!({"code": -32000, "message": format!("step ran but the session could not be persisted: {e}")})
            })?;

            Ok(json!({
                "content": [{
                    "type": "text",
                    "text": serde_json::to_string_pretty(&json!({
                        "fast_path": outcome.fast_path,
                        "passed": outcome.passed,
                        "probes": outcome.probes,
                        "winner": outcome.winner.map(|w| format!("{w:?}")),
                        "merged_node": outcome.merged_node,
                        "lesson_recorded": outcome.lesson_recorded
                    })).unwrap_or_default()
                }],
                "isError": false
            }))
        }
        "vibe_assembly_query_experience" => {
            let r = workspace_root(root, start, name)?;
            let language = args.get("language").and_then(|v| v.as_str()).unwrap_or("");
            let domain = args.get("domain").and_then(|v| v.as_str()).unwrap_or("");
            // ADR-396: a query answer of count 0 beside an
            // unreadable or incoherent EXPERIENCE.md reads as
            // a clean store; refuse naming the file, matching
            // harness inspect.
            let store = va_harness::experience::ExperienceStore::load_checked(r)
                .map_err(|e| json!({"code": -32000, "message": e}))?;
            let lessons = store.lessons_for(language, domain);
            Ok(json!({
                "content": [{
                    "type": "text",
                    "text": serde_json::to_string_pretty(&json!({
                        "count": lessons.len(),
                        "lessons": lessons
                    })).unwrap_or_default()
                }],
                "isError": false
            }))
        }
        "vibe_assembly_computer_use_dry_run" => {
            let actions_value = args.get("actions").cloned().ok_or_else(
                || json!({"code": -32602, "message": "Missing required argument `actions`"}),
            )?;
            // ADR-185: strict shapes, same as the CLI plan parser —
            // unknown action/target fields refuse instead of
            // simulating a different batch, and `approved` must be
            // a boolean rather than silently reading as false.
            let actions = parse_actions_value(&actions_value).map_err(
                |e| json!({"code": -32602, "message": format!("Invalid `actions`: {e}")}),
            )?;
            let target: TargetContext = match args.get("target") {
                Some(t) => parse_target_value(t).map_err(
                    |e| json!({"code": -32602, "message": format!("Invalid `target`: {e}")}),
                )?,
                None => TargetContext::default(),
            };
            let approved = match args.get("approved") {
                None => false,
                Some(v) => v.as_bool().ok_or_else(
                    || json!({"code": -32602, "message": "`approved` must be a boolean"}),
                )?,
            };
            let mut policy = SafetyPolicy::default();
            if let Some(apps) = args.get("allowed_apps") {
                policy.allowed_apps = serde_json::from_value(apps.clone()).map_err(
                    |e| json!({"code": -32602, "message": format!("Invalid `allowed_apps`: {e}")}),
                )?;
            }
            let preflight = policy.preflight(&actions, &target);
            let aborted = std::sync::atomic::AtomicBool::new(false);
            let mut driver = DryRunDriver::new(target.clone());
            let result = ComputerUseRunner::new().run_batch(
                &mut driver,
                &policy,
                &actions,
                &target,
                approved,
                Some("mcp"),
                &aborted,
                &ScreenshotScale::uniform(1.0),
                &ScreenRect {
                    x: 0.0,
                    y: 0.0,
                    width: 1920.0,
                    height: 1080.0,
                },
            );
            let (verdict, executed, audit_entries, stopped_reason) = match &result {
                Ok(report) => {
                    let verdict = match report.stopped_reason.as_deref() {
                        Some("takeover_required") => PolicyDecision::RequireTakeover.as_str(),
                        Some("needs_approval") => PolicyDecision::NeedsApproval.as_str(),
                        _ => PolicyDecision::Allowed.as_str(),
                    };
                    (
                        verdict,
                        report.executed,
                        report.audit.len(),
                        report.stopped_reason.clone(),
                    )
                }
                Err(e) => (PolicyDecision::Denied.as_str(), 0, 0, Some(e.to_string())),
            };
            let mut reasons = preflight.reasons.clone();
            if approved {
                reasons.retain(|r| !r.contains("require approval"));
            }
            if result.is_err() {
                if let Some(reason) = &stopped_reason {
                    if !reasons.contains(reason) {
                        reasons.push(reason.clone());
                    }
                }
            }
            // The verdict is the simulation's answer, not a tool
            // error: denied/needs_approval/takeover_required and a
            // stopped-early batch all return as results with the
            // reason stated (the CLI maps the same shapes to a
            // nonzero exit for shell callers).
            let payload = json!({
                "verdict": verdict,
                "reasons": reasons,
                "executed": executed,
                "audit_entries": audit_entries,
                "audit": match &result {
                    Ok(report) => serde_json::to_value(&report.audit).unwrap_or(Value::Null),
                    Err(_) => json!([]),
                },
                "stopped_reason": stopped_reason,
                "dry_run": true
            });
            Ok(json!({
                "content": [{
                    "type": "text",
                    "text": serde_json::to_string_pretty(&payload).unwrap_or_default()
                }],
                "isError": false
            }))
        }
        "vibe_assembly_computer_use_live" => {
            let r = workspace_root(root, start, name)?;
            let actions_value = args.get("actions").cloned().ok_or_else(
                || json!({"code": -32602, "message": "Missing required argument `actions`"}),
            )?;
            let actions = parse_actions_value(&actions_value).map_err(
                |e| json!({"code": -32602, "message": format!("Invalid `actions`: {e}")}),
            )?;
            let target: TargetContext = match args.get("target") {
                Some(t) => parse_target_value(t).map_err(
                    |e| json!({"code": -32602, "message": format!("Invalid `target`: {e}")}),
                )?,
                None => {
                    return Err(
                        json!({"code": -32602, "message": "Missing required argument `target` (the claimed focused app/window; live input refuses without it)"}),
                    );
                }
            };
            let enable_live = match args.get("enable_live") {
                Some(v) => v.as_bool().ok_or_else(
                    || json!({"code": -32602, "message": "`enable_live` must be a boolean"}),
                )?,
                None => false,
            };
            let allowed_apps: Vec<String> = match args.get("allowed_apps") {
                Some(v) => serde_json::from_value(v.clone()).map_err(
                    |e| json!({"code": -32602, "message": format!("Invalid `allowed_apps`: {e}")}),
                )?,
                None => Vec::new(),
            };
            let allowed_domains: Vec<String> = match args.get("allowed_domains") {
                Some(v) => serde_json::from_value(v.clone()).map_err(
                    |e| json!({"code": -32602, "message": format!("Invalid `allowed_domains`: {e}")}),
                )?,
                None => Vec::new(),
            };
            let approver = args
                .get("approver")
                .and_then(|v| v.as_str())
                .unwrap_or("mcp")
                .to_string();
            // The verdict is the answer, not a tool error (same
            // contract as dry-run): a refused enable/allowlist is
            // a denied verdict with the exact fix, zero execution.
            let denied = |reason: String| {
                json!({
                    "verdict": "denied",
                    "reasons": [reason],
                    "executed": 0,
                    "verified": 0,
                    "audit_entries": 0,
                    "stopped_reason": "denied",
                    "in_takeover": false,
                    "dry_run": false
                })
            };
            let payload = if !enable_live || allowed_apps.is_empty() {
                denied(
                    "live computer-use is off by default; pass enable_live:true with a non-empty allowed_apps for this session, or use vibe_assembly_computer_use_dry_run"
                        .to_string(),
                )
            } else if allowed_apps.iter().any(|a| a.trim().is_empty())
                || allowed_domains.iter().any(|d| d.trim().is_empty())
            {
                // ADR-202: a blank entry is not an allowlist.
                // Refuse here, before any driver is constructed,
                // not after connecting to the display.
                denied(
                    "allowed_apps/allowed_domains must not contain blank entries; name each app/domain explicitly, or use vibe_assembly_computer_use_dry_run"
                        .to_string(),
                )
            } else {
                match live_driver() {
                    Err(e) => denied(e.to_string()),
                    Ok(mut driver) => {
                        let enable = LiveEnable {
                            enabled: true,
                            allowed_apps,
                            allowed_domains,
                            approver,
                            session_id: format!("mcp-{}", std::process::id()),
                            indicator_path: Some(r.join(".ai").join("computer_use_live.json")),
                            stop_file: Some(r.join(".ai").join("computer_use_stop")),
                            audit_path: Some(r.join(".ai").join("computer_use_audit.jsonl")),
                        };
                        let aborted = std::sync::atomic::AtomicBool::new(false);
                        match run_live_batch(&mut *driver, &enable, &target, &actions, &aborted) {
                            Ok(report) => json!({
                                "verdict": report.verdict,
                                "reasons": report.reasons,
                                "executed": report.batch.executed,
                                "verified": report.batch.verified_count,
                                "audit_entries": report.batch.audit.len(),
                                "audit": serde_json::to_value(&report.batch.audit).unwrap_or(Value::Null),
                                "stopped_reason": report.batch.stopped_reason,
                                "in_takeover": report.batch.in_takeover,
                                "actual_target": {
                                    "app_name": report.actual_target.app_name,
                                    "window_title": report.actual_target.window_title,
                                },
                                "bounds": {
                                    "width": report.bounds.width,
                                    "height": report.bounds.height,
                                },
                                "dry_run": false
                            }),
                            Err(e) => denied(e.to_string()),
                        }
                    }
                }
            };
            Ok(json!({
                "content": [{
                    "type": "text",
                    "text": serde_json::to_string_pretty(&payload).unwrap_or_default()
                }],
                "isError": false
            }))
        }
        // ADR-120: chat / sync / graph-health MCP surface. Every
        // handler reuses the harness store/bundle/graph code the
        // CLI and desktop already speak — no second implementation
        // of merge, denylist, checksum, or candidate rules.
        "vibe_assembly_chat_list" => {
            let r = workspace_root(root, start, name)?;
            let full = mcp_bool_arg(args, "full")?;
            if full && args.get("limit").is_some() {
                return Err(json!({
                    "code": -32602,
                    "message": "`full` and `limit` state opposite budgets for chat_list; drop `limit` for every conversation unbounded, or drop `full` for exactly that many rows"
                }));
            }
            let limit = mcp_bounded_count_arg(args, "limit", 50, 500)?;
            let list = list_conversations(r);
            let total = list.conversations.len();
            let take = if full { total } else { limit };
            let rows: Vec<Value> = list
                .conversations
                .iter()
                .take(take)
                .map(chat_summary_json)
                .collect();
            let doc = json!({
                "conversations": rows,
                "total": total,
                "shown": rows.len(),
                "omitted": total - rows.len(),
                // Corrupt files are reported, never dropped
                // (the CLI exits non-zero on the same list).
                "errors": list.errors,
            });
            // ADR-638: the default-limit document is bounded
            // to 8192 pretty-printed bytes; an explicit limit
            // or full:true is the caller's own budget
            // decision and returns exactly what it states.
            if full || args.get("limit").is_some() {
                Ok(tool_text(&doc))
            } else {
                Ok(tool_text(&bounded_chat_document(
                    doc,
                    "call vibe_assembly_chat_list with full:true for every conversation and error unbounded, or with an explicit limit for exactly that many rows",
                )))
            }
        }
        "vibe_assembly_chat_show" => {
            let r = workspace_root(root, start, name)?;
            let chat_id = args.get("chat_id").and_then(|v| v.as_str()).ok_or_else(
                || json!({"code": -32602, "message": "Missing required argument `chat_id`"}),
            )?;
            let full = mcp_bool_arg(args, "full")?;
            if full && args.get("tail").is_some() {
                return Err(json!({
                    "code": -32602,
                    "message": "`full` and `tail` state opposite budgets for chat_show; drop `tail` for the exact conversation unbounded, or drop `full` for exactly that many messages"
                }));
            }
            let tail = match args.get("tail") {
                None => None,
                Some(_) => Some(mcp_bounded_count_arg(args, "tail", 1, 1000)?),
            };
            let conversation = load_chat_for_tool(r, chat_id)?;
            let total = conversation.messages.len();
            let shown: &[ChatMessage] = match tail {
                Some(n) => &conversation.messages[total.saturating_sub(n)..],
                None => &conversation.messages,
            };
            let mut doc = chat_summary_json(&conversation);
            doc["messages"] = serde_json::to_value(shown).unwrap_or(Value::Null);
            doc["messages_total"] = json!(total);
            doc["messages_shown"] = json!(shown.len());
            // ADR-638: the default document is bounded to
            // 8192 pretty-printed bytes keeping the newest
            // messages; an explicit tail or full:true is the
            // caller's own budget decision, exact unbounded.
            if full || tail.is_some() {
                Ok(tool_text(&doc))
            } else {
                Ok(tool_text(&bounded_chat_document(
                    doc,
                    &format!(
                        "call vibe_assembly_chat_show with chat_id {chat_id} and full:true for the exact conversation unbounded, or with an explicit tail for exactly that many newest messages"
                    ),
                )))
            }
        }
        "vibe_assembly_chat_ask" => {
            let r = workspace_root(root, start, name)?;
            let question = args
                .get("question")
                .and_then(|v| v.as_str())
                .map(str::trim)
                .filter(|q| !q.is_empty())
                .ok_or_else(|| {
                    json!({"code": -32602, "message": "Missing required argument `question` (non-empty)"})
                })?
                .to_string();
            let offline_mock = mcp_bool_arg(args, "offline_mock")?;
            // ADR-353: refuse a stated credential the offline
            // mock would discard (or an empty one) before any
            // conversation is created or appended to.
            let router_auth = mcp_router_auth(args, offline_mock)?;
            let max_tokens = mcp_max_tokens(args)?;
            if let Some(n) = max_tokens {
                if n == 0 || n > 131_072 {
                    return Err(
                        json!({"code": -32602, "message": "max_tokens must be an integer in 1..=131072"}),
                    );
                }
            }
            let call_timeout_ms = mcp_call_timeout_ms(args)?;
            if let Some(n) = call_timeout_ms {
                if !(10_000..=600_000).contains(&n) {
                    return Err(
                        json!({"code": -32602, "message": "call_timeout_ms must be an integer in 10000..=600000"}),
                    );
                }
            }
            // The role map decides the chat model, exactly as a
            // chat-mode run resolves it. A corrupt map or an
            // external chat role refuses before anything is
            // appended — chat_ask never guesses a model.
            let roles = load_agent_roles(r).map_err(|e| {
                structured_error(
                    "invalid_role_map",
                    e,
                    Some("fix .ai/agent_roles.json, or inspect it with vibe_assembly_agent_roles"),
                )
            })?;
            if let Some(entry) = roles.as_ref().and_then(|roles| roles.roles.get("chat")) {
                if entry.is_external() {
                    return Err(structured_error(
                        "external_chat_role",
                        "the chat role is external — the caller does this role itself, so chat_ask has no model to ask".to_string(),
                        Some("map the chat role to a model with vibe_assembly_agent_roles, or answer in the caller"),
                    ));
                }
            }
            // Continue an existing thread or start a new one. An
            // unknown/corrupt id refuses here, before any model
            // call or append.
            let mut conversation = match args.get("chat_id") {
                None => {
                    let conversation = Conversation::new(
                        new_conversation_id(&question),
                        title_from_text(&question),
                        None,
                    );
                    create_conversation(r, &conversation)
                        .map_err(|e| structured_error("chat_store", e, None))?;
                    conversation
                }
                Some(v) => {
                    let chat_id = v.as_str().ok_or_else(
                        || json!({"code": -32602, "message": "`chat_id` must be a string"}),
                    )?;
                    load_chat_for_tool(r, chat_id)?
                }
            };
            // Seed the session from the thread, like CLI
            // `chat --continue`: prior turns are context, system
            // notices are not.
            let mut session = Session::new();
            for message in &conversation.messages {
                match message.role {
                    ChatRole::User => {
                        session.push(NodeKind::Prompt {
                            role: "user".to_string(),
                            text: message.text.clone(),
                        });
                    }
                    ChatRole::Assistant => {
                        session.push(NodeKind::Thought {
                            text: message.text.clone(),
                        });
                    }
                    ChatRole::System => {}
                }
            }
            let _ = session.commit();
            let user_message = ChatMessage::new(ChatRole::User, question.clone());
            append_message(r, &conversation.id, &user_message)
                .map_err(|e| structured_error("chat_store", e, None))?;
            conversation.messages.push(user_message);

            let mut config = LivePlannerConfig::default_for(r);
            config.mode = ExecutionMode::Chat;
            config.language = LanguageLens::Auto;
            config.offline_mock = offline_mock;
            config.auth = router_auth.unwrap_or_else(|| RouterAuth::discover(Some(r)));
            config.max_tokens = max_tokens;
            config.call_timeout_ms = call_timeout_ms;
            if let Some(roles) = &roles {
                config.max_cost_micros = roles.limits.max_cost_micros;
                for (role, entry) in &roles.roles {
                    if let Some(cap) = roles.role_cap(role) {
                        config.role_cost_caps.insert(role.clone(), cap);
                    }
                    config.role_models.insert(role.clone(), entry.model.clone());
                    if !entry.fallbacks.is_empty() {
                        config
                            .role_fallbacks
                            .insert(role.clone(), entry.fallbacks.clone());
                    }
                    if entry.effort != ReasoningEffort::Auto {
                        config.role_effort.insert(role.clone(), entry.effort);
                    }
                    if let Some(n) = roles.role_max_tokens(role) {
                        config.role_max_tokens.insert(role.clone(), n);
                    }
                    if let Some(n) = roles.role_call_timeout_ms(role) {
                        config.role_call_timeout_ms.insert(role.clone(), n);
                    }
                }
                // ADR-113: a `local:` chat target routes only to
                // the accepted endpoint; without one the planner
                // fails closed before any wire attempt.
                let chat_is_local = roles
                    .roles
                    .get("chat")
                    .is_some_and(|entry| entry.local_model_id().is_some());
                if chat_is_local {
                    config.local_endpoint =
                        accepted_local_node(r, 400).map(|node| (node.host, node.port));
                }
            }
            let mut planner = LiveRouterPlanner::with_config(config);
            planner.begin_task();
            session.push(NodeKind::Prompt {
                role: "user".to_string(),
                text: question.clone(),
            });
            let _ = session.commit();
            match planner.ask(&question, &session) {
                Ok(answer) => {
                    let cleaned = strip_think_blocks(&answer);
                    let call = planner.last_model_call.clone();
                    let reply = ChatMessage::new(ChatRole::Assistant, cleaned.clone())
                        .with_call(call.clone());
                    append_message(r, &conversation.id, &reply)
                        .map_err(|e| structured_error("chat_store", e, None))?;
                    Ok(tool_text(&json!({
                        "chat_id": conversation.id,
                        "title": conversation.display_title(),
                        "answer": cleaned,
                        // Null when no wire call produced the reply
                        // (offline mock): unknown, never invented.
                        "call": call.as_ref().map(chat_call_json),
                        "read_only": true,
                        "note": "chat is read-only: the only write was the conversation file under .ai/chats/",
                    })))
                }
                Err(e) => {
                    // CLI parity: the failure is a system notice
                    // in the thread, not a silent gap.
                    let notice =
                        ChatMessage::new(ChatRole::System, format!("Read-only query failed: {e}"))
                            .with_call(planner.last_model_call.clone());
                    // State only what actually persisted
                    // (ADR-182): the notice append used to be
                    // swallowed while the error claimed it was
                    // in the thread.
                    let persisted = match append_message(r, &conversation.id, &notice) {
                        Ok(()) => format!(
                            "question and failure notice persisted in conversation {}",
                            conversation.id
                        ),
                        Err(append_error) => format!(
                            "question persisted in conversation {}; the failure notice \
                             could not be appended: {append_error}",
                            conversation.id
                        ),
                    };
                    Err(structured_error(
                        "chat_failed",
                        format!("{e} ({persisted})"),
                        Some("check the Router with vibe_assembly_agent_doctor, then ask again in the same conversation"),
                    ))
                }
            }
        }
        "vibe_assembly_sync_export" => {
            let r = workspace_root(root, start, name)?;
            let path_arg = args.get("path").and_then(|v| v.as_str()).ok_or_else(
                || json!({"code": -32602, "message": "Missing required argument `path`"}),
            )?;
            let include_contents = mcp_bool_arg(args, "include_contents")?;
            let force = mcp_bool_arg(args, "force")?;
            // Export never writes into `.ai/` (checked on the
            // canonical spelling inside the resolver, ADR-214):
            // that tree is the workspace's own agent state.
            let path = resolve_bundle_write_path(path_arg, r)?;
            if path.exists() && !force {
                return Err(sync_error_json(&SyncError {
                    kind: "io".to_string(),
                    message: format!(
                        "bundle file {} already exists; pass force: true to overwrite it",
                        path.display()
                    ),
                }));
            }
            let (bundle, report) = export_bundle(
                r,
                &ExportOptions {
                    include_contents,
                    exported_at_ms: None,
                    exclude_path: Some(path.clone()),
                },
            )
            .map_err(|e| sync_error_json(&e))?;
            write_bundle_file(&path, &bundle).map_err(|e| sync_error_json(&e))?;
            let mut doc = serde_json::to_value(&report).unwrap_or(Value::Null);
            doc["bundle_path"] = json!(path.display().to_string());
            doc["beta"] = json!(true);
            Ok(tool_text(&doc))
        }
        "vibe_assembly_sync_inspect" => {
            let r = workspace_root(root, start, name)?;
            let path_arg = args.get("path").and_then(|v| v.as_str()).ok_or_else(
                || json!({"code": -32602, "message": "Missing required argument `path`"}),
            )?;
            let path = resolve_bundle_read_path(path_arg, r)?;
            let text = read_bundle_for_tool(&path)?;
            let report = inspect_bundle(&text).map_err(|e| sync_error_json(&e))?;
            let mut doc = serde_json::to_value(&report).unwrap_or(Value::Null);
            doc["bundle_path"] = json!(path.display().to_string());
            doc["beta"] = json!(true);
            Ok(tool_text(&doc))
        }
        "vibe_assembly_sync_import" => {
            let r = workspace_root(root, start, name)?;
            // Confirmation gate first, before the bundle is even
            // read: import is the one sync tool that writes, so
            // an unconfirmed call changes nothing and learns
            // nothing. A non-boolean confirm is a type error; a
            // missing/false one is the structured refusal.
            match args.get("confirm") {
                Some(v) if v.as_bool() == Some(true) => {}
                Some(v) if v.as_bool().is_none() => {
                    return Err(json!({"code": -32602, "message": "`confirm` must be a boolean"}));
                }
                _ => {
                    return Err(structured_error(
                        "confirmation_required",
                        "sync import requires explicit confirmation: pass \"confirm\": true to import (nothing was read or written)".to_string(),
                        Some("inspect the bundle first with vibe_assembly_sync_inspect, then re-call with confirm: true"),
                    ));
                }
            }
            let path_arg = args.get("path").and_then(|v| v.as_str()).ok_or_else(
                || json!({"code": -32602, "message": "Missing required argument `path`"}),
            )?;
            let apply_contents = mcp_bool_arg(args, "apply_contents")?;
            let path = resolve_bundle_read_path(path_arg, r)?;
            let text = read_bundle_for_tool(&path)?;
            let report = import_bundle(r, &text, &ImportOptions { apply_contents })
                .map_err(|e| sync_error_json(&e))?;
            let mut doc = serde_json::to_value(&report).unwrap_or(Value::Null);
            doc["bundle_path"] = json!(path.display().to_string());
            doc["beta"] = json!(true);
            Ok(tool_text(&doc))
        }
        "vibe_assembly_graph_health" => {
            let full = match args.get("full") {
                None => false,
                Some(v) => v.as_bool().ok_or_else(|| {
                    json!({"code": -32602, "message": "`full` must be a boolean (default false: the bounded health document, ADR-641)"})
                })?,
            };
            let stated_cycles = args.get("max_cycles").is_some();
            let stated_candidates = args.get("max_candidates").is_some();
            if full && (stated_cycles || stated_candidates) {
                // ADR-641: full states every row; a stated max
                // count beside it would be ignored or would
                // silently win, so the pair refuses by name.
                return Err(
                    json!({"code": -32602, "message": "`full` returns every cycle and candidate and cannot bind beside a stated `max_cycles`/`max_candidates`; drop the count for the exact document, or drop `full` for exactly that many"}),
                );
            }
            let r = workspace_root(root, start, name)?;
            let max_cycles = mcp_bounded_count_arg(args, "max_cycles", 20, 200)?;
            let max_candidates = mcp_bounded_count_arg(args, "max_candidates", 50, 500)?;
            let repomap = RepoMap::scan(r);
            // Text edges only, like CLI `graph` without
            // --resolved: no rust-analyzer probe is spawned from
            // an MCP call, and the report says so.
            let graph = repomap.graph(&[]);
            let cycles_total = graph.cycles.len();
            let candidates_total = graph.dead_candidates.len();
            let ambiguous_inbound_total: usize = graph
                .dead_candidates
                .iter()
                .map(|candidate| candidate.ambiguous_inbound)
                .sum();
            let health_doc = |cycles_shown: usize, candidates_shown: usize| {
                let cycles: Vec<Value> = graph
                    .cycles
                    .iter()
                    .take(cycles_shown)
                    .map(|cycle| json!(cycle))
                    .collect();
                let candidates: Vec<Value> = graph
                    .dead_candidates
                    .iter()
                    .take(candidates_shown)
                    .map(|candidate| {
                        json!({
                            "name": candidate.name,
                            "file": candidate.file,
                            "kind": candidate.kind,
                            "ambiguous_inbound": candidate.ambiguous_inbound,
                        })
                    })
                    .collect();
                json!({
                    "files": repomap.total_files(),
                    "symbols": repomap.total_symbols(),
                    "ambiguous_edges": graph.ambiguous_edges,
                    "edges": "text edges only; SCIP-resolved edges not consulted",
                    "stale_reason": graph.stale_reason,
                    "cycles": {
                        "total": cycles_total,
                        "shown": cycles.len(),
                        "omitted": cycles_total - cycles.len(),
                        "basis": "strongly connected file sets over exact/resolved import edges only",
                        "items": cycles,
                    },
                    "dead_code_candidates": {
                        "total": candidates_total,
                        "shown": candidates.len(),
                        "omitted": candidates_total - candidates.len(),
                        "ambiguous_inbound_total": ambiguous_inbound_total,
                        "note": "candidates only — never claimed dead; macros, reflection, FFI, trait dispatch, and external callers are invisible to text edges, and ambiguous inbound targets are counted, not claimed",
                        "items": candidates,
                    },
                })
            };
            if full {
                // The exact unbounded health document: every
                // cycle and candidate, no omission accounting.
                return Ok(tool_text(&health_doc(cycles_total, candidates_total)));
            }
            if stated_cycles || stated_candidates {
                // A stated count is the caller's own budget
                // decision and binds exactly, as before.
                return Ok(tool_text(&health_doc(max_cycles, max_candidates)));
            }
            // ADR-641: the default health document fits 8192
            // pretty-printed bytes. Its row counts were
            // already bounded (20 cycles / 50 candidates) but
            // its bytes were not (9,297 text bytes on this
            // repo). Candidate detail is shed first, then
            // cycle detail, as deterministic prefixes; totals
            // and identity are never shed, every omission is
            // counted, and full:true is named. A document
            // already inside the budget is unchanged.
            let pretty_len = |value: &Value| {
                serde_json::to_string_pretty(value).map_or(usize::MAX, |text| text.len())
            };
            let mut doc = health_doc(max_cycles, max_candidates);
            if pretty_len(&doc) <= va_harness::repomap::GRAPH_DOCUMENT_MAX_BYTES {
                return Ok(tool_text(&doc));
            }
            let full_bytes = pretty_len(&health_doc(cycles_total, candidates_total));
            let bounded_doc = |cycles_shown: usize,
                               candidates_shown: usize,
                               stale_reason: Option<&str>| {
                let mut doc = health_doc(cycles_shown, candidates_shown);
                if let Some(reason) = stale_reason {
                    doc["stale_reason"] = json!(reason);
                }
                doc["document_budget_bytes"] = json!(va_harness::repomap::GRAPH_DOCUMENT_MAX_BYTES);
                doc["document_full_bytes"] = json!(full_bytes);
                doc["document_full"] = json!("vibe_assembly_graph_health with full:true");
                doc["document_omitted"] = json!({
                    "cycles": { "dropped": cycles_total, "unit": "items" },
                    "dead_code_candidates": { "dropped": candidates_total, "unit": "items" },
                });
                doc
            };
            // A stale reason alone past the budget keeps its
            // prefix; the shed bytes join the omission count.
            let stale_full = graph.stale_reason.as_deref();
            let mut stale_keep = stale_full.map_or(0, str::len);
            let stale_prefix = |keep: usize| {
                stale_full.map(|text| {
                    let mut end = keep.min(text.len());
                    while end > 0 && !text.is_char_boundary(end) {
                        end -= 1;
                    }
                    &text[..end]
                })
            };
            while stale_keep > 0
                && pretty_len(&bounded_doc(0, 0, stale_prefix(stale_keep)))
                    > va_harness::repomap::GRAPH_DOCUMENT_MAX_BYTES
            {
                stale_keep /= 2;
            }
            let stale_shown = stale_prefix(stale_keep);
            let stale_dropped =
                stale_full.map_or(0, |text| text.len() - stale_shown.map_or(0, str::len));
            // Candidate detail is shed first: the longest
            // cycle prefix that fits is kept first, then the
            // longest candidate prefix beside it.
            let (mut lo, mut hi) = (0usize, max_cycles.min(cycles_total));
            while lo < hi {
                let mid = (lo + hi).div_ceil(2);
                if pretty_len(&bounded_doc(mid, 0, stale_shown))
                    <= va_harness::repomap::GRAPH_DOCUMENT_MAX_BYTES
                {
                    lo = mid;
                } else {
                    hi = mid - 1;
                }
            }
            let cycles_shown = lo;
            let (mut lo, mut hi) = (0usize, max_candidates.min(candidates_total));
            while lo < hi {
                let mid = (lo + hi).div_ceil(2);
                if pretty_len(&bounded_doc(cycles_shown, mid, stale_shown))
                    <= va_harness::repomap::GRAPH_DOCUMENT_MAX_BYTES
                {
                    lo = mid;
                } else {
                    hi = mid - 1;
                }
            }
            let candidates_shown = lo;
            doc = bounded_doc(cycles_shown, candidates_shown, stale_shown);
            doc["document_omitted"]["cycles"]["dropped"] = json!(cycles_total - cycles_shown);
            doc["document_omitted"]["dead_code_candidates"]["dropped"] =
                json!(candidates_total - candidates_shown);
            if stale_dropped > 0 {
                doc["document_omitted"]["stale_reason"] =
                    json!({ "dropped": stale_dropped, "unit": "bytes" });
            }
            Ok(tool_text(&doc))
        }
        "vibe_assembly_explore" => {
            let r = workspace_root(root, start, name)?;
            let budget_bytes = mcp_orient_usize(args, "budget_bytes", None)?.ok_or_else(|| {
                json!({"code": -32602, "message": "Missing required argument `budget_bytes` (explicit byte budget, 256..=65536)"})
            })?;
            let repomap = RepoMap::scan(r);
            let doc = repomap
                .explore(budget_bytes)
                .map_err(|message| json!({"code": -32602, "message": message}))?;
            Ok(tool_text(
                &serde_json::to_value(&doc).unwrap_or(Value::Null),
            ))
        }
        "vibe_assembly_orient" => {
            let r = workspace_root(root, start, name)?;
            let query = args
                .get("query")
                .and_then(|v| v.as_str())
                .ok_or_else(|| {
                    json!({"code": -32602, "message": "Missing required argument `query` (the task or question to orient on)"})
                })?
                .to_string();
            let budget_bytes = mcp_orient_usize(args, "budget_bytes", None)?.ok_or_else(|| {
                json!({"code": -32602, "message": "Missing required argument `budget_bytes` (explicit total byte budget, 256..=1048576)"})
            })?;
            let request = OrientRequest {
                query,
                budget_bytes,
                step_bytes: mcp_orient_usize(args, "step_bytes", None)?,
                step: mcp_orient_usize(args, "step", Some(0))?.unwrap_or(0),
                spent_bytes: mcp_orient_usize(args, "spent_bytes", Some(0))?.unwrap_or(0),
                seen_ids: mcp_orient_string_list(args, "seen_ids")?,
                seen_files: mcp_orient_string_list(args, "seen_files")?
                    .into_iter()
                    .map(PathBuf::from)
                    .collect(),
            };
            let repomap = RepoMap::scan(r);
            let doc = repomap
                .orient(&request)
                .map_err(|message| json!({"code": -32602, "message": message}))?;
            Ok(tool_text(
                &serde_json::to_value(&doc).unwrap_or(Value::Null),
            ))
        }
        "vibe_assembly_prior_art" => {
            let r = workspace_root(root, start, name)?;
            let query = args
                .get("query")
                .and_then(|v| v.as_str())
                .ok_or_else(|| {
                    json!({"code": -32602, "message": "Missing required argument `query` (the idea or wave to check for precedent)"})
                })?
                .to_string();
            // ADR-465: a stated query that cannot bind is
            // invalid_params (fix_arguments) before the
            // archive is read; archive state failures are a
            // tool error (inspect), never invalid_params.
            va_harness::prior_art::validate_prior_art_query(&query)
                .map_err(|message| json!({"code": -32602, "message": message}))?;
            let doc = va_harness::prior_art::prior_art(r, &query)
                .map_err(|message| json!({"code": -32000, "message": message}))?;
            Ok(tool_text(
                &serde_json::to_value(&doc).unwrap_or(Value::Null),
            ))
        }
        "vibe_assembly_record_incident" => {
            let r = workspace_root(root, start, name)?;
            let field = |key: &str| -> Result<String, Value> {
                args.get(key)
                    .and_then(|v| v.as_str())
                    .map(|v| v.to_string())
                    .ok_or_else(|| {
                        json!({"code": -32602, "message": format!("Missing required argument `{key}`")})
                    })
            };
            let entry = va_harness::incident::IncidentEntry {
                date: va_harness::incident::today(),
                signature: field("signature")?,
                symptom: field("symptom")?,
                root_cause: field("root_cause")?,
                verified_fix: field("verified_fix")?,
                regression_guard: field("regression_guard")?,
            };
            // ADR-465: a stated field that cannot bind is
            // invalid_params (fix_arguments) before the store
            // is read; store state failures are a tool error
            // (inspect), never invalid_params.
            va_harness::incident::validate_incident_shape(&entry)
                .map_err(|message| json!({"code": -32602, "message": message}))?;
            let recorded = va_harness::incident::record_incident(r, entry)
                .map_err(|message| json!({"code": -32000, "message": message}))?;
            let total = va_harness::incident::load_incidents(r)
                .map(|entries| entries.len())
                .unwrap_or(0);
            let doc = va_harness::incident::IncidentDoc {
                status: "recorded".to_string(),
                total,
                entries: vec![recorded],
                next_action: "search_prior_art".to_string(),
                next_action_detail: "the incident is searchable through vibe_assembly_prior_art now; the next matching symptom names this fix and guard instead of debugging twice".to_string(),
            };
            Ok(tool_text(
                &serde_json::to_value(&doc).unwrap_or(Value::Null),
            ))
        }
        unknown => Err(unknown_tool_error(unknown, visibility)),
    }
}

/// Resolve a full or 4-hex short hash. A short hash matching more than one
/// block is ambiguous and rejected - never silently resolved to the first.
fn parse_hash_val(text: &str, source: &str) -> Option<u64> {
    let t = text.trim().trim_start_matches('#');
    if t.len() <= 4 && !t.is_empty() {
        let blocks = segment_blocks(source);
        let matches: Vec<u64> = blocks
            .iter()
            .filter(|b| short_hash(b.hash).eq_ignore_ascii_case(t))
            .map(|b| b.hash)
            .collect();
        match matches.len() {
            1 => return Some(matches[0]),
            n if n > 1 => return None,
            _ => {}
        }
        return u64::from_str_radix(t, 16).ok().map(|h| h << 48);
    }
    u64::from_str_radix(t, 16).ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    // Tests share one process and one environment: a run raises
    // `VIBE_ASSEMBLY_DEPTH` while it executes, so every test that runs
    // a task takes this lock for its whole duration — otherwise a mock
    // run executing while another run holds the raised depth would be
    // refused spuriously as "nested". (Same guard as va-harness; shared
    // via the crate root so the commands tests use the same lock.)
    use crate::TEST_RUN_GUARD as RUN_GUARD;

    /// ADR-453: a bare `vibe-assembly-agent`, `agent mcp`, or
    /// `vibe-assembly mcp` in a terminal waited silently for
    /// JSON-RPC frames a human cannot type, with no banner and
    /// no exit, so the stranger first-touch probe hung on a
    /// guess. A terminal stdin refuses by name; a piped stdin
    /// (the MCP client launch) serves as before.
    #[test]
    fn mcp_server_refuses_a_terminal_stdin_instead_of_hanging_silently() {
        let refusal = mcp_terminal_refusal(true).expect("terminal stdin refuses");
        assert!(refusal.contains("terminal"), "{refusal}");
        assert!(refusal.contains("JSON-RPC"), "{refusal}");
        assert!(refusal.contains("up --json"), "{refusal}");
        assert!(refusal.contains("--help"), "{refusal}");
        assert!(mcp_terminal_refusal(false).is_none());
    }

    /// ADR-219: an oversize frame and a non-UTF-8 frame each
    /// earn one error response with a null id, neither kills
    /// the server nor swallows the next frame, and a frame
    /// exactly at the cap is still served.
    #[test]
    fn mcp_stdio_framing_is_bounded_and_survives_bad_frames() {
        let bare = mcp_bare_root("framing");
        let ping = |id: u64| format!("{{\"jsonrpc\":\"2.0\",\"id\":{id},\"method\":\"nope\"}}");
        // Cap fits a ping frame plus its CRLF carriage return
        // exactly, so the CRLF frame below sits on the cap.
        let cap = ping(1).len() + 1;
        let mut input: Vec<u8> = Vec::new();
        input.extend_from_slice(ping(1).as_bytes());
        input.push(b'\n');
        // Oversize: drained, not accumulated, next frame clean.
        input.extend_from_slice(&vec![b'x'; cap * 4]);
        input.push(b'\n');
        // Invalid UTF-8: one parse error, server lives.
        input.extend_from_slice(&[0xff, 0xfe, b'\n']);
        // Blank lines stay silent; CRLF still parses.
        input.extend_from_slice(b"\r\n");
        input.extend_from_slice(ping(2).as_bytes());
        input.extend_from_slice(b"\r\n");
        // Partial final frame at EOF is still served.
        input.extend_from_slice(ping(3).as_bytes());

        let mut reader = std::io::Cursor::new(input);
        let mut out: Vec<u8> = Vec::new();
        serve_mcp_frames(&mut reader, &mut out, &bare, cap, &ToolVisibility::All).unwrap();
        let text = String::from_utf8(out).unwrap();
        let responses: Vec<Value> = text
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();
        assert_eq!(responses.len(), 5, "responses: {text}");
        assert_eq!(responses[0]["id"], 1);
        assert_eq!(responses[0]["error"]["code"], -32601);
        assert_eq!(responses[1]["id"], Value::Null);
        assert_eq!(responses[1]["error"]["code"], -32600);
        assert!(
            responses[1]["error"]["message"]
                .as_str()
                .unwrap()
                .contains("cap"),
            "oversize error names the cap: {text}"
        );
        assert_eq!(responses[2]["id"], Value::Null);
        assert_eq!(responses[2]["error"]["code"], -32700);
        assert_eq!(responses[3]["id"], 2);
        assert_eq!(responses[4]["id"], 3);
        let _ = std::fs::remove_dir_all(&bare);
    }

    #[test]
    fn test_mcp_initialize() {
        let req = json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {}
        })
        .to_string();

        let bare = mcp_bare_root("initialize");
        let resp_str = handle_mcp_request(&req, &bare).expect("must produce response");
        let resp: Value = serde_json::from_str(&resp_str).unwrap();
        assert_eq!(resp["id"], 1);
        assert_eq!(resp["result"]["serverInfo"]["name"], "vibe-assembly");
        assert_eq!(
            resp["result"]["serverInfo"]["version"],
            env!("CARGO_PKG_VERSION")
        );
    }

    /// Duplicate keys in an MCP request must fail closed, never
    /// last-wins: a repeated `method`, `id`, tool `name`, or
    /// argument silently swapped what the caller asked for.
    #[test]
    fn mcp_duplicate_request_keys_fail_closed_never_last_wins() {
        let bare = mcp_bare_root("dup-keys");
        let cases = [
            // Repeated method: second copy must not win.
            r#"{"jsonrpc":"2.0","id":1,"method":"initialize","method":"tools/list"}"#,
            // Escaped spelling duplicates the plain key.
            r#"{"jsonrpc":"2.0","id":1,"method":"initialize","meth\u006fd":"tools/list"}"#,
            // Repeated id misroutes the response.
            r#"{"jsonrpc":"2.0","id":1,"id":2,"method":"initialize"}"#,
            // Repeated tool name swaps the tool that runs.
            r#"{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"vibe_assembly_tool_detail","name":"nope","arguments":{"tools":["vibe_assembly_tool_detail"]}}}"#,
            // Repeated argument drops the first value sent.
            r#"{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"vibe_assembly_tool_detail","arguments":{"tools":["vibe_assembly_tool_detail"],"tools":["nope"]}}}"#,
            // A duplicate-key notification earns a parse error,
            // not silence.
            r#"{"jsonrpc":"2.0","method":"notifications/initialized","method":"tools/list"}"#,
        ];
        for raw in cases {
            let resp_str = handle_mcp_request(raw, &bare)
                .unwrap_or_else(|| panic!("duplicate keys must answer: {raw}"));
            let resp: Value = serde_json::from_str(&resp_str).unwrap();
            assert_eq!(resp["id"], Value::Null, "case {raw}: {resp_str}");
            assert_eq!(resp["error"]["code"], -32700, "case {raw}: {resp_str}");
            assert!(
                resp["error"]["message"]
                    .as_str()
                    .unwrap()
                    .contains("duplicate"),
                "case {raw}: {resp_str}"
            );
        }
        // Key-shaped text inside a string value is content, not
        // a key: this reaches the tool and fails there instead.
        let raw = r#"{"jsonrpc":"2.0","id":7,"method":"tools/call","params":{"name":"vibe_assembly_tool_detail","arguments":{"tools":["{\"a\":1,\"a\":2}"]}}}"#;
        let resp: Value = serde_json::from_str(&handle_mcp_request(raw, &bare).unwrap()).unwrap();
        assert_eq!(resp["id"], 7);
        assert_ne!(resp["error"]["code"], -32700, "{resp}");
        let _ = std::fs::remove_dir_all(&bare);
    }

    /// ADR-310: the request envelope must state one coherent
    /// JSON-RPC 2.0 / MCP request. A frame stating another
    /// version, an id no response can be routed by, response
    /// fields beside a method, or a notification method with
    /// an id used to execute anyway (or hang the caller in
    /// silence), and a typo'd `argument` params key ran the
    /// tool with no arguments at all.
    #[test]
    fn mcp_request_envelope_incoherence_fails_closed() {
        let bare = mcp_bare_root("envelope");
        let invalid = [
            // Another protocol version, stated plainly.
            r#"{"jsonrpc":"1.0","id":1,"method":"tools/list"}"#,
            r#"{"jsonrpc":"","id":1,"method":"tools/list"}"#,
            r#"{"jsonrpc":2,"id":1,"method":"tools/list"}"#,
            // Missing envelope fields are an invalid request,
            // not a parse error: the JSON parsed fine.
            r#"{"id":1,"method":"tools/list"}"#,
            r#"{"jsonrpc":"2.0","id":1}"#,
            r#"{"jsonrpc":"2.0","id":1,"method":42}"#,
            // Valid JSON that is not a request object (batch
            // arrays included: MCP has no batching).
            r#"[{"jsonrpc":"2.0","id":1,"method":"tools/list"}]"#,
            r#""tools/list""#,
            r#"42"#,
            // Response fields / unknown fields beside a method.
            r#"{"jsonrpc":"2.0","id":1,"method":"tools/list","result":{}}"#,
            r#"{"jsonrpc":"2.0","id":1,"method":"tools/list","error":{"code":1}}"#,
            r#"{"jsonrpc":"2.0","id":1,"method":"tools/list","foo":1}"#,
            // An id no response can be routed by; the null-id
            // tool call must not execute unobservably.
            r#"{"jsonrpc":"2.0","id":null,"method":"tools/call","params":{"name":"vibe_assembly_tool_detail","arguments":{"tool":"vibe_assembly_tool_detail"}}}"#,
            r#"{"jsonrpc":"2.0","id":true,"method":"tools/list"}"#,
            r#"{"jsonrpc":"2.0","id":1.5,"method":"tools/list"}"#,
            r#"{"jsonrpc":"2.0","id":[1],"method":"tools/list"}"#,
            r#"{"jsonrpc":"2.0","id":{"x":1},"method":"tools/list"}"#,
            // A notification method carrying an id: answer the
            // refusal instead of hanging the caller in silence.
            r#"{"jsonrpc":"2.0","id":9,"method":"notifications/initialized"}"#,
            r#"{"jsonrpc":"2.0","id":9,"method":"notifications/cancelled","params":{"requestId":1}}"#,
        ];
        for raw in invalid {
            let resp_str = handle_mcp_request(raw, &bare)
                .unwrap_or_else(|| panic!("incoherent envelope must answer: {raw}"));
            let resp: Value = serde_json::from_str(&resp_str).unwrap();
            assert_eq!(resp["error"]["code"], -32600, "case {raw}: {resp_str}");
            assert!(resp.get("result").is_none(), "case {raw}: {resp_str}");
        }
        // tools/call params must state the tool: a missing or
        // mistyped name, non-object params, or a typo'd params
        // key refuses naming the field, never runs with
        // defaulted emptiness.
        let bad_params = [
            r#"{"jsonrpc":"2.0","id":1,"method":"tools/call"}"#,
            r#"{"jsonrpc":"2.0","id":1,"method":"tools/call","params":null}"#,
            r#"{"jsonrpc":"2.0","id":1,"method":"tools/call","params":[]}"#,
            r#"{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"arguments":{}}}"#,
            r#"{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":42,"arguments":{}}}"#,
            r#"{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"","arguments":{}}}"#,
            r#"{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"vibe_assembly_tool_detail","argument":{"tool":"vibe_assembly_tool_detail"}}}"#,
        ];
        for raw in bad_params {
            let resp_str = handle_mcp_request(raw, &bare)
                .unwrap_or_else(|| panic!("bad params must answer: {raw}"));
            let resp: Value = serde_json::from_str(&resp_str).unwrap();
            assert_eq!(resp["error"]["code"], -32602, "case {raw}: {resp_str}");
            assert_eq!(resp["id"], 1, "case {raw}: {resp_str}");
        }
        // Survivors: string and integer ids (zero and negative
        // included) route and echo; _meta rides params as the
        // MCP extension point; a bare notification stays
        // silent; ping answers as the standard MCP request.
        for raw in [
            r#"{"jsonrpc":"2.0","id":"abc-1","method":"tools/list"}"#,
            r#"{"jsonrpc":"2.0","id":0,"method":"tools/list","params":{}}"#,
            r#"{"jsonrpc":"2.0","id":-3,"method":"ping"}"#,
            r#"{"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"_meta":{"progressToken":7},"name":"vibe_assembly_tool_detail","arguments":{"tool":"vibe_assembly_tool_detail"}}}"#,
        ] {
            let resp_str = handle_mcp_request(raw, &bare)
                .unwrap_or_else(|| panic!("honest envelope must answer: {raw}"));
            let resp: Value = serde_json::from_str(&resp_str).unwrap();
            assert!(resp.get("result").is_some(), "case {raw}: {resp_str}");
        }
        assert!(handle_mcp_request(
            r#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#,
            &bare
        )
        .is_none());
        assert!(handle_mcp_request(
            r#"{"jsonrpc":"2.0","method":"notifications/cancelled","params":{"requestId":1,"reason":"done"}}"#,
            &bare
        )
        .is_none());
        let _ = std::fs::remove_dir_all(&bare);
    }

    /// ADR-354: params beside `initialize`, `ping`, and
    /// `tools/list` bind or refuse. The envelope census
    /// (ADR-310) judged `tools/call` params and left the
    /// other three methods dropping theirs: a stated
    /// pagination cursor got the first (only) page back as
    /// if it had bound, a typo'd params key vanished, and a
    /// mistyped protocol version negotiated as if honest.
    #[test]
    fn mcp_method_params_bind_or_refuse() {
        let bare = mcp_bare_root("method-params");
        let refused = [
            // A stated cursor: the catalog is one complete
            // page, so honouring it is impossible and dropping
            // it returns page one under a page-two belief.
            r#"{"jsonrpc":"2.0","id":1,"method":"tools/list","params":{"cursor":"page-2"}}"#,
            r#"{"jsonrpc":"2.0","id":1,"method":"tools/list","params":{"cursor":null}}"#,
            // Typo'd / unknown params keys beside each method.
            r#"{"jsonrpc":"2.0","id":1,"method":"tools/list","params":{"cursors":"page-2"}}"#,
            r#"{"jsonrpc":"2.0","id":1,"method":"ping","params":{"timeout_ms":100}}"#,
            r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVerison":"2024-11-05"}}"#,
            // Params that are not an object at all.
            r#"{"jsonrpc":"2.0","id":1,"method":"ping","params":"now"}"#,
            r#"{"jsonrpc":"2.0","id":1,"method":"tools/list","params":[]}"#,
            r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":42}"#,
            // Mistyped initialize fields: negotiation over a
            // version that was never stated coherently.
            r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":20241105}}"#,
            r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":""}}"#,
            r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"capabilities":"tools"}}"#,
            r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"clientInfo":"my-client"}}"#,
            r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"clientInfo":{"name":7,"version":"1.0"}}}"#,
            // _meta is the extension point, but it is an object.
            r#"{"jsonrpc":"2.0","id":1,"method":"ping","params":{"_meta":"trace-1"}}"#,
        ];
        for raw in refused {
            let resp_str = handle_mcp_request(raw, &bare)
                .unwrap_or_else(|| panic!("dropped params must answer: {raw}"));
            let resp: Value = serde_json::from_str(&resp_str).unwrap();
            assert_eq!(resp["error"]["code"], -32602, "case {raw}: {resp_str}");
            assert_eq!(resp["id"], 1, "case {raw}: {resp_str}");
            assert!(resp.get("result").is_none(), "case {raw}: {resp_str}");
        }
        // The cursor refusal names the fix: drop it, the
        // catalog already arrived whole.
        let resp_str = handle_mcp_request(refused[0], &bare).unwrap();
        let resp: Value = serde_json::from_str(&resp_str).unwrap();
        let message = resp["error"]["message"].as_str().unwrap();
        assert!(message.contains("cursor"), "{message}");
        assert!(message.contains("one complete page"), "{message}");
        // Survivors: absent and null params, an honest
        // initialize stating a newer protocol version (the
        // server answers with the version it speaks), _meta
        // objects, and an unknown method still earning
        // method-not-found rather than a params refusal.
        for raw in [
            r#"{"jsonrpc":"2.0","id":1,"method":"ping"}"#,
            r#"{"jsonrpc":"2.0","id":1,"method":"ping","params":null}"#,
            r#"{"jsonrpc":"2.0","id":1,"method":"tools/list","params":{"_meta":{"progressToken":7}}}"#,
            r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-03-26","capabilities":{"roots":{}},"clientInfo":{"name":"my-client","version":"1.0"}}}"#,
            r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}"#,
        ] {
            let resp_str = handle_mcp_request(raw, &bare)
                .unwrap_or_else(|| panic!("honest params must answer: {raw}"));
            let resp: Value = serde_json::from_str(&resp_str).unwrap();
            assert!(resp.get("result").is_some(), "case {raw}: {resp_str}");
        }
        let resp_str = handle_mcp_request(
            r#"{"jsonrpc":"2.0","id":1,"method":"resources/list","params":{"cursor":"x"}}"#,
            &bare,
        )
        .unwrap();
        let resp: Value = serde_json::from_str(&resp_str).unwrap();
        assert_eq!(resp["error"]["code"], -32601, "{resp_str}");
        let _ = std::fs::remove_dir_all(&bare);
    }

    #[test]
    fn test_mcp_tools_list() {
        let req = json!({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/list",
            "params": {}
        })
        .to_string();

        let bare = mcp_bare_root("tools-list");
        let resp_str = handle_mcp_request(&req, &bare).expect("must produce response");
        let resp: Value = serde_json::from_str(&resp_str).unwrap();
        let tools = resp["result"]["tools"].as_array().unwrap();
        let names: Vec<&str> = tools.iter().filter_map(|t| t["name"].as_str()).collect();
        assert!(names.contains(&"vibe_assembly_list_blocks"));
        assert!(names.contains(&"vibe_assembly_patch_block"));
        assert!(names.contains(&"vibe_assembly_judge_diff"));
        assert!(names.contains(&"vibe_assembly_session_dag"));
        assert!(names.contains(&"vibe_assembly_auto_combo"));
        assert!(names.contains(&"vibe_assembly_agent_roles"));
        assert!(names.contains(&"vibe_assembly_router_models"));
        assert!(names.contains(&"vibe_assembly_run_task"));
        assert!(names.contains(&"vibe_assembly_agent_runs"));
        assert!(names.contains(&"vibe_assembly_plan"));
        assert!(names.contains(&"vibe_assembly_agent_doctor"));
        assert!(names.contains(&"vibe_assembly_recommend_models"));
        assert!(names.contains(&"vibe_assembly_repomap"));
        assert!(names.contains(&"vibe_assembly_diagnose_blocks"));
        assert!(names.contains(&"vibe_assembly_tournament_step"));
        assert!(names.contains(&"vibe_assembly_computer_use_dry_run"));
        assert!(names.contains(&"vibe_assembly_chat_list"));
        assert!(names.contains(&"vibe_assembly_chat_show"));
        assert!(names.contains(&"vibe_assembly_chat_ask"));
        assert!(names.contains(&"vibe_assembly_sync_export"));
        assert!(names.contains(&"vibe_assembly_sync_inspect"));
        assert!(names.contains(&"vibe_assembly_sync_import"));
        assert!(names.contains(&"vibe_assembly_graph_health"));
        assert!(names.contains(&"vibe_assembly_orient"));
        assert!(names.contains(&"vibe_assembly_prior_art"));
        assert!(names.contains(&"vibe_assembly_record_incident"));
    }

    #[test]
    fn every_tool_states_its_risk_class_and_read_only_set_is_pinned() {
        // ADR-621: registration, approval, and visibility are
        // separate decisions. Every registered tool carries
        // all four risk hints from the one table; the
        // read-only set is pinned by name so a new tool
        // cannot silently claim safety, and an unknown name
        // defaults destructive.
        let catalog = tool_catalog();
        let tools = catalog.as_array().unwrap();
        assert_eq!(tools.len(), 31);
        let mut read_only: Vec<&str> = Vec::new();
        for tool in tools {
            let name = tool["name"].as_str().unwrap();
            let annotations = &tool["annotations"];
            for key in [
                "readOnlyHint",
                "destructiveHint",
                "idempotentHint",
                "openWorldHint",
            ] {
                assert!(
                    annotations[key].is_boolean(),
                    "{name} lacks boolean {key}: {annotations}"
                );
            }
            if annotations["readOnlyHint"] == json!(true) {
                assert_eq!(
                    annotations["destructiveHint"],
                    json!(false),
                    "{name} is read-only and destructive"
                );
                read_only.push(name);
            }
        }
        read_only.sort_unstable();
        assert_eq!(
            read_only,
            [
                "vibe_assembly_agent_doctor",
                "vibe_assembly_auto_combo",
                "vibe_assembly_chat_list",
                "vibe_assembly_chat_show",
                "vibe_assembly_computer_use_dry_run",
                "vibe_assembly_diagnose_blocks",
                "vibe_assembly_explore",
                "vibe_assembly_graph_health",
                "vibe_assembly_judge_diff",
                "vibe_assembly_list_blocks",
                "vibe_assembly_orient",
                "vibe_assembly_prior_art",
                "vibe_assembly_query_experience",
                "vibe_assembly_recommend_models",
                "vibe_assembly_repomap",
                "vibe_assembly_router_models",
                "vibe_assembly_sync_inspect",
                "vibe_assembly_tool_detail",
            ]
        );
        for destructive in [
            "vibe_assembly_patch_block",
            "vibe_assembly_session_dag",
            "vibe_assembly_agent_roles",
            "vibe_assembly_agent_runs",
            "vibe_assembly_plan",
            "vibe_assembly_run_task",
            "vibe_assembly_tournament_step",
            "vibe_assembly_computer_use_live",
            "vibe_assembly_sync_import",
        ] {
            let tool = tools
                .iter()
                .find(|t| t["name"] == json!(destructive))
                .unwrap();
            assert_eq!(
                tool["annotations"]["destructiveHint"],
                json!(true),
                "{destructive} must state destructive"
            );
            assert_eq!(
                tool["annotations"]["readOnlyHint"],
                json!(false),
                "{destructive} must not claim read-only"
            );
        }
        assert_eq!(
            tool_annotations("vibe_assembly_not_a_tool"),
            json!({
                "readOnlyHint": false,
                "destructiveHint": true,
                "idempotentHint": false,
                "openWorldHint": true,
            })
        );
        // The slim projection keeps the non-default hints a
        // client approval UI switches on.
        let slim = slim_tool_catalog(&ToolVisibility::All);
        let slim_tools = slim.as_array().unwrap();
        let judge = slim_tools
            .iter()
            .find(|t| t["name"] == json!("vibe_assembly_judge_diff"))
            .unwrap();
        assert_eq!(judge["annotations"]["readOnlyHint"], json!(true));
        assert_eq!(judge["annotations"]["destructiveHint"], json!(false));
        let live = slim_tools
            .iter()
            .find(|t| t["name"] == json!("vibe_assembly_computer_use_live"))
            .unwrap();
        assert!(
            live["annotations"].get("readOnlyHint").is_none(),
            "default hints are elided in slim: {}",
            live["annotations"]
        );
    }

    /// ADR-642: the stated visibility filter binds or refuses
    /// by name; it never falls back to all-visible. Absent and
    /// blank keep every tool, `read_only` is exactly the
    /// ADR-621 read-only set, and an allowlist is exact.
    #[test]
    fn mcp_tool_visibility_filter_binds_or_refuses_by_name() {
        use std::ffi::OsStr;
        assert_eq!(ToolVisibility::parse(None).unwrap(), ToolVisibility::All);
        assert_eq!(
            ToolVisibility::parse(Some(OsStr::new("  "))).unwrap(),
            ToolVisibility::All
        );
        let read_only = ToolVisibility::parse(Some(OsStr::new("read_only"))).unwrap();
        let catalog = tool_catalog();
        let mut visible: Vec<&str> = catalog
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|e| e["name"].as_str())
            .filter(|name| read_only.visible(name))
            .collect();
        visible.sort_unstable();
        assert_eq!(visible.len(), 18, "{visible:?}");
        assert!(visible.contains(&"vibe_assembly_tool_detail"));
        assert!(!read_only.visible("vibe_assembly_patch_block"));
        assert!(!read_only.visible("vibe_assembly_run_task"));
        let allow = ToolVisibility::parse(Some(OsStr::new(
            "vibe_assembly_judge_diff, vibe_assembly_tool_detail",
        )))
        .unwrap();
        assert!(allow.visible("vibe_assembly_judge_diff"));
        assert!(!allow.visible("vibe_assembly_list_blocks"));
        for bad in [
            "vibe_assembly_nope",
            "vibe_assembly_judge_diff,,vibe_assembly_tool_detail",
            "vibe_assembly_judge_diff,vibe_assembly_judge_diff",
            "read_only,vibe_assembly_judge_diff",
            "READ_ONLY",
        ] {
            let err = ToolVisibility::parse(Some(OsStr::new(bad)))
                .expect_err("malformed filter must refuse");
            assert!(err.contains(MCP_TOOLS_ENV), "{bad}: {err}");
            assert!(err.contains("nothing was executed"), "{bad}: {err}");
        }
        #[cfg(unix)]
        {
            use std::os::unix::ffi::OsStrExt;
            let err = ToolVisibility::parse(Some(OsStr::from_bytes(&[0xff])))
                .expect_err("non-UTF8 filter must refuse");
            assert!(err.contains("non-UTF8"), "{err}");
        }
    }

    /// ADR-642: one predicate gates list, detail, and dispatch.
    /// Before this wave a stated filter was ignored: all 31
    /// tools listed and `vibe_assembly_patch_block` detail
    /// loaded under `read_only`. Now hidden tools are unlisted,
    /// undescribed, and uncallable, visible tools still work,
    /// and no error surface names a hidden tool the caller did
    /// not state. The default stays the full 31-tool catalog.
    #[test]
    fn mcp_hidden_tools_are_unlisted_undescribed_and_uncallable() {
        let bare = mcp_bare_root("visibility");
        let call = |visibility: &ToolVisibility, name: &str, arguments: Value| -> Value {
            let req = json!({
                "jsonrpc": "2.0", "id": 9, "method": "tools/call",
                "params": { "name": name, "arguments": arguments }
            })
            .to_string();
            serde_json::from_str(
                &handle_mcp_request_with(&req, &bare, visibility).expect("response"),
            )
            .unwrap()
        };
        let list = |visibility: &ToolVisibility| -> (String, Vec<String>) {
            let req = json!({
                "jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}
            })
            .to_string();
            let raw = handle_mcp_request_with(&req, &bare, visibility).expect("list");
            let resp: Value = serde_json::from_str(&raw).unwrap();
            let names = resp["result"]["tools"]
                .as_array()
                .unwrap()
                .iter()
                .map(|t| t["name"].as_str().unwrap().to_string())
                .collect();
            (raw, names)
        };
        let read_only = ToolVisibility::parse(Some(std::ffi::OsStr::new("read_only"))).unwrap();
        let (filtered_raw, filtered) = list(&read_only);
        assert_eq!(filtered.len(), 18, "{filtered:?}");
        assert!(!filtered.iter().any(|n| n == "vibe_assembly_patch_block"));
        let (default_raw, default) = list(&ToolVisibility::All);
        assert_eq!(default.len(), 31);
        assert!(
            filtered_raw.len() < default_raw.len(),
            "filtered {} !< default {}",
            filtered_raw.len(),
            default_raw.len()
        );
        // Detail refuses a hidden tool, serves a visible one.
        let resp = call(
            &read_only,
            "vibe_assembly_tool_detail",
            json!({ "tool": "vibe_assembly_patch_block" }),
        );
        assert_eq!(resp["error"]["data"]["kind"], "tool_hidden", "{resp}");
        assert_eq!(resp["error"]["data"]["next_action"], "list_tools");
        assert!(
            resp["error"]["data"]["next_action_detail"]
                .as_str()
                .unwrap()
                .contains(MCP_TOOLS_ENV),
            "{resp}"
        );
        let resp = call(
            &read_only,
            "vibe_assembly_tool_detail",
            json!({ "tool": "vibe_assembly_judge_diff" }),
        );
        assert_eq!(resp["result"]["isError"], false, "{resp}");
        // Dispatch refuses before validation or workspace checks.
        let resp = call(&read_only, "vibe_assembly_patch_block", json!({}));
        assert_eq!(resp["error"]["data"]["kind"], "tool_hidden", "{resp}");
        // A visible tool still executes.
        let resp = call(
            &read_only,
            "vibe_assembly_judge_diff",
            json!({ "diff": "--- a/x.rs\n+++ b/x.rs\n@@ -1 +1 @@\n-pub fn a() {}\n+pub fn a() { }\n" }),
        );
        assert_eq!(resp["result"]["isError"], false, "{resp}");
        // Unknown-name errors state visible names only: a typo
        // beside a hidden tool suggests and lists no hidden name.
        let resp = call(&read_only, "vibe_assembly_patch_bloc", json!({}));
        assert_eq!(resp["error"]["data"]["kind"], "unknown_tool", "{resp}");
        let text = resp.to_string();
        assert!(!text.contains("vibe_assembly_patch_block"), "{resp}");
        assert!(!text.contains("vibe_assembly_run_task"), "{resp}");
        let _ = std::fs::remove_dir_all(&bare);
    }

    /// ADR-642: an allowlist without `vibe_assembly_tool_detail`
    /// hides detail itself, and no surface then prescribes
    /// calling it: initialize instructions, argument refusals,
    /// and unknown-tool refusals all stay inside the exposed set.
    #[test]
    fn mcp_allowlist_without_tool_detail_never_prescribes_it() {
        let bare = mcp_bare_root("visibility-no-detail");
        let visibility =
            ToolVisibility::parse(Some(std::ffi::OsStr::new("vibe_assembly_judge_diff"))).unwrap();
        let req = json!({
            "jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}
        })
        .to_string();
        let resp: Value = serde_json::from_str(
            &handle_mcp_request_with(&req, &bare, &visibility).expect("initialize"),
        )
        .unwrap();
        let instructions = resp["result"]["instructions"].as_str().unwrap();
        assert!(
            !instructions.contains("vibe_assembly_tool_detail"),
            "{instructions}"
        );
        let call = |name: &str, arguments: Value| -> Value {
            let req = json!({
                "jsonrpc": "2.0", "id": 9, "method": "tools/call",
                "params": { "name": name, "arguments": arguments }
            })
            .to_string();
            serde_json::from_str(
                &handle_mcp_request_with(&req, &bare, &visibility).expect("response"),
            )
            .unwrap()
        };
        let resp = call(
            "vibe_assembly_tool_detail",
            json!({ "tool": "vibe_assembly_judge_diff" }),
        );
        assert_eq!(resp["error"]["data"]["kind"], "tool_hidden", "{resp}");
        // A bad argument on the one visible tool refuses without
        // prescribing the hidden detail tool.
        let resp = call("vibe_assembly_judge_diff", json!({ "diff": 7 }));
        assert_eq!(resp["error"]["code"], -32602, "{resp}");
        assert!(
            !resp.to_string().contains("vibe_assembly_tool_detail"),
            "{resp}"
        );
        let resp = call("vibe_assembly_nope", json!({}));
        assert_eq!(resp["error"]["data"]["kind"], "unknown_tool", "{resp}");
        assert!(
            !resp.to_string().contains("vibe_assembly_tool_detail"),
            "{resp}"
        );
        assert!(
            resp["error"]["data"]["fix"]
                .as_str()
                .unwrap()
                .contains("vibe_assembly_judge_diff"),
            "{resp}"
        );
        let _ = std::fs::remove_dir_all(&bare);
    }

    /// ADR-166: `tools/list` is a slim catalog under a byte
    /// budget, and the detail it strips loads verbatim on demand
    /// through `vibe_assembly_tool_detail` — outside a workspace
    /// too, with unknown names failing closed.
    #[test]
    fn mcp_tools_list_slim_and_detail_loads_on_demand() {
        let bare = mcp_bare_root("slim-catalog");
        let req = json!({
            "jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}
        })
        .to_string();
        let resp_str = handle_mcp_request(&req, &bare).expect("tools/list response");
        // The full catalog taxed ~29 KB per session; the slim
        // projection must stay well under that. Budget raised
        // 14,000 -> 16,000 in ADR-197, measured: closing the
        // last free-form family (tournament candidate/patch keys,
        // the ten computer-use action variants, target) costs
        // ~1.8 KB of exact shape in every session, partly funded
        // by eliding redundant object/array types in the slim
        // projection; the alternative, a slim schema that
        // diverges from the enforced one, is a guess factory.
        // Raised 16,000 -> 19,000 in ADR-200, measured 18,091:
        // the live computer-use tool carries the same exact
        // action/target shape as dry-run (cloned, never retyped)
        // plus its enable/allowlist arguments; a live-input tool
        // is the last surface whose slim schema may diverge from
        // the enforced one. Raised 19,000 -> 19,500 in ADR-425,
        // measured 19,110: orient (ADR-422) and prior-art each
        // add one lean tool; the surface stays one tool per
        // gate, never a tool per verb. Raised 19,500 -> 20,000
        // in ADR-427, measured 19,592: record-incident is the
        // third lean gate tool; listing incidents rides
        // prior-art search instead of a fourth. Raised
        // 20,000 -> 22,500 in ADR-621, measured 21,957: every
        // tool now states its machine-readable risk class
        // (read-only/destructive/idempotent/open-world) so a
        // client's approval decision never parses prose;
        // default-valued hints are elided in the slim
        // projection, and the closed-schema
        // additionalProperties:false stays, because a slim
        // schema that diverges from the enforced one is a
        // guess factory.
        assert!(
            resp_str.len() < 22_500,
            "slim tools/list is {} bytes, budget 22500",
            resp_str.len()
        );
        let resp: Value = serde_json::from_str(&resp_str).unwrap();
        let tools = resp["result"]["tools"].as_array().unwrap();
        assert_eq!(tools.len(), 31, "30 tools plus tool_detail");
        fn assert_no_property_descriptions(value: &Value) {
            match value {
                Value::Object(map) => {
                    assert!(
                        !map.contains_key("description"),
                        "slim schema still carries a description: {value}"
                    );
                    for child in map.values() {
                        assert_no_property_descriptions(child);
                    }
                }
                Value::Array(items) => {
                    for child in items {
                        assert_no_property_descriptions(child);
                    }
                }
                _ => {}
            }
        }
        for tool in tools {
            let summary = tool["description"].as_str().unwrap();
            assert!(
                summary.len() <= 160,
                "{} summary is {} bytes",
                tool["name"],
                summary.len()
            );
            assert_no_property_descriptions(&tool["inputSchema"]);
            // Shape survives: a caller can still form the call.
            assert_eq!(tool["inputSchema"]["type"], "object");
        }
        // Detail loads verbatim, outside a workspace, batch included.
        let resp = call_tool(
            &bare,
            "vibe_assembly_tool_detail",
            json!({ "tools": ["vibe_assembly_agent_roles", "vibe_assembly_run_task"] }),
        );
        let text = resp["result"]["content"][0]["text"].as_str().unwrap();
        let loaded: Value = serde_json::from_str(text).unwrap();
        let entries = loaded["tools"].as_array().unwrap();
        assert_eq!(entries.len(), 2);
        let roles = &entries[0];
        assert!(
            roles["description"]
                .as_str()
                .unwrap()
                .contains("transport_retry_budget_ms"),
            "full semantics must survive in detail: {roles}"
        );
        assert!(
            roles["inputSchema"]["properties"]["limits"]["description"]
                .as_str()
                .is_some_and(|d| d.contains("gate_exclude_packages")),
            "property semantics must survive in detail: {roles}"
        );
        // Unknown name fails closed and names the valid set.
        let resp = call_tool(
            &bare,
            "vibe_assembly_tool_detail",
            json!({ "tool": "vibe_assembly_nope" }),
        );
        assert_eq!(
            resp["error"]["data"]["kind"], "unknown_tool",
            "resp: {resp}"
        );
        assert!(
            resp["error"]["data"]["fix"]
                .as_str()
                .unwrap()
                .contains("vibe_assembly_run_task"),
            "fix must list valid names: {resp}"
        );
        // No name at all is a structured refusal, not a guess.
        let resp = call_tool(&bare, "vibe_assembly_tool_detail", json!({}));
        assert_eq!(
            resp["error"]["data"]["kind"], "missing_tool_name",
            "resp: {resp}"
        );
    }

    #[test]
    fn mcp_computer_use_live_denied_without_enable() {
        // ADR-200: live input is off by default on the MCP surface
        // too; without enable_live:true + allowed_apps the verdict
        // is denied with the exact fix and zero execution, and the
        // catalog states the exact enable/allowlist shape.
        let root = mcp_temp_root("cu-live");
        let target = json!({
            "app_name": "TestApp", "window_title": "Doc",
            "domain": null, "field_hint": null, "is_password_or_payment": false
        });
        for args in [
            json!({
                "actions": [{ "type": "click", "button": "left", "x": 10, "y": 10 }],
                "target": target,
                "allowed_apps": ["TestApp"]
            }),
            json!({
                "actions": [{ "type": "click", "button": "left", "x": 10, "y": 10 }],
                "target": target,
                "enable_live": true
            }),
            json!({
                "actions": [{ "type": "click", "button": "left", "x": 10, "y": 10 }],
                "target": target,
                "enable_live": false,
                "allowed_apps": ["TestApp"]
            }),
        ] {
            let resp = call_tool(&root, "vibe_assembly_computer_use_live", args);
            let text = resp["result"]["content"][0]["text"]
                .as_str()
                .expect("text payload");
            let body: Value = serde_json::from_str(text).unwrap();
            assert_eq!(body["verdict"], "denied", "resp: {resp}");
            assert_eq!(body["executed"], 0);
            assert_eq!(body["dry_run"], false);
            assert!(
                body["reasons"][0]
                    .as_str()
                    .unwrap()
                    .contains("enable_live:true"),
                "body: {body}"
            );
        }
        let catalog = tool_catalog();
        let live = catalog
            .as_array()
            .unwrap()
            .iter()
            .find(|e| e["name"].as_str() == Some("vibe_assembly_computer_use_live"))
            .expect("live tool in catalog");
        let required = live["inputSchema"]["required"].as_array().unwrap();
        for key in ["actions", "target", "enable_live", "allowed_apps"] {
            assert!(required.iter().any(|v| v.as_str() == Some(key)), "{key}");
        }
        // The live actions schema is the dry-run schema cloned:
        // ten closed variants, identical shape.
        let dry = catalog
            .as_array()
            .unwrap()
            .iter()
            .find(|e| e["name"].as_str() == Some("vibe_assembly_computer_use_dry_run"))
            .unwrap();
        assert_eq!(
            live["inputSchema"]["properties"]["actions"]["items"],
            dry["inputSchema"]["properties"]["actions"]["items"]
        );
        assert_eq!(
            live["inputSchema"]["properties"]["target"],
            dry["inputSchema"]["properties"]["target"]
        );
    }

    #[test]
    fn mcp_computer_use_dry_run_verdicts() {
        let root = mcp_temp_root("cu");
        let target = json!({
            "app_name": "TestApp", "window_title": "Doc",
            "domain": null, "field_hint": null, "is_password_or_payment": false
        });
        let payload = |resp: &Value| -> Value {
            let text = resp["result"]["content"][0]["text"]
                .as_str()
                .expect("text payload");
            serde_json::from_str(text).unwrap()
        };
        // Read-only batch, allowlisted app: allowed and executed in dry-run.
        let resp = call_tool(
            &root,
            "vibe_assembly_computer_use_dry_run",
            json!({
                "actions": [{ "type": "screenshot" }, { "type": "wait", "ms": 5 }],
                "target": target,
                "allowed_apps": ["TestApp"]
            }),
        );
        let body = payload(&resp);
        assert_eq!(body["verdict"], "allowed", "resp: {resp}");
        assert_eq!(body["executed"], 2);
        // Mutating batch without approval: needs_approval, nothing executed.
        let resp = call_tool(
            &root,
            "vibe_assembly_computer_use_dry_run",
            json!({
                "actions": [{ "type": "click", "button": "left", "x": 10, "y": 10 }],
                "target": target,
                "allowed_apps": ["TestApp"]
            }),
        );
        let body = payload(&resp);
        assert_eq!(body["verdict"], "needs_approval", "resp: {resp}");
        assert_eq!(body["executed"], 0);
        // Sensitive target: takeover_required even for a screenshot.
        let mut sensitive = target.clone();
        sensitive["is_password_or_payment"] = json!(true);
        let resp = call_tool(
            &root,
            "vibe_assembly_computer_use_dry_run",
            json!({
                "actions": [{ "type": "screenshot" }],
                "target": sensitive,
                "allowed_apps": ["TestApp"]
            }),
        );
        let body = payload(&resp);
        assert_eq!(body["verdict"], "takeover_required", "resp: {resp}");
        assert_eq!(body["executed"], 0);
        // Unknown app under the default policy: denied.
        let resp = call_tool(
            &root,
            "vibe_assembly_computer_use_dry_run",
            json!({
                "actions": [{ "type": "screenshot" }],
                "target": target
            }),
        );
        let body = payload(&resp);
        assert_eq!(body["verdict"], "denied", "resp: {resp}");
        assert_eq!(
            resp["result"]["isError"], false,
            "the verdict is the answer"
        );
        // ADR-185/196: unknown action fields refuse as invalid
        // params naming the exact path, and an over-budget wait
        // executed nothing.
        let resp = call_tool(
            &root,
            "vibe_assembly_computer_use_dry_run",
            json!({
                "actions": [{ "type": "screenshot", "x": 1 }],
                "target": target,
                "allowed_apps": ["TestApp"]
            }),
        );
        assert!(
            resp["error"]["message"]
                .as_str()
                .is_some_and(|m| m.contains("actions[0].x")),
            "resp: {resp}"
        );
        let resp = call_tool(
            &root,
            "vibe_assembly_computer_use_dry_run",
            json!({
                "actions": [{ "type": "wait", "ms": 999999999 }],
                "target": target,
                "allowed_apps": ["TestApp"]
            }),
        );
        let body = payload(&resp);
        assert_eq!(body["executed"], 0, "resp: {resp}");
        assert_eq!(body["stopped_reason"], "duration_limit");
        assert_eq!(resp["result"]["isError"], false);
    }

    #[test]
    fn test_mcp_judge_diff_call() {
        let clean_diff = "\
--- a/src/lib.rs
+++ b/src/lib.rs
@@ -1,2 +1,3 @@
 fn test() {
+    let x = 1;
 }
";
        let req = json!({
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "vibe_assembly_judge_diff",
                "arguments": {
                    "diff": clean_diff
                }
            }
        })
        .to_string();

        let bare = mcp_bare_root("judge");
        let resp_str = handle_mcp_request(&req, &bare).expect("must produce response");
        let resp: Value = serde_json::from_str(&resp_str).unwrap();
        assert_eq!(resp["result"]["isError"], false);
        let text = resp["result"]["content"][0]["text"].as_str().unwrap();
        assert!(text.contains("\"verdict\": \"pass\""));
    }

    /// A directory with no `.ai/` at or above it (the temp dir
    /// itself carries none): the outside-a-workspace launch point.
    fn mcp_bare_root(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("va-mcp-bare-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn mcp_temp_root(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("va-mcp-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join(".ai")).unwrap();
        std::fs::write(dir.join("lib.rs"), "pub fn a() -> u32 {\n    1\n}\n").unwrap();
        dir
    }

    fn call_tool(root: &Path, name: &str, arguments: Value) -> Value {
        let req = json!({
            "jsonrpc": "2.0",
            "id": 9,
            "method": "tools/call",
            "params": { "name": name, "arguments": arguments }
        })
        .to_string();
        let resp_str = handle_mcp_request(&req, root).expect("response");
        serde_json::from_str(&resp_str).unwrap()
    }

    #[test]
    fn mcp_unknown_tool_and_method_name_the_closest_known_instead_of_a_bare_not_found() {
        // ADR-447: vibe_assembly_tool_detail already refused an
        // unknown name with the valid set (ADR-166), and an
        // unknown argument already lists the known arguments,
        // but tools/call with a typo'd tool name and a typo'd
        // method each answered a bare -32601 naming nothing the
        // caller could switch on, so a cold agent had to guess
        // the spelling or re-list and diff by eye. Both now
        // name the closest known spelling, carry the structured
        // kind/next_action data, and state the valid set.
        let root = mcp_temp_root("unknown-tool-method");

        let resp = call_tool(&root, "vibe_assembly_orientt", json!({ "query": "x" }));
        assert_eq!(resp["error"]["code"], -32601, "{resp}");
        assert_eq!(resp["error"]["data"]["kind"], "unknown_tool", "{resp}");
        assert_eq!(resp["error"]["data"]["next_action"], "list_tools", "{resp}");
        assert_eq!(
            resp["error"]["data"]["suggestions"],
            json!(["vibe_assembly_orient"]),
            "{resp}"
        );
        assert!(
            resp["error"]["message"]
                .as_str()
                .unwrap()
                .contains("vibe_assembly_orient"),
            "{resp}"
        );

        // A name with no close neighbour still states the
        // valid set instead of guessing a suggestion.
        let resp = call_tool(&root, "totally_unrelated", json!({}));
        assert_eq!(resp["error"]["data"]["kind"], "unknown_tool", "{resp}");
        assert_eq!(resp["error"]["data"]["suggestions"], json!([]), "{resp}");
        assert!(
            resp["error"]["data"]["fix"]
                .as_str()
                .unwrap()
                .contains("vibe_assembly_run_task"),
            "{resp}"
        );

        let req = json!({
            "jsonrpc": "2.0",
            "id": 7,
            "method": "tools/lst",
            "params": {}
        })
        .to_string();
        let resp: Value =
            serde_json::from_str(&handle_mcp_request(&req, &root).expect("response")).unwrap();
        assert_eq!(resp["error"]["code"], -32601, "{resp}");
        assert_eq!(resp["error"]["data"]["kind"], "unknown_method", "{resp}");
        assert_eq!(
            resp["error"]["data"]["suggestions"],
            json!(["tools/list"]),
            "{resp}"
        );
        assert!(
            resp["error"]["data"]["fix"]
                .as_str()
                .unwrap()
                .contains("tools/call"),
            "{resp}"
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn mcp_every_error_carries_data_next_action_instead_of_bare_prose() {
        // ADR-449: the initialize instructions tell a cold agent
        // to switch on data.next_action instead of parsing
        // prose, and the README vocabulary section promises no
        // caller parses prose or guesses, but most MCP errors
        // carried no data at all (measured: 19 of the 21
        // empty-arguments tool errors were bare {code, message},
        // as were parse, envelope, and runtime errors), so the
        // first-touch agent had nothing to switch on exactly
        // when its call was wrong. Every error now carries
        // data {kind, message, next_action, next_action_detail};
        // an error that already states its own data keeps it.
        let root = mcp_temp_root("bare-error-data");
        let raw_cases: Vec<(&str, i64, &str, &str)> = vec![
            // Parse error: not JSON at all.
            ("not json", -32700, "parse_error", "fix_request"),
            // Envelope refusal: wrong jsonrpc version.
            (
                r#"{"jsonrpc":"1.0","id":1,"method":"ping"}"#,
                -32600,
                "invalid_request",
                "fix_request",
            ),
            // Method params refusal: a stated cursor.
            (
                r#"{"jsonrpc":"2.0","id":2,"method":"tools/list","params":{"cursor":"x"}}"#,
                -32602,
                "invalid_params",
                "fix_arguments",
            ),
            // tools/call params refusal: no name stated.
            (
                r#"{"jsonrpc":"2.0","id":3,"method":"tools/call"}"#,
                -32602,
                "invalid_params",
                "fix_arguments",
            ),
        ];
        for (raw, code, kind, next_action) in raw_cases {
            let resp: Value =
                serde_json::from_str(&handle_mcp_request(raw, &root).expect("response")).unwrap();
            assert_eq!(resp["error"]["code"], code, "{raw}: {resp}");
            assert_eq!(resp["error"]["data"]["kind"], kind, "{raw}: {resp}");
            assert_eq!(
                resp["error"]["data"]["next_action"], next_action,
                "{raw}: {resp}"
            );
            assert!(
                resp["error"]["data"]["next_action_detail"]
                    .as_str()
                    .is_some_and(|d| !d.is_empty()),
                "{raw}: {resp}"
            );
            assert_eq!(
                resp["error"]["data"]["message"], resp["error"]["message"],
                "{raw}: {resp}"
            );
        }
        // A missing required argument names the tool_detail
        // route for the exact argument shape.
        let resp = call_tool(&root, "vibe_assembly_list_blocks", json!({}));
        assert_eq!(resp["error"]["code"], -32602, "{resp}");
        assert_eq!(resp["error"]["data"]["kind"], "invalid_params", "{resp}");
        assert_eq!(
            resp["error"]["data"]["next_action"], "fix_arguments",
            "{resp}"
        );
        assert!(
            resp["error"]["data"]["next_action_detail"]
                .as_str()
                .unwrap()
                .contains("vibe_assembly_tool_detail"),
            "{resp}"
        );
        // A runtime tool failure is inspect, never mislabelled
        // as an argument refusal.
        let resp = call_tool(
            &root,
            "vibe_assembly_list_blocks",
            json!({ "file": "no-such-file.rs" }),
        );
        assert_eq!(resp["error"]["code"], -32000, "{resp}");
        assert_eq!(resp["error"]["data"]["kind"], "tool_error", "{resp}");
        assert_eq!(resp["error"]["data"]["next_action"], "inspect", "{resp}");
        // ADR-465: archive surfaces split the same way. A
        // stated prior-art query or incident field that cannot
        // bind is invalid_params fix_arguments; archive state
        // that cannot bind (here a store stating one signature
        // twice) is a tool error inspect, never invalid_params
        // for arguments that were already right.
        let resp = call_tool(&root, "vibe_assembly_prior_art", json!({ "query": "" }));
        assert_eq!(resp["error"]["code"], -32602, "{resp}");
        assert_eq!(
            resp["error"]["data"]["next_action"], "fix_arguments",
            "{resp}"
        );
        let resp = call_tool(
            &root,
            "vibe_assembly_record_incident",
            json!({
                "signature": "", "symptom": "s", "root_cause": "r",
                "verified_fix": "f", "regression_guard": "g"
            }),
        );
        assert_eq!(resp["error"]["code"], -32602, "{resp}");
        assert_eq!(
            resp["error"]["data"]["next_action"], "fix_arguments",
            "{resp}"
        );
        let entry = "### dup-sig\n- date: 2026-12-25\n- symptom: s\n- root_cause: r\n- verified_fix: f\n- regression_guard: g\n";
        std::fs::write(
            root.join(".ai/INCIDENTS.md"),
            format!("# Incidents\n\n{entry}\n{entry}"),
        )
        .unwrap();
        for (tool, args) in [
            (
                "vibe_assembly_prior_art",
                json!({ "query": "quantum telescope" }),
            ),
            (
                "vibe_assembly_record_incident",
                json!({
                    "signature": "fresh-sig", "symptom": "s", "root_cause": "r",
                    "verified_fix": "f", "regression_guard": "g"
                }),
            ),
        ] {
            let resp = call_tool(&root, tool, args);
            assert_eq!(resp["error"]["code"], -32000, "{tool}: {resp}");
            assert_eq!(
                resp["error"]["data"]["kind"], "tool_error",
                "{tool}: {resp}"
            );
            assert_eq!(
                resp["error"]["data"]["next_action"], "inspect",
                "{tool}: {resp}"
            );
        }
        // An error with its own structured data keeps it whole.
        let resp = call_tool(&root, "vibe_assembly_orientt", json!({}));
        assert_eq!(resp["error"]["data"]["kind"], "unknown_tool", "{resp}");
        assert_eq!(resp["error"]["data"]["next_action"], "list_tools", "{resp}");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn mcp_repomap_bounds_bind_or_refuse_never_reinterpret() {
        // ADR-342: format json returned the full structured map
        // while max_tokens and priority dropped silently, and a
        // huge max_tokens overflowed the render char limit.
        // ADR-639: the json document is bounded by default, so
        // priority binds in it and refuses only beside
        // full:true, where it would be ignored.
        let root = mcp_temp_root("repomap-bounds");
        for args in [
            json!({"format": "json", "max_tokens": 10}),
            json!({"format": "json", "full": true, "priority": ["lib.rs"]}),
            json!({"full": true, "max_tokens": 10}),
            json!({"format": "json", "full": "yes"}),
        ] {
            let resp = call_tool(&root, "vibe_assembly_repomap", args);
            assert_eq!(resp["error"]["code"], -32602, "{resp}");
        }
        // Survivors: plain json, priority kept first in the
        // bounded json, exact full json, budgeted text, and a
        // huge budget saturates instead of panicking or
        // wrapping.
        for args in [
            json!({"format": "json"}),
            json!({"format": "json", "priority": ["lib.rs"]}),
            json!({"format": "json", "full": true}),
            json!({"full": true}),
            json!({"max_tokens": 64}),
            json!({"max_tokens": 18446744073709551615u64}),
        ] {
            let resp = call_tool(&root, "vibe_assembly_repomap", args);
            assert!(resp.get("error").is_none(), "{resp}");
            assert_eq!(resp["result"]["isError"], false, "{resp}");
        }
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn mcp_repomap_json_bounded_by_default_full_exact() {
        // ADR-639: format json returned the whole structured
        // map (10,741,444 text bytes on this repo). The
        // default now fits 8192 pretty-printed bytes with the
        // omission counted and full:true named; full:true is
        // exact, and a small map is unchanged.
        let root = mcp_temp_root("repomap-bounded");
        std::fs::create_dir_all(root.join("src")).unwrap();
        for i in 0..201 {
            let mut content = String::new();
            for j in 0..40 {
                content.push_str(&format!(
                    "pub fn func_{i}_{j}(x: i32) -> i32 {{ x + {j} }}\n"
                ));
            }
            std::fs::write(root.join(format!("src/mod{i:03}.rs")), content).unwrap();
        }
        let resp = call_tool(
            &root,
            "vibe_assembly_repomap",
            json!({"format": "json", "priority": ["src/mod200.rs"]}),
        );
        assert!(resp.get("error").is_none(), "{resp}");
        let text = resp["result"]["content"][0]["text"].as_str().unwrap();
        assert!(text.len() <= 8192, "bounded text is {} bytes", text.len());
        let doc: Value = serde_json::from_str(text).unwrap();
        assert_eq!(doc["totals"]["files"], 202);
        assert!(
            doc["document_omitted"]["files"]["dropped"]
                .as_u64()
                .unwrap()
                > 0
        );
        assert_eq!(
            doc["document_full"],
            "vibe_assembly_repomap with format json and full:true"
        );
        let priority_symbols = doc["files"]["src/mod200.rs"]["symbols"]
            .as_array()
            .unwrap()
            .len();
        assert!(
            (1..40).contains(&priority_symbols),
            "priority symbols {priority_symbols}"
        );

        let resp = call_tool(
            &root,
            "vibe_assembly_repomap",
            json!({"format": "json", "full": true}),
        );
        assert!(resp.get("error").is_none(), "{resp}");
        let text = resp["result"]["content"][0]["text"].as_str().unwrap();
        assert!(text.len() > 8192, "full text is {} bytes", text.len());
        assert!(text.contains("mod200.rs"), "full map truncated");
        assert!(!text.contains("document_omitted"), "full map bounded");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn mcp_list_blocks_bounded_by_default_full_exact() {
        // ADR-640: list_blocks returned every block of the
        // file (1,024,984 text bytes on this repo's largest
        // source file). The default now fits 8192
        // pretty-printed bytes keeping the file-order prefix
        // with the omission counted and full:true named;
        // full:true is the exact bare array, a non-boolean
        // full refuses, and a small file is unchanged.
        let root = mcp_temp_root("list-blocks-bounded");
        let mut content = String::new();
        for i in 0..201 {
            content.push_str(&format!(
                "pub fn func_{i}(x: i32) -> i32 {{\n    x + {i}\n}}\n"
            ));
        }
        std::fs::write(root.join("big.rs"), &content).unwrap();
        std::fs::write(root.join("small.rs"), "pub fn a() {}\n").unwrap();

        let resp = call_tool(
            &root,
            "vibe_assembly_list_blocks",
            json!({"file": "big.rs"}),
        );
        assert!(resp.get("error").is_none(), "{resp}");
        let text = resp["result"]["content"][0]["text"].as_str().unwrap();
        assert!(text.len() <= 8192, "bounded text is {} bytes", text.len());
        let doc: Value = serde_json::from_str(text).unwrap();
        assert_eq!(doc["file"], "big.rs");
        let total = doc["blocks_total"].as_u64().unwrap() as usize;
        let shown = doc["blocks_shown"].as_u64().unwrap() as usize;
        assert!(total > shown && shown > 0, "total {total} shown {shown}");
        assert_eq!(shown, doc["blocks"].as_array().unwrap().len());
        assert_eq!(doc["document_omitted"]["blocks"]["dropped"], total - shown);
        assert_eq!(
            doc["document_full"],
            "vibe_assembly_list_blocks with full:true"
        );
        assert_eq!(
            doc["blocks"][0]["signature"],
            "pub fn func_0(x: i32) -> i32 {"
        );

        let resp = call_tool(
            &root,
            "vibe_assembly_list_blocks",
            json!({"file": "big.rs", "full": true}),
        );
        assert!(resp.get("error").is_none(), "{resp}");
        let text = resp["result"]["content"][0]["text"].as_str().unwrap();
        assert!(text.len() > 8192, "full text is {} bytes", text.len());
        let full_doc: Value = serde_json::from_str(text).unwrap();
        assert_eq!(full_doc.as_array().unwrap().len(), total);
        assert!(!text.contains("document_omitted"), "full list bounded");

        let resp = call_tool(
            &root,
            "vibe_assembly_list_blocks",
            json!({"file": "big.rs", "full": "yes"}),
        );
        assert_eq!(resp["error"]["code"], -32602, "{resp}");

        let resp = call_tool(
            &root,
            "vibe_assembly_list_blocks",
            json!({"file": "small.rs"}),
        );
        assert!(resp.get("error").is_none(), "{resp}");
        let text = resp["result"]["content"][0]["text"].as_str().unwrap();
        let small: Value = serde_json::from_str(text).unwrap();
        assert!(small.is_array(), "small list gained a wrapper: {text}");
        assert!(!text.contains("document_omitted"), "small list bounded");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn mcp_graph_health_bounded_by_default_full_exact() {
        // ADR-641: graph_health bounded its row counts but
        // not its bytes (9,297 text bytes at the defaults on
        // this repo, past the 8192 every other default
        // document carries). The default now fits 8192
        // pretty-printed bytes with the omission counted and
        // full:true named; full:true is the exact unbounded
        // health document, a stated max count still binds
        // exactly, full beside a stated count or a non-boolean
        // full refuses, and a small graph is unchanged.
        let root = mcp_temp_root("graph-health-bounded");
        for i in 0..201 {
            std::fs::write(
                root.join(format!("module_with_a_longer_name_{i}.rs")),
                format!(
                    "fn unused_candidate_alpha_{i}() {{}}\nfn unused_candidate_beta_{i}() {{}}\nfn unused_candidate_gamma_{i}() {{}}\n"
                ),
            )
            .unwrap();
        }

        let resp = call_tool(&root, "vibe_assembly_graph_health", json!({}));
        assert!(resp.get("error").is_none(), "{resp}");
        let text = resp["result"]["content"][0]["text"].as_str().unwrap();
        assert!(text.len() <= 8192, "bounded text is {} bytes", text.len());
        let doc: Value = serde_json::from_str(text).unwrap();
        let candidates = &doc["dead_code_candidates"];
        let total = candidates["total"].as_u64().unwrap() as usize;
        let shown = candidates["shown"].as_u64().unwrap() as usize;
        assert!(total > 50, "total {total}");
        assert!(shown > 0 && shown < total, "shown {shown} total {total}");
        assert_eq!(shown, candidates["items"].as_array().unwrap().len());
        assert_eq!(
            candidates["omitted"].as_u64().unwrap() as usize,
            total - shown
        );
        assert_eq!(doc["document_budget_bytes"], 8192, "{doc}");
        assert_eq!(
            doc["document_full"], "vibe_assembly_graph_health with full:true",
            "{doc}"
        );
        assert_eq!(
            doc["document_omitted"]["dead_code_candidates"]["dropped"]
                .as_u64()
                .unwrap() as usize,
            total - shown
        );

        let resp = call_tool(&root, "vibe_assembly_graph_health", json!({"full": true}));
        assert!(resp.get("error").is_none(), "{resp}");
        let text = resp["result"]["content"][0]["text"].as_str().unwrap();
        assert!(text.len() > 8192, "full text is {} bytes", text.len());
        let full_doc: Value = serde_json::from_str(text).unwrap();
        assert_eq!(
            full_doc["dead_code_candidates"]["shown"].as_u64().unwrap() as usize,
            total
        );
        assert_eq!(full_doc["dead_code_candidates"]["omitted"], 0);
        assert!(!text.contains("document_omitted"), "full health bounded");

        // A stated count binds exactly, as before.
        let resp = call_tool(
            &root,
            "vibe_assembly_graph_health",
            json!({"max_candidates": 1}),
        );
        assert!(resp.get("error").is_none(), "{resp}");
        let doc = tool_doc(&resp);
        assert_eq!(doc["dead_code_candidates"]["shown"], 1, "{doc}");

        // full beside a stated count, and a non-boolean full,
        // refuse instead of one silently winning.
        for args in [
            json!({"full": true, "max_candidates": 1}),
            json!({"full": true, "max_cycles": 1}),
            json!({"full": "yes"}),
        ] {
            let resp = call_tool(&root, "vibe_assembly_graph_health", args.clone());
            assert_eq!(resp["error"]["code"], -32602, "{args} {resp}");
        }
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn mcp_repomap_priority_binds_or_refuses_never_silently_drops() {
        // ADR-356 bound the CLI --priority and left this MCP twin
        // dropping unmatched values in the render filter: a typo,
        // an empty entry, a directory, and an escaping path all
        // returned the unprioritised map at success, and the
        // ./-prefixed and absolute-under-root spellings that bind
        // on the CLI did not bind here either.
        let root = mcp_temp_root("repomap-priority");
        std::fs::create_dir_all(root.join("sub")).unwrap();
        std::fs::write(root.join("aaa.rs"), "pub fn aaa() {}\n").unwrap();
        std::fs::write(root.join("zzz.rs"), "pub fn zzz() {}\n").unwrap();

        // Survivors bind: every spelling the CLI binds puts
        // zzz.rs ahead of the alphabetical aaa.rs, a duplicate
        // entry binds once, and a null priority counts as
        // omitted (ADR-198).
        let absolute = root.join("zzz.rs").to_string_lossy().to_string();
        for priority in [
            json!(["zzz.rs"]),
            json!(["./zzz.rs"]),
            json!(["sub/../zzz.rs"]),
            json!([absolute]),
            json!(["zzz.rs", "zzz.rs"]),
        ] {
            let resp = call_tool(
                &root,
                "vibe_assembly_repomap",
                json!({"priority": priority}),
            );
            assert!(resp.get("error").is_none(), "{priority}: {resp}");
            let text = resp["result"]["content"][0]["text"].as_str().unwrap();
            let zzz = text.find("zzz.rs").expect("zzz.rs in map");
            let aaa = text.find("aaa.rs").expect("aaa.rs in map");
            assert!(zzz < aaa, "{priority} must bind: {text}");
        }
        let resp = call_tool(&root, "vibe_assembly_repomap", json!({"priority": null}));
        assert!(resp.get("error").is_none(), "{resp}");
        assert_eq!(resp["result"]["isError"], false, "{resp}");

        // Refusals name the stated value; a partial list refuses
        // whole rather than honouring the good half.
        let outside = root
            .parent()
            .unwrap()
            .join("va-mcp-priority-outside.rs")
            .to_string_lossy()
            .to_string();
        for priority in [
            json!(["typo.rs"]),
            json!([""]),
            json!(["sub"]),
            json!(["../zzz.rs"]),
            json!([outside]),
            json!(["zzz.rs", "typo.rs"]),
        ] {
            let resp = call_tool(
                &root,
                "vibe_assembly_repomap",
                json!({"priority": priority}),
            );
            assert_eq!(resp["error"]["code"], -32602, "{priority}: {resp}");
            let message = resp["error"]["message"].as_str().unwrap_or("");
            assert!(message.contains("`priority`"), "{priority}: {message}");
        }
        let resp = call_tool(
            &root,
            "vibe_assembly_repomap",
            json!({"priority": ["typo.rs"]}),
        );
        let message = resp["error"]["message"].as_str().unwrap_or("");
        assert!(message.contains("typo.rs"), "{message}");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn mcp_action_scoped_arguments_bind_or_refuse_never_drop() {
        // ADR-348: the action-dispatched tools dropped stated
        // arguments belonging to another action at success: a
        // roles get beside a set payload wrote nothing and said
        // nothing, runs list ignored its run_id, plan preview
        // beside plan_id ignored the stated steps.
        let root = mcp_temp_root("action-scoped");
        for (tool, args) in [
            (
                "vibe_assembly_agent_roles",
                json!({"action": "get", "roles": {"code": {"model": "m"}}}),
            ),
            (
                "vibe_assembly_agent_roles",
                json!({"action": "validate", "limits": {"max_steps": 5}}),
            ),
            (
                "vibe_assembly_agent_runs",
                json!({"action": "list", "run_id": "run-1"}),
            ),
            (
                "vibe_assembly_agent_runs",
                json!({"action": "status", "run_id": "run-1", "tail": 3}),
            ),
            (
                "vibe_assembly_agent_runs",
                json!({"action": "logs", "run_id": "run-1", "failure_category": "gate_failure"}),
            ),
            (
                "vibe_assembly_agent_runs",
                json!({"action": "cancel", "run_id": "run-1", "max_steps": 5}),
            ),
            ("vibe_assembly_agent_runs", json!({"action": "bogus"})),
            (
                "vibe_assembly_plan",
                json!({"action": "create", "plan_id": "plan-1", "steps": [{"role": "code", "task": "t"}]}),
            ),
            (
                "vibe_assembly_plan",
                json!({"action": "status", "plan_id": "plan-1", "only_next": true}),
            ),
            (
                "vibe_assembly_plan",
                json!({"action": "preview", "plan_id": "plan-1", "steps": [{"role": "code", "task": "t"}]}),
            ),
            (
                "vibe_assembly_plan",
                json!({"action": "cancel", "plan_id": "plan-1", "summary": "done"}),
            ),
            (
                "vibe_assembly_plan",
                json!({"action": "step", "plan_id": "plan-1", "reason": "why"}),
            ),
        ] {
            let resp = call_tool(&root, tool, args.clone());
            assert_eq!(resp["error"]["code"], -32602, "{tool} {args}: {resp}");
        }
        // The bogus runs action names the vocabulary, not a
        // missing run_id the caller would add and retry into
        // the same refusal (schema enum, handler as defense).
        let resp = call_tool(
            &root,
            "vibe_assembly_agent_runs",
            json!({"action": "bogus"}),
        );
        let message = resp["error"]["message"].as_str().unwrap_or("");
        assert!(message.contains("list"), "{resp}");
        // Survivors: each action with only its own arguments,
        // and a null argument counts as omitted (ADR-198).
        for (tool, args) in [
            ("vibe_assembly_agent_roles", json!({"action": "get"})),
            (
                "vibe_assembly_agent_roles",
                json!({"action": "get", "roles": null}),
            ),
            ("vibe_assembly_agent_runs", json!({"action": "list"})),
            (
                "vibe_assembly_plan",
                json!({"action": "create", "steps": [{"role": "code", "task": "t"}]}),
            ),
        ] {
            let resp = call_tool(&root, tool, args.clone());
            assert!(resp.get("error").is_none(), "{tool} {args}: {resp}");
        }
        // Nothing was written by the refused create-with-plan_id:
        // exactly the survivor plan exists.
        let plans = std::fs::read_dir(root.join(".ai/agent_runs"))
            .map(|entries| {
                entries
                    .filter_map(|entry| entry.ok())
                    .filter(|entry| entry.file_name().to_string_lossy().ends_with(".plan.json"))
                    .count()
            })
            .unwrap_or(0);
        assert_eq!(plans, 1, "refused calls must write nothing");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn mcp_offline_mock_refuses_stated_router_credentials() {
        // ADR-353: offline_mock beside a stated credential
        // discarded it at success on run_task, plan, and
        // chat_ask, and an empty credential beside a live call
        // became an empty bearer instead of refusing (the MCP
        // twin of ADR-347).
        // ADR-361: the survivor cases below execute real
        // offline-mock runs, which raise VIBE_ASSEMBLY_DEPTH
        // in this shared test process, so this test takes the
        // same run guard as every other run-executing test.
        // Without it, a guarded test starting a run in
        // parallel (or this test's own survivors) was refused
        // spuriously as nested: the CI flake from wave 268.
        let _guard = RUN_GUARD.lock().unwrap_or_else(|e| e.into_inner());
        let root = mcp_temp_root("offline-cred");
        let created = call_tool(
            &root,
            "vibe_assembly_plan",
            json!({"action": "create", "steps": [{"role": "code", "task": "t"}]}),
        );
        assert!(created.get("error").is_none(), "{created}");
        let plan_text = created["result"]["content"][0]["text"]
            .as_str()
            .unwrap_or("");
        let plan_doc: Value = serde_json::from_str(plan_text).unwrap();
        let plan_id = plan_doc["plan_id"].as_str().unwrap().to_string();

        for (tool, args, needle) in [
            (
                "vibe_assembly_run_task",
                json!({"task": "hi", "mode": "chat", "offline_mock": true, "router_token": "secret-token"}),
                "router_token",
            ),
            (
                "vibe_assembly_run_task",
                json!({"task": "hi", "mode": "chat", "offline_mock": true, "router_api_key": "secret-key"}),
                "router_api_key",
            ),
            (
                "vibe_assembly_plan",
                json!({"action": "preview", "steps": [{"role": "code", "task": "t"}], "offline_mock": true, "router_token": "secret-token"}),
                "router_token",
            ),
            (
                "vibe_assembly_plan",
                json!({"action": "run", "plan_id": plan_id, "offline_mock": true, "router_api_key": "secret-key"}),
                "router_api_key",
            ),
            (
                "vibe_assembly_chat_ask",
                json!({"question": "hi", "offline_mock": true, "router_token": "secret-token"}),
                "router_token",
            ),
            (
                "vibe_assembly_run_task",
                json!({"task": "hi", "mode": "chat", "router_token": ""}),
                "router_token",
            ),
            (
                "vibe_assembly_chat_ask",
                json!({"question": "hi", "router_api_key": "  "}),
                "router_api_key",
            ),
        ] {
            let resp = call_tool(&root, tool, args.clone());
            assert_eq!(resp["error"]["code"], -32602, "{tool} {args}: {resp}");
            let message = resp["error"]["message"].as_str().unwrap_or("");
            assert!(message.contains(needle), "{tool} {args}: {resp}");
            assert!(
                !message.contains("secret-"),
                "a refused credential must never echo: {resp}"
            );
        }
        // Nothing executed or appended: the plan is still
        // pending and no conversation exists.
        let status = call_tool(
            &root,
            "vibe_assembly_plan",
            json!({"action": "status", "plan_id": plan_id}),
        );
        let status_text = status["result"]["content"][0]["text"]
            .as_str()
            .unwrap_or("");
        assert!(status_text.contains("\"pending\""), "{status}");
        let chats = std::fs::read_dir(root.join(".ai/chats"))
            .map(|entries| entries.filter_map(|e| e.ok()).count())
            .unwrap_or(0);
        assert_eq!(chats, 0, "a refused chat_ask must create nothing");

        // Survivors: offline alone, a null credential counts
        // as omitted (ADR-198), chat_ask offline alone.
        for (tool, args) in [
            (
                "vibe_assembly_run_task",
                json!({"task": "hi", "mode": "chat", "offline_mock": true}),
            ),
            (
                "vibe_assembly_run_task",
                json!({"task": "hi", "mode": "chat", "offline_mock": true, "router_token": null}),
            ),
            (
                "vibe_assembly_chat_ask",
                json!({"question": "hi", "offline_mock": true}),
            ),
        ] {
            let resp = call_tool(&root, tool, args.clone());
            assert!(resp.get("error").is_none(), "{tool} {args}: {resp}");
            assert_eq!(resp["result"]["isError"], false, "{tool} {args}: {resp}");
        }
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn mcp_session_dag_and_diagnose_arguments_bind_or_refuse_never_drop() {
        // ADR-351: session_dag was the fourth action-dispatched
        // tool ADR-348 never reached, and diagnose documented its
        // command as ignored beside output: status beside a
        // node_id or summary, rollback beside a reason, compact
        // beside a node_id, and diagnose beside both command and
        // output all dropped the stated argument at success.
        let root = mcp_temp_root("dag-diagnose-scoped");
        for (tool, args) in [
            (
                "vibe_assembly_session_dag",
                json!({"action": "status", "node_id": 3}),
            ),
            (
                "vibe_assembly_session_dag",
                json!({"action": "status", "summary": "done"}),
            ),
            (
                "vibe_assembly_session_dag",
                json!({"action": "fork", "node_id": 0, "from_id": 0}),
            ),
            (
                "vibe_assembly_session_dag",
                json!({"action": "rollback", "reason": "why"}),
            ),
            (
                "vibe_assembly_session_dag",
                json!({"action": "compact", "from_id": 0, "to_id": 0, "summary": "s", "node_id": 0}),
            ),
            (
                "vibe_assembly_diagnose_blocks",
                json!({"command": "exit 0", "output": ""}),
            ),
        ] {
            let resp = call_tool(&root, tool, args.clone());
            assert_eq!(resp["error"]["code"], -32602, "{tool} {args}: {resp}");
        }
        // Survivors: each action with only its own arguments, a
        // null argument counts as omitted (ADR-198), and diagnose
        // with only one of command/output.
        for (tool, args) in [
            ("vibe_assembly_session_dag", json!({"action": "status"})),
            (
                "vibe_assembly_session_dag",
                json!({"action": "status", "node_id": null}),
            ),
            (
                "vibe_assembly_diagnose_blocks",
                json!({"command": "exit 0"}),
            ),
            ("vibe_assembly_diagnose_blocks", json!({"output": ""})),
        ] {
            let resp = call_tool(&root, tool, args.clone());
            assert!(resp.get("error").is_none(), "{tool} {args}: {resp}");
        }
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn mcp_session_rollback_on_empty_session_refuses() {
        // ADR-383: rollback with no node_id on an empty
        // session answered "Rolled back; new head is None" at
        // isError false and persisted an empty session.jsonl,
        // the MCP twin of the CLI invented node 0.
        let root = mcp_temp_root("empty-rollback");
        let resp = call_tool(
            &root,
            "vibe_assembly_session_dag",
            json!({"action": "rollback"}),
        );
        assert!(resp.get("error").is_some(), "{resp}");
        assert!(
            resp["error"]["message"]
                .as_str()
                .is_some_and(|m| m.contains("empty")),
            "{resp}"
        );
        assert!(
            !root.join(".ai/session.jsonl").exists(),
            "a refused rollback plants no session file"
        );
        // Survivor: a session with nodes still rolls back.
        std::fs::write(
            root.join(".ai/session.jsonl"),
            "{\"id\":1,\"parents\":[],\"label\":\"prompt\",\"content_hash\":0,\"state_hash\":0}\n{\"id\":2,\"parents\":[1],\"label\":\"thought\",\"content_hash\":0,\"state_hash\":0}\n",
        )
        .unwrap();
        let resp = call_tool(
            &root,
            "vibe_assembly_session_dag",
            json!({"action": "rollback"}),
        );
        assert!(resp.get("error").is_none(), "{resp}");
        assert_eq!(resp["result"]["isError"], false, "{resp}");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn mcp_probe_compose_empty_verification_command_refuses() {
        // ADR-384: propose_probe_compose took a stated empty
        // verification_command where tournament_step and
        // diagnose_blocks refuse theirs, ran the empty shell,
        // and recorded a passed verification node on the fast
        // path. The stated empty command refuses by name and
        // records nothing; a real command still verifies.
        let root = mcp_temp_root("probe-empty-command");
        for command in ["", "   "] {
            let resp = call_tool(
                &root,
                "vibe_assembly_propose_probe_compose",
                json!({"verification_command": command}),
            );
            assert_eq!(resp["error"]["code"], -32602, "{resp}");
            assert!(
                resp["error"]["message"]
                    .as_str()
                    .is_some_and(|m| m.contains("verification_command")),
                "{resp}"
            );
        }
        assert!(
            !root.join(".ai/session.jsonl").exists(),
            "a refused verification records no session node"
        );
        let resp = call_tool(
            &root,
            "vibe_assembly_propose_probe_compose",
            json!({"verification_command": "exit 0"}),
        );
        assert!(resp.get("error").is_none(), "{resp}");
        assert_eq!(resp["result"]["isError"], false, "{resp}");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn mcp_unknown_or_mistyped_arguments_refuse_instead_of_defaulting() {
        // ADR-179: a typo'd `offline_mok` used to be ignored and
        // the run went live; `max_steps: "5"` silently defaulted.
        let _guard = RUN_GUARD.lock().unwrap_or_else(|e| e.into_inner());
        let root = mcp_temp_root("arg-validation");
        for (tool, args) in [
            (
                "vibe_assembly_run_task",
                json!({"task": "hi", "offline_mok": true}),
            ),
            (
                "vibe_assembly_run_task",
                json!({"task": "hi", "max_steps": "5"}),
            ),
            (
                "vibe_assembly_run_task",
                json!({"task": "hi", "max_steps": -1}),
            ),
            (
                "vibe_assembly_run_task",
                json!({"task": "hi", "mode": "bogus"}),
            ),
            ("vibe_assembly_agent_doctor", json!({"probe": "yes"})),
            ("vibe_assembly_agent_doctor", json!({"bogus": 1})),
            (
                "vibe_assembly_agent_runs",
                json!({"action": "status", "run_id": 42}),
            ),
        ] {
            let resp = call_tool(&root, tool, args);
            assert_eq!(resp["error"]["code"], -32602, "{tool}: {resp}");
        }
        // The advertised schema states the same rule.
        let catalog = tool_catalog();
        for entry in catalog.as_array().unwrap() {
            assert_eq!(
                entry["inputSchema"]["additionalProperties"], false,
                "{}",
                entry["name"]
            );
        }
        // A well-formed call still works.
        let ok = call_tool(
            &root,
            "vibe_assembly_run_task",
            json!({"task": "hi", "offline_mock": true}),
        );
        assert_eq!(ok["result"]["isError"], false, "{ok}");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn mcp_paths_are_confined_to_the_workspace() {
        let root = mcp_temp_root("confine");
        for evil in [
            "../outside.rs",
            "lib.rs:stream",
            "C:escape.rs",
            "C:/Windows/system32/config/SAM",
        ] {
            let resp = call_tool(&root, "vibe_assembly_list_blocks", json!({ "file": evil }));
            assert_eq!(
                resp["error"]["code"], -32602,
                "{evil} must be rejected: {resp}"
            );
        }
        let ok = call_tool(
            &root,
            "vibe_assembly_list_blocks",
            json!({ "file": "lib.rs" }),
        );
        assert_eq!(ok["result"]["isError"], false);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn mcp_workspace_guard_refuses_bound_allows_discovery_creates_nothing() {
        // ADR-165: parity with the CLI guard (ADR-163). Every
        // workspace-bound tool outside a workspace refuses with
        // next_action init_workspace and the exact fix, creating
        // nothing; discovery tools work; after `init .` the same
        // server (same start dir) picks the workspace up.
        let bare = mcp_bare_root("guard");
        std::fs::write(bare.join("lib.rs"), "pub fn a() -> u32 {\n    1\n}\n").unwrap();
        let bound: Vec<(&str, Value)> = vec![
            ("vibe_assembly_list_blocks", json!({"file": "lib.rs"})),
            (
                "vibe_assembly_patch_block",
                json!({"file": "lib.rs", "target_hash": "0000", "replacement": "pub fn a() -> u32 {\n    2\n}"}),
            ),
            ("vibe_assembly_session_dag", json!({"action": "status"})),
            (
                "vibe_assembly_session_dag",
                json!({"action": "compact", "from_id": 0, "to_id": 0, "summary": "s"}),
            ),
            (
                "vibe_assembly_run_task",
                json!({"task": "do it", "offline_mock": true}),
            ),
            ("vibe_assembly_agent_runs", json!({"action": "list"})),
            (
                "vibe_assembly_plan",
                json!({"action": "status", "plan_id": "plan-x"}),
            ),
            ("vibe_assembly_repomap", json!({})),
            (
                "vibe_assembly_diagnose_blocks",
                json!({"output": "error: x"}),
            ),
            ("vibe_assembly_tournament_step", json!({"candidates": []})),
            ("vibe_assembly_propose_probe_compose", json!({})),
            ("vibe_assembly_query_experience", json!({})),
            ("vibe_assembly_chat_list", json!({})),
            ("vibe_assembly_chat_show", json!({"chat_id": "chat-x"})),
            (
                "vibe_assembly_chat_ask",
                json!({"question": "hi", "offline_mock": true}),
            ),
            (
                "vibe_assembly_sync_export",
                json!({"path": "b.va-sync.jsonl"}),
            ),
            (
                "vibe_assembly_sync_inspect",
                json!({"path": "b.va-sync.jsonl"}),
            ),
            (
                "vibe_assembly_sync_import",
                json!({"path": "b.va-sync.jsonl", "confirm": true}),
            ),
            ("vibe_assembly_graph_health", json!({})),
            (
                "vibe_assembly_orient",
                json!({"query": "a", "budget_bytes": 4000}),
            ),
            (
                "vibe_assembly_prior_art",
                json!({"query": "receipted orientation"}),
            ),
            (
                "vibe_assembly_record_incident",
                json!({"signature": "x", "symptom": "x", "root_cause": "x", "verified_fix": "x", "regression_guard": "x"}),
            ),
            (
                "vibe_assembly_agent_roles",
                json!({"action": "set", "roles": {"boss": {"model": "m"}}}),
            ),
            (
                "vibe_assembly_agent_doctor",
                json!({"local_offer": "decline"}),
            ),
        ];
        for (name, args) in &bound {
            assert!(mcp_tool_requires_workspace(name, args), "{name} {args}");
            let resp = call_tool(&bare, name, args.clone());
            let err = &resp["error"];
            assert_eq!(err["data"]["kind"], "no_workspace", "{name}: {resp}");
            assert_eq!(err["data"]["next_action"], "init_workspace", "{name}");
            let detail = err["data"]["next_action_detail"].as_str().unwrap();
            assert!(detail.contains("init ."), "{name}: {detail}");
            assert!(
                detail.contains(&bare.display().to_string()),
                "{name}: {detail}"
            );
            assert!(detail.contains("nothing was created"), "{name}: {detail}");
        }
        // Nothing created, the one pre-existing file untouched.
        assert!(!bare.join(".ai").exists(), "guard created .ai/");
        assert_eq!(
            std::fs::read_to_string(bare.join("lib.rs")).unwrap(),
            "pub fn a() -> u32 {\n    1\n}\n"
        );
        assert_eq!(std::fs::read_dir(&bare).unwrap().count(), 1);

        // Discovery works anywhere (Router-touching tools are
        // classified, not called: no network in a unit test).
        for name in [
            "vibe_assembly_router_models",
            "vibe_assembly_recommend_models",
        ] {
            assert!(!mcp_tool_requires_workspace(name, &json!({})), "{name}");
        }
        let judge = call_tool(
            &bare,
            "vibe_assembly_judge_diff",
            json!({"diff": "--- a/x.rs\n+++ b/x.rs\n@@ -1 +1 @@\n-pub fn a() {}\n+pub fn a() { }\n"}),
        );
        assert_eq!(judge["result"]["isError"], false, "{judge}");
        let combo = call_tool(
            &bare,
            "vibe_assembly_auto_combo",
            json!({"models": ["m1", "m2"]}),
        );
        assert_eq!(combo["result"]["isError"], false, "{combo}");
        let dry = call_tool(
            &bare,
            "vibe_assembly_computer_use_dry_run",
            json!({"actions": [{"type": "screenshot"}]}),
        );
        assert_eq!(dry["result"]["isError"], false, "{dry}");
        let roles = call_tool(&bare, "vibe_assembly_agent_roles", json!({"action": "get"}));
        assert_eq!(tool_doc(&roles)["file_exists"], false, "{roles}");
        let validate = call_tool(
            &bare,
            "vibe_assembly_agent_roles",
            json!({"action": "validate"}),
        );
        assert_eq!(tool_doc(&validate)["file_exists"], false, "{validate}");
        // Doctor reports the missing workspace instead of refusing.
        let doctor = call_tool(&bare, "vibe_assembly_agent_doctor", json!({}));
        let doc = tool_doc(&doctor);
        assert_eq!(doc["failed"], true, "{doc}");
        assert_eq!(doc["next_action"], "init_workspace", "{doc}");
        assert!(
            doc["next_action_detail"]
                .as_str()
                .unwrap()
                .contains("init ."),
            "{doc}"
        );
        assert!(!bare.join(".ai").exists(), "discovery created .ai/");

        // An unknown tool earns the unknown-tool error, not init.
        let unknown = call_tool(&bare, "vibe_assembly_nope", json!({}));
        assert_eq!(unknown["error"]["code"], -32601, "{unknown}");

        // After init (here: .ai/ appears), the same start dir works
        // with no server restart.
        std::fs::create_dir_all(bare.join(".ai")).unwrap();
        let blocks = call_tool(
            &bare,
            "vibe_assembly_list_blocks",
            json!({"file": "lib.rs"}),
        );
        assert_eq!(blocks["result"]["isError"], false, "{blocks}");
        let _ = std::fs::remove_dir_all(&bare);
    }

    #[test]
    fn mcp_ambiguous_short_hash_is_rejected_not_first_match() {
        // Birthday-search two distinct blocks whose 16-bit short hashes collide.
        let mut seen: std::collections::HashMap<u16, String> = std::collections::HashMap::new();
        let mut collision: Option<(String, String, u16)> = None;
        for i in 0..20_000u32 {
            let body = format!("pub fn f{i}() -> u32 {{\n    {i}\n}}");
            let lines: Vec<&str> = body.lines().collect();
            let short = (va_harness::patcher::hash_block(&lines) >> 48) as u16;
            if let Some(prev) = seen.get(&short) {
                if prev != &body {
                    collision = Some((prev.clone(), body.clone(), short));
                    break;
                }
            } else {
                seen.insert(short, body);
            }
        }
        let (a, b, short) = collision.expect("a 16-bit collision within 20k samples");
        // No blank separator: each body segments into exactly one block, so
        // the block hashes equal the body hashes searched above.
        let source = format!("{a}\n{b}\n");
        let blocks = segment_blocks(&source);
        assert_eq!(blocks.len(), 2, "premise: two independent blocks");
        let tag = format!("{short:04X}");
        assert_eq!(
            parse_hash_val(&tag, &source),
            None,
            "ambiguous short hash must fail closed"
        );
        let unique_source = format!("{a}\n");
        assert!(parse_hash_val(&tag, &unique_source).is_some());
    }

    #[test]
    fn mcp_compact_persists_a_dag_node() {
        let root = mcp_temp_root("compact");
        let session_path = root.join(".ai").join("session.jsonl");
        let mut session = Session::new();
        // push chains off the committed head, so commit after every node.
        session.push(NodeKind::Prompt {
            role: "user".into(),
            text: "task".into(),
        });
        session.commit().unwrap();
        session.push(NodeKind::Thought {
            text: "plan".into(),
        });
        session.commit().unwrap();
        session.push(NodeKind::Verification {
            passed: true,
            detail: "baseline".into(),
        });
        session.commit().unwrap();
        std::fs::write(&session_path, session.to_jsonl()).unwrap();

        let resp = call_tool(
            &root,
            "vibe_assembly_session_dag",
            json!({ "action": "compact", "from_id": 1, "to_id": 2, "summary": "s" }),
        );
        assert_eq!(resp["result"]["isError"], false, "{resp}");
        let persisted = std::fs::read_to_string(&session_path).unwrap();
        assert!(
            persisted.contains("\"type\":\"compacted\""),
            "compact must persist a DAG node, not just mutate a local surface; file:\n{persisted}"
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn test_mcp_auto_combo_call() {
        let req = json!({
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {
                "name": "vibe_assembly_auto_combo",
                "arguments": {
                    "models": ["claude-opus", "qwen3-coder", "deepseek-r1", "gemini-flash"]
                }
            }
        })
        .to_string();

        let bare = mcp_bare_root("auto-combo");
        let resp_str = handle_mcp_request(&req, &bare).expect("must produce response");
        let resp: Value = serde_json::from_str(&resp_str).unwrap();
        assert_eq!(resp["result"]["isError"], false);
        let text = resp["result"]["content"][0]["text"].as_str().unwrap();
        assert!(text.contains("boss"));
        assert!(text.contains("code"));
    }

    #[test]
    fn test_mcp_repomap_call() {
        let req = json!({
            "jsonrpc": "2.0",
            "id": 5,
            "method": "tools/call",
            "params": {
                "name": "vibe_assembly_repomap",
                "arguments": {
                    "max_tokens": 512
                }
            }
        })
        .to_string();

        let root = mcp_temp_root("repomap");
        let resp_str = handle_mcp_request(&req, &root).expect("must produce response");
        let resp: Value = serde_json::from_str(&resp_str).unwrap();
        assert_eq!(resp["result"]["isError"], false);
    }

    #[test]
    fn test_mcp_diagnose_blocks_call() {
        let sample_output = "error[E0432]: unresolved import `foo`\n --> src/sample.rs:10:5\n";
        let req = json!({
            "jsonrpc": "2.0",
            "id": 6,
            "method": "tools/call",
            "params": {
                "name": "vibe_assembly_diagnose_blocks",
                "arguments": {
                    "output": sample_output
                }
            }
        })
        .to_string();

        let root = mcp_temp_root("diagnose");
        let resp_str = handle_mcp_request(&req, &root).expect("must produce response");
        let resp: Value = serde_json::from_str(&resp_str).unwrap();
        // ADR-336: the supplied output states an error that
        // pins nothing here; that is an error result naming
        // the count, not a clean "no diagnostics".
        assert_eq!(resp["result"]["isError"], true);
        let text = resp["result"]["content"][0]["text"].as_str().unwrap();
        assert!(text.contains("1 error diagnostic(s)"), "{text}");

        // A command that fails with unparseable output is an
        // error result carrying its exit code; a clean
        // command stays a clean result.
        for (command, is_error, needle) in [
            ("exit 3", true, "exited 3"),
            ("exit 0", false, "No compiler diagnostics"),
        ] {
            let resp = call_tool(
                &root,
                "vibe_assembly_diagnose_blocks",
                json!({"command": command}),
            );
            assert_eq!(resp["result"]["isError"], is_error, "{command}: {resp}");
            let text = resp["result"]["content"][0]["text"].as_str().unwrap();
            assert!(text.contains(needle), "{command}: {text}");
        }
    }

    /// Parse the JSON document a tool returns as its text content.
    fn tool_doc(resp: &Value) -> Value {
        let text = resp["result"]["content"][0]["text"].as_str().unwrap();
        serde_json::from_str(text).unwrap()
    }

    #[test]
    fn mcp_agent_roles_get_set_validate_round_trip() {
        let root = mcp_temp_root("roles");
        let get = call_tool(&root, "vibe_assembly_agent_roles", json!({"action": "get"}));
        assert_eq!(get["result"]["isError"], false);
        let doc = tool_doc(&get);
        assert_eq!(doc["file_exists"], false);
        assert_eq!(doc["limits"]["max_steps"], 50);
        assert_eq!(doc["limits"]["max_depth"], 1);

        let set = call_tool(
            &root,
            "vibe_assembly_agent_roles",
            json!({
                "action": "set",
                "roles": {
                    "boss": {"model": "gpt-5.2", "effort": "high"},
                    "code": {"model": "claude-sonnet-4.6"}
                },
                "limits": {"max_cost_micros": 123}
            }),
        );
        assert_eq!(set["result"]["isError"], false);
        let doc = tool_doc(&set);
        assert_eq!(doc["file_exists"], true);
        assert_eq!(doc["roles"]["boss"]["model"], "gpt-5.2");
        assert_eq!(doc["roles"]["boss"]["effort"], "high");
        assert_eq!(doc["roles"]["code"]["effort"], "auto");
        assert_eq!(doc["limits"]["max_cost_micros"], 123);

        // The file on disk parses with the strict validator.
        let on_disk = std::fs::read_to_string(root.join(".ai").join("agent_roles.json")).unwrap();
        assert!(on_disk.contains("gpt-5.2"));

        // Unknown role is a clean -32602, and the file is untouched.
        let bad = call_tool(
            &root,
            "vibe_assembly_agent_roles",
            json!({"action": "set", "roles": {"wizard": {"model": "x"}}}),
        );
        assert_eq!(bad["error"]["code"], -32602);

        // No Router in the test sandbox: validation degrades to
        // "unvalidated", it does not fail.
        let validate = call_tool(
            &root,
            "vibe_assembly_agent_roles",
            json!({"action": "validate"}),
        );
        assert_eq!(validate["result"]["isError"], false);
        let doc = tool_doc(&validate);
        assert_eq!(doc["router_reachable"], false);
        assert_eq!(doc["results"].as_array().unwrap().len(), 2);
        assert!(doc["results"]
            .as_array()
            .unwrap()
            .iter()
            .all(|r| r["status"] == "unvalidated"));
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn mcp_router_models_unreachable_is_a_clean_error() {
        let root = mcp_temp_root("router-models");
        let resp = call_tool(
            &root,
            "vibe_assembly_router_models",
            json!({"free_only": true}),
        );
        // ADR-152: structured, with the fix riding in `data` — a
        // cold agent must not guess the endpoint from prose.
        assert_eq!(resp["error"]["data"]["code"], "router_unreachable");
        assert!(resp["error"]["message"]
            .as_str()
            .unwrap()
            .contains("/v1/models"));
        assert!(resp["error"]["data"]["fix"]
            .as_str()
            .unwrap()
            .contains("--offline-mock"));
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn mcp_run_task_offline_mock_chat_returns_an_answer() {
        let _guard = RUN_GUARD.lock().unwrap_or_else(|e| e.into_inner());
        let root = mcp_temp_root("run-task");
        let resp = call_tool(
            &root,
            "vibe_assembly_run_task",
            json!({"task": "what does this repo do?", "mode": "chat", "offline_mock": true}),
        );
        assert_eq!(resp["result"]["isError"], false);
        let doc = tool_doc(&resp);
        assert_eq!(doc["status"], "ok");
        assert_eq!(doc["mode"], "chat");
        assert!(doc["answer"].as_str().unwrap().contains("Offline mock"));
        assert_eq!(doc["cost_micros"], 0);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn mcp_run_task_returns_the_event_log_without_streaming() {
        let _guard = RUN_GUARD.lock().unwrap_or_else(|e| e.into_inner());
        let root = mcp_temp_root("run-task-events");
        let resp = call_tool(
            &root,
            "vibe_assembly_run_task",
            json!({"task": "what does this repo do?", "mode": "chat", "offline_mock": true}),
        );
        assert_eq!(resp["result"]["isError"], false);
        let doc = tool_doc(&resp);
        assert_eq!(doc["status"], "ok");
        let events = doc["events"].as_array().expect("events in the result");
        assert!(
            events.iter().any(|e| e["type"] == "run_started"),
            "log must carry run_started: {events:?}"
        );
        assert!(
            events.iter().any(|e| e["type"] == "run_finished"),
            "log must carry run_finished: {events:?}"
        );
        // ADR-630: a short log is whole and states no
        // omission fields.
        assert!(doc.get("events_dropped").is_none(), "{doc}");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn mcp_agent_runs_logs_default_is_bounded_and_tail_is_exact() {
        // ADR-630: the default logs read returned the whole
        // log (404-event fixture measured 99,004 bytes on
        // the shipped binary; the file cap is 64 MiB). The
        // default now states the newest events inside the
        // 8192-byte budget with the omission counted and
        // the exact retrieval named; an explicit tail is
        // honoured exactly, unbounded.
        use va_harness::agent_runs::{save_record, RunRecord};
        let root = mcp_temp_root("logs-bounded");
        save_record(&root, &RunRecord::new("run-logs-bounded", "task", "code")).unwrap();
        let mut lines = String::new();
        for step in 1..=404u32 {
            lines.push_str(&format!(
                "{{\"run_id\":\"run-logs-bounded\",\"step\":{step},\"at_ms\":{},\"type\":\"verification\",\"command\":\"cargo test --workspace --no-fail-fast\",\"passed\":true,\"duration_ms\":1200}}\n",
                (u64::from(step) + 1) * 1000
            ));
        }
        std::fs::write(
            root.join(".ai")
                .join("agent_runs")
                .join("run-logs-bounded.events.jsonl"),
            lines,
        )
        .unwrap();
        let resp = call_tool(
            &root,
            "vibe_assembly_agent_runs",
            json!({"action": "logs", "run_id": "run-logs-bounded"}),
        );
        assert_eq!(resp["result"]["isError"], false, "{resp}");
        let doc = tool_doc(&resp);
        let shown = doc["events"].as_array().unwrap();
        let shown_bytes = serde_json::to_string_pretty(&doc["events"]).unwrap().len();
        assert!(
            shown_bytes <= 8192,
            "default logs events {shown_bytes} bytes over budget"
        );
        assert_eq!(doc["events_total"], 404, "{doc}");
        assert_eq!(doc["events_shown"], shown.len(), "{doc}");
        assert_eq!(doc["events_dropped"], 404 - shown.len(), "{doc}");
        assert_eq!(doc["events_budget_bytes"], 8192, "{doc}");
        assert!(
            doc["events_full_log"]
                .as_str()
                .unwrap()
                .contains("explicit tail"),
            "{doc}"
        );
        assert_eq!(shown.last().unwrap()["step"], 404, "newest event kept");
        assert!(
            shown.first().unwrap()["step"].as_u64().unwrap() > 0,
            "oldest events are the dropped ones"
        );
        // An explicit tail is exact, even past the budget.
        let resp = call_tool(
            &root,
            "vibe_assembly_agent_runs",
            json!({"action": "logs", "run_id": "run-logs-bounded", "tail": 404}),
        );
        let doc = tool_doc(&resp);
        assert_eq!(doc["events"].as_array().unwrap().len(), 404, "{doc}");
        assert!(doc.get("events_dropped").is_none(), "{doc}");
        let _ = std::fs::remove_dir_all(&root);
    }
    #[test]
    fn mcp_plan_documents_default_bounded_full_exact() {
        // ADR-637: every plan document was unbounded
        // (seeded 50-step fixture on the shipped binary:
        // preview JSON 147,822 bytes, record JSON 26,395).
        // Create/status/preview now fit 8192
        // pretty-printed bytes by default with the
        // omission counted and the exact retrieval named;
        // full:true returns the exact document, and a
        // small plan is byte-identical either way.
        let root = mcp_temp_root("plan-bounded");
        let task = "t".repeat(389);
        let steps: Vec<Value> = (1..=50)
            .map(|i| json!({"id": format!("step-{i}"), "role": "code", "task": task}))
            .collect();
        let resp = call_tool(
            &root,
            "vibe_assembly_plan",
            json!({"action": "create", "steps": steps}),
        );
        assert!(resp.get("error").is_none(), "{resp}");
        let text = resp["result"]["content"][0]["text"].as_str().unwrap();
        assert!(
            text.len() <= 8192,
            "bounded plan create {} bytes over budget",
            text.len()
        );
        let doc = tool_doc(&resp);
        let plan_id = doc["plan_id"].as_str().unwrap().to_string();
        assert_eq!(doc["next_action"], "run_plan", "{doc}");
        assert_eq!(doc["steps"].as_array().unwrap().len(), 50, "{doc}");
        assert!(
            !doc["document_omitted"].as_object().unwrap().is_empty(),
            "{doc}"
        );
        assert!(
            doc["document_full"]
                .as_str()
                .unwrap()
                .contains(&format!("plan_id={plan_id} full:true")),
            "{doc}"
        );
        // Status bounded the same way; full:true exact.
        let resp = call_tool(
            &root,
            "vibe_assembly_plan",
            json!({"action": "status", "plan_id": plan_id}),
        );
        let text = resp["result"]["content"][0]["text"].as_str().unwrap();
        assert!(
            text.len() <= 8192,
            "bounded plan status {} bytes",
            text.len()
        );
        let resp = call_tool(
            &root,
            "vibe_assembly_plan",
            json!({"action": "status", "plan_id": plan_id, "full": true}),
        );
        let doc = tool_doc(&resp);
        assert!(doc.get("document_omitted").is_none(), "{doc}");
        assert_eq!(doc["steps"][0]["task"], task, "{doc}");
        assert_eq!(doc["steps"][49]["task"], task, "{doc}");
        // Preview bounded; full:true exact.
        let resp = call_tool(
            &root,
            "vibe_assembly_plan",
            json!({"action": "preview", "plan_id": plan_id, "offline_mock": true}),
        );
        assert!(resp.get("error").is_none(), "{resp}");
        let text = resp["result"]["content"][0]["text"].as_str().unwrap();
        assert!(
            text.len() <= 8192,
            "bounded plan preview {} bytes over budget",
            text.len()
        );
        let doc = tool_doc(&resp);
        assert!(
            !doc["document_omitted"].as_object().unwrap().is_empty(),
            "{doc}"
        );
        let resp = call_tool(
            &root,
            "vibe_assembly_plan",
            json!({"action": "preview", "plan_id": plan_id, "offline_mock": true, "full": true}),
        );
        let doc = tool_doc(&resp);
        assert!(doc.get("document_omitted").is_none(), "{doc}");
        assert_eq!(doc["steps"].as_array().unwrap().len(), 50, "{doc}");
        // A small plan is byte-identical either way.
        let resp = call_tool(
            &root,
            "vibe_assembly_plan",
            json!({"action": "create", "steps": [{"role": "code", "task": "fix it"}]}),
        );
        let doc = tool_doc(&resp);
        assert!(doc.get("document_omitted").is_none(), "{doc}");
        let small_id = doc["plan_id"].as_str().unwrap().to_string();
        let bounded = call_tool(
            &root,
            "vibe_assembly_plan",
            json!({"action": "status", "plan_id": small_id}),
        );
        let full = call_tool(
            &root,
            "vibe_assembly_plan",
            json!({"action": "status", "plan_id": small_id, "full": true}),
        );
        assert_eq!(
            bounded["result"]["content"][0]["text"],
            full["result"]["content"][0]["text"]
        );
        let _ = std::fs::remove_dir_all(&root);
    }
    #[test]
    fn mcp_agent_runs_status_and_summary_default_bounded_full_exact() {
        // ADR-631: default status/summary documents were
        // unbounded (seeded fixture on the shipped binary:
        // status 36,121 bytes, summary 15,982). The default
        // now fits 8192 pretty-printed bytes with the
        // omission counted and the exact retrieval named;
        // full:true returns the exact document, and
        // compact beside full refuses instead of guessing
        // a budget.
        use va_harness::agent_runs::{save_record, RunCheckpoint, RunRecord, RunStatus};
        let root = mcp_temp_root("status-summary-bounded");
        let mut record = RunRecord::new(
            "run-doc-bounded",
            "refactor the module ".repeat(240),
            "code",
        );
        record.status = RunStatus::Ok;
        record.finished_at_ms = Some(record.started_at_ms);
        record.steps = 200;
        record.patches = 200;
        record.current_step = 200;
        record.files_touched = (0..200)
            .map(|i| format!("crates/module-{i:03}/src/component_file_{i:03}.rs"))
            .collect();
        record.checkpoints = (0..200)
            .map(|i| RunCheckpoint {
                step: i + 1,
                session_head: Some(u64::from(i) + 1),
                at_ms: record.started_at_ms + u64::from(i) * 1000,
            })
            .collect();
        save_record(&root, &record).unwrap();
        for action in ["status", "summary"] {
            let resp = call_tool(
                &root,
                "vibe_assembly_agent_runs",
                json!({"action": action, "run_id": "run-doc-bounded"}),
            );
            assert_eq!(resp["result"]["isError"], false, "{action}: {resp}");
            let doc = tool_doc(&resp);
            let bytes = serde_json::to_string_pretty(&doc).unwrap().len();
            assert!(bytes <= 8192, "{action} default {bytes} bytes over budget");
            assert_eq!(doc["run_id"], "run-doc-bounded", "{action}: {doc}");
            assert_eq!(doc["document_budget_bytes"], 8192, "{action}: {doc}");
            assert!(
                doc["document_full_bytes"].as_u64().unwrap() > 8192,
                "{action}: {doc}"
            );
            assert!(
                doc["document_full"].as_str().unwrap().contains("full:true"),
                "{action}: {doc}"
            );
            assert!(
                !doc["document_omitted"].as_object().unwrap().is_empty(),
                "{action}: {doc}"
            );
            // full:true is exact: whole files/checkpoints
            // where the surface states them, no omission
            // fields.
            let resp = call_tool(
                &root,
                "vibe_assembly_agent_runs",
                json!({"action": action, "run_id": "run-doc-bounded", "full": true}),
            );
            assert_eq!(resp["result"]["isError"], false, "{action} full: {resp}");
            let doc = tool_doc(&resp);
            assert!(
                doc.get("document_omitted").is_none(),
                "{action} full: {doc}"
            );
            assert_eq!(
                doc["files_touched"].as_array().unwrap().len(),
                200,
                "{action} full: {doc}"
            );
            if action == "status" {
                assert_eq!(doc["checkpoints"].as_array().unwrap().len(), 200);
                assert!(doc["task"].as_str().unwrap().len() > 4000);
            }
        }
        // compact and full state opposite budgets: refuse.
        let resp = call_tool(
            &root,
            "vibe_assembly_agent_runs",
            json!({"action": "summary", "run_id": "run-doc-bounded", "compact": true, "full": true}),
        );
        assert_eq!(resp["error"]["code"], -32602, "{resp}");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn mcp_agent_runs_list_default_bounded_full_exact() {
        // ADR-632: the runs list grew with the registry
        // unbounded (seeded fixture on the shipped binary:
        // 201 runs, MCP list 109,393 pretty-printed bytes).
        // The default now fits 8192 bytes keeping the newest
        // runs by created_at_ms (rows are id-sorted, so array
        // order is not age), omission counted, exact
        // retrieval named; full:true returns every row.
        use va_harness::agent_runs::{save_record, RunRecord, RunStatus};
        let root = mcp_temp_root("list-bounded");
        for i in 0..60u64 {
            // Id order reverses age order on purpose: the
            // newest run sorts first by id.
            let mut record =
                RunRecord::new(format!("run-list-{:03}", 59 - i), "do a thing", "code");
            record.status = RunStatus::Ok;
            record.created_at_ms = 1_700_000_000_000 + i * 1000;
            record.started_at_ms = record.created_at_ms;
            record.finished_at_ms = Some(record.created_at_ms + 50);
            record.last_heartbeat_ms = record.created_at_ms + 50;
            save_record(&root, &record).unwrap();
        }
        let resp = call_tool(&root, "vibe_assembly_agent_runs", json!({"action": "list"}));
        assert_eq!(resp["result"]["isError"], false, "{resp}");
        let doc = tool_doc(&resp);
        let bytes = serde_json::to_string_pretty(&doc).unwrap().len();
        assert!(bytes <= 8192, "list default {bytes} bytes over budget");
        let rows = doc["runs"].as_array().unwrap();
        assert!(!rows.is_empty() && rows.len() < 60, "{doc}");
        assert!(
            rows.iter().any(|row| row["run_id"] == "run-list-000"),
            "newest run kept: {doc}"
        );
        assert!(
            !rows.iter().any(|row| row["run_id"] == "run-list-059"),
            "oldest run shed: {doc}"
        );
        assert_eq!(doc["document_budget_bytes"], 8192, "{doc}");
        assert!(doc["document_full_bytes"].as_u64().unwrap() > 8192, "{doc}");
        assert!(
            doc["document_full"].as_str().unwrap().contains("full:true"),
            "{doc}"
        );
        assert_eq!(
            doc["document_omitted"]["runs"]["dropped"].as_u64().unwrap() as usize,
            60 - rows.len(),
            "{doc}"
        );
        // full:true is exact: every row, no omission fields.
        let resp = call_tool(
            &root,
            "vibe_assembly_agent_runs",
            json!({"action": "list", "full": true}),
        );
        let doc = tool_doc(&resp);
        assert_eq!(doc["runs"].as_array().unwrap().len(), 60, "{doc}");
        assert!(doc.get("document_omitted").is_none(), "{doc}");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn mcp_run_task_full_binds_result_and_refuses_beside_dry_run() {
        // ADR-633: the run_task/resume result document is
        // bounded by default (harness fixture 25,039 to
        // 8,106 bytes); a small result states no omission
        // fields and full:true returns it exactly, while
        // full beside dry_run refuses (a preview returns no
        // result to bound) and full beside logs refuses
        // naming the actions it binds on, resume included.
        let _guard = RUN_GUARD.lock().unwrap_or_else(|e| e.into_inner());
        let root = mcp_temp_root("run-task-full");
        let resp = call_tool(
            &root,
            "vibe_assembly_run_task",
            json!({"task": "what does this repo do?", "mode": "chat", "offline_mock": true, "dry_run": true, "full": true}),
        );
        assert_eq!(resp["error"]["code"], -32602, "{resp}");
        assert!(
            resp["error"]["message"]
                .as_str()
                .unwrap()
                .contains("dry_run"),
            "{resp}"
        );
        let resp = call_tool(
            &root,
            "vibe_assembly_agent_runs",
            json!({"action": "logs", "run_id": "run-x", "full": true}),
        );
        assert_eq!(resp["error"]["code"], -32602, "{resp}");
        assert!(
            resp["error"]["message"]
                .as_str()
                .unwrap()
                .contains("resume"),
            "{resp}"
        );
        let default = call_tool(
            &root,
            "vibe_assembly_run_task",
            json!({"task": "what does this repo do?", "mode": "chat", "offline_mock": true, "run_id": "run-full-default"}),
        );
        assert_eq!(default["result"]["isError"], false, "{default}");
        let doc = tool_doc(&default);
        assert!(doc.get("document_omitted").is_none(), "{doc}");
        assert!(
            serde_json::to_string_pretty(&doc).unwrap().len() <= 8192,
            "{doc}"
        );
        let full = call_tool(
            &root,
            "vibe_assembly_run_task",
            json!({"task": "what does this repo do?", "mode": "chat", "offline_mock": true, "run_id": "run-full-exact", "full": true}),
        );
        assert_eq!(full["result"]["isError"], false, "{full}");
        let doc = tool_doc(&full);
        assert!(doc.get("document_omitted").is_none(), "{doc}");
        assert_eq!(doc["status"], "ok", "{doc}");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn mcp_run_task_max_tokens_out_of_range_is_a_refusal() {
        let _guard = RUN_GUARD.lock().unwrap_or_else(|e| e.into_inner());
        let root = mcp_temp_root("run-task-tokens");
        for bad in [0, 200_000] {
            let resp = call_tool(
                &root,
                "vibe_assembly_run_task",
                json!({"task": "what does this repo do?", "mode": "chat", "offline_mock": true, "max_tokens": bad}),
            );
            assert_eq!(resp["result"]["isError"], true, "max_tokens {bad}: {resp}");
            let doc = tool_doc(&resp);
            assert_eq!(doc["status"], "refused");
            assert_eq!(doc["error_kind"], "invalid_limit");
            assert!(doc["error"].as_str().unwrap().contains("1..=131072"));
        }
        // A non-integer is a -32602 at the tool layer, before any run.
        let resp = call_tool(
            &root,
            "vibe_assembly_run_task",
            json!({"task": "x", "mode": "chat", "offline_mock": true, "max_tokens": "8192"}),
        );
        assert_eq!(resp["error"]["code"], -32602, "resp: {resp}");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn mcp_agent_roles_set_round_trips_max_tokens() {
        let root = mcp_temp_root("roles-tokens");
        let set = call_tool(
            &root,
            "vibe_assembly_agent_roles",
            json!({
                "action": "set",
                "roles": {
                    "code": {"model": "claude-sonnet-4.6", "max_tokens": 8192}
                }
            }),
        );
        assert_eq!(set["result"]["isError"], false, "resp: {set}");
        let doc = tool_doc(&set);
        assert_eq!(doc["roles"]["code"]["max_tokens"], 8192);
        let on_disk = std::fs::read_to_string(root.join(".ai").join("agent_roles.json")).unwrap();
        assert!(on_disk.contains("\"max_tokens\": 8192"));
        // Out-of-range values are refused by the strict round-trip
        // parse, and the file is untouched.
        for bad in [0, 200_000] {
            let resp = call_tool(
                &root,
                "vibe_assembly_agent_roles",
                json!({"action": "set", "roles": {"code": {"model": "claude-sonnet-4.6", "max_tokens": bad}}}),
            );
            assert_eq!(resp["error"]["code"], -32602, "max_tokens {bad}: {resp}");
        }
        let on_disk = std::fs::read_to_string(root.join(".ai").join("agent_roles.json")).unwrap();
        assert!(on_disk.contains("\"max_tokens\": 8192"));
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn mcp_run_task_call_timeout_ms_out_of_range_is_a_refusal() {
        let _guard = RUN_GUARD.lock().unwrap_or_else(|e| e.into_inner());
        let root = mcp_temp_root("run-task-call-timeout");
        for bad in [0, 180, 600_001] {
            let resp = call_tool(
                &root,
                "vibe_assembly_run_task",
                json!({"task": "what does this repo do?", "mode": "chat", "offline_mock": true, "call_timeout_ms": bad}),
            );
            assert_eq!(
                resp["result"]["isError"], true,
                "call_timeout_ms {bad}: {resp}"
            );
            let doc = tool_doc(&resp);
            assert_eq!(doc["status"], "refused");
            assert_eq!(doc["error_kind"], "invalid_limit");
            assert!(doc["error"].as_str().unwrap().contains("10000..=600000"));
        }
        // A non-integer is a -32602 at the tool layer, before any run.
        let resp = call_tool(
            &root,
            "vibe_assembly_run_task",
            json!({"task": "x", "mode": "chat", "offline_mock": true, "call_timeout_ms": "60000"}),
        );
        assert_eq!(resp["error"]["code"], -32602, "resp: {resp}");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn mcp_agent_roles_set_round_trips_call_timeout_ms() {
        let root = mcp_temp_root("roles-call-timeout");
        let set = call_tool(
            &root,
            "vibe_assembly_agent_roles",
            json!({
                "action": "set",
                "roles": {
                    "code": {"model": "claude-sonnet-4.6", "call_timeout_ms": 60000}
                }
            }),
        );
        assert_eq!(set["result"]["isError"], false, "resp: {set}");
        let doc = tool_doc(&set);
        assert_eq!(doc["roles"]["code"]["call_timeout_ms"], 60000);
        let on_disk = std::fs::read_to_string(root.join(".ai").join("agent_roles.json")).unwrap();
        assert!(on_disk.contains("\"call_timeout_ms\": 60000"));
        // Out-of-range values are refused by the strict round-trip
        // parse, and the file is untouched.
        for bad in [0, 180, 600_001] {
            let resp = call_tool(
                &root,
                "vibe_assembly_agent_roles",
                json!({"action": "set", "roles": {"code": {"model": "claude-sonnet-4.6", "call_timeout_ms": bad}}}),
            );
            assert_eq!(
                resp["error"]["code"], -32602,
                "call_timeout_ms {bad}: {resp}"
            );
        }
        let on_disk = std::fs::read_to_string(root.join(".ai").join("agent_roles.json")).unwrap();
        assert!(on_disk.contains("\"call_timeout_ms\": 60000"));
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn mcp_agent_roles_set_round_trips_transport_retry_budget() {
        // ADR-151: the transport-death error tells the caller to
        // raise limits.transport_retry_budget_ms — the MCP roles
        // tool must accept it (before, it was an unknown limit
        // and only hand-editing the file worked).
        let root = mcp_temp_root("roles-transport-budget");
        let set = call_tool(
            &root,
            "vibe_assembly_agent_roles",
            json!({
                "action": "set",
                "limits": {"transport_retry_budget_ms": 300000}
            }),
        );
        assert_eq!(set["result"]["isError"], false, "resp: {set}");
        let doc = tool_doc(&set);
        assert_eq!(doc["limits"]["transport_retry_budget_ms"], 300000);
        let on_disk = std::fs::read_to_string(root.join(".ai").join("agent_roles.json")).unwrap();
        assert!(on_disk.contains("\"transport_retry_budget_ms\": 300000"));
        // Out-of-range values are refused fail-closed by the
        // strict round-trip parse, file untouched.
        for bad in [0, 9_999, 600_001] {
            let resp = call_tool(
                &root,
                "vibe_assembly_agent_roles",
                json!({"action": "set", "limits": {"transport_retry_budget_ms": bad}}),
            );
            assert_eq!(
                resp["error"]["code"], -32602,
                "transport_retry_budget_ms {bad}: {resp}"
            );
        }
        let on_disk = std::fs::read_to_string(root.join(".ai").join("agent_roles.json")).unwrap();
        assert!(on_disk.contains("\"transport_retry_budget_ms\": 300000"));
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn mcp_agent_runs_status_logs_and_cancel() {
        let _guard = RUN_GUARD.lock().unwrap_or_else(|e| e.into_inner());
        let root = mcp_temp_root("agent-runs");
        // A finished mock run, then status + logs + a cancel refusal.
        let run = call_tool(
            &root,
            "vibe_assembly_run_task",
            json!({"task": "say hello", "mode": "chat", "offline_mock": true, "run_id": "run-mcp-1"}),
        );
        let doc = tool_doc(&run);
        assert_eq!(doc["run_id"], "run-mcp-1");
        // ADR-151: the run result itself carries the structured
        // next move — no guessing, no extra summary call.
        assert_eq!(doc["next_action"], "none_complete", "run doc: {doc}");
        assert_eq!(doc["resumable"], false);
        assert!(
            doc["next_action_detail"]
                .as_str()
                .unwrap()
                .contains("no next action"),
            "run doc: {doc}"
        );
        let listed = call_tool(&root, "vibe_assembly_agent_runs", json!({"action": "list"}));
        let doc = tool_doc(&listed);
        assert_eq!(doc["runs"][0]["run_id"], "run-mcp-1");
        assert_eq!(doc["runs"][0]["status"], "ok");
        assert_eq!(doc["runs"][0]["stop_reason"], "complete");
        assert_eq!(doc["runs"][0]["next_action"], "none_complete");
        assert_eq!(doc["runs"][0]["resumable"], false);
        // ADR-157: a completed run's row carries a null label;
        // filtering by a category excludes it, and a typo
        // fails closed naming the vocabulary.
        assert_eq!(doc["runs"][0]["failure_category"], Value::Null);
        let filtered = call_tool(
            &root,
            "vibe_assembly_agent_runs",
            json!({"action": "list", "failure_category": "transport"}),
        );
        assert_eq!(tool_doc(&filtered)["runs"].as_array().unwrap().len(), 0);
        let typo = call_tool(
            &root,
            "vibe_assembly_agent_runs",
            json!({"action": "list", "failure_category": "transprot"}),
        );
        assert_eq!(typo["error"]["code"], -32602, "typo: {typo}");
        assert!(
            typo["error"]["message"]
                .as_str()
                .unwrap()
                .contains("stagnation_identical"),
            "typo: {typo}"
        );
        // ADR-391: a corrupt record beside the readable
        // one is stated in unreadable_runs, never dropped
        // from the MCP list either.
        std::fs::write(
            root.join(".ai").join("agent_runs").join("bad-run.json"),
            "not json at all",
        )
        .unwrap();
        let listed = call_tool(&root, "vibe_assembly_agent_runs", json!({"action": "list"}));
        let doc = tool_doc(&listed);
        assert_eq!(
            doc["runs"].as_array().map(|rows| rows.len()),
            Some(1),
            "{doc}"
        );
        assert_eq!(doc["unreadable_runs"][0]["run_id"], "bad-run", "{doc}");
        assert_eq!(
            doc["unreadable_runs"][0]["code"], "run_record_corrupt",
            "{doc}"
        );
        std::fs::remove_file(root.join(".ai").join("agent_runs").join("bad-run.json")).unwrap();
        let status = call_tool(
            &root,
            "vibe_assembly_agent_runs",
            json!({"action": "status", "run_id": "run-mcp-1"}),
        );
        assert_eq!(status["result"]["isError"], false);
        let doc = tool_doc(&status);
        assert_eq!(doc["status"], "ok");
        assert_eq!(doc["effective_status"], "ok");
        // ADR-151: status carries the same next move as summary.
        assert_eq!(doc["stop_reason"], "complete");
        assert_eq!(doc["next_action"], "none_complete");
        assert_eq!(doc["resumable"], false);
        assert!(doc["next_action_detail"].as_str().is_some());
        let logs = call_tool(
            &root,
            "vibe_assembly_agent_runs",
            json!({"action": "logs", "run_id": "run-mcp-1", "tail": 2}),
        );
        let doc = tool_doc(&logs);
        assert_eq!(doc["events"].as_array().unwrap().len(), 2);
        let cancel = call_tool(
            &root,
            "vibe_assembly_agent_runs",
            json!({"action": "cancel", "run_id": "run-mcp-1"}),
        );
        assert_eq!(cancel["error"]["code"], -32602);
        assert!(
            cancel["error"]["data"]["code"] == "run_not_running",
            "cancel of a finished run is a structured error: {cancel}"
        );
        let unknown = call_tool(
            &root,
            "vibe_assembly_agent_runs",
            json!({"action": "status", "run_id": "run-nope"}),
        );
        assert_eq!(unknown["error"]["code"], -32602);
        assert_eq!(unknown["error"]["data"]["code"], "unknown_run");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn mcp_agent_runs_steer_is_idempotent_and_scoped() {
        use va_harness::agent_runs::{save_record, RunRecord};
        let root = mcp_temp_root("agent-runs-steer");
        save_record(&root, &RunRecord::new("run-steer-mcp", "task", "code")).unwrap();
        let args = json!({
            "action": "steer",
            "run_id": "run-steer-mcp",
            "kind": "clarification",
            "message": "the answer is blue",
            "message_id": "msg-1"
        });
        let first = call_tool(&root, "vibe_assembly_agent_runs", args.clone());
        let doc = tool_doc(&first);
        assert_eq!(doc["status"], "queued", "{doc}");
        assert_eq!(doc["duplicate"], false);
        assert_eq!(doc["pending"], 1);
        assert_eq!(doc["message"]["seq"], 1);
        assert_eq!(doc["next_action"], "inspect_run");
        let second = call_tool(&root, "vibe_assembly_agent_runs", args);
        let doc = tool_doc(&second);
        assert_eq!(doc["status"], "already_queued", "{doc}");
        assert_eq!(doc["duplicate"], true);
        assert_eq!(doc["pending"], 1);
        for bad in [
            json!({"action": "steer", "run_id": "run-steer-mcp"}),
            json!({"action": "steer", "run_id": "run-steer-mcp", "kind": "banana", "message": "x"}),
            json!({"action": "status", "run_id": "run-steer-mcp", "message": "x"}),
        ] {
            let resp = call_tool(&root, "vibe_assembly_agent_runs", bad);
            assert_eq!(resp["error"]["code"], -32602, "{resp}");
        }
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn mcp_run_list_and_status_counters_must_not_lag_events_or_terminal_statements() {
        // ADR-557: the status/list twin of ADR-555. The
        // digest counters floor at their events and
        // terminal statements, but the list rows and the
        // status document still stated the record
        // verbatim, so the same run read as fewer steps
        // and less spend in the list than in its own
        // digest, and status certified patches and
        // verifications the log states more of. The lag
        // is the writer shape ADR-555 proved: patches,
        // verifications, judge rejections, and touched
        // files land on the record only at the terminal
        // write, and a terminal event states the
        // cumulative counters its segment finalized, so
        // every stated counter floors the row and the
        // status the same way it floors the digest. The
        // floor raises, never lowers: a record ahead of
        // its log keeps its stated counters.
        use va_harness::agent_events::AgentEventKind;
        use va_harness::agent_runs::{append_event, save_record, RunRecord, RunStatus};
        use va_harness::engine::{NextAction, StopReason};
        let root = mcp_temp_root("list-status-counter-floor");
        let seed =
            |run_id: &str, counters: (u32, u32, u32, u32, u64, u64), events: Vec<AgentEvent>| {
                let mut record = RunRecord::new(run_id, "task", "code");
                record.status = RunStatus::Ok;
                record.finished_at_ms = Some(record.started_at_ms);
                record.steps = counters.0;
                record.current_step = counters.0;
                record.patches = counters.1;
                record.verifications = counters.2;
                record.judge_rejections = counters.3;
                record.cost_micros = counters.4;
                record.duration_ms = counters.5;
                save_record(&root, &record).unwrap();
                for event in &events {
                    append_event(&root, run_id, event);
                }
            };
        let patch = |run_id: &str, path: &str| {
            AgentEvent::new(
                run_id,
                1,
                10,
                AgentEventKind::PatchApplied {
                    path: path.to_string(),
                    bytes_before: 10,
                    bytes_after: 12,
                    edit_tier: "exact_hash".to_string(),
                },
            )
        };
        let step = |run_id: &str, action: &str, judge: Option<&str>| {
            AgentEvent::new(
                run_id,
                1,
                10,
                AgentEventKind::StepFinished {
                    action: action.to_string(),
                    verified: judge.is_none(),
                    judge: judge.map(str::to_string),
                    gate_command: None,
                    gate_tree: None,
                },
            )
        };
        // A segment that died mid-run: the snapshot
        // states the checkpointed steps and cost, but
        // no patches, verifications, judge rejections,
        // or files beside the events that state them.
        seed(
            "run-row-died",
            (2, 0, 0, 0, 100, 500),
            vec![
                patch("run-row-died", "src/a.rs"),
                step(
                    "run-row-died",
                    "patch src/a.rs",
                    Some("judge rejected the delta"),
                ),
                patch("run-row-died", "src/b.rs"),
                step("run-row-died", "patch src/b.rs", None),
                AgentEvent::new(
                    "run-row-died",
                    1,
                    10,
                    AgentEventKind::Verification {
                        command: "cargo test".to_string(),
                        passed: true,
                        excluded_baseline_failures: Vec::new(),
                        duration_ms: None,
                    },
                ),
                step("run-row-died", "verify `cargo test`", None),
            ],
        );
        // A terminal statement beside a lagging
        // snapshot floors every counter it states.
        seed(
            "run-row-terminal",
            (1, 0, 0, 0, 10, 50),
            vec![AgentEvent::new(
                "run-row-terminal",
                7,
                10,
                AgentEventKind::RunFinished {
                    status: "ok".to_string(),
                    steps: 7,
                    patches: 4,
                    verifications: 3,
                    cost_micros: 900,
                    duration_ms: 5_000,
                    files_touched: vec!["src/a.rs".to_string()],
                    error: None,
                    error_kind: None,
                    stop_reason: StopReason::Complete,
                    budget_kind: None,
                    failure_category: None,
                    next_action: NextAction::NoneComplete,
                    next_action_detail: "run finished".to_string(),
                    summary: None,
                },
            )],
        );
        // A record ahead of its log keeps its stated
        // counters on both surfaces.
        seed(
            "run-row-ahead",
            (9, 6, 4, 2, 900, 5_000),
            vec![patch("run-row-ahead", "src/a.rs")],
        );
        type RowShape = (u64, u64, u64, String);
        type StatusShape = (
            u64,
            u64,
            Option<String>,
            u64,
            u64,
            u64,
            u64,
            u64,
            Vec<String>,
        );
        let listed = call_tool(&root, "vibe_assembly_agent_runs", json!({"action": "list"}));
        let doc = tool_doc(&listed);
        let row = |run_id: &str| -> RowShape {
            let row = doc["runs"]
                .as_array()
                .unwrap()
                .iter()
                .find(|row| row["run_id"] == run_id)
                .unwrap_or_else(|| panic!("row {run_id}: {doc}"));
            (
                row["steps"].as_u64().unwrap(),
                row["cost_micros"].as_u64().unwrap(),
                row["measured_cost_micros"].as_u64().unwrap(),
                row["cost_state"].as_str().unwrap().to_string(),
            )
        };
        let status = |run_id: &str| -> StatusShape {
            let resp = call_tool(
                &root,
                "vibe_assembly_agent_runs",
                json!({"action": "status", "run_id": run_id}),
            );
            let doc = tool_doc(&resp);
            (
                doc["steps"].as_u64().unwrap(),
                doc["current_step"].as_u64().unwrap(),
                // ADR-589: the action beside the floored
                // step is the last step the log finished.
                doc["current_action"].as_str().map(str::to_string),
                doc["patches"].as_u64().unwrap(),
                doc["verifications"].as_u64().unwrap(),
                doc["judge_rejections"].as_u64().unwrap(),
                doc["cost_micros"].as_u64().unwrap(),
                doc["duration_ms"].as_u64().unwrap(),
                doc["files_touched"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|file| file.as_str().unwrap().to_string())
                    .collect(),
            )
        };
        let shapes: Vec<((RowShape, StatusShape), (RowShape, StatusShape))> = vec![
            (
                (row("run-row-died"), status("run-row-died")),
                (
                    (3, 100, 100, "measured".to_string()),
                    (
                        3,
                        3,
                        Some("verify `cargo test`".to_string()),
                        2,
                        1,
                        1,
                        100,
                        500,
                        vec!["src/a.rs".to_string(), "src/b.rs".to_string()],
                    ),
                ),
            ),
            (
                (row("run-row-terminal"), status("run-row-terminal")),
                (
                    (7, 900, 900, "measured".to_string()),
                    (
                        7,
                        7,
                        None,
                        4,
                        3,
                        0,
                        900,
                        5_000,
                        vec!["src/a.rs".to_string()],
                    ),
                ),
            ),
            (
                (row("run-row-ahead"), status("run-row-ahead")),
                (
                    (9, 900, 900, "measured".to_string()),
                    (
                        9,
                        9,
                        None,
                        6,
                        4,
                        2,
                        900,
                        5_000,
                        vec!["src/a.rs".to_string()],
                    ),
                ),
            ),
        ];
        let lagging: Vec<_> = shapes
            .iter()
            .filter(|(actual, wanted)| actual != wanted)
            .collect();
        assert!(
            lagging.is_empty(),
            "list/status counters lagging a stated source: {lagging:?}"
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn mcp_run_list_and_status_honesty_must_not_lag_a_stated_source() {
        // ADR-559: the list/status twin of ADR-558.
        // The digest cost honesty floors at every
        // stated source, but the list rows and the
        // status document still stated the record's
        // unknown_cost_calls, usage, and per-role
        // spend verbatim beside floored counters, so
        // the same run certified a measured cost with
        // no unpriced call in the list while its own
        // digest stated five, and status stated the
        // checkpoint-lagged usage and role spend the
        // log disproves. No source lags another by
        // writer design alone (ADR-553/554/558): the
        // planner counts each attempt before the wire
        // and stamps the terminal record from that
        // count, the sink mints each receipt from the
        // ModelCall events it observed and stamps the
        // record cost fields from the base segment
        // plus those receipts, and a Completion
        // receipt states the role and run totals its
        // segment had spent, so every stated call
        // count, unpriced count, measured sum, and
        // role spend floors what happened. The floor
        // raises, never lowers: a record ahead of its
        // log, an honest complete run, and a run
        // stating nothing read exactly as before.
        use va_harness::agent_events::AgentEventKind;
        use va_harness::agent_runs::{append_event, save_record, RunRecord, RunStatus};
        use va_harness::live_planner::RolePromptUsage;
        use va_harness::receipt::{CostState, SliceReceipt};
        let root = mcp_temp_root("list-status-honesty-floor");
        let call = |run_id: &str| {
            AgentEvent::new(
                run_id,
                1,
                10,
                AgentEventKind::ModelCall {
                    call_id: None,
                    role: "code".to_string(),
                    model: "coder:free".to_string(),
                    system_bytes: 100,
                    user_bytes: 900,
                    completion_bytes: 50,
                    latency_ms: 300,
                    succeeded: true,
                },
            )
        };
        let priced = |run_id: &str, micros: u64, total: u64| {
            AgentEvent::new(
                run_id,
                1,
                11,
                AgentEventKind::Completion {
                    role: "code".to_string(),
                    model: "coder:free".to_string(),
                    cost_micros: micros,
                    total_cost_micros: total,
                    role_total_cost_micros: total,
                },
            )
        };
        let receipt = |run_id: &str, calls: u64, priced_calls: u64, measured: Option<u64>| {
            let unknown = calls - priced_calls;
            AgentEvent::new(
                run_id,
                1,
                12,
                AgentEventKind::SliceReceipt {
                    receipt: SliceReceipt {
                        step: 1,
                        action: "patch src/a.rs".to_string(),
                        outcome: "write_failed".to_string(),
                        models: vec!["coder:free".to_string()],
                        calls,
                        failed_calls: 0,
                        prompt_bytes: calls * 1_000,
                        completion_bytes: calls * 50,
                        boss_calls: 0,
                        boss_prompt_bytes: 0,
                        boss_completion_bytes: 0,
                        coder_calls: calls,
                        coder_prompt_bytes: calls * 1_000,
                        coder_completion_bytes: calls * 50,
                        latency_ms_total: calls * 300,
                        latency_ms_max: 300,
                        patches: 0,
                        gate_command: None,
                        gate_passed: None,
                        gate_tree: None,
                        cost_state: if unknown == 0 {
                            CostState::Measured
                        } else if priced_calls > 0 {
                            CostState::Partial
                        } else {
                            CostState::Unknown
                        },
                        measured_cost_micros: measured,
                        priced_calls,
                        unknown_cost_calls: unknown,
                        quota_signals: Vec::new(),
                        detail: String::new(),
                    },
                },
            )
        };
        // Seed one record beside its log. The record
        // fields ride in one tuple: state, measured,
        // unknown, cost, usage calls (`None` usage
        // unrecorded), stated code-role spend.
        let seed = |run_id: &str,
                    fields: (CostState, Option<u64>, Option<u64>, u64, Option<u64>, u64),
                    events: Vec<AgentEvent>| {
            let mut record = RunRecord::new(run_id, "task", "code");
            record.status = RunStatus::Ok;
            record.finished_at_ms = Some(record.started_at_ms);
            record.cost_state = fields.0;
            record.measured_cost_micros = fields.1;
            record.unknown_cost_calls = fields.2;
            record.cost_micros = fields.3;
            record.usage_by_role = fields.4.map(|calls| {
                if calls == 0 {
                    BTreeMap::new()
                } else {
                    BTreeMap::from([(
                        "code".to_string(),
                        RolePromptUsage {
                            calls,
                            system_bytes: calls * 100,
                            ..Default::default()
                        },
                    )])
                }
            });
            if fields.5 > 0 {
                record.cost_by_role.insert("code".to_string(), fields.5);
            }
            save_record(&root, &record).unwrap();
            for event in &events {
                append_event(&root, run_id, event);
            }
        };
        // Receipts ahead of the record: five receipted
        // unpriced calls beside a record stating a
        // measured cost and no unpriced call.
        seed(
            "run-row-receipts",
            (CostState::Measured, Some(420), Some(0), 420, Some(1), 420),
            vec![
                call("run-row-receipts"),
                priced("run-row-receipts", 420, 420),
                receipt("run-row-receipts", 5, 0, None),
            ],
        );
        // Log ahead of the record: three unpriced
        // attempts beside a record stating measured
        // zero and no usage at all.
        seed(
            "run-row-log",
            (CostState::Measured, Some(0), Some(0), 0, Some(0), 0),
            vec![
                call("run-row-log"),
                call("run-row-log"),
                call("run-row-log"),
            ],
        );
        // Role spend lagging its Completion receipt:
        // the record states ten for the code role
        // beside a receipt stating nine hundred.
        seed(
            "run-row-role-spend",
            (CostState::Measured, Some(10), Some(0), 10, Some(1), 10),
            vec![
                call("run-row-role-spend"),
                priced("run-row-role-spend", 900, 900),
            ],
        );
        // Survivors bind as before: a record ahead of
        // its log, an honest complete run, and a run
        // stating nothing.
        seed(
            "run-row-record-ahead",
            (CostState::Partial, Some(100), Some(4), 100, Some(5), 100),
            vec![
                call("run-row-record-ahead"),
                priced("run-row-record-ahead", 420, 420),
                receipt("run-row-record-ahead", 1, 1, Some(420)),
            ],
        );
        seed(
            "run-row-honest",
            (CostState::Measured, Some(840), Some(0), 840, Some(2), 840),
            vec![
                call("run-row-honest"),
                priced("run-row-honest", 420, 420),
                call("run-row-honest"),
                priced("run-row-honest", 420, 840),
                receipt("run-row-honest", 2, 2, Some(840)),
            ],
        );
        seed(
            "run-row-nothing",
            (CostState::Unknown, None, None, 0, None, 0),
            Vec::new(),
        );
        type RowShape = (String, Option<u64>, Option<u64>);
        type StatusShape = (String, Option<u64>, Option<u64>, Option<u64>, Option<u64>);
        let listed = call_tool(&root, "vibe_assembly_agent_runs", json!({"action": "list"}));
        let doc = tool_doc(&listed);
        let row = |run_id: &str| -> RowShape {
            let row = doc["runs"]
                .as_array()
                .unwrap()
                .iter()
                .find(|row| row["run_id"] == run_id)
                .unwrap_or_else(|| panic!("row {run_id}: {doc}"));
            (
                row["cost_state"].as_str().unwrap().to_string(),
                row["measured_cost_micros"].as_u64(),
                row["unknown_cost_calls"].as_u64(),
            )
        };
        let status = |run_id: &str| -> StatusShape {
            let resp = call_tool(
                &root,
                "vibe_assembly_agent_runs",
                json!({"action": "status", "run_id": run_id}),
            );
            let doc = tool_doc(&resp);
            (
                doc["cost_state"].as_str().unwrap().to_string(),
                doc["measured_cost_micros"].as_u64(),
                doc["unknown_cost_calls"].as_u64(),
                doc.get("usage_by_role").map(|by_role| {
                    by_role
                        .as_object()
                        .unwrap()
                        .values()
                        .map(|usage| usage["calls"].as_u64().unwrap())
                        .sum()
                }),
                doc["cost_by_role"]["code"].as_u64(),
            )
        };
        let shapes: Vec<((RowShape, StatusShape), (RowShape, StatusShape))> = vec![
            (
                (row("run-row-receipts"), status("run-row-receipts")),
                (
                    ("partial".to_string(), Some(420), Some(5)),
                    (
                        "partial".to_string(),
                        Some(420),
                        Some(5),
                        Some(1),
                        Some(420),
                    ),
                ),
            ),
            (
                (row("run-row-log"), status("run-row-log")),
                (
                    ("unknown".to_string(), None, Some(3)),
                    ("unknown".to_string(), None, Some(3), Some(3), None),
                ),
            ),
            (
                (row("run-row-role-spend"), status("run-row-role-spend")),
                (
                    ("measured".to_string(), Some(900), Some(0)),
                    (
                        "measured".to_string(),
                        Some(900),
                        Some(0),
                        Some(1),
                        Some(900),
                    ),
                ),
            ),
            (
                (row("run-row-record-ahead"), status("run-row-record-ahead")),
                (
                    ("partial".to_string(), Some(420), Some(4)),
                    (
                        "partial".to_string(),
                        Some(420),
                        Some(4),
                        Some(5),
                        Some(420),
                    ),
                ),
            ),
            (
                (row("run-row-honest"), status("run-row-honest")),
                (
                    ("measured".to_string(), Some(840), Some(0)),
                    (
                        "measured".to_string(),
                        Some(840),
                        Some(0),
                        Some(2),
                        Some(840),
                    ),
                ),
            ),
            (
                (row("run-row-nothing"), status("run-row-nothing")),
                (
                    ("unknown".to_string(), None, None),
                    ("unknown".to_string(), None, None, None, None),
                ),
            ),
        ];
        let lagging: Vec<_> = shapes
            .iter()
            .filter(|(actual, wanted)| actual != wanted)
            .collect();
        assert!(
            lagging.is_empty(),
            "list/status honesty lagging a stated source: {lagging:?}"
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn mcp_run_task_dry_run_is_side_effect_free() {
        let _guard = RUN_GUARD.lock().unwrap_or_else(|e| e.into_inner());
        let root = mcp_temp_root("dry-run");
        let resp = call_tool(
            &root,
            "vibe_assembly_run_task",
            json!({"task": "what does this repo do?", "mode": "chat", "offline_mock": true, "dry_run": true}),
        );
        assert_eq!(resp["result"]["isError"], false);
        let doc = tool_doc(&resp);
        assert_eq!(doc["dry_run"], true);
        assert_eq!(doc["would_run"], true);
        assert_eq!(doc["mode"], "chat");
        assert_eq!(doc["would_call_models"], false);
        assert_eq!(doc["files"]["known"], true);
        // ADR-374: a preview streams no events, creates no
        // run, and takes no lock, so stream_events, a
        // stated run_id, and a stated wait_ms beside
        // dry_run refuse by name instead of dropping at
        // success (the CLI refused the stream twin in
        // ADR-343). A plan preview likewise refuses a
        // stated wait_ms, which belongs to plan run. The
        // false and zero defaults still preview.
        for (tool, args, needle) in [
            (
                "vibe_assembly_run_task",
                json!({"task": "hi", "mode": "chat", "offline_mock": true, "dry_run": true, "stream_events": true}),
                "stream_events",
            ),
            (
                "vibe_assembly_run_task",
                json!({"task": "hi", "mode": "chat", "offline_mock": true, "dry_run": true, "run_id": "run-preview"}),
                "run_id",
            ),
            (
                "vibe_assembly_run_task",
                json!({"task": "hi", "mode": "chat", "offline_mock": true, "dry_run": true, "wait_ms": 1000}),
                "wait_ms",
            ),
            (
                "vibe_assembly_plan",
                json!({"action": "preview", "steps": [{"role": "code", "task": "t"}], "offline_mock": true, "wait_ms": 1000}),
                "wait_ms",
            ),
        ] {
            let resp = call_tool(&root, tool, args.clone());
            assert_eq!(resp["error"]["code"], -32602, "{tool} {args}: {resp}");
            assert!(
                resp["error"]["message"]
                    .as_str()
                    .unwrap_or("")
                    .contains(needle),
                "{tool} {args}: {resp}"
            );
        }
        let honest = call_tool(
            &root,
            "vibe_assembly_run_task",
            json!({"task": "hi", "mode": "chat", "offline_mock": true, "dry_run": true, "stream_events": false, "wait_ms": 0}),
        );
        assert_eq!(honest["result"]["isError"], false, "{honest}");
        // No run was created: the list is empty.
        let listed = call_tool(&root, "vibe_assembly_agent_runs", json!({"action": "list"}));
        let doc = tool_doc(&listed);
        assert_eq!(doc["runs"].as_array().unwrap().len(), 0);
        assert_eq!(doc["locked_by"], Value::Null);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn mcp_plan_flow_with_external_boss() {
        let _guard = RUN_GUARD.lock().unwrap_or_else(|e| e.into_inner());
        let root = mcp_temp_root("plan-flow");
        let created = call_tool(
            &root,
            "vibe_assembly_plan",
            json!({"action": "create", "steps": [
                {"role": "boss", "task": "decide the approach"},
                {"role": "chat", "task": "summarize the approach"}
            ]}),
        );
        assert_eq!(created["result"]["isError"], false, "created: {created}");
        let doc = tool_doc(&created);
        let plan_id = doc["plan_id"].as_str().unwrap().to_string();
        assert!(plan_id.starts_with("plan-"));
        // Boss is external: the plan pauses as needs-caller.
        let run = call_tool(
            &root,
            "vibe_assembly_plan",
            json!({"action": "run", "plan_id": plan_id, "offline_mock": true, "role_models": {"boss": "external"}}),
        );
        assert_eq!(run["result"]["isError"], false, "run: {run}");
        let doc = tool_doc(&run);
        assert_eq!(doc["status"], "awaiting_caller");
        assert_eq!(doc["steps"][0]["status"], "needs_caller");
        // The caller performs the Boss step and submits the outcome.
        let stepped = call_tool(
            &root,
            "vibe_assembly_plan",
            json!({"action": "step", "plan_id": plan_id, "status": "ok", "summary": "approach: minimal patch", "files_touched": ["plan.md"]}),
        );
        assert_eq!(stepped["result"]["isError"], false, "stepped: {stepped}");
        let doc = tool_doc(&stepped);
        assert_eq!(doc["status"], "pending");
        assert_eq!(doc["steps"][0]["status"], "done");
        // Continue: the chat step runs offline-mock to completion.
        let run2 = call_tool(
            &root,
            "vibe_assembly_plan",
            json!({"action": "run", "plan_id": plan_id, "offline_mock": true, "role_models": {"boss": "external"}}),
        );
        assert_eq!(run2["result"]["isError"], false, "run2: {run2}");
        let doc = tool_doc(&run2);
        assert_eq!(doc["status"], "done");
        assert_eq!(doc["steps"][1]["status"], "done");
        assert!(doc["steps"][1]["run_id"].is_string());
        // A bad step list is refused, fail-closed.
        let bad = call_tool(
            &root,
            "vibe_assembly_plan",
            json!({"action": "create", "steps": [{"role": "wizard", "task": "do magic"}]}),
        );
        assert_eq!(bad["error"]["code"], -32602);
        // ADR-193: the schema enum refuses before the handler,
        // naming the exact step field.
        assert!(
            bad["error"]["message"]
                .as_str()
                .unwrap_or("")
                .contains("steps[0].role"),
            "{bad}"
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn mcp_agent_runs_summary_reports_a_digest() {
        let _guard = RUN_GUARD.lock().unwrap_or_else(|e| e.into_inner());
        let root = mcp_temp_root("runs-summary");
        let run = call_tool(
            &root,
            "vibe_assembly_run_task",
            json!({"task": "say hello", "mode": "chat", "offline_mock": true, "run_id": "run-mcp-summary"}),
        );
        assert_eq!(run["result"]["isError"], false);
        let summary = call_tool(
            &root,
            "vibe_assembly_agent_runs",
            json!({"action": "summary", "run_id": "run-mcp-summary"}),
        );
        assert_eq!(summary["result"]["isError"], false);
        let doc = tool_doc(&summary);
        assert_eq!(doc["run_id"], "run-mcp-summary");
        assert_eq!(doc["status"], "ok");
        assert!(doc["lines"].as_array().unwrap().len() >= 2);
        assert_eq!(doc["resumable"], false);
        let listed = call_tool(&root, "vibe_assembly_agent_runs", json!({"action": "list"}));
        let doc = tool_doc(&listed);
        assert_eq!(doc["locked_by"], Value::Null);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn mcp_agent_runs_diff_shows_what_the_run_changed() {
        // ADR-062 end to end: an offline-mock code run patches
        // README.md (first-touch snapshot captured by the
        // engine sink), and the runs `diff` action returns the
        // unified diff; an unknown run is the structured error.
        let _guard = RUN_GUARD.lock().unwrap_or_else(|e| e.into_inner());
        let root = mcp_temp_root("runs-diff");
        std::fs::write(root.join("README.md"), "# Title\n\nSome text.\n").unwrap();
        let run = call_tool(
            &root,
            "vibe_assembly_run_task",
            json!({"task": "add nothing", "mode": "code", "offline_mock": true, "run_id": "run-mcp-diff"}),
        );
        assert_eq!(run["result"]["isError"], false, "run: {run}");
        let diff = call_tool(
            &root,
            "vibe_assembly_agent_runs",
            json!({"action": "diff", "run_id": "run-mcp-diff"}),
        );
        assert_eq!(diff["result"]["isError"], false, "diff: {diff}");
        let doc = tool_doc(&diff);
        assert_eq!(doc["run_id"], "run-mcp-diff");
        assert!(doc["files_changed"].as_u64().unwrap() >= 1, "doc: {doc}");
        let text = doc["diff"].as_str().unwrap();
        assert!(text.contains("--- a/README.md"), "diff: {text}");
        assert!(text.contains("+++ b/README.md"), "diff: {text}");
        let unknown = call_tool(
            &root,
            "vibe_assembly_agent_runs",
            json!({"action": "diff", "run_id": "run-nope"}),
        );
        assert_eq!(unknown["error"]["data"]["code"], "unknown_run", "{unknown}");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn mcp_agent_doctor_reports_checks() {
        let root = mcp_temp_root("doctor");
        let resp = call_tool(&root, "vibe_assembly_agent_doctor", json!({}));
        assert_eq!(resp["result"]["isError"], false);
        let doc = tool_doc(&resp);
        let checks = doc["checks"].as_array().unwrap();
        let names: Vec<&str> = checks.iter().filter_map(|c| c["name"].as_str()).collect();
        for want in [
            "workspace_initialised",
            "role_map_valid",
            "caps_set",
            "depth_sane",
            "gate_scope",
            "router_reachable",
            "router_assignment",
            "models_resolvable",
            "vibe_local_reachable",
        ] {
            assert!(names.contains(&want), "missing check {want}: {names:?}");
        }
        // No Router in this environment: the router checks fail, honestly.
        assert_eq!(doc["failed"], true);
        // Plain doctor carries no probe report (ADR-063 is opt-in).
        assert!(doc.get("probe").is_none(), "{doc}");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn mcp_agent_doctor_probe_validates_fail_closed() {
        let root = mcp_temp_root("doctor-probe");
        // A timeout without probe, an out-of-range timeout, and a
        // non-boolean probe are all refused, never defaulted.
        for args in [
            json!({"probe_timeout_ms": 5000}),
            json!({"probe": true, "probe_timeout_ms": 99}),
            json!({"probe": true, "probe_timeout_ms": 300001}),
            json!({"probe": "yes"}),
        ] {
            let resp = call_tool(&root, "vibe_assembly_agent_doctor", args);
            assert_eq!(resp["error"]["code"], -32602, "{resp}");
        }
        // ADR-181: probe with no roles mapped probes the Router
        // assignment instead of proving nothing, so this test maps
        // an external role (skipped, no network) to stay hermetic.
        std::fs::write(
            root.join(".ai").join("agent_roles.json"),
            r#"{"version":3,"roles":{"boss":{"model":"external"}}}"#,
        )
        .unwrap();
        let resp = call_tool(
            &root,
            "vibe_assembly_agent_doctor",
            json!({"probe": true, "probe_timeout_ms": 5000}),
        );
        assert_eq!(resp["result"]["isError"], false, "{resp}");
        let doc = tool_doc(&resp);
        assert_eq!(doc["probe"]["timeout_ms"], 5000);
        assert_eq!(doc["probe"]["failed"], false);
        assert_eq!(doc["probe"]["roles"].as_array().unwrap().len(), 1);
        assert_eq!(doc["probe"]["roles"][0]["status"], "skipped");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn mcp_models_timeout_ms_validates_fail_closed() {
        // ADR-073: out-of-range / non-integer models_timeout_ms on
        // the doctor and router-models tools is refused with the
        // structured code, never defaulted or clamped.
        let root = mcp_temp_root("models-timeout");
        for (tool, args) in [
            (
                "vibe_assembly_agent_doctor",
                json!({"models_timeout_ms": 99}),
            ),
            (
                "vibe_assembly_agent_doctor",
                json!({"models_timeout_ms": 30001}),
            ),
            (
                "vibe_assembly_router_models",
                json!({"models_timeout_ms": 99}),
            ),
            (
                "vibe_assembly_router_models",
                json!({"models_timeout_ms": "5000"}),
            ),
            (
                "vibe_assembly_router_models",
                json!({"models_timeout_ms": -5}),
            ),
        ] {
            let resp = call_tool(&root, tool, args);
            assert_eq!(resp["error"]["code"], -32602, "{tool}: {resp}");
        }
        let resp = call_tool(
            &root,
            "vibe_assembly_router_models",
            json!({"models_timeout_ms": 99}),
        );
        assert_eq!(
            resp["error"]["data"]["code"], "invalid_models_timeout",
            "{resp}"
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn mcp_event_notification_envelope_shape() {
        let event = AgentEvent::new(
            "run-x".to_string(),
            1,
            42,
            va_harness::agent_events::AgentEventKind::StepStarted {
                action: "Patch".to_string(),
                role: Some("code".to_string()),
            },
        );
        let line = mcp_event_notification(&event);
        let note: Value = serde_json::from_str(&line).unwrap();
        assert_eq!(note["method"], "notifications/message");
        assert_eq!(note["params"]["level"], "info");
        assert_eq!(note["params"]["data"]["run_id"], "run-x");
        assert_eq!(note["params"]["data"]["type"], "step_started");
    }

    #[test]
    fn mcp_run_task_requires_a_task() {
        let root = mcp_temp_root("run-task-empty");
        let resp = call_tool(
            &root,
            "vibe_assembly_run_task",
            json!({"mode": "chat", "offline_mock": true}),
        );
        assert_eq!(resp["error"]["code"], -32602);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn mcp_auto_combo_uses_the_combo_file_not_invented_models() {
        let root = mcp_temp_root("auto-combo");
        std::fs::write(
            root.join(".ai").join("model_combo.txt"),
            "gemini-2.0-flash\ndeepseek-chat\n",
        )
        .unwrap();
        let resp = call_tool(&root, "vibe_assembly_auto_combo", json!({}));
        assert_eq!(resp["result"]["isError"], false);
        let doc = tool_doc(&resp);
        assert!(doc["source"].as_str().unwrap().contains("model_combo.txt"));
        assert_eq!(doc["models_available"], 2);
        for role in ["boss", "code", "debug", "judge", "agent", "chat"] {
            let model = doc[role]["model"].as_str().unwrap();
            assert!(
                ["gemini-2.0-flash", "deepseek-chat"].contains(&model),
                "role {role} got invented model {model}"
            );
        }
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn mcp_auto_combo_models_available_counts_usable_distinct_ids() {
        // ADR-488: auto_combo itself skips blank,
        // whitespace-bearing, and duplicate ids (ADR-378,
        // ADR-386), but models_available counted the raw
        // stated list, so a caller pool of one real model
        // stated twice beside a blank and an unusable id
        // certified four available models while every role
        // was filled by the one. The count now states the
        // usable distinct pool the allocation drew from.
        let root = mcp_temp_root("auto-combo-count");
        let resp = call_tool(
            &root,
            "vibe_assembly_auto_combo",
            json!({"models": [
                "qwen3-coder",
                "qwen3-coder",
                " qwen3-coder ",
                "",
                "two words",
                "claude-opus"
            ]}),
        );
        assert_eq!(resp["result"]["isError"], false, "{resp}");
        let doc = tool_doc(&resp);
        assert_eq!(doc["models_available"], 2, "{doc}");
        for role in ["boss", "code", "debug", "judge", "agent", "chat", "finder"] {
            let model = doc[role]["model"].as_str().unwrap();
            assert!(
                ["qwen3-coder", "claude-opus"].contains(&model),
                "role {role} got unusable model {model}"
            );
        }
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn mcp_repomap_json_format_is_structured() {
        let root = mcp_temp_root("repomap-json");
        let resp = call_tool(&root, "vibe_assembly_repomap", json!({"format": "json"}));
        assert_eq!(resp["result"]["isError"], false);
        let doc = tool_doc(&resp);
        assert!(doc.get("files").is_some(), "json repomap must carry files");
        let bad = call_tool(&root, "vibe_assembly_repomap", json!({"format": "yaml"}));
        assert_eq!(bad["error"]["code"], -32602);
        let _ = std::fs::remove_dir_all(&root);
    }

    // ADR-120: chat / sync / graph-health MCP surface.

    fn seed_chat(root: &Path, id: &str) {
        let conversation = Conversation::new(id.to_string(), "Gate speed".to_string(), None);
        create_conversation(root, &conversation).unwrap();
        append_message(
            root,
            id,
            &ChatMessage::new(ChatRole::User, "why is the gate slow?"),
        )
        .unwrap();
        append_message(
            root,
            id,
            &ChatMessage::new(ChatRole::Assistant, "compile dominates").with_call(Some(ChatCall {
                call_id: None,
                role: "chat".to_string(),
                model: "deepseek-flash-free".to_string(),
                system_bytes: 1_024,
                user_bytes: 2_560,
                completion_bytes: 512,
                latency_ms: 1_250,
                succeeded: true,
            })),
        )
        .unwrap();
    }

    #[test]
    fn mcp_chat_list_show_and_refusal_shapes() {
        let root = mcp_temp_root("chat-list");
        seed_chat(&root, "chat-alpha");

        let resp = call_tool(&root, "vibe_assembly_chat_list", json!({}));
        assert_eq!(resp["result"]["isError"], false, "{resp}");
        let doc = tool_doc(&resp);
        assert_eq!(doc["total"], 1);
        assert_eq!(doc["conversations"][0]["id"], "chat-alpha");
        assert_eq!(doc["conversations"][0]["title"], "Gate speed");
        assert_eq!(doc["conversations"][0]["user_turns"], 1);
        assert_eq!(doc["errors"].as_array().unwrap().len(), 0);

        let resp = call_tool(
            &root,
            "vibe_assembly_chat_show",
            json!({"chat_id": "chat-alpha"}),
        );
        let doc = tool_doc(&resp);
        assert_eq!(doc["messages_total"], 2);
        assert_eq!(doc["messages"][1]["call"]["model"], "deepseek-flash-free");
        assert_eq!(doc["messages"][1]["call"]["latency_ms"], 1_250);

        // Tail bounds the messages and states the total.
        let resp = call_tool(
            &root,
            "vibe_assembly_chat_show",
            json!({"chat_id": "chat-alpha", "tail": 1}),
        );
        let doc = tool_doc(&resp);
        assert_eq!(doc["messages_shown"], 1);
        assert_eq!(doc["messages_total"], 2);
        assert_eq!(doc["messages"][0]["role"], "assistant");

        // Unknown, malformed, and out-of-range refusals are
        // structured, with stable kinds.
        let unknown = call_tool(
            &root,
            "vibe_assembly_chat_show",
            json!({"chat_id": "chat-nope"}),
        );
        assert_eq!(unknown["error"]["code"], -32602);
        assert_eq!(unknown["error"]["data"]["kind"], "unknown_chat");
        let invalid = call_tool(
            &root,
            "vibe_assembly_chat_show",
            json!({"chat_id": "../escape"}),
        );
        assert_eq!(invalid["error"]["data"]["kind"], "invalid_chat_id");
        let bad_limit = call_tool(&root, "vibe_assembly_chat_list", json!({"limit": 0}));
        assert_eq!(bad_limit["error"]["code"], -32602);

        // A corrupt conversation is named in list errors and
        // refused by show — never dropped, never half-read.
        let chats = root.join(".ai").join("chats");
        std::fs::write(chats.join("chat-broken.jsonl"), "{not json\n").unwrap();
        let resp = call_tool(&root, "vibe_assembly_chat_list", json!({}));
        let doc = tool_doc(&resp);
        assert_eq!(doc["total"], 1);
        assert_eq!(doc["errors"].as_array().unwrap().len(), 1);
        let corrupt = call_tool(
            &root,
            "vibe_assembly_chat_show",
            json!({"chat_id": "chat-broken"}),
        );
        assert_eq!(corrupt["error"]["data"]["kind"], "corrupt_chat");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn mcp_chat_documents_default_bounded_full_and_explicit_counts_exact() {
        // ADR-638: chat list/show defaults were unbounded
        // (seeded fixture on the shipped binary: show text
        // 112,989 bytes, list text 34,042, against the slim
        // tools/list 22,128 response). Defaults now fit 8192
        // pretty-printed bytes with the omission counted and
        // the exact retrieval named; full:true and explicit
        // limit/tail counts return exactly what they state,
        // and full beside a count refuses.
        let root = mcp_temp_root("chat-bounded");
        let chats = root.join(".ai").join("chats");
        std::fs::create_dir_all(&chats).unwrap();
        for i in 0..60 {
            std::fs::write(
                chats.join(format!("chat-{i:03}.jsonl")),
                format!(
                    "{{\"type\":\"conversation\",\"id\":\"chat-{i:03}\",\"title\":\"{}\",\"created_ms\":{}}}\n{{\"type\":\"message\",\"role\":\"user\",\"text\":\"hello\",\"at_ms\":{}}}\n",
                    "t".repeat(500),
                    1000 + i,
                    1000 + i
                ),
            )
            .unwrap();
        }
        let mut thread = String::from(
            "{\"type\":\"conversation\",\"id\":\"chat-census\",\"title\":\"census\",\"created_ms\":1}\n",
        );
        for i in 0..200 {
            thread.push_str(&format!(
                "{{\"type\":\"message\",\"role\":\"{}\",\"text\":\"message {i} {}\",\"at_ms\":{}}}\n",
                if i % 2 == 0 { "user" } else { "assistant" },
                "x".repeat(480),
                i + 2
            ));
        }
        std::fs::write(chats.join("chat-census.jsonl"), thread).unwrap();

        let resp = call_tool(
            &root,
            "vibe_assembly_chat_show",
            json!({"chat_id": "chat-census"}),
        );
        let text = resp["result"]["content"][0]["text"].as_str().unwrap();
        assert!(text.len() <= 8192, "bounded show {} bytes", text.len());
        let doc = tool_doc(&resp);
        assert_eq!(doc["messages_total"], 200);
        assert_eq!(
            doc["messages_shown"].as_u64().unwrap() as usize,
            doc["messages"].as_array().unwrap().len()
        );
        assert!(
            doc["document_omitted"]["messages"]["dropped"]
                .as_u64()
                .unwrap()
                > 0,
            "{doc}"
        );
        assert!(
            doc["document_full"].as_str().unwrap().contains("full:true"),
            "{doc}"
        );
        let full = call_tool(
            &root,
            "vibe_assembly_chat_show",
            json!({"chat_id": "chat-census", "full": true}),
        );
        let full_doc = tool_doc(&full);
        assert_eq!(full_doc["messages_shown"], 200);
        assert!(full_doc.get("document_omitted").is_none(), "{full_doc}");
        let tail = call_tool(
            &root,
            "vibe_assembly_chat_show",
            json!({"chat_id": "chat-census", "tail": 200}),
        );
        assert_eq!(tool_doc(&tail)["messages_shown"], 200);
        let both = call_tool(
            &root,
            "vibe_assembly_chat_show",
            json!({"chat_id": "chat-census", "tail": 1, "full": true}),
        );
        assert_eq!(both["error"]["code"], -32602, "{both}");

        let resp = call_tool(&root, "vibe_assembly_chat_list", json!({}));
        let text = resp["result"]["content"][0]["text"].as_str().unwrap();
        assert!(text.len() <= 8192, "bounded list {} bytes", text.len());
        let doc = tool_doc(&resp);
        assert_eq!(doc["total"], 61);
        assert_eq!(
            doc["shown"].as_u64().unwrap() as usize,
            doc["conversations"].as_array().unwrap().len()
        );
        assert_eq!(
            doc["omitted"].as_u64().unwrap(),
            61 - doc["shown"].as_u64().unwrap()
        );
        assert!(
            doc["document_omitted"]["conversations"]["dropped"]
                .as_u64()
                .unwrap()
                > 0,
            "{doc}"
        );
        let full = call_tool(&root, "vibe_assembly_chat_list", json!({"full": true}));
        assert_eq!(tool_doc(&full)["shown"], 61);
        let limited = call_tool(&root, "vibe_assembly_chat_list", json!({"limit": 60}));
        assert_eq!(tool_doc(&limited)["shown"], 60);
        let both = call_tool(
            &root,
            "vibe_assembly_chat_list",
            json!({"limit": 1, "full": true}),
        );
        assert_eq!(both["error"]["code"], -32602, "{both}");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn mcp_chat_ask_offline_mock_creates_continues_and_never_writes_workspace() {
        let _guard = RUN_GUARD.lock().unwrap_or_else(|e| e.into_inner());
        let root = mcp_temp_root("chat-ask");
        let lib_before = std::fs::read_to_string(root.join("lib.rs")).unwrap();

        let resp = call_tool(
            &root,
            "vibe_assembly_chat_ask",
            json!({"question": "what does this repo do?", "offline_mock": true}),
        );
        assert_eq!(resp["result"]["isError"], false, "{resp}");
        let doc = tool_doc(&resp);
        assert!(doc["answer"].as_str().unwrap().contains("Offline mock"));
        // No wire call: observability is null, never invented.
        assert!(doc["call"].is_null(), "{doc}");
        assert_eq!(doc["read_only"], true);
        let chat_id = doc["chat_id"].as_str().unwrap().to_string();

        // Continuing appends to the same thread.
        let resp = call_tool(
            &root,
            "vibe_assembly_chat_ask",
            json!({"question": "and the gate?", "chat_id": chat_id, "offline_mock": true}),
        );
        assert_eq!(tool_doc(&resp)["chat_id"], chat_id);
        let shown = tool_doc(&call_tool(
            &root,
            "vibe_assembly_chat_show",
            json!({"chat_id": chat_id}),
        ));
        assert_eq!(shown["messages_total"], 4);
        assert_eq!(shown["user_turns"], 2);

        // Unknown id refuses before any append or model call, and
        // creates nothing.
        let unknown = call_tool(
            &root,
            "vibe_assembly_chat_ask",
            json!({"question": "hi", "chat_id": "chat-nope", "offline_mock": true}),
        );
        assert_eq!(unknown["error"]["data"]["kind"], "unknown_chat");
        let list = tool_doc(&call_tool(&root, "vibe_assembly_chat_list", json!({})));
        assert_eq!(list["total"], 1);

        // Empty question and out-of-range caps refuse.
        let empty = call_tool(
            &root,
            "vibe_assembly_chat_ask",
            json!({"question": "  ", "offline_mock": true}),
        );
        assert_eq!(empty["error"]["code"], -32602);
        let bad_cap = call_tool(
            &root,
            "vibe_assembly_chat_ask",
            json!({"question": "hi", "offline_mock": true, "max_tokens": 0}),
        );
        assert_eq!(bad_cap["error"]["code"], -32602);

        // Chat never wrote a workspace file.
        assert_eq!(
            std::fs::read_to_string(root.join("lib.rs")).unwrap(),
            lib_before
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn mcp_chat_ask_external_role_is_refused_before_appending() {
        let root = mcp_temp_root("chat-external");
        std::fs::write(
            root.join(".ai").join("agent_roles.json"),
            r#"{ "version": 3, "roles": { "chat": { "model": "external" } } }"#,
        )
        .unwrap();
        let resp = call_tool(
            &root,
            "vibe_assembly_chat_ask",
            json!({"question": "hi", "offline_mock": true}),
        );
        assert_eq!(resp["error"]["data"]["kind"], "external_chat_role");
        let list = tool_doc(&call_tool(&root, "vibe_assembly_chat_list", json!({})));
        assert_eq!(list["total"], 0, "refusal must not create a conversation");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn mcp_sync_export_inspect_import_round_trip_with_confirm_gate() {
        let source = mcp_temp_root("sync-src");
        seed_chat(&source, "chat-alpha");
        std::fs::write(source.join(".env"), "TOKEN=secret-value\n").unwrap();

        let resp = call_tool(
            &source,
            "vibe_assembly_sync_export",
            json!({"path": "sync.va-sync.jsonl"}),
        );
        assert_eq!(resp["result"]["isError"], false, "{resp}");
        let doc = tool_doc(&resp);
        assert_eq!(doc["chats"], 1);
        assert_eq!(doc["includes_contents"], false);
        assert!(
            doc["denied_paths"]
                .as_array()
                .unwrap()
                .iter()
                .any(|p| p == ".env"),
            "denied paths stated locally: {doc}"
        );
        let bundle = std::fs::read_to_string(source.join("sync.va-sync.jsonl")).unwrap();
        assert!(!bundle.contains("secret-value"), "secret content travelled");
        assert!(
            !bundle.contains(".env"),
            "bundle advertises the secret path"
        );

        // Overwrite refuses without force; secret and .ai targets
        // refuse outright.
        let again = call_tool(
            &source,
            "vibe_assembly_sync_export",
            json!({"path": "sync.va-sync.jsonl"}),
        );
        assert_eq!(again["error"]["data"]["kind"], "io");
        let secret_target = call_tool(
            &source,
            "vibe_assembly_sync_export",
            json!({"path": ".env", "force": true}),
        );
        assert_eq!(secret_target["error"]["data"]["kind"], "secret_path");
        assert_eq!(
            std::fs::read_to_string(source.join(".env")).unwrap(),
            "TOKEN=secret-value\n",
            "secret file untouched"
        );
        let ai_target = call_tool(
            &source,
            "vibe_assembly_sync_export",
            json!({"path": ".ai/bundle.va-sync.jsonl", "force": true}),
        );
        assert_eq!(ai_target["error"]["data"]["kind"], "invalid_bundle_path");

        // ADR-400: a forced re-export over the previous
        // bundle inside the workspace keeps that bundle out
        // of its own manifest and states the exclusion.
        let resp = call_tool(
            &source,
            "vibe_assembly_sync_export",
            json!({"path": "sync.va-sync.jsonl", "force": true, "include_contents": true}),
        );
        assert_eq!(resp["result"]["isError"], false, "{resp}");
        let doc = tool_doc(&resp);
        assert_eq!(doc["manifest_files"], 1, "{doc}");
        assert_eq!(doc["excluded_destination"], "sync.va-sync.jsonl", "{doc}");
        let bundle = std::fs::read_to_string(source.join("sync.va-sync.jsonl")).unwrap();
        assert!(
            !bundle.contains("\"id\":\"sync.va-sync.jsonl\""),
            "bundle carries itself: {bundle}"
        );

        let resp = call_tool(
            &source,
            "vibe_assembly_sync_inspect",
            json!({"path": "sync.va-sync.jsonl"}),
        );
        let doc = tool_doc(&resp);
        assert_eq!(doc["checksums_verified"], true);
        assert_eq!(doc["chats"], 1);

        // Import into a fresh workspace: no confirm, no import.
        let target = mcp_temp_root("sync-dst");
        std::fs::copy(
            source.join("sync.va-sync.jsonl"),
            target.join("sync.va-sync.jsonl"),
        )
        .unwrap();
        let unconfirmed = call_tool(
            &target,
            "vibe_assembly_sync_import",
            json!({"path": "sync.va-sync.jsonl"}),
        );
        assert_eq!(
            unconfirmed["error"]["data"]["kind"],
            "confirmation_required"
        );
        let false_confirm = call_tool(
            &target,
            "vibe_assembly_sync_import",
            json!({"path": "sync.va-sync.jsonl", "confirm": false}),
        );
        assert_eq!(
            false_confirm["error"]["data"]["kind"],
            "confirmation_required"
        );
        let typed = call_tool(
            &target,
            "vibe_assembly_sync_import",
            json!({"path": "sync.va-sync.jsonl", "confirm": "yes"}),
        );
        assert_eq!(typed["error"]["code"], -32602);
        let list = tool_doc(&call_tool(&target, "vibe_assembly_chat_list", json!({})));
        assert_eq!(list["total"], 0, "unconfirmed import wrote something");

        let resp = call_tool(
            &target,
            "vibe_assembly_sync_import",
            json!({"path": "sync.va-sync.jsonl", "confirm": true}),
        );
        assert_eq!(resp["result"]["isError"], false, "{resp}");
        let doc = tool_doc(&resp);
        assert_eq!(doc["chats_added"], 1);
        assert_eq!(doc["changed"], true);
        let shown = tool_doc(&call_tool(
            &target,
            "vibe_assembly_chat_show",
            json!({"chat_id": "chat-alpha"}),
        ));
        assert_eq!(shown["messages_total"], 2);

        // Re-import is a stated no-change (append-only, idempotent).
        let resp = call_tool(
            &target,
            "vibe_assembly_sync_import",
            json!({"path": "sync.va-sync.jsonl", "confirm": true}),
        );
        let doc = tool_doc(&resp);
        assert_eq!(doc["changed"], false);
        assert_eq!(doc["chats_added"], 0);
        let _ = std::fs::remove_dir_all(&source);
        let _ = std::fs::remove_dir_all(&target);
    }

    #[test]
    fn mcp_sync_import_rejects_secret_manifest_and_corrupt_bundle() {
        use va_harness::sync_bundle::{canonical_json, sha256_hex};
        let root = mcp_temp_root("sync-crafted");
        // A checksum-valid bundle whose manifest aims at `.env`:
        // every digest is correct, so only the denylist can stop
        // it — and it must, before any write.
        let payload = json!({
            "path": ".env",
            "size": 4,
            "sha256": "0".repeat(64),
        });
        let header = json!({
            "type": "sync_bundle_header",
            "format": "vibe-assembly-sync-bundle",
            "schema_version": 1,
            "exported_at_ms": 1,
            "origin": "crafted",
            "includes_contents": false,
            "counts": {"chats": 0, "runs": 0, "manifest_files": 1},
        });
        let entry = json!({
            "type": "manifest_file",
            "id": ".env",
            "checksum": format!("sha256:{}", sha256_hex(canonical_json(&payload).as_bytes())),
            "payload": payload,
        });
        let body = format!("{header}\n{entry}\n");
        let trailer = json!({
            "type": "sync_bundle_trailer",
            "entry_count": 1,
            "bundle_checksum": format!("sha256:{}", sha256_hex(body.as_bytes())),
        });
        std::fs::write(
            root.join("crafted.va-sync.jsonl"),
            format!("{body}{trailer}\n"),
        )
        .unwrap();
        let resp = call_tool(
            &root,
            "vibe_assembly_sync_import",
            json!({"path": "crafted.va-sync.jsonl", "confirm": true, "apply_contents": true}),
        );
        assert_eq!(resp["error"]["data"]["kind"], "invalid_entry", "{resp}");
        assert!(
            resp["error"]["data"]["message"]
                .as_str()
                .unwrap()
                .contains("secret denylist"),
            "{resp}"
        );
        assert!(!root.join(".env").exists(), "crafted bundle wrote .env");

        // Corrupt/truncated and edited bundles fail closed with
        // the CLI's structured kinds.
        std::fs::write(root.join("truncated.va-sync.jsonl"), "{\"type\":").unwrap();
        let resp = call_tool(
            &root,
            "vibe_assembly_sync_inspect",
            json!({"path": "truncated.va-sync.jsonl"}),
        );
        assert_eq!(resp["error"]["data"]["kind"], "corrupt_bundle");

        let exported = call_tool(
            &root,
            "vibe_assembly_sync_export",
            json!({"path": "real.va-sync.jsonl"}),
        );
        assert_eq!(exported["result"]["isError"], false, "{exported}");
        let text = std::fs::read_to_string(root.join("real.va-sync.jsonl")).unwrap();
        std::fs::write(
            root.join("edited.va-sync.jsonl"),
            text.replacen("lib.rs", "lib.rx", 1),
        )
        .unwrap();
        let resp = call_tool(
            &root,
            "vibe_assembly_sync_inspect",
            json!({"path": "edited.va-sync.jsonl"}),
        );
        assert_eq!(resp["error"]["data"]["kind"], "checksum_mismatch");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[cfg(unix)]
    #[test]
    fn mcp_seeded_symlinks_cannot_read_patch_or_export_outside() {
        // ADR-214: MCP is agent-facing, so workspace-seeded
        // symlinks get the ADR-213 boundary, not lexical trust.
        let root = mcp_temp_root("seeded-symlinks");
        let outside = mcp_bare_root("seeded-outside");
        std::fs::write(
            root.join(".env"),
            "pub fn secret_marker() -> u32 {\n    7\n}\n",
        )
        .unwrap();
        std::fs::write(
            outside.join("victim.rs"),
            "pub fn victim() -> u32 {\n    1\n}\n",
        )
        .unwrap();
        std::fs::write(outside.join("victim.txt"), "outside victim\n").unwrap();
        std::os::unix::fs::symlink(root.join(".env"), root.join("alias.rs")).unwrap();
        std::os::unix::fs::symlink(&outside, root.join("escape")).unwrap();
        std::os::unix::fs::symlink(root.join(".ai"), root.join("ai-link")).unwrap();
        std::os::unix::fs::symlink(outside.join("victim.txt"), root.join("bundle-link.jsonl"))
            .unwrap();

        for file in ["alias.rs", "escape/victim.rs", ".env"] {
            let resp = call_tool(&root, "vibe_assembly_list_blocks", json!({"file": file}));
            assert!(resp.get("error").is_some(), "{file}: {resp}");
            assert!(
                !resp.to_string().contains("pub fn secret_marker"),
                "{file} leaked secret content: {resp}"
            );
            assert!(
                !resp.to_string().contains("pub fn victim"),
                "{file} leaked outside content: {resp}"
            );
        }
        for file in ["alias.rs", "escape/victim.rs"] {
            let resp = call_tool(
                &root,
                "vibe_assembly_patch_block",
                json!({
                    "file": file,
                    "target_hash": "0000",
                    "replacement": "pub fn pwned() {}"
                }),
            );
            assert!(resp.get("error").is_some(), "{file}: {resp}");
        }
        assert_eq!(
            std::fs::read_to_string(outside.join("victim.rs")).unwrap(),
            "pub fn victim() -> u32 {\n    1\n}\n"
        );
        assert_eq!(
            std::fs::read_to_string(root.join(".env")).unwrap(),
            "pub fn secret_marker() -> u32 {\n    7\n}\n"
        );

        for path in [
            "escape/bundle.va-sync.jsonl",
            "bundle-link.jsonl",
            "ai-link/bundle.va-sync.jsonl",
        ] {
            let resp = call_tool(
                &root,
                "vibe_assembly_sync_export",
                json!({"path": path, "force": true}),
            );
            assert!(resp.get("error").is_some(), "{path}: {resp}");
        }
        assert!(!outside.join("bundle.va-sync.jsonl").exists());
        assert!(!root.join(".ai").join("bundle.va-sync.jsonl").exists());
        assert_eq!(
            std::fs::read_to_string(outside.join("victim.txt")).unwrap(),
            "outside victim\n"
        );

        let resp = call_tool(
            &root,
            "vibe_assembly_sync_inspect",
            json!({"path": "alias.rs"}),
        );
        assert_eq!(resp["error"]["data"]["kind"], "secret_path", "{resp}");
        let _ = std::fs::remove_dir_all(&root);
        let _ = std::fs::remove_dir_all(&outside);
    }

    #[test]
    fn mcp_orient_expands_with_receipt_and_refuses_bad_args() {
        // ADR-422: the MCP surface reveals a ranked chunk
        // inside the explicit budget, expansion carries the
        // receipt state back with no repeats, and unknown,
        // mistyped, missing, or out-of-range arguments refuse
        // -32602 naming the argument.
        let root = mcp_temp_root("orient");
        std::fs::create_dir_all(root.join("src")).unwrap();
        std::fs::write(
            root.join("src/lib.rs"),
            "pub mod alpha;\npub fn run() { alpha::parse(); }\n",
        )
        .unwrap();
        std::fs::write(
            root.join("src/alpha.rs"),
            "pub fn parse() { shared(); }\npub fn shared() {}\n",
        )
        .unwrap();
        std::fs::write(root.join("src/beta.rs"), "pub fn shared() {}\n").unwrap();

        let resp = call_tool(
            &root,
            "vibe_assembly_orient",
            json!({"query": "parse shared", "budget_bytes": 20000, "step_bytes": 700}),
        );
        assert_eq!(resp["result"]["isError"], false, "{resp}");
        let doc = tool_doc(&resp);
        assert_eq!(doc["status"], "ok", "{doc}");
        assert_eq!(doc["receipt"]["step"], 0);
        assert!(
            doc["receipt"]["cumulative_bytes"].as_u64().unwrap() <= 20000,
            "{doc}"
        );
        assert_eq!(
            doc["receipt"]["remaining_bytes"].as_u64().unwrap(),
            20000 - doc["receipt"]["cumulative_bytes"].as_u64().unwrap()
        );
        assert!(
            ["expand", "cut_slice", "budget_exhausted"]
                .contains(&doc["next_action"].as_str().unwrap()),
            "{doc}"
        );
        assert!(
            doc["ambiguous_edges"]
                .as_array()
                .unwrap()
                .iter()
                .all(|edge| edge["confidence"] == "ambiguous" && edge["to_file"].is_null()),
            "ambiguous edges labelled, target unclaimed: {doc}"
        );
        assert!(
            doc["exact_edges"]
                .as_array()
                .unwrap()
                .iter()
                .all(|edge| edge["confidence"] != "ambiguous"),
            "{doc}"
        );

        if doc["next_action"] == "expand" {
            let resp = call_tool(
                &root,
                "vibe_assembly_orient",
                json!({
                    "query": "parse shared",
                    "budget_bytes": 20000,
                    "step_bytes": 700,
                    "step": 1,
                    "spent_bytes": doc["receipt"]["cumulative_bytes"],
                    "seen_ids": doc["seen_ids"],
                }),
            );
            assert_eq!(resp["result"]["isError"], false, "{resp}");
            let next = tool_doc(&resp);
            assert_eq!(next["receipt"]["step"], 1);
            assert_eq!(
                next["receipt"]["cumulative_bytes"].as_u64().unwrap(),
                doc["receipt"]["cumulative_bytes"].as_u64().unwrap()
                    + next["receipt"]["bytes_spent_this_step"].as_u64().unwrap()
            );
            let first_ids: Vec<&str> = doc["revealed_ids"]
                .as_array()
                .unwrap()
                .iter()
                .filter_map(|id| id.as_str())
                .collect();
            for id in next["revealed_ids"].as_array().unwrap() {
                assert!(
                    !first_ids.contains(&id.as_str().unwrap()),
                    "expansion repeats {id}"
                );
            }
        }

        for (args, named) in [
            (json!({"budget_bytes": 4000}), "query"),
            (json!({"query": "parse"}), "budget_bytes"),
            (json!({"query": "parse", "budget_bytes": 0}), "budget_bytes"),
            (
                json!({"query": "parse", "budget_bytes": "4000"}),
                "budget_bytes",
            ),
            (
                json!({"query": "parse", "budget_bytes": 4000, "bogus": 1}),
                "bogus",
            ),
            (
                json!({"query": "parse", "budget_bytes": 4000, "seen_ids": [1]}),
                "seen_ids",
            ),
            (
                json!({"query": "parse", "budget_bytes": 4000, "step": 1}),
                "seen_ids",
            ),
        ] {
            let resp = call_tool(&root, "vibe_assembly_orient", args);
            assert_eq!(resp["error"]["code"], -32602, "{named}: {resp}");
            let message = resp["error"]["message"].as_str().unwrap_or("");
            assert!(
                message.contains(named),
                "refusal must name {named}: {message}"
            );
        }
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn mcp_graph_health_cycles_candidates_bounded_and_labelled() {
        let root = mcp_temp_root("graph-health");
        let src = root.join("src");
        std::fs::create_dir_all(&src).unwrap();
        std::fs::write(
            src.join("a.rs"),
            "use crate::b::bee;\npub fn aye() { bee(); }\n",
        )
        .unwrap();
        std::fs::write(
            src.join("b.rs"),
            "use crate::c::cee;\npub fn bee() { cee(); }\n",
        )
        .unwrap();
        std::fs::write(
            src.join("c.rs"),
            "use crate::a::aye;\npub fn cee() { aye(); }\n",
        )
        .unwrap();
        std::fs::write(
            src.join("e.rs"),
            "fn orphan_helper() {}\nfn dup() {}\npub fn call_dup() { dup(); }\n",
        )
        .unwrap();
        std::fs::write(src.join("f.rs"), "fn dup() {}\n").unwrap();

        let resp = call_tool(&root, "vibe_assembly_graph_health", json!({}));
        assert_eq!(resp["result"]["isError"], false, "{resp}");
        let doc = tool_doc(&resp);
        assert_eq!(doc["cycles"]["total"], 1, "{doc}");
        assert_eq!(
            doc["cycles"]["items"][0],
            json!(["src/a.rs", "src/b.rs", "src/c.rs"])
        );
        let candidates = &doc["dead_code_candidates"];
        assert!(
            candidates["note"]
                .as_str()
                .unwrap()
                .contains("never claimed dead"),
            "{candidates}"
        );
        let names: Vec<&str> = candidates["items"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|c| c["name"].as_str())
            .collect();
        assert!(names.contains(&"orphan_helper"), "{names:?}");
        // Ambiguous inbound is counted, its target never claimed.
        assert!(doc["ambiguous_edges"].as_u64().unwrap() >= 1, "{doc}");
        assert!(
            candidates["ambiguous_inbound_total"].as_u64().unwrap() >= 1,
            "{candidates}"
        );

        // Bounded output states what it omitted; bad bounds refuse.
        let resp = call_tool(
            &root,
            "vibe_assembly_graph_health",
            json!({"max_candidates": 1}),
        );
        let doc = tool_doc(&resp);
        assert_eq!(doc["dead_code_candidates"]["shown"], 1);
        assert!(
            doc["dead_code_candidates"]["omitted"].as_u64().unwrap() >= 1,
            "{doc}"
        );
        let bad = call_tool(
            &root,
            "vibe_assembly_graph_health",
            json!({"max_cycles": 0}),
        );
        assert_eq!(bad["error"]["code"], -32602);
        let _ = std::fs::remove_dir_all(&root);
    }
    /// ADR-191: argument ranges/defaults are machine-readable in
    /// the slim catalog and enforced fail-closed — a truncating
    /// cast, a silently defaulted required action, and unbounded
    /// counts were guesses the schema never stated.
    #[test]
    fn mcp_argument_ranges_defaults_fail_closed() {
        let root = mcp_temp_root("arg-semantics");
        // session_dag action is required: no silent "status".
        let resp = call_tool(&root, "vibe_assembly_session_dag", json!({}));
        assert_eq!(resp["error"]["code"], -32602, "{resp}");
        let resp = call_tool(
            &root,
            "vibe_assembly_session_dag",
            json!({"action": "status"}),
        );
        assert_eq!(resp["result"]["isError"], false, "{resp}");
        // max_steps above u32::MAX must not truncate to a valid 1.
        let resp = call_tool(
            &root,
            "vibe_assembly_run_task",
            json!({"task": "x", "offline_mock": true, "max_steps": 4294967297u64}),
        );
        assert_eq!(resp["error"]["code"], -32602, "{resp}");
        // Role-map limits likewise, and nothing lands on disk.
        for limits in [
            json!({"max_steps": 4294967297u64}),
            json!({"max_depth": 4294967297u64}),
        ] {
            let resp = call_tool(
                &root,
                "vibe_assembly_agent_roles",
                json!({"action": "set", "limits": limits}),
            );
            assert_eq!(resp["error"]["code"], -32602, "{resp}");
        }
        assert!(
            !root.join(".ai").join("agent_roles.json").exists(),
            "refused limits must not write the role map"
        );
        // top_n is bounded before any Router fetch.
        for bad in [0, 501] {
            let resp = call_tool(
                &root,
                "vibe_assembly_recommend_models",
                json!({"role": "code", "top_n": bad}),
            );
            assert_eq!(resp["error"]["code"], -32602, "top_n {bad}: {resp}");
        }
        // repomap budget 0 is a caller error, not an empty map.
        let resp = call_tool(&root, "vibe_assembly_repomap", json!({"max_tokens": 0}));
        assert_eq!(resp["error"]["code"], -32602, "{resp}");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn mcp_slim_catalog_keeps_machine_readable_ranges_and_defaults() {
        let bare = mcp_bare_root("slim-ranges");
        let req = json!({
            "jsonrpc": "2.0", "id": 3, "method": "tools/list", "params": {}
        })
        .to_string();
        let resp: Value = serde_json::from_str(&handle_mcp_request(&req, &bare).unwrap()).unwrap();
        let tools = resp["result"]["tools"].as_array().unwrap();
        let run = tools
            .iter()
            .find(|t| t["name"] == "vibe_assembly_run_task")
            .unwrap();
        let props = &run["inputSchema"]["properties"];
        assert_eq!(props["max_steps"]["minimum"], 1);
        assert_eq!(props["max_steps"]["maximum"], 1000);
        assert_eq!(props["run_timeout_ms"]["minimum"], 1000);
        assert_eq!(props["run_timeout_ms"]["maximum"], 3600000);
        assert_eq!(props["wait_ms"]["default"], 0);
        assert_eq!(props["mode"]["default"], "code");
        assert!(
            props["max_steps"].get("description").is_none(),
            "slim catalog strips prose, keeps semantics: {props}"
        );
        // ADR-192: nested roles/limits ranges ride the slim
        // catalog too — they were prose-only, so a caller forming
        // a set call from tools/list alone guessed them.
        let roles_tool = tools
            .iter()
            .find(|t| t["name"] == "vibe_assembly_agent_roles")
            .unwrap();
        let rprops = &roles_tool["inputSchema"]["properties"];
        let limits = &rprops["limits"]["properties"];
        assert_eq!(limits["max_steps"]["minimum"], 1);
        assert_eq!(limits["max_steps"]["maximum"], 1000);
        assert_eq!(limits["max_depth"]["maximum"], 5);
        assert_eq!(limits["transport_retry_budget_ms"]["minimum"], 10000);
        assert_eq!(limits["transport_retry_budget_ms"]["maximum"], 600000);
        assert_eq!(limits["gate_exclude_packages"]["maxItems"], 64);
        assert_eq!(rprops["limits"]["additionalProperties"], false);
        let entry = &rprops["roles"]["additionalProperties"];
        assert_eq!(entry["required"], json!(["model"]));
        assert_eq!(entry["additionalProperties"], false);
        assert_eq!(entry["properties"]["max_tokens"]["maximum"], 131072);
        assert_eq!(entry["properties"]["call_timeout_ms"]["minimum"], 10000);
        assert_eq!(entry["properties"]["effort"]["default"], "auto");
        assert_eq!(entry["properties"]["fallbacks"]["maxItems"], 5);
        assert_eq!(
            entry["properties"]["tools"]["properties"]["patch"]["default"],
            false
        );
        // Omitted limits keep current values: no schema default
        // may claim a fresh-map value resets an existing map.
        assert!(limits["max_steps"].get("default").is_none(), "{limits}");
        // ADR-193: the free-form maps state their key set and
        // value shape in the slim catalog, and plan steps state
        // their item shape and cap.
        let role_keys = json!(["boss", "code", "debug", "judge", "agent", "chat", "finder"]);
        assert_eq!(props["role_models"]["propertyNames"]["enum"], role_keys);
        assert_eq!(
            props["role_models"]["additionalProperties"]["type"],
            "string"
        );
        assert_eq!(props["role_effort"]["propertyNames"]["enum"], role_keys);
        assert!(
            props["role_effort"]["additionalProperties"]["enum"]
                .as_array()
                .is_some_and(|values| values.iter().any(|v| v == "deep")),
            "role_effort values state the effort enum with aliases: {props}"
        );
        let plan = tools
            .iter()
            .find(|t| t["name"] == "vibe_assembly_plan")
            .unwrap();
        let pprops = &plan["inputSchema"]["properties"];
        assert_eq!(pprops["steps"]["minItems"], 1);
        assert_eq!(pprops["steps"]["maxItems"], 50);
        assert_eq!(
            pprops["steps"]["items"]["required"],
            json!(["role", "task"])
        );
        assert_eq!(pprops["steps"]["items"]["additionalProperties"], false);
        assert_eq!(
            pprops["steps"]["items"]["properties"]["role"]["enum"],
            json!(["boss", "code", "debug", "judge", "agent", "chat"])
        );
        assert_eq!(pprops["files_touched"]["items"]["type"], "string");
        // ADR-197: tournament candidate/patch key closure and
        // the computer-use action/target item schemas ride the
        // slim catalog too, the last free-form family.
        let tournament = tools
            .iter()
            .find(|t| t["name"] == "vibe_assembly_tournament_step")
            .unwrap();
        let candidates = &tournament["inputSchema"]["properties"]["candidates"];
        assert_eq!(candidates["maxItems"], 16);
        assert_eq!(candidates["items"]["additionalProperties"], false);
        assert_eq!(
            candidates["items"]["properties"]["patches"]["items"]["additionalProperties"],
            false
        );
        let cu = tools
            .iter()
            .find(|t| t["name"] == "vibe_assembly_computer_use_dry_run")
            .unwrap();
        let cprops = &cu["inputSchema"]["properties"];
        assert_eq!(cprops["actions"]["minItems"], 1);
        assert_eq!(cprops["actions"]["maxItems"], 50);
        let variants = cprops["actions"]["items"]["oneOf"].as_array().unwrap();
        assert_eq!(variants.len(), 10, "one variant per action type");
        let click = variants
            .iter()
            .find(|v| v["properties"]["type"]["const"] == "click")
            .unwrap();
        assert_eq!(
            click["required"],
            json!(["type", "button", "x", "y"]),
            "{click}"
        );
        assert_eq!(click["additionalProperties"], false);
        assert_eq!(
            cprops["target"]["required"],
            json!(["app_name", "window_title", "is_password_or_payment"])
        );
        assert_eq!(cprops["target"]["additionalProperties"], false);
        let _ = std::fs::remove_dir_all(&bare);
    }

    /// ADR-192: nested argument mistakes refuse at validation
    /// with the exact dotted path, before the handler runs and
    /// before anything lands on disk.
    #[test]
    fn mcp_nested_roles_limits_arguments_fail_closed() {
        let root = mcp_temp_root("nested-args");
        let cases: Vec<(Value, &str)> = vec![
            (
                json!({"action": "set", "limits": {"max_steps": 1001}}),
                "limits.max_steps",
            ),
            (
                json!({"action": "set", "limits": {"max_depth": 0}}),
                "limits.max_depth",
            ),
            (
                json!({"action": "set", "limits": {"bogus_limit": 1}}),
                "limits.bogus_limit",
            ),
            (
                json!({"action": "set", "roles": {"code": {"model": "m", "max_tokens": 131073}}}),
                "roles.code.max_tokens",
            ),
            (
                json!({"action": "set", "roles": {"code": {"effort": "high"}}}),
                "roles.code.model",
            ),
            (
                json!({"action": "set", "roles": {"code": {"model": "m", "effort": "ludicrous"}}}),
                "roles.code.effort",
            ),
            (
                json!({"action": "set", "roles": {"code": {"model": "m", "tools": {"shell": true}}}}),
                "roles.code.tools.shell",
            ),
            (
                json!({"action": "set", "roles": {"code": {"model": "m", "fallbacks": ["a", "b", "c", "d", "e", "f"]}}}),
                "roles.code.fallbacks",
            ),
            (
                json!({"action": "set", "limits": {"gate_exclude_packages": vec!["p"; 65]}}),
                "limits.gate_exclude_packages",
            ),
        ];
        for (args, path) in cases {
            let resp = call_tool(&root, "vibe_assembly_agent_roles", args);
            assert_eq!(resp["error"]["code"], -32602, "{path}: {resp}");
            let message = resp["error"]["message"].as_str().unwrap_or("");
            assert!(
                message.contains(path),
                "refusal must name {path}: {message}"
            );
        }
        assert!(
            !root.join(".ai").join("agent_roles.json").exists(),
            "refused nested arguments must not write the role map"
        );
        // A valid nested set still lands, aliases included.
        let resp = call_tool(
            &root,
            "vibe_assembly_agent_roles",
            json!({"action": "set",
                   "roles": {"code": {"model": "m", "effort": "deep", "max_tokens": 8192,
                                      "tools": {"patch": true}, "fallbacks": ["n"]}},
                   "limits": {"max_steps": 25, "gate_exclude_packages": ["va-desktop"]}}),
        );
        assert_eq!(resp["result"]["isError"], false, "{resp}");
        let doc = tool_doc(&resp);
        assert_eq!(doc["roles"]["code"]["effort"], "high", "{doc}");
        assert_eq!(doc["limits"]["max_steps"], 25, "{doc}");
        let _ = std::fs::remove_dir_all(&root);
    }

    /// ADR-193: the free-form map/array arguments
    /// (`role_models`, `role_effort`, plan `steps`) state their
    /// key sets and value shapes in the schema, and a mistake
    /// refuses with its exact path before any handler runs —
    /// an unknown role key used to be silently dropped while
    /// the run proceeded on the mapped model.
    #[test]
    fn mcp_free_form_role_and_plan_arguments_fail_closed() {
        let root = mcp_temp_root("free-form-args");
        let cases: Vec<(&str, Value, &str)> = vec![
            (
                "vibe_assembly_run_task",
                json!({"task": "t", "role_models": {"cod": "m"}}),
                "role_models.cod",
            ),
            (
                "vibe_assembly_run_task",
                json!({"task": "t", "role_effort": {"wizard": "high"}}),
                "role_effort.wizard",
            ),
            (
                "vibe_assembly_run_task",
                json!({"task": "t", "role_models": {"code": 42}}),
                "role_models.code",
            ),
            (
                "vibe_assembly_run_task",
                json!({"task": "t", "role_effort": {"code": "ludicrous"}}),
                "role_effort.code",
            ),
            // Handler-owned: a schema cannot state non-empty /
            // no-internal-whitespace model ids.
            (
                "vibe_assembly_run_task",
                json!({"task": "t", "role_models": {"code": ""}}),
                "role_models.code",
            ),
            (
                "vibe_assembly_run_task",
                json!({"task": "t", "role_models": {"code": "a b"}}),
                "role_models.code",
            ),
            (
                "vibe_assembly_agent_roles",
                json!({"action": "set", "roles": {"cod": {"model": "m"}}}),
                "roles.cod",
            ),
            (
                "vibe_assembly_plan",
                json!({"action": "create", "steps": [{"role": "code", "task": "t", "bogus": 1}]}),
                "steps[0].bogus",
            ),
            (
                "vibe_assembly_plan",
                json!({"action": "create", "steps": [{"role": "finder", "task": "t"}]}),
                "steps[0].role",
            ),
            (
                "vibe_assembly_plan",
                json!({"action": "create", "steps": [{"role": "code"}]}),
                "steps[0].task",
            ),
            (
                "vibe_assembly_plan",
                json!({"action": "create", "steps": [{"role": "code", "task": "t", "mode": "teleport"}]}),
                "steps[0].mode",
            ),
            (
                "vibe_assembly_plan",
                json!({"action": "run", "plan_id": "plan-x", "role_models": {"cod": "m"}}),
                "role_models.cod",
            ),
            (
                "vibe_assembly_plan",
                json!({"action": "step", "plan_id": "plan-x", "files_touched": [42]}),
                "files_touched",
            ),
        ];
        for (tool, args, path) in cases {
            let resp = call_tool(&root, tool, args);
            assert_eq!(resp["error"]["code"], -32602, "{path}: {resp}");
            let message = resp["error"]["message"].as_str().unwrap_or("");
            assert!(
                message.contains(path),
                "refusal must name {path}: {message}"
            );
        }
        // The handler itself refuses a canonical duplicate the
        // schema cannot see (`agent` beside its `hermes` alias).
        let err = mcp_role_overrides(&json!({
            "role_models": {"agent": "m", "hermes": "n"}
        }))
        .unwrap_err();
        assert!(
            err["message"].as_str().unwrap_or("").contains("duplicates"),
            "{err}"
        );
        // Valid shapes still land: a plan with id/mode steps,
        // previewed with an external boss and an effort alias.
        let created = call_tool(
            &root,
            "vibe_assembly_plan",
            json!({"action": "create", "steps": [
                {"id": "decide", "role": "boss", "task": "decide", "mode": "chat"},
                {"role": "code", "task": "implement"}
            ]}),
        );
        assert_eq!(created["result"]["isError"], false, "{created}");
        let preview = call_tool(
            &root,
            "vibe_assembly_plan",
            json!({"action": "preview",
                   "steps": [{"role": "boss", "task": "decide"}],
                   "role_models": {"boss": "external"},
                   "role_effort": {"boss": "deep"}}),
        );
        assert_eq!(preview["result"]["isError"], false, "{preview}");
        let _ = std::fs::remove_dir_all(&root);
    }

    /// ADR-197: the last free-form object arguments close their
    /// key sets in the schema — tournament candidate/patch
    /// objects and the computer-use action/target shapes — and a
    /// mistake refuses with its exact path before any handler
    /// runs. A typo'd `cost_micro` used to read as cost 0 while
    /// the tournament judged a different candidate than stated.
    #[test]
    fn mcp_tournament_and_computer_use_arguments_fail_closed() {
        let root = mcp_temp_root("tournament-cu-args");
        let candidate = |extra: Value| {
            let mut base = json!({
                "id": "a", "description": "d",
                "patches": [{"file": "src/lib.rs", "target_hash": "abc", "replacement": "x"}]
            });
            if let (Some(obj), Some(patch)) = (base.as_object_mut(), extra.as_object()) {
                for (k, v) in patch {
                    obj.insert(k.clone(), v.clone());
                }
            }
            json!({"candidates": [base]})
        };
        let target = json!({
            "app_name": "TestApp", "window_title": "Doc",
            "is_password_or_payment": false
        });
        let cases: Vec<(&str, Value, &str)> = vec![
            (
                "vibe_assembly_tournament_step",
                candidate(json!({"cost_micro": 5})),
                "candidates[0].cost_micro",
            ),
            (
                "vibe_assembly_tournament_step",
                json!({"candidates": [{"id": "a", "description": "d", "patches": [
                    {"file": "src/lib.rs", "target_hash": "abc", "replacement": "x", "bogus": 1}
                ]}]}),
                "candidates[0].patches[0].bogus",
            ),
            (
                "vibe_assembly_tournament_step",
                json!({"candidates": [{"id": "a", "description": "d", "patches": [
                    {"target_hash": "abc", "replacement": "x"}
                ]}]}),
                "candidates[0].patches[0].file",
            ),
            (
                "vibe_assembly_tournament_step",
                json!({"candidates": [{"description": "d", "patches": []}]}),
                "candidates[0].id",
            ),
            (
                "vibe_assembly_computer_use_dry_run",
                json!({"actions": [{"type": "teleport", "x": 1, "y": 2}]}),
                "actions[0].type",
            ),
            (
                "vibe_assembly_computer_use_dry_run",
                json!({"actions": [{"type": "click", "x": 1, "y": 2}]}),
                "actions[0].button",
            ),
            (
                "vibe_assembly_computer_use_dry_run",
                json!({"actions": [{"type": "click", "button": "pinky", "x": 1, "y": 2}]}),
                "actions[0].button",
            ),
            (
                "vibe_assembly_computer_use_dry_run",
                json!({"actions": [{"type": "drag", "from_x": 0, "from_y": 0, "to_x": 1}]}),
                "actions[0].to_y",
            ),
            (
                "vibe_assembly_computer_use_dry_run",
                json!({"actions": [{"type": "wait", "ms": -5}]}),
                "actions[0].ms",
            ),
            (
                "vibe_assembly_computer_use_dry_run",
                json!({"actions": [{"type": "keypress", "keys": []}]}),
                "actions[0].keys",
            ),
            (
                "vibe_assembly_computer_use_dry_run",
                json!({"actions": [{"type": "type", "text": ""}]}),
                "actions[0].text",
            ),
            (
                "vibe_assembly_computer_use_dry_run",
                json!({"actions": [{"type": "screenshot"}],
                       "target": {"app_name": "TestApp", "window_title": "Doc",
                                  "is_password_or_paymnt": true}}),
                "target.is_password_or_paymnt",
            ),
            (
                "vibe_assembly_computer_use_dry_run",
                json!({"actions": [{"type": "screenshot"}],
                       "target": {"app_name": "TestApp", "window_title": "Doc",
                                  "is_password_or_payment": "true"}}),
                "target.is_password_or_payment",
            ),
        ];
        for (tool, args, path) in cases {
            let resp = call_tool(&root, tool, args);
            assert_eq!(resp["error"]["code"], -32602, "{path}: {resp}");
            let message = resp["error"]["message"].as_str().unwrap_or("");
            assert!(
                message.contains(path),
                "refusal must name {path}: {message}"
            );
        }
        // The unknown-type refusal names every known action type,
        // so the retry is a copy, not a guess.
        let resp = call_tool(
            &root,
            "vibe_assembly_computer_use_dry_run",
            json!({"actions": [{"type": "teleport"}]}),
        );
        let message = resp["error"]["message"].as_str().unwrap_or("");
        for kind in [
            "screenshot",
            "move",
            "click",
            "double_click",
            "drag",
            "scroll",
            "keypress",
            "type",
            "wait",
            "takeover",
        ] {
            assert!(message.contains(kind), "must name {kind}: {message}");
        }
        // Valid shapes still land: every action variant in one
        // approved, allowlisted batch simulates, and a target
        // without the optional domain/field_hint is accepted.
        let resp = call_tool(
            &root,
            "vibe_assembly_computer_use_dry_run",
            json!({
                "actions": [
                    {"type": "screenshot"},
                    {"type": "move", "x": 1, "y": 2},
                    {"type": "click", "button": "left", "x": 10, "y": 10},
                    {"type": "double_click", "button": "right", "x": 10, "y": 10},
                    {"type": "drag", "from_x": 0, "from_y": 0, "to_x": 5, "to_y": 5},
                    {"type": "scroll", "x": 10, "y": 10, "dx": 0, "dy": -3},
                    {"type": "keypress", "keys": ["ctrl", "s"]},
                    {"type": "type", "text": "hello"},
                    {"type": "wait", "ms": 5}
                ],
                "target": target,
                "approved": true,
                "allowed_apps": ["TestApp"]
            }),
        );
        assert_eq!(resp["result"]["isError"], false, "{resp}");
        let text = resp["result"]["content"][0]["text"].as_str().unwrap();
        let body: Value = serde_json::from_str(text).unwrap();
        assert_eq!(body["verdict"], "allowed", "{body}");
        assert_eq!(body["executed"], 9, "{body}");
        let _ = std::fs::remove_dir_all(&root);
    }

    /// ADR-198: null semantics are explicit and consistent. A
    /// top-level argument given as null counts as omitted on
    /// every tool (stripped at the boundary); a nested null
    /// refuses in the validator with its exact path instead of
    /// reaching whichever handler parses that shape, unless the
    /// schema states `"nullable": true`. An unknown key refuses
    /// even when its value is null.
    #[test]
    fn mcp_null_semantics_are_explicit_and_consistent() {
        let root = mcp_temp_root("null-semantics");
        let refusals: Vec<(&str, Value, &str)> = vec![
            // Nested object fields, required and optional alike.
            (
                "vibe_assembly_agent_roles",
                json!({"action": "set", "limits": {"max_steps": null}}),
                "limits.max_steps",
            ),
            (
                "vibe_assembly_agent_roles",
                json!({"action": "set", "roles": {"code": {"model": null}}}),
                "roles.code.model",
            ),
            (
                "vibe_assembly_agent_roles",
                json!({"action": "set", "roles": {"code": {"model": "m", "effort": null}}}),
                "roles.code.effort",
            ),
            (
                "vibe_assembly_agent_roles",
                json!({"action": "set", "roles": {"code": {"model": "m", "tools": {"patch": null}}}}),
                "roles.code.tools.patch",
            ),
            // Map values and map entries themselves.
            (
                "vibe_assembly_run_task",
                json!({"task": "t", "role_models": {"code": null}}),
                "role_models.code",
            ),
            (
                "vibe_assembly_agent_roles",
                json!({"action": "set", "roles": {"code": null}}),
                "roles.code",
            ),
            // Array items, rich and plain alike.
            (
                "vibe_assembly_plan",
                json!({"action": "create", "steps": [{"role": null, "task": "t"}]}),
                "steps[0].role",
            ),
            (
                "vibe_assembly_plan",
                json!({"action": "create", "steps": [null]}),
                "steps[0]",
            ),
            (
                "vibe_assembly_plan",
                json!({"action": "step", "plan_id": "plan-x", "files_touched": ["a.rs", null]}),
                "files_touched[1]",
            ),
            (
                "vibe_assembly_agent_roles",
                json!({"action": "set", "roles": {"code": {"model": "m", "fallbacks": [null]}}}),
                "roles.code.fallbacks[0]",
            ),
            // Discriminated items and their required fields.
            (
                "vibe_assembly_computer_use_dry_run",
                json!({"actions": [{"type": "click", "button": null, "x": 1, "y": 2}]}),
                "actions[0].button",
            ),
            (
                "vibe_assembly_computer_use_dry_run",
                json!({"actions": [null]}),
                "actions[0]",
            ),
            (
                "vibe_assembly_computer_use_dry_run",
                json!({"actions": [{"type": "screenshot"}],
                       "target": {"app_name": null, "window_title": "Doc",
                                  "is_password_or_payment": false}}),
                "target.app_name",
            ),
            (
                "vibe_assembly_tournament_step",
                json!({"candidates": [{"id": null, "description": "d", "patches": []}]}),
                "candidates[0].id",
            ),
            // The live tool (ADR-200, cloned schemas) obeys the
            // same nested-null rule as dry-run (ADR-202 rebase
            // seam): no null smuggles past enable/allowlist.
            (
                "vibe_assembly_computer_use_live",
                json!({"actions": [{"type": "click", "button": null, "x": 1, "y": 2}],
                       "target": {"app_name": "TestApp", "window_title": "Doc",
                                  "is_password_or_payment": false},
                       "enable_live": true, "allowed_apps": ["TestApp"]}),
                "actions[0].button",
            ),
            (
                "vibe_assembly_computer_use_live",
                json!({"actions": [{"type": "screenshot"}],
                       "target": {"app_name": null, "window_title": "Doc",
                                  "is_password_or_payment": false},
                       "enable_live": true, "allowed_apps": ["TestApp"]}),
                "target.app_name",
            ),
            (
                "vibe_assembly_computer_use_live",
                json!({"actions": [{"type": "screenshot"}],
                       "target": {"app_name": "TestApp", "window_title": "Doc",
                                  "is_password_or_payment": false},
                       "enable_live": true, "allowed_apps": [null]}),
                "allowed_apps[0]",
            ),
            (
                "vibe_assembly_computer_use_live",
                json!({"actions": [{"type": "screenshot"}],
                       "target": {"app_name": "TestApp", "window_title": "Doc",
                                  "is_password_or_payment": false},
                       "enable_live": true, "allowed_apps": ["TestApp"],
                       "bogus": null}),
                "bogus",
            ),
            // An unknown key refuses even carrying null, at top
            // level and nested: null never bypasses key closure.
            (
                "vibe_assembly_run_task",
                json!({"task": "t", "offline_mok": null}),
                "offline_mok",
            ),
            (
                "vibe_assembly_agent_roles",
                json!({"action": "set", "limits": {"max_step": null}}),
                "limits.max_step",
            ),
            (
                "vibe_assembly_run_task",
                json!({"task": "t", "role_models": {"cod": null}}),
                "role_models.cod",
            ),
        ];
        for (tool, args, path) in refusals {
            let resp = call_tool(&root, tool, args);
            assert_eq!(resp["error"]["code"], -32602, "{path}: {resp}");
            let message = resp["error"]["message"].as_str().unwrap_or("");
            assert!(
                message.contains(path),
                "refusal must name {path}: {message}"
            );
        }
        // No refused set wrote the role map.
        assert!(
            !root.join(".ai").join("agent_roles.json").exists(),
            "refused nested nulls must not write the role map"
        );
        // Top-level null counts as omitted, uniformly: a
        // Some(v)-matching handler (doctor probe/local_offer,
        // computer-use target/approved) and an and_then handler
        // read it the same way.
        let resp = call_tool(
            &root,
            "vibe_assembly_agent_doctor",
            json!({"probe": null, "local_offer": null, "models_timeout_ms": null}),
        );
        assert_eq!(resp["result"]["isError"], false, "{resp}");
        let resp = call_tool(
            &root,
            "vibe_assembly_computer_use_dry_run",
            json!({"actions": [{"type": "screenshot"}], "target": null, "approved": null}),
        );
        assert_eq!(resp["result"]["isError"], false, "{resp}");
        let resp = call_tool(
            &root,
            "vibe_assembly_agent_roles",
            json!({"action": "get", "roles": null, "limits": null}),
        );
        assert_eq!(resp["result"]["isError"], false, "{resp}");
        // Top-level null on the live tool is omitted, so the
        // enable gate sees no enable and no allowlist: denied
        // verdict, zero execution, and no live indicator file
        // (refusal before any driver exists).
        let resp = call_tool(
            &root,
            "vibe_assembly_computer_use_live",
            json!({"actions": [{"type": "screenshot"}],
                   "target": {"app_name": "TestApp", "window_title": "Doc",
                              "domain": null, "field_hint": null,
                              "is_password_or_payment": false},
                   "enable_live": null, "allowed_apps": null,
                   "allowed_domains": null, "approver": null}),
        );
        assert_eq!(resp["result"]["isError"], false, "{resp}");
        let text = resp["result"]["content"][0]["text"].as_str().unwrap_or("");
        assert!(text.contains("\"verdict\": \"denied\""), "{text}");
        assert!(text.contains("\"executed\": 0"), "{text}");
        assert!(
            !root.join(".ai").join("computer_use_live.json").exists(),
            "denied live call must not write the live indicator"
        );
        // Blank allowlist entries refuse before any driver too:
        // a whitespace-only app is not an allowlist (ADR-202).
        for apps in [json!([""]), json!(["  "]), json!(["TestApp", ""])] {
            let resp = call_tool(
                &root,
                "vibe_assembly_computer_use_live",
                json!({"actions": [{"type": "screenshot"}],
                       "target": {"app_name": "TestApp", "window_title": "Doc",
                                  "is_password_or_payment": false},
                       "enable_live": true, "allowed_apps": apps}),
            );
            let text = resp["result"]["content"][0]["text"].as_str().unwrap_or("");
            assert!(text.contains("\"verdict\": \"denied\""), "{text}");
            assert!(
                text.contains("blank"),
                "reason must name the blank entry: {text}"
            );
            assert!(
                !root.join(".ai").join("computer_use_live.json").exists(),
                "blank-allowlist refusal must not write the live indicator"
            );
        }
        // The two schema-nullable nested fields accept null as
        // absent, and they are the only nullable fields in the
        // catalog, so a new one is a deliberate schema change.
        let resp = call_tool(
            &root,
            "vibe_assembly_computer_use_dry_run",
            json!({"actions": [{"type": "screenshot"}],
                   "target": {"app_name": "TestApp", "window_title": "Doc",
                              "domain": null, "field_hint": null,
                              "is_password_or_payment": false},
                   "approved": true, "allowed_apps": ["TestApp"]}),
        );
        assert_eq!(resp["result"]["isError"], false, "{resp}");
        fn nullable_paths(value: &Value, path: &str, out: &mut Vec<String>) {
            match value {
                Value::Object(map) => {
                    if map.get("nullable").and_then(|v| v.as_bool()) == Some(true) {
                        out.push(path.to_string());
                    }
                    for (key, child) in map {
                        nullable_paths(child, &format!("{path}.{key}"), out);
                    }
                }
                Value::Array(items) => {
                    for item in items {
                        nullable_paths(item, path, out);
                    }
                }
                _ => {}
            }
        }
        // Per-tool paths (ADR-202): the live tool clones the
        // dry-run target schema verbatim (ADR-200), so the same
        // two nullable fields appear once per computer-use tool.
        // Naming the tool keeps the guard exact: a new nullable
        // field anywhere, or a third tool cloning the target,
        // still fails here deliberately.
        let mut nullable = Vec::new();
        for entry in tool_catalog().as_array().expect("catalog array") {
            let tool = entry["name"].as_str().unwrap_or("<unnamed>");
            nullable_paths(entry, tool, &mut nullable);
        }
        nullable.sort();
        assert_eq!(
            nullable,
            vec![
                "vibe_assembly_computer_use_dry_run.inputSchema.properties.target.properties.domain"
                    .to_string(),
                "vibe_assembly_computer_use_dry_run.inputSchema.properties.target.properties.field_hint"
                    .to_string(),
                "vibe_assembly_computer_use_live.inputSchema.properties.target.properties.domain"
                    .to_string(),
                "vibe_assembly_computer_use_live.inputSchema.properties.target.properties.field_hint"
                    .to_string(),
            ],
            "only target domain/field_hint may be schema-nullable, on the two computer-use tools"
        );
        let _ = std::fs::remove_dir_all(&root);
    }
}
