//! Vibe Assembly CLI - the terminal operations room.
//!
//! Pure Rust. Surface: status, models, doctor, init, reset, --json, --summary,
//! tui/top, profile, session, mcp, patch, blocks, run.

mod render;
mod tui;

use std::path::{Path, PathBuf};
use std::process::ExitCode;

use clap::{Parser, Subcommand};
use va_core::allocator::{allocate, load_knowledge};
use va_core::bootstrap;
use va_core::knowledge::context_window_tokens;
use va_core::local_node::{
    accepted_local_node, discover_lan_workers, load_local_offer, local_health_label,
    local_offer_decision, probe_vibe_local, resolve_discovery_port, resolve_local_offer_target,
    LocalOfferDecision, LocalOfferState,
};
use va_core::lock::check_task_lock;
use va_core::modes::{ExecutionMode, LanguageLens, ReasoningEffort};
use va_core::parser::{parse_active_task, validate_contract, verified_steps};
use va_core::router_client::{
    fetch_v1_models_detailed_with_auth, resolve_models_timeout_ms, resolve_router_endpoint,
    RouterAuth,
};
use va_core::runtime::detect_system_specs;
use va_core::state::Workspace;
use va_harness::chat_store::{
    append_message, bounded_chat_document, create_conversation, list_conversations,
    load_conversation, new_conversation_id, valid_conversation_id, ChatMessage, ChatRole,
    Conversation, CHAT_DOCUMENT_MAX_BYTES, HANDOFF_MAX_BYTES,
};
use va_harness::computer_use::{
    parse_actions_value, parse_target_value, AppApprovalMode, ComputerAction, ComputerUseRunner,
    DryRunDriver, PolicyDecision, SafetyPolicy, ScreenRect, ScreenshotScale, TargetContext,
    SENSITIVE_MARKERS,
};
use va_harness::computer_use_live::{live_driver, run_live_batch, LiveEnable};
use va_harness::engine::{Engine, EngineError, StagnationPolicy};
use va_harness::live_planner::{LivePlannerConfig, LiveRouterPlanner};
use va_harness::session::{ContextWindowConfig, NodeKind, Session};
use va_harness::sync_bundle::{
    export_bundle, import_bundle, inspect_bundle, read_bundle_text, write_bundle_file,
    ExportOptions, ImportOptions, SyncError,
};

use render::{queue_lines, role_icon, Palette};

// ADR-227: every print in this binary is fail-closed. The
// std macros panic on a full disk or closed pipe and
// swallow a read-only descriptor; these keep the call
// sites identical and give the exact exit behaviour of
// va_core::process::print_stdout / print_stderr.
use va_core::{va_eprintln as eprintln, va_print as print, va_println as println};

/// Chat questions are operator text, not a file transfer: one
/// line past this is a piped blob, refused whole (ADR-224).
pub(crate) const MAX_CHAT_LINE_BYTES: usize = 256 * 1024;
/// Menu and model prompts take a token, never a document.
pub(crate) const MAX_PROMPT_LINE_BYTES: usize = 4 * 1024;

/// Read one stdin line with a hard byte cap (ADR-224). The
/// chat REPL and every TUI prompt used `read_line`, which
/// accumulates until a newline however far away it is: a
/// piped or pasted endless line grew memory without bound
/// (the MCP stdio reader was fixed for exactly this in
/// ADR-219; the human stdin surfaces were the census it
/// left). `Ok(None)` is clean EOF before any byte. An
/// over-cap line is drained to its newline in fixed chunks
/// (bounded memory, bounded drain) and refused naming the
/// cap, so the next prompt reads the next line, never the
/// tail of the refused one. Invalid UTF-8 refuses too.
pub(crate) fn read_bounded_line(
    reader: &mut impl std::io::BufRead,
    cap: usize,
) -> Result<Option<String>, String> {
    const MAX_DRAIN_BYTES: usize = 64 * 1024 * 1024;
    let mut line: Vec<u8> = Vec::new();
    let mut drained = 0usize;
    let mut over_cap = false;
    loop {
        // ADR-226: EINTR is not EOF; the line reader retries.
        let chunk = loop {
            match reader.fill_buf() {
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                other => break other.map_err(|e| format!("stdin read failed: {e}"))?,
            }
        };
        if chunk.is_empty() {
            if over_cap {
                return Err(format!(
                    "stdin line is over the {cap}-byte cap; refusing it whole"
                ));
            }
            if line.is_empty() {
                return Ok(None);
            }
            break;
        }
        let newline = chunk.iter().position(|b| *b == b'\n');
        let take = newline.map(|at| at + 1).unwrap_or(chunk.len());
        if over_cap {
            drained += take;
            if drained > MAX_DRAIN_BYTES {
                return Err(format!(
                    "stdin line is over the {cap}-byte cap and past the drain bound; refusing"
                ));
            }
        } else if line.len() + take > cap {
            over_cap = true;
            drained = line.len() + take;
            line = Vec::new();
        } else {
            line.extend_from_slice(&chunk[..take]);
        }
        reader.consume(take);
        if newline.is_some() {
            if over_cap {
                return Err(format!(
                    "stdin line is over the {cap}-byte cap; refusing it whole"
                ));
            }
            break;
        }
    }
    let text = String::from_utf8(line)
        .map_err(|_| "stdin line is not valid UTF-8; refusing".to_string())?;
    Ok(Some(text.trim_end_matches(['\n', '\r']).to_string()))
}

#[derive(Parser)]
#[command(
    name = "vibe-assembly",
    version,
    about = "Vibe Assembly CLI — terminal operations room for the .ai/ workspace contract"
)]
struct Cli {
    /// Workspace root (defaults to searching upward from the current directory)
    // ADR-461: a root stated in two placements refuses
    // instead of silently keeping the last; clap globals
    // otherwise override across levels.
    #[arg(long, global = true)]
    root: Option<PathBuf>,

    /// Emit machine-readable JSON
    #[arg(long)]
    json: bool,

    /// Print a Boss-ready wave report
    #[arg(long)]
    summary: bool,

    #[command(subcommand)]
    command: Option<Command>,
}

#[derive(Subcommand)]
enum GraphAction {
    /// Shortest exact/resolved path between two symbols/files
    /// (ADR-100); exit 0 when found, 1 when no path within the
    /// hop bound
    Path {
        /// Source symbol name or workspace-relative file
        from: String,
        /// Destination symbol name or workspace-relative file
        to: String,
        /// Hop bound (1..=8)
        #[arg(long, default_value_t = 6)]
        max_hops: usize,
    },
    /// Export the architecture diagram spec (candidate.json shape)
    /// generated from the workspace Cargo.toml manifests (ADR-201);
    /// prints to stdout, or --out writes the file (refusing a
    /// destination inside .ai/, at a secret path, or over an
    /// existing file that is not a previous diagram spec), or
    /// --check fails when the file has drifted from the manifests
    /// (a secret-looking or .ai/ state check file refuses)
    ExportDiagram {
        /// Write the generated spec to this path (a previous diagram spec regenerates in place; any other existing file, a secret path, and a path inside .ai/ refuse)
        #[arg(long)]
        out: Option<PathBuf>,
        /// Compare the generated spec against this file (never a secret-looking or .ai/ state file, symlink included); exit 1
        /// with the regenerate command on drift
        #[arg(long)]
        check: Option<PathBuf>,
    },
}

#[derive(Subcommand)]
enum ChatAction {
    /// List persisted conversations (.ai/chats/), newest first, bounded by default to 8192 printed bytes with any omission counted (--full exact, ADR-638); a conversation file that cannot be read or cannot bind where it sits is stated, never dropped
    List {
        /// Emit machine-readable JSON (a bare array when every file reads and fits, or an object stating conversations and errors beside unreadable files or a bounded omission)
        #[arg(long)]
        json: bool,
        /// Return every conversation and error unbounded (default bounds the list to 8192 bytes with any omission counted)
        #[arg(long)]
        full: bool,
    },
    /// Show one conversation with per-reply model/latency/prompt bytes, bounded by default to 8192 printed bytes keeping the newest messages (--full exact, --tail <n> exactly that many, ADR-638);
    /// a stated field no reader binds refuses instead of being dropped
    Show {
        /// Conversation id (see `chat list`)
        id: String,
        /// Emit machine-readable JSON
        #[arg(long)]
        json: bool,
        /// Only the last N messages (1..=1000), exactly and unbounded; refuses beside --full
        #[arg(long)]
        tail: Option<usize>,
        /// Return the exact conversation unbounded (default bounds it to 8192 bytes with any omission counted; refuses beside --tail)
        #[arg(long)]
        full: bool,
    },
    /// Print the bounded chat-to-task handoff summary for a
    /// conversation (pipe it to `prompt` to run it as a task)
    Handoff {
        /// Conversation id (see `chat list`)
        id: String,
        /// Byte bound for the summary
        #[arg(long, default_value_t = HANDOFF_MAX_BYTES)]
        max_bytes: usize,
    },
}

/// Local-first sync bundle (ADR-114, beta): one JSONL file
/// carrying conversations, run metadata, and a workspace
/// manifest. Transport is deferred — move the file by any
/// channel; the phone counterpart (Vibe Chat) is pending.
#[derive(Subcommand)]
enum SyncAction {
    /// Export this workspace to a plaintext sync bundle
    /// file (not encrypted, not authenticated; refuses
    /// to overwrite an existing file without --force, and
    /// refuses a destination inside .ai/ or at a secret
    /// path; a previous bundle at the destination is kept
    /// out of its own manifest)
    Export {
        /// Bundle file to write, e.g. workspace.va-sync.jsonl
        path: PathBuf,
        /// Include workspace file contents (base64); by
        /// default only paths, sizes, and hashes travel.
        /// Secret-denied paths are never included either way.
        #[arg(long)]
        include_contents: bool,
        /// Overwrite the bundle file if it already exists
        #[arg(long)]
        force: bool,
        /// Emit machine-readable JSON
        #[arg(long)]
        json: bool,
    },
    /// Import a plaintext sync bundle (not encrypted, not
    /// authenticated): append-only merge, conflicts
    /// stated, never a silent overwrite; re-importing the
    /// same bundle changes nothing (a secret-looking bundle
    /// path refuses, symlink included)
    Import {
        /// Bundle file to import (never a secret-looking path)
        path: PathBuf,
        /// Also write bundle file contents to workspace paths
        /// that do not exist yet (existing files are never
        /// overwritten). Needs a bundle exported with
        /// --include-contents; without this flag the manifest
        /// is informational only.
        #[arg(long)]
        apply_contents: bool,
        /// Emit machine-readable JSON
        #[arg(long)]
        json: bool,
    },
    /// Verify a plaintext sync bundle (schema + every
    /// checksum; checksums detect corruption, not an
    /// editor who reseals them) and summarize it without
    /// importing anything; a stated
    /// field no reader binds refuses instead of being dropped
    /// (a secret-looking bundle path refuses, symlink included)
    Inspect {
        /// Bundle file to inspect (never a secret-looking path)
        path: PathBuf,
        /// Emit machine-readable JSON
        #[arg(long)]
        json: bool,
    },
}

#[derive(Subcommand)]
enum Command {
    /// Show the ticket queue and resume point (default)
    Status {
        /// Emit machine-readable JSON
        #[arg(long)]
        json: bool,
    },
    /// Resolve model allocations for the five model roles (judge is deterministic; finder is agent-surface only)
    Models {
        /// Emit machine-readable JSON
        #[arg(long)]
        json: bool,
    },
    /// Agent-facing surface: role maps, Router model discovery, structured runs
    /// (implemented in the va-agent crate; this CLI delegates to it)
    Agent {
        /// Emit machine-readable JSON (binds beside --help;
        /// for a subcommand state it after the subcommand, e.g. `agent roles --json`)
        #[arg(long)]
        json: bool,
        #[command(subcommand)]
        action: va_agent::AgentCommand,
    },
    /// Run a workspace health check
    Doctor {
        /// Add the detected Vibe Local node as a provider (ADR-113).
        /// Plain doctor only offers — never adds silently.
        #[arg(long, conflicts_with_all = ["decline_local", "reset_local_offer"])]
        accept_local: bool,
        /// Decline the Vibe Local offer and remember it (ADR-113)
        #[arg(long, conflicts_with_all = ["accept_local", "reset_local_offer"])]
        decline_local: bool,
        /// Forget the recorded local-node answer (ADR-113)
        #[arg(long, conflicts_with_all = ["accept_local", "decline_local"])]
        reset_local_offer: bool,
        /// Emit machine-readable JSON (checks, failures, router_live,
        /// next_action) instead of the human report (ADR-163)
        #[arg(long)]
        json: bool,
    },
    /// Create a new Vibe Assembly workspace, or initialise the
    /// current directory in place with `init .`
    Init {
        /// Directory name for the new project, or `.` to initialise
        /// the current directory in place (refuses if .ai/ exists)
        name: String,
        /// Project template to apply (shipped: planner, todo, website; or a name under --templates-dir)
        #[arg(short, long)]
        template: Option<String>,
        /// Directory holding templates (default: ./templates when it holds the template, else the shipped starters)
        #[arg(long)]
        templates_dir: Option<PathBuf>,
        /// Emit machine-readable JSON
        #[arg(long)]
        json: bool,
    },
    /// Reset volatile .ai/ state to pristine template defaults; stated
    /// state that differs from the template (the ticket queue and
    /// archive among it) refuses by name unless --force overwrites it
    Reset {
        /// Overwrite stated state files that differ from the pristine template
        #[arg(long)]
        force: bool,
        /// Emit machine-readable JSON
        #[arg(long)]
        json: bool,
    },
    /// Ensure Vibe Router and workspace readiness and report authentication status
    Up {
        /// Override hardware profile (auto|vps|portable|workstation)
        #[arg(long)]
        profile: Option<String>,
        /// Emit machine-readable JSON
        #[arg(long)]
        json: bool,
    },
    /// Output the hash-anchored repository symbol map (a
    /// secret-denylisted file is never indexed or listed,
    /// ADR-485; the skip is counted in the stale reason;
    /// the --json document is bounded by default to 8192
    /// bytes with any omission counted, --full exact,
    /// ADR-639)
    Repomap {
        /// Maximum token budget for the map output (default
        /// 2048; text rendering only, refused beside --json
        /// and --full)
        #[arg(long)]
        max_tokens: Option<usize>,
        /// Priority file paths to emphasize at the top
        /// (root-relative as listed by repomap, or absolute
        /// under the root; an unmatched path refuses; beside
        /// --json they are kept first in the bounded
        /// document, refused beside --full)
        #[arg(long)]
        priority: Vec<PathBuf>,
        /// Exact unbounded map: with --json the full
        /// structured document, without it the full text
        /// rendering (ADR-639)
        #[arg(long)]
        full: bool,
        /// Emit machine-readable JSON
        #[arg(long)]
        json: bool,
    },
    /// Output the dependency graph (import/call edges, ADR-082;
    /// cycles + dead-code candidates, ADR-100; a
    /// secret-denylisted file is never indexed, ADR-485),
    /// bounded by default to 8192 bytes with any omission
    /// counted, --full exact (ADR-641)
    Graph {
        /// Emit machine-readable JSON (nodes, edges,
        /// dead_candidates, cycles)
        #[arg(long)]
        json: bool,
        /// Exact unbounded graph document on either shape
        /// (the default is bounded to 8192 bytes with any
        /// omission counted, ADR-641; refused beside `path`
        /// and `export-diagram`)
        #[arg(long)]
        full: bool,
        /// Try rust-analyzer SCIP for type-resolved edges first
        /// (time-boxed; falls back to text edges with the reason;
        /// --json states the outcome in a `resolved` field)
        #[arg(long)]
        resolved: bool,
        #[command(subcommand)]
        action: Option<GraphAction>,
    },
    /// Cheap exploration (ADR-490): a byte-budgeted module
    /// map plus hub symbols, without reading file contents,
    /// before orienting on a task. Read-only; like repomap
    /// and orient, this works in any source tree; the MCP
    /// and agent surfaces are workspace-bound. A stated
    /// --root binds exactly that tree, even nested inside a
    /// workspace; only an unstated root discovers upward.
    /// Switch on
    /// next_action: orient | light_entry | raise_budget | inspect.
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
    /// cumulative_bytes as --spent-bytes, and --step one
    /// higher. Switch on next_action:
    /// expand | cut_slice | budget_exhausted. Like repomap and
    /// graph, this works in any source tree; the MCP and agent
    /// surfaces are workspace-bound. A stated --root binds
    /// exactly that tree, even nested inside a workspace;
    /// only an unstated root discovers upward.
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
    /// (ADR-434). Workspace-bound: outside a workspace
    /// it refuses with next_action init_workspace and
    /// creates nothing (ADR-486).
    PriorArt {
        /// The idea or wave to check (non-empty, at most 4096
        /// bytes; name its own words)
        #[arg(long)]
        query: String,
        /// Emit machine-readable JSON (the prior-art document)
        #[arg(long)]
        json: bool,
    },
    /// Incident knowledge base (ADR-427): record one failure
    /// with symptom, root cause, verified fix, and regression
    /// guard, searchable through prior-art. A duplicate
    /// signature refuses, and a recorded store that
    /// cannot state itself coherently (duplicate
    /// signature or field, a stated line no reader
    /// binds, an impossible date) refuses by name on
    /// load, list, record, and prior-art instead of
    /// dropping stated lines (ADR-434). Workspace-bound:
    /// outside a workspace it refuses with next_action
    /// init_workspace and creates nothing (ADR-486).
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
    /// Workspace-bound: outside a workspace it refuses
    /// with next_action init_workspace (ADR-486).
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
    /// Workspace-bound: outside a workspace it refuses
    /// with next_action init_workspace and creates
    /// nothing, --record included (ADR-486).
    ArchiveBaseline {
        /// Record the current archive as the baseline
        #[arg(long)]
        record: bool,
        /// Emit machine-readable JSON
        #[arg(long)]
        json: bool,
    },
    /// Run compiler checks and pinpoint errors to exact code block hashes
    Diagnose {
        /// Compiler check command (defaults to `cargo check --message-format=json`)
        #[arg(long)]
        command: Option<String>,
        /// Emit machine-readable JSON
        #[arg(long)]
        json: bool,
    },
    /// Run the harness execution loop with zero-config model roles
    /// (plain `run` is the plan preview: the human dry-run, it
    /// executes nothing and there is no `--dry-run` flag here;
    /// `--live` executes against your Router, `--offline-mock`
    /// is the offline smoke run; the agent preview is
    /// `vibe-assembly agent run --task <text> --dry-run --json`)
    Run {
        /// Resolve roles from Vibe Router instead of the local combo (refused beside --offline-mock, which never calls the Router)
        #[arg(long)]
        auto_combo: bool,
        /// Maximum steps before the loop stops
        #[arg(long, default_value_t = 50)]
        max_steps: u32,
        /// Stream structured JSONL events for Hermes Agent / external automation
        #[arg(long)]
        stream_jsonl: bool,
        /// Override hardware execution profile (auto|vps|portable|workstation)
        #[arg(long)]
        profile: Option<String>,
        /// Enable multi-branch speculative tournament mode
        /// (refused beside --offline-mock, one deterministic step)
        #[arg(long)]
        tournament: bool,
        /// Run live against Vibe Router with live planner
        #[arg(long, conflicts_with = "offline_mock")]
        live: bool,
        /// Execution mode: code | web | chat | debug (default code;
        /// refused in the plan preview, where nothing executes)
        #[arg(long)]
        mode: Option<String>,
        /// Language lens: auto | rust | c | python | ts | go
        /// (default auto; refused in the plan preview)
        #[arg(long)]
        lang: Option<String>,
        /// Pin a router model/alias for every role (default: auto-combo)
        #[arg(long)]
        model: Option<String>,
        /// Independent judge model (default: deterministic judge)
        #[arg(long)]
        judge_model: Option<String>,
        /// Deterministic offline no-op smoke run (does NOT implement the task); never calls the router
        #[arg(long)]
        offline_mock: bool,
        /// Explicit task text instead of .ai/active_task.md
        #[arg(long)]
        prompt: Option<String>,
        /// Opt-in contrastive probing (0 = probe only on failure; >= 1 also probes on success, magnitude adds no rounds; refused in the plan preview, beside --offline-mock, and beside --stream-jsonl, where the probe summary has no JSONL event shape)
        #[arg(long, default_value_t = 0)]
        recursive_k: usize,
        /// Reasoning effort: auto | low | medium | high | xhigh
        /// (default auto; refused in the plan preview and beside
        /// --offline-mock, where no model is called)
        #[arg(long)]
        effort: Option<String>,
    },
    /// Run one task in a chosen execution mode and print the result
    /// (live: refuses fast by name when no Router answers,
    /// instead of waiting silently; `--offline-mock` needs no
    /// Router; there is no `--dry-run` flag here, the preview
    /// is `vibe-assembly agent run --task <text> --dry-run --json`)
    Prompt {
        /// Task text
        text: String,
        /// Execution mode: code | web | chat | debug
        #[arg(long, default_value = "code")]
        mode: String,
        /// Language lens: auto | rust | c | python | ts | go
        #[arg(long, default_value = "auto")]
        lang: String,
        /// Pin a router model/alias (default: auto-combo)
        #[arg(long)]
        model: Option<String>,
        /// Independent judge model
        #[arg(long)]
        judge_model: Option<String>,
        /// Maximum engine steps (default 50; refused in chat
        /// mode, a single read-only ask)
        #[arg(long)]
        max_steps: Option<u32>,
        /// Deterministic offline no-op smoke run (does NOT implement the task); never calls the router
        #[arg(long)]
        offline_mock: bool,
        /// Reasoning effort: auto | low | medium | high | xhigh
        /// (default auto; refused beside --offline-mock)
        #[arg(long)]
        effort: Option<String>,
        /// Emit machine-readable JSON
        #[arg(long)]
        json: bool,
    },
    /// Start an interactive read-only architect chat (beta chat
    /// mode, ADR-112), or inspect persisted conversations with
    /// `chat list|show|handoff`
    Chat {
        /// Language lens: auto | rust | c | python | ts | go
        #[arg(long)]
        lang: Option<String>,
        /// Pin a router model/alias (default: auto-combo)
        #[arg(long)]
        model: Option<String>,
        /// Independent judge model
        #[arg(long)]
        judge_model: Option<String>,
        /// Continue a persisted conversation by id (see `chat list`)
        #[arg(long = "continue")]
        continue_id: Option<String>,
        #[command(subcommand)]
        action: Option<ChatAction>,
    },
    /// Local-first sync bundle (beta, ADR-114):
    /// `sync export|import|inspect` — conversations, run
    /// metadata, and a workspace manifest in one plaintext
    /// file; there is no transport and no encryption, move
    /// the file by a channel you trust
    Sync {
        #[command(subcommand)]
        action: SyncAction,
    },
    /// Launch the interactive terminal dashboard (alias: top)
    #[command(alias = "top")]
    Tui {
        /// Force execution profile (auto|vps|portable|workstation)
        #[arg(long)]
        profile: Option<String>,
        /// Initial execution mode: code | web | chat | debug
        #[arg(long, default_value = "code")]
        mode: String,
        /// Initial language lens: auto | rust | c | python | ts | go
        #[arg(long, default_value = "auto")]
        lang: String,
        /// Initially pinned model
        #[arg(long)]
        model: Option<String>,
    },
    /// Display detected hardware capabilities, portable status, and active storage strategy
    Profile {
        /// Force execution profile (auto|vps|portable|workstation)
        #[arg(long)]
        profile: Option<String>,
        /// Emit machine-readable JSON
        #[arg(long)]
        json: bool,
    },
    /// Inspect or mutate the transactional session trajectory DAG
    Session {
        #[command(subcommand)]
        action: SessionCommand,
    },
    /// Start the Model Context Protocol (MCP) server over piped stdio (a terminal stdin refuses by name instead of waiting silently)
    Mcp,
    /// Apply a hash-anchored patch, addressing the target by block hash
    /// (a secret-looking or .ai/ state file refuses, symlink included)
    Patch {
        /// File to patch (never a secret-looking or .ai/ state file)
        file: PathBuf,
        /// Target block hash, e.g. 3A7F or the full 64-bit value
        /// (required to patch; refused beside --list)
        #[arg(long, required_unless_present = "list")]
        target: Option<String>,
        /// Replacement text (reads stdin when omitted)
        replacement: Option<String>,
        /// Show the file's block hashes and exit
        #[arg(long)]
        list: bool,
        /// Exact unbounded block list beside --list (the
        /// default list is bounded to 8192 bytes with any
        /// omission counted, ADR-640; refused without --list)
        #[arg(long)]
        full: bool,
        /// Emit machine-readable JSON
        #[arg(long)]
        json: bool,
    },
    /// List the block hashes in a file, bounded by default
    /// to 8192 bytes with any omission counted, --full exact
    /// (a secret-looking or .ai/ state file refuses, symlink included, ADR-640)
    Blocks {
        /// File to inspect (never a secret-looking or .ai/ state file)
        file: PathBuf,
        /// Exact unbounded block list (ADR-640)
        #[arg(long)]
        full: bool,
        /// Emit machine-readable JSON
        #[arg(long)]
        json: bool,
    },
    /// Inspect the Harness² component surfaces and durable experience
    Harness {
        #[command(subcommand)]
        action: HarnessCommand,
    },
    /// Computer Use safety policy and dry-run action batches (never touches the OS)
    ComputerUse {
        #[command(subcommand)]
        action: ComputerUseCommand,
    },
}

#[derive(Subcommand)]
enum ComputerUseCommand {
    /// Print the default Computer Use safety policy (modes, allowlists, budgets)
    Policy {
        /// Emit machine-readable JSON
        #[arg(long)]
        json: bool,
    },
    /// Validate and simulate a JSON action batch through the safety policy
    /// and the dry-run driver. Plan format: either a bare array of actions,
    /// or an object {"target": {...}, "actions": [...], "approved": bool,
    /// "scale": {"scale_x": 1.0, "scale_y": 1.0}, "bounds": {"x": 0, "y": 0,
    /// "width": 1920, "height": 1080}, "policy": {"allowed_apps": [...],
    /// "allowed_domains": [...], "app_modes": {...}}}
    DryRun {
        /// Path to the plan JSON file (never a secret-looking or .ai/ state file, symlink included)
        plan: PathBuf,
        /// Emit machine-readable JSON
        #[arg(long)]
        json: bool,
    },
    /// Execute a JSON action batch with REAL OS input (ADR-200).
    /// Platform honesty: the Windows driver is compile-checked
    /// only and unverified on a live Windows host; the Linux
    /// X11 driver is trial-verified on Xvfb only; macOS and
    /// Wayland fail closed.
    /// Dry-run is the default everywhere; live requires the explicit
    /// per-session `--enable-live` plus at least one `--allow-app`,
    /// the focused window must match the plan target and the
    /// allowlist, sensitive (password/payment) targets take over
    /// with zero execution, a status indicator is written to
    /// `.ai/computer_use_live.json` while live (a stated indicator
    /// or audit copy at the root or under a hyphen, case-variant,
    /// or backup name refuses by name instead of going stale),
    /// and creating the
    /// stop file (default `.ai/computer_use_stop`) halts the batch
    /// between actions, and a stated stop at the root or under a
    /// hyphen, case-variant, suffixed, or backup name refuses by
    /// name instead of reading as no stop. Coordinates are physical pixels (scale 1)
    /// validated against the real screen. Plan format as dry-run;
    /// `scale`/`bounds`/`policy` in the plan are refused here (the
    /// live flags and the real screen govern).
    Live {
        /// Path to the plan JSON file (never a secret-looking or .ai/ state file, symlink included)
        plan: PathBuf,
        /// Explicit per-session enable for real OS input
        #[arg(long)]
        enable_live: bool,
        /// App the batch may act on (repeatable, at least one)
        #[arg(long = "allow-app")]
        allow_app: Vec<String>,
        /// Domain the batch may act on (repeatable)
        #[arg(long = "allow-domain")]
        allow_domain: Vec<String>,
        /// Who enabled live control (recorded in the audit log)
        #[arg(long, default_value = "cli")]
        approver: String,
        /// Emergency-stop file (creating it halts the batch)
        #[arg(long)]
        stop_file: Option<PathBuf>,
        /// Emit machine-readable JSON
        #[arg(long)]
        json: bool,
    },
}

#[derive(Subcommand)]
enum HarnessCommand {
    /// Show the six harness surfaces, active overlays, and EXPERIENCE.md lessons;
    /// an overlay or experience file that cannot bind (wrong name, suffix, or folder) refuses instead of reporting pristine or zero lessons, as does a lesson stated as orphan fields with no heading or an entry carrying a stray line no reader binds (ADR-487)
    Inspect {
        /// Task id whose overlays to load (default: base only)
        #[arg(long)]
        task: Option<String>,
        /// Emit machine-readable JSON
        #[arg(long)]
        json: bool,
    },
}

#[derive(Subcommand)]
enum SessionCommand {
    /// Show current session DAG trajectory status
    Status {
        #[arg(long)]
        json: bool,
    },
    /// Fork a new branch from a specific node ID
    Fork {
        /// Node ID to fork from
        node_id: u64,
        /// Reason for fork
        #[arg(long)]
        reason: Option<String>,
        #[arg(long)]
        json: bool,
    },
    /// Roll back to last verified node or a specific node ID
    Rollback {
        /// Roll back to the last passing verification node
        #[arg(long)]
        to_verified: bool,
        /// Specific node ID to roll back to
        #[arg(long)]
        to: Option<u64>,
        #[arg(long)]
        json: bool,
    },
    /// Compact a range of intermediate DAG nodes on the context surface
    Compact {
        /// Start node ID
        #[arg(long)]
        from: u64,
        /// End node ID
        #[arg(long)]
        to: u64,
        /// Compacted summary text
        #[arg(long)]
        summary: String,
        #[arg(long)]
        json: bool,
    },
}

/// Build the agent surface's `Style` from this CLI's `Palette`: the
/// human `agent` commands keep their colours; the agent binary runs plain.
fn agent_style(p: &Palette) -> va_agent::Style {
    va_agent::Style {
        bold: p.bold,
        reset: p.reset,
        dim: p.dim,
        green: p.green,
        red: p.red,
        yellow: p.yellow,
    }
}

fn main() -> ExitCode {
    // The debug build of the clap command tree needs ~1.3 MiB of stack
    // at parse time (see va_core::process::MAIN_STACK_SIZE), more than
    // the 1 MiB main-thread stack Windows gives a process — running the
    // whole program on the real main thread overflowed it. Everything
    // below runs on a worker thread with an explicit 8 MiB stack.
    va_core::process::exit_code_after_stderr_failure(va_core::process::run_with_large_stack(
        real_main,
    ))
}

/// Validate a `--profile` value (ADR-179): an unknown profile used
/// to be silently ignored (`parse().ok()`), so `run --profile bogus`
/// executed with the detected profile and reported success.
fn validate_profile_arg(profile: Option<&str>, json: bool) -> Result<(), ExitCode> {
    match profile {
        None => Ok(()),
        Some(value) => value
            .parse::<va_core::runtime::HardwareProfile>()
            .map(|_| ())
            .map_err(|e| refuse(json, 2, &e)),
    }
}

/// One refusal shape for the CLI dispatch (ADR-337): a caller
/// that asked for machine-readable output gets a JSON error
/// document on stdout, everyone else the prose line on
/// stderr, and the exit code is the same either way. The
/// dispatch validations used to print prose under `--json`,
/// so the agent that asked for a document got a parse error
/// instead of the refusal.
fn refuse(json: bool, code: u8, message: &str) -> ExitCode {
    // ADR-450: the document carries the top-level
    // next_action pair the vocabulary promises. An exit-2
    // refusal is a stated argument the caller can correct
    // (fix_arguments); an exit-1 failure is inspect, never
    // mislabelled as an argument refusal. The detail is
    // the stated remedy itself.
    let next_action = if code == 2 {
        "fix_arguments"
    } else {
        "inspect"
    };
    refuse_named(json, code, next_action, message)
}

/// ADR-480: a stated argument the caller can correct keeps
/// its established exit code and still names fix_arguments,
/// instead of deriving inspect from an exit-1 code alone.
fn refuse_fix_arguments(json: bool, code: u8, message: &str) -> ExitCode {
    refuse_named(json, code, "fix_arguments", message)
}

fn refuse_named(json: bool, code: u8, next_action: &str, message: &str) -> ExitCode {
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
    ExitCode::from(code)
}

/// ADR-614 (cold stranger rehearsal, wave 529): the human live
/// surfaces pre-flight the Router exactly as the agent run
/// does (one `GET /v1/models` inside the models-fetch timeout,
/// same structured error codes), instead of entering the
/// planner, where a refused local endpoint waits silently
/// inside the 180 s transport-retry budget and a stranger who
/// followed the README Quick start with no Router running
/// cannot tell a hang from slow work. A Router that answers
/// the catalogue proceeds exactly as before; the wait inside
/// a run whose Router dies mid-flight is unchanged.
fn live_router_preflight(root: &Path) -> Result<(), va_core::agent_errors::AgentError> {
    if let Err(e) = resolve_router_endpoint() {
        return Err(va_core::agent_errors::invalid_router_endpoint(&e));
    }
    let timeout_ms = resolve_models_timeout_ms(None)
        .map_err(|e| va_core::agent_errors::invalid_models_timeout(&e))?;
    let auth = RouterAuth::discover(Some(root));
    fetch_v1_models_detailed_with_auth(&auth, timeout_ms)
        .map(|_| ())
        .map_err(|e| va_core::agent_errors::router_unreachable(&e))
}

/// ADR-466: a stated conversation id that cannot bind is
/// a stated argument the caller can correct, like an
/// invalid run or plan id, not a missing conversation to
/// inspect. The remedy names where real ids are listed.
fn invalid_conversation_id_refusal(id: &str) -> String {
    format!(
        "invalid conversation id `{id}`; pass an id of 1..=80 letters, digits, `-` or `_` from `chat list`"
    )
}

/// ADR-347: a stated flag with an empty value refuses
/// instead of dropping: a pinned `--model ""` fell back to
/// the combo model and the run proceeded under a model the
/// caller never named. ADR-386: the same boundary binds
/// the one-token rule every other model-id surface states,
/// so a whitespace- or spoof-bearing pin refuses instead
/// of running under an identity no request can state as
/// written. Returns the first unusable flag's name.
fn empty_stated_flag<'a>(flags: &[(&'a str, &Option<String>)]) -> Option<&'a str> {
    flags
        .iter()
        .find(|(_, value)| {
            value
                .as_deref()
                .is_some_and(|v| !va_core::allocator::usable_model_id(v.trim()))
        })
        .map(|(flag, _)| *flag)
}

fn empty_model_refusal(flag: &str) -> String {
    format!("{flag} is not a usable model id; pass one non-empty model id token with no whitespace or invisible/direction characters, or drop {flag} to use the resolved model")
}

/// ADR-387: a stated run environment binds the CLI
/// execution surfaces or refuses by name. The agent run
/// refused a malformed VIBE_ASSEMBLY_EDIT_FORMAT before
/// the run existed (ADR-207) and `profile` refused a
/// malformed VIBE_ASSEMBLY_PROFILE, but CLI prompt, run,
/// and chat dropped both and executed under the registry
/// edit format and the auto profile the operator never
/// stated. The caller names which variables bind where it
/// stands: the edit format wherever a planner executes
/// (the run plan preview dispatches none, like the agent
/// dry-run), the profile wherever run resolves one and
/// no explicit --profile won (the environment is then
/// not consulted, the detect_system_specs rule).
fn stated_run_env_refusal(
    json: bool,
    check_profile: bool,
    check_edit_format: bool,
) -> Option<ExitCode> {
    if check_profile {
        if let Err(e) = va_core::runtime::resolve_profile_env() {
            return Some(refuse(
                json,
                2,
                &format!("{e}; unset VIBE_ASSEMBLY_PROFILE or set auto|vps|portable|workstation, or pass --profile, then re-run"),
            ));
        }
    }
    if check_edit_format {
        if let Err(e) = va_harness::edit_format::validate_edit_format_env() {
            return Some(refuse(
                json,
                2,
                &format!("{e}; unset VIBE_ASSEMBLY_EDIT_FORMAT or set block|whole_file|hashline, then re-run"),
            ));
        }
    }
    None
}

/// Whether the invoked command asked for machine-readable output,
/// so a refusal can honour `--json` instead of printing prose a
/// script cannot parse (ADR-179).
fn command_wants_json(cli: &Cli) -> bool {
    if cli.json {
        return true;
    }
    match &cli.command {
        Some(Command::Status { json })
        | Some(Command::Models { json })
        | Some(Command::Doctor { json, .. })
        | Some(Command::Init { json, .. })
        | Some(Command::Reset { json, .. })
        | Some(Command::Up { json, .. })
        | Some(Command::Repomap { json, .. })
        | Some(Command::Orient { json, .. })
        | Some(Command::Explore { json, .. })
        | Some(Command::PriorArt { json, .. })
        | Some(Command::IncidentRecord { json, .. })
        | Some(Command::IncidentList { json })
        | Some(Command::ArchiveBaseline { json, .. })
        | Some(Command::Graph { json, .. })
        | Some(Command::Diagnose { json, .. })
        | Some(Command::Prompt { json, .. })
        | Some(Command::Profile { json, .. })
        | Some(Command::Patch { json, .. })
        | Some(Command::Blocks { json, .. }) => *json,
        Some(Command::Run { stream_jsonl, .. }) => *stream_jsonl,
        Some(Command::Agent { action, .. }) => va_agent::commands::agent_command_json(action),
        Some(Command::Chat {
            action: Some(ChatAction::List { json, .. } | ChatAction::Show { json, .. }),
            ..
        }) => *json,
        Some(Command::Sync { action }) => match action {
            SyncAction::Export { json, .. }
            | SyncAction::Import { json, .. }
            | SyncAction::Inspect { json, .. } => *json,
        },
        Some(Command::Harness { action }) => match action {
            HarnessCommand::Inspect { json, .. } => *json,
        },
        Some(Command::ComputerUse { action }) => match action {
            ComputerUseCommand::Policy { json }
            | ComputerUseCommand::DryRun { json, .. }
            | ComputerUseCommand::Live { json, .. } => *json,
        },
        Some(Command::Session { action }) => match action {
            SessionCommand::Status { json }
            | SessionCommand::Fork { json, .. }
            | SessionCommand::Rollback { json, .. }
            | SessionCommand::Compact { json, .. } => *json,
        },
        _ => false,
    }
}

/// ADR-338: the top-level `--json` and `--summary` bind or
/// refuse, never silently drop. `--summary` is the wave report
/// alone; combined with a subcommand or `--json` one flag used
/// to vanish. A global `--json` before a command with no JSON
/// shape in that position (interactive chat/tui, the MCP
/// stdio server, `run` whose machine shape is `--stream-jsonl`,
/// the delegated `agent` surface whose `--json` sits after its
/// own subcommand, chat handoff task text) refuses naming the
/// exact fix instead of running in prose.
fn global_flag_refusal(cli: &Cli) -> Option<ExitCode> {
    if cli.summary && (cli.json || cli.command.is_some()) {
        // ADR-460: the refusal honours a machine shape stated
        // on the leaf (`--summary status --json`), where every
        // bound command teaches --json, not only the top-level
        // placement; the leaf shape used to drop and the
        // refusal answered prose on stderr.
        return Some(refuse(
            command_wants_json(cli),
            2,
            "--summary is the wave report on its own; drop the subcommand and --json, or drop --summary",
        ));
    }
    // ADR-456: a --json stated inside the agent group binds
    // beside its --help display (agent --json --help and
    // agent --json help roles answer documents in parse_cli,
    // either order); before a real agent subcommand it
    // refuses here, naming the bound placement, exactly as
    // the top-level placement below already did.
    if matches!(&cli.command, Some(Command::Agent { json: true, .. })) {
        // The usage_error document shape ADR-448 gave this
        // exact shape when clap refused it, kind included.
        println!(
            "{}",
            va_core::process::usage_error_json(
                "error: put --json after the agent subcommand, e.g. `agent roles --json`; nothing was executed"
            )
        );
        return Some(ExitCode::from(2));
    }
    if !cli.json {
        return None;
    }
    let fix = match &cli.command {
        Some(Command::Run { .. }) => {
            Some("run has no --json shape; use `run --stream-jsonl` for machine-readable events")
        }
        Some(Command::Tui { .. }) => Some("tui is interactive and has no --json shape; drop --json"),
        Some(Command::Mcp) => {
            Some("mcp speaks JSON-RPC on stdio and takes no --json flag; drop --json")
        }
        Some(Command::Agent { .. }) => {
            Some("put --json after the agent subcommand, e.g. `agent roles --json`")
        }
        Some(Command::Chat { action: None, .. }) => {
            Some("interactive chat has no --json shape; use `chat list --json` or `chat show <id> --json`")
        }
        Some(Command::Chat {
            action: Some(ChatAction::Handoff { .. }),
            ..
        }) => Some("chat handoff prints task text to pipe into prompt and has no --json shape; drop --json"),
        _ => None,
    };
    fix.map(|message| refuse(true, 2, message))
}

/// Parse argv, fail-closed on the output side too (ADR-227):
/// clap's own `Cli::parse()` prints help/version/errors
/// through a writer that ignores failure, so `--help` to a
/// full disk or a closed pipe exited 0 with nothing
/// delivered (measured). Here help/version go through the
/// fail-closed stdout path (exit 0 only once delivered,
/// SIGPIPE on a closed pipe, 1 on ENOSPC/EBADF) and usage
/// errors keep clap's exit 2 with the diagnostic recorded
/// if stderr itself cannot take it. Colour is clap's own:
/// ANSI only when the target stream is a terminal, exactly
/// as `Cli::parse()` rendered it.
fn parse_cli() -> Cli {
    use clap::Parser as _;
    let argv: Vec<std::ffi::OsString> = std::env::args_os().collect();
    match Cli::try_parse_from(&argv) {
        Ok(cli) => {
            // ADR-461: a --root stated in two placements
            // refuses instead of silently keeping the last,
            // as the JSON usage document when --json was
            // stated.
            if let Some(message) = va_core::process::duplicate_root_refusal(&argv) {
                if va_core::process::argv_requests_json(&argv) {
                    let doc = va_core::process::usage_error_json(&message);
                    va_core::process::print_stdout(format_args!("{doc}"), true);
                } else {
                    va_core::process::print_stderr(format_args!("{message}"), true);
                }
                std::process::exit(2);
            }
            cli
        }
        Err(error) => {
            let to_stderr = error.use_stderr();
            let rendered = error.render();
            let is_terminal = if to_stderr {
                std::io::IsTerminal::is_terminal(&std::io::stderr())
            } else {
                std::io::IsTerminal::is_terminal(&std::io::stdout())
            };
            let text = if is_terminal {
                rendered.ansi().to_string()
            } else {
                rendered.to_string()
            };
            if to_stderr {
                // ADR-448: a caller that stated --json was
                // promised a document; a usage error answers
                // in the JSON refusal shape (exit 2 kept),
                // never prose the machine caller must parse
                // by eye. Help and version answer as documents
                // below (ADR-451).
                // ADR-457: an exact command name stated on
                // the wrong surface names its home instead
                // of clap's bare unrecognized subcommand or
                // misleading similar tip.
                if let Some(message) = va_core::process::cross_surface_refusal(&argv, false) {
                    if va_core::process::argv_requests_json(&argv) {
                        let doc = va_core::process::usage_error_json(&message);
                        va_core::process::print_stdout(format_args!("{doc}"), true);
                    } else {
                        va_core::process::print_stderr(format_args!("{message}"), true);
                    }
                    std::process::exit(2);
                }
                // ADR-459: a leaf --json on a command with
                // no JSON shape names the shape that binds,
                // as the top-level placement already did
                // (ADR-338), instead of clap's bare
                // unexpected argument.
                if let Some(message) =
                    va_core::process::leaf_json_refusal(&argv, false, &rendered.to_string())
                {
                    let doc = va_core::process::usage_error_json(&message);
                    va_core::process::print_stdout(format_args!("{doc}"), true);
                    std::process::exit(2);
                }
                if va_core::process::argv_requests_json(&argv) {
                    let doc = va_core::process::usage_error_json(&rendered.to_string());
                    va_core::process::print_stdout(format_args!("{doc}"), true);
                    std::process::exit(2);
                }
                va_core::process::print_stderr(format_args!("{text}"), false);
                std::process::exit(2);
            }
            // ADR-451: a caller that stated --json was promised
            // a document on the help and version displays too,
            // not prose at exit 0 it must parse by eye. Without
            // --json the human rendering below is unchanged.
            // ADR-455: clap never validates what follows a
            // display flag, so a stated trailing argument
            // dropped behind the help or version at exit 0.
            // Refuse it by name at exit 2, as the JSON usage
            // document when --json was stated.
            if let Some(message) = va_core::process::display_trailing_refusal(&argv) {
                if va_core::process::argv_requests_json(&argv) {
                    let doc = va_core::process::usage_error_json(&message);
                    va_core::process::print_stdout(format_args!("{doc}"), true);
                } else {
                    va_core::process::print_stderr(format_args!("{message}"), true);
                }
                std::process::exit(2);
            }
            if va_core::process::argv_requests_json(&argv) {
                let is_version = error.kind() == clap::error::ErrorKind::DisplayVersion;
                let doc = va_core::process::display_json(&rendered.to_string(), is_version);
                va_core::process::print_stdout(format_args!("{doc}"), true);
                std::process::exit(0);
            }
            va_core::process::print_stdout(format_args!("{text}"), false);
            std::process::exit(0);
        }
    }
}

/// ADR-346/349: a relative file path beside a stated
/// --root resolves under that root; without a stated root,
/// and for absolute paths, the path stands as given
/// (cwd-relative). Shared with the agent surface so the two
/// binaries cannot drift.
fn resolve_under_root(root: Option<&Path>, path: &Path) -> PathBuf {
    va_core::state::resolve_under_stated_root(root, path)
}

/// ADR-486: the archive commands are workspace-bound on
/// every surface. The human CLI sat them in the
/// no-workspace bucket beside repomap and orient, so
/// outside a workspace `incident-record` and
/// `archive-baseline --record` created a partial `.ai/`
/// that then refused `init .`, and the read-only twins
/// certified an empty archive in a directory that was
/// never a workspace. The agent and MCP twins already
/// refuse with next_action init_workspace and create
/// nothing; this binds the human CLI to the same root.
fn archive_workspace_root(start: &Path, json: bool) -> Result<PathBuf, ExitCode> {
    match Workspace::discover(start) {
        Some(root) => Ok(root),
        None => Err(no_workspace_error(start, json)),
    }
}

/// The tree a read-only any-tree surface (repomap, explore,
/// orient, graph) scans: a stated `--root` binds exactly
/// (ADR-346), so a small tree nested inside a workspace is
/// measured as itself instead of silently ascending to the
/// ancestor workspace and answering for the wrong repo
/// (wave 524 cold-agent measurement: 24 small fixture trees
/// stated by `--root` all answered as this 290-file repo,
/// 0/24 tasks reaching their files). Only an unstated root
/// discovers upward from the cwd, so running inside a
/// workspace subdirectory still finds the workspace.
fn any_tree_root(stated_root: Option<&Path>, start: &Path) -> PathBuf {
    match stated_root {
        Some(root) => root.to_path_buf(),
        None => Workspace::discover(start).unwrap_or_else(|| start.to_path_buf()),
    }
}

fn real_main() -> ExitCode {
    let cli = parse_cli();
    if let Some(code) = global_flag_refusal(&cli) {
        return code;
    }
    // ADR-346: a stated --root binds or refuses. Init creates
    // under its stated parent, so it is exempt; every other
    // command refuses a root that is not an existing directory
    // instead of reporting the empty project a typo looks
    // like, and the file commands (blocks, patch, sync)
    // resolve a relative file path under the stated root
    // instead of silently reading or patching the cwd file.
    if let Some(root) = &cli.root {
        if !matches!(&cli.command, Some(Command::Init { .. })) {
            if let Some(message) = va_core::state::explicit_root_error(root) {
                // The delegated agent surface keeps its own
                // error shape and exit code, as in the agent
                // binary, so the two surfaces cannot drift.
                // ADR-454: it names fix_arguments for this
                // stated argument, as the human refusal below
                // and the agent binary now do.
                if let Some(Command::Agent { action, .. }) = &cli.command {
                    return va_agent::commands::agent_refuse_arguments(
                        &message,
                        va_agent::commands::agent_command_json(action),
                    );
                }
                return refuse(command_wants_json(&cli), 2, &message);
            }
        }
    }

    let start = cli
        .root
        .clone()
        .or_else(|| std::env::current_dir().ok())
        .unwrap_or_else(|| PathBuf::from("."));

    // `init` targets a new directory, so it must not require an existing workspace.
    if let Some(Command::Init {
        name,
        template,
        templates_dir,
        json,
    }) = &cli.command
    {
        let target = start.join(name);
        // ADR-349: a relative --templates-dir beside a
        // stated --root resolves under that parent, not the
        // cwd template directory.
        let templates_dir = templates_dir
            .as_ref()
            .map(|dir| resolve_under_root(cli.root.as_deref(), dir));
        return va_agent::commands::run_init(
            &target,
            name,
            template.as_deref(),
            templates_dir.as_deref(),
            "vibe-assembly doctor",
            cli.json || *json,
        );
    }

    // Commands that don't strictly require an existing .ai/ directory
    match &cli.command {
        Some(Command::Up { profile, json }) => {
            let root = Workspace::discover(&start).unwrap_or(start);
            return va_agent::commands::run_up(
                &root,
                profile.as_deref(),
                cli.json || *json,
                &agent_style(&Palette::detect()),
            );
        }
        Some(Command::Repomap {
            max_tokens,
            priority,
            full,
            json,
        }) => {
            let root = any_tree_root(cli.root.as_deref(), &start);
            return run_repomap(&root, *max_tokens, priority, *full, cli.json || *json);
        }
        Some(Command::Explore { budget_bytes, json }) => {
            let root = any_tree_root(cli.root.as_deref(), &start);
            return run_explore(&root, *budget_bytes, cli.json || *json);
        }
        Some(Command::Orient {
            query,
            budget_bytes,
            step_bytes,
            step,
            spent_bytes,
            seen_ids,
            seen_files,
            json,
        }) => {
            let root = any_tree_root(cli.root.as_deref(), &start);
            let request = va_harness::repomap::OrientRequest {
                query: query.clone(),
                budget_bytes: *budget_bytes,
                step_bytes: *step_bytes,
                step: *step,
                spent_bytes: *spent_bytes,
                seen_ids: seen_ids.clone(),
                seen_files: seen_files.clone(),
            };
            return run_orient(&root, &request, cli.json || *json);
        }
        Some(Command::PriorArt { query, json }) => {
            let root = match archive_workspace_root(&start, cli.json || *json) {
                Ok(root) => root,
                Err(code) => return code,
            };
            return run_prior_art(&root, query, cli.json || *json);
        }
        Some(Command::IncidentRecord {
            signature,
            symptom,
            root_cause,
            verified_fix,
            regression_guard,
            json,
        }) => {
            let root = match archive_workspace_root(&start, cli.json || *json) {
                Ok(root) => root,
                Err(code) => return code,
            };
            let entry = va_harness::incident::IncidentEntry {
                date: va_harness::incident::today(),
                signature: signature.clone(),
                symptom: symptom.clone(),
                root_cause: root_cause.clone(),
                verified_fix: verified_fix.clone(),
                regression_guard: regression_guard.clone(),
            };
            // ADR-465: a stated field that cannot bind
            // refuses at exit 2 (fix_arguments) before the
            // store is read; store state failures below are
            // inspect at exit 1.
            if let Err(message) = va_harness::incident::validate_incident_shape(&entry) {
                return refuse(cli.json || *json, 2, &message);
            }
            return match va_harness::incident::record_incident(&root, entry) {
                Ok(recorded) => {
                    let total = va_harness::incident::load_incidents(&root)
                        .map(|entries| entries.len())
                        .unwrap_or(0);
                    va_agent::commands::print_incident_doc(
                        &va_harness::incident::IncidentDoc {
                            status: "recorded".to_string(),
                            total,
                            entries: vec![recorded],
                            next_action: "search_prior_art".to_string(),
                            next_action_detail: "the incident is searchable through prior-art now; the next matching symptom names this fix and guard instead of debugging twice".to_string(),
                        },
                        cli.json || *json,
                    );
                    ExitCode::SUCCESS
                }
                Err(message) => refuse(cli.json || *json, 1, &message),
            };
        }
        Some(Command::IncidentList { json }) => {
            // ADR-465: no stated argument can fail here, so a
            // store that cannot bind is inspect at exit 1.
            let root = match archive_workspace_root(&start, cli.json || *json) {
                Ok(root) => root,
                Err(code) => return code,
            };
            return match va_harness::incident::list_incidents(&root) {
                Ok(doc) => {
                    va_agent::commands::print_incident_doc(&doc, cli.json || *json);
                    ExitCode::SUCCESS
                }
                Err(message) => refuse(cli.json || *json, 1, &message),
            };
        }
        Some(Command::ArchiveBaseline { record, json }) => {
            // ADR-465: the stated --record flag cannot fail,
            // so an archive that cannot bind is inspect at
            // exit 1, not fix_arguments.
            let root = match archive_workspace_root(&start, cli.json || *json) {
                Ok(root) => root,
                Err(code) => return code,
            };
            return match va_harness::prior_art::archive_baseline(&root, *record) {
                Ok(doc) => {
                    va_agent::commands::print_archive_baseline_doc(&doc, cli.json || *json);
                    ExitCode::SUCCESS
                }
                Err(message) => refuse(cli.json || *json, 1, &message),
            };
        }
        Some(Command::Graph {
            json,
            full,
            resolved,
            action,
        }) => {
            let root = any_tree_root(cli.root.as_deref(), &start);
            return run_graph(
                &root,
                cli.root.as_deref(),
                cli.json || *json,
                *full,
                *resolved,
                action.as_ref(),
            );
        }
        Some(Command::Diagnose { command, json }) => {
            // ADR-347: an empty --command ran an empty shell
            // and reported a clean workspace at exit 0.
            if command.as_deref().is_some_and(|c| c.trim().is_empty()) {
                return refuse(
                    cli.json || *json,
                    2,
                    "--command is empty; pass a non-empty check command, or drop --command for the default cargo check",
                );
            }
            let root = Workspace::discover(&start).unwrap_or(start);
            return run_diagnose(&root, command.as_deref(), cli.json || *json);
        }
        Some(Command::Mcp) => {
            if let Err(e) = va_agent::run_mcp_server(&start) {
                eprintln!("❌ MCP server error: {e}");
                return ExitCode::from(1);
            }
            return ExitCode::SUCCESS;
        }
        Some(Command::Tui {
            profile,
            mode,
            lang,
            model,
        }) => {
            if let Some(flag) = empty_stated_flag(&[("--model", model)]) {
                return refuse(false, 2, &empty_model_refusal(flag));
            }
            if let Err(code) = validate_profile_arg(profile.as_deref(), false) {
                return code;
            }
            let root = Workspace::discover(&start).unwrap_or(start);
            let p_override = profile.as_deref().and_then(|s| s.parse().ok());
            let mode = match mode.parse::<ExecutionMode>() {
                Ok(m) => m,
                Err(e) => {
                    eprintln!("❌ {e}");
                    return ExitCode::from(2);
                }
            };
            let language = match lang.parse::<LanguageLens>() {
                Ok(l) => l,
                Err(e) => {
                    eprintln!("❌ {e}");
                    return ExitCode::from(2);
                }
            };
            tui::run_tui(&root, p_override, mode, language, model.clone());
            return ExitCode::SUCCESS;
        }
        Some(Command::Profile { profile, json }) => {
            if let Err(code) = validate_profile_arg(profile.as_deref(), cli.json || *json) {
                return code;
            }
            let root = Workspace::discover(&start).unwrap_or(start);
            return run_profile(&root, profile.as_deref(), cli.json || *json);
        }
        Some(Command::Harness { action }) => {
            let root = Workspace::discover(&start).unwrap_or(start);
            return run_harness(&root, action, cli.json);
        }
        Some(Command::ComputerUse { action }) => {
            let root = Workspace::discover(&start).unwrap_or(start);
            return run_computer_use(&root, cli.root.as_deref(), action, cli.json);
        }
        Some(Command::Blocks { file, full, json }) => {
            let file = resolve_under_root(cli.root.as_deref(), file);
            return run_blocks(&file, cli.json || *json, *full, "blocks");
        }
        Some(Command::Patch {
            file,
            target,
            replacement,
            list,
            full,
            json,
        }) => {
            let file = resolve_under_root(cli.root.as_deref(), file);
            return run_patch(
                &file,
                target.as_deref(),
                replacement.as_deref(),
                *list,
                *full,
                cli.json || *json,
            );
        }
        Some(Command::Sync { action }) => {
            // Inspect needs no workspace; export/import do.
            let root = Workspace::discover(&start);
            return run_sync(
                root.as_deref(),
                &start,
                cli.root.as_deref(),
                action,
                cli.json,
            );
        }
        Some(Command::Session { action }) => {
            let root = match Workspace::discover(&start) {
                Some(r) => r,
                None => {
                    return no_workspace_error(&start, command_wants_json(&cli));
                }
            };
            return run_session(&root, action, cli.json);
        }
        Some(Command::Run {
            auto_combo,
            max_steps,
            stream_jsonl,
            profile,
            tournament,
            live,
            mode,
            lang,
            model,
            judge_model,
            offline_mock,
            prompt,
            recursive_k,
            effort,
        }) => {
            let root = match Workspace::discover(&start) {
                Some(r) => r,
                None => {
                    return no_workspace_error(&start, command_wants_json(&cli));
                }
            };
            // ADR-344: explicitness is captured before the
            // defaults are applied, so a stated flag in a
            // position where it cannot bind can refuse.
            let mode_explicit = mode.is_some();
            let effort_explicit = effort.is_some();
            let mode = match mode.as_deref().unwrap_or("code").parse::<ExecutionMode>() {
                Ok(m) => m,
                Err(e) => return refuse(*stream_jsonl, 2, &e),
            };
            let language = match lang.as_deref().unwrap_or("auto").parse::<LanguageLens>() {
                Ok(l) => l,
                Err(e) => return refuse(*stream_jsonl, 2, &e),
            };
            let effort = match effort
                .as_deref()
                .unwrap_or("auto")
                .parse::<ReasoningEffort>()
            {
                Ok(e) => e,
                Err(e) => return refuse(*stream_jsonl, 2, &e),
            };
            if let Err(code) = validate_profile_arg(profile.as_deref(), *stream_jsonl) {
                return code;
            }
            if *max_steps == 0 {
                return refuse(*stream_jsonl, 2, "--max-steps must be at least 1");
            }
            if let Some(flag) =
                empty_stated_flag(&[("--model", model), ("--judge-model", judge_model)])
            {
                return refuse(*stream_jsonl, 2, &empty_model_refusal(flag));
            }
            // ADR-344: an explicit empty task and execution-only
            // flags in a position where they cannot bind refuse
            // instead of dropping silently at exit 0: the plan
            // preview executes nothing, the offline mock calls
            // no model, and chat mode has no judge.
            if prompt.as_deref().is_some_and(|t| t.trim().is_empty()) {
                return refuse(
                    *stream_jsonl,
                    2,
                    "--prompt must name a non-empty task; an empty task is refused, not executed",
                );
            }
            // ADR-464: the recursive probe executes the
            // verification command, records a lesson, and
            // persists the session before dispatch, so it
            // cannot bind where nothing executes (the plan
            // preview), where the run is a deterministic no-op
            // (the offline mock), or where stdout is a JSONL
            // stream its prose summary would corrupt; the
            // tournament forks branches the mock never runs.
            let dropped = if *stream_jsonl && *recursive_k > 0 {
                Some(("--recursive-k", "beside --stream-jsonl (the probe summary has no JSONL event shape and would corrupt the stream); drop --recursive-k or drop --stream-jsonl"))
            } else if *offline_mock {
                if *auto_combo {
                    // ADR-462: --auto-combo resolves its pool
                    // from the Router, so beside the mock it
                    // cannot bind without breaking the mock's
                    // never-calls-the-Router contract.
                    Some(("--auto-combo", "beside --offline-mock (the mock never calls the Router, and --auto-combo resolves its pool from it); drop --auto-combo or drop --offline-mock"))
                } else if *recursive_k > 0 {
                    Some(("--recursive-k", "beside --offline-mock (the mock is a deterministic no-op and executes no verification probe); drop --recursive-k or drop --offline-mock"))
                } else if *tournament {
                    Some(("--tournament", "beside --offline-mock (the mock is one deterministic step and forks no branches); drop --tournament or drop --offline-mock"))
                } else if model.is_some() {
                    Some(("--model", "beside --offline-mock (the mock calls no model); drop --model or drop --offline-mock"))
                } else if judge_model.is_some() {
                    Some(("--judge-model", "beside --offline-mock (the mock calls no model); drop --judge-model or drop --offline-mock"))
                } else if effort_explicit {
                    Some(("--effort", "beside --offline-mock (the mock calls no model); drop --effort or drop --offline-mock"))
                } else {
                    None
                }
            } else if !*live {
                if *recursive_k > 0 {
                    Some(("--recursive-k", "in the plan preview (nothing executes, and the probe would execute the verification command); add --live to probe, or drop --recursive-k"))
                } else if model.is_some() {
                    Some(("--model", "in the plan preview (nothing executes); add --live to execute with it, or drop --model"))
                } else if judge_model.is_some() {
                    Some(("--judge-model", "in the plan preview (nothing executes); add --live to execute with it, or drop --judge-model"))
                } else if prompt.is_some() {
                    Some(("--prompt", "in the plan preview (nothing executes); add --live or --offline-mock to execute it, or drop --prompt"))
                } else if mode_explicit {
                    Some(("--mode", "in the plan preview (nothing executes); add --live or --offline-mock to execute in it, or drop --mode"))
                } else if lang.is_some() {
                    Some(("--lang", "in the plan preview (nothing executes); add --live or --offline-mock to execute with it, or drop --lang"))
                } else if effort_explicit {
                    Some(("--effort", "in the plan preview (nothing executes); add --live to execute with it, or drop --effort"))
                } else {
                    None
                }
            } else if mode == ExecutionMode::Chat && judge_model.is_some() {
                Some(("--judge-model", "in chat mode (a single read-only ask, no judge); drop --judge-model or choose a write mode"))
            } else {
                None
            };
            if let Some((flag, fix)) = dropped {
                return refuse(*stream_jsonl, 2, &format!("{flag} would be ignored {fix}"));
            }
            // ADR-387: the stated profile binds every run
            // shape (the preview renders it); the stated
            // edit format binds once a planner executes.
            if let Some(code) =
                stated_run_env_refusal(*stream_jsonl, profile.is_none(), *live || *offline_mock)
            {
                return code;
            }
            if *auto_combo {
                va_agent::commands::seed_model_combo(&root);
            }
            if *recursive_k > 0 {
                run_recursive(&root, *recursive_k, language);
            }
            return run_execute(
                &root,
                ExecutionOptions {
                    auto_combo: *auto_combo,
                    max_steps: *max_steps,
                    stream_jsonl: *stream_jsonl,
                    profile: profile.as_deref(),
                    tournament: *tournament,
                    live: *live,
                    mode,
                    language,
                    model: model.clone(),
                    judge_model: judge_model.clone(),
                    offline_mock: *offline_mock,
                    task_prompt: prompt.clone(),
                    effort,
                },
            );
        }
        Some(Command::Prompt {
            text,
            mode,
            lang,
            model,
            judge_model,
            max_steps,
            offline_mock,
            effort,
            json,
        }) => {
            let root = match Workspace::discover(&start) {
                Some(r) => r,
                None => {
                    return no_workspace_error(&start, command_wants_json(&cli));
                }
            };
            let json = cli.json || *json;
            let mode = match mode.parse::<ExecutionMode>() {
                Ok(m) => m,
                Err(e) => return refuse(json, 2, &e),
            };
            let language = match lang.parse::<LanguageLens>() {
                Ok(l) => l,
                Err(e) => return refuse(json, 2, &e),
            };
            let effort_explicit = effort.is_some();
            let effort = match effort
                .as_deref()
                .unwrap_or("auto")
                .parse::<ReasoningEffort>()
            {
                Ok(e) => e,
                Err(e) => return refuse(json, 2, &e),
            };
            if max_steps == &Some(0) {
                return refuse(json, 2, "--max-steps must be at least 1");
            }
            if let Some(flag) =
                empty_stated_flag(&[("--model", model), ("--judge-model", judge_model)])
            {
                return refuse(json, 2, &empty_model_refusal(flag));
            }
            // ADR-344: an empty task and flags that cannot bind
            // in the chosen position refuse instead of dropping
            // silently at exit 0 (the agent surface already
            // refuses an empty task).
            if text.trim().is_empty() {
                return refuse(
                    json,
                    2,
                    "the task text is empty; pass a non-empty task, an empty task is refused, not executed",
                );
            }
            let dropped = if *offline_mock && model.is_some() {
                Some(("--model", "beside --offline-mock (the mock calls no model); drop --model or drop --offline-mock"))
            } else if *offline_mock && judge_model.is_some() {
                Some(("--judge-model", "beside --offline-mock (the mock calls no model); drop --judge-model or drop --offline-mock"))
            } else if *offline_mock && effort_explicit {
                Some(("--effort", "beside --offline-mock (the mock calls no model); drop --effort or drop --offline-mock"))
            } else if mode == ExecutionMode::Chat && judge_model.is_some() {
                Some(("--judge-model", "in chat mode (a single read-only ask, no judge); drop --judge-model or choose a write mode"))
            } else if mode == ExecutionMode::Chat && max_steps.is_some() {
                Some(("--max-steps", "in chat mode (a single read-only ask, no engine steps); drop --max-steps or choose a write mode"))
            } else {
                None
            };
            if let Some((flag, fix)) = dropped {
                return refuse(json, 2, &format!("{flag} would be ignored {fix}"));
            }
            // ADR-387: prompt executes a planner in every
            // mode, so the stated edit format binds; it
            // resolves no hardware profile.
            if let Some(code) = stated_run_env_refusal(json, false, true) {
                return code;
            }
            return run_prompt(
                &root,
                text,
                mode,
                language,
                model.clone(),
                judge_model.clone(),
                max_steps.unwrap_or(50),
                *offline_mock,
                effort,
                json,
            );
        }
        Some(Command::Chat {
            lang,
            model,
            judge_model,
            continue_id,
            action,
        }) => {
            let root = match Workspace::discover(&start) {
                Some(r) => r,
                None => {
                    return no_workspace_error(&start, command_wants_json(&cli));
                }
            };
            if let Some(flag) =
                empty_stated_flag(&[("--model", model), ("--judge-model", judge_model)])
            {
                return refuse(command_wants_json(&cli), 2, &empty_model_refusal(flag));
            }
            // ADR-341: the interactive-chat flags bind only to
            // interactive chat; beside list/show/handoff they
            // used to drop silently while the action ran.
            if let Some(action) = action {
                let dropped = if lang.is_some() {
                    Some("--lang")
                } else if model.is_some() {
                    Some("--model")
                } else if judge_model.is_some() {
                    Some("--judge-model")
                } else if continue_id.is_some() {
                    Some("--continue")
                } else {
                    None
                };
                if let Some(flag) = dropped {
                    return refuse(
                        command_wants_json(&cli),
                        2,
                        &format!(
                            "{flag} applies to interactive chat only and would be ignored beside `chat list|show|handoff`; drop {flag} or drop the subcommand"
                        ),
                    );
                }
                return run_chat_action(&root, action, cli.json);
            }
            if let Some(id) = continue_id {
                if !valid_conversation_id(id) {
                    return refuse(false, 2, &invalid_conversation_id_refusal(id));
                }
            }
            let language = match lang.as_deref().unwrap_or("auto").parse::<LanguageLens>() {
                Ok(l) => l,
                Err(e) => return refuse(command_wants_json(&cli), 2, &e),
            };
            // ADR-387: interactive chat executes a planner,
            // so the stated edit format binds before the
            // first prompt or conversation write, as the
            // agent chat run already refuses it.
            if let Some(code) = stated_run_env_refusal(false, false, true) {
                return code;
            }
            return run_chat(
                &root,
                language,
                model.clone(),
                judge_model.clone(),
                continue_id.clone(),
            );
        }
        _ => {}
    }

    // ADR-179: the delegated agent surface keeps the agent
    // binary's discovery split (ADR-163) — `agent doctor --json`
    // outside a workspace reports its checks instead of refusing
    // in prose, exactly like `vibe-assembly-agent doctor --json`.
    if let Some(Command::Agent { action, .. }) = &cli.command {
        if !va_agent::commands::agent_command_requires_workspace(action) {
            let root = Workspace::discover(&start).unwrap_or_else(|| start.clone());
            return va_agent::run_agent(
                &root,
                cli.root.as_deref(),
                action,
                &agent_style(&Palette::detect()),
            );
        }
    }

    let root = match Workspace::discover(&start) {
        Some(r) => r,
        None => {
            return no_workspace_error(&start, command_wants_json(&cli));
        }
    };

    let p = Palette::detect();

    match &cli.command {
        Some(Command::Reset { force, json }) => {
            let json = cli.json || *json;
            // ADR-445: stated state that differs refuses by
            // name without --force; success states every
            // file reset instead of a bare ok.
            return match bootstrap::reset_template_state_guarded(&root, *force) {
                Ok(reset) => {
                    if json {
                        println!(
                            "{}",
                            serde_json::json!({
                                "status": "ok",
                                "root": root.display().to_string(),
                                "reset_files": reset,
                            })
                        );
                    } else {
                        println!(
                            "✅ Reset .ai/ state in {}: {}",
                            root.display(),
                            reset.join(", ")
                        );
                    }
                    ExitCode::SUCCESS
                }
                Err(e) => refuse(json, 1, &e.to_string()),
            };
        }
        Some(Command::Models { json }) => return run_models(&root, &p, cli.json || *json),
        Some(Command::Agent { action, .. }) => {
            return va_agent::run_agent(&root, cli.root.as_deref(), action, &agent_style(&p))
        }
        Some(Command::Doctor {
            accept_local,
            decline_local,
            reset_local_offer,
            json,
        }) => {
            return run_doctor(
                &root,
                &p,
                cli.json || *json,
                if *accept_local {
                    Some(va_agent::LocalOfferAction::Accept)
                } else if *decline_local {
                    Some(va_agent::LocalOfferAction::Decline)
                } else if *reset_local_offer {
                    Some(va_agent::LocalOfferAction::Reset)
                } else {
                    None
                },
            )
        }
        _ => {}
    }

    if cli.summary {
        return run_summary(&root);
    }

    let status_json = cli.json || matches!(&cli.command, Some(Command::Status { json }) if *json);
    run_status(&root, &p, status_json)
}

fn run_status(root: &Path, p: &Palette, json: bool) -> ExitCode {
    let ws = Workspace::load(root);

    if json {
        // ADR-492: status --json states one exact next_action
        // like every other agent surface; a stranger following
        // the chain never guesses from suggested_phrase alone.
        let (next_action, next_action_detail) = if let Some(violation) = &ws.violation {
            // ADR-499: a current_state.md ambiguity names its
            // own file; sending the operator to active_task.md
            // for it would leave the stated blocker in place.
            let detail = if violation.starts_with("Ambiguous current_state.md") {
                "the workspace state is ambiguous; fix .ai/current_state.md as contract_violation names, then re-run `vibe-assembly status --json`".to_string()
            } else if violation.contains("agent_roles.json") {
                // ADR-507: the stated role map names its own
                // file; sending the operator to active_task.md
                // would leave the garbage map in place.
                "the stated role map cannot bind; fix .ai/agent_roles.json as contract_violation names, then re-run `vibe-assembly status --json`".to_string()
            } else if violation.contains("model_combo.txt")
                || violation.contains("model_knowledge.json")
                || violation.contains("per-mode model")
            {
                // ADR-511: a stated model file names its own
                // file in the violation; the detail repeats
                // that naming instead of sending the operator
                // to active_task.md over a garbage combo,
                // knowledge table, or per-mode pin.
                format!(
                    "the stated model file cannot bind: {violation}; then re-run `vibe-assembly status --json`"
                )
            } else {
                "the ticket contract is violated; fix .ai/active_task.md as contract_violation names, then re-run `vibe-assembly status --json`".to_string()
            };
            ("inspect", detail)
        } else if let Some(blockers) = ws.blockers() {
            // ADR-506: stated Blockers ride the JSON verdict
            // the way the human status prints them; answering
            // run_task/resume over them sent a cold agent
            // into work the workspace states is blocked.
            (
                "inspect",
                format!(
                    "the workspace states blockers: {blockers} Resolve them, or clear the Blockers line in .ai/current_state.md when they no longer bind, then re-run `vibe-assembly status --json`"
                ),
            )
        } else if ws.active_task.has_work() {
            (
                "resume",
                format!(
                    "work is scoped: {} (resume at step {:?} of {}), or run it with `vibe-assembly run --offline-mock` for the deterministic smoke run",
                    ws.suggested_phrase().unwrap_or("resume the active ticket"),
                    ws.active_task.resume_step(),
                    ws.active_task.steps_total()
                ),
            )
        } else {
            (
                "run_task",
                "no ticket is scoped: `vibe-assembly run --offline-mock` is the deterministic first success that needs no Router, or scope a task and run it live once a Router answers (`vibe-assembly doctor --json` states which)"
                    .to_string(),
            )
        };
        let payload = serde_json::json!({
            "root": ws.root,
            "wave_name": ws.active_task.wave_name,
            "active_id": ws.active_task.active_id,
            "contract_violation": ws.violation,
            "blockers": ws.blockers(),
            "queue": ws.active_task.queue,
            "verified_steps": ws.active_task.verified_steps(),
            "suggested_phrase": ws.suggested_phrase(),
            "task_lock": check_task_lock(root),
            "router_assignment": ws.router_assignment,
            "next_action": next_action,
            "next_action_detail": next_action_detail,
        });
        match serde_json::to_string_pretty(&payload) {
            Ok(s) => println!("{}", s),
            Err(e) => {
                eprintln!("❌ Could not serialize status: {}", e);
                return ExitCode::from(2);
            }
        }
        // ADR-337: the JSON verdict exits exactly as the
        // human rendering does on a contract violation.
        return if ws.violation.is_some() {
            ExitCode::from(2)
        } else {
            ExitCode::SUCCESS
        };
    }

    println!();
    println!(
        " {}⚡ VIBE ASSEMBLY{}  {}·  {}{}",
        p.bold,
        p.reset,
        p.dim,
        root.display(),
        p.reset
    );
    if let Some(wave) = &ws.active_task.wave_name {
        println!(" {}Wave:{} {}", p.dim, p.reset, wave);
    }

    match check_task_lock(root) {
        va_core::lock::LockStatus::Held(info) => println!(
            " {}🔒 TASK LOCK:{} {}Held by PID {} ({}){}",
            p.yellow, p.reset, p.dim, info.pid, info.holder, p.reset
        ),
        va_core::lock::LockStatus::Malformed(reason) => println!(
            " {}🔒 TASK LOCK:{} {}Malformed lock file: {}{}",
            p.yellow, p.reset, p.dim, reason, p.reset
        ),
        _ => {}
    }

    if ws.router_assignment.is_live {
        println!(
            " {}🟢 Router:{} {} (live assignment active)",
            p.green, p.reset, ws.router_assignment.source
        );
    } else if ws.router_assignment.verdict == "catalogue_only" {
        // ADR-544: same verdict the agent surfaces state;
        // the roles in --json are offline defaults.
        println!(
            " {}⚠ Router:{} catalogue only — {}",
            p.yellow, p.reset, ws.router_assignment.source
        );
    } else {
        println!(
            " {}⚠ Router:{} offline — roles are {}",
            p.yellow, p.reset, ws.router_assignment.source
        );
    }

    if let Some(violation) = &ws.violation {
        println!();
        println!(" {}⛔ CONTRACT VIOLATION{} - {}", p.red, p.reset, violation);
        // ADR-507: a role-map violation names its own file.
        // ADR-511: a model-file violation names its own
        // file in the violation text above; the fix line
        // must not send the operator to active_task.md.
        let fix_file = if violation.contains("agent_roles.json") {
            ".ai/agent_roles.json"
        } else if violation.contains("model_combo.txt") {
            ".ai/model_combo.txt"
        } else if violation.contains("model_knowledge.json") {
            ".ai/model_knowledge.json"
        } else if violation.contains("per-mode model") {
            "the stated per-mode model pin"
        } else {
            ".ai/active_task.md"
        };
        println!(
            " {}Return to 👑 Boss and fix {}.{}",
            p.dim, fix_file, p.reset
        );
        println!();
        return ExitCode::from(2);
    }

    if !ws.active_task.queue.is_empty() {
        println!();
        for line in queue_lines(&ws.active_task, p) {
            println!("{}", line);
        }
    }

    if let Some(a) = &ws.active_task.active {
        let verified = verified_steps(&a.steps, &a.relay_notes);
        println!();
        println!(" {}▶ {}{} - {}", p.bold, a.id, p.reset, a.title);
        if !a.files_allowed.is_empty() {
            println!(
                "   {}files:{} {}",
                p.dim,
                p.reset,
                a.files_allowed.join(", ")
            );
        }
        println!(
            "   {}steps:{} {}/{} verified",
            p.dim,
            p.reset,
            verified.len(),
            a.steps.len()
        );
        if let Some(last) = a.relay_notes.last() {
            let short: String = last.chars().take(100).collect();
            let ellipsis = if last.chars().count() > 100 {
                "…"
            } else {
                ""
            };
            println!(
                "   {}last evidence:{} {}{}",
                p.dim,
                p.reset,
                short.replace('\n', " "),
                ellipsis
            );
        }
    }

    println!();
    match ws.suggested_phrase() {
        Some(phrase) => {
            let resume = ws.active_task.resume_step();
            match resume {
                Some(n) if ws.active_task.has_work() => println!(
                    " {}⌨ NEXT:{} {}{}{}   {}(resume at step {} of {}){}",
                    p.green,
                    p.reset,
                    p.bold,
                    phrase,
                    p.reset,
                    p.dim,
                    n,
                    ws.active_task.steps_total(),
                    p.reset
                ),
                _ => println!(
                    " {}⌨ NEXT:{} {}{}{}",
                    p.green, p.reset, p.bold, phrase, p.reset
                ),
            }
        }
        None => println!(
            " {}○ All tickets done or none scoped - switch to 👑 Boss to plan the next wave.{}",
            p.yellow, p.reset
        ),
    }

    if let Some(blockers) = ws.blockers() {
        println!(" {}⚠ Blockers:{} {}", p.red, p.reset, blockers);
    }
    println!();
    ExitCode::SUCCESS
}

/// The non-workspace refusal, with the fix in the same breath
/// (ADR-152): a first-time user who runs `status`/`doctor` in an
/// empty directory must not have to guess that `init` exists.
fn no_workspace_error(start: &Path, json: bool) -> ExitCode {
    // ADR-477: a `.ai` marker that exists but cannot bind
    // (file, symlink, dangling symlink) is named as the
    // broken marker it is, with inspect as the next action;
    // reading it as absent prescribed an `init .` that then
    // refused over the same marker, a loop with no exit.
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
                "rename {} to `.ai` in its directory to bind the stated workspace, then retry; or move it aside and run `vibe-assembly init .` in its directory for a fresh workspace; `init` refuses beside the stated marker and nothing was created",
                marker.display()
            )
        } else {
            format!(
                "inspect {}; move it aside or remove it, then run `vibe-assembly init .` in its directory to initialise a workspace, or cd into an existing workspace; `init` refuses while the marker sits there and nothing was created",
                marker.display()
            )
        };
        if json {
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
    // ADR-179: `--json` callers get a JSON document with the same
    // next_action vocabulary as the agent surface, not prose.
    if json {
        println!(
            "{}",
            serde_json::json!({
                "status": "error",
                "error": format!(
                    "no .ai/ directory found at or above {}; not a Vibe Assembly workspace",
                    start.display()
                ),
                "next_action": "init_workspace",
                "next_action_detail": "run `vibe-assembly init .` to initialise this directory, or `vibe-assembly init <name>` then `cd <name>`, or cd into an existing workspace; nothing was created",
            })
        );
        return ExitCode::from(1);
    }
    eprintln!(
        "❌ No .ai/ directory found at or above {}. Not a Vibe Assembly workspace?",
        start.display()
    );
    eprintln!(
        "   Fix: `vibe-assembly init .` to initialise this directory, or `vibe-assembly init <name>` then `cd <name>` — or cd into an existing workspace."
    );
    ExitCode::from(1)
}

/// The next step after a live execution dies on Router transport
/// (ADR-152), or `None` when the error is not transport-shaped.
fn router_transport_fix(error: &str) -> Option<String> {
    // ADR-617/618: an upstream that answered mid-run is
    // running; prescribing a start is a forced guess. The
    // shared classifier reads the completion client's own
    // answered heads (credential refusal, upstream-relayed
    // body, provider key, HTTP status); only transport
    // silence prescribes starting a Router.
    if let Some(fix) = va_core::agent_errors::router_completion_answered_fix(error) {
        return Some(format!("Fix: {fix}."));
    }
    let transport = error.contains("Connection refused")
        || error.contains("Vibe Router chat completion failed")
        || error.contains("router_unreachable");
    transport.then(|| {
        "Fix: start your Vibe Router or point VIBE_ROUTER_URL / VIBE_ROUTER_HOST+VIBE_ROUTER_PORT at a running one (`vibe-assembly up` only probes); `vibe-assembly run --offline-mock` works with no Router.".to_string()
    })
}

fn run_models(root: &Path, p: &Palette, json: bool) -> ExitCode {
    // Prefer live router assignments; fall back to the local knowledge
    // base. A malformed endpoint override (ADR-057) refuses instead
    // of silently probing the default Router.
    let endpoint = match resolve_router_endpoint() {
        Ok(endpoint) => endpoint,
        Err(e) => {
            let err = va_core::agent_errors::invalid_router_endpoint(&e);
            if json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&err.to_json()).unwrap_or_default()
                );
            } else {
                eprintln!("❌ {err}");
            }
            return ExitCode::from(1);
        }
    };
    // ADR-507: a stated role map that cannot bind refuses
    // here too, before any live assignment certifies an
    // allocation beside it; `models` already refused a
    // garbage combo and knowledge table while silently
    // ignoring the role map both doctors fail.
    if let Err(e) = va_core::agent_roles::load_agent_roles(root) {
        let error = format!("{e}; edit .ai/agent_roles.json or delete it to use defaults");
        if json {
            println!(
                "{}",
                serde_json::json!({"status": "error", "error": error, "next_action": "inspect", "next_action_detail": error})
            );
        } else {
            eprintln!("❌ {error}");
        }
        return ExitCode::from(1);
    }
    // ADR-544: the one shared assignment ladder, endpoint,
    // credentials, and budget. This surface used to probe
    // assignment alone for 200 ms and present the seeded
    // combo as the allocation with no offline warning,
    // while the agent surfaces called the same gateway
    // live from its catalogue.
    let probe = va_core::router_client::fetch_assignment(
        &endpoint.host,
        endpoint.port,
        &endpoint.assignment_path,
        &va_core::router_client::RouterAuth::discover(Some(root)),
        va_core::router_client::ASSIGNMENT_PROBE_TIMEOUT_MS,
    );
    if probe.is_live() || probe.is_catalogue_only() {
        let live = probe.is_live();
        if json {
            println!(
                "{}",
                serde_json::json!({
                    "live": live,
                    "verdict": probe.verdict(),
                    "source": if live {
                        format!("Vibe Router ({})", endpoint.authority())
                    } else {
                        probe.source.clone()
                    },
                    "detail": probe.detail,
                    "catalogue_models": probe.catalogue_models.len(),
                    "roles": probe.roles.iter().map(|r| serde_json::json!({
                        "mode": r.mode,
                        "model": r.model,
                        "class": r.class,
                        "status": r.status,
                        "recommended_ticket_size": probe.recommended_ticket_sizes.get(&r.mode),
                    })).collect::<Vec<_>>(),
                    "next_action": if live { "run_task" } else { "pin_roles_or_start_router" },
                    "next_action_detail": if live {
                        "a Router assignment answered; run a task or pre-flight with `vibe-assembly doctor --json`".to_string()
                    } else {
                        "the allocation above is a local auto-combo from the catalogue, not a Router assignment: pin roles with `vibe-assembly agent roles-set --role <role> --model <id>`, or point VIBE_ROUTER_URL at a Router that answers GET /v1/assignment".to_string()
                    },
                })
            );
            return ExitCode::SUCCESS;
        }
        println!();
        if live {
            println!(
                " {}🧠 MODEL ALLOCATION{}  {}🟢 LIVE ASSIGNMENT{}  {}·  Vibe Router ({}){}",
                p.bold,
                p.reset,
                p.green,
                p.reset,
                p.dim,
                endpoint.authority(),
                p.reset
            );
        } else {
            println!(
                " {}🧠 MODEL ALLOCATION{}  {}⚠ CATALOGUE ONLY — NOT A LIVE ALLOCATION{}",
                p.bold, p.reset, p.yellow, p.reset
            );
            println!(
                " {}⚠ {}{}",
                p.yellow,
                probe
                    .detail
                    .as_deref()
                    .unwrap_or("GET /v1/models answered without a Router assignment"),
                p.reset
            );
            println!(
                " {}The allocation below is a local auto-combo from the catalogue. Pin roles with `vibe-assembly agent roles-set`, or point VIBE_ROUTER_URL at a Router that answers GET /v1/assignment.{}",
                p.dim, p.reset
            );
        }
        println!();
        for role in &probe.roles {
            let size = probe
                .recommended_ticket_sizes
                .get(&role.mode)
                .map(|s| format!("  {}(size: {}){}", p.dim, s, p.reset))
                .unwrap_or_default();
            println!(
                " {} {:<7} → {}{}{}  [{}]{}",
                role_icon(&role.mode),
                role.mode,
                p.bold,
                role.model,
                p.reset,
                role.class.as_deref().unwrap_or("class unstated"),
                size
            );
        }
        println!();
        return ExitCode::SUCCESS;
    }

    // Offline defaults (ADR-544): no Router assignment
    // answered, so the seeded allocation below is labelled
    // offline defaults wherever it is shown.
    let knowledge = match load_knowledge(root) {
        Ok(k) => k,
        Err(e) => {
            if json {
                println!(
                    "{}",
                    serde_json::json!({"status": "error", "error": e.to_string(), "next_action": "inspect", "next_action_detail": e.to_string()})
                );
            } else {
                eprintln!("❌ {}", e);
            }
            return ExitCode::from(1);
        }
    };

    // ADR-418: a stated combo that cannot bind where it
    // sits refuses here too, instead of the canonical or
    // example combo reading as the whole pool.
    if let Some(detail) = va_core::router::misplaced_model_files(root).combo {
        if json {
            println!(
                "{}",
                serde_json::json!({"status": "error", "error": detail, "next_action": "inspect", "next_action_detail": detail})
            );
        } else {
            eprintln!("\u{274c} {detail}");
        }
        return ExitCode::from(1);
    }

    // ADR-192: one combo parser for every surface. This copy
    // used to apply blank/unknown/duplicate locks silently
    // (`boss=` allocated automatically with a warning) while
    // status refused the same file; now an invalid combo is a
    // named error here too, bounded and symlink-refusing.
    let combo_name = if root.join(".ai").join("model_combo.txt").exists() {
        "model_combo.txt"
    } else {
        "model_combo.example.txt"
    };
    let (mut combo, locked) = match va_core::router::read_ai_text(
        root,
        combo_name,
        va_core::router::MAX_COMBO_BYTES,
    ) {
        Ok(None) => (Vec::new(), std::collections::BTreeMap::new()),
        Ok(Some(text)) => match va_core::router::parse_combo(&text) {
            Ok(parsed) => parsed,
            Err(reason) => {
                let error = format!("invalid .ai/{combo_name}: {reason}");
                if json {
                    println!(
                        "{}",
                        serde_json::json!({"status": "error", "error": error, "next_action": "inspect", "next_action_detail": error})
                    );
                } else {
                    eprintln!("❌ {error}");
                }
                return ExitCode::from(1);
            }
        },
        Err(reason) => {
            let error = format!("invalid .ai/{combo_name}: {reason}");
            if json {
                println!(
                    "{}",
                    serde_json::json!({"status": "error", "error": error, "next_action": "inspect", "next_action_detail": error})
                );
            } else {
                eprintln!("❌ {error}");
            }
            return ExitCode::from(1);
        }
    };

    // Router offline: merge the accepted Vibe Local node's zero-cost
    // models into the pool (ADR-113 — detection alone never adds a
    // provider; `doctor` offers, the user answers).
    let local_node = accepted_local_node(root, 300);
    let mut local_added = 0usize;
    if let Some(node) = &local_node {
        for model in &node.models {
            if !combo.contains(model) {
                combo.push(model.clone());
                local_added += 1;
            }
        }
    }

    if combo.is_empty() && locked.is_empty() {
        if json {
            println!(
                "{}",
                serde_json::json!({
                    "status": "error",
                    "error": "No model combo found. Create .ai/model_combo.txt with one router model per line.",
                    "next_action": "inspect",
                    "next_action_detail": "create .ai/model_combo.txt with one router model per line, then rerun models",
                })
            );
        } else {
            eprintln!(
                "❌ No model combo found. Create {} with one router model per line.",
                root.join(".ai").join("model_combo.txt").display()
            );
            eprintln!("   gemini-2.0-flash");
            eprintln!("   deepseek-r1:free");
            eprintln!("   qwen3-coder");
        }
        return ExitCode::from(1);
    }

    let result = allocate(&combo, &knowledge, &locked);

    if json {
        println!(
            "{}",
            serde_json::json!({
                "live": false,
                "verdict": "offline",
                "source": format!("offline defaults (.ai/{combo_name} + .ai/model_knowledge.json); not a live allocation"),
                "detail": probe.detail,
                "combo_size": combo.len(),
                "locks": locked.len(),
                "local_added": local_added,
                "assignments": result.assignments.iter().map(|(mode, a)| (mode.clone(), serde_json::json!({
                    "model": a.model,
                    "class": a.class,
                    "locked": a.locked,
                }))).collect::<serde_json::Map<String, serde_json::Value>>(),
                "unassigned": result.unassigned,
                "warnings": result.warnings,
                "next_action": "start_router",
                // ADR-617: answered-but-refused names its fix.
                "next_action_detail": match probe
                    .detail
                    .as_deref()
                    .and_then(va_core::agent_errors::router_answered_fix)
                {
                    Some(fix) => format!(
                        "the Router answered but refused; the assignments above are offline defaults from the seeded combo, not a live allocation: {fix}, then re-run `vibe-assembly models --json`"
                    ),
                    None => "no Router assignment answered; the assignments above are offline defaults from the seeded combo, not a live allocation: start your Vibe Router or set VIBE_ROUTER_URL, then re-run `vibe-assembly models --json`".to_string(),
                },
            })
        );
        return ExitCode::SUCCESS;
    }

    println!();
    println!(
        " {}🧠 MODEL ALLOCATION{}  {}⚠ OFFLINE DEFAULTS — NOT A LIVE ALLOCATION{}  {}·  combo of {}{}{}{}",
        p.bold,
        p.reset,
        p.yellow,
        p.reset,
        p.dim,
        combo.len(),
        if locked.is_empty() {
            String::new()
        } else {
            format!(" + {} lock(s)", locked.len())
        },
        if local_added > 0 {
            format!(" + {local_added} Vibe Local ($0/local)")
        } else {
            String::new()
        },
        p.reset
    );
    println!();
    for (mode, a) in &result.assignments {
        let tag = if a.locked {
            format!("{}(locked){}", p.bold, p.reset)
        } else {
            format!("[{}]", a.class)
        };
        println!(
            " {} {:<7} → {}{}{}  {}",
            role_icon(mode),
            mode,
            p.bold,
            a.model,
            p.reset,
            tag
        );
    }
    if !result.unassigned.is_empty() {
        println!();
        println!(
            " {}unused: {}{}",
            p.dim,
            result.unassigned.join(", "),
            p.reset
        );
    }
    for w in &result.warnings {
        println!(" {}⚠ {}{}", p.yellow, w, p.reset);
    }
    println!();
    // ADR-617: answered-but-refused names its fix here too.
    match probe
        .detail
        .as_deref()
        .and_then(va_core::agent_errors::router_answered_fix)
    {
        Some(fix) => println!(
            " {}⚠ The Router answered but refused{}; the allocation above is offline defaults from the seeded combo. {fix}, then re-run `vibe-assembly models`.{}",
            p.yellow,
            probe
                .detail
                .as_deref()
                .map(|detail| format!(" ({detail})"))
                .unwrap_or_default(),
            p.reset
        ),
        None => println!(
            " {}⚠ No Router assignment answered{}; the allocation above is offline defaults from the seeded combo. Start your Vibe Router or set VIBE_ROUTER_URL, then re-run `vibe-assembly models`.{}",
            p.yellow,
            probe
                .detail
                .as_deref()
                .map(|detail| format!(" ({detail})"))
                .unwrap_or_default(),
            p.reset
        ),
    }
    println!(
        " {}Set these in your router profile / mode settings. Re-run after editing model_combo.txt.{}",
        p.dim, p.reset
    );
    println!();
    ExitCode::SUCCESS
}

/// One JSON error document (agent runs) or human error line.
fn run_doctor(
    root: &Path,
    p: &Palette,
    json: bool,
    offer_action: Option<va_agent::LocalOfferAction>,
) -> ExitCode {
    // ADR-113: an explicit offer answer applies first; a failed
    // apply (accept with no node detected) refuses and records
    // nothing.
    let mut offer_message: Option<String> = None;
    if let Some(action) = offer_action {
        match va_agent::apply_local_offer_action(root, action) {
            Ok(message) => {
                if !json {
                    println!("✅ {message}");
                }
                offer_message = Some(message);
            }
            Err(e) => {
                if json {
                    println!(
                        "{}",
                        serde_json::json!({
                            "status": "error",
                            "error": e,
                            "next_action": "fix_doctor_checks",
                            "next_action_detail": "the local-offer answer was refused and nothing was recorded; re-run `vibe-assembly doctor --json` for the current checks",
                        })
                    );
                } else {
                    eprintln!("❌ {e}");
                }
                return ExitCode::from(1);
            }
        }
    }
    let mut checks: Vec<(&'static str, String, String)> = Vec::new();

    // ADR-381: a core contract file binds only as a readable
    // regular file, the same bounded read every state surface
    // uses. The old exists() pass certified a directory,
    // symlink, FIFO, oversize, or non-UTF8 file in place of
    // active_task.md, current_state.md, or ticket_contract.md
    // as healthy while `status` refused the same workspace,
    // and the contract consistency check below was silently
    // omitted when active_task.md could not be read at all.
    // ADR-419: a stated core contract file that cannot bind
    // where it sits fails its own check naming the stated
    // file, never a healthy verdict beside the canonical
    // files alone. The remaining seeded state files ride
    // one check that appears only when one cannot bind, so
    // a clean report keeps its exact shape.
    let misplaced_core = va_core::state::misplaced_core_contract_files(root);
    for f in ["active_task.md", "current_state.md", "ticket_contract.md"] {
        let (ok, detail) =
            match va_core::router::read_ai_text(root, f, va_core::router::AI_STATE_MAX_BYTES) {
                Ok(Some(_)) => (true, String::new()),
                Ok(None) => (false, "missing - core contract file".to_string()),
                Err(reason) => (
                    false,
                    format!("unreadable - {reason}; replace .ai/{f} with a regular file"),
                ),
            };
        let (ok, detail) = match misplaced_core.iter().find(|(canonical, _)| *canonical == f) {
            Some((_, error)) => (false, error.clone()),
            None => (ok, detail),
        };
        checks.push((
            if ok { "pass" } else { "fail" },
            format!(".ai/{f} present"),
            detail,
        ));
    }
    let other_misplaced: Vec<&str> = misplaced_core
        .iter()
        .filter(|(canonical, _)| {
            !matches!(
                *canonical,
                "active_task.md" | "current_state.md" | "ticket_contract.md" | "project_config.md"
            )
        })
        .map(|(_, error)| error.as_str())
        .collect();
    if !other_misplaced.is_empty() {
        checks.push((
            "fail",
            "stated core contract files bind".to_string(),
            other_misplaced.join("; "),
        ));
    }

    // ADR-499: a current_state.md singleton stated twice
    // fails here naming the field, the way status reports
    // it as a contract violation; the first statement alone
    // certified a workspace beside a stated blocker no
    // surface named. The check rides only on the failure,
    // so a clean report keeps its exact shape.
    if let Some(error) = va_core::state::current_state_singleton_error(root) {
        checks.push((
            "fail",
            "current state singletons stated once".to_string(),
            error,
        ));
    }

    // ADR-484: a session trajectory stated where no loader
    // binds it fails here naming the stated file, the way
    // the checked session surfaces refuse it (ADR-482),
    // never a healthy verdict beside stated history. The
    // check appears only when one cannot bind, so a clean
    // report keeps its exact shape.
    if let Some(error) = va_core::state::misplaced_session_file_error(root) {
        checks.push(("fail", "stated session trajectory binds".to_string(), error));
    }

    // Single-writer lockfile check
    match check_task_lock(root) {
        va_core::lock::LockStatus::Held(info) => checks.push((
            "fail",
            "single-writer task lock (.ai/.task.lock)".to_string(),
            format!("held by PID {} ({})", info.pid, info.holder),
        )),
        va_core::lock::LockStatus::Malformed(reason) => checks.push((
            "fail",
            "single-writer task lock (.ai/.task.lock)".to_string(),
            format!("malformed lock file ({reason}); if no task is running, remove .ai/.task.lock"),
        )),
        _ => checks.push((
            "pass",
            "single-writer task lock (.ai/.task.lock)".to_string(),
            "unlocked (available)".to_string(),
        )),
    }

    // Router connectivity (ADR-544): the one shared
    // assignment ladder, endpoint, credentials, and budget
    // every readiness surface judges with. A live
    // assignment passes; catalogue-only and offline warn
    // (never a green pass, never a workspace-file failure);
    // a malformed endpoint override is a configuration
    // failure (ADR-057) and no probe is made.
    let mut router_verdict = "offline";
    let mut router_detail: Option<String> = None;
    match resolve_router_endpoint() {
        Ok(endpoint) => {
            let probe = va_core::router_client::fetch_assignment(
                &endpoint.host,
                endpoint.port,
                &endpoint.assignment_path,
                &va_core::router_client::RouterAuth::discover(Some(root)),
                va_core::router_client::ASSIGNMENT_PROBE_TIMEOUT_MS,
            );
            router_verdict = probe.verdict();
            router_detail = probe.detail.clone();
            let (status, detail) = match probe.status {
                va_core::router_client::RouterStatus::Live => (
                    "pass",
                    format!(
                        "live assignment ({})",
                        endpoint.authority()
                    ),
                ),
                va_core::router_client::RouterStatus::CatalogueOnly => (
                    "warn",
                    format!(
                        "catalogue only ({}): {}; not assignment-grade readiness — pin roles or point VIBE_ROUTER_URL at a Router that answers GET /v1/assignment (`run --offline-mock` works now)",
                        endpoint.authority(),
                        probe.detail.as_deref().unwrap_or("GET /v1/models answered without a Router assignment")
                    ),
                ),
                va_core::router_client::RouterStatus::Offline => (
                    "warn",
                    // ADR-617: answered-but-refused is not
                    // "no assignment answered / start yours".
                    match probe
                        .detail
                        .as_deref()
                        .and_then(va_core::agent_errors::router_answered_fix)
                    {
                        Some(fix) => format!(
                            "offline — the Router answered but refused ({}); live runs will refuse until it accepts: {fix} (offline defaults: .ai/model_knowledge.json, `run --offline-mock`)",
                            probe.detail.as_deref().unwrap_or("unreachable")
                        ),
                        None => format!(
                            "offline — no Router assignment answered ({}); live runs will refuse until a Router answers; start yours or set VIBE_ROUTER_URL (offline defaults: .ai/model_knowledge.json, `run --offline-mock`)",
                            probe.detail.as_deref().unwrap_or("unreachable")
                        ),
                    },
                ),
            };
            checks.push((status, "Vibe Router connectivity".to_string(), detail));
        }
        Err(e) => checks.push((
            "fail",
            "Vibe Router connectivity".to_string(),
            format!("invalid router endpoint: {e}"),
        )),
    }

    // Vibe Local health + offer state (ADR-113, informational):
    // absence is the normal optional case; a detected node with no
    // recorded answer is the one offer; a decline is remembered.
    // ADR-205: a malformed VIBE_LOCAL_* value states itself
    // and probes nothing, instead of probing the default.
    let (local_host, local_port, local_env_error) = match resolve_local_offer_target(root) {
        Ok((host, port)) => (host, port, None),
        Err(e) => (String::new(), 0, Some(e)),
    };
    let local_node = if local_env_error.is_none() {
        probe_vibe_local(&local_host, local_port, 300)
    } else {
        None
    };
    let health = local_health_label(local_node.as_ref());
    // ADR-481: the recorded offer answer is judged once and
    // its verdict rides the check below; a record that
    // cannot bind is stated state, not an absent node.
    let offer_record = load_local_offer(root);
    let detail = match &local_env_error {
        Some(e) => format!("configuration invalid: {e} (no probe was made)"),
        None => match &offer_record {
        Err(e) => format!(
            "{health} - offer record unreadable: {e} (move or remove the named file, or reset with `doctor --reset-local-offer`)"
        ),
        Ok(record) => match local_offer_decision(local_node.is_some(), record.as_ref()) {
            LocalOfferDecision::Absent => {
                if record
                    .as_ref()
                    .is_some_and(|r| r.state == LocalOfferState::Accepted)
                {
                    format!(
                        "accepted at {local_host}:{local_port} but not answering — start Vibe Local or `doctor --reset-local-offer`"
                    )
                } else if record.is_some() {
                    format!("{health} — offer declined (remembered)")
                } else {
                    health
                }
            }
            LocalOfferDecision::Offer => format!(
                "detected · {health} — add as provider with `doctor --accept-local`, or decline with `--decline-local` (remembered)"
            ),
            LocalOfferDecision::Accepted => format!("{health} · provider (accepted)"),
            LocalOfferDecision::Declined => {
                format!("{health} — offer declined (remembered)")
            }
        },
        },
    };
    // ADR-357: absence of the optional node is a pass, but a
    // stated VIBE_LOCAL_* / VIBE_LOCAL_DISCOVERY_PORT value
    // that cannot bind fails its check, the same verdict a
    // malformed Router endpoint already earned above. The old
    // shape passed both with "configuration invalid" buried in
    // the detail, so failures read 0 and doctor exited 0 over
    // configuration the operator had stated wrong.
    // ADR-481: a recorded offer answer that cannot bind
    // fails the same check; the old shape passed it with
    // "offer record unreadable" buried in the detail, so
    // doctor certified the workspace healthy over stated
    // consent no loader could bind, while local routing
    // stayed off and no offer was made.
    checks.push((
        if local_env_error.is_none() && offer_record.is_ok() {
            "pass"
        } else {
            "fail"
        },
        "Vibe Local inference node".to_string(),
        detail,
    ));
    let workers = match resolve_discovery_port() {
        Ok(port) => discover_lan_workers(port, 200),
        Err(e) => {
            checks.push((
                "fail",
                "LAN discovery".to_string(),
                format!("configuration invalid: {e} (discovery skipped)"),
            ));
            Vec::new()
        }
    };
    if !workers.is_empty() {
        let listed = workers
            .iter()
            .map(|w| format!("{}:{}", w.host, w.port))
            .collect::<Vec<_>>()
            .join(", ");
        checks.push((
            "pass",
            "LAN Pocket Workers".to_string(),
            format!("{} reachable ({listed})", workers.len()),
        ));
    }

    // Contract consistency (ADR-214: bounded symlink-refusing
    // .ai read; an unreadable active_task.md already failed its
    // presence check above, ADR-381, so omitting this check
    // here never certifies it)
    if let Ok(Some(raw)) =
        va_core::router::read_ai_text(root, "active_task.md", va_core::router::AI_STATE_MAX_BYTES)
    {
        let at = parse_active_task(&raw);
        match validate_contract(&at) {
            None => checks.push((
                "pass",
                "ticket contract consistent".to_string(),
                format!(
                    "active: {}",
                    at.active_id.unwrap_or_else(|| "(none)".into())
                ),
            )),
            Some(v) => checks.push(("fail", "ticket contract consistent".to_string(), v)),
        }
    }

    // Fresh-template detection. ADR-419: a stated
    // project_config.md that cannot bind where it sits
    // fails here naming the stated file instead.
    if let Some((_, error)) = misplaced_core
        .iter()
        .find(|(canonical, _)| *canonical == "project_config.md")
    {
        checks.push((
            "fail",
            ".ai/project_config.md present".to_string(),
            error.clone(),
        ));
    } else {
        match va_core::router::read_ai_text(
            root,
            "project_config.md",
            va_core::router::AI_STATE_MAX_BYTES,
        ) {
            Ok(Some(c)) => {
                let fresh = c.contains("CHANGE_ME_");
                checks.push((
                    if fresh { "fail" } else { "pass" },
                    "project configured".to_string(),
                    if fresh {
                        "CHANGE_ME_* placeholders remain - finish 👑 Boss first setup".to_string()
                    } else {
                        String::new()
                    },
                ));
            }
            Ok(None) => checks.push((
                "fail",
                ".ai/project_config.md present".to_string(),
                "missing".to_string(),
            )),
            // ADR-381: an unreadable project_config.md (a directory
            // or symlink in its place) fails naming the shape,
            // never mislabelled as merely missing.
            Err(reason) => checks.push((
                "fail",
                ".ai/project_config.md present".to_string(),
                format!("unreadable - {reason}; replace .ai/project_config.md with a regular file"),
            )),
        }
    }

    // Stated model configuration binds (ADR-379): the role
    // map, combo, and knowledge table a run binds are judged
    // by their strict loaders. The human doctor passed all
    // three broken shapes as "Workspace files are healthy"
    // while `models` and `agent roles` refused the same
    // files; an absent file keeps the default pass.
    match va_core::agent_roles::load_agent_roles(root) {
        Ok(Some(roles)) => checks.push((
            "pass",
            ".ai/agent_roles.json valid".to_string(),
            format!("parses ({} role(s) mapped)", roles.roles.len()),
        )),
        Ok(None) => checks.push((
            "pass",
            ".ai/agent_roles.json valid".to_string(),
            "absent; defaults apply".to_string(),
        )),
        Err(e) => checks.push((
            "fail",
            ".ai/agent_roles.json valid".to_string(),
            format!("{e}; edit .ai/agent_roles.json or delete it to use defaults"),
        )),
    }
    for check in va_core::router::model_file_checks(root) {
        checks.push((
            if check.ok { "pass" } else { "fail" },
            format!(".ai/{} valid", check.file),
            if check.ok {
                check.detail
            } else {
                format!("{}; {}", check.detail, check.fix)
            },
        ));
    }

    // Stated run environment binds (ADR-388): a malformed
    // profile, edit-format, or models-timeout value fails
    // by name, the way execution refuses it (ADR-387);
    // the check rides only when a stated value cannot
    // bind, so a clean report keeps its exact shape.
    let run_env_errors = va_agent::doctor::stated_run_env_errors(true);
    if !run_env_errors.is_empty() {
        checks.push((
            "fail",
            "stated run environment".to_string(),
            format!(
                "{}; fix or unset the named variable, then re-run `vibe-assembly doctor --json`",
                run_env_errors.join("; ")
            ),
        ));
    }

    // Stated prompt registries bind (ADR-415): a rule or
    // recipe discovery refuses in a run fails here by
    // name, through the one census both doctors and `up`
    // use; the check rides only when a stated registry
    // cannot bind, so a clean report keeps its shape.
    let prompt_registry_errors = va_agent::doctor::stated_prompt_registry_errors(root);
    if !prompt_registry_errors.is_empty() {
        checks.push((
            "fail",
            "stated prompt registries".to_string(),
            format!(
                "{}; fix the named rule or recipe file, or remove it, then re-run `vibe-assembly doctor --json`",
                prompt_registry_errors.join("; ")
            ),
        ));
    }

    // Stated role scopes can finish a run (ADR-628): a
    // debug verify=false scope refuses every write-mode
    // run before planning (ADR-627) while this doctor
    // certified the workspace healthy; judged through
    // the one census both doctors and `up` use. The
    // check rides only when a stated scope dooms a run,
    // so a clean report keeps its shape.
    let role_scope_errors = va_agent::doctor::stated_role_scope_errors(root);
    if !role_scope_errors.is_empty() {
        checks.push((
            "fail",
            "stated role scopes".to_string(),
            format!(
                "{}; set debug tools.verify=true in .ai/agent_roles.json (or remove the tools restriction), then re-run `vibe-assembly doctor --json`",
                role_scope_errors.join("; ")
            ),
        ));
    }

    if json {
        // ADR-163: same checks, machine-readable, exit code unchanged.
        let failures = checks
            .iter()
            .filter(|(status, _, _)| *status == "fail")
            .count();
        println!(
            "{}",
            serde_json::to_string_pretty(&va_agent::commands::human_doctor_report(
                root,
                &checks,
                router_verdict,
                router_detail.as_deref(),
                offer_message.as_deref(),
            ))
            .unwrap_or_default()
        );
        return if failures == 0 {
            ExitCode::SUCCESS
        } else {
            ExitCode::from(2)
        };
    }

    println!();
    println!(
        " {}🩺 VIBE ASSEMBLY DOCTOR{}  {}·  {}{}",
        p.bold,
        p.reset,
        p.dim,
        root.display(),
        p.reset
    );
    println!();

    let mut failures = 0;
    for (status, label, detail) in &checks {
        let mark = match *status {
            "pass" => format!("{}✔{}", p.green, p.reset),
            "warn" => format!("{}⚠{}", p.yellow, p.reset),
            _ => {
                failures += 1;
                format!("{}✘{}", p.red, p.reset)
            }
        };
        let suffix = if detail.is_empty() {
            String::new()
        } else {
            format!("{} - {}{}", p.dim, detail, p.reset)
        };
        println!(" {} {}{}", mark, label, suffix);
    }

    println!();
    if failures == 0 && router_verdict == "live_assignment" {
        println!(
            " {}All checks passed. Workspace is healthy.{}",
            p.green, p.reset
        );
    } else if failures == 0 {
        // ADR-152: "healthy" with no Router sent first-time users
        // straight into a live-run refusal. Files are fine; live
        // runs are not ready yet, and the next step is named.
        if router_verdict == "catalogue_only" {
            println!(
                " {}Workspace files are healthy and a gateway catalogue answered, but no Router assignment did — not assignment-grade readiness.{}",
                p.yellow, p.reset
            );
            println!(
                " {}Next: pin roles with `vibe-assembly agent roles-set`, or point VIBE_ROUTER_URL at a Router that answers GET /v1/assignment, then re-run `vibe-assembly doctor`; `vibe-assembly run --offline-mock` works now.{}",
                p.dim, p.reset
            );
        } else if let Some(fix) = router_detail
            .as_deref()
            .and_then(va_core::agent_errors::router_answered_fix)
        {
            // ADR-617: answered-but-refused footer.
            println!(
                " {}Workspace files are healthy, but the Router answered and refused — live runs are not ready yet.{}",
                p.yellow, p.reset
            );
            println!(
                " {}Next: {fix}, then re-run `vibe-assembly doctor`; `vibe-assembly run --offline-mock` works now.{}",
                p.dim, p.reset
            );
        } else {
            println!(
                " {}Workspace files are healthy, but no Router answered — live runs are not ready yet.{}",
                p.yellow, p.reset
            );
            println!(
                " {}Next: start your Vibe Router or set VIBE_ROUTER_URL, then re-run `vibe-assembly doctor`; `vibe-assembly run --offline-mock` works now.{}",
                p.dim, p.reset
            );
        }
    } else {
        println!(
            " {}{} issue(s) found.{} Fix the ✘ items above; ask 💬 Chat if unsure.",
            p.red, failures, p.reset
        );
    }
    println!();

    if failures == 0 {
        ExitCode::SUCCESS
    } else {
        ExitCode::from(2)
    }
}

fn run_summary(root: &Path) -> ExitCode {
    let ws = Workspace::load(root);
    let at = &ws.active_task;
    let done = at.queue.iter().filter(|r| r.is_done()).count();

    println!(
        "# Wave Report - {}",
        at.wave_name
            .clone()
            .unwrap_or_else(|| "(unnamed wave)".into())
    );
    println!();
    println!("- **Workspace:** `{}`", root.display());
    // ADR-385: the wave report binds the contract verdict
    // status already exits 2 on. The old shape dropped
    // ws.violation and reported the empty queue a garbage
    // active_task.md parses to as "0/0 tickets done" at
    // exit 0, a clean wave that does not exist.
    if let Some(violation) = &ws.violation {
        println!("- **CONTRACT VIOLATION:** {violation}");
        // ADR-511: a role-map or model-file violation
        // names its own file above; only a ticket-contract
        // violation sends the operator to active_task.md.
        if violation.contains("agent_roles.json")
            || violation.contains("model_combo.txt")
            || violation.contains("model_knowledge.json")
            || violation.contains("per-mode model")
        {
            println!("- Return to Boss and fix the file the violation names.");
        } else {
            println!("- Return to Boss and fix .ai/active_task.md.");
        }
        return ExitCode::from(2);
    }
    println!("- **Progress:** {}/{} tickets done", done, at.queue.len());
    println!();
    println!("| Ticket | Title | Status |");
    println!("|--------|-------|--------|");
    for r in &at.queue {
        println!("| {} | {} | {} |", r.id, r.title, r.status);
    }
    ExitCode::SUCCESS
}

// ---- harness-backed commands ------------------------------------------------

/// ADR-472: judge the caller-named blocks/patch file before
/// any read. A block signature is the full trimmed first
/// line, so listing a secret file printed its first line in
/// text and JSON, and patching rewrote secret or `.ai/`
/// state files, bypassing the ADR-042 denylist the MCP
/// twins enforce. The judgement binds the stated spelling
/// and the canonical target, so an innocent-named symlink
/// to either shape refuses as the file it resolves to. A
/// missing secret-looking path refuses the same way, so the
/// refusal is no existence oracle. `None` means an ordinary
/// file, which lists and patches as before.
fn blocks_patch_file_error(file: &Path) -> Option<String> {
    fn inside_ai_tree(path: &Path) -> bool {
        path.components().any(|component| {
            let lowered = component.as_os_str().to_string_lossy().to_lowercase();
            let base = lowered.split(':').next().unwrap_or("");
            base.trim_end_matches(['.', ' ']) == ".ai"
        })
    }
    let canonical = file.canonicalize().ok();
    let judged = std::iter::once(file).chain(canonical.as_deref());
    for path in judged {
        if inside_ai_tree(path) {
            return Some(format!(
                "file {} is inside .ai/, the workspace agent-state tree; refusing to list or patch state files, choose an ordinary source file outside .ai/",
                file.display()
            ));
        }
        if va_harness::is_secret_path(path) {
            return Some(format!(
                "file {} matches the ADR-042 secret denylist and is never listed or patched; choose an ordinary source file outside secret-looking locations",
                file.display()
            ));
        }
    }
    None
}

/// Print the blocks in a file with hash and line range - the
/// discovery step an agent performs before patching. The
/// default list is bounded to 8192 bytes on both shapes
/// (ADR-640): a large file's whole list was 774,827 compact
/// JSON / 362,292 human stdout bytes on this repo's largest
/// source file. A list inside the budget is byte-identical;
/// a larger one keeps the longest prefix in file order, with
/// the omission counted and the exact full retrieval named.
/// `--full` is the caller's own budget decision and prints
/// the exact list. `surface` is the command the caller
/// stated (`blocks`, or `patch --list`), so the named
/// retrieval is the command that actually retrieves it.
fn run_blocks(file: &Path, json: bool, full: bool, surface: &str) -> ExitCode {
    if let Some(message) = blocks_patch_file_error(file) {
        return refuse(json, 2, &message);
    }
    let source = match va_core::router::read_operator_text(file, va_core::router::SOURCE_MAX_BYTES)
    {
        Ok(s) => s,
        Err(e) => {
            return refuse(json, 1, &format!("Could not read {}: {e}", file.display()));
        }
    };
    let blocks = va_harness::patcher::segment_blocks(&source);
    let full_retrieval = if surface == "patch --list" {
        format!(
            "vibe-assembly patch {} --list --full{}",
            file.display(),
            if json { " --json" } else { "" }
        )
    } else {
        format!(
            "vibe-assembly blocks {} --full{}",
            file.display(),
            if json { " --json" } else { "" }
        )
    };
    if json {
        let rows: Vec<serde_json::Value> = blocks
            .iter()
            .map(|b| {
                serde_json::json!({
                    "hash": va_harness::patcher::short_hash(b.hash),
                    "full_hash": format!("{:016x}", b.hash),
                    "start_line": b.start_line,
                    "end_line": b.end_line,
                    "signature": b.signature,
                })
            })
            .collect();
        let document =
            serde_json::json!({"status": "ok", "file": file.display().to_string(), "blocks": rows});
        let document = if full {
            document
        } else {
            va_harness::patcher::bounded_blocks_document(
                document,
                serde_json::json!({}),
                &full_retrieval,
            )
        };
        println!("{document}");
        return ExitCode::SUCCESS;
    }
    if blocks.is_empty() {
        println!("(no blocks - file is empty)");
        return ExitCode::SUCCESS;
    }
    let lines: Vec<String> = blocks
        .iter()
        .map(|b| {
            format!(
                "{:<5}  lines {:>4}-{:<4}  {}",
                va_harness::patcher::short_hash(b.hash),
                b.start_line,
                b.end_line,
                b.signature
            )
        })
        .collect();
    let total_bytes: usize = lines.iter().map(|line| line.len() + 1).sum();
    if full || total_bytes <= va_harness::patcher::BLOCKS_DOCUMENT_MAX_BYTES {
        for line in &lines {
            println!("{line}");
        }
        return ExitCode::SUCCESS;
    }
    // Bounded human list (ADR-640): longest line prefix in
    // file order that fits beside the omission line, which
    // counts the shed blocks and names the exact retrieval.
    let total = lines.len();
    let omission = |shown: usize, signature_dropped: usize| {
        if signature_dropped > 0 {
            format!(
                "({} of {total} blocks omitted, {signature_dropped} signature bytes omitted; exact list: {full_retrieval})",
                total - shown
            )
        } else {
            format!(
                "({} of {total} blocks omitted; exact list: {full_retrieval})",
                total - shown
            )
        }
    };
    let prefix_bytes: Vec<usize> = lines
        .iter()
        .scan(0usize, |sum, line| {
            *sum += line.len() + 1;
            Some(*sum)
        })
        .collect();
    let fits = |shown: usize| {
        let shown_bytes = if shown == 0 {
            0
        } else {
            prefix_bytes[shown - 1]
        };
        shown_bytes + omission(shown, 0).len() < va_harness::patcher::BLOCKS_DOCUMENT_MAX_BYTES
    };
    let (mut lo, mut hi) = (0usize, total);
    while lo < hi {
        let mid = (lo + hi).div_ceil(2);
        if fits(mid) {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    if lo == 0 {
        // One line alone passes the budget (a very long
        // first line): keep its longest prefix that fits
        // beside the omission line, shed bytes counted.
        let first = &lines[0];
        let budget = va_harness::patcher::BLOCKS_DOCUMENT_MAX_BYTES;
        let mut keep = budget.saturating_sub(omission(1, first.len()).len() + 2);
        while keep > 0 && !first.is_char_boundary(keep) {
            keep -= 1;
        }
        // The exact omission count can only shrink from the
        // widest placeholder above; re-trim until it fits.
        while keep > 0 && keep + 1 + omission(1, first.len() - keep).len() + 1 > budget {
            keep -= 1;
            while keep > 0 && !first.is_char_boundary(keep) {
                keep -= 1;
            }
        }
        println!("{}", &first[..keep]);
        println!("{}", omission(1, first.len() - keep));
        return ExitCode::SUCCESS;
    }
    for line in &lines[..lo] {
        println!("{line}");
    }
    println!("{}", omission(lo, 0));
    ExitCode::SUCCESS
}

/// Parse a short (4-hex) or full 64-bit block hash.
fn parse_hash(text: &str) -> Option<u64> {
    let t = text.trim().trim_start_matches('#');
    if t.len() <= 4 && !t.is_empty() {
        // Short hashes are the top 16 bits of the 64-bit digest. Ambiguous by
        // construction, so match by prefix against the file's blocks instead.
        return Some(u64::from_str_radix(t, 16).ok()? << 48);
    }
    u64::from_str_radix(t, 16).ok()
}

fn run_patch(
    file: &Path,
    target: Option<&str>,
    replacement: Option<&str>,
    list: bool,
    full: bool,
    json: bool,
) -> ExitCode {
    // ADR-472: the same file judgement as blocks, before
    // --list, the target check, or any read or write.
    if let Some(message) = blocks_patch_file_error(file) {
        return refuse(json, 2, &message);
    }
    if list {
        // ADR-341: --list only shows hashes; a --target or
        // replacement beside it used to drop silently at exit 0
        // while the file stayed unpatched.
        if target.is_some() || replacement.is_some() {
            return refuse(
                json,
                2,
                "--list only shows block hashes and would ignore --target and the replacement, leaving the file unpatched; drop --list to patch, or drop --target and the replacement to list",
            );
        }
        return run_blocks(file, json, full, "patch --list");
    }
    if full {
        // ADR-640: --full states the exact block list beside
        // --list; beside a patch it would be ignored while
        // the file is rewritten, so it refuses by name.
        return refuse(
            json,
            2,
            "--full only binds beside --list, where it prints the exact unbounded block list; drop --full to patch, or add --list to list",
        );
    }
    let target = match target {
        Some(target) => target,
        None => {
            return refuse(
                json,
                2,
                "--target is required to patch; pass --list to only show block hashes",
            )
        }
    };
    let source = match va_core::router::read_operator_text(file, va_core::router::SOURCE_MAX_BYTES)
    {
        Ok(s) => s,
        Err(e) => {
            return refuse(json, 1, &format!("Could not read {}: {e}", file.display()));
        }
    };

    let text = match replacement {
        Some(r) => r.to_string(),
        None => {
            use std::io::Read;
            // ADR-214: stdin is unbounded input; cap it like
            // the source file instead of slurping forever.
            let mut buf = String::new();
            let cap = va_core::router::SOURCE_MAX_BYTES;
            if let Err(e) = std::io::stdin().take(cap + 1).read_to_string(&mut buf) {
                return refuse(
                    json,
                    1,
                    &format!("Could not read replacement from stdin: {e}"),
                );
            }
            if buf.len() as u64 > cap {
                return refuse(
                    json,
                    1,
                    &format!("Replacement from stdin is over the {cap}-byte cap; refusing"),
                );
            }
            buf
        }
    };

    // Resolve a short hash by matching the rendered prefix of real blocks.
    let blocks = va_harness::patcher::segment_blocks(&source);
    let wanted = match parse_hash(target) {
        Some(h) => h,
        None => {
            return refuse_fix_arguments(
                json,
                1,
                &format!("--target must be hexadecimal, got {target:?}"),
            );
        }
    };
    let exact = blocks.iter().find(|b| b.hash == wanted);
    let resolved = match exact {
        Some(b) => Some(b.clone()),
        None => {
            let matches: Vec<_> = blocks
                .iter()
                .filter(|b| {
                    va_harness::patcher::short_hash(b.hash)
                        .eq_ignore_ascii_case(target.trim().trim_start_matches('#'))
                })
                .cloned()
                .collect();
            match matches.len() {
                0 => None,
                1 => Some(matches[0].clone()),
                _ => {
                    return refuse(
                        json,
                        2,
                        &format!(
                            "Short hash {target} is ambiguous - it matches {} blocks. Use the full 64-bit hash.",
                            matches.len()
                        ),
                    );
                }
            }
        }
    };

    let block = match resolved {
        Some(b) => b,
        None => {
            if !json {
                eprintln!("   Run `vibe-assembly blocks <file>` to list valid hashes.");
            }
            return refuse(
                json,
                2,
                &format!("No block with hash {target} in {}", file.display()),
            );
        }
    };

    // Record signatures so drift inside this file can be recovered once.
    va_harness::patcher::record_signatures(&source);

    let op = va_harness::patcher::PatchOp::new(block.hash, text).with_signature(&block.signature);

    match va_harness::patcher::apply_patch(&source, &op) {
        Ok(updated) => match file
            .canonicalize()
            .map_err(|e| e.to_string())
            .and_then(|target| {
                va_core::runtime::AtomicStateSync::write_atomic(&target, updated.as_bytes())
                    .map_err(|e| e.to_string())
            }) {
            Ok(()) => {
                if json {
                    println!(
                        "{}",
                        serde_json::json!({
                            "status": "ok",
                            "file": file.display().to_string(),
                            "start_line": block.start_line,
                            "end_line": block.end_line,
                            "bytes": updated.len(),
                        })
                    );
                } else {
                    println!(
                        "✅ Patched {} (lines {}-{} → {} bytes)",
                        file.display(),
                        block.start_line,
                        block.end_line,
                        updated.len()
                    );
                }
                ExitCode::SUCCESS
            }
            Err(e) => refuse(json, 1, &format!("Could not write {}: {e}", file.display())),
        },
        Err(e) => refuse(json, 2, &format!("Patch refused: {e}")),
    }
}

/// Zero-config role resolution, then report the plan the harness will use.
struct ExecutionOptions<'a> {
    auto_combo: bool,
    max_steps: u32,
    stream_jsonl: bool,
    profile: Option<&'a str>,
    tournament: bool,
    live: bool,
    mode: ExecutionMode,
    language: LanguageLens,
    model: Option<String>,
    judge_model: Option<String>,
    offline_mock: bool,
    task_prompt: Option<String>,
    effort: ReasoningEffort,
}

fn run_execute(root: &Path, opts: ExecutionOptions<'_>) -> ExitCode {
    let ExecutionOptions {
        auto_combo,
        max_steps,
        stream_jsonl,
        profile,
        tournament,
        live,
        mode,
        language,
        model,
        judge_model,
        offline_mock,
        task_prompt,
        effort,
    } = opts;
    use va_core::knowledge::{auto_combo as plan, score_model};
    use va_core::router_client::{fetch_default, RouterAssignment};

    // ADR-614: a live run refuses fast by name when no Router
    // answers, before the auto-combo fallback warning or the
    // LIVE RUN banner can imply work started. The preview and
    // the offline mock never pre-flight: they call no model.
    if live && !offline_mock {
        if let Err(e) = live_router_preflight(root) {
            if stream_jsonl {
                println!(
                    "{}",
                    serde_json::json!({
                        "event": "error",
                        "status": "error",
                        "executed": false,
                        "message": e.to_string(),
                        "next_action": e.next_action(),
                        "next_action_detail": e.fix,
                    })
                );
            } else {
                eprintln!("❌ {e}");
            }
            return ExitCode::from(1);
        }
    }

    // ADR-462: only --auto-combo reads the Router pool
    // here, and never beside the offline mock (refused at
    // dispatch, judged again here so no caller shape can
    // fetch). The mock and a plain preview or live run
    // without --auto-combo stay off the network: the
    // unconditional fetch sent the discovered Router auth
    // to the endpoint for a result nobody read.
    let gateway = if auto_combo && !offline_mock {
        fetch_default()
    } else {
        RouterAssignment::offline("not fetched: no --auto-combo pool to resolve")
    };

    let mut models: Vec<String> = Vec::new();
    let mut source = String::new();

    if auto_combo {
        if gateway.is_live() {
            models = gateway.model_names();
            source = format!(
                "Vibe Router ({} usable distinct model(s))",
                va_core::knowledge::usable_distinct_models(&models).len()
            );
        } else if gateway.is_catalogue_only() {
            // ADR-544: the whole catalogue is the pool,
            // labelled catalogue-only, never a live Router.
            models = gateway.catalogue_models.clone();
            source = format!(
                "Universal Gateway catalogue ({} usable distinct model(s) from GET /v1/models; no Router assignment)",
                va_core::knowledge::usable_distinct_models(&models).len()
            );
        } else if !stream_jsonl {
            let p = Palette::detect();
            eprintln!(
                "{}⚠{} Vibe Router unavailable ({}), falling back to .ai/model_combo.txt",
                p.yellow,
                p.reset,
                gateway.detail.as_deref().unwrap_or("unknown reason")
            );
        }
    }

    if models.is_empty() {
        // ADR-214: bounded symlink-refusing .ai reads; a
        // symlinked combo/example contributes no models.
        // ADR-378: the one strict combo parser, never a loose
        // re-parse: an invalid combo contributes nothing and
        // the source names it instead of reading as missing,
        // and the example file is only the absent-combo
        // fallback, never a mask for an invalid one.
        // ADR-418: a stated combo that cannot bind where it
        // sits contributes nothing and the source names it.
        let combo_read = match va_core::router::misplaced_model_files(root).combo {
            Some(detail) => Err(detail),
            None => va_core::router::read_ai_text(
                root,
                "model_combo.txt",
                va_core::router::MAX_COMBO_BYTES,
            ),
        };
        let (name, read) = match combo_read {
            Ok(None) => (
                "model_combo.example.txt",
                va_core::router::read_ai_text(
                    root,
                    "model_combo.example.txt",
                    va_core::router::MAX_COMBO_BYTES,
                ),
            ),
            other => ("model_combo.txt", other),
        };
        match read {
            Ok(Some(text)) => match va_core::router::parse_combo(&text) {
                Ok((combo, _locks)) => {
                    models = combo;
                    if !models.is_empty() {
                        source = format!(".ai/{name}");
                    }
                }
                Err(reason) => {
                    source = format!("invalid .ai/{name}: {reason}");
                }
            },
            Ok(None) => {}
            Err(reason) => {
                source = format!("invalid .ai/{name}: {reason}");
            }
        }
    }

    // Router offline + auto-combo: merge the accepted Vibe Local
    // node's zero-cost models into the pool (ADR-113 — never silent).
    if auto_combo && !offline_mock && !gateway.is_live() {
        if let Some(node) = accepted_local_node(root, 300) {
            let mut added = 0usize;
            for model in node.models {
                if !models.contains(&model) {
                    models.push(model);
                    added += 1;
                }
            }
            if added > 0 {
                source = if source.is_empty() {
                    format!("Vibe Local ({added} zero-cost model(s))")
                } else {
                    format!("{source} + Vibe Local ({added} zero-cost)")
                };
            }
        }
    }

    if models.is_empty() {
        // ADR-378: an invalid combo names itself instead of
        // reading as a missing file.
        let message = if source.starts_with("invalid ") {
            format!("No models available - {source}; fix the combo file (one model id per line, locks are `mode=model`) or start Vibe Router")
        } else {
            "No models available - Vibe Router and Vibe Local are offline and .ai/model_combo.txt is missing".to_string()
        };
        if stream_jsonl {
            println!(
                "{}",
                serde_json::json!({
                    "event": "error",
                    "message": message
                })
            );
        } else {
            eprintln!("❌ {message}.");
        }
        return ExitCode::from(1);
    }

    let assignments = plan(&models, 0.5);
    if assignments.is_empty() {
        // ADR-378: every pooled id was unusable (blank,
        // whitespace-bearing, control, oversize); a preview
        // reporting ready with zero roles assigned would read
        // as an allocation.
        let message = "No usable model id in the available pool - a model id is one token with no whitespace; fix .ai/model_combo.txt or the Router catalogue";
        if stream_jsonl {
            println!(
                "{}",
                serde_json::json!({"event": "error", "message": message})
            );
        } else {
            eprintln!("❌ {message}.");
        }
        return ExitCode::from(1);
    }

    if stream_jsonl {
        let p_parsed = profile.and_then(|s| s.parse().ok());
        let specs = detect_system_specs(
            p_parsed,
            std::env::current_exe().ok().as_deref(),
            Some(root),
        );
        println!(
            "{}",
            serde_json::json!({
                "event": "profile",
                "profile": specs.active_profile.as_str(),
                "storage_mode": specs.storage_mode.as_str(),
                "total_ram_bytes": specs.total_ram_bytes,
                "available_ram_bytes": specs.available_ram_bytes,
                "cpu_cores": specs.cpu_cores,
                "worker_threads": specs.worker_threads,
                "profile_env_error": specs.profile_env_error,
                "is_portable": specs.is_portable,
                "tournament": tournament,
                "live": live
            })
        );
        println!(
            "{}",
            serde_json::json!({
                "event": "observe",
                "source": source,
                "models_available": va_core::knowledge::usable_distinct_models(&models).len()
            })
        );
        for a in &assignments {
            println!(
                "{}",
                serde_json::json!({
                    "event": "plan",
                    "role": a.role.as_str(),
                    "model": a.model,
                    "score": a.score
                })
            );
        }
        if !live && !offline_mock {
            // Plan preview only: say so in the terminal event,
            // with the exact next command (ADR-179). With
            // `--live`/`--offline-mock` the stream continues into
            // real execution below instead of reporting `done`
            // for work that never ran.
            println!(
                "{}",
                serde_json::json!({
                    "event": "done",
                    "status": "ready",
                    "executed": false,
                    "roles_assigned": assignments.len(),
                    "max_steps": max_steps,
                    "next_action": "run_live_or_offline_mock",
                    "next_action_detail": "plan preview only, nothing executed: re-run with --live to execute against your Router, or --offline-mock for the offline smoke run"
                })
            );
            return ExitCode::SUCCESS;
        }
    }

    if live || offline_mock {
        let p = Palette::detect();
        let accent = accent_ansi(mode);
        if !stream_jsonl {
            println!();
            println!(
                " {}{} | {}{}  {}*  {}{}",
                accent,
                if offline_mock {
                    "OFFLINE MOCK RUN"
                } else {
                    "LIVE RUN"
                },
                mode.label(),
                p.reset,
                p.dim,
                root.display(),
                p.reset
            );
        }
        let mut planner = build_planner(
            root,
            mode,
            language,
            model.clone(),
            judge_model.clone(),
            offline_mock,
            task_prompt.clone(),
            effort,
        );
        planner.begin_task();
        let active_model = if offline_mock {
            "offline-mock".to_string()
        } else {
            planner.active_model("code")
        };
        let context = ContextWindowConfig::new(context_window_tokens(&active_model));
        // ADR-620: the role map's tool scopes and sandbox mode
        // bind on this surface exactly as on the agent surface;
        // an invalid map refuses before any model spend.
        let (scopes, sandbox_mode) = match va_core::agent_roles::engine_tool_policy(root) {
            Ok(policy) => policy,
            Err(e) => {
                if stream_jsonl {
                    println!(
                        "{}",
                        serde_json::json!({"event": "error", "message": format!("invalid role map: {e}; fix .ai/agent_roles.json or delete it to use defaults; nothing ran")})
                    );
                } else {
                    eprintln!("❌ invalid role map: {e}; fix .ai/agent_roles.json or delete it to use defaults; nothing ran");
                }
                return ExitCode::from(1);
            }
        };
        // ADR-626: the planner prompt follows the same scopes
        // the engine enforces.
        planner = planner.with_tool_scopes(scopes.clone());
        let mut session = Session::new();
        let mut engine = Engine::new(root)
            .with_sandbox_mode(sandbox_mode)
            .with_tool_scopes(scopes)
            .with_max_steps(max_steps)
            .with_profile(mode, language)
            .with_context_window(context)
            .with_stagnation_policy(if tournament {
                StagnationPolicy::EscalateTournament
            } else {
                StagnationPolicy::Fail
            });
        match engine.run(&mut session, &mut planner) {
            Ok(records) => {
                persist_session(root, &session);
                let stats = engine.stats();
                if stream_jsonl {
                    println!(
                        "{}",
                        serde_json::json!({
                            "event": "done",
                            "status": "ok",
                            "executed": true,
                            "live": live,
                            "offline_mock": offline_mock,
                            "steps": records.len(),
                            "patches": stats.patches_applied,
                            "verifications": stats.verifications_run,
                            "max_steps": max_steps
                        })
                    );
                    return ExitCode::SUCCESS;
                }
                println!(
                    " {}OK {} execution completed: {} step(s), {} patch(es), {} verification(s).{}",
                    p.green,
                    if offline_mock { "Offline mock" } else { "Live" },
                    records.len(),
                    stats.patches_applied,
                    stats.verifications_run,
                    p.reset
                );
                print_run_meter(
                    &p,
                    stats.context_tokens,
                    &context,
                    stats.context_compactions,
                );
                return ExitCode::SUCCESS;
            }
            Err(EngineError::StagnationDetected {
                signature,
                attempts,
                escalate_tournament,
                diagnosis,
                ..
            }) => {
                if stream_jsonl {
                    println!(
                        "{}",
                        serde_json::json!({
                            "event": "error",
                            "status": "stagnation",
                            "executed": true,
                            "attempts": attempts,
                            "message": format!("Stagnation detected after {attempts} attempts: {signature} — {diagnosis}"),
                        })
                    );
                    return ExitCode::from(3);
                }
                eprintln!(
                    " {}WARN Stagnation detected after {} attempts: {} — {}{}",
                    p.yellow, attempts, signature, diagnosis, p.reset
                );
                if escalate_tournament {
                    eprintln!(
                        " {}-> Escalating to SpeculativeTournament (re-run with --tournament to keep branches).{}",
                        p.dim, p.reset
                    );
                }
                return ExitCode::from(3);
            }
            Err(e) => {
                if stream_jsonl {
                    println!(
                        "{}",
                        serde_json::json!({
                            "event": "error",
                            "status": "error",
                            "executed": true,
                            "message": e.to_string(),
                            "next_action": "inspect",
                            "next_action_detail": router_transport_fix(&e.to_string()),
                        })
                    );
                    return ExitCode::from(1);
                }
                eprintln!(" {}ERR Execution error: {}{}", p.red, e, p.reset);
                if let Some(fix) = router_transport_fix(&e.to_string()) {
                    eprintln!(" {}{}{}", p.dim, fix, p.reset);
                }
                return ExitCode::from(1);
            }
        }
    }
    let p = Palette::detect();
    println!();
    println!(
        " {}🎯 EXECUTION PLAN{}  {}·  {}{}",
        p.bold, p.reset, p.dim, source, p.reset
    );
    if tournament {
        println!(
            " {}⚔ Speculative Tournament Mode: ACTIVE (multi-branch fork & merge){}",
            p.blue, p.reset
        );
    }
    println!();
    for a in &assignments {
        println!(
            " {} {:<7} → {}{:<28}{} {}·{:.3}{}",
            role_icon(a.role.as_str()),
            a.role.as_str(),
            p.bold,
            a.model,
            p.reset,
            p.dim,
            a.score,
            p.reset
        );
    }
    println!();
    for m in &models {
        let f = score_model(m, 0.5);
        if !f.curated && !f.factors.is_empty() {
            let why: Vec<String> = f.factors.iter().map(|x| x.why.clone()).collect();
            println!(" {}· {}: {}{}", p.dim, f.model, why.join("; "), p.reset);
        }
    }
    println!();
    println!(
        " {}{} ready · step cap {}{}",
        p.green,
        assignments.len(),
        max_steps,
        p.reset
    );
    println!(
        " {}Next: `vibe-assembly run --live` executes against your Router; `vibe-assembly run --offline-mock` is the offline smoke run. This plan executed nothing.{}",
        p.dim, p.reset
    );
    println!();
    ExitCode::SUCCESS
}

/// Truecolor accent for the active mode; empty on non-terminal output.
fn accent_ansi(mode: ExecutionMode) -> String {
    if !std::io::IsTerminal::is_terminal(&std::io::stdout()) {
        return String::new();
    }
    let rgb = mode.accent_rgb();
    format!(
        "\x1b[38;2;{};{};{}m",
        (rgb >> 16) & 0xFF,
        (rgb >> 8) & 0xFF,
        rgb & 0xFF
    )
}

#[allow(clippy::too_many_arguments)]
fn build_planner(
    root: &Path,
    mode: ExecutionMode,
    language: LanguageLens,
    model: Option<String>,
    judge_model: Option<String>,
    offline_mock: bool,
    task_prompt: Option<String>,
    effort: ReasoningEffort,
) -> LiveRouterPlanner {
    let mut config = LivePlannerConfig::default_for(root);
    config.mode = mode;
    config.language = language;
    config.model = model;
    config.judge_model = judge_model;
    config.offline_mock = offline_mock;
    config.task_prompt = task_prompt;
    config.reasoning_effort = effort;
    LiveRouterPlanner::with_config(config)
}

fn persist_session(root: &Path, session: &Session) {
    // ADR-212: bounded, symlink-refusing session write.
    // ADR-337: never overwrite a session file that does not
    // parse; it is the only copy of that trajectory.
    if load_ai_session_checked(root).is_err() {
        return;
    }
    let _ = va_core::router::write_ai_text(
        root,
        "session.jsonl",
        &session.to_jsonl(),
        va_core::router::AI_SESSION_MAX_BYTES,
    );
}

/// Checked session load (ADR-337): a missing file is an
/// empty session, but an unreadable or corrupt one is an
/// error naming the file, never an empty session a later
/// mutation silently overwrites.
fn load_ai_session_checked(root: &Path) -> Result<Session, String> {
    // ADR-482: a stated trajectory that cannot bind where
    // it sits refuses by name instead of reading as the
    // empty session a later persist would plant beside it.
    if let Some(error) = va_core::state::misplaced_session_file_error(root) {
        return Err(error);
    }
    let raw = va_core::router::read_ai_text(
        root,
        "session.jsonl",
        va_core::router::AI_SESSION_MAX_BYTES,
    )?;
    match raw {
        None => Ok(Session::default()),
        Some(raw) => Session::from_jsonl(&raw).map_err(|e| {
            format!(
                "corrupt .ai/session.jsonl: {e}; refusing to read or overwrite it, fix it or move it aside and retry"
            )
        }),
    }
}

/// Load `.ai/session.jsonl` bounded (ADR-212); a refused or
/// corrupt file reads as an empty session on these display
/// surfaces, and writes refuse to overwrite it.
fn load_ai_session(root: &Path) -> Session {
    va_core::router::read_ai_text(root, "session.jsonl", va_core::router::AI_SESSION_MAX_BYTES)
        .ok()
        .flatten()
        .and_then(|raw| Session::from_jsonl(&raw).ok())
        .unwrap_or_default()
}

fn context_percent(tokens: usize, config: &ContextWindowConfig) -> usize {
    if config.window_tokens == 0 {
        return 0;
    }
    ((tokens.saturating_mul(100)) / config.window_tokens).min(100)
}

fn print_run_meter(p: &Palette, tokens: usize, config: &ContextWindowConfig, compactions: u32) {
    let pct = context_percent(tokens, config);
    let color = if pct >= 75 { p.yellow } else { p.green };
    println!(
        " {}Context:{} {}% of a {}-token window · auto-compactions: {}",
        p.dim, p.reset, pct, config.window_tokens, compactions
    );
    println!(
        " {}{}{}  {}[{}]{}",
        color,
        "█".repeat((pct / 5).clamp(1, 20)),
        p.reset,
        p.dim,
        if pct >= 75 { "watermark" } else { "ok" },
        p.reset,
    );
}

#[allow(clippy::too_many_arguments)]
fn run_prompt(
    root: &Path,
    text: &str,
    mode: ExecutionMode,
    language: LanguageLens,
    model: Option<String>,
    judge_model: Option<String>,
    max_steps: u32,
    offline_mock: bool,
    effort: ReasoningEffort,
    json: bool,
) -> ExitCode {
    // ADR-614: refuse fast by name when no Router answers,
    // before the banner or any session write implies a run
    // started. The offline mock never pre-flights.
    if !offline_mock {
        if let Err(e) = live_router_preflight(root) {
            if json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&e.to_json()).unwrap_or_default()
                );
            } else {
                eprintln!("❌ {e}");
            }
            return ExitCode::from(1);
        }
    }
    let p = Palette::detect();
    let accent = accent_ansi(mode);
    let mut planner = build_planner(
        root,
        mode,
        language,
        model,
        judge_model,
        offline_mock,
        Some(text.to_string()),
        effort,
    );
    planner.begin_task();

    if !json {
        println!();
        println!(
            " {}◆ {} · {}{}",
            accent,
            mode.label(),
            language.resolve(root).label(),
            p.reset
        );
    }

    let mut session = Session::new();
    session.push(NodeKind::Prompt {
        role: "user".to_string(),
        text: text.to_string(),
    });
    let _ = session.commit();

    let role = if mode == ExecutionMode::Chat {
        "chat"
    } else {
        "code"
    };
    let active_model = if offline_mock {
        "offline-mock".to_string()
    } else {
        planner.active_model(role)
    };
    let context = ContextWindowConfig::new(context_window_tokens(&active_model));

    if mode == ExecutionMode::Chat {
        return match planner.ask(text, &session) {
            Ok(answer) => {
                if !json {
                    println!("{answer}");
                }
                let cleaned = va_core::router_client::strip_think_blocks(&answer);
                session.push(NodeKind::Thought { text: answer });
                let _ = session.commit();
                persist_session(root, &session);
                let (surface, compacted) = session
                    .context_surface_with_budget(&context)
                    .unwrap_or_default();
                if json {
                    println!(
                        "{}",
                        serde_json::json!({
                            "mode": mode.as_str(),
                            "language": language.resolve(root).as_str(),
                            "model": active_model,
                            "read_only": true,
                            "answer": cleaned,
                            "context_tokens": surface.estimate_tokens(),
                            "context_percent": context_percent(surface.estimate_tokens(), &context),
                            "context_compactions": compacted,
                        })
                    );
                } else {
                    print_run_meter(&p, surface.estimate_tokens(), &context, compacted as u32);
                }
                ExitCode::SUCCESS
            }
            Err(e) => {
                eprintln!(" {}✗ {}{}", p.red, e, p.reset);
                // ADR-618: chat mode names the same binding
                // fix the engine path does; an answered
                // refusal is never left to guesswork.
                if let Some(fix) = router_transport_fix(&e.to_string()) {
                    eprintln!(" {}{}{}", p.dim, fix, p.reset);
                }
                ExitCode::from(1)
            }
        };
    }

    // ADR-620: same tool policy as the agent surface.
    let (scopes, sandbox_mode) = match va_core::agent_roles::engine_tool_policy(root) {
        Ok(policy) => policy,
        Err(e) => {
            if json {
                println!(
                    "{}",
                    serde_json::json!({"status": "error", "error": format!("invalid role map: {e}"), "next_action": "fix_arguments", "next_action_detail": "fix .ai/agent_roles.json or delete it to use defaults; nothing ran"})
                );
            } else {
                eprintln!("❌ invalid role map: {e}; fix .ai/agent_roles.json or delete it to use defaults; nothing ran");
            }
            return ExitCode::from(1);
        }
    };
    // ADR-626: the planner prompt follows the same scopes the
    // engine enforces.
    planner = planner.with_tool_scopes(scopes.clone());
    let mut engine = Engine::new(root)
        .with_sandbox_mode(sandbox_mode)
        .with_tool_scopes(scopes)
        .with_max_steps(max_steps)
        .with_profile(mode, language)
        .with_context_window(context)
        .with_stagnation_policy(StagnationPolicy::EscalateTournament);
    let result = engine.run(&mut session, &mut planner);
    let stats = engine.stats().clone();
    persist_session(root, &session);
    let pct = context_percent(stats.context_tokens, &context);

    match result {
        Ok(records) => {
            if json {
                println!(
                    "{}",
                    serde_json::json!({
                        "mode": mode.as_str(),
                        "language": language.resolve(root).as_str(),
                        "model": active_model,
                        "judge_model": planner.judge_model(),
                        "steps": records.len(),
                        "patches": stats.patches_applied,
                        "verifications": stats.verifications_run,
                        "judge_rejections": stats.judge_rejections,
                        "context_tokens": stats.context_tokens,
                        "context_percent": pct,
                        "context_compactions": stats.context_compactions,
                        "stagnation_events": stats.stagnation_events,
                    })
                );
            } else {
                println!(
                    " {}✓ {} step(s) · {} patch(es) · {} verification(s) · {} judge rejection(s){}",
                    p.green,
                    records.len(),
                    stats.patches_applied,
                    stats.verifications_run,
                    stats.judge_rejections,
                    p.reset
                );
                print_run_meter(
                    &p,
                    stats.context_tokens,
                    &context,
                    stats.context_compactions,
                );
                if planner.last_cost_micros > 0 || planner.last_latency_ms > 0 {
                    println!(
                        " {}Router telemetry:{} {} µ$ · {} ms (last call)",
                        p.dim, p.reset, planner.last_cost_micros, planner.last_latency_ms
                    );
                }
            }
            ExitCode::SUCCESS
        }
        Err(EngineError::StagnationDetected {
            signature,
            attempts,
            escalate_tournament,
            diagnosis,
            ..
        }) => {
            if json {
                println!(
                    "{}",
                    serde_json::json!({
                        "mode": mode.as_str(),
                        "status": "stagnation",
                        "signature": signature,
                        "attempts": attempts,
                        "escalate_tournament": escalate_tournament,
                        "diagnosis": diagnosis,
                    })
                );
            } else {
                eprintln!(
                    " {}⚠ Stagnation after {} attempts: {} — {}{}",
                    p.yellow, attempts, signature, diagnosis, p.reset
                );
                if escalate_tournament {
                    eprintln!(
                        " {}→ SpeculativeTournament escalation requested.{}",
                        p.dim, p.reset
                    );
                }
            }
            ExitCode::from(3)
        }
        Err(e) => {
            if json {
                println!(
                    "{}",
                    serde_json::json!({
                        "mode": mode.as_str(),
                        "status": "error",
                        "error": e.to_string(),
                        "fix": router_transport_fix(&e.to_string()),
                        "next_action": "inspect",
                        "next_action_detail": router_transport_fix(&e.to_string()),
                    })
                );
            } else {
                eprintln!(" {}✗ Execution error: {}{}", p.red, e, p.reset);
                if let Some(fix) = router_transport_fix(&e.to_string()) {
                    eprintln!(" {}{}{}", p.dim, fix, p.reset);
                }
            }
            ExitCode::from(1)
        }
    }
}

/// Print one structured sync error. With `--json` the error
/// is a JSON document on stdout
/// (`{"error":{"kind":...,"message":...}}`) so a scripting
/// caller parses one stream; without it, a human line on
/// stderr. ADR-473: the next action follows who can fix
/// the refusal. A stated bundle path the caller can correct
/// (secret-looking, inside `.ai/`, or already existing
/// without `--force`) names fix_arguments at exit 2, a
/// missing workspace names init_workspace like every other
/// surface, and bundle or workspace state names inspect at
/// exit 1. Every sync error used to answer inspect, so a
/// caller holding the wrong path was sent to inspect state
/// that was never read.
fn sync_error_exit(error: &SyncError, json: bool) -> ExitCode {
    let (next_action, code) = match error.kind.as_str() {
        "secret_path" | "invalid_bundle_path" => ("fix_arguments", 2),
        "no_workspace" => ("init_workspace", 1),
        _ => ("inspect", 1),
    };
    sync_error_exit_as(error, json, next_action, code)
}

fn sync_error_exit_as(error: &SyncError, json: bool, next_action: &str, code: u8) -> ExitCode {
    if json {
        println!(
            "{}",
            serde_json::json!({
                "error": {"kind": error.kind, "message": error.message},
                "next_action": next_action,
                "next_action_detail": error.message,
            })
        );
    } else {
        eprintln!("❌ sync {}: {}", error.kind, error.message);
    }
    ExitCode::from(code)
}

fn print_json_report<T: serde::Serialize>(report: &T) -> ExitCode {
    match serde_json::to_string_pretty(report) {
        Ok(text) => {
            println!("{text}");
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("❌ Serialization error: {e}");
            ExitCode::from(1)
        }
    }
}

/// ADR-473: judge the stated bundle path before any read,
/// the CLI read twin of the MCP refusal (ADR-214). A valid
/// bundle copied under a secret name inspected and imported
/// at success, and an innocent-named symlink alias to a
/// secret file did the same, because import and inspect
/// handed the caller-named path straight to the reader
/// while export already refused the same shapes as a
/// destination. The judgement mirrors the export
/// destination (ADR-400): the canonical target judged
/// root-relative inside the workspace, so an alias to a
/// secret file refuses as the file it resolves to, and by
/// its final name outside it, so a bundle under an ordinary
/// directory that merely carries a secret-looking ancestor
/// name still reads; a missing secret-looking path refuses
/// the same way, so the refusal is no existence oracle. An
/// ordinary bundle, a symlink to one included, reads as
/// before.
fn read_bundle_file(root: Option<&Path>, path: &Path) -> Result<String, SyncError> {
    let canonical_destination = path.canonicalize().ok().or_else(|| {
        let parent = path
            .parent()
            .filter(|parent| !parent.as_os_str().is_empty())?;
        let name = path.file_name()?;
        parent.canonicalize().ok().map(|parent| parent.join(name))
    });
    let secret = match (&canonical_destination, root) {
        (Some(destination), Some(root)) => match root.canonicalize() {
            Ok(canonical_root) => match destination.strip_prefix(&canonical_root) {
                Ok(relative) => va_harness::is_secret_path(relative),
                Err(_) => destination
                    .file_name()
                    .is_some_and(|name| va_harness::is_secret_path(Path::new(name))),
            },
            Err(_) => destination
                .file_name()
                .is_some_and(|name| va_harness::is_secret_path(Path::new(name))),
        },
        (Some(destination), None) => destination
            .file_name()
            .is_some_and(|name| va_harness::is_secret_path(Path::new(name))),
        // Nothing canonical to judge (a missing path under a
        // missing parent): the stated spelling binds, so a
        // secret-looking name refuses whether or not the
        // file exists.
        (None, _) => {
            if path.is_relative() {
                va_harness::is_secret_path(path)
            } else {
                path.file_name()
                    .is_some_and(|name| va_harness::is_secret_path(Path::new(name)))
            }
        }
    };
    if secret {
        return Err(SyncError {
            kind: "secret_path".to_string(),
            message: format!(
                "bundle path {} matches the ADR-042 secret denylist and is never read as a sync bundle; choose a bundle path outside secret-looking locations, e.g. `sync.va-sync.jsonl`",
                path.display()
            ),
        });
    }
    read_bundle_text(path)
}

/// ADR-400: the export destination binds the way the MCP
/// tool already judged it. A bundle written into `.ai/`
/// overwrites the workspace state it just read, and a
/// secret-named destination overwrites a secret with the
/// bundle; `--force` states overwrite of a previous
/// bundle, never of state or secrets. The judgement is
/// canonical, so a symlinked spelling of either shape
/// refuses as the file it resolves to.
fn sync_export_destination_error(root: &Path, path: &Path) -> Option<SyncError> {
    let canonical_destination = path.canonicalize().ok().or_else(|| {
        let parent = path
            .parent()
            .filter(|parent| !parent.as_os_str().is_empty())?;
        let name = path.file_name()?;
        parent.canonicalize().ok().map(|parent| parent.join(name))
    })?;
    if let Ok(canonical_root) = root.canonicalize() {
        if let Ok(relative) = canonical_destination.strip_prefix(&canonical_root) {
            if relative
                .components()
                .next()
                .is_some_and(|component| component.as_os_str().eq_ignore_ascii_case(".ai"))
            {
                return Some(SyncError {
                    kind: "invalid_bundle_path".to_string(),
                    message: format!(
                        "bundle path {} is inside .ai/, the workspace agent-state tree; export refuses to write there, choose a bundle path outside .ai/, e.g. `sync.va-sync.jsonl`",
                        path.display()
                    ),
                });
            }
            if va_harness::is_secret_path(relative) {
                return Some(SyncError {
                    kind: "secret_path".to_string(),
                    message: format!(
                        "bundle path {} matches the ADR-042 secret denylist and is never written as a sync bundle; choose a bundle path outside secret-looking locations, e.g. `sync.va-sync.jsonl`",
                        path.display()
                    ),
                });
            }
            return None;
        }
    }
    // Outside the workspace the operator-named path keeps
    // its authority, except a secret name: overwriting a
    // secret with a bundle is the same loss wherever it sits.
    if let Some(name) = canonical_destination.file_name() {
        if va_harness::is_secret_path(Path::new(name)) {
            return Some(SyncError {
                kind: "secret_path".to_string(),
                message: format!(
                    "bundle path {} matches the ADR-042 secret denylist and is never written as a sync bundle; choose a bundle path outside secret-looking locations, e.g. `sync.va-sync.jsonl`",
                    path.display()
                ),
            });
        }
    }
    None
}

/// ADR-477: sync export/import outside a workspace name a
/// broken `.ai` marker as the inspect refusal it is,
/// instead of reading it as absent and prescribing an
/// `init .` that refuses over the same marker.
fn sync_no_workspace_kind(start: &Path) -> String {
    if va_core::state::broken_ai_marker(start).is_some() {
        "broken_marker".to_string()
    } else {
        "no_workspace".to_string()
    }
}

fn sync_no_workspace_message(start: &Path, verb: &str) -> String {
    match va_core::state::broken_ai_marker(start) {
        Some((marker, shape))
            if shape == va_core::state::AI_MARKER_CASE_VARIANT_SHAPE =>
        {
            format!(
                "broken .ai marker at {}: it is {shape}, so sync {verb} has no workspace; rename it to `.ai` in its directory to bind the stated workspace, then retry; nothing was created",
                marker.display()
            )
        }
        Some((marker, shape)) => format!(
            "broken .ai marker at {}: it is {shape}, so sync {verb} has no workspace; inspect it, move it aside or remove it, then run `vibe-assembly init .` in its directory or cd into an existing workspace; nothing was created",
            marker.display()
        ),
        None => format!(
            "no .ai/ directory found at or above the current directory; sync {verb} needs a workspace; run `vibe-assembly init .` to initialise this directory, or cd into an existing workspace; nothing was created"
        ),
    }
}

/// `sync export|import|inspect` (ADR-114, beta). Export and
/// import need a workspace root; inspect works anywhere.
fn run_sync(
    root: Option<&Path>,
    start: &Path,
    stated_root: Option<&Path>,
    action: &SyncAction,
    global_json: bool,
) -> ExitCode {
    match action {
        SyncAction::Export {
            path,
            include_contents,
            force,
            json,
        } => {
            let Some(root) = root else {
                return sync_error_exit(
                    &SyncError {
                        kind: sync_no_workspace_kind(start),
                        message: sync_no_workspace_message(start, "export"),
                    },
                    global_json || *json,
                );
            };
            let path = &resolve_under_root(stated_root, path);
            if let Some(error) = sync_export_destination_error(root, path) {
                return sync_error_exit(&error, global_json || *json);
            }
            if path.exists() && !force {
                // ADR-473: the stated destination and the
                // missing flag are the caller's to fix, not
                // state to inspect.
                return sync_error_exit_as(
                    &SyncError {
                        kind: "io".to_string(),
                        message: format!(
                            "bundle file {} already exists; pass --force to overwrite it, or choose a new bundle path",
                            path.display()
                        ),
                    },
                    global_json || *json,
                    "fix_arguments",
                    2,
                );
            }
            let (bundle, report) = match export_bundle(
                root,
                &ExportOptions {
                    include_contents: *include_contents,
                    exported_at_ms: None,
                    exclude_path: Some(path.clone()),
                },
            ) {
                Ok(pair) => pair,
                Err(error) => return sync_error_exit(&error, global_json || *json),
            };
            if let Err(error) = write_bundle_file(path, &bundle) {
                return sync_error_exit(&error, global_json || *json);
            }
            if global_json || *json {
                let mut value = serde_json::to_value(&report).unwrap_or_default();
                value["bundle_path"] = serde_json::json!(path.display().to_string());
                return print_json_report(&value);
            }
            println!(
                "Sync bundle (beta) written to {} ({} bytes)",
                path.display(),
                report.bundle_bytes
            );
            println!(
                "  {} conversation(s), {} run record(s), {} manifest file(s) ({} bytes)",
                report.chats, report.runs, report.manifest_files, report.manifest_bytes
            );
            if report.includes_contents {
                println!(
                    "  contents included for {} file(s) ({} bytes)",
                    report.content_files, report.content_bytes
                );
            } else {
                println!(
                    "  contents not included (manifest only);                      re-export with --include-contents to carry file contents"
                );
            }
            for omitted in &report.content_omitted {
                println!("  ⚠ contents omitted: {omitted}");
            }
            if !report.denied_paths.is_empty() {
                println!(
                    "  secret-denied paths excluded (ADR-042), never read: {}",
                    report.denied_paths.join(", ")
                );
            }
            if let Some(destination) = &report.excluded_destination {
                println!(
                    "  previous bundle at the destination excluded from its own manifest: {destination}"
                );
            }
            if !report.excluded_dirs.is_empty() {
                println!(
                    "  directories excluded by rule: {}",
                    report.excluded_dirs.join(", ")
                );
            }
            if report.skipped_symlinks > 0 || report.skipped_non_utf8_paths > 0 {
                println!(
                    "  skipped: {} symlink(s), {} non-UTF-8 path(s)",
                    report.skipped_symlinks, report.skipped_non_utf8_paths
                );
            }
            println!("  checksum {}", report.bundle_checksum);
            println!("  ⚠ {}", report.plaintext_warning);
            for warning in &report.secret_shaped_warnings {
                println!("  ⚠ {warning}");
            }
            println!(
                "  Move the file to the other device and run `sync import` there.                  Live transport (Vibe Grid) and the phone counterpart (Vibe Chat)                  are pending — this format is beta."
            );
            ExitCode::SUCCESS
        }
        SyncAction::Import {
            path,
            apply_contents,
            json,
        } => {
            let Some(root) = root else {
                return sync_error_exit(
                    &SyncError {
                        kind: sync_no_workspace_kind(start),
                        message: sync_no_workspace_message(start, "import"),
                    },
                    global_json || *json,
                );
            };
            let path = &resolve_under_root(stated_root, path);
            let text = match read_bundle_file(Some(root), path) {
                Ok(text) => text,
                Err(error) => return sync_error_exit(&error, global_json || *json),
            };
            let report = match import_bundle(
                root,
                &text,
                &ImportOptions {
                    apply_contents: *apply_contents,
                },
            ) {
                Ok(report) => report,
                Err(error) => return sync_error_exit(&error, global_json || *json),
            };
            if global_json || *json {
                return print_json_report(&report);
            }
            println!(
                "Sync import (beta) from {} (origin {})",
                path.display(),
                report.origin
            );
            println!(
                "  chats: {} added, {} merged ({} message(s) appended), {} unchanged",
                report.chats_added,
                report.chats_merged,
                report.messages_appended,
                report.chats_unchanged
            );
            println!(
                "  runs: {} added, {} unchanged",
                report.runs_added, report.runs_unchanged
            );
            println!(
                "  manifest: {} file(s) — {} matching, {} missing, {} differing",
                report.manifest_files,
                report.manifest_matching,
                report.manifest_missing,
                report.manifest_differing
            );
            if report.contents_written > 0 || report.contents_unchanged > 0 {
                println!(
                    "  contents: {} written, {} already identical",
                    report.contents_written, report.contents_unchanged
                );
            }
            for conflict in &report.conflicts {
                println!(
                    "  ⚠ conflict [{}] {}: {}",
                    conflict.section, conflict.id, conflict.detail
                );
            }
            for note in &report.notes {
                println!("  {note}");
            }
            println!("  ⚠ {}", report.plaintext_warning);
            for warning in &report.secret_shaped_warnings {
                println!("  ⚠ {warning}");
            }
            ExitCode::SUCCESS
        }
        SyncAction::Inspect { path, json } => {
            let path = &resolve_under_root(stated_root, path);
            let text = match read_bundle_file(root, path) {
                Ok(text) => text,
                Err(error) => return sync_error_exit(&error, global_json || *json),
            };
            let report = match inspect_bundle(&text) {
                Ok(report) => report,
                Err(error) => return sync_error_exit(&error, global_json || *json),
            };
            if global_json || *json {
                return print_json_report(&report);
            }
            println!(
                "Sync bundle {} (beta, schema v{}, origin {}, exported_at_ms {})",
                path.display(),
                report.schema_version,
                report.origin,
                report.exported_at_ms
            );
            println!(
                "  {} conversation(s), {} run record(s), {} manifest file(s) ({} bytes)",
                report.chats, report.runs, report.manifest_files, report.manifest_bytes
            );
            if report.includes_contents {
                println!(
                    "  contents included for {} file(s) ({} bytes)",
                    report.content_files, report.content_bytes
                );
            } else {
                println!("  contents not included (manifest only)");
            }
            println!(
                "  {} entries, checksums verified, bundle {}",
                report.entry_count, report.bundle_checksum
            );
            println!("  ⚠ {}", report.plaintext_warning);
            for warning in &report.secret_shaped_warnings {
                println!("  ⚠ {warning}");
            }
            ExitCode::SUCCESS
        }
    }
}

/// Cut a kept chat detail prefix by up to `chunk` bytes on
/// a char boundary, always making progress (ADR-638).
fn cut_chat_prefix(text: &str, keep: usize, chunk: usize) -> usize {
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

/// The human chat list, bounded by default (ADR-638): a
/// list whose exact printed text (stdout rows plus stderr
/// unreadable-file warnings) fits CHAT_DOCUMENT_MAX_BYTES,
/// or an explicit full list, is byte-identical to the
/// unbounded list. A larger one sheds oldest conversation
/// rows first (newest activity first, so the newest row
/// survives), then unreadable-file warnings from the tail,
/// then the longest remaining line's prefix, counting every
/// omission in one line that names the exact full
/// retrieval. Returns (stdout, stderr).
fn render_chat_list_human(
    list: &va_harness::chat_store::ConversationList,
    full: bool,
) -> (String, String) {
    let rows: Vec<String> = list
        .conversations
        .iter()
        .map(|conversation| conversation.summary_line())
        .collect();
    let render = |rows: &[String], errors: &[String], omission: Option<&str>| -> (String, String) {
        let stderr: String = errors.iter().map(|error| format!("⚠ {error}\n")).collect();
        let mut stdout = String::new();
        if rows.is_empty() && errors.is_empty() && omission.is_none() {
            stdout
                .push_str("No persisted conversations yet (.ai/chats/). Start one with `chat`.\n");
            return (stdout, stderr);
        }
        for row in rows {
            stdout.push_str(row);
            stdout.push('\n');
        }
        if let Some(note) = omission {
            stdout.push_str(note);
            stdout.push('\n');
        }
        if !list.errors.is_empty() {
            // ADR-393: never claim an empty registry beside
            // a file that could not be read.
            stdout.push_str(&format!(
                "{} conversation file(s) in .ai/chats/ could not be read (named above).\n",
                list.errors.len()
            ));
        }
        (stdout, stderr)
    };
    let exact = render(&rows, &list.errors, None);
    if full || exact.0.len() + exact.1.len() <= CHAT_DOCUMENT_MAX_BYTES {
        return exact;
    }
    let mut kept_rows = rows;
    let mut kept_errors = list.errors.clone();
    let mut omitted_rows = 0usize;
    let mut omitted_errors = 0usize;
    let mut omitted_bytes = 0usize;
    loop {
        let mut parts: Vec<String> = Vec::new();
        if omitted_rows > 0 {
            parts.push(format!("{omitted_rows} older conversation(s) omitted"));
        }
        if omitted_errors > 0 {
            parts.push(format!(
                "{omitted_errors} unreadable-file warning(s) omitted"
            ));
        }
        if omitted_bytes > 0 {
            parts.push(format!("{omitted_bytes} detail byte(s) omitted"));
        }
        let note = format!(
            "[... {} to fit {CHAT_DOCUMENT_MAX_BYTES} bytes; full list: `vibe-assembly chat list --full` ...]",
            if parts.is_empty() {
                "no detail sheddable".to_string()
            } else {
                parts.join(", ")
            }
        );
        let current = render(&kept_rows, &kept_errors, Some(&note));
        if current.0.len() + current.1.len() <= CHAT_DOCUMENT_MAX_BYTES {
            return current;
        }
        if kept_rows.len() > 1 {
            kept_rows.pop();
            omitted_rows += 1;
        } else if kept_errors.len() > 1 {
            kept_errors.pop();
            omitted_errors += 1;
        } else {
            // One row and/or one warning left: shed the
            // longest line's prefix, counted in bytes.
            let row_len = kept_rows.first().map_or(0, |row| row.len());
            let error_len = kept_errors.first().map_or(0, |error| error.len());
            if row_len == 0 && error_len == 0 {
                return current;
            }
            let needed = current.0.len() + current.1.len() - CHAT_DOCUMENT_MAX_BYTES;
            if row_len >= error_len {
                let keep = cut_chat_prefix(&kept_rows[0], row_len, needed);
                omitted_bytes += row_len - keep;
                kept_rows[0].truncate(keep);
            } else {
                let keep = cut_chat_prefix(&kept_errors[0], error_len, needed);
                omitted_bytes += error_len - keep;
                kept_errors[0].truncate(keep);
            }
        }
    }
}

/// The human chat show, bounded by default (ADR-638): a
/// conversation whose exact printed text fits
/// CHAT_DOCUMENT_MAX_BYTES, an explicit full show, or an
/// explicit tail count is byte-identical to the unbounded
/// rendering of the stated messages. A larger default
/// sheds oldest messages first (the newest message always
/// survives), then the title / newest message text prefix,
/// counting every omission in one line that names the
/// exact full retrieval.
fn render_chat_show_human(
    conversation: &Conversation,
    messages: &[ChatMessage],
    exact: bool,
) -> String {
    let title = conversation.display_title();
    let render = |title_keep: usize,
                  kept: &[ChatMessage],
                  text_keep: Option<usize>,
                  omission: Option<&str>|
     -> String {
        let mut text = format!("{} · {}\n", conversation.id, &title[..title_keep]);
        for (index, message) in kept.iter().enumerate() {
            let body = match text_keep {
                Some(keep) if index + 1 == kept.len() => &message.text[..keep],
                _ => &message.text,
            };
            text.push_str(&format!("\n{}> {}\n", message.role.as_str(), body));
            if let Some(call) = &message.call {
                text.push_str(&format!("  [{}]\n", call.label()));
            }
        }
        if let Some(note) = omission {
            text.push_str(note);
            text.push('\n');
        }
        text
    };
    let exact_text = render(title.len(), messages, None, None);
    if exact || exact_text.len() <= CHAT_DOCUMENT_MAX_BYTES {
        return exact_text;
    }
    let mut start = 0usize;
    let mut title_keep = title.len();
    let mut text_keep: Option<usize> = None;
    loop {
        let kept = &messages[start..];
        let omitted_messages = start;
        let omitted_bytes = (title.len() - title_keep)
            + text_keep.map_or(0, |keep| {
                kept.last().map_or(0, |message| message.text.len() - keep)
            });
        let mut parts: Vec<String> = Vec::new();
        if omitted_messages > 0 {
            parts.push(format!("{omitted_messages} older message(s) omitted"));
        }
        if omitted_bytes > 0 {
            parts.push(format!("{omitted_bytes} detail byte(s) omitted"));
        }
        let note = format!(
            "[... {} to fit {CHAT_DOCUMENT_MAX_BYTES} bytes; exact conversation: `vibe-assembly chat show {} --full` (or --tail <n> for exactly that many newest messages) ...]",
            if parts.is_empty() {
                "no detail sheddable".to_string()
            } else {
                parts.join(", ")
            },
            conversation.id
        );
        let current = render(title_keep, kept, text_keep, Some(&note));
        if current.len() <= CHAT_DOCUMENT_MAX_BYTES {
            return current;
        }
        if kept.len() > 1 {
            start += 1;
        } else {
            let needed = current.len() - CHAT_DOCUMENT_MAX_BYTES;
            let newest_len = kept
                .last()
                .map_or(0, |message| text_keep.unwrap_or(message.text.len()));
            if title_keep > newest_len && title_keep > 0 {
                title_keep = cut_chat_prefix(&title, title_keep, needed);
            } else if let Some(message) = kept.last() {
                if newest_len == 0 && title_keep == 0 {
                    return current;
                }
                text_keep = Some(cut_chat_prefix(&message.text, newest_len, needed));
            } else if title_keep > 0 {
                title_keep = cut_chat_prefix(&title, title_keep, needed);
            } else {
                return current;
            }
        }
    }
}

fn run_chat_action(root: &Path, action: &ChatAction, global_json: bool) -> ExitCode {
    match action {
        ChatAction::List { json, full } => {
            let list = list_conversations(root);
            if global_json || *json {
                let rows: Vec<serde_json::Value> = list
                    .conversations
                    .iter()
                    .map(|conversation| {
                        serde_json::json!({
                            "id": conversation.id,
                            "title": conversation.display_title(),
                            "created_ms": conversation.created_ms,
                            "updated_ms": conversation.updated_ms(),
                            "user_turns": conversation.user_turns(),
                            "workspace_id": conversation.workspace_id,
                        })
                    })
                    .collect();
                // ADR-393: a corrupt conversation used to
                // vanish from this document. The errors rode
                // only on stderr beside exit 1, so stdout read
                // as a fresh registry, while the MCP chat list
                // states its errors in the document. Clean
                // registries keep the bare array; beside
                // unreadable files the document states the
                // readable rows and the errors under the MCP
                // field names. ADR-638: the default document
                // is bounded to 8192 pretty-printed bytes (a
                // bounded clean list gains the object shape
                // that states its omission); --full is exact.
                let document = if list.errors.is_empty() {
                    serde_json::Value::Array(rows)
                } else {
                    serde_json::json!({
                        "conversations": rows,
                        "errors": list.errors,
                    })
                };
                let document = if *full {
                    document
                } else {
                    bounded_chat_document(
                        document,
                        "run `vibe-assembly chat list --full --json` for every conversation and error unbounded",
                    )
                };
                // A bounded document already counts the
                // unreadable files it omits; repeating every
                // warning on stderr would re-tax the caller
                // the bound just saved. A small or full list
                // keeps the exact stderr warnings.
                if document.get("document_omitted").is_none() {
                    for error in &list.errors {
                        eprintln!("⚠ {error}");
                    }
                }
                match serde_json::to_string_pretty(&document) {
                    Ok(text) => println!("{text}"),
                    Err(e) => {
                        eprintln!("❌ Serialization error: {e}");
                        return ExitCode::from(1);
                    }
                }
            } else {
                let (stdout, stderr) = render_chat_list_human(&list, *full);
                print!("{stdout}");
                va_core::process::print_stderr(format_args!("{stderr}"), false);
            }
            // Corrupt files are reported, not hidden: a
            // scripting caller must see the failure.
            if list.errors.is_empty() {
                ExitCode::SUCCESS
            } else {
                ExitCode::from(1)
            }
        }
        ChatAction::Show { id, json, .. } if !valid_conversation_id(id) => refuse(
            global_json || *json,
            2,
            &invalid_conversation_id_refusal(id),
        ),
        ChatAction::Show {
            id,
            json,
            tail,
            full,
        } => {
            if *full && tail.is_some() {
                return refuse(
                    global_json || *json,
                    2,
                    "--full and --tail state opposite budgets for chat show; drop --tail for the exact conversation unbounded, or drop --full for exactly that many messages",
                );
            }
            if let Some(n) = tail {
                if *n == 0 || *n > 1000 {
                    return refuse(
                        global_json || *json,
                        2,
                        "--tail must be in 1..=1000; state exactly how many newest messages to show, or drop --tail for the bounded default",
                    );
                }
            }
            match load_conversation(root, id) {
                Ok(conversation) => {
                    let total = conversation.messages.len();
                    let shown: &[ChatMessage] = match tail {
                        Some(n) => &conversation.messages[total.saturating_sub(*n)..],
                        None => &conversation.messages,
                    };
                    if global_json || *json {
                        let document = serde_json::json!({
                            "id": conversation.id,
                            "title": conversation.display_title(),
                            "created_ms": conversation.created_ms,
                            "updated_ms": conversation.updated_ms(),
                            "workspace_id": conversation.workspace_id,
                            "messages": shown,
                        });
                        // ADR-638: default bounded, --full /
                        // --tail exact (see chat list).
                        let document = if *full || tail.is_some() {
                            document
                        } else {
                            bounded_chat_document(
                                document,
                                &format!(
                                    "run `vibe-assembly chat show {id} --full --json` for the exact conversation unbounded, or --tail <n> for exactly that many newest messages"
                                ),
                            )
                        };
                        match serde_json::to_string_pretty(&document) {
                            Ok(text) => println!("{text}"),
                            Err(e) => {
                                eprintln!("❌ Serialization error: {e}");
                                return ExitCode::from(1);
                            }
                        }
                    } else {
                        print!(
                            "{}",
                            render_chat_show_human(&conversation, shown, *full || tail.is_some())
                        );
                    }
                    ExitCode::SUCCESS
                }
                Err(e) => refuse(global_json || *json, 1, &e.to_string()),
            }
        }
        // ADR-342: a zero byte bound printed nothing at exit
        // 0, an empty task for the pipe; refuse it by name.
        ChatAction::Handoff { max_bytes, .. } if *max_bytes == 0 => refuse(
            false,
            2,
            "--max-bytes must be at least 1; a zero bound would print an empty handoff",
        ),
        ChatAction::Handoff { id, .. } if !valid_conversation_id(id) => {
            refuse(false, 2, &invalid_conversation_id_refusal(id))
        }
        ChatAction::Handoff { id, max_bytes } => match load_conversation(root, id) {
            Ok(conversation) => {
                // Task text only, so it pipes into `prompt`.
                print!("{}", conversation.handoff_task(*max_bytes));
                ExitCode::SUCCESS
            }
            Err(e) => {
                eprintln!("❌ {e}");
                ExitCode::from(1)
            }
        },
    }
}

/// ADR-467: a slash-command-shaped chat line that is not
/// an exact command refuses locally instead of falling
/// through to the architect question path, where a typo
/// (/bogus, /help, /EXIT) or a known command with trailing
/// words (/exit extra) was persisted as a user turn and
/// sent to the Router. The shape is one leading slash
/// token of letters, digits, `-`, or `_` (one trailing
/// sentence mark allowed): a path-like question such as
/// `/etc/passwd is readable, why?` states a second slash
/// in its first token and stays a question. Returns the
/// refusal to print, or `None` for a real question.
fn unknown_chat_command_refusal(question: &str) -> Option<String> {
    let mut words = question.split_whitespace();
    let first = words.next()?;
    let has_more = words.next().is_some();
    if matches!(first, "/exit" | "/quit" | "/status" | "/handoff") {
        if has_more {
            return Some(format!(
                "`{first}` takes no arguments; state it alone (commands: /exit, /quit, /status, /handoff); nothing was sent"
            ));
        }
        return None;
    }
    let name = first.strip_prefix('/')?;
    let name = name.strip_suffix(['.', '!', '?']).unwrap_or(name);
    let command_shaped = !name.is_empty()
        && name.chars().next().is_some_and(|c| c.is_ascii_alphabetic())
        && name
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_');
    if command_shaped {
        return Some(format!(
            "unknown chat command `{first}`; commands: /exit, /quit, /status, /handoff; nothing was sent"
        ));
    }
    None
}

fn run_chat(
    root: &Path,
    language: LanguageLens,
    model: Option<String>,
    judge_model: Option<String>,
    continue_id: Option<String>,
) -> ExitCode {
    let p = Palette::detect();
    let accent = accent_ansi(ExecutionMode::Chat);
    let mut planner = build_planner(
        root,
        ExecutionMode::Chat,
        language,
        model,
        judge_model,
        false,
        None,
        ReasoningEffort::Auto,
    );
    planner.begin_task();
    let mut session = Session::new();
    let mut active_model = String::from("auto-combo");
    let mut context = ContextWindowConfig::default();

    // ADR-112: the conversation persists as JSONL under
    // .ai/chats/, the same store the desktop chat mode uses.
    // --continue reopens one and seeds the session context
    // from its turns; a missing/corrupt id fails closed.
    let mut conversation = match &continue_id {
        Some(id) => match load_conversation(root, id) {
            Ok(conversation) => {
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
                    let _ = session.commit();
                }
                conversation
            }
            Err(e) => {
                eprintln!("❌ {e}");
                return ExitCode::from(1);
            }
        },
        None => Conversation::new(
            new_conversation_id("cli chat"),
            "New chat".to_string(),
            None,
        ),
    };
    // ADR-468: a new conversation persists only when the
    // first real question is asked. Creating it here, before
    // the first line is read, persisted an empty "New chat"
    // thread for a stranger who opened chat and left, and
    // the exit path then overwrote .ai/session.jsonl with
    // this chat's empty session, wiping the recorded
    // trajectory in a mode the banner calls read-only.
    let mut persisted = continue_id.is_some();
    let mut asked_question = false;

    println!();
    println!(
        " {}◆ CHAT (beta) / ARCHITECT · READ-ONLY{}  {}· {}{}",
        accent,
        p.reset,
        p.dim,
        language.resolve(root).label(),
        p.reset
    );
    println!(
        " {}Conversation {} · Commands: /exit, /status, /handoff.{}",
        p.dim, conversation.id, p.reset
    );

    let stdin = std::io::stdin();
    let mut stdin = stdin.lock();
    loop {
        print!("{}you>{} ", accent, p.reset);
        va_core::process::flush_stdout();
        let line = match read_bounded_line(&mut stdin, MAX_CHAT_LINE_BYTES) {
            Ok(Some(line)) => line,
            Ok(None) => break,
            Err(e) => {
                eprintln!(" {}✗ stdin: {}{}", p.red, e, p.reset);
                return ExitCode::from(1);
            }
        };
        let question = line.trim();
        if question.is_empty() {
            continue;
        }
        if matches!(question, "/exit" | "/quit" | "exit" | "quit") {
            break;
        }
        if question == "/status" {
            let (surface, compacted) = session
                .context_surface_with_budget(&context)
                .unwrap_or_default();
            println!(
                " {}model={} · {} tokens · {}% of {} · compactions={}{}",
                p.dim,
                active_model,
                surface.estimate_tokens(),
                context_percent(surface.estimate_tokens(), &context),
                context.window_tokens,
                compacted,
                p.reset
            );
            continue;
        }
        if question == "/handoff" {
            println!("\n{}\n", conversation.handoff_task(HANDOFF_MAX_BYTES));
            continue;
        }
        if let Some(refusal) = unknown_chat_command_refusal(question) {
            println!(" {}{}{}", p.red, refusal, p.reset);
            continue;
        }

        // ADR-614: a question refuses fast by name when no
        // Router answers, before it is persisted, instead of
        // waiting silently inside the transport-retry budget.
        // Local commands above never pre-flight, and the loop
        // stays open so starting the Router and asking again
        // works without relaunching.
        if let Err(e) = live_router_preflight(root) {
            println!(" {}✗ {}{}", p.red, e, p.reset);
            println!(
                " {}The question was not sent or saved. Fix the cause above and ask again, or /exit.{}\n",
                p.dim, p.reset
            );
            continue;
        }

        if !asked_question {
            asked_question = true;
            if !persisted {
                match create_conversation(root, &conversation) {
                    Ok(_) => persisted = true,
                    Err(e) => {
                        eprintln!(" {}⚠ conversation not persisted: {e}{}", p.red, p.reset)
                    }
                }
            }
        }
        session.push(NodeKind::Prompt {
            role: "user".to_string(),
            text: question.to_string(),
        });
        let _ = session.commit();
        let user_message = ChatMessage::new(ChatRole::User, question.to_string());
        if persisted {
            if let Err(e) = append_message(root, &conversation.id, &user_message) {
                eprintln!(" {}⚠ conversation not persisted: {e}{}", p.red, p.reset);
                persisted = false;
            }
        }
        conversation.messages.push(user_message);

        if active_model == "auto-combo" {
            active_model = planner.active_model("chat");
            context = ContextWindowConfig::new(context_window_tokens(&active_model));
        }

        // ADR-116: stream deltas as they arrive where the
        // provider supports SSE; a synchronous answer prints
        // whole and the caption states the fallback reason.
        // Think blocks are held back from the streamed
        // display exactly as the final cleaning strips them.
        let mut raw_streamed = String::new();
        let mut printed_visible = String::new();
        let mut header_printed = false;
        let outcome = planner.ask_streaming(question, &session, &mut |delta| {
            raw_streamed.push_str(delta);
            let visible = va_core::router_client::visible_stream_text(&raw_streamed);
            if let Some(suffix) = visible.strip_prefix(&printed_visible) {
                if !suffix.is_empty() {
                    if !header_printed {
                        print!("\n{}architect>{} ", accent, p.reset);
                        header_printed = true;
                    }
                    print!("{suffix}");
                    va_core::process::flush_stdout();
                    printed_visible = visible;
                }
            }
        });
        match outcome {
            Ok(outcome) => {
                let answer = outcome.text;
                let cleaned = va_core::router_client::strip_think_blocks(&answer);
                if header_printed {
                    // Any visible tail the stream held back
                    // (e.g. after a closing think block).
                    if let Some(suffix) = cleaned.strip_prefix(printed_visible.trim()) {
                        print!("{suffix}");
                    }
                    println!();
                } else {
                    println!("\n{}architect>{} {}", accent, p.reset, cleaned);
                }
                // Per-reply observability: delivery (streamed
                // vs stated synchronous fallback), model,
                // latency, prompt bytes when measured.
                match &planner.last_model_call {
                    Some(call) => println!(
                        " {}[{} \u{b7} {}]{}",
                        p.dim,
                        outcome.delivery.label(),
                        call.label(),
                        p.reset
                    ),
                    None => println!(
                        " {}[{} \u{b7} no model call recorded]{}",
                        p.dim,
                        outcome.delivery.label(),
                        p.reset
                    ),
                }
                println!();
                session.push(NodeKind::Thought { text: answer });
                let _ = session.commit();
                let reply_message = ChatMessage::new(ChatRole::Assistant, cleaned)
                    .with_call(planner.last_model_call.clone());
                if persisted {
                    if let Err(e) = append_message(root, &conversation.id, &reply_message) {
                        eprintln!(" {}⚠ conversation not persisted: {e}{}", p.red, p.reset);
                        persisted = false;
                    }
                }
                conversation.messages.push(reply_message);
                let (surface, compacted) = session
                    .context_surface_with_budget(&context)
                    .unwrap_or_default();
                print_run_meter(&p, surface.estimate_tokens(), &context, compacted as u32);
            }
            Err(e) => {
                eprintln!(" {}✗ {}{}", p.red, e, p.reset);
                // ADR-618: the binding fix rides here too.
                if let Some(fix) = router_transport_fix(&e.to_string()) {
                    eprintln!(" {}{}{}\n", p.dim, fix, p.reset);
                } else {
                    eprintln!();
                }
                let notice =
                    ChatMessage::new(ChatRole::System, format!("Read-only query failed: {e}"))
                        .with_call(planner.last_model_call.clone());
                if persisted {
                    let _ = append_message(root, &conversation.id, &notice);
                }
                conversation.messages.push(notice);
            }
        }
    }

    // ADR-468: with no question asked there is nothing to
    // persist, and persisting the empty (or merely reseeded)
    // session would overwrite the recorded trajectory.
    if !asked_question {
        if continue_id.is_some() {
            println!(
                " {}conversation {} unchanged · no new turns; read-only mode never wrote project files{}",
                p.dim, conversation.id, p.reset
            );
        } else {
            println!(
                " {}no question asked, so nothing was saved; read-only mode never wrote project files{}",
                p.dim, p.reset
            );
        }
        return ExitCode::SUCCESS;
    }
    persist_session(root, &session);
    // Claim only what persisted (ADR-182): a failed create
    // or append used to end with "saved" anyway.
    if persisted {
        println!(
            " {}conversation {} saved · read-only mode never wrote project files{}",
            p.dim, conversation.id, p.reset
        );
    } else {
        eprintln!(
            " {}⚠ conversation {} was NOT saved (see the persistence warning above) · read-only mode never wrote project files{}",
            p.red, conversation.id, p.reset
        );
    }
    ExitCode::SUCCESS
}

fn run_repomap(
    root: &Path,
    max_tokens: Option<usize>,
    priority: &[PathBuf],
    full: bool,
    json: bool,
) -> ExitCode {
    // ADR-342: a stated bound binds or refuses. Zero used to
    // render at the 2048 default, and the JSON map ignored a
    // stated budget while returning everything. ADR-639:
    // the JSON document is bounded by default and --full is
    // the exact read, so a stated priority now binds in the
    // bounded document (kept first) and refuses only beside
    // --full, where it would be ignored.
    if max_tokens == Some(0) {
        return refuse(json, 2, "--max-tokens must be at least 1 (default 2048); a zero budget is refused, not defaulted");
    }
    if json && max_tokens.is_some() {
        return refuse(json, 2, "--max-tokens bounds the text rendering only and would be ignored beside --json; drop --max-tokens or drop --json");
    }
    if full && max_tokens.is_some() {
        return refuse(json, 2, "--max-tokens would be ignored beside --full, which renders the exact unbounded map; drop --max-tokens or drop --full");
    }
    if full && json && !priority.is_empty() {
        return refuse(json, 2, "--priority would be ignored beside --json --full, which returns the full structured map; drop --priority or drop --full to keep priority files first in the bounded document");
    }
    let repomap = va_harness::repomap::RepoMap::scan(root);
    // A stated priority binds to a scanned file or refuses
    // by name; an unmatched one used to drop silently in the
    // render filter and the unprioritised map reported
    // success.
    let priority = match repomap.bind_priority_files(priority, "--priority") {
        Ok(bound) => bound,
        Err(message) => return refuse(json, 2, &message),
    };
    if json {
        let document = if full {
            serde_json::to_value(&repomap).unwrap_or(serde_json::Value::Null)
        } else {
            repomap.bounded_json_document(&priority, "vibe-assembly repomap --json --full")
        };
        match serde_json::to_string_pretty(&document) {
            Ok(s) => {
                println!("{s}");
                ExitCode::SUCCESS
            }
            Err(e) => {
                eprintln!("❌ Serialization error: {e}");
                ExitCode::from(1)
            }
        }
    } else {
        let budget = if full {
            usize::MAX
        } else {
            max_tokens.unwrap_or(2048)
        };
        let rendered = repomap.render_within_budget(budget, &priority);
        print!("{rendered}");
        let p = Palette::detect();
        println!(
            " {}Indexed {} symbols across {} files ({} block hashes){}",
            p.dim,
            repomap.total_symbols(),
            repomap.total_files(),
            repomap.total_blocks(),
            p.reset
        );
        ExitCode::SUCCESS
    }
}

/// Boss orientation (ADR-422): the shared document from
/// va-agent's `orient_doc`, printed in the asked shape. A
/// stated argument that cannot bind refuses at exit 2 naming
/// it, like repomap's stated bounds.
fn run_explore(root: &Path, budget_bytes: usize, json: bool) -> ExitCode {
    match va_agent::commands::explore_doc(root, budget_bytes) {
        Ok(doc) => {
            va_agent::commands::print_explore_doc(&doc, json);
            ExitCode::SUCCESS
        }
        Err(message) => refuse(json, 2, &message),
    }
}

fn run_orient(root: &Path, request: &va_harness::repomap::OrientRequest, json: bool) -> ExitCode {
    match va_agent::commands::orient_doc(root, request) {
        Ok(doc) => {
            va_agent::commands::print_orient_doc(&doc, json);
            ExitCode::SUCCESS
        }
        Err(message) => refuse(json, 2, &message),
    }
}

/// Prior-art gate (ADR-425): the shared archive search,
/// printed in the asked shape; a query that cannot bind
/// refuses at exit 2 naming it, archive state at exit 1
/// (ADR-465).
fn run_prior_art(root: &Path, query: &str, json: bool) -> ExitCode {
    // ADR-465: a stated query that cannot bind refuses at
    // exit 2 (fix_arguments) before the archive is read;
    // archive state failures below are inspect at exit 1,
    // never mislabelled as an argument the caller can fix.
    if let Err(message) = va_harness::prior_art::validate_prior_art_query(query) {
        return refuse(json, 2, &message);
    }
    match va_harness::prior_art::prior_art(root, query) {
        Ok(doc) => {
            va_agent::commands::print_prior_art_doc(&doc, json);
            ExitCode::SUCCESS
        }
        Err(message) => refuse(json, 1, &message),
    }
}

fn run_graph(
    root: &Path,
    stated_root: Option<&Path>,
    json: bool,
    full: bool,
    resolved: bool,
    action: Option<&GraphAction>,
) -> ExitCode {
    // ADR-641: --full states the exact graph document; beside
    // a subcommand that prints no graph document it would be
    // ignored, so it refuses by name like --resolved beside
    // export-diagram (ADR-341).
    if full {
        match action {
            Some(GraphAction::Path { .. }) => {
                return refuse(
                    json,
                    2,
                    "--full applies to the graph document only and would be ignored beside `graph path`; drop --full or drop path",
                );
            }
            Some(GraphAction::ExportDiagram { .. }) => {
                return refuse(
                    json,
                    2,
                    "--full applies to the graph document only and would be ignored beside `graph export-diagram`; drop --full or drop export-diagram",
                );
            }
            None => {}
        }
    }
    // ADR-342: the stated hop bound binds or refuses; values
    // outside 1..=8 used to clamp silently.
    if let Some(GraphAction::Path { max_hops, .. }) = action {
        if !(1..=8).contains(max_hops) {
            return refuse(
                json,
                2,
                &format!("--max-hops must be in 1..=8, got {max_hops}; the bound is refused, not clamped"),
            );
        }
    }
    if let Some(GraphAction::ExportDiagram { out, check }) = action {
        // ADR-341: --resolved resolves graph edges; the diagram
        // export reads manifests only, so the flag used to drop
        // silently beside it.
        if resolved {
            return refuse(
                json,
                2,
                "--resolved applies to the graph and `graph path` only and would be ignored beside `graph export-diagram`; drop --resolved or drop export-diagram",
            );
        }
        // ADR-349: --out writes and --check compares under
        // a stated --root, never the cwd file (a correct cwd
        // copy used to mask drift in the stated workspace).
        let out = out.as_ref().map(|p| resolve_under_root(stated_root, p));
        let check = check.as_ref().map(|p| resolve_under_root(stated_root, p));
        return run_export_diagram(root, out.as_deref(), check.as_deref(), json);
    }
    use va_harness::repomap::{
        bounded_graph_document, load_graph_cache, render_graph_text, render_graph_text_bounded,
        resolve_rust_analyzer_timeout_ms, rust_analyzer_edges, store_graph_cache, RepoMap,
        RUST_ANALYZER_TIMEOUT_ENV,
    };
    let repomap = RepoMap::scan(root);
    let fingerprint = repomap.fingerprint();
    let mut resolved_edges = Vec::new();
    // ADR-392: the resolved outcome rides in the JSON
    // documents, not only on stderr. A caller that stated
    // --resolved and asked for JSON held a document
    // indistinguishable from the text-edge fallback at
    // exit 0 (the limit ADR-389 named); the human stderr
    // notes below are unchanged.
    let mut resolved_outcome: Option<serde_json::Value> = None;
    if resolved {
        // ADR-207: the operator timeout/disable applies here
        // too; a malformed value spawns nothing and says why.
        let ra_timeout_ms = match resolve_rust_analyzer_timeout_ms(
            std::env::var_os(RUST_ANALYZER_TIMEOUT_ENV).as_deref(),
            30_000,
        ) {
            Ok(ms) => ms,
            Err(reason) => {
                eprintln!("graph: rust-analyzer not attempted: {reason}; text edges shown");
                resolved_outcome = Some(serde_json::json!({
                    "source": "not_attempted",
                    "edges": 0,
                    "reason": reason,
                }));
                0
            }
        };
        if ra_timeout_ms == 0 {
            if std::env::var_os(RUST_ANALYZER_TIMEOUT_ENV)
                .as_deref()
                .is_some_and(|v| v.to_str().is_some_and(|t| t.trim() == "0"))
            {
                eprintln!(
                    "graph: rust-analyzer disabled by {RUST_ANALYZER_TIMEOUT_ENV}=0; text edges shown"
                );
                resolved_outcome = Some(serde_json::json!({
                    "source": "disabled",
                    "edges": 0,
                    "reason": format!("{RUST_ANALYZER_TIMEOUT_ENV}=0"),
                }));
            }
        } else if let Some(cached) = load_graph_cache(root, fingerprint, &repomap) {
            eprintln!(
                "graph: {} resolved edges from fingerprint cache",
                cached.len()
            );
            resolved_outcome = Some(serde_json::json!({
                "source": "cache",
                "edges": cached.len(),
            }));
            resolved_edges = cached;
        } else {
            match rust_analyzer_edges(
                root,
                &repomap,
                std::time::Duration::from_millis(ra_timeout_ms),
            ) {
                Ok(edges) => {
                    eprintln!(
                        "graph: {} resolved edges via rust-analyzer SCIP",
                        edges.len()
                    );
                    resolved_outcome = Some(serde_json::json!({
                        "source": "scip",
                        "edges": edges.len(),
                    }));
                    store_graph_cache(root, fingerprint, &edges);
                    resolved_edges = edges;
                }
                Err(reason) => {
                    eprintln!("graph: {reason}; text edges shown");
                    resolved_outcome = Some(serde_json::json!({
                        "source": "fallback",
                        "edges": 0,
                        "reason": reason,
                    }));
                }
            }
        }
    }
    if let Some(GraphAction::Path { from, to, max_hops }) = action {
        let path = repomap.symbol_path(from, to, *max_hops, &resolved_edges);
        if json {
            let hops: Vec<serde_json::Value> = path
                .hops
                .iter()
                .map(|hop| {
                    serde_json::json!({
                        "from_file": hop.from_file.display().to_string(),
                        "from_symbol": hop.from_symbol,
                        "to_file": hop.to_file.display().to_string(),
                        "to_symbol": hop.to_symbol,
                    })
                })
                .collect();
            // ADR-479: this result document was the one
            // status:error JSON document with no next_action
            // pair, so a caller had to parse the note prose
            // (or a null note) to learn whether it mistyped
            // an endpoint or no path binds within the bound.
            // An unknown endpoint is a stated argument the
            // caller can correct; a bounded no-path is state
            // to inspect; a found path owes nothing.
            let (next_action, next_action_detail) = if path.found {
                (
                    "none",
                    "path found over exact/resolved edges; nothing is owed".to_string(),
                )
            } else if path
                .note
                .as_deref()
                .is_some_and(|note| note.starts_with("no exact symbol or file named"))
            {
                (
                    "fix_arguments",
                    format!(
                        "{}; correct the endpoint name, or list the graph with `graph --json`",
                        path.note.as_deref().unwrap_or_default()
                    ),
                )
            } else {
                (
                    "inspect",
                    format!(
                        "no path from `{}` to `{}` within {} hops over exact/resolved edges ({} ambiguous edge(s) toward `{}` not traversed); widen --max-hops (1..=8) or inspect the graph with `graph --json`",
                        path.from,
                        path.to,
                        path.max_hops,
                        path.ambiguous_not_traversed,
                        path.to
                    ),
                )
            };
            let mut doc = serde_json::json!({
                "status": if path.found { "ok" } else { "error" },
                "from": path.from,
                "to": path.to,
                "found": path.found,
                "max_hops": path.max_hops,
                "hops": hops,
                "ambiguous_not_traversed": path.ambiguous_not_traversed,
                "note": path.note,
                "next_action": next_action,
                "next_action_detail": next_action_detail,
            });
            if let Some(outcome) = &resolved_outcome {
                doc["resolved"] = outcome.clone();
            }
            println!("{doc}");
        } else {
            print!("{}", repomap.render_symbol_path(&path, 8192));
        }
        return if path.found {
            ExitCode::SUCCESS
        } else {
            ExitCode::from(1)
        };
    }
    let graph = repomap.graph(&resolved_edges);
    // ADR-641: the default graph document is bounded to
    // 8192 bytes on both shapes (348,088 JSON / 98,827 human
    // stdout bytes unbounded on this repo); --full is the
    // caller's own budget decision and prints it exact. The
    // named retrieval restates --resolved when the caller
    // stated it, so it retrieves this same graph.
    let resolved_suffix = if resolved { " --resolved" } else { "" };
    if json {
        let mut doc = serde_json::to_value(&graph).unwrap_or_default();
        if let Some(outcome) = &resolved_outcome {
            doc["resolved"] = outcome.clone();
        }
        let doc = if full {
            doc
        } else {
            bounded_graph_document(
                doc,
                &format!("vibe-assembly graph --json --full{resolved_suffix}"),
            )
        };
        match serde_json::to_string_pretty(&doc) {
            Ok(text) => {
                println!("{text}");
                ExitCode::SUCCESS
            }
            Err(e) => {
                eprintln!("❌ Serialization error: {e}");
                ExitCode::from(1)
            }
        }
    } else if full {
        print!("{}", render_graph_text(&graph));
        ExitCode::SUCCESS
    } else {
        print!(
            "{}",
            render_graph_text_bounded(
                &graph,
                &format!("vibe-assembly graph --full{resolved_suffix}")
            )
        );
        ExitCode::SUCCESS
    }
}

fn run_export_diagram(
    root: &Path,
    out: Option<&Path>,
    check: Option<&Path>,
    json: bool,
) -> ExitCode {
    // ADR-341: --out writes and --check only compares; together
    // the check used to win and the out file was never written,
    // at exit 0.
    if out.is_some() && check.is_some() {
        return refuse(
            json,
            2,
            "--out and --check contradict: --check only compares and would leave the --out file unwritten; pass one of them",
        );
    }
    // ADR-470: the stated destination binds before anything
    // is generated or written. `--out` used to overwrite
    // whatever file the caller named at exit 0, a `.env`
    // secret and a path inside `.ai/` included; the sync
    // export destination guard (ADR-400) never reached this
    // writer. An existing file regenerates only when it is
    // a previous diagram spec, the documented drift remedy;
    // anything else at the path is the caller's data.
    if let Some(out_path) = out {
        if let Some(error) = va_harness::operator_out_destination_error(
            root,
            out_path,
            "diagram spec",
            "diagram.json",
        ) {
            return refuse(json, 2, &error);
        }
        if out_path.symlink_metadata().is_ok() {
            let previous_spec =
                va_core::router::read_operator_text(out_path, va_core::router::SOURCE_MAX_BYTES)
                    .ok()
                    .and_then(|text| serde_json::from_str::<serde_json::Value>(&text).ok())
                    .is_some_and(|doc| {
                        doc.get("schema_version").and_then(|v| v.as_u64()) == Some(1)
                            && doc.get("diagram_type").and_then(|v| v.as_str())
                                == Some("architecture")
                            && doc.get("components").is_some_and(|v| v.is_array())
                    });
            if !previous_spec {
                return refuse(
                    json,
                    2,
                    &format!(
                        "--out {} already exists and is not a diagram spec; refusing to overwrite it, choose a new path for the diagram spec or remove the file first",
                        out_path.display()
                    ),
                );
            }
        }
    }
    // ADR-476: the stated --check file binds before
    // anything is generated or read. It used to be read
    // straight through: a secret-named file, a symlink alias
    // to one, and a file inside `.ai/` answered drift with
    // next_action inspect, and the drift remedy named
    // `--out` at that same secret or state path, which
    // ADR-470 refuses as a destination. The shared
    // stated-input judgement refuses those shapes as
    // fix_arguments, a missing secret-looking path included,
    // so the refusal is no existence oracle; an ordinary
    // spec still checks and drifts as before.
    if let Some(check_path) = check {
        if let Some(error) = stated_input_file_error(root, check_path, "diagram spec file") {
            return refuse(json, 2, &error);
        }
    }
    let generated = match va_harness::diagram_export::export_diagram_json(root) {
        Ok(text) => text,
        Err(e) => {
            return refuse(json, 1, &format!("diagram export failed: {e}"));
        }
    };
    if let Some(check_path) = check {
        return match va_core::router::read_operator_text(
            check_path,
            va_core::router::SOURCE_MAX_BYTES,
        ) {
            Ok(existing) if existing == generated => {
                if json {
                    println!(
                        "{}",
                        serde_json::json!({"status": "ok", "up_to_date": true, "path": check_path.display().to_string()})
                    );
                } else {
                    println!("diagram spec up to date: {}", check_path.display());
                }
                ExitCode::SUCCESS
            }
            Ok(_) => refuse(
                json,
                1,
                &format!(
                    "diagram spec drift: {} no longer matches the workspace manifests; regenerate with: vibe-assembly graph export-diagram --out {}",
                    check_path.display(),
                    check_path.display()
                ),
            ),
            Err(e) => refuse(json, 1, &format!("read {}: {e}", check_path.display())),
        };
    }
    match out {
        Some(out_path) => match va_core::router::write_operator_text(out_path, &generated) {
            Ok(()) => {
                if json {
                    println!(
                        "{}",
                        serde_json::json!({"status": "ok", "written": out_path.display().to_string()})
                    );
                } else {
                    println!("diagram spec written: {}", out_path.display());
                }
                ExitCode::SUCCESS
            }
            Err(e) => refuse(json, 1, &format!("write {}: {e}", out_path.display())),
        },
        None => {
            print!("{generated}");
            ExitCode::SUCCESS
        }
    }
}

fn run_diagnose(root: &Path, command: Option<&str>, json: bool) -> ExitCode {
    let cmd = command.unwrap_or("cargo check --message-format=json");
    // ADR-215: scrubbed env, deadline, capped capture.
    let (combined, exit_code) = match va_harness::diagnostics::run_diagnose_command(root, cmd) {
        Ok(pair) => pair,
        Err(e) => {
            if json {
                println!(
                    "{}",
                    serde_json::json!({
                        "status": "error",
                        "command": cmd,
                        "exit_code": null,
                        "error_diagnostics": 0,
                        "diagnostics": [],
                        "error": format!("failed to execute `{cmd}`: {e}"),
                        "next_action": "fix_diagnostics",
                        "next_action_detail": "the diagnose command itself could not run; fix the command, then rerun diagnose",
                    })
                );
            } else {
                eprintln!("❌ Failed to execute `{cmd}`: {e}");
            }
            return ExitCode::from(1);
        }
    };

    // ADR-336: the exit code and error-level diagnostics
    // decide failure on both renderings; a failing compiler
    // used to exit 0 with a bare `[]` under `--json`.
    let outcome = va_harness::diagnostics::DiagnosticPinpointer::diagnose_outcome(
        root,
        &combined,
        va_harness::diagnostics::DiagnoseExit::Ran(exit_code),
    );
    let pinned = &outcome.pinned;

    if json {
        let mut payload = serde_json::json!({
            "status": if outcome.failed { "error" } else { "ok" },
            "command": cmd,
            "exit_code": exit_code,
            "error_diagnostics": outcome.error_diagnostics,
            "unpinned_error_diagnostics": outcome.unpinned_error_diagnostics,
            "diagnostics": pinned,
        });
        if outcome.failed {
            payload["next_action"] = serde_json::json!("fix_diagnostics");
            payload["next_action_detail"] = serde_json::json!(
                "fix the diagnostics above (or the command, when exit_code is non-zero with none pinned), then rerun diagnose"
            );
            // ADR-444: a failure that pinned nothing, or
            // pinned only some of its errors, states the
            // bounded command output; the bare verdict
            // forced the reader to guess what failed, the
            // exact guess the MCP surface already refuses.
            if pinned.is_empty() || outcome.unpinned_error_diagnostics > 0 {
                payload["output"] =
                    serde_json::json!(va_harness::diagnostics::truncate_observation(
                        &combined,
                        va_harness::diagnostics::OBSERVATION_MAX_BYTES,
                    ));
            }
        }
        match serde_json::to_string_pretty(&payload) {
            Ok(s) => {
                println!("{s}");
                if outcome.failed {
                    ExitCode::from(1)
                } else {
                    ExitCode::SUCCESS
                }
            }
            Err(e) => {
                eprintln!("❌ Serialization error: {e}");
                ExitCode::from(1)
            }
        }
    } else {
        let p = Palette::detect();
        println!();
        println!(
            " {}🩺 COMPILER BLOCK PINPOINTER{}  {}·  `{}`{}",
            p.bold, p.reset, p.dim, cmd, p.reset
        );
        println!();
        if pinned.is_empty() {
            if !outcome.failed {
                println!(
                    "   {}✔ Workspace compiles cleanly - 0 block errors found.{}",
                    p.green, p.reset
                );
            } else if exit_code == Some(0) {
                println!(
                    "   {}⚠ {} error diagnostic(s) stated but none pinned to a workspace block:{}",
                    p.yellow, outcome.error_diagnostics, p.reset
                );
                println!("{combined}");
            } else {
                println!(
                    "   {}⚠ Compiler returned non-zero exit code ({:?}):{}",
                    p.yellow, exit_code, p.reset
                );
                println!("{combined}");
            }
        } else {
            if exit_code != Some(0) {
                println!(
                    "   {}⚠ Compiler returned non-zero exit code ({:?}).{}",
                    p.yellow, exit_code, p.reset
                );
            }
            let feedback = va_harness::diagnostics::PinnedDiagnostic::format_feedback(pinned);
            println!("{feedback}");
            // ADR-444: unpinned errors beside pinned ones
            // state themselves and the bounded output, so
            // the pinned list never reads as the whole
            // failure.
            if outcome.unpinned_error_diagnostics > 0 {
                println!(
                    "   {}⚠ {} error diagnostic(s) pinned no workspace block. Output:{}\n{}",
                    p.yellow,
                    outcome.unpinned_error_diagnostics,
                    p.reset,
                    va_harness::diagnostics::truncate_observation(
                        &combined,
                        va_harness::diagnostics::OBSERVATION_MAX_BYTES,
                    )
                );
            }
        }
        println!();
        if outcome.failed {
            ExitCode::from(1)
        } else {
            ExitCode::SUCCESS
        }
    }
}

fn run_profile(root: &Path, profile: Option<&str>, json: bool) -> ExitCode {
    let p_parsed = profile.and_then(|s| s.parse().ok());
    let specs = detect_system_specs(
        p_parsed,
        std::env::current_exe().ok().as_deref(),
        Some(root),
    );

    if json {
        match serde_json::to_string_pretty(&specs) {
            Ok(s) => {
                println!("{s}");
                // ADR-207: malformed profile env is in the
                // JSON and in the exit code, never silent.
                if specs.profile_env_error.is_some() {
                    ExitCode::from(2)
                } else {
                    ExitCode::SUCCESS
                }
            }
            Err(e) => {
                eprintln!("❌ Serialization error: {e}");
                ExitCode::from(1)
            }
        }
    } else {
        let p = Palette::detect();
        println!();
        println!(
            " {}⚙ HARDWARE PROFILE & ADAPTIVE RUNTIME ENGINE{}",
            p.bold, p.reset
        );
        println!(
            "   {}Active Profile:{}    {}",
            p.dim,
            p.reset,
            specs.active_profile.as_str()
        );
        println!(
            "   {}Storage Strategy:{}  {}",
            p.dim,
            p.reset,
            specs.storage_mode.as_str()
        );
        println!(
            "   {}System RAM:{}        {:.2} GB total  ·  {:.2} GB available",
            p.dim,
            p.reset,
            specs.total_ram_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            specs.available_ram_bytes as f64 / (1024.0 * 1024.0 * 1024.0)
        );
        println!(
            "   {}CPU Cores:{}         {}",
            p.dim, p.reset, specs.cpu_cores
        );
        println!(
            "   {}Worker Threads:{}    {}",
            p.dim, p.reset, specs.worker_threads
        );
        println!(
            "   {}Portable Drive:{}    {}",
            p.dim, p.reset, specs.is_portable
        );
        println!(
            "   {}Zero Flash Wear:{}   {}",
            p.dim,
            p.reset,
            specs.is_zero_wear_active()
        );
        if let Some(error) = &specs.profile_env_error {
            println!("   {}Profile Env:{}      {}", p.dim, p.reset, error);
            println!();
            return ExitCode::from(2);
        }
        println!();
        ExitCode::SUCCESS
    }
}

fn run_computer_use(
    root: &Path,
    stated_root: Option<&Path>,
    command: &ComputerUseCommand,
    global_json: bool,
) -> ExitCode {
    match command {
        ComputerUseCommand::Policy { json } => {
            let policy = SafetyPolicy::default();
            if global_json || *json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&serde_json::json!({
                        "default_mode": policy.default_mode.as_str(),
                        "app_modes": {},
                        "allowed_apps": policy.allowed_apps,
                        "allowed_domains": policy.allowed_domains,
                        "max_steps": policy.max_steps,
                        "max_duration_ms": policy.max_duration_ms,
                        "max_cost_micros": policy.max_cost_micros,
                        "cost_per_action_micros": policy.cost_per_action_micros,
                        "tiers": {
                            "read_only": ["screenshot", "move", "wait"],
                            "mutating": ["click", "double_click", "drag", "scroll", "keypress", "type", "takeover"]
                        },
                        "sensitive_markers": SENSITIVE_MARKERS,
                        "decisions": ["allowed", "needs_approval", "takeover_required", "denied"],
                        "note": "Dry-run by default. Live OS input (ADR-200) requires explicit per-session enable plus an app allowlist (computer-use live --enable-live --allow-app <app>); unknown apps/domains are denied by default; sensitive targets always require takeover."
                    }))
                    .unwrap_or_default()
                );
            } else {
                let p = Palette::detect();
                println!(
                    "\n {}🖱️ COMPUTER USE SAFETY POLICY (dry-run only){}",
                    p.bold, p.reset
                );
                println!("  Default per-app mode: {}", policy.default_mode.as_str());
                println!("  Allowed apps: {:?}", policy.allowed_apps);
                println!("  Allowed domains: {:?}", policy.allowed_domains);
                println!(
                    "  Budgets: max_steps {}, max_duration_ms {}, max_cost_micros {} (cost/action {})",
                    policy.max_steps,
                    policy.max_duration_ms,
                    policy.max_cost_micros,
                    policy.cost_per_action_micros
                );
                println!("  Read-only (auto-run): screenshot, move, wait");
                println!(
                    "  Mutating (approval-gated): click, double_click, drag, scroll, keypress, type, takeover"
                );
                println!(
                    "  Sensitive markers (hard takeover): {}",
                    SENSITIVE_MARKERS.join(", ")
                );
                println!("  Unknown apps/domains are denied by default.");
                println!();
            }
            ExitCode::SUCCESS
        }
        ComputerUseCommand::DryRun { plan, json } => {
            // ADR-349: the plan beside a stated --root is
            // the root's plan; the cwd decoy used to be
            // simulated here and executed by the live twin.
            let plan = resolve_under_root(stated_root, plan);
            run_computer_use_dry_run(root, &plan, global_json || *json)
        }
        ComputerUseCommand::Live {
            plan,
            enable_live,
            allow_app,
            allow_domain,
            approver,
            stop_file,
            json,
        } => {
            let plan = resolve_under_root(stated_root, plan);
            let stop_file = stop_file
                .as_ref()
                .map(|p| resolve_under_root(stated_root, p));
            run_computer_use_live(
                root,
                &plan,
                *enable_live,
                allow_app,
                allow_domain,
                approver,
                stop_file.as_deref(),
                global_json || *json,
            )
        }
    }
}

/// ADR-475/ADR-476: judge a stated input file before any
/// read, at the one boundary the computer-use plan reader
/// (dry-run and live) and the diagram --check reader share.
/// Both handed the caller-named file straight to the reader:
/// a plan under a secret name, a symlink alias to one, or a
/// plan inside `.ai/` simulated (and on live, executed) as
/// an ordinary plan, and a secret or state diagram check
/// file answered drift with a regenerate remedy naming
/// `--out` at that same path, while blocks/patch (ADR-472),
/// sync (ADR-473), and agent inputs (ADR-474) already
/// refused those shapes as fix_arguments. The judgement
/// mirrors the agent stated-input boundary: the canonical
/// target judged root-relative inside the workspace, so an
/// innocent-named symlink alias to a secret or state file
/// refuses as the file it resolves to, and by its final
/// name outside it; a missing secret-looking path refuses
/// the same way, so the refusal is no existence oracle.
/// `None` means an ordinary input, which reads as before.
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

/// Read the stated plan through the shared boundary
/// (ADR-475): the secret/state judgement binds before any
/// read, so a refused plan is never opened and no driver is
/// constructed for it on either surface. The error carries
/// its exit code: 2 (fix_arguments) for a stated path the
/// caller can correct, 1 (inspect) for a read failure.
fn read_computer_use_plan(root: &Path, plan_path: &Path) -> Result<String, (u8, String)> {
    if let Some(error) = stated_input_file_error(root, plan_path, "plan file") {
        return Err((2, error));
    }
    // ADR-185: a plan is a small JSON document; refuse an
    // unbounded read (a multi-GB file used to be slurped
    // whole before parsing). ADR-214: growth-capped
    // regular-file read; the old metadata check followed
    // symlinks and a FIFO reported length 0, then the plain
    // read hung.
    const MAX_PLAN_BYTES: u64 = 1024 * 1024;
    va_core::router::read_operator_text(plan_path, MAX_PLAN_BYTES)
        .map_err(|e| (1, format!("Cannot read plan {}: {e}", plan_path.display())))
}

/// Live computer-use (ADR-200): explicit enable + allowlist or
/// refusal before any driver is constructed; the harness gate
/// then proves the focused window before injecting anything.
#[allow(clippy::too_many_arguments)]
fn run_computer_use_live(
    root: &Path,
    plan_path: &Path,
    enable_live: bool,
    allow_app: &[String],
    allow_domain: &[String],
    approver: &str,
    stop_file: Option<&Path>,
    json: bool,
) -> ExitCode {
    if !enable_live || allow_app.is_empty() {
        // ADR-352: a refusal under --json is the promised
        // error document, not prose on stderr.
        return refuse_fix_arguments(
            json,
            1,
            "Live computer-use is off by default. Re-run with --enable-live --allow-app <app> for this session only; use `computer-use dry-run` to simulate without touching the OS.",
        );
    }
    // ADR-350: a stated empty approver would write an
    // unnamed approver into the live audit log; refuse
    // before reading the plan or constructing any driver.
    if approver.trim().is_empty() {
        return refuse_fix_arguments(
            json,
            1,
            "--approver is empty; name who enabled live control for the audit log, or drop --approver for the cli default",
        );
    }
    if allow_app.iter().any(|a| a.trim().is_empty())
        || allow_domain.iter().any(|d| d.trim().is_empty())
    {
        // ADR-202: a blank entry is not an allowlist; refuse
        // before reading the plan or constructing any driver.
        return refuse_fix_arguments(
            json,
            1,
            "--allow-app/--allow-domain must not be blank; name each app/domain explicitly, or use `computer-use dry-run` to simulate without touching the OS.",
        );
    }
    let text = match read_computer_use_plan(root, plan_path) {
        Ok(t) => t,
        Err((code, error)) => {
            return refuse(json, code, &error);
        }
    };
    // Live plans state target + actions only; scale/bounds/policy
    // belong to dry-run simulation and would misstate what governs.
    if let Ok(value) = serde_json::from_str::<serde_json::Value>(&text) {
        if let Some(obj) = value.as_object() {
            for key in obj.keys() {
                if matches!(key.as_str(), "scale" | "bounds" | "policy") {
                    return refuse_fix_arguments(
                        json,
                        1,
                        &format!("Live plan field `{key}` is dry-run only; live coordinates are physical pixels validated against the real screen and the --allow-app flags govern"),
                    );
                }
            }
        }
    }
    let plan = match parse_cu_plan(&text) {
        Ok(p) => p,
        Err(e) => {
            return refuse_fix_arguments(json, 1, &e);
        }
    };
    let mut driver = match live_driver() {
        Ok(driver) => driver,
        Err(e) => {
            return refuse(json, 1, &e.to_string());
        }
    };
    let enable = LiveEnable {
        enabled: true,
        allowed_apps: allow_app.to_vec(),
        allowed_domains: allow_domain.to_vec(),
        approver: approver.to_string(),
        session_id: format!("cli-{}", std::process::id()),
        indicator_path: Some(root.join(".ai").join("computer_use_live.json")),
        stop_file: Some(
            stop_file
                .map(Path::to_path_buf)
                .unwrap_or_else(|| root.join(".ai").join("computer_use_stop")),
        ),
        audit_path: Some(root.join(".ai").join("computer_use_audit.jsonl")),
    };
    let aborted = std::sync::atomic::AtomicBool::new(false);
    let result = run_live_batch(&mut *driver, &enable, &plan.target, &plan.actions, &aborted);
    match result {
        Ok(report) => {
            if json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&serde_json::json!({
                        "verdict": report.verdict,
                        "reasons": report.reasons,
                        "executed": report.batch.executed,
                        "verified": report.batch.verified_count,
                        "audit_entries": report.batch.audit.len(),
                        "audit": serde_json::to_value(&report.batch.audit).unwrap_or_default(),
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
                    }))
                    .unwrap_or_default()
                );
            } else {
                println!("Computer Use LIVE (real OS input)");
                println!("  Verdict: {}", report.verdict);
                for reason in &report.reasons {
                    println!("  Reason: {reason}");
                }
                println!(
                    "  Focused: {} / {}",
                    report.actual_target.app_name, report.actual_target.window_title
                );
                println!(
                    "  Executed: {} (verified: {})",
                    report.batch.executed, report.batch.verified_count
                );
                if let Some(reason) = &report.batch.stopped_reason {
                    println!("  Stopped: {reason}");
                }
            }
            let stopped_early = matches!(
                report.batch.stopped_reason.as_deref(),
                Some(
                    "duration_limit" | "cost_limit" | "verification_failed" | "aborted" | "denied"
                )
            ) || report
                .batch
                .stopped_reason
                .as_deref()
                .is_some_and(|r| r.starts_with("driver_failed"));
            if report.verdict == "denied" || stopped_early {
                ExitCode::from(1)
            } else {
                ExitCode::SUCCESS
            }
        }
        Err(e) => refuse(json, 1, &e.to_string()),
    }
}

/// Parsed `computer-use dry-run` plan (see the subcommand help for the format).
struct CuPlan {
    target: TargetContext,
    actions: Vec<ComputerAction>,
    approved: bool,
    scale: ScreenshotScale,
    bounds: ScreenRect,
    policy: SafetyPolicy,
}

fn parse_cu_plan(text: &str) -> Result<CuPlan, String> {
    let value: serde_json::Value =
        serde_json::from_str(text).map_err(|e| format!("invalid plan JSON: {e}"))?;
    // ADR-253: a repeated approved/actions/policy field
    // last-wins parsed, so approval and the allowlist could
    // be swapped by a second copy of the field.
    if va_core::router_client::has_duplicate_keys(text) {
        return Err("invalid plan JSON: duplicate JSON key; send each field once".to_string());
    }
    let mut plan = CuPlan {
        target: TargetContext::default(),
        actions: Vec::new(),
        approved: false,
        scale: ScreenshotScale::uniform(1.0),
        bounds: ScreenRect {
            x: 0.0,
            y: 0.0,
            width: 1920.0,
            height: 1080.0,
        },
        policy: SafetyPolicy::default(),
    };
    if value.is_array() {
        plan.actions =
            parse_actions_value(&value).map_err(|e| format!("invalid action batch: {e}"))?;
        return Ok(plan);
    }
    // ADR-185: strict plan shape. An unknown top-level or policy key
    // is a typo that used to simulate with silent defaults (a
    // mistyped `approved`/`policy`/`target` changed the verdict
    // without a word); `approved` must be a boolean, not truthy.
    let obj = value
        .as_object()
        .ok_or_else(|| "plan must be an action array or a plan object".to_string())?;
    for key in obj.keys() {
        if !matches!(
            key.as_str(),
            "target" | "actions" | "approved" | "scale" | "bounds" | "policy"
        ) {
            return Err(format!("unknown plan field `{key}`"));
        }
    }
    let actions = value
        .get("actions")
        .cloned()
        .ok_or_else(|| "plan object requires an `actions` array".to_string())?;
    plan.actions =
        parse_actions_value(&actions).map_err(|e| format!("invalid action batch: {e}"))?;
    if let Some(target) = value.get("target") {
        plan.target = parse_target_value(target).map_err(|e| format!("invalid target: {e}"))?;
    }
    plan.approved = match value.get("approved") {
        None => false,
        Some(v) => v
            .as_bool()
            .ok_or_else(|| "`approved` must be a boolean".to_string())?,
    };
    if let Some(scale) = value.get("scale") {
        plan.scale =
            serde_json::from_value(scale.clone()).map_err(|e| format!("invalid scale: {e}"))?;
    }
    if let Some(bounds) = value.get("bounds") {
        plan.bounds =
            serde_json::from_value(bounds.clone()).map_err(|e| format!("invalid bounds: {e}"))?;
    }
    if let Some(overrides) = value.get("policy") {
        let overrides_obj = overrides
            .as_object()
            .ok_or_else(|| "`policy` must be an object".to_string())?;
        for key in overrides_obj.keys() {
            if !matches!(
                key.as_str(),
                "allowed_apps" | "allowed_domains" | "app_modes"
            ) {
                return Err(format!("unknown policy field `{key}`"));
            }
        }
        if let Some(apps) = overrides.get("allowed_apps") {
            plan.policy.allowed_apps = serde_json::from_value(apps.clone())
                .map_err(|e| format!("invalid allowed_apps: {e}"))?;
        }
        if let Some(domains) = overrides.get("allowed_domains") {
            plan.policy.allowed_domains = serde_json::from_value(domains.clone())
                .map_err(|e| format!("invalid allowed_domains: {e}"))?;
        }
        if let Some(modes) = overrides.get("app_modes") {
            let modes: std::collections::BTreeMap<String, AppApprovalMode> =
                serde_json::from_value(modes.clone())
                    .map_err(|e| format!("invalid app_modes: {e}"))?;
            plan.policy.app_modes = modes;
        }
    }
    Ok(plan)
}

fn run_computer_use_dry_run(root: &Path, plan_path: &Path, json: bool) -> ExitCode {
    let text = match read_computer_use_plan(root, plan_path) {
        Ok(t) => t,
        Err((code, error)) => {
            return refuse(json, code, &error);
        }
    };
    let plan = match parse_cu_plan(&text) {
        Ok(p) => p,
        Err(e) => {
            return refuse_fix_arguments(json, 1, &e);
        }
    };
    let preflight = plan.policy.preflight(&plan.actions, &plan.target);
    let aborted = std::sync::atomic::AtomicBool::new(false);
    let mut driver = DryRunDriver::new(plan.target.clone());
    let result = ComputerUseRunner::new().run_batch(
        &mut driver,
        &plan.policy,
        &plan.actions,
        &plan.target,
        plan.approved,
        Some("cli"),
        &aborted,
        &plan.scale,
        &plan.bounds,
    );
    let (verdict, executed, verified, audit_entries, stopped_reason, in_takeover, error) =
        match &result {
            Ok(report) => {
                let verdict = match report.stopped_reason.as_deref() {
                    Some("takeover_required") => PolicyDecision::RequireTakeover.as_str(),
                    Some("needs_approval") => PolicyDecision::NeedsApproval.as_str(),
                    _ => PolicyDecision::Allowed.as_str(),
                };
                (
                    verdict,
                    report.executed,
                    report.verified_count,
                    report.audit.len(),
                    report.stopped_reason.clone(),
                    report.in_takeover,
                    None,
                )
            }
            Err(e) => (
                PolicyDecision::Denied.as_str(),
                0,
                0,
                0,
                None,
                false,
                Some(e.to_string()),
            ),
        };
    let mut reasons = preflight.reasons.clone();
    if plan.approved {
        // The preflight needs-approval reason is answered by the
        // approval; reporting it beside an executed batch is stale.
        reasons.retain(|r| !r.contains("require approval"));
    }
    if let Some(e) = &error {
        if !reasons.contains(e) {
            reasons.push(e.clone());
        }
    }
    if json {
        println!(
            "{}",
            serde_json::to_string_pretty(&serde_json::json!({
                "verdict": verdict,
                "reasons": reasons,
                "executed": executed,
                "verified": verified,
                "audit_entries": audit_entries,
                "audit": match &result {
                    Ok(report) => serde_json::to_value(&report.audit).unwrap_or_default(),
                    Err(_) => serde_json::json!([]),
                },
                "stopped_reason": stopped_reason,
                "in_takeover": in_takeover,
                "mutating_count": preflight.mutating_count,
                "readonly_count": preflight.readonly_count,
                "dry_run": true
            }))
            .unwrap_or_default()
        );
    } else {
        println!("Computer Use dry-run (no OS actions taken)");
        println!("  Verdict: {verdict}");
        for reason in &reasons {
            println!("  Reason: {reason}");
        }
        println!("  Executed: {executed} (verified: {verified})");
        println!("  Audit entries: {audit_entries}");
        if let Some(reason) = &stopped_reason {
            println!("  Stopped: {reason}");
        }
    }
    // ADR-185: a batch that stopped early (budget, driver,
    // verification, abort) is not a success exit even though the
    // policy verdict was allowed; needs_approval/takeover_required
    // are verdicts, not failures, and keep exit 0.
    let stopped_early = matches!(
        stopped_reason.as_deref(),
        Some("duration_limit" | "cost_limit" | "verification_failed" | "aborted")
    ) || stopped_reason
        .as_deref()
        .is_some_and(|r| r.starts_with("driver_failed"));
    if verdict == PolicyDecision::Denied.as_str() || stopped_early {
        ExitCode::from(1)
    } else {
        ExitCode::SUCCESS
    }
}

fn run_harness(root: &Path, command: &HarnessCommand, global_json: bool) -> ExitCode {
    match command {
        HarnessCommand::Inspect { task, json } => {
            // ADR-396: the audit surface refuses lessons it
            // cannot read whole, like the overlay refusal
            // below; the lenient prompt-history load reported
            // zero or partial lessons beside a pristine base.
            let experience = match va_harness::experience::ExperienceStore::load_checked(root) {
                Ok(experience) => experience,
                Err(e) => return refuse(global_json || *json, 1, &e),
            };
            let layers = match task {
                Some(t) => match va_harness::components::HarnessLayers::load_with_overlays(root, t)
                {
                    Ok(layers) => layers,
                    Err(e) => {
                        // Never report a pristine base when the
                        // stored overlay refused to load.
                        return refuse(global_json || *json, 1, &e.to_string());
                    }
                },
                None => {
                    // ADR-414: the base audit refuses a stated
                    // root overlay too, never pristine over
                    // custom rules no task load would bind.
                    if let Err(e) =
                        va_harness::components::HarnessLayers::refuse_misplaced_root_overlays(root)
                    {
                        return refuse(global_json || *json, 1, &e);
                    }
                    va_harness::components::HarnessLayers::base()
                }
            };
            if global_json || *json {
                let surfaces: Vec<_> = layers
                    .surfaces()
                    .iter()
                    .map(|s| serde_json::json!({ "id": s.id, "content": s.content }))
                    .collect();
                let lessons: Vec<_> = experience
                    .entries()
                    .iter()
                    .map(|e| {
                        serde_json::json!({
                            "date": e.date, "language": e.language,
                            "domain": e.domain, "lesson": e.lesson
                        })
                    })
                    .collect();
                println!(
                    "{}",
                    serde_json::to_string_pretty(&serde_json::json!({
                        "surfaces": surfaces,
                        "lessons": lessons,
                        "pristine": layers.is_pristine()
                    }))
                    .unwrap_or_default()
                );
            } else {
                let p = Palette::detect();
                println!("\n {}🧩 HARNESS² COMPONENTS{}", p.bold, p.reset);
                for s in layers.surfaces() {
                    println!(
                        "  {}[{}]{} {}",
                        p.yellow,
                        s.id,
                        p.reset,
                        s.content.lines().next().unwrap_or("")
                    );
                }
                println!(
                    "  {}Pristine base:{} {}",
                    p.dim,
                    p.reset,
                    layers.is_pristine()
                );
                println!(
                    "  {}Durable lessons:{} {}",
                    p.dim,
                    p.reset,
                    experience.entries().len()
                );
                println!();
            }
            ExitCode::SUCCESS
        }
    }
}

fn run_recursive(root: &Path, k: usize, language: LanguageLens) {
    let mut session = load_ai_session(root);
    let mut verifier = va_harness::recursive::SandboxJudgeVerifier::new(root);
    let recursive = va_harness::recursive::RecursiveLoop::new(
        root,
        va_harness::recursive::RecursiveConfig { k },
    );
    let command = language.verification_command(root);
    let outcome = recursive.execute_step(&mut session, &mut verifier, &command, &[], None);
    persist_session(root, &session);
    let p = Palette::detect();
    println!(
        "{}🔁 recursive k={k} fast_path={} probes={} winner={:?}{}",
        p.yellow, outcome.fast_path, outcome.probes, outcome.winner, p.reset
    );
}

fn run_session(root: &Path, command: &SessionCommand, global_json: bool) -> ExitCode {
    let effective_json = global_json
        || match command {
            SessionCommand::Status { json }
            | SessionCommand::Fork { json, .. }
            | SessionCommand::Rollback { json, .. }
            | SessionCommand::Compact { json, .. } => *json,
        };
    // ADR-350: a stated empty record value refuses naming
    // the flag, before the trajectory is even loaded; the
    // harness guards the same boundary for the MCP surface.
    match command {
        SessionCommand::Fork { reason, .. }
            if reason.as_deref().is_some_and(|r| r.trim().is_empty()) =>
        {
            return refuse(
                effective_json,
                2,
                "--reason is empty; state why the branch forks, or drop --reason for the default",
            );
        }
        SessionCommand::Compact { summary, .. } if summary.trim().is_empty() => {
            return refuse(
                effective_json,
                2,
                "--summary is empty; compaction replaces the range with this text, pass a non-empty summary",
            );
        }
        _ => {}
    }
    let mut session = match load_ai_session_checked(root) {
        Ok(session) => session,
        Err(e) => return refuse(effective_json, 1, &e),
    };

    match command {
        SessionCommand::Status { json: _ } => {
            let path = session.current_path().unwrap_or_default();
            let labels = session.kind_labels();
            let cost = session.total_cost_micros();
            let latency = session.total_latency_ms();

            if effective_json {
                let status_val = serde_json::json!({
                    "len": session.len(),
                    "head": session.head(),
                    "current_path": path,
                    "labels": labels,
                    "total_cost_micros": cost,
                    "total_latency_ms": latency
                });
                println!(
                    "{}",
                    serde_json::to_string_pretty(&status_val).unwrap_or_default()
                );
            } else {
                let p = Palette::detect();
                println!();
                println!(" {}📈 SESSION DAG STATUS{}", p.bold, p.reset);
                println!(
                    "   {}Nodes:{}        {} committed",
                    p.dim,
                    p.reset,
                    session.len()
                );
                println!("   {}Head:{}         {:?}", p.dim, p.reset, session.head());
                println!("   {}Branch Path:{}  {:?}", p.dim, p.reset, path);
                println!(
                    "   {}Total Spend:{}  {} micros (${:.6})",
                    p.green,
                    p.reset,
                    cost,
                    cost as f64 / 1_000_000.0
                );
                println!("   {}Total Latency:{} {} ms", p.dim, p.reset, latency);
                println!();
            }
            ExitCode::SUCCESS
        }
        SessionCommand::Fork {
            node_id,
            reason,
            json: _,
        } => {
            let r = reason.as_deref().unwrap_or("cli fork");
            match session.fork(*node_id, r) {
                Ok(new_id) => {
                    let jsonl = session.to_jsonl();
                    if let Err(e) = va_core::router::write_ai_text(
                        root,
                        "session.jsonl",
                        &jsonl,
                        va_core::router::AI_SESSION_MAX_BYTES,
                    ) {
                        return refuse(effective_json, 1, &format!("fork not persisted: {e}"));
                    }
                    if effective_json {
                        println!(
                            "{}",
                            serde_json::json!({
                                "status": "forked",
                                "node_id": node_id,
                                "new_head": new_id
                            })
                        );
                    } else {
                        println!("✅ Forked at node {node_id} -> new head is {new_id}");
                    }
                    ExitCode::SUCCESS
                }
                Err(e) => refuse(effective_json, 1, &format!("fork error: {e}")),
            }
        }
        SessionCommand::Rollback {
            to_verified,
            to,
            json: _,
        } => {
            if *to_verified && to.is_some() {
                return refuse(
                    effective_json,
                    2,
                    "specify either --to-verified or --to <node_id>, not both",
                );
            }
            let outcome = if *to_verified {
                // ADR-383: an empty session has no verified node
                // and no root to rewind to; mapping None to node
                // 0 reported a rollback to a node that does not
                // exist and planted an empty session.jsonl.
                match session.rollback_to_last_verified() {
                    Ok(Some(head)) => Ok(head),
                    Ok(None) => {
                        return refuse(
                            effective_json,
                            1,
                            "the session is empty; there is no verified node to roll back to, run a task first",
                        )
                    }
                    Err(e) => Err(e),
                }
            } else if let Some(target) = to {
                session.rollback(*target).map(|_| *target)
            } else {
                return refuse(
                    effective_json,
                    2,
                    "must specify either --to-verified or --to <node_id>",
                );
            };

            match outcome {
                Ok(new_head) => {
                    let jsonl = session.to_jsonl();
                    if let Err(e) = va_core::router::write_ai_text(
                        root,
                        "session.jsonl",
                        &jsonl,
                        va_core::router::AI_SESSION_MAX_BYTES,
                    ) {
                        return refuse(effective_json, 1, &format!("rollback not persisted: {e}"));
                    }
                    if effective_json {
                        println!(
                            "{}",
                            serde_json::json!({
                                "status": "rolled_back",
                                "new_head": new_head
                            })
                        );
                    } else {
                        println!("✅ Rolled back -> head is now node {new_head}");
                    }
                    ExitCode::SUCCESS
                }
                Err(e) => refuse(effective_json, 1, &format!("rollback error: {e}")),
            }
        }
        SessionCommand::Compact {
            from,
            to,
            summary,
            json: _,
        } => {
            let mut surface = match session.context_surface() {
                Ok(s) => s,
                Err(e) => return refuse(effective_json, 1, &format!("context surface error: {e}")),
            };

            match surface.compact_range(*from, *to, summary) {
                Ok(()) => {
                    session.push(NodeKind::Compacted {
                        start: *from,
                        end: *to,
                        summary: summary.clone(),
                    });
                    if let Err(e) = session.commit() {
                        return refuse(
                            effective_json,
                            1,
                            &format!("compaction not committed: {e}"),
                        );
                    }
                    let jsonl = session.to_jsonl();
                    if let Err(e) = va_core::router::write_ai_text(
                        root,
                        "session.jsonl",
                        &jsonl,
                        va_core::router::AI_SESSION_MAX_BYTES,
                    ) {
                        return refuse(
                            effective_json,
                            1,
                            &format!("compaction not persisted: {e}"),
                        );
                    }

                    if effective_json {
                        println!(
                            "{}",
                            serde_json::json!({
                                "status": "compacted",
                                "from": from,
                                "to": to,
                                "surface_len": surface.len()
                            })
                        );
                    } else {
                        println!(
                            "✅ Compacted nodes {from}..{to} on context surface ({} items remain)",
                            surface.len()
                        );
                    }
                    ExitCode::SUCCESS
                }
                Err(e) => refuse(effective_json, 1, &format!("compaction error: {e}")),
            }
        }
    }
}

#[cfg(test)]
mod cu_plan_tests {
    use super::parse_cu_plan;

    #[test]
    fn duplicate_keys_in_cu_plan_fail_closed() {
        // ADR-253: the plan object parsed into a free-form
        // value, so a repeated field last-wins: approval,
        // the action batch, and the policy allowlist could
        // each be swapped by a second copy.
        for dup in [
            r#"{"actions":[],"approved":false,"approved":true}"#,
            r#"{"actions":[],"actions":[],"approved":true}"#,
            r#"{"actions":[],"policy":{"allowed_apps":["safe"],"allowed_apps":["evil"]}}"#,
            r#"{"actions":[],"policy":{"app_modes":{"safe":"auto"},"app_modes":{"safe":"auto"}}}"#,
            r#"[{"type":"wait","ms":1,"ms":2}]"#,
        ] {
            let err = match parse_cu_plan(dup) {
                Ok(_) => panic!("duplicate plan parsed: {dup}"),
                Err(e) => e,
            };
            assert!(err.contains("duplicate"), "{err}");
        }
        let ok = parse_cu_plan(r#"{"actions":[],"approved":false}"#).unwrap();
        assert!(!ok.approved);
    }
}

#[cfg(test)]
mod stdin_line_tests {
    use super::read_bounded_line;
    use std::io::Cursor;

    #[test]
    fn bounded_line_reads_lines_eof_and_crlf() {
        let mut input = Cursor::new(b"hello\r\nworld\nlast".to_vec());
        assert_eq!(
            read_bounded_line(&mut input, 64).unwrap(),
            Some("hello".to_string())
        );
        assert_eq!(
            read_bounded_line(&mut input, 64).unwrap(),
            Some("world".to_string())
        );
        assert_eq!(
            read_bounded_line(&mut input, 64).unwrap(),
            Some("last".to_string())
        );
        assert_eq!(read_bounded_line(&mut input, 64).unwrap(), None);
    }

    #[test]
    fn bounded_line_refuses_over_cap_and_drains_to_next_line() {
        // The refused line's tail must not be read as the next
        // prompt's answer.
        let mut input = Cursor::new(format!("{}\n5\n", "x".repeat(10_000)).into_bytes());
        let err = read_bounded_line(&mut input, 64).unwrap_err();
        assert!(err.contains("64-byte cap"), "{err}");
        assert_eq!(
            read_bounded_line(&mut input, 64).unwrap(),
            Some("5".to_string())
        );
        // Over-cap at EOF (no newline ever) refuses too, and
        // invalid UTF-8 never reaches a prompt as lossy text.
        let mut input = Cursor::new("y".repeat(10_000).into_bytes());
        assert!(read_bounded_line(&mut input, 64).is_err());
        let mut input = Cursor::new(vec![0xff, 0xfe, b'\n']);
        let err = read_bounded_line(&mut input, 64).unwrap_err();
        assert!(err.contains("UTF-8"), "{err}");
    }
}
