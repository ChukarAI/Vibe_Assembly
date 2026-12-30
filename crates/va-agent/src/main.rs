//! `vibe-assembly-agent`: the agent version of Vibe Assembly (ADR-024).
//!
//! No arguments starts the MCP server on stdio — the way MCP clients
//! launch it. Every subcommand is the agent surface: `roles`, `models`,
//! `recommend`, `run`, `status`, `logs`, `resume`, `cancel`, `steer`, `doctor`,
//! plus `init` and `up` for provisioning. The human CLI delegates its
//! `agent` group and its `mcp` subcommand here, so the two binaries
//! cannot drift.

use std::path::PathBuf;
use std::process::ExitCode;

use clap::{Parser, Subcommand};
use va_agent::commands::{
    agent_command_json, agent_command_requires_workspace, agent_refuse_arguments,
    no_workspace_refusal, run_agent, run_init, run_up, AgentCommand, Style,
};
use va_agent::mcp::run_mcp_server;
use va_core::state::Workspace;

// ADR-227: fail-closed diagnostics, as in va-cli.
use va_core::va_eprintln as eprintln;

#[derive(Parser)]
#[command(
    name = "vibe-assembly-agent",
    version,
    about = "Vibe Assembly agent version: MCP server and agent commands for external agents (no arguments starts the MCP server on piped stdio; in a terminal it refuses by name instead of waiting silently)"
)]
struct Cli {
    /// Workspace root (defaults to searching upward from the current directory)
    // ADR-461: a root stated in two placements refuses
    // instead of silently keeping the last; clap globals
    // otherwise override across levels.
    #[arg(long, global = true)]
    root: Option<PathBuf>,

    /// Emit machine-readable JSON (binds beside --help/--version;
    /// for a subcommand state it after the subcommand, e.g. `roles --json`)
    #[arg(long)]
    json: bool,

    #[command(subcommand)]
    command: Option<Command>,
}

#[derive(Subcommand)]
enum Command {
    /// Agent surface: roles, models, recommend, run, status, logs,
    /// resume, cancel, steer, doctor
    #[command(flatten)]
    Agent(AgentCommand),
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
    /// Ensure Vibe Router and workspace readiness and report authentication status
    Up {
        /// Override hardware profile (auto|vps|portable|workstation)
        #[arg(long)]
        profile: Option<String>,
        /// Emit machine-readable JSON
        #[arg(long)]
        json: bool,
    },
    /// Start the Model Context Protocol (MCP) server over piped stdio (a terminal stdin refuses by name instead of waiting silently)
    Mcp,
}

fn main() -> ExitCode {
    // Same reason as the human CLI (see va_core::process::MAIN_STACK_SIZE):
    // the agent command tree's derive-generated builder needs ~0.8 MiB of
    // stack at parse time in debug builds, one more wave of agent commands
    // away from the 1 MiB main-thread stack Windows gives a process.
    // Everything below runs on a worker thread with an explicit 8 MiB stack.
    va_core::process::exit_code_after_stderr_failure(va_core::process::run_with_large_stack(
        real_main,
    ))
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
                if let Some(message) = va_core::process::cross_surface_refusal(&argv, true) {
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
                    va_core::process::leaf_json_refusal(&argv, true, &rendered.to_string())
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

fn real_main() -> ExitCode {
    let cli = parse_cli();
    // ADR-456: the top-level --json binds beside a display
    // (--json --help, --json --version, --json help roles
    // answer their documents in parse_cli, in either order,
    // as on the human CLI). Beside a real subcommand, or
    // stated alone, it would drop silently while the command
    // ran in prose (or, alone, while the MCP server started),
    // so it refuses by name at exit 2 stating where --json
    // binds, and executes nothing.
    if cli.json {
        let message = match &cli.command {
            None => {
                "error: --json stated alone binds nothing: state it beside --help or --version for a display document, or put --json after the subcommand, e.g. `roles --json`; nothing was executed"
            }
            Some(Command::Mcp) => {
                "error: mcp speaks JSON-RPC on stdio and takes no --json flag; drop --json; nothing was executed"
            }
            Some(_) => {
                "error: --json before the subcommand would not bind: put --json after the subcommand, e.g. `roles --json`, `up --json`, or `init <name> --json`; nothing was executed"
            }
        };
        let doc = va_core::process::usage_error_json(message);
        va_core::process::print_stdout(format_args!("{doc}"), true);
        return ExitCode::from(2);
    }
    // ADR-346: a stated --root binds or refuses, as in the
    // human CLI. Init creates under its stated parent and is
    // exempt; every other command, the bare MCP server
    // included, refuses a root that is not an existing
    // directory instead of reporting the empty defaults a
    // typo'd path used to produce at exit 0.
    if let Some(root) = &cli.root {
        if !matches!(&cli.command, Some(Command::Init { .. })) {
            if let Some(message) = va_core::state::explicit_root_error(root) {
                let json = match &cli.command {
                    Some(Command::Agent(action)) => agent_command_json(action),
                    Some(Command::Up { json, .. }) => *json,
                    _ => false,
                };
                // ADR-454: a stated --root the caller can
                // correct names fix_arguments, as the human
                // CLI twin does; the plain agent_error
                // boundary said inspect for this pre-dispatch
                // refusal after ADR-452 fixed the dispatch
                // ones.
                return agent_refuse_arguments(&message, json);
            }
        }
    }
    let start = cli
        .root
        .clone()
        .or_else(|| std::env::current_dir().ok())
        .unwrap_or_else(|| PathBuf::from("."));
    let style = Style::plain();

    match &cli.command {
        None => {
            // No arguments: the MCP server on stdio, the way MCP clients
            // launch the agent version.
            if let Err(e) = run_mcp_server(&start) {
                eprintln!("❌ MCP server error: {e}");
                return ExitCode::from(1);
            }
            ExitCode::SUCCESS
        }
        Some(Command::Init {
            name,
            template,
            templates_dir,
            json,
        }) => {
            let target = start.join(name);
            // ADR-349: a relative --templates-dir beside a
            // stated --root resolves under that parent.
            let templates_dir = templates_dir
                .as_ref()
                .map(|dir| va_core::state::resolve_under_stated_root(cli.root.as_deref(), dir));
            run_init(
                &target,
                name,
                template.as_deref(),
                templates_dir.as_deref(),
                "vibe-assembly-agent doctor --json",
                *json,
            )
        }
        Some(Command::Up { profile, json }) => {
            let root = Workspace::discover(&start).unwrap_or(start);
            run_up(&root, profile.as_deref(), *json, &style)
        }
        Some(Command::Mcp) => {
            if let Err(e) = run_mcp_server(&start) {
                eprintln!("❌ MCP server error: {e}");
                return ExitCode::from(1);
            }
            ExitCode::SUCCESS
        }
        Some(Command::Agent(action)) => {
            // ADR-163: a workspace-bound command outside a workspace
            // refuses instead of silently creating `.ai/` here.
            // Discovery commands (doctor, models, ...) still run.
            match Workspace::discover(&start) {
                Some(root) => run_agent(&root, cli.root.as_deref(), action, &style),
                None if agent_command_requires_workspace(action) => {
                    no_workspace_refusal(&start, action)
                }
                None => run_agent(&start, cli.root.as_deref(), action, &style),
            }
        }
    }
}
