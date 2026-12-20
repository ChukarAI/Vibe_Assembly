//! `vibe-assembly-agent`: the agent version of Vibe Assembly (ADR-024).
//!
//! No arguments starts the MCP server on stdio — the way MCP clients
//! launch it. Every subcommand is the agent surface: `roles`, `models`,
//! `recommend`, `run`, `status`, `logs`, `resume`, `cancel`, `doctor`,
//! plus `init` and `up` for provisioning. The human CLI delegates its
//! `agent` group and its `mcp` subcommand here, so the two binaries
//! cannot drift.

use std::path::PathBuf;
use std::process::ExitCode;

use clap::{Parser, Subcommand};
use va_agent::commands::{
    agent_command_requires_workspace, no_workspace_refusal, run_agent, run_init, run_up,
    AgentCommand, Style,
};
use va_agent::mcp::run_mcp_server;
use va_core::state::Workspace;

#[derive(Parser)]
#[command(
    name = "vibe-assembly-agent",
    version,
    about = "Vibe Assembly agent version — MCP server and agent commands for external agents"
)]
struct Cli {
    /// Workspace root (defaults to searching upward from the current directory)
    #[arg(long, global = true)]
    root: Option<PathBuf>,

    #[command(subcommand)]
    command: Option<Command>,
}

#[derive(Subcommand)]
enum Command {
    /// Agent surface: roles, models, recommend, run, status, logs,
    /// resume, cancel, doctor
    #[command(flatten)]
    Agent(AgentCommand),
    /// Create a new Vibe Assembly workspace, or initialise the
    /// current directory in place with `init .`
    Init {
        /// Directory name for the new project, or `.` to initialise
        /// the current directory in place (refuses if .ai/ exists)
        name: String,
        /// Standard project template to apply
        #[arg(short, long)]
        template: Option<String>,
        /// Directory holding templates (defaults to ./templates)
        #[arg(long)]
        templates_dir: Option<PathBuf>,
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
    /// Start the Model Context Protocol (MCP) server over stdio
    Mcp,
}

fn main() -> ExitCode {
    // Same reason as the human CLI (see va_core::process::MAIN_STACK_SIZE):
    // the agent command tree's derive-generated builder needs ~0.8 MiB of
    // stack at parse time in debug builds, one more wave of agent commands
    // away from the 1 MiB main-thread stack Windows gives a process.
    // Everything below runs on a worker thread with an explicit 8 MiB stack.
    va_core::process::run_with_large_stack(real_main)
}

fn real_main() -> ExitCode {
    let cli = Cli::parse();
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
            let root = Workspace::discover(&start);
            if let Err(e) = run_mcp_server(root.as_deref()) {
                eprintln!("❌ MCP server error: {e}");
                return ExitCode::from(1);
            }
            ExitCode::SUCCESS
        }
        Some(Command::Init {
            name,
            template,
            templates_dir,
        }) => {
            let target = start.join(name);
            run_init(
                &target,
                name,
                template.as_deref(),
                templates_dir.as_deref(),
                "vibe-assembly-agent doctor --json",
            )
        }
        Some(Command::Up { profile, json }) => {
            let root = Workspace::discover(&start).unwrap_or(start);
            run_up(&root, profile.as_deref(), *json, &style)
        }
        Some(Command::Mcp) => {
            let root = Workspace::discover(&start);
            if let Err(e) = run_mcp_server(root.as_deref()) {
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
                Some(root) => run_agent(&root, action, &style),
                None if agent_command_requires_workspace(action) => {
                    no_workspace_refusal(&start, action)
                }
                None => run_agent(&start, action, &style),
            }
        }
    }
}
