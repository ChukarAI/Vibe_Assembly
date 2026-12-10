//! The agent version of Vibe Assembly (ADR-024): the whole surface an
//! external agent needs, and nothing it does not.
//!
//! One binary, `vibe-assembly-agent`: no arguments starts the MCP server
//! on stdio (the way MCP clients launch it); the subcommands (`roles`,
//! `run`, `status`, `logs`, `resume`, `cancel`, `doctor`, `recommend`,
//! `models`, `init`, `up`, `mcp`) are the same surface over the CLI.
//! The human CLI (`va-cli`) delegates its `agent` group and its `mcp`
//! subcommand here, so the two binaries cannot drift.
//!
//! Everything in this crate reuses `va-core` and `va-harness` — no
//! engine or planner code is duplicated.

// The `tools/list` schema in `mcp.rs` is one large `json!` literal;
// serde_json's macro recursion limit (128) is too small for it since
// the max_tokens properties (ADR-027) joined the schemas.
#![recursion_limit = "256"]

pub mod commands;
pub mod doctor;
pub mod mcp;

pub use commands::{run_agent, AgentCommand, Style};
pub use doctor::{run_doctor_checks, DoctorCheck};
pub use mcp::{handle_mcp_request, run_mcp_server};
