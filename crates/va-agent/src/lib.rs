//! The agent version of Vibe Assembly (ADR-024): the whole surface an
//! external agent needs, and nothing it does not.
//!
//! One binary, `vibe-assembly-agent`: no arguments starts the MCP server
//! on stdio (the way MCP clients launch it); the subcommands (`roles`,
//! `run`, `status`, `logs`, `resume`, `cancel`, `steer`, `doctor`, `recommend`,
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

/// Shared by the test modules that run real agent tasks: tests share
/// one process and one environment, and a run raises
/// `VIBE_ASSEMBLY_DEPTH` while it executes, so every test that runs a
/// task takes this lock for its whole duration — otherwise a mock run
/// executing while another run holds the raised depth would be refused
/// spuriously as "nested". (Same guard as va-harness's `ENV_GUARD`,
/// which is crate-private there.)
#[cfg(test)]
pub(crate) static TEST_RUN_GUARD: std::sync::Mutex<()> = std::sync::Mutex::new(());

pub use commands::{run_agent, AgentCommand, Style};
pub use doctor::{
    apply_local_offer_action, run_doctor_checks, run_doctor_probe, validate_probe_timeout_ms,
    DoctorCheck, DoctorProbe, LocalDoctorState, LocalOfferAction, ProbeModelResult, RoleProbe,
    PROBE_DEFAULT_TIMEOUT_MS, PROBE_MAX_TIMEOUT_MS, PROBE_MIN_TIMEOUT_MS,
};
pub use mcp::{handle_mcp_request, run_mcp_server};
