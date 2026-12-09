//! Agent run events: the incremental JSONL stream a run emits (ADR-024).
//!
//! One event is one JSON object on one line:
//! `{"run_id": "...", "step": 3, "at_ms": 1234, "type": "step_finished", ...}`
//! `at_ms` is milliseconds since the run started; `step` is the engine
//! step the event belongs to (0 for run-level events). The CLI prints
//! these live with `agent run --stream-jsonl`; the MCP run tool can emit
//! them as `notifications/message` while the run executes; every event is
//! also appended to the run's `.ai/agent_runs/<id>.events.jsonl` log, so
//! `agent logs <id>` can replay them after the fact.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::session::Session;

/// One event in a run's stream.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AgentEvent {
    pub run_id: String,
    pub step: u32,
    pub at_ms: u64,
    #[serde(flatten)]
    pub kind: AgentEventKind,
}

impl AgentEvent {
    pub fn new(run_id: impl Into<String>, step: u32, at_ms: u64, kind: AgentEventKind) -> Self {
        Self {
            run_id: run_id.into(),
            step,
            at_ms,
            kind,
        }
    }

    /// The event as one JSONL line (no trailing newline).
    pub fn to_json_line(&self) -> String {
        serde_json::to_string(self).unwrap_or_default()
    }
}

/// The payload of one event. `type` is the discriminant, serialized
/// snake_case alongside the event envelope.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum AgentEventKind {
    RunStarted {
        task: String,
        mode: String,
        models: BTreeMap<String, String>,
        max_steps: u32,
        max_cost_micros: u64,
        run_timeout_ms: u64,
    },
    RunResumed {
        from_step: u32,
        reason: String,
    },
    CostEstimate {
        estimated_cost_micros: Option<u64>,
        basis: String,
    },
    StepStarted {
        action: String,
        role: Option<String>,
    },
    StepFinished {
        action: String,
        verified: bool,
        judge: Option<String>,
    },
    PatchApplied {
        path: String,
        bytes_before: usize,
        bytes_after: usize,
    },
    Verification {
        command: String,
        passed: bool,
    },
    Completion {
        role: String,
        model: String,
        cost_micros: u64,
        total_cost_micros: u64,
        role_total_cost_micros: u64,
    },
    /// A role's primary model failed with a rate-limit / unreachable /
    /// 5xx-class error and the run switched to the next model in the
    /// role's fallback chain. The run continues with the new model for
    /// the rest of the run (sticky per role); the chain is exhausted only
    /// when no candidate is left, which fails the run.
    FallbackUsed {
        role: String,
        failed_model: String,
        reason: String,
        next_model: String,
    },
    CostExceeded {
        role: Option<String>,
        spent_micros: u64,
        cap_micros: u64,
        scope: String,
    },
    ScopeDenied {
        role: String,
        tool: String,
        reason: String,
    },
    CancelRequested,
    Checkpoint {
        session_head: Option<u64>,
    },
    RunFinished {
        status: String,
        steps: u32,
        patches: u32,
        verifications: u32,
        cost_micros: u64,
        duration_ms: u64,
        files_touched: Vec<String>,
        error: Option<String>,
        error_kind: Option<String>,
    },
    RunCancelled {
        steps: u32,
        cost_micros: u64,
        duration_ms: u64,
    },
}

/// A run-event sink: called with each event and the session as it stands,
/// so the sink can persist a checkpoint from the live trajectory. The run
/// layer's sink persists checkpoints and forwards to the caller's sink
/// (stdout JSONL for the CLI, MCP notifications for the server).
pub type EventSink = Box<dyn FnMut(&AgentEvent, &Session)>;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn event_serializes_as_one_flat_json_object() {
        let event = AgentEvent::new(
            "run-abc",
            2,
            150,
            AgentEventKind::StepFinished {
                action: "patch lib.rs".to_string(),
                verified: true,
                judge: None,
            },
        );
        let line = event.to_json_line();
        assert!(!line.contains('\n'));
        let v: serde_json::Value = serde_json::from_str(&line).unwrap();
        assert_eq!(v["run_id"], "run-abc");
        assert_eq!(v["step"], 2);
        assert_eq!(v["at_ms"], 150);
        assert_eq!(v["type"], "step_finished");
        assert_eq!(v["action"], "patch lib.rs");
        assert_eq!(v["verified"], true);
    }
}
