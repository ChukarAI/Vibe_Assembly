//! Core state engine, parser, router client, and allocator for Vibe Assembly.
//! Pure Rust library with zero Node.js/npm dependencies.

pub mod agent_errors;
pub mod agent_roles;
pub mod allocator;
pub mod bootstrap;
pub mod knowledge;
pub mod local_node;
pub mod lock;
pub mod model_profile;
pub mod model_recommend;
pub mod modes;
pub mod parser;
pub mod process;
pub mod prompts;
pub mod router;
pub mod router_client;
pub mod runtime;
pub mod sandbox;
pub mod state;
pub mod winhttp;
pub mod wire_contract;

// Re-export common types
pub use agent_roles::{
    check_depth, current_depth, is_free_model, load_agent_roles, local_role_targets,
    parse_agent_roles, save_agent_roles, serialize_agent_roles, to_json, validate_against_router,
    validate_local_targets, AgentLimits, AgentRoles, LocalValidation, RoleModel, RoleValidation,
    AGENT_DEPTH_ENV, AGENT_ROLES_FILE, AGENT_ROLES_VERSION, DEFAULT_MAX_DEPTH, DEFAULT_MAX_STEPS,
    DEFAULT_RUN_TIMEOUT_MS,
};
pub use allocator::{allocate, classify_model, load_knowledge, AllocationResult, ModelKnowledge};
pub use bootstrap::{
    init_workspace, reset_template_state, reset_template_state_guarded, TemplateInfo,
};
pub use knowledge::{auto_combo, score_model, Assignment, Fitness, Role as ModelRole};
pub use local_node::{
    accepted_local_node, clear_local_offer, discover_lan_workers, is_local_model, load_local_offer,
    local_health_label, local_model_id, local_model_tier, local_offer_decision, local_offer_target,
    local_tier_statement, probe_vibe_local, save_local_offer, LocalNodeStatus, LocalOfferDecision,
    LocalOfferRecord, LocalOfferState, LOCAL_MODEL_PREFIX, LOCAL_OFFER_FILE,
};
pub use lock::{
    acquire_task_lock, check_task_lock, lock_path, LockInfo, LockStatus, TaskLockGuard,
};
pub use modes::{ExecutionMode, LanguageLens, WorkspaceProfile};
pub use parser::{
    parse_active_task, parse_log_entries, parse_state_file, validate_contract, verified_steps,
    ActiveTask, QueueRow, Step, Ticket,
};
pub use process::{
    child_env_value_allowed, child_path, env_allowlisted, git_command, guard_child_tree,
    kill_child_tree, null_stdio, own_process_group, quiet_command, run_bounded, scrub_env,
    tool_not_found_remediation, tool_on_child_path, tool_shadow_on_child_path, toolchain_bin_dirs,
    trusted_program, trusted_tool_on_child_path, BoundedOutput, ChildTreeGuard,
};
pub use prompts::Role;
pub use router::{
    fetch_live_assignment, resolve_assignment, resolve_assignment_at, RoleAllocation,
    RouterAssignment,
};
pub use router_client::{
    fetch_assignment, fetch_default, RouterAssignment as GatewayAssignment, RouterAuth,
    RouterStatus,
};
pub use runtime::{
    detect_system_specs, from_portable_path, to_portable_path, HardwareProfile, StorageMode,
    SystemSpecs, PORTABLE_ROOT_TOKEN,
};
pub use state::Workspace;
