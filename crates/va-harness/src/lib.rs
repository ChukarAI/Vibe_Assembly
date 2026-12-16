//! Execution harness for Vibe Assembly.
//!
//! * [`session`] - append-only transactional trajectory DAG with fork, rollback,
//!   replay, and per-node state hashing.
//! * [`components`] - the eight modular harness surfaces (c1..c8) with strict
//!   reset-to-base isolation and per-task overlays.
//! * [`recursive`] - the Propose -> Probe -> Compose contrastive recovery loop.
//! * [`patcher`] - deterministic hash-anchored source patching with 1-hop
//!   structural recovery and hard rejection of ambiguous targets.
//! * [`review`] - git checkpointing and per-step delta isolation.
//! * [`judge`] - deterministic anti-slop and minimalism gatekeeper.
//! * [`engine`] - the Observe → Think → Patch → Verify → Judge loop.
//! * [`computer_use`] - cross-platform Computer Use action protocol and
//!   fail-closed safety policy core (dry-run only, no OS input injection).

pub mod agent_events;
pub mod agent_plan;
pub mod agent_run;
pub mod agent_runs;
pub mod components;
pub mod computer_use;
pub mod diagnostics;
pub mod engine;
pub mod experience;
pub mod judge;
pub mod live_planner;
pub mod patcher;
pub mod recursive;
pub mod repomap;
pub mod review;
pub mod sandbox;
pub mod session;
pub mod tournament;

use std::path::Path;

/// Normalize a path string's separators to forward slashes (ADR-056).
///
/// Model- and user-facing relative paths always render with `/`,
/// on every platform: the TASK text, the Boss plan, and patch
/// replies all spell paths `src/model.rs`, so a harness-rendered
/// label spelled `src\model.rs` (what `PathBuf` display produces
/// on Windows for a path built from components) makes the prompt
/// internally inconsistent. This is string-level so it can be
/// unit-tested with a backslash input on any platform.
pub(crate) fn normalize_path_separators(text: &str) -> String {
    text.replace('\\', "/")
}

/// Render a workspace-relative path for a prompt, event, or report:
/// forward slashes on every platform (ADR-056). Filesystem access
/// keeps using the real `Path`; only rendered strings normalize.
pub(crate) fn display_rel_path(path: &Path) -> String {
    normalize_path_separators(&path.to_string_lossy())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    #[test]
    fn normalize_path_separators_rewrites_backslashes() {
        // The Windows spelling a component-built PathBuf displays.
        assert_eq!(normalize_path_separators(r"src\model.rs"), "src/model.rs");
        assert_eq!(
            normalize_path_separators(r"crates\va-harness\src\lib.rs"),
            "crates/va-harness/src/lib.rs"
        );
        // Already-normalized and separator-free names pass through.
        assert_eq!(normalize_path_separators("src/model.rs"), "src/model.rs");
        assert_eq!(normalize_path_separators("Cargo.toml"), "Cargo.toml");
    }

    #[test]
    fn display_rel_path_uses_forward_slashes() {
        // Built from components, the shape that displays with
        // backslashes on Windows.
        let path: PathBuf = ["src", "model.rs"].iter().collect();
        assert_eq!(display_rel_path(&path), "src/model.rs");
        assert_eq!(display_rel_path(Path::new("Cargo.toml")), "Cargo.toml");
    }
}
