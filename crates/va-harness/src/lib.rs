//! Execution harness for Vibe Assembly.
//!
//! * [`session`] - append-only transactional trajectory DAG with fork, rollback,
//!   replay, and per-node state hashing.
//! * [`components`] - the six modular harness surfaces with strict
//!   reset-to-base isolation and per-task overlays.
//! * [`recursive`] - the Propose -> Probe -> Compose contrastive recovery loop.
//! * [`patcher`] - deterministic hash-anchored source patching with 1-hop
//!   structural recovery and hard rejection of ambiguous targets.
//! * [`review`] - git checkpointing and per-step delta isolation.
//! * [`judge`] - deterministic anti-slop and minimalism gatekeeper.
//! * [`engine`] - the Observe → Think → Patch → Verify → Judge loop.
//! * [`failure`] - deterministic failure taxonomy (ADR-157): one
//!   coarse category per failed run/attempt, from typed state only.
//! * [`eval`] - harness eval: fixed fixtures, deterministic checks,
//!   prompt-byte accounting (ADR-075).
//! * [`computer_use`] - cross-platform Computer Use action protocol and
//!   fail-closed safety policy core (dry-run by default).
//! * [`computer_use_live`] - live drivers (Windows SendInput/GDI,
//!   Linux X11/XTEST) behind an explicit per-session enable (ADR-200).
//! * [`baseline`] - gate baseline auto-detection (ADR-118): the canonical
//!   check+test gate runs once before the first patch; pre-existing
//!   failures are stated and excluded, new failures still fail.
//! * [`sync_bundle`] - local-first sync bundle (ADR-114): versioned JSONL
//!   export/import of conversations, run metadata, and a workspace
//!   manifest; append-only merge, checksummed, secret denylist enforced.

pub mod agent_events;
pub mod agent_plan;
pub mod agent_run;
pub mod agent_runs;
pub mod baseline;
pub mod chat_store;
pub mod components;
pub mod compress;
pub mod computer_use;
pub mod computer_use_live;
pub mod diagnostics;
pub mod diagram_export;
pub mod edit_format;
pub mod engine;
pub mod envelope;
pub mod eval;
pub mod experience;
pub mod failure;
pub mod finder;
pub mod judge;
pub mod live_planner;
pub mod meter;
pub mod patcher;
pub mod receipt;
pub mod recipes;
pub mod recursive;
pub mod repomap;
pub mod review;
pub mod rules;
pub mod sandbox;
pub mod session;
pub mod slice_spec;
pub mod sync_bundle;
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

/// Whether a workspace-relative path names an obvious secret
/// file (ADR-042). Inlining sends the content to the model
/// provider, so secret-looking files are refused outright, before
/// any content is read; the run-diff snapshot store (ADR-062)
/// applies the same denylist before persisting a before-image, so
/// a patched secret-looking file is never duplicated into the run
/// record area. The check is name-based and
/// case-insensitive (Windows filesystems fold case), and it runs
/// over every path component, so `.ssh/config` and
/// `credentials/prod.json` are refused as surely as `.env` itself.
/// The exact list: any component named `.ssh`, `.aws`, `.gnupg`,
/// `.git`, `.hg`, `.svn`, or `.kube`; any component starting with
/// `.env`, `credentials`, `id_rsa`, `id_ed25519`, `id_ecdsa`, or
/// `id_dsa`; a component named exactly `.netrc`, `.npmrc`,
/// `.pypirc`, `.git-credentials`, `.vibe_router_token` (this
/// product's own gateway token, whose documented placement is
/// the workspace root), `.vault-token`, `kubeconfig`,
/// `.terraformrc`, or `secrets`, or starting with `secrets.`;
/// and any component ending with `.key`, `.pem`, `.p12`, `.pfx`,
/// `.ppk`, `.keystore`, `.jks`, `.kdbx`, `.secret`, `.token`,
/// `.keytab`, `.p8`, or `.tfstate` (Terraform state carries
/// plaintext secrets), or containing `.tfstate.` (its backups).
/// Matching first folds the Windows alias spellings of a name:
/// trailing dots and spaces are stripped by that filesystem and
/// `name:stream` opens an alternate data stream of `name`, so
/// `.netrc.` and `key.pem:ads` match the denied base name. It
/// is a denylist of obvious shapes, not a proof: a secret under
/// an unlisted name can still be inlined if asked.
pub fn is_secret_path(relative: &Path) -> bool {
    relative.components().any(|component| {
        let lowered = component.as_os_str().to_string_lossy().to_lowercase();
        // Windows alias folding: an alternate-data-stream suffix
        // (`name:stream`, `name::$DATA`) names a stream of the
        // base file, and trailing dots/spaces are stripped
        // before the name resolves.
        let base = lowered.split(':').next().unwrap_or("");
        let name = base.trim_end_matches(['.', ' ']);
        matches!(
            name,
            ".ssh" | ".aws" | ".gnupg" | ".git" | ".hg" | ".svn" | ".kube"
        ) || name.starts_with(".env")
            || name.starts_with("credentials")
            || name.starts_with("id_rsa")
            || name.starts_with("id_ed25519")
            || name.starts_with("id_ecdsa")
            || name.starts_with("id_dsa")
            || matches!(
                name,
                ".netrc"
                    | ".npmrc"
                    | ".pypirc"
                    | ".git-credentials"
                    | ".vibe_router_token"
                    | ".vault-token"
                    | "kubeconfig"
                    | ".terraformrc"
                    | "secrets"
            )
            || name.starts_with("secrets.")
            || name.contains(".tfstate.")
            || [
                ".key",
                ".pem",
                ".p12",
                ".pfx",
                ".ppk",
                ".keystore",
                ".jks",
                ".kdbx",
                ".secret",
                ".token",
                ".keytab",
                ".p8",
                ".tfstate",
            ]
            .iter()
            .any(|suffix| name.ends_with(suffix))
    })
}

/// Read a workspace source file for a model-facing surface
/// (ADR-213): confined to the workspace, bounded, regular
/// file only, and secret-refusing on BOTH the requested
/// spelling and the canonical target, so an innocent-named
/// symlink to `.env` (or a parent-directory symlink out of
/// the workspace) inlines nothing. An in-workspace symlink
/// to a non-secret in-workspace file resolves by design.
pub fn read_model_source(root: &Path, rel: &Path, cap: u64) -> Result<String, String> {
    if is_secret_path(rel) {
        return Err(format!(
            "{} is secret-looking; secret files are never inlined",
            display_rel_path(rel)
        ));
    }
    let canonical = va_core::router::resolve_workspace_file(root, rel)?;
    let canonical_root = root
        .canonicalize()
        .map_err(|e| format!("cannot resolve workspace root {}: {e}", root.display()))?;
    if let Ok(canonical_rel) = canonical.strip_prefix(&canonical_root) {
        if is_secret_path(canonical_rel) {
            return Err(format!(
                "{} resolves to a secret-looking file; secret files are never inlined",
                display_rel_path(rel)
            ));
        }
    }
    va_core::router::read_bounded_text(&canonical, cap)
}

/// Whether `rel` is a confined, non-secret workspace source
/// file (ADR-213), for listing/targeting surfaces that name
/// files without reading them yet. A parent-directory
/// symlink escaping the workspace, or an alias to a secret
/// file, does not qualify even though the final component
/// stats as a regular file.
pub(crate) fn is_confined_source(root: &Path, rel: &Path) -> bool {
    if is_secret_path(rel) {
        return false;
    }
    let Ok(canonical) = va_core::router::resolve_workspace_file(root, rel) else {
        return false;
    };
    let Ok(canonical_root) = root.canonicalize() else {
        return false;
    };
    canonical
        .strip_prefix(&canonical_root)
        .map(|canonical_rel| !is_secret_path(canonical_rel))
        .unwrap_or(false)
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
    fn secret_denylist_covers_own_token_and_filesystem_alias_spellings() {
        // The documented workspace placement of the gateway token
        // must never inline into a prompt or ride a sync bundle,
        // in any of its candidate directories or cases.
        for secret in [
            ".vibe_router_token",
            ".ai/.vibe_router_token",
            "portable_data/.vibe_router_token",
            ".VIBE_ROUTER_TOKEN",
            // Well-known credential shapes the denylist missed.
            ".vault-token",
            ".kube/config",
            "kubeconfig",
            "prod.tfstate",
            "prod.tfstate.backup",
            ".terraformrc",
            "api.token",
            "krb5.keytab",
            "AuthKey_ABC123.p8",
            // Windows alias spellings of already-denied names:
            // trailing dots/spaces are stripped by the filesystem
            // and `name:stream` opens an alternate data stream of
            // `name`, so both must match the denied base name.
            ".netrc.",
            ".npmrc ",
            "cert.key.",
            "key.pem:ads",
            "key.pem::$DATA",
            ".env:ads",
        ] {
            assert!(is_secret_path(Path::new(secret)), "secret: {secret}");
        }
        // Ordinary source and design files stay readable.
        for survivor in [
            "src/token.rs",
            "src/tokens.rs",
            "design/tokens.json",
            "src/secretary.rs",
            "src/keyboard.rs",
            "src/env.rs",
            "src/vault.rs",
            "main.tf",
            "variables.tf",
            "kubeconfig.example",
            "notes:todo.md",
            "archive.pem.md",
            "monkey",
        ] {
            assert!(!is_secret_path(Path::new(survivor)), "survivor: {survivor}");
        }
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
