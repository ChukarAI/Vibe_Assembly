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
pub mod incident;
pub mod judge;
pub mod live_planner;
pub mod meter;
pub mod patcher;
pub mod prior_art;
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

/// Whether a stated write path is the
/// workspace-relative path its writer stamped
/// (ADR-590): `check_write` refuses a traversal, an
/// absolute path, a drive prefix, and a colon stream
/// before any write, and `finish_file_write` stamps
/// the display path it wrote, so a recorded patch,
/// step label, receipt, touched file, declared or
/// restored file set, plan file, or session patch
/// node (ADR-591) stating a
/// parent component under either separator, a
/// leading separator, a colon, or no file component
/// is a write outside the boundary no writer made.
/// A ./-prefixed, separator-variant, spaced, padded,
/// or secret-named path binds: the secret denylist
/// withholds the snapshot and the inline read, never
/// the write the task stated. The judge is
/// string-based on purpose (ADR-607): Path
/// absoluteness is platform-shaped, and on Windows a
/// rooted "/etc/passwd" is not absolute, so a
/// Path-based judge bound it as confined there while
/// Unix refused it; a leading separator, a drive
/// prefix, and a UNC prefix refuse here on every
/// platform.
pub(crate) fn stated_write_path_binds(path: &str) -> bool {
    let stated = path.trim();
    !stated.is_empty()
        && !stated.starts_with(['/', '\\'])
        && !stated.contains(':')
        && stated.split(['/', '\\']).all(|component| component != "..")
        && stated
            .split(['/', '\\'])
            .any(|component| !component.is_empty() && component != ".")
}

/// Whether one folded component name carries a secret segment
/// (ADR-331): segments are split on `-`, `_`, and `.`, so
/// `credentials`, `secrets`, and `secret` bind anywhere in the
/// name, and the compounds that name a stored secret value
/// (`private-key`, `api-key`, `access-token`, `auth-token`,
/// `refresh-token`, `client-secret`, `service-account`, and
/// their fused camel spellings once folded) bind as a pair. A
/// lone `token` or `tokens` segment does not: `src/token.rs`,
/// `design/tokens.json`, and `design-token.json` are ordinary
/// source and design files, and `secretary` is not a segment.
fn secret_name_segments(name: &str) -> bool {
    let segments: Vec<&str> = name
        .split(['-', '_', '.'])
        .filter(|segment| !segment.is_empty())
        .collect();
    // A secret segment naming stored values binds anywhere,
    // with one stated survivor shape: code that manages
    // secrets (`src/secrets_manager.rs`, the ADR-042 ordinary
    // file) is source, not a secret store. The role segment
    // and a source extension must both be present, so
    // `secret_manager.json` and `my-secrets.yaml` still bind.
    let source_file = segments.last().is_some_and(|extension| {
        matches!(
            *extension,
            "rs" | "py"
                | "js"
                | "ts"
                | "tsx"
                | "jsx"
                | "go"
                | "c"
                | "h"
                | "cc"
                | "cpp"
                | "cxx"
                | "hpp"
                | "java"
                | "rb"
                | "php"
                | "swift"
                | "kt"
                | "scala"
                | "hs"
                | "lua"
                | "dart"
                | "cs"
                | "fs"
        )
    });
    for (index, segment) in segments.iter().enumerate() {
        if matches!(*segment, "credentials" | "secrets" | "secret") {
            let manages = source_file
                && segments.get(index + 1).is_some_and(|role| {
                    matches!(
                        *role,
                        "manager" | "handler" | "service" | "client" | "loader" | "provider"
                    )
                });
            if !manages {
                return true;
            }
        }
    }
    if segments.iter().any(|segment| {
        matches!(
            *segment,
            "privatekey"
                | "apikey"
                | "accesstoken"
                | "authtoken"
                | "refreshtoken"
                | "clientsecret"
                | "serviceaccount"
        )
    }) {
        return true;
    }
    segments.windows(2).any(|pair| {
        matches!(
            (pair[0], pair[1]),
            ("private", "key")
                | ("api", "key")
                | ("access", "key")
                | ("secret", "key")
                | ("access", "token")
                | ("auth", "token")
                | ("refresh", "token")
                | ("api", "token")
                | ("bearer", "token")
                | ("session", "token")
                | ("service", "account")
        )
    })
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
/// `.git`, `.hg`, `.svn`, `.kube`, or `.docker`; any component starting with
/// `.env`, `credentials`, `id_rsa`, `id_ed25519`, `id_ecdsa`, or
/// `id_dsa`; a component named exactly `.netrc`, `.npmrc`,
/// `.pypirc`, `.git-credentials`, `.vibe_router_token` (this
/// product's own gateway token, whose documented placement is
/// the workspace root), `.vault-token`, `kubeconfig`,
/// `.terraformrc`, `.pgpass`, `.htpasswd`, `htpasswd`, or
/// `secrets`, or starting with `secrets.`;
/// and any component ending with `.env`, `.key`, `.pem`, `.p12`,
/// `.pfx`, `.ppk`, `.keystore`, `.jks`, `.kdbx`, `.secret`,
/// `.token`, `.keytab`, `.p8`, `.ovpn`, or `.tfstate`
/// (Terraform state carries plaintext secrets), or containing
/// `.tfstate.` (its backups). Name segments bind as segments
/// (ADR-331), not only as prefixes: a `credentials`, `secrets`,
/// or `secret` segment anywhere in the component, a compound
/// such as `private-key`, `api-key`, `access-token`,
/// `client-secret`, or `service-account` in hyphen, underscore,
/// or fused camel spelling, refuses the file, so a qualifying
/// prefix (`prod-credentials.json`, `aws_credentials`,
/// `my-secrets.yaml`) no longer evades the denylist.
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
            ".ssh" | ".aws" | ".gnupg" | ".git" | ".hg" | ".svn" | ".kube" | ".docker"
        ) || secret_name_segments(name)
            || name.starts_with(".env")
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
                    | ".pgpass"
                    | ".htpasswd"
                    | "htpasswd"
                    | "secrets"
            )
            || name.starts_with("secrets.")
            || name.contains(".tfstate.")
            || [
                ".env",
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
                ".ovpn",
                ".tfstate",
            ]
            .iter()
            .any(|suffix| name.ends_with(suffix))
    })
}

/// Judge an operator-stated `--out` destination before any
/// writer touches it (ADR-470): the sync export guard
/// (ADR-400) as one shared boundary, so a generated artifact
/// never overwrites the workspace state tree or a secret.
/// The judgement is canonical, so a symlinked spelling of
/// either shape refuses as the file it resolves to. Outside
/// the workspace the operator-named path keeps its
/// authority, except a secret name: overwriting a secret
/// with a generated artifact is the same loss wherever it
/// sits. `None` means the destination may be written; an
/// existing ordinary file is the caller's surface to judge
/// (a previous artifact regenerates, anything else is data).
pub fn operator_out_destination_error(
    root: &Path,
    path: &Path,
    artifact: &str,
    example: &str,
) -> Option<String> {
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
                return Some(format!(
                    "{artifact} path {} is inside .ai/, the workspace agent-state tree; refusing to write there, choose a path outside .ai/, e.g. `{example}`",
                    path.display()
                ));
            }
            if is_secret_path(relative) {
                return Some(format!(
                    "{artifact} path {} matches the ADR-042 secret denylist and is never overwritten with the {artifact}; choose a path outside secret-looking locations, e.g. `{example}`",
                    path.display()
                ));
            }
            return None;
        }
    }
    if let Some(name) = canonical_destination.file_name() {
        if is_secret_path(Path::new(name)) {
            return Some(format!(
                "{artifact} path {} matches the ADR-042 secret denylist and is never overwritten with the {artifact}; choose a path outside secret-looking locations, e.g. `{example}`",
                path.display()
            ));
        }
    }
    None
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
            // Case-folded spellings of denied shapes bind on
            // every platform (ADR-613): the judge lowercases
            // each component before matching, so a stated or
            // scanned folded name refuses exactly as its
            // lowercase spelling does.
            ".ENV",
            ".Env",
            "config/.ENV.local",
            "ID_RSA",
            "Credentials.JSON",
            "certs/SERVER.PEM",
            ".SSH/config",
            "My-Secrets.YAML",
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
    fn secret_denylist_binds_name_segments_not_only_prefixes() {
        // The denylist matched component prefixes, so a
        // qualifying prefix evaded it: prod-credentials.json,
        // aws_credentials, my-secrets.yaml, and prod.env (the
        // .env suffix was never judged) inlined into a prompt
        // or rode a sync bundle, while .env itself was refused.
        for secret in [
            "prod-credentials.json",
            "aws_credentials",
            "config/prod_credentials.yaml",
            "my-secrets.yaml",
            "app-secrets.json",
            "prod.env",
            "config/app.env",
            "local.env",
            "client-secret.json",
            "api-secret.txt",
            "secret.txt",
            "private-key.txt",
            "api-key.json",
            "access-token.txt",
            "auth_token.json",
            "service-account.json",
            "service_account_key.json",
            "apiKey.json",
            "privateKey.txt",
            "accessToken.json",
            "clientSecret.json",
            ".pgpass",
            ".htpasswd",
            ".docker/config.json",
            "vpn/client.ovpn",
        ] {
            assert!(is_secret_path(Path::new(secret)), "secret: {secret}");
        }
        // Ordinary source, design, and template files stay
        // readable: a token type, design tokens, a rotation
        // note, and an env template declare no secret value.
        for survivor in [
            "src/token.rs",
            "design/tokens.json",
            "design-token.json",
            "notes/token-rotation.md",
            "src/secretary.rs",
            "src/secrets_manager.rs",
            "src/keyboard.rs",
            "src/env.rs",
            "prod.env.example",
            "kubeconfig.example",
            "archive.pem.md",
            "monkey",
        ] {
            assert!(!is_secret_path(Path::new(survivor)), "survivor: {survivor}");
        }
    }

    #[test]
    fn stated_write_path_refuses_rooted_drive_and_unc_shapes_on_every_platform() {
        // ADR-607: the shapes the Windows CI jobs bound
        // through the Path-based snapshot key judge, and
        // their drive/UNC kin, refuse in the shared
        // string judge every stated surface reads
        // (PatchApplied, step and receipt labels,
        // files_touched, terminal and embedded summary,
        // declared/restored sets, plan files, session
        // patch nodes, snapshot keys).
        for escaped in [
            "/etc/passwd",
            "\\etc\\passwd",
            "C:\\x",
            "C:/x",
            "C:x",
            "\\\\server\\share\\x",
            "//server/share/x",
            "../a.txt",
            "..\\a.txt",
            "src/a.rs:stream",
            "",
            ".",
            "./",
        ] {
            assert!(!stated_write_path_binds(escaped), "escaped: {escaped:?}");
        }
        // Stated shapes bind: ./-prefixed, separator
        // variants inside the path, spaced, padded, and
        // secret-named (ADR-590 residuals).
        for stated in [
            "src/a.rs",
            "./src/a.rs",
            "src\\a.rs",
            "my file.rs",
            " src/a.rs ",
            ".env",
            "src/.env",
        ] {
            assert!(stated_write_path_binds(stated), "stated: {stated:?}");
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
