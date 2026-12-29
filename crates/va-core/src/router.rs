//! Vibe Router assignment client with offline fallback.
//! Queries the resolved Router assignment endpoint (public) or falls back to
//! .ai/model_knowledge.json and .ai/model_combo.txt.

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
use std::time::Duration;

pub const DEFAULT_ROUTER_HOST: &str = "127.0.0.1";
pub const DEFAULT_ROUTER_PORT: u16 = 20128;
/// Public assignment path; `/api/assignment` is admin-key guarded on the
/// current gateway and only tried as a fallback.
pub const DEFAULT_ROUTER_PATH: &str = "/v1/assignment";

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RoleAllocation {
    pub mode: String,
    pub model: String,
    pub class: String,
    pub recommended_ticket_size: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RouterAssignment {
    pub is_live: bool,
    pub source: String,
    pub roles: Vec<RoleAllocation>,
    pub recommended_ticket_sizes: BTreeMap<String, String>,
    /// The one readiness verdict every surface states
    /// (ADR-544): `live_assignment` | `catalogue_only` |
    /// `offline`. `is_live` is true only for the first;
    /// catalogue-only and offline roles are offline
    /// defaults, never a live allocation.
    #[serde(default = "default_verdict")]
    pub verdict: String,
    /// What answered and what is missing, when the verdict
    /// is not a live assignment (ADR-544).
    #[serde(default)]
    pub detail: Option<String>,
}

fn default_verdict() -> String {
    "offline".to_string()
}

impl Default for RouterAssignment {
    fn default() -> Self {
        Self {
            is_live: false,
            source: "offline defaults (no Router assignment)".to_string(),
            roles: Vec::new(),
            recommended_ticket_sizes: BTreeMap::new(),
            verdict: "offline".to_string(),
            detail: None,
        }
    }
}

/// Modes the legacy assignment view can name (the Router
/// client's six; `hermes` canonicalizes to `agent`).
const KNOWN_MODES: &[&str] = &["boss", "code", "debug", "judge", "agent", "chat"];
/// Modes a combo lock / knowledge requirement may name (the
/// allocator's five planner modes).
const PLANNER_MODES: &[&str] = &["boss", "chat", "code", "debug", "agent"];
pub const MAX_COMBO_BYTES: u64 = 256 * 1024;
const MAX_COMBO_ENTRIES: usize = 512;

fn usable_model_id(model: &str) -> bool {
    // ADR-378/386: the one shared token rule, like every
    // other model-id boundary (agent_roles, desktop
    // --model): a whitespace- or spoof-bearing line is a
    // stated mistake, never a model name.
    crate::allocator::usable_model_id(model.trim())
}

fn usable_label(text: &str) -> bool {
    !text.trim().is_empty() && text.chars().count() <= 64 && !text.chars().any(|c| c.is_control())
}

/// Attempt to fetch dynamic role allocations from Vibe Router via HTTP 1.1 GET.
/// Non-2xx answers on a custom path fall back to the public `/v1/assignment`
/// before giving up (the `/api` alias is admin-key guarded).
///
/// ADR-192: the exchange itself is the hardened Router-client
/// transport (one total deadline across the fallback ladder,
/// capped response, strict chunked/content-length framing) with
/// no credentials — this legacy client used to read unbounded
/// with a per-read timeout and no chunked decoding, so a
/// hostile or broken endpoint could hang or OOM `models` /
/// doctor while the main client refused the same bytes. The
/// payload is validated like `parse_assignment`: unknown modes
/// are skipped, a canonical mode stated twice, a blank /
/// control-bearing / oversize model id, or a malformed class
/// or ticket size refuses the payload instead of inventing an
/// `unknown` model.
pub fn fetch_live_assignment(
    host: &str,
    port: u16,
    path: &str,
    timeout: Duration,
) -> Option<RouterAssignment> {
    if host.chars().any(|c| c.is_whitespace() || c.is_control())
        || path.chars().any(|c| c.is_whitespace() || c.is_control())
        || timeout.is_zero()
    {
        return None;
    }
    let deadline = std::time::Instant::now().checked_add(timeout)?;
    let get = |req_path: &str| -> Option<(u16, String)> {
        let remaining = deadline.checked_duration_since(std::time::Instant::now())?;
        if remaining.is_zero() {
            return None;
        }
        let (status, _headers, body) = crate::router_client::http_request(
            "GET",
            host,
            port,
            req_path,
            &crate::router_client::RouterAuth::default(),
            &crate::router_client::RequestContext::default(),
            None,
            remaining,
        )
        .ok()?;
        Some((status, body))
    };

    let (status, body) = get(path)?;
    let (status, body) = if !(200..300).contains(&status) && path != DEFAULT_ROUTER_PATH {
        get(DEFAULT_ROUTER_PATH)?
    } else {
        (status, body)
    };
    if !(200..300).contains(&status) {
        return None;
    }
    parse_live_assignment(host, port, &body)
}

fn parse_live_assignment(host: &str, port: u16, body: &str) -> Option<RouterAssignment> {
    // ADR-250: a repeated role field last-wins is not an
    // assignment this client may act on.
    if crate::router_client::has_duplicate_keys(body.trim()) {
        return None;
    }
    let val: serde_json::Value = serde_json::from_str(body.trim()).ok()?;

    // If router advises offline fallback, honor it immediately
    if val
        .get("offline_fallback_recommended")
        .and_then(|v| v.as_bool())
        == Some(true)
    {
        return None;
    }

    // ADR-296: alias copies disagreeing refuse, as in
    // parse_assignment; the shared helpers keep the two
    // assignment boundaries from drifting.
    let root = val.as_object()?;
    let raw_roles = crate::router_client::aliased_value(root, &["roles", "assignments"]).ok()??;
    let raw_roles_obj = raw_roles.as_object()?;
    if raw_roles_obj.is_empty() {
        return None;
    }

    let raw_sizes =
        crate::router_client::aliased_value(root, &["recommended_ticket_sizes", "ticket_sizes"])
            .ok()?;
    let mut sizes: BTreeMap<String, String> = BTreeMap::new();
    let insert_size =
        |sizes: &mut BTreeMap<String, String>, mode: &str, size: &str| -> Option<()> {
            let size = size.trim().to_ascii_uppercase();
            if !["S", "M", "L"].contains(&size.as_str()) {
                return None;
            }
            match sizes.get(mode) {
                Some(existing) if *existing != size => None,
                _ => {
                    sizes.insert(mode.to_string(), size);
                    Some(())
                }
            }
        };
    if let Some(s_obj) = raw_sizes.and_then(|v| v.as_object()) {
        for (k, v) in s_obj {
            let mode = canonical_mode(k);
            if !KNOWN_MODES.contains(&mode.as_str()) {
                continue;
            }
            insert_size(&mut sizes, &mode, v.as_str()?)?;
        }
    } else if let Some(s_str) = raw_sizes.and_then(|v| v.as_str()) {
        for m in PLANNER_MODES {
            insert_size(&mut sizes, m, s_str)?;
        }
    } else if raw_sizes.is_some() {
        return None;
    }

    let mut roles = Vec::new();
    for (mode, r_val) in raw_roles_obj {
        let mode_norm = canonical_mode(mode);
        if !KNOWN_MODES.contains(&mode_norm.as_str()) {
            continue;
        }
        if roles.iter().any(|r: &RoleAllocation| r.mode == mode_norm) {
            return None;
        }
        let (model, class, role_size) = if let Some(s) = r_val.as_str() {
            (s.trim().to_string(), "router".to_string(), None)
        } else {
            let obj = r_val.as_object()?;
            let m = crate::router_client::aliased_string(obj, &["model", "name", "id"])
                .ok()??
                .trim()
                .to_string();
            let c = match obj.get("class") {
                None => "router".to_string(),
                Some(v) => v.as_str()?.trim().to_string(),
            };
            // A stated non-string size refused the payload
            // before; the alias helper reads it as no string
            // statement, so presence without a string still
            // refuses here.
            let size = crate::router_client::aliased_string(
                obj,
                &["recommended_ticket_size", "ticket_size"],
            )
            .ok()?;
            if size.is_none()
                && (obj.contains_key("recommended_ticket_size") || obj.contains_key("ticket_size"))
            {
                return None;
            }
            (m, c, size)
        };
        if !usable_model_id(&model) || !usable_label(&class) {
            return None;
        }
        if let Some(size) = &role_size {
            insert_size(&mut sizes, &mode_norm, size)?;
        }
        let size = sizes
            .get(&mode_norm)
            .cloned()
            .unwrap_or_else(|| "S".to_string());
        roles.push(RoleAllocation {
            mode: mode_norm,
            model,
            class,
            recommended_ticket_size: size,
        });
    }

    if roles.is_empty() {
        return None;
    }
    roles.sort_by(|a, b| a.mode.cmp(&b.mode));

    Some(RouterAssignment {
        is_live: true,
        source: format!("Vibe Router ({}:{})", host, port),
        roles,
        recommended_ticket_sizes: sizes,
        verdict: "live_assignment".to_string(),
        detail: None,
    })
}

/// Canonical planner-mode name. The docs mode was renamed from `hermes`
/// to `agent`; legacy router payloads, combo files, and knowledge bases
/// that still use the old name are normalized to the new one on ingest.
fn canonical_mode(mode: &str) -> String {
    let m = mode.trim().to_ascii_lowercase();
    if m == "hermes" {
        "agent".to_string()
    } else {
        m
    }
}

/// Bounds for top-level `.ai` state files (ADR-212): the
/// markdown state a stranger checkout can seed before first
/// run, and the session DAG beside it. Generous for real
/// workspaces (this repo's decisions.md is under 1 MiB).
pub const AI_STATE_MAX_BYTES: u64 = 16 * 1024 * 1024;
pub const AI_SESSION_MAX_BYTES: u64 = 64 * 1024 * 1024;

/// Refuse a symlinked (or non-directory) `.ai` below the
/// workspace root (ADR-212): following one reads state from
/// outside the workspace into prompts and status, and writes
/// session/experience/role state there. The root itself may
/// be a symlink (a legitimately linked checkout).
pub fn refuse_symlinked_ai_dir(root: &Path) -> Result<(), String> {
    let ai = root.join(".ai");
    match fs::symlink_metadata(&ai) {
        Ok(meta) if meta.file_type().is_symlink() => Err(format!(
            "{} is a symlink; workspace state must live inside the workspace - replace it with a real directory",
            ai.display()
        )),
        Ok(meta) if !meta.is_dir() => Err(format!(
            "{} is not a directory; refusing to use it for workspace state",
            ai.display()
        )),
        Ok(_) => Ok(()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(format!("cannot stat {}: {e}", ai.display())),
    }
}

/// Read a small `.ai` text file bounded, regular-file only, with
/// a symlinked `.ai` or file refused. `Ok(None)` is absence.
/// The read itself is capped too (ADR-212), so a file growing
/// between stat and read cannot exceed the bound, and `name`
/// must be one file name, never a path out of `.ai`.
pub fn read_ai_text(root: &Path, name: &str, cap: u64) -> Result<Option<String>, String> {
    if name.is_empty() || name.contains('/') || name.contains('\\') || name == "." || name == ".." {
        return Err(format!("invalid .ai file name `{name}`"));
    }
    refuse_symlinked_ai_dir(root)?;
    let path = root.join(".ai").join(name);
    let meta = match fs::symlink_metadata(&path) {
        Ok(meta) => meta,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(format!("cannot inspect {}: {e}", path.display())),
    };
    if meta.file_type().is_symlink() || !meta.is_file() {
        return Err(format!(
            "{} is a symlink or special file, not a regular file",
            path.display()
        ));
    }
    if meta.len() > cap {
        return Err(format!(
            "{} is {} bytes, over the {cap}-byte cap",
            path.display(),
            meta.len()
        ));
    }
    use std::io::Read as _;
    let file = fs::File::open(&path).map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    let mut raw = String::new();
    file.take(cap + 1)
        .read_to_string(&mut raw)
        .map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    if raw.len() as u64 > cap {
        return Err(format!(
            "{} grew past the {cap}-byte cap while reading; refusing",
            path.display()
        ));
    }
    Ok(Some(raw))
}

/// Persist one top-level `.ai` state file (ADR-212): refuse a
/// symlinked `.ai`, a symlinked/non-regular existing file
/// (the old plain writes truncated the symlink target outside
/// the workspace), an existing file already over the cap
/// (overwriting it would silently discard history the reader
/// refuses), and content over the cap. Atomic, like every
/// other state write. Creates `.ai` when absent.
pub fn write_ai_text(root: &Path, name: &str, text: &str, cap: u64) -> Result<(), String> {
    if name.is_empty() || name.contains('/') || name.contains('\\') || name == "." || name == ".." {
        return Err(format!("invalid .ai file name `{name}`"));
    }
    if text.len() as u64 > cap {
        return Err(format!(
            ".ai/{name} would be {} bytes, over the {cap}-byte cap; refusing to persist state the reader would refuse",
            text.len()
        ));
    }
    refuse_symlinked_ai_dir(root)?;
    let ai = root.join(".ai");
    fs::create_dir_all(&ai).map_err(|e| format!("cannot create {}: {e}", ai.display()))?;
    refuse_symlinked_ai_dir(root)?;
    let path = ai.join(name);
    match fs::symlink_metadata(&path) {
        Ok(meta) if meta.file_type().is_symlink() || !meta.is_file() => {
            return Err(format!(
                "{} is a symlink or special file, not a regular file; refusing to write through it",
                path.display()
            ));
        }
        Ok(meta) if meta.len() > cap => {
            return Err(format!(
                "{} is {} bytes, over the {cap}-byte cap; refusing to overwrite it",
                path.display(),
                meta.len()
            ));
        }
        Ok(_) => {}
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
        Err(e) => return Err(format!("cannot inspect {}: {e}", path.display())),
    }
    crate::runtime::AtomicStateSync::write_atomic(&path, text.as_bytes())
        .map_err(|e| format!("cannot write {}: {e}", path.display()))
}

/// Bound for one workspace source file read whole (ADR-213):
/// generous for real source (the graph cap is 4 MiB, the
/// largest dogfood file seen is ~136 KiB), finite against a
/// crafted multi-GB target a model or checkout names.
pub const SOURCE_MAX_BYTES: u64 = 16 * 1024 * 1024;

/// Read one regular file bounded, refusing a symlink or
/// special file at the final component (ADR-213). Callers
/// that legitimately follow an in-workspace symlink resolve
/// it first (`resolve_workspace_file`) and read the canonical
/// target through here, so a swap to a symlink/FIFO between
/// resolve and read still refuses instead of following or
/// hanging. The read is growth-capped like `read_ai_text`.
pub fn read_bounded_bytes(path: &Path, cap: u64) -> Result<Vec<u8>, String> {
    let meta = fs::symlink_metadata(path)
        .map_err(|e| format!("cannot inspect {}: {e}", path.display()))?;
    if meta.file_type().is_symlink() || !meta.is_file() {
        return Err(format!(
            "{} is a symlink or special file, not a regular file",
            path.display()
        ));
    }
    if meta.len() > cap {
        return Err(format!(
            "{} is {} bytes, over the {cap}-byte cap",
            path.display(),
            meta.len()
        ));
    }
    use std::io::Read as _;
    let file = fs::File::open(path).map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    let mut raw = Vec::new();
    file.take(cap + 1)
        .read_to_end(&mut raw)
        .map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    if raw.len() as u64 > cap {
        return Err(format!(
            "{} grew past the {cap}-byte cap while reading; refusing",
            path.display()
        ));
    }
    Ok(raw)
}

/// Text form of `read_bounded_bytes`: non-UTF-8 refuses
/// naming the file, never lossy-substitutes source.
pub fn read_bounded_text(path: &Path, cap: u64) -> Result<String, String> {
    let raw = read_bounded_bytes(path, cap)?;
    String::from_utf8(raw).map_err(|_| format!("{} is not valid UTF-8 text", path.display()))
}

/// Resolve a workspace-relative source path to its canonical
/// regular file inside the workspace (ADR-213). This is the
/// boundary ADR-212 stated: an in-workspace symlink (file or
/// parent directory) to another in-workspace file is by
/// design and resolves; a symlink, `..`, or absolute spelling
/// that lands outside the canonical root refuses, as does a
/// directory/FIFO/special file. The root itself may be a
/// symlink (a legitimately linked checkout). Secret-name
/// policy is the caller's layer (the harness denylist runs
/// on both the requested and canonical relative paths).
pub fn resolve_workspace_file(root: &Path, rel: &Path) -> Result<std::path::PathBuf, String> {
    // ADR-607: a rooted path ("/etc/passwd") is not
    // workspace-relative on any platform: on Windows it
    // is rooted but not absolute (no drive prefix), so
    // is_absolute alone let it join onto the drive root
    // and only the canonical check below refused it.
    if rel.as_os_str().is_empty()
        || rel.is_absolute()
        || rel
            .components()
            .any(|c| matches!(c, std::path::Component::RootDir))
    {
        return Err(format!(
            "{} is not a workspace-relative source path",
            rel.display()
        ));
    }
    let canonical_root = fs::canonicalize(root)
        .map_err(|e| format!("cannot resolve workspace root {}: {e}", root.display()))?;
    let canonical = fs::canonicalize(root.join(rel))
        .map_err(|e| format!("cannot read {}: {e}", rel.display()))?;
    if !canonical.starts_with(&canonical_root) {
        return Err(format!(
            "{} resolves outside the workspace; source reads stay inside the workspace",
            rel.display()
        ));
    }
    let meta =
        fs::metadata(&canonical).map_err(|e| format!("cannot inspect {}: {e}", rel.display()))?;
    if !meta.is_file() {
        return Err(format!("{} is not a regular file", rel.display()));
    }
    Ok(canonical)
}

/// Read a workspace source file whole, bounded and confined
/// (`resolve_workspace_file` + `read_bounded_text` on the
/// canonical target, ADR-213).
pub fn read_workspace_text(root: &Path, rel: &Path, cap: u64) -> Result<String, String> {
    let canonical = resolve_workspace_file(root, rel)?;
    read_bounded_text(&canonical, cap)
}

/// Bytes form of `read_workspace_text`.
pub fn read_workspace_bytes(root: &Path, rel: &Path, cap: u64) -> Result<Vec<u8>, String> {
    let canonical = resolve_workspace_file(root, rel)?;
    read_bounded_bytes(&canonical, cap)
}

/// Validate a workspace-relative write target and return the
/// path to write (ADR-213). The parent directory must
/// resolve inside the workspace (an in-workspace symlinked
/// directory writes to its real in-workspace location; a
/// parent symlink escaping the workspace refuses, where the
/// old lexical check let an atomic rename land outside). A
/// symlinked final component refuses: the atomic rename
/// would silently detach the link instead of writing its
/// target, and following it could leave the workspace. A
/// missing final component is allowed (creation inside a
/// confined parent); a non-regular existing one refuses.
pub fn workspace_write_target(root: &Path, rel: &Path) -> Result<std::path::PathBuf, String> {
    // ADR-607: a rooted path ("/etc/passwd") is not
    // workspace-relative on any platform: on Windows it
    // is rooted but not absolute (no drive prefix), so
    // is_absolute alone let it join onto the drive root
    // and only the canonical check below refused it.
    if rel.as_os_str().is_empty()
        || rel.is_absolute()
        || rel
            .components()
            .any(|c| matches!(c, std::path::Component::RootDir))
    {
        return Err(format!(
            "{} is not a workspace-relative source path",
            rel.display()
        ));
    }
    let Some(file_name) = rel.file_name() else {
        return Err(format!(
            "{} does not name a file inside the workspace",
            rel.display()
        ));
    };
    let canonical_root = fs::canonicalize(root)
        .map_err(|e| format!("cannot resolve workspace root {}: {e}", root.display()))?;
    let parent_rel = rel.parent().unwrap_or_else(|| Path::new(""));
    let canonical_parent = fs::canonicalize(root.join(parent_rel))
        .map_err(|e| format!("cannot resolve parent of {}: {e}", rel.display()))?;
    if !canonical_parent.starts_with(&canonical_root) || !canonical_parent.is_dir() {
        return Err(format!(
            "{} resolves outside the workspace; writes stay inside the workspace",
            rel.display()
        ));
    }
    match fs::symlink_metadata(root.join(rel)) {
        Ok(meta) if meta.file_type().is_symlink() => {
            return Err(format!(
                "{} is a symlink; refusing to write through or detach it - patch the real file it points to",
                rel.display()
            ));
        }
        Ok(meta) if !meta.is_file() => {
            return Err(format!("{} is not a regular file", rel.display()));
        }
        Ok(_) => {}
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
        Err(e) => return Err(format!("cannot inspect {}: {e}", rel.display())),
    }
    Ok(canonical_parent.join(file_name))
}

/// Read an operator-named text file bounded (ADR-214). The
/// operator's explicit path keeps its authority — a symlink
/// they named is honoured by canonicalizing first — but the
/// target must be a regular file within the cap, so a FIFO
/// or multi-GB plan/task/source file refuses instead of
/// hanging or OOMing the command.
pub fn read_operator_text(path: &Path, cap: u64) -> Result<String, String> {
    let canonical = path
        .canonicalize()
        .map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    read_bounded_text(&canonical, cap)
}

/// Write an operator-named text file atomically (ADR-214).
/// An existing regular file (or a named symlink to one) is
/// written at its canonical target; a dangling symlink, a
/// directory, or a special file refuses instead of the old
/// plain write creating/truncating through it. A missing
/// file is created in its canonical parent directory.
pub fn write_operator_text(path: &Path, text: &str) -> Result<(), String> {
    let target = match fs::symlink_metadata(path) {
        Ok(meta) if meta.file_type().is_symlink() || meta.is_file() => {
            let canonical = path
                .canonicalize()
                .map_err(|e| format!("cannot write {}: {e}", path.display()))?;
            let target_meta = fs::metadata(&canonical)
                .map_err(|e| format!("cannot write {}: {e}", path.display()))?;
            if !target_meta.is_file() {
                return Err(format!(
                    "{} is not a regular file; refusing to write it",
                    path.display()
                ));
            }
            canonical
        }
        Ok(_) => {
            return Err(format!(
                "{} is not a regular file; refusing to write it",
                path.display()
            ));
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            let parent = path.parent().filter(|p| !p.as_os_str().is_empty());
            let canonical_parent = match parent {
                Some(parent) => parent
                    .canonicalize()
                    .map_err(|e| format!("cannot write {}: {e}", path.display()))?,
                None => std::env::current_dir()
                    .and_then(|cwd| cwd.canonicalize())
                    .map_err(|e| format!("cannot write {}: {e}", path.display()))?,
            };
            if !canonical_parent.is_dir() {
                return Err(format!(
                    "{} does not name a file in a directory; refusing to write it",
                    path.display()
                ));
            }
            let Some(name) = path.file_name() else {
                return Err(format!(
                    "{} does not name a file; refusing to write it",
                    path.display()
                ));
            };
            canonical_parent.join(name)
        }
        Err(e) => return Err(format!("cannot write {}: {e}", path.display())),
    };
    crate::runtime::AtomicStateSync::write_atomic(&target, text.as_bytes())
        .map_err(|e| format!("cannot write {}: {e}", path.display()))
}

/// Strip exactly one leading UTF-8 BOM (ADR-380): the shape a
/// Windows editor writes into a hand-edited file, already
/// stripped by the markdown and combo parsers. A second BOM
/// is garbage the strict parser still refuses.
pub(crate) fn strip_one_bom(text: &str) -> &str {
    text.strip_prefix('\u{feff}').unwrap_or(text)
}

/// Parse `.ai/model_combo.txt`: plain model ids plus
/// `mode=model` locks. Fail-closed (ADR-192): a blank lock
/// model, a whitespace-bearing model id (ADR-378), an unknown
/// lock mode, a duplicate lock (including
/// `hermes` beside `agent`), or an unusable model id makes the
/// whole file invalid instead of applying the readable half —
/// the old parser silently dropped or overwrote those lines.
pub fn parse_combo(text: &str) -> Result<(Vec<String>, BTreeMap<String, String>), String> {
    let mut combo: Vec<String> = Vec::new();
    let mut locks: BTreeMap<String, String> = BTreeMap::new();
    for (index, line) in text.trim_start_matches('\u{feff}').lines().enumerate() {
        let t = line.trim();
        if t.is_empty() || t.starts_with('#') {
            continue;
        }
        let clean = match t.find('#') {
            Some(h) => t[..h].trim(),
            None => t,
        };
        if clean.is_empty() {
            continue;
        }
        if combo.len() + locks.len() >= MAX_COMBO_ENTRIES {
            return Err(format!(
                "more than {MAX_COMBO_ENTRIES} combo entries (line {})",
                index + 1
            ));
        }
        if let Some((mode, model)) = clean.split_once('=') {
            let mode = canonical_mode(mode);
            let model = model.trim();
            if !PLANNER_MODES.contains(&mode.as_str()) {
                return Err(format!(
                    "line {}: unknown lock mode `{mode}` (known: {})",
                    index + 1,
                    PLANNER_MODES.join(", ")
                ));
            }
            if !usable_model_id(model) {
                return Err(format!(
                    "line {}: lock for {mode} has no usable model id (one token, no whitespace or invisible/direction characters)",
                    index + 1
                ));
            }
            if locks.insert(mode.clone(), model.to_string()).is_some() {
                return Err(format!("line {}: duplicate lock for {mode}", index + 1));
            }
        } else {
            if !usable_model_id(clean) {
                return Err(format!(
                    "line {}: no usable model id (one token, no whitespace or invisible/direction characters; locks are `mode=model`)",
                    index + 1
                ));
            }
            if !combo.iter().any(|m| m == clean) {
                combo.push(clean.to_string());
            }
        }
    }
    Ok((combo, locks))
}

/// One stated model-configuration file judged for doctor
/// (ADR-379): the check name the agent doctor reports, the
/// file under `.ai/`, whether the stated file binds, the
/// detail naming the verdict, and the fix when it does not.
pub struct ModelFileCheck {
    pub name: &'static str,
    pub file: &'static str,
    pub ok: bool,
    pub detail: String,
    pub fix: &'static str,
}

/// Stated offline model files that cannot bind where they
/// sit (ADR-418), judged per file so each doctor check
/// fails under its own name.
pub struct MisplacedModelFiles {
    pub combo: Option<String>,
    pub knowledge: Option<String>,
}

/// Refuse a stated combo or knowledge table that cannot
/// bind where it sits (ADR-418): a file at the workspace
/// root, or under a hyphen, case-variant, or backup name
/// inside `.ai/`, in the shapes a cold agent guesses
/// first. Every reader judged only the canonical path, so
/// those stated models read as absent and doctor
/// certified the Router assignment and no offline table,
/// even beside coherent canonical files read as the
/// whole. The scan covers the two flat shapes only,
/// bounded per directory like the role-map scan; the
/// seeded example combo states an example and binds as
/// the absent-combo fallback, a nested document and an
/// unrelated stray state no model file, a missing
/// directory states nothing, and a `.ai` wearing a
/// plain-file or symlink shape keeps the canonical read
/// refusal that owns it.
pub fn misplaced_model_files(root: &Path) -> MisplacedModelFiles {
    const MODEL_FILE_DIR_MAX_ENTRIES: usize = 8_192;
    fn cannot_bind(name: &str, in_ai: bool, canonical: &str, stems: &[&str]) -> bool {
        if in_ai && name == canonical {
            return false;
        }
        let lower = name.to_ascii_lowercase();
        stems.iter().any(|stem| {
            lower == *stem || lower.starts_with(&format!("{stem}.")) || lower == format!("{stem}~")
        })
    }
    fn stated_error(kind: &str, canonical: &str, mut unknown: Vec<String>) -> Option<String> {
        if unknown.is_empty() {
            return None;
        }
        unknown.sort();
        let shown = unknown
            .iter()
            .take(8)
            .map(|name| format!("`{name}`"))
            .collect::<Vec<_>>()
            .join(", ");
        let more = if unknown.len() > 8 {
            format!(" and {} more", unknown.len() - 8)
        } else {
            String::new()
        };
        Some(format!(
            "{kind} file(s) that cannot bind {shown}{more}; it lives in              .ai/{canonical}; move the stated file there, or remove it"
        ))
    }
    let mut combo_unknown: Vec<String> = Vec::new();
    let mut knowledge_unknown: Vec<String> = Vec::new();
    let mut scan_error: Option<String> = None;
    for (dir, in_ai) in [(root.to_path_buf(), false), (root.join(".ai"), true)] {
        if in_ai {
            match fs::symlink_metadata(&dir) {
                Ok(meta) if meta.is_dir() && !meta.file_type().is_symlink() => {}
                _ => continue,
            }
        }
        let entries = match fs::read_dir(&dir) {
            Ok(entries) => entries,
            Err(error) if !in_ai && error.kind() == std::io::ErrorKind::NotFound => {
                continue;
            }
            Err(error) => {
                scan_error = Some(format!(
                    "cannot judge stated model files in {}: {error}; \
                     fix it or move it aside and retry",
                    dir.display()
                ));
                break;
            }
        };
        let mut scanned = 0usize;
        for entry in entries {
            scanned += 1;
            if scanned > MODEL_FILE_DIR_MAX_ENTRIES {
                scan_error = Some(format!(
                    "{} holds more than {MODEL_FILE_DIR_MAX_ENTRIES} entries; \
                     refusing to judge it as model-file state",
                    dir.display()
                ));
                break;
            }
            let entry = match entry {
                Ok(entry) => entry,
                Err(error) => {
                    scan_error = Some(format!(
                        "cannot judge stated model files in {}: {error}; \
                         fix it or move it aside and retry",
                        dir.display()
                    ));
                    break;
                }
            };
            let name = entry.file_name().to_string_lossy().into_owned();
            let shown = if in_ai {
                format!(".ai/{name}")
            } else {
                name.clone()
            };
            if cannot_bind(
                &name,
                in_ai,
                "model_combo.txt",
                &["model_combo.txt", "model-combo.txt"],
            ) {
                combo_unknown.push(shown.clone());
            }
            if cannot_bind(
                &name,
                in_ai,
                "model_knowledge.json",
                &["model_knowledge.json", "model-knowledge.json"],
            ) {
                knowledge_unknown.push(shown);
            }
        }
        if scan_error.is_some() {
            break;
        }
    }
    if let Some(error) = scan_error {
        return MisplacedModelFiles {
            combo: Some(error.clone()),
            knowledge: Some(error),
        };
    }
    MisplacedModelFiles {
        combo: stated_error("model combo", "model_combo.txt", combo_unknown),
        knowledge: stated_error("model knowledge", "model_knowledge.json", knowledge_unknown),
    }
}

/// Modes a per-mode model pin may name (ADR-421): the
/// execution modes `resolve_model` reads the pin for, not
/// the planner roles a cold agent guesses first.
const PER_MODE_MODES: [&str; 4] = ["code", "web", "chat", "debug"];

/// Judge the stated per-mode model pins a run binds
/// (ADR-421): `.ai/models/<mode>.txt` or
/// `.ai/model_<mode>.txt`. The planner reader judged only
/// those two canonical paths and read every failure as
/// absence, so a pin stated at the workspace root, under
/// a hyphen, case-variant, or backup name, for a role
/// instead of a mode, or in a canonical file that does
/// not parse or states no model, fell through to the
/// Router assignment, the combo, or the default model
/// with no surface naming it, and two canonical pins
/// naming different models silently dropped the second.
/// ADR-498: a canonical pin naming more than one model
/// or stating a combo lock is judged the same way; a pin
/// names exactly one model id.
/// Returns one named error per stated pin that cannot
/// bind, empty when every stated pin binds. A missing or
/// non-directory `.ai` states no pin this census can
/// judge inside it: the workspace checks own that shape,
/// and a root pin is still judged.
pub fn per_mode_model_errors(root: &Path) -> Vec<String> {
    per_mode_model_errors_scoped(root, None)
}

/// The ADR-421 judgement for one mode only, joined for a
/// caller that refuses a completion by name: a broken pin
/// for another mode never blocks this mode's run, while
/// the doctors judge every mode through
/// `per_mode_model_errors`.
pub fn per_mode_model_error_for(root: &Path, mode: &str) -> Option<String> {
    let errors = per_mode_model_errors_scoped(root, Some(mode));
    if errors.is_empty() {
        None
    } else {
        Some(errors.join("; "))
    }
}

fn per_mode_model_errors_scoped(root: &Path, only_mode: Option<&str>) -> Vec<String> {
    const PER_MODE_DIR_MAX_ENTRIES: usize = 8_192;
    let modes: Vec<&str> = PER_MODE_MODES
        .into_iter()
        .filter(|mode| only_mode.is_none_or(|only| only == *mode))
        .collect();
    let ai = root.join(".ai");
    let ai_is_real_dir = matches!(
        fs::symlink_metadata(&ai),
        Ok(meta) if meta.is_dir() && !meta.file_type().is_symlink()
    );
    let mut errors: Vec<String> = Vec::new();
    // Stated pins that cannot bind where they sit, in the
    // flat shapes a cold agent guesses first.
    let models_dir = ai.join("models");
    if ai_is_real_dir {
        match fs::symlink_metadata(&models_dir) {
            Ok(meta) if meta.is_dir() && !meta.file_type().is_symlink() => {}
            Ok(_) => errors.push(
                "per-mode model pin directory `.ai/models` is not a real directory; \
                 replace it with a directory holding <mode>.txt pins, or remove it"
                    .to_string(),
            ),
            Err(_) => {}
        }
    }
    for (dir, shown_prefix, in_models) in [
        (root.to_path_buf(), "", false),
        (ai.clone(), ".ai/", false),
        (models_dir.clone(), ".ai/models/", true),
    ] {
        if shown_prefix == ".ai/" && !ai_is_real_dir {
            continue;
        }
        if in_models
            && !matches!(
                fs::symlink_metadata(&dir),
                Ok(meta) if meta.is_dir() && !meta.file_type().is_symlink()
            )
        {
            continue;
        }
        let entries = match fs::read_dir(&dir) {
            Ok(entries) => entries,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => continue,
            Err(error) => {
                errors.push(format!(
                    "cannot judge stated per-mode model pins in {}: {error}; \
                     fix it or move it aside and retry",
                    dir.display()
                ));
                continue;
            }
        };
        let mut scanned = 0usize;
        for entry in entries {
            scanned += 1;
            if scanned > PER_MODE_DIR_MAX_ENTRIES {
                errors.push(format!(
                    "{} holds more than {PER_MODE_DIR_MAX_ENTRIES} entries; \
                     refusing to judge it as per-mode model pin state",
                    dir.display()
                ));
                break;
            }
            let entry = match entry {
                Ok(entry) => entry,
                Err(error) => {
                    errors.push(format!(
                        "cannot judge stated per-mode model pins in {}: {error}; \
                         fix it or move it aside and retry",
                        dir.display()
                    ));
                    break;
                }
            };
            let name = entry.file_name().to_string_lossy().into_owned();
            let shown = format!("{shown_prefix}{name}");
            let lower = name.to_ascii_lowercase();
            if in_models {
                if PER_MODE_MODES
                    .iter()
                    .any(|mode| name == format!("{mode}.txt"))
                {
                    continue;
                }
                if let Some(mode) = modes.iter().find(|mode| {
                    lower == **mode
                        || lower.starts_with(&format!("{mode}."))
                        || lower == format!("{mode}~")
                }) {
                    errors.push(format!(
                        "per-mode model file that cannot bind `{shown}`; a {mode} pin \
                         lives in .ai/models/{mode}.txt or .ai/model_{mode}.txt; \
                         move the stated file there, or remove it"
                    ));
                } else if only_mode.is_none() {
                    errors.push(format!(
                        "per-mode model file that cannot bind `{shown}`; .ai/models \
                         holds only <mode>.txt pins for {}; rename it to a mode pin, \
                         or remove it",
                        PER_MODE_MODES.join(", ")
                    ));
                }
                continue;
            }
            if shown_prefix == ".ai/"
                && modes.iter().any(|mode| name == format!("model_{mode}.txt"))
            {
                continue;
            }
            let mut judged = false;
            for mode in &modes {
                let stems = [format!("model_{mode}.txt"), format!("model-{mode}.txt")];
                if stems.iter().any(|stem| {
                    lower == *stem
                        || lower.starts_with(&format!("{stem}."))
                        || lower == format!("{stem}~")
                }) {
                    errors.push(format!(
                        "per-mode model file that cannot bind `{shown}`; a {mode} pin \
                         lives in .ai/models/{mode}.txt or .ai/model_{mode}.txt; \
                         move the stated file there, or remove it"
                    ));
                    judged = true;
                    break;
                }
            }
            if judged || shown_prefix != ".ai/" || only_mode.is_some() {
                continue;
            }
            // A pin for a name that is not a mode, stated
            // inside `.ai/` where only state lives: the
            // combo and knowledge files keep their own
            // checks and are never judged here.
            let stem = lower
                .strip_prefix("model_")
                .or_else(|| lower.strip_prefix("model-"));
            if let Some(stem) = stem {
                let stated_mode = stem.split('.').next().unwrap_or("");
                if stem.contains(".txt")
                    && !PER_MODE_MODES.contains(&stated_mode)
                    && !matches!(stated_mode, "combo" | "knowledge")
                {
                    errors.push(format!(
                        "per-mode model file that cannot bind `{shown}`; modes are \
                         {} and a pin lives in .ai/models/<mode>.txt or \
                         .ai/model_<mode>.txt; rename it to a mode pin, or remove it",
                        PER_MODE_MODES.join(", ")
                    ));
                }
            }
        }
    }
    // Canonical pins that cannot bind: unreadable, not
    // parsing, stating no model, or disagreeing with the
    // other canonical shape for the same mode.
    if ai_is_real_dir {
        for mode in &modes {
            let mut stated: Vec<(&str, String)> = Vec::new();
            let dir_pin = format!(".ai/models/{mode}.txt");
            let dir_pin_path = models_dir.join(format!("{mode}.txt"));
            if fs::symlink_metadata(&dir_pin_path).is_ok() {
                let read = if matches!(
                    fs::symlink_metadata(&models_dir),
                    Ok(meta) if meta.is_dir() && !meta.file_type().is_symlink()
                ) {
                    read_bounded_text(&dir_pin_path, MAX_COMBO_BYTES)
                } else {
                    Err(".ai/models is not a real directory".to_string())
                };
                match read {
                    Ok(text) => stated.push((".ai/models", text)),
                    Err(reason) => errors.push(format!(
                        "per-mode model file `{dir_pin}` cannot be read: {reason}; \
                         replace it with a regular file naming one model id, or remove it"
                    )),
                }
            }
            let flat_pin = format!(".ai/model_{mode}.txt");
            match read_ai_text(root, &format!("model_{mode}.txt"), MAX_COMBO_BYTES) {
                Ok(Some(text)) => stated.push((".ai", text)),
                Ok(None) => {}
                Err(reason) => errors.push(format!(
                    "per-mode model file `{flat_pin}` cannot be read: {reason}; \
                     replace it with a regular file naming one model id, or remove it"
                )),
            }
            let mut first_models: Vec<(&str, String)> = Vec::new();
            for (shape, text) in stated {
                let shown = if shape == ".ai/models" {
                    dir_pin.clone()
                } else {
                    flat_pin.clone()
                };
                match parse_combo(&text) {
                    Ok((models, locks)) => {
                        // ADR-498: a pin names exactly one
                        // model id. A second stated model or
                        // a combo lock is configuration no
                        // reader binds: resolution bound the
                        // first model line and dropped the
                        // rest, so the pin certified whole
                        // beside a statement that never took
                        // effect. Locks live in the combo
                        // file, where every lock binds.
                        let mut extra: Vec<String> = Vec::new();
                        if models.len() > 1 {
                            extra.push(format!(
                                "names {} models ({})",
                                models.len(),
                                models.join(", ")
                            ));
                        }
                        for (lock_mode, lock_model) in &locks {
                            extra.push(format!("states a lock ({lock_mode}={lock_model})"));
                        }
                        if !extra.is_empty() {
                            errors.push(format!(
                                "per-mode model file `{shown}` {}; a pin names one \
                                 model id and locks live in .ai/model_combo.txt; \
                                 keep the one model id for {mode} and remove the \
                                 rest, or remove the pin to use the Router assignment",
                                extra.join(" and ")
                            ));
                        } else {
                            match models.into_iter().next() {
                                Some(model) => first_models.push((shape, model)),
                                None => errors.push(format!(
                                    "per-mode model file `{shown}` states no model id; add one \
                                     model id line, or remove it to use the Router assignment"
                                )),
                            }
                        }
                    }
                    Err(reason) => errors.push(format!(
                        "per-mode model file `{shown}` does not parse: {reason}; fix it \
                         to name one model id, or remove it to use the Router assignment"
                    )),
                }
            }
            if first_models.len() == 2 && first_models[0].1 != first_models[1].1 {
                errors.push(format!(
                    "per-mode model files `{dir_pin}` and `{flat_pin}` name different \
                     models ({} and {}); keep one pin for {mode} and remove the other",
                    first_models[0].1, first_models[1].1
                ));
            }
        }
    }
    errors.sort();
    errors.dedup();
    errors
}

/// Judge the stated offline model files a run binds:
/// `.ai/model_combo.txt` through the strict combo parser and
/// `.ai/model_knowledge.json` through the validated knowledge
/// loader. Doctor never judged either (ADR-379): a YAML-style
/// combo line or a garbage knowledge table left both doctors
/// passing a workspace `models` then refused. An absent file
/// is the default pass (the Router assignment decides); a
/// stated file that cannot bind, or a combo stating no model
/// at all, fails by name.
pub fn model_file_checks(root: &Path) -> Vec<ModelFileCheck> {
    // ADR-418: a stated model file that cannot bind where
    // it sits fails its own check before the canonical
    // read, never an absent-file pass beside stated models.
    let misplaced = misplaced_model_files(root);
    let combo = if let Some(detail) = misplaced.combo {
        ModelFileCheck {
            name: "model_combo_valid",
            file: "model_combo.txt",
            ok: false,
            detail,
            fix: "move the stated combo to .ai/model_combo.txt, or remove it to use the Router assignment alone",
        }
    } else {
        match read_ai_text(root, "model_combo.txt", MAX_COMBO_BYTES) {
        Ok(None) => ModelFileCheck {
            name: "model_combo_valid",
            file: "model_combo.txt",
            ok: true,
            detail: "no .ai/model_combo.txt; the Router assignment decides".to_string(),
            fix: "",
        },
        Ok(Some(text)) => match parse_combo(&text) {
            Ok((models, locks)) if models.is_empty() && locks.is_empty() => ModelFileCheck {
                name: "model_combo_valid",
                file: "model_combo.txt",
                ok: false,
                detail: ".ai/model_combo.txt states no model id or lock; the offline pool is empty"
                    .to_string(),
                fix: "add one model id per line (locks are `mode=model`), or delete .ai/model_combo.txt to use the Router assignment alone",
            },
            Ok((models, locks)) => ModelFileCheck {
                name: "model_combo_valid",
                file: "model_combo.txt",
                ok: true,
                detail: format!(
                    ".ai/model_combo.txt parses ({} model(s), {} lock(s))",
                    models.len(),
                    locks.len()
                ),
                fix: "",
            },
            Err(reason) => ModelFileCheck {
                name: "model_combo_valid",
                file: "model_combo.txt",
                ok: false,
                detail: format!(".ai/model_combo.txt does not parse: {reason}"),
                fix: "fix .ai/model_combo.txt (one model id per line; locks are `mode=model`), or delete it to use the Router assignment alone",
            },
        },
        Err(reason) => ModelFileCheck {
            name: "model_combo_valid",
            file: "model_combo.txt",
            ok: false,
            detail: format!(".ai/model_combo.txt cannot be read: {reason}"),
            fix: "replace .ai/model_combo.txt with a regular file, or delete it to use the Router assignment alone",
        },
        }
    };
    let knowledge_path = root.join(".ai").join("model_knowledge.json");
    let knowledge = if let Some(detail) = misplaced.knowledge {
        ModelFileCheck {
            name: "model_knowledge_valid",
            file: "model_knowledge.json",
            ok: false,
            detail,
            fix: "move the stated table to .ai/model_knowledge.json, or remove it to drop the offline knowledge table",
        }
    } else if fs::symlink_metadata(&knowledge_path).is_err() {
        ModelFileCheck {
            name: "model_knowledge_valid",
            file: "model_knowledge.json",
            ok: true,
            detail: "no .ai/model_knowledge.json; no offline knowledge table".to_string(),
            fix: "",
        }
    } else {
        match crate::allocator::load_knowledge(root) {
            Ok(kb) => ModelFileCheck {
                name: "model_knowledge_valid",
                file: "model_knowledge.json",
                ok: true,
                detail: format!(
                    ".ai/model_knowledge.json parses ({} model(s) classified)",
                    kb.models.len()
                ),
                fix: "",
            },
            Err(reason) => ModelFileCheck {
                name: "model_knowledge_valid",
                file: "model_knowledge.json",
                ok: false,
                detail: format!(".ai/model_knowledge.json does not bind: {reason}"),
                fix:
                    "fix .ai/model_knowledge.json, or delete it to drop the offline knowledge table",
            },
        }
    };
    let mut checks = vec![combo, knowledge];
    // ADR-421: a stated per-mode pin that cannot bind
    // fails its own check, riding only on that failure so
    // a clean report keeps its exact shape.
    let per_mode_errors = per_mode_model_errors(root);
    if !per_mode_errors.is_empty() {
        checks.push(ModelFileCheck {
            name: "stated_per_mode_model_files",
            file: "models/<mode>.txt",
            ok: false,
            detail: per_mode_errors.join("; "),
            fix: "fix the named per-mode pin so it names one model id in .ai/models/<mode>.txt or .ai/model_<mode>.txt, or remove it to use the Router assignment",
        });
    }
    checks
}

/// Resolve role allocations, first querying Vibe Router, and gracefully falling
/// back to .ai/model_knowledge.json and .ai/model_combo.txt on failure.
/// An invalid combo or knowledge file is named in the source and
/// contributes nothing — never a silently partial application.
///
/// ADR-544: the probe is the one shared assignment ladder
/// (`router_client::fetch_assignment`, same resolved
/// endpoint, credentials, and budget as `up` and both
/// doctors). This legacy view used to probe assignment
/// alone for 200 ms with no credentials while the agent
/// surfaces fell back to `/v1/models` and called the same
/// gateway live, so human and agent surfaces contradicted
/// each other in the same directory and minute. Now the
/// verdict is one: `live_assignment` only when the
/// assignment endpoint returns a usable role map;
/// `catalogue_only` when `/v1/models` answers without an
/// assignment (roles below stay the labelled offline
/// defaults); `offline` otherwise.
pub fn resolve_assignment(root: &Path) -> RouterAssignment {
    // The one resolved endpoint (ADR-057). A malformed override is
    // never silently replaced by the default Router: no probe is
    // made, and the offline source below names the error.
    match crate::router_client::resolve_router_endpoint() {
        Ok(endpoint) => resolve_assignment_at(
            root,
            &endpoint.host,
            endpoint.port,
            &endpoint.assignment_path,
        ),
        Err(e) => offline_assignment(
            root,
            vec![format!("invalid router endpoint: {e}")],
            "offline",
            Some(format!("invalid router endpoint: {e}")),
            None,
        ),
    }
}

/// [`resolve_assignment`] against one stated endpoint
/// (ADR-544 test seam, the ADR-369 pattern): a test points
/// the unified probe at its fake gateway by value instead
/// of mutating the process environment.
pub fn resolve_assignment_at(
    root: &Path,
    host: &str,
    port: u16,
    assignment_path: &str,
) -> RouterAssignment {
    let probe = crate::router_client::fetch_assignment(
        host,
        port,
        assignment_path,
        &crate::router_client::RouterAuth::discover(Some(root)),
        crate::router_client::ASSIGNMENT_PROBE_TIMEOUT_MS,
    );
    match probe.status {
        crate::router_client::RouterStatus::Live => RouterAssignment {
            is_live: true,
            source: format!("Vibe Router ({host}:{port})"),
            roles: probe
                .roles
                .iter()
                .map(|role| RoleAllocation {
                    mode: role.mode.clone(),
                    model: role.model.clone(),
                    class: role
                        .class
                        .clone()
                        .unwrap_or_else(|| "router".to_string()),
                    recommended_ticket_size: role
                        .recommended_ticket_size
                        .clone()
                        .unwrap_or_else(|| "S".to_string()),
                })
                .collect(),
            recommended_ticket_sizes: probe.recommended_ticket_sizes.clone(),
            verdict: "live_assignment".to_string(),
            detail: None,
        },
        crate::router_client::RouterStatus::CatalogueOnly => offline_assignment(
            root,
            Vec::new(),
            "catalogue_only",
            probe.detail.clone(),
            Some(format!(
                "catalogue only ({}:{port}): {}; roles below are offline defaults, not a live allocation",
                host,
                probe
                    .detail
                    .as_deref()
                    .unwrap_or("GET /v1/models answered without a Router assignment")
            )),
        ),
        crate::router_client::RouterStatus::Offline => offline_assignment(
            root,
            Vec::new(),
            "offline",
            probe.detail.clone(),
            None,
        ),
    }
}

/// The offline-defaults allocation (ADR-544): seeded
/// `.ai/model_knowledge.json` / `.ai/model_combo.txt`
/// roles, always labelled offline defaults in the source,
/// with the verdict and detail of the probe that did not
/// produce a live assignment riding along.
fn offline_assignment(
    root: &Path,
    mut notes: Vec<String>,
    verdict: &str,
    detail: Option<String>,
    lead: Option<String>,
) -> RouterAssignment {
    // ADR-418: a stated model file that cannot bind where
    // it sits is named in the offline source, never dropped
    // beside the canonical file or an absent-file verdict.
    // A misplaced table beside a canonical one is named by
    // the knowledge loader below, so it is not stated twice.
    let misplaced = misplaced_model_files(root);
    if let Some(detail) = misplaced.combo {
        notes.push(detail);
    }
    if let Some(detail) = misplaced.knowledge {
        if fs::symlink_metadata(root.join(".ai").join("model_knowledge.json")).is_err() {
            notes.push(detail);
        }
    }
    let offline_source = |base: &str, notes: &[String]| -> String {
        let base = match &lead {
            Some(lead) => format!("{lead}; {base}"),
            None => base.to_string(),
        };
        if notes.is_empty() {
            base
        } else {
            format!("{base}; {}", notes.join("; "))
        }
    };

    let (combo, locks) = match read_ai_text(root, "model_combo.txt", MAX_COMBO_BYTES) {
        Ok(None) => (Vec::new(), BTreeMap::new()),
        Ok(Some(text)) => match parse_combo(&text) {
            Ok(parsed) => parsed,
            Err(reason) => {
                notes.push(format!("invalid .ai/model_combo.txt: {reason}"));
                (Vec::new(), BTreeMap::new())
            }
        },
        Err(reason) => {
            notes.push(format!("invalid .ai/model_combo.txt: {reason}"));
            (Vec::new(), BTreeMap::new())
        }
    };

    let mut default_sizes = BTreeMap::new();
    for m in PLANNER_MODES {
        default_sizes.insert((*m).to_string(), "S".to_string());
    }

    // Knowledge table through the allocator's validated loader
    // (ADR-190): bounded, regular-file only, unknown modes and
    // undeclared classes refuse. This legacy reader used to
    // re-parse the same file unbounded through symlinks and
    // invent a `workhorse` class for malformed requirements.
    let kb_path = root.join(".ai").join("model_knowledge.json");
    if fs::symlink_metadata(&kb_path).is_ok() {
        match crate::allocator::load_knowledge(root) {
            Ok(kb) => {
                let mut roles = Vec::new();
                for (mode, req) in &kb.mode_requirements {
                    // Model name: a lock wins, else the combo's first line.
                    // A role with no real model source is SKIPPED: inventing
                    // an id here (`default-<class>-model`) used to leak into
                    // machine-readable `--json status` output, where an
                    // agent would try to call a model that does not exist.
                    let Some(model) = locks.get(mode).cloned().or_else(|| combo.first().cloned())
                    else {
                        continue;
                    };
                    roles.push(RoleAllocation {
                        mode: mode.clone(),
                        model,
                        class: req.primary_class.clone(),
                        recommended_ticket_size: "S".to_string(),
                    });
                }
                if !roles.is_empty() {
                    roles.sort_by(|a, b| a.mode.cmp(&b.mode));
                    return RouterAssignment {
                        is_live: false,
                        source: offline_source(
                            "offline defaults (.ai/model_knowledge.json)",
                            &notes,
                        ),
                        roles,
                        recommended_ticket_sizes: default_sizes,
                        verdict: verdict.to_string(),
                        detail,
                    };
                }
            }
            Err(reason) => {
                notes.push(format!("invalid .ai/model_knowledge.json: {reason}"));
            }
        }
    }

    // Minimal baseline fallback when files are absent. Only roles with a
    // real model source (a combo lock) are listed — no invented ids (see
    // above). With no source at all the honest answer is zero roles.
    let modes = [
        ("boss", "flagship"),
        ("chat", "fast"),
        ("code", "coder"),
        ("debug", "reasoner"),
        ("agent", "workhorse"),
    ];

    let roles: Vec<RoleAllocation> = modes
        .iter()
        .filter_map(|(m, c)| {
            locks
                .get(*m)
                .cloned()
                .or_else(|| combo.first().cloned())
                .map(|model| RoleAllocation {
                    mode: (*m).to_string(),
                    model,
                    class: (*c).to_string(),
                    recommended_ticket_size: "S".to_string(),
                })
        })
        .collect();

    let source = if roles.is_empty() {
        offline_source("offline defaults: no models known", &notes)
    } else {
        offline_source("offline defaults (.ai/model_combo.txt)", &notes)
    };

    RouterAssignment {
        is_live: false,
        source,
        roles,
        recommended_ticket_sizes: default_sizes,
        verdict: verdict.to_string(),
        detail,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(unix)]
    #[test]
    fn symlinked_or_oversize_ai_state_fails_closed() {
        // ADR-212: seeded .ai state must not read/write outside.
        let dir = std::env::temp_dir().join(format!(
            "va-router-ai-state-symlink-test-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        let outside = dir.join("outside");
        fs::create_dir_all(&outside).unwrap();
        std::os::unix::fs::symlink(&outside, dir.join(".ai")).unwrap();
        assert!(read_ai_text(&dir, "active_task.md", AI_STATE_MAX_BYTES)
            .unwrap_err()
            .contains("symlink"));
        assert!(write_ai_text(&dir, "session.jsonl", "x", AI_SESSION_MAX_BYTES).is_err());
        let ws = crate::state::Workspace::load(&dir);
        assert!(
            ws.violation
                .as_deref()
                .is_some_and(|v| v.contains("refused")),
            "{:?}",
            ws.violation
        );
        assert_eq!(fs::read_dir(&outside).unwrap().count(), 0);
        let _ = fs::remove_dir_all(&dir);

        // Symlinked file: read/write refuse, victim untouched;
        // oversize and FIFO refuse by shape; traversal names refuse.
        let dir = std::env::temp_dir().join(format!(
            "va-router-ai-state-file-test-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(dir.join(".ai")).unwrap();
        let victim = dir.join("victim.txt");
        fs::write(&victim, "keep me\n").unwrap();
        std::os::unix::fs::symlink(&victim, dir.join(".ai/session.jsonl")).unwrap();
        assert!(read_ai_text(&dir, "session.jsonl", AI_SESSION_MAX_BYTES).is_err());
        assert!(write_ai_text(&dir, "session.jsonl", "x", AI_SESSION_MAX_BYTES).is_err());
        assert_eq!(fs::read_to_string(&victim).unwrap(), "keep me\n");
        let big = dir.join(".ai/decisions.md");
        let file = fs::File::create(&big).unwrap();
        file.set_len(AI_STATE_MAX_BYTES + 1).unwrap();
        drop(file);
        assert!(read_ai_text(&dir, "decisions.md", AI_STATE_MAX_BYTES)
            .unwrap_err()
            .contains("cap"));
        assert!(write_ai_text(&dir, "decisions.md", "x", AI_STATE_MAX_BYTES).is_err());
        let fifo = dir.join(".ai/progress.md");
        assert!(std::process::Command::new("mkfifo")
            .arg(&fifo)
            .status()
            .unwrap()
            .success());
        assert!(read_ai_text(&dir, "progress.md", AI_STATE_MAX_BYTES).is_err());
        assert!(read_ai_text(&dir, "../victim.txt", AI_STATE_MAX_BYTES).is_err());
        assert!(write_ai_text(&dir, "../victim.txt", "x", AI_STATE_MAX_BYTES).is_err());
        let _ = fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[test]
    fn workspace_source_boundary_confines_symlink_escapes() {
        // ADR-213: in-workspace symlinks resolve by design;
        // escapes, FIFO, oversize, and escaping writes refuse.
        let dir = std::env::temp_dir().join(format!(
            "va-router-source-boundary-test-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        let root = dir.join("ws");
        let outside = dir.join("outside");
        fs::create_dir_all(root.join("src")).unwrap();
        fs::create_dir_all(&outside).unwrap();
        fs::write(root.join("src/real.rs"), "fn real() {}\n").unwrap();
        fs::write(outside.join("secret.txt"), "outside\n").unwrap();
        std::os::unix::fs::symlink("real.rs", root.join("src/alias.rs")).unwrap();
        std::os::unix::fs::symlink(outside.join("secret.txt"), root.join("src/escape.rs")).unwrap();
        std::os::unix::fs::symlink(&outside, root.join("linked-out")).unwrap();
        std::os::unix::fs::symlink("src", root.join("linked-in")).unwrap();
        assert_eq!(
            read_workspace_text(&root, Path::new("src/alias.rs"), SOURCE_MAX_BYTES).unwrap(),
            "fn real() {}\n"
        );
        assert_eq!(
            read_workspace_text(&root, Path::new("linked-in/real.rs"), SOURCE_MAX_BYTES).unwrap(),
            "fn real() {}\n"
        );
        for escape in [
            "src/escape.rs",
            "linked-out/secret.txt",
            "../outside/secret.txt",
        ] {
            assert!(
                read_workspace_text(&root, Path::new(escape), SOURCE_MAX_BYTES)
                    .unwrap_err()
                    .contains("outside the workspace"),
                "{escape}"
            );
        }
        assert!(read_workspace_text(&root, Path::new("/etc/hostname"), SOURCE_MAX_BYTES).is_err());
        let fifo = root.join("src/pipe.rs");
        assert!(std::process::Command::new("mkfifo")
            .arg(&fifo)
            .status()
            .unwrap()
            .success());
        assert!(read_workspace_text(&root, Path::new("src/pipe.rs"), SOURCE_MAX_BYTES).is_err());
        let big = root.join("src/big.rs");
        let file = fs::File::create(&big).unwrap();
        file.set_len(SOURCE_MAX_BYTES + 1).unwrap();
        drop(file);
        assert!(
            read_workspace_text(&root, Path::new("src/big.rs"), SOURCE_MAX_BYTES)
                .unwrap_err()
                .contains("cap")
        );
        // Writes: escaping parent and symlinked final refuse;
        // in-workspace parent symlink lands on the real file.
        assert!(workspace_write_target(&root, Path::new("linked-out/secret.txt")).is_err());
        assert!(workspace_write_target(&root, Path::new("src/alias.rs"))
            .unwrap_err()
            .contains("symlink"));
        let target = workspace_write_target(&root, Path::new("linked-in/real.rs")).unwrap();
        assert_eq!(target, root.canonicalize().unwrap().join("src/real.rs"));
        assert_eq!(
            fs::read_to_string(outside.join("secret.txt")).unwrap(),
            "outside\n"
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn offline_fallback_without_any_model_source_lists_no_roles() {
        // No combo file, no knowledge file: the honest answer is zero
        // roles. Inventing `fallback-<class>` ids here used to leak into
        // machine-readable `--json status` output.
        let dir =
            std::env::temp_dir().join(format!("va-router-offline-test-{}", std::process::id()));
        let ai = dir.join(".ai");
        let _ = fs::create_dir_all(&ai);

        let res = resolve_assignment(&dir);
        assert!(!res.is_live);
        assert!(res.source.contains("offline"));
        assert!(res.roles.is_empty());
        assert!(res.source.contains("no models known"));
        assert!(
            res.roles.iter().all(|r| !r.model.starts_with("fallback-")),
            "must never invent fallback model ids"
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn offline_fallback_uses_the_combo_first_line() {
        let dir = std::env::temp_dir().join(format!(
            "va-router-offline-combo-test-{}",
            std::process::id()
        ));
        let ai = dir.join(".ai");
        let _ = fs::create_dir_all(&ai);
        fs::write(
            ai.join("model_combo.txt"),
            "real-model-one\nreal-model-two\n",
        )
        .unwrap();

        let res = resolve_assignment(&dir);
        assert!(!res.is_live);
        assert!(!res.roles.is_empty());
        assert!(res.roles.iter().any(|r| r.mode == "code"));
        assert!(
            res.roles.iter().all(|r| r.model == "real-model-one"),
            "every role must name the real combo model, got: {:?}",
            res.roles
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn offline_fallback_honours_combo_locks_per_role() {
        let dir = std::env::temp_dir().join(format!(
            "va-router-offline-lock-test-{}",
            std::process::id()
        ));
        let ai = dir.join(".ai");
        let _ = fs::create_dir_all(&ai);
        fs::write(
            ai.join("model_combo.txt"),
            "plain-model\nboss=locked-boss-model\n",
        )
        .unwrap();

        let res = resolve_assignment(&dir);
        assert!(!res.is_live);
        let boss = res.roles.iter().find(|r| r.mode == "boss").unwrap();
        assert_eq!(boss.model, "locked-boss-model");
        let code = res.roles.iter().find(|r| r.mode == "code").unwrap();
        assert_eq!(code.model, "plain-model");

        let _ = fs::remove_dir_all(&dir);
    }
    #[test]
    fn misplaced_model_files_fail_checks_instead_of_absent() {
        // ADR-418: a stated combo or knowledge table at the
        // workspace root, or under a hyphen, case-variant, or
        // backup name inside `.ai/`, used to read as absent,
        // so doctor certified the Router assignment and no
        // offline table while the stated models never bound,
        // even beside coherent canonical files read as the
        // whole. The seeded example combo states an example,
        // never a misplaced combo.
        let dir = std::env::temp_dir().join(format!(
            "va-router-misplaced-model-files-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        let ai = dir.join(".ai");
        fs::create_dir_all(&ai).unwrap();
        fs::write(ai.join("model_combo.txt"), "real-model\n").unwrap();
        fs::write(ai.join("model_combo.example.txt"), "example-model\n").unwrap();
        fs::write(
            ai.join("model_knowledge.json"),
            r#"{"classes":{"fast":"f","reasoner":"r","coder":"c","flagship":"g","workhorse":"w"},"mode_requirements":{"chat":{"primary_class":"fast","fallback_classes":[]}},"models":[{"name":"M","aliases":["m1"],"class":"fast","context_tokens":128000}]}"#,
        )
        .unwrap();
        fs::write(ai.join("notes.txt"), "stray").unwrap();
        let checks = model_file_checks(&dir);
        assert!(checks.iter().all(|check| check.ok));
        for (stated, check_name, shown) in [
            ("model_combo.txt", "model_combo_valid", "`model_combo.txt`"),
            (
                ".ai/model-combo.txt",
                "model_combo_valid",
                "`.ai/model-combo.txt`",
            ),
            (
                ".ai/Model_Combo.TXT",
                "model_combo_valid",
                "`.ai/Model_Combo.TXT`",
            ),
            (
                ".ai/model_combo.txt.bak",
                "model_combo_valid",
                "`.ai/model_combo.txt.bak`",
            ),
            (
                "model_knowledge.json",
                "model_knowledge_valid",
                "`model_knowledge.json`",
            ),
            (
                ".ai/model-knowledge.json",
                "model_knowledge_valid",
                "`.ai/model-knowledge.json`",
            ),
            (
                ".ai/Model_Knowledge.JSON",
                "model_knowledge_valid",
                "`.ai/Model_Knowledge.JSON`",
            ),
            (
                ".ai/model_knowledge.json.bak",
                "model_knowledge_valid",
                "`.ai/model_knowledge.json.bak`",
            ),
        ] {
            // On a case-insensitive filesystem a case-variant
            // name inside .ai/ is the canonical file itself.
            if cfg!(windows)
                && stated.to_ascii_lowercase().starts_with(".ai/")
                && stated != stated.to_ascii_lowercase()
                && !stated.contains('-')
                && !stated.contains(".bak")
            {
                continue;
            }
            fs::write(dir.join(stated), "stated").unwrap();
            let checks = model_file_checks(&dir);
            let check = checks
                .iter()
                .find(|check| check.name == check_name)
                .unwrap();
            assert!(!check.ok, "{stated} -> {}", check.detail);
            assert!(check.detail.contains(shown), "{stated} -> {}", check.detail);
            let resolved = resolve_assignment(&dir);
            assert!(
                resolved.source.contains(shown),
                "{stated} -> {}",
                resolved.source
            );
            if check_name == "model_knowledge_valid" {
                let err = crate::allocator::load_knowledge(&dir).unwrap_err();
                assert!(err.contains(shown), "{stated} -> {err}");
            }
            fs::remove_file(dir.join(stated)).unwrap();
        }
        // A folder wearing a misplaced name states a file too.
        fs::create_dir(ai.join("model-combo.txt")).unwrap();
        let checks = model_file_checks(&dir);
        assert!(!checks[0].ok, "{}", checks[0].detail);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn stated_per_mode_model_pin_refuses_instead_of_falling_through() {
        // ADR-421: a stated per-mode pin that cannot bind
        // used to read as absent, so resolution fell
        // through to the Router assignment, the combo, or
        // the default model and both doctors certified the
        // workspace, even beside a coherent canonical pin
        // read as the whole. The combo and its example keep
        // their own checks and state no pin.
        let dir = std::env::temp_dir().join(format!(
            "va-router-per-mode-model-pin-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        let ai = dir.join(".ai");
        fs::create_dir_all(ai.join("models")).unwrap();
        fs::write(ai.join("model_combo.txt"), "combo-model\n").unwrap();
        fs::write(ai.join("model_combo.example.txt"), "example-model\n").unwrap();
        fs::write(ai.join("models").join("code.txt"), "pinned-model\n").unwrap();
        assert!(per_mode_model_errors(&dir).is_empty());
        assert!(model_file_checks(&dir).iter().all(|check| check.ok));
        for stated in [
            "model_code.txt",
            ".ai/model-code.txt",
            ".ai/Model_Code.TXT",
            ".ai/model_code.txt.bak",
            ".ai/models/Code.TXT",
            ".ai/models/code.txt.bak",
            ".ai/models/code.md",
            ".ai/model_boss.txt",
            ".ai/models/boss.txt",
            ".ai/models/notes.txt",
        ] {
            // On a case-insensitive filesystem a case-variant
            // name inside .ai/ is the canonical file itself.
            if cfg!(windows)
                && stated.to_ascii_lowercase().starts_with(".ai/")
                && stated != stated.to_ascii_lowercase()
                && !stated.contains('-')
                && !stated.contains(".bak")
            {
                continue;
            }
            fs::write(dir.join(stated), "other-model\n").unwrap();
            let errors = per_mode_model_errors(&dir);
            assert!(
                errors
                    .iter()
                    .any(|error| error.contains(&format!("`{stated}`"))),
                "{stated} -> {errors:?}"
            );
            let checks = model_file_checks(&dir);
            let check = checks
                .iter()
                .find(|check| check.name == "stated_per_mode_model_files")
                .unwrap();
            assert!(!check.ok, "{stated} -> {}", check.detail);
            fs::remove_file(dir.join(stated)).unwrap();
        }
        // A canonical pin that does not parse, states no
        // model, or disagrees with the other canonical
        // shape refuses by name instead of falling through.
        fs::write(ai.join("models").join("code.txt"), "not a model id\n").unwrap();
        let errors = per_mode_model_errors(&dir);
        assert!(
            errors
                .iter()
                .any(|error| error.contains("`.ai/models/code.txt` does not parse")),
            "{errors:?}"
        );
        assert!(per_mode_model_error_for(&dir, "code").is_some());
        assert!(per_mode_model_error_for(&dir, "chat").is_none());
        fs::write(ai.join("models").join("code.txt"), "# no model here\n").unwrap();
        let errors = per_mode_model_errors(&dir);
        assert!(
            errors
                .iter()
                .any(|error| error.contains("`.ai/models/code.txt` states no model id")),
            "{errors:?}"
        );
        fs::write(ai.join("models").join("code.txt"), "pinned-model\n").unwrap();
        fs::write(ai.join("model_code.txt"), "other-model\n").unwrap();
        let errors = per_mode_model_errors(&dir);
        assert!(
            errors.iter().any(|error| {
                error.contains("name different models")
                    && error.contains("pinned-model")
                    && error.contains("other-model")
            }),
            "{errors:?}"
        );
        fs::write(ai.join("model_code.txt"), "pinned-model\n").unwrap();
        assert!(per_mode_model_errors(&dir).is_empty());
        // A folder wearing a canonical pin name states a
        // pin that cannot bind.
        fs::remove_file(ai.join("model_code.txt")).unwrap();
        fs::create_dir(ai.join("model_chat.txt")).unwrap();
        let errors = per_mode_model_errors(&dir);
        assert!(
            errors
                .iter()
                .any(|error| error.contains("`.ai/model_chat.txt` cannot be read")),
            "{errors:?}"
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn per_mode_pin_stating_more_than_one_model_or_a_lock_refuses() {
        // ADR-498: a canonical pin naming a second model or
        // a combo lock stated configuration no reader binds:
        // resolution bound the first model line and both
        // doctors certified the pin whole, so the operator's
        // second statement vanished without a surface naming
        // it. A pin names exactly one model id; locks live
        // in the combo file.
        let dir = std::env::temp_dir().join(format!(
            "va-router-per-mode-pin-extra-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        let ai = dir.join(".ai");
        fs::create_dir_all(ai.join("models")).unwrap();
        let pin = ai.join("models").join("code.txt");
        fs::write(&pin, "pinned-model\n").unwrap();
        assert!(per_mode_model_errors(&dir).is_empty());
        for (stated, named) in [
            (
                "pinned-model\nsecond-model\n",
                "names 2 models (pinned-model, second-model)",
            ),
            (
                "boss=locked-model\npinned-model\n",
                "states a lock (boss=locked-model)",
            ),
            (
                "pinned-model\nsecond-model\nboss=locked-model\n",
                "names 2 models (pinned-model, second-model)",
            ),
        ] {
            fs::write(&pin, stated).unwrap();
            let errors = per_mode_model_errors(&dir);
            assert!(
                errors.iter().any(|error| {
                    error.contains("`.ai/models/code.txt`") && error.contains(named)
                }),
                "{stated:?} -> {errors:?}"
            );
            assert!(per_mode_model_error_for(&dir, "code").is_some());
            assert!(per_mode_model_error_for(&dir, "chat").is_none());
            let checks = model_file_checks(&dir);
            let check = checks
                .iter()
                .find(|check| check.name == "stated_per_mode_model_files")
                .unwrap();
            assert!(!check.ok, "{stated:?} -> {}", check.detail);
        }
        // The flat canonical shape is judged the same way,
        // and one model stated with comments still binds.
        fs::write(&pin, "# the code pin\npinned-model # chosen\n").unwrap();
        fs::write(ai.join("model_code.txt"), "pinned-model\nother-model\n").unwrap();
        let errors = per_mode_model_errors(&dir);
        assert!(
            errors.iter().any(|error| {
                error.contains("`.ai/model_code.txt`")
                    && error.contains("names 2 models (pinned-model, other-model)")
            }),
            "{errors:?}"
        );
        fs::remove_file(ai.join("model_code.txt")).unwrap();
        assert!(per_mode_model_errors(&dir).is_empty());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn live_assignment_refuses_hostile_payloads() {
        // ADR-192: duplicate canonical modes, invented `unknown`
        // models, blank/control ids, and malformed sizes used to
        // apply silently in the legacy client.
        for body in [
            r#"{"roles":{"boss":"m1","Boss":"m2"}}"#,
            r#"{"roles":{"hermes":"m1","agent":"m2"}}"#,
            r#"{"roles":{"boss":{"class":"flagship"}}}"#,
            r#"{"roles":{"boss":"  "}}"#,
            "{\"roles\":{\"boss\":\"m\\u001b[2J\"}}",
            r#"{"roles":{"boss":42}}"#,
            r#"{"roles":{"boss":{"model":"m","class":""}}}"#,
            r#"{"roles":{"boss":"m"},"recommended_ticket_sizes":{"boss":"huge"}}"#,
            r#"{"roles":{"boss":"m"},"recommended_ticket_sizes":{"hermes":"S","agent":"L"}}"#,
            r#"{"roles":{"mystery":"m"}}"#,
            r#"{"roles":{}}"#,
        ] {
            assert!(
                parse_live_assignment("127.0.0.1", 20128, body).is_none(),
                "{body}"
            );
        }
        let ok = parse_live_assignment(
            "127.0.0.1",
            20128,
            r#"{"roles":{"hermes":{"id":"docs-model","recommended_ticket_size":"m"},"code":"coder-model","mystery":"ignored"},"recommended_ticket_sizes":{"code":"S"}}"#,
        )
        .expect("valid payload");
        assert!(ok.is_live);
        assert_eq!(ok.roles.len(), 2);
        let agent = ok.roles.iter().find(|r| r.mode == "agent").unwrap();
        assert_eq!(agent.model, "docs-model");
        assert_eq!(agent.recommended_ticket_size, "M");
    }

    #[test]
    fn live_assignment_alias_conflicts_fail_closed() {
        // ADR-296: the legacy live parser kept the same silent
        // alias precedence parse_assignment did; disagreeing
        // copies refuse, agreeing copies parse.
        for body in [
            r#"{"roles":{"code":"a"},"assignments":{"code":"b"}}"#,
            r#"{"roles":{"code":{"model":"a","id":"b"}}}"#,
            r#"{"roles":{"code":{"model":"a","recommended_ticket_size":"S","ticket_size":"L"}}}"#,
            r#"{"roles":{"code":"a"},"recommended_ticket_sizes":{"code":"S"},"ticket_sizes":{"code":"L"}}"#,
        ] {
            assert!(
                parse_live_assignment("127.0.0.1", 20128, body).is_none(),
                "{body}"
            );
        }
        let agreed = parse_live_assignment(
            "127.0.0.1",
            20128,
            r#"{"roles":{"code":{"model":"a","name":"a"}},"assignments":{"code":{"model":"a","name":"a"}}}"#,
        )
        .expect("agreeing aliases parse");
        assert_eq!(agreed.roles[0].model, "a");
    }

    #[test]
    fn combo_parser_fails_closed_on_bad_locks() {
        for text in [
            "boss=\n",
            "judge=model\n",
            "boss=a\nboss=b\n",
            "hermes=a\nagent=b\n",
            "=model\n",
            "boss = \u{1b}[2J\n",
        ] {
            assert!(parse_combo(text).is_err(), "{text:?}");
        }
        let (combo, locks) =
            parse_combo("\u{feff}plain-model # comment\nboss = locked-model\nplain-model\n")
                .expect("valid combo");
        assert_eq!(combo, vec!["plain-model".to_string()]);
        assert_eq!(locks.get("boss").map(String::as_str), Some("locked-model"));
    }

    #[test]
    fn combo_model_ids_are_one_token_never_whitespace() {
        // ADR-378: every other model-id boundary refuses
        // whitespace (agent_roles, desktop --model), but the
        // combo parser accepted it, so a stranger's YAML-style
        // `boss: some-model` line became a model literally
        // named "boss: some-model" assigned to every role at
        // success. A whitespace-bearing id refuses the whole
        // file by line, plain and lock alike; ordinary ids
        // with slashes and colons survive.
        for text in [
            "hello world\n",
            "boss: some-model\n",
            "boss=hello world\n",
            "real-model\ntwo words\n",
            "tab\tseparated\n",
        ] {
            let err = parse_combo(text).unwrap_err();
            assert!(err.contains("whitespace"), "{text:?}: {err}");
        }
        let (combo, locks) =
            parse_combo("vendor/model:free\nboss=vendor/model:free\n").expect("valid combo");
        assert_eq!(combo, vec!["vendor/model:free".to_string()]);
        assert_eq!(
            locks.get("boss").map(String::as_str),
            Some("vendor/model:free")
        );
    }

    #[test]
    fn resolve_names_an_invalid_combo_and_uses_nothing_from_it() {
        let dir =
            std::env::temp_dir().join(format!("va-router-invalid-combo-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let ai = dir.join(".ai");
        fs::create_dir_all(&ai).unwrap();
        fs::write(ai.join("model_combo.txt"), "real-model\nboss=\n").unwrap();
        let res = resolve_assignment(&dir);
        assert!(!res.is_live);
        assert!(
            res.source.contains("invalid .ai/model_combo.txt"),
            "{}",
            res.source
        );
        assert!(res.roles.is_empty(), "{:?}", res.roles);
        let _ = fs::remove_dir_all(&dir);
    }
}
