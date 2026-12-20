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
}

impl Default for RouterAssignment {
    fn default() -> Self {
        Self {
            is_live: false,
            source: "offline (default)".to_string(),
            roles: Vec::new(),
            recommended_ticket_sizes: BTreeMap::new(),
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
    !model.trim().is_empty() && model.len() <= 512 && !model.chars().any(|c| c.is_control())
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
    let val: serde_json::Value = serde_json::from_str(body.trim()).ok()?;

    // If router advises offline fallback, honor it immediately
    if val
        .get("offline_fallback_recommended")
        .and_then(|v| v.as_bool())
        == Some(true)
    {
        return None;
    }

    let raw_roles = val.get("roles").or_else(|| val.get("assignments"))?;
    let raw_roles_obj = raw_roles.as_object()?;
    if raw_roles_obj.is_empty() {
        return None;
    }

    let raw_sizes = val
        .get("recommended_ticket_sizes")
        .or_else(|| val.get("ticket_sizes"));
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
            let m = obj
                .get("model")
                .or_else(|| obj.get("name"))
                .or_else(|| obj.get("id"))
                .and_then(|v| v.as_str())?
                .trim()
                .to_string();
            let c = match obj.get("class") {
                None => "router".to_string(),
                Some(v) => v.as_str()?.trim().to_string(),
            };
            let size = match obj
                .get("recommended_ticket_size")
                .or_else(|| obj.get("ticket_size"))
            {
                None => None,
                Some(v) => Some(v.as_str()?.to_string()),
            };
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

/// Read a small `.ai` text file bounded, regular-file only, with
/// a symlinked `.ai` or file refused. `Ok(None)` is absence.
pub fn read_ai_text(root: &Path, name: &str, cap: u64) -> Result<Option<String>, String> {
    let ai = root.join(".ai");
    if let Ok(meta) = fs::symlink_metadata(&ai) {
        if meta.file_type().is_symlink() {
            return Err(format!("{} is a symlink", ai.display()));
        }
    }
    let path = ai.join(name);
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
    fs::read_to_string(&path)
        .map(Some)
        .map_err(|e| format!("cannot read {}: {e}", path.display()))
}

/// Parse `.ai/model_combo.txt`: plain model ids plus
/// `mode=model` locks. Fail-closed (ADR-192): a blank lock
/// model, an unknown lock mode, a duplicate lock (including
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
                    "line {}: lock for {mode} has no usable model id",
                    index + 1
                ));
            }
            if locks.insert(mode.clone(), model.to_string()).is_some() {
                return Err(format!("line {}: duplicate lock for {mode}", index + 1));
            }
        } else {
            if !usable_model_id(clean) {
                return Err(format!("line {}: no usable model id", index + 1));
            }
            if !combo.iter().any(|m| m == clean) {
                combo.push(clean.to_string());
            }
        }
    }
    Ok((combo, locks))
}

/// Resolve role allocations, first querying Vibe Router, and gracefully falling
/// back to .ai/model_knowledge.json and .ai/model_combo.txt on failure.
/// An invalid combo or knowledge file is named in the source and
/// contributes nothing — never a silently partial application.
pub fn resolve_assignment(root: &Path) -> RouterAssignment {
    // The one resolved endpoint (ADR-057). A malformed override is
    // never silently replaced by the default Router: no probe is
    // made, and the offline source below names the error.
    let endpoint_error = match crate::router_client::resolve_router_endpoint() {
        Ok(endpoint) => {
            // Fast probe with 200ms timeout so offline workspaces don't lag
            if let Some(live) = fetch_live_assignment(
                &endpoint.host,
                endpoint.port,
                &endpoint.assignment_path,
                Duration::from_millis(200),
            ) {
                return live;
            }
            None
        }
        Err(e) => Some(e),
    };
    let mut notes: Vec<String> = Vec::new();
    if let Some(e) = &endpoint_error {
        notes.push(format!("invalid router endpoint: {e}"));
    }
    let offline_source = |base: &str, notes: &[String]| -> String {
        if notes.is_empty() {
            base.to_string()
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
                        source: offline_source("offline (.ai/model_knowledge.json)", &notes),
                        roles,
                        recommended_ticket_sizes: default_sizes,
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
        offline_source("offline (default): no models known", &notes)
    } else {
        offline_source("offline (default)", &notes)
    };

    RouterAssignment {
        is_live: false,
        source,
        roles,
        recommended_ticket_sizes: default_sizes,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn offline_fallback_without_any_model_source_lists_no_roles() {
        // No combo file, no knowledge file: the honest answer is zero
        // roles. Inventing `fallback-<class>` ids here used to leak into
        // machine-readable `--json status` output.
        let dir = std::env::temp_dir().join("va-router-offline-test");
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
        let dir = std::env::temp_dir().join("va-router-offline-combo-test");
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
        let dir = std::env::temp_dir().join("va-router-offline-lock-test");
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
