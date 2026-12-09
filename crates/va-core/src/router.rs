//! Vibe Router assignment client with offline fallback.
//! Queries http://127.0.0.1:20128/v1/assignment (public) or falls back to
//! .ai/model_knowledge.json and .ai/model_combo.txt.

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs;
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream, ToSocketAddrs};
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

/// Attempt to fetch dynamic role allocations from Vibe Router via HTTP 1.1 GET.
/// Uses standard library TcpStream for zero extra dependencies and fast timeout.
/// Non-2xx answers on a custom path fall back to the public `/v1/assignment`
/// before giving up (the `/api` alias is admin-key guarded).
pub fn fetch_live_assignment(
    host: &str,
    port: u16,
    path: &str,
    timeout: Duration,
) -> Option<RouterAssignment> {
    let addrs: Vec<SocketAddr> = format!("{}:{}", host, port)
        .to_socket_addrs()
        .ok()?
        .collect();
    if addrs.is_empty() {
        return None;
    }

    let get = |req_path: &str| -> Option<(u16, String)> {
        let mut stream = TcpStream::connect_timeout(&addrs[0], timeout).ok()?;
        stream.set_read_timeout(Some(timeout)).ok()?;
        stream.set_write_timeout(Some(timeout)).ok()?;
        let request = format!(
            "GET {} HTTP/1.1\r\nHost: {}:{}\r\nUser-Agent: vibe-assembly-control/1.2.0\r\nAccept: application/json\r\nConnection: close\r\n\r\n",
            req_path, host, port
        );
        stream.write_all(request.as_bytes()).ok()?;
        let mut response = Vec::new();
        let _ = stream.read_to_end(&mut response);
        let text = String::from_utf8_lossy(&response);
        let (header_part, body_part) = text.split_once("\r\n\r\n")?;
        let status = header_part
            .lines()
            .next()?
            .split_whitespace()
            .nth(1)?
            .parse::<u16>()
            .ok()?;
        Some((status, body_part.to_string()))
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
    let mut sizes = BTreeMap::new();
    if let Some(s_obj) = raw_sizes.and_then(|v| v.as_object()) {
        for (k, v) in s_obj {
            if let Some(s) = v.as_str() {
                sizes.insert(canonical_mode(k), s.to_string());
            }
        }
    } else if let Some(s_str) = raw_sizes.and_then(|v| v.as_str()) {
        for m in &["boss", "code", "debug", "chat", "agent"] {
            sizes.insert((*m).to_string(), s_str.to_string());
        }
    }

    let mut roles = Vec::new();
    for (mode, r_val) in raw_roles_obj {
        let (model, class) = if let Some(s) = r_val.as_str() {
            (s.to_string(), "router".to_string())
        } else if let Some(obj) = r_val.as_object() {
            let m = obj
                .get("model")
                .or_else(|| obj.get("name"))
                .and_then(|v| v.as_str())
                .unwrap_or("unknown")
                .to_string();
            let c = obj
                .get("class")
                .and_then(|v| v.as_str())
                .unwrap_or("router")
                .to_string();
            (m, c)
        } else {
            continue;
        };

        let mode_norm = canonical_mode(mode);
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
    let m = mode.to_lowercase();
    if m == "hermes" {
        "agent".to_string()
    } else {
        m
    }
}

/// Resolve role allocations, first querying Vibe Router, and gracefully falling
/// back to .ai/model_knowledge.json and .ai/model_combo.txt on failure.
pub fn resolve_assignment(root: &Path) -> RouterAssignment {
    let (host, port, path) = parse_env_router_endpoint();

    // Fast probe with 200ms timeout so offline workspaces don't lag
    if let Some(live) = fetch_live_assignment(&host, port, &path, Duration::from_millis(200)) {
        return live;
    }

    // Offline fallback using local knowledge base and combo
    let ai_dir = root.join(".ai");
    let kb_path = ai_dir.join("model_knowledge.json");
    let combo_path = ai_dir.join("model_combo.txt");

    let mut combo = Vec::new();
    let mut locks: BTreeMap<String, String> = BTreeMap::new();

    if let Ok(combo_text) = fs::read_to_string(&combo_path) {
        for line in combo_text.lines() {
            let t = line.trim();
            if t.is_empty() || t.starts_with('#') {
                continue;
            }
            let clean = if let Some(h) = t.find('#') {
                t[..h].trim()
            } else {
                t
            };
            if clean.is_empty() {
                continue;
            }
            if let Some((mode, model)) = clean.split_once('=') {
                locks.insert(canonical_mode(mode.trim()), model.trim().to_string());
            } else {
                combo.push(clean.to_string());
            }
        }
    }

    let mut default_sizes = BTreeMap::new();
    for m in &["boss", "code", "debug", "chat", "agent"] {
        default_sizes.insert((*m).to_string(), "S".to_string());
    }

    // Try parsing model_knowledge.json
    if let Ok(kb_raw) = fs::read_to_string(&kb_path) {
        if let Ok(kb) = serde_json::from_str::<serde_json::Value>(&kb_raw) {
            let mut roles = Vec::new();
            if let Some(reqs) = kb.get("mode_requirements").and_then(|v| v.as_object()) {
                for (mode, req) in reqs {
                    let mode_norm = canonical_mode(mode);
                    let primary_class = req
                        .get("primary_class")
                        .and_then(|v| v.as_str())
                        .unwrap_or("workhorse");

                    // Model name: a lock wins, else the combo's first line.
                    // A role with no real model source is SKIPPED: inventing
                    // an id here (`default-<class>-model`) used to leak into
                    // machine-readable `--json status` output, where an
                    // agent would try to call a model that does not exist.
                    let Some(model) = locks
                        .get(&mode_norm)
                        .cloned()
                        .or_else(|| combo.first().cloned())
                    else {
                        continue;
                    };

                    roles.push(RoleAllocation {
                        mode: mode_norm,
                        model,
                        class: primary_class.to_string(),
                        recommended_ticket_size: "S".to_string(),
                    });
                }
            }

            if !roles.is_empty() {
                return RouterAssignment {
                    is_live: false,
                    source: "offline (.ai/model_knowledge.json)".to_string(),
                    roles,
                    recommended_ticket_sizes: default_sizes,
                };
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
        "offline (default): no models known".to_string()
    } else {
        "offline (default)".to_string()
    };

    RouterAssignment {
        is_live: false,
        source,
        roles,
        recommended_ticket_sizes: default_sizes,
    }
}

/// Resolve the router endpoint from the environment: `VIBE_ROUTER_HOST`,
/// `VIBE_ROUTER_PORT`, `VIBE_ROUTER_PATH` first, then a full
/// `VIBE_ROUTER_URL`, then the public-assignment defaults.
pub fn parse_env_router_endpoint() -> (String, u16, String) {
    let host = std::env::var("VIBE_ROUTER_HOST")
        .ok()
        .filter(|h| !h.trim().is_empty());
    let port = std::env::var("VIBE_ROUTER_PORT")
        .ok()
        .and_then(|p| p.parse::<u16>().ok());
    let path = std::env::var("VIBE_ROUTER_PATH")
        .ok()
        .filter(|p| !p.trim().is_empty());
    if host.is_some() || port.is_some() || path.is_some() {
        return (
            host.unwrap_or_else(|| DEFAULT_ROUTER_HOST.to_string()),
            port.unwrap_or(DEFAULT_ROUTER_PORT),
            path.unwrap_or_else(|| DEFAULT_ROUTER_PATH.to_string()),
        );
    }
    if let Ok(url) = std::env::var("VIBE_ROUTER_URL") {
        if let Some(after) = url.strip_prefix("http://") {
            let (host_port, path) = after.split_once('/').unwrap_or((after, "v1/assignment"));
            let path = format!("/{}", path);
            if let Some((h, p)) = host_port.split_once(':') {
                if let Ok(port) = p.parse::<u16>() {
                    return (h.to_string(), port, path);
                }
            } else {
                return (host_port.to_string(), 80, path);
            }
        }
    }
    (
        DEFAULT_ROUTER_HOST.to_string(),
        DEFAULT_ROUTER_PORT,
        DEFAULT_ROUTER_PATH.to_string(),
    )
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
}
