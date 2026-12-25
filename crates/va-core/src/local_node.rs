//! Vibe Local inference node client: HTTP probe, LAN UDP discovery, and
//! zero-cost local telemetry.
//!
//! Vibe Local serves an OpenAI-compatible API on `127.0.0.1:20129` and
//! announces itself (and LAN Pocket Workers) over UDP on port `20131`.
//! Everything here is dependency-free `std::net` so the workspace stays
//! offline-buildable.
//!
//! The node is an *optional* provider (ADR-113): Assembly runs fully
//! without it, detection only ever produces an offer, and the user's
//! accept/decline answer persists in `.ai/local_node.json` so a decline
//! is remembered across restarts and surfaces. Local models join the
//! pool, the desktop catalogue, and role-map routing only after an
//! explicit accept — never silently. A role-map entry names a local
//! model as `local:<model-id>` so the target endpoint is stated in the
//! map itself, not guessed from an id collision with the Router.

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::io::Write;
use std::net::{IpAddr, TcpStream, ToSocketAddrs, UdpSocket};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use crate::model_profile::{parse_param_billions, ModelSignals, StrengthTier};

pub const DEFAULT_LOCAL_HOST: &str = "127.0.0.1";
pub const DEFAULT_LOCAL_PORT: u16 = 20129;
pub const DEFAULT_DISCOVERY_PORT: u16 = 20131;
/// Datagram payload workers answer to; anything else is ignored.
pub const DISCOVERY_MAGIC: &str = "VIBE_DISCOVER_V1";
pub const DEFAULT_PROBE_TIMEOUT_MS: u64 = 400;

/// A reachable Vibe Local node or an announced LAN Pocket Worker.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LocalNodeStatus {
    pub host: String,
    pub port: u16,
    /// Base URL, e.g. `http://127.0.0.1:20129`.
    pub endpoint: String,
    pub reachable: bool,
    pub models: Vec<String>,
    /// `vulkan`, `cuda`, or `cpu` when the node reports one.
    pub backend: Option<String>,
    pub device: Option<String>,
    /// True when the node was discovered over LAN UDP rather than probed
    /// directly on this machine.
    pub lan: bool,
    /// Measured `GET /v1/models` round-trip in milliseconds (ADR-113
    /// health badge). `None` when no probe measured it — an announced
    /// worker whose HTTP enrichment failed, or a record written before
    /// this field existed. Never invented.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub latency_ms: Option<u64>,
}

/// `host:port` authority with IPv6 literals bracketed, usable in a
/// URL, a `Host:` header, and a socket-address string alike
/// (ADR-185: a bare `::1` produced `http://::1:20129`, which
/// neither parses nor dials).
pub fn host_port_authority(host: &str, port: u16) -> String {
    let host = host.trim();
    let bare = host
        .strip_prefix('[')
        .and_then(|h| h.strip_suffix(']'))
        .unwrap_or(host);
    if bare.contains(':') {
        format!("[{bare}]:{port}")
    } else {
        format!("{bare}:{port}")
    }
}

/// Whether a host string is dialable/displayable: an IP literal or a
/// plain hostname. Anything with whitespace, controls, or URL
/// structure is refused before it reaches a socket or a header.
pub fn usable_host(host: &str) -> bool {
    let host = host.trim();
    let bare = host
        .strip_prefix('[')
        .and_then(|h| h.strip_suffix(']'))
        .unwrap_or(host);
    bare.parse::<IpAddr>().is_ok()
        || (!bare.is_empty()
            && bare.len() <= 253
            && !bare.starts_with(['.', '-'])
            && !bare.ends_with(['.', '-'])
            && !bare.contains("..")
            && bare
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '-' | '_')))
}

/// Resolve the local node endpoint from the environment
/// (ADR-205): `VIBE_LOCAL_HOST` / `VIBE_LOCAL_PORT`, empty or
/// whitespace counts as unset, a bracketed IPv6 host is
/// unbracketed for storage ([`host_port_authority`] re-brackets
/// on use). A set-but-malformed value is an error naming the
/// variable and the offending value, never a silent fallback
/// to the default: a typo'd port used to probe (and send the
/// local token to) whatever answered on 127.0.0.1:20129, the
/// same fail-open shape ADR-057 killed for the Router.
pub fn resolve_local_endpoint() -> Result<(String, u16), String> {
    resolve_local_endpoint_from(&env_value)
}

/// The pure core of [`resolve_local_endpoint`]: `get` reads one
/// variable by name (`None` = unset, `Err` = not valid UTF-8).
pub fn resolve_local_endpoint_from(
    get: &dyn Fn(&str) -> Result<Option<String>, String>,
) -> Result<(String, u16), String> {
    let host = match env_trimmed(get, "VIBE_LOCAL_HOST")? {
        None => DEFAULT_LOCAL_HOST.to_string(),
        Some(raw) => {
            let bare = raw
                .strip_prefix('[')
                .and_then(|h| h.strip_suffix(']'))
                .unwrap_or(&raw);
            if !usable_host(bare) {
                return Err(format!(
                    "invalid VIBE_LOCAL_HOST `{raw}`: expected a bare host name or IP                      (default {DEFAULT_LOCAL_HOST})"
                ));
            }
            bare.to_string()
        }
    };
    let port = match env_trimmed(get, "VIBE_LOCAL_PORT")? {
        None => DEFAULT_LOCAL_PORT,
        Some(raw) => parse_env_port("VIBE_LOCAL_PORT", &raw, DEFAULT_LOCAL_PORT)?,
    };
    Ok((host, port))
}

/// Resolve the LAN discovery port from the environment
/// (ADR-205): same fail-closed rule as the endpoint.
pub fn resolve_discovery_port() -> Result<u16, String> {
    resolve_discovery_port_from(&env_value)
}

/// The pure core of [`resolve_discovery_port`].
pub fn resolve_discovery_port_from(
    get: &dyn Fn(&str) -> Result<Option<String>, String>,
) -> Result<u16, String> {
    match env_trimmed(get, "VIBE_LOCAL_DISCOVERY_PORT")? {
        None => Ok(DEFAULT_DISCOVERY_PORT),
        Some(raw) => parse_env_port("VIBE_LOCAL_DISCOVERY_PORT", &raw, DEFAULT_DISCOVERY_PORT),
    }
}

fn env_value(name: &str) -> Result<Option<String>, String> {
    match std::env::var_os(name) {
        None => Ok(None),
        Some(value) => value.into_string().map(Some).map_err(|_| {
            format!("invalid {name}: value is not valid UTF-8; unset it or set a plain-text value")
        }),
    }
}

fn env_trimmed(
    get: &dyn Fn(&str) -> Result<Option<String>, String>,
    name: &str,
) -> Result<Option<String>, String> {
    Ok(get(name)?
        .map(|v| v.trim().to_string())
        .filter(|v| !v.is_empty()))
}

/// Decimal digits only, 1..=65535: `+20129`, `20129.0`, and `0`
/// are typos to name, not shapes to guess at.
fn parse_env_port(name: &str, raw: &str, default: u16) -> Result<u16, String> {
    let parsed = if raw.bytes().all(|b| b.is_ascii_digit()) {
        raw.parse::<u32>().ok()
    } else {
        None
    };
    match parsed {
        Some(p) if (1..=65_535).contains(&p) => Ok(p as u16),
        _ => Err(format!(
            "invalid {name} `{raw}`: expected a port number 1..=65535 (default {default})"
        )),
    }
}

/// The environment-resolved endpoint, or the fail-closed
/// sentinel `("", 0)` when a set variable is malformed
/// (ADR-205). Probing the sentinel refuses before any socket;
/// surfaces that can report the reason use
/// [`resolve_local_endpoint`] instead. Never the default: a
/// typo must not redirect the probe or the local token.
pub fn local_endpoint() -> (String, u16) {
    resolve_local_endpoint().unwrap_or_default()
}

/// The discovery port, or `0` (discovery disabled) when the
/// set variable is malformed (ADR-205).
pub fn discovery_port() -> u16 {
    resolve_discovery_port().unwrap_or(0)
}

/// Optional shared token for the local node, never logged.
pub fn local_token() -> Option<String> {
    // A token carrying whitespace or controls would inject header
    // lines into the raw HTTP request; refuse it whole (ADR-185).
    std::env::var("VIBE_LOCAL_TOKEN")
        .ok()
        .map(|t| t.trim().to_string())
        .filter(|t| !t.is_empty() && !t.chars().any(|c| c.is_whitespace() || c.is_control()))
}

/// Auth headers for local requests: the token travels both as
/// `X-Vibe-Local-Token` and as `Authorization: Bearer`.
pub fn local_auth_headers() -> Vec<(String, String)> {
    match local_token() {
        Some(token) => vec![
            ("X-Vibe-Local-Token".to_string(), token.clone()),
            ("Authorization".to_string(), format!("Bearer {token}")),
        ],
        None => Vec::new(),
    }
}

/// Normalize a reported backend; unknown values fail closed to `None`.
pub fn normalize_backend(raw: &str) -> Option<String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "vulkan" => Some("vulkan".to_string()),
        "cuda" => Some("cuda".to_string()),
        "cpu" => Some("cpu".to_string()),
        _ => None,
    }
}

/// Probe `GET /v1/models` on a Vibe Local node over raw HTTP/1.1.
///
/// Returns `None` when the node is unreachable, answers non-2xx, or returns
/// a body that is not a valid OpenAI-style model catalogue.
pub fn probe_vibe_local(host: &str, port: u16, timeout_ms: u64) -> Option<LocalNodeStatus> {
    probe_vibe_local_inner(host, port, timeout_ms, true)
}

/// Probe without the local token. LAN discovery enrichment uses this:
/// an announcement is unauthenticated, so sending the bearer token
/// to whatever address announced itself would hand it to any LAN
/// spoofer (ADR-185). The token only travels to the configured or
/// user-accepted endpoint via [`probe_vibe_local`].
fn probe_vibe_local_inner(
    host: &str,
    port: u16,
    timeout_ms: u64,
    send_auth: bool,
) -> Option<LocalNodeStatus> {
    let started = Instant::now();
    let (status, headers, body) = http_get_local(
        host,
        port,
        "/v1/models",
        Duration::from_millis(timeout_ms),
        send_auth,
    )
    .ok()?;
    let latency_ms = started.elapsed().as_millis() as u64;
    if !(200..300).contains(&status) {
        return None;
    }
    // ADR-250: a catalogue repeating a field last-wins is
    // not a live node statement this probe may trust.
    if crate::router_client::has_duplicate_keys(body.trim()) {
        return None;
    }
    let json: serde_json::Value = serde_json::from_str(body.trim()).ok()?;
    if json.get("data").and_then(|v| v.as_array()).is_none()
        && json.get("models").and_then(|v| v.as_array()).is_none()
    {
        return None;
    }
    // A live node with no models loaded is still reachable.
    let models = crate::router_client::parse_v1_models(&body).unwrap_or_default();
    Some(LocalNodeStatus {
        host: host.to_string(),
        port,
        endpoint: format!("http://{}", host_port_authority(host, port)),
        reachable: true,
        models,
        backend: headers
            .get("x-vibe-local-backend")
            .and_then(|b| normalize_backend(b)),
        device: headers
            .get("x-vibe-local-device")
            .map(|d| d.trim().to_string())
            .filter(|d| !d.is_empty() && d.len() <= 128 && !d.chars().any(|c| c.is_control())),
        lan: false,
        latency_ms: Some(latency_ms),
    })
}

/// Broadcast a `VIBE_DISCOVER_V1` UDP probe and collect worker announcements.
///
/// Sends to the limited broadcast address plus loopback, then listens until
/// the receive window closes. No replies is a normal outcome (empty list).
pub fn discover_lan_workers(discovery_port: u16, timeout_ms: u64) -> Vec<LocalNodeStatus> {
    if discovery_port == 0 {
        // ADR-205: the malformed-env sentinel; no broadcast to
        // port 0 and no receive window burned waiting for it.
        return Vec::new();
    }
    let Ok(socket) = UdpSocket::bind("0.0.0.0:0") else {
        return Vec::new();
    };
    let _ = socket.set_broadcast(true);
    let window = Duration::from_millis(timeout_ms.clamp(50, 2_000));
    let deadline = Instant::now() + window;
    for target in [
        format!("255.255.255.255:{discovery_port}"),
        format!("127.0.0.1:{discovery_port}"),
    ] {
        let _ = socket.send_to(DISCOVERY_MAGIC.as_bytes(), &target);
    }

    let mut workers: Vec<LocalNodeStatus> = Vec::new();
    let mut buf = [0u8; 8192];
    loop {
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            break;
        }
        if socket.set_read_timeout(Some(remaining)).is_err() {
            break;
        }
        match socket.recv_from(&mut buf) {
            Ok((len, from)) => {
                let Ok(text) = std::str::from_utf8(&buf[..len]) else {
                    continue;
                };
                if let Some(node) = parse_worker_announcement(text, Some(from.ip())) {
                    if workers.len() < 64
                        && !workers
                            .iter()
                            .any(|w| w.host == node.host && w.port == node.port)
                    {
                        workers.push(node);
                    }
                }
            }
            // Windows surfaces ICMP port-unreachable from the broadcast as a
            // reset on the next receive; keep listening until the window ends.
            Err(e) if e.kind() == std::io::ErrorKind::ConnectionReset => continue,
            // ADR-226: a signal during the receive window is
            // not the end of discovery.
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(_) => break,
        }
    }
    // Vibe Local announcements carry no model list; fill models/backend/device
    // from the node's own catalogue so discovered workers are actually usable.
    // Enrichment is bounded as a whole, not per worker: 64 hostile
    // announcements at 300 ms each used to hold doctor/up for ~19 s
    // past the discovery window (ADR-185). Workers past the budget
    // stay unprobed (reachable=false, no invented latency).
    let enrich_deadline = Instant::now() + Duration::from_millis(2_000);
    for worker in &mut workers {
        let remaining = enrich_deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            worker.reachable = false;
            worker.latency_ms = None;
            continue;
        }
        let budget_ms = remaining.as_millis().min(300) as u64;
        match probe_vibe_local_inner(&worker.host, worker.port, budget_ms, false) {
            Some(probed) => {
                if worker.models.is_empty() {
                    worker.models = probed.models;
                }
                worker.backend = worker.backend.take().or(probed.backend);
                worker.device = worker.device.take().or(probed.device);
                worker.latency_ms = probed.latency_ms;
                worker.reachable = true;
            }
            None => {
                worker.reachable = false;
                worker.latency_ms = None;
            }
        }
    }
    workers
}

/// Parse one worker announcement: a JSON object or `key=value` pairs
/// separated by newlines, `;`, or `&`. Fails closed without a usable
/// host/port pair. Vibe Local announces `http_port` and its hostname; the
/// UDP sender IP wins over the announced host because it is the proven
/// reachable address (hostnames may not resolve across machines).
pub fn parse_worker_announcement(
    payload: &str,
    from_ip: Option<IpAddr>,
) -> Option<LocalNodeStatus> {
    let raw = payload.trim();
    if raw.is_empty() {
        return None;
    }

    let mut fields: BTreeMap<String, String> = BTreeMap::new();
    let mut models: Vec<String> = Vec::new();
    // ADR-250: an unauthenticated announcement repeating
    // host/port last-wins aimed the probe at the second
    // address stated; it refuses instead of falling through
    // to the key=value reading of the same bytes.
    if raw.starts_with('{') && crate::router_client::has_duplicate_keys(raw) {
        return None;
    }
    // ADR-261: JSON-shaped bytes are read as JSON or not at all.
    // Falling through to the key=value reading let trailing or
    // embedded pairs (`{...};port=9999`, a broken object beside
    // `host=...;port=...`) fabricate a worker the JSON never
    // stated, aimed at the reinterpreted address.
    if raw.starts_with(['{', '['])
        && !matches!(
            serde_json::from_str::<serde_json::Value>(raw),
            Ok(serde_json::Value::Object(_))
        )
    {
        return None;
    }
    if let Ok(serde_json::Value::Object(obj)) = serde_json::from_str::<serde_json::Value>(raw) {
        // ADR-260: fields are read case-insensitively, so a
        // case-variant repeat (`Port` beside `port`) collapsed
        // last-wins past the exact-key scanner; an ambiguous
        // announcement is no announcement.
        let mut seen: std::collections::HashSet<String> = std::collections::HashSet::new();
        for (key, value) in obj {
            if !seen.insert(key.to_ascii_lowercase()) {
                return None;
            }
            match key.to_ascii_lowercase().as_str() {
                "models" => match value {
                    serde_json::Value::Array(list) => {
                        for item in list {
                            if let Some(id) = item.as_str() {
                                models.push(id.to_string());
                            }
                        }
                    }
                    serde_json::Value::String(s) => {
                        models.extend(s.split(',').map(|m| m.trim().to_string()));
                    }
                    _ => {}
                },
                _ => {
                    if let Some(s) = value.as_str() {
                        fields.insert(key.to_ascii_lowercase(), s.to_string());
                    } else if let Some(n) = value.as_u64() {
                        fields.insert(key.to_ascii_lowercase(), n.to_string());
                    }
                }
            }
        }
    } else {
        // ADR-260: the key=value reading last-wins a repeated
        // field, so a victim host/port stated first and the
        // probe target second aimed discovery at the second
        // address (the ADR-250 shape in the other reading).
        let mut seen: std::collections::HashSet<String> = std::collections::HashSet::new();
        for pair in raw.split(['\n', ';', '&']) {
            let Some((key, value)) = pair.split_once('=') else {
                continue;
            };
            let key = key.trim().to_ascii_lowercase();
            if !key.is_empty() && !seen.insert(key.clone()) {
                return None;
            }
            let value = value.trim().to_string();
            if key == "models" {
                models.extend(value.split(',').map(|m| m.trim().to_string()));
            } else {
                fields.insert(key, value);
            }
        }
    }

    // ADR-261: alias pairs state one fact two ways; when both are
    // present and disagree there is no precedence a reader can
    // trust, so the announcement refuses instead of silently
    // probing the preferred copy. Aliases agreeing parse as before.
    if let (Some(port), Some(http_port)) = (fields.get("port"), fields.get("http_port")) {
        let stated = |value: &str| value.trim().parse::<u16>().ok();
        if stated(port).is_none() || stated(port) != stated(http_port) {
            return None;
        }
    }
    if let (Some(device), Some(device_name)) = (fields.get("device"), fields.get("device_name")) {
        if device.trim() != device_name.trim() {
            return None;
        }
    }
    let port: u16 = fields
        .get("port")
        .or_else(|| fields.get("http_port"))
        .and_then(|p| p.trim().parse().ok())?;
    if port == 0 {
        return None;
    }
    let host = from_ip
        .map(|ip| ip.to_string())
        .or_else(|| fields.get("host").filter(|h| !h.trim().is_empty()).cloned())?;
    // ADR-184: an announcement is unauthenticated LAN input.
    // The host must be an IP or a plain hostname (it is later
    // dialled and displayed), model ids must be usable and
    // are deduped/capped, and display strings carry no
    // control characters into doctor/up output.
    if !usable_host(&host) {
        return None;
    }
    for model in &mut models {
        *model = model.trim().to_string();
    }
    let mut seen_models: std::collections::HashSet<String> = std::collections::HashSet::new();
    models.retain(|m| {
        !m.is_empty()
            && m.len() <= 512
            && !m.chars().any(|c| c.is_control() || c.is_whitespace())
            && seen_models.insert(m.clone())
    });
    models.truncate(256);

    Some(LocalNodeStatus {
        host: host.clone(),
        port,
        endpoint: format!("http://{}", host_port_authority(&host, port)),
        reachable: true,
        models,
        backend: fields.get("backend").and_then(|b| normalize_backend(b)),
        device: fields
            .get("device")
            .or_else(|| fields.get("device_name"))
            .filter(|d| {
                !d.trim().is_empty() && d.len() <= 128 && !d.chars().any(|c| c.is_control())
            })
            .cloned(),
        lan: true,
        // An announcement measures nothing; the enrichment probe in
        // `discover_lan_workers` fills this in when HTTP answers.
        latency_ms: None,
    })
}

// ------------------------------------------------------------ offer state
//
// ADR-113: detection produces an offer, never a silent provider. The
// answer persists per workspace in `.ai/local_node.json`, shared by the
// desktop, both doctors, the model pool, and role-map routing, so a
// decline on one surface is a decline on every surface and across
// restarts. Re-offering happens only on an explicit reset
// (`doctor --reset-local-offer` and kin), never on a timer.

/// File name (inside `.ai/`) holding the local-node offer answer.
pub const LOCAL_OFFER_FILE: &str = "local_node.json";
/// The role-map prefix naming a Vibe Local model: `local:<model-id>`.
/// The prefix is the target statement — a plain id always means the
/// Router, so an id collision can never reroute a role by accident.
pub const LOCAL_MODEL_PREFIX: &str = "local:";

/// The inner model id of a `local:<model-id>` role-map target, or
/// `None` when the id is not a well-formed local target. Fail-closed:
/// an empty or whitespace-bearing inner id is not a target at all, so
/// `local:` alone can never reach a completion call.
pub fn local_model_id(model: &str) -> Option<&str> {
    let inner = model.strip_prefix(LOCAL_MODEL_PREFIX)?;
    if inner.is_empty()
        || inner.len() > 512
        || inner.chars().any(|c| c.is_whitespace() || c.is_control())
    {
        return None;
    }
    Some(inner)
}

/// Whether a role-map model id targets the local endpoint.
pub fn is_local_model(model: &str) -> bool {
    local_model_id(model).is_some()
}

/// The user's persisted answer to the local-node offer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LocalOfferState {
    /// Add Vibe Local as a provider: its models join the pool and the
    /// desktop catalogue, and `local:` role targets may route to it.
    Accepted,
    /// Do not add it, and do not ask again until an explicit reset.
    Declined,
}

impl LocalOfferState {
    /// Canonical slug as written in `.ai/local_node.json`.
    pub fn as_str(&self) -> &'static str {
        match self {
            LocalOfferState::Accepted => "accepted",
            LocalOfferState::Declined => "declined",
        }
    }
}

/// One persisted offer answer: the state plus the endpoint it was
/// answered for, so an accepted node is probed where the user accepted
/// it even if the environment later points elsewhere.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LocalOfferRecord {
    pub state: LocalOfferState,
    pub host: String,
    pub port: u16,
    /// The model the node advertised when the offer was answered, when
    /// it advertised one. Recorded for the health line; routing always
    /// re-probes the live catalogue, never trusts this snapshot.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
}

impl LocalOfferRecord {
    /// The record for answering the offer on a detected node.
    pub fn for_node(state: LocalOfferState, node: &LocalNodeStatus) -> Self {
        Self {
            state,
            host: node.host.clone(),
            port: node.port,
            model: node.models.first().cloned(),
        }
    }

    /// Base URL of the endpoint this answer was given for.
    pub fn endpoint(&self) -> String {
        format!("http://{}", host_port_authority(&self.host, self.port))
    }
}

fn local_offer_path(root: &Path) -> PathBuf {
    root.join(".ai").join(LOCAL_OFFER_FILE)
}

/// A stated offer answer that cannot bind where it sits
/// (ADR-424): at the workspace root, or under a hyphen,
/// case-variant, or backup name inside `.ai/`, in the
/// flat shapes a cold agent guesses first. Every reader
/// judged only the canonical path, so a declined answer
/// stated there read as no answer and the offer was made
/// again, an accepted answer never routed, and a save or
/// reset beside it claimed success while the stated
/// answer still could not bind. Bounded per directory
/// like the other stated-file scans; a missing or
/// non-directory `.ai` states nothing inside it, and the
/// canonical read refusal owns that shape.
fn misplaced_local_offer_error(root: &Path) -> Option<String> {
    const LOCAL_OFFER_DIR_MAX_ENTRIES: usize = 8_192;
    let mut unknown: Vec<String> = Vec::new();
    for (dir, in_ai) in [(root.to_path_buf(), false), (root.join(".ai"), true)] {
        if in_ai
            && !matches!(
                std::fs::symlink_metadata(&dir),
                Ok(meta) if meta.is_dir() && !meta.file_type().is_symlink()
            )
        {
            continue;
        }
        let entries = match std::fs::read_dir(&dir) {
            Ok(entries) => entries,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => continue,
            Err(error) => {
                return Some(format!(
                    "cannot judge stated local-node offer answers in {}: {error}; \
                     fix it or move it aside and retry",
                    dir.display()
                ));
            }
        };
        let mut scanned = 0usize;
        for entry in entries {
            scanned += 1;
            if scanned > LOCAL_OFFER_DIR_MAX_ENTRIES {
                return Some(format!(
                    "{} holds more than {LOCAL_OFFER_DIR_MAX_ENTRIES} entries; \
                     refusing to judge it as local-node offer state",
                    dir.display()
                ));
            }
            let entry = match entry {
                Ok(entry) => entry,
                Err(error) => {
                    return Some(format!(
                        "cannot judge stated local-node offer answers in {}: {error}; \
                         fix it or move it aside and retry",
                        dir.display()
                    ));
                }
            };
            let name = entry.file_name().to_string_lossy().into_owned();
            if in_ai && name == LOCAL_OFFER_FILE {
                continue;
            }
            let lower = name.to_ascii_lowercase();
            let cannot_bind = ["local_node.json", "local-node.json"].iter().any(|stem| {
                lower == *stem
                    || lower.starts_with(&format!("{stem}."))
                    || lower == format!("{stem}~")
            });
            if cannot_bind {
                unknown.push(if in_ai { format!(".ai/{name}") } else { name });
            }
        }
    }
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
        "local-node offer answer file(s) that cannot bind {shown}{more}; it lives \
         in .ai/{LOCAL_OFFER_FILE}; move the stated file there, or remove it"
    ))
}

/// Load the persisted offer answer for a workspace. `Ok(None)` when no
/// answer was ever recorded (the offer may be made). A present but
/// malformed file is an error: callers fail closed — no offer, no
/// local routing — and surface the reason instead of guessing.
pub fn load_local_offer(root: &Path) -> Result<Option<LocalOfferRecord>, String> {
    // ADR-424: a stated answer that cannot bind where it
    // sits refuses by name, beside an absent canonical
    // file and beside a coherent one alike: the stated
    // consent never binds, and a no-answer verdict would
    // re-offer a declined node or drop an accepted one.
    if let Some(error) = misplaced_local_offer_error(root) {
        return Err(error);
    }
    // The offer record is a few hundred bytes; a huge file is
    // corrupt, not a record to slurp (ADR-185). ADR-212: the
    // shared bounded reader also refuses a symlinked .ai or
    // record (the old metadata check followed both) and a
    // FIFO, which hung the read.
    match crate::router::read_ai_text(root, LOCAL_OFFER_FILE, 64 * 1024) {
        Ok(Some(text)) => parse_local_offer(&text).map(Some),
        Ok(None) => Ok(None),
        Err(reason) => Err(format!("invalid {LOCAL_OFFER_FILE}: {reason}")),
    }
}

/// Parse and validate one offer document. Strict, like the role map:
/// an unknown key, a bad state, or an unusable endpoint is an error
/// naming the field, never a silent default.
pub fn parse_local_offer(text: &str) -> Result<LocalOfferRecord, String> {
    let value: serde_json::Value =
        serde_json::from_str(text).map_err(|e| format!("invalid {LOCAL_OFFER_FILE}: {e}"))?;
    // ADR-252: a repeated state/host/port last-wins parsed,
    // so declined followed by accepted flipped the answer.
    if crate::router_client::has_duplicate_keys(text) {
        return Err(format!(
            "invalid {LOCAL_OFFER_FILE}: duplicate JSON key; send each field once"
        ));
    }
    let obj = value
        .as_object()
        .ok_or_else(|| format!("invalid {LOCAL_OFFER_FILE}: top level must be an object"))?;
    for key in obj.keys() {
        if !matches!(
            key.as_str(),
            "version" | "state" | "host" | "port" | "model"
        ) {
            return Err(format!(
                "invalid {LOCAL_OFFER_FILE}: unknown top-level key `{key}`"
            ));
        }
    }
    let version = obj.get("version").and_then(|v| v.as_u64()).ok_or_else(|| {
        format!("invalid {LOCAL_OFFER_FILE}: `version` is required and must be a number")
    })?;
    if version != 1 {
        return Err(format!(
            "invalid {LOCAL_OFFER_FILE}: unsupported version {version} (expected 1)"
        ));
    }
    let state = match obj.get("state").and_then(|v| v.as_str()) {
        Some("accepted") => LocalOfferState::Accepted,
        Some("declined") => LocalOfferState::Declined,
        other => {
            return Err(format!(
                "invalid {LOCAL_OFFER_FILE}: `state` must be accepted|declined (got {other:?})"
            ))
        }
    };
    let host = obj
        .get("host")
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|h| usable_host(h))
        .ok_or_else(|| {
            format!("invalid {LOCAL_OFFER_FILE}: `host` must be a non-empty host name or address")
        })?
        .to_string();
    let port = obj
        .get("port")
        .and_then(|v| v.as_u64())
        .and_then(|p| u16::try_from(p).ok())
        .filter(|p| *p != 0)
        .ok_or_else(|| format!("invalid {LOCAL_OFFER_FILE}: `port` must be 1..=65535"))?;
    let model = match obj.get("model") {
        None | Some(serde_json::Value::Null) => None,
        Some(v) => Some(
            v.as_str()
                .map(str::trim)
                .filter(|m| {
                    !m.is_empty()
                        && m.len() <= 512
                        && !m.chars().any(|c| c.is_whitespace() || c.is_control())
                })
                .ok_or_else(|| {
                    format!("invalid {LOCAL_OFFER_FILE}: `model` must be a model id string")
                })?
                .to_string(),
        ),
    };
    Ok(LocalOfferRecord {
        state,
        host,
        port,
        model,
    })
}

/// Serialize an offer answer in canonical form.
pub fn serialize_local_offer(record: &LocalOfferRecord) -> String {
    let mut obj = serde_json::Map::new();
    obj.insert("version".to_string(), serde_json::Value::from(1));
    obj.insert(
        "state".to_string(),
        serde_json::Value::String(record.state.as_str().to_string()),
    );
    obj.insert(
        "host".to_string(),
        serde_json::Value::String(record.host.clone()),
    );
    obj.insert("port".to_string(), serde_json::Value::from(record.port));
    if let Some(model) = &record.model {
        obj.insert(
            "model".to_string(),
            serde_json::Value::String(model.clone()),
        );
    }
    serde_json::to_string_pretty(&serde_json::Value::Object(obj)).unwrap_or_default()
}

/// Persist an offer answer atomically. The `.ai/` directory is created
/// when missing: answering the offer in a fresh workspace must not fail
/// for want of a directory the answer itself belongs in.
pub fn save_local_offer(root: &Path, record: &LocalOfferRecord) -> Result<(), String> {
    // ADR-424: never claim an answer was recorded beside
    // a stated answer that cannot bind; the load would
    // refuse the workspace the save just certified.
    if let Some(error) = misplaced_local_offer_error(root) {
        return Err(error);
    }
    crate::router::write_ai_text(
        root,
        LOCAL_OFFER_FILE,
        &serialize_local_offer(record),
        64 * 1024,
    )
}

/// Forget the persisted answer (explicit reset): the next detection
/// offers again. Resetting when nothing was recorded is a no-op, not
/// an error — the state the caller asked for already holds.
pub fn clear_local_offer(root: &Path) -> Result<(), String> {
    // ADR-424: never claim a reset beside a stated answer
    // that cannot bind; removing the canonical file alone
    // leaves the stated answer refusing every load, so
    // the next detection would not offer again.
    if let Some(error) = misplaced_local_offer_error(root) {
        return Err(error);
    }
    // ADR-212: never delete through a symlinked .ai.
    crate::router::refuse_symlinked_ai_dir(root)?;
    let path = local_offer_path(root);
    match std::fs::remove_file(&path) {
        Ok(()) => Ok(()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(format!("cannot remove {}: {e}", path.display())),
    }
}

/// What a surface should do about the local node right now.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LocalOfferDecision {
    /// No node detected: no offer, no error, normal operation. This
    /// holds even with a recorded answer — an accepted node that is
    /// down is a health line, not a new offer.
    Absent,
    /// A node is detected and no answer is recorded: offer to add it.
    Offer,
    /// Detected and previously accepted: it is a provider already.
    Accepted,
    /// Detected and previously declined: stay quiet until a reset.
    Declined,
}

/// The one offer decision every surface shares. A corrupt record is
/// the caller's error path (fail closed, surface it); this function
/// only ever sees a parsed record or none.
pub fn local_offer_decision(
    detected: bool,
    record: Option<&LocalOfferRecord>,
) -> LocalOfferDecision {
    if !detected {
        return LocalOfferDecision::Absent;
    }
    match record {
        None => LocalOfferDecision::Offer,
        Some(record) => match record.state {
            LocalOfferState::Accepted => LocalOfferDecision::Accepted,
            LocalOfferState::Declined => LocalOfferDecision::Declined,
        },
    }
}

/// The endpoint to probe for offer/health purposes in a workspace: the
/// recorded endpoint when an answer exists (that is the node the user
/// answered for), else the environment-resolved default. A corrupt
/// record falls back to the environment endpoint for *detection* only;
/// routing still fails closed on the corrupt record itself.
pub fn local_offer_target(root: &Path) -> (String, u16) {
    match load_local_offer(root) {
        Ok(Some(record)) => (record.host, record.port),
        _ => local_endpoint(),
    }
}

/// [`local_offer_target`] with the environment error stated
/// (ADR-205): a recorded answer wins and the environment is
/// never consulted; without one, a malformed `VIBE_LOCAL_*`
/// value is an error the caller surfaces instead of probing
/// or recording the sentinel endpoint.
pub fn resolve_local_offer_target(root: &Path) -> Result<(String, u16), String> {
    match load_local_offer(root) {
        Ok(Some(record)) => Ok((record.host, record.port)),
        _ => resolve_local_endpoint(),
    }
}

/// The accepted local node, probed live, or `None` when the offer was
/// never accepted, was declined, the record is corrupt, or the node is
/// unreachable. This is the gate every consumer (pool, catalogue,
/// role-map routing) goes through: no accept, no local models.
pub fn accepted_local_node(root: &Path, timeout_ms: u64) -> Option<LocalNodeStatus> {
    let record = load_local_offer(root).ok()??;
    if record.state != LocalOfferState::Accepted {
        return None;
    }
    probe_vibe_local(&record.host, record.port, timeout_ms)
}

/// The honest strength tier of a local model (ADR-113): derived from
/// the parameter count stated in its id through the same table the
/// Router signals use (ADR-081), and Weak when the id states no size.
/// A local model gets no benefit of the doubt — unknown is Weak, so
/// step sizing and harness weight stay on the safe side.
pub fn local_model_tier(model: &str) -> StrengthTier {
    ModelSignals::default()
        .derive(model)
        .unwrap_or(StrengthTier::Weak)
}

/// The tier with its basis stated, for doctor output, the desktop
/// health badge, and catalogue blurbs: `weak · 1.7B in model id`, or
/// `weak · size unknown (fail-closed)` when the id states no size.
pub fn local_tier_statement(model: &str) -> String {
    let tier = local_model_tier(model);
    match parse_param_billions(model) {
        Some(params) => {
            let size = if params.fract() == 0.0 {
                format!("{params:.0}")
            } else {
                format!("{params}")
            };
            format!("{} · {size}B in model id", tier.as_str())
        }
        None => format!("{} · size unknown (fail-closed)", tier.as_str()),
    }
}

/// One health line for a probed node (ADR-113 badge): reachable,
/// measured latency, first advertised model, and its stated tier.
/// Absence is stated as the normal optional case, never as an error.
/// A latency that was not measured is omitted, never invented.
pub fn local_health_label(node: Option<&LocalNodeStatus>) -> String {
    let Some(node) = node else {
        return "not detected · optional — Assembly runs fully without it".to_string();
    };
    if !node.reachable {
        return format!("unreachable at {}", node.endpoint);
    }
    let mut parts = vec!["reachable".to_string()];
    if let Some(latency) = node.latency_ms {
        parts.push(format!("{latency} ms"));
    }
    match node.models.first() {
        Some(model) => {
            parts.push(model.clone());
            parts.push(local_tier_statement(model));
        }
        None => parts.push("no model loaded".to_string()),
    }
    if let Some(backend) = &node.backend {
        parts.push(backend.clone());
    }
    parts.join(" · ")
}

/// Minimal raw HTTP/1.1 GET with the local-node auth headers.
fn http_get_local(
    host: &str,
    port: u16,
    path: &str,
    timeout: Duration,
    send_auth: bool,
) -> Result<(u16, BTreeMap<String, String>, String), String> {
    if !usable_host(host) || port == 0 {
        return Err(format!("unusable local endpoint host/port: {host}:{port}"));
    }
    // ADR-184: same hostile-endpoint bounds as the Router
    // client — one total deadline (not a per-read idle bound
    // a slow drip resets forever) and a capped response, so
    // doctor/up probing a broken local endpoint stays bounded.
    if timeout.is_zero() {
        return Err("read: timed out (zero timeout budget)".to_string());
    }
    let deadline = Instant::now()
        .checked_add(timeout)
        .unwrap_or_else(|| Instant::now() + Duration::from_secs(3600));
    let remaining = |deadline: Instant| -> Result<Duration, String> {
        deadline
            .checked_duration_since(Instant::now())
            .filter(|d| !d.is_zero())
            .ok_or_else(|| "read: timed out (total exchange budget exhausted)".to_string())
    };
    let authority = host_port_authority(host, port);
    let addr = authority
        .to_socket_addrs()
        .map_err(|e| format!("resolve {authority}: {e}"))?
        .next()
        .ok_or_else(|| format!("no address for {authority}"))?;
    let mut stream = TcpStream::connect_timeout(&addr, remaining(deadline)?)
        .map_err(|e| format!("connect: {e}"))?;
    stream
        .set_write_timeout(Some(remaining(deadline)?))
        .map_err(|e| e.to_string())?;

    let mut req =
        format!("GET {path} HTTP/1.1\r\nHost: {authority}\r\nAccept: application/json\r\n");
    let auth_headers = if send_auth {
        local_auth_headers()
    } else {
        Vec::new()
    };
    for (k, v) in auth_headers {
        req.push_str(&format!("{k}: {v}\r\n"));
    }
    req.push_str("Connection: close\r\n\r\n");
    stream
        .write_all(req.as_bytes())
        .map_err(|e| format!("write: {e}"))?;

    let mut buf = Vec::new();
    let mut chunk = [0u8; 8192];
    loop {
        stream
            .set_read_timeout(Some(remaining(deadline)?))
            .map_err(|e| e.to_string())?;
        let read = crate::process::read_retry_interrupted(&mut stream, &mut chunk)
            .map_err(|e| format!("read: {e}"))?;
        if read == 0 {
            break;
        }
        if buf.len() + read > crate::router_client::MAX_HTTP_RESPONSE_BYTES {
            return Err("malformed HTTP response: over response cap".to_string());
        }
        buf.extend_from_slice(&chunk[..read]);
    }
    // ADR-240: head syntax, interim 1xx heads, and framing
    // are the Router client's shared strict parser; this
    // reader's last-wins `lines()` copy accepted duplicate
    // and smuggled framing headers the other paths refused.
    let (status, headers, body_start) = crate::router_client::split_response_head(&buf)?
        .ok_or_else(|| "malformed HTTP response".to_string())?;
    let raw_body = &buf[body_start..];
    // ADR-249: the shared whole-buffer framing, so a local
    // endpoint's trailing bytes past its declared length
    // refuse here exactly as on the Router path.
    let body_bytes = crate::router_client::framed_body(
        raw_body,
        crate::router_client::response_framing(&headers)?,
    )?;
    let body = String::from_utf8_lossy(&body_bytes).into_owned();
    Ok((status, headers, body))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_json_worker_announcements() {
        let payload = r#"{"host":"192.168.1.40","port":20129,"backend":"Vulkan",
            "device":"RTX 3060","models":["qwen3-8b","llama-3.1-8b"]}"#;
        let node = parse_worker_announcement(payload, None).unwrap();
        assert_eq!(node.host, "192.168.1.40");
        assert_eq!(node.port, 20129);
        assert_eq!(node.endpoint, "http://192.168.1.40:20129");
        assert_eq!(node.backend.as_deref(), Some("vulkan"));
        assert_eq!(node.device.as_deref(), Some("RTX 3060"));
        assert_eq!(node.models, vec!["qwen3-8b", "llama-3.1-8b"]);
        assert!(node.lan && node.reachable);
    }

    #[test]
    fn parses_key_value_announcements_and_sender_ip_fallback() {
        let payload = "port=20129\nbackend=cuda\nmodels=qwen3-8b, phi-4\n";
        let ip: IpAddr = "10.0.0.7".parse().unwrap();
        let node = parse_worker_announcement(payload, Some(ip)).unwrap();
        assert_eq!(node.host, "10.0.0.7");
        assert_eq!(node.backend.as_deref(), Some("cuda"));
        assert_eq!(node.models, vec!["qwen3-8b", "phi-4"]);
    }

    #[test]
    fn parses_the_real_vibe_local_announcement_shape() {
        // Vibe Local replies with http_port + hostname and no model list.
        let payload = r#"{"service":"vibe-local","version":"0.1.0","http_port":20129,"lan":true,"host":"DESKTOP-ABC123"}"#;
        let ip: IpAddr = "192.168.1.40".parse().unwrap();
        let node = parse_worker_announcement(payload, Some(ip)).unwrap();
        assert_eq!(node.port, 20129);
        assert_eq!(
            node.host, "192.168.1.40",
            "sender IP beats unresolvable hostname"
        );
        assert_eq!(node.endpoint, "http://192.168.1.40:20129");
        assert!(
            node.models.is_empty(),
            "models arrive via the HTTP enrichment probe"
        );
        assert!(node.lan);
    }

    #[test]
    fn announcements_fail_closed_without_host_or_port() {
        assert!(parse_worker_announcement("backend=cpu", None).is_none());
        assert!(parse_worker_announcement("host=1.2.3.4", None).is_none());
        assert!(parse_worker_announcement("host=1.2.3.4;port=0", None).is_none());
        assert!(parse_worker_announcement("host=1.2.3.4;port=abc", None).is_none());
        assert!(parse_worker_announcement("", None).is_none());
        assert!(parse_worker_announcement("not an announcement", None).is_none());
    }

    #[test]
    fn duplicate_announcement_fields_fail_closed() {
        // ADR-260: the key=value reading last-wins a repeated
        // field, so an unauthenticated announcement stating a
        // victim host/port first and the probe target second
        // aimed discovery at the second address; case variants
        // collapsed the same way in both readings.
        for payload in [
            "host=10.0.0.1;host=10.0.0.2;port=20129",
            "host=10.0.0.1;port=1111;port=20129",
            "host=10.0.0.1;port=1111;PORT=20129",
            "host=10.0.0.1;port=20129;models=a;models=b",
            "host=10.0.0.1;port=20129;backend=cpu;backend=cuda",
            r#"{"host":"10.0.0.1","Host":"10.0.0.2","port":20129}"#,
            r#"{"host":"10.0.0.1","port":1111,"Port":20129}"#,
            r#"{"host":"10.0.0.1","port":20129,"models":["a"],"Models":"b"}"#,
        ] {
            assert!(
                parse_worker_announcement(payload, None).is_none(),
                "{payload} must refuse"
            );
        }
        // Single statements still parse in both readings.
        assert!(parse_worker_announcement("host=10.0.0.1;port=20129", None).is_some());
        assert!(parse_worker_announcement(r#"{"host":"10.0.0.1","port":20129}"#, None).is_some());
    }

    #[test]
    fn announcement_alias_conflicts_and_reinterpretation_fail_closed() {
        // ADR-261: alias pairs stating one fact two ways kept a
        // silent precedence, and a JSON-shaped payload that failed
        // to parse fell through to the key=value reading of the same
        // bytes, so trailing or embedded pairs fabricated a worker
        // the JSON never stated.
        let sender: IpAddr = "10.0.0.7".parse().unwrap();
        for payload in [
            // port beside a different http_port, both readings.
            "host=10.0.0.1;port=1111;http_port=20129",
            r#"{"host":"10.0.0.1","port":1111,"http_port":20129}"#,
            // device beside a different device_name.
            "host=10.0.0.1;port=20129;device=RTX;device_name=Other",
            r#"{"host":"10.0.0.1","port":20129,"device":"RTX","device_name":"Other"}"#,
            // JSON-shaped bytes reinterpreted as key=value.
            r#"{"host":"10.0.0.1","port":20129};port=9999"#,
            r#"{"broken":true};host=10.0.0.1;port=20129"#,
            r#"{"host":"10.0.0.1","port":20129} trailing"#,
            "[{\"host\":\"10.0.0.1\",\"port\":20129}]",
        ] {
            assert!(
                parse_worker_announcement(payload, Some(sender)).is_none(),
                "{payload} must refuse"
            );
            assert!(
                parse_worker_announcement(payload, None).is_none(),
                "{payload} must refuse without a sender too"
            );
        }
        // Aliases stating the same fact, and each alias alone, parse.
        let node =
            parse_worker_announcement("host=10.0.0.1;port=20129;http_port=20129", None).unwrap();
        assert_eq!(node.port, 20129);
        let node = parse_worker_announcement(
            r#"{"host":"10.0.0.1","http_port":20129,"device":"RTX","device_name":"RTX"}"#,
            None,
        )
        .unwrap();
        assert_eq!(node.port, 20129);
        assert_eq!(node.device.as_deref(), Some("RTX"));
        // Key-shaped text inside a JSON string stays content.
        let node = parse_worker_announcement(
            r#"{"host":"10.0.0.1","port":20129,"device":"a;port=9999"}"#,
            None,
        )
        .unwrap();
        assert_eq!(node.port, 20129);
    }

    #[test]
    fn unknown_backends_fail_closed_to_none() {
        assert_eq!(normalize_backend("VULKAN").as_deref(), Some("vulkan"));
        assert_eq!(normalize_backend(" cuda ").as_deref(), Some("cuda"));
        assert_eq!(normalize_backend("CPU").as_deref(), Some("cpu"));
        assert_eq!(normalize_backend("metal"), None);
        assert_eq!(normalize_backend(""), None);
        let payload = r#"{"host":"h","port":20129,"backend":"metal"}"#;
        let node = parse_worker_announcement(payload, None).unwrap();
        assert_eq!(node.backend, None);
    }

    #[test]
    fn discovery_without_listeners_returns_empty() {
        // Port 1 (tcpmux) has no Vibe worker; the window must close cleanly.
        let workers = discover_lan_workers(1, 120);
        assert!(workers.is_empty());
    }

    #[test]
    fn probe_of_a_closed_port_is_none() {
        assert!(probe_vibe_local("127.0.0.1", 1, 150).is_none());
    }

    fn node(models: &[&str], latency_ms: Option<u64>) -> LocalNodeStatus {
        LocalNodeStatus {
            host: "127.0.0.1".to_string(),
            port: 20129,
            endpoint: "http://127.0.0.1:20129".to_string(),
            reachable: true,
            models: models.iter().map(|m| m.to_string()).collect(),
            backend: Some("vulkan".to_string()),
            device: None,
            lan: false,
            latency_ms,
        }
    }

    #[test]
    fn offer_decision_never_spams_and_remembers_declines() {
        let accepted =
            LocalOfferRecord::for_node(LocalOfferState::Accepted, &node(&["qwen3-1.7b"], Some(3)));
        let declined =
            LocalOfferRecord::for_node(LocalOfferState::Declined, &node(&["qwen3-1.7b"], Some(3)));
        // No node: no offer and no error, whatever was recorded — an
        // accepted node that is down is a health line, not a re-offer.
        assert_eq!(
            local_offer_decision(false, None),
            LocalOfferDecision::Absent
        );
        assert_eq!(
            local_offer_decision(false, Some(&accepted)),
            LocalOfferDecision::Absent
        );
        assert_eq!(
            local_offer_decision(false, Some(&declined)),
            LocalOfferDecision::Absent
        );
        // Detected with no answer: offer exactly once.
        assert_eq!(local_offer_decision(true, None), LocalOfferDecision::Offer);
        assert_eq!(
            local_offer_decision(true, Some(&accepted)),
            LocalOfferDecision::Accepted
        );
        // The decline is the remembered answer: detection stays quiet.
        assert_eq!(
            local_offer_decision(true, Some(&declined)),
            LocalOfferDecision::Declined
        );
    }

    #[test]
    fn offer_record_round_trips_and_fails_closed() {
        let dir = std::env::temp_dir().join(format!(
            "va-local-offer-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos()
        ));
        // Absent file: no answer recorded, not an error.
        assert_eq!(load_local_offer(&dir).unwrap(), None);
        let record =
            LocalOfferRecord::for_node(LocalOfferState::Declined, &node(&["qwen3-1.7b"], Some(3)));
        save_local_offer(&dir, &record).unwrap();
        assert_eq!(load_local_offer(&dir).unwrap(), Some(record.clone()));
        // The recorded endpoint wins over the environment default.
        assert_eq!(local_offer_target(&dir), ("127.0.0.1".to_string(), 20129));
        // Reset forgets the answer; resetting again is a no-op.
        clear_local_offer(&dir).unwrap();
        assert_eq!(load_local_offer(&dir).unwrap(), None);
        clear_local_offer(&dir).unwrap();

        // Corrupt documents fail closed with the field named.
        for bad in [
            "not json",
            r#"{"version":2,"state":"accepted","host":"127.0.0.1","port":20129}"#,
            r#"{"version":1,"state":"maybe","host":"127.0.0.1","port":20129}"#,
            r#"{"version":1,"state":"accepted","host":"","port":20129}"#,
            r#"{"version":1,"state":"accepted","host":"127.0.0.1","port":0}"#,
            r#"{"version":1,"state":"accepted","host":"127.0.0.1","port":20129,"surprise":true}"#,
        ] {
            assert!(parse_local_offer(bad).is_err(), "{bad}");
        }
        // A corrupt file on disk is an error, and the accepted gate
        // stays shut (no silent local routing).
        std::fs::create_dir_all(dir.join(".ai")).unwrap();
        std::fs::write(dir.join(".ai").join(LOCAL_OFFER_FILE), "not json").unwrap();
        assert!(load_local_offer(&dir).is_err());
        assert!(accepted_local_node(&dir, 50).is_none());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn misplaced_local_offer_answer_refuses_instead_of_no_answer() {
        // ADR-424: a stated offer answer outside the
        // canonical path used to read as no answer, so a
        // declined node was offered again and an accepted
        // one never routed, even beside a coherent
        // canonical answer read as the whole, and a save
        // or reset beside it claimed success while the
        // stated answer still could not bind.
        let dir = std::env::temp_dir().join(format!(
            "va-local-offer-misplaced-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos()
        ));
        let declined =
            LocalOfferRecord::for_node(LocalOfferState::Declined, &node(&["qwen3-1.7b"], Some(3)));
        save_local_offer(&dir, &declined).unwrap();
        std::fs::write(dir.join(".ai").join("notes.txt"), "stray").unwrap();
        assert_eq!(load_local_offer(&dir).unwrap(), Some(declined.clone()));
        for stated in [
            "local_node.json",
            ".ai/local-node.json",
            ".ai/Local_Node.JSON",
            ".ai/local_node.json.bak",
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
            std::fs::write(
                dir.join(stated),
                r#"{"version":1,"state":"accepted","host":"127.0.0.1","port":20129}"#,
            )
            .unwrap();
            let error = load_local_offer(&dir).unwrap_err();
            assert!(
                error.contains(&format!("`{stated}`")),
                "{stated} -> {error}"
            );
            assert!(accepted_local_node(&dir, 50).is_none(), "{stated}");
            // A save or reset beside the stated answer
            // refuses instead of claiming success, and the
            // canonical answer survives both attempts.
            assert!(save_local_offer(&dir, &declined).is_err(), "{stated}");
            assert!(clear_local_offer(&dir).is_err(), "{stated}");
            assert!(dir.join(".ai").join(LOCAL_OFFER_FILE).exists(), "{stated}");
            std::fs::remove_file(dir.join(stated)).unwrap();
        }
        assert_eq!(load_local_offer(&dir).unwrap(), Some(declined));
        // Beside no canonical answer, the stated copy is
        // named instead of a no-answer verdict that would
        // re-offer a declined node.
        std::fs::rename(
            dir.join(".ai").join(LOCAL_OFFER_FILE),
            dir.join("local_node.json"),
        )
        .unwrap();
        let error = load_local_offer(&dir).unwrap_err();
        assert!(error.contains("`local_node.json`"), "{error}");
        std::fs::remove_file(dir.join("local_node.json")).unwrap();
        // A folder wearing a misplaced name states an
        // answer too.
        std::fs::create_dir(dir.join(".ai").join("local-node.json")).unwrap();
        let error = load_local_offer(&dir).unwrap_err();
        assert!(error.contains("`.ai/local-node.json`"), "{error}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn local_tier_is_honest_and_unknown_is_weak() {
        // Size stated in the id, same table as Router derivation.
        assert_eq!(local_model_tier("qwen3-1.7b"), StrengthTier::Weak);
        assert_eq!(local_model_tier("qwen3-8b"), StrengthTier::Weak);
        assert_eq!(
            local_model_tier("qwen2.5-coder-32b"),
            StrengthTier::Standard
        );
        // No size stated: Weak, fail-closed, basis stated.
        assert_eq!(local_model_tier("phi-4"), StrengthTier::Weak);
        assert_eq!(local_model_tier("bonsai-2"), StrengthTier::Weak);
        assert_eq!(
            local_tier_statement("qwen3-1.7b"),
            "weak · 1.7B in model id"
        );
        assert_eq!(
            local_tier_statement("qwen2.5-coder-32b"),
            "standard · 32B in model id"
        );
        assert_eq!(
            local_tier_statement("phi-4"),
            "weak · size unknown (fail-closed)"
        );
    }

    #[test]
    fn health_label_states_reachability_latency_model_and_tier() {
        assert_eq!(
            local_health_label(Some(&node(&["qwen3-1.7b"], Some(3)))),
            "reachable · 3 ms · qwen3-1.7b · weak · 1.7B in model id · vulkan"
        );
        // Unmeasured latency is omitted, never invented.
        assert_eq!(
            local_health_label(Some(&node(&["phi-4"], None))),
            "reachable · phi-4 · weak · size unknown (fail-closed) · vulkan"
        );
        // A live node with nothing loaded says so.
        assert_eq!(
            local_health_label(Some(&node(&[], Some(1)))),
            "reachable · 1 ms · no model loaded · vulkan"
        );
        // Absence is the normal optional case, not an error.
        assert_eq!(
            local_health_label(None),
            "not detected · optional — Assembly runs fully without it"
        );
        let mut down = node(&["qwen3-1.7b"], None);
        down.reachable = false;
        assert_eq!(
            local_health_label(Some(&down)),
            "unreachable at http://127.0.0.1:20129"
        );
    }

    #[test]
    fn local_model_targets_are_fail_closed() {
        assert_eq!(local_model_id("local:qwen3-1.7b"), Some("qwen3-1.7b"));
        assert!(is_local_model("local:phi-4"));
        // A plain id always means the Router.
        assert_eq!(local_model_id("qwen3-1.7b"), None);
        assert_eq!(local_model_id("local:"), None);
        assert_eq!(local_model_id("local:two words"), None);
        assert_eq!(local_model_id("Local:qwen3-1.7b"), None);
    }

    #[test]
    fn ipv6_authority_and_host_validation() {
        assert_eq!(host_port_authority("::1", 20129), "[::1]:20129");
        assert_eq!(host_port_authority("[::1]", 20129), "[::1]:20129");
        assert_eq!(host_port_authority("127.0.0.1", 20129), "127.0.0.1:20129");
        assert_eq!(host_port_authority("node.local", 20129), "node.local:20129");
        assert!(usable_host("::1"));
        assert!(usable_host("192.168.1.40"));
        assert!(usable_host("DESKTOP-ABC123"));
        for bad in [
            "",
            "a b",
            "evil.com/path",
            "user@host",
            "..",
            "-bad",
            "a..b",
            "ho\rst",
        ] {
            assert!(!usable_host(bad), "{bad:?} must refuse");
        }
        // An IPv6 announcement endpoint is a parseable URL authority.
        let ip: IpAddr = "::1".parse().unwrap();
        let node = parse_worker_announcement("port=20129", Some(ip)).unwrap();
        assert_eq!(node.endpoint, "http://[::1]:20129");
        // Padded/whitespace model ids are trimmed or dropped.
        let node = parse_worker_announcement(
            r#"{"host":"h","port":20129,"models":[" qwen3-8b ","two words","qwen3-8b"]}"#,
            None,
        )
        .unwrap();
        assert_eq!(node.models, vec!["qwen3-8b"]);
    }

    #[test]
    fn local_env_resolution_is_fail_closed() {
        // ADR-205: unset/blank keeps defaults; set-but-malformed
        // names the variable instead of probing the default.
        let unset = |_: &str| Ok(None);
        assert_eq!(
            resolve_local_endpoint_from(&unset),
            Ok((DEFAULT_LOCAL_HOST.to_string(), DEFAULT_LOCAL_PORT))
        );
        assert_eq!(
            resolve_discovery_port_from(&unset),
            Ok(DEFAULT_DISCOVERY_PORT)
        );
        let blank = |_: &str| Ok(Some("  ".to_string()));
        assert_eq!(
            resolve_local_endpoint_from(&blank),
            Ok((DEFAULT_LOCAL_HOST.to_string(), DEFAULT_LOCAL_PORT))
        );
        let set = |pairs: &[(&str, &str)]| {
            let pairs: Vec<(String, String)> = pairs
                .iter()
                .map(|(k, v)| (k.to_string(), v.to_string()))
                .collect();
            move |name: &str| {
                Ok(pairs
                    .iter()
                    .find(|(k, _)| k == name)
                    .map(|(_, v)| v.clone()))
            }
        };
        assert_eq!(
            resolve_local_endpoint_from(&set(&[
                ("VIBE_LOCAL_HOST", "[::1]"),
                ("VIBE_LOCAL_PORT", " 20130 "),
            ])),
            Ok(("::1".to_string(), 20130))
        );
        for (pairs, var) in [
            (
                vec![("VIBE_LOCAL_HOST", "evil.com/path")],
                "VIBE_LOCAL_HOST",
            ),
            (vec![("VIBE_LOCAL_HOST", "user@host")], "VIBE_LOCAL_HOST"),
            (vec![("VIBE_LOCAL_PORT", "2013O")], "VIBE_LOCAL_PORT"),
            (vec![("VIBE_LOCAL_PORT", "+20129")], "VIBE_LOCAL_PORT"),
            (vec![("VIBE_LOCAL_PORT", "0")], "VIBE_LOCAL_PORT"),
            (vec![("VIBE_LOCAL_PORT", "99999")], "VIBE_LOCAL_PORT"),
        ] {
            let err = resolve_local_endpoint_from(&set(&pairs)).unwrap_err();
            assert!(err.contains(var), "{err}");
        }
        let err =
            resolve_discovery_port_from(&set(&[("VIBE_LOCAL_DISCOVERY_PORT", "abc")])).unwrap_err();
        assert!(err.contains("VIBE_LOCAL_DISCOVERY_PORT"), "{err}");
        // The sentinel discovers nothing and probes nothing.
        assert!(discover_lan_workers(0, 50).is_empty());
        assert!(probe_vibe_local("", 0, 50).is_none());
    }

    #[test]
    fn offer_record_rejects_unusable_hosts_and_models() {
        for bad in [
            r#"{"version":1,"state":"accepted","host":"evil.com/path","port":20129}"#,
            r#"{"version":1,"state":"accepted","host":"a b","port":20129}"#,
            "{\"version\":1,\"state\":\"accepted\",\"host\":\"127.0.0.1\",\"port\":20129,\"model\":\"a\\u0001b\"}",
        ] {
            assert!(parse_local_offer(bad).is_err(), "{bad}");
        }
        let ok = parse_local_offer(r#"{"version":1,"state":"accepted","host":"::1","port":20129}"#)
            .unwrap();
        assert_eq!(ok.endpoint(), "http://[::1]:20129");
        assert_eq!(local_model_id("local:a\u{1}b"), None);
    }
}
