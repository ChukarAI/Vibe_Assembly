//! Vibe Router assignment client with optional auth and offline fallback.
//!
//! # Endpoint note
//!
//! The original wave brief named `GET /v1/assignment`; a 2026-10-08 probe
//! showed only the admin-guarded `/api/assignment` existed. The current
//! Vibe Router (verified 2026-11-18) serves the same payload publicly at
//! `GET /v1/assignment` while `/api/*` requires an admin key, so the
//! zero-config default is `/v1/assignment` with a fallback ladder:
//! configured path → public `/v1/assignment` → legacy `/api/assignment`
//! (on 404) → `/v1/models` auto-combo. Because the payload shape is not
//! fixed by a published contract, the parser accepts several plausible
//! field names and degrades to offline rather than guessing wrong.

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::io::Write;
use std::net::{TcpStream, ToSocketAddrs};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use crate::model_profile::StrengthTier;
use crate::modes::ReasoningEffort;

pub const DEFAULT_HOST: &str = "127.0.0.1";
pub const DEFAULT_PORT: u16 = 20128;
/// Public assignment endpoint on the current Vibe Router. The `/api` alias
/// is admin-key guarded, so the zero-config default must be the public path.
pub const DEFAULT_PATH: &str = "/v1/assignment";
/// Admin-guarded alias kept as a fallback for older/gateway-only setups.
pub const LEGACY_ASSIGNMENT_PATH: &str = "/api/assignment";
pub const DEFAULT_TIMEOUT_MS: u64 = 400;
/// The one assignment-probe budget every readiness verdict
/// surface shares (ADR-544): `up`, both doctors, `status`,
/// and human `models` judge the same endpoint with the same
/// budget, so the same gateway in the same minute cannot be
/// live on one surface and offline on another because one
/// probe allowed 200 ms and another 2 s. Matches the
/// `/v1/models` catalogue default (900 ms).
pub const ASSIGNMENT_PROBE_TIMEOUT_MS: u64 = 900;
/// OpenAI-compatible chat endpoint used by live planners.
pub const DEFAULT_CHAT_PATH: &str = "/v1/chat/completions";
/// Chat completions are slow on free tiers; the assignment probe stays short.
/// This is also the default per-call completion timeout (`call_timeout_ms`,
/// ADR-065): a role-map value or a per-call override wins over it.
pub const DEFAULT_CHAT_TIMEOUT_MS: u64 = 180_000;
/// Bounds for an explicit per-call completion timeout (`call_timeout_ms`,
/// ADR-065): 10 s..=600 s. Below 10 s a real model call cannot plausibly
/// answer (a value that small is a typo, e.g. seconds typed into a
/// milliseconds field); above 600 s one hung call would eat most of the
/// default 15-minute run deadline. Out-of-range input is an error, never
/// a silent clamp.
pub const MIN_CALL_TIMEOUT_MS: u64 = 10_000;
pub const MAX_CALL_TIMEOUT_MS: u64 = 600_000;
/// Hard cap on one whole HTTP response (head + body) on the
/// non-streaming path, and on a streamed completion's content
/// (ADR-184). The streaming path already refused bodies over
/// 16 MiB; the plain path read to EOF with no cap, so a hostile
/// or broken local endpoint could grow doctor/up (and any
/// completion) without bound. 16 MiB is far above any
/// assignment/models payload and above a 131072-token
/// completion's JSON envelope.
pub const MAX_HTTP_RESPONSE_BYTES: usize = 16 * 1024 * 1024;

/// Fail-closed validation for an explicit `call_timeout_ms`:
/// MIN_CALL_TIMEOUT_MS..=MAX_CALL_TIMEOUT_MS. Zero is not "no timeout"
/// (an unset value means the 180 s default); negative values cannot
/// reach here (the type is unsigned) but a JSON/CLI caller that supplies
/// one fails at its own parse layer.
pub fn validate_call_timeout_ms(value: u64) -> Result<u64, String> {
    if !(MIN_CALL_TIMEOUT_MS..=MAX_CALL_TIMEOUT_MS).contains(&value) {
        return Err(format!(
            "call_timeout_ms must be {MIN_CALL_TIMEOUT_MS}..={MAX_CALL_TIMEOUT_MS}"
        ));
    }
    Ok(value)
}
/// Default timeout for the Router model-catalogue fetch
/// (`GET /v1/models`, ADR-073): 900 ms, the historical fixed value
/// every call site used before it became configurable. Short enough
/// that a cold launch or pre-flight stays responsive when no Router
/// is running; a non-local Router (LAN, tunnel, cold gateway) can
/// legitimately need longer, which is what the override is for.
pub const DEFAULT_MODELS_TIMEOUT_MS: u64 = 900;
/// Bounds for an explicit models-fetch timeout (ADR-073):
/// 100..=30_000 ms. Below 100 ms no real gateway answers, so the
/// value is certainly a mistake (e.g. seconds typed into a
/// milliseconds field); above 30 s a dead Router would hold a
/// pre-flight hostage longer than the check is worth. Out-of-range
/// input is an error, never a silent clamp.
pub const MIN_MODELS_TIMEOUT_MS: u64 = 100;
pub const MAX_MODELS_TIMEOUT_MS: u64 = 30_000;
/// Environment variable that raises (or lowers) the models-fetch
/// timeout for every surface at once (ADR-073). The endpoint itself
/// is resolved separately (ADR-057); this variable shapes only how
/// long the catalogue fetch waits.
pub const MODELS_TIMEOUT_ENV: &str = "VIBE_ROUTER_MODELS_TIMEOUT_MS";

/// Fail-closed validation for an explicit models-fetch timeout:
/// MIN_MODELS_TIMEOUT_MS..=MAX_MODELS_TIMEOUT_MS. Zero is not "no
/// timeout" (an unset value means the 900 ms default).
pub fn validate_models_timeout_ms(value: u64) -> Result<u64, String> {
    if !(MIN_MODELS_TIMEOUT_MS..=MAX_MODELS_TIMEOUT_MS).contains(&value) {
        return Err(format!(
            "models timeout must be {MIN_MODELS_TIMEOUT_MS}..={MAX_MODELS_TIMEOUT_MS} ms"
        ));
    }
    Ok(value)
}

/// Resolve the effective models-fetch timeout (ADR-073).
///
/// Precedence, highest first: the explicit caller override (CLI
/// `--models-timeout-ms` / MCP `models_timeout_ms`) → the
/// `VIBE_ROUTER_MODELS_TIMEOUT_MS` environment variable → the
/// unchanged 900 ms default. Only the winning source is validated:
/// an explicit override is how an operator works around a broken
/// environment value, so a malformed variable does not refuse a
/// call that never consults it. A set-but-malformed variable with
/// no override is an error naming the variable and the offending
/// value, never a silent fallback to the default — the same
/// fail-closed rule as endpoint resolution (ADR-057). An empty or
/// whitespace-only value counts as unset.
pub fn resolve_models_timeout_ms(override_ms: Option<u64>) -> Result<u64, String> {
    if let Some(value) = override_ms {
        return validate_models_timeout_ms(value);
    }
    match std::env::var_os(MODELS_TIMEOUT_ENV) {
        None => Ok(DEFAULT_MODELS_TIMEOUT_MS),
        Some(value) => match value.into_string() {
            Ok(text) => resolve_models_timeout_ms_from(None, &|_| Some(text.clone())),
            Err(_) => Err(format!(
                "invalid {MODELS_TIMEOUT_ENV}: value is not valid UTF-8; unset it or set a plain-text value"
            )),
        },
    }
}

/// The pure core of [`resolve_models_timeout_ms`]: `get` reads the
/// environment variable by name (`None` = unset). Split out so the
/// precedence and validation rules are testable without mutating
/// the process environment shared by parallel tests.
pub fn resolve_models_timeout_ms_from(
    override_ms: Option<u64>,
    get: &dyn Fn(&str) -> Option<String>,
) -> Result<u64, String> {
    if let Some(value) = override_ms {
        return validate_models_timeout_ms(value);
    }
    let Some(raw) = get(MODELS_TIMEOUT_ENV) else {
        return Ok(DEFAULT_MODELS_TIMEOUT_MS);
    };
    let value = raw.trim();
    if value.is_empty() {
        return Ok(DEFAULT_MODELS_TIMEOUT_MS);
    }
    // Decimal digits only, like the port parser: `5s`, `1.5`, `-5`,
    // and `+5000` are typos to name, not shapes to guess at.
    let parsed = if value.bytes().all(|b| b.is_ascii_digit()) {
        value.parse::<u64>().ok()
    } else {
        None
    };
    match parsed {
        Some(n) => validate_models_timeout_ms(n).map_err(|_| {
            format!(
                "invalid {MODELS_TIMEOUT_ENV} `{}`: expected a timeout in milliseconds \
                 {MIN_MODELS_TIMEOUT_MS}..={MAX_MODELS_TIMEOUT_MS} (default {DEFAULT_MODELS_TIMEOUT_MS})",
                redact_endpoint_value(value)
            )
        }),
        None => Err(format!(
            "invalid {MODELS_TIMEOUT_ENV} `{}`: expected a timeout in milliseconds \
             {MIN_MODELS_TIMEOUT_MS}..={MAX_MODELS_TIMEOUT_MS} (default {DEFAULT_MODELS_TIMEOUT_MS})",
            redact_endpoint_value(value)
        )),
    }
}
/// Default per-call output cap (`max_tokens`) sent when the caller sets
/// none: 16_384 tokens (ADR-027). The old default of 4096 was proven too
/// small live: in the 2026-12-09 NVIDIA trial Nemotron 3 Lightning, a
/// reasoning model, burned the whole 4096-token budget on reasoning
/// alone and its patch JSON came back truncated mid-object, aborting the
/// run — while a light-reasoning model (Super VL) used only ~66-76
/// reasoning tokens and completed in a few hundred output tokens. 16384
/// is 4x the old default: room for a reasoning trace of several thousand
/// tokens plus a full JSON reply (a block patch is ~50-150 tokens; a
/// whole-file rewrite of up to 4 KiB is ~1,000-1,300 tokens) with margin.
/// The cap is a ceiling, not a target: a model that stops early spends
/// nothing extra, and the run-wide cost cap plus the step cap still bound
/// total spend.
pub const DEFAULT_MAX_TOKENS: u32 = 16_384;
/// Upper bound for an explicit `max_tokens`: 131_072 tokens. 128k is the
/// largest per-call output any current frontier model offers (GPT-5:
/// 128k; Claude/Gemini: 64k), so anything above it is certainly a
/// mistake, not a legitimate request. Out-of-range input is an error,
/// never a silent clamp.
pub const MAX_MAX_TOKENS: u32 = 131_072;

/// Fail-closed validation for an explicit `max_tokens`: 1..=MAX_MAX_TOKENS.
/// Zero is not "unlimited" (an unset value means the default); negative
/// values cannot reach here (the type is unsigned) but a JSON/CLI caller
/// that supplies one fails at its own parse layer.
pub fn validate_max_tokens(value: u32) -> Result<u32, String> {
    if value == 0 || value > MAX_MAX_TOKENS {
        return Err(format!("max_tokens must be 1..={MAX_MAX_TOKENS}"));
    }
    Ok(value)
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum RouterStatus {
    /// `GET /v1/assignment` answered with a usable role map:
    /// assignment-grade readiness (ADR-544).
    Live,
    /// `GET /v1/models` answered but the assignment endpoint
    /// did not return a usable role map (ADR-544): a
    /// catalogue-only gateway (9router, LiteLLM, Ollama, any
    /// OpenAI-compatible endpoint). The roles carried are a
    /// local auto-combo from the catalogue, never a Router
    /// assignment, and no surface may claim assignment-grade
    /// readiness (`live_ready`) from this verdict alone.
    CatalogueOnly,
    /// The gateway is unreachable, unauthorized, or said to fall back.
    Offline,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct RouterRole {
    pub mode: String,
    pub model: String,
    pub class: Option<String>,
    /// Recommended ticket size, e.g. "S" or "M".
    pub recommended_ticket_size: Option<String>,
    /// Context window in tokens, when the assignment states one
    /// (ADR-081: a strength-tier signal). Absent means not
    /// advertised, never zero.
    #[serde(default)]
    pub context_window: Option<u64>,
    /// Live status (`ready` / `cooling` / `rate_limited` /
    /// `unavailable`), when the assignment states one.
    #[serde(default)]
    pub status: Option<String>,
    /// ADR-094 model intelligence, when the assignment states it:
    /// family, free flag, tool support, stated strength tier and
    /// coding-strength permille. All absent = not advertised.
    #[serde(default)]
    pub family: Option<String>,
    #[serde(default)]
    pub free: Option<bool>,
    #[serde(default)]
    pub supports_tools: Option<bool>,
    #[serde(default)]
    pub stated_tier: Option<StrengthTier>,
    #[serde(default)]
    pub coding_strength_permille: Option<u32>,
    /// Router-advertised p50 latency for this role's model
    /// (`latency_p50_ms`, ADR-111). Absent/null = not
    /// advertised, never zero.
    #[serde(default)]
    pub latency_p50_ms: Option<u64>,
    /// ADR-181: observed-readiness evidence from the assignment's
    /// `readiness` object, when stated. `status: ready` alone is
    /// the Router's assignment claim; a `never_observed` basis or
    /// a last error with no observed success means no completion
    /// through that role has been seen to work, and surfaces must
    /// say so instead of reading `ready` as proof.
    #[serde(default)]
    pub readiness_basis: Option<String>,
    #[serde(default)]
    pub readiness_last_error_status: Option<u64>,
    #[serde(default)]
    pub readiness_last_success_age_secs: Option<u64>,
    #[serde(default)]
    pub readiness_retry_after_secs: Option<u64>,
}

impl RouterRole {
    /// Why this role's `ready` claim is not yet proof, when the
    /// assignment itself says so (ADR-181). `None` when readiness
    /// is unstated or a success has been observed since the last
    /// error the Router reports.
    pub fn readiness_warning(&self) -> Option<String> {
        let never = self.readiness_basis.as_deref() == Some("never_observed");
        let error_without_success = self.readiness_last_error_status.is_some()
            && self.readiness_last_success_age_secs.is_none();
        if !never && !error_without_success {
            return None;
        }
        let mut parts = vec![format!(
            "role `{}` ({}) is assigned ready but no successful completion has been observed",
            self.mode, self.model
        )];
        if let Some(status) = self.readiness_last_error_status {
            parts.push(format!("last upstream error HTTP {status}"));
        }
        if let Some(secs) = self.readiness_retry_after_secs {
            parts.push(format!("retry after {secs}s"));
        }
        Some(parts.join("; "))
    }
}

/// Parse stated model intelligence (ADR-094) from one advertised
/// object (a `/v1/models` entry or an assignment role). Tolerant
/// by design: every field optional, unknown shapes ignored, never
/// coerced. Accepted names — tier: `tier`|`strength_tier`|
/// `quality_tier` (canonical weak|standard|strong only); coding
/// strength: `coding_strength`|`coding_score`|`quality_score`|
/// `benchmark_score`|`strength_score`, also nested under
/// `intelligence`|`quality`|`benchmarks` (`coding`|`coding_strength`
/// |`score`); a 0..=1 score scales ×1000, 1<score≤100 scales ×10,
/// anything else is not a score. `family` string, `free` bool,
/// `supports_tools` bool.
pub(crate) type AdvertisedIntelligence = (
    Option<String>,
    Option<bool>,
    Option<bool>,
    Option<StrengthTier>,
    Option<u32>,
);

pub(crate) fn parse_intelligence(item: &serde_json::Value) -> AdvertisedIntelligence {
    let family = item
        .get("family")
        .and_then(|v| v.as_str())
        .map(str::to_string)
        .filter(|s| !s.trim().is_empty());
    let free = item.get("free").and_then(|v| v.as_bool());
    let supports_tools = item.get("supports_tools").and_then(|v| v.as_bool());
    let tier_of = |obj: &serde_json::Value| {
        ["tier", "strength_tier", "quality_tier"]
            .iter()
            .find_map(|k| obj.get(k).and_then(|v| v.as_str()))
            .and_then(|s| s.parse::<StrengthTier>().ok())
    };
    let score_of = |obj: &serde_json::Value, keys: &[&str]| {
        keys.iter()
            .find_map(|k| obj.get(k).and_then(|v| v.as_f64()))
            .and_then(|score| {
                if (0.0..=1.0).contains(&score) {
                    Some((score * 1000.0).round() as u32)
                } else if score > 1.0 && score <= 100.0 {
                    Some((score * 10.0).round() as u32)
                } else {
                    None
                }
            })
    };
    let mut stated_tier = tier_of(item);
    let mut permille = score_of(
        item,
        &[
            "coding_strength",
            "coding_score",
            "quality_score",
            "benchmark_score",
            "strength_score",
        ],
    );
    for nest in ["intelligence", "quality", "benchmarks"] {
        if let Some(obj) = item.get(nest).filter(|v| v.is_object()) {
            if stated_tier.is_none() {
                stated_tier = tier_of(obj);
            }
            if permille.is_none() {
                permille = score_of(obj, &["coding", "coding_strength", "score"]);
            }
        }
    }
    (family, free, supports_tools, stated_tier, permille)
}

/// Parse a Router-advertised p50 latency (`latency_p50_ms`,
/// ADR-111) from one advertised object. Only a positive
/// integer is a stated latency; absent, null, zero, float, or
/// string shapes are unknown — never coerced.
pub(crate) fn parse_latency_p50_ms(item: &serde_json::Value) -> Option<u64> {
    item.get("latency_p50_ms")
        .and_then(|v| v.as_u64())
        .filter(|n| *n > 0)
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct RouterTelemetry {
    pub cost_micros: Option<u64>,
    pub latency_ms: Option<u64>,
    pub cache_hit: Option<bool>,
    /// Measured decode throughput reported by a Vibe Local node.
    pub tok_per_sec: Option<f32>,
    /// Inference backend reported by a Vibe Local node (`vulkan|cuda|cpu`).
    pub backend: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RouterAssignment {
    pub status: RouterStatus,
    pub source: String,
    pub roles: Vec<RouterRole>,
    pub recommended_ticket_sizes: BTreeMap<String, String>,
    /// Set when offline: why we gave up, for the doctor command.
    /// Set when catalogue-only: exactly what answered
    /// (`GET /v1/models`) and what is missing (a usable
    /// `GET /v1/assignment` role map), ADR-544.
    pub detail: Option<String>,
    #[serde(default)]
    pub telemetry: RouterTelemetry,
    /// The advertised catalogue ids when the verdict is
    /// catalogue-only (ADR-544): the pool a caller may
    /// allocate from, kept whole instead of only the
    /// auto-combo role models. Empty for live/offline.
    #[serde(default)]
    pub catalogue_models: Vec<String>,
}

impl RouterAssignment {
    pub fn offline(detail: impl Into<String>) -> Self {
        Self {
            status: RouterStatus::Offline,
            source: "offline".to_string(),
            roles: Vec::new(),
            recommended_ticket_sizes: BTreeMap::new(),
            detail: Some(detail.into()),
            telemetry: RouterTelemetry::default(),
            catalogue_models: Vec::new(),
        }
    }

    pub fn is_live(&self) -> bool {
        self.status == RouterStatus::Live
    }

    pub fn is_catalogue_only(&self) -> bool {
        self.status == RouterStatus::CatalogueOnly
    }

    /// Roles a run may resolve through: a live assignment,
    /// or the labelled local auto-combo of a catalogue-only
    /// gateway (ADR-544). Readiness claims use `is_live`;
    /// model resolution may use this, stating the source.
    pub fn has_usable_roles(&self) -> bool {
        matches!(
            self.status,
            RouterStatus::Live | RouterStatus::CatalogueOnly
        )
    }

    /// The one verdict word every surface states (ADR-544):
    /// `live_assignment` | `catalogue_only` | `offline`.
    pub fn verdict(&self) -> &'static str {
        match self.status {
            RouterStatus::Live => "live_assignment",
            RouterStatus::CatalogueOnly => "catalogue_only",
            RouterStatus::Offline => "offline",
        }
    }

    pub fn model_names(&self) -> Vec<String> {
        self.roles.iter().map(|r| r.model.clone()).collect()
    }
}

/// Wire protocol a direct provider endpoint speaks. Custom providers in
/// the desktop carry one of these; it selects the request path, the auth
/// header shape, the payload shape and the response parser together.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum WireFormat {
    /// OpenAI chat-completions shape: `POST {base}/chat/completions`,
    /// `Authorization: Bearer <key>`.
    #[default]
    OpenAi,
    /// Anthropic Messages shape: `POST {base}/messages`, `x-api-key`
    /// header plus `anthropic-version`, native messages payload, and
    /// text extracted from the response content blocks.
    Anthropic,
}

/// The `anthropic-version` header value sent with every Messages request.
pub const ANTHROPIC_VERSION: &str = "2023-06-01";

/// The two headers an Anthropic Messages request carries beyond the base
/// set: the provider key as `x-api-key` (never as a Bearer token) and the
/// pinned API version.
pub fn anthropic_headers(api_key: &str) -> Vec<(String, String)> {
    vec![
        ("x-api-key".to_string(), api_key.to_string()),
        (
            "anthropic-version".to_string(),
            ANTHROPIC_VERSION.to_string(),
        ),
    ]
}

/// Outbound context-aware headers attached to Vibe-Link requests.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RequestContext {
    pub role: Option<String>,
    pub node_id: Option<u64>,
    /// Per-wire-attempt call identity (ADR-624), distinct
    /// from `node_id`, which names the session node and is
    /// legitimately reused while the head is unchanged.
    pub call_id: Option<String>,
    pub profile: Option<String>,
    pub is_retry: bool,
    /// Requested reasoning effort; resolved per model before emission.
    pub reasoning_effort: ReasoningEffort,
}

/// Mint a fresh call identity for one wire attempt
/// (ADR-624): a per-process nonce (pid mixed with the
/// first mint's nanosecond clock) plus a monotonic
/// sequence, so retries, fallbacks, resumes, and chat
/// continuations never reuse an earlier attempt's id.
/// Gaps are fine; reuse is not.
pub fn next_call_id() -> String {
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::OnceLock;
    static SEQ: AtomicU64 = AtomicU64::new(1);
    static NONCE: OnceLock<u64> = OnceLock::new();
    let nonce = *NONCE.get_or_init(|| {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(0);
        nanos ^ ((std::process::id() as u64) << 32)
    });
    format!("call-{nonce:x}-{}", SEQ.fetch_add(1, Ordering::SeqCst))
}

impl RequestContext {
    pub fn headers(&self) -> Vec<(String, String)> {
        let mut h = Vec::new();
        if let Some(r) = &self.role {
            h.push(("X-Vibe-Role".to_string(), r.clone()));
        }
        if let Some(id) = self.node_id {
            h.push(("X-Vibe-Node-Id".to_string(), id.to_string()));
        }
        if let Some(id) = &self.call_id {
            h.push(("X-Vibe-Call-Id".to_string(), id.clone()));
        }
        if let Some(p) = &self.profile {
            h.push(("X-Vibe-Profile".to_string(), p.clone()));
        }
        if self.is_retry {
            h.push(("X-Vibe-Retry".to_string(), "1".to_string()));
            h.push(("Cache-Control".to_string(), "no-cache".to_string()));
        }
        h
    }
}

/// Whether a credential may travel in a header value: non-empty
/// with no whitespace or control characters (ADR-204). Anything
/// else would inject header lines into the raw request head, so
/// producers refuse it whole instead of sending a mangled form.
/// Public so the desktop provider form and preference-blob parser
/// apply the request layer's own rule at creation time, the same
/// boundary ADR-277 set for `parse_provider_base_url`.
pub fn usable_credential(value: &str) -> bool {
    !value.is_empty() && !value.chars().any(|c| c.is_whitespace() || c.is_control())
}

/// Optional authorization for the gateway.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RouterAuth {
    /// Sent as `Authorization: Bearer <token>`.
    pub bearer: Option<String>,
    /// Sent as `X-API-Key: <key>`.
    pub api_key: Option<String>,
}

impl RouterAuth {
    /// Read credentials from the environment.
    ///
    /// `VIBE_ROUTER_TOKEN` and `VIBE_ROUTER_API_KEY` are checked first, then
    /// the common aliases, so no configuration is required when the gateway
    /// is unauthenticated on localhost.
    pub fn from_env() -> Self {
        Self::from_env_values(|key| std::env::var(key).ok())
    }

    fn from_env_values(get: impl Fn(&str) -> Option<String>) -> Self {
        // ADR-204: a credential carrying whitespace or controls
        // would inject header lines into the raw HTTP request
        // (the local-token rule, ADR-185, applied to the Router
        // pair). It is refused whole, and an empty or unusable
        // primary no longer masks a usable alias behind it.
        let pick = |keys: &[&str]| -> Option<String> {
            keys.iter().find_map(|key| {
                get(key)
                    .map(|value| value.trim().to_string())
                    .filter(|value| usable_credential(value))
            })
        };
        Self {
            bearer: pick(&[
                "VIBE_ROUTER_TOKEN",
                "VIBE_ROUTER_BEARER",
                "NINEROUTER_API_KEY",
            ]),
            api_key: pick(&["VIBE_ROUTER_API_KEY", "VIBE_ROUTER_KEY"]),
        }
    }

    /// Auto-handshake: check environment first, then optional legacy token files.
    pub fn discover(workspace_root: Option<&Path>) -> Self {
        Self::discover_with_env(workspace_root, |key| std::env::var(key).ok())
    }

    fn discover_with_env(
        workspace_root: Option<&Path>,
        get: impl Fn(&str) -> Option<String>,
    ) -> Self {
        let from_env = Self::from_env_values(get);
        if !from_env.is_empty() {
            return from_env;
        }

        let from_legacy = legacy_token_path(workspace_root)
            .and_then(|(path, workspace_seeded)| read_legacy_token_file(&path, workspace_seeded))
            .map(|token| token.trim().to_string())
            .filter(|token| usable_credential(token))
            .map(|token| Self {
                bearer: Some(token),
                api_key: None,
            });
        from_legacy.unwrap_or(from_env)
    }

    pub fn is_empty(&self) -> bool {
        self.bearer.is_none() && self.api_key.is_none()
    }

    fn headers(&self) -> Vec<(String, String)> {
        let mut h = vec![
            ("Accept".to_string(), "application/json".to_string()),
            (
                "User-Agent".to_string(),
                "vibe-assembly/2.0 (va-core router client)".to_string(),
            ),
        ];
        if let Some(t) = &self.bearer {
            h.push(("Authorization".to_string(), format!("Bearer {t}")));
        }
        if let Some(k) = &self.api_key {
            h.push(("X-API-Key".to_string(), k.clone()));
        }
        h
    }
}

/// Bounded legacy-token read (ADR-212): a token file is a few
/// dozen bytes, so 64 KiB is generous. A workspace-seeded
/// candidate must be a regular file, never a symlink: a
/// stranger checkout could otherwise point it at a single-line
/// secret outside the workspace and have it sent to the Router
/// as a bearer credential, or at a FIFO/huge file and hang or
/// OOM discovery. Home candidates are the operator's own
/// dotfiles, where a symlink is legitimate; the target must
/// still be a regular file within the cap.
fn read_legacy_token_file(path: &Path, workspace_seeded: bool) -> Option<String> {
    const MAX_TOKEN_BYTES: u64 = 64 * 1024;
    let meta = std::fs::symlink_metadata(path).ok()?;
    if workspace_seeded && meta.file_type().is_symlink() {
        return None;
    }
    let meta = std::fs::metadata(path).ok()?;
    if !meta.is_file() || meta.len() > MAX_TOKEN_BYTES {
        return None;
    }
    use std::io::Read as _;
    let file = std::fs::File::open(path).ok()?;
    let mut raw = String::new();
    file.take(MAX_TOKEN_BYTES + 1)
        .read_to_string(&mut raw)
        .ok()?;
    if raw.len() as u64 > MAX_TOKEN_BYTES {
        return None;
    }
    Some(raw)
}

/// Legacy token candidates in discovery order (ADR-222):
/// workspace-seeded first, then the operator's home
/// dotfiles. A home base counts only when absolute: an
/// empty or relative `HOME`/`USERPROFILE` resolves against
/// the launch directory, so the candidate was a
/// workspace-seeded file wearing the operator-dotfile
/// trust class, where a symlink is allowed, and a planted
/// `.vibe_router_token` symlink could point at a
/// single-line secret outside the workspace and have it
/// sent to the Router as a bearer token, defeating the
/// ADR-212 seeded-symlink rule.
fn legacy_token_candidates(
    workspace_root: Option<&Path>,
    userprofile: Option<&std::ffi::OsStr>,
    home: Option<&std::ffi::OsStr>,
) -> Vec<(PathBuf, bool)> {
    // (path, workspace_seeded): seeded candidates are held to
    // the no-symlink rule in read_legacy_token_file.
    let mut candidates: Vec<(PathBuf, bool)> = Vec::new();
    if let Some(root) = workspace_root {
        candidates.push((root.join(".vibe_router_token"), true));
        candidates.push((root.join(".ai").join(".vibe_router_token"), true));
        candidates.push((root.join("portable_data").join(".vibe_router_token"), true));
    }
    if let Some(userprofile) = userprofile.map(PathBuf::from).filter(|p| p.is_absolute()) {
        candidates.push((userprofile.join(".vibe_router_token"), false));
    }
    if let Some(home) = home.map(PathBuf::from).filter(|p| p.is_absolute()) {
        candidates.push((home.join(".vibe_router_token"), false));
        candidates.push((
            home.join(".config").join("vibe_router").join("token"),
            false,
        ));
    }
    candidates
}

fn legacy_token_path(workspace_root: Option<&Path>) -> Option<(PathBuf, bool)> {
    let candidates = legacy_token_candidates(
        workspace_root,
        std::env::var_os("USERPROFILE").as_deref(),
        std::env::var_os("HOME").as_deref(),
    );
    candidates.into_iter().find(|(path, seeded)| {
        // A seeded candidate under a symlinked subdirectory
        // (.ai, portable_data) is outside state wearing a
        // workspace path; the root itself may be a symlink.
        if *seeded {
            if let (Some(root), Some(parent)) = (workspace_root, path.parent()) {
                if parent != root
                    && std::fs::symlink_metadata(parent)
                        .map(|m| m.file_type().is_symlink())
                        .unwrap_or(false)
                {
                    return false;
                }
            }
        }
        // ADR-204: an unusable (whitespace/control-bearing)
        // token file does not mask a later usable candidate,
        // the same rule the empty-file case already had.
        read_legacy_token_file(path, *seeded)
            .map(|token| usable_credential(token.trim()))
            .unwrap_or(false)
    })
}

/// A single OpenAI-compatible chat message.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
}

impl ChatMessage {
    pub fn system(content: impl Into<String>) -> Self {
        Self {
            role: "system".to_string(),
            content: content.into(),
        }
    }

    pub fn user(content: impl Into<String>) -> Self {
        Self {
            role: "user".to_string(),
            content: content.into(),
        }
    }

    pub fn assistant(content: impl Into<String>) -> Self {
        Self {
            role: "assistant".to_string(),
            content: content.into(),
        }
    }
}

/// Parsed result of a real chat completion.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ChatCompletion {
    /// The assistant message content, verbatim.
    pub content: String,
    /// Model id echoed by the gateway, when present.
    pub model: Option<String>,
    /// `finish_reason` from the first choice, when present.
    pub finish_reason: Option<String>,
    /// Cost / latency / cache telemetry scraped from response headers.
    pub telemetry: RouterTelemetry,
    /// Raw decoded JSON body, kept for diagnostics and tolerant re-parsing.
    pub raw: serde_json::Value,
    /// The provider returned reasoning but no final content
    /// (ADR-140): a wire `reasoning_content`/`reasoning` field or
    /// an Anthropic `thinking` block with empty/absent text.
    /// `content` is empty in that case; the flag lets the planner
    /// name the shape (reasoning-only protocol termination)
    /// instead of mistaking it for a plain empty reply. The
    /// reasoning text itself is never carried into a prompt.
    #[serde(default)]
    pub reasoning_only: bool,
}

impl ChatCompletion {
    /// Extract `<think>...</think>` reasoning text, if the model emitted any.
    pub fn reasoning(&self) -> Option<String> {
        let start = find_ascii_tag(&self.content, "<think>")? + "<think>".len();
        let end = find_ascii_tag(&self.content[start..], "</think>")? + start;
        Some(self.content[start..end].trim().to_string())
    }

    /// Content with any `<think>...</think>` blocks removed.
    pub fn content_without_reasoning(&self) -> String {
        strip_think_blocks(&self.content)
    }
}

/// Byte offset of an ASCII `tag` in `text`, matched
/// case-insensitively on the original bytes (ADR-235). The
/// previous shape searched a `to_lowercase()` copy and applied
/// its offsets to the original: Unicode lowercase changes byte
/// length (Kelvin sign U+212A shrinks 3 bytes to 1, dotted
/// capital I U+0130 grows 2 to 3), so model output carrying
/// such a character before a think tag sliced at a shifted
/// offset — corrupting the visible reply, leaking reasoning,
/// or panicking on a non-char-boundary. Tags are ASCII, so
/// ASCII folding on the original is exact; a lookalike such
/// as `<thin\u{212A}>` is not a think tag and stays visible.
fn find_ascii_tag(text: &str, tag: &str) -> Option<usize> {
    text.as_bytes()
        .windows(tag.len())
        .position(|window| window.eq_ignore_ascii_case(tag.as_bytes()))
}

/// Remove every `<think>...</think>` block from `text` (case-insensitive).
pub fn strip_think_blocks(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    loop {
        let Some(start) = find_ascii_tag(rest, "<think>") else {
            out.push_str(rest);
            break;
        };
        out.push_str(&rest[..start]);
        let after_open = start + "<think>".len();
        let Some(rel_end) = find_ascii_tag(&rest[after_open..], "</think>") else {
            // Unclosed trace: drop the remainder rather than leak it.
            break;
        };
        rest = &rest[after_open + rel_end + "</think>".len()..];
    }
    out.trim().to_string()
}

/// Visible prefix of a partially streamed reply (ADR-116):
/// closed `<think>...</think>` blocks removed, and everything
/// from an unclosed `<think>` onward held back until it
/// closes — streamed display must not leak reasoning that
/// the final cleaned reply would strip. No trimming, so the
/// result is prefix-stable as more deltas arrive.
pub fn visible_stream_text(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut rest = raw;
    loop {
        let Some(start) = find_ascii_tag(rest, "<think>") else {
            // Hold back a trailing partial "<think" prefix. A
            // suffix matching ASCII tag bytes is ASCII in the
            // original too, so the cut is a char boundary.
            let mut cut = rest.len();
            for n in 1.."<think>".len() {
                if rest.len() >= n
                    && rest.as_bytes()[rest.len() - n..].eq_ignore_ascii_case(&b"<think>"[..n])
                {
                    cut = rest.len() - n;
                    break;
                }
            }
            out.push_str(&rest[..cut]);
            break;
        };
        out.push_str(&rest[..start]);
        let after_open = start + "<think>".len();
        let Some(rel_end) = find_ascii_tag(&rest[after_open..], "</think>") else {
            break;
        };
        rest = &rest[after_open + rel_end + "</think>".len()..];
    }
    out
}

/// Redact a credential-bearing value for display (ADR-339):
/// userinfo before the last `@` in the authority, everything
/// after a `?` or `#`, and control characters never reach the
/// output, and the shown value is length-bounded so a long
/// pasted secret in a numeric slot cannot ride out whole.
/// Ordinary typos stay visible so they can be fixed. ADR-184
/// redacted proxy userinfo only; the endpoint validators
/// quoted the offending value verbatim, so the refusal leaked
/// the very credential it refused into doctor output and logs.
fn redact_endpoint_value(value: &str) -> String {
    let cleaned: String = value
        .chars()
        .map(|c| if c.is_control() { '\u{fffd}' } else { c })
        .collect();
    let (head, tail) = match cleaned.find(['?', '#']) {
        Some(at) => (
            cleaned[..at].to_string(),
            format!("{}***", &cleaned[at..at + 1]),
        ),
        None => (cleaned, String::new()),
    };
    let authority_start = head.find("://").map(|at| at + 3).unwrap_or(0);
    let authority_end = head[authority_start..]
        .find('/')
        .map(|at| authority_start + at)
        .unwrap_or(head.len());
    let shown = match head[authority_start..authority_end].rfind('@') {
        Some(at) => format!(
            "{}***@{}",
            &head[..authority_start],
            &head[authority_start + at + 1..]
        ),
        None => head,
    };
    let shown = format!("{shown}{tail}");
    if shown.chars().count() > 64 {
        let cut: String = shown.chars().take(64).collect();
        format!("{cut}...")
    } else {
        shown
    }
}

/// Redact URL userinfo from a proxy string for display
/// (ADR-184): proxy env values commonly embed credentials
/// (`http://user:pass@host`), and the assignment-offline
/// detail quoting one verbatim leaked them into doctor/up
/// output and any log capturing it.
fn redact_proxy_url(value: &str) -> String {
    redact_endpoint_value(value)
}

/// Discover active host proxies or local VPN tunnel ports.
/// Display-shaped: credentials in proxy URLs are redacted.
pub fn discover_host_proxies() -> Vec<String> {
    let mut proxies = Vec::new();

    for var in &[
        "HTTPS_PROXY",
        "HTTP_PROXY",
        "ALL_PROXY",
        "https_proxy",
        "http_proxy",
        "all_proxy",
    ] {
        if let Ok(val) = std::env::var(var) {
            let trimmed = val.trim();
            let redacted = redact_proxy_url(trimmed);
            if !trimmed.is_empty() && !proxies.contains(&redacted) {
                proxies.push(redacted);
            }
        }
    }

    for port in [10808, 10809, 7890, 2080] {
        let addr_str = format!("127.0.0.1:{port}");
        if let Ok(mut addrs) = addr_str.to_socket_addrs() {
            if let Some(addr) = addrs.next() {
                if TcpStream::connect_timeout(&addr, Duration::from_millis(40)).is_ok() {
                    proxies.push(format!("http://127.0.0.1:{port}"));
                }
            }
        }
    }

    proxies
}

/// Perform an HTTP/1.1 request and return `(status, headers, body)`.
///
/// Map a body-read error to the timeout spelling the fallback classifier
/// matches on, when it is one.
///
/// A SO_RCVTIMEO expiry surfaces as EAGAIN/`WouldBlock` on Linux and as
/// WSAETIMEDOUT/`TimedOut` (os error 10060) on Windows (ADR-029/ADR-034).
/// The socket always has a read timeout set and is blocking, so either
/// kind on a body read can only mean the timeout fired; the raw detail is
/// kept in parens for diagnosis. No retry loop: re-reading would defeat
/// the timeout bound. This helper is body-read-only by construction: it
/// is called only from the `read_to_end` site below, never from the
/// connect path (whose errors carry the separate `connect:` prefix), so a
/// connect timeout can never be relabeled as a read timeout.
fn normalize_read_error(e: &std::io::Error) -> String {
    if e.kind() == std::io::ErrorKind::WouldBlock || e.kind() == std::io::ErrorKind::TimedOut {
        format!("read: timed out ({e})")
    } else {
        format!("read: {e}")
    }
}

/// Routing is intentionally dependency-free: the gateway is a local
/// OpenAI-compatible HTTP endpoint, so a raw `TcpStream` keeps the workspace
/// offline-buildable and avoids pulling a full HTTP client. Direct
/// `https://` provider endpoints are the one exception — they go through
/// the OS WinHTTP stack (see `http_request_ex` and `winhttp`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn http_request(
    method: &str,
    host: &str,
    port: u16,
    path: &str,
    auth: &RouterAuth,
    ctx: &RequestContext,
    body: Option<&str>,
    timeout: Duration,
) -> Result<(u16, BTreeMap<String, String>, String), String> {
    http_request_ex(
        method,
        host,
        port,
        path,
        auth,
        ctx,
        &[],
        false,
        body,
        timeout,
    )
}

/// `host:port` authority for dialing and the `Host:` header: a
/// bare IPv6 literal is bracketed (ADR-204; `[::1]` already
/// bracketed by the endpoint parsers stays as is).
fn request_authority(host: &str, port: u16) -> String {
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

/// Fail-closed request-head validation (ADR-204). The method is
/// an uppercase token, the host a bare hostname/IP (bracketed or
/// bare IPv6 must parse), the port non-zero, and the path
/// absolute with no whitespace or controls. Error text never
/// echoes the offending component: a header value or host may
/// carry a credential, and errors reach doctor/logs.
pub(crate) fn validate_request_head(
    method: &str,
    host: &str,
    port: u16,
    path: &str,
) -> Result<(), String> {
    if method.is_empty() || !method.bytes().all(|b| b.is_ascii_uppercase() || b == b'-') {
        return Err("refusing HTTP request with a malformed method".to_string());
    }
    if port == 0 {
        return Err("refusing HTTP request to port 0".to_string());
    }
    let bracketed = host.strip_prefix('[').and_then(|h| h.strip_suffix(']'));
    let bare = bracketed.unwrap_or(host);
    let host_ok = bracketed.is_none_or(|inside| inside.parse::<std::net::Ipv6Addr>().is_ok())
        && !bare.is_empty()
        && bare.len() <= 253
        && !bare
            .chars()
            .any(|c| c.is_whitespace() || c.is_control() || matches!(c, '/' | '@' | '?' | '#'))
        && (!bare.contains(':') || bare.parse::<std::net::Ipv6Addr>().is_ok());
    if !host_ok {
        return Err("refusing HTTP request with a malformed host".to_string());
    }
    if !path.starts_with('/') || path.chars().any(|c| c.is_whitespace() || c.is_control()) {
        return Err("refusing HTTP request with a malformed path".to_string());
    }
    Ok(())
}

/// One header line, validated (ADR-204): token name, value with
/// no CR/LF or other controls. The value is never echoed.
pub(crate) fn validate_header(name: &str, value: &str) -> Result<(), String> {
    let name_ok = header_name_ok(name);
    if !name_ok {
        // The name itself is the hostile component; never echo it.
        return Err("refusing HTTP request with a malformed header name".to_string());
    }
    if value.chars().any(|c| c.is_control()) {
        return Err(format!(
            "refusing HTTP request with a malformed {name} header"
        ));
    }
    Ok(())
}

/// How a raw-TCP response body is framed (ADR-240), decided
/// once from validated headers so the synchronous, streaming,
/// and local-node paths cannot frame the same bytes three ways.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ResponseFraming {
    Chunked,
    Length(usize),
    Close,
}

fn header_name_ok(name: &str) -> bool {
    !name.is_empty()
        && name.bytes().all(|b| {
            b.is_ascii_alphanumeric()
                || matches!(
                    b,
                    b'!' | b'#'
                        | b'$'
                        | b'%'
                        | b'&'
                        | b'\''
                        | b'*'
                        | b'+'
                        | b'-'
                        | b'.'
                        | b'^'
                        | b'_'
                        | b'`'
                        | b'|'
                        | b'~'
                )
        })
}

/// Strict inbound response-head parsing (ADR-240). The three
/// raw-TCP readers each hand-rolled this with `lines()` and a
/// last-wins map: a duplicate `Content-Length`, a
/// `Transfer-Encoding` beside a length, a bare-LF or obs-fold
/// line smuggling a framing header past a stricter proxy, a
/// space before the colon, a colon-less line, and a
/// `Transfer-Encoding: xchunked` substring all framed a body
/// some other parser would frame differently, and an interim
/// `103` head posed as the final response. One parser now:
/// CRLF lines only, an `HTTP/1.0|1.1` status line with a
/// three-digit code, token header names with no space before
/// the colon, no folded or colon-less lines, no controls, and
/// a duplicate of any header this client interprets
/// (length/encoding/type, and the telemetry headers whose
/// values become measured cost/latency/cache state) refuses
/// instead of last-wins.
/// Uninterpreted duplicates keep last-wins: `Set-Cookie` and
/// kin are legitimately repeated and decide nothing here.
pub(crate) fn parse_response_head(head: &[u8]) -> Result<(u16, BTreeMap<String, String>), String> {
    let malformed = |why: &str| format!("malformed HTTP response: {why}");
    for (index, byte) in head.iter().enumerate() {
        let bare_lf = *byte == b'\n' && (index == 0 || head[index - 1] != b'\r');
        let bare_cr = *byte == b'\r' && head.get(index + 1) != Some(&b'\n');
        if bare_lf || bare_cr {
            return Err(malformed("bare CR/LF in response head"));
        }
        if (*byte < 0x20 && !matches!(byte, b'\r' | b'\n' | b'\t')) || *byte == 0x7f {
            return Err(malformed("control character in response head"));
        }
    }
    let text = String::from_utf8_lossy(head);
    let mut lines = text.split("\r\n");
    let status_line = lines.next().unwrap_or("");
    let mut parts = status_line.splitn(3, ' ');
    let version = parts.next().unwrap_or("");
    if !matches!(version, "HTTP/1.0" | "HTTP/1.1") {
        return Err(malformed("no HTTP/1.x status line"));
    }
    let code = parts.next().unwrap_or("");
    if code.len() != 3 || !code.bytes().all(|b| b.is_ascii_digit()) {
        return Err(malformed("no three-digit status code"));
    }
    let status: u16 = code
        .parse()
        .map_err(|_| malformed("no three-digit status code"))?;
    if !(100..=599).contains(&status) {
        return Err(malformed("status code out of range"));
    }
    if let Some(reason) = parts.next() {
        if reason.starts_with(' ') {
            return Err(malformed("malformed status line"));
        }
    }
    let mut headers = BTreeMap::new();
    for line in lines {
        if line.is_empty() {
            return Err(malformed("empty line inside response head"));
        }
        if line.starts_with([' ', '\t']) {
            return Err(malformed("folded header line"));
        }
        let (name, value) = line
            .split_once(':')
            .ok_or_else(|| malformed("header line without colon"))?;
        if !header_name_ok(name) {
            return Err(malformed("malformed header name"));
        }
        let name = name.to_ascii_lowercase();
        if matches!(
            name.as_str(),
            "content-length"
                | "transfer-encoding"
                | "content-type"
                | "content-encoding"
                | "x-vibe-router-cost-micros"
                | "x-vr-cost-micros"
                | "x-vibe-cost-micros"
                | "x-vibe-router-latency-ms"
                | "x-vr-latency-ms"
                | "x-vibe-latency-ms"
                | "x-vr-cache"
                | "x-vibe-cache"
                | "x-vibe-local-tok-per-sec"
                | "x-vibe-local-backend"
        ) && headers.contains_key(&name)
        {
            return Err(malformed("duplicate framing/content header"));
        }
        headers.insert(name, value.trim_matches([' ', '\t']).to_string());
    }
    Ok((status, headers))
}

/// Framing decision from validated headers (ADR-240): exactly
/// `chunked` transfer coding (never a substring, never a
/// coding stack this client cannot decode), no length beside
/// it, digits-only length, and no content-encoding this
/// client would hand to the JSON parser still encoded.
pub(crate) fn response_framing(
    headers: &BTreeMap<String, String>,
) -> Result<ResponseFraming, String> {
    let malformed = |why: &str| format!("malformed HTTP response: {why}");
    if let Some(encoding) = headers.get("content-encoding") {
        if !encoding.eq_ignore_ascii_case("identity") {
            return Err(malformed("undecoded content-encoding"));
        }
    }
    if let Some(transfer) = headers.get("transfer-encoding") {
        if headers.contains_key("content-length") {
            return Err(malformed(
                "transfer-encoding and content-length both present",
            ));
        }
        if transfer.eq_ignore_ascii_case("chunked") {
            return Ok(ResponseFraming::Chunked);
        }
        return Err(malformed("undecoded transfer-encoding"));
    }
    if let Some(declared) = headers.get("content-length") {
        if declared.is_empty() || !declared.bytes().all(|b| b.is_ascii_digit()) {
            return Err(malformed("bad content-length"));
        }
        let declared: usize = declared
            .parse()
            .map_err(|_| malformed("bad content-length"))?;
        return Ok(ResponseFraming::Length(declared));
    }
    Ok(ResponseFraming::Close)
}

/// Whole-buffer body under its framing promise (ADR-249).
/// A declared length is exact, not a prefix: a short body is
/// truncated even when the prefix parses as JSON, and bytes
/// past it were sliced away, so a second response smuggled
/// behind the first was invisible (ADR-246's stated limit,
/// the length-framed twin of its chunked trailing byte).
/// The synchronous and local-node readers share this so the
/// promise cannot be kept by one and waived by the other.
pub(crate) fn framed_body(raw_body: &[u8], framing: ResponseFraming) -> Result<Vec<u8>, String> {
    match framing {
        ResponseFraming::Chunked => decode_chunked(raw_body),
        ResponseFraming::Length(declared) => {
            if raw_body.len() < declared {
                return Err(format!(
                    "malformed HTTP response: body truncated ({} of {declared} bytes)",
                    raw_body.len()
                ));
            }
            if raw_body.len() > declared {
                return Err(trailing_past_length(raw_body.len(), declared));
            }
            Ok(raw_body.to_vec())
        }
        ResponseFraming::Close => Ok(raw_body.to_vec()),
    }
}

/// The one trailing-bytes refusal (ADR-249), shared by the
/// whole-buffer and streaming length-framed readers.
fn trailing_past_length(received: usize, declared: usize) -> String {
    format!(
        "malformed HTTP response: {} trailing byte(s) past declared content-length {declared}",
        received - declared
    )
}

/// Split the final response head off `buf` (ADR-240), skipping
/// interim 1xx heads (100/103 and kin; 101 is an upgrade this
/// client never requested and refuses). `Ok(None)` means no
/// complete final head yet: whole-buffer callers refuse, the
/// streaming reader reads more under its total deadline. The
/// returned offset is where the body starts.
pub(crate) type ResponseHead = (u16, BTreeMap<String, String>, usize);

pub(crate) fn split_response_head(buf: &[u8]) -> Result<Option<ResponseHead>, String> {
    let mut offset = 0usize;
    for _ in 0..8 {
        let Some(at) = buf[offset..].windows(4).position(|w| w == b"\r\n\r\n") else {
            if buf.len() - offset > 64 * 1024 {
                return Err("malformed HTTP response: head over 64 KiB".to_string());
            }
            return Ok(None);
        };
        if at > 64 * 1024 {
            return Err("malformed HTTP response: head over 64 KiB".to_string());
        }
        let (status, headers) = parse_response_head(&buf[offset..offset + at])?;
        let body_start = offset + at + 4;
        if status == 101 {
            return Err("malformed HTTP response: unexpected 101 upgrade".to_string());
        }
        if (100..200).contains(&status) {
            offset = body_start;
            continue;
        }
        return Ok(Some((status, headers, body_start)));
    }
    Err("malformed HTTP response: too many interim heads".to_string())
}

/// [`http_request`] plus the two extensions direct provider endpoints
/// need: `extra_headers` appended after the auth and context headers (the
/// Anthropic auth pair rides here), and `tls`, which routes the exchange
/// through the WinHTTP HTTPS transport (see `winhttp`) instead of the raw
/// TCP one. TLS failures surface as `Err` — fail closed, never a silent
/// downgrade to plain HTTP.
#[allow(clippy::too_many_arguments)]
fn http_request_ex(
    method: &str,
    host: &str,
    port: u16,
    path: &str,
    auth: &RouterAuth,
    ctx: &RequestContext,
    extra_headers: &[(String, String)],
    tls: bool,
    body: Option<&str>,
    timeout: Duration,
) -> Result<(u16, BTreeMap<String, String>, String), String> {
    // ADR-204: the request head is framed by interpolation, so
    // every component is validated before any socket or WinHTTP
    // handle exists. A hostile or typo'd host, path, method, or
    // header (a provider key with a newline, a role/profile
    // carrying CRLF) refuses here instead of injecting request
    // or header lines; producers validate too, this is the
    // boundary that cannot be bypassed.
    validate_request_head(method, host, port, path)?;
    let mut headers: Vec<(String, String)> = auth.headers();
    headers.extend(ctx.headers());
    headers.extend(extra_headers.iter().cloned());
    for (name, value) in &headers {
        validate_header(name, value)?;
    }
    if tls {
        // The TCP path adds Content-Type while framing the request head;
        // the WinHTTP header block needs it spelled out.
        let mut tls_headers = headers;
        if body.is_some() {
            tls_headers.push(("Content-Type".to_string(), "application/json".to_string()));
        }
        let response = crate::winhttp::request(
            method,
            host,
            port,
            path,
            &tls_headers,
            body.unwrap_or(""),
            timeout.as_millis() as u64,
        )?;
        return Ok((response.status, response.headers, response.body));
    }
    // ADR-184: `timeout` is a total exchange budget, not a
    // per-read idle bound. A slow-drip endpoint (one byte just
    // inside every read timeout) used to hold doctor/up and
    // completions open forever, and `read_to_end` grew memory
    // without bound on a huge body. Every phase now draws from
    // one deadline and the whole response is capped.
    if timeout.is_zero() {
        return Err("read: timed out (zero timeout budget)".to_string());
    }
    let started = Instant::now();
    let deadline = started
        .checked_add(timeout)
        .unwrap_or_else(|| started + Duration::from_secs(3600));
    let remaining = |deadline: Instant| -> Result<Duration, String> {
        deadline
            .checked_duration_since(Instant::now())
            .filter(|d| !d.is_zero())
            .ok_or_else(|| "read: timed out (total exchange budget exhausted)".to_string())
    };
    let authority = request_authority(host, port);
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

    let mut req = format!("{method} {path} HTTP/1.1\r\nHost: {authority}\r\n");
    for (k, v) in &headers {
        req.push_str(&format!("{k}: {v}\r\n"));
    }
    if let Some(payload) = body {
        req.push_str("Content-Type: application/json\r\n");
        req.push_str(&format!("Content-Length: {}\r\n", payload.len()));
    }
    req.push_str("Connection: close\r\n\r\n");
    if let Some(payload) = body {
        req.push_str(payload);
    }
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
            .map_err(|e| normalize_read_error(&e))?;
        if read == 0 {
            break;
        }
        if buf.len() + read > MAX_HTTP_RESPONSE_BYTES {
            return Err(format!(
                "malformed HTTP response: over {} MiB cap",
                MAX_HTTP_RESPONSE_BYTES / (1024 * 1024)
            ));
        }
        buf.extend_from_slice(&chunk[..read]);
    }

    // Split head/body on bytes: chunk sizes and content-length
    // count bytes, and lossy UTF-8 conversion first would move
    // every offset after a multibyte or invalid sequence (the
    // old string-slicing chunk decoder could panic on a chunk
    // boundary inside a character). Head syntax, interim 1xx
    // heads, and framing are the shared strict parser's
    // (ADR-240); a buffer with no complete final head is
    // malformed, never a partial result.
    let (status, headers, body_start) =
        split_response_head(&buf)?.ok_or_else(|| "malformed HTTP response".to_string())?;
    let raw_body = &buf[body_start..];
    let decoded_bytes = framed_body(raw_body, response_framing(&headers)?)?;
    let decoded = String::from_utf8_lossy(&decoded_bytes).into_owned();

    Ok((status, headers, decoded))
}

#[allow(clippy::too_many_arguments)]
fn http_get(
    host: &str,
    port: u16,
    path: &str,
    auth: &RouterAuth,
    ctx: &RequestContext,
    timeout: Duration,
) -> Result<(u16, BTreeMap<String, String>, String), String> {
    http_request("GET", host, port, path, auth, ctx, None, timeout)
}

/// The 401/403 completion error (ADR-181). A Router can relay an
/// upstream 403 (blocked account, exhausted quota) with the reason
/// in the body; discarding it and prescribing a Router token sent
/// the operator to fix the wrong credential. An upstream-shaped
/// body is quoted (bounded) with no token prescription; anything
/// else keeps the auth hint, with the body excerpt when present.
fn auth_status_error(status: u16, body: &str, tls: bool) -> String {
    let excerpt: String = body.trim().chars().take(400).collect();
    // ADR-324: the word stands alone (`upstream_error` counts,
    // `notupstream` does not), so a lookalike in the body cannot
    // drop the credential prescription.
    if excerpt
        .to_ascii_lowercase()
        .split(|c: char| !c.is_ascii_alphanumeric())
        .any(|word| word == "upstream")
    {
        return format!("gateway returned {status}: {excerpt}");
    }
    let hint = if tls {
        format!("provider returned {status} - check the API key saved for this provider")
    } else {
        format!(
            "gateway returned {status} - set VIBE_ROUTER_TOKEN, VIBE_ROUTER_API_KEY, or place .vibe_router_token in the workspace"
        )
    };
    if excerpt.is_empty() {
        hint
    } else {
        format!("{hint} (gateway said: {excerpt})")
    }
}

/// POST an OpenAI-compatible chat completion and parse content plus telemetry.
///
/// The request carries the full Vibe-Link header set (`X-Vibe-Role`,
/// `X-Vibe-Node-Id`, `X-Vibe-Profile`, `X-Vibe-Retry`), optional
/// `Authorization: Bearer` / `X-API-Key`, and a JSON body in the standard
/// `{"model", "messages"}` shape used by OpenAI-compatible
/// routers; `temperature` rides only when `Some` (ADR-141).
/// routers (Vibe Router, 9router, LiteLLM, Ollama, OpenRouter proxies).
#[allow(clippy::too_many_arguments)]
pub fn chat_completion(
    host: &str,
    port: u16,
    path: &str,
    auth: &RouterAuth,
    ctx: &RequestContext,
    model: &str,
    messages: &[ChatMessage],
    temperature: Option<f64>,
    max_tokens: Option<u32>,
    timeout_ms: u64,
) -> Result<ChatCompletion, String> {
    chat_completion_impl(
        host,
        port,
        path,
        auth,
        ctx,
        model,
        messages,
        temperature,
        max_tokens,
        timeout_ms,
        false,
    )
}

/// [`chat_completion`] over HTTPS (WinHTTP) — the direct-endpoint path
/// for `https://` provider base URLs. TLS or certificate failures return
/// `Err`; there is no plain-HTTP fallback.
#[allow(clippy::too_many_arguments)]
pub fn chat_completion_tls(
    host: &str,
    port: u16,
    path: &str,
    auth: &RouterAuth,
    ctx: &RequestContext,
    model: &str,
    messages: &[ChatMessage],
    temperature: Option<f64>,
    max_tokens: Option<u32>,
    timeout_ms: u64,
) -> Result<ChatCompletion, String> {
    chat_completion_impl(
        host,
        port,
        path,
        auth,
        ctx,
        model,
        messages,
        temperature,
        max_tokens,
        timeout_ms,
        true,
    )
}

#[allow(clippy::too_many_arguments)]
fn chat_completion_impl(
    host: &str,
    port: u16,
    path: &str,
    auth: &RouterAuth,
    ctx: &RequestContext,
    model: &str,
    messages: &[ChatMessage],
    temperature: Option<f64>,
    max_tokens: Option<u32>,
    timeout_ms: u64,
    tls: bool,
) -> Result<ChatCompletion, String> {
    let mut payload = serde_json::json!({
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "stream": false,
    });
    // ADR-141: `None` omits the field entirely so the model
    // default decides; a sent temperature is always a registry
    // row or an operator value, never a hardcoded constant.
    if let Some(temperature) = temperature {
        payload["temperature"] = serde_json::json!(temperature);
    }
    // This client never sends tools, so `has_tools` is false; unsupported
    // models still coerce or omit the field rather than risk a 400.
    if let (Some(level), _) = ctx.reasoning_effort.resolve_for_model(model, false) {
        payload["reasoning_effort"] = serde_json::Value::String(level.to_string());
    }
    let body = serde_json::to_string(&payload).map_err(|e| format!("encode request: {e}"))?;

    let (status, headers, response_body) = http_request_ex(
        "POST",
        host,
        port,
        path,
        auth,
        ctx,
        &[],
        tls,
        Some(&body),
        Duration::from_millis(timeout_ms),
    )?;

    if status == 401 || status == 403 {
        return Err(auth_status_error(status, &response_body, tls));
    }
    if !(200..300).contains(&status) {
        return Err(format!(
            "chat completion failed with HTTP {status}: {}",
            response_body.trim()
        ));
    }

    parse_chat_completion(&response_body, &headers)
}

/// Build the Anthropic Messages payload. System-role messages move into
/// the top-level `system` field (the Messages API rejects a system entry
/// inside `messages`); the rest keep their roles verbatim. `max_tokens`
/// is required by the API, so an unset value defaults to
/// [`DEFAULT_MAX_TOKENS`]. There is deliberately no `reasoning_effort`:
/// the declared ladder is an OpenAI-shape concept and Anthropic rejects
/// unknown fields.
pub fn anthropic_payload(
    model: &str,
    messages: &[ChatMessage],
    temperature: Option<f64>,
    max_tokens: Option<u32>,
) -> serde_json::Value {
    let mut system_parts: Vec<&str> = Vec::new();
    let mut turns: Vec<serde_json::Value> = Vec::new();
    for message in messages {
        if message.role == "system" {
            if !message.content.is_empty() {
                system_parts.push(message.content.as_str());
            }
        } else {
            turns.push(serde_json::json!({
                "role": message.role,
                "content": message.content,
            }));
        }
    }
    let mut payload = serde_json::json!({
        "model": model,
        "messages": turns,
        "max_tokens": max_tokens.unwrap_or(DEFAULT_MAX_TOKENS),
    });
    if let Some(temperature) = temperature {
        payload["temperature"] = serde_json::json!(temperature);
    }
    if !system_parts.is_empty() {
        payload["system"] = serde_json::Value::String(system_parts.join("\n\n"));
    }
    payload
}

/// The provider error carried by a 200 body, bounded for an
/// error message. Gateways and providers occasionally answer a
/// failure with a success status and an `error` object (the
/// Anthropic shape adds `type: "error"`); that is a provider
/// failure for the fallback chain, never an empty successful
/// reply the planner re-prompts against the same endpoint.
fn provider_error_excerpt(value: &serde_json::Value) -> Option<String> {
    let error = value.get("error").filter(|e| !e.is_null())?;
    let message = error
        .get("message")
        .and_then(|m| m.as_str())
        .map(str::to_string)
        .unwrap_or_else(|| error.to_string());
    Some(message.trim().chars().take(400).collect())
}

/// Whether any object in this JSON text repeats a key (ADR-242).
/// Only called on text `serde_json` already parsed, so syntax is
/// valid; anything unexpected still answers `true` (fail-closed).
/// Keys compare decoded, so `"\u0064one"` duplicates `"done"`,
/// and key-shaped text inside a string value is content, never a
/// key. Depth is capped where serde's own recursion limit sits.
/// Shared with the envelope decoder (ADR-242), the MCP request
/// boundary (ADR-245), every provider payload this client
/// parses (ADR-250), and the recorded run files (ADR-251):
/// a repeated field must never last-wins away the first
/// value sent.
pub fn has_duplicate_keys(text: &str) -> bool {
    struct Scanner<'a> {
        bytes: &'a [u8],
        pos: usize,
    }
    impl Scanner<'_> {
        fn skip_ws(&mut self) {
            while self
                .bytes
                .get(self.pos)
                .is_some_and(|b| matches!(b, b' ' | b'\t' | b'\n' | b'\r'))
            {
                self.pos += 1;
            }
        }
        fn peek(&mut self) -> Option<u8> {
            self.skip_ws();
            self.bytes.get(self.pos).copied()
        }
        /// `None` is malformed-or-duplicate: both fail closed.
        fn value(&mut self, depth: usize) -> Option<()> {
            if depth > 128 {
                return None;
            }
            match self.peek()? {
                b'{' => {
                    self.pos += 1;
                    // Hashed, not a list scan (ADR-251):
                    // recorded run files are MiB-scale, so a
                    // wide object must not make the duplicate
                    // check quadratic in its key count.
                    let mut keys: std::collections::HashSet<String> =
                        std::collections::HashSet::new();
                    if self.peek() == Some(b'}') {
                        self.pos += 1;
                        return Some(());
                    }
                    loop {
                        let key = self.string()?;
                        if !keys.insert(key) {
                            return None;
                        }
                        if self.peek() != Some(b':') {
                            return None;
                        }
                        self.pos += 1;
                        self.value(depth + 1)?;
                        match self.peek()? {
                            b',' => self.pos += 1,
                            b'}' => {
                                self.pos += 1;
                                return Some(());
                            }
                            _ => return None,
                        }
                    }
                }
                b'[' => {
                    self.pos += 1;
                    if self.peek() == Some(b']') {
                        self.pos += 1;
                        return Some(());
                    }
                    loop {
                        self.value(depth + 1)?;
                        match self.peek()? {
                            b',' => self.pos += 1,
                            b']' => {
                                self.pos += 1;
                                return Some(());
                            }
                            _ => return None,
                        }
                    }
                }
                b'"' => self.skip_string(),
                _ => {
                    // Number / true / false / null: consume to a
                    // structural delimiter; serde already judged
                    // the literal itself.
                    let start = self.pos;
                    while self.bytes.get(self.pos).is_some_and(|b| {
                        !matches!(b, b',' | b'}' | b']' | b' ' | b'\t' | b'\n' | b'\r')
                    }) {
                        self.pos += 1;
                    }
                    (self.pos > start).then_some(())
                }
            }
        }
        /// A value string is content: scan past it without
        /// decoding or allocating (a replacement body can be
        /// large); only keys are decoded for comparison.
        fn skip_string(&mut self) -> Option<()> {
            if self.peek() != Some(b'"') {
                return None;
            }
            self.pos += 1;
            loop {
                match *self.bytes.get(self.pos)? {
                    b'"' => {
                        self.pos += 1;
                        return Some(());
                    }
                    b'\\' => self.pos += 2,
                    _ => self.pos += 1,
                }
            }
        }
        fn string(&mut self) -> Option<String> {
            if self.peek() != Some(b'"') {
                return None;
            }
            self.pos += 1;
            let mut out = String::new();
            loop {
                let byte = *self.bytes.get(self.pos)?;
                self.pos += 1;
                match byte {
                    b'"' => return Some(out),
                    b'\\' => {
                        let esc = *self.bytes.get(self.pos)?;
                        self.pos += 1;
                        match esc {
                            b'"' => out.push('"'),
                            b'\\' => out.push('\\'),
                            b'/' => out.push('/'),
                            b'b' => out.push('\u{8}'),
                            b'f' => out.push('\u{c}'),
                            b'n' => out.push('\n'),
                            b'r' => out.push('\r'),
                            b't' => out.push('\t'),
                            b'u' => out.push(self.unicode_escape()?),
                            _ => return None,
                        }
                    }
                    _ => {
                        // Copy one whole UTF-8 scalar; the input
                        // is a `&str` serde already accepted.
                        let rest = std::str::from_utf8(&self.bytes[self.pos - 1..]).ok()?;
                        let ch = rest.chars().next()?;
                        out.push(ch);
                        self.pos += ch.len_utf8() - 1;
                    }
                }
            }
        }
        fn hex4(&mut self) -> Option<u32> {
            let digits = self.bytes.get(self.pos..self.pos + 4)?;
            let mut value = 0u32;
            for digit in digits {
                value = value * 16 + (*digit as char).to_digit(16)?;
            }
            self.pos += 4;
            Some(value)
        }
        fn unicode_escape(&mut self) -> Option<char> {
            let first = self.hex4()?;
            if (0xd800..0xdc00).contains(&first) {
                // High surrogate: only a following \uDC00..\uDFFF
                // completes it; serde rejects lone surrogates, so
                // anything else here is fail-closed `None`.
                if self.bytes.get(self.pos..self.pos + 2) != Some(b"\\u".as_slice()) {
                    return None;
                }
                self.pos += 2;
                let second = self.hex4()?;
                if !(0xdc00..0xe000).contains(&second) {
                    return None;
                }
                let scalar = 0x10000 + ((first - 0xd800) << 10) + (second - 0xdc00);
                char::from_u32(scalar)
            } else {
                char::from_u32(first)
            }
        }
    }
    let mut scanner = Scanner {
        bytes: text.as_bytes(),
        pos: 0,
    };
    scanner.value(0).is_none() || scanner.peek().is_some()
}

/// Parse one provider/router JSON payload (ADR-250):
/// `serde_json` keeps the last duplicate object key, so a
/// repeated `content`, `boss`, model `id`, or `finish_reason`
/// silently discarded the first value sent, exactly the
/// ambiguity ADR-242/245 refused in envelopes and MCP
/// requests. Every payload this client interprets goes
/// through here; key-shaped text inside a string value is
/// content and parses as before.
fn parse_provider_json(text: &str, invalid: &str) -> Result<serde_json::Value, String> {
    let value: serde_json::Value =
        serde_json::from_str(text).map_err(|e| format!("{invalid}: {e}"))?;
    if has_duplicate_keys(text) {
        return Err("malformed provider JSON: duplicate object keys".to_string());
    }
    Ok(value)
}

/// Parse an Anthropic Messages response: the assistant text is the
/// concatenation of every `type == "text"` content block (other block
/// kinds, e.g. tool use, carry no user-visible text here), and
/// `stop_reason` maps onto `finish_reason`. An error-shaped body,
/// and a reply with no text and no thinking, fail closed exactly
/// like the OpenAI shape (ADR-032): neither is an empty success.
pub fn parse_anthropic_completion(
    body: &str,
    headers: &BTreeMap<String, String>,
) -> Result<ChatCompletion, String> {
    let value = parse_provider_json(body, "parse response")?;
    if let Some(excerpt) = provider_error_excerpt(&value) {
        return Err(format!("anthropic completion failed: {excerpt}"));
    }
    let mut content = String::new();
    let mut saw_thinking = false;
    if let Some(blocks) = value.get("content").and_then(|c| c.as_array()) {
        for block in blocks {
            match block.get("type").and_then(|t| t.as_str()) {
                Some("text") => {
                    if let Some(text) = block.get("text").and_then(|t| t.as_str()) {
                        content.push_str(text);
                    }
                }
                // Redacted thinking is thinking whose text the
                // provider withholds; it flags reasoning-only
                // exactly like a readable thinking block.
                Some("thinking") | Some("redacted_thinking") => saw_thinking = true,
                _ => {}
            }
        }
    }
    if content.is_empty() && !saw_thinking {
        return Err("anthropic completion contained no assistant content".to_string());
    }
    let reasoning_only = saw_thinking && content.trim().is_empty();
    Ok(ChatCompletion {
        content,
        model: value
            .get("model")
            .and_then(|m| m.as_str())
            .map(str::to_string),
        finish_reason: value
            .get("stop_reason")
            .and_then(|s| s.as_str())
            .map(str::to_string),
        telemetry: extract_telemetry(headers),
        raw: value,
        reasoning_only,
    })
}

/// POST an Anthropic Messages completion to a direct provider endpoint
/// (`{base}/messages`). Auth is the `x-api-key` + `anthropic-version`
/// header pair — no Bearer token is sent. `tls` selects the WinHTTP
/// HTTPS transport exactly as in [`chat_completion_tls`].
#[allow(clippy::too_many_arguments)]
pub fn anthropic_chat_completion(
    host: &str,
    port: u16,
    path: &str,
    tls: bool,
    api_key: &str,
    ctx: &RequestContext,
    model: &str,
    messages: &[ChatMessage],
    temperature: Option<f64>,
    max_tokens: Option<u32>,
    timeout_ms: u64,
) -> Result<ChatCompletion, String> {
    let payload = anthropic_payload(model, messages, temperature, max_tokens);
    let body = serde_json::to_string(&payload).map_err(|e| format!("encode request: {e}"))?;
    // An empty auth keeps RouterAuth from adding a Bearer or X-API-Key
    // header of its own; the Anthropic pair rides as extra headers.
    let auth = RouterAuth::default();
    let (status, headers, response_body) = http_request_ex(
        "POST",
        host,
        port,
        path,
        &auth,
        ctx,
        &anthropic_headers(api_key),
        tls,
        Some(&body),
        Duration::from_millis(timeout_ms),
    )?;

    if status == 401 || status == 403 {
        return Err(format!(
            "provider returned {status} - check the API key saved for this provider"
        ));
    }
    if !(200..300).contains(&status) {
        return Err(format!(
            "anthropic completion failed with HTTP {status}: {}",
            response_body.trim()
        ));
    }

    parse_anthropic_completion(&response_body, &headers)
}

/// Assistant text from a content value (ADR-244, ADR-247): a
/// plain string, or a content-parts array whose text and
/// output_text parts concatenate (other part kinds carry no
/// text here). An array with no text part is no content at
/// all, not an empty success. One helper for the synchronous
/// parser and the streaming delta, so the two shapes cannot
/// drift apart again.
fn content_value_text(value: &serde_json::Value) -> Option<String> {
    match value {
        serde_json::Value::String(text) => Some(text.clone()),
        serde_json::Value::Array(parts) => {
            let mut text = String::new();
            for part in parts {
                if matches!(
                    part.get("type").and_then(|t| t.as_str()),
                    Some("text") | Some("output_text")
                ) {
                    if let Some(part_text) = part.get("text").and_then(|t| t.as_str()) {
                        text.push_str(part_text);
                    }
                }
            }
            (!text.is_empty()).then_some(text)
        }
        _ => None,
    }
}

/// Parse an OpenAI-compatible chat completion body plus telemetry headers.
pub fn parse_chat_completion(
    body: &str,
    headers: &BTreeMap<String, String>,
) -> Result<ChatCompletion, String> {
    let json = parse_provider_json(body.trim(), "invalid JSON")?;

    let choice = json
        .get("choices")
        .and_then(|v| v.as_array())
        .and_then(|v| v.first());

    // Tolerate both the OpenAI chat shape and the legacy completions shape.
    // Some OpenAI-compatible providers answer with a content-parts
    // array instead of a string: the text parts are the reply and
    // other part kinds carry no text here. An array with no text
    // part is no content at all, not an empty success.
    let content = choice
        .and_then(|c| {
            c.get("message")
                .and_then(|m| m.get("content"))
                .or_else(|| c.get("text"))
        })
        .or_else(|| json.get("content"))
        .and_then(content_value_text);
    // ADR-140: reasoning on the wire with no final content is a
    // reasoning-only reply, not a transport failure. Providers
    // split it into `reasoning_content` (DeepSeek/Qwen shape) or
    // `reasoning` beside a null/empty `content`; returning the
    // empty content with the flag lets the planner re-prompt for
    // the envelope and escalate, instead of the run ending on a
    // parse error the way reasoning-only replies end runs on
    // harnesses that treat them as final. Null content with NO
    // reasoning anywhere keeps the hard error (ADR-032): nothing
    // was emitted at all, which the fallback chain already owns.
    let reasoning_present = choice.and_then(|c| c.get("message")).is_some_and(|m| {
        ["reasoning_content", "reasoning"].iter().any(|key| {
            m.get(key)
                .and_then(|v| v.as_str())
                .is_some_and(|text| !text.trim().is_empty())
        })
    });
    let reasoning_only =
        reasoning_present && content.as_deref().is_none_or(|text| text.trim().is_empty());
    let content = match content {
        Some(text) => text,
        None if reasoning_only => String::new(),
        None => {
            // An error-shaped 200 body and a refusal are provider
            // failures with a stated cause; naming it routes the
            // run to the fallback chain instead of re-prompting
            // the same endpoint over a supposedly empty reply.
            if let Some(excerpt) = provider_error_excerpt(&json) {
                return Err(format!("chat completion failed: {excerpt}"));
            }
            if let Some(refusal) = choice
                .and_then(|c| c.get("message"))
                .and_then(|m| m.get("refusal"))
                .and_then(|r| r.as_str())
                .filter(|text| !text.trim().is_empty())
            {
                let excerpt: String = refusal.trim().chars().take(400).collect();
                return Err(format!("chat completion refusal: {excerpt}"));
            }
            return Err("chat completion contained no assistant content".to_string());
        }
    };

    let finish_reason = choice
        .and_then(|c| c.get("finish_reason"))
        .and_then(|v| v.as_str())
        .map(str::to_string);
    let model = json
        .get("model")
        .and_then(|v| v.as_str())
        .map(str::to_string);

    Ok(ChatCompletion {
        content,
        model,
        finish_reason,
        telemetry: extract_telemetry(headers),
        raw: json,
        reasoning_only,
    })
}

/// One decoded server-sent-events frame from a streaming chat
/// completion (ADR-116).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StreamEvent {
    /// A content delta, in wire order. Never empty.
    Delta(String),
    /// The provider's `[DONE]` sentinel (or Anthropic
    /// `message_stop`).
    Done,
    /// An error frame, or a malformed frame: fail closed, the
    /// stream is not usable past this point.
    Error(String),
}

/// Incremental SSE decoder (ADR-116): hand-rolled, zero new
/// dependencies. Feed arbitrary byte slices — frames split
/// across reads, split CRLF pairs, and multi-line `data:`
/// fields all decode the same as one whole-body feed.
/// Comments (`:` lines) and `event:`/`id:`/`retry:` fields are
/// ignored; the payload decides. OpenAI delta frames
/// (`choices[0].delta.content`, legacy `choices[0].text`) and
/// Anthropic `content_block_delta` text frames both yield
/// [`StreamEvent::Delta`]; reasoning fields never do.
/// Framing is exact (ADR-247): one leading BOM is stripped
/// (even split across feeds), CR, LF, and CRLF all end lines,
/// and a line that is not valid UTF-8 is a malformed frame,
/// never replacement-character content.
/// Cap on one SSE line / accumulated frame (ADR-184): a
/// hostile stream that never sends a newline, or sends endless
/// `data:` lines with no blank-line dispatch, must not grow
/// memory past the content cap it never reaches.
const MAX_SSE_FRAME_BYTES: usize = 4 * 1024 * 1024;

#[derive(Debug, Default)]
pub struct SseDecoder {
    /// Bytes of the line being accumulated.
    partial_line: Vec<u8>,
    /// Leading bytes held while a split BOM is still possible.
    bom_held: Vec<u8>,
    /// The stream start (and any BOM) is settled.
    started: bool,
    /// The previous byte was CR: a following LF is the second
    /// half of one CRLF ending, not a blank line.
    swallow_lf: bool,
    /// `data:` lines of the frame being accumulated.
    data_lines: Vec<String>,
    /// `event:` name of the frame being accumulated
    /// (ADR-250): it decided nothing, so an `event: error`
    /// frame carrying content read as a successful delta.
    event_name: Option<String>,
    /// Two `event:` fields in one frame disagreed.
    event_conflict: bool,
    /// Set once a frame exceeded the cap; the stream is dead
    /// and further bytes are ignored after the one Error.
    failed: bool,
    /// Last `model` echoed by a frame, when present.
    pub model: Option<String>,
    /// Last non-null `finish_reason`/`stop_reason`, when present.
    pub finish_reason: Option<String>,
    /// A reasoning delta arrived (`reasoning_content` /
    /// `reasoning` / Anthropic `thinking_delta`, ADR-241):
    /// the text is never emitted, but its presence is what
    /// separates a reasoning-only reply from an empty one.
    pub saw_reasoning: bool,
    /// `[DONE]`/`message_stop` dispatched: terminal, later
    /// frames in the same read are not part of the answer.
    done: bool,
}

impl SseDecoder {
    pub fn new() -> Self {
        Self::default()
    }

    /// Feed one read's bytes; returns the events completed by
    /// them, in order.
    pub fn feed(&mut self, bytes: &[u8]) -> Vec<StreamEvent> {
        let mut events = Vec::new();
        if self.failed || self.done {
            return events;
        }
        for &byte in bytes {
            if !self.started {
                // One leading BOM is stripped (ADR-247), even
                // split across feeds; bytes that stop matching
                // the BOM prefix are stream content, replayed.
                const BOM: [u8; 3] = [0xef, 0xbb, 0xbf];
                self.bom_held.push(byte);
                if self.bom_held.len() <= BOM.len() && BOM.starts_with(&self.bom_held) {
                    if self.bom_held.len() == BOM.len() {
                        self.bom_held.clear();
                        self.started = true;
                    }
                    continue;
                }
                self.started = true;
                let held = std::mem::take(&mut self.bom_held);
                for held_byte in held {
                    self.feed_byte(held_byte, &mut events);
                    if self.failed || self.done {
                        return events;
                    }
                }
                continue;
            }
            self.feed_byte(byte, &mut events);
            if self.failed || self.done {
                break;
            }
        }
        events
    }

    fn feed_byte(&mut self, byte: u8, events: &mut Vec<StreamEvent>) {
        if self.swallow_lf {
            self.swallow_lf = false;
            if byte == b'\n' {
                return;
            }
        }
        if byte == b'\r' || byte == b'\n' {
            if byte == b'\r' {
                self.swallow_lf = true;
            }
            let line = std::mem::take(&mut self.partial_line);
            self.handle_line(&line, events);
        } else {
            self.partial_line.push(byte);
            if self.partial_line.len() > MAX_SSE_FRAME_BYTES {
                self.failed = true;
                self.partial_line.clear();
                self.data_lines.clear();
                events.push(StreamEvent::Error(format!(
                    "SSE frame over {} MiB cap",
                    MAX_SSE_FRAME_BYTES / (1024 * 1024)
                )));
            }
        }
    }

    /// Flush at end of body: a final unterminated line and a
    /// frame with no trailing blank line still count.
    pub fn finish(&mut self) -> Vec<StreamEvent> {
        let mut events = Vec::new();
        if self.done {
            self.partial_line.clear();
            self.data_lines.clear();
            return events;
        }
        if !self.started {
            self.started = true;
            let held = std::mem::take(&mut self.bom_held);
            for byte in held {
                self.feed_byte(byte, &mut events);
                if self.failed || self.done {
                    return events;
                }
            }
        }
        if !self.partial_line.is_empty() {
            let line = std::mem::take(&mut self.partial_line);
            self.handle_line(&line, &mut events);
        }
        self.dispatch(&mut events);
        events
    }

    fn handle_line(&mut self, raw: &[u8], events: &mut Vec<StreamEvent>) {
        if self.done {
            return;
        }
        // Strict UTF-8 (ADR-247): lossy decoding turned a
        // corrupt delta into replacement-character content the
        // planner then treated as the model's reply.
        let line = match std::str::from_utf8(raw) {
            Ok(line) => line,
            Err(_) => {
                self.failed = true;
                self.data_lines.clear();
                events.push(StreamEvent::Error(
                    "malformed SSE frame: invalid UTF-8".to_string(),
                ));
                return;
            }
        };
        if line.is_empty() {
            self.dispatch(events);
            return;
        }
        if line.starts_with(':') {
            return; // comment / keepalive
        }
        // Field grammar: name up to the first colon, one
        // optional leading space stripped from the value. A
        // colon-less line is a field name with an empty value.
        let (field, value) = match line.split_once(':') {
            Some((field, value)) => (field, value.strip_prefix(' ').unwrap_or(value)),
            None => (line, ""),
        };
        if field == "event" {
            match &self.event_name {
                Some(existing) if existing != value => self.event_conflict = true,
                _ => self.event_name = Some(value.to_string()),
            }
            return;
        }
        if field != "data" {
            return;
        }
        let held: usize = self.data_lines.iter().map(|l| l.len() + 1).sum();
        if held + value.len() > MAX_SSE_FRAME_BYTES {
            self.failed = true;
            self.data_lines.clear();
            events.push(StreamEvent::Error(format!(
                "SSE frame over {} MiB cap",
                MAX_SSE_FRAME_BYTES / (1024 * 1024)
            )));
            return;
        }
        self.data_lines.push(value.to_string());
    }

    fn dispatch(&mut self, events: &mut Vec<StreamEvent>) {
        let event_name = self.event_name.take();
        let event_conflict = std::mem::take(&mut self.event_conflict);
        if self.done {
            self.data_lines.clear();
            return;
        }
        if self.data_lines.is_empty() {
            return;
        }
        let payload = std::mem::take(&mut self.data_lines).join("\n");
        let payload = payload.trim();
        if payload.is_empty() {
            return;
        }
        if event_conflict {
            events.push(StreamEvent::Error(
                "malformed SSE frame: conflicting event fields".to_string(),
            ));
            return;
        }
        // ADR-250: an error event is an error whatever its
        // payload carries; content or [DONE] under it must
        // never read as a successful delta or finish.
        let event_norm = event_name
            .as_deref()
            .map(|name| name.trim().to_ascii_lowercase());
        if event_norm.as_deref() == Some("error") {
            let message = serde_json::from_str::<serde_json::Value>(payload)
                .ok()
                .and_then(|value| {
                    value
                        .get("error")
                        .and_then(|e| e.get("message"))
                        .and_then(|m| m.as_str())
                        .or_else(|| value.get("message").and_then(|m| m.as_str()))
                        .map(|m| m.trim().chars().take(400).collect::<String>())
                })
                .filter(|m| !m.is_empty())
                .unwrap_or_else(|| "provider stream error".to_string());
            events.push(StreamEvent::Error(message));
            return;
        }
        if payload == "[DONE]" {
            self.done = true;
            events.push(StreamEvent::Done);
            return;
        }
        let value: serde_json::Value = match serde_json::from_str(payload) {
            Ok(value) => value,
            Err(e) => {
                events.push(StreamEvent::Error(format!("malformed SSE frame: {e}")));
                return;
            }
        };
        if has_duplicate_keys(payload) {
            events.push(StreamEvent::Error(
                "malformed SSE frame: duplicate object keys".to_string(),
            ));
            return;
        }
        // A known Anthropic event name that disagrees with
        // the payload's own type is two framings of one
        // frame; neither may win by being read first.
        if let (Some(event), Some(payload_type)) = (
            event_norm.as_deref(),
            value.get("type").and_then(|t| t.as_str()),
        ) {
            const KNOWN_EVENTS: &[&str] = &[
                "message_start",
                "content_block_start",
                "content_block_delta",
                "content_block_stop",
                "message_delta",
                "message_stop",
                "ping",
            ];
            if KNOWN_EVENTS.contains(&event) && event != payload_type {
                events.push(StreamEvent::Error(
                    "malformed SSE frame: event name disagrees with payload type".to_string(),
                ));
                return;
            }
        }
        if let Some(model) = value.get("model").and_then(|m| m.as_str()) {
            self.model = Some(model.to_string());
        }
        if let Some(error) = value.get("error") {
            if !error.is_null() {
                let message = error
                    .get("message")
                    .and_then(|m| m.as_str())
                    .map(str::to_string)
                    .unwrap_or_else(|| error.to_string());
                events.push(StreamEvent::Error(message));
                return;
            }
        }
        match value.get("type").and_then(|t| t.as_str()) {
            Some("error") => {
                let message = value
                    .get("error")
                    .and_then(|e| e.get("message"))
                    .and_then(|m| m.as_str())
                    .unwrap_or("provider stream error")
                    .to_string();
                events.push(StreamEvent::Error(message));
                return;
            }
            Some("message_stop") => {
                self.done = true;
                events.push(StreamEvent::Done);
                return;
            }
            Some("content_block_start") => {
                // A thinking block announces itself here; the
                // redacted kind never sends a readable delta, so
                // without this its stream reads as empty.
                if matches!(
                    value
                        .get("content_block")
                        .and_then(|b| b.get("type"))
                        .and_then(|t| t.as_str()),
                    Some("thinking") | Some("redacted_thinking")
                ) {
                    self.saw_reasoning = true;
                }
                if let Some(text) = value
                    .get("content_block")
                    .filter(|b| b.get("type").and_then(|t| t.as_str()) == Some("text"))
                    .and_then(|b| b.get("text"))
                    .and_then(|t| t.as_str())
                {
                    if !text.is_empty() {
                        events.push(StreamEvent::Delta(text.to_string()));
                    }
                }
                return;
            }
            Some("content_block_delta") => {
                let delta = value.get("delta");
                let delta_type = delta.and_then(|d| d.get("type")).and_then(|t| t.as_str());
                if delta_type == Some("thinking_delta")
                    || delta
                        .and_then(|d| d.get("thinking"))
                        .and_then(|t| t.as_str())
                        .is_some_and(|text| !text.trim().is_empty())
                {
                    self.saw_reasoning = true;
                }
                // Only a text delta emits (ADR-247): a
                // thinking_delta carrying a text field leaked
                // reasoning as content. A missing type keeps
                // the old tolerance for loose gateways.
                if matches!(delta_type, None | Some("text_delta")) {
                    if let Some(text) = delta.and_then(|d| d.get("text")).and_then(|t| t.as_str()) {
                        if !text.is_empty() {
                            events.push(StreamEvent::Delta(text.to_string()));
                        }
                    }
                }
                return;
            }
            _ => {}
        }
        if let Some(reason) = value
            .get("choices")
            .and_then(|c| c.as_array())
            .and_then(|c| c.first())
            .and_then(|c| c.get("finish_reason"))
            .and_then(|r| r.as_str())
            .or_else(|| value.get("stop_reason").and_then(|r| r.as_str()))
        {
            self.finish_reason = Some(reason.to_string());
        }
        if value
            .get("choices")
            .and_then(|c| c.as_array())
            .and_then(|c| c.first())
            .and_then(|c| c.get("delta"))
            .is_some_and(|d| {
                ["reasoning_content", "reasoning"].iter().any(|key| {
                    d.get(key)
                        .and_then(|v| v.as_str())
                        .is_some_and(|text| !text.trim().is_empty())
                })
            })
        {
            self.saw_reasoning = true;
        }
        let choice = value
            .get("choices")
            .and_then(|c| c.as_array())
            .and_then(|c| c.first());
        // A refusal delta names the refusal (ADR-247), the
        // streaming twin of the synchronous refusal ADR-244
        // surfaces, instead of vanishing into an empty stream.
        if let Some(refusal) = choice
            .and_then(|c| c.get("delta"))
            .and_then(|d| d.get("refusal"))
            .and_then(|r| r.as_str())
            .filter(|text| !text.trim().is_empty())
        {
            let excerpt: String = refusal.trim().chars().take(400).collect();
            events.push(StreamEvent::Error(format!(
                "chat completion refusal: {excerpt}"
            )));
            return;
        }
        let content = choice.and_then(|c| {
            c.get("delta")
                .and_then(|d| d.get("content"))
                .or_else(|| c.get("text"))
        });
        if let Some(content) = content {
            if !content.is_null() {
                match content_value_text(content) {
                    Some(text) => {
                        if !text.is_empty() {
                            events.push(StreamEvent::Delta(text));
                        }
                    }
                    // A parts array with no text part is an
                    // empty delta; any other non-text shape is
                    // malformed, never silently dropped.
                    None if content.is_array() => {}
                    None => {
                        events.push(StreamEvent::Error(
                            "malformed SSE frame: delta content is not text".to_string(),
                        ));
                    }
                }
            }
        }
    }
}

/// Parse one chunk-size line (ADR-246), without its CRLF:
/// `1*HEXDIG` then chunk extensions only (`;` token with an
/// optional token/quoted-string value, BWS around the
/// separators). The old parser trimmed the line, split on the
/// first `;`, and let `from_str_radix` accept a leading `+`,
/// while the decoder stripped every CR anywhere in the line,
/// so `1\r0`, `+5`, ` 5 `, and `5;ext=<control>` all framed a
/// body a stricter proxy frames differently (ADR-240 made the
/// head strict; the body under it stayed loose). A chunk
/// larger than the whole-response cap refuses at the size
/// line instead of after megabytes of drip. The line itself
/// is never echoed: it is hostile input.
fn parse_chunk_size_line(line: &[u8]) -> Result<usize, String> {
    let malformed = || "malformed chunk size line".to_string();
    let mut at = 0usize;
    let mut size = 0usize;
    while at < line.len() && line[at].is_ascii_hexdigit() {
        let digit = (line[at] as char).to_digit(16).ok_or_else(malformed)? as usize;
        size = size
            .checked_mul(16)
            .and_then(|s| s.checked_add(digit))
            .ok_or_else(malformed)?;
        if size > MAX_HTTP_RESPONSE_BYTES {
            return Err("chunk size over response cap".to_string());
        }
        at += 1;
    }
    if at == 0 {
        return Err(malformed());
    }
    let token_end = |mut at: usize| -> usize {
        while at < line.len()
            && (line[at].is_ascii_alphanumeric()
                || matches!(
                    line[at],
                    b'!' | b'#'
                        | b'$'
                        | b'%'
                        | b'&'
                        | b'\''
                        | b'*'
                        | b'+'
                        | b'-'
                        | b'.'
                        | b'^'
                        | b'_'
                        | b'`'
                        | b'|'
                        | b'~'
                ))
        {
            at += 1;
        }
        at
    };
    let skip_bws = |mut at: usize| -> usize {
        while at < line.len() && matches!(line[at], b' ' | b'\t') {
            at += 1;
        }
        at
    };
    loop {
        // BWS belongs around an extension separator, never as
        // trailing padding on the size or the last extension.
        let before_bws = at;
        at = skip_bws(at);
        if at == line.len() {
            if at == before_bws {
                return Ok(size);
            }
            return Err(malformed());
        }
        if line[at] != b';' {
            return Err(malformed());
        }
        at = skip_bws(at + 1);
        let end = token_end(at);
        if end == at {
            return Err(malformed());
        }
        at = skip_bws(end);
        if at < line.len() && line[at] == b'=' {
            at = skip_bws(at + 1);
            if at < line.len() && line[at] == b'"' {
                at += 1;
                loop {
                    if at >= line.len() {
                        return Err(malformed());
                    }
                    match line[at] {
                        b'"' => {
                            at += 1;
                            break;
                        }
                        b'\\' => {
                            at += 1;
                            if at >= line.len()
                                || !(matches!(line[at], b'\t' | b' ') || line[at] >= 0x21)
                                || line[at] == 0x7f
                            {
                                return Err(malformed());
                            }
                            at += 1;
                        }
                        b'\t' | 0x20..=0x7e | 0x80..=0xff => at += 1,
                        _ => return Err(malformed()),
                    }
                }
            } else {
                let end = token_end(at);
                if end == at {
                    return Err(malformed());
                }
                at = end;
            }
        }
    }
}

/// Validate one trailer line (ADR-246), without its CRLF, to
/// the same grammar ADR-240 applies to head lines: token name,
/// no space before the colon, no folded or colon-less lines,
/// no controls. Trailers decide nothing here, but an
/// unvalidated trailer is where a smuggled second head hides.
fn validate_trailer_line(line: &[u8]) -> Result<(), String> {
    let malformed = || "malformed chunk trailer line".to_string();
    if line.first().is_some_and(|b| matches!(b, b' ' | b'\t')) {
        return Err(malformed());
    }
    let colon = line.iter().position(|b| *b == b':').ok_or_else(malformed)?;
    let name = std::str::from_utf8(&line[..colon]).map_err(|_| malformed())?;
    if !header_name_ok(name) {
        return Err(malformed());
    }
    if line[colon + 1..]
        .iter()
        .any(|b| (*b < 0x20 && *b != b'\t') || *b == 0x7f)
    {
        return Err(malformed());
    }
    Ok(())
}

/// Incremental chunked-transfer decoder: the streaming path
/// cannot wait for the whole body the way `decode_chunked`
/// does. Feed arbitrary slices; decoded body bytes come back
/// as they complete. Framing is strict (ADR-246): CRLF line
/// endings only, the size-line and trailer grammars above,
/// and any byte after the terminal chunk refuses instead of
/// being dropped, so a second response smuggled behind the
/// first is an error, never invisible.
#[derive(Debug)]
pub struct ChunkedDecoder {
    state: ChunkedState,
    /// True once the terminal zero chunk and trailers ended.
    pub finished: bool,
}

#[derive(Debug)]
enum ChunkedState {
    SizeLine(Vec<u8>),
    Data(usize),
    DataEnd(u8),
    /// Current trailer line plus total trailer bytes so far.
    Trailer(Vec<u8>, usize),
    Done,
}

impl Default for ChunkedDecoder {
    fn default() -> Self {
        Self::new()
    }
}

impl ChunkedDecoder {
    pub fn new() -> Self {
        Self {
            state: ChunkedState::SizeLine(Vec::new()),
            finished: false,
        }
    }

    pub fn feed(&mut self, bytes: &[u8]) -> Result<Vec<u8>, String> {
        let mut out = Vec::new();
        let mut rest = bytes;
        while !rest.is_empty() {
            match &mut self.state {
                ChunkedState::SizeLine(line) => {
                    let byte = rest[0];
                    rest = &rest[1..];
                    if byte == b'\n' {
                        // CRLF only: a bare LF, or a CR anywhere
                        // but immediately before the LF, refuses
                        // in the grammar below.
                        if line.last() != Some(&b'\r') {
                            return Err("malformed chunk size line".to_string());
                        }
                        let size = parse_chunk_size_line(&line[..line.len() - 1])?;
                        self.state = if size == 0 {
                            ChunkedState::Trailer(Vec::new(), 0)
                        } else {
                            ChunkedState::Data(size)
                        };
                    } else {
                        line.push(byte);
                        if line.len() > 64 {
                            return Err("chunk size line over 64 bytes".to_string());
                        }
                    }
                }
                ChunkedState::Data(remaining) => {
                    let take = (*remaining).min(rest.len());
                    out.extend_from_slice(&rest[..take]);
                    *remaining -= take;
                    rest = &rest[take..];
                    if *remaining == 0 {
                        self.state = ChunkedState::DataEnd(0);
                    }
                }
                ChunkedState::DataEnd(seen) => {
                    let byte = rest[0];
                    rest = &rest[1..];
                    // CRLF only, exactly as the head (ADR-240):
                    // a bare LF here frames the next chunk for
                    // this client and not for a stricter proxy.
                    if byte == b'\n' && *seen == 1 {
                        self.state = ChunkedState::SizeLine(Vec::new());
                    } else if byte == b'\r' && *seen == 0 {
                        *seen = 1;
                    } else {
                        return Err("malformed chunk terminator".to_string());
                    }
                }
                ChunkedState::Trailer(line, total) => {
                    let byte = rest[0];
                    rest = &rest[1..];
                    if byte == b'\n' {
                        if line.last() != Some(&b'\r') {
                            return Err("malformed chunk trailer line".to_string());
                        }
                        if line.len() == 1 {
                            self.state = ChunkedState::Done;
                            self.finished = true;
                        } else {
                            validate_trailer_line(&line[..line.len() - 1])?;
                            line.clear();
                        }
                    } else {
                        line.push(byte);
                        *total += 1;
                        if line.len() > 64 * 1024 || *total > 64 * 1024 {
                            return Err("chunk trailers over 64 KiB".to_string());
                        }
                    }
                }
                ChunkedState::Done => {
                    return Err("malformed HTTP response: bytes after terminal chunk".to_string());
                }
            }
        }
        Ok(out)
    }
}

/// Whether a chat call may stream, decided before any wire
/// attempt (ADR-116). Synchronous is a stated fallback, never
/// a fake drip-feed of a whole response.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StreamingDecision {
    Stream,
    Synchronous(&'static str),
}

/// Streaming rides the raw-TCP HTTP path only. The HTTPS
/// transport (WinHTTP) returns whole responses, and on
/// non-Windows https already fails closed — streaming must
/// not weaken either. The Anthropic wire format stays
/// synchronous in this wave; its SSE shape is decoded by
/// [`SseDecoder`] but not yet requested.
pub fn streaming_decision(tls: bool, wire: WireFormat) -> StreamingDecision {
    if tls {
        StreamingDecision::Synchronous(
            "https transport returns whole responses, streaming unavailable",
        )
    } else if wire == WireFormat::Anthropic {
        StreamingDecision::Synchronous("anthropic wire format is synchronous in this build")
    } else {
        StreamingDecision::Stream
    }
}

/// True when response headers declare an SSE body. The media
/// type itself (before any `;` parameter) must be exactly
/// `text/event-stream`: a substring in a parameter or a longer
/// lookalike type is a different body, and feeding a JSON
/// completion to the SSE decoder loses it.
pub fn response_is_sse(headers: &BTreeMap<String, String>) -> bool {
    headers.get("content-type").is_some_and(|v| {
        v.split(';')
            .next()
            .unwrap_or("")
            .trim()
            .eq_ignore_ascii_case("text/event-stream")
    })
}

/// Result of [`chat_completion_streaming`]: the completion
/// plus how it actually arrived. `streamed == false` means
/// the provider answered synchronously despite `stream: true`
/// and no delta was emitted — callers state the fallback
/// instead of pretending tokens streamed.
#[derive(Debug)]
pub struct StreamedCompletion {
    pub completion: ChatCompletion,
    pub streamed: bool,
    /// Delta frames emitted to the callback.
    pub chunks: usize,
    /// Why it was not streamed, when it was not.
    pub fallback_reason: Option<String>,
}

/// POST an OpenAI-compatible chat completion with
/// `stream: true` over plain HTTP, emitting each content
/// delta to `on_delta` as it arrives (ADR-116). A provider
/// that ignores streaming and answers JSON yields
/// `streamed: false` with the parsed completion and zero
/// callback invocations. An SSE error/malformed frame, a
/// non-2xx status, or a transport fault is `Err` — including
/// after partial deltas, which the caller must not silently
/// retry (the user already saw them). `timeout_ms` is one
/// total exchange budget (ADR-231), the same semantics the
/// synchronous path got in ADR-184: connect, write, head,
/// error drain, synchronous-fallback body, and the SSE body
/// all draw from it, so a stalled stream and a slow-drip
/// stream (keepalives inside every per-read window) both
/// fail closed as a timeout instead of holding the call —
/// and the run deadline the planner clamped the attempt to
/// (ADR-065) — open indefinitely.
#[allow(clippy::too_many_arguments)]
pub fn chat_completion_streaming(
    host: &str,
    port: u16,
    path: &str,
    auth: &RouterAuth,
    ctx: &RequestContext,
    model: &str,
    messages: &[ChatMessage],
    temperature: Option<f64>,
    max_tokens: Option<u32>,
    timeout_ms: u64,
    on_delta: &mut dyn FnMut(&str),
) -> Result<StreamedCompletion, String> {
    let mut payload = serde_json::json!({
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "stream": true,
    });
    if let Some(temperature) = temperature {
        payload["temperature"] = serde_json::json!(temperature);
    }
    if let (Some(level), _) = ctx.reasoning_effort.resolve_for_model(model, false) {
        payload["reasoning_effort"] = serde_json::Value::String(level.to_string());
    }
    let body = serde_json::to_string(&payload).map_err(|e| format!("encode request: {e}"))?;
    let timeout = Duration::from_millis(timeout_ms);
    // ADR-204: the streaming path frames its own request head;
    // it gets the same boundary validation as http_request_ex.
    validate_request_head("POST", host, port, path)?;
    for (name, value) in auth.headers().iter().chain(ctx.headers().iter()) {
        validate_header(name, value)?;
    }

    // ADR-231: one total deadline for the whole exchange,
    // as in http_request_ex (ADR-184). The old per-read idle
    // timeout let a slow drip reset the clock forever.
    if timeout.is_zero() {
        return Err("read: timed out (zero timeout budget)".to_string());
    }
    let started = Instant::now();
    let deadline = started
        .checked_add(timeout)
        .unwrap_or_else(|| started + Duration::from_secs(3600));
    let remaining = |deadline: Instant| -> Result<Duration, String> {
        deadline
            .checked_duration_since(Instant::now())
            .filter(|d| !d.is_zero())
            .ok_or_else(|| "read: timed out (total exchange budget exhausted)".to_string())
    };

    let authority = request_authority(host, port);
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

    let mut headers: Vec<(String, String)> = auth.headers();
    headers.extend(ctx.headers());
    headers.push(("Accept".to_string(), "text/event-stream".to_string()));
    let mut req = format!("POST {path} HTTP/1.1\r\nHost: {authority}\r\n");
    for (k, v) in &headers {
        req.push_str(&format!("{k}: {v}\r\n"));
    }
    req.push_str("Content-Type: application/json\r\n");
    req.push_str(&format!("Content-Length: {}\r\n", body.len()));
    req.push_str("Connection: close\r\n\r\n");
    req.push_str(&body);
    stream
        .write_all(req.as_bytes())
        .map_err(|e| format!("write: {e}"))?;

    // Read the response head first; body bytes that arrive in
    // the same read are kept, not dropped. Head syntax,
    // interim 1xx heads, and framing are the shared strict
    // parser's (ADR-240): this reader used to accept any
    // status-shaped first line and last-wins headers, and it
    // ignored a declared length entirely, so a truncated
    // synchronous-fallback body that happened to parse, or an
    // SSE body cut short of its promise, posed as complete.
    let mut pending: Vec<u8> = Vec::new();
    let (status, resp_headers, body_rest) = loop {
        if let Some((status, headers, body_start)) = split_response_head(&pending)? {
            break (status, headers, pending[body_start..].to_vec());
        }
        stream
            .set_read_timeout(Some(remaining(deadline)?))
            .map_err(|e| e.to_string())?;
        let mut buf = [0u8; 8192];
        let read = crate::process::read_retry_interrupted(&mut stream, &mut buf)
            .map_err(|e| normalize_read_error(&e))?;
        if read == 0 {
            return Err("malformed HTTP response: closed before head".to_string());
        }
        pending.extend_from_slice(&buf[..read]);
    };

    let framing = response_framing(&resp_headers)?;
    let chunked = framing == ResponseFraming::Chunked;
    let declared_len = match framing {
        ResponseFraming::Length(declared) => Some(declared),
        _ => None,
    };
    let mut chunk_decoder = ChunkedDecoder::new();
    let mut decode_body = |bytes: &[u8]| -> Result<Vec<u8>, String> {
        if chunked {
            chunk_decoder.feed(bytes)
        } else {
            Ok(bytes.to_vec())
        }
    };

    // ADR-249: observed bytes past a declared length refuse
    // on every streaming sub-path, checked before the read
    // that crossed the promise is decoded or emitted.
    let check_trailing = |received: usize| -> Result<(), String> {
        match declared_len {
            Some(declared) if received > declared => Err(trailing_past_length(received, declared)),
            _ => Ok(()),
        }
    };

    if !(200..300).contains(&status) {
        // Drain a bounded error body for the message.
        check_trailing(body_rest.len())?;
        let mut received_len = body_rest.len();
        let mut error_body = decode_body(&body_rest)?;
        let mut buf = [0u8; 8192];
        while error_body.len() < 64 * 1024 {
            // The drain draws from the same total budget
            // (ADR-231); exhausting it keeps the HTTP error
            // already in hand instead of dripping forever.
            let Ok(budget) = remaining(deadline) else {
                break;
            };
            if stream.set_read_timeout(Some(budget)).is_err() {
                break;
            }
            match crate::process::read_retry_interrupted(&mut stream, &mut buf) {
                Ok(0) => break,
                Ok(read) => {
                    received_len = received_len.saturating_add(read);
                    check_trailing(received_len)?;
                    error_body.extend_from_slice(&decode_body(&buf[..read])?)
                }
                Err(_) => break,
            }
        }
        if status == 401 || status == 403 {
            return Err(auth_status_error(
                status,
                &String::from_utf8_lossy(&error_body),
                false,
            ));
        }
        return Err(format!(
            "chat completion failed with HTTP {status}: {}",
            String::from_utf8_lossy(&error_body).trim()
        ));
    }

    if !response_is_sse(&resp_headers) {
        // The provider answered synchronously. Read the whole
        // body and parse it as such — stated, never drip-fed.
        // Raw body bytes received against a declared length;
        // bytes past the promise refuse (ADR-249), they are
        // not sliced into a body some other parser framed.
        check_trailing(body_rest.len())?;
        let mut received_len = body_rest.len();
        let mut whole = decode_body(&body_rest)?;
        let mut buf = [0u8; 8192];
        loop {
            stream
                .set_read_timeout(Some(remaining(deadline)?))
                .map_err(|e| e.to_string())?;
            let read = crate::process::read_retry_interrupted(&mut stream, &mut buf)
                .map_err(|e| normalize_read_error(&e))?;
            if read == 0 {
                break;
            }
            received_len = received_len.saturating_add(read);
            check_trailing(received_len)?;
            whole.extend_from_slice(&decode_body(&buf[..read])?);
            if whole.len() > MAX_HTTP_RESPONSE_BYTES {
                return Err("chat completion body over 16 MiB".to_string());
            }
        }
        if let Some(declared) = declared_len {
            if received_len < declared {
                return Err(format!(
                    "malformed HTTP response: body truncated ({received_len} of {declared} bytes)"
                ));
            }
        }
        if chunked && !chunk_decoder.finished {
            return Err("malformed HTTP response: chunked body missing terminal chunk".to_string());
        }
        let content_type = resp_headers
            .get("content-type")
            .cloned()
            .unwrap_or_else(|| "no content-type".to_string());
        let completion = parse_chat_completion(&String::from_utf8_lossy(&whole), &resp_headers)?;
        return Ok(StreamedCompletion {
            completion,
            streamed: false,
            chunks: 0,
            fallback_reason: Some(format!(
                "provider answered {content_type} instead of text/event-stream"
            )),
        });
    }

    let mut decoder = SseDecoder::new();
    let mut content = String::new();
    let mut chunks = 0usize;
    let mut saw_done = false;
    let mut handle_events = |events: Vec<StreamEvent>,
                             content: &mut String,
                             chunks: &mut usize,
                             saw_done: &mut bool|
     -> Result<(), String> {
        for event in events {
            match event {
                StreamEvent::Delta(text) => {
                    *chunks += 1;
                    content.push_str(&text);
                    on_delta(&text);
                }
                StreamEvent::Done => *saw_done = true,
                StreamEvent::Error(message) => {
                    return Err(format!("chat completion stream error: {message}"));
                }
            }
        }
        Ok(())
    };
    check_trailing(body_rest.len())?;
    let mut received_len = body_rest.len();
    let first = decode_body(&body_rest)?;
    handle_events(
        decoder.feed(&first),
        &mut content,
        &mut chunks,
        &mut saw_done,
    )?;
    let mut buf = [0u8; 8192];
    while !saw_done {
        stream
            .set_read_timeout(Some(remaining(deadline)?))
            .map_err(|e| e.to_string())?;
        let read = crate::process::read_retry_interrupted(&mut stream, &mut buf)
            .map_err(|e| normalize_read_error(&e))?;
        if read == 0 {
            break;
        }
        received_len = received_len.saturating_add(read);
        check_trailing(received_len)?;
        let decoded = decode_body(&buf[..read])?;
        handle_events(
            decoder.feed(&decoded),
            &mut content,
            &mut chunks,
            &mut saw_done,
        )?;
        if content.len() > MAX_HTTP_RESPONSE_BYTES {
            return Err("chat completion stream over 16 MiB".to_string());
        }
    }
    if !saw_done {
        // EOF without [DONE]: the framing promise still
        // decides completeness (ADR-240). A body cut short of
        // its declared length, or a chunked body with no
        // terminal chunk, is truncated even when the deltas
        // received so far read as a finished answer.
        if let Some(declared) = declared_len {
            if received_len < declared {
                return Err(format!(
                    "malformed HTTP response: body truncated ({received_len} of {declared} bytes)"
                ));
            }
        }
        if chunked && !chunk_decoder.finished {
            return Err("malformed HTTP response: chunked body missing terminal chunk".to_string());
        }
        handle_events(decoder.finish(), &mut content, &mut chunks, &mut saw_done)?;
    }
    // ADR-241: ADR-140 parity for the streaming path. A
    // stream that only reasoned is the flagged reasoning-only
    // reply the planner re-prompts on and escalates from, not
    // a transport error; no content and no reasoning keeps
    // the hard error (ADR-032).
    let reasoning_only = decoder.saw_reasoning && content.trim().is_empty();
    if content.is_empty() && !reasoning_only {
        return Err("chat completion stream contained no assistant content".to_string());
    }
    Ok(StreamedCompletion {
        completion: ChatCompletion {
            content,
            model: decoder.model.clone().or_else(|| Some(model.to_string())),
            finish_reason: decoder.finish_reason.clone(),
            telemetry: extract_telemetry(&resp_headers),
            raw: serde_json::Value::Null,
            reasoning_only,
        },
        streamed: true,
        chunks,
        fallback_reason: None,
    })
}

/// Decode a whole chunked body (ADR-184). Byte-based via
/// [`ChunkedDecoder`]: the old string slicer panicked when a
/// chunk boundary fell inside a multibyte character and
/// silently returned the decoded prefix of a truncated or
/// malformed body, which could parse as a live assignment.
/// A body without its terminal chunk is malformed, full stop.
pub(crate) fn decode_chunked(body: &[u8]) -> Result<Vec<u8>, String> {
    let mut decoder = ChunkedDecoder::new();
    let decoded = decoder.feed(body)?;
    if !decoder.finished {
        return Err("malformed HTTP response: chunked body missing terminal chunk".to_string());
    }
    Ok(decoded)
}

/// ADR-296: alias spellings of one assignment fact
/// (`roles`/`assignments`, `model`/`name`/`id`, the ticket-size
/// and context pairs) kept a silent precedence, so a payload
/// could state one model for a reader and assign another, the
/// announcement alias shape ADR-261 refused. Copies present
/// and disagreeing refuse the payload; copies agreeing (exact
/// JSON, trimmed for strings) and each alias alone read as
/// before. Shared with the legacy live parser so the two
/// assignment boundaries cannot drift.
pub(crate) fn aliased_value<'a>(
    obj: &'a serde_json::Map<String, serde_json::Value>,
    keys: &[&str],
) -> Result<Option<&'a serde_json::Value>, String> {
    let mut stated: Option<&serde_json::Value> = None;
    for key in keys {
        if let Some(value) = obj.get(*key) {
            match stated {
                None => stated = Some(value),
                Some(first) if first == value => {}
                Some(_) => {
                    return Err(format!(
                        "assignment payload states {} with conflicting values; send each fact once",
                        keys.join("/")
                    ))
                }
            }
        }
    }
    Ok(stated)
}

/// The string spelling of `aliased_value`: trimmed equality,
/// the preferred copy returned as stated. A present
/// non-string copy beside a string one disagrees with it; a
/// lone non-string copy is no string statement, as before.
pub(crate) fn aliased_string(
    obj: &serde_json::Map<String, serde_json::Value>,
    keys: &[&str],
) -> Result<Option<String>, String> {
    let mut stated: Option<&str> = None;
    let mut present = 0usize;
    for key in keys {
        if let Some(value) = obj.get(*key) {
            present += 1;
            if let Some(text) = value.as_str() {
                match stated {
                    None => stated = Some(text),
                    Some(first) if first.trim() == text.trim() => {}
                    Some(_) => {
                        return Err(format!(
                        "assignment payload states {} with conflicting values; send each fact once",
                        keys.join("/")
                    ))
                    }
                }
            }
        }
    }
    if present > 1 && stated.is_some() {
        // A malformed copy beside a readable one is a second,
        // disagreeing statement, not an absent field.
        let readable = keys
            .iter()
            .filter(|key| obj.get(**key).is_some_and(|v| v.as_str().is_some()))
            .count();
        if readable != present {
            return Err(format!(
                "assignment payload states {} with conflicting values; send each fact once",
                keys.join("/")
            ));
        }
    }
    Ok(stated.map(str::to_string))
}

/// Canonical planner-mode name. The docs mode was renamed from `hermes`
/// to `agent`; gateway payloads that still use the old name are
/// normalized to the new one on ingest.
fn canonical_mode(mode: &str) -> String {
    let m = mode.to_lowercase();
    if m == "hermes" {
        "agent".to_string()
    } else {
        m
    }
}

/// Interpret the assignment payload. Accepts `roles`, `assignments`, or a
/// top-level map of mode → model.
pub fn parse_assignment(body: &str) -> Result<RouterAssignment, String> {
    let raw = body.trim();
    if raw.is_empty() {
        return Err("empty body".to_string());
    }
    // Tolerate a JSONL or stray-wrapped response by taking the outermost
    // object we can find.
    let json = parse_provider_json(raw, "invalid JSON")?;

    if let Some(flag) = json
        .get("offline_fallback_recommended")
        .and_then(|v| v.as_bool())
    {
        if flag {
            return Err("router advised offline fallback".to_string());
        }
    }

    let root = json.as_object();
    let container = match root {
        Some(root) => aliased_value(root, &["roles", "assignments"])?.unwrap_or(&json),
        None => &json,
    };

    let map = container
        .as_object()
        .ok_or_else(|| "no role map in assignment payload".to_string())?;

    let mut sizes: BTreeMap<String, String> = BTreeMap::new();
    let raw_sizes = match root {
        Some(root) => aliased_value(root, &["recommended_ticket_sizes", "ticket_sizes"])?,
        None => None,
    };
    if let Some(obj) = raw_sizes.and_then(|v| v.as_object()) {
        for (k, v) in obj {
            if let Some(s) = v.as_str() {
                sizes.insert(canonical_mode(k), s.to_string());
            }
        }
    } else if let Some(one) = match root {
        Some(root) => aliased_string(root, &["ticket_size", "recommended_ticket_size"])?,
        None => None,
    } {
        for m in ["boss", "code", "debug", "judge", "agent", "chat"] {
            sizes.insert(m.to_string(), one.clone());
        }
    }

    let mut roles = Vec::new();
    for (mode, value) in map {
        // A container node, not a role entry.
        if mode.eq_ignore_ascii_case("version")
            || mode.eq_ignore_ascii_case("offline_fallback_recommended")
            || mode.eq_ignore_ascii_case("recommended_ticket_sizes")
        {
            continue;
        }
        let norm_mode = canonical_mode(mode);
        if !["boss", "code", "debug", "judge", "agent", "chat"].contains(&norm_mode.as_str()) {
            continue;
        }
        // ADR-184: `Boss` beside `boss` (or `hermes` beside
        // `agent`) is one role stated twice with possibly two
        // models; keeping both made doctor/up list duplicates
        // and downstream pick whichever sorted first. Refuse
        // the payload, like the role-map parser refuses the
        // same shape in config (ADR-182).
        if roles.iter().any(|r: &RouterRole| r.mode == norm_mode) {
            return Err(format!(
                "assignment payload states role `{norm_mode}` more than once"
            ));
        }

        let (
            model,
            class,
            context_window,
            status,
            role_size,
            intelligence,
            latency_p50_ms,
            readiness,
        ) = match value {
            serde_json::Value::String(s) => (
                s.clone(),
                None,
                None,
                None,
                None,
                (None, None, None, None, None),
                None,
                (None, None, None, None),
            ),
            serde_json::Value::Object(o) => {
                let m = aliased_string(o, &["model", "name", "id"])?
                    .ok_or_else(|| format!("role {norm_mode} has no model"))?;
                let c = o.get("class").and_then(|v| v.as_str()).map(String::from);
                // ADR-081 signals: only stated values are kept — a
                // non-integer context or a non-string status is
                // "not advertised", never coerced.
                let context_window = aliased_value(o, &["context_window", "context_length"])?
                    .and_then(|v| v.as_u64())
                    .filter(|n| *n > 0);
                let status = o.get("status").and_then(|v| v.as_str()).map(String::from);
                let role_size = aliased_string(o, &["recommended_ticket_size", "ticket_size"])?;
                let intelligence = parse_intelligence(&serde_json::Value::Object(o.clone()));
                let latency_p50_ms = parse_latency_p50_ms(&serde_json::Value::Object(o.clone()));
                // ADR-181: observed readiness, stated values
                // only; a malformed readiness object is
                // "not advertised", never coerced.
                let readiness = match o.get("readiness").and_then(|v| v.as_object()) {
                    Some(r) => (
                        r.get("basis").and_then(|v| v.as_str()).map(String::from),
                        r.get("last_error_status").and_then(|v| v.as_u64()),
                        r.get("last_success_age_secs").and_then(|v| v.as_u64()),
                        r.get("retry_after_secs").and_then(|v| v.as_u64()),
                    ),
                    None => (None, None, None, None),
                };
                (
                    m,
                    c,
                    context_window,
                    status,
                    role_size,
                    intelligence,
                    latency_p50_ms,
                    readiness,
                )
            }
            _ => continue,
        };
        // An empty, padded-to-nothing, control-bearing, or
        // absurdly long model id is not a usable assignment:
        // counting it live made `up` claim live_ready for a
        // role no completion could ever name.
        if model.trim().is_empty() || model.chars().any(|c| c.is_control()) || model.len() > 512 {
            return Err(format!("role {norm_mode} has no usable model id"));
        }
        // A per-role ticket size stated on the role itself wins
        // over the top-level map (the current Router states it
        // per role, on `code`).
        let size = role_size.or_else(|| sizes.get(&norm_mode).cloned());
        if let Some(size) = &size {
            sizes.insert(norm_mode.clone(), size.clone());
        }
        let (family, free, supports_tools, stated_tier, coding_strength_permille) = intelligence;
        roles.push(RouterRole {
            mode: norm_mode,
            model,
            class,
            recommended_ticket_size: size,
            context_window,
            status,
            family,
            free,
            supports_tools,
            stated_tier,
            coding_strength_permille,
            latency_p50_ms,
            readiness_basis: readiness.0,
            readiness_last_error_status: readiness.1,
            readiness_last_success_age_secs: readiness.2,
            readiness_retry_after_secs: readiness.3,
        });
    }

    if roles.is_empty() {
        return Err("assignment payload contained no roles".to_string());
    }
    roles.sort_by(|a, b| a.mode.cmp(&b.mode));

    Ok(RouterAssignment {
        status: RouterStatus::Live,
        source: "Vibe Router".to_string(),
        roles,
        recommended_ticket_sizes: sizes,
        detail: None,
        telemetry: RouterTelemetry::default(),
        catalogue_models: Vec::new(),
    })
}

fn extract_telemetry(headers: &BTreeMap<String, String>) -> RouterTelemetry {
    // Every stated alias must parse and agree. A disagreement, or
    // a malformed alias beside a parseable one, is incoherent
    // telemetry: the value is unknown, never the first or the
    // cheaper story (a measured zero nobody measured breaks the
    // cost-honesty rule).
    let pick_u64 = |keys: &[&str]| -> Option<u64> {
        let mut stated: Option<u64> = None;
        for key in keys {
            if let Some(value) = headers.get(*key) {
                let parsed = value.parse::<u64>().ok()?;
                match stated {
                    None => stated = Some(parsed),
                    Some(previous) if previous == parsed => {}
                    Some(_) => return None,
                }
            }
        }
        stated
    };
    let cost_micros = pick_u64(&[
        "x-vibe-router-cost-micros",
        "x-vr-cost-micros",
        "x-vibe-cost-micros",
    ]);
    let latency_ms = pick_u64(&[
        "x-vibe-router-latency-ms",
        "x-vr-latency-ms",
        "x-vibe-latency-ms",
    ]);
    // Cache states hit or miss; any other value, or aliases in
    // disagreement, is unknown rather than a claimed miss.
    let cache_hit = {
        let mut stated: Option<bool> = None;
        let mut coherent = true;
        for key in ["x-vr-cache", "x-vibe-cache"] {
            if let Some(value) = headers.get(key) {
                let parsed = if value.eq_ignore_ascii_case("hit") {
                    Some(true)
                } else if value.eq_ignore_ascii_case("miss") {
                    Some(false)
                } else {
                    None
                };
                match (stated, parsed) {
                    (_, None) => coherent = false,
                    (None, Some(hit)) => stated = Some(hit),
                    (Some(previous), Some(hit)) if previous == hit => {}
                    (Some(_), Some(_)) => coherent = false,
                }
            }
        }
        if coherent {
            stated
        } else {
            None
        }
    };
    let tok_per_sec = headers
        .get("x-vibe-local-tok-per-sec")
        .and_then(|v| v.parse::<f32>().ok())
        .filter(|v| v.is_finite() && *v >= 0.0);
    let backend = headers
        .get("x-vibe-local-backend")
        .and_then(|v| crate::local_node::normalize_backend(v));
    RouterTelemetry {
        cost_micros,
        latency_ms,
        cache_hit,
        tok_per_sec,
        backend,
    }
}

/// One model entry from the gateway's /v1/models, with the Router's
/// optional capability annotations preserved. `effort_levels` is `None`
/// when the Router omits the key (capability unknown) and `Some` with no
/// entries when the Router states the model takes NO explicit effort;
/// `members` carries a combo's member model ids when the Router lists them;
/// `price_micros` is the Router-advertised per-model price in
/// micro-dollars (ADR-064) — `None` when the Router omits it, which is
/// the case today: the Router publishes no per-model pricing, so a
/// price is never invented here, only preserved when stated. The
/// value is comparable across models (cheaper vs dearer); it is not
/// a per-call cost prediction.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct GatewayModel {
    pub id: String,
    pub effort_levels: Option<Vec<String>>,
    pub members: Option<Vec<String>>,
    pub price_micros: Option<u64>,
    /// ADR-094 advertised intelligence: `context_length` or
    /// `context_window`, `family`, `free`, `supports_tools`,
    /// stated tier, coding-strength permille. Absent = unknown.
    pub context_window: Option<u64>,
    pub family: Option<String>,
    pub free: Option<bool>,
    pub supports_tools: Option<bool>,
    pub stated_tier: Option<StrengthTier>,
    pub coding_strength_permille: Option<u32>,
    /// Router-advertised p50 latency in ms (`latency_p50_ms`,
    /// ADR-111). Absent/null = not advertised.
    pub latency_p50_ms: Option<u64>,
}

fn gateway_model(item: &serde_json::Value, id: String) -> GatewayModel {
    // A present-but-non-array annotation is malformed; treat it as omitted
    // (unknown) rather than as an empty capability statement.
    let strings = |key: &str| {
        item.get(key).and_then(|v| v.as_array()).map(|entries| {
            entries
                .iter()
                .filter_map(|v| v.as_str().map(str::to_string))
                .collect::<Vec<_>>()
        })
    };
    let (family, free, supports_tools, stated_tier, coding_strength_permille) =
        parse_intelligence(item);
    GatewayModel {
        id,
        effort_levels: strings("effort_levels"),
        members: strings("models"),
        // Only a non-negative integer annotation is a stated price;
        // anything else (absent, string, float, negative) is unknown,
        // never coerced into a number the Router did not state.
        price_micros: item.get("price_micros").and_then(|v| v.as_u64()),
        context_window: item
            .get("context_length")
            .or_else(|| item.get("context_window"))
            .and_then(|v| v.as_u64())
            .filter(|n| *n > 0),
        family,
        free,
        supports_tools,
        stated_tier,
        coding_strength_permille,
        latency_p50_ms: parse_latency_p50_ms(item),
    }
}

/// Parse OpenAI-compatible /v1/models response body, keeping the Router's
/// per-model annotations (`effort_levels`, combo `models`, and the
/// optional `price_micros` of ADR-064).
pub fn parse_v1_models_detailed(body: &str) -> Result<Vec<GatewayModel>, String> {
    let raw = body.trim();
    if raw.is_empty() {
        return Err("empty body in /v1/models".to_string());
    }
    let json = parse_provider_json(raw, "invalid JSON in /v1/models")?;
    let mut models = Vec::new();

    // ADR-184: unusable ids (empty/control/overlong) are not
    // models, duplicates are one model stated twice (doctor
    // counts and the pool must not inflate), and the catalogue
    // is capped so a hostile endpoint cannot hand downstream
    // allocation an unbounded list inside the body cap.
    const MAX_CATALOGUE_MODELS: usize = 4096;
    let usable =
        |id: &str| !id.trim().is_empty() && id.len() <= 512 && !id.chars().any(|c| c.is_control());
    let mut seen: std::collections::HashSet<String> = std::collections::HashSet::new();
    if let Some(data) = json.get("data").and_then(|v| v.as_array()) {
        for item in data {
            if models.len() >= MAX_CATALOGUE_MODELS {
                break;
            }
            if let Some(id) = item.get("id").and_then(|v| v.as_str()) {
                if usable(id) && seen.insert(id.to_string()) {
                    models.push(gateway_model(item, id.to_string()));
                }
            }
        }
    } else if let Some(entries) = json.get("models").and_then(|v| v.as_array()) {
        for item in entries {
            if models.len() >= MAX_CATALOGUE_MODELS {
                break;
            }
            if let Some(id) = item.as_str() {
                if usable(id) && seen.insert(id.to_string()) {
                    models.push(GatewayModel {
                        id: id.to_string(),
                        ..GatewayModel::default()
                    });
                }
            } else if let Some(name) = item.get("name").and_then(|v| v.as_str()) {
                if usable(name) && seen.insert(name.to_string()) {
                    models.push(gateway_model(item, name.to_string()));
                }
            }
        }
    }

    if models.is_empty() {
        return Err("no models found in /v1/models response".to_string());
    }

    Ok(models)
}

/// Parse OpenAI-compatible /v1/models response body into bare model ids.
pub fn parse_v1_models(body: &str) -> Result<Vec<String>, String> {
    Ok(parse_v1_models_detailed(body)?
        .into_iter()
        .map(|model| model.id)
        .collect())
}

/// Construct a catalogue-only RouterAssignment covering all
/// 7 roles from a model list using knowledge auto-combo
/// (ADR-544): the roles are a local allocation from the
/// advertised catalogue, never a Router assignment, so the
/// verdict is `CatalogueOnly`, not `Live`, and the detail
/// states what answered and what is missing.
pub fn assignment_from_models(models: &[String], source: &str) -> RouterAssignment {
    let assignments = crate::knowledge::auto_combo(models, 0.5);
    let mut roles = Vec::new();
    let mut sizes = BTreeMap::new();

    for a in assignments {
        let mode = a.role.as_str().to_string();
        roles.push(RouterRole {
            mode: mode.clone(),
            model: a.model,
            class: Some(a.role.as_str().to_string()),
            recommended_ticket_size: Some("M".to_string()),
            context_window: None,
            status: None,
            ..RouterRole::default()
        });
        sizes.insert(mode, "M".to_string());
    }

    roles.sort_by(|a, b| a.mode.cmp(&b.mode));

    RouterAssignment {
        status: RouterStatus::CatalogueOnly,
        source: source.to_string(),
        roles,
        recommended_ticket_sizes: sizes,
        detail: Some(format!(
            "GET /v1/models answered ({} model(s)) but GET /v1/assignment did not return a usable role map; the roles are a local auto-combo from the catalogue, not a Router assignment",
            models.len()
        )),
        telemetry: RouterTelemetry::default(),
        catalogue_models: models.to_vec(),
    }
}

/// The model pool agent surfaces allocate from: live Router models when
/// the Router answers, else `.ai/model_combo.txt` (plain ids; `role=model`
/// locks are not pool members), plus the accepted Vibe Local node's
/// zero-cost models (ADR-113). Returns the pool and a human source label.
///
/// Local models join only after the user accepted the local-node offer
/// (`.ai/local_node.json`): detection alone never adds a provider, and
/// a remembered decline keeps them out. An accepted node joins whether
/// or not the Router is live — it is a provider, not only an offline
/// fallback. Without a node (or without an accept) the pool is exactly
/// what it was before: Assembly runs fully without local models.
///
/// Unlike the old MCP auto-combo fallback, this never invents model ids:
/// an empty pool is reported as empty, and the caller decides what that
/// means.
pub fn available_model_pool(root: &Path) -> (Vec<String>, String) {
    // ADR-544: the same resolved endpoint, credentials, and
    // probe budget the readiness surfaces judge with.
    let gateway = match resolve_router_endpoint() {
        Ok(endpoint) => fetch_assignment(
            &endpoint.host,
            endpoint.port,
            &endpoint.assignment_path,
            &RouterAuth::discover(Some(root)),
            ASSIGNMENT_PROBE_TIMEOUT_MS,
        ),
        Err(e) => RouterAssignment::offline(format!("invalid router endpoint: {e}")),
    };
    let (mut models, mut source) = if gateway.is_live() {
        let models = gateway.model_names();
        let n = models.len();
        (models, format!("Vibe Router ({n} model(s))"))
    } else if gateway.is_catalogue_only() {
        // ADR-544: the whole advertised catalogue is the
        // pool, labelled catalogue-only; the auto-combo role
        // models alone used to read as the whole gateway.
        let models = gateway.catalogue_models.clone();
        let n = models.len();
        (
            models,
            format!(
                "Universal Gateway catalogue ({n} model(s) from GET /v1/models; GET /v1/assignment did not answer, so no Router assignment)"
            ),
        )
    } else {
        let mut models: Vec<String> = Vec::new();
        let mut source = String::new();
        // ADR-378: the one strict combo parser, never a loose
        // re-parse: this twin used to hand the allocator ids
        // the strict parser refuses (whitespace-bearing lines,
        // duplicates, entries past the cap) and silently skip
        // invalid locks. An invalid file contributes nothing
        // and the source names it.
        // ADR-418: a stated combo that cannot bind where it
        // sits contributes nothing and the source names it,
        // never the canonical pool reading as the whole.
        let combo_read = match crate::router::misplaced_model_files(root).combo {
            Some(detail) => Err(detail),
            None => {
                crate::router::read_ai_text(root, "model_combo.txt", crate::router::MAX_COMBO_BYTES)
            }
        };
        match combo_read {
            Ok(Some(text)) => match crate::router::parse_combo(&text) {
                Ok((combo, _locks)) => {
                    models = combo;
                    if !models.is_empty() {
                        source = ".ai/model_combo.txt".to_string();
                    }
                }
                Err(reason) => {
                    source = format!("invalid .ai/model_combo.txt: {reason}");
                }
            },
            Ok(None) => {}
            Err(reason) => {
                source = format!("invalid .ai/model_combo.txt: {reason}");
            }
        }
        (models, source)
    };

    // Accepted Vibe Local (ADR-113): merge its zero-cost models into
    // the pool. Unaccepted or declined detection merges nothing.
    if let Some(node) = crate::local_node::accepted_local_node(root, 300) {
        let mut added = 0usize;
        for model in node.models {
            if !models.contains(&model) {
                models.push(model);
                added += 1;
            }
        }
        if added > 0 {
            source = if source.is_empty() {
                format!("Vibe Local ({added} zero-cost model(s))")
            } else {
                format!("{source} + Vibe Local ({added} zero-cost)")
            };
        }
    }

    (models, source)
}

/// Query the gateway with contextual Vibe-Link headers, falling back to /v1/models on 404.
pub fn fetch_assignment_with_context(
    host: &str,
    port: u16,
    path: &str,
    auth: &RouterAuth,
    ctx: &RequestContext,
    timeout_ms: u64,
) -> RouterAssignment {
    // ADR-184: one budget for the whole fallback ladder. Each
    // rung used to get a fresh `timeout_ms`, so a slow endpoint
    // held doctor/up for up to four budgets (primary, public,
    // legacy, models) while the operator had set one.
    let deadline = Instant::now() + Duration::from_millis(timeout_ms);
    let remaining = move || {
        deadline
            .checked_duration_since(Instant::now())
            .filter(|d| !d.is_zero())
    };
    let timeout = remaining().unwrap_or(Duration::ZERO);
    let (status, headers, body) = match http_get(host, port, path, auth, ctx, timeout) {
        Ok(v) => v,
        Err(e) => {
            // ADR-544: state that a proxy was detected, never
            // which host it is: the detected hostname is the
            // operator's network detail, and quoting it in a
            // user-facing error (and any log capturing it)
            // leaked it for no diagnostic gain.
            let proxy_note = if !discover_host_proxies().is_empty() {
                " (a host proxy is detected in the environment; Assembly does not use it for Router calls)"
                    .to_string()
            } else {
                String::new()
            };
            return RouterAssignment::offline(format!("gateway unreachable: {e}{proxy_note}"));
        }
    };

    let telemetry = extract_telemetry(&headers);

    // The current gateway guards `/api/*` with an admin key but serves the
    // same assignment publicly at `/v1/assignment`. Fall back to the public
    // path before declaring offline, and to the legacy alias on 404.
    let try_alternate = |alt_path: &str| -> Option<RouterAssignment> {
        if alt_path == path {
            return None;
        }
        let (s, h, b) = http_get(host, port, alt_path, auth, ctx, remaining()?).ok()?;
        if !(200..300).contains(&s) {
            return None;
        }
        let mut a = parse_assignment(&b).ok()?;
        a.telemetry = extract_telemetry(&h);
        Some(a)
    };

    if status == 401 || status == 403 {
        if let Some(a) = try_alternate(DEFAULT_PATH) {
            return a;
        }
        return RouterAssignment::offline(format!(
            "gateway returned {status} - set VIBE_ROUTER_TOKEN, VIBE_ROUTER_API_KEY, or place .vibe_router_token in workspace"
        ));
    }

    // 404 Fallback: public assignment, legacy alias, then universal
    // OpenAI-compatible gateway (9router, LiteLLM, Ollama, OpenRouter).
    if status == 404 {
        if let Some(a) =
            try_alternate(DEFAULT_PATH).or_else(|| try_alternate(LEGACY_ASSIGNMENT_PATH))
        {
            return a;
        }
        if let Some(budget) = remaining() {
            if let Ok((m_status, m_headers, m_body)) =
                http_get(host, port, "/v1/models", auth, ctx, budget)
            {
                if (200..300).contains(&m_status) {
                    if let Ok(models) = parse_v1_models(&m_body) {
                        let mut assignment = assignment_from_models(
                            &models,
                            "Universal Gateway (/v1/models fallback)",
                        );
                        assignment.telemetry = extract_telemetry(&m_headers);
                        return assignment;
                    }
                }
            }
        }
        return RouterAssignment::offline(format!(
            "gateway returned HTTP 404 for {path} and /v1/models fallback failed"
        ));
    }

    if !(200..300).contains(&status) {
        return RouterAssignment::offline(format!("gateway returned HTTP {status}"));
    }

    match parse_assignment(&body) {
        Ok(mut a) => {
            a.telemetry = telemetry;
            a
        }
        Err(e) => RouterAssignment::offline(format!("unusable assignment payload: {e}")),
    }
}

/// Query the gateway, falling back to offline on any failure.
pub fn fetch_assignment(
    host: &str,
    port: u16,
    path: &str,
    auth: &RouterAuth,
    timeout_ms: u64,
) -> RouterAssignment {
    fetch_assignment_with_context(
        host,
        port,
        path,
        auth,
        &RequestContext::default(),
        timeout_ms,
    )
}

/// The one resolved Router endpoint every caller shares (ADR-057):
/// assignment, models, and chat completions all derive from this, so
/// pointing a run at another Router moves every call, not just the
/// pre-flight. Before ADR-057 three partial resolutions disagreed —
/// the planner hardcoded `127.0.0.1:20128` for completions, the
/// models fetch read `VIBE_ROUTER_HOST`/`VIBE_ROUTER_PORT`, and only
/// the legacy assignment client read `VIBE_ROUTER_URL`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RouterEndpoint {
    pub host: String,
    pub port: u16,
    /// Assignment path (`VIBE_ROUTER_PATH`, default `/v1/assignment`).
    pub assignment_path: String,
    /// Chat completions path (`VIBE_ROUTER_CHAT_PATH`, default
    /// `/v1/chat/completions`).
    pub chat_path: String,
    /// Models path, derived from the `VIBE_ROUTER_URL` base prefix
    /// (default `/v1/models`). No dedicated variable exists for it.
    pub models_path: String,
}

impl RouterEndpoint {
    /// The zero-config endpoint: `127.0.0.1:20128`, the historical
    /// default every existing install already talks to.
    pub fn default_endpoint() -> Self {
        Self {
            host: DEFAULT_HOST.to_string(),
            port: DEFAULT_PORT,
            assignment_path: DEFAULT_PATH.to_string(),
            chat_path: DEFAULT_CHAT_PATH.to_string(),
            models_path: "/v1/models".to_string(),
        }
    }

    /// `host:port` for display and socket addressing. A bracketed
    /// IPv6 host keeps its brackets, so this is directly usable as a
    /// socket address string.
    pub fn authority(&self) -> String {
        format!("{}:{}", self.host, self.port)
    }
}

/// Environment variables that shape the Router endpoint, in the order
/// they are validated. Auth variables are separate (`RouterAuth`).
const ROUTER_ENDPOINT_ENV: [&str; 5] = [
    "VIBE_ROUTER_URL",
    "VIBE_ROUTER_HOST",
    "VIBE_ROUTER_PORT",
    "VIBE_ROUTER_PATH",
    "VIBE_ROUTER_CHAT_PATH",
];

/// Resolve the Router endpoint from the process environment.
///
/// Precedence: `VIBE_ROUTER_URL` supplies the base (host, port, and
/// path prefix); `VIBE_ROUTER_HOST`, `VIBE_ROUTER_PORT`,
/// `VIBE_ROUTER_PATH`, and `VIBE_ROUTER_CHAT_PATH` each override the
/// one component they name; anything still unset falls back to the
/// `127.0.0.1:20128` defaults, so an install with no variables set
/// behaves exactly as before ADR-057.
///
/// Fail-closed: a set-but-malformed variable is an error naming the
/// variable and the offending value, never a silent fallback to the
/// default — a typo'd override that quietly sent completions to the
/// default Router is the bug this resolution exists to kill. An
/// empty or whitespace-only value counts as unset (the common
/// `VAR=` script shape), which is the one deliberate exception.
pub fn resolve_router_endpoint() -> Result<RouterEndpoint, String> {
    let mut vars: Vec<(&str, Option<String>)> = Vec::new();
    for name in ROUTER_ENDPOINT_ENV {
        match std::env::var_os(name) {
            None => vars.push((name, None)),
            Some(value) => match value.into_string() {
                Ok(text) => vars.push((name, Some(text))),
                Err(_) => {
                    return Err(format!(
                        "invalid {name}: value is not valid UTF-8; unset it or set a plain-text value"
                    ));
                }
            },
        }
    }
    resolve_router_endpoint_from(&|name| {
        vars.iter()
            .find(|(n, _)| *n == name)
            .and_then(|(_, v)| v.clone())
    })
}

/// The pure core of [`resolve_router_endpoint`]: `get` reads one
/// variable by name (`None` = unset). Split out so the precedence
/// and validation rules are testable without mutating the process
/// environment shared by parallel tests.
pub fn resolve_router_endpoint_from(
    get: &dyn Fn(&str) -> Option<String>,
) -> Result<RouterEndpoint, String> {
    // Empty / whitespace-only counts as unset, uniformly.
    let var = |name: &str| -> Option<String> {
        get(name)
            .map(|v| v.trim().to_string())
            .filter(|v| !v.is_empty())
    };

    let mut endpoint = RouterEndpoint::default_endpoint();

    if let Some(url) = var("VIBE_ROUTER_URL") {
        endpoint = parse_router_url(&url)?;
    }
    if let Some(host) = var("VIBE_ROUTER_HOST") {
        endpoint.host = validate_router_host("VIBE_ROUTER_HOST", &host)?;
    }
    if let Some(port) = var("VIBE_ROUTER_PORT") {
        endpoint.port = parse_router_port("VIBE_ROUTER_PORT", &port)?;
    }
    if let Some(path) = var("VIBE_ROUTER_PATH") {
        endpoint.assignment_path = validate_router_path("VIBE_ROUTER_PATH", &path)?;
    }
    if let Some(path) = var("VIBE_ROUTER_CHAT_PATH") {
        endpoint.chat_path = validate_router_path("VIBE_ROUTER_CHAT_PATH", &path)?;
    }
    Ok(endpoint)
}

/// Parse `VIBE_ROUTER_URL` into a full endpoint.
///
/// Accepted shapes (all `http://`; the Router client is raw HTTP, so
/// `https://` fails closed with the reason instead of being silently
/// ignored as before ADR-057):
/// - `http://host:port` — the documented switch form; default paths.
/// - `http://host` — port 80 (the legacy assignment client's rule).
/// - `http://host:port/v1` — a base prefix: assignment, chat, and
///   models paths hang under it.
/// - `http://host:port/v1/assignment` — the legacy full-assignment
///   form: the assignment path verbatim, chat/models as its siblings.
///
/// No userinfo, query, or fragment: credentials travel via
/// `VIBE_ROUTER_TOKEN`/`VIBE_ROUTER_API_KEY`, never inside the URL.
fn parse_router_url(url: &str) -> Result<RouterEndpoint, String> {
    let shown = redact_endpoint_value(url);
    let invalid = |why: &str| -> String {
        format!(
            "invalid VIBE_ROUTER_URL `{shown}`: {why}; expected http://host[:port][/base-prefix] \
             (e.g. http://127.0.0.1:20130)"
        )
    };
    if url.starts_with("https://") {
        return Err(format!(
            "invalid VIBE_ROUTER_URL `{shown}`: https is not supported for the Router endpoint \
             (the client speaks raw HTTP); point it at a local http gateway, or use \
             VIBE_ROUTER_HOST/VIBE_ROUTER_PORT"
        ));
    }
    let Some(rest) = url.strip_prefix("http://") else {
        return Err(invalid("missing http:// scheme"));
    };
    if rest.contains('@') {
        return Err(invalid(
            "userinfo is not accepted; set VIBE_ROUTER_TOKEN or VIBE_ROUTER_API_KEY instead",
        ));
    }
    if rest.contains('?') || rest.contains('#') {
        return Err(invalid("query and fragment are not accepted"));
    }
    let (authority, raw_path) = match rest.split_once('/') {
        Some((authority, path)) => (authority, format!("/{path}")),
        None => (rest, String::new()),
    };
    let (host, port) = parse_router_authority(authority).map_err(|why| invalid(&why))?;

    // Path: empty or "/" = default prefix; a trailing "/assignment"
    // is the legacy full-path form; anything else is a base prefix.
    let path = raw_path.trim_end_matches('/');
    let (assignment_path, prefix) = if path.is_empty() {
        (DEFAULT_PATH.to_string(), "/v1".to_string())
    } else if let Some(prefix) = path.strip_suffix("/assignment") {
        (path.to_string(), prefix.to_string())
    } else {
        (format!("{path}/assignment"), path.to_string())
    };
    validate_router_path("VIBE_ROUTER_URL", &assignment_path)
        .map_err(|_| invalid("path contains whitespace or control characters"))?;
    Ok(RouterEndpoint {
        host,
        port,
        chat_path: format!("{prefix}/chat/completions"),
        models_path: format!("{prefix}/models"),
        assignment_path,
    })
}

/// Split a URL authority into validated host + port (default 80).
/// Bracketed IPv6 (`[::1]:20130`) is accepted; a bare `::1` is
/// ambiguous with the port separator and rejected by host validation.
fn parse_router_authority(authority: &str) -> Result<(String, u16), String> {
    if authority.is_empty() {
        return Err("missing host".to_string());
    }
    let (host, port) = if let Some(rest) = authority.strip_prefix('[') {
        let Some((inside, after)) = rest.split_once(']') else {
            return Err("unterminated [IPv6] host".to_string());
        };
        let port = match after.strip_prefix(':') {
            Some(p) => parse_router_port("VIBE_ROUTER_URL", p)
                .map_err(|_| format!("invalid port `{}`", redact_endpoint_value(p)))?,
            None if after.is_empty() => 80,
            None => {
                return Err(format!(
                    "unexpected `{}` after [IPv6] host",
                    redact_endpoint_value(after)
                ))
            }
        };
        (format!("[{inside}]"), port)
    } else {
        match authority.rsplit_once(':') {
            Some((host, p)) => (
                host.to_string(),
                parse_router_port("VIBE_ROUTER_URL", p)
                    .map_err(|_| format!("invalid port `{}`", redact_endpoint_value(p)))?,
            ),
            None => (authority.to_string(), 80),
        }
    };
    let host = validate_router_host("VIBE_ROUTER_URL", &host)
        .map_err(|_| format!("invalid host `{}`", redact_endpoint_value(&host)))?;
    Ok((host, port))
}

/// Validate one host value. Rejects the shapes that are certainly
/// typos: whitespace, a scheme or path (`/`), userinfo (`@`), and an
/// unbracketed `host:port` in the host slot (the port has its own
/// variable). Bracketed IPv6 must parse as an IPv6 address.
fn validate_router_host(var_name: &str, host: &str) -> Result<String, String> {
    let shown = redact_endpoint_value(host);
    let invalid = |why: &str| -> String { format!("invalid {var_name} `{shown}`: {why}") };
    if host.is_empty() {
        return Err(invalid("host is empty"));
    }
    if host.chars().any(|c| c.is_whitespace() || c.is_control()) {
        return Err(invalid("host contains whitespace or control characters"));
    }
    if host.contains('/') || host.contains('@') {
        return Err(invalid(
            "expected a bare host name or IP, not a URL; use VIBE_ROUTER_URL for a full URL",
        ));
    }
    if let Some(inside) = host.strip_prefix('[').and_then(|h| h.strip_suffix(']')) {
        if inside.parse::<std::net::Ipv6Addr>().is_err() {
            return Err(invalid("bracketed host is not a valid IPv6 address"));
        }
        return Ok(host.to_string());
    }
    if host.contains(':') {
        return Err(invalid(
            "host contains a port; set the port via VIBE_ROUTER_PORT (or bracket an IPv6 address)",
        ));
    }
    Ok(host.to_string())
}

/// Parse one port value: decimal digits only, 1..=65535. Zero is a
/// typo, not "any port" — nothing here binds, it connects.
fn parse_router_port(var_name: &str, value: &str) -> Result<u16, String> {
    let parsed = if !value.is_empty() && value.bytes().all(|b| b.is_ascii_digit()) {
        value.parse::<u32>().ok()
    } else {
        None
    };
    match parsed {
        Some(p) if (1..=65_535).contains(&p) => Ok(p as u16),
        _ => Err(format!(
            "invalid {var_name} `{}`: expected a port number 1..=65535",
            redact_endpoint_value(value)
        )),
    }
}

/// Validate one endpoint path: absolute, no whitespace/control, no
/// query or fragment (the request line carries the path verbatim).
fn validate_router_path(var_name: &str, path: &str) -> Result<String, String> {
    if !path.starts_with('/') {
        return Err(format!(
            "invalid {var_name} `{}`: path must start with `/`",
            redact_endpoint_value(path)
        ));
    }
    if path
        .chars()
        .any(|c| c.is_whitespace() || c.is_control() || c == '?' || c == '#')
    {
        return Err(format!(
            "invalid {var_name} `{}`: path must not contain whitespace, `?`, or `#`",
            redact_endpoint_value(path)
        ));
    }
    Ok(path.to_string())
}

/// Query using the resolved endpoint, reading credentials via
/// auto-handshake. A malformed endpoint override reports offline
/// with the reason in `detail` and makes no call — it never falls
/// back to probing the default Router (ADR-057).
pub fn fetch_default() -> RouterAssignment {
    let endpoint = match resolve_router_endpoint() {
        Ok(endpoint) => endpoint,
        Err(e) => return RouterAssignment::offline(format!("invalid router endpoint: {e}")),
    };
    fetch_assignment(
        &endpoint.host,
        endpoint.port,
        &endpoint.assignment_path,
        &RouterAuth::discover(None),
        // ADR-544: the shared verdict budget, not a shorter
        // one that flips the same gateway offline here.
        ASSIGNMENT_PROBE_TIMEOUT_MS,
    )
}

fn fetch_v1_models_body(timeout_ms: u64) -> Result<String, String> {
    fetch_v1_models_body_with_auth(&RouterAuth::discover(None), timeout_ms)
}

/// The same `GET /v1/models` fetch with an explicit [`RouterAuth`].
/// Per-call credentials (ADR-026) ride here: the caller supplies the
/// auth for this one call instead of the environment-discovered one, so
/// a run can use a token that is never written to disk or config.
fn fetch_v1_models_body_with_auth(auth: &RouterAuth, timeout_ms: u64) -> Result<String, String> {
    // The same resolved endpoint completions use (ADR-057): a
    // malformed override errors here, before any call, instead of
    // silently probing the default Router.
    let endpoint = resolve_router_endpoint()?;
    fetch_v1_models_body_with_auth_at(&endpoint, auth, timeout_ms)
}

/// The models fetch against one stated endpoint (ADR-369). Split out
/// so a test can point the fetch at its fake server by value instead
/// of mutating the process environment, which parallel tests in the
/// same binary resolve their own endpoint from.
fn fetch_v1_models_body_with_auth_at(
    endpoint: &RouterEndpoint,
    auth: &RouterAuth,
    timeout_ms: u64,
) -> Result<String, String> {
    let timeout = Duration::from_millis(timeout_ms);
    let (status, _headers, body) = http_get(
        &endpoint.host,
        endpoint.port,
        &endpoint.models_path,
        auth,
        &RequestContext::default(),
        timeout,
    )?;
    if !(200..300).contains(&status) {
        return Err(format!("{} returned HTTP {status}", endpoint.models_path));
    }
    Ok(body)
}

/// Fetch the model catalogue from the configured gateway (`GET /v1/models`).
///
/// Router combos are exposed by the gateway with a `va_` name prefix; the
/// caller decides how to present them. A short timeout keeps a cold launch
/// responsive when no gateway is running.
pub fn fetch_v1_models_default(timeout_ms: u64) -> Result<Vec<String>, String> {
    parse_v1_models(&fetch_v1_models_body(timeout_ms)?)
}

/// Fetch the model catalogue with the Router's capability annotations
/// (`effort_levels`, combo `models`) preserved; see `GatewayModel`.
pub fn fetch_v1_models_detailed_default(timeout_ms: u64) -> Result<Vec<GatewayModel>, String> {
    parse_v1_models_detailed(&fetch_v1_models_body(timeout_ms)?)
}

/// The same detailed catalogue fetch with an explicit [`RouterAuth`]
/// (per-call credentials, ADR-026). The auth is used for this one HTTP
/// exchange only and is never stored anywhere by this function.
pub fn fetch_v1_models_detailed_with_auth(
    auth: &RouterAuth,
    timeout_ms: u64,
) -> Result<Vec<GatewayModel>, String> {
    let endpoint = resolve_router_endpoint()?;
    fetch_v1_models_detailed_with_auth_at(&endpoint, auth, timeout_ms)
}

/// The detailed catalogue fetch against one stated endpoint
/// (ADR-369), the injection seam the per-call auth test uses.
fn fetch_v1_models_detailed_with_auth_at(
    endpoint: &RouterEndpoint,
    auth: &RouterAuth,
    timeout_ms: u64,
) -> Result<Vec<GatewayModel>, String> {
    parse_v1_models_detailed(&fetch_v1_models_body_with_auth_at(
        endpoint, auth, timeout_ms,
    )?)
}

/// Parse an OpenAI-style provider base URL into (host, port, path prefix,
/// tls) — the same contract the desktop's direct chat path uses: http
/// defaults to port 80 over the raw transport, https to 443 over WinHTTP,
/// the path prefix (e.g. `/v1`) is preserved for the caller to append a
/// route to, and anything malformed fails closed to `None`.
pub fn parse_provider_base_url(base_url: &str) -> Option<(String, u16, String, bool)> {
    let trimmed = base_url.trim();
    // ADR-204: the same hostile shapes the Router URL parser
    // refuses (ADR-057) refuse here too. Userinfo would smuggle
    // credentials into the host slot, a query/fragment would
    // swallow the route appended after the prefix, and
    // whitespace/controls would inject into the request head.
    if trimmed
        .chars()
        .any(|c| c.is_whitespace() || c.is_control() || matches!(c, '@' | '?' | '#' | '\\'))
    {
        return None;
    }
    let (rest, tls) = if let Some(rest) = trimmed.strip_prefix("https://") {
        (rest, true)
    } else {
        (trimmed.strip_prefix("http://")?, false)
    };
    let rest = rest.trim_end_matches('/');
    let (authority, prefix) = match rest.split_once('/') {
        Some((authority, path)) => (authority, format!("/{path}")),
        None => (rest, String::new()),
    };
    if prefix.contains("//") {
        return None;
    }
    // Bracketed IPv6 with or without a port; a bare IPv6 literal
    // is ambiguous with the port separator and refuses, exactly
    // as in the Router authority parser.
    let (host, port) = if let Some(inside) = authority.strip_prefix('[') {
        let (inside, after) = inside.split_once(']')?;
        if inside.parse::<std::net::Ipv6Addr>().is_err() {
            return None;
        }
        let port = match after.strip_prefix(':') {
            Some(p) => parse_router_port("provider base URL", p).ok()?,
            None if after.is_empty() => {
                if tls {
                    443
                } else {
                    80
                }
            }
            None => return None,
        };
        (format!("[{inside}]"), port)
    } else {
        let (host, port) = match authority.rsplit_once(':') {
            Some((host, p)) => (host, parse_router_port("provider base URL", p).ok()?),
            None => (authority, if tls { 443 } else { 80 }),
        };
        // Reuse the Router host rule: no scheme/path/userinfo
        // shapes, no unbracketed port in the host slot.
        (validate_router_host("provider base URL", host).ok()?, port)
    };
    Some((host, port, prefix, tls))
}

/// Fetch the model catalogue of an arbitrary OpenAI-compatible provider
/// (`GET {base}/models`) — the discovery call behind the desktop's Add
/// Provider form, used for local servers (LM Studio, Ollama, Unsloth
/// Studio, a Vibe Local node) and keyed cloud endpoints alike. The
/// provider's key travels as `Authorization: Bearer` via `auth`; the
/// Router's capability annotations are preserved when the endpoint
/// returns them. Any failure (unreachable, non-2xx, unparsable body,
/// https on a build without the WinHTTP transport) is an `Err` — the
/// caller degrades to the manually typed model id.
pub fn fetch_provider_models(
    base_url: &str,
    auth: &RouterAuth,
    timeout_ms: u64,
) -> Result<Vec<GatewayModel>, String> {
    let (host, port, prefix, tls) = parse_provider_base_url(base_url).ok_or_else(|| {
        format!(
            "malformed provider base URL: {}",
            redact_endpoint_value(base_url)
        )
    })?;
    let path = format!("{prefix}/models");
    let body = if tls {
        let response =
            crate::winhttp::request("GET", &host, port, &path, &auth.headers(), "", timeout_ms)?;
        if !(200..300).contains(&response.status) {
            return Err(format!("/models returned HTTP {}", response.status));
        }
        response.body
    } else {
        let (status, _headers, body) = http_get(
            &host,
            port,
            &path,
            auth,
            &RequestContext::default(),
            Duration::from_millis(timeout_ms),
        )?;
        if !(200..300).contains(&status) {
            return Err(format!("/models returned HTTP {status}"));
        }
        body
    };
    parse_v1_models_detailed(&body)
}

/// Chat completion against the resolved Router endpoint (ADR-057).
/// A malformed override errors before any call.
pub fn chat_completion_default(
    ctx: &RequestContext,
    model: &str,
    messages: &[ChatMessage],
    temperature: Option<f64>,
    max_tokens: Option<u32>,
) -> Result<ChatCompletion, String> {
    let endpoint = resolve_router_endpoint()?;
    chat_completion(
        &endpoint.host,
        endpoint.port,
        &endpoint.chat_path,
        &RouterAuth::discover(None),
        ctx,
        model,
        messages,
        temperature,
        max_tokens,
        DEFAULT_CHAT_TIMEOUT_MS,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Read;

    #[test]
    fn sse_decoder_handles_split_frames_done_and_comments() {
        // ADR-116: frames split at arbitrary byte boundaries
        // (including inside CRLF) decode identically.
        let wire = ": keepalive\r\n\
                    data: {\"model\":\"m1\",\"choices\":[{\"delta\":{\"content\":\"Hel\"}}]}\r\n\r\n\
                    data: {\"choices\":[{\"delta\":{\"content\":\"lo\"},\"finish_reason\":\"stop\"}]}\n\n\
                    data: [DONE]\n\n";
        let mut decoder = SseDecoder::new();
        let mut events = Vec::new();
        for byte in wire.as_bytes() {
            events.extend(decoder.feed(&[*byte]));
        }
        events.extend(decoder.finish());
        assert_eq!(
            events,
            vec![
                StreamEvent::Delta("Hel".to_string()),
                StreamEvent::Delta("lo".to_string()),
                StreamEvent::Done,
            ]
        );
        assert_eq!(decoder.model.as_deref(), Some("m1"));
        assert_eq!(decoder.finish_reason.as_deref(), Some("stop"));
    }

    #[test]
    fn sse_decoder_error_and_malformed_frames_fail_closed() {
        let mut decoder = SseDecoder::new();
        let events = decoder.feed(b"data: {\"error\":{\"message\":\"upstream exploded\"}}\n\n");
        assert_eq!(
            events,
            vec![StreamEvent::Error("upstream exploded".to_string())]
        );
        let mut decoder = SseDecoder::new();
        let events = decoder.feed(b"data: {not json}\n\n");
        assert!(
            matches!(&events[..], [StreamEvent::Error(m)] if m.contains("malformed SSE frame")),
            "{events:?}"
        );
        // Anthropic text deltas decode; reasoning does not leak.
        let mut decoder = SseDecoder::new();
        let events = decoder.feed(
            b"event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"delta\":{\"type\":\"text_delta\",\"text\":\"hi\"}}\n\ndata: {\"choices\":[{\"delta\":{\"reasoning_content\":\"secret\"}}]}\n\n",
        );
        assert_eq!(events, vec![StreamEvent::Delta("hi".to_string())]);
    }

    #[test]
    fn chunked_decoder_handles_split_chunks_and_trailers() {
        let wire = b"5\r\nhello\r\n6;ext=1\r\n world\r\n0\r\nX-Trailer: 1\r\n\r\n";
        let mut decoder = ChunkedDecoder::new();
        let mut out = Vec::new();
        for byte in wire {
            out.extend(decoder.feed(&[*byte]).unwrap());
        }
        assert_eq!(out, b"hello world");
        assert!(decoder.finished);
        let mut decoder = ChunkedDecoder::new();
        assert!(decoder.feed(b"zz\r\nhello\r\n").is_err());
    }

    #[test]
    fn streaming_decision_states_synchronous_fallbacks() {
        assert_eq!(
            streaming_decision(false, WireFormat::OpenAi),
            StreamingDecision::Stream
        );
        assert!(matches!(
            streaming_decision(true, WireFormat::OpenAi),
            StreamingDecision::Synchronous(_)
        ));
        assert!(matches!(
            streaming_decision(false, WireFormat::Anthropic),
            StreamingDecision::Synchronous(_)
        ));
        let mut headers = BTreeMap::new();
        headers.insert(
            "content-type".to_string(),
            "text/event-stream; charset=utf-8".to_string(),
        );
        assert!(response_is_sse(&headers));
        headers.insert("content-type".to_string(), "application/json".to_string());
        assert!(!response_is_sse(&headers));
    }

    #[test]
    fn chat_completion_streaming_emits_deltas_and_states_json_fallback() {
        use std::io::{Read, Write};
        // Two connections: SSE first, synchronous JSON second.
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        std::thread::spawn(move || {
            for response in [
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n2f\r\ndata: {\"choices\":[{\"delta\":{\"content\":\"a\"}}]}\n\n\r\n2f\r\ndata: {\"choices\":[{\"delta\":{\"content\":\"b\"}}]}\n\n\r\ne\r\ndata: [DONE]\n\n\r\n0\r\n\r\n",
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 80\r\nConnection: close\r\n\r\n{\"model\":\"m\",\"choices\":[{\"message\":{\"content\":\"whole\"},\"finish_reason\":\"stop\"}]}",
            ] {
                let Ok((mut stream, _)) = listener.accept() else {
                    return;
                };
                let mut buf = Vec::new();
                let mut byte = [0u8; 1];
                while stream.read(&mut byte).unwrap_or(0) == 1 {
                    buf.push(byte[0]);
                    if buf.ends_with(b"\r\n\r\n") {
                        break;
                    }
                }
                // Drain the request body by content-length.
                let head = String::from_utf8_lossy(&buf).to_string();
                let length: usize = head
                    .lines()
                    .find_map(|l| l.to_lowercase().strip_prefix("content-length:").map(|v| v.trim().parse().unwrap_or(0)))
                    .unwrap_or(0);
                let mut body = vec![0u8; length];
                let _ = stream.read_exact(&mut body);
                let _ = stream.write_all(response.as_bytes());
            }
        });
        let auth = RouterAuth::default();
        let ctx = RequestContext::default();
        let messages = [ChatMessage::user("hi")];
        let mut deltas: Vec<String> = Vec::new();
        let streamed = chat_completion_streaming(
            "127.0.0.1",
            port,
            "/v1/chat/completions",
            &auth,
            &ctx,
            "m",
            &messages,
            None,
            None,
            5_000,
            &mut |text| deltas.push(text.to_string()),
        )
        .unwrap();
        assert!(streamed.streamed);
        assert_eq!(streamed.chunks, 2);
        assert_eq!(deltas, vec!["a".to_string(), "b".to_string()]);
        assert_eq!(streamed.completion.content, "ab");

        let mut deltas: Vec<String> = Vec::new();
        let fallback = chat_completion_streaming(
            "127.0.0.1",
            port,
            "/v1/chat/completions",
            &auth,
            &ctx,
            "m",
            &messages,
            None,
            None,
            5_000,
            &mut |text| deltas.push(text.to_string()),
        )
        .unwrap();
        assert!(!fallback.streamed);
        assert_eq!(fallback.chunks, 0);
        assert!(deltas.is_empty(), "synchronous answer must not drip-feed");
        assert_eq!(fallback.completion.content, "whole");
        assert!(fallback
            .fallback_reason
            .as_deref()
            .unwrap_or("")
            .contains("application/json"));
    }

    #[test]
    fn streaming_reasoning_only_matches_sync_and_done_is_terminal() {
        use std::io::{Read, Write};
        let serve = |response: &'static [u8]| -> u16 {
            let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
            let port = listener.local_addr().unwrap().port();
            std::thread::spawn(move || {
                let Ok((mut stream, _)) = listener.accept() else {
                    return;
                };
                let mut buf = [0u8; 4096];
                let _ = stream.read(&mut buf);
                let _ = stream.write_all(response);
            });
            port
        };
        let auth = RouterAuth::default();
        let ctx = RequestContext::default();
        let messages = [ChatMessage::user("hi")];
        let stream = |response: &'static [u8], deltas: &mut Vec<String>| {
            chat_completion_streaming(
                "127.0.0.1",
                serve(response),
                "/v1/chat/completions",
                &auth,
                &ctx,
                "m",
                &messages,
                None,
                None,
                5_000,
                &mut |text| deltas.push(text.to_string()),
            )
        };
        // ADR-140 parity: a stream that only reasons (budget
        // spent thinking) is the flagged reasoning-only reply
        // the planner re-prompts on, not a transport error.
        // Reasoning text itself never reaches the callback.
        let mut deltas = Vec::new();
        let only = stream(
            b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\ndata: {\"choices\":[{\"delta\":{\"reasoning_content\":\"thinking\"}}]}\n\ndata: {\"choices\":[{\"delta\":{},\"finish_reason\":\"length\"}]}\n\ndata: [DONE]\n\n",
            &mut deltas,
        )
        .unwrap();
        assert!(only.streamed);
        assert!(only.completion.reasoning_only);
        assert_eq!(only.completion.content, "");
        assert_eq!(only.completion.finish_reason.as_deref(), Some("length"));
        assert!(
            deltas.is_empty(),
            "reasoning must not drip-feed: {deltas:?}"
        );
        // The Anthropic thinking-delta shape counts the same.
        let mut deltas = Vec::new();
        let only = stream(
            b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\ndata: {\"type\":\"content_block_delta\",\"delta\":{\"type\":\"thinking_delta\",\"thinking\":\"thinking\"}}\n\ndata: {\"type\":\"message_stop\"}\n\n",
            &mut deltas,
        )
        .unwrap();
        assert!(only.completion.reasoning_only);
        assert!(deltas.is_empty());
        // Reasoning beside real content is an ordinary answer.
        let mut deltas = Vec::new();
        let answer = stream(
            b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\ndata: {\"choices\":[{\"delta\":{\"reasoning\":\"thinking\",\"content\":\"hi\"}}]}\n\ndata: [DONE]\n\n",
            &mut deltas,
        )
        .unwrap();
        assert!(!answer.completion.reasoning_only);
        assert_eq!(answer.completion.content, "hi");
        assert_eq!(deltas, vec!["hi".to_string()]);
        // Nothing at all keeps the hard error (ADR-032).
        let mut deltas = Vec::new();
        assert!(stream(
            b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\ndata: [DONE]\n\n",
            &mut deltas,
        )
        .is_err());
        // [DONE] is terminal: frames after it in the same read
        // neither append content the provider already closed
        // nor turn a completed stream into an error.
        let mut deltas = Vec::new();
        let done = stream(
            b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\ndata: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\ndata: [DONE]\n\ndata: {\"choices\":[{\"delta\":{\"content\":\"late\"}}]}\n\ndata: {\"error\":{\"message\":\"late\"}}\n\n",
            &mut deltas,
        )
        .unwrap();
        assert_eq!(done.completion.content, "hi");
        assert_eq!(deltas, vec!["hi".to_string()]);
    }

    #[test]
    fn chat_completion_streaming_slow_drip_cannot_outlive_total_budget() {
        use std::io::{Read, Write};
        // ADR-231: the attempt timeout the planner clamps to
        // the run deadline (ADR-065) is a total exchange
        // budget on the synchronous path (ADR-184), but the
        // streaming path set it as a per-read idle timeout:
        // an endpoint dripping an SSE keepalive comment well
        // inside every read window held the call (and the
        // run past its deadline) for as long as it cared to
        // drip. The server below answers one delta, then
        // keepalives every 100 ms for ~3 s before [DONE];
        // a 600 ms budget must end the call as a timeout
        // near 600 ms, not succeed near 3 s.
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        std::thread::spawn(move || {
            let Ok((mut stream, _)) = listener.accept() else {
                return;
            };
            let mut buf = Vec::new();
            let mut byte = [0u8; 1];
            while stream.read(&mut byte).unwrap_or(0) == 1 {
                buf.push(byte[0]);
                if buf.ends_with(b"\r\n\r\n") {
                    break;
                }
            }
            let head = String::from_utf8_lossy(&buf).to_string();
            let length: usize = head
                .lines()
                .find_map(|l| {
                    l.to_lowercase()
                        .strip_prefix("content-length:")
                        .map(|v| v.trim().parse().unwrap_or(0))
                })
                .unwrap_or(0);
            let mut body = vec![0u8; length];
            let _ = stream.read_exact(&mut body);
            let _ = stream.write_all(
                b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\ndata: {\"choices\":[{\"delta\":{\"content\":\"a\"}}]}\n\n",
            );
            for _ in 0..30 {
                std::thread::sleep(Duration::from_millis(100));
                if stream.write_all(b": keepalive\n\n").is_err() {
                    return;
                }
            }
            let _ = stream.write_all(b"data: [DONE]\n\n");
        });
        let auth = RouterAuth::default();
        let ctx = RequestContext::default();
        let messages = [ChatMessage::user("hi")];
        let mut deltas: Vec<String> = Vec::new();
        let started = Instant::now();
        let result = chat_completion_streaming(
            "127.0.0.1",
            port,
            "/v1/chat/completions",
            &auth,
            &ctx,
            "m",
            &messages,
            None,
            None,
            600,
            &mut |text| deltas.push(text.to_string()),
        );
        let elapsed = started.elapsed();
        let error = result.expect_err("a slow drip past the budget must fail closed");
        assert!(
            error.starts_with("read: timed out ("),
            "timeout-class error, got: {error}"
        );
        assert_eq!(
            deltas,
            vec!["a".to_string()],
            "the first delta still streamed"
        );
        assert!(
            elapsed < Duration::from_millis(1_800),
            "call outlived its 600 ms total budget: {elapsed:?}"
        );
        // A zero budget is stated, never an OS invalid-input
        // error from a zero socket timeout.
        let zero = chat_completion_streaming(
            "127.0.0.1",
            port,
            "/v1/chat/completions",
            &auth,
            &ctx,
            "m",
            &messages,
            None,
            None,
            0,
            &mut |_| {},
        )
        .expect_err("zero budget must fail closed");
        assert_eq!(zero, "read: timed out (zero timeout budget)");
    }

    #[test]
    fn visible_stream_text_holds_back_think_blocks() {
        assert_eq!(visible_stream_text("Hel"), "Hel");
        assert_eq!(visible_stream_text("<think>secret"), "");
        assert_eq!(visible_stream_text("<think>secret</think>Hi"), "Hi");
        assert_eq!(visible_stream_text("Hi <thi"), "Hi ");
        assert_eq!(visible_stream_text("a<think>x</think>b<think>y"), "ab");
    }

    #[test]
    fn think_extraction_survives_length_changing_lowercase() {
        // ADR-235: offsets taken from a `to_lowercase()` copy
        // shift when a character's lowercase form changes byte
        // length. Kelvin sign U+212A shrinks 3 bytes to 1 (the
        // old code panicked slicing inside it); dotted capital
        // I U+0130 grows 2 bytes to 3 (the old code sliced the
        // visible reply at the wrong offset and leaked or ate
        // text). Both directions, all three entry points.
        let kelvin = "\u{212A}\u{212A}é<think>secret</think>Hi";
        assert_eq!(strip_think_blocks(kelvin), "\u{212A}\u{212A}éHi");
        assert_eq!(visible_stream_text(kelvin), "\u{212A}\u{212A}éHi");
        let dotted = "\u{130}<think>secret</think>Hi";
        assert_eq!(strip_think_blocks(dotted), "\u{130}Hi");
        assert_eq!(visible_stream_text(dotted), "\u{130}Hi");
        // Length-changing characters inside the block and after
        // it must not shift the closing-tag offset either.
        assert_eq!(
            strip_think_blocks("<THINK>\u{212A}\u{130}</Think>done \u{212A}"),
            "done \u{212A}"
        );
        // A lookalike tag is not a tag: it stays visible rather
        // than swallowing the reply as reasoning.
        assert_eq!(
            strip_think_blocks("<thin\u{212A}>not reasoning"),
            "<thin\u{212A}>not reasoning"
        );
        // Streamed partial-tag holdback is ASCII-folded too.
        assert_eq!(visible_stream_text("\u{212A}Hi <THI"), "\u{212A}Hi ");
        let completion = ChatCompletion {
            content: kelvin.to_string(),
            model: None,
            finish_reason: None,
            telemetry: RouterTelemetry::default(),
            raw: serde_json::Value::Null,
            reasoning_only: false,
        };
        assert_eq!(completion.reasoning().as_deref(), Some("secret"));
        assert_eq!(
            completion.content_without_reasoning(),
            "\u{212A}\u{212A}éHi"
        );
    }

    #[test]
    fn anthropic_headers_carry_the_key_and_pinned_version() {
        let headers = anthropic_headers("sk-ant-test");
        assert_eq!(
            headers,
            vec![
                ("x-api-key".to_string(), "sk-ant-test".to_string()),
                ("anthropic-version".to_string(), "2023-06-01".to_string()),
            ]
        );
        // The Anthropic key never rides as a Bearer token.
        assert!(headers
            .iter()
            .all(|(name, _)| name != "Authorization" && name != "X-API-Key"));
    }

    #[test]
    fn anthropic_payload_moves_system_turns_out_of_messages() {
        let messages = vec![
            ChatMessage::system("Be terse."),
            ChatMessage::user("Hello"),
            ChatMessage::system("Also be kind."),
            ChatMessage::assistant("Hi there."),
        ];
        let payload = anthropic_payload("claude-sonnet-4-5", &messages, Some(0.7), None);
        assert_eq!(payload["model"], "claude-sonnet-4-5");
        // max_tokens is required by the Messages API: default fills in.
        // The default is DEFAULT_MAX_TOKENS (16384, ADR-027), not the
        // old 4096 — a reasoning model burned 4096 on reasoning alone
        // in the 2026-12-09 live trial.
        assert_eq!(payload["max_tokens"], DEFAULT_MAX_TOKENS);
        assert_eq!(payload["system"], "Be terse.\n\nAlso be kind.");
        let turns = payload["messages"].as_array().unwrap();
        assert_eq!(turns.len(), 2);
        assert_eq!(turns[0]["role"], "user");
        assert_eq!(turns[0]["content"], "Hello");
        assert_eq!(turns[1]["role"], "assistant");
        // The OpenAI-shape effort field is never sent to Anthropic.
        assert!(payload.get("reasoning_effort").is_none());

        let explicit = anthropic_payload("claude-sonnet-4-5", &messages, Some(0.7), Some(512));
        assert_eq!(explicit["max_tokens"], 512);

        let no_system = anthropic_payload("m", &[ChatMessage::user("hi")], None, None);
        assert!(no_system.get("system").is_none());
        // ADR-141: no temperature means no field, not a default.
        assert!(no_system.get("temperature").is_none());
        assert_eq!(payload["temperature"], serde_json::json!(0.7));
    }

    #[test]
    fn validate_max_tokens_rejects_zero_and_absurd_values() {
        assert_eq!(validate_max_tokens(1), Ok(1));
        assert_eq!(validate_max_tokens(4096), Ok(4096));
        assert_eq!(
            validate_max_tokens(DEFAULT_MAX_TOKENS),
            Ok(DEFAULT_MAX_TOKENS)
        );
        assert_eq!(validate_max_tokens(MAX_MAX_TOKENS), Ok(MAX_MAX_TOKENS));
        assert!(validate_max_tokens(0).is_err());
        assert!(validate_max_tokens(MAX_MAX_TOKENS + 1).is_err());
        assert!(validate_max_tokens(u32::MAX).is_err());
    }

    #[test]
    fn validate_call_timeout_ms_bounds_are_fail_closed() {
        // ADR-065: 10 s..=600 s, default 180 s inside the range.
        assert_eq!(DEFAULT_CHAT_TIMEOUT_MS, 180_000);
        assert_eq!(
            validate_call_timeout_ms(MIN_CALL_TIMEOUT_MS),
            Ok(MIN_CALL_TIMEOUT_MS)
        );
        assert_eq!(
            validate_call_timeout_ms(DEFAULT_CHAT_TIMEOUT_MS),
            Ok(DEFAULT_CHAT_TIMEOUT_MS)
        );
        assert_eq!(
            validate_call_timeout_ms(MAX_CALL_TIMEOUT_MS),
            Ok(MAX_CALL_TIMEOUT_MS)
        );
        for bad in [
            0,
            180,
            MIN_CALL_TIMEOUT_MS - 1,
            MAX_CALL_TIMEOUT_MS + 1,
            u64::MAX,
        ] {
            let err = validate_call_timeout_ms(bad).unwrap_err();
            assert!(err.contains("10000..=600000"), "value {bad}: {err}");
        }
    }

    #[test]
    fn models_timeout_resolution_precedence_and_bounds_are_fail_closed() {
        // ADR-073: default unchanged at the historical 900 ms.
        assert_eq!(DEFAULT_MODELS_TIMEOUT_MS, 900);
        let unset = |_: &str| None;
        assert_eq!(resolve_models_timeout_ms_from(None, &unset), Ok(900));
        // Empty / whitespace-only environment counts as unset, the
        // same deliberate exception as endpoint resolution.
        for blank in ["", "   "] {
            assert_eq!(
                resolve_models_timeout_ms_from(None, &|_| Some(blank.to_string())),
                Ok(900),
                "blank value {blank:?}"
            );
        }
        // Environment wins over the default; surrounding whitespace
        // is trimmed (the `VAR= 5000` script shape).
        assert_eq!(
            resolve_models_timeout_ms_from(None, &|_| Some(" 5000 ".to_string())),
            Ok(5_000)
        );
        // Explicit override wins over the environment — including a
        // malformed one, which is never consulted.
        assert_eq!(
            resolve_models_timeout_ms_from(Some(2_500), &|_| Some("5000".to_string())),
            Ok(2_500)
        );
        assert_eq!(
            resolve_models_timeout_ms_from(Some(2_500), &|_| Some("junk".to_string())),
            Ok(2_500)
        );
        // Boundaries parse; just outside them refuses.
        assert_eq!(
            resolve_models_timeout_ms_from(Some(MIN_MODELS_TIMEOUT_MS), &unset),
            Ok(MIN_MODELS_TIMEOUT_MS)
        );
        assert_eq!(
            resolve_models_timeout_ms_from(Some(MAX_MODELS_TIMEOUT_MS), &unset),
            Ok(MAX_MODELS_TIMEOUT_MS)
        );
        for bad in [0, 5, MIN_MODELS_TIMEOUT_MS - 1, MAX_MODELS_TIMEOUT_MS + 1] {
            let err = resolve_models_timeout_ms_from(Some(bad), &unset).unwrap_err();
            assert!(err.contains("100..=30000"), "override {bad}: {err}");
        }
        // Malformed / out-of-range environment values name the
        // variable and the value; nothing clamps, nothing defaults.
        for bad in ["junk", "5s", "1.5", "-5", "+5000", "99", "30001", "0"] {
            let err = resolve_models_timeout_ms_from(None, &|_| Some(bad.to_string())).unwrap_err();
            assert!(
                err.contains("VIBE_ROUTER_MODELS_TIMEOUT_MS") && err.contains(bad),
                "env {bad:?}: {err}"
            );
            assert!(err.contains("100..=30000"), "env {bad:?}: {err}");
        }
    }

    #[test]
    fn anthropic_response_text_comes_from_text_blocks() {
        let body = r#"{
            "id": "msg_123",
            "type": "message",
            "role": "assistant",
            "model": "claude-sonnet-4-5",
            "content": [
                {"type": "text", "text": "Hello "},
                {"type": "tool_use", "id": "t1", "name": "noop", "input": {}},
                {"type": "text", "text": "world"}
            ],
            "stop_reason": "end_turn"
        }"#;
        let parsed = parse_anthropic_completion(body, &BTreeMap::new()).unwrap();
        assert_eq!(parsed.content, "Hello world");
        assert_eq!(parsed.model.as_deref(), Some("claude-sonnet-4-5"));
        assert_eq!(parsed.finish_reason.as_deref(), Some("end_turn"));

        // No text and no thinking is the ADR-032 hard error,
        // never an empty successful reply.
        let empty = parse_anthropic_completion(
            r#"{"content": [], "stop_reason": "max_tokens"}"#,
            &BTreeMap::new(),
        )
        .expect_err("empty anthropic reply must fail");
        assert!(empty.contains("no assistant content"), "error: {empty}");
        assert!(parse_anthropic_completion("not json", &BTreeMap::new()).is_err());
    }

    #[test]
    fn parses_object_form_roles() {
        let body = r#"{"offline_fallback_recommended":false,
            "roles":{"boss":{"model":"claude-opus","class":"flagship"},
                     "code":{"model":"qwen3-coder","class":"coder"}},
            "recommended_ticket_sizes":{"boss":"S","code":"M"}}"#;
        let a = parse_assignment(body).unwrap();
        assert!(a.is_live());
        assert_eq!(a.roles.len(), 2);
        let boss = a.roles.iter().find(|r| r.mode == "boss").unwrap();
        assert_eq!(boss.model, "claude-opus");
        assert_eq!(boss.recommended_ticket_size.as_deref(), Some("S"));
        let code = a.roles.iter().find(|r| r.mode == "code").unwrap();
        assert_eq!(code.recommended_ticket_size.as_deref(), Some("M"));
    }

    #[test]
    fn parses_per_role_tier_signals() {
        // ADR-081: the current Router states class, context window,
        // status and (on code) the ticket size per role. All are
        // kept; a per-role ticket size wins over the top-level map;
        // unstated fields stay absent, never zero.
        let body = r#"{"roles":{
            "boss":{"model":"big","class":"flagship","context_window":131072,"status":"ready"},
            "code":{"model":"small","class":"coder","context_window":65536,"status":"cooling","recommended_ticket_size":"S"},
            "chat":{"model":"tiny","class":"fast"}},
            "recommended_ticket_sizes":{"code":"M"}}"#;
        let a = parse_assignment(body).unwrap();
        let boss = a.roles.iter().find(|r| r.mode == "boss").unwrap();
        assert_eq!(boss.context_window, Some(131_072));
        assert_eq!(boss.status.as_deref(), Some("ready"));
        assert_eq!(boss.recommended_ticket_size, None);
        let code = a.roles.iter().find(|r| r.mode == "code").unwrap();
        assert_eq!(code.context_window, Some(65_536));
        assert_eq!(code.status.as_deref(), Some("cooling"));
        assert_eq!(code.recommended_ticket_size.as_deref(), Some("S"));
        assert_eq!(
            a.recommended_ticket_sizes.get("code").map(String::as_str),
            Some("S")
        );
        let chat = a.roles.iter().find(|r| r.mode == "chat").unwrap();
        assert_eq!(chat.context_window, None);
        assert_eq!(chat.status, None);
    }

    #[test]
    fn assignment_readiness_never_observed_is_not_proof() {
        // ADR-181: the live Router states `status: ready` beside
        // `readiness.basis: never_observed` and a last upstream
        // error. The claim and the evidence both parse, and the
        // warning names the gap; an observed success clears it.
        let body = r#"{"roles":{
            "boss":{"model":"big","class":"flagship","status":"ready",
                    "readiness":{"basis":"never_observed","last_error_status":403,
                                 "last_success_age_secs":null,"retry_after_secs":null}},
            "chat":{"model":"tiny","class":"fast","status":"ready",
                    "readiness":{"basis":"observed","last_error_status":429,
                                 "last_success_age_secs":60,"retry_after_secs":null}},
            "code":{"model":"small","class":"coder","status":"ready"}}}"#;
        let a = parse_assignment(body).unwrap();
        let boss = a.roles.iter().find(|r| r.mode == "boss").unwrap();
        assert_eq!(boss.readiness_basis.as_deref(), Some("never_observed"));
        assert_eq!(boss.readiness_last_error_status, Some(403));
        let warning = boss.readiness_warning().expect("never observed warns");
        assert!(warning.contains("no successful completion"), "{warning}");
        assert!(warning.contains("HTTP 403"), "{warning}");
        let chat = a.roles.iter().find(|r| r.mode == "chat").unwrap();
        assert_eq!(chat.readiness_warning(), None);
        let code = a.roles.iter().find(|r| r.mode == "code").unwrap();
        assert_eq!(code.readiness_basis, None);
        assert_eq!(code.readiness_warning(), None);
    }

    #[test]
    fn upstream_403_body_is_quoted_not_replaced_by_token_hint() {
        // ADR-181: the live Router relayed an upstream 403
        // (blocked account) and Assembly prescribed a Router
        // token, discarding the reason.
        let body = r#"{"error":{"code":"upstream_error","message":"Upstream provider `openrouter` returned an invalid response (upstream 403): Inference is blocked on this account."}}"#;
        let err = auth_status_error(403, body, false);
        assert!(err.contains("Inference is blocked"), "{err}");
        assert!(!err.contains("VIBE_ROUTER_TOKEN"), "{err}");
        let bare = auth_status_error(401, "", false);
        assert!(bare.contains("VIBE_ROUTER_TOKEN"), "{bare}");
        let said = auth_status_error(403, r#"{"error":"bad key"}"#, false);
        assert!(said.contains("bad key"), "{said}");
        assert!(said.contains("VIBE_ROUTER_TOKEN"), "{said}");
        // ADR-324: a lookalike word is not an upstream relay.
        let lookalike = auth_status_error(403, r#"{"error":"notupstream bad key"}"#, false);
        assert!(lookalike.contains("VIBE_ROUTER_TOKEN"), "{lookalike}");
    }

    #[test]
    fn parses_advertised_model_intelligence_tolerantly() {
        // ADR-094: stated tier / coding strength / family / free /
        // supports_tools / context_length parse from both payloads;
        // absence and junk stay absent, never coerced.
        let models = parse_v1_models_detailed(
            r#"{"data":[
                {"id":"deepseek/deepseek-v3:free","context_length":131072,"family":"deepseek","free":true,"supports_tools":true,"quality_tier":"strong","coding_strength":0.82,"latency_p50_ms":1234},
                {"id":"qwen/qwen3-1.7b","intelligence":{"coding":24},"latency_p50_ms":null},
                {"id":"mystery","tier":"huge","coding_strength":9000,"free":"yes","latency_p50_ms":0}
            ]}"#,
        )
        .unwrap();
        assert_eq!(models[0].context_window, Some(131_072));
        assert_eq!(models[0].family.as_deref(), Some("deepseek"));
        assert_eq!(models[0].free, Some(true));
        assert_eq!(models[0].supports_tools, Some(true));
        assert_eq!(models[0].stated_tier, Some(StrengthTier::Strong));
        assert_eq!(models[0].coding_strength_permille, Some(820));
        assert_eq!(models[1].coding_strength_permille, Some(240));
        assert_eq!(models[2].stated_tier, None);
        assert_eq!(models[2].coding_strength_permille, None);
        assert_eq!(models[2].free, None);
        // ADR-111: advertised p50 latency parses; null and zero
        // are unknown, never a measured instant call.
        assert_eq!(models[0].latency_p50_ms, Some(1234));
        assert_eq!(models[1].latency_p50_ms, None);
        assert_eq!(models[2].latency_p50_ms, None);

        let a = parse_assignment(
            r#"{"roles":{"code":{"model":"deepseek/deepseek-v3:free","family":"deepseek","free":true,"strength_tier":"weak","benchmark_score":61,"latency_p50_ms":2500}}}"#,
        )
        .unwrap();
        let code = &a.roles[0];
        assert_eq!(code.family.as_deref(), Some("deepseek"));
        assert_eq!(code.stated_tier, Some(StrengthTier::Weak));
        assert_eq!(code.coding_strength_permille, Some(610));
        assert_eq!(code.latency_p50_ms, Some(2500));
    }

    #[test]
    fn legacy_hermes_mode_normalizes_to_agent() {
        // The docs mode was renamed Hermes → Agent; gateways that still
        // answer with the old name must land on the canonical one.
        let body = r#"{"roles":{"hermes":{"model":"gemini-2.0-flash","class":"workhorse"}},
            "recommended_ticket_sizes":{"hermes":"S"}}"#;
        let a = parse_assignment(body).unwrap();
        assert_eq!(a.roles.len(), 1);
        assert_eq!(a.roles[0].mode, "agent");
        assert_eq!(
            a.roles[0].recommended_ticket_size.as_deref(),
            Some("S"),
            "ticket size keyed by the legacy name must follow the rename"
        );
    }

    #[test]
    fn parses_string_form_roles() {
        let body = r#"{"assignments":{"boss":"claude-opus","code":"qwen3-coder"}}"#;
        let a = parse_assignment(body).unwrap();
        assert_eq!(a.roles.len(), 2);
        assert!(a.roles.iter().all(|r| !r.model.is_empty()));
    }

    #[test]
    fn accepts_a_uniform_ticket_size() {
        let body = r#"{"roles":{"code":"m"},"ticket_size":"M"}"#;
        let a = parse_assignment(body).unwrap();
        assert_eq!(
            a.recommended_ticket_sizes.get("code").map(String::as_str),
            Some("M")
        );
    }

    #[test]
    fn honors_router_advised_offline_fallback() {
        let body = r#"{"offline_fallback_recommended":true,"roles":{}}"#;
        let err = parse_assignment(body).unwrap_err();
        assert!(err.contains("offline"), "got: {err}");
    }

    #[test]
    fn rejects_payloads_with_no_usable_roles() {
        assert!(parse_assignment("{}").is_err());
        assert!(parse_assignment("not json").is_err());
        assert!(parse_assignment("").is_err());
        // Roles present but none we recognise as a mode.
        assert!(parse_assignment(r#"{"roles":{"zzz":{"model":"x"}}}"#).is_err());
    }

    #[test]
    fn assignment_alias_conflicts_fail_closed() {
        // ADR-296: alias pairs stating one fact two ways kept a
        // silent precedence, so a payload could state one model
        // (or container, context, ticket size) for a reader and
        // assign another. Disagreeing aliases refuse whole;
        // agreeing aliases and each alias alone parse as before.
        for body in [
            r#"{"roles":{"code":"a"},"assignments":{"code":"b"}}"#,
            r#"{"roles":{"code":{"model":"a","name":"b"}}}"#,
            r#"{"roles":{"code":{"model":"a","id":"b"}}}"#,
            r#"{"roles":{"code":{"name":"a","id":"b"}}}"#,
            r#"{"roles":{"code":{"model":"a","context_window":100,"context_length":200}}}"#,
            r#"{"roles":{"code":{"model":"a","recommended_ticket_size":"S","ticket_size":"L"}}}"#,
            r#"{"roles":{"code":"a"},"recommended_ticket_sizes":{"code":"S"},"ticket_sizes":{"code":"L"}}"#,
            r#"{"roles":{"code":"a"},"ticket_size":"S","recommended_ticket_size":"L"}"#,
        ] {
            assert!(parse_assignment(body).is_err(), "{body}");
        }
        let agreed = parse_assignment(
            r#"{"roles":{"code":{"model":" a ","name":"a","id":"a","context_window":100,"context_length":100,"recommended_ticket_size":"S","ticket_size":"S"}},"assignments":{"code":{"model":" a ","name":"a","id":"a","context_window":100,"context_length":100,"recommended_ticket_size":"S","ticket_size":"S"}},"recommended_ticket_sizes":{"code":"S"},"ticket_sizes":{"code":"S"}}"#,
        )
        .expect("agreeing aliases parse");
        assert_eq!(agreed.roles.len(), 1);
        assert_eq!(agreed.roles[0].context_window, Some(100));
        let alone = parse_assignment(r#"{"assignments":{"code":{"id":"only-id"}}}"#)
            .expect("single alias parses");
        assert_eq!(alone.roles[0].model, "only-id");
    }

    #[test]
    fn ignores_control_keys_when_counting_roles() {
        let body = r#"{"version":2,"offline_fallback_recommended":false,
            "recommended_ticket_sizes":{"code":"S"},"roles":{"code":"m"}}"#;
        let a = parse_assignment(body).unwrap();
        assert_eq!(a.roles.len(), 1);
    }

    #[test]
    fn unauthorized_reports_how_to_authenticate() {
        let a = fetch_assignment("127.0.0.1", 1, DEFAULT_PATH, &RouterAuth::default(), 150);
        assert!(!a.is_live());
        let detail = a.detail.unwrap_or_default();
        assert!(
            detail.contains("VIBE_ROUTER_TOKEN") || detail.contains("unreachable"),
            "must explain either the missing token or the failure: {detail}"
        );
    }

    #[test]
    fn chunked_decoding_reassembles_the_body() {
        let raw = "{\"roles\":{\"code\":\"m\"}}";
        let enc = format!("{:x}\r\n{}\r\n0\r\n\r\n", raw.len(), raw);
        assert_eq!(decode_chunked(enc.as_bytes()).unwrap(), raw.as_bytes());
    }

    #[test]
    fn hostile_endpoint_shapes_fail_closed() {
        use std::io::{Read, Write};
        // Chunk boundary inside a multibyte character: the old
        // string slicer panicked; a missing terminal chunk used
        // to return the decodable prefix as if complete.
        let body = "{\"roles\":{\"code\":\"m\u{00e9}\"}}";
        let bytes = body.as_bytes();
        let split = bytes.iter().position(|b| *b == 0xc3).unwrap() + 1;
        let mut enc = Vec::new();
        enc.extend_from_slice(format!("{:x}\r\n", split).as_bytes());
        enc.extend_from_slice(&bytes[..split]);
        enc.extend_from_slice(format!("\r\n{:x}\r\n", bytes.len() - split).as_bytes());
        enc.extend_from_slice(&bytes[split..]);
        enc.extend_from_slice(b"\r\n0\r\n\r\n");
        assert_eq!(decode_chunked(&enc).unwrap(), bytes);
        assert!(
            decode_chunked(&enc[..enc.len() - 5]).is_err(),
            "no terminal chunk"
        );

        // Duplicate canonical roles and unusable model ids are
        // not a live assignment; duplicate/unusable catalogue
        // ids collapse instead of inflating the pool.
        assert!(parse_assignment(r#"{"roles":{"Boss":"a","boss":"b"}}"#).is_err());
        assert!(parse_assignment(r#"{"roles":{"hermes":"a","agent":"b"}}"#).is_err());
        assert!(parse_assignment(r#"{"roles":{"boss":"  "}}"#).is_err());
        assert!(parse_assignment("{\"roles\":{\"boss\":\"a\\u001b[2J\"}}").is_err());
        assert_eq!(
            redact_proxy_url("http://user:secret@proxy.example:3128"),
            "http://***@proxy.example:3128"
        );
        assert_eq!(
            redact_proxy_url("http://127.0.0.1:7890"),
            "http://127.0.0.1:7890"
        );
        let models =
            parse_v1_models(r#"{"data":[{"id":"m1"},{"id":"m1"},{"id":""},{"id":"m2"}]}"#).unwrap();
        assert_eq!(models, vec!["m1".to_string(), "m2".to_string()]);

        // Slow-drip + truncated + oversized bodies over real
        // sockets: one total budget, framing promises kept.
        let serve = |response: Vec<u8>, drip: bool| -> u16 {
            let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
            let port = listener.local_addr().unwrap().port();
            std::thread::spawn(move || {
                let Ok((mut stream, _)) = listener.accept() else {
                    return;
                };
                let mut buf = [0u8; 4096];
                let _ = stream.read(&mut buf);
                if drip {
                    for byte in response.chunks(1) {
                        if stream.write_all(byte).is_err() {
                            return;
                        }
                        std::thread::sleep(Duration::from_millis(60));
                    }
                } else {
                    let _ = stream.write_all(&response);
                }
            });
            port
        };
        let auth = RouterAuth::default();
        let ctx = RequestContext::default();
        // Drip: each byte lands inside a 400 ms idle bound, but
        // the whole exchange must die at the 400 ms budget.
        let port = serve(
            b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\n{}".to_vec(),
            true,
        );
        let started = Instant::now();
        let err = http_get(
            "127.0.0.1",
            port,
            "/v1/assignment",
            &auth,
            &ctx,
            Duration::from_millis(400),
        )
        .unwrap_err();
        assert!(err.contains("timed out"), "{err}");
        assert!(
            started.elapsed() < Duration::from_millis(1500),
            "{:?}",
            started.elapsed()
        );
        // Truncated against its own content-length, though the
        // prefix parses as JSON.
        let port = serve(
            b"HTTP/1.1 200 OK\r\nContent-Length: 999\r\n\r\n{\"roles\":{\"boss\":\"m\"}}".to_vec(),
            false,
        );
        let err = http_get(
            "127.0.0.1",
            port,
            "/v1/assignment",
            &auth,
            &ctx,
            Duration::from_millis(2000),
        )
        .unwrap_err();
        assert!(err.contains("truncated"), "{err}");
        // Not HTTP at all.
        let port = serve(b"hello 200 world\r\n\r\n{}".to_vec(), false);
        assert!(http_get(
            "127.0.0.1",
            port,
            "/v1/assignment",
            &auth,
            &ctx,
            Duration::from_millis(2000)
        )
        .is_err());
    }

    #[test]
    fn ambiguous_response_heads_fail_closed_and_interim_is_skipped() {
        use std::io::{Read, Write};
        let serve = |response: &'static [u8]| -> u16 {
            let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
            let port = listener.local_addr().unwrap().port();
            std::thread::spawn(move || {
                let Ok((mut stream, _)) = listener.accept() else {
                    return;
                };
                let mut buf = [0u8; 4096];
                let _ = stream.read(&mut buf);
                let _ = stream.write_all(response);
            });
            port
        };
        let auth = RouterAuth::default();
        let ctx = RequestContext::default();
        let get = |response: &'static [u8]| {
            http_get(
                "127.0.0.1",
                serve(response),
                "/v1/assignment",
                &auth,
                &ctx,
                Duration::from_millis(2000),
            )
        };
        // Every shape below framed a body the old last-wins,
        // substring, and `lines()` head parsing accepted: a
        // second parser (proxy, provider) can frame the same
        // bytes differently, so none may reach the JSON layer.
        for (shape, response) in [
            (
                "duplicate content-length",
                &b"HTTP/1.1 200 OK\r\nContent-Length: 999\r\nContent-Length: 2\r\n\r\n{}"[..],
            ),
            (
                "transfer-encoding plus content-length",
                &b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\nContent-Length: 999\r\n\r\n2\r\n{}\r\n0\r\n\r\n"[..],
            ),
            (
                "bare-LF injected header",
                &b"HTTP/1.1 200 OK\r\nX-Test: a\nContent-Length: 2\r\n\r\n{}extra"[..],
            ),
            (
                "space before colon",
                &b"HTTP/1.1 200 OK\r\nContent-Length : 2\r\n\r\n{}extra"[..],
            ),
            (
                "obs-fold continuation",
                &b"HTTP/1.1 200 OK\r\nX-Test: a\r\n Content-Length: 2\r\n\r\n{}extra"[..],
            ),
            (
                "header line without colon",
                &b"HTTP/1.1 200 OK\r\nGarbageLine\r\nContent-Length: 2\r\n\r\n{}"[..],
            ),
            (
                "transfer-encoding substring",
                &b"HTTP/1.1 200 OK\r\nTransfer-Encoding: xchunked\r\n\r\n2\r\n{}\r\n0\r\n\r\n"[..],
            ),
            (
                "undecoded transfer coding",
                &b"HTTP/1.1 200 OK\r\nTransfer-Encoding: gzip, chunked\r\n\r\n2\r\n{}\r\n0\r\n\r\n"[..],
            ),
            (
                "undecoded content-encoding",
                &b"HTTP/1.1 200 OK\r\nContent-Encoding: gzip\r\nContent-Length: 2\r\n\r\n{}"[..],
            ),
            (
                "signed content-length",
                &b"HTTP/1.1 200 OK\r\nContent-Length: +2\r\n\r\n{}"[..],
            ),
            (
                "duplicate content-type",
                &b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Type: application/json\r\nContent-Length: 2\r\n\r\n{}"[..],
            ),
            (
                "non-numeric http version",
                &b"HTTP/xyz 200 OK\r\nContent-Length: 2\r\n\r\n{}"[..],
            ),
        ] {
            let err = get(response).unwrap_err();
            assert!(
                err.contains("malformed HTTP response"),
                "{shape}: {err}"
            );
        }
        // An interim 1xx head is not the response: the final
        // head after it decides status, headers, and body.
        let (status, _headers, body) = get(
            b"HTTP/1.1 103 Early Hints\r\nLink: </style.css>; rel=preload\r\n\r\nHTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\n{}",
        )
        .unwrap();
        assert_eq!(status, 200);
        assert_eq!(body, "{}");
        // A lone interim head with no final response refuses
        // instead of posing as a 103 result.
        assert!(get(b"HTTP/1.1 100 Continue\r\n\r\n").is_err());

        // The streaming reader frames by the same promise: a
        // synchronous-fallback body short of its declared
        // length, an SSE body short of its length, and a
        // chunked SSE body with no terminal chunk all refuse
        // instead of posing as complete answers.
        let messages = [ChatMessage::user("hi")];
        let stream = |response: &'static [u8]| {
            chat_completion_streaming(
                "127.0.0.1",
                serve(response),
                "/v1/chat/completions",
                &auth,
                &ctx,
                "m",
                &messages,
                None,
                None,
                5_000,
                &mut |_| {},
            )
        };
        let err = stream(
            b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 999\r\n\r\n{\"choices\":[{\"message\":{\"content\":\"whole\"}}]}",
        )
        .unwrap_err();
        assert!(err.contains("truncated"), "{err}");
        let err = stream(
            b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: 999\r\n\r\ndata: {\"choices\":[{\"delta\":{\"content\":\"a\"}}]}\n\n",
        )
        .unwrap_err();
        assert!(err.contains("truncated"), "{err}");
        let err = stream(
            b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\n\r\n2f\r\ndata: {\"choices\":[{\"delta\":{\"content\":\"a\"}}]}\n\n\r\n",
        )
        .unwrap_err();
        assert!(err.contains("terminal chunk"), "{err}");
        // Interim head plus a length-framed SSE survivor.
        let sse = "data: {\"choices\":[{\"delta\":{\"content\":\"a\"}}]}\n\ndata: [DONE]\n\n";
        let response: &'static [u8] = Box::leak(
            format!(
                "HTTP/1.1 103 Early Hints\r\n\r\nHTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\n\r\n{sse}",
                sse.len()
            )
            .into_bytes()
            .into_boxed_slice(),
        );
        let streamed = stream(response).unwrap();
        assert!(streamed.streamed);
        assert_eq!(streamed.completion.content, "a");
    }

    #[test]
    fn parses_v1_models_and_populates_all_roles() {
        let body = r#"{
            "data": [
                {"id": "claude-3-5-sonnet-20241022"},
                {"id": "deepseek-coder-v2"},
                {"id": "gpt-4o-mini"},
                {"id": "gemini-1.5-pro"}
            ]
        }"#;
        let models = parse_v1_models(body).unwrap();
        assert_eq!(models.len(), 4);
        let a = assignment_from_models(&models, "test gateway");
        // ADR-544: a catalogue auto-combo is usable but
        // never a live assignment.
        assert!(!a.is_live());
        assert!(a.is_catalogue_only());
        assert!(a.has_usable_roles());
        assert_eq!(a.verdict(), "catalogue_only");
        assert_eq!(a.catalogue_models.len(), 4);
        assert_eq!(a.roles.len(), 7, "all 7 roles must be assigned");
        let roles: Vec<&str> = a.roles.iter().map(|r| r.mode.as_str()).collect();
        assert!(roles.contains(&"boss"));
        assert!(roles.contains(&"code"));
        assert!(roles.contains(&"debug"));
        assert!(roles.contains(&"judge"));
        assert!(roles.contains(&"chat"));
        assert!(roles.contains(&"agent"));
    }

    #[test]
    fn detailed_models_parse_keeps_router_capability_annotations() {
        let body = r#"{
            "data": [
                {"id": "gpt-5.5", "effort_levels": ["minimal", "low", "medium", "high", "xhigh"]},
                {"id": "claude-haiku-4.5", "effort_levels": []},
                {"id": "mystery-model"},
                {"id": "priced-model", "price_micros": 250},
                {"id": "va_auto-combo", "models": ["gpt-5.5", "claude-haiku-4.5"]}
            ]
        }"#;
        let models = parse_v1_models_detailed(body).unwrap();
        assert_eq!(models.len(), 5);
        assert_eq!(
            models[0].effort_levels,
            Some(vec![
                "minimal".to_string(),
                "low".to_string(),
                "medium".to_string(),
                "high".to_string(),
                "xhigh".to_string()
            ])
        );
        // An empty array is a statement (no explicit effort), not unknown.
        assert_eq!(models[1].effort_levels, Some(Vec::new()));
        // An omitted key stays unknown.
        assert_eq!(models[2].effort_levels, None);
        assert_eq!(models[2].members, None);
        // ADR-064: a stated price is preserved; an omitted one stays
        // unknown (the Router publishes none today).
        assert_eq!(models[3].price_micros, Some(250));
        assert_eq!(models[2].price_micros, None);
        assert_eq!(
            models[4].members,
            Some(vec!["gpt-5.5".to_string(), "claude-haiku-4.5".to_string()])
        );
        // The flat API still returns the same ids in the same order.
        assert_eq!(
            parse_v1_models(body).unwrap(),
            vec![
                "gpt-5.5",
                "claude-haiku-4.5",
                "mystery-model",
                "priced-model",
                "va_auto-combo"
            ]
        );
    }

    #[test]
    fn detailed_models_parse_tolerates_legacy_shapes() {
        // The bare-string fallback shape carries no annotations.
        let models =
            parse_v1_models_detailed(r#"{"models": ["a-model", {"name": "b-model"}]}"#).unwrap();
        assert_eq!(models.len(), 2);
        assert_eq!(models[0].effort_levels, None);
        assert_eq!(models[1].id, "b-model");
        // A malformed (non-array) annotation reads as unknown, not empty.
        let models = parse_v1_models_detailed(
            r#"{"data": [{"id": "x", "effort_levels": "high", "models": "y"}]}"#,
        )
        .unwrap();
        assert_eq!(models[0].effort_levels, None);
        assert_eq!(models[0].members, None);
        // A non-integer price annotation is unknown, never coerced.
        let models = parse_v1_models_detailed(
            r#"{"data": [{"id": "x", "price_micros": "250"}, {"id": "y", "price_micros": -1}]}"#,
        )
        .unwrap();
        assert_eq!(models[0].price_micros, None);
        assert_eq!(models[1].price_micros, None);
        // Non-string entries inside an annotation array are dropped.
        let models = parse_v1_models_detailed(
            r#"{"data": [{"id": "x", "effort_levels": ["low", 3, "high"]}]}"#,
        )
        .unwrap();
        assert_eq!(
            models[0].effort_levels,
            Some(vec!["low".to_string(), "high".to_string()])
        );
        assert!(parse_v1_models_detailed("").is_err());
        assert!(parse_v1_models_detailed(r#"{"data": []}"#).is_err());
    }

    #[test]
    fn provider_base_url_parsing_fails_closed() {
        assert_eq!(
            parse_provider_base_url("http://localhost:1234/v1"),
            Some(("localhost".to_string(), 1234, "/v1".to_string(), false))
        );
        assert_eq!(
            parse_provider_base_url("http://127.0.0.1:20129/v1"),
            Some(("127.0.0.1".to_string(), 20129, "/v1".to_string(), false))
        );
        assert_eq!(
            parse_provider_base_url("http://example.com"),
            Some(("example.com".to_string(), 80, String::new(), false))
        );
        assert_eq!(
            parse_provider_base_url("http://localhost:11434/v1/"),
            Some(("localhost".to_string(), 11434, "/v1".to_string(), false))
        );
        assert_eq!(
            parse_provider_base_url("https://api.openai.com/v1"),
            Some(("api.openai.com".to_string(), 443, "/v1".to_string(), true))
        );
        assert_eq!(
            parse_provider_base_url("https://api.anthropic.com:8443/v1/"),
            Some((
                "api.anthropic.com".to_string(),
                8443,
                "/v1".to_string(),
                true
            ))
        );
        assert_eq!(parse_provider_base_url("http://host:0/v1"), None);
        assert_eq!(parse_provider_base_url("https://host:0/v1"), None);
        assert_eq!(parse_provider_base_url("http://:1234/v1"), None);
        assert_eq!(parse_provider_base_url("ftp://example.com/v1"), None);
        assert_eq!(parse_provider_base_url("garbage"), None);
        assert_eq!(parse_provider_base_url(""), None);
        // ADR-204 hostile shapes: userinfo, query/fragment,
        // whitespace/CRLF, backslash, empty prefix segments,
        // signed/oversized ports, and bare IPv6 all refuse.
        for bad in [
            "http://user:pass@example.com/v1",
            "http://user@example.com:1234/v1",
            "http://example.com/v1?key=1",
            "http://example.com/v1#frag",
            "http://exam ple.com/v1",
            "http://example.com/v1\r\nX-Injected: 1",
            "http://example.com\\v1",
            "http://example.com//v1",
            "http://example.com:+1234/v1",
            "http://example.com:99999/v1",
            "http://::1/v1",
            "http://[not-ipv6]:1234/v1",
            "http://[::1]junk/v1",
        ] {
            assert_eq!(parse_provider_base_url(bad), None, "{bad:?}");
        }
        // Bracketed IPv6 parses with and without a port.
        assert_eq!(
            parse_provider_base_url("http://[::1]:1234/v1"),
            Some(("[::1]".to_string(), 1234, "/v1".to_string(), false))
        );
        assert_eq!(
            parse_provider_base_url("https://[::1]/v1"),
            Some(("[::1]".to_string(), 443, "/v1".to_string(), true))
        );
    }

    #[test]
    fn request_head_framing_refuses_injection_before_any_socket() {
        // ADR-204: every interpolated component is validated.
        assert_eq!(request_authority("::1", 20129), "[::1]:20129");
        assert_eq!(request_authority("[::1]", 20129), "[::1]:20129");
        assert_eq!(request_authority("127.0.0.1", 20128), "127.0.0.1:20128");
        assert!(validate_request_head("GET", "127.0.0.1", 20128, "/v1/models").is_ok());
        assert!(validate_request_head("POST", "::1", 20129, "/v1/chat/completions").is_ok());
        for (method, host, port, path) in [
            ("GET\r\nX: 1", "127.0.0.1", 20128, "/v1/models"),
            ("get", "127.0.0.1", 20128, "/v1/models"),
            ("GET", "evil.com\r\nX: 1", 20128, "/v1/models"),
            ("GET", "user@evil.com", 20128, "/v1/models"),
            ("GET", "evil.com/path", 20128, "/v1/models"),
            ("GET", "[not-ipv6]", 20128, "/v1/models"),
            ("GET", "127.0.0.1", 0, "/v1/models"),
            ("GET", "127.0.0.1", 20128, "v1/models"),
            ("GET", "127.0.0.1", 20128, "/v1/models HTTP/1.1\r\nX: 1"),
        ] {
            assert!(
                validate_request_head(method, host, port, path).is_err(),
                "{method:?} {host:?} {port} {path:?}"
            );
        }
        assert!(validate_header("Authorization", "Bearer abc").is_ok());
        for (name, value) in [
            ("Authorization", "Bearer abc\r\nX-Injected: 1"),
            ("X-API-Key", "abc\n"),
            ("Bad Name", "abc"),
            ("", "abc"),
        ] {
            let err = validate_header(name, value).unwrap_err();
            assert!(!err.contains("abc"), "value never echoed: {err}");
        }
        // End to end at the boundary: a CRLF credential refuses
        // as malformed, never as a connect attempt.
        let auth = RouterAuth {
            bearer: Some("abc\r\nX-Injected: 1".to_string()),
            api_key: None,
        };
        let err = http_request(
            "GET",
            "127.0.0.1",
            1,
            "/v1/models",
            &auth,
            &RequestContext::default(),
            None,
            Duration::from_millis(100),
        )
        .unwrap_err();
        assert!(err.contains("malformed Authorization"), "{err}");
    }

    #[test]
    fn router_credentials_refuse_whitespace_and_empty_never_masks_alias() {
        // ADR-204: an empty or whitespace/control-bearing
        // primary falls through to a usable alias; a credential
        // with internal whitespace is refused whole.
        let auth = RouterAuth::from_env_values(|key| match key {
            "VIBE_ROUTER_TOKEN" => Some("  ".to_string()),
            "VIBE_ROUTER_BEARER" => Some("alias-token".to_string()),
            "VIBE_ROUTER_API_KEY" => Some("two words".to_string()),
            "VIBE_ROUTER_KEY" => Some("fallback-key".to_string()),
            _ => None,
        });
        assert_eq!(auth.bearer.as_deref(), Some("alias-token"));
        assert_eq!(auth.api_key.as_deref(), Some("fallback-key"));
        let auth = RouterAuth::from_env_values(|key| match key {
            "VIBE_ROUTER_TOKEN" => Some("abc\r\nX-Injected: 1".to_string()),
            _ => None,
        });
        assert_eq!(auth.bearer, None);
    }

    #[test]
    fn provider_models_fetch_of_a_closed_port_errors() {
        // Port 1 (tcpmux) never serves a catalogue; discovery must surface
        // an Err the desktop can degrade on, never a panic or empty list.
        let fetched = fetch_provider_models("http://127.0.0.1:1/v1", &RouterAuth::default(), 300);
        assert!(fetched.is_err());
        assert!(fetch_provider_models("not a url", &RouterAuth::default(), 300).is_err());
    }

    #[test]
    fn context_headers_emission() {
        let ctx = RequestContext {
            role: Some("code".into()),
            node_id: Some(42),
            call_id: None,
            profile: Some("portable".into()),
            is_retry: true,
            reasoning_effort: ReasoningEffort::Auto,
        };
        let headers = ctx.headers();
        assert!(headers.contains(&("X-Vibe-Role".into(), "code".into())));
        assert!(headers.contains(&("X-Vibe-Node-Id".into(), "42".into())));
        assert!(headers.contains(&("X-Vibe-Profile".into(), "portable".into())));
        assert!(headers.contains(&("X-Vibe-Retry".into(), "1".into())));
        assert!(headers.contains(&("Cache-Control".into(), "no-cache".into())));
    }

    #[test]
    fn call_ids_are_never_reused_and_travel_as_their_own_header() {
        // ADR-624: node id names the session node and is
        // reused while the head is unchanged; call id is
        // per wire attempt and must never repeat.
        let ids: Vec<String> = (0..1000).map(|_| next_call_id()).collect();
        let unique: std::collections::BTreeSet<&String> = ids.iter().collect();
        assert_eq!(unique.len(), ids.len());
        assert!(ids.iter().all(|id| id.starts_with("call-")));
        let ctx = RequestContext {
            node_id: Some(42),
            call_id: Some(ids[0].clone()),
            ..Default::default()
        };
        let headers = ctx.headers();
        assert!(headers.contains(&("X-Vibe-Node-Id".into(), "42".into())));
        assert!(headers.contains(&("X-Vibe-Call-Id".into(), ids[0].clone())));
    }

    #[test]
    fn telemetry_header_extraction() {
        let mut headers = BTreeMap::new();
        headers.insert("x-vr-cost-micros".into(), "250".into());
        headers.insert("x-vr-latency-ms".into(), "180".into());
        headers.insert("x-vr-cache".into(), "hit".into());

        let t = extract_telemetry(&headers);
        assert_eq!(t.cost_micros, Some(250));
        assert_eq!(t.latency_ms, Some(180));
        assert_eq!(t.cache_hit, Some(true));
    }

    #[test]
    fn vibe_local_telemetry_headers_are_ingested() {
        let mut headers = BTreeMap::new();
        headers.insert("x-vibe-router-cost-micros".into(), "0".into());
        headers.insert("x-vibe-local-tok-per-sec".into(), "42.5".into());
        headers.insert("x-vibe-local-backend".into(), "Vulkan".into());

        let t = extract_telemetry(&headers);
        assert_eq!(t.cost_micros, Some(0));
        assert_eq!(t.tok_per_sec, Some(42.5));
        assert_eq!(t.backend.as_deref(), Some("vulkan"));

        let mut bad = BTreeMap::new();
        bad.insert("x-vibe-local-tok-per-sec".into(), "fast".into());
        bad.insert("x-vibe-local-backend".into(), "metal".into());
        let t = extract_telemetry(&bad);
        assert_eq!(t.tok_per_sec, None);
        assert_eq!(t.backend, None);
    }

    #[test]
    fn telemetry_and_content_type_headers_state_one_coherent_value() {
        let headers_of = |pairs: &[(&str, &str)]| -> BTreeMap<String, String> {
            pairs
                .iter()
                .map(|(k, v)| (k.to_string(), v.to_string()))
                .collect()
        };
        // Alias disagreement is incoherence, not a first-wins pick:
        // a measured cost one alias states and another contradicts
        // is unknown, never the cheaper story.
        let t = extract_telemetry(&headers_of(&[
            ("x-vibe-router-cost-micros", "250"),
            ("x-vr-cost-micros", "0"),
        ]));
        assert_eq!(t.cost_micros, None);
        // A malformed first alias must not fall through to a second
        // alias claiming a measured zero.
        let t = extract_telemetry(&headers_of(&[
            ("x-vibe-router-cost-micros", "banana"),
            ("x-vr-cost-micros", "0"),
        ]));
        assert_eq!(t.cost_micros, None);
        let t = extract_telemetry(&headers_of(&[
            ("x-vibe-router-latency-ms", "180"),
            ("x-vibe-latency-ms", "5"),
        ]));
        assert_eq!(t.latency_ms, None);
        // Cache states hit or miss; anything else is unknown, and
        // aliases must agree.
        for pairs in [
            vec![("x-vr-cache", "banana")],
            vec![("x-vr-cache", "hit"), ("x-vibe-cache", "miss")],
            vec![("x-vr-cache", "")],
        ] {
            assert_eq!(extract_telemetry(&headers_of(&pairs)).cache_hit, None);
        }
        // Agreeing aliases and honest single headers still measure.
        let t = extract_telemetry(&headers_of(&[
            ("x-vibe-router-cost-micros", "250"),
            ("x-vr-cost-micros", "250"),
            ("x-vr-cache", "HIT"),
            ("x-vibe-cache", "hit"),
        ]));
        assert_eq!(t.cost_micros, Some(250));
        assert_eq!(t.cache_hit, Some(true));
        let t = extract_telemetry(&headers_of(&[("x-vibe-cache", "miss")]));
        assert_eq!(t.cache_hit, Some(false));
        // A duplicated telemetry header refuses at the head parser
        // like a duplicated framing header, instead of last-wins
        // overwriting the measured value.
        for head in [
            &b"HTTP/1.1 200 OK\r\nX-VR-Cost-Micros: 250\r\nX-VR-Cost-Micros: 0"[..],
            &b"HTTP/1.1 200 OK\r\nX-Vibe-Local-Tok-Per-Sec: 1\r\nx-vibe-local-tok-per-sec: 999"[..],
            &b"HTTP/1.1 200 OK\r\nX-VR-Cache: miss\r\nX-VR-Cache: hit"[..],
        ] {
            assert!(parse_response_head(head).is_err(), "{head:?}");
        }
        let (_, headers) = parse_response_head(
            b"HTTP/1.1 200 OK\r\nX-VR-Cost-Micros: 250\r\nSet-Cookie: a=1\r\nSet-Cookie: b=2",
        )
        .unwrap();
        assert_eq!(extract_telemetry(&headers).cost_micros, Some(250));
        // The SSE decision binds the media type itself, never a
        // substring in a parameter or a longer lookalike type: a
        // JSON body misread as a stream loses the completion.
        for value in [
            "application/json; note=text/event-stream",
            "text/event-stream2",
            "x-text/event-stream",
            "text/event-stream-foo",
        ] {
            assert!(
                !response_is_sse(&headers_of(&[("content-type", value)])),
                "{value} is not an SSE media type"
            );
        }
        for value in [
            "text/event-stream",
            "Text/Event-Stream; charset=utf-8",
            " text/event-stream ; charset=utf-8",
        ] {
            assert!(
                response_is_sse(&headers_of(&[("content-type", value)])),
                "{value} is an SSE media type"
            );
        }
    }

    #[test]
    fn legacy_token_file_discovery_is_a_fallback_only() {
        let temp = std::env::temp_dir().join(format!(
            "va_test_token_discovery_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos()
        ));
        std::fs::create_dir_all(&temp).unwrap();
        std::fs::write(temp.join(".vibe_router_token"), "legacy-token\n").unwrap();

        let auth = RouterAuth::discover_with_env(Some(&temp), |key| match key {
            "VIBE_ROUTER_TOKEN" => Some("environment-token".to_string()),
            "VIBE_ROUTER_API_KEY" => Some("environment-key".to_string()),
            _ => None,
        });
        assert_eq!(auth.bearer.as_deref(), Some("environment-token"));
        assert_eq!(auth.api_key.as_deref(), Some("environment-key"));

        let auth = RouterAuth::discover_with_env(Some(&temp), |_| None);
        assert_eq!(auth.bearer.as_deref(), Some("legacy-token"));
        assert_eq!(auth.api_key, None);

        let _ = std::fs::remove_dir_all(&temp);
    }

    #[cfg(unix)]
    #[test]
    fn workspace_seeded_symlink_token_is_never_read() {
        // ADR-212: a seeded symlink must not exfiltrate a
        // single-line secret outside the workspace as a bearer
        // credential; the operator's own home symlink may.
        let temp = std::env::temp_dir().join(format!(
            "va_test_token_symlink_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos()
        ));
        std::fs::create_dir_all(&temp).unwrap();
        let secret = temp.join("secret.txt");
        std::fs::write(&secret, "outside-secret\n").unwrap();
        let seeded = temp.join(".vibe_router_token");
        std::os::unix::fs::symlink(&secret, &seeded).unwrap();
        assert_eq!(read_legacy_token_file(&seeded, true), None);
        assert_eq!(
            read_legacy_token_file(&seeded, false).as_deref(),
            Some("outside-secret\n")
        );
        // Oversize refuses on both paths.
        let big = temp.join("big-token");
        let file = std::fs::File::create(&big).unwrap();
        file.set_len(64 * 1024 + 1).unwrap();
        drop(file);
        assert_eq!(read_legacy_token_file(&big, false), None);
        let _ = std::fs::remove_dir_all(&temp);
    }

    #[test]
    fn legacy_token_home_bases_must_be_absolute() {
        // ADR-222: an empty/relative HOME or USERPROFILE
        // made a workspace-seeded token file wear the
        // operator-dotfile trust class (symlink allowed),
        // defeating the ADR-212 seeded-symlink rule.
        use std::ffi::OsStr;
        let root = std::env::temp_dir().join(format!("va-adr222-root-{}", std::process::id()));
        let candidates =
            legacy_token_candidates(Some(&root), Some(OsStr::new("")), Some(OsStr::new(".")));
        assert_eq!(candidates.len(), 3, "{candidates:?}");
        assert!(candidates.iter().all(|(_, seeded)| *seeded));
        let home = std::env::temp_dir();
        let candidates =
            legacy_token_candidates(None, Some(OsStr::new("relative")), Some(home.as_os_str()));
        assert_eq!(candidates.len(), 2, "{candidates:?}");
        assert!(candidates
            .iter()
            .all(|(path, seeded)| !seeded && path.is_absolute()));
    }

    #[test]
    fn legacy_empty_file_does_not_mask_a_later_candidate() {
        let temp = std::env::temp_dir().join(format!(
            "va_test_token_fallback_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos()
        ));
        std::fs::create_dir_all(temp.join(".ai")).unwrap();
        std::fs::write(temp.join(".vibe_router_token"), "  \n").unwrap();
        std::fs::write(temp.join(".ai/.vibe_router_token"), "later-token\n").unwrap();

        let auth = RouterAuth::discover_with_env(Some(&temp), |_| None);
        assert_eq!(auth.bearer.as_deref(), Some("later-token"));

        let _ = std::fs::remove_dir_all(&temp);
    }

    #[test]
    fn model_pool_reads_the_combo_file_and_never_invents_ids() {
        // No Router on 127.0.0.1:20128 in the test sandbox, and no Vibe
        // Local node: the pool must be exactly the combo file's plain ids.
        let dir = std::env::temp_dir().join(format!("va-pool-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join(".ai")).unwrap();
        std::fs::write(
            dir.join(".ai").join("model_combo.txt"),
            "# comment\nreal-one\nboss=locked-boss\nreal-two # inline\n",
        )
        .unwrap();
        let (models, source) = available_model_pool(&dir);
        assert_eq!(models, vec!["real-one", "real-two"]);
        assert!(source.contains("model_combo.txt"));
        assert!(
            models
                .iter()
                .all(|m| !m.contains("fallback") && !m.contains("default-")),
            "pool must never invent ids: {models:?}"
        );

        // ADR-378: an invalid combo (a whitespace-bearing id)
        // contributes nothing and the source names it, instead
        // of the pool re-parsing loosely and handing the
        // allocator a model named "boss: some-model".
        std::fs::write(
            dir.join(".ai").join("model_combo.txt"),
            "real-one\nboss: some-model\n",
        )
        .unwrap();
        let (models, source) = available_model_pool(&dir);
        assert!(models.is_empty(), "{models:?}");
        assert!(source.contains("invalid .ai/model_combo.txt"), "{source}");

        // Empty combo, no Router: the pool is empty, honestly.
        let bare = std::env::temp_dir().join(format!("va-pool-test-bare-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&bare);
        std::fs::create_dir_all(bare.join(".ai")).unwrap();
        let (models, _) = available_model_pool(&bare);
        assert!(models.is_empty());
        let _ = std::fs::remove_dir_all(&dir);
        let _ = std::fs::remove_dir_all(&bare);
    }

    #[test]
    fn model_pool_merges_local_only_after_accept() {
        // ADR-113: a detected node is an offer, not a provider. The
        // pool merges its models only with a recorded accept; a
        // recorded decline (or no answer) merges nothing, and the
        // rest of the pool is unaffected either way.
        use std::io::{Read, Write};
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        std::thread::spawn(move || {
            for _ in 0..2 {
                let Ok((mut stream, _)) = listener.accept() else {
                    return;
                };
                let mut buf = Vec::new();
                let mut byte = [0u8; 1];
                while stream.read(&mut byte).unwrap_or(0) == 1 {
                    buf.push(byte[0]);
                    if buf.ends_with(b"\r\n\r\n") {
                        break;
                    }
                }
                let body = r#"{"data":[{"id":"local-only-model-9b"}]}"#;
                let response = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
                let _ = stream.write_all(response.as_bytes());
            }
        });
        let dir = std::env::temp_dir().join(format!(
            "va-pool-local-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos()
        ));
        std::fs::create_dir_all(dir.join(".ai")).unwrap();
        let record = |state| crate::local_node::LocalOfferRecord {
            state,
            host: "127.0.0.1".to_string(),
            port,
            model: Some("local-only-model-9b".to_string()),
        };

        // Declined: detected but remembered — nothing merges.
        crate::local_node::save_local_offer(
            &dir,
            &record(crate::local_node::LocalOfferState::Declined),
        )
        .unwrap();
        let (models, _source) = available_model_pool(&dir);
        assert!(
            !models.iter().any(|m| m == "local-only-model-9b"),
            "declined local must not join the pool: {models:?}"
        );

        // Accepted: the node is a provider and its model joins.
        crate::local_node::save_local_offer(
            &dir,
            &record(crate::local_node::LocalOfferState::Accepted),
        )
        .unwrap();
        let (models, source) = available_model_pool(&dir);
        assert!(
            models.iter().any(|m| m == "local-only-model-9b"),
            "accepted local must join the pool: {models:?}"
        );
        assert!(source.contains("Vibe Local"), "{source}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Resolve from a fixed variable table — the pure core, so these
    /// tests never mutate the process environment (ADR-057).
    fn resolve_from(vars: &[(&str, &str)]) -> Result<RouterEndpoint, String> {
        resolve_router_endpoint_from(&|name| {
            vars.iter()
                .find(|(n, _)| *n == name)
                .map(|(_, v)| v.to_string())
        })
    }

    #[test]
    fn router_endpoint_defaults_are_the_historical_20128() {
        let endpoint = resolve_from(&[]).unwrap();
        assert_eq!(endpoint, RouterEndpoint::default_endpoint());
        assert_eq!(endpoint.authority(), "127.0.0.1:20128");
        assert_eq!(endpoint.assignment_path, "/v1/assignment");
        assert_eq!(endpoint.chat_path, "/v1/chat/completions");
        assert_eq!(endpoint.models_path, "/v1/models");
        // Empty / whitespace-only counts as unset, uniformly.
        let endpoint = resolve_from(&[
            ("VIBE_ROUTER_URL", "  "),
            ("VIBE_ROUTER_HOST", ""),
            ("VIBE_ROUTER_PORT", " "),
        ])
        .unwrap();
        assert_eq!(endpoint, RouterEndpoint::default_endpoint());
    }

    #[test]
    fn router_endpoint_url_switches_every_path() {
        // The install-documented switch form: origin only.
        let endpoint = resolve_from(&[("VIBE_ROUTER_URL", "http://127.0.0.1:20130")]).unwrap();
        assert_eq!(endpoint.authority(), "127.0.0.1:20130");
        assert_eq!(endpoint.assignment_path, "/v1/assignment");
        assert_eq!(endpoint.chat_path, "/v1/chat/completions");
        assert_eq!(endpoint.models_path, "/v1/models");

        // Base prefix form.
        let endpoint =
            resolve_from(&[("VIBE_ROUTER_URL", "http://localhost:9999/gw/v1/")]).unwrap();
        assert_eq!(endpoint.authority(), "localhost:9999");
        assert_eq!(endpoint.assignment_path, "/gw/v1/assignment");
        assert_eq!(endpoint.chat_path, "/gw/v1/chat/completions");
        assert_eq!(endpoint.models_path, "/gw/v1/models");

        // Legacy full-assignment form: chat/models are its siblings.
        let endpoint =
            resolve_from(&[("VIBE_ROUTER_URL", "http://127.0.0.1:20130/v1/assignment")]).unwrap();
        assert_eq!(endpoint.assignment_path, "/v1/assignment");
        assert_eq!(endpoint.chat_path, "/v1/chat/completions");
        assert_eq!(endpoint.models_path, "/v1/models");

        // No port in the URL: 80, the legacy assignment client's rule.
        let endpoint = resolve_from(&[("VIBE_ROUTER_URL", "http://router.lan")]).unwrap();
        assert_eq!(endpoint.authority(), "router.lan:80");

        // Bracketed IPv6, with and without a port.
        let endpoint = resolve_from(&[("VIBE_ROUTER_URL", "http://[::1]:20130")]).unwrap();
        assert_eq!(endpoint.authority(), "[::1]:20130");
        let endpoint = resolve_from(&[("VIBE_ROUTER_HOST", "[::1]")]).unwrap();
        assert_eq!(endpoint.authority(), "[::1]:20128");
    }

    #[test]
    fn router_endpoint_components_override_the_url_base() {
        let endpoint = resolve_from(&[
            ("VIBE_ROUTER_URL", "http://127.0.0.1:20130"),
            ("VIBE_ROUTER_PORT", "20131"),
            ("VIBE_ROUTER_PATH", "/api/assignment"),
            ("VIBE_ROUTER_CHAT_PATH", "/chat"),
        ])
        .unwrap();
        assert_eq!(endpoint.authority(), "127.0.0.1:20131");
        assert_eq!(endpoint.assignment_path, "/api/assignment");
        assert_eq!(endpoint.chat_path, "/chat");
        // Models still derive from the URL base; no variable names it.
        assert_eq!(endpoint.models_path, "/v1/models");

        // Host/port alone (the pre-ADR-057 pre-flight override) now
        // also move completions, because there is one resolution.
        let endpoint = resolve_from(&[
            ("VIBE_ROUTER_HOST", "192.168.1.40"),
            ("VIBE_ROUTER_PORT", "20130"),
        ])
        .unwrap();
        assert_eq!(endpoint.authority(), "192.168.1.40:20130");
        assert_eq!(endpoint.chat_path, "/v1/chat/completions");
    }

    #[test]
    fn router_endpoint_malformed_overrides_fail_closed() {
        // Every case names the offending variable; none falls back
        // to the default endpoint.
        let cases: &[(&[(&str, &str)], &str)] = &[
            (&[("VIBE_ROUTER_PORT", "not-a-port")], "VIBE_ROUTER_PORT"),
            (&[("VIBE_ROUTER_PORT", "0")], "VIBE_ROUTER_PORT"),
            (&[("VIBE_ROUTER_PORT", "65536")], "VIBE_ROUTER_PORT"),
            (&[("VIBE_ROUTER_PORT", "-1")], "VIBE_ROUTER_PORT"),
            (
                &[("VIBE_ROUTER_HOST", "127.0.0.1:20130")],
                "VIBE_ROUTER_HOST",
            ),
            (
                &[("VIBE_ROUTER_HOST", "http://127.0.0.1")],
                "VIBE_ROUTER_HOST",
            ),
            (&[("VIBE_ROUTER_HOST", "two words")], "VIBE_ROUTER_HOST"),
            (&[("VIBE_ROUTER_HOST", "[not-an-ip]")], "VIBE_ROUTER_HOST"),
            (&[("VIBE_ROUTER_PATH", "v1/assignment")], "VIBE_ROUTER_PATH"),
            (
                &[("VIBE_ROUTER_CHAT_PATH", "/v1/chat?x=1")],
                "VIBE_ROUTER_CHAT_PATH",
            ),
            (
                &[("VIBE_ROUTER_URL", "https://127.0.0.1:20130")],
                "VIBE_ROUTER_URL",
            ),
            (&[("VIBE_ROUTER_URL", "127.0.0.1:20130")], "VIBE_ROUTER_URL"),
            (
                &[("VIBE_ROUTER_URL", "http://user@127.0.0.1:20130")],
                "VIBE_ROUTER_URL",
            ),
            (
                &[("VIBE_ROUTER_URL", "http://127.0.0.1:20130/?x=1")],
                "VIBE_ROUTER_URL",
            ),
            (
                &[("VIBE_ROUTER_URL", "http://127.0.0.1:notaport")],
                "VIBE_ROUTER_URL",
            ),
            (&[("VIBE_ROUTER_URL", "http://:20130")], "VIBE_ROUTER_URL"),
            // A valid URL does not rescue a malformed component.
            (
                &[
                    ("VIBE_ROUTER_URL", "http://127.0.0.1:20130"),
                    ("VIBE_ROUTER_PORT", "abc"),
                ],
                "VIBE_ROUTER_PORT",
            ),
        ];
        for (vars, named) in cases {
            let err = resolve_from(vars).unwrap_err();
            assert!(
                err.contains(named),
                "error must name {named} for {vars:?}, got: {err}"
            );
        }
        // The https refusal explains itself rather than just failing.
        let err = resolve_from(&[("VIBE_ROUTER_URL", "https://example.com")]).unwrap_err();
        assert!(err.contains("https is not supported"), "{err}");
    }

    #[test]
    fn router_endpoint_errors_never_echo_credentials() {
        // Wave 254 hostile hunt: ADR-184 redacted proxy userinfo
        // for display, but the endpoint validators quoted the
        // offending value verbatim, so the refusal itself leaked
        // the credential it was refusing into doctor --json,
        // logs, and any captured output.
        let secret = "s3cr3t-value-254";
        let cases: &[(&[(&str, &str)], &str)] = &[
            (
                &[(
                    "VIBE_ROUTER_URL",
                    "http://user:s3cr3t-value-254@127.0.0.1:9",
                )],
                "VIBE_ROUTER_URL",
            ),
            (
                &[(
                    "VIBE_ROUTER_URL",
                    "https://user:s3cr3t-value-254@127.0.0.1:9",
                )],
                "VIBE_ROUTER_URL",
            ),
            (
                &[(
                    "VIBE_ROUTER_URL",
                    "http://127.0.0.1:9/v1?api_key=s3cr3t-value-254",
                )],
                "VIBE_ROUTER_URL",
            ),
            (
                &[("VIBE_ROUTER_URL", "http://127.0.0.1:9/v1#s3cr3t-value-254")],
                "VIBE_ROUTER_URL",
            ),
            (
                &[("VIBE_ROUTER_HOST", "user:s3cr3t-value-254@127.0.0.1")],
                "VIBE_ROUTER_HOST",
            ),
            (
                &[("VIBE_ROUTER_CHAT_PATH", "/v1/chat?api_key=s3cr3t-value-254")],
                "VIBE_ROUTER_CHAT_PATH",
            ),
        ];
        for (vars, named) in cases {
            let err = resolve_from(vars).unwrap_err();
            assert!(err.contains(named), "{err}");
            assert!(!err.contains(secret), "credential echoed: {err}");
            assert!(!err.contains("user:"), "userinfo echoed: {err}");
        }
        // The provider base URL refusal is the same shape.
        let err = fetch_provider_models(
            "https://user:s3cr3t-value-254@127.0.0.1:9/v1?api_key=s3cr3t-value-254",
            &RouterAuth::default(),
            10,
        )
        .unwrap_err();
        assert!(!err.contains(secret), "credential echoed: {err}");
        // Proxy display cuts query credentials too, not only userinfo.
        let shown = redact_proxy_url("http://127.0.0.1:7890/?token=s3cr3t-value-254");
        assert!(!shown.contains(secret), "{shown}");
        // Control characters never reach the terminal raw.
        let err = resolve_from(&[("VIBE_ROUTER_HOST", "bad\u{1b}[2Jhost")]).unwrap_err();
        assert!(!err.contains('\u{1b}'), "{err:?}");
        // An ordinary typo is still shown so it can be fixed.
        let err = resolve_from(&[("VIBE_ROUTER_URL", "http://127.0.0.1:notaport")]).unwrap_err();
        assert!(err.contains("127.0.0.1"), "{err}");
    }

    /// A fake `GET /v1/models` endpoint that records the request head it
    /// saw and answers with `body`. Returns the port and a handle to the
    /// recorded head.
    fn run_recording_models_server(
        body: &'static str,
    ) -> (
        u16,
        std::thread::JoinHandle<()>,
        std::sync::Arc<std::sync::Mutex<String>>,
    ) {
        use std::net::TcpListener;
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let seen: std::sync::Arc<std::sync::Mutex<String>> =
            std::sync::Arc::new(std::sync::Mutex::new(String::new()));
        let seen_in_thread = seen.clone();
        let handle = std::thread::spawn(move || {
            let Ok((mut stream, _)) = listener.accept() else {
                return;
            };
            let mut head = Vec::new();
            let mut byte = [0u8; 1];
            while stream.read(&mut byte).unwrap_or(0) == 1 {
                head.push(byte[0]);
                if head.ends_with(b"\r\n\r\n") {
                    break;
                }
            }
            *seen_in_thread.lock().unwrap() = String::from_utf8_lossy(&head).into_owned();
            let response = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            let _ = stream.write_all(response.as_bytes());
            let _ = stream.flush();
        });
        (port, handle, seen)
    }

    #[test]
    fn per_call_auth_is_sent_on_the_models_fetch() {
        // ADR-369: the endpoint is injected by value, never written
        // into the process environment. The old shape set
        // VIBE_ROUTER_HOST/PORT under a lock no other test took, so a
        // parallel resolve_assignment test resolved the fake server
        // as its Router, stole the single accept, and this fetch
        // failed with connection refused; the panic at the unwrap
        // then skipped the restore and leaked the fake port into
        // every later test in the process. An ambient malformed
        // VIBE_ROUTER_PATH broke it deterministically the same way.
        let body = r#"{"data":[{"id":"model-a"},{"id":"model-b"}]}"#;
        let (port, server, seen) = run_recording_models_server(body);
        let endpoint = RouterEndpoint {
            port,
            ..RouterEndpoint::default_endpoint()
        };
        let auth = RouterAuth {
            bearer: Some("per-call-token".to_string()),
            api_key: Some("per-call-key".to_string()),
        };
        let models = fetch_v1_models_detailed_with_auth_at(&endpoint, &auth, 5_000).unwrap();
        server.join().expect("fake server thread");
        assert_eq!(
            models.iter().map(|m| m.id.as_str()).collect::<Vec<_>>(),
            vec!["model-a", "model-b"]
        );
        let head = seen.lock().unwrap();
        assert!(
            head.contains("Authorization: Bearer per-call-token"),
            "per-call bearer must ride the request: {head}"
        );
        assert!(
            head.contains("X-API-Key: per-call-key"),
            "per-call api key must ride the request: {head}"
        );
    }

    #[test]
    fn auth_headers_are_emitted_only_when_present() {
        let empty = RouterAuth::default();
        assert!(empty.is_empty());
        assert!(!empty.headers().iter().any(|(k, _)| k == "Authorization"));

        let with = RouterAuth {
            bearer: Some("t".into()),
            api_key: Some("k".into()),
        };
        assert!(!with.is_empty());
        let h = with.headers();
        assert!(h
            .iter()
            .any(|(k, v)| k == "Authorization" && v == "Bearer t"));
        assert!(h.iter().any(|(k, v)| k == "X-API-Key" && v == "k"));
    }

    /// A local server that accepts one connection, reads the request
    /// head, then stays silent for `silence` — the shape of an
    /// upstream that goes quiet between response chunks during a long
    /// generation (ADR-029). Returns the port and the server thread.
    fn run_silent_server(silence: Duration) -> (u16, std::thread::JoinHandle<()>) {
        use std::net::TcpListener;
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let handle = std::thread::spawn(move || {
            let Ok((mut stream, _)) = listener.accept() else {
                return;
            };
            // Drain the request head so the client is not left writing
            // into a socket nobody reads.
            let mut head = Vec::new();
            let mut byte = [0u8; 1];
            while stream.read(&mut byte).unwrap_or(0) == 1 {
                head.push(byte[0]);
                if head.ends_with(b"\r\n\r\n") {
                    break;
                }
            }
            std::thread::sleep(silence);
        });
        (port, handle)
    }

    #[test]
    fn silent_server_read_timeout_is_normalized_to_timed_out() {
        // The client gives up after 200 ms; the server stays silent
        // for 2 s. The SO_RCVTIMEO expiry surfaces as EAGAIN/WouldBlock
        // on Linux and as WSAETIMEDOUT/TimedOut (os error 10060) on
        // Windows; the read path normalizes both to the timeout spelling
        // the fallback classifier matches on (ADR-029/ADR-034).
        let (port, server) = run_silent_server(Duration::from_secs(2));
        let err = http_request(
            "GET",
            "127.0.0.1",
            port,
            "/v1/models",
            &RouterAuth::default(),
            &RequestContext::default(),
            None,
            Duration::from_millis(200),
        )
        .expect_err("a silent server must fail the read");
        server.join().expect("silent server thread");
        assert!(
            err.contains("timed out"),
            "read timeout must use the timeout spelling: {err}"
        );
        // The raw Linux detail is kept for diagnosis.
        #[cfg(target_os = "linux")]
        assert!(
            err.contains("Resource temporarily unavailable (os error 11)"),
            "raw EAGAIN detail must be preserved: {err}"
        );
        // The raw Windows detail is kept for diagnosis.
        #[cfg(target_os = "windows")]
        assert!(
            err.contains("(os error 10060)"),
            "raw WSAETIMEDOUT detail must be preserved: {err}"
        );
    }

    #[test]
    fn read_error_normalization_maps_both_timeout_spellings() {
        // Synthetic errors, so the mapping is proven on every platform
        // regardless of which spelling the local OS produces: Linux
        // gives WouldBlock, Windows gives TimedOut, both normalize.
        for kind in [std::io::ErrorKind::WouldBlock, std::io::ErrorKind::TimedOut] {
            let err = normalize_read_error(&std::io::Error::new(kind, "boom"));
            assert!(
                err.starts_with("read: timed out ("),
                "kind {kind:?} must normalize: {err}"
            );
            assert!(err.ends_with("boom)"), "raw detail kept: {err}");
        }
        // A non-timeout kind passes through unchanged — never relabeled.
        let err = normalize_read_error(&std::io::Error::new(
            std::io::ErrorKind::PermissionDenied,
            "denied",
        ));
        assert_eq!(err, "read: denied");
    }

    #[test]
    fn reasoning_only_wire_reply_parses_as_flagged_empty_content() {
        // ADR-140: reasoning beside null/empty content is a
        // reasoning-only reply the planner re-prompts/escalates,
        // not a transport parse error that ends the run.
        for body in [
            r#"{"choices":[{"message":{"content":null,"reasoning_content":"thinking","role":"assistant"},"finish_reason":"stop"}],"model":"m"}"#,
            r#"{"choices":[{"message":{"content":"","reasoning":"thinking","role":"assistant"}}],"model":"m"}"#,
        ] {
            let completion =
                parse_chat_completion(body, &BTreeMap::new()).expect("reasoning-only parses");
            assert_eq!(completion.content, "");
            assert!(completion.reasoning_only, "body: {body}");
        }
        // Reasoning beside a real answer is not reasoning-only.
        let body = r#"{"choices":[{"message":{"content":"{\"done\":true}","reasoning_content":"thinking"}}],"model":"m"}"#;
        let completion = parse_chat_completion(body, &BTreeMap::new()).unwrap();
        assert!(!completion.reasoning_only);
        // Anthropic thinking block with no text block: same flag.
        let body = r#"{"content":[{"type":"thinking","thinking":"hmm"}],"model":"m","stop_reason":"end_turn"}"#;
        let completion = parse_anthropic_completion(body, &BTreeMap::new()).unwrap();
        assert_eq!(completion.content, "");
        assert!(completion.reasoning_only);
    }

    #[test]
    fn null_message_content_is_a_hard_error_not_an_empty_reply() {
        // A choices entry whose message content is JSON null never
        // reaches the planner as an empty string: parsing fails here
        // with "no assistant content", so neither the JSON-repair
        // re-prompt nor the empty-action re-prompt sees it (ADR-030).
        // Recorded as a finding, not fixed here: the error reaches
        // `complete()` as a transport error, and routing it to a
        // re-prompt or the fallback chain would mean changing the
        // fallback classifier, which ADR-030 leaves alone.
        let body = r#"{"choices":[{"message":{"content":null,"role":"assistant"},"finish_reason":"length"}],"model":"m"}"#;
        let err = parse_chat_completion(body, &BTreeMap::new())
            .expect_err("null content must fail parsing");
        assert!(err.contains("no assistant content"), "error: {err}");
    }

    #[test]
    fn synchronous_completion_shapes_fail_closed_like_streaming() {
        // An error-shaped 200 body is a provider failure, never an
        // empty successful reply the planner re-prompts against
        // the same broken endpoint while the fallback chain idles.
        let err = parse_anthropic_completion(
            r#"{"type":"error","error":{"type":"overloaded_error","message":"Overloaded"}}"#,
            &BTreeMap::new(),
        )
        .expect_err("anthropic error shape must fail");
        assert!(err.contains("Overloaded"), "error: {err}");
        let err = parse_chat_completion(
            r#"{"error":{"message":"upstream exploded","type":"server_error"}}"#,
            &BTreeMap::new(),
        )
        .expect_err("openai error shape must fail");
        assert!(err.contains("upstream exploded"), "error: {err}");

        // Anthropic replies with no text and no thinking are the
        // ADR-032 hard error, exactly like OpenAI null content:
        // empty blocks, tool-use only (this client sends no
        // tools), a missing/non-array content field, and a text
        // block whose text is not a string.
        for body in [
            r#"{"content":[],"stop_reason":"max_tokens","model":"m"}"#,
            r#"{"content":[{"type":"tool_use","id":"t1","name":"noop","input":{}}],"stop_reason":"tool_use","model":"m"}"#,
            r#"{"stop_reason":"end_turn","model":"m"}"#,
            r#"{"content":"hello","stop_reason":"end_turn","model":"m"}"#,
            r#"{"content":[{"type":"text","text":42}],"stop_reason":"end_turn","model":"m"}"#,
        ] {
            let err = parse_anthropic_completion(body, &BTreeMap::new())
                .expect_err("no-text anthropic reply must fail");
            assert!(err.contains("no assistant content"), "body {body}: {err}");
        }

        // Redacted thinking is thinking: flagged reasoning-only,
        // not an empty reply and not a hard error.
        let completion = parse_anthropic_completion(
            r#"{"content":[{"type":"redacted_thinking","data":"opaque"}],"stop_reason":"max_tokens","model":"m"}"#,
            &BTreeMap::new(),
        )
        .expect("redacted thinking parses");
        assert_eq!(completion.content, "");
        assert!(completion.reasoning_only);

        // OpenAI-compatible providers that answer with a content
        // parts array: the text parts are the reply, other part
        // kinds carry no text here.
        let completion = parse_chat_completion(
            r#"{"choices":[{"message":{"role":"assistant","content":[{"type":"text","text":"Hello "},{"type":"image_url","image_url":{"url":"x"}},{"type":"output_text","text":"world"}]},"finish_reason":"stop"}],"model":"m"}"#,
            &BTreeMap::new(),
        )
        .expect("content parts parse");
        assert_eq!(completion.content, "Hello world");
        assert!(!completion.reasoning_only);

        // A refusal with no content names the refusal instead of
        // posing as an empty reply.
        let err = parse_chat_completion(
            r#"{"choices":[{"message":{"role":"assistant","content":null,"refusal":"I cannot help with that"},"finish_reason":"stop"}],"model":"m"}"#,
            &BTreeMap::new(),
        )
        .expect_err("refusal must fail closed");
        assert!(err.contains("refusal"), "error: {err}");
        assert!(err.contains("I cannot help"), "error: {err}");

        // Survivors: ordinary shapes keep parsing byte-exact.
        let completion = parse_anthropic_completion(
            r#"{"content":[{"type":"thinking","thinking":"hmm"},{"type":"text","text":"{\"done\":true}"}],"stop_reason":"end_turn","model":"m"}"#,
            &BTreeMap::new(),
        )
        .expect("thinking beside text parses");
        assert_eq!(completion.content, "{\"done\":true}");
        assert!(!completion.reasoning_only);
        let completion = parse_chat_completion(
            r#"{"choices":[{"message":{"role":"assistant","content":"{\"done\":true}"},"finish_reason":"stop"}],"model":"m"}"#,
            &BTreeMap::new(),
        )
        .expect("plain content parses");
        assert_eq!(completion.content, "{\"done\":true}");
    }
    #[test]
    fn chunked_framing_ambiguity_fails_closed() {
        // ADR-246: ADR-240 made the response head strict, but the
        // chunked body framing under it stayed loose: a CR inside
        // the size line was silently stripped (`1\r0` read as
        // 0x10), signs/spaces around the size were trimmed into
        // acceptance, bare-LF terminators framed chunks, trailer
        // lines were never validated, and bytes after the
        // terminal chunk were dropped, so a second response
        // smuggled behind the first was invisible. Every shape a
        // stricter proxy would frame differently refuses now.
        for wire in [
            &b"1\r0\r\n0123456789abcdef\r\n0\r\n\r\n"[..],
            b"+5\r\nhello\r\n0\r\n\r\n",
            b" 5\r\nhello\r\n0\r\n\r\n",
            b"5 \r\nhello\r\n0\r\n\r\n",
            b"5\nhello\n0\n\n",
            b"5\r\nhello\n0\r\n\r\n",
            b"5\r\nhello\r\n0\n\n",
            b"5;ext=\x01bad\r\nhello\r\n0\r\n\r\n",
            b"5;bad ext\r\nhello\r\n0\r\n\r\n",
            b"5;\r\nhello\r\n0\r\n\r\n",
            b"5\r\nhello\r\n0\r\nGarbageTrailer\r\n\r\n",
            b"5\r\nhello\r\n0\r\n X-Folded: 1\r\n\r\n",
            b"5\r\nhello\r\n0\r\nX-Trailer : 1\r\n\r\n",
            b"5\r\nhello\r\n0\r\nX-Trailer: \x01\r\n\r\n",
            b"5\r\nhello\r\n0\r\n\r\nHTTP/1.1 200 OK\r\n\r\n{}",
            b"5\r\nhello\r\n0\r\n\r\nx",
            b"1000001\r\nhello\r\n0\r\n\r\n",
        ] {
            assert!(
                decode_chunked(wire).is_err(),
                "ambiguous chunked body must refuse: {:?}",
                String::from_utf8_lossy(wire)
            );
        }
        // Bytes arriving after the terminal chunk in a later
        // feed refuse too, not just in the same buffer.
        let mut decoder = ChunkedDecoder::new();
        assert_eq!(decoder.feed(b"5\r\nhello\r\n0\r\n\r\n").unwrap(), b"hello");
        assert!(decoder.finished);
        assert!(
            decoder.feed(b"x").is_err(),
            "trailing byte after terminal chunk"
        );

        // Survivors: canonical chunking, extensions (token and
        // quoted values, BWS around the separators), leading
        // zeros, and well-formed trailers decode byte-exact,
        // fed whole or byte by byte.
        for wire in [
            &b"5\r\nhello\r\n0\r\n\r\n"[..],
            b"005;ext=1;flag\r\nhello\r\n0\r\nX-Trailer: 1\r\n\r\n",
            b"5 ; ext = \"a b\"\r\nhello\r\n0;done=yes\r\n\r\n",
            b"A\r\n0123456789\r\n0\r\n\r\n",
        ] {
            let expected: &[u8] = if wire.starts_with(b"A") {
                b"0123456789"
            } else {
                b"hello"
            };
            assert_eq!(decode_chunked(wire).unwrap(), expected);
            let mut decoder = ChunkedDecoder::new();
            let mut out = Vec::new();
            for byte in wire {
                out.extend(decoder.feed(&[*byte]).unwrap());
            }
            assert_eq!(out, expected);
            assert!(decoder.finished);
        }
    }
    #[test]
    fn sse_framing_and_delta_shapes_fail_closed() {
        // ADR-247: the SSE decoder split lines on LF only and
        // lossy-decoded each line, so a BOM or CR-only stream
        // silently dropped its frames and invalid UTF-8 inside
        // a content delta reached the planner as replacement
        // characters; a content-parts delta (the shape ADR-244
        // taught the synchronous parser) was dropped, a
        // thinking_delta carrying a text field leaked reasoning
        // as content, and a refusal delta vanished. All fail
        // closed or decode exactly now.
        let frame = "{\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}";
        // BOM (whole, and split across feeds) and CR-only,
        // CRLF, and LF line endings all decode the same frame.
        for wire in [
            format!("\u{feff}data: {frame}\n\n"),
            format!("data: {frame}\r\r"),
            format!("data: {frame}\r\n\r\ndata: [DONE]\r\n\r\n"),
            format!("data: {frame}\n\ndata: [DONE]\n\n"),
        ] {
            let mut decoder = SseDecoder::new();
            let events = decoder.feed(wire.as_bytes());
            assert_eq!(
                events.first(),
                Some(&StreamEvent::Delta("hi".to_string())),
                "{wire:?}"
            );
        }
        let mut decoder = SseDecoder::new();
        assert!(decoder.feed(&[0xef]).is_empty());
        assert!(decoder.feed(&[0xbb]).is_empty());
        let mut rest = vec![0xbf];
        rest.extend_from_slice(format!("data: {frame}\n\n").as_bytes());
        let events = decoder.feed(&rest);
        assert_eq!(events, vec![StreamEvent::Delta("hi".to_string())]);
        // A CR at the end of one feed and its LF in the next is
        // one line ending, not a blank line dispatching early.
        let mut decoder = SseDecoder::new();
        assert!(decoder
            .feed(format!("data: {frame}\r").as_bytes())
            .is_empty());
        assert_eq!(
            decoder.feed(b"\n\r\n"),
            vec![StreamEvent::Delta("hi".to_string())]
        );

        // Invalid UTF-8 inside a delta is malformed, never
        // replacement-character content; the decoder stays dead.
        let mut decoder = SseDecoder::new();
        let mut wire = b"data: {\"choices\":[{\"delta\":{\"content\":\"h".to_vec();
        wire.push(0xff);
        wire.extend_from_slice(b"\"}}]}\n\n");
        let events = decoder.feed(&wire);
        assert!(
            matches!(&events[..], [StreamEvent::Error(m)] if m.contains("UTF-8")),
            "{events:?}"
        );
        assert!(decoder
            .feed(format!("data: {frame}\n\n").as_bytes())
            .is_empty());

        // Content-parts delta: ADR-244 parity for streaming.
        let mut decoder = SseDecoder::new();
        let events = decoder.feed(
            b"data: {\"choices\":[{\"delta\":{\"content\":[{\"type\":\"text\",\"text\":\"Hel\"},{\"type\":\"image_url\",\"image_url\":{\"url\":\"x\"}},{\"type\":\"output_text\",\"text\":\"lo\"}]}}]}\n\n",
        );
        assert_eq!(events, vec![StreamEvent::Delta("Hello".to_string())]);

        // A thinking_delta never emits its text field as
        // content; it flags reasoning-only like ADR-241.
        let mut decoder = SseDecoder::new();
        let events = decoder.feed(
            b"data: {\"type\":\"content_block_delta\",\"delta\":{\"type\":\"thinking_delta\",\"thinking\":\"secret\",\"text\":\"secret\"}}\n\n",
        );
        assert!(events.is_empty(), "{events:?}");
        assert!(decoder.saw_reasoning);
        // A text_delta still emits.
        let events = decoder.feed(
            b"data: {\"type\":\"content_block_delta\",\"delta\":{\"type\":\"text_delta\",\"text\":\"hi\"}}\n\n",
        );
        assert_eq!(events, vec![StreamEvent::Delta("hi".to_string())]);

        // A refusal delta names the refusal instead of
        // vanishing into an empty stream, and a non-text
        // content shape is malformed instead of dropped.
        let mut decoder = SseDecoder::new();
        let events =
            decoder.feed(b"data: {\"choices\":[{\"delta\":{\"refusal\":\"I cannot help\"}}]}\n\n");
        assert!(
            matches!(&events[..], [StreamEvent::Error(m)] if m.contains("refusal")),
            "{events:?}"
        );
        let mut decoder = SseDecoder::new();
        let events = decoder.feed(b"data: {\"choices\":[{\"delta\":{\"content\":42}}]}\n\n");
        assert!(
            matches!(&events[..], [StreamEvent::Error(m)] if m.contains("malformed")),
            "{events:?}"
        );

        // Survivors: comments, keepalives, role-only and
        // empty deltas, and [DONE] behave as before.
        let mut decoder = SseDecoder::new();
        let events = decoder.feed(
            b": keepalive\n\ndata: {\"choices\":[{\"delta\":{\"role\":\"assistant\",\"content\":\"\"}}]}\n\ndata: [DONE]\n\n",
        );
        assert_eq!(events, vec![StreamEvent::Done]);
    }

    #[test]
    fn trailing_bytes_past_content_length_fail_closed() {
        use std::io::{Read, Write};
        let serve = |response: &'static [u8]| -> u16 {
            let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
            let port = listener.local_addr().unwrap().port();
            std::thread::spawn(move || {
                let Ok((mut stream, _)) = listener.accept() else {
                    return;
                };
                let mut buf = [0u8; 4096];
                let _ = stream.read(&mut buf);
                let _ = stream.write_all(response);
            });
            port
        };
        let auth = RouterAuth::default();
        let ctx = RequestContext::default();
        let get = |response: &'static [u8]| {
            http_get(
                "127.0.0.1",
                serve(response),
                "/v1/assignment",
                &auth,
                &ctx,
                Duration::from_millis(2000),
            )
        };
        // ADR-246's stated limit: bytes past a declared
        // length were sliced away, so a second response
        // smuggled behind the first was invisible on every
        // length-framed path. Any trailing byte refuses.
        for (shape, response) in [
            (
                "sync trailing text",
                &b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\n{}extra"[..],
            ),
            (
                "sync smuggled second response",
                &b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\n{}HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\n{}"[..],
            ),
            (
                "sync zero length with a byte",
                &b"HTTP/1.1 200 OK\r\nContent-Length: 0\r\n\r\nx"[..],
            ),
            (
                "sync trailing CRLF",
                &b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\n{}\r\n"[..],
            ),
        ] {
            let err = get(response).unwrap_err();
            assert!(err.contains("trailing"), "{shape}: {err}");
        }
        // Exact length and close framing survive.
        let (status, _headers, body) =
            get(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\n{}").unwrap();
        assert_eq!((status, body.as_str()), (200, "{}"));
        let (status, _headers, body) = get(b"HTTP/1.1 200 OK\r\n\r\n{}").unwrap();
        assert_eq!((status, body.as_str()), (200, "{}"));

        // The streaming reader sliced the same excess away
        // on its synchronous-fallback, SSE, and error paths.
        let messages = [ChatMessage::user("hi")];
        let stream = |response: &'static [u8]| {
            chat_completion_streaming(
                "127.0.0.1",
                serve(response),
                "/v1/chat/completions",
                &auth,
                &ctx,
                "m",
                &messages,
                None,
                None,
                5_000,
                &mut |_| {},
            )
        };
        let body = "{\"choices\":[{\"message\":{\"content\":\"whole\"}}]}";
        let response: &'static [u8] = Box::leak(
            format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}extra",
                body.len()
            )
            .into_bytes()
            .into_boxed_slice(),
        );
        let err = stream(response).unwrap_err();
        assert!(err.contains("trailing"), "{err}");
        let sse = "data: {\"choices\":[{\"delta\":{\"content\":\"a\"}}]}\n\ndata: [DONE]\n\n";
        let response: &'static [u8] = Box::leak(
            format!(
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\n\r\n{sse}extra",
                sse.len()
            )
            .into_bytes()
            .into_boxed_slice(),
        );
        let err = stream(response).unwrap_err();
        assert!(err.contains("trailing"), "{err}");
        let err = stream(b"HTTP/1.1 500 Broken\r\nContent-Length: 2\r\n\r\n{}extra").unwrap_err();
        assert!(err.contains("trailing"), "{err}");
        // Exact-length SSE survivor.
        let response: &'static [u8] = Box::leak(
            format!(
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\n\r\n{sse}",
                sse.len()
            )
            .into_bytes()
            .into_boxed_slice(),
        );
        let streamed = stream(response).unwrap();
        assert_eq!(streamed.completion.content, "a");
    }

    #[test]
    fn provider_duplicate_keys_and_sse_event_mismatch_fail_closed() {
        let headers = BTreeMap::new();
        // ADR-247's stated limits: duplicate JSON keys inside
        // a provider frame stayed last-wins, and the SSE
        // `event:` field decided nothing. A repeated content
        // field silently discarded the first reply sent, an
        // assignment repeated its boss model, and an
        // `event: error` frame carrying content read as a
        // successful delta.
        for (shape, body) in [
            (
                "chat content repeated",
                r#"{"choices":[{"message":{"content":"first","content":"second"}}]}"#,
            ),
            (
                "chat model escaped repeat",
                r#"{"model":"a","mod\u0065l":"b","choices":[{"message":{"content":"hi"}}]}"#,
            ),
            (
                "chat finish reason repeated",
                r#"{"choices":[{"message":{"content":"hi"},"finish_reason":"stop","finish_reason":"length"}]}"#,
            ),
        ] {
            let err = parse_chat_completion(body, &headers).unwrap_err();
            assert!(err.contains("duplicate"), "{shape}: {err}");
        }
        let err = parse_anthropic_completion(
            r#"{"content":[{"type":"text","text":"first","text":"second"}]}"#,
            &headers,
        )
        .unwrap_err();
        assert!(err.contains("duplicate"), "{err}");
        let err = parse_assignment(r#"{"roles":{"boss":"a","boss":"b"}}"#).unwrap_err();
        assert!(err.contains("duplicate"), "{err}");
        let err = parse_v1_models(r#"{"data":[{"id":"a","id":"b"}]}"#).unwrap_err();
        assert!(err.contains("duplicate"), "{err}");
        // A LAN announcement repeating its port last-wins
        // aimed the probe at the second address stated.
        assert!(crate::local_node::parse_worker_announcement(
            r#"{"host":"10.0.0.7","port":20129,"port":9999}"#,
            None,
        )
        .is_none());
        // Key-shaped text inside a string value is content.
        let completion = parse_chat_completion(
            r#"{"choices":[{"message":{"content":"{\"content\":\"x\",\"content\":\"y\"}"}}]}"#,
            &headers,
        )
        .unwrap();
        assert!(completion.content.contains("content"));

        // SSE: duplicate keys in a delta frame, an error
        // event carrying content or [DONE], a known event
        // name disagreeing with the payload type, and two
        // differing event fields all fail closed.
        for (shape, wire) in [
            (
                "duplicate delta content",
                "data: {\"choices\":[{\"delta\":{\"content\":\"a\",\"content\":\"b\"}}]}\n\n",
            ),
            (
                "error event with content",
                "event: error\ndata: {\"choices\":[{\"delta\":{\"content\":\"a\"}}]}\n\n",
            ),
            ("error event with done", "event: error\ndata: [DONE]\n\n"),
            (
                "event/payload type mismatch",
                "event: message_stop\ndata: {\"type\":\"content_block_delta\",\"delta\":{\"type\":\"text_delta\",\"text\":\"a\"}}\n\n",
            ),
            (
                "differing repeated event fields",
                "event: message\nevent: error\ndata: {\"choices\":[{\"delta\":{\"content\":\"a\"}}]}\n\n",
            ),
        ] {
            let mut decoder = SseDecoder::new();
            let events = decoder.feed(wire.as_bytes());
            assert!(
                matches!(&events[..], [StreamEvent::Error(_)]),
                "{shape}: {events:?}"
            );
        }
        // Survivors: matching Anthropic event/type, the
        // default message event, an unknown event name, and
        // a repeated identical event field.
        let mut decoder = SseDecoder::new();
        let events = decoder.feed(
            b"event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"delta\":{\"type\":\"text_delta\",\"text\":\"hi\"}}\n\n",
        );
        assert_eq!(events, vec![StreamEvent::Delta("hi".to_string())]);
        let mut decoder = SseDecoder::new();
        let events = decoder.feed(
            b"event: message\nevent: message\ndata: {\"choices\":[{\"delta\":{\"content\":\"a\"}}]}\n\n",
        );
        assert_eq!(events, vec![StreamEvent::Delta("a".to_string())]);
        let mut decoder = SseDecoder::new();
        let events = decoder
            .feed(b"event: chunk\ndata: {\"choices\":[{\"delta\":{\"content\":\"a\"}}]}\n\n");
        assert_eq!(events, vec![StreamEvent::Delta("a".to_string())]);
    }
}
