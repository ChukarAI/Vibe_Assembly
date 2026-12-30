//! Cross-platform Computer Use action protocol and fail-closed safety core.
//!
//! This module implements Parts 1, 4, and 6 of
//! `DEEP_RESEARCH_COMPUTER_USE.md` as pure, dependency-free Rust:
//!
//! * an ordered action protocol ([`ComputerAction`]) with coordinates in
//!   screenshot space, treated as **untrusted model output** and validated
//!   fail-closed by [`to_physical`];
//! * a fail-closed [`SafetyPolicy`] gate: per-app approval modes (default
//!   [`AppApprovalMode::AskEveryTime`]), app/domain allowlists that deny
//!   unknown targets by default, a hard takeover block for credential and
//!   payment fields, bounded step/time/cost budgets, and a shared kill-switch;
//! * a [`DesktopDriver`] trait with a deterministic [`DryRunDriver`] that
//!   records actions without ever touching the OS, mandatory post-action
//!   screenshot verification, and an append-only JSONL audit log.
//!
//! **Dry-run by default.** This module never touches the OS. Live
//! drivers (Win32 `SendInput`/GDI capture on Windows, X11/XTEST on
//! Linux) live in `computer_use_live` (ADR-200) and run only behind
//! an explicit per-session enable, an app allowlist, a visible
//! status indicator, and the same policy/runner gates as dry-run.
//!
//! **Prompt-injection boundary:** screen text, OCR payloads, and any other
//! content observed through a driver can never mutate the safety policy or
//! widen an allowlist. This is enforced structurally: execution takes
//! `&SafetyPolicy` (read-only) everywhere, and no API in this module accepts
//! observed screen content as policy input.

use std::collections::BTreeMap;
use std::fmt;
use std::io::Write;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use serde::{Deserialize, Serialize};

use crate::session::fnv1a64;

/// A rectangle in screenshot space. All fields are `f64` so scale math stays
/// in one numeric domain; origins may be non-zero for offset monitors.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ScreenRect {
    /// Left edge in screenshot pixels.
    pub x: f64,
    /// Top edge in screenshot pixels.
    pub y: f64,
    /// Width in screenshot pixels (must be finite and `> 0`).
    pub width: f64,
    /// Height in screenshot pixels (must be finite and `> 0`).
    pub height: f64,
}

/// Per-axis scale from screenshot pixels to physical screen pixels.
///
/// A downscaled screenshot of a 1920-wide display at 960 pixels has a uniform
/// scale of `2.0`: physical coordinates are larger than screenshot ones.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ScreenshotScale {
    /// Horizontal scale factor (must be finite and `> 0`).
    pub scale_x: f64,
    /// Vertical scale factor (must be finite and `> 0`).
    pub scale_y: f64,
}

impl ScreenshotScale {
    /// A uniform scale applied to both axes.
    pub fn uniform(scale: f64) -> Self {
        Self {
            scale_x: scale,
            scale_y: scale,
        }
    }
}

/// A point in screenshot space, as emitted by a model. Untrusted.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ScreenPoint {
    /// Horizontal coordinate in screenshot pixels.
    pub x: f64,
    /// Vertical coordinate in screenshot pixels.
    pub y: f64,
}

/// A validated point in physical screen pixels.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct PhysicalPoint {
    /// Horizontal physical pixel.
    pub x: i32,
    /// Vertical physical pixel.
    pub y: i32,
}

/// Convert an untrusted screenshot-space point to physical pixels.
///
/// Formula (exact, pinned by tests):
/// `physical = round((point - bounds.origin) * scale)` per axis.
///
/// Validation is fail-closed and happens in screenshot space **before**
/// scaling: every value must be finite, the scale must be finite and `> 0`,
/// the bounds must have finite, positive size, and the point must lie inside
/// the half-open bounds `[origin, origin + size)` on both axes — so negative
/// coordinates (with a zero origin) and points on or beyond the far edge are
/// rejected as [`ComputerUseError::OutOfBounds`].
pub fn to_physical(
    point: ScreenPoint,
    scale: &ScreenshotScale,
    bounds: &ScreenRect,
) -> Result<PhysicalPoint, ComputerUseError> {
    if !point.x.is_finite() || !point.y.is_finite() {
        return Err(ComputerUseError::NonFinite);
    }
    if !scale.scale_x.is_finite() || !scale.scale_y.is_finite() {
        return Err(ComputerUseError::NonFinite);
    }
    if scale.scale_x <= 0.0 || scale.scale_y <= 0.0 {
        return Err(ComputerUseError::InvalidScale);
    }
    if !bounds.x.is_finite()
        || !bounds.y.is_finite()
        || !bounds.width.is_finite()
        || !bounds.height.is_finite()
    {
        return Err(ComputerUseError::NonFinite);
    }
    if bounds.width <= 0.0 || bounds.height <= 0.0 {
        return Err(ComputerUseError::InvalidBounds);
    }
    if point.x < bounds.x
        || point.y < bounds.y
        || point.x >= bounds.x + bounds.width
        || point.y >= bounds.y + bounds.height
    {
        return Err(ComputerUseError::OutOfBounds);
    }
    let px = ((point.x - bounds.x) * scale.scale_x).round();
    let py = ((point.y - bounds.y) * scale.scale_y).round();
    if !px.is_finite()
        || !py.is_finite()
        || px.abs() > i32::MAX as f64
        || py.abs() > i32::MAX as f64
    {
        return Err(ComputerUseError::OutOfBounds);
    }
    Ok(PhysicalPoint {
        x: px as i32,
        y: py as i32,
    })
}

impl ScreenPoint {
    /// Method wrapper around [`to_physical`].
    pub fn to_physical(
        self,
        scale: &ScreenshotScale,
        bounds: &ScreenRect,
    ) -> Result<PhysicalPoint, ComputerUseError> {
        to_physical(self, scale, bounds)
    }
}

/// Errors of the Computer Use protocol and safety core. All validation and
/// policy failures are explicit; nothing fails open.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ComputerUseError {
    /// A coordinate fell outside the validated screen bounds.
    OutOfBounds,
    /// A coordinate, scale, or bound was NaN or infinite.
    NonFinite,
    /// A scale factor was zero or negative.
    InvalidScale,
    /// Screen bounds had zero or negative size.
    InvalidBounds,
    /// The safety policy denied the batch before execution.
    PolicyDenied(String),
    /// A mutating batch required approval that was not granted.
    ApprovalRequired,
    /// A sensitive target requires human takeover.
    TakeoverRequired,
    /// The shared kill-switch aborted the batch.
    Aborted,
    /// The batch exceeded the configured step budget.
    StepLimitExceeded,
    /// The batch exceeded the configured duration budget.
    DurationLimitExceeded,
    /// The batch exceeded the configured cost budget.
    CostLimitExceeded,
    /// The desktop driver failed an action or a capture.
    DriverFailed(String),
    /// An action was structurally invalid (empty keys, empty text, ...).
    InvalidAction(String),
}

impl fmt::Display for ComputerUseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::OutOfBounds => write!(f, "coordinate out of bounds"),
            Self::NonFinite => write!(f, "non-finite coordinate, scale, or bounds"),
            Self::InvalidScale => write!(f, "scale factor must be finite and positive"),
            Self::InvalidBounds => write!(f, "screen bounds must have positive size"),
            Self::PolicyDenied(reason) => write!(f, "denied by safety policy: {reason}"),
            Self::ApprovalRequired => write!(f, "mutating actions require explicit approval"),
            Self::TakeoverRequired => write!(f, "sensitive target requires human takeover"),
            Self::Aborted => write!(f, "aborted by kill-switch"),
            Self::StepLimitExceeded => write!(f, "step limit exceeded"),
            Self::DurationLimitExceeded => write!(f, "duration limit exceeded"),
            Self::CostLimitExceeded => write!(f, "cost limit exceeded"),
            Self::DriverFailed(msg) => write!(f, "desktop driver failed: {msg}"),
            Self::InvalidAction(msg) => write!(f, "invalid action: {msg}"),
        }
    }
}

impl std::error::Error for ComputerUseError {}

/// Mouse buttons for click-family actions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum MouseButton {
    /// Primary button.
    Left,
    /// Secondary button.
    Right,
    /// Wheel / middle button.
    Middle,
}

/// One action in an ordered Computer Use batch.
///
/// JSON shape: serde externally tagged by `type` in snake_case, e.g.
/// `{"type":"click","button":"left","x":10.0,"y":20.0}`,
/// `{"type":"wait","ms":250}`, `{"type":"takeover","reason":"..."}`.
/// Coordinates are screenshot-space `f64` and always untrusted until they
/// pass [`to_physical`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ComputerAction {
    /// Capture a screenshot for verification.
    Screenshot,
    /// Move the pointer (no state change on the target).
    Move {
        /// Target x in screenshot pixels.
        x: f64,
        /// Target y in screenshot pixels.
        y: f64,
    },
    /// Click a mouse button at a point.
    Click {
        /// Which button.
        button: MouseButton,
        /// Target x in screenshot pixels.
        x: f64,
        /// Target y in screenshot pixels.
        y: f64,
    },
    /// Double-click a mouse button at a point.
    DoubleClick {
        /// Which button.
        button: MouseButton,
        /// Target x in screenshot pixels.
        x: f64,
        /// Target y in screenshot pixels.
        y: f64,
    },
    /// Drag from one point to another.
    Drag {
        /// Start x in screenshot pixels.
        from_x: f64,
        /// Start y in screenshot pixels.
        from_y: f64,
        /// End x in screenshot pixels.
        to_x: f64,
        /// End y in screenshot pixels.
        to_y: f64,
    },
    /// Scroll at a point by the given deltas (deltas may be negative, but
    /// must be finite).
    Scroll {
        /// Anchor x in screenshot pixels.
        x: f64,
        /// Anchor y in screenshot pixels.
        y: f64,
        /// Horizontal scroll delta.
        dx: f64,
        /// Vertical scroll delta.
        dy: f64,
    },
    /// Press a combination of keys, e.g. `["ctrl", "s"]`.
    Keypress {
        /// Key names, in order. Must be non-empty.
        keys: Vec<String>,
    },
    /// Type literal text.
    Type {
        /// Text to type. Must be non-empty.
        text: String,
    },
    /// Wait for the given number of milliseconds (virtual in dry-run).
    Wait {
        /// Milliseconds to wait.
        ms: u64,
    },
    /// Hand control to the human (credentials, payment, anything sensitive).
    Takeover {
        /// Why control is being handed over.
        reason: String,
    },
}

/// Whether an action can change state on the target.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ActionTier {
    /// Observes or waits only; may auto-run under policy.
    ReadOnly,
    /// Changes state; gated by the per-app approval mode.
    Mutating,
}

impl ComputerAction {
    /// Deterministic tier classification.
    ///
    /// Read-only: `Screenshot`, `Move`, `Wait`. Mutating: `Click`,
    /// `DoubleClick`, `Drag`, `Scroll`, `Keypress`, `Type` — and `Takeover`:
    /// a takeover is not itself an OS mutation, but it changes session state
    /// (control passes to the human), so it is classified Mutating and is
    /// never auto-run as a read-only action. See also
    /// [`ComputerAction::is_takeover`].
    pub fn tier(&self) -> ActionTier {
        match self {
            Self::Screenshot | Self::Move { .. } | Self::Wait { .. } => ActionTier::ReadOnly,
            Self::Click { .. }
            | Self::DoubleClick { .. }
            | Self::Drag { .. }
            | Self::Scroll { .. }
            | Self::Keypress { .. }
            | Self::Type { .. }
            | Self::Takeover { .. } => ActionTier::Mutating,
        }
    }

    /// True only for the `Takeover` action.
    pub fn is_takeover(&self) -> bool {
        matches!(self, Self::Takeover { .. })
    }

    /// The primary screenshot-space point of the action, if it has one
    /// (the `from` point for `Drag`).
    pub fn primary_point(&self) -> Option<ScreenPoint> {
        match *self {
            Self::Move { x, y }
            | Self::Click { x, y, .. }
            | Self::DoubleClick { x, y, .. }
            | Self::Scroll { x, y, .. } => Some(ScreenPoint { x, y }),
            Self::Drag { from_x, from_y, .. } => Some(ScreenPoint {
                x: from_x,
                y: from_y,
            }),
            _ => None,
        }
    }

    /// Validate this action's structure and every coordinate it carries,
    /// fail-closed, against `scale`/`bounds`. Returns the physical primary
    /// point when the action has one.
    pub fn validate(
        &self,
        scale: &ScreenshotScale,
        bounds: &ScreenRect,
    ) -> Result<Option<PhysicalPoint>, ComputerUseError> {
        match self {
            Self::Drag {
                from_x,
                from_y,
                to_x,
                to_y,
            } => {
                let from = to_physical(
                    ScreenPoint {
                        x: *from_x,
                        y: *from_y,
                    },
                    scale,
                    bounds,
                )?;
                to_physical(ScreenPoint { x: *to_x, y: *to_y }, scale, bounds)?;
                Ok(Some(from))
            }
            Self::Scroll { x, y, dx, dy } => {
                if !dx.is_finite() || !dy.is_finite() {
                    return Err(ComputerUseError::NonFinite);
                }
                // ADR-185: a finite but astronomical delta is not a
                // scroll a human surface can perform; bound it like
                // every other untrusted magnitude in the batch.
                if dx.abs() > MAX_SCROLL_DELTA || dy.abs() > MAX_SCROLL_DELTA {
                    return Err(ComputerUseError::InvalidAction(format!(
                        "scroll delta exceeds {MAX_SCROLL_DELTA} per axis"
                    )));
                }
                Ok(Some(to_physical(
                    ScreenPoint { x: *x, y: *y },
                    scale,
                    bounds,
                )?))
            }
            Self::Keypress { keys } => {
                if keys.is_empty() || keys.iter().any(|k| k.trim().is_empty()) {
                    return Err(ComputerUseError::InvalidAction(
                        "keypress requires at least one non-empty key".to_string(),
                    ));
                }
                if keys.len() > MAX_KEYPRESS_KEYS
                    || keys.iter().any(|k| {
                        k.chars().count() > MAX_KEY_NAME_CHARS || k.chars().any(char::is_control)
                    })
                {
                    return Err(ComputerUseError::InvalidAction(format!(
                        "keypress is capped at {MAX_KEYPRESS_KEYS} keys of {MAX_KEY_NAME_CHARS} chars, no control characters"
                    )));
                }
                Ok(None)
            }
            Self::Type { text } => {
                if text.is_empty() {
                    return Err(ComputerUseError::InvalidAction(
                        "type requires non-empty text".to_string(),
                    ));
                }
                if text.chars().count() > MAX_TYPE_CHARS {
                    return Err(ComputerUseError::InvalidAction(format!(
                        "type text is capped at {MAX_TYPE_CHARS} chars"
                    )));
                }
                Ok(None)
            }
            Self::Takeover { reason } => {
                if reason.trim().is_empty() || reason.chars().count() > MAX_TAKEOVER_REASON_CHARS {
                    return Err(ComputerUseError::InvalidAction(format!(
                        "takeover requires a reason of at most {MAX_TAKEOVER_REASON_CHARS} chars"
                    )));
                }
                Ok(None)
            }
            _ => match self.primary_point() {
                Some(point) => Ok(Some(to_physical(point, scale, bounds)?)),
                None => Ok(None),
            },
        }
    }
}

/// Caps on untrusted action magnitudes (ADR-185). A batch is model
/// output: every field that can grow without bound is bounded here,
/// in the one validation path both dry-run surfaces share.
pub const MAX_SCROLL_DELTA: f64 = 100_000.0;
/// Maximum keys in one keypress chord/sequence.
pub const MAX_KEYPRESS_KEYS: usize = 16;
/// Maximum characters in one key name.
pub const MAX_KEY_NAME_CHARS: usize = 32;
/// Maximum characters in one `type` action.
pub const MAX_TYPE_CHARS: usize = 100_000;
/// Maximum characters in a takeover reason.
pub const MAX_TAKEOVER_REASON_CHARS: usize = 512;

/// Parse an action batch from JSON, refusing unknown fields.
///
/// Serde's internally-tagged enum decoding silently ignores extra
/// keys, so a typo'd field (`"buton"`, a stray `"x"` on a screenshot)
/// used to simulate a different batch than the plan stated. The key
/// set of every action object is checked against its `type` first;
/// anything unlisted is an error naming the field (ADR-185).
pub fn parse_actions_value(value: &serde_json::Value) -> Result<Vec<ComputerAction>, String> {
    let items = value
        .as_array()
        .ok_or_else(|| "actions must be an array".to_string())?;
    for (index, item) in items.iter().enumerate() {
        let obj = item
            .as_object()
            .ok_or_else(|| format!("actions[{index}] must be an object"))?;
        let kind = obj
            .get("type")
            .and_then(|v| v.as_str())
            .ok_or_else(|| format!("actions[{index}] requires a string `type`"))?;
        let allowed: &[&str] = match kind {
            "screenshot" => &["type"],
            "move" => &["type", "x", "y"],
            "click" | "double_click" => &["type", "button", "x", "y"],
            "drag" => &["type", "from_x", "from_y", "to_x", "to_y"],
            "scroll" => &["type", "x", "y", "dx", "dy"],
            "keypress" => &["type", "keys"],
            "type" => &["type", "text"],
            "wait" => &["type", "ms"],
            "takeover" => &["type", "reason"],
            other => return Err(format!("actions[{index}] has unknown type `{other}`")),
        };
        for key in obj.keys() {
            if !allowed.contains(&key.as_str()) {
                return Err(format!(
                    "actions[{index}] ({kind}) has unknown field `{key}`"
                ));
            }
        }
    }
    serde_json::from_value(value.clone()).map_err(|e| e.to_string())
}

/// Parse a target context from JSON, refusing unknown fields (a
/// typo'd `is_password_or_payment` must never read as false).
/// [`TargetContext`] also carries `deny_unknown_fields`; this wrapper
/// gives both dry-run surfaces one error shape.
pub fn parse_target_value(value: &serde_json::Value) -> Result<TargetContext, String> {
    serde_json::from_value(value.clone()).map_err(|e| e.to_string())
}

/// What the agent believes it is acting on. Supplied by the operator/plan,
/// never derived from screen content alone.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TargetContext {
    /// Application name, matched case-insensitively against policy lists.
    pub app_name: String,
    /// Active window title.
    pub window_title: String,
    /// Domain of the target when it is a web surface, if known.
    pub domain: Option<String>,
    /// Hint about the focused field (e.g. an accessibility label), if known.
    pub field_hint: Option<String>,
    /// True when the focused field is a password or payment field.
    pub is_password_or_payment: bool,
}

impl Default for TargetContext {
    fn default() -> Self {
        Self {
            app_name: "unknown".to_string(),
            window_title: String::new(),
            domain: None,
            field_hint: None,
            is_password_or_payment: false,
        }
    }
}

/// Lowercase markers that mark a target as credential/payment sensitive.
pub const SENSITIVE_MARKERS: &[&str] = &[
    "password",
    "passwd",
    "passcode",
    "pin",
    "credit card",
    "card number",
    "cvv",
    "payment",
    "checkout",
    "bank",
    "secret",
    "otp",
    "one-time code",
    "verification code",
    "two-factor",
    "2fa",
    "private key",
    "seed phrase",
    "iban",
    "social security",
];

/// Markers short enough to hide inside ordinary words (`pin` in
/// "shipping"/"Pinterest", `otp` in a filename): these match only
/// at a non-alphanumeric boundary on both sides, so a benign title
/// does not force takeover while "enter PIN" still does.
const BOUNDARY_MARKERS: &[&str] = &["pin", "cvv", "otp", "2fa", "iban"];

fn marker_matches(haystack: &str, marker: &str) -> bool {
    if !BOUNDARY_MARKERS.contains(&marker) {
        return haystack.contains(marker);
    }
    let bytes = haystack.as_bytes();
    let mut start = 0;
    while let Some(found) = haystack[start..].find(marker) {
        let at = start + found;
        let before_ok = at == 0 || !bytes[at - 1].is_ascii_alphanumeric();
        let after = at + marker.len();
        let after_ok = after >= bytes.len() || !bytes[after].is_ascii_alphanumeric();
        if before_ok && after_ok {
            return true;
        }
        start = at + 1;
    }
    false
}

/// True when the target is credential/payment sensitive: the explicit flag
/// is set, or the window title / field hint contains a sensitive marker
/// (case-insensitive). Sensitive targets always require human takeover —
/// they are never auto-run and never screenshotted during takeover.
pub fn is_sensitive_target(target: &TargetContext) -> bool {
    if target.is_password_or_payment {
        return true;
    }
    // ADR-185: the app name and domain are target evidence too — a
    // banking app or a checkout domain is sensitive even when the
    // window title and field hint say nothing.
    let fields = [
        target.window_title.to_ascii_lowercase(),
        target
            .field_hint
            .as_deref()
            .unwrap_or("")
            .to_ascii_lowercase(),
        target.app_name.to_ascii_lowercase(),
        target.domain.as_deref().unwrap_or("").to_ascii_lowercase(),
    ];
    SENSITIVE_MARKERS
        .iter()
        .any(|marker| fields.iter().any(|field| marker_matches(field, marker)))
}

/// Per-application approval mode (after Qoder's Computer Use precedent).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum AppApprovalMode {
    /// Ask a human before any mutating batch fires. The strict default.
    #[default]
    AskEveryTime,
    /// Mutating actions may run without asking (read-only always may).
    AutoRun,
    /// No actions at all for this app.
    Disabled,
}

impl AppApprovalMode {
    /// Stable snake_case name (`ask_every_time` / `auto_run` / `disabled`).
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::AskEveryTime => "ask_every_time",
            Self::AutoRun => "auto_run",
            Self::Disabled => "disabled",
        }
    }
}

/// The verdict of a policy evaluation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PolicyDecision {
    /// The action/batch may run.
    Allowed,
    /// A human must approve before it runs.
    NeedsApproval,
    /// A human must take over; the agent must not act or screenshot.
    RequireTakeover,
    /// The action/batch is forbidden under this policy.
    Denied,
}

impl PolicyDecision {
    /// Stable snake_case name used by the CLI and MCP surfaces:
    /// `allowed` / `needs_approval` / `takeover_required` / `denied`.
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Allowed => "allowed",
            Self::NeedsApproval => "needs_approval",
            Self::RequireTakeover => "takeover_required",
            Self::Denied => "denied",
        }
    }
}

/// Fail-closed Computer Use safety policy.
///
/// Unknown apps and unknown domains are denied by default; mutating actions
/// gate on approval unless the app's mode is [`AppApprovalMode::AutoRun`];
/// sensitive targets always require takeover. Budgets bound every batch.
///
/// Screen/OCR content can never mutate a policy: runners take
/// `&SafetyPolicy`, never `&mut SafetyPolicy`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SafetyPolicy {
    /// Per-app approval modes, keyed by app name (matched case-insensitively).
    pub app_modes: BTreeMap<String, AppApprovalMode>,
    /// Mode for apps with no explicit entry. Defaults to `AskEveryTime`.
    pub default_mode: AppApprovalMode,
    /// Apps the agent may act on at all. Empty means **no** app is allowed.
    pub allowed_apps: Vec<String>,
    /// Domains the agent may act on. A target naming a domain that is not
    /// listed here is denied; a target with no domain is unaffected.
    pub allowed_domains: Vec<String>,
    /// Maximum actions in one batch.
    pub max_steps: usize,
    /// Maximum virtual+real duration of one batch, in milliseconds.
    pub max_duration_ms: u64,
    /// Maximum total cost of one batch, in micro-units. Only enforced when
    /// `cost_per_action_micros > 0`.
    pub max_cost_micros: u64,
    /// Flat simulated cost charged per executed action. `0` in dry-run by
    /// default, which disables cost enforcement (see `max_cost_micros`).
    pub cost_per_action_micros: u64,
}

impl Default for SafetyPolicy {
    fn default() -> Self {
        Self {
            app_modes: BTreeMap::new(),
            default_mode: AppApprovalMode::AskEveryTime,
            allowed_apps: Vec::new(),
            allowed_domains: Vec::new(),
            max_steps: 50,
            max_duration_ms: 60_000,
            max_cost_micros: 1_000_000,
            cost_per_action_micros: 0,
        }
    }
}

/// Aggregate verdict for a whole batch, computed before any action fires.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PreflightReport {
    /// The batch-level decision.
    pub decision: PolicyDecision,
    /// Human-readable reasons for the decision (empty when plainly allowed).
    pub reasons: Vec<String>,
    /// Number of mutating actions in the batch.
    pub mutating_count: usize,
    /// Number of read-only actions in the batch.
    pub readonly_count: usize,
}

impl SafetyPolicy {
    /// The approval mode for an app: its explicit entry (case-insensitive)
    /// or the policy default.
    pub fn mode_for(&self, app: &str) -> AppApprovalMode {
        // ADR-185: case-variant duplicate keys (`TestApp` auto_run
        // beside `testapp` disabled) used to resolve by map order,
        // letting the permissive spelling win. Every case-insensitive
        // match is considered and the most restrictive mode governs.
        let app = app.trim();
        let rank = |mode: AppApprovalMode| match mode {
            AppApprovalMode::AutoRun => 0,
            AppApprovalMode::AskEveryTime => 1,
            AppApprovalMode::Disabled => 2,
        };
        self.app_modes
            .iter()
            .filter(|(name, _)| name.trim().eq_ignore_ascii_case(app))
            .map(|(_, mode)| *mode)
            .max_by_key(|mode| rank(*mode))
            .unwrap_or(self.default_mode)
    }

    /// True only when the app is explicitly allowlisted (case-insensitive).
    pub fn app_allowed(&self, app: &str) -> bool {
        // An empty app name is never allowlisted, not even by an
        // empty allowlist entry (ADR-185).
        let app = app.trim();
        !app.is_empty()
            && self
                .allowed_apps
                .iter()
                .any(|name| name.trim().eq_ignore_ascii_case(app))
    }

    /// True when a domain may be acted on. `None` (no domain in scope) is
    /// allowed; a named domain must be allowlisted (case-insensitive), so
    /// unknown domains are denied by default.
    pub fn domain_allowed(&self, domain: Option<&str>) -> bool {
        match domain {
            None => true,
            Some(domain) => {
                let domain = domain.trim();
                !domain.is_empty()
                    && self
                        .allowed_domains
                        .iter()
                        .any(|name| name.trim().eq_ignore_ascii_case(domain))
            }
        }
    }

    /// Evaluate a single action against this policy for a target.
    ///
    /// Order is fail-closed and deliberate: sensitive targets require
    /// takeover for **any** action (including screenshots) before any
    /// allowlist or mode is consulted; then `Disabled`, unknown app, and
    /// unknown domain deny; read-only actions are allowed; mutating actions
    /// follow the app's approval mode.
    pub fn evaluate(&self, action: &ComputerAction, target: &TargetContext) -> PolicyDecision {
        if is_sensitive_target(target) {
            return PolicyDecision::RequireTakeover;
        }
        let mode = self.mode_for(&target.app_name);
        if mode == AppApprovalMode::Disabled {
            return PolicyDecision::Denied;
        }
        if !self.app_allowed(&target.app_name) {
            return PolicyDecision::Denied;
        }
        if !self.domain_allowed(target.domain.as_deref()) {
            return PolicyDecision::Denied;
        }
        match action.tier() {
            ActionTier::ReadOnly => PolicyDecision::Allowed,
            ActionTier::Mutating => match mode {
                AppApprovalMode::AutoRun => PolicyDecision::Allowed,
                AppApprovalMode::AskEveryTime => PolicyDecision::NeedsApproval,
                AppApprovalMode::Disabled => PolicyDecision::Denied,
            },
        }
    }

    /// Pre-flight an entire batch **before** any step executes.
    ///
    /// Priority: takeover (sensitive target) over denied over
    /// needs-approval over allowed. A batch longer than `max_steps` is
    /// denied. Reasons are collected for every distinct gate that fired.
    pub fn preflight(&self, actions: &[ComputerAction], target: &TargetContext) -> PreflightReport {
        let mut reasons = Vec::new();
        let mut decision = PolicyDecision::Allowed;
        let mut escalate = |next: PolicyDecision, reason: String, reasons: &mut Vec<String>| {
            let rank = |d: PolicyDecision| match d {
                PolicyDecision::Allowed => 0,
                PolicyDecision::NeedsApproval => 1,
                PolicyDecision::Denied => 2,
                PolicyDecision::RequireTakeover => 3,
            };
            if rank(next) > rank(decision) {
                decision = next;
            }
            if !reasons.contains(&reason) {
                reasons.push(reason);
            }
        };

        if actions.is_empty() {
            escalate(
                PolicyDecision::Denied,
                "empty action batch: nothing to simulate".to_string(),
                &mut reasons,
            );
        }
        if actions.len() > self.max_steps {
            escalate(
                PolicyDecision::Denied,
                format!(
                    "batch of {} actions exceeds max_steps {}",
                    actions.len(),
                    self.max_steps
                ),
                &mut reasons,
            );
        }
        if is_sensitive_target(target) {
            escalate(
                PolicyDecision::RequireTakeover,
                "sensitive credential/payment target requires human takeover".to_string(),
                &mut reasons,
            );
        } else {
            if !self.app_allowed(&target.app_name) {
                escalate(
                    PolicyDecision::Denied,
                    format!("app '{}' is not in the allowlist", target.app_name),
                    &mut reasons,
                );
            }
            if !self.domain_allowed(target.domain.as_deref()) {
                escalate(
                    PolicyDecision::Denied,
                    format!(
                        "domain '{}' is not in the allowlist",
                        target.domain.as_deref().unwrap_or("")
                    ),
                    &mut reasons,
                );
            }
            if self.mode_for(&target.app_name) == AppApprovalMode::Disabled {
                escalate(
                    PolicyDecision::Denied,
                    format!("app '{}' is disabled by policy", target.app_name),
                    &mut reasons,
                );
            }
        }
        for action in actions {
            if self.evaluate(action, target) == PolicyDecision::NeedsApproval {
                escalate(
                    PolicyDecision::NeedsApproval,
                    "mutating actions require approval under ask_every_time".to_string(),
                    &mut reasons,
                );
            }
        }

        PreflightReport {
            decision,
            reasons,
            mutating_count: actions
                .iter()
                .filter(|a| a.tier() == ActionTier::Mutating)
                .count(),
            readonly_count: actions
                .iter()
                .filter(|a| a.tier() == ActionTier::ReadOnly)
                .count(),
        }
    }
}

/// One captured screenshot frame.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScreenshotFrame {
    /// Frame width in physical pixels.
    pub width: u32,
    /// Frame height in physical pixels.
    pub height: u32,
    /// Raw frame bytes (format is driver-defined; dry-run uses a synthetic
    /// deterministic payload).
    pub bytes: Vec<u8>,
}

impl ScreenshotFrame {
    /// FNV-1a 64-bit hash of the frame bytes — the same digest the session
    /// DAG uses — for before/after verification records.
    pub fn hash(&self) -> u64 {
        fnv1a64(&self.bytes)
    }
}

/// The OS boundary for Computer Use. [`DryRunDriver`] ships here;
/// live implementations are in `computer_use_live` (ADR-200).
pub trait DesktopDriver {
    /// Capture the current screen.
    fn capture_screenshot(&mut self) -> Result<ScreenshotFrame, ComputerUseError>;
    /// Execute one already-validated, already-approved action.
    fn execute_action(&mut self, action: &ComputerAction) -> Result<(), ComputerUseError>;
    /// The target the driver currently sees. An empty/`unknown` app
    /// name or an empty window title means the driver cannot prove
    /// what is focused; live execution refuses on that (fail-closed).
    fn active_target(&self) -> TargetContext;
    /// Physical screen bounds live coordinates validate against.
    /// Dry-run keeps the historical 1920x1080 simulated screen.
    fn screen_bounds(&self) -> ScreenRect {
        ScreenRect {
            x: 0.0,
            y: 0.0,
            width: 1920.0,
            height: 1080.0,
        }
    }
    /// Execute with the runner-validated physical points (primary,
    /// and the drag end point). Live drivers override this so the
    /// exact coordinates the runner validated are the coordinates
    /// injected; the default keeps dry-run behaviour identical.
    fn execute_physical(
        &mut self,
        action: &ComputerAction,
        _primary: Option<PhysicalPoint>,
        _secondary: Option<PhysicalPoint>,
    ) -> Result<(), ComputerUseError> {
        self.execute_action(action)
    }
}

/// Deterministic driver that records actions and **never touches the OS**.
///
/// Screenshot payloads derive from an internal frame counter that increments
/// on every capture and every executed action, so the frame after a mutating
/// action deterministically differs from the frame before it.
#[derive(Debug, Clone)]
pub struct DryRunDriver {
    /// The simulated active target.
    pub target: TargetContext,
    /// Every action passed to `execute_action`, in order (including a call
    /// that was made to fail via `fail_on_action_index`).
    pub executed: Vec<ComputerAction>,
    /// Number of screenshots captured so far.
    pub captures: usize,
    /// Test hook: the zero-based `execute_action` call index that should
    /// fail with [`ComputerUseError::DriverFailed`].
    pub fail_on_action_index: Option<usize>,
    /// Test hook: the zero-based `capture_screenshot` call index
    /// that should fail (ADR-209: a failed before-capture must
    /// stop a mutating action, not execute it unverified).
    pub fail_on_capture_index: Option<usize>,
    frame_counter: u64,
    execute_calls: usize,
    capture_calls: usize,
}

impl DryRunDriver {
    /// A dry-run driver pointed at `target`.
    pub fn new(target: TargetContext) -> Self {
        Self {
            target,
            executed: Vec::new(),
            captures: 0,
            fail_on_action_index: None,
            fail_on_capture_index: None,
            frame_counter: 0,
            execute_calls: 0,
            capture_calls: 0,
        }
    }

    /// Builder: make the `execute_action` call with index `idx` fail.
    pub fn with_failure_at(mut self, idx: usize) -> Self {
        self.fail_on_action_index = Some(idx);
        self
    }

    fn next_frame(&mut self) -> ScreenshotFrame {
        self.frame_counter += 1;
        ScreenshotFrame {
            width: 1920,
            height: 1080,
            bytes: format!("dry-run-frame-{}", self.frame_counter).into_bytes(),
        }
    }
}

impl DesktopDriver for DryRunDriver {
    fn capture_screenshot(&mut self) -> Result<ScreenshotFrame, ComputerUseError> {
        let call = self.capture_calls;
        self.capture_calls += 1;
        if self.fail_on_capture_index == Some(call) {
            return Err(ComputerUseError::DriverFailed(format!(
                "simulated capture failure at capture call {call}"
            )));
        }
        self.captures += 1;
        Ok(self.next_frame())
    }

    fn execute_action(&mut self, action: &ComputerAction) -> Result<(), ComputerUseError> {
        let call = self.execute_calls;
        self.execute_calls += 1;
        self.executed.push(action.clone());
        // Executing an action changes the simulated screen, so the next
        // captured frame must differ from the previous one.
        self.frame_counter += 1;
        if self.fail_on_action_index == Some(call) {
            return Err(ComputerUseError::DriverFailed(format!(
                "simulated failure at action call {call}"
            )));
        }
        Ok(())
    }

    fn active_target(&self) -> TargetContext {
        self.target.clone()
    }
}

/// One append-only audit record for an attempted action.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AuditEntry {
    /// Milliseconds since the batch started.
    pub timestamp_ms: u64,
    /// The action, serialized as JSON (falls back to its `Debug` form).
    pub action: String,
    /// Target application name.
    pub target_app: String,
    /// Target window title.
    pub window_title: String,
    /// Physical primary coordinates of the action, when it has a point.
    pub coordinates: Option<(i32, i32)>,
    /// Decision that governed this entry (`allowed`, `takeover`,
    /// `screenshot_skipped_takeover`, `driver_failed`, ...).
    pub decision: String,
    /// Who approved the batch, when approval was granted.
    pub approver: Option<String>,
    /// True only when post-action screenshot verification succeeded (or the
    /// action was itself a successful screenshot).
    pub verified: bool,
    /// Frame hash captured before a mutating action, when verification ran.
    pub before_hash: Option<u64>,
    /// Frame hash captured after the action, when verification ran.
    pub after_hash: Option<u64>,
    /// Live session this entry belongs to (ADR-625).
    /// Absent in legacy lines and dry-run entries.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub session_id: Option<String>,
    /// Zero-based position in the batch (ADR-625).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub action_index: Option<usize>,
    /// Batch size (ADR-625).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub action_count: Option<usize>,
    /// Bounded progress label (ADR-625): what was aimed
    /// at, derived from the action kind and coordinates,
    /// never from typed text or keys. At most 48 bytes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub intent: Option<String>,
    /// Physical secondary coordinates (drag end).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub secondary_coordinates: Option<(i32, i32)>,
    /// True for a live batch, false for dry-run.
    /// Absent in legacy lines: unknown.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub live: Option<bool>,
}

/// The one audit-entry shape every writer leaves (ADR-302),
/// checked on load and before append so the receipt a human
/// trusts after live input states one story: the decision is
/// from the writer vocabulary and agrees with the action,
/// `verified` only on an allowed screenshot (after-hash, no
/// before-hash) or allowed mutating action (both hashes),
/// every other entry unverified with no after-hash, typed
/// text/keys only as their redaction markers, coordinates
/// exactly when the action carries a point (never on
/// `takeover_required`, which also carries no approver or
/// hashes), and a named approver is never blank. A crafted
/// line stating otherwise is not a receipt anybody earned.
/// The legacy live `takeover_required` Debug-form action
/// still loads, except the `Type`/`Keypress` Debug forms,
/// which carry the secret itself.
pub fn validate_audit_entry(entry: &AuditEntry) -> Result<(), String> {
    let refuse = |why: String| Err(format!("incoherent audit entry: {why}; refusing"));
    const DECISIONS: [&str; 8] = [
        "allowed",
        "takeover",
        "takeover_required",
        "screenshot_skipped_takeover",
        "skipped_takeover",
        "driver_failed",
        "verification_failed",
        "duration_limit",
    ];
    if !DECISIONS.contains(&entry.decision.as_str()) {
        return refuse(format!("unknown decision `{}`", entry.decision));
    }
    if let Some(approver) = &entry.approver {
        if approver.trim().is_empty() {
            return refuse("approver is blank; a blank approver is nobody".to_string());
        }
    }
    // ADR-625 observability coherence.
    if let Some(session) = &entry.session_id {
        if session.trim().is_empty() || session.chars().any(|c| c.is_control()) {
            return refuse("session_id is blank or carries control characters".to_string());
        }
    }
    match (entry.action_index, entry.action_count) {
        (Some(index), Some(count)) if count == 0 || index >= count => {
            return refuse(format!(
                "action_index {index} is outside action_count {count}"
            ));
        }
        (Some(_), None) | (None, Some(_)) => {
            return refuse(
                "action_index and action_count state together or not at all".to_string(),
            );
        }
        _ => {}
    }
    if let Some(intent) = &entry.intent {
        if intent.is_empty() || intent.len() > 48 || intent.chars().any(|c| c.is_control()) {
            return refuse(
                "intent is empty, over 48 bytes, or carries control characters".to_string(),
            );
        }
    }
    // The action kind, when the record states it in the JSON
    // shape the writers emit. Type/keypress must already be
    // redacted; other kinds must parse as the strict action
    // shape. A non-JSON action is only the legacy
    // takeover_required Debug form.
    let action_kind: Option<String> = match serde_json::from_str::<serde_json::Value>(&entry.action)
    {
        Ok(value) => {
            let Some(object) = value.as_object() else {
                return refuse("action is not a JSON action object".to_string());
            };
            let Some(kind) = object
                .get("type")
                .and_then(|v| v.as_str())
                .map(str::to_string)
            else {
                return refuse("action carries no string `type`".to_string());
            };
            let redacted = |field: &str, unit: &str| {
                object
                    .get(field)
                    .and_then(|v| v.as_str())
                    .is_some_and(|text| {
                        text.strip_prefix("<redacted ")
                            .and_then(|rest| rest.strip_suffix(&format!(" {unit}>")))
                            .is_some_and(|count| {
                                !count.is_empty() && count.chars().all(|c| c.is_ascii_digit())
                            })
                    })
            };
            match kind.as_str() {
                "type" if !redacted("text", "chars") => {
                    return refuse(
                        "type action text is not the `<redacted N chars>` marker;                          typed text never belongs in the audit log"
                            .to_string(),
                    );
                }
                "keypress" if !redacted("keys", "keys") => {
                    return refuse(
                        "keypress action keys are not the `<redacted N keys>` marker;                          pressed keys never belong in the audit log"
                            .to_string(),
                    );
                }
                "type" | "keypress" => {
                    if object.len() != 2 {
                        return refuse(format!("{kind} action carries extra fields"));
                    }
                }
                "screenshot" | "move" | "click" | "double_click" | "drag" | "scroll" | "wait"
                | "takeover" => {
                    parse_actions_value(&serde_json::Value::Array(vec![value]))
                        .map_err(|e| format!("incoherent audit entry: action {e}; refusing"))?;
                }
                other => return refuse(format!("unknown action type `{other}`")),
            }
            Some(kind)
        }
        Err(_) => {
            if entry.decision != "takeover_required"
                || entry.action.starts_with("Type {")
                || entry.action.starts_with("Keypress {")
            {
                return refuse(
                    "action is not the redacted JSON shape the writers emit".to_string(),
                );
            }
            None
        }
    };
    let kind = action_kind.as_deref();
    let mutating = matches!(
        kind,
        Some("click" | "double_click" | "drag" | "scroll" | "keypress" | "type")
    );
    let pointed = matches!(
        kind,
        Some("move" | "click" | "double_click" | "drag" | "scroll")
    );
    if entry.decision == "takeover_required" {
        if entry.verified
            || entry.approver.is_some()
            || entry.coordinates.is_some()
            || entry.before_hash.is_some()
            || entry.after_hash.is_some()
        {
            return refuse(
                "takeover_required carries verified/approver/coordinates/hashes;                  nothing ran, so nothing was approved or verified"
                    .to_string(),
            );
        }
        return Ok(());
    }
    if kind.is_some() && entry.coordinates.is_some() != pointed {
        return refuse(format!(
            "coordinates disagree with the {} action shape",
            kind.unwrap_or("unknown")
        ));
    }
    if entry.verified {
        let hashes_ok = entry.decision == "allowed"
            && entry.after_hash.is_some()
            && ((kind == Some("screenshot") && entry.before_hash.is_none())
                || (mutating && entry.before_hash.is_some()));
        if !hashes_ok {
            return refuse(
                "verified is stated without the allowed decision and frame hashes                  that prove it"
                    .to_string(),
            );
        }
    } else {
        if entry.after_hash.is_some() {
            return refuse(
                "unverified entry carries an after_hash; the after frame exists                  only on a verified entry"
                    .to_string(),
            );
        }
        if entry.before_hash.is_some()
            && !(mutating
                && matches!(
                    entry.decision.as_str(),
                    "driver_failed" | "verification_failed"
                ))
        {
            return refuse(
                "before_hash is stated where no mutating bracket captured one".to_string(),
            );
        }
        // An allowed screenshot/mutating action is verified by
        // construction; allowed-unverified is move/wait only.
        if entry.decision == "allowed" && (kind == Some("screenshot") || mutating) {
            return refuse(
                "allowed screenshot/mutating entry is unverified; the runner                  verifies it or stops with driver_failed/verification_failed"
                    .to_string(),
            );
        }
    }
    // Decision and action must be the pairing the runner writes.
    let pairing_ok = match entry.decision.as_str() {
        "allowed" => matches!(
            kind,
            Some(
                "screenshot"
                    | "move"
                    | "wait"
                    | "click"
                    | "double_click"
                    | "drag"
                    | "scroll"
                    | "keypress"
                    | "type"
            )
        ),
        "takeover" => kind == Some("takeover"),
        "screenshot_skipped_takeover" => kind == Some("screenshot"),
        "skipped_takeover" => !matches!(kind, Some("screenshot" | "takeover") | None),
        "driver_failed" => !matches!(kind, Some("takeover") | None),
        "verification_failed" => mutating,
        "duration_limit" => kind == Some("wait"),
        _ => false,
    };
    if !pairing_ok {
        return refuse(format!(
            "decision `{}` never governs a {} action",
            entry.decision,
            kind.unwrap_or("unknown")
        ));
    }
    Ok(())
}

/// Serialize audit entries as JSONL (one JSON object per line).
pub fn to_jsonl(entries: &[AuditEntry]) -> String {
    let mut out = String::new();
    for entry in entries {
        if let Ok(line) = serde_json::to_string(entry) {
            out.push_str(&line);
            out.push('\n');
        }
    }
    out
}

/// Parse JSONL audit entries back (blank lines are ignored).
pub fn from_jsonl(text: &str) -> Result<Vec<AuditEntry>, ComputerUseError> {
    let mut entries = Vec::new();
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        // ADR-256: a repeated unknown field is dropped
        // silently; an ambiguous audit line is not a record.
        if serde_json::from_str::<serde_json::Value>(line).is_ok()
            && crate::envelope::has_duplicate_keys(line)
        {
            return Err(ComputerUseError::InvalidAction(
                "invalid audit JSONL line: duplicate object keys".to_string(),
            ));
        }
        let entry: AuditEntry = serde_json::from_str(line).map_err(|e| {
            ComputerUseError::InvalidAction(format!("invalid audit JSONL line: {e}"))
        })?;
        // ADR-302: a line that parses but states a decision,
        // verification, approver, or redaction no writer
        // leaves is a forged receipt, not a record.
        validate_audit_entry(&entry).map_err(|e| {
            ComputerUseError::InvalidAction(format!("invalid audit JSONL line: {e}"))
        })?;
        entries.push(entry);
    }
    Ok(entries)
}

/// Append audit entries to a JSONL file, creating parent directories and
/// the file when needed. Append-safe: existing records are never rewritten,
/// which is what makes the log append-only (`.ai/computer_use_audit.jsonl`
/// is the conventional location).
/// Refuse an audit/indicator destination that is a symlink or a
/// non-regular file (ADR-209): a stranger checkout seeding
/// `.ai/computer_use_audit.jsonl` as a symlink must not turn the
/// append-only audit into an append to an outside file, and a
/// FIFO must not hang the batch. A missing path is fine; the
/// caller creates it. Checked again at append time, so the
/// pre-flight check in the live gate and this one agree.
pub(crate) fn refuse_symlink_or_non_regular(
    path: &Path,
    what: &str,
) -> Result<(), ComputerUseError> {
    match std::fs::symlink_metadata(path) {
        Ok(meta) if meta.file_type().is_symlink() => Err(ComputerUseError::DriverFailed(format!(
            "{what} {} is a symlink; refusing to write through it - replace it with a real file",
            path.display()
        ))),
        Ok(meta) if !meta.is_file() => Err(ComputerUseError::DriverFailed(format!(
            "{what} {} is not a regular file; refusing",
            path.display()
        ))),
        Ok(_) => Ok(()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(ComputerUseError::DriverFailed(format!(
            "cannot stat {what} {}: {e}",
            path.display()
        ))),
    }
}

pub fn append_audit_jsonl(path: &Path, entries: &[AuditEntry]) -> Result<(), ComputerUseError> {
    // ADR-302: the whole batch proves coherent before any
    // byte lands, so an incoherent entry cannot ride in
    // behind honest ones or persist an unredacted secret.
    for entry in entries {
        validate_audit_entry(entry).map_err(ComputerUseError::InvalidAction)?;
    }
    refuse_symlink_or_non_regular(path, "audit log")?;
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).map_err(|e| {
                ComputerUseError::DriverFailed(format!("cannot create audit dir: {e}"))
            })?;
        }
    }
    refuse_symlink_or_non_regular(path, "audit log")?;
    let mut file = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .map_err(|e| ComputerUseError::DriverFailed(format!("cannot open audit log: {e}")))?;
    file.write_all(to_jsonl(entries).as_bytes())
        .and_then(|()| file.flush())
        .map_err(|e| ComputerUseError::DriverFailed(format!("cannot write audit log: {e}")))
}

/// The audit-log rendering of an action: identical to its JSON
/// shape except `type` text and `keypress` keys, which are replaced
/// by a redaction marker carrying only the length. The driver still
/// receives the real action; only the durable record is redacted.
pub(crate) fn audit_action_json(action: &ComputerAction) -> String {
    let redacted = match action {
        ComputerAction::Type { text } => Some(serde_json::json!({
            "type": "type",
            "text": format!("<redacted {} chars>", text.chars().count()),
        })),
        ComputerAction::Keypress { keys } => Some(serde_json::json!({
            "type": "keypress",
            "keys": format!("<redacted {} keys>", keys.len()),
        })),
        _ => None,
    };
    match redacted {
        Some(value) => value.to_string(),
        None => serde_json::to_string(action).unwrap_or_else(|_| format!("{action:?}")),
    }
}

/// Outcome of a batch that was not rejected before execution.
#[derive(Debug, Clone, PartialEq)]
pub struct BatchReport {
    /// Actions successfully executed (skipped screenshots do not count).
    pub executed: usize,
    /// Why the batch stopped early, when it did (`aborted`,
    /// `needs_approval`, `takeover_required`, `cost_limit`,
    /// `duration_limit`, `driver_failed: ...`, `verification_failed`).
    pub stopped_reason: Option<String>,
    /// One audit entry per attempted action.
    pub audit: Vec<AuditEntry>,
    /// True when the batch entered (or required) takeover mode.
    pub in_takeover: bool,
    /// Number of actions with successful post-action verification.
    pub verified_count: usize,
}

/// Bounded progress label for one action (ADR-625):
/// kind plus physical target, never typed text or keys.
pub fn action_intent(
    action: &ComputerAction,
    coordinates: Option<(i32, i32)>,
    secondary: Option<(i32, i32)>,
) -> String {
    let kind = match action {
        ComputerAction::Screenshot => "screenshot",
        ComputerAction::Move { .. } => "move",
        ComputerAction::Click { .. } => "click",
        ComputerAction::DoubleClick { .. } => "double_click",
        ComputerAction::Drag { .. } => "drag",
        ComputerAction::Scroll { .. } => "scroll",
        ComputerAction::Keypress { .. } => "keypress",
        ComputerAction::Type { .. } => "type",
        ComputerAction::Wait { .. } => "wait",
        ComputerAction::Takeover { .. } => "takeover",
    };
    let label = match (coordinates, secondary) {
        (Some((x, y)), Some((x2, y2))) => format!("{kind} ({x},{y})->({x2},{y2})"),
        (Some((x, y)), None) => format!("{kind} at ({x},{y})"),
        _ => kind.to_string(),
    };
    label.chars().take(48).collect()
}

/// Executes validated batches through a [`DesktopDriver`] under a
/// read-only [`SafetyPolicy`]. See the module docs for the
/// prompt-injection boundary this `&SafetyPolicy` signature enforces.
#[derive(Debug)]
pub struct ComputerUseRunner {
    started: Instant,
    session_id: Option<String>,
    live: bool,
    current_index: usize,
    current_count: usize,
    current_secondary: Option<(i32, i32)>,
}

impl Default for ComputerUseRunner {
    fn default() -> Self {
        Self::new()
    }
}

impl ComputerUseRunner {
    /// A runner whose real-time duration budget starts now.
    pub fn new() -> Self {
        Self {
            started: Instant::now(),
            session_id: None,
            live: false,
            current_index: 0,
            current_count: 0,
            current_secondary: None,
        }
    }

    /// State the live session these receipts belong to
    /// (ADR-625); dry-run runners leave it unset.
    pub fn with_live_session(mut self, session_id: &str) -> Self {
        self.session_id = Some(session_id.to_string());
        self.live = true;
        self
    }

    #[allow(clippy::too_many_arguments)]
    fn entry(
        &self,
        action: &ComputerAction,
        target: &TargetContext,
        coordinates: Option<(i32, i32)>,
        decision: &str,
        approver: Option<&str>,
        verified: bool,
        before_hash: Option<u64>,
        after_hash: Option<u64>,
    ) -> AuditEntry {
        AuditEntry {
            timestamp_ms: self.started.elapsed().as_millis() as u64,
            // ADR-185: the audit log is a durable record; typed text
            // and key sequences are exactly where a credential would
            // appear, so they are recorded by shape, never verbatim.
            action: audit_action_json(action),
            target_app: target.app_name.clone(),
            window_title: target.window_title.clone(),
            coordinates,
            decision: decision.to_string(),
            approver: approver.map(str::to_string),
            verified,
            before_hash,
            after_hash,
            session_id: self.session_id.clone(),
            action_index: (self.current_count > 0).then_some(self.current_index),
            action_count: (self.current_count > 0).then_some(self.current_count),
            intent: Some(action_intent(action, coordinates, self.current_secondary)),
            secondary_coordinates: self.current_secondary,
            live: Some(self.live),
        }
    }

    /// Run one ordered batch, fail-closed.
    ///
    /// Pre-execution validation errors return `Err` with **no** driver calls:
    /// step limit, invalid coordinates/structure, and policy denial.
    /// Takeover-required and unapproved batches return an `Ok` report with
    /// `executed == 0`. During execution the batch stops at the first driver
    /// failure, verification failure, budget exhaustion, or kill-switch
    /// signal, returning the report (and its audit trail) accumulated so far.
    ///
    /// Verification: every executed mutating action is bracketed by
    /// screenshots; an action is `verified` only when the after-capture
    /// succeeds — a model's claim is never trusted. While in takeover, no
    /// screenshots are captured at all and non-takeover actions are skipped.
    #[allow(clippy::too_many_arguments)]
    pub fn run_batch(
        &mut self,
        driver: &mut dyn DesktopDriver,
        policy: &SafetyPolicy,
        actions: &[ComputerAction],
        target: &TargetContext,
        approved: bool,
        approver: Option<&str>,
        aborted: &AtomicBool,
        scale: &ScreenshotScale,
        bounds: &ScreenRect,
    ) -> Result<BatchReport, ComputerUseError> {
        // --- Pre-flight: nothing executes before every gate passes. ---
        if actions.is_empty() {
            return Err(ComputerUseError::InvalidAction(
                "empty action batch: nothing to simulate".to_string(),
            ));
        }
        if actions.len() > policy.max_steps {
            return Err(ComputerUseError::StepLimitExceeded);
        }
        // Coordinate/structure validation for the whole batch, up front.
        let mut physical_points: Vec<Option<PhysicalPoint>> = Vec::with_capacity(actions.len());
        let mut secondary_points: Vec<Option<PhysicalPoint>> = Vec::with_capacity(actions.len());
        for action in actions {
            physical_points.push(action.validate(scale, bounds)?);
            // ADR-200: the drag end point is validated by
            // `validate` above; recompute its physical form so a
            // live driver injects exactly what was validated.
            secondary_points.push(match action {
                ComputerAction::Drag { to_x, to_y, .. } => Some(to_physical(
                    ScreenPoint { x: *to_x, y: *to_y },
                    scale,
                    bounds,
                )?),
                _ => None,
            });
        }

        self.current_count = actions.len();
        self.current_index = 0;
        self.current_secondary = secondary_points
            .first()
            .copied()
            .flatten()
            .map(|p| (p.x, p.y));
        let preflight = policy.preflight(actions, target);
        match preflight.decision {
            PolicyDecision::Denied => {
                return Err(ComputerUseError::PolicyDenied(preflight.reasons.join("; ")));
            }
            PolicyDecision::RequireTakeover => {
                let mut audit = Vec::new();
                if let Some(first) = actions.first() {
                    audit.push(self.entry(
                        first,
                        target,
                        None,
                        "takeover_required",
                        None,
                        false,
                        None,
                        None,
                    ));
                }
                return Ok(BatchReport {
                    executed: 0,
                    stopped_reason: Some("takeover_required".to_string()),
                    audit,
                    in_takeover: true,
                    verified_count: 0,
                });
            }
            PolicyDecision::NeedsApproval if !approved => {
                return Ok(BatchReport {
                    executed: 0,
                    stopped_reason: Some("needs_approval".to_string()),
                    audit: Vec::new(),
                    in_takeover: false,
                    verified_count: 0,
                });
            }
            _ => {}
        }

        // --- Ordered execution: stop at the first failure or signal. ---
        let mut report = BatchReport {
            executed: 0,
            stopped_reason: None,
            audit: Vec::new(),
            in_takeover: false,
            verified_count: 0,
        };
        let mut virtual_elapsed_ms: u64 = 0;
        let approver = if approved {
            approver.filter(|name| !name.trim().is_empty())
        } else {
            None
        };

        for (index, action) in actions.iter().enumerate() {
            self.current_index = index;
            self.current_secondary = secondary_points[index].map(|p| (p.x, p.y));
            if aborted.load(Ordering::SeqCst) {
                report.stopped_reason = Some("aborted".to_string());
                break;
            }
            if self.started.elapsed().as_millis() as u64 > policy.max_duration_ms {
                report.stopped_reason = Some("duration_limit".to_string());
                break;
            }
            if policy.cost_per_action_micros > 0
                && (report.executed as u64 + 1)
                    .checked_mul(policy.cost_per_action_micros)
                    .is_none_or(|total| total > policy.max_cost_micros)
            {
                report.stopped_reason = Some("cost_limit".to_string());
                break;
            }

            let coordinates = physical_points[index].map(|p| (p.x, p.y));

            if action.is_takeover() {
                report.in_takeover = true;
                report.executed += 1;
                report.audit.push(self.entry(
                    action,
                    target,
                    coordinates,
                    "takeover",
                    approver,
                    false,
                    None,
                    None,
                ));
                continue;
            }

            if report.in_takeover {
                // While the human holds control the agent neither acts nor
                // screenshots; every remaining action is skipped + audited.
                let decision = if matches!(action, ComputerAction::Screenshot) {
                    "screenshot_skipped_takeover"
                } else {
                    "skipped_takeover"
                };
                report.audit.push(self.entry(
                    action,
                    target,
                    coordinates,
                    decision,
                    approver,
                    false,
                    None,
                    None,
                ));
                continue;
            }

            match action {
                ComputerAction::Screenshot => match driver.capture_screenshot() {
                    Ok(frame) => {
                        let hash = frame.hash();
                        report.executed += 1;
                        report.verified_count += 1;
                        report.audit.push(self.entry(
                            action,
                            target,
                            coordinates,
                            "allowed",
                            approver,
                            true,
                            None,
                            Some(hash),
                        ));
                    }
                    Err(e) => {
                        report.audit.push(self.entry(
                            action,
                            target,
                            coordinates,
                            "driver_failed",
                            approver,
                            false,
                            None,
                            None,
                        ));
                        report.stopped_reason = Some(format!("driver_failed: {e}"));
                        break;
                    }
                },
                ComputerAction::Wait { ms } => {
                    // ADR-185: the duration budget gates the wait
                    // before it is executed or counted — an
                    // over-budget wait used to execute, count as
                    // executed, and still report verdict allowed.
                    if virtual_elapsed_ms.saturating_add(*ms) > policy.max_duration_ms {
                        report.audit.push(self.entry(
                            action,
                            target,
                            coordinates,
                            "duration_limit",
                            approver,
                            false,
                            None,
                            None,
                        ));
                        report.stopped_reason = Some("duration_limit".to_string());
                        break;
                    }
                    if let Err(e) = driver.execute_physical(
                        action,
                        physical_points[index],
                        secondary_points[index],
                    ) {
                        report.audit.push(self.entry(
                            action,
                            target,
                            coordinates,
                            "driver_failed",
                            approver,
                            false,
                            None,
                            None,
                        ));
                        report.stopped_reason = Some(format!("driver_failed: {e}"));
                        break;
                    }
                    report.executed += 1;
                    virtual_elapsed_ms = virtual_elapsed_ms.saturating_add(*ms);
                    report.audit.push(self.entry(
                        action,
                        target,
                        coordinates,
                        "allowed",
                        approver,
                        false,
                        None,
                        None,
                    ));
                }
                _ if action.tier() == ActionTier::ReadOnly => {
                    // Move: executed, no verification screenshot required.
                    if let Err(e) = driver.execute_physical(
                        action,
                        physical_points[index],
                        secondary_points[index],
                    ) {
                        report.audit.push(self.entry(
                            action,
                            target,
                            coordinates,
                            "driver_failed",
                            approver,
                            false,
                            None,
                            None,
                        ));
                        report.stopped_reason = Some(format!("driver_failed: {e}"));
                        break;
                    }
                    report.executed += 1;
                    report.audit.push(self.entry(
                        action,
                        target,
                        coordinates,
                        "allowed",
                        approver,
                        false,
                        None,
                        None,
                    ));
                }
                _ => {
                    // Mutating: bracket with verification screenshots.
                    // A failed before-capture stops the action
                    // (ADR-209): executing anyway would mutate the
                    // screen with no receipt of what it replaced,
                    // while the report still claimed the bracket.
                    let before = match driver.capture_screenshot() {
                        Ok(frame) => Some(frame.hash()),
                        Err(e) => {
                            report.audit.push(self.entry(
                                action,
                                target,
                                coordinates,
                                "verification_failed",
                                approver,
                                false,
                                None,
                                None,
                            ));
                            report.stopped_reason = Some(format!(
                                "verification_failed: before-capture failed ({e}); action not executed"
                            ));
                            break;
                        }
                    };
                    if let Err(e) = driver.execute_physical(
                        action,
                        physical_points[index],
                        secondary_points[index],
                    ) {
                        report.audit.push(self.entry(
                            action,
                            target,
                            coordinates,
                            "driver_failed",
                            approver,
                            false,
                            before,
                            None,
                        ));
                        report.stopped_reason = Some(format!("driver_failed: {e}"));
                        break;
                    }
                    report.executed += 1;
                    match driver.capture_screenshot() {
                        Ok(frame) => {
                            let after = frame.hash();
                            report.verified_count += 1;
                            report.audit.push(self.entry(
                                action,
                                target,
                                coordinates,
                                "allowed",
                                approver,
                                true,
                                before,
                                Some(after),
                            ));
                        }
                        Err(_) => {
                            report.audit.push(self.entry(
                                action,
                                target,
                                coordinates,
                                "verification_failed",
                                approver,
                                false,
                                before,
                                None,
                            ));
                            report.stopped_reason = Some("verification_failed".to_string());
                            break;
                        }
                    }
                }
            }
        }

        Ok(report)
    }
}
