//! Live Computer Use drivers and the explicit-enable session gate
//! (ADR-200, wave 115).
//!
//! Owner decision 2026-12-21 («computer use رو حتما درست کن»): make
//! computer-use actually work, Windows GUI first, within hard
//! bounds. The bounds are structural, not advisory:
//!
//! * **Dry-run is the default everywhere.** Nothing in this module
//!   runs unless a caller constructs a [`LiveEnable`] with
//!   `enabled: true` for this session and a non-empty app allowlist.
//!   The CLI requires `--enable-live --allow-app <app>`; the MCP
//!   tool requires `enable_live: true` plus `allowed_apps`.
//! * **The driver proves the target.** [`run_live_batch`] reads the
//!   actually-focused app/window from the driver and refuses
//!   (fail-closed, zero actions) when it is unknown, when it does
//!   not match the claimed target, or when it is not allowlisted.
//!   A sensitive claimed or actual target (password/payment flag or
//!   marker) returns takeover with zero execution and zero
//!   screenshots: credential/payment fields are never typed into.
//! * **Visible indicator.** While a live batch runs, a status file
//!   (`.ai/computer_use_live.json` by convention) states
//!   `{"state":"live", ...}`; it is rewritten to `stopped` when the
//!   batch ends, including on error (drop guard).
//! * **Emergency stop.** A stop file, when configured, is polled
//!   during the batch and trips the runner's kill-switch between
//!   actions; creating the file is the human's brake.
//! * **Receipted.** Every mutating action is bracketed by real
//!   before/after screenshots in the audit entries (hashes), typed
//!   text and key chords are redacted in the durable audit log
//!   (ADR-185), and the audit JSONL is appended when a path is set.
//! * **Coordinates are physical pixels** at scale 1: the runner
//!   validates against the driver's real screen bounds and the
//!   driver injects exactly the validated points.
//!
//! Platform honesty: the Windows driver (Win32 `SendInput` + GDI
//! capture, primary monitor) is compile-checked for
//! `x86_64-pc-windows-msvc`; its live trial on a Windows host is
//! still pending and is labelled as such, never claimed verified.
//! The Linux driver speaks the X11 protocol directly (no new
//! dependencies) with XTEST fake input and `GetImage` capture; it
//! is trial-verified against a harmless Xvfb target. Wayland and
//! macOS have no live driver: construction fails closed with that
//! stated, and dry-run remains available.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use crate::computer_use::{
    action_intent, append_audit_jsonl, audit_action_json, is_sensitive_target,
    refuse_symlink_or_non_regular, AuditEntry, BatchReport, ComputerAction, ComputerUseError,
    ComputerUseRunner, DesktopDriver, MouseButton, PhysicalPoint, SafetyPolicy, ScreenRect,
    ScreenshotFrame, ScreenshotScale, TargetContext,
};

/// Explicit per-session live enable. `enabled: false` (the default)
/// refuses every live batch before any driver call.
#[derive(Debug, Clone, Default)]
pub struct LiveEnable {
    /// The explicit enable for this session. Never defaulted on.
    pub enabled: bool,
    /// Apps the live batch may act on (case-insensitive, exact).
    /// Empty refuses: there is no implicit allowlist.
    pub allowed_apps: Vec<String>,
    /// Domains the live batch may act on when the target names one.
    pub allowed_domains: Vec<String>,
    /// Who enabled live control; recorded as the audit approver.
    pub approver: String,
    /// Session identifier written to the indicator file.
    pub session_id: String,
    /// Status indicator file: `live` during the batch, `stopped`
    /// after. `None` only for tests; CLI/MCP always set it.
    pub indicator_path: Option<PathBuf>,
    /// Emergency-stop file: creating it trips the kill-switch.
    pub stop_file: Option<PathBuf>,
    /// Append-only audit JSONL destination.
    pub audit_path: Option<PathBuf>,
}

/// A finished live batch plus the proven target and bounds it ran
/// against, so a caller never has to trust its own claim.
#[derive(Debug, Clone, PartialEq)]
pub struct LiveReport {
    /// The runner report (executed, verified, audit, stop reason).
    pub batch: BatchReport,
    /// The target the driver actually saw focused.
    pub actual_target: TargetContext,
    /// Physical bounds coordinates validated against.
    pub bounds: ScreenRect,
    /// `allowed` / `takeover_required` / `denied`.
    pub verdict: String,
    /// Why a non-allowed verdict fired, when it did.
    pub reasons: Vec<String>,
}

fn unknown_target(target: &TargetContext) -> bool {
    let app = target.app_name.trim();
    app.is_empty() || app.eq_ignore_ascii_case("unknown") || target.window_title.trim().is_empty()
}

/// Writes the `live` indicator on creation and the `stopped`
/// indicator on drop, so an error path cannot leave a stale
/// "live" claim behind.
struct IndicatorGuard {
    path: Option<PathBuf>,
    session_id: String,
    app_name: String,
    /// True only once the `live` write landed; drop then owes
    /// the `stopped` rewrite. A guard that never armed writes
    /// nothing, so a refused batch leaves no stale claim.
    armed: bool,
}

impl IndicatorGuard {
    /// Write the indicator, failing closed (ADR-209): the
    /// visible indicator is a stated structural bound, so a
    /// live batch that cannot show it must not run, and a
    /// symlinked indicator must not truncate an outside file.
    fn write(&self, state: &str) -> Result<(), ComputerUseError> {
        let Some(path) = &self.path else {
            return Ok(());
        };
        refuse_symlink_or_non_regular(path, "live indicator")?;
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent).map_err(|e| {
                    ComputerUseError::DriverFailed(format!(
                        "cannot create live indicator dir {}: {e}",
                        parent.display()
                    ))
                })?;
            }
        }
        refuse_symlink_or_non_regular(path, "live indicator")?;
        let body = serde_json::json!({
            "state": state,
            "session_id": self.session_id,
            "app_name": self.app_name,
            "note": "live computer-use control; create the stop file or kill the process to halt",
        });
        self.write_body(&body)
    }

    /// ADR-625: progress bubble state, rewritten before
    /// each mutating action so an observer sees which
    /// action of how many is about to run and its bounded
    /// intent label, never typed text.
    fn write_progress(
        &self,
        action_index: usize,
        action_count: usize,
        intent: &str,
    ) -> Result<(), ComputerUseError> {
        if self.path.is_none() {
            return Ok(());
        }
        let body = serde_json::json!({
            "state": "live",
            "session_id": self.session_id,
            "app_name": self.app_name,
            "action_index": action_index,
            "action_count": action_count,
            "intent": intent,
            "note": "live computer-use control; create the stop file or kill the process to halt",
        });
        self.write_body(&body)
    }

    fn write_body(&self, body: &serde_json::Value) -> Result<(), ComputerUseError> {
        let Some(path) = &self.path else {
            return Ok(());
        };
        refuse_symlink_or_non_regular(path, "live indicator")?;
        std::fs::write(path, body.to_string()).map_err(|e| {
            ComputerUseError::DriverFailed(format!(
                "cannot write live indicator {}: {e}; live input refuses without its visible indicator",
                path.display()
            ))
        })
    }
}

impl Drop for IndicatorGuard {
    fn drop(&mut self) {
        if self.armed {
            let _ = self.write("stopped");
        }
    }
}

/// Focus guard (ADR-209): the proven target was checked once
/// before the batch, so a focus change mid-batch (a dialog, a
/// notification, the human alt-tabbing) received the remaining
/// clicks and typing unchecked, including into a password
/// window. Every capture and every injected action re-proves
/// focus first: same app as proven (title may change within
/// the app), still allowlisted, never unknown, never
/// sensitive. The check-to-inject window shrinks to one driver
/// call; it cannot vanish without OS-level focus locking.
struct FocusGuardDriver<'a> {
    inner: &'a mut dyn DesktopDriver,
    proven_app: String,
    allowed_apps: Vec<String>,
    allowed_domains: Vec<String>,
    indicator: IndicatorGuard,
    action_count: usize,
    executed: usize,
}

impl FocusGuardDriver<'_> {
    fn prove_focus(&self) -> Result<(), ComputerUseError> {
        let now = self.inner.active_target();
        let refuse = |why: String| {
            Err(ComputerUseError::DriverFailed(format!(
                "focus changed during live batch: {why}; refusing further input"
            )))
        };
        if unknown_target(&now) {
            return refuse(format!(
                "focused window is now unknown (app `{}` title `{}`)",
                now.app_name, now.window_title
            ));
        }
        if is_sensitive_target(&now) {
            return refuse(format!(
                "focused window `{}` in `{}` is now a sensitive credential/payment target",
                now.window_title, now.app_name
            ));
        }
        if !now
            .app_name
            .trim()
            .eq_ignore_ascii_case(self.proven_app.trim())
        {
            return refuse(format!(
                "focused app is now `{}`; the batch proved `{}`",
                now.app_name, self.proven_app
            ));
        }
        let policy = SafetyPolicy {
            allowed_apps: self.allowed_apps.clone(),
            allowed_domains: self.allowed_domains.clone(),
            ..SafetyPolicy::default()
        };
        if !policy.app_allowed(&now.app_name) {
            return refuse(format!("focused app `{}` is not allowlisted", now.app_name));
        }
        if !policy.domain_allowed(now.domain.as_deref()) {
            return refuse(format!(
                "focused domain `{}` is not allowlisted",
                now.domain.as_deref().unwrap_or("")
            ));
        }
        Ok(())
    }
}

impl DesktopDriver for FocusGuardDriver<'_> {
    fn capture_screenshot(&mut self) -> Result<ScreenshotFrame, ComputerUseError> {
        self.prove_focus()?;
        self.inner.capture_screenshot()
    }

    fn execute_action(&mut self, action: &ComputerAction) -> Result<(), ComputerUseError> {
        self.prove_focus()?;
        self.inner.execute_action(action)
    }

    fn execute_physical(
        &mut self,
        action: &ComputerAction,
        primary: Option<PhysicalPoint>,
        secondary: Option<PhysicalPoint>,
    ) -> Result<(), ComputerUseError> {
        self.prove_focus()?;
        // ADR-625: state progress before the mutating
        // action lands; a failed indicator write refuses
        // the input, like the initial live write.
        if action.tier() == crate::computer_use::ActionTier::Mutating {
            let intent = action_intent(
                action,
                primary.map(|p| (p.x, p.y)),
                secondary.map(|p| (p.x, p.y)),
            );
            self.indicator
                .write_progress(self.executed, self.action_count, &intent)?;
            self.executed += 1;
        }
        self.inner.execute_physical(action, primary, secondary)
    }

    fn active_target(&self) -> TargetContext {
        self.inner.active_target()
    }

    fn screen_bounds(&self) -> ScreenRect {
        self.inner.screen_bounds()
    }
}

/// A stated computer-use file that cannot bind where it
/// sits (ADR-426): at the workspace root, or under a
/// hyphen, case-variant, suffixed, or backup name inside
/// `.ai/`, in the flat shapes a cold agent guesses first.
/// The live boundary judged only the canonical path, so a
/// stated emergency stop there read as no stop at all and
/// the batch injected input beside it. Bounded per
/// directory like the other stated-file scans; a missing
/// or non-directory `.ai` states nothing inside it. Only
/// the documented canonical name is judged: a custom
/// stated path keeps its exact-path reading.
fn misplaced_stated_file_error(
    canonical: &Path,
    expected_name: &str,
    stems: &[&str],
    label: &str,
    advice: &str,
) -> Option<String> {
    const STATED_DIR_MAX_ENTRIES: usize = 8_192;
    if canonical.file_name().and_then(|name| name.to_str()) != Some(expected_name) {
        return None;
    }
    let parent = canonical.parent()?;
    if parent.as_os_str().is_empty() {
        return None;
    }
    let parent_is_ai = parent.file_name().and_then(|name| name.to_str()) == Some(".ai");
    let mut dirs: Vec<(PathBuf, bool)> = Vec::new();
    if parent_is_ai {
        if let Some(root) = parent.parent() {
            if !root.as_os_str().is_empty() {
                dirs.push((root.to_path_buf(), false));
            }
        }
    }
    dirs.push((parent.to_path_buf(), true));
    let mut unknown: Vec<String> = Vec::new();
    for (dir, binding) in dirs {
        if binding
            && parent_is_ai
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
                    "cannot judge stated {label} files in {}: {error}; \
                     fix it or move it aside and retry",
                    dir.display()
                ));
            }
        };
        let mut scanned = 0usize;
        for entry in entries {
            scanned += 1;
            if scanned > STATED_DIR_MAX_ENTRIES {
                return Some(format!(
                    "{} holds more than {STATED_DIR_MAX_ENTRIES} entries; \
                     refusing to judge it as {label} state",
                    dir.display()
                ));
            }
            let entry = match entry {
                Ok(entry) => entry,
                Err(error) => {
                    return Some(format!(
                        "cannot judge stated {label} files in {}: {error}; \
                         fix it or move it aside and retry",
                        dir.display()
                    ));
                }
            };
            let name = entry.file_name().to_string_lossy().into_owned();
            if binding && name == expected_name {
                continue;
            }
            let lower = name.to_ascii_lowercase();
            let cannot_bind = stems.iter().any(|stem| {
                lower == *stem
                    || lower.starts_with(&format!("{stem}."))
                    || lower == format!("{stem}~")
            });
            if cannot_bind {
                unknown.push(if binding && parent_is_ai {
                    format!(".ai/{name}")
                } else {
                    name
                });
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
        "{label} file(s) that cannot bind {shown}{more}; {advice}"
    ))
}

/// The stated emergency stop that cannot bind, if any
/// (ADR-426): refusing by name before any driver call is
/// the halt the operator stated, with the file named
/// instead of a batch that runs beside it.
fn misplaced_stop_error(stop_file: &Path) -> Option<String> {
    misplaced_stated_file_error(
        stop_file,
        "computer_use_stop",
        &["computer_use_stop", "computer-use-stop"],
        "emergency-stop",
        "the stop file is `.ai/computer_use_stop`; rename the stated file \
         there to halt, or remove it",
    )
}

/// Run one live batch through the same runner/policy gates as
/// dry-run, behind the explicit enable. See the module docs for
/// the gate order; every refusal is zero-execution.
pub fn run_live_batch(
    driver: &mut dyn DesktopDriver,
    enable: &LiveEnable,
    claimed_target: &TargetContext,
    actions: &[ComputerAction],
    aborted: &AtomicBool,
) -> Result<LiveReport, ComputerUseError> {
    if !enable.enabled {
        return Err(ComputerUseError::PolicyDenied(
            "live computer-use is not enabled for this session; dry-run is the default. Enable explicitly (CLI: --enable-live --allow-app <app>; MCP: enable_live:true with allowed_apps) to inject real OS input"
                .to_string(),
        ));
    }
    if enable.allowed_apps.iter().any(|a| a.trim().is_empty())
        || enable.allowed_domains.iter().any(|d| d.trim().is_empty())
    {
        return Err(ComputerUseError::PolicyDenied(
            "live computer-use allowlists must not contain blank entries; name each app/domain explicitly (CLI: --allow-app <app>; MCP: allowed_apps)".to_string(),
        ));
    }
    if enable.allowed_apps.iter().all(|a| a.trim().is_empty()) {
        return Err(ComputerUseError::PolicyDenied(
            "live computer-use needs a non-empty app allowlist (CLI: --allow-app <app>; MCP: allowed_apps); no app is implicitly allowed"
                .to_string(),
        ));
    }
    // ADR-426: a stated emergency stop that cannot bind
    // where it sits refuses by name before any driver
    // call, beside an absent canonical stop and beside a
    // present one alike: zero execution, zero
    // screenshots, and the stated file named instead of
    // a batch that injects input beside the operator's
    // stop.
    if let Some(stop_file) = &enable.stop_file {
        if let Some(error) = misplaced_stop_error(stop_file) {
            aborted.store(true, Ordering::SeqCst);
            return Err(ComputerUseError::PolicyDenied(error));
        }
    }
    // ADR-428: a stated live indicator or audit log that
    // cannot bind where it sits refuses by name before
    // any driver call, beside coherent canonical
    // receipts and beside none alike: running would
    // leave the stated copy claiming `live` after the
    // batch stopped, or holding an audit trail missing
    // the actions just receipted, read as the whole.
    if let Some(indicator_path) = &enable.indicator_path {
        if let Some(error) = misplaced_stated_file_error(
            indicator_path,
            "computer_use_live.json",
            &["computer_use_live.json", "computer-use-live.json"],
            "live-indicator",
            "the indicator is `.ai/computer_use_live.json`; move the stated \
             file there, or remove it",
        ) {
            aborted.store(true, Ordering::SeqCst);
            return Err(ComputerUseError::PolicyDenied(error));
        }
    }
    if let Some(audit_path) = &enable.audit_path {
        if let Some(error) = misplaced_stated_file_error(
            audit_path,
            "computer_use_audit.jsonl",
            &["computer_use_audit.jsonl", "computer-use-audit.jsonl"],
            "audit-log",
            "the audit log is `.ai/computer_use_audit.jsonl`; move the stated \
             file there, or remove it",
        ) {
            aborted.store(true, Ordering::SeqCst);
            return Err(ComputerUseError::PolicyDenied(error));
        }
    }
    let actual = driver.active_target();
    let bounds = driver.screen_bounds();
    let refuse = |reason: String| -> Result<LiveReport, ComputerUseError> {
        Ok(LiveReport {
            batch: BatchReport {
                executed: 0,
                stopped_reason: Some("denied".to_string()),
                audit: Vec::new(),
                in_takeover: false,
                verified_count: 0,
            },
            actual_target: actual.clone(),
            bounds,
            verdict: "denied".to_string(),
            reasons: vec![reason],
        })
    };
    if unknown_target(&actual) {
        return refuse(format!(
            "focused window is unknown (app `{}` title `{}`); live input fails closed until a named app window is focused",
            actual.app_name, actual.window_title
        ));
    }
    if !unknown_target(claimed_target)
        && !claimed_target
            .app_name
            .trim()
            .eq_ignore_ascii_case(actual.app_name.trim())
    {
        return refuse(format!(
            "claimed target app `{}` does not match the focused app `{}`; refusing to act on a different window than the plan states",
            claimed_target.app_name, actual.app_name
        ));
    }
    if is_sensitive_target(claimed_target) || is_sensitive_target(&actual) {
        // Credential/payment surface: human takeover, zero
        // execution, zero screenshots (the runner's takeover path
        // would also do this; stating it here keeps the driver
        // untouched even for a screenshot-only batch).
        let audit = actions
            .first()
            .map(|first| {
                vec![AuditEntry {
                    timestamp_ms: 0,
                    // ADR-302: the redacted JSON shape, never
                    // the Debug form - a Type/Keypress first
                    // action would otherwise write the secret
                    // itself into the audit log.
                    action: audit_action_json(first),
                    target_app: actual.app_name.clone(),
                    window_title: actual.window_title.clone(),
                    coordinates: None,
                    decision: "takeover_required".to_string(),
                    approver: None,
                    verified: false,
                    before_hash: None,
                    after_hash: None,
                    session_id: Some(enable.session_id.clone()),
                    action_index: Some(0),
                    action_count: Some(actions.len()),
                    intent: Some(action_intent(first, None, None)),
                    secondary_coordinates: None,
                    live: Some(true),
                }]
            })
            .unwrap_or_default();
        return Ok(LiveReport {
            batch: BatchReport {
                executed: 0,
                stopped_reason: Some("takeover_required".to_string()),
                audit,
                in_takeover: true,
                verified_count: 0,
            },
            actual_target: actual,
            bounds,
            verdict: "takeover_required".to_string(),
            reasons: vec![
                "sensitive credential/payment target requires human takeover; live input never types into password or payment fields"
                    .to_string(),
            ],
        });
    }
    let policy = SafetyPolicy {
        allowed_apps: enable.allowed_apps.clone(),
        allowed_domains: enable.allowed_domains.clone(),
        ..SafetyPolicy::default()
    };
    if !policy.app_allowed(&actual.app_name) {
        return refuse(format!(
            "focused app `{}` is not in the live allowlist {:?}; refusing",
            actual.app_name, enable.allowed_apps
        ));
    }
    // The proven target governs policy evaluation; the claimed
    // domain/field hint ride along only when the driver cannot see
    // them, and sensitivity was already checked on both.
    let mut target = actual.clone();
    if target.domain.is_none() {
        target.domain = claimed_target.domain.clone();
    }
    if target.field_hint.is_none() {
        target.field_hint = claimed_target.field_hint.clone();
    }
    target.is_password_or_payment =
        claimed_target.is_password_or_payment || actual.is_password_or_payment;

    if let Some(stop_file) = &enable.stop_file {
        if stop_file.exists() {
            aborted.store(true, Ordering::SeqCst);
        }
    }
    // The audit destination is proven writable-shaped before
    // anything executes (ADR-209): discovering a symlinked or
    // non-regular audit log after injecting input would leave
    // a live batch with no durable receipt.
    if let Some(audit_path) = &enable.audit_path {
        refuse_symlink_or_non_regular(audit_path, "audit log")?;
        if let Some(parent) = audit_path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent).map_err(|e| {
                    ComputerUseError::DriverFailed(format!(
                        "cannot create audit dir {}: {e}",
                        parent.display()
                    ))
                })?;
            }
        }
        refuse_symlink_or_non_regular(audit_path, "audit log")?;
    }
    let mut indicator = IndicatorGuard {
        path: enable.indicator_path.clone(),
        session_id: enable.session_id.clone(),
        app_name: actual.app_name.clone(),
        armed: false,
    };
    indicator.write("live")?;
    indicator.armed = true;

    // Emergency stop: poll the stop file and trip the runner's
    // kill-switch between actions. ADR-426: a stated stop
    // created mid-batch under a name that cannot bind trips
    // the same switch on a slower scan cadence, so the halt
    // the operator stated binds even when its name does not.
    let watcher_done = AtomicBool::new(false);
    let batch = std::thread::scope(|scope| {
        if let Some(stop_file) = &enable.stop_file {
            let done = &watcher_done;
            scope.spawn(move || {
                let mut polls = 0usize;
                while !done.load(Ordering::SeqCst) {
                    polls += 1;
                    if stop_file.exists()
                        || (polls.is_multiple_of(10) && misplaced_stop_error(stop_file).is_some())
                    {
                        aborted.store(true, Ordering::SeqCst);
                        break;
                    }
                    std::thread::sleep(Duration::from_millis(25));
                }
            });
        }
        let mut guarded = FocusGuardDriver {
            inner: driver,
            proven_app: actual.app_name.clone(),
            allowed_apps: enable.allowed_apps.clone(),
            allowed_domains: enable.allowed_domains.clone(),
            indicator: IndicatorGuard {
                path: enable.indicator_path.clone(),
                session_id: enable.session_id.clone(),
                app_name: actual.app_name.clone(),
                armed: false,
            },
            action_count: actions.len(),
            executed: 0,
        };
        let result = ComputerUseRunner::new()
            .with_live_session(&enable.session_id)
            .run_batch(
                &mut guarded,
                &policy,
                actions,
                &target,
                true,
                Some(if enable.approver.is_empty() {
                    "live-enable"
                } else {
                    enable.approver.as_str()
                }),
                aborted,
                &ScreenshotScale::uniform(1.0),
                &bounds,
            );
        watcher_done.store(true, Ordering::SeqCst);
        result
    });
    drop(indicator);
    let batch = batch?;
    if let Some(audit_path) = &enable.audit_path {
        append_audit_jsonl(audit_path, &batch.audit)?;
    }
    let verdict = match batch.stopped_reason.as_deref() {
        Some("takeover_required") => "takeover_required",
        Some("needs_approval") => "needs_approval",
        _ => "allowed",
    };
    // ADR-426: a stated stop that appeared mid-batch
    // under a name that cannot bind is named in the
    // report, never left as an unexplained abort or a
    // silent no-stop beside a finished batch.
    let mut reasons = Vec::new();
    if let Some(stop_file) = &enable.stop_file {
        if let Some(error) = misplaced_stop_error(stop_file) {
            reasons.push(error);
        }
    }
    Ok(LiveReport {
        batch,
        actual_target: actual,
        bounds,
        verdict: verdict.to_string(),
        reasons,
    })
}

/// Encode top-down BGRA pixels as a 32-bpp BMP, so a captured
/// frame is a viewable image receipt with zero dependencies.
pub fn bmp_encode(width: u32, height: u32, bgra_top_down: &[u8]) -> Vec<u8> {
    // Checked shape (ADR-209): dimensions come from the OS or
    // the X server, and an impossible frame must encode as
    // empty, never overflow-panic or resize toward gigabytes.
    // 256 MiB covers an 8K frame with room to spare.
    let Some(pixels) = (width as usize)
        .checked_mul(height as usize)
        .and_then(|n| n.checked_mul(4))
        .filter(|n| *n > 0 && *n <= 256 * 1024 * 1024)
    else {
        return Vec::new();
    };
    let mut out = Vec::with_capacity(54 + pixels);
    out.extend_from_slice(b"BM");
    out.extend_from_slice(&((54 + pixels) as u32).to_le_bytes());
    out.extend_from_slice(&[0, 0, 0, 0]);
    out.extend_from_slice(&54u32.to_le_bytes());
    out.extend_from_slice(&40u32.to_le_bytes());
    out.extend_from_slice(&(width as i32).to_le_bytes());
    // Negative height: top-down row order, matching the capture.
    out.extend_from_slice(&(-(height as i32)).to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&32u16.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&(pixels as u32).to_le_bytes());
    out.extend_from_slice(&[0u8; 16]);
    let take = pixels.min(bgra_top_down.len());
    out.extend_from_slice(&bgra_top_down[..take]);
    out.resize(54 + pixels, 0);
    out
}

/// Normalised key name for the mapping tables: lowercase, with
/// common aliases folded (`control` -> `ctrl`, `escape` -> `esc`).
pub fn normalize_key_name(name: &str) -> String {
    match name.trim().to_ascii_lowercase().as_str() {
        "control" => "ctrl".to_string(),
        "escape" => "esc".to_string(),
        "return" => "enter".to_string(),
        "del" => "delete".to_string(),
        "pgup" => "pageup".to_string(),
        "pgdn" => "pagedown".to_string(),
        "win" | "meta" | "cmd" | "command" => "super".to_string(),
        other => other.to_string(),
    }
}

/// Windows virtual-key code for a key name, `None` when unmapped
/// (the live driver fails closed naming the key, never guesses).
pub fn key_name_to_vk(name: &str) -> Option<u16> {
    let name = normalize_key_name(name);
    let vk = match name.as_str() {
        "backspace" => 0x08,
        "tab" => 0x09,
        "enter" => 0x0D,
        "shift" => 0x10,
        "ctrl" => 0x11,
        "alt" => 0x12,
        "pause" => 0x13,
        "capslock" => 0x14,
        "esc" => 0x1B,
        "space" => 0x20,
        "pageup" => 0x21,
        "pagedown" => 0x22,
        "end" => 0x23,
        "home" => 0x24,
        "left" => 0x25,
        "up" => 0x26,
        "right" => 0x27,
        "down" => 0x28,
        "insert" => 0x2D,
        "delete" => 0x2E,
        "super" => 0x5B,
        "f1" => 0x70,
        "f2" => 0x71,
        "f3" => 0x72,
        "f4" => 0x73,
        "f5" => 0x74,
        "f6" => 0x75,
        "f7" => 0x76,
        "f8" => 0x77,
        "f9" => 0x78,
        "f10" => 0x79,
        "f11" => 0x7A,
        "f12" => 0x7B,
        _ => {
            let mut chars = name.chars();
            match (chars.next(), chars.next()) {
                (Some(c), None) if c.is_ascii_alphanumeric() => c.to_ascii_uppercase() as u16,
                _ => return None,
            }
        }
    };
    Some(vk)
}

/// X11 keysym for a key name, `None` when unmapped.
pub fn key_name_to_keysym(name: &str) -> Option<u32> {
    let trimmed = name.trim();
    let mut chars = trimmed.chars();
    if let (Some(c), None) = (chars.next(), chars.next()) {
        if c.is_ascii_graphic() {
            return Some(c as u32);
        }
    }
    let name = normalize_key_name(name);
    let sym = match name.as_str() {
        "backspace" => 0xFF08,
        "tab" => 0xFF09,
        "enter" => 0xFF0D,
        "shift" => 0xFFE1,
        "ctrl" => 0xFFE3,
        "alt" => 0xFFE9,
        "pause" => 0xFF13,
        "capslock" => 0xFFE5,
        "esc" => 0xFF1B,
        "space" => 0x20,
        "pageup" => 0xFF55,
        "pagedown" => 0xFF56,
        "end" => 0xFF57,
        "home" => 0xFF50,
        "left" => 0xFF51,
        "up" => 0xFF52,
        "right" => 0xFF53,
        "down" => 0xFF54,
        "insert" => 0xFF63,
        "delete" => 0xFFFF,
        "super" => 0xFFEB,
        "f1" => 0xFFBE,
        "f2" => 0xFFBF,
        "f3" => 0xFFC0,
        "f4" => 0xFFC1,
        "f5" => 0xFFC2,
        "f6" => 0xFFC3,
        "f7" => 0xFFC4,
        "f8" => 0xFFC5,
        "f9" => 0xFFC6,
        "f10" => 0xFFC7,
        "f11" => 0xFFC8,
        "f12" => 0xFFC9,
        _ => {
            let mut chars = name.chars();
            match (chars.next(), chars.next()) {
                (Some(c), None) if c.is_ascii_graphic() => c as u32,
                _ => return None,
            }
        }
    };
    Some(sym)
}

/// Scroll notches for a delta: 1.0 is one wheel notch, capped so a
/// validated-but-astronomical delta cannot spin a live surface
/// forever. `None` past the live cap (fail closed).
pub fn scroll_notches(delta: f64) -> Option<i32> {
    if !delta.is_finite() || delta.abs() > 1000.0 {
        return None;
    }
    Some(delta.round() as i32)
}

fn require_point(
    point: Option<PhysicalPoint>,
    action: &ComputerAction,
) -> Result<PhysicalPoint, ComputerUseError> {
    point.ok_or_else(|| {
        ComputerUseError::DriverFailed(format!(
            "live driver received {action:?} without a validated physical point"
        ))
    })
}

/// The platform live driver, or a fail-closed error naming why
/// this platform/session has none (macOS/Wayland/no DISPLAY).
pub fn live_driver() -> Result<Box<dyn DesktopDriver>, ComputerUseError> {
    #[cfg(windows)]
    {
        Ok(Box::new(WindowsDriver::new()?))
    }
    #[cfg(all(unix, not(target_os = "macos")))]
    {
        Ok(Box::new(x11::X11Driver::connect_from_env()?))
    }
    #[cfg(target_os = "macos")]
    {
        Err(ComputerUseError::DriverFailed(
            "live computer-use has no macOS driver yet (unverified platform); dry-run remains available"
                .to_string(),
        ))
    }
    #[cfg(not(any(windows, unix)))]
    {
        Err(ComputerUseError::DriverFailed(
            "live computer-use is not implemented for this platform; dry-run remains available"
                .to_string(),
        ))
    }
}

/// Windows live driver: Win32 `SendInput` for mouse/keyboard and
/// GDI `BitBlt` capture of the primary monitor. Zero dependencies:
/// the handful of user32/gdi32/kernel32 entry points are declared
/// directly. Compile-checked for `x86_64-pc-windows-msvc`; the
/// live Windows trial is pending (no Windows host in the build
/// environment) and is labelled as such wherever claimed.
#[cfg(windows)]
pub struct WindowsDriver {
    width: i32,
    height: i32,
}

#[cfg(windows)]
mod win32 {
    use std::ffi::c_void;

    pub type Handle = *mut c_void;
    pub const INPUT_MOUSE: u32 = 0;
    pub const INPUT_KEYBOARD: u32 = 1;
    pub const MOUSEEVENTF_MOVE: u32 = 0x0001;
    pub const MOUSEEVENTF_LEFTDOWN: u32 = 0x0002;
    pub const MOUSEEVENTF_LEFTUP: u32 = 0x0004;
    pub const MOUSEEVENTF_RIGHTDOWN: u32 = 0x0008;
    pub const MOUSEEVENTF_RIGHTUP: u32 = 0x0010;
    pub const MOUSEEVENTF_MIDDLEDOWN: u32 = 0x0020;
    pub const MOUSEEVENTF_MIDDLEUP: u32 = 0x0040;
    pub const MOUSEEVENTF_WHEEL: u32 = 0x0800;
    pub const MOUSEEVENTF_HWHEEL: u32 = 0x1000;
    pub const MOUSEEVENTF_ABSOLUTE: u32 = 0x8000;
    pub const KEYEVENTF_KEYUP: u32 = 0x0002;
    pub const KEYEVENTF_UNICODE: u32 = 0x0004;
    pub const SM_CXSCREEN: i32 = 0;
    pub const SM_CYSCREEN: i32 = 1;
    pub const SRCCOPY: u32 = 0x00CC_0020;
    pub const CAPTUREBLT: u32 = 0x4000_0000;
    pub const DIB_RGB_COLORS: u32 = 0;
    pub const BI_RGB: u32 = 0;
    pub const PROCESS_QUERY_LIMITED_INFORMATION: u32 = 0x1000;

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    pub struct MouseInput {
        pub dx: i32,
        pub dy: i32,
        pub mouse_data: u32,
        pub flags: u32,
        pub time: u32,
        pub extra_info: usize,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    pub struct KeybdInput {
        pub vk: u16,
        pub scan: u16,
        pub flags: u32,
        pub time: u32,
        pub extra_info: usize,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub union InputUnion {
        pub mouse: MouseInput,
        pub keyboard: KeybdInput,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct Input {
        pub kind: u32,
        pub union: InputUnion,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    pub struct BitmapInfoHeader {
        pub size: u32,
        pub width: i32,
        pub height: i32,
        pub planes: u16,
        pub bit_count: u16,
        pub compression: u32,
        pub size_image: u32,
        pub x_pels_per_meter: i32,
        pub y_pels_per_meter: i32,
        pub clr_used: u32,
        pub clr_important: u32,
    }

    #[link(name = "user32")]
    extern "system" {
        pub fn SendInput(count: u32, inputs: *const Input, size: i32) -> u32;
        pub fn GetSystemMetrics(index: i32) -> i32;
        pub fn GetForegroundWindow() -> Handle;
        pub fn GetWindowTextW(window: Handle, text: *mut u16, max: i32) -> i32;
        pub fn GetWindowThreadProcessId(window: Handle, process_id: *mut u32) -> u32;
        pub fn GetDC(window: Handle) -> Handle;
        pub fn ReleaseDC(window: Handle, dc: Handle) -> i32;
    }

    #[link(name = "gdi32")]
    extern "system" {
        pub fn CreateCompatibleDC(dc: Handle) -> Handle;
        pub fn CreateCompatibleBitmap(dc: Handle, width: i32, height: i32) -> Handle;
        pub fn SelectObject(dc: Handle, object: Handle) -> Handle;
        pub fn BitBlt(
            dest: Handle,
            x: i32,
            y: i32,
            width: i32,
            height: i32,
            src: Handle,
            src_x: i32,
            src_y: i32,
            rop: u32,
        ) -> i32;
        pub fn GetDIBits(
            dc: Handle,
            bitmap: Handle,
            start: u32,
            lines: u32,
            bits: *mut u8,
            info: *mut BitmapInfoHeader,
            usage: u32,
        ) -> i32;
        pub fn DeleteObject(object: Handle) -> i32;
        pub fn DeleteDC(dc: Handle) -> i32;
    }

    #[link(name = "kernel32")]
    extern "system" {
        pub fn OpenProcess(access: u32, inherit: i32, process_id: u32) -> Handle;
        pub fn QueryFullProcessImageNameW(
            process: Handle,
            flags: u32,
            path: *mut u16,
            size: *mut u32,
        ) -> i32;
        pub fn CloseHandle(handle: Handle) -> i32;
        pub fn GetLastError() -> u32;
    }
}

#[cfg(windows)]
impl WindowsDriver {
    pub fn new() -> Result<Self, ComputerUseError> {
        let (width, height) = unsafe {
            (
                win32::GetSystemMetrics(win32::SM_CXSCREEN),
                win32::GetSystemMetrics(win32::SM_CYSCREEN),
            )
        };
        if width <= 0 || height <= 0 {
            return Err(ComputerUseError::DriverFailed(
                "GetSystemMetrics reported no primary display".to_string(),
            ));
        }
        Ok(Self { width, height })
    }

    fn send(&self, inputs: &[win32::Input]) -> Result<(), ComputerUseError> {
        let sent = unsafe {
            win32::SendInput(
                inputs.len() as u32,
                inputs.as_ptr(),
                std::mem::size_of::<win32::Input>() as i32,
            )
        };
        if sent as usize != inputs.len() {
            return Err(ComputerUseError::DriverFailed(format!(
                "SendInput injected {sent} of {} events (last error {})",
                inputs.len(),
                unsafe { win32::GetLastError() }
            )));
        }
        Ok(())
    }

    fn mouse(&self, point: PhysicalPoint, flags: u32, data: u32) -> win32::Input {
        // Absolute coordinates are normalised to 0..=65535 over the
        // primary monitor.
        let nx = ((point.x.max(0) as i64) * 65535 / (self.width.max(1) as i64)) as i32;
        let ny = ((point.y.max(0) as i64) * 65535 / (self.height.max(1) as i64)) as i32;
        win32::Input {
            kind: win32::INPUT_MOUSE,
            union: win32::InputUnion {
                mouse: win32::MouseInput {
                    dx: nx,
                    dy: ny,
                    mouse_data: data,
                    flags: flags | win32::MOUSEEVENTF_ABSOLUTE,
                    time: 0,
                    extra_info: 0,
                },
            },
        }
    }

    fn button_flags(button: MouseButton) -> (u32, u32) {
        match button {
            MouseButton::Left => (win32::MOUSEEVENTF_LEFTDOWN, win32::MOUSEEVENTF_LEFTUP),
            MouseButton::Right => (win32::MOUSEEVENTF_RIGHTDOWN, win32::MOUSEEVENTF_RIGHTUP),
            MouseButton::Middle => (win32::MOUSEEVENTF_MIDDLEDOWN, win32::MOUSEEVENTF_MIDDLEUP),
        }
    }

    fn click(&self, button: MouseButton, point: PhysicalPoint) -> Result<(), ComputerUseError> {
        let (down, up) = Self::button_flags(button);
        self.send(&[
            self.mouse(point, win32::MOUSEEVENTF_MOVE, 0),
            self.mouse(point, down, 0),
            self.mouse(point, up, 0),
        ])
    }

    fn key(&self, vk: u16, up: bool) -> win32::Input {
        win32::Input {
            kind: win32::INPUT_KEYBOARD,
            union: win32::InputUnion {
                keyboard: win32::KeybdInput {
                    vk,
                    scan: 0,
                    flags: if up { win32::KEYEVENTF_KEYUP } else { 0 },
                    time: 0,
                    extra_info: 0,
                },
            },
        }
    }
}

#[cfg(windows)]
impl DesktopDriver for WindowsDriver {
    fn capture_screenshot(&mut self) -> Result<ScreenshotFrame, ComputerUseError> {
        unsafe {
            let screen_dc = win32::GetDC(std::ptr::null_mut());
            if screen_dc.is_null() {
                return Err(ComputerUseError::DriverFailed(
                    "GetDC(NULL) failed".to_string(),
                ));
            }
            let mem_dc = win32::CreateCompatibleDC(screen_dc);
            let bitmap = win32::CreateCompatibleBitmap(screen_dc, self.width, self.height);
            if mem_dc.is_null() || bitmap.is_null() {
                if !bitmap.is_null() {
                    win32::DeleteObject(bitmap);
                }
                if !mem_dc.is_null() {
                    win32::DeleteDC(mem_dc);
                }
                win32::ReleaseDC(std::ptr::null_mut(), screen_dc);
                return Err(ComputerUseError::DriverFailed(
                    "GDI capture allocation failed".to_string(),
                ));
            }
            let previous = win32::SelectObject(mem_dc, bitmap);
            let blitted = win32::BitBlt(
                mem_dc,
                0,
                0,
                self.width,
                self.height,
                screen_dc,
                0,
                0,
                win32::SRCCOPY | win32::CAPTUREBLT,
            );
            let mut pixels = vec![0u8; (self.width as usize) * (self.height as usize) * 4];
            let mut info = win32::BitmapInfoHeader {
                size: std::mem::size_of::<win32::BitmapInfoHeader>() as u32,
                width: self.width,
                height: -self.height,
                planes: 1,
                bit_count: 32,
                compression: win32::BI_RGB,
                ..Default::default()
            };
            let lines = if blitted != 0 {
                win32::GetDIBits(
                    mem_dc,
                    bitmap,
                    0,
                    self.height as u32,
                    pixels.as_mut_ptr(),
                    &mut info,
                    win32::DIB_RGB_COLORS,
                )
            } else {
                0
            };
            win32::SelectObject(mem_dc, previous);
            win32::DeleteObject(bitmap);
            win32::DeleteDC(mem_dc);
            win32::ReleaseDC(std::ptr::null_mut(), screen_dc);
            if lines != self.height {
                return Err(ComputerUseError::DriverFailed(format!(
                    "GDI capture read {lines} of {} lines",
                    self.height
                )));
            }
            Ok(ScreenshotFrame {
                width: self.width as u32,
                height: self.height as u32,
                bytes: bmp_encode(self.width as u32, self.height as u32, &pixels),
            })
        }
    }

    fn execute_action(&mut self, action: &ComputerAction) -> Result<(), ComputerUseError> {
        self.execute_physical(action, None, None)
    }

    fn execute_physical(
        &mut self,
        action: &ComputerAction,
        primary: Option<PhysicalPoint>,
        secondary: Option<PhysicalPoint>,
    ) -> Result<(), ComputerUseError> {
        match action {
            ComputerAction::Screenshot => Ok(()),
            ComputerAction::Move { .. } => {
                let point = require_point(primary, action)?;
                self.send(&[self.mouse(point, win32::MOUSEEVENTF_MOVE, 0)])
            }
            ComputerAction::Click { button, .. } => {
                self.click(*button, require_point(primary, action)?)
            }
            ComputerAction::DoubleClick { button, .. } => {
                let point = require_point(primary, action)?;
                self.click(*button, point)?;
                self.click(*button, point)
            }
            ComputerAction::Drag { .. } => {
                let from = require_point(primary, action)?;
                let to = require_point(secondary, action)?;
                let (down, up) = Self::button_flags(MouseButton::Left);
                let mut inputs = vec![
                    self.mouse(from, win32::MOUSEEVENTF_MOVE, 0),
                    self.mouse(from, down, 0),
                ];
                for step in 1..=10 {
                    let point = PhysicalPoint {
                        x: from.x + (to.x - from.x) * step / 10,
                        y: from.y + (to.y - from.y) * step / 10,
                    };
                    inputs.push(self.mouse(point, win32::MOUSEEVENTF_MOVE, 0));
                }
                inputs.push(self.mouse(to, up, 0));
                self.send(&inputs)
            }
            ComputerAction::Scroll { dx, dy, .. } => {
                let point = require_point(primary, action)?;
                let vertical = scroll_notches(*dy).ok_or_else(|| {
                    ComputerUseError::DriverFailed(format!(
                        "live scroll dy {dy} exceeds the 1000-notch live cap"
                    ))
                })?;
                let horizontal = scroll_notches(*dx).ok_or_else(|| {
                    ComputerUseError::DriverFailed(format!(
                        "live scroll dx {dx} exceeds the 1000-notch live cap"
                    ))
                })?;
                let mut inputs = vec![self.mouse(point, win32::MOUSEEVENTF_MOVE, 0)];
                if vertical != 0 {
                    // Positive dy scrolls down in action space;
                    // Win32 wheel data is positive up.
                    inputs.push(self.mouse(
                        point,
                        win32::MOUSEEVENTF_WHEEL,
                        (-vertical * 120) as u32,
                    ));
                }
                if horizontal != 0 {
                    inputs.push(self.mouse(
                        point,
                        win32::MOUSEEVENTF_HWHEEL,
                        (horizontal * 120) as u32,
                    ));
                }
                self.send(&inputs)
            }
            ComputerAction::Keypress { keys } => {
                let mut vks = Vec::with_capacity(keys.len());
                for key in keys {
                    vks.push(key_name_to_vk(key).ok_or_else(|| {
                        ComputerUseError::DriverFailed(format!(
                            "unmapped key name `{key}` for Windows live input; refusing to guess"
                        ))
                    })?);
                }
                let mut inputs: Vec<win32::Input> =
                    vks.iter().map(|vk| self.key(*vk, false)).collect();
                inputs.extend(vks.iter().rev().map(|vk| self.key(*vk, true)));
                self.send(&inputs)
            }
            ComputerAction::Type { text } => {
                let mut inputs = Vec::new();
                for unit in text.encode_utf16() {
                    for up in [false, true] {
                        inputs.push(win32::Input {
                            kind: win32::INPUT_KEYBOARD,
                            union: win32::InputUnion {
                                keyboard: win32::KeybdInput {
                                    vk: 0,
                                    scan: unit,
                                    flags: win32::KEYEVENTF_UNICODE
                                        | if up { win32::KEYEVENTF_KEYUP } else { 0 },
                                    time: 0,
                                    extra_info: 0,
                                },
                            },
                        });
                    }
                }
                self.send(&inputs)
            }
            ComputerAction::Wait { ms } => {
                std::thread::sleep(Duration::from_millis(*ms));
                Ok(())
            }
            ComputerAction::Takeover { .. } => Ok(()),
        }
    }

    fn active_target(&self) -> TargetContext {
        unsafe {
            let window = win32::GetForegroundWindow();
            if window.is_null() {
                return TargetContext {
                    app_name: String::new(),
                    window_title: String::new(),
                    ..TargetContext::default()
                };
            }
            let mut title_buf = [0u16; 512];
            let title_len = win32::GetWindowTextW(window, title_buf.as_mut_ptr(), 512);
            let title = if title_len > 0 {
                String::from_utf16_lossy(&title_buf[..title_len as usize])
            } else {
                String::new()
            };
            let mut process_id = 0u32;
            win32::GetWindowThreadProcessId(window, &mut process_id);
            let mut app_name = String::new();
            if process_id != 0 {
                let process =
                    win32::OpenProcess(win32::PROCESS_QUERY_LIMITED_INFORMATION, 0, process_id);
                if !process.is_null() {
                    let mut path_buf = [0u16; 1024];
                    let mut size = 1024u32;
                    if win32::QueryFullProcessImageNameW(
                        process,
                        0,
                        path_buf.as_mut_ptr(),
                        &mut size,
                    ) != 0
                    {
                        let path = String::from_utf16_lossy(&path_buf[..size as usize]);
                        app_name = path
                            .rsplit(['\\', '/'])
                            .next()
                            .unwrap_or_default()
                            .trim_end_matches(".exe")
                            .trim_end_matches(".EXE")
                            .to_string();
                    }
                    win32::CloseHandle(process);
                }
            }
            TargetContext {
                app_name,
                window_title: title,
                domain: None,
                field_hint: None,
                // The driver cannot prove the focused field type;
                // sensitivity gates on the claimed flag and on
                // title/app markers in run_live_batch.
                is_password_or_payment: false,
            }
        }
    }

    fn screen_bounds(&self) -> ScreenRect {
        ScreenRect {
            x: 0.0,
            y: 0.0,
            width: self.width as f64,
            height: self.height as f64,
        }
    }
}

/// Linux X11 live driver: the X11 wire protocol spoken directly
/// over the display socket (zero dependencies), XTEST fake input
/// for mouse/keyboard, `GetImage` for capture. Trial-verified
/// against a harmless Xvfb target; Wayland has no XTEST surface
/// and fails closed at connect (no DISPLAY / no XTEST).
#[cfg(all(unix, not(target_os = "macos")))]
pub mod x11 {
    use super::*;
    use std::cell::RefCell;
    use std::io::{Read, Write};
    use std::os::unix::net::UnixStream;

    const OP_INTERN_ATOM: u8 = 16;
    const OP_GET_PROPERTY: u8 = 20;
    const OP_GET_INPUT_FOCUS: u8 = 43;
    const OP_WARP_POINTER: u8 = 41;
    const OP_GET_IMAGE: u8 = 73;
    const OP_QUERY_EXTENSION: u8 = 98;
    const OP_GET_KEYBOARD_MAPPING: u8 = 101;
    const ATOM_WM_NAME: u32 = 39;
    const ATOM_WM_CLASS: u32 = 67;
    const EVENT_KEY_PRESS: u8 = 2;
    const EVENT_KEY_RELEASE: u8 = 3;
    const EVENT_BUTTON_PRESS: u8 = 4;
    const EVENT_BUTTON_RELEASE: u8 = 5;
    const EVENT_MOTION: u8 = 6;

    enum Stream {
        Unix(UnixStream),
        Tcp(std::net::TcpStream),
    }

    impl Read for Stream {
        fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
            match self {
                Stream::Unix(s) => s.read(buf),
                Stream::Tcp(s) => s.read(buf),
            }
        }
    }

    impl Write for Stream {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            match self {
                Stream::Unix(s) => s.write(buf),
                Stream::Tcp(s) => s.write(buf),
            }
        }
        fn flush(&mut self) -> std::io::Result<()> {
            match self {
                Stream::Unix(s) => s.flush(),
                Stream::Tcp(s) => s.flush(),
            }
        }
    }

    struct Conn {
        stream: Stream,
        sequence: u16,
        root: u32,
        width: u16,
        height: u16,
        min_keycode: u8,
        max_keycode: u8,
        xtest_opcode: u8,
        keyboard: Option<(u8, Vec<Vec<u32>>)>,
    }

    fn fail(message: impl Into<String>) -> ComputerUseError {
        ComputerUseError::DriverFailed(message.into())
    }

    fn pad4(len: usize) -> usize {
        (4 - (len % 4)) % 4
    }

    /// Read exactly `buf` inside one total deadline
    /// (ADR-223): the socket timeout is per read syscall, so
    /// a display trickling one byte inside the timeout
    /// resets it forever; checking the clock between reads
    /// bounds the whole transfer, however it is paced.
    pub(crate) fn read_exact_deadline(
        stream: &mut dyn Read,
        buf: &mut [u8],
        deadline: std::time::Instant,
    ) -> Result<(), ComputerUseError> {
        let mut filled = 0usize;
        while filled < buf.len() {
            if std::time::Instant::now() >= deadline {
                return Err(fail("X11 read exceeded its total deadline; failing closed"));
            }
            match stream.read(&mut buf[filled..]) {
                Ok(0) => {
                    return Err(fail(
                        "X11 read failed: unexpected end of stream; failing closed",
                    ));
                }
                Ok(n) => filled += n,
                Err(ref e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(fail(format!("X11 read failed: {e}"))),
            }
        }
        Ok(())
    }

    /// Read packets until the reply for `sequence`; X errors
    /// fail closed, events and stale replies are discarded but
    /// bounded (ADR-223): the per-read timeout alone let a
    /// hostile or broken display trickle event packets forever
    /// and hang the session, each read resetting the clock.
    /// Discards are capped by count and by stale-body size,
    /// and the whole awaited reply sits inside one 60 s
    /// deadline, so a trickling body cannot outlive it.
    pub(crate) fn read_reply(
        stream: &mut dyn Read,
        sequence: u16,
    ) -> Result<Vec<u8>, ComputerUseError> {
        read_reply_deadline(
            stream,
            sequence,
            std::time::Instant::now() + Duration::from_secs(60),
        )
    }

    pub(crate) fn read_reply_deadline(
        stream: &mut dyn Read,
        sequence: u16,
        deadline: std::time::Instant,
    ) -> Result<Vec<u8>, ComputerUseError> {
        let mut discarded = 0usize;
        loop {
            if discarded > 1024 {
                return Err(fail(
                    "X11 display sent over 1024 packets without the awaited reply; failing closed",
                ));
            }
            let mut head = [0u8; 32];
            read_exact_deadline(stream, &mut head, deadline)?;
            match head[0] {
                0 => {
                    return Err(fail(format!(
                        "X11 error code {} (major opcode {}, minor {})",
                        head[1],
                        head[10],
                        u16::from_le_bytes([head[8], head[9]])
                    )));
                }
                1 => {
                    let reply_sequence = u16::from_le_bytes([head[2], head[3]]);
                    let extra =
                        u32::from_le_bytes([head[4], head[5], head[6], head[7]]) as usize * 4;
                    // Bounded allocation (ADR-209): the length
                    // is server-supplied; a hostile or broken
                    // display must not make the client allocate
                    // gigabytes before a byte arrives. The cap
                    // matches bmp_encode's frame bound.
                    if extra > 256 * 1024 * 1024 {
                        return Err(fail(format!(
                            "X11 reply claims {extra} extra bytes, over the 256 MiB bound; failing closed"
                        )));
                    }
                    // A stale reply is discard, not data: this
                    // driver is synchronous, so a legitimate
                    // stale body is small. Refuse a large one
                    // before allocating or reading it, or a
                    // hostile display forces repeated 256 MiB
                    // allocations with 32-byte heads.
                    if reply_sequence != sequence && extra > 1024 * 1024 {
                        return Err(fail(format!(
                            "X11 stale reply claims {extra} extra bytes, over the 1 MiB discard bound; failing closed"
                        )));
                    }
                    let mut body = vec![0u8; extra];
                    if extra > 0 {
                        read_exact_deadline(stream, &mut body, deadline)?;
                    }
                    if reply_sequence == sequence {
                        let mut full = head.to_vec();
                        full.extend_from_slice(&body);
                        return Ok(full);
                    }
                    discarded += 1;
                }
                _ => discarded += 1,
            }
        }
    }

    impl Conn {
        fn send(&mut self, request: &[u8]) -> Result<u16, ComputerUseError> {
            self.stream
                .write_all(request)
                .and_then(|()| self.stream.flush())
                .map_err(|e| fail(format!("X11 write failed: {e}")))?;
            self.sequence = self.sequence.wrapping_add(1);
            Ok(self.sequence)
        }

        fn reply(&mut self, sequence: u16) -> Result<Vec<u8>, ComputerUseError> {
            read_reply(&mut self.stream, sequence)
        }

        fn request_reply(&mut self, request: &[u8]) -> Result<Vec<u8>, ComputerUseError> {
            let sequence = self.send(request)?;
            self.reply(sequence)
        }
        fn intern_atom(&mut self, name: &str) -> Result<u32, ComputerUseError> {
            let mut request = vec![OP_INTERN_ATOM, 1];
            let length = (2 + (name.len() + pad4(name.len())) / 4) as u16;
            request.extend_from_slice(&length.to_le_bytes());
            request.extend_from_slice(&(name.len() as u16).to_le_bytes());
            request.extend_from_slice(&[0, 0]);
            request.extend_from_slice(name.as_bytes());
            request.resize(request.len() + pad4(name.len()), 0);
            let reply = self.request_reply(&request)?;
            Ok(u32::from_le_bytes([
                reply[8], reply[9], reply[10], reply[11],
            ]))
        }

        fn get_property(&mut self, window: u32, property: u32) -> Option<Vec<u8>> {
            let mut request = vec![OP_GET_PROPERTY, 0];
            request.extend_from_slice(&6u16.to_le_bytes());
            request.extend_from_slice(&window.to_le_bytes());
            request.extend_from_slice(&property.to_le_bytes());
            request.extend_from_slice(&0u32.to_le_bytes()); // AnyPropertyType
            request.extend_from_slice(&0u32.to_le_bytes()); // offset
            request.extend_from_slice(&256u32.to_le_bytes()); // length (4-byte units)
            let reply = self.request_reply(&request).ok()?;
            let format = reply[1];
            // ADR-223: only the wire formats exist; anything
            // else mis-sizes the value slice below.
            if !matches!(format, 8 | 16 | 32) {
                return None;
            }
            let value_len =
                u32::from_le_bytes([reply[16], reply[17], reply[18], reply[19]]) as usize;
            let bytes = value_len.saturating_mul(format as usize / 8);
            Some(reply[32..32 + bytes.min(reply.len() - 32)].to_vec())
        }

        fn fake_input(
            &mut self,
            event_type: u8,
            detail: u8,
            point: Option<PhysicalPoint>,
        ) -> Result<(), ComputerUseError> {
            let mut request = vec![self.xtest_opcode, 2];
            request.extend_from_slice(&9u16.to_le_bytes());
            request.push(event_type);
            request.push(detail);
            request.extend_from_slice(&[0, 0]);
            request.extend_from_slice(&0u32.to_le_bytes()); // CurrentTime
            request.extend_from_slice(&self.root.to_le_bytes());
            request.extend_from_slice(&[0u8; 8]);
            let (x, y) = point.map(|p| (p.x as i16, p.y as i16)).unwrap_or((0, 0));
            request.extend_from_slice(&x.to_le_bytes());
            request.extend_from_slice(&y.to_le_bytes());
            request.extend_from_slice(&[0u8; 8]);
            debug_assert_eq!(request.len(), 36);
            self.send(&request)?;
            Ok(())
        }

        fn warp(&mut self, point: PhysicalPoint) -> Result<(), ComputerUseError> {
            let mut request = vec![OP_WARP_POINTER, 0];
            request.extend_from_slice(&6u16.to_le_bytes());
            request.extend_from_slice(&0u32.to_le_bytes()); // src None
            request.extend_from_slice(&self.root.to_le_bytes());
            for value in [0i16, 0, 0, 0, point.x as i16, point.y as i16] {
                request.extend_from_slice(&value.to_le_bytes());
            }
            self.send(&request)?;
            Ok(())
        }

        fn keyboard(&mut self) -> Result<&(u8, Vec<Vec<u32>>), ComputerUseError> {
            if self.keyboard.is_none() {
                let count = self.max_keycode - self.min_keycode + 1;
                // Wire shape: opcode, pad, length, first-keycode,
                // count, pad (verified against Xvfb; first-keycode
                // in byte 1 earns BadValue).
                let mut request = vec![OP_GET_KEYBOARD_MAPPING, 0];
                request.extend_from_slice(&2u16.to_le_bytes());
                request.push(self.min_keycode);
                request.push(count);
                request.extend_from_slice(&[0, 0]);
                let reply = self.request_reply(&request)?;
                let per = reply[1] as usize;
                if per == 0 || per > 16 || reply.len() < 32 + count as usize * per * 4 {
                    return Err(fail(format!(
                        "X11 keyboard mapping reply is malformed (per {per}, {} bytes); failing closed",
                        reply.len()
                    )));
                }
                let mut rows = Vec::with_capacity(count as usize);
                for index in 0..count as usize {
                    let mut row = Vec::with_capacity(per);
                    for slot in 0..per {
                        let at = 32 + (index * per + slot) * 4;
                        row.push(u32::from_le_bytes([
                            reply[at],
                            reply[at + 1],
                            reply[at + 2],
                            reply[at + 3],
                        ]));
                    }
                    rows.push(row);
                }
                self.keyboard = Some((self.min_keycode, rows));
            }
            Ok(self.keyboard.as_ref().expect("keyboard just loaded"))
        }

        /// Keycode + shift requirement for a keysym.
        fn keycode_for(&mut self, keysym: u32) -> Result<(u8, bool), ComputerUseError> {
            let (min, rows) = self.keyboard()?.clone();
            for (index, row) in rows.iter().enumerate() {
                if row.first() == Some(&keysym) {
                    return Ok((min + index as u8, false));
                }
            }
            for (index, row) in rows.iter().enumerate() {
                if row.get(1) == Some(&keysym) {
                    return Ok((min + index as u8, true));
                }
            }
            Err(fail(format!(
                "keysym {keysym:#x} has no keycode on this X11 keyboard; refusing to guess"
            )))
        }

        fn press_keysym(
            &mut self,
            keysym: u32,
            down: bool,
            shift_held: &mut bool,
        ) -> Result<(), ComputerUseError> {
            let (keycode, needs_shift) = self.keycode_for(keysym)?;
            if needs_shift && down && !*shift_held {
                let (shift_code, _) = self.keycode_for(0xFFE1)?;
                self.fake_input(EVENT_KEY_PRESS, shift_code, None)?;
                *shift_held = true;
            }
            self.fake_input(
                if down {
                    EVENT_KEY_PRESS
                } else {
                    EVENT_KEY_RELEASE
                },
                keycode,
                None,
            )?;
            if needs_shift && !down && *shift_held {
                let (shift_code, _) = self.keycode_for(0xFFE1)?;
                self.fake_input(EVENT_KEY_RELEASE, shift_code, None)?;
                *shift_held = false;
            }
            Ok(())
        }
    }

    /// Parse `DISPLAY` into (host, display number).
    pub(crate) fn parse_display(value: &str) -> Option<(String, u32)> {
        let (host, rest) = value.rsplit_once(':')?;
        let (number, screen) = match rest.split_once('.') {
            Some((number, screen)) => (number, Some(screen)),
            None => (rest, None),
        };
        // Digits only, bounded (ADR-209): `6000 + number as u16`
        // wrapped a huge display number onto a different port,
        // and a signed or junk suffix parsed as a display.
        if number.is_empty() || !number.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
        if let Some(screen) = screen {
            if screen.is_empty() || !screen.bytes().all(|b| b.is_ascii_digit()) {
                return None;
            }
        }
        let number: u32 = number.parse().ok()?;
        if number > 1023 {
            return None;
        }
        // Bracketed IPv6 literal (`[2001:db8::1]:10`, the
        // DISPLAY grammar for v6): unwrap only a valid v6
        // address, or the resolver is handed the brackets
        // and a legitimate display fails while the
        // FamilyInternet6 cookie scoping stays unreachable
        // for literals. A bracketed non-address fails closed.
        let host = if host.starts_with('[') {
            let inner = host.strip_prefix('[')?.strip_suffix(']')?;
            inner.parse::<std::net::Ipv6Addr>().ok()?;
            inner.to_string()
        } else {
            host.to_string()
        };
        Some((host, number))
    }

    /// MIT-MAGIC-COOKIE-1 from `~/.Xauthority` for this display,
    /// when present. Absent/unparseable means try without auth
    /// (the common local/Xvfb case); the server decides.
    /// The Xauthority file to read (ADR-222): absolute
    /// bases only. A relative or empty `XAUTHORITY`/`HOME`
    /// resolved against the launch directory, so a
    /// workspace-seeded `.Xauthority` cookie was read as
    /// the operator's and presented to the DISPLAY host,
    /// which may be a remote TCP X server. A malformed
    /// explicit `XAUTHORITY` reads nothing (no silent
    /// fallback to a different cookie); absent means try
    /// without auth, as before.
    pub(crate) fn xauthority_path_from(
        xauthority: Option<&std::ffi::OsStr>,
        home: Option<&std::ffi::OsStr>,
    ) -> Option<std::path::PathBuf> {
        if let Some(path) = xauthority {
            let path = std::path::PathBuf::from(path);
            return path.is_absolute().then_some(path);
        }
        let home = std::path::PathBuf::from(home?);
        home.is_absolute().then(|| home.join(".Xauthority"))
    }

    fn xauthority_cookie(
        display: u32,
        local_unix: bool,
        peer: Option<std::net::IpAddr>,
    ) -> Option<Vec<u8>> {
        let path = xauthority_path_from(
            std::env::var_os("XAUTHORITY").as_deref(),
            std::env::var_os("HOME").as_deref(),
        )?;
        // Bounded (ADR-209/214): a crafted XAUTHORITY must
        // not be read whole into memory; real files are
        // kilobytes. Canonicalize the operator/env-named path
        // and growth-cap the regular-file read (a FIFO
        // reports length 0 to the old metadata check).
        let canonical = path.canonicalize().ok()?;
        let data = va_core::router::read_bounded_bytes(&canonical, 1024 * 1024).ok()?;
        select_xauthority_cookie(&data, display, local_unix, peer)
    }

    /// Pick the cookie for exactly this display and transport
    /// (ADR-223). The old match ignored family and address and
    /// treated an empty display number as a wildcard, so the
    /// first MIT-MAGIC-COOKIE-1 in the file, minted for a
    /// different host or display, was presented to whatever
    /// DISPLAY named, including a remote TCP server. Now the
    /// number must match exactly and the entry must be
    /// FamilyWild (65535), FamilyLocal (256) for the unix
    /// socket or a loopback TCP peer (the SSH-forwarded
    /// `localhost:10` display, whose entry is `unix:10`), or
    /// FamilyInternet/Internet6 (0/6) whose address is the
    /// actually connected peer. Matching any resolved address
    /// instead would let a multi-address answer steer a
    /// cookie minted for one address to a server at another.
    /// The local hostname inside a FamilyLocal address is not
    /// checked (no dependency-free hostname source); that
    /// entry class is only presented over the unix socket or
    /// to a loopback peer, so it cannot leak off-box.
    pub(crate) fn select_xauthority_cookie(
        data: &[u8],
        display: u32,
        local_unix: bool,
        peer: Option<std::net::IpAddr>,
    ) -> Option<Vec<u8>> {
        // A v4-mapped peer is the v4 peer: canonicalise so
        // loopback and FamilyInternet matching see it as such.
        let peer = peer.map(|addr| match addr {
            std::net::IpAddr::V6(ip) => ip
                .to_ipv4_mapped()
                .map(std::net::IpAddr::V4)
                .unwrap_or(addr),
            std::net::IpAddr::V4(_) => addr,
        });
        let mut at = 0usize;
        let read_u16 = |data: &[u8], at: &mut usize| -> Option<usize> {
            let value = u16::from_be_bytes([*data.get(*at)?, *data.get(*at + 1)?]) as usize;
            *at += 2;
            Some(value)
        };
        let read_bytes = |data: &[u8], at: &mut usize| -> Option<Vec<u8>> {
            let len = read_u16(data, at)?;
            let bytes = data.get(*at..*at + len)?.to_vec();
            *at += len;
            Some(bytes)
        };
        while at < data.len() {
            let family = read_u16(data, &mut at)?;
            let address = read_bytes(data, &mut at)?;
            let number = read_bytes(data, &mut at)?;
            let name = read_bytes(data, &mut at)?;
            let cookie = read_bytes(data, &mut at)?;
            if name != b"MIT-MAGIC-COOKIE-1"
                || number != display.to_string().as_bytes()
                || cookie.is_empty()
            {
                continue;
            }
            let scoped = family == 65535
                || ((local_unix || peer.is_some_and(|addr| addr.is_loopback())) && family == 256)
                || match peer {
                    Some(std::net::IpAddr::V4(ip)) => family == 0 && address == ip.octets(),
                    Some(std::net::IpAddr::V6(ip)) => family == 6 && address == ip.octets(),
                    None => false,
                };
            if scoped {
                return Some(cookie);
            }
        }
        None
    }

    pub struct X11Driver {
        conn: RefCell<Conn>,
    }

    impl X11Driver {
        pub fn connect_from_env() -> Result<Self, ComputerUseError> {
            let display = std::env::var("DISPLAY").map_err(|_| {
                fail("live computer-use on Linux needs an X11 DISPLAY (Wayland has no XTEST surface); none is set, failing closed")
            })?;
            Self::connect(&display)
        }

        pub fn connect(display: &str) -> Result<Self, ComputerUseError> {
            let (host, number) = parse_display(display)
                .ok_or_else(|| fail(format!("unparseable DISPLAY `{display}`; failing closed")))?;
            // ADR-223: bounded connect. TcpStream::connect
            // waited out the OS SYN budget (minutes) on a
            // black-holed DISPLAY host, and no write timeout
            // existed at all, so a display that accepted and
            // then stopped reading hung the session on the
            // setup write. Resolve, try at most 8 addresses
            // inside one 15 s deadline, and fail closed when
            // either timeout cannot be armed. Name resolution
            // itself is the std resolver and stays unbounded;
            // everything after it is not.
            let local = host.is_empty() || host == "unix";
            let mut peer: Option<std::net::IpAddr> = None;
            let mut stream = if local {
                Stream::Unix(
                    UnixStream::connect(format!("/tmp/.X11-unix/X{number}")).map_err(|e| {
                        fail(format!("cannot connect to X11 display {display}: {e}"))
                    })?,
                )
            } else {
                use std::net::ToSocketAddrs;
                let port = 6000 + number as u16;
                let resolved: Vec<std::net::SocketAddr> = (host.as_str(), port)
                    .to_socket_addrs()
                    .map_err(|e| fail(format!("cannot resolve X11 display {display}: {e}")))?
                    .take(8)
                    .collect();
                if resolved.is_empty() {
                    return Err(fail(format!(
                        "X11 display {display} resolved to no addresses; failing closed"
                    )));
                }
                let deadline = std::time::Instant::now() + Duration::from_secs(15);
                let mut last_error = None;
                let mut connected = None;
                for addr in &resolved {
                    let remaining = deadline.saturating_duration_since(std::time::Instant::now());
                    if remaining.is_zero() {
                        break;
                    }
                    match std::net::TcpStream::connect_timeout(addr, remaining) {
                        Ok(tcp) => {
                            connected = Some((tcp, addr.ip()));
                            break;
                        }
                        Err(e) => last_error = Some(e),
                    }
                }
                Stream::Tcp({
                    let (tcp, ip) = connected.ok_or_else(|| {
                        fail(format!(
                            "cannot connect to X11 display {display}: {}",
                            last_error
                                .map(|e| e.to_string())
                                .unwrap_or_else(|| "connect deadline exceeded".to_string())
                        ))
                    })?;
                    peer = Some(ip);
                    tcp
                })
            };
            let timeout = Some(Duration::from_secs(15));
            let armed = match &stream {
                Stream::Unix(s) => s
                    .set_read_timeout(timeout)
                    .and_then(|()| s.set_write_timeout(timeout)),
                Stream::Tcp(s) => s
                    .set_read_timeout(timeout)
                    .and_then(|()| s.set_write_timeout(timeout)),
            };
            armed.map_err(|e| {
                fail(format!(
                    "cannot arm X11 socket timeouts for {display}: {e}; failing closed"
                ))
            })?;
            let cookie = xauthority_cookie(number, local, peer);
            let (auth_name, auth_data): (&[u8], &[u8]) = match &cookie {
                Some(cookie) => (b"MIT-MAGIC-COOKIE-1", cookie.as_slice()),
                None => (b"", b""),
            };
            let mut setup = vec![b'l', 0];
            setup.extend_from_slice(&11u16.to_le_bytes());
            setup.extend_from_slice(&0u16.to_le_bytes());
            setup.extend_from_slice(&(auth_name.len() as u16).to_le_bytes());
            setup.extend_from_slice(&(auth_data.len() as u16).to_le_bytes());
            setup.extend_from_slice(&[0, 0]);
            setup.extend_from_slice(auth_name);
            setup.resize(setup.len() + pad4(auth_name.len()), 0);
            setup.extend_from_slice(auth_data);
            setup.resize(setup.len() + pad4(auth_data.len()), 0);
            stream
                .write_all(&setup)
                .and_then(|()| stream.flush())
                .map_err(|e| fail(format!("X11 setup write failed: {e}")))?;
            // One total deadline for the setup reads: a
            // trickling head/body resets only the per-read
            // timeout (ADR-223).
            let setup_deadline = std::time::Instant::now() + Duration::from_secs(15);
            let mut head = [0u8; 8];
            read_exact_deadline(&mut stream, &mut head, setup_deadline)
                .map_err(|e| fail(format!("X11 setup read failed: {e}")))?;
            if head[0] != 1 {
                let reason_len = head[1] as usize;
                let extra = u16::from_le_bytes([head[6], head[7]]) as usize * 4;
                let mut reason = vec![0u8; extra];
                let _ = read_exact_deadline(&mut stream, &mut reason, setup_deadline);
                return Err(fail(format!(
                    "X11 display {display} refused the connection: {}",
                    String::from_utf8_lossy(&reason[..reason_len.min(reason.len())])
                )));
            }
            let extra = u16::from_le_bytes([head[6], head[7]]) as usize * 4;
            let mut body = vec![0u8; extra];
            read_exact_deadline(&mut stream, &mut body, setup_deadline)
                .map_err(|e| fail(format!("X11 setup body read failed: {e}")))?;
            // Setup body: release(4) rid-base(4) rid-mask(4)
            // motion(4) vendor-len(2) max-req(2) roots(1) formats(1)
            // image-order(1) bitmap-order(1) scanline-unit(1)
            // scanline-pad(1) min-keycode(1) max-keycode(1) pad(4),
            // then vendor padded, formats*8, then roots.
            if body.len() < 32 {
                return Err(fail("X11 setup reply too short"));
            }
            let vendor_len = u16::from_le_bytes([body[16], body[17]]) as usize;
            let roots = body[20] as usize;
            let formats = body[21] as usize;
            let min_keycode = body[26];
            let max_keycode = body[27];
            if roots == 0 {
                return Err(fail("X11 display has no screens"));
            }
            if max_keycode < min_keycode {
                return Err(fail(format!(
                    "X11 setup keycode range {min_keycode}..={max_keycode} is inverted; failing closed"
                )));
            }
            let root_at = 32 + vendor_len + pad4(vendor_len) + formats * 8;
            if body.len() < root_at + 40 {
                return Err(fail("X11 setup root truncated"));
            }
            let root = u32::from_le_bytes([
                body[root_at],
                body[root_at + 1],
                body[root_at + 2],
                body[root_at + 3],
            ]);
            let width = u16::from_le_bytes([body[root_at + 20], body[root_at + 21]]);
            let height = u16::from_le_bytes([body[root_at + 22], body[root_at + 23]]);
            if width == 0 || height == 0 {
                return Err(fail(
                    "X11 display reports a zero-size screen; failing closed",
                ));
            }
            let mut conn = Conn {
                stream,
                sequence: 0,
                root,
                width,
                height,
                min_keycode,
                max_keycode,
                xtest_opcode: 0,
                keyboard: None,
            };
            // XTEST is mandatory for live input; absent means fail
            // closed, never a synthetic-event fallback apps ignore.
            let name = b"XTEST";
            let mut request = vec![OP_QUERY_EXTENSION, 0];
            request.extend_from_slice(
                &((2 + (name.len() + pad4(name.len())) / 4) as u16).to_le_bytes(),
            );
            request.extend_from_slice(&(name.len() as u16).to_le_bytes());
            request.extend_from_slice(&[0, 0]);
            request.extend_from_slice(name);
            request.resize(request.len() + pad4(name.len()), 0);
            let reply = conn.request_reply(&request)?;
            // QueryExtension reply: present at 8, major opcode at 9.
            if reply[8] == 0 {
                return Err(fail(
                    "X11 display has no XTEST extension; live input fails closed",
                ));
            }
            conn.xtest_opcode = reply[9];
            Ok(Self {
                conn: RefCell::new(conn),
            })
        }

        fn click(
            &self,
            conn: &mut Conn,
            button: MouseButton,
            point: PhysicalPoint,
        ) -> Result<(), ComputerUseError> {
            let detail = match button {
                MouseButton::Left => 1,
                MouseButton::Middle => 2,
                MouseButton::Right => 3,
            };
            conn.warp(point)?;
            conn.fake_input(EVENT_BUTTON_PRESS, detail, Some(point))?;
            conn.fake_input(EVENT_BUTTON_RELEASE, detail, Some(point))
        }
    }

    impl DesktopDriver for X11Driver {
        fn capture_screenshot(&mut self) -> Result<ScreenshotFrame, ComputerUseError> {
            let mut conn = self.conn.borrow_mut();
            let (root, width, height) = (conn.root, conn.width, conn.height);
            let mut request = vec![OP_GET_IMAGE, 2]; // ZPixmap
            request.extend_from_slice(&5u16.to_le_bytes());
            request.extend_from_slice(&root.to_le_bytes());
            request.extend_from_slice(&0i16.to_le_bytes());
            request.extend_from_slice(&0i16.to_le_bytes());
            request.extend_from_slice(&width.to_le_bytes());
            request.extend_from_slice(&height.to_le_bytes());
            request.extend_from_slice(&0xFFFF_FFFFu32.to_le_bytes());
            let reply = conn.request_reply(&request)?;
            let depth = reply[1];
            if depth != 24 && depth != 32 {
                return Err(fail(format!(
                    "X11 capture depth {depth} is not 24/32; failing closed"
                )));
            }
            let pixels = &reply[32..];
            let expected = width as usize * height as usize * 4;
            if pixels.len() < expected {
                return Err(fail(format!(
                    "X11 capture returned {} of {expected} pixel bytes",
                    pixels.len()
                )));
            }
            let mut bgra = pixels[..expected].to_vec();
            for alpha in bgra.iter_mut().skip(3).step_by(4) {
                *alpha = 255;
            }
            Ok(ScreenshotFrame {
                width: width as u32,
                height: height as u32,
                bytes: bmp_encode(width as u32, height as u32, &bgra),
            })
        }

        fn execute_action(&mut self, action: &ComputerAction) -> Result<(), ComputerUseError> {
            self.execute_physical(action, None, None)
        }

        fn execute_physical(
            &mut self,
            action: &ComputerAction,
            primary: Option<PhysicalPoint>,
            secondary: Option<PhysicalPoint>,
        ) -> Result<(), ComputerUseError> {
            let mut conn = self.conn.borrow_mut();
            match action {
                ComputerAction::Screenshot => Ok(()),
                ComputerAction::Move { .. } => conn.warp(require_point(primary, action)?),
                ComputerAction::Click { button, .. } => {
                    let point = require_point(primary, action)?;
                    self.click(&mut conn, *button, point)
                }
                ComputerAction::DoubleClick { button, .. } => {
                    let point = require_point(primary, action)?;
                    self.click(&mut conn, *button, point)?;
                    self.click(&mut conn, *button, point)
                }
                ComputerAction::Drag { .. } => {
                    let from = require_point(primary, action)?;
                    let to = require_point(secondary, action)?;
                    conn.warp(from)?;
                    conn.fake_input(EVENT_BUTTON_PRESS, 1, Some(from))?;
                    for step in 1..=10 {
                        let point = PhysicalPoint {
                            x: from.x + (to.x - from.x) * step / 10,
                            y: from.y + (to.y - from.y) * step / 10,
                        };
                        conn.warp(point)?;
                        conn.fake_input(EVENT_MOTION, 0, Some(point))?;
                    }
                    conn.fake_input(EVENT_BUTTON_RELEASE, 1, Some(to))
                }
                ComputerAction::Scroll { dx, dy, .. } => {
                    let point = require_point(primary, action)?;
                    let vertical = scroll_notches(*dy).ok_or_else(|| {
                        fail(format!(
                            "live scroll dy {dy} exceeds the 1000-notch live cap"
                        ))
                    })?;
                    let horizontal = scroll_notches(*dx).ok_or_else(|| {
                        fail(format!(
                            "live scroll dx {dx} exceeds the 1000-notch live cap"
                        ))
                    })?;
                    conn.warp(point)?;
                    // X11 wheel buttons: 4 up, 5 down, 6 left, 7 right.
                    let wheel = |conn: &mut Conn, button: u8, count: i32| {
                        for _ in 0..count {
                            conn.fake_input(EVENT_BUTTON_PRESS, button, Some(point))?;
                            conn.fake_input(EVENT_BUTTON_RELEASE, button, Some(point))?;
                        }
                        Ok::<(), ComputerUseError>(())
                    };
                    if vertical > 0 {
                        wheel(&mut conn, 5, vertical)?;
                    } else if vertical < 0 {
                        wheel(&mut conn, 4, -vertical)?;
                    }
                    if horizontal > 0 {
                        wheel(&mut conn, 7, horizontal)?;
                    } else if horizontal < 0 {
                        wheel(&mut conn, 6, -horizontal)?;
                    }
                    Ok(())
                }
                ComputerAction::Keypress { keys } => {
                    let mut keysyms = Vec::with_capacity(keys.len());
                    for key in keys {
                        keysyms.push(key_name_to_keysym(key).ok_or_else(|| {
                            fail(format!(
                                "unmapped key name `{key}` for X11 live input; refusing to guess"
                            ))
                        })?);
                    }
                    let mut shift_held = false;
                    for keysym in &keysyms {
                        conn.press_keysym(*keysym, true, &mut shift_held)?;
                    }
                    for keysym in keysyms.iter().rev() {
                        conn.press_keysym(*keysym, false, &mut shift_held)?;
                    }
                    Ok(())
                }
                ComputerAction::Type { text } => {
                    let mut shift_held = false;
                    for ch in text.chars() {
                        let keysym = match ch {
                            '\n' | '\r' => 0xFF0D,
                            '\t' => 0xFF09,
                            c if c.is_ascii_graphic() || c == ' ' => c as u32,
                            c => {
                                return Err(fail(format!(
                                    "X11 live type cannot map character {c:?} to a keysym; failing closed instead of typing a guess"
                                )));
                            }
                        };
                        conn.press_keysym(keysym, true, &mut shift_held)?;
                        conn.press_keysym(keysym, false, &mut shift_held)?;
                    }
                    Ok(())
                }
                ComputerAction::Wait { ms } => {
                    std::thread::sleep(Duration::from_millis(*ms));
                    Ok(())
                }
                ComputerAction::Takeover { .. } => Ok(()),
            }
        }

        fn active_target(&self) -> TargetContext {
            let unknown = TargetContext {
                app_name: String::new(),
                window_title: String::new(),
                domain: None,
                field_hint: None,
                is_password_or_payment: false,
            };
            let mut conn = self.conn.borrow_mut();
            let mut request = vec![OP_GET_INPUT_FOCUS, 0];
            request.extend_from_slice(&1u16.to_le_bytes());
            let Ok(reply) = conn.request_reply(&request) else {
                return unknown;
            };
            let focus = u32::from_le_bytes([reply[8], reply[9], reply[10], reply[11]]);
            // None (0), PointerRoot (1), and the root window itself
            // prove no focused app window.
            if focus <= 1 || focus == conn.root {
                return unknown;
            }
            let title = conn
                .intern_atom("_NET_WM_NAME")
                .ok()
                .and_then(|atom| conn.get_property(focus, atom))
                .or_else(|| conn.get_property(focus, ATOM_WM_NAME))
                .map(|bytes| String::from_utf8_lossy(&bytes).trim().to_string())
                .unwrap_or_default();
            let app_name = conn
                .get_property(focus, ATOM_WM_CLASS)
                .map(|bytes| {
                    let parts: Vec<String> = bytes
                        .split(|b| *b == 0)
                        .filter(|part| !part.is_empty())
                        .map(|part| String::from_utf8_lossy(part).to_string())
                        .collect();
                    // WM_CLASS is "instance\0class\0"; the class is
                    // the stable app identity.
                    parts
                        .get(1)
                        .or_else(|| parts.first())
                        .cloned()
                        .unwrap_or_default()
                })
                .unwrap_or_default();
            TargetContext {
                app_name,
                window_title: title,
                domain: None,
                field_hint: None,
                is_password_or_payment: false,
            }
        }

        fn screen_bounds(&self) -> ScreenRect {
            let conn = self.conn.borrow();
            ScreenRect {
                x: 0.0,
                y: 0.0,
                width: conn.width as f64,
                height: conn.height as f64,
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::computer_use::DryRunDriver;

    fn target(app: &str, title: &str) -> TargetContext {
        TargetContext {
            app_name: app.to_string(),
            window_title: title.to_string(),
            domain: None,
            field_hint: None,
            is_password_or_payment: false,
        }
    }

    fn enable(apps: &[&str]) -> LiveEnable {
        LiveEnable {
            enabled: true,
            allowed_apps: apps.iter().map(|a| a.to_string()).collect(),
            approver: "test".to_string(),
            session_id: "test-session".to_string(),
            ..LiveEnable::default()
        }
    }

    fn click() -> Vec<ComputerAction> {
        vec![ComputerAction::Click {
            button: MouseButton::Left,
            x: 10.0,
            y: 20.0,
        }]
    }

    #[cfg(all(unix, not(target_os = "macos")))]
    #[test]
    fn xauthority_bases_must_be_absolute() {
        // ADR-222: a relative/empty XAUTHORITY or HOME
        // read a workspace-seeded cookie as the operator's
        // and presented it to the DISPLAY host.
        use std::ffi::OsStr;
        let abs = std::env::temp_dir();
        assert_eq!(
            super::x11::xauthority_path_from(Some(abs.as_os_str()), None),
            Some(abs.clone())
        );
        assert_eq!(
            super::x11::xauthority_path_from(
                Some(OsStr::new(".Xauthority")),
                Some(abs.as_os_str())
            ),
            None,
            "malformed explicit XAUTHORITY reads nothing, no fallback"
        );
        assert_eq!(
            super::x11::xauthority_path_from(None, Some(OsStr::new(""))),
            None
        );
        assert_eq!(
            super::x11::xauthority_path_from(None, Some(abs.as_os_str())),
            Some(abs.join(".Xauthority"))
        );
    }

    #[cfg(all(unix, not(target_os = "macos")))]
    #[test]
    fn xauthority_cookie_is_scoped_to_display_and_host() {
        // ADR-223: family/address were ignored and an empty
        // number was a wildcard, so another host's cookie was
        // presented to a remote DISPLAY.
        fn entry(family: u16, addr: &[u8], number: &[u8], cookie: &[u8]) -> Vec<u8> {
            let mut out = family.to_be_bytes().to_vec();
            for field in [addr, number, b"MIT-MAGIC-COOKIE-1".as_slice(), cookie] {
                out.extend_from_slice(&(field.len() as u16).to_be_bytes());
                out.extend_from_slice(field);
            }
            out
        }
        let remote = std::net::IpAddr::from([203, 0, 113, 7]);
        let mut data = entry(0, &[192, 0, 2, 1], b"0", b"other-host");
        data.extend(entry(0, &[203, 0, 113, 7], b"", b"empty-number"));
        data.extend(entry(256, b"somehost", b"0", b"local-cookie"));
        // Remote peer: only an exact internet entry for the
        // connected peer counts; local/empty/other-host do
        // not, even if the other host was also resolved.
        assert_eq!(
            super::x11::select_xauthority_cookie(&data, 0, false, Some(remote)),
            None
        );
        let mut data2 = data.clone();
        data2.extend(entry(0, &[203, 0, 113, 7], b"0", b"right-cookie"));
        assert_eq!(
            super::x11::select_xauthority_cookie(&data2, 0, false, Some(remote)),
            Some(b"right-cookie".to_vec())
        );
        // Wrong display number never matches.
        assert_eq!(
            super::x11::select_xauthority_cookie(&data2, 1, false, Some(remote)),
            None
        );
        // Unix socket: the FamilyLocal entry is the scoped one.
        assert_eq!(
            super::x11::select_xauthority_cookie(&data, 0, true, None),
            Some(b"local-cookie".to_vec())
        );
        // Loopback TCP (SSH-forwarded localhost:10, entry
        // unix:10) is local too, v4-mapped included; the
        // cookie cannot leak off-box from a loopback peer.
        for loopback in [
            std::net::IpAddr::from([127, 0, 0, 1]),
            std::net::IpAddr::from([0, 0, 0, 0, 0, 0, 0, 1]),
            std::net::IpAddr::V6(std::net::Ipv6Addr::new(0, 0, 0, 0, 0, 0xffff, 0x7f00, 1)),
        ] {
            assert_eq!(
                super::x11::select_xauthority_cookie(&data, 0, false, Some(loopback)),
                Some(b"local-cookie".to_vec()),
                "{loopback}"
            );
        }
        // An empty scoped cookie is skipped, not presented
        // as auth that must fail ahead of a valid entry.
        let mut empty_first = entry(256, b"somehost", b"0", b"");
        empty_first.extend(entry(256, b"somehost", b"0", b"local-cookie"));
        assert_eq!(
            super::x11::select_xauthority_cookie(&empty_first, 0, true, None),
            Some(b"local-cookie".to_vec())
        );
        // FamilyWild matches any transport, exact number only.
        let wild = entry(65535, b"", b"0", b"wild-cookie");
        assert_eq!(
            super::x11::select_xauthority_cookie(&wild, 0, false, Some(remote)),
            Some(b"wild-cookie".to_vec())
        );
        // Bracketed IPv6 DISPLAY unwraps to the literal the
        // resolver and FamilyInternet6 scoping need; a
        // bracketed non-address fails closed.
        assert_eq!(
            super::x11::parse_display("[2001:db8::1]:10.0"),
            Some(("2001:db8::1".to_string(), 10))
        );
        assert_eq!(super::x11::parse_display("[not-an-address]:10"), None);
        assert_eq!(super::x11::parse_display(":0"), Some((String::new(), 0)));
    }

    #[cfg(all(unix, not(target_os = "macos")))]
    #[test]
    fn x11_reply_discards_are_bounded() {
        // ADR-223: a display trickling event packets forever
        // hung the session; each read reset the timeout.
        let mut flood = Vec::new();
        for _ in 0..1100 {
            flood.extend_from_slice(&[2u8; 32]); // event packet
        }
        let mut cursor = std::io::Cursor::new(flood);
        let err = super::x11::read_reply(&mut cursor, 1).unwrap_err();
        assert!(format!("{err:?}").contains("1024"), "{err:?}");
        // A reply after a few events still arrives.
        let mut ok = vec![2u8; 64];
        let mut reply = [0u8; 32];
        reply[0] = 1;
        reply[2..4].copy_from_slice(&7u16.to_le_bytes());
        ok.extend_from_slice(&reply);
        let mut cursor = std::io::Cursor::new(ok.clone());
        assert_eq!(super::x11::read_reply(&mut cursor, 7).unwrap().len(), 32);
        // A stale reply claiming a huge body is refused on
        // the head alone, before allocating or reading it.
        let mut stale = [0u8; 32];
        stale[0] = 1;
        stale[2..4].copy_from_slice(&9u16.to_le_bytes());
        stale[4..8].copy_from_slice(&(2 * 1024 * 1024u32 / 4).to_le_bytes());
        let mut cursor = std::io::Cursor::new(stale.to_vec());
        let err = super::x11::read_reply(&mut cursor, 7).unwrap_err();
        assert!(format!("{err:?}").contains("discard bound"), "{err:?}");
        // The total deadline bounds a trickling body that
        // resets only the per-read timeout: a past deadline
        // refuses even a ready reply.
        let mut cursor = std::io::Cursor::new(ok);
        let err = super::x11::read_reply_deadline(
            &mut cursor,
            7,
            std::time::Instant::now() - std::time::Duration::from_secs(1),
        )
        .unwrap_err();
        assert!(format!("{err:?}").contains("total deadline"), "{err:?}");
    }

    #[test]
    fn live_refuses_without_explicit_enable_or_allowlist() {
        let mut driver = DryRunDriver::new(target("notepad", "notes"));
        let aborted = AtomicBool::new(false);
        let err = run_live_batch(
            &mut driver,
            &LiveEnable::default(),
            &target("notepad", "notes"),
            &click(),
            &aborted,
        )
        .unwrap_err();
        assert!(err.to_string().contains("--enable-live"), "{err}");
        assert!(driver.executed.is_empty() && driver.captures == 0);

        let no_apps = LiveEnable {
            enabled: true,
            ..LiveEnable::default()
        };
        let err = run_live_batch(
            &mut driver,
            &no_apps,
            &target("notepad", "notes"),
            &click(),
            &aborted,
        )
        .unwrap_err();
        assert!(err.to_string().contains("allowlist"), "{err}");
        assert!(driver.executed.is_empty() && driver.captures == 0);
    }

    #[test]
    fn live_refuses_unknown_mismatched_and_unlisted_focus() {
        let aborted = AtomicBool::new(false);
        // Unknown focus: driver cannot prove what is focused.
        let mut driver = DryRunDriver::new(target("", ""));
        let report = run_live_batch(
            &mut driver,
            &enable(&["notepad"]),
            &target("notepad", "notes"),
            &click(),
            &aborted,
        )
        .unwrap();
        assert_eq!(report.verdict, "denied");
        assert!(
            report.reasons[0].contains("unknown"),
            "{:?}",
            report.reasons
        );
        assert!(driver.executed.is_empty() && driver.captures == 0);

        // Claimed app != focused app.
        let mut driver = DryRunDriver::new(target("browser", "example"));
        let report = run_live_batch(
            &mut driver,
            &enable(&["notepad", "browser"]),
            &target("notepad", "notes"),
            &click(),
            &aborted,
        )
        .unwrap();
        assert_eq!(report.verdict, "denied");
        assert!(
            report.reasons[0].contains("does not match"),
            "{:?}",
            report.reasons
        );
        assert!(driver.executed.is_empty());

        // Focused app not allowlisted.
        let mut driver = DryRunDriver::new(target("browser", "example"));
        let report = run_live_batch(
            &mut driver,
            &enable(&["notepad"]),
            &target("browser", "example"),
            &click(),
            &aborted,
        )
        .unwrap();
        assert_eq!(report.verdict, "denied");
        assert!(
            report.reasons[0].contains("allowlist"),
            "{:?}",
            report.reasons
        );
        assert!(driver.executed.is_empty());
    }

    #[test]
    fn live_sensitive_target_takeover_never_executes_or_screenshots() {
        let aborted = AtomicBool::new(false);
        for claimed in [
            TargetContext {
                is_password_or_payment: true,
                ..target("browser", "sign in")
            },
            target("browser", "enter your password"),
        ] {
            let mut driver = DryRunDriver::new(target("browser", "sign in"));
            let actions = vec![
                ComputerAction::Screenshot,
                ComputerAction::Type {
                    text: "hunter2".to_string(),
                },
            ];
            let report = run_live_batch(
                &mut driver,
                &enable(&["browser"]),
                &claimed,
                &actions,
                &aborted,
            )
            .unwrap();
            assert_eq!(report.verdict, "takeover_required");
            assert_eq!(report.batch.executed, 0);
            assert!(
                driver.executed.is_empty(),
                "no typing into credential fields"
            );
            assert_eq!(driver.captures, 0, "no screenshot of a sensitive surface");
        }
    }

    #[test]
    fn live_happy_path_receipts_indicator_and_audit() {
        let dir = std::env::temp_dir().join(format!("va-cu-live-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let indicator = dir.join("computer_use_live.json");
        let audit = dir.join("computer_use_audit.jsonl");
        let mut enable = enable(&["notepad"]);
        enable.indicator_path = Some(indicator.clone());
        enable.audit_path = Some(audit.clone());
        let mut driver = DryRunDriver::new(target("notepad", "notes"));
        let actions = vec![
            ComputerAction::Screenshot,
            ComputerAction::Click {
                button: MouseButton::Left,
                x: 10.0,
                y: 20.0,
            },
            ComputerAction::Type {
                text: "hello".to_string(),
            },
        ];
        let aborted = AtomicBool::new(false);
        let report = run_live_batch(
            &mut driver,
            &enable,
            &target("notepad", "notes"),
            &actions,
            &aborted,
        )
        .unwrap();
        assert_eq!(report.verdict, "allowed");
        assert_eq!(report.batch.executed, 3);
        assert_eq!(report.batch.verified_count, 3);
        assert_eq!(report.actual_target.app_name, "notepad");
        // Before/after hashes bracket the mutating actions.
        let click_entry = &report.batch.audit[1];
        assert!(click_entry.before_hash.is_some() && click_entry.after_hash.is_some());
        assert_ne!(click_entry.before_hash, click_entry.after_hash);
        // Indicator ends stopped; audit is appended and redacted.
        let status = std::fs::read_to_string(&indicator).unwrap();
        assert!(status.contains("\"stopped\""), "{status}");
        let audit_text = std::fs::read_to_string(&audit).unwrap();
        assert_eq!(audit_text.lines().count(), 3);
        assert!(
            !audit_text.contains("hello"),
            "typed text redacted: {audit_text}"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn live_emergency_stop_file_trips_kill_switch() {
        let dir = std::env::temp_dir().join(format!("va-cu-stop-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let stop = dir.join("STOP");
        std::fs::write(&stop, "stop").unwrap();
        let mut enable = enable(&["notepad"]);
        enable.stop_file = Some(stop);
        let mut driver = DryRunDriver::new(target("notepad", "notes"));
        let aborted = AtomicBool::new(false);
        let report = run_live_batch(
            &mut driver,
            &enable,
            &target("notepad", "notes"),
            &click(),
            &aborted,
        )
        .unwrap();
        assert_eq!(report.batch.stopped_reason.as_deref(), Some("aborted"));
        assert_eq!(report.batch.executed, 0);
        assert!(driver.executed.is_empty());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn live_misplaced_stop_file_refuses_instead_of_no_stop() {
        // ADR-426: a stated emergency stop outside the
        // canonical `.ai/computer_use_stop` path used to
        // read as no stop at all, so a live batch injected
        // input while the operator's stop sat at the root
        // or under a hyphen, case-variant, suffixed, or
        // backup name, and no surface named it.
        let dir = std::env::temp_dir().join(format!(
            "va-cu-stop-misplaced-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos()
        ));
        std::fs::create_dir_all(dir.join(".ai")).unwrap();
        let mut enable = enable(&["notepad"]);
        enable.stop_file = Some(dir.join(".ai").join("computer_use_stop"));
        std::fs::write(dir.join("notes.txt"), "stray").unwrap();
        std::fs::write(dir.join(".ai").join("notes.txt"), "stray").unwrap();
        for stated in [
            "computer_use_stop",
            "computer-use-stop.txt",
            ".ai/computer-use-stop",
            ".ai/Computer_Use_Stop",
            ".ai/computer_use_stop.txt",
            ".ai/computer_use_stop.bak",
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
            std::fs::write(dir.join(stated), "stop").unwrap();
            let mut driver = DryRunDriver::new(target("notepad", "notes"));
            let aborted = AtomicBool::new(false);
            let err = run_live_batch(
                &mut driver,
                &enable,
                &target("notepad", "notes"),
                &click(),
                &aborted,
            )
            .unwrap_err();
            assert!(
                err.to_string().contains(&format!("`{stated}`")),
                "{stated} -> {err}"
            );
            assert!(
                driver.executed.is_empty() && driver.captures == 0,
                "{stated}: zero execution, zero screenshots"
            );
            std::fs::remove_file(dir.join(stated)).unwrap();
        }
        // Beside the canonical stop the stated copy is
        // still named instead of silently riding the
        // canonical abort.
        std::fs::write(dir.join(".ai").join("computer_use_stop"), "stop").unwrap();
        std::fs::write(dir.join("computer_use_stop"), "stop").unwrap();
        let mut driver = DryRunDriver::new(target("notepad", "notes"));
        let aborted = AtomicBool::new(false);
        let err = run_live_batch(
            &mut driver,
            &enable,
            &target("notepad", "notes"),
            &click(),
            &aborted,
        )
        .unwrap_err();
        assert!(err.to_string().contains("`computer_use_stop`"), "{err}");
        assert!(driver.executed.is_empty() && driver.captures == 0);
        std::fs::remove_file(dir.join("computer_use_stop")).unwrap();
        // The canonical stop alone still trips the
        // kill-switch with zero execution.
        let mut driver = DryRunDriver::new(target("notepad", "notes"));
        let aborted = AtomicBool::new(false);
        let report = run_live_batch(
            &mut driver,
            &enable,
            &target("notepad", "notes"),
            &click(),
            &aborted,
        )
        .unwrap();
        assert_eq!(report.batch.stopped_reason.as_deref(), Some("aborted"));
        assert_eq!(report.batch.executed, 0);
        std::fs::remove_file(dir.join(".ai").join("computer_use_stop")).unwrap();
        // A folder wearing a misplaced name states a stop
        // too, and a custom stated stop path keeps its
        // exact-path reading with no guessed variants.
        std::fs::create_dir(dir.join(".ai").join("computer-use-stop")).unwrap();
        let mut driver = DryRunDriver::new(target("notepad", "notes"));
        let aborted = AtomicBool::new(false);
        let err = run_live_batch(
            &mut driver,
            &enable,
            &target("notepad", "notes"),
            &click(),
            &aborted,
        )
        .unwrap_err();
        assert!(err.to_string().contains("`.ai/computer-use-stop`"), "{err}");
        assert!(driver.executed.is_empty() && driver.captures == 0);
        let mut custom = enable.clone();
        custom.stop_file = Some(dir.join("STOP"));
        let mut driver = DryRunDriver::new(target("notepad", "notes"));
        let aborted = AtomicBool::new(false);
        let report = run_live_batch(
            &mut driver,
            &custom,
            &target("notepad", "notes"),
            &click(),
            &aborted,
        )
        .unwrap();
        assert_eq!(report.batch.executed, 1);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn live_misplaced_indicator_or_audit_refuses_instead_of_stale_receipts() {
        // ADR-428: a stated live indicator or audit log
        // outside its canonical `.ai/` path used to read
        // as no receipt at all, so a batch ran and wrote
        // the canonical files while the stated copy kept
        // claiming `live` after the batch stopped, or
        // kept an audit trail missing the actions just
        // receipted, and no surface named it.
        let dir = std::env::temp_dir().join(format!(
            "va-cu-receipts-misplaced-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos()
        ));
        std::fs::create_dir_all(dir.join(".ai")).unwrap();
        let indicator = dir.join(".ai").join("computer_use_live.json");
        let audit = dir.join(".ai").join("computer_use_audit.jsonl");
        std::fs::write(&indicator, "{\"state\":\"stopped\"}").unwrap();
        std::fs::write(&audit, "{\"action\":\"earlier\"}\n").unwrap();
        let mut enable = enable(&["notepad"]);
        enable.indicator_path = Some(indicator.clone());
        enable.audit_path = Some(audit.clone());
        std::fs::write(dir.join("notes.txt"), "stray").unwrap();
        std::fs::write(dir.join(".ai").join("notes.txt"), "stray").unwrap();
        for stated in [
            "computer_use_live.json",
            "computer-use-live.json",
            ".ai/computer-use-live.json",
            ".ai/Computer_Use_Live.JSON",
            ".ai/computer_use_live.json.bak",
            "computer_use_audit.jsonl",
            "computer-use-audit.jsonl",
            ".ai/computer-use-audit.jsonl",
            ".ai/Computer_Use_Audit.JSONL",
            ".ai/computer_use_audit.jsonl.bak",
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
            std::fs::write(dir.join(stated), "{\"state\":\"live\"}").unwrap();
            let mut driver = DryRunDriver::new(target("notepad", "notes"));
            let aborted = AtomicBool::new(false);
            let err = run_live_batch(
                &mut driver,
                &enable,
                &target("notepad", "notes"),
                &click(),
                &aborted,
            )
            .unwrap_err();
            assert!(
                err.to_string().contains(&format!("`{stated}`")),
                "{stated} -> {err}"
            );
            assert!(
                driver.executed.is_empty() && driver.captures == 0,
                "{stated}: zero execution, zero screenshots"
            );
            // The canonical receipts survive untouched:
            // no indicator rewrite, no audit append.
            assert_eq!(
                std::fs::read_to_string(&indicator).unwrap(),
                "{\"state\":\"stopped\"}",
                "{stated}"
            );
            assert_eq!(
                std::fs::read_to_string(&audit).unwrap(),
                "{\"action\":\"earlier\"}\n",
                "{stated}"
            );
            std::fs::remove_file(dir.join(stated)).unwrap();
        }
        // A folder wearing a misplaced name states a
        // receipt too.
        std::fs::create_dir(dir.join(".ai").join("computer-use-audit.jsonl")).unwrap();
        let mut driver = DryRunDriver::new(target("notepad", "notes"));
        let aborted = AtomicBool::new(false);
        let err = run_live_batch(
            &mut driver,
            &enable,
            &target("notepad", "notes"),
            &click(),
            &aborted,
        )
        .unwrap_err();
        assert!(
            err.to_string().contains("`.ai/computer-use-audit.jsonl`"),
            "{err}"
        );
        assert!(driver.executed.is_empty() && driver.captures == 0);
        std::fs::remove_dir(dir.join(".ai").join("computer-use-audit.jsonl")).unwrap();
        // Beside no canonical receipts, the stated copy
        // is named instead of a fresh canonical pair
        // silently starting beside it.
        std::fs::remove_file(&indicator).unwrap();
        std::fs::remove_file(&audit).unwrap();
        std::fs::write(dir.join("computer_use_live.json"), "{\"state\":\"live\"}").unwrap();
        let mut driver = DryRunDriver::new(target("notepad", "notes"));
        let aborted = AtomicBool::new(false);
        let err = run_live_batch(
            &mut driver,
            &enable,
            &target("notepad", "notes"),
            &click(),
            &aborted,
        )
        .unwrap_err();
        assert!(
            err.to_string().contains("`computer_use_live.json`"),
            "{err}"
        );
        assert!(driver.executed.is_empty() && driver.captures == 0);
        assert!(!indicator.exists() && !audit.exists());
        std::fs::remove_file(dir.join("computer_use_live.json")).unwrap();
        // Custom stated receipt paths keep their
        // exact-path reading with no guessed variants,
        // and the canonical pair alone still binds.
        let mut custom = enable.clone();
        custom.indicator_path = Some(dir.join("indicator.json"));
        custom.audit_path = Some(dir.join("audit.jsonl"));
        std::fs::write(dir.join("computer_use_live.json"), "{\"state\":\"live\"}").unwrap();
        let mut driver = DryRunDriver::new(target("notepad", "notes"));
        let aborted = AtomicBool::new(false);
        let report = run_live_batch(
            &mut driver,
            &custom,
            &target("notepad", "notes"),
            &click(),
            &aborted,
        )
        .unwrap();
        assert_eq!(report.batch.executed, 1);
        std::fs::remove_file(dir.join("computer_use_live.json")).unwrap();
        let mut driver = DryRunDriver::new(target("notepad", "notes"));
        let aborted = AtomicBool::new(false);
        let report = run_live_batch(
            &mut driver,
            &enable,
            &target("notepad", "notes"),
            &click(),
            &aborted,
        )
        .unwrap();
        assert_eq!(report.batch.executed, 1);
        assert!(std::fs::read_to_string(&indicator)
            .unwrap()
            .contains("\"stopped\""));
        assert_eq!(std::fs::read_to_string(&audit).unwrap().lines().count(), 1);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Driver whose focus flips to a password window after the
    /// first executed action (ADR-209 regression shape).
    struct FlippingDriver {
        inner: DryRunDriver,
        flip_after_execute: bool,
        checks: std::cell::Cell<usize>,
    }

    impl DesktopDriver for FlippingDriver {
        fn capture_screenshot(&mut self) -> Result<ScreenshotFrame, ComputerUseError> {
            self.inner.capture_screenshot()
        }
        fn execute_action(&mut self, action: &ComputerAction) -> Result<(), ComputerUseError> {
            self.inner.execute_action(action)
        }
        fn active_target(&self) -> TargetContext {
            let n = self.checks.get();
            self.checks.set(n + 1);
            let flipped = if self.flip_after_execute {
                !self.inner.executed.is_empty()
            } else {
                n >= 1
            };
            if flipped {
                target("browser", "enter your password")
            } else {
                target("notepad", "notes")
            }
        }
    }

    #[test]
    fn live_focus_drift_and_failed_before_capture_stop_input() {
        let aborted = AtomicBool::new(false);
        let two_clicks = vec![click()[0].clone(), click()[0].clone()];

        // Focus flips before the first capture: zero execution,
        // zero screenshots of the password window.
        let mut driver = FlippingDriver {
            inner: DryRunDriver::new(target("notepad", "notes")),
            flip_after_execute: false,
            checks: std::cell::Cell::new(0),
        };
        let report = run_live_batch(
            &mut driver,
            &enable(&["notepad", "browser"]),
            &target("notepad", "notes"),
            &two_clicks,
            &aborted,
        )
        .unwrap();
        assert_eq!(report.batch.executed, 0, "{:?}", report.batch);
        assert!(driver.inner.executed.is_empty() && driver.inner.captures == 0);
        assert!(
            report
                .batch
                .stopped_reason
                .as_deref()
                .is_some_and(|r| r.contains("focus changed")),
            "{:?}",
            report.batch.stopped_reason
        );

        // Focus flips after the first click: the after-capture is
        // refused and the second click never injects.
        let mut driver = FlippingDriver {
            inner: DryRunDriver::new(target("notepad", "notes")),
            flip_after_execute: true,
            checks: std::cell::Cell::new(0),
        };
        let report = run_live_batch(
            &mut driver,
            &enable(&["notepad", "browser"]),
            &target("notepad", "notes"),
            &two_clicks,
            &aborted,
        )
        .unwrap();
        assert_eq!(report.batch.executed, 1, "{:?}", report.batch);
        assert_eq!(driver.inner.executed.len(), 1);
        assert_eq!(
            report.batch.stopped_reason.as_deref(),
            Some("verification_failed")
        );

        // A failed before-capture stops the mutating action
        // instead of executing it without its receipt bracket.
        let mut driver = DryRunDriver::new(target("notepad", "notes"));
        driver.fail_on_capture_index = Some(0);
        let report = run_live_batch(
            &mut driver,
            &enable(&["notepad"]),
            &target("notepad", "notes"),
            &click(),
            &aborted,
        )
        .unwrap();
        assert_eq!(report.batch.executed, 0);
        assert!(driver.executed.is_empty());
        assert!(
            report
                .batch
                .stopped_reason
                .as_deref()
                .is_some_and(|r| r.contains("before-capture failed")),
            "{:?}",
            report.batch.stopped_reason
        );
    }

    #[cfg(unix)]
    #[test]
    fn live_symlinked_indicator_or_audit_refuses_before_input() {
        let aborted = AtomicBool::new(false);
        for which in ["indicator", "audit"] {
            let dir =
                std::env::temp_dir().join(format!("va-cu-symlink-{which}-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).unwrap();
            let victim = dir.join("victim.txt");
            std::fs::write(&victim, "keep me\n").unwrap();
            let link = dir.join("link.json");
            std::os::unix::fs::symlink(&victim, &link).unwrap();
            let mut enable = enable(&["notepad"]);
            if which == "indicator" {
                enable.indicator_path = Some(link);
            } else {
                enable.audit_path = Some(link);
            }
            let mut driver = DryRunDriver::new(target("notepad", "notes"));
            let err = run_live_batch(
                &mut driver,
                &enable,
                &target("notepad", "notes"),
                &click(),
                &aborted,
            )
            .unwrap_err();
            assert!(err.to_string().contains("symlink"), "{which}: {err}");
            assert!(
                driver.executed.is_empty() && driver.captures == 0,
                "{which}: zero input before the refusal"
            );
            assert_eq!(
                std::fs::read_to_string(&victim).unwrap(),
                "keep me\n",
                "{which}: victim untouched"
            );
            let _ = std::fs::remove_dir_all(&dir);
        }
        // Impossible BMP shapes encode empty, never panic/OOM.
        assert!(bmp_encode(0, 10, &[]).is_empty());
        assert!(bmp_encode(u32::MAX, u32::MAX, &[]).is_empty());
        assert!(bmp_encode(100_000, 100_000, &[]).is_empty());
    }

    #[test]
    fn key_tables_and_bmp_and_scroll_caps() {
        assert_eq!(key_name_to_vk("ctrl"), Some(0x11));
        assert_eq!(key_name_to_vk("Control"), Some(0x11));
        assert_eq!(key_name_to_vk("a"), Some(0x41));
        assert_eq!(key_name_to_vk("f5"), Some(0x74));
        assert_eq!(key_name_to_vk("banana"), None);
        assert_eq!(key_name_to_keysym("enter"), Some(0xFF0D));
        assert_eq!(key_name_to_keysym("A"), Some(0x41));
        assert_eq!(key_name_to_keysym("banana"), None);
        assert_eq!(scroll_notches(3.0), Some(3));
        assert_eq!(scroll_notches(-2.4), Some(-2));
        assert_eq!(scroll_notches(100_000.0), None);
        assert_eq!(scroll_notches(f64::NAN), None);
        let bmp = bmp_encode(2, 1, &[1, 2, 3, 255, 4, 5, 6, 255]);
        assert_eq!(&bmp[..2], b"BM");
        assert_eq!(bmp.len(), 54 + 8);
        assert_eq!(u32::from_le_bytes([bmp[2], bmp[3], bmp[4], bmp[5]]), 62);
    }
}
