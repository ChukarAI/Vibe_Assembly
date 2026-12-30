//! Integration tests for the Computer Use action protocol & safety core.
//! Public API only; the DryRunDriver never touches the OS.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use va_harness::computer_use::{
    append_audit_jsonl, from_jsonl, is_sensitive_target, parse_actions_value, parse_target_value,
    to_jsonl, to_physical, ActionTier, AppApprovalMode, AuditEntry, ComputerAction,
    ComputerUseError, ComputerUseRunner, DesktopDriver, DryRunDriver, MouseButton, PhysicalPoint,
    PolicyDecision, SafetyPolicy, ScreenPoint, ScreenRect, ScreenshotFrame, ScreenshotScale,
    TargetContext,
};

fn bounds() -> ScreenRect {
    ScreenRect {
        x: 0.0,
        y: 0.0,
        width: 1920.0,
        height: 1080.0,
    }
}

fn scale() -> ScreenshotScale {
    ScreenshotScale::uniform(1.0)
}

fn target() -> TargetContext {
    TargetContext {
        app_name: "TestApp".to_string(),
        window_title: "TestApp - document".to_string(),
        domain: None,
        field_hint: None,
        is_password_or_payment: false,
    }
}

/// Policy that allowlists TestApp (so gating, not denial, is exercised).
fn policy() -> SafetyPolicy {
    SafetyPolicy {
        allowed_apps: vec!["TestApp".to_string()],
        ..SafetyPolicy::default()
    }
}

fn click() -> ComputerAction {
    ComputerAction::Click {
        button: MouseButton::Left,
        x: 100.0,
        y: 200.0,
    }
}

fn run(
    driver: &mut DryRunDriver,
    policy: &SafetyPolicy,
    actions: &[ComputerAction],
    target: &TargetContext,
    approved: bool,
) -> Result<va_harness::computer_use::BatchReport, ComputerUseError> {
    let aborted = AtomicBool::new(false);
    ComputerUseRunner::new().run_batch(
        driver,
        policy,
        actions,
        target,
        approved,
        Some("tester"),
        &aborted,
        &scale(),
        &bounds(),
    )
}

// ---------- (a) coordinate conversion ----------

#[test]
fn to_physical_uniform_scale_exact() {
    let p = to_physical(
        ScreenPoint { x: 10.0, y: 20.0 },
        &ScreenshotScale::uniform(2.0),
        &bounds(),
    )
    .unwrap();
    assert_eq!(p, PhysicalPoint { x: 20, y: 40 });
}

#[test]
fn to_physical_fractional_rounding() {
    // round((10.4)*2)=21 (20.8), round((10.6)*1)=11
    let p = to_physical(
        ScreenPoint { x: 10.4, y: 10.6 },
        &ScreenshotScale {
            scale_x: 2.0,
            scale_y: 1.0,
        },
        &bounds(),
    )
    .unwrap();
    assert_eq!(p, PhysicalPoint { x: 21, y: 11 });
    // .5 rounds away from zero via f64::round
    let p = ScreenPoint { x: 2.5, y: 0.4 }
        .to_physical(&ScreenshotScale::uniform(1.0), &bounds())
        .unwrap();
    assert_eq!(p, PhysicalPoint { x: 3, y: 0 });
}

#[test]
fn to_physical_offset_bounds_origin() {
    let b = ScreenRect {
        x: 100.0,
        y: 50.0,
        width: 500.0,
        height: 400.0,
    };
    let p = to_physical(
        ScreenPoint { x: 110.0, y: 60.0 },
        &ScreenshotScale::uniform(2.0),
        &b,
    )
    .unwrap();
    assert_eq!(p, PhysicalPoint { x: 20, y: 20 });
    // The origin itself maps to (0,0); just left of it is out of bounds.
    assert_eq!(
        to_physical(ScreenPoint { x: 100.0, y: 50.0 }, &scale(), &b).unwrap(),
        PhysicalPoint { x: 0, y: 0 }
    );
    assert_eq!(
        to_physical(ScreenPoint { x: 99.9, y: 60.0 }, &scale(), &b),
        Err(ComputerUseError::OutOfBounds)
    );
}

#[test]
fn to_physical_rejects_out_of_bounds_and_negative() {
    for point in [
        ScreenPoint { x: 1920.0, y: 10.0 }, // far edge is exclusive
        ScreenPoint { x: 5000.0, y: 10.0 },
        ScreenPoint { x: 10.0, y: 1080.0 },
        ScreenPoint { x: -1.0, y: 10.0 },
        ScreenPoint { x: 10.0, y: -0.5 },
    ] {
        assert_eq!(
            to_physical(point, &scale(), &bounds()),
            Err(ComputerUseError::OutOfBounds),
            "point {point:?}"
        );
    }
}

#[test]
fn to_physical_rejects_non_finite_and_bad_scale_and_bounds() {
    for point in [
        ScreenPoint {
            x: f64::NAN,
            y: 1.0,
        },
        ScreenPoint {
            x: 1.0,
            y: f64::INFINITY,
        },
    ] {
        assert_eq!(
            to_physical(point, &scale(), &bounds()),
            Err(ComputerUseError::NonFinite)
        );
    }
    for bad_scale in [
        ScreenshotScale::uniform(0.0),
        ScreenshotScale::uniform(-2.0),
    ] {
        assert_eq!(
            to_physical(ScreenPoint { x: 1.0, y: 1.0 }, &bad_scale, &bounds()),
            Err(ComputerUseError::InvalidScale)
        );
    }
    assert_eq!(
        to_physical(
            ScreenPoint { x: 1.0, y: 1.0 },
            &ScreenshotScale::uniform(f64::NAN),
            &bounds()
        ),
        Err(ComputerUseError::NonFinite)
    );
    let bad_bounds = ScreenRect {
        x: 0.0,
        y: 0.0,
        width: 0.0,
        height: 100.0,
    };
    assert_eq!(
        to_physical(ScreenPoint { x: 1.0, y: 1.0 }, &scale(), &bad_bounds),
        Err(ComputerUseError::InvalidBounds)
    );
    let nan_bounds = ScreenRect {
        width: f64::NAN,
        ..bounds()
    };
    assert_eq!(
        to_physical(ScreenPoint { x: 1.0, y: 1.0 }, &scale(), &nan_bounds),
        Err(ComputerUseError::NonFinite)
    );
}

// ---------- (b) tier classification ----------

#[test]
fn tier_classification_for_every_variant() {
    let cases = [
        (ComputerAction::Screenshot, ActionTier::ReadOnly),
        (
            ComputerAction::Move { x: 1.0, y: 2.0 },
            ActionTier::ReadOnly,
        ),
        (ComputerAction::Wait { ms: 10 }, ActionTier::ReadOnly),
        (click(), ActionTier::Mutating),
        (
            ComputerAction::DoubleClick {
                button: MouseButton::Right,
                x: 1.0,
                y: 2.0,
            },
            ActionTier::Mutating,
        ),
        (
            ComputerAction::Drag {
                from_x: 0.0,
                from_y: 0.0,
                to_x: 5.0,
                to_y: 5.0,
            },
            ActionTier::Mutating,
        ),
        (
            ComputerAction::Scroll {
                x: 1.0,
                y: 2.0,
                dx: 0.0,
                dy: -3.0,
            },
            ActionTier::Mutating,
        ),
        (
            ComputerAction::Keypress {
                keys: vec!["ctrl".into(), "s".into()],
            },
            ActionTier::Mutating,
        ),
        (
            ComputerAction::Type { text: "hi".into() },
            ActionTier::Mutating,
        ),
        (
            ComputerAction::Takeover {
                reason: "secret".into(),
            },
            ActionTier::Mutating,
        ),
    ];
    for (action, tier) in cases {
        assert_eq!(action.tier(), tier, "action {action:?}");
    }
    assert!(ComputerAction::Takeover { reason: "x".into() }.is_takeover());
    assert!(!click().is_takeover());
}

#[test]
fn action_json_round_trip() {
    let action = click();
    let json = serde_json::to_string(&action).unwrap();
    assert!(json.contains("\"type\":\"click\""), "json: {json}");
    assert!(json.contains("\"button\":\"left\""), "json: {json}");
    let back: ComputerAction = serde_json::from_str(&json).unwrap();
    assert_eq!(back, action);
}

// ---------- (c) AskEveryTime gating ----------

#[test]
fn default_policy_is_ask_every_time() {
    let p = SafetyPolicy::default();
    assert_eq!(p.default_mode, AppApprovalMode::AskEveryTime);
    assert_eq!(p.mode_for("anything"), AppApprovalMode::AskEveryTime);
}

#[test]
fn mutating_batch_without_approval_executes_nothing() {
    let mut driver = DryRunDriver::new(target());
    let report = run(&mut driver, &policy(), &[click()], &target(), false).unwrap();
    assert_eq!(report.executed, 0);
    assert_eq!(report.stopped_reason.as_deref(), Some("needs_approval"));
    assert!(driver.executed.is_empty());
}

#[test]
fn mutating_batch_with_approval_executes() {
    let mut driver = DryRunDriver::new(target());
    let report = run(&mut driver, &policy(), &[click()], &target(), true).unwrap();
    assert_eq!(report.executed, 1);
    assert_eq!(driver.executed.len(), 1);
}

#[test]
fn readonly_batch_runs_without_approval() {
    let mut driver = DryRunDriver::new(target());
    let actions = vec![
        ComputerAction::Screenshot,
        ComputerAction::Move { x: 5.0, y: 5.0 },
        ComputerAction::Wait { ms: 10 },
    ];
    let report = run(&mut driver, &policy(), &actions, &target(), false).unwrap();
    assert_eq!(report.executed, 3);
    assert_eq!(report.stopped_reason, None);
}

#[test]
fn unknown_app_is_denied() {
    let p = policy();
    let mut unknown = target();
    unknown.app_name = "StrangerApp".to_string();
    assert_eq!(
        p.evaluate(&ComputerAction::Screenshot, &unknown),
        PolicyDecision::Denied
    );
    let pre = p.preflight(&[ComputerAction::Screenshot], &unknown);
    assert_eq!(pre.decision, PolicyDecision::Denied);
    let mut driver = DryRunDriver::new(unknown.clone());
    let err = run(
        &mut driver,
        &p,
        &[ComputerAction::Screenshot],
        &unknown,
        true,
    )
    .unwrap_err();
    assert!(matches!(err, ComputerUseError::PolicyDenied(_)), "{err}");
    assert!(driver.executed.is_empty());
    assert_eq!(driver.captures, 0);
}

#[test]
fn disabled_mode_denies_and_autorun_allows_mutating() {
    let mut disabled = policy();
    disabled
        .app_modes
        .insert("TestApp".into(), AppApprovalMode::Disabled);
    assert_eq!(
        disabled.evaluate(&ComputerAction::Screenshot, &target()),
        PolicyDecision::Denied
    );
    let mut auto = policy();
    auto.app_modes
        .insert("testapp".into(), AppApprovalMode::AutoRun); // case-insensitive key
    assert_eq!(auto.evaluate(&click(), &target()), PolicyDecision::Allowed);
    let mut driver = DryRunDriver::new(target());
    let report = run(&mut driver, &auto, &[click()], &target(), false).unwrap();
    assert_eq!(report.executed, 1);
}

// ---------- (d) domains ----------

#[test]
fn unknown_domain_denied_allowed_domain_passes() {
    let mut p = policy();
    p.allowed_domains = vec!["example.com".to_string()];
    let mut t = target();
    t.domain = Some("evil.example.org".to_string());
    assert_eq!(
        p.evaluate(&ComputerAction::Screenshot, &t),
        PolicyDecision::Denied
    );
    t.domain = Some("EXAMPLE.com".to_string()); // case-insensitive
    assert_eq!(
        p.evaluate(&ComputerAction::Screenshot, &t),
        PolicyDecision::Allowed
    );
    t.domain = None;
    assert_eq!(
        p.evaluate(&ComputerAction::Screenshot, &t),
        PolicyDecision::Allowed
    );
}

// ---------- (e) sensitive targets & takeover ----------

#[test]
fn sensitive_targets_require_takeover() {
    let p = policy();
    let mut t = target();
    t.is_password_or_payment = true;
    assert!(is_sensitive_target(&t));
    assert_eq!(
        p.preflight(&[ComputerAction::Screenshot], &t).decision,
        PolicyDecision::RequireTakeover
    );
    let mut driver = DryRunDriver::new(t.clone());
    let report = run(&mut driver, &p, &[ComputerAction::Screenshot], &t, true).unwrap();
    assert_eq!(report.executed, 0);
    assert!(report.in_takeover);
    assert_eq!(report.stopped_reason.as_deref(), Some("takeover_required"));
    assert_eq!(driver.captures, 0);

    let mut t2 = target();
    t2.field_hint = Some("Password".to_string());
    assert!(is_sensitive_target(&t2));
    let mut t3 = target();
    t3.window_title = "Checkout - Payment".to_string();
    assert!(is_sensitive_target(&t3));
    assert!(!is_sensitive_target(&target()));
}

#[test]
fn screenshot_during_takeover_is_skipped_and_never_captured() {
    let mut driver = DryRunDriver::new(target());
    let actions = vec![
        ComputerAction::Takeover {
            reason: "user enters credentials".into(),
        },
        ComputerAction::Screenshot,
    ];
    let report = run(&mut driver, &policy(), &actions, &target(), true).unwrap();
    assert!(report.in_takeover);
    assert_eq!(
        driver.captures, 0,
        "no screenshot may be captured in takeover"
    );
    let skipped = report
        .audit
        .iter()
        .find(|e| e.decision == "screenshot_skipped_takeover")
        .expect("skipped screenshot must be audited");
    assert!(!skipped.verified);
    assert_eq!(skipped.after_hash, None);
}

// ---------- (f) stop on first failure ----------

#[test]
fn batch_stops_on_first_driver_failure() {
    let mut driver = DryRunDriver::new(target()).with_failure_at(1);
    let actions = vec![
        ComputerAction::Move { x: 1.0, y: 1.0 },
        ComputerAction::Move { x: 2.0, y: 2.0 },
        ComputerAction::Move { x: 3.0, y: 3.0 },
    ];
    let report = run(&mut driver, &policy(), &actions, &target(), false).unwrap();
    assert_eq!(report.executed, 1);
    let reason = report.stopped_reason.expect("stop reason");
    assert!(reason.contains("driver_failed"), "reason: {reason}");
}

// ---------- (g) kill-switch ----------

struct AbortAfterFirst {
    inner: DryRunDriver,
    aborted: Arc<AtomicBool>,
    done: usize,
}

impl DesktopDriver for AbortAfterFirst {
    fn capture_screenshot(&mut self) -> Result<ScreenshotFrame, ComputerUseError> {
        self.inner.capture_screenshot()
    }
    fn execute_action(&mut self, action: &ComputerAction) -> Result<(), ComputerUseError> {
        let r = self.inner.execute_action(action);
        self.done += 1;
        if self.done >= 1 {
            self.aborted.store(true, Ordering::SeqCst);
        }
        r
    }
    fn active_target(&self) -> TargetContext {
        self.inner.active_target()
    }
}

#[test]
fn kill_switch_set_before_batch_executes_nothing() {
    let aborted = AtomicBool::new(true);
    let mut driver = DryRunDriver::new(target());
    let report = ComputerUseRunner::new()
        .run_batch(
            &mut driver,
            &policy(),
            &[ComputerAction::Move { x: 1.0, y: 1.0 }],
            &target(),
            false,
            None,
            &aborted,
            &scale(),
            &bounds(),
        )
        .unwrap();
    assert_eq!(report.executed, 0);
    assert_eq!(report.stopped_reason.as_deref(), Some("aborted"));
}

#[test]
fn kill_switch_mid_batch_stops_after_first_action() {
    let aborted = Arc::new(AtomicBool::new(false));
    let mut driver = AbortAfterFirst {
        inner: DryRunDriver::new(target()),
        aborted: Arc::clone(&aborted),
        done: 0,
    };
    let actions = vec![
        ComputerAction::Move { x: 1.0, y: 1.0 },
        ComputerAction::Move { x: 2.0, y: 2.0 },
        ComputerAction::Move { x: 3.0, y: 3.0 },
    ];
    let report = ComputerUseRunner::new()
        .run_batch(
            &mut driver,
            &policy(),
            &actions,
            &target(),
            false,
            None,
            &aborted,
            &scale(),
            &bounds(),
        )
        .unwrap();
    assert_eq!(report.executed, 1);
    assert_eq!(report.stopped_reason.as_deref(), Some("aborted"));
}

// ---------- (h) budgets ----------

#[test]
fn step_limit_is_a_pre_execution_error() {
    let mut p = policy();
    p.max_steps = 2;
    let mut driver = DryRunDriver::new(target());
    let actions = vec![
        ComputerAction::Move { x: 1.0, y: 1.0 },
        ComputerAction::Move { x: 2.0, y: 2.0 },
        ComputerAction::Move { x: 3.0, y: 3.0 },
    ];
    let err = run(&mut driver, &p, &actions, &target(), false).unwrap_err();
    assert_eq!(err, ComputerUseError::StepLimitExceeded);
    assert!(driver.executed.is_empty());
}

#[test]
fn cost_limit_stops_batch() {
    let mut p = policy();
    p.cost_per_action_micros = 100;
    p.max_cost_micros = 150;
    let mut driver = DryRunDriver::new(target());
    let actions = vec![click(), click(), click()];
    let report = run(&mut driver, &p, &actions, &target(), true).unwrap();
    assert_eq!(report.executed, 1);
    assert_eq!(report.stopped_reason.as_deref(), Some("cost_limit"));
}

#[test]
fn virtual_wait_duration_limit_stops_batch() {
    let mut p = policy();
    p.max_duration_ms = 1000;
    let mut driver = DryRunDriver::new(target());
    let actions = vec![
        ComputerAction::Wait { ms: 5000 },
        ComputerAction::Move { x: 1.0, y: 1.0 },
    ];
    let report = run(&mut driver, &p, &actions, &target(), false).unwrap();
    assert_eq!(report.stopped_reason.as_deref(), Some("duration_limit"));
    assert_eq!(
        report.executed, 0,
        "ADR-185: an over-budget wait is gated before execution, not counted"
    );
    assert!(driver.executed.is_empty());
}

#[test]
fn invalid_coordinates_fail_before_any_execution() {
    let mut driver = DryRunDriver::new(target());
    let actions = vec![
        ComputerAction::Move { x: 1.0, y: 1.0 },
        ComputerAction::Move { x: 99999.0, y: 1.0 },
    ];
    let err = run(&mut driver, &policy(), &actions, &target(), false).unwrap_err();
    assert_eq!(err, ComputerUseError::OutOfBounds);
    assert!(
        driver.executed.is_empty(),
        "pre-flight must precede execution"
    );
}

// ---------- (i) post-action verification ----------

#[test]
fn mutating_action_is_verified_with_differing_hashes() {
    let mut driver = DryRunDriver::new(target());
    let report = run(&mut driver, &policy(), &[click()], &target(), true).unwrap();
    assert_eq!(report.verified_count, 1);
    let entry = &report.audit[0];
    assert!(entry.verified);
    assert!(entry.before_hash.is_some());
    assert!(entry.after_hash.is_some());
    assert_ne!(entry.before_hash, entry.after_hash);
    assert_eq!(entry.coordinates, Some((100, 200)));
    assert_eq!(entry.target_app, "TestApp");
    assert_eq!(entry.approver.as_deref(), Some("tester"));
}

// ---------- (j) audit JSONL ----------

#[test]
fn audit_receipts_state_index_intent_secondary_and_live() {
    // ADR-625: receipts correlate and sequence: index,
    // count, bounded intent, drag secondary coordinates,
    // and live-vs-dry-run; legacy lines still load and
    // incoherent observability fields refuse.
    let mut driver = DryRunDriver::new(target());
    let actions = vec![
        ComputerAction::Drag {
            from_x: 10.0,
            from_y: 20.0,
            to_x: 300.0,
            to_y: 400.0,
        },
        ComputerAction::Type {
            text: "secret-value".to_string(),
        },
    ];
    let report = run(&mut driver, &policy(), &actions, &target(), true).unwrap();
    assert_eq!(report.audit.len(), 2);
    let drag = &report.audit[0];
    assert_eq!(drag.action_index, Some(0));
    assert_eq!(drag.action_count, Some(2));
    assert_eq!(drag.secondary_coordinates, Some((300, 400)));
    assert_eq!(drag.live, Some(false));
    assert_eq!(drag.intent.as_deref(), Some("drag (10,20)->(300,400)"));
    let typed = &report.audit[1];
    assert_eq!(typed.action_index, Some(1));
    assert_eq!(typed.intent.as_deref(), Some("type"));
    assert!(!typed.action.contains("secret-value"));
    // Legacy line without observability fields loads.
    let legacy = "{\"timestamp_ms\":1,\"action\":\"{\\\"type\\\":\\\"screenshot\\\"}\",\"target_app\":\"TestApp\",\"window_title\":\"Doc\",\"coordinates\":null,\"decision\":\"allowed\",\"approver\":null,\"verified\":true,\"before_hash\":null,\"after_hash\":42}";
    let entries = from_jsonl(legacy).unwrap();
    assert_eq!(entries[0].action_index, None);
    assert_eq!(entries[0].live, None);
    // Incoherent index/count refuses on load.
    let mut bad = report.audit[0].clone();
    bad.action_index = Some(2);
    assert!(from_jsonl(&to_jsonl(&[bad])).is_err());
}

#[test]
fn audit_jsonl_round_trip_and_append() {
    let entries = vec![
        AuditEntry {
            timestamp_ms: 12,
            action: "{\"type\":\"screenshot\"}".to_string(),
            target_app: "TestApp".to_string(),
            window_title: "Doc".to_string(),
            coordinates: None,
            decision: "allowed".to_string(),
            approver: None,
            verified: true,
            before_hash: None,
            after_hash: Some(42),
            session_id: None,
            action_index: None,
            action_count: None,
            intent: None,
            secondary_coordinates: None,
            live: None,
        },
        AuditEntry {
            timestamp_ms: 34,
            action: "{\"type\":\"click\",\"button\":\"left\",\"x\":3.0,\"y\":4.0}".to_string(),
            target_app: "TestApp".to_string(),
            window_title: "Doc".to_string(),
            coordinates: Some((3, 4)),
            decision: "allowed".to_string(),
            approver: Some("tester".to_string()),
            verified: true,
            before_hash: Some(1),
            after_hash: Some(2),
            session_id: None,
            action_index: None,
            action_count: None,
            intent: None,
            secondary_coordinates: None,
            live: None,
        },
    ];
    let text = to_jsonl(&entries);
    assert_eq!(text.lines().count(), 2);
    assert_eq!(from_jsonl(&text).unwrap(), entries);

    let path = std::env::temp_dir().join(format!(
        "va-computer-use-audit-test-{}.jsonl",
        std::process::id()
    ));
    let _ = std::fs::remove_file(&path);
    append_audit_jsonl(&path, &entries[..1]).unwrap();
    append_audit_jsonl(&path, &entries[1..]).unwrap();
    let read = std::fs::read_to_string(&path).unwrap();
    assert_eq!(from_jsonl(&read).unwrap(), entries);
    let _ = std::fs::remove_file(&path);
}

// ---------- (k) ADR-185 hostile dry-run shapes ----------

#[test]
fn strict_plan_shapes_refuse_unknown_fields() {
    // A typo'd/extra action field simulates a different batch than
    // stated; serde alone would ignore it.
    let err = parse_actions_value(&serde_json::json!([
        { "type": "click", "button": "left", "x": 1, "y": 2, "buton": "right" }
    ]))
    .unwrap_err();
    assert!(err.contains("buton"), "{err}");
    assert!(parse_actions_value(&serde_json::json!([{ "type": "screenshot", "x": 1 }])).is_err());
    assert!(parse_actions_value(&serde_json::json!([{ "type": "teleport" }])).is_err());
    assert!(parse_actions_value(&serde_json::json!({ "type": "screenshot" })).is_err());
    // A typo'd sensitive flag beside the real one is refused, never
    // silently dropped.
    assert!(parse_target_value(&serde_json::json!({
        "app_name": "TestApp", "window_title": "Doc", "domain": null,
        "field_hint": null, "is_password_or_payment": false,
        "is_password_or_paymentt": true
    }))
    .is_err());
    let ok = parse_actions_value(&serde_json::json!([{ "type": "wait", "ms": 5 }])).unwrap();
    assert_eq!(ok, vec![ComputerAction::Wait { ms: 5 }]);
}

#[test]
fn sensitive_markers_cover_passcode_app_and_domain_without_substring_false_positives() {
    let mut t = target();
    t.field_hint = Some("enter your passcode".to_string());
    assert!(is_sensitive_target(&t));
    let mut t = target();
    t.app_name = "Example Bank".to_string();
    assert!(is_sensitive_target(&t), "app name is target evidence");
    let mut t = target();
    t.domain = Some("checkout.example.com".to_string());
    assert!(is_sensitive_target(&t), "domain is target evidence");
    let mut t = target();
    t.field_hint = Some("enter PIN".to_string());
    assert!(is_sensitive_target(&t));
    // Short markers must not hide inside ordinary words.
    let mut t = target();
    t.window_title = "Pinterest - shipping labels".to_string();
    assert!(!is_sensitive_target(&t));
}

#[test]
fn case_variant_mode_duplicates_resolve_most_restrictive() {
    let mut p = policy();
    p.app_modes
        .insert("TestApp".to_string(), AppApprovalMode::AutoRun);
    p.app_modes
        .insert("testapp".to_string(), AppApprovalMode::Disabled);
    assert_eq!(p.mode_for("TESTAPP"), AppApprovalMode::Disabled);
    assert_eq!(
        p.evaluate(&click(), &target()),
        PolicyDecision::Denied,
        "the permissive spelling must not win by map order"
    );
    // Empty names are never allowlisted, even by empty entries.
    let mut p = SafetyPolicy {
        allowed_apps: vec![String::new()],
        allowed_domains: vec![String::new()],
        ..SafetyPolicy::default()
    };
    assert!(!p.app_allowed(""));
    assert!(!p.domain_allowed(Some("")));
    assert!(!p.app_allowed(" TestApp "));
    p.allowed_apps = vec![" TestApp ".to_string()];
    assert!(p.app_allowed("testapp"), "trimmed case-insensitive match");
}

#[test]
fn empty_batch_and_unbounded_magnitudes_fail_closed() {
    let mut driver = DryRunDriver::new(target());
    assert!(run(&mut driver, &policy(), &[], &target(), true).is_err());
    assert_eq!(
        policy().preflight(&[], &target()).decision,
        PolicyDecision::Denied
    );
    for action in [
        ComputerAction::Scroll {
            x: 1.0,
            y: 1.0,
            dx: 1e308,
            dy: 0.0,
        },
        ComputerAction::Keypress {
            keys: vec!["a".to_string(); 17],
        },
        ComputerAction::Keypress {
            keys: vec!["ctrl\n".to_string()],
        },
        ComputerAction::Type {
            text: "x".repeat(100_001),
        },
        ComputerAction::Takeover {
            reason: "  ".to_string(),
        },
    ] {
        assert!(
            action.validate(&scale(), &bounds()).is_err(),
            "{action:?} must refuse"
        );
    }
    // Cost arithmetic must not overflow-wrap into the budget.
    let mut p = policy();
    p.cost_per_action_micros = u64::MAX;
    p.max_cost_micros = u64::MAX;
    let mut driver = DryRunDriver::new(target());
    let report = run(&mut driver, &p, &[click(), click()], &target(), true).unwrap();
    assert_eq!(report.executed, 1);
    assert_eq!(report.stopped_reason.as_deref(), Some("cost_limit"));
}

#[test]
fn audit_log_redacts_typed_text_and_keys() {
    let mut driver = DryRunDriver::new(target());
    let actions = vec![
        ComputerAction::Type {
            text: "hunter2-secret".to_string(),
        },
        ComputerAction::Keypress {
            keys: vec!["h".to_string(), "u".to_string()],
        },
    ];
    let report = run(&mut driver, &policy(), &actions, &target(), true).unwrap();
    assert_eq!(report.executed, 2);
    let log = to_jsonl(&report.audit);
    assert!(!log.contains("hunter2"), "typed text leaked: {log}");
    assert!(log.contains("<redacted 14 chars>"), "{log}");
    assert!(log.contains("<redacted 2 keys>"), "{log}");
    // The driver still received the real actions.
    assert_eq!(driver.executed, actions);
}

#[test]
fn audit_entry_decision_verification_and_redaction_incoherence_fail_closed() {
    // ADR-302: the audit log is the receipt a human trusts after
    // live input. Writers leave exactly one story per entry:
    // verified only on an allowed screenshot/mutating action with
    // its after-hash (plus the before-hash for mutating), every
    // non-allowed decision unverified with no after-hash, typed
    // text/keys redacted, and takeover_required carrying no
    // approver, coordinates, or hashes. A crafted line stating
    // otherwise must refuse on load and on append, not read as a
    // verified, approved receipt nobody earned.
    let base = AuditEntry {
        timestamp_ms: 12,
        action: "{\"type\":\"click\",\"button\":\"left\",\"x\":3.0,\"y\":4.0}".to_string(),
        target_app: "TestApp".to_string(),
        window_title: "Doc".to_string(),
        coordinates: Some((3, 4)),
        decision: "allowed".to_string(),
        approver: Some("tester".to_string()),
        verified: true,
        before_hash: Some(1),
        after_hash: Some(2),
        session_id: None,
        action_index: None,
        action_count: None,
        intent: None,
        secondary_coordinates: None,
        live: None,
    };
    assert_eq!(
        from_jsonl(&to_jsonl(std::slice::from_ref(&base))).unwrap(),
        vec![base.clone()]
    );

    let mut cases: Vec<(AuditEntry, &str)> = Vec::new();
    let mut case = |entry: AuditEntry, needle: &'static str| cases.push((entry, needle));
    // Verified without the hashes that prove it.
    case(
        AuditEntry {
            after_hash: None,
            ..base.clone()
        },
        "verified",
    );
    case(
        AuditEntry {
            before_hash: None,
            ..base.clone()
        },
        "verified",
    );
    // A refused/skipped/failed entry claiming verification.
    for decision in [
        "takeover",
        "skipped_takeover",
        "driver_failed",
        "verification_failed",
        "duration_limit",
    ] {
        case(
            AuditEntry {
                decision: decision.to_string(),
                ..base.clone()
            },
            "verified",
        );
    }
    // Unknown decision vocabulary.
    case(
        AuditEntry {
            decision: "approved".to_string(),
            verified: false,
            before_hash: None,
            after_hash: None,
            ..base.clone()
        },
        "decision",
    );
    // Unverified entry carrying an after-hash, and a wait/move
    // claiming the verification only screenshots/mutating earn.
    case(
        AuditEntry {
            verified: false,
            ..base.clone()
        },
        "after_hash",
    );
    case(
        AuditEntry {
            action: "{\"type\":\"wait\",\"ms\":5}".to_string(),
            coordinates: None,
            verified: true,
            before_hash: None,
            after_hash: Some(2),
            ..base.clone()
        },
        "verified",
    );
    // Coordinates disagreeing with the action shape.
    case(
        AuditEntry {
            coordinates: None,
            ..base.clone()
        },
        "coordinates",
    );
    case(
        AuditEntry {
            action: "{\"type\":\"screenshot\"}".to_string(),
            coordinates: Some((3, 4)),
            before_hash: None,
            ..base.clone()
        },
        "coordinates",
    );
    // Unredacted typed text / keys in the durable record.
    case(
        AuditEntry {
            action: "{\"type\":\"type\",\"text\":\"hunter2\"}".to_string(),
            coordinates: None,
            ..base.clone()
        },
        "redacted",
    );
    case(
        AuditEntry {
            action: "{\"type\":\"keypress\",\"keys\":[\"h\",\"u\"]}".to_string(),
            coordinates: None,
            ..base.clone()
        },
        "redacted",
    );
    // takeover_required with an approver/coords/hashes/verified.
    case(
        AuditEntry {
            decision: "takeover_required".to_string(),
            ..base.clone()
        },
        "takeover_required",
    );
    // Blank approver is nobody.
    case(
        AuditEntry {
            approver: Some("  ".to_string()),
            ..base.clone()
        },
        "approver",
    );
    // Decision/action mismatch: duration_limit is a wait shape.
    case(
        AuditEntry {
            decision: "duration_limit".to_string(),
            verified: false,
            before_hash: None,
            after_hash: None,
            ..base.clone()
        },
        "duration_limit",
    );

    for (entry, needle) in &cases {
        let err = from_jsonl(&to_jsonl(std::slice::from_ref(entry))).unwrap_err();
        assert!(err.to_string().contains(needle), "case {entry:?}: {err}");
    }
    // Unknown fields refuse too (a stated field no reader resolves).
    let line = to_jsonl(std::slice::from_ref(&base)).replace(
        "\"timestamp_ms\":12",
        "\"timestamp_ms\":12,\"note\":\"forged\"",
    );
    assert!(from_jsonl(&line).is_err(), "{line}");
    // Append refuses the whole batch before writing anything.
    let path = std::env::temp_dir().join(format!(
        "va-computer-use-audit-incoherent-{}.jsonl",
        std::process::id()
    ));
    let _ = std::fs::remove_file(&path);
    let bad = AuditEntry {
        after_hash: None,
        ..base.clone()
    };
    assert!(append_audit_jsonl(&path, &[base.clone(), bad]).is_err());
    assert!(!path.exists(), "incoherent batch must write nothing");
    // Honest shapes still load: screenshot verified, wait allowed
    // unverified, mutating driver_failed with its before-hash,
    // takeover, and a legacy Debug-form takeover_required.
    let honest = vec![
        AuditEntry {
            action: "{\"type\":\"screenshot\"}".to_string(),
            coordinates: None,
            before_hash: None,
            ..base.clone()
        },
        AuditEntry {
            action: "{\"type\":\"wait\",\"ms\":5}".to_string(),
            coordinates: None,
            verified: false,
            before_hash: None,
            after_hash: None,
            ..base.clone()
        },
        AuditEntry {
            decision: "driver_failed".to_string(),
            verified: false,
            after_hash: None,
            ..base.clone()
        },
        AuditEntry {
            action: "{\"type\":\"takeover\",\"reason\":\"password field\"}".to_string(),
            coordinates: None,
            decision: "takeover".to_string(),
            verified: false,
            before_hash: None,
            after_hash: None,
            ..base.clone()
        },
        AuditEntry {
            action: "Screenshot".to_string(),
            coordinates: None,
            decision: "takeover_required".to_string(),
            approver: None,
            verified: false,
            before_hash: None,
            after_hash: None,
            ..base.clone()
        },
    ];
    assert_eq!(from_jsonl(&to_jsonl(&honest)).unwrap(), honest);
}
