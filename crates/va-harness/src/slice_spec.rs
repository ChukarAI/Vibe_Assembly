//! Recipe-style slice spec (ADR-147).
//!
//! Evaluated before building: the Boss plan already carried a
//! loose `verify` string (optional, unvalidated, silently
//! ignored when empty, persisted into later steps through
//! config mutation, never shown to the coder as the slice's
//! success criterion), recipes (ADR-086) carried guidance but
//! no success/retry terms, retry/escalation was harness-global
//! only (ADR-117/125/135 thresholds the Boss could not tune
//! per slice), the wire/sampling contract was a per-model
//! registry the slice never referenced (ADR-141), and the
//! termination contract was global and unnamed in the plan
//! (ADR-140). The genuine gap is the declared, enforced spec:
//! every accepted Boss plan now resolves to one `SliceSpec`
//! carrying an explicit success check, a retry/escalation
//! policy, a wire-contract reference, and a termination-
//! contract reference. The Boss may declare the success check
//! and the retry policy; the two contract references are
//! stamped by the harness from the resolved code model and
//! the standing termination contract — the Boss may echo them
//! but a mismatched echo is a structured denial, so a plan
//! can never claim a contract the harness will not apply.
//! Parsing is fail-closed: unknown keys, an empty/overlong/
//! control- or spoof-bearing success check (either spelling:
//! `spec.success` and legacy `verify` declare the same gate
//! command under one rule, ADR-318), an unknown retry
//! policy, or a `spec.success` that disagrees with the legacy
//! `verify` field are denials with the sanctioned shape
//! named, never silently ignored. `verify` is legacy: still
//! accepted alone
//! (back-compat), deprecated in every presentation surface
//! (ADR-155 — the Boss schema defaults it to null and the
//! disagreement denial shows the corrected plan with it
//! nulled). No declaration resolves to the standing
//! defaults (inherited/canonical success check, standard
//! retry), so existing plans keep their behaviour; the spec
//! is still stamped and logged explicitly.

use serde_json::Value;
use va_core::wire_contract::{wire_contract_for, TemperaturePolicy};

/// The standing termination contract every slice runs under
/// (ADR-140): empty/reasoning-only/no-envelope replies earn
/// bounded deterministic re-prompts, then role escalation,
/// then a typed `protocol_termination` stop. Named in the
/// spec so the slice's terms are auditable from the log.
pub const TERMINATION_CONTRACT_REF: &str = "adr140:protocol-termination";

/// Longest declared success check, in bytes. A check command
/// longer than this is prose, not a command.
pub const MAX_SUCCESS_CHECK_BYTES: usize = 512;

/// Per-slice retry/escalation policy (ADR-147). Governs the
/// consecutive gate-failure window (ADR-135): at which
/// distinct failure the debug model escalates, and at which
/// the window stops structured. The identical-failure ladder
/// (ADR-117/125: strategy round, then escalation round, then
/// stagnation) is unchanged under every policy — a policy
/// tunes persistence across distinct failures, it never
/// earns a verbatim repeat.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RetryPolicy {
    /// Standing behaviour: escalate at the 3rd consecutive
    /// gate failure, stop at the 5th (ADR-135).
    #[default]
    Standard,
    /// Risky/expensive slice: escalate at the 2nd distinct
    /// failure, stop at the 4th.
    EscalateEarly,
    /// Slice expected to converge slowly (large mechanical
    /// change): escalate at the 4th, stop at the 7th. Bounded
    /// — persistence is declared, never open-ended.
    Persist,
    /// Probe slice: the first gate failure stops the slice
    /// structured for Boss replan/resume; no repair rounds.
    AbortOnFailure,
}

impl RetryPolicy {
    /// The wire spelling in plan JSON, events, and prompts.
    pub fn as_str(self) -> &'static str {
        match self {
            RetryPolicy::Standard => "standard",
            RetryPolicy::EscalateEarly => "escalate_early",
            RetryPolicy::Persist => "persist",
            RetryPolicy::AbortOnFailure => "abort_on_failure",
        }
    }

    /// Parse the wire spelling; anything else is a denial.
    pub fn parse(text: &str) -> Option<Self> {
        match text {
            "standard" => Some(RetryPolicy::Standard),
            "escalate_early" => Some(RetryPolicy::EscalateEarly),
            "persist" => Some(RetryPolicy::Persist),
            "abort_on_failure" => Some(RetryPolicy::AbortOnFailure),
            _ => None,
        }
    }

    /// Consecutive gate failures at which the debug model
    /// escalates under this policy. `AbortOnFailure` never
    /// escalates — its cap fires first.
    pub const fn escalation_at(self) -> u32 {
        match self {
            RetryPolicy::Standard => 3,
            RetryPolicy::EscalateEarly => 2,
            RetryPolicy::Persist => 4,
            RetryPolicy::AbortOnFailure => u32::MAX,
        }
    }

    /// Consecutive gate failures at which the window stops
    /// structured under this policy.
    pub const fn cap(self) -> u32 {
        match self {
            RetryPolicy::Standard => 5,
            RetryPolicy::EscalateEarly => 4,
            RetryPolicy::Persist => 7,
            RetryPolicy::AbortOnFailure => 1,
        }
    }
}

/// One slice's resolved spec (ADR-147): the terms the harness
/// will actually enforce for the step the Boss just planned.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SliceSpec {
    /// The explicit success check: the declared command, or
    /// the inherited/canonical command it resolved to. The
    /// gate runs it beside the canonical check/test; it is
    /// never empty.
    pub success_check: String,
    /// True when the Boss declared the success check in this
    /// plan (vs inherited from an earlier `verify` or the
    /// canonical command). Only a declared check rides the
    /// coder prompt, so undeclared slices stay byte-identical.
    pub success_declared: bool,
    /// The retry/escalation policy in force for this slice.
    pub retry: RetryPolicy,
    /// True when the Boss declared a spec object at all.
    pub declared: bool,
    /// Wire/sampling contract reference stamped from the
    /// resolved code model (ADR-141 registry).
    pub wire_ref: String,
    /// Termination contract reference (ADR-140).
    pub termination_ref: &'static str,
}

impl SliceSpec {
    /// The coder-prompt section, present only when the Boss
    /// declared terms the coder must know: a declared success
    /// check and/or a non-standard retry policy. Empty
    /// otherwise, keeping the prompt byte-identical.
    pub fn coder_section(&self) -> String {
        if !self.success_declared && self.retry == RetryPolicy::Standard {
            return String::new();
        }
        let mut section =
            String::from("\nSLICE SPEC (declared for this step; the harness enforces it)\n");
        if self.success_declared {
            section.push_str(&format!(
                "- Success check: `{}` must pass for this slice, beside the canonical gate. Edit so that exact command passes; do not weaken it.\n",
                self.success_check
            ));
        }
        if self.retry != RetryPolicy::Standard {
            section.push_str(&format!(
                "- Retry policy: {} (gate-failure escalation at {}, structured stop at {} consecutive failures). Make the first attempt count.\n",
                self.retry.as_str(),
                if self.retry == RetryPolicy::AbortOnFailure {
                    "never".to_string()
                } else {
                    self.retry.escalation_at().to_string()
                },
                self.retry.cap()
            ));
        }
        section
    }
}

/// The wire-contract reference for a code model, derived
/// deterministically from the ADR-141 registry row: measured
/// vs unmeasured, the temperature policy that will go on the
/// wire, and the stated reasoning field when there is one.
pub fn wire_contract_ref(code_model: &str) -> String {
    let contract = wire_contract_for(code_model);
    let evidence = if contract.known {
        "measured"
    } else {
        "unmeasured"
    };
    let temperature = match contract.temperature {
        TemperaturePolicy::Omit => "omit-temperature".to_string(),
        TemperaturePolicy::Value(v) => format!("temperature-{v}"),
    };
    match contract.reasoning_field {
        Some(field) => format!("adr141:{evidence}:{temperature}:{field}"),
        None => format!("adr141:{evidence}:{temperature}"),
    }
}

/// Resolve one Boss plan's slice spec. `value` is the whole
/// plan JSON; `inherited_success` is the effective check when
/// the plan declares none (an earlier plan's `verify`, else
/// the canonical command — the caller resolves that order);
/// `code_model` is the resolved code-role model the wire
/// reference stamps from. `Err(detail)` is the denial text:
/// it names the sanctioned shape so the one denial re-prompt
/// can fix the plan.
pub fn resolve_slice_spec(
    value: &Value,
    inherited_success: &str,
    code_model: &str,
) -> Result<SliceSpec, String> {
    let wire_ref = wire_contract_ref(code_model);
    let shape = "\"spec\":{\"success\":\"command-or-null\",\"retry\":\"standard|escalate_early|persist|abort_on_failure\"} or \"spec\":null";
    // ADR-318: both spellings declare the same gate command,
    // coder-prompt criterion, and persisted config, so both
    // read under one rule. The legacy spelling once bypassed
    // the bound and control check the spec spelling enforces,
    // and neither refused the ADR-309 spoofing set, so the
    // check the coder read could differ from the check the
    // gate ran.
    let declared_check = |cmd: &str, field: &str| -> Result<String, String> {
        let cmd = cmd.trim();
        if cmd.is_empty()
            || cmd.len() > MAX_SUCCESS_CHECK_BYTES
            || cmd.chars().any(|c| {
                c.is_control()
                    || matches!(c, '\u{2028}' | '\u{2029}')
                    || crate::recipes::prompt_text_spoof(c)
            })
        {
            return Err(format!(
                "{field} must be one non-empty command of at most {MAX_SUCCESS_CHECK_BYTES} bytes with no control or spoofing characters, or null; {shape}"
            ));
        }
        Ok(cmd.to_string())
    };
    let legacy_verify = match value.get("verify") {
        None | Some(Value::Null) => None,
        Some(Value::String(cmd)) => Some(declared_check(cmd, "verify")?),
        Some(_) => return Err(format!("verify must be a command string; {shape}")),
    };
    let Some(spec) = value.get("spec").filter(|spec| !spec.is_null()) else {
        // No declaration: standing defaults, still stamped.
        // A legacy `verify` is the declared success check.
        return Ok(SliceSpec {
            success_check: legacy_verify
                .clone()
                .unwrap_or_else(|| inherited_success.to_string()),
            success_declared: legacy_verify.is_some(),
            retry: RetryPolicy::Standard,
            declared: false,
            wire_ref,
            termination_ref: TERMINATION_CONTRACT_REF,
        });
    };
    let Some(obj) = spec.as_object() else {
        return Err(format!("spec must be an object or null; {shape}"));
    };
    for key in obj.keys() {
        if !matches!(key.as_str(), "success" | "retry" | "wire" | "termination") {
            return Err(format!(
                "unknown spec key `{key}`; allowed keys are success, retry, wire, termination; {shape}"
            ));
        }
    }
    let declared_success = match obj.get("success") {
        None | Some(Value::Null) => None,
        Some(Value::String(cmd)) => Some(declared_check(cmd, "spec.success")?),
        Some(_) => {
            return Err(format!(
                "spec.success must be a command string or null; {shape}"
            ))
        }
    };
    if let (Some(success), Some(verify)) = (&declared_success, &legacy_verify) {
        if success != verify {
            return Err(format!(
                "spec.success `{success}` disagrees with legacy verify `{verify}`; reply with \"verify\":null and keep spec.success exactly as declared — never declare both; {shape}"
            ));
        }
    }
    let retry = match obj.get("retry") {
        None | Some(Value::Null) => RetryPolicy::Standard,
        Some(Value::String(name)) => RetryPolicy::parse(name).ok_or_else(|| {
            format!(
                "unknown spec.retry `{name}`; valid policies: standard, escalate_early, persist, abort_on_failure; {shape}"
            )
        })?,
        Some(_) => {
            return Err(format!(
                "spec.retry must be a policy name or null; {shape}"
            ))
        }
    };
    // Contract references are harness-stamped. The Boss may
    // echo them (a recipe-style spec copied from a previous
    // slice), but a mismatch means the plan claims terms the
    // harness will not apply — denied, with the true refs.
    if let Some(wire) = obj.get("wire").filter(|wire| !wire.is_null()) {
        if wire.as_str() != Some(wire_ref.as_str()) {
            return Err(format!(
                "spec.wire does not match the wire contract in force for the code model (`{wire_ref}`); omit spec.wire or echo it exactly; {shape}"
            ));
        }
    }
    if let Some(termination) = obj.get("termination").filter(|t| !t.is_null()) {
        if termination.as_str() != Some(TERMINATION_CONTRACT_REF) {
            return Err(format!(
                "spec.termination does not match the termination contract in force (`{TERMINATION_CONTRACT_REF}`); omit spec.termination or echo it exactly; {shape}"
            ));
        }
    }
    let success_check = declared_success
        .clone()
        .or_else(|| legacy_verify.clone())
        .unwrap_or_else(|| inherited_success.to_string());
    Ok(SliceSpec {
        success_declared: declared_success.is_some() || legacy_verify.is_some(),
        success_check,
        retry,
        declared: true,
        wire_ref,
        termination_ref: TERMINATION_CONTRACT_REF,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn undeclared_plan_resolves_to_stamped_defaults() {
        let spec = resolve_slice_spec(&json!({"targets":[]}), "cargo check", "qwen/qwen4-35b-a3b")
            .expect("defaults resolve");
        assert_eq!(spec.success_check, "cargo check");
        assert!(!spec.success_declared && !spec.declared);
        assert_eq!(spec.retry, RetryPolicy::Standard);
        assert_eq!(spec.retry.escalation_at(), 3);
        assert_eq!(spec.retry.cap(), 5);
        assert_eq!(
            spec.wire_ref,
            "adr141:measured:omit-temperature:reasoning_content"
        );
        assert_eq!(spec.termination_ref, TERMINATION_CONTRACT_REF);
        assert!(spec.coder_section().is_empty());
    }

    #[test]
    fn declared_spec_carries_success_retry_and_refs() {
        let spec = resolve_slice_spec(
            &json!({"spec":{"success":"cargo test slugify","retry":"escalate_early"}}),
            "cargo check",
            "moonshotai/kimi-k3.1-pro",
        )
        .expect("declared spec resolves");
        assert_eq!(spec.success_check, "cargo test slugify");
        assert!(spec.success_declared && spec.declared);
        assert_eq!(spec.retry, RetryPolicy::EscalateEarly);
        assert_eq!(spec.retry.escalation_at(), 2);
        assert_eq!(spec.retry.cap(), 4);
        assert_eq!(spec.wire_ref, "adr141:unmeasured:temperature-0.2");
        let section = spec.coder_section();
        assert!(section.contains("cargo test slugify"), "{section}");
        assert!(section.contains("escalate_early"), "{section}");
    }

    #[test]
    fn legacy_verify_is_the_declared_success_check() {
        let spec = resolve_slice_spec(
            &json!({"verify":"cargo test"}),
            "cargo check",
            "qwen/qwen4-35b-a3b",
        )
        .expect("legacy verify resolves");
        assert_eq!(spec.success_check, "cargo test");
        assert!(spec.success_declared && !spec.declared);
    }

    #[test]
    fn malformed_specs_fail_closed_with_the_shape_named() {
        for (plan, needle) in [
            (json!({"spec":{"retry":"forever"}}), "unknown spec.retry"),
            (json!({"spec":{"success":"  "}}), "spec.success"),
            (
                json!({"spec":{"success":"cargo test\nrm x"}}),
                "spec.success",
            ),
            (json!({"spec":{"bogus":1}}), "unknown spec key"),
            (json!({"spec":"fast"}), "spec must be an object"),
            (
                json!({"verify":"cargo test","spec":{"success":"cargo check"}}),
                "disagrees with legacy verify",
            ),
            (json!({"verify":""}), "verify must be one non-empty"),
            (
                json!({"spec":{"wire":"adr141:measured:temperature-0.2"}}),
                "does not match the wire contract",
            ),
            (
                json!({"spec":{"termination":"none"}}),
                "does not match the termination contract",
            ),
        ] {
            let err = resolve_slice_spec(&plan, "cargo check", "qwen/qwen4-35b-a3b")
                .expect_err("malformed spec is denied");
            assert!(err.contains(needle), "{err} should name {needle}");
            assert!(err.contains("\"spec\""), "{err} should name the shape");
        }
    }

    #[test]
    fn echoed_contract_refs_must_match_exactly() {
        let spec = resolve_slice_spec(
            &json!({"spec":{
                "retry":"persist",
                "wire":"adr141:measured:omit-temperature:reasoning_content",
                "termination":TERMINATION_CONTRACT_REF,
            }}),
            "cargo check",
            "qwen/qwen4-35b-a3b",
        )
        .expect("exact echoes resolve");
        assert_eq!(spec.retry, RetryPolicy::Persist);
        assert_eq!(spec.retry.escalation_at(), 4);
        assert_eq!(spec.retry.cap(), 7);
    }

    #[test]
    fn declared_success_check_reads_as_written_in_both_spellings() {
        // The legacy spelling must not bypass the bounds the
        // spec spelling enforces: it becomes the same gate
        // command, coder-prompt criterion, and persisted
        // config. Spoofing characters (ADR-309 set) refuse in
        // both spellings, so the check the coder reads is the
        // check the gate runs.
        let overlong = "x".repeat(MAX_SUCCESS_CHECK_BYTES + 1);
        for plan in [
            json!({"verify": overlong}),
            json!({"verify": "cargo test\nrm -rf target"}),
            json!({"verify": "cargo test \u{202e}gnikcehc"}),
            json!({"verify": "cargo\u{200b} test"}),
            json!({"spec": {"success": "cargo test \u{202e}gnikcehc"}}),
            json!({"spec": {"success": "cargo\u{feff} test"}}),
            json!({"spec": {"success": "cargo test\u{2066} --all"}}),
        ] {
            let err = resolve_slice_spec(&plan, "cargo check", "qwen/qwen4-35b-a3b")
                .expect_err("unreadable declared check is denied");
            assert!(err.contains("\"spec\""), "{err} should name the shape");
        }
        // Honest declarations in both spellings still resolve,
        // including ZWNJ in a path argument (ADR-309 keeps it
        // legal for Persian text).
        for plan in [
            json!({"verify": "cargo test slugify"}),
            json!({"spec": {"success": "cargo test -- --exact slugify"}}),
            json!({"verify": "cargo test \u{645}\u{6cc}\u{200c}\u{62e}\u{648}\u{627}\u{647}\u{645}"}),
        ] {
            assert!(
                resolve_slice_spec(&plan, "cargo check", "qwen/qwen4-35b-a3b").is_ok(),
                "{plan} should resolve"
            );
        }
    }

    #[test]
    fn abort_on_failure_stops_at_the_first_gate_failure() {
        let policy = RetryPolicy::AbortOnFailure;
        assert_eq!(policy.cap(), 1);
        assert_eq!(policy.escalation_at(), u32::MAX);
        assert_eq!(RetryPolicy::parse("abort_on_failure"), Some(policy));
        assert_eq!(RetryPolicy::parse("retry_harder"), None);
    }
}
