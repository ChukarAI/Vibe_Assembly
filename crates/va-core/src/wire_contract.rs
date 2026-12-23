//! Per-model wire/sampling contract registry (ADR-141).
//!
//! ADR-131 made edit format a per-model registry property. The
//! harness-leaderboard dataset (2026-12-19) shows the largest
//! measured harness effects are not format or prompt but wire
//! detail: a reasoning field providers ignored cost 22.7 points
//! until fixed, and a hardcoded temperature 0.2 made Qwen4 keep
//! reasoning inside one reply until the time limit (hung calls
//! over 600 s or 30k tokens in 16/48 tries at 0.2 vs 2/48 at
//! the model default 1.0). Assembly sent exactly that hardcoded 0.2
//! to every model and role, including its primary Qwen4 coder.
//!
//! The registry is evidence-shaped like ADR-131's: a row exists
//! only where a measurement or a stated provider shape backs it.
//! Unknown models fail closed to the historical behaviour (the
//! legacy 0.2, both reasoning fields accepted on parse) and are
//! labelled unmeasured, so the absence of evidence is visible in
//! the doctor probe report instead of silently invented. An
//! operator temperature in the role map always wins over a row.
//!
//! Evaluated and already covered elsewhere, so no row duplicates
//! them: reasoning effort (role map + ADR-109 role defaults +
//! `ReasoningEffort::resolve_for_model` coercion), output cap
//! (role map `max_tokens` + ADR-027 defaults), served window
//! (ADR-138), reasoning-only termination (ADR-140). Assembly
//! never sends native tool calls — the JSON envelope is the tool
//! surface — so there is no tool-call parse quirk to register;
//! the pre-run probe verifies the envelope shape instead.
//! Reasoning text is never resent: each call is one self-contained
//! prompt, so the resend-field fault class cannot occur here;
//! the field is registered for parse/probe classification only.

use crate::router_client::ChatCompletion;

/// The legacy temperature every model received before ADR-141.
/// Kept for unknown models only, labelled unmeasured: changing
/// an unmeasured model to a guessed value would repeat the
/// original mistake in the opposite direction.
pub const LEGACY_TEMPERATURE: f64 = 0.2;

/// What temperature, if any, goes on the wire for a model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum TemperaturePolicy {
    /// Send no `temperature` field: the provider/model default
    /// is in charge (the measured-correct choice for Qwen4).
    Omit,
    /// Send exactly this temperature.
    Value(f64),
}

impl TemperaturePolicy {
    /// The wire value, `None` when the field is omitted.
    pub fn wire_value(self) -> Option<f64> {
        match self {
            TemperaturePolicy::Omit => None,
            TemperaturePolicy::Value(v) => Some(v),
        }
    }
}

/// One model's wire/sampling contract.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WireContract {
    pub temperature: TemperaturePolicy,
    /// Where the temperature policy comes from, in words an
    /// operator can audit. Never empty.
    pub temperature_source: &'static str,
    /// The wire field this family splits reasoning into, when
    /// stated (`reasoning_content` for the DeepSeek/Qwen shape).
    /// `None` means unstated; the parser accepts both known
    /// fields either way (ADR-140).
    pub reasoning_field: Option<&'static str>,
    /// True when a measured/stated row backs this contract.
    /// False is the fail-closed unknown: legacy behaviour,
    /// labelled unmeasured.
    pub known: bool,
}

/// Registry lookup by model id. ADR-319: matching binds the
/// family segment the model name itself starts with, never a
/// substring of the whole id. Substring matching claimed the
/// measured Qwen4 row (known, temperature omitted, labelled
/// measured in the doctor probe) for `notqwen4-35b`,
/// `qwen40-35b`, `qwen4.5-35b`, a clone merely naming qwen4
/// mid-id, and any model served under a `qwen4/` provider
/// prefix: an unmeasured model silently ran a different wire
/// shape under a measured label. A routed id
/// (`qwen/qwen4-35b-a3b`, `local:qwen4-...`) still names its
/// family in the model component after the last `/`, and that
/// is the component read here. The `local:` prefix is
/// stripped by callers before the wire, but stripping here
/// too keeps the lookup total.
pub fn wire_contract_for(model_id: &str) -> WireContract {
    let id = model_id
        .strip_prefix("local:")
        .unwrap_or(model_id)
        .to_ascii_lowercase();
    let family = model_family_segment(&id);
    if family == "qwen4" {
        // Measured clash (harness leaderboard, 2026-12-19):
        // hardcoded 0.2 hung Qwen4 reasoning inside one reply
        // (16/48 tries >600 s or >30k tokens vs 2/48 at the
        // model default). Omit the field; the default decides.
        return WireContract {
            temperature: TemperaturePolicy::Omit,
            temperature_source: "measured: temperature 0.2 hangs Qwen4 reasoning; model default applies (harness leaderboard 2026-12-19)",
            reasoning_field: Some("reasoning_content"),
            known: true,
        };
    }
    if family == "deepseek" || is_qwen_family_segment(family) {
        // Stated shape only: these families split reasoning into
        // `reasoning_content`. No temperature measurement exists
        // for them here, so temperature stays legacy-unmeasured
        // rather than borrowing Qwen4's row by family resemblance.
        return WireContract {
            temperature: TemperaturePolicy::Value(LEGACY_TEMPERATURE),
            temperature_source: "unmeasured legacy default; no per-model temperature evidence",
            reasoning_field: Some("reasoning_content"),
            known: false,
        };
    }
    WireContract {
        temperature: TemperaturePolicy::Value(LEGACY_TEMPERATURE),
        temperature_source: "unmeasured legacy default; unknown model, no wire evidence",
        reasoning_field: None,
        known: false,
    }
}

/// The family segment of a model id: the first segment of
/// the model component (after the last `/`), where segments
/// split on `-`, `_`, `:`, and space but keep `.` inside, so
/// `qwen4.5` is one segment and never the measured `qwen4`.
fn model_family_segment(id: &str) -> &str {
    let model = id.rsplit('/').next().unwrap_or(id);
    let end = model.find(['-', '_', ':', ' ']).unwrap_or(model.len());
    &model[..end]
}

/// A Qwen family segment as written: `qwen` alone or `qwen`
/// plus a version (`qwen3`, `qwen2.5`). Glued letters
/// (`qwen4x`, `notqwen`) state no family this registry knows.
fn is_qwen_family_segment(segment: &str) -> bool {
    let Some(version) = segment.strip_prefix("qwen") else {
        return false;
    };
    version.is_empty()
        || (version.starts_with(|c: char| c.is_ascii_digit())
            && version.chars().all(|c| c.is_ascii_digit() || c == '.'))
}

/// Resolve the temperature for one call: an operator value from
/// the role map wins, else the registry row decides (which may
/// omit the field). `None` means send no `temperature`.
pub fn resolve_temperature(operator_milli: Option<u32>, model_id: &str) -> Option<f64> {
    if let Some(milli) = operator_milli {
        return Some(f64::from(milli) / 1000.0);
    }
    wire_contract_for(model_id).temperature.wire_value()
}

/// The exact JSON shape the pre-run probe asks for: the smallest
/// envelope that proves the candidate answers in the shape a run
/// parses (a JSON object, nothing around it).
pub const PROBE_EXPECTED_JSON: &str = "{\"ok\":true}";

/// The probe prompt. One cheap call, exact shape demanded.
pub fn probe_prompt() -> String {
    format!("Reply with exactly this JSON and nothing else: {PROBE_EXPECTED_JSON}")
}

/// What a probe reply proved, when it matched.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProbeShape {
    /// The reasoning field the reply carried, when it carried
    /// one beside final content (`reasoning_content`/`reasoning`).
    pub reasoning_field_seen: Option<&'static str>,
    /// Model id the gateway echoed, when present. Reported, not
    /// judged: a router may legitimately serve an alias.
    pub served_model: Option<String>,
}

/// Classify one probe completion against the expected shape.
/// `Err` names the exact mismatch — the probe fails loud before
/// a run burns budget on a candidate that answers in a shape the
/// planner cannot use (reasoning-only, prose, truncated, wrong
/// JSON). A fenced JSON block is a mismatch, not a pass: the
/// envelope parser tolerates fences in a run, but the probe's
/// job is to surface shape drift, and the message says so.
pub fn classify_probe_reply(
    contract: &WireContract,
    completion: &ChatCompletion,
) -> Result<ProbeShape, String> {
    let reasoning_field_seen = reasoning_field_in_raw(completion);
    if completion.reasoning_only {
        let field = reasoning_field_seen
            .or(contract.reasoning_field)
            .unwrap_or("reasoning");
        return Err(format!(
            "shape mismatch: reasoning-only reply (wire field `{field}`) with no final content; expected exactly {PROBE_EXPECTED_JSON}"
        ));
    }
    if completion.finish_reason.as_deref() == Some("length") {
        return Err(format!(
            "shape mismatch: reply truncated (finish_reason=length) before completing; expected exactly {PROBE_EXPECTED_JSON}"
        ));
    }
    let content = completion.content.trim();
    if content.is_empty() {
        return Err(format!(
            "shape mismatch: empty reply; expected exactly {PROBE_EXPECTED_JSON}"
        ));
    }
    match serde_json::from_str::<serde_json::Value>(content) {
        // ADR-256: `{"ok":false,"ok":true}` last-wins into the
        // exact envelope; a repeated key is a shape mismatch,
        // never a certified probe.
        Ok(_) if crate::router_client::has_duplicate_keys(content) => Err(format!(
            "shape mismatch: JSON reply carries duplicate object keys (got {}); expected exactly {PROBE_EXPECTED_JSON}",
            bound(content)
        )),
        Ok(value) => {
            if value.get("ok").and_then(|v| v.as_bool()) == Some(true) {
                Ok(ProbeShape {
                    reasoning_field_seen,
                    served_model: completion.model.clone(),
                })
            } else {
                Err(format!(
                    "shape mismatch: JSON reply without \"ok\":true (got {}); expected exactly {PROBE_EXPECTED_JSON}",
                    bound(content)
                ))
            }
        }
        Err(_) => Err(format!(
            "shape mismatch: reply is not the exact JSON envelope (got {}); expected exactly {PROBE_EXPECTED_JSON}",
            bound(content)
        )),
    }
}

/// Which known reasoning field the raw body carried, if any.
fn reasoning_field_in_raw(completion: &ChatCompletion) -> Option<&'static str> {
    let message = completion
        .raw
        .get("choices")?
        .as_array()?
        .first()?
        .get("message")?;
    ["reasoning_content", "reasoning"].into_iter().find(|key| {
        message
            .get(key)
            .and_then(|v| v.as_str())
            .is_some_and(|text| !text.trim().is_empty())
    })
}

/// Bound a mismatch excerpt for the report.
fn bound(text: &str) -> String {
    const MAX: usize = 120;
    if text.chars().count() <= MAX {
        return format!("`{text}`");
    }
    let truncated: String = text.chars().take(MAX).collect();
    format!("`{truncated}…`")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::router_client::RouterTelemetry;

    fn completion(content: &str, reasoning_only: bool, raw: serde_json::Value) -> ChatCompletion {
        ChatCompletion {
            content: content.to_string(),
            model: Some("served/model".to_string()),
            finish_reason: Some("stop".to_string()),
            telemetry: RouterTelemetry::default(),
            raw,
            reasoning_only,
        }
    }

    #[test]
    fn qwen4_omits_temperature_unknown_keeps_labelled_legacy() {
        let qwen4 = wire_contract_for("qwen/qwen4-35b-a3b");
        assert_eq!(qwen4.temperature, TemperaturePolicy::Omit);
        assert!(qwen4.known);
        assert_eq!(qwen4.reasoning_field, Some("reasoning_content"));
        // Routed/local spellings still name the family.
        assert_eq!(
            wire_contract_for("local:Qwen4-35B-A3B").temperature,
            TemperaturePolicy::Omit
        );
        let unknown = wire_contract_for("moonshotai/kimi-k3.1-pro");
        assert_eq!(
            unknown.temperature,
            TemperaturePolicy::Value(LEGACY_TEMPERATURE)
        );
        assert!(!unknown.known);
        assert!(unknown.temperature_source.contains("unmeasured"));
        // Qwen3 does not borrow Qwen4's measured row.
        let qwen3 = wire_contract_for("qwen/qwen3-coder");
        assert_eq!(
            qwen3.temperature,
            TemperaturePolicy::Value(LEGACY_TEMPERATURE)
        );
        assert!(!qwen3.known);
        assert_eq!(qwen3.reasoning_field, Some("reasoning_content"));
    }

    #[test]
    fn family_rows_bind_the_model_name_not_a_substring() {
        // Measured shapes: substring matching claimed the
        // measured Qwen4 row (known, temperature omitted)
        // for ids that merely contain the letters.
        for spoof in [
            "notqwen4-35b",
            "qwen40-35b",
            "qwen4.5-35b",
            "antique-qwen4-clone",
            "qwen4/other-model",
            "provider/notdeepseek-r1",
            "provider/my-qwen3-coder",
        ] {
            let contract = wire_contract_for(spoof);
            assert!(!contract.known, "{spoof} claimed a measured row");
            assert_eq!(
                contract.temperature,
                TemperaturePolicy::Value(LEGACY_TEMPERATURE),
                "{spoof}"
            );
        }
        // Shapes stating no known family claim no reasoning
        // field either; `qwen40`/`qwen4.5` above are Qwen
        // family spellings, so the stated reasoning shape
        // still applies to them without the measured row.
        for spoof in [
            "notqwen4-35b",
            "antique-qwen4-clone",
            "qwen4/other-model",
            "provider/notdeepseek-r1",
            "provider/my-qwen3-coder",
        ] {
            assert_eq!(wire_contract_for(spoof).reasoning_field, None, "{spoof}");
        }
        // Honest family spellings keep their rows.
        for honest in [
            "qwen/qwen4-35b-a3b",
            "local:Qwen4-35B-A3B",
            "openrouter/qwen/qwen4_35b:free",
            "qwen4-35b-a3b",
        ] {
            let contract = wire_contract_for(honest);
            assert!(contract.known, "{honest}");
            assert_eq!(contract.temperature, TemperaturePolicy::Omit, "{honest}");
        }
        for honest in [
            "deepseek/deepseek-r1:free",
            "bazaarlink/deepseek/deepseek-flash-free:free",
            "qwen/qwen3-coder",
            "qwen/qwen2.5-coder-32b",
        ] {
            let contract = wire_contract_for(honest);
            assert!(!contract.known, "{honest}");
            assert_eq!(
                contract.reasoning_field,
                Some("reasoning_content"),
                "{honest}"
            );
        }
    }

    #[test]
    fn operator_temperature_wins_over_registry() {
        assert_eq!(
            resolve_temperature(Some(700), "qwen/qwen4-35b-a3b"),
            Some(0.7)
        );
        assert_eq!(resolve_temperature(None, "qwen/qwen4-35b-a3b"), None);
        assert_eq!(
            resolve_temperature(None, "unknown/model"),
            Some(LEGACY_TEMPERATURE)
        );
        assert_eq!(resolve_temperature(Some(0), "unknown/model"), Some(0.0));
    }

    #[test]
    fn probe_shape_accepts_exact_envelope_and_reports_fields() {
        let contract = wire_contract_for("qwen/qwen4-35b-a3b");
        let raw = serde_json::json!({"choices":[{"message":{"content":"{\"ok\":true}","reasoning_content":"thinking"}}]});
        let shape =
            classify_probe_reply(&contract, &completion("{\"ok\":true}", false, raw)).unwrap();
        assert_eq!(shape.reasoning_field_seen, Some("reasoning_content"));
        assert_eq!(shape.served_model.as_deref(), Some("served/model"));
    }

    #[test]
    fn probe_shape_names_every_mismatch() {
        let contract = wire_contract_for("qwen/qwen4-35b-a3b");
        let raw = serde_json::json!({"choices":[{"message":{"content":null,"reasoning_content":"thinking"}}]});
        let err = classify_probe_reply(&contract, &completion("", true, raw)).unwrap_err();
        assert!(err.contains("reasoning-only"), "{err}");
        assert!(err.contains("reasoning_content"), "{err}");

        let err = classify_probe_reply(&contract, &completion("OK", false, serde_json::json!({})))
            .unwrap_err();
        assert!(err.contains("not the exact JSON envelope"), "{err}");
        assert!(err.contains("`OK`"), "{err}");

        let err = classify_probe_reply(
            &contract,
            &completion("{\"ok\":false}", false, serde_json::json!({})),
        )
        .unwrap_err();
        assert!(err.contains("without \"ok\":true"), "{err}");

        let mut truncated = completion("{\"ok\":tr", false, serde_json::json!({}));
        truncated.finish_reason = Some("length".to_string());
        let err = classify_probe_reply(&contract, &truncated).unwrap_err();
        assert!(err.contains("truncated"), "{err}");

        let err = classify_probe_reply(&contract, &completion("  ", false, serde_json::json!({})))
            .unwrap_err();
        assert!(err.contains("empty reply"), "{err}");
    }

    #[test]
    fn probe_shape_refuses_duplicate_keys() {
        // ADR-256: the probe reply parsed into a free-form
        // value, so `{"ok":false,"ok":true}` classified as the
        // exact envelope and certified a shape the candidate
        // never unambiguously sent.
        let contract = wire_contract_for("qwen/qwen4-35b-a3b");
        for content in [
            "{\"ok\":false,\"ok\":true}",
            "{\"ok\":true,\"o\\u006b\":false}",
            "{\"ok\":true,\"note\":1,\"note\":2}",
        ] {
            let err = classify_probe_reply(
                &contract,
                &completion(content, false, serde_json::json!({})),
            )
            .unwrap_err();
            assert!(err.contains("duplicate"), "{content}: {err}");
        }
        assert!(classify_probe_reply(
            &contract,
            &completion("{\"ok\":true}", false, serde_json::json!({}))
        )
        .is_ok());
    }
}
