//! Per-model edit-format registry (ADR-131, ADR-145).
//!
//! Aider's measured result: edit format is a per-model
//! property, and well-formedness is a separate axis from
//! correctness — a weak coder (Qwen2.5-Coder-32B polyglot)
//! produced whole-file edits 99.6% well-formed vs 71.6% for
//! diffs, while strong models invert the preference.
//! Assembly's bounded slices make whole-of-file affordable
//! exactly where the weak tier needs it: target files within
//! the rewrite cap are already inlined whole in the prompt.
//!
//! The registry is deliberately small and evidence-shaped:
//! format dispatch keys on the coder's measured strength
//! tier (ADR-081), not on invented per-model folklore. Local
//! well-formedness counters (eval report: patch attempts,
//! apply failures, envelope repairs, JSON extractions) are
//! the data that earns a model-specific row later.
//!
//! ADR-145 adds Hashline (oh-my-pi's content-hash anchored
//! lines) as a third format, OPT-IN ONLY: no tier dispatches
//! it by default. It is reachable solely through the
//! operator opt-in ([`EDIT_FORMAT_ENV`]), so its landed rate
//! can be measured on our fixtures per model before any
//! default is even proposed. An unrecognised opt-in value
//! refuses at run/eval entry (ADR-207) instead of falling
//! back to the tier default, so a typo can never silently
//! run a different A/B arm than the operator named; the
//! eval report still names the format actually dispatched.

use va_core::model_profile::StrengthTier;

/// Operator opt-in for the dispatched edit format
/// (ADR-145): `hashline`, `block`, or `whole_file`. Absent
/// or blank means the tier registry decides; a set-but-
/// unrecognised value refuses (ADR-207).
pub const EDIT_FORMAT_ENV: &str = "VIBE_ASSEMBLY_EDIT_FORMAT";

/// The edit format a coder is asked to produce.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EditFormat {
    /// Hash-anchored block patches (the default): bounded
    /// slices, cheap output, needs precise anchor discipline.
    Block,
    /// Whole-file rewrite offered first-pass for target
    /// files within the rewrite cap: more output bytes, far
    /// fewer malformed edits from weak coders.
    WholeFile,
    /// Hashline (ADR-145, opt-in only): every shown line
    /// carries a `line#HASH` content anchor; an edit names
    /// the start/end anchors it replaces and both hashes
    /// must still match the live file, or the edit is
    /// refused with the nearest current anchors shown.
    /// Finer granularity than Block (one line vs one block),
    /// more anchor bookkeeping for the coder.
    Hashline,
}

impl EditFormat {
    pub fn as_str(self) -> &'static str {
        match self {
            EditFormat::Block => "block",
            EditFormat::WholeFile => "whole_file",
            EditFormat::Hashline => "hashline",
        }
    }

    /// Parse an operator opt-in value. Case-insensitive,
    /// surrounding whitespace ignored; anything else is
    /// `None` (no opt-in), never a guessed format.
    pub fn parse_opt_in(value: &str) -> Option<EditFormat> {
        match value.trim().to_ascii_lowercase().as_str() {
            "block" => Some(EditFormat::Block),
            "whole_file" | "whole-file" => Some(EditFormat::WholeFile),
            "hashline" => Some(EditFormat::Hashline),
            _ => None,
        }
    }
}

/// Registry lookup: the edit format for a coder model at a
/// measured strength tier. Weak coders get whole-file (the
/// Aider inversion); Standard/Strong keep block patches,
/// whose bounded output is the cost win once anchor
/// discipline is reliable. The model id is part of the key
/// so a measured local exception can be added as a row
/// without changing call sites; no such row exists yet —
/// local well-formedness data comes first. Hashline is
/// never returned here (ADR-145): it is opt-in only until
/// local measurement earns it a row.
pub fn edit_format_for(_model: &str, tier: StrengthTier) -> EditFormat {
    match tier {
        StrengthTier::Weak => EditFormat::WholeFile,
        StrengthTier::Standard | StrengthTier::Strong => EditFormat::Block,
    }
}

/// Resolve the dispatched format: an explicit operator
/// opt-in wins over the tier registry (that is what makes
/// per-model A/B measurement possible); absent opt-in
/// keeps the registry answer. Kept for callers that have
/// already validated the value; entry points use
/// [`resolve_edit_format_checked`].
pub fn resolve_edit_format(model: &str, tier: StrengthTier, opt_in: Option<&str>) -> EditFormat {
    opt_in
        .and_then(EditFormat::parse_opt_in)
        .unwrap_or_else(|| edit_format_for(model, tier))
}

/// Checked opt-in resolution (ADR-207): absent or blank
/// means no opt-in; a set-but-unrecognised or non-UTF8
/// value is an error naming the variable, never a silent
/// registry fallback that would mislabel an A/B arm.
pub fn resolve_edit_format_checked(
    model: &str,
    tier: StrengthTier,
    opt_in: Option<&std::ffi::OsStr>,
) -> Result<EditFormat, String> {
    let Some(value) = opt_in else {
        return Ok(edit_format_for(model, tier));
    };
    let Some(text) = value.to_str() else {
        return Err(format!(
            "{EDIT_FORMAT_ENV} is set to a non-UTF8 value; unset it or set block|whole_file|hashline"
        ));
    };
    if text.trim().is_empty() {
        return Ok(edit_format_for(model, tier));
    }
    EditFormat::parse_opt_in(text).ok_or_else(|| {
        format!(
            "{EDIT_FORMAT_ENV}: unknown edit format `{}`, expected block|whole_file|hashline",
            va_core::runtime::bounded_value_echo(text.trim())
        )
    })
}

/// Validate [`EDIT_FORMAT_ENV`] in the process environment
/// before a run or eval spends anything (ADR-207).
pub fn validate_edit_format_env() -> Result<(), String> {
    resolve_edit_format_checked(
        "",
        StrengthTier::Standard,
        std::env::var_os(EDIT_FORMAT_ENV).as_deref(),
    )
    .map(|_| ())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn weak_tier_gets_whole_file_others_block() {
        assert_eq!(
            edit_format_for("qwen/qwen4-35b-a3b", StrengthTier::Weak),
            EditFormat::WholeFile
        );
        assert_eq!(
            edit_format_for("qwen/qwen4-35b-a3b", StrengthTier::Standard),
            EditFormat::Block
        );
        assert_eq!(
            edit_format_for("frontier/model", StrengthTier::Strong),
            EditFormat::Block
        );
    }

    #[test]
    fn hashline_is_opt_in_only_never_a_tier_default() {
        for tier in [
            StrengthTier::Weak,
            StrengthTier::Standard,
            StrengthTier::Strong,
        ] {
            assert_ne!(edit_format_for("any/model", tier), EditFormat::Hashline);
            assert_eq!(
                resolve_edit_format("any/model", tier, Some("hashline")),
                EditFormat::Hashline
            );
            // No opt-in keeps the registry answer; a typo'd
            // opt-in refuses on the checked path below
            // (ADR-207), so it cannot mislabel a run.
            assert_eq!(
                resolve_edit_format("any/model", tier, None),
                edit_format_for("any/model", tier)
            );
            assert_eq!(
                resolve_edit_format("any/model", tier, Some("hashlien")),
                edit_format_for("any/model", tier)
            );
        }
        assert_eq!(
            EditFormat::parse_opt_in(" Hashline "),
            Some(EditFormat::Hashline)
        );
        assert_eq!(EditFormat::parse_opt_in(""), None);
    }

    #[test]
    fn checked_opt_in_refuses_typo_and_non_utf8() {
        use std::ffi::OsStr;
        assert_eq!(
            resolve_edit_format_checked("m", StrengthTier::Weak, None).unwrap(),
            EditFormat::WholeFile
        );
        assert_eq!(
            resolve_edit_format_checked("m", StrengthTier::Weak, Some(OsStr::new(" "))).unwrap(),
            EditFormat::WholeFile
        );
        assert_eq!(
            resolve_edit_format_checked("m", StrengthTier::Weak, Some(OsStr::new("hashline")))
                .unwrap(),
            EditFormat::Hashline
        );
        let err =
            resolve_edit_format_checked("m", StrengthTier::Weak, Some(OsStr::new("hashlien")))
                .unwrap_err();
        assert!(err.contains("VIBE_ASSEMBLY_EDIT_FORMAT"), "{err}");
        assert!(err.contains("hashlien"), "{err}");
        #[cfg(unix)]
        {
            use std::os::unix::ffi::OsStrExt;
            let err = resolve_edit_format_checked(
                "m",
                StrengthTier::Weak,
                Some(OsStr::from_bytes(&[0xff])),
            )
            .unwrap_err();
            assert!(err.contains("non-UTF8"), "{err}");
        }
    }
}
