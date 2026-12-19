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
//! falls back to the tier default — and the eval report
//! always names the format actually dispatched, so a typo
//! can never silently mislabel a measurement.

use va_core::model_profile::StrengthTier;

/// Operator opt-in for the dispatched edit format
/// (ADR-145): `hashline`, `block`, or `whole_file`. Absent
/// or unrecognised means the tier registry decides.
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
/// per-model A/B measurement possible); absent or
/// unrecognised opt-in keeps the registry answer.
pub fn resolve_edit_format(model: &str, tier: StrengthTier, opt_in: Option<&str>) -> EditFormat {
    opt_in
        .and_then(EditFormat::parse_opt_in)
        .unwrap_or_else(|| edit_format_for(model, tier))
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
            // No opt-in and a typo'd opt-in both keep the
            // registry answer; the eval report names the
            // dispatched format, so neither can mislabel a
            // measurement run.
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
}
