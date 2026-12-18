//! Per-model edit-format registry (ADR-131).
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

use va_core::model_profile::StrengthTier;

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
}

impl EditFormat {
    pub fn as_str(self) -> &'static str {
        match self {
            EditFormat::Block => "block",
            EditFormat::WholeFile => "whole_file",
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
/// local well-formedness data comes first.
pub fn edit_format_for(_model: &str, tier: StrengthTier) -> EditFormat {
    match tier {
        StrengthTier::Weak => EditFormat::WholeFile,
        StrengthTier::Standard | StrengthTier::Strong => EditFormat::Block,
    }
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
}
