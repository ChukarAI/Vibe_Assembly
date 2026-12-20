//! Gate-execution sandbox mode (ADR-095).
//!
//! Vocabulary borrowed from DeepSeek Harness's sandbox: exactly
//! three modes, closed enum, fail-closed parsing. The mode lives
//! in the role map (`limits.sandbox_mode`) because it is an
//! operator policy for the whole run, not a per-role model trait.
//! Enforcement (probe + wrap) lives in `va-harness::sandbox`;
//! this module is only the shared vocabulary so `va-core`'s role
//! map and the harness cannot drift on spelling.

use std::fmt;
use std::str::FromStr;

use serde::{Deserialize, Serialize};

/// How check/test subprocesses (which run model-written code) are
/// confined. Default `WorkspaceWrite`: confined where the platform
/// probe passes, current behaviour with a structured note where
/// it does not — confinement is never silently claimed.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum SandboxMode {
    /// Filesystem read-only (plus a private tmp). A check that
    /// must write build artifacts will fail — that is the mode
    /// working as stated, chosen by the operator.
    ReadOnly,
    /// Read-only everywhere except the workspace root (and the
    /// toolchain cache cargo needs for its lock).
    #[default]
    WorkspaceWrite,
    /// No confinement. Explicit operator opt-out; the run log
    /// states it.
    DangerFullAccess,
}

impl SandboxMode {
    pub fn as_str(&self) -> &'static str {
        match self {
            SandboxMode::ReadOnly => "read-only",
            SandboxMode::WorkspaceWrite => "workspace-write",
            SandboxMode::DangerFullAccess => "danger-full-access",
        }
    }
}

impl fmt::Display for SandboxMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for SandboxMode {
    type Err = String;

    /// Fail-closed: only the three canonical slugs parse.
    fn from_str(text: &str) -> Result<Self, Self::Err> {
        match text.trim().to_ascii_lowercase().as_str() {
            "read-only" => Ok(SandboxMode::ReadOnly),
            "workspace-write" => Ok(SandboxMode::WorkspaceWrite),
            "danger-full-access" => Ok(SandboxMode::DangerFullAccess),
            other => Err(format!(
                "unknown sandbox_mode `{}` (expected read-only|workspace-write|danger-full-access)",
                crate::model_profile::echoed_value(other)
            )),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sandbox_mode_parse_is_fail_closed() {
        assert_eq!(
            "read-only".parse::<SandboxMode>(),
            Ok(SandboxMode::ReadOnly)
        );
        assert_eq!(
            "workspace-write".parse::<SandboxMode>(),
            Ok(SandboxMode::WorkspaceWrite)
        );
        assert_eq!(
            "danger-full-access".parse::<SandboxMode>(),
            Ok(SandboxMode::DangerFullAccess)
        );
        assert!("full".parse::<SandboxMode>().is_err());
        assert_eq!(SandboxMode::default(), SandboxMode::WorkspaceWrite);
    }
}
