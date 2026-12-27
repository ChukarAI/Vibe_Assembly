//! Structured, actionable errors for the agent surface (ADR-024).
//!
//! Every failure on the agent surface reports the same shape: a stable
//! `code` a caller can switch on, a human `message`, a `fix` telling the
//! caller exactly what to do next, and `suggestions` / `alternatives`
//! when a close match exists. Nothing here invents data: suggestions come
//! from edit distance over a caller-supplied candidate list (role names,
//! advertised model ids, known run ids) — never from a guess.

use serde_json::{json, Value};

/// Levenshtein edit distance over chars. Inputs here are short (role
/// names, model ids, run ids); the quadratic table is fine.
pub fn levenshtein(a: &str, b: &str) -> usize {
    let a: Vec<char> = a.chars().collect();
    let b: Vec<char> = b.chars().collect();
    let mut prev: Vec<usize> = (0..=b.len()).collect();
    let mut cur = vec![0; b.len() + 1];
    for (i, ca) in a.iter().enumerate() {
        cur[0] = i + 1;
        for (j, cb) in b.iter().enumerate() {
            let cost = usize::from(ca != cb);
            cur[j + 1] = (prev[j + 1] + 1).min(cur[j] + 1).min(prev[j] + cost);
        }
        std::mem::swap(&mut prev, &mut cur);
    }
    prev[b.len()]
}

/// Closest candidate to `input`, when it is close enough to be a plausible
/// typo: edit distance <= 2, or `input` is a non-empty prefix of the
/// candidate. The prefix rule matters for run ids, which are long — a
/// shared 6+ character prefix is the useful signal there, not a small
/// edit distance over the whole id.
pub fn suggest_closest<'a>(input: &str, candidates: &[&'a str]) -> Option<&'a str> {
    if input.is_empty() || candidates.is_empty() {
        return None;
    }
    let mut best: Option<(&str, usize)> = None;
    for candidate in candidates {
        if candidate.starts_with(input) && input.len() >= 6 {
            return Some(candidate);
        }
        let d = levenshtein(input, candidate);
        let close = d <= 2;
        if close && best.is_none_or(|(_, bd)| d < bd) {
            best = Some((candidate, d));
        }
    }
    best.map(|(c, _)| c)
}

/// One structured agent error: a stable code, a message, the fix, and
/// (when they exist) a did-you-mean suggestion and alternatives.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AgentError {
    pub code: &'static str,
    pub message: String,
    pub fix: String,
    pub suggestions: Vec<String>,
    pub alternatives: Vec<String>,
}

impl AgentError {
    pub fn new(code: &'static str, message: impl Into<String>, fix: impl Into<String>) -> Self {
        Self {
            code,
            message: message.into(),
            fix: fix.into(),
            suggestions: Vec::new(),
            alternatives: Vec::new(),
        }
    }

    pub fn with_suggestions(mut self, suggestions: Vec<String>) -> Self {
        self.suggestions = suggestions;
        self
    }

    pub fn with_alternatives(mut self, alternatives: Vec<String>) -> Self {
        self.alternatives = alternatives;
        self
    }

    /// The `next_action` a caller switches on (ADR-450), derived
    /// from the stable code, never from parsing the message: a
    /// stated name or value the caller can correct is
    /// `fix_arguments`, an unreachable Router is
    /// `start_router_or_offline_mock`, a plan awaiting its caller
    /// is `submit_step`, and every other failure is `inspect`,
    /// never mislabelled as an argument refusal.
    pub fn next_action(&self) -> &'static str {
        match self.code {
            "router_unreachable" => "start_router_or_offline_mock",
            "plan_awaiting_caller" => "submit_step",
            code if code.starts_with("invalid_")
                || code.starts_with("unknown_")
                || code.starts_with("empty_")
                || code.starts_with("duplicate_") =>
            {
                "fix_arguments"
            }
            _ => "inspect",
        }
    }

    /// `{"error": {"code", "message", "fix", "suggestions",
    /// "alternatives"}, "next_action", "next_action_detail"}` —
    /// the shape the CLI `--json` errors and the MCP agent tools
    /// return. ADR-450: the top-level next_action pair rides
    /// beside the structured error so a machine caller switches
    /// on it instead of parsing the fix prose; the detail is the
    /// fix itself, stated once.
    pub fn to_json(&self) -> Value {
        json!({
            "error": {
                "code": self.code,
                "message": self.message,
                "fix": self.fix,
                "suggestions": self.suggestions,
                "alternatives": self.alternatives,
            },
            "next_action": self.next_action(),
            "next_action_detail": self.fix,
        })
    }
}

impl std::fmt::Display for AgentError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "[{}] {} Fix: {}", self.code, self.message, self.fix)?;
        if !self.suggestions.is_empty() {
            write!(f, " Did you mean: {}?", self.suggestions.join(", "))?;
        }
        Ok(())
    }
}

impl std::error::Error for AgentError {}

/// Unknown role name, with a did-you-mean over every role
/// the parser accepts (plus the legacy `hermes` alias).
/// ADR-404: the list derives from `Role::all`, never a
/// hand-kept copy: finder (ADR-146) bound in the parser,
/// the role map, roles-set, and recommend while this fix
/// still listed six roles and `findr` earned no suggestion.
pub fn unknown_role(input: &str) -> AgentError {
    let mut roles: Vec<&str> = crate::knowledge::Role::all()
        .iter()
        .map(|role| role.as_str())
        .collect();
    let fix = format!("use one of {}", roles.join("|"));
    roles.push("hermes");
    let suggestion = suggest_closest(input, &roles).map(str::to_string);
    let mut err = AgentError::new("unknown_role", format!("unknown role `{input}`"), fix);
    if let Some(s) = suggestion {
        err = err.with_suggestions(vec![s]);
    }
    err
}

/// Unknown model id, with a did-you-mean over the advertised pool when the
/// caller has one. `advertised` is the live Router list; when it is empty
/// (Router unreachable) there is nothing honest to suggest from.
pub fn unknown_model(input: &str, advertised: &[&str]) -> AgentError {
    let suggestion = suggest_closest(input, advertised).map(str::to_string);
    let mut err = AgentError::new(
        "unknown_model",
        format!("unknown model `{input}`"),
        "list the Router's live models with `agent models` and pick an advertised id",
    );
    if let Some(s) = suggestion {
        err = err.with_suggestions(vec![s]);
    }
    err
}

/// The Router did not answer `GET /v1/models`.
pub fn router_unreachable(detail: &str) -> AgentError {
    AgentError::new(
        "router_unreachable",
        format!("Vibe Router did not answer GET /v1/models: {detail}"),
        "start your Vibe Router, or point VIBE_ROUTER_URL / VIBE_ROUTER_HOST+VIBE_ROUTER_PORT at a running one (`up` only probes — it spawns a `vibe-router` binary installed beside Assembly when one is present, it cannot start a Router you do not have); use --offline-mock for a run that must not touch the Router",
    )
}

/// A Router endpoint override (`VIBE_ROUTER_URL` / `VIBE_ROUTER_HOST`
/// / `VIBE_ROUTER_PORT` / `VIBE_ROUTER_PATH` / `VIBE_ROUTER_CHAT_PATH`)
/// is set but malformed (ADR-057). The run refuses before any call:
/// silently falling back to the default Router would hide the typo
/// and send completions somewhere the operator did not choose.
pub fn invalid_router_endpoint(detail: &str) -> AgentError {
    AgentError::new(
        "invalid_router_endpoint",
        detail.to_string(),
        "fix or unset the named VIBE_ROUTER_* variable (default endpoint is http://127.0.0.1:20128); no Router call was made",
    )
}

/// The models-fetch timeout override (`--models-timeout-ms` /
/// `models_timeout_ms` / `VIBE_ROUTER_MODELS_TIMEOUT_MS`, ADR-073)
/// is malformed or out of range. The call refuses before any Router
/// traffic: silently clamping or falling back to the 900 ms default
/// would hide the typo and re-create the spurious pre-flight
/// failure the override exists to fix.
pub fn invalid_models_timeout(detail: &str) -> AgentError {
    AgentError::new(
        "invalid_models_timeout",
        detail.to_string(),
        "set the models timeout to a whole number of milliseconds 100..=30000 \
         (--models-timeout-ms, MCP models_timeout_ms, or VIBE_ROUTER_MODELS_TIMEOUT_MS), \
         or unset it for the 900 ms default; no Router call was made",
    )
}

/// A run id with no record under `.ai/agent_runs/`.
pub fn unknown_run(run_id: &str, known_ids: &[String]) -> AgentError {
    let candidates: Vec<&str> = known_ids.iter().map(String::as_str).collect();
    let suggestion = suggest_closest(run_id, &candidates).map(str::to_string);
    let mut err = AgentError::new(
        "unknown_run",
        format!("no run with id `{run_id}`"),
        "list known runs with `vibe-assembly-agent runs --json` (human CLI: `vibe-assembly agent runs --json`)",
    );
    if let Some(s) = suggestion {
        err = err.with_suggestions(vec![s]);
    }
    err
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn router_unreachable_fix_does_not_promise_up_starts_a_router() {
        // ADR-152: `up` only probes (spawning a sibling binary when
        // present); the fix must say so and name the offline path.
        let err = router_unreachable("connect: Connection refused");
        assert_eq!(err.code, "router_unreachable");
        assert!(err.fix.contains("only probes"), "{}", err.fix);
        assert!(err.fix.contains("--offline-mock"), "{}", err.fix);
        assert!(err.fix.contains("VIBE_ROUTER_URL"), "{}", err.fix);
    }

    #[test]
    fn levenshtein_counts_edits() {
        assert_eq!(levenshtein("", ""), 0);
        assert_eq!(levenshtein("boss", "boss"), 0);
        assert_eq!(levenshtein("bos", "boss"), 1);
        assert_eq!(levenshtein("b oss", "boss"), 1);
        assert_eq!(levenshtein("code", "debug"), 5);
    }

    #[test]
    fn suggestions_catch_typos_and_prefixes() {
        assert_eq!(
            suggest_closest("bos", &["boss", "code", "debug"]),
            Some("boss")
        );
        assert_eq!(
            suggest_closest("cod", &["boss", "code", "debug"]),
            Some("code")
        );
        // Far away: nothing to suggest, rather than a wrong guess.
        assert_eq!(suggest_closest("wizard", &["boss", "code"]), None);
        // Long-id prefix rule.
        assert_eq!(
            suggest_closest("run-9f2c", &["run-9f2c41ab77", "run-00112233"]),
            Some("run-9f2c41ab77")
        );
        assert_eq!(suggest_closest("", &["boss"]), None);
    }

    #[test]
    fn unknown_role_suggests_the_canonical_name() {
        let err = unknown_role("bos");
        assert_eq!(err.code, "unknown_role");
        assert_eq!(err.suggestions, vec!["boss".to_string()]);
        assert!(err.fix.contains("boss|code|debug"));
        let err = unknown_role("wizard");
        assert!(err.suggestions.is_empty());
    }

    #[test]
    fn unknown_role_names_every_role_the_parser_accepts() {
        // ADR-404: finder (ADR-146) is a role the parser, the
        // role map, roles-set, and recommend all accept, but
        // the unknown-role fix listed six roles and the
        // suggestion pool omitted finder, so `findr` earned
        // no suggestion and the fix stated a role set smaller
        // than the one that binds. Derive the expectation
        // from Role::all so a future role cannot drift out
        // of the error the same way.
        let err = unknown_role("findr");
        assert_eq!(err.suggestions, vec!["finder".to_string()]);
        for role in crate::knowledge::Role::all() {
            assert!(
                err.fix.contains(role.as_str()),
                "fix must name {}: {}",
                role.as_str(),
                err.fix
            );
            assert!(
                crate::knowledge::Role::parse(role.as_str()).is_some(),
                "{} must parse",
                role.as_str()
            );
        }
        // The legacy alias still suggests, and a far miss
        // still suggests nothing.
        assert_eq!(
            unknown_role("herme").suggestions,
            vec!["hermes".to_string()]
        );
        assert!(unknown_role("wizard").suggestions.is_empty());
    }

    #[test]
    fn error_json_shape_is_stable() {
        let err = unknown_model("gpt-5x", &["gpt-5.2", "claude-sonnet-4.6"]);
        let v = err.to_json();
        assert_eq!(v["error"]["code"], "unknown_model");
        assert_eq!(v["error"]["suggestions"][0], "gpt-5.2");
        assert!(v["error"]["fix"].as_str().unwrap().contains("agent models"));
    }

    #[test]
    fn unknown_run_suggests_a_known_id() {
        let known = vec!["run-9f2c41ab77".to_string(), "run-00112233".to_string()];
        let err = unknown_run("run-9f2c", &known);
        assert_eq!(err.suggestions, vec!["run-9f2c41ab77".to_string()]);
        let err = unknown_run("run-deadbeef", &known);
        assert!(err.suggestions.is_empty());
        // ADR-544: the fix names the exact runnable command
        // for the surface, never a bare `agent runs`.
        assert!(
            err.fix.contains("vibe-assembly-agent runs --json"),
            "{}",
            err.fix
        );
        assert!(!err.fix.contains("`agent runs`"), "{}", err.fix);
    }
}
