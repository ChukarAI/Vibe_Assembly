//! Deterministic failure taxonomy (ADR-157): one coarse category
//! per failed run/attempt, derived only from typed state — the
//! [`StopReason`], the terminal [`crate::engine::EngineError`]
//! variant, and (in eval) the deterministic check verdict. No
//! model ever labels a trace: LLM trace debugging measures ~11%
//! at best, so the label is a pure function an operator can
//! aggregate and filter on, and rewording an error message can
//! never reclassify a run.
//!
//! The taxonomy is deliberately coarser than [`StopReason`]:
//! stop reasons say exactly why one run stopped (the resume
//! decision), categories group deaths by where the fix lives
//! (the fleet decision — which class of failure is eating the
//! pass rate). Two refinements exist only where typed evidence
//! proves them, never by guessing from counters or event
//! presence:
//!
//! * `stagnation_identical` vs `gate_pressure`: the terminal
//!   stagnation variant's `identical` flag (ADR-117/135). From a
//!   bare `verification_failed` stop reason (a record written
//!   before ADR-157) the honest label is `gate_failure` — the
//!   refinement is not invented retroactively.
//! * `criterion_unmet` vs `review_reject`: the Boss completion
//!   review's terminal rejection (task requirements missing)
//!   vs the deterministic judge's rejection (the change itself
//!   refused). From a bare `review_rejected` stop reason the
//!   honest label is `review_reject`.
//!
//! `slice_coverage` is eval-only: the engine reported Done, the
//! deterministic check failed, and zero patches landed — no
//! slice ever covered the task. With patches landed the same
//! shape is `criterion_unmet` (work happened, the criterion
//! still is not met). A passing check carries no label even
//! when the engine errored: the check is the ground truth
//! (ADR-075), and labelling a pass as a failure class would
//! poison the aggregate.

use crate::engine::StopReason;

/// One deterministic failure category (ADR-157). `None` on a
/// run/attempt means it did not fail (or has not finished);
/// every finished failure carries exactly one category,
/// `unclassified` included — an unlabelled failure is a bug,
/// an honestly unclassified one is data.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FailureCategory {
    /// The completion chain never got an answer: upstream
    /// unavailable on every candidate, or the transport-retry
    /// budget stopped the burn. Fix lives in models/Router.
    Transport,
    /// Replies arrived but never became a usable envelope:
    /// unparseable output, the format budget, an envelope the
    /// schema rejected. Fix lives in model choice / prompting.
    Envelope,
    /// The model never entered (or refused) the protocol:
    /// protocol termination, or the missing-context refusal
    /// loop exhausted. Fix lives in model choice.
    Protocol,
    /// The identical failure repeated through the whole
    /// stagnation ladder (ADR-117/125). Fix lives in the task
    /// or the slice shape.
    StagnationIdentical,
    /// Distinct gate failures piled up to the consecutive cap
    /// (ADR-135). Fix lives in the task or the slice shape.
    GatePressure,
    /// A verification gate failed terminally with no typed
    /// stagnation evidence (plain verify failure, or a
    /// pre-ADR-157 `verification_failed` record).
    GateFailure,
    /// A role tried a tool outside its scope, or a write in a
    /// read-only mode. Fix lives in the role map / mode.
    Scope,
    /// Eval only: Done with zero patches landed and the
    /// deterministic check failing — no slice covered the task.
    SliceCoverage,
    /// A budget fired: cost, deadline, steps, or the pre-send
    /// context-window assertion. Fix lives in the caps.
    Budget,
    /// The deterministic judge rejected the change terminally
    /// (or a pre-ADR-157 `review_rejected` record, where the
    /// judge/completion-review split is unprovable).
    ReviewReject,
    /// The work landed but the criterion is not met: the Boss
    /// completion review named missing requirements, or (eval)
    /// Done + patches + a failing deterministic check.
    CriterionUnmet,
    /// The cancel marker stopped the run. Not a defect class;
    /// labelled so aggregates sum to the failed total.
    Cancelled,
    /// A finished failure no typed evidence classifies (plain
    /// abort, io, checkpoint review). Counted, never hidden:
    /// a growing `unclassified` share is itself the signal
    /// that a typed variant is missing.
    Unclassified,
}

impl FailureCategory {
    /// Every category, in declaration order — the filter
    /// vocabulary an error message or help text lists.
    pub const ALL: [FailureCategory; 13] = [
        FailureCategory::Transport,
        FailureCategory::Envelope,
        FailureCategory::Protocol,
        FailureCategory::StagnationIdentical,
        FailureCategory::GatePressure,
        FailureCategory::GateFailure,
        FailureCategory::Scope,
        FailureCategory::SliceCoverage,
        FailureCategory::Budget,
        FailureCategory::ReviewReject,
        FailureCategory::CriterionUnmet,
        FailureCategory::Cancelled,
        FailureCategory::Unclassified,
    ];

    /// The wire spelling (`transport`, `stagnation_identical`, …).
    pub fn as_str(&self) -> &'static str {
        match self {
            FailureCategory::Transport => "transport",
            FailureCategory::Envelope => "envelope",
            FailureCategory::Protocol => "protocol",
            FailureCategory::StagnationIdentical => "stagnation_identical",
            FailureCategory::GatePressure => "gate_pressure",
            FailureCategory::GateFailure => "gate_failure",
            FailureCategory::Scope => "scope",
            FailureCategory::SliceCoverage => "slice_coverage",
            FailureCategory::Budget => "budget",
            FailureCategory::ReviewReject => "review_reject",
            FailureCategory::CriterionUnmet => "criterion_unmet",
            FailureCategory::Cancelled => "cancelled",
            FailureCategory::Unclassified => "unclassified",
        }
    }

    /// Parse a wire spelling exactly. `None` for anything else —
    /// a filter typo must fail closed with the vocabulary
    /// named, never silently match zero runs.
    pub fn parse(text: &str) -> Option<FailureCategory> {
        FailureCategory::ALL
            .into_iter()
            .find(|category| category.as_str() == text)
    }

    /// The comma-joined vocabulary, for error/help text.
    pub fn vocabulary() -> String {
        FailureCategory::ALL
            .iter()
            .map(|category| category.as_str())
            .collect::<Vec<_>>()
            .join(", ")
    }

    /// The category a bare stop reason proves (ADR-157): the
    /// coarse mapping for records written before the exact
    /// label was persisted. `complete` proves no failure and
    /// reads `None`; every other reason maps to exactly one
    /// category. Refinements that need the terminal variant
    /// (stagnation shape, judge vs completion review) are NOT
    /// guessed here.
    pub fn from_stop_reason(stop_reason: StopReason) -> Option<FailureCategory> {
        match stop_reason {
            StopReason::Complete => None,
            StopReason::UpstreamUnavailable | StopReason::TransportRetryBudgetExhausted => {
                Some(FailureCategory::Transport)
            }
            StopReason::UnparseableOutput
            | StopReason::FormatBudgetExhausted
            | StopReason::EnvelopeRejected => Some(FailureCategory::Envelope),
            StopReason::ProtocolTermination | StopReason::RefusalExhausted => {
                Some(FailureCategory::Protocol)
            }
            StopReason::VerificationFailed => Some(FailureCategory::GateFailure),
            StopReason::ScopeDenied => Some(FailureCategory::Scope),
            StopReason::BudgetExhausted | StopReason::ContextBudgetExceeded => {
                Some(FailureCategory::Budget)
            }
            StopReason::ReviewRejected => Some(FailureCategory::ReviewReject),
            StopReason::Cancelled => Some(FailureCategory::Cancelled),
            StopReason::Other => Some(FailureCategory::Unclassified),
        }
    }

    /// The eval-attempt label (ADR-157): the deterministic check
    /// is the ground truth, so a passing attempt carries no
    /// label even when the engine errored. A failing attempt
    /// whose engine reported Done is `slice_coverage` when zero
    /// patches landed and `criterion_unmet` otherwise — the
    /// shape the stop-reason histogram used to hide inside
    /// `complete`. A failing attempt whose engine errored takes
    /// the exact category the terminal variant proved
    /// (`engine_category`, from
    /// [`crate::engine::EngineError::failure_category`]).
    pub fn for_eval_attempt(
        check_passed: bool,
        engine_ok: bool,
        patches_applied: u32,
        engine_category: Option<FailureCategory>,
    ) -> Option<FailureCategory> {
        if check_passed {
            return None;
        }
        if engine_ok {
            return Some(if patches_applied == 0 {
                FailureCategory::SliceCoverage
            } else {
                FailureCategory::CriterionUnmet
            });
        }
        // An engine error always proves a category; the
        // fallback keeps the invariant (every failed attempt
        // labelled) even if a caller passes None.
        Some(engine_category.unwrap_or(FailureCategory::Unclassified))
    }
}

impl std::fmt::Display for FailureCategory {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_category_round_trips_through_its_wire_spelling() {
        for category in FailureCategory::ALL {
            assert_eq!(FailureCategory::parse(category.as_str()), Some(category));
            let json = serde_json::to_string(&category).unwrap();
            assert_eq!(json, format!("\"{}\"", category.as_str()));
            let back: FailureCategory = serde_json::from_str(&json).unwrap();
            assert_eq!(back, category);
        }
        // A typo or a stop-reason spelling is not a category:
        // filters fail closed instead of matching nothing.
        assert_eq!(FailureCategory::parse("transprot"), None);
        assert_eq!(FailureCategory::parse("upstream_unavailable"), None);
        assert_eq!(FailureCategory::parse(""), None);
        assert!(FailureCategory::vocabulary().contains("stagnation_identical"));
    }

    #[test]
    fn every_stop_reason_maps_to_exactly_one_category_or_none() {
        // The full ADR-061 vocabulary, pinned: a new stop reason
        // must land in the taxonomy deliberately.
        let cases = [
            (StopReason::Complete, None),
            (
                StopReason::RefusalExhausted,
                Some(FailureCategory::Protocol),
            ),
            (
                StopReason::UpstreamUnavailable,
                Some(FailureCategory::Transport),
            ),
            (StopReason::BudgetExhausted, Some(FailureCategory::Budget)),
            (
                StopReason::VerificationFailed,
                Some(FailureCategory::GateFailure),
            ),
            (
                StopReason::ReviewRejected,
                Some(FailureCategory::ReviewReject),
            ),
            (StopReason::Cancelled, Some(FailureCategory::Cancelled)),
            (StopReason::ScopeDenied, Some(FailureCategory::Scope)),
            (
                StopReason::UnparseableOutput,
                Some(FailureCategory::Envelope),
            ),
            (
                StopReason::FormatBudgetExhausted,
                Some(FailureCategory::Envelope),
            ),
            (
                StopReason::EnvelopeRejected,
                Some(FailureCategory::Envelope),
            ),
            (
                StopReason::TransportRetryBudgetExhausted,
                Some(FailureCategory::Transport),
            ),
            (
                StopReason::ContextBudgetExceeded,
                Some(FailureCategory::Budget),
            ),
            (
                StopReason::ProtocolTermination,
                Some(FailureCategory::Protocol),
            ),
            (StopReason::Other, Some(FailureCategory::Unclassified)),
        ];
        for (reason, expected) in cases {
            assert_eq!(
                FailureCategory::from_stop_reason(reason),
                expected,
                "{reason}"
            );
        }
    }

    #[test]
    fn eval_attempt_label_follows_the_check_not_the_engine() {
        // Passing check: no label, even on an engine error.
        assert_eq!(
            FailureCategory::for_eval_attempt(true, false, 0, Some(FailureCategory::Transport)),
            None
        );
        assert_eq!(FailureCategory::for_eval_attempt(true, true, 3, None), None);
        // Done + failing check: coverage vs criterion by patches.
        assert_eq!(
            FailureCategory::for_eval_attempt(false, true, 0, None),
            Some(FailureCategory::SliceCoverage)
        );
        assert_eq!(
            FailureCategory::for_eval_attempt(false, true, 2, None),
            Some(FailureCategory::CriterionUnmet)
        );
        // Engine error + failing check: the exact typed label.
        assert_eq!(
            FailureCategory::for_eval_attempt(
                false,
                false,
                1,
                Some(FailureCategory::StagnationIdentical)
            ),
            Some(FailureCategory::StagnationIdentical)
        );
        // The invariant holds even for a caller that lost it.
        assert_eq!(
            FailureCategory::for_eval_attempt(false, false, 1, None),
            Some(FailureCategory::Unclassified)
        );
    }
}
