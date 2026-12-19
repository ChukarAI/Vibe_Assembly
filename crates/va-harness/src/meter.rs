//! Run meter footer for Boss/escalation decisions (ADR-148).
//!
//! Research queue item 14, leaderboard-adjusted: a meter footer
//! (tokens/calls/elapsed/remaining budget) shown to the model.
//! The adjustment is the point. Persistence correlates with
//! score, so a pressure meter on the coder — "you have spent X,
//! hurry" — risks shrinking exactly the thing that wins: the
//! willingness to keep going until the root cause is fixed.
//! The meter therefore goes to the roles that make *decisions*
//! about persistence:
//!
//! - the Boss, on every replan (a planning round after at
//!   least one wire call; the first plan has nothing to meter
//!   and stays byte-identical), where step size, retry policy
//!   (ADR-147), and done-vs-continue are decided;
//! - the escalation round (ADR-117 model escalation, ADR-135
//!   gate-pressure escalation), where the incoming model
//!   decides how deep to re-read before patching.
//!
//! The ordinary coder never sees spend, calls, or elapsed. It
//! sees only the remaining budget phrased as permission — the
//! room is yours, prefer the complete change, do not shrink
//! the work to save budget — and only when a budget bound
//! actually exists (a cost cap or a run deadline). With no
//! bound set there is nothing honest to state, so the coder
//! prompt stays byte-identical.
//!
//! Everything rendered here is measured, never invented:
//! calls and prompt/completion bytes are the ADR-075 wire
//! accounting, tokens are the same bytes/4 estimate the
//! context-budget assertion uses (stated as an estimate),
//! elapsed is this segment's wall clock, and cost is measured
//! spend only — unpriced calls are excluded and the line says
//! so, so a remaining-budget figure is an upper bound, never
//! a fake exact zero (the ADR-143 honesty rule).

/// One measured snapshot of the run so far, taken at the
/// moment a decision prompt is built.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MeterSnapshot {
    /// Wire attempts sent so far (first tries, retries,
    /// fallbacks), every role.
    pub calls: u64,
    /// Prompt bytes sent (system + user), every attempt.
    pub prompt_bytes: u64,
    /// Completion bytes received on successful attempts.
    pub completion_bytes: u64,
    /// Wall-clock milliseconds since this segment started.
    pub elapsed_ms: u64,
    /// Measured spend in micro-dollars: only completions
    /// whose provider reported cost telemetry. Unpriced
    /// calls are excluded, never counted as $0.
    pub spent_micros: u64,
    /// Run-wide cost cap in micro-dollars; 0 = no cap set.
    pub cost_cap_micros: u64,
    /// Milliseconds left before the run deadline, when one
    /// is set.
    pub deadline_remaining_ms: Option<u64>,
}

impl MeterSnapshot {
    /// Estimated tokens sent + received: bytes/4 rounded up,
    /// the context surface's own estimate. An estimate,
    /// stated as one wherever it is rendered.
    pub fn estimated_tokens(&self) -> u64 {
        self.prompt_bytes
            .saturating_add(self.completion_bytes)
            .div_ceil(4)
    }

    /// Cost budget remaining by measured spend, when a cap
    /// is set. Saturates at 0 on overshoot (one call can
    /// overshoot the cap; its price is known only after it
    /// returns). An upper bound: unpriced calls may have
    /// spent more than the measured figure.
    pub fn cost_remaining_micros(&self) -> Option<u64> {
        if self.cost_cap_micros == 0 {
            None
        } else {
            Some(self.cost_cap_micros.saturating_sub(self.spent_micros))
        }
    }

    /// The one-line meter for a Boss replan or an escalation
    /// round: tokens/calls/elapsed/remaining budget, plus
    /// the persistence framing — the numbers inform the
    /// decision, they do not order a smaller step.
    pub fn decision_line(&self) -> String {
        let budget = match self.cost_remaining_micros() {
            Some(remaining) => format!(
                "cost budget {remaining} µ$ of {} µ$ remaining by measured spend \
                 ({} µ$ measured; unpriced calls are excluded, so true remaining may be less)",
                self.cost_cap_micros, self.spent_micros
            ),
            None => format!(
                "no cost cap set (measured spend {} µ$; unpriced calls are excluded — \
                 not proof of $0)",
                self.spent_micros
            ),
        };
        let deadline = match self.deadline_remaining_ms {
            Some(ms) => format!("; {} before the run deadline", format_duration_ms(ms)),
            None => "; no run deadline set".to_string(),
        };
        format!(
            "RUN METER (decision context, not pressure: persistence correlates with \
             success, so spend what remains on the root cause rather than shrinking \
             the work): {} model call(s) so far, ~{} tokens sent/received (estimated \
             from {} prompt+completion bytes), {} elapsed this segment, {budget}{deadline}.",
            self.calls,
            self.estimated_tokens(),
            self.prompt_bytes.saturating_add(self.completion_bytes),
            format_duration_ms(self.elapsed_ms),
        )
    }

    /// The coder's only meter: remaining budget as
    /// permission. No spend, no call count, no elapsed, no
    /// hurry — the remaining room is stated so the coder
    /// uses it (a read round, the complete change) instead
    /// of rationing itself. `None` when no budget bound
    /// exists: nothing honest to state, prompt unchanged.
    pub fn coder_permission_line(&self) -> Option<String> {
        let mut parts: Vec<String> = Vec::new();
        if let Some(remaining) = self.cost_remaining_micros() {
            parts.push(format!("{remaining} µ$ of cost budget (by measured spend)"));
        }
        if let Some(ms) = self.deadline_remaining_ms {
            parts.push(format!(
                "{} before the run deadline",
                format_duration_ms(ms)
            ));
        }
        if parts.is_empty() {
            return None;
        }
        Some(format!(
            "BUDGET PERMISSION: {} remain(s) for this run — that room is yours to \
             use. Prefer the complete, correct change over a hurried minimal one; \
             do not shrink the work to save budget, and take a read/graph round \
             when you need one.",
            parts.join(" and ")
        ))
    }
}

/// Compact human duration: `42s`, `3m 05s`, `1h 02m`.
/// Sub-second values read `0s` — the meter informs a
/// decision, it does not pretend to stopwatch precision.
pub fn format_duration_ms(ms: u64) -> String {
    let secs = ms / 1000;
    if secs < 60 {
        format!("{secs}s")
    } else if secs < 3600 {
        format!("{}m {:02}s", secs / 60, secs % 60)
    } else {
        format!("{}h {:02}m", secs / 3600, (secs % 3600) / 60)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn snapshot() -> MeterSnapshot {
        MeterSnapshot {
            calls: 7,
            prompt_bytes: 40_000,
            completion_bytes: 4_000,
            elapsed_ms: 185_000,
            spent_micros: 1_200,
            cost_cap_micros: 10_000,
            deadline_remaining_ms: Some(600_000),
        }
    }

    #[test]
    fn decision_line_carries_tokens_calls_elapsed_and_remaining() {
        let line = snapshot().decision_line();
        assert!(line.contains("7 model call(s) so far"), "{line}");
        // (40_000 + 4_000) / 4 = 11_000 estimated tokens.
        assert!(line.contains("~11000 tokens"), "{line}");
        assert!(line.contains("estimated"), "{line}");
        assert!(line.contains("3m 05s elapsed"), "{line}");
        assert!(line.contains("8800 µ$ of 10000 µ$ remaining"), "{line}");
        assert!(line.contains("10m 00s before the run deadline"), "{line}");
        // One line: a footer, not a section.
        assert!(!line.contains('\n'), "{line}");
        // Persistence framing, never a shrink order.
        assert!(line.contains("not pressure"), "{line}");
        assert!(line.contains("persistence correlates"), "{line}");
    }

    #[test]
    fn decision_line_states_unbounded_and_unpriced_honestly() {
        let mut snap = snapshot();
        snap.cost_cap_micros = 0;
        snap.spent_micros = 0;
        snap.deadline_remaining_ms = None;
        let line = snap.decision_line();
        assert!(line.contains("no cost cap set"), "{line}");
        assert!(line.contains("not proof of $0"), "{line}");
        assert!(line.contains("no run deadline set"), "{line}");
        assert_eq!(snap.cost_remaining_micros(), None);
    }

    #[test]
    fn remaining_saturates_at_zero_on_overshoot() {
        let mut snap = snapshot();
        snap.spent_micros = 12_000;
        assert_eq!(snap.cost_remaining_micros(), Some(0));
        assert!(snap.decision_line().contains("0 µ$ of 10000 µ$ remaining"));
    }

    #[test]
    fn coder_line_is_permission_only_never_pressure() {
        let line = snapshot().coder_permission_line().expect("bounded");
        assert!(line.starts_with("BUDGET PERMISSION:"), "{line}");
        assert!(line.contains("8800 µ$ of cost budget"), "{line}");
        assert!(line.contains("10m 00s before the run deadline"), "{line}");
        assert!(line.contains("room is yours to use"), "{line}");
        assert!(line.contains("do not shrink the work"), "{line}");
        // No spend-so-far, no call count, no elapsed: nothing
        // the coder could read as a meter running against it.
        for pressure in ["so far", "elapsed", "spent", "model call", "tokens"] {
            assert!(!line.contains(pressure), "{pressure} in: {line}");
        }
        assert!(!line.contains('\n'), "{line}");
    }

    #[test]
    fn coder_line_absent_when_no_bound_exists() {
        let mut snap = snapshot();
        snap.cost_cap_micros = 0;
        snap.deadline_remaining_ms = None;
        assert_eq!(snap.coder_permission_line(), None);
        // Either bound alone is enough to state permission.
        snap.deadline_remaining_ms = Some(60_000);
        assert!(snap.coder_permission_line().is_some());
        snap.deadline_remaining_ms = None;
        snap.cost_cap_micros = 5_000;
        assert!(snap.coder_permission_line().is_some());
    }

    #[test]
    fn duration_formatting() {
        assert_eq!(format_duration_ms(0), "0s");
        assert_eq!(format_duration_ms(42_999), "42s");
        assert_eq!(format_duration_ms(185_000), "3m 05s");
        assert_eq!(format_duration_ms(3_720_000), "1h 02m");
    }
}
