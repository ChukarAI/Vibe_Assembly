//! Structured per-slice receipts (ADR-143).
//!
//! Every completed or failed slice (one engine step: the bounded
//! unit the Boss dispatched to a coder/debug model) leaves one
//! receipt in the run's event log: which models were called, how
//! many wire attempts it took, prompt/completion bytes, measured
//! latency, the gate evidence it ended on (command + tree hash,
//! ADR-142), its outcome, any quota/rate-limit signal the upstream
//! stated, and what it cost — stated as measured, partial, or
//! unknown. Unknown cost is never rendered as $0: a completion
//! whose provider reported no cost telemetry is unpriced, and the
//! receipt says so instead of inventing a zero. The only known
//! zeros are a slice that sent no wire attempt at all and a
//! `local:` target (the operator's own endpoint, priced $0 by
//! construction, ADR-113). A model name ending in `:free` is not
//! proof of zero billing — quota is still consumed — so it stays
//! unknown until telemetry prices it.
//!
//! Quota-aware rotation itself belongs to Vibe Router; Assembly's
//! side is only to surface the signal honestly in the receipt so
//! an operator (or the Router, reading the log) can see which
//! model was rate-limited or quota-exhausted, on which slice.
//! No rotation is built here.
//!
//! ADR-193 (subscription-token saving): every receipt also
//! splits measured bytes into Boss (the subscription seat:
//! plan/review) vs coder (every non-Boss role: code, debug,
//! judge, agent, chat, finder). Bytes are measured; tokens and
//! savings are estimates, always labelled with their method.

use serde::{Deserialize, Serialize};

use crate::agent_events::AgentEventKind;

/// How much of a slice's (or run's) cost is actually known.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum CostState {
    /// Every wire attempt is priced (telemetry, local zero, or
    /// no attempt at all): the measured sum is the whole cost.
    Measured,
    /// Some attempts are priced and some are not: the measured
    /// sum is a floor, never the total.
    Partial,
    /// No attempt is priced (or pricing was never recorded):
    /// the cost is unknown — not zero.
    #[default]
    Unknown,
}

impl CostState {
    pub fn as_str(&self) -> &'static str {
        match self {
            CostState::Measured => "measured",
            CostState::Partial => "partial",
            CostState::Unknown => "unknown",
        }
    }
}

impl std::fmt::Display for CostState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// One quota/rate-limit signal an upstream stated during a slice.
/// `kind` is `rate_limited` (HTTP 429 / too-many-requests class)
/// or `quota_exhausted` (quota/credit class); `detail` carries
/// the upstream's own words, truncated — the classification never
/// replaces the evidence.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct QuotaSignal {
    pub model: String,
    pub kind: String,
    pub detail: String,
}

/// Classify an upstream failure text as a quota/rate-limit
/// signal, when it is one. Deterministic phrase scan over the
/// transport error the planner already classified as
/// fallback-eligible; anything else is not a quota signal and
/// returns `None` (a 502 is an outage, not a quota statement).
pub fn classify_quota_signal(text: &str) -> Option<&'static str> {
    let lower = text.to_ascii_lowercase();
    const QUOTA: &[&str] = &[
        "insufficient_quota",
        "quota exceeded",
        "quota_exceeded",
        "quota exhausted",
        "out of quota",
        "out of credits",
        "insufficient credits",
        "credit balance",
        "billing hard limit",
    ];
    if QUOTA.iter().any(|phrase| lower.contains(phrase)) {
        return Some("quota_exhausted");
    }
    const RATE: &[&str] = &[
        "http 429",
        "status 429",
        "429 too many",
        "rate limit",
        "rate_limit",
        "rate-limited",
        "rate limited",
        "too many requests",
        // ADR-199: the per-model cap shape a live eval hit as
        // HTTP 413, not 429.
        "tokens per minute",
        "requests per minute",
    ];
    if RATE.iter().any(|phrase| lower.contains(phrase)) {
        return Some("rate_limited");
    }
    None
}

/// One slice's structured receipt (ADR-143). Serialized inside
/// the `slice_receipt` event and aggregated into the run summary.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SliceReceipt {
    /// Logical engine step within the run (resume segments keep
    /// counting, so receipts never collide across segments).
    pub step: u32,
    /// The step's action label (`patch src/lib.rs`,
    /// ``verify `cargo test` ``, `done`, …), or `unfinished`
    /// for a slice the run died inside before an action landed.
    pub action: String,
    /// `done_verified` | `verified` (gate pass) | `applied`
    /// (patch landed, judge passed, gate not yet run) |
    /// `unverified` | `judge_rejected` | `gate_failed` |
    /// `write_failed` |
    /// `aborted` | `completed` (chat) | `failed` | `cancelled`.
    pub outcome: String,
    /// Distinct models called during the slice, in call order.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub models: Vec<String>,
    /// Wire attempts sent (first tries, retries, fallbacks).
    pub calls: u64,
    /// Attempts that failed on the wire.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub failed_calls: u64,
    pub prompt_bytes: u64,
    pub completion_bytes: u64,
    /// Measured Boss-seat split (ADR-193): wire attempts and
    /// prompt/completion bytes for role `boss` only.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub boss_calls: u64,
    #[serde(default, skip_serializing_if = "is_zero")]
    pub boss_prompt_bytes: u64,
    #[serde(default, skip_serializing_if = "is_zero")]
    pub boss_completion_bytes: u64,
    /// Measured coder-seat split: every non-Boss role.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub coder_calls: u64,
    #[serde(default, skip_serializing_if = "is_zero")]
    pub coder_prompt_bytes: u64,
    #[serde(default, skip_serializing_if = "is_zero")]
    pub coder_completion_bytes: u64,
    /// Sum of measured per-attempt wall latency.
    pub latency_ms_total: u64,
    pub latency_ms_max: u64,
    /// Patches/rewrites that landed during the slice.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub patches: u32,
    /// The last verification command run in the slice, if any.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gate_command: Option<String>,
    /// Whether that verification passed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gate_passed: Option<bool>,
    /// Tree hash the gate evidence certifies (ADR-142), when
    /// this slice ended on a terminal gate pass or an accepted
    /// `Done`. `None` = no tree-bound evidence for this slice,
    /// stated rather than implied.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gate_tree: Option<String>,
    pub cost_state: CostState,
    /// Sum of priced attempts in micro-dollars. `None` when
    /// nothing was priced — unknown, never a fake zero. With
    /// `cost_state: partial` this is a floor.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub measured_cost_micros: Option<u64>,
    /// Attempts whose cost is known (telemetry or local zero).
    pub priced_calls: u64,
    /// Attempts sent with no cost reported. These are the
    /// reason a cost reads partial/unknown instead of a number.
    pub unknown_cost_calls: u64,
    /// Quota/rate-limit signals stated during the slice.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub quota_signals: Vec<QuotaSignal>,
    /// Terminal detail for a failed/cancelled slice (the run's
    /// error, truncated); empty on an ordinary step receipt.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub detail: String,
}

/// Whether a stated gate tree is a hash its writer
/// took (ADR-572): `worktree_tree_hash` stamps `git
/// write-tree`'s output verbatim, a lowercase hex
/// object id of 40 characters (SHA-1 repositories)
/// or 64 (SHA-256). The step event and the slice
/// receipt judge the same shape, so neither surface
/// certifies gate evidence bound to a tree no
/// writer named.
pub(crate) fn gate_tree_hash_shaped(tree: &str) -> bool {
    matches!(tree.len(), 40 | 64)
        && tree
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

/// Shape bounds every slice receipt must satisfy, wherever it
/// came from (ADR-305): the accumulator mints one coherent
/// story, so a receipt stating two is corrupt or hand-edited.
/// The sharpest forgery claimed measured $0 for calls nobody
/// priced; with no ModelCall events beside it the summary
/// aggregated that as a measured zero, breaking the ADR-143
/// honesty rule. The legacy pre-split shape (every Boss/coder
/// split field absent, ADR-193) and a `done_verified` whose
/// tree hash could not be taken stay loadable.
pub fn validate_receipt_shape(receipt: &SliceReceipt) -> Result<(), String> {
    let refuse = |why: &str| -> String {
        format!("slice receipt for step {} {why}; refusing", receipt.step)
    };
    if receipt.action.trim().is_empty() {
        return Err(refuse("states no action"));
    }
    // ADR-567: the receipt states a step its writer took,
    // as a step event states a step its writer took
    // (ADR-549). The sink mints a step receipt from the
    // StepFinished label `describe` stamps (done, abort,
    // patch, rewrite, hashline, or verify) through
    // `outcome_for_step`, and a terminal flush from the
    // started label or the chat/unfinished label its
    // outcome proves, at a step from the first; the
    // accumulator lists each called model once per wire
    // attempt at most and notes a quota signal only for
    // a model the slice called (or `unknown` when the
    // terminal detail names none). A crafted receipt
    // stating a done-verified write, a gate failure with
    // no gate verdict, more models than calls, or a
    // quota signal for a model never called validated
    // clean, and the digest certified its outcome,
    // gate story, and quota signal verbatim.
    if receipt.step == 0 {
        return Err(refuse("states step 0; slices count from the first step"));
    }
    let action = receipt.action.as_str();
    // ADR-590: the label states the
    // workspace-relative path check_write
    // confined, never an escaped write.
    let write_action = ["patch ", "rewrite "].iter().any(|prefix| {
        action
            .strip_prefix(prefix)
            .is_some_and(crate::stated_write_path_binds)
    });
    // ADR-569: the receipt states gate evidence its
    // step ran, the residual ADR-567 named. `describe`
    // stamps a hashline label with its anchored range
    // (the shape the step event already must state,
    // ADR-549), a Verification event is emitted only
    // by the verify step itself and by the fresh-gate
    // re-run inside a Done, and a gate tree stamps
    // only a terminal verify pass or an accepted Done;
    // a crafted receipt stating a hashline with no
    // anchor, a verify beside another command's gate,
    // gate fields inside a write slice, or a gate tree
    // beside a judge-passed write validated clean, and
    // the digest certified gate evidence no step ran.
    // A Done's evidence command and a flush receipt's
    // last-run gate bind as before.
    let anchor = |text: &str| {
        let Some((line, hash)) = text.split_once('#') else {
            return false;
        };
        !line.is_empty()
            && line.chars().all(|c| c.is_ascii_digit())
            && hash.len() == 4
            && hash
                .chars()
                .all(|c| c.is_ascii_digit() || ('A'..='F').contains(&c))
    };
    let hashline_action = action.strip_prefix("hashline ").is_some_and(|rest| {
        rest.rsplit_once(' ').is_some_and(|(path, range)| {
            crate::stated_write_path_binds(path)
                && range
                    .split_once('-')
                    .is_some_and(|(start, end)| anchor(start) && anchor(end))
        })
    });
    if (action == "hashline" || action.starts_with("hashline ")) && !hashline_action {
        return Err(refuse(&format!(
            "states action `{action}`; a hashline label states its path and anchored range"
        )));
    }
    let verify_command = action
        .strip_prefix("verify `")
        .and_then(|rest| rest.strip_suffix('`'))
        .filter(|command| !command.trim().is_empty());
    let verify_action = verify_command.is_some();
    let label_action = action == "done"
        || action.starts_with("abort: ")
        || write_action
        || hashline_action
        || verify_action;
    let outcome_binds = match receipt.outcome.as_str() {
        "done_verified" => action == "done" && receipt.gate_passed != Some(false),
        "applied" => write_action,
        "verified" => {
            label_action
                && action != "done"
                && !action.starts_with("abort: ")
                && !(write_action && receipt.patches > 0)
                && receipt.gate_passed != Some(false)
                && (!verify_action || receipt.gate_passed == Some(true))
        }
        "unverified" => action == "done" || hashline_action,
        "judge_rejected" => {
            action == "done" || hashline_action || (write_action && receipt.patches == 0)
        }
        "gate_failed" => verify_action && receipt.gate_passed == Some(false),
        "write_failed" => write_action,
        "aborted" => action.starts_with("abort: "),
        "completed" => label_action || action == "chat",
        "failed" | "cancelled" => label_action || action == "unfinished",
        _ => true,
    };
    if !outcome_binds {
        return Err(refuse(&format!(
            "states outcome `{}` beside action `{action}`, {} patch(es), and gate_passed {:?};              a stated outcome is the one its step minted",
            receipt.outcome, receipt.patches, receipt.gate_passed
        )));
    }
    if receipt.models.len() as u64 > receipt.calls {
        return Err(refuse(&format!(
            "lists {} models beside {} wire call(s); each stated model was called",
            receipt.models.len(),
            receipt.calls
        )));
    }
    const OUTCOMES: &[&str] = &[
        "done_verified",
        "verified",
        "applied",
        "unverified",
        "judge_rejected",
        "gate_failed",
        "write_failed",
        "aborted",
        "completed",
        "failed",
        "cancelled",
    ];
    if !OUTCOMES.contains(&receipt.outcome.as_str()) {
        return Err(refuse(&format!(
            "states outcome `{}`, outside the receipt vocabulary",
            receipt.outcome
        )));
    }
    if receipt.models.iter().any(|m| m.trim().is_empty())
        || receipt
            .models
            .iter()
            .enumerate()
            .any(|(i, m)| receipt.models[..i].contains(m))
    {
        return Err(refuse("lists a blank or duplicate model"));
    }
    if receipt.failed_calls > receipt.calls {
        return Err(refuse("states more failed calls than calls"));
    }
    if receipt.priced_calls.checked_add(receipt.unknown_cost_calls) != Some(receipt.calls) {
        return Err(refuse(
            "states priced plus unpriced calls that do not make its call count",
        ));
    }
    // Cost state is derived, never chosen (ADR-143): the
    // accumulator's own derivation is the only honest shape.
    let coherent_cost = match receipt.cost_state {
        CostState::Measured => {
            receipt.unknown_cost_calls == 0 && receipt.measured_cost_micros.is_some()
        }
        CostState::Partial => {
            receipt.priced_calls > 0
                && receipt.unknown_cost_calls > 0
                && receipt.measured_cost_micros.is_some()
        }
        CostState::Unknown => {
            receipt.priced_calls == 0
                && receipt.unknown_cost_calls > 0
                && receipt.measured_cost_micros.is_none()
        }
    };
    if !coherent_cost {
        return Err(refuse(&format!(
            "states cost_state `{}` beside {} priced and {} unpriced call(s)              and measured_cost_micros {:?}",
            receipt.cost_state, receipt.priced_calls, receipt.unknown_cost_calls,
            receipt.measured_cost_micros
        )));
    }
    // ADR-596: measured spend states a priced
    // attempt behind it, beside the wire attempts
    // ADR-583 judges. The accumulator grows its
    // measured sum only on a Completion, which
    // prices the attempt it follows or follows a
    // local attempt already priced at its
    // ModelCall, so a measured sum beside no
    // priced attempt is spend no wire attempt
    // made; a crafted receipt stating measured
    // spend beside no call validated clean and
    // the digest certified the invented sum. The
    // no-call measured zero and a priced measured
    // sum bind as before.
    if receipt.priced_calls == 0
        && receipt
            .measured_cost_micros
            .is_some_and(|measured| measured > 0)
    {
        return Err(refuse(&format!(
            "states measured_cost_micros {} beside no priced call; \
             a measured sum states the priced attempts behind it",
            receipt.measured_cost_micros.unwrap_or(0)
        )));
    }
    if receipt.calls == 0
        && (!receipt.models.is_empty()
            || receipt.prompt_bytes > 0
            || receipt.completion_bytes > 0
            || receipt.latency_ms_total > 0
            || receipt.latency_ms_max > 0)
    {
        return Err(refuse(
            "states no wire calls beside models, bytes, or latency",
        ));
    }
    if receipt.calls > 0 && receipt.models.is_empty() {
        return Err(refuse("states wire calls but no model called"));
    }
    // ADR-583: the receipt states the wire attempts
    // its accumulator folded, as a ModelCall event
    // states the attempt its writer sent (ADR-577)
    // and a chat call record states the call behind
    // a reply (ADR-299). The accumulator sums each
    // attempt's system-plus-user prompt bytes and
    // its completion bytes (zero on a failure, which
    // has no completion to measure), splits the same
    // sums by seat, and prices a `local:` attempt
    // zero by construction (ADR-113) as it observes
    // it; a crafted receipt stating a call under no
    // prompt, completion bytes beside every attempt
    // failed, a seat call under no prompt, or an
    // unpriced attempt beside only local models
    // validated clean, and the digest certified
    // usage and cost honesty no wire attempt made.
    // A no-call slice, an empty successful reply, a
    // mixed local/remote slice stating its unpriced
    // remote attempt, and the legacy pre-split shape
    // bind as before; the byte and latency values
    // state measured facts no boundary re-derives.
    if receipt.calls > 0 && receipt.prompt_bytes == 0 {
        return Err(refuse(
            "states wire calls beside 0 prompt bytes; a stated call states \
             the system prompt its attempt sent",
        ));
    }
    if receipt.calls > 0 && receipt.failed_calls == receipt.calls && receipt.completion_bytes > 0 {
        return Err(refuse(&format!(
            "states every attempt failed beside {} completion bytes; \
             a failed attempt delivers no completion",
            receipt.completion_bytes
        )));
    }
    if (receipt.boss_calls > 0 && receipt.boss_prompt_bytes == 0)
        || (receipt.coder_calls > 0 && receipt.coder_prompt_bytes == 0)
    {
        return Err(refuse(
            "states a seat call beside 0 seat prompt bytes; a stated seat \
             call states the system prompt its attempt sent",
        ));
    }
    if receipt.calls > 0
        && receipt.unknown_cost_calls > 0
        && receipt
            .models
            .iter()
            .all(|model| model.starts_with("local:"))
    {
        return Err(refuse(
            "states unpriced calls beside only local models; a local \
             attempt is priced zero by construction",
        ));
    }
    // Boss/coder split (ADR-193): either the legacy all-absent
    // shape or an exact partition of calls and bytes; a seat
    // with no calls spent no bytes.
    let split = [
        receipt.boss_calls,
        receipt.boss_prompt_bytes,
        receipt.boss_completion_bytes,
        receipt.coder_calls,
        receipt.coder_prompt_bytes,
        receipt.coder_completion_bytes,
    ];
    let exact_split = receipt.boss_calls.checked_add(receipt.coder_calls) == Some(receipt.calls)
        && receipt
            .boss_prompt_bytes
            .checked_add(receipt.coder_prompt_bytes)
            == Some(receipt.prompt_bytes)
        && receipt
            .boss_completion_bytes
            .checked_add(receipt.coder_completion_bytes)
            == Some(receipt.completion_bytes)
        && (receipt.boss_calls > 0
            || (receipt.boss_prompt_bytes == 0 && receipt.boss_completion_bytes == 0))
        && (receipt.coder_calls > 0
            || (receipt.coder_prompt_bytes == 0 && receipt.coder_completion_bytes == 0));
    if !split.iter().all(|n| *n == 0) && !exact_split {
        return Err(refuse(
            "states a boss/coder split that does not partition its calls and bytes",
        ));
    }
    if receipt.latency_ms_max > receipt.latency_ms_total {
        return Err(refuse("states a latency max above its latency total"));
    }
    // Outcome and landed patches agree by construction
    // (`outcome_for_step`): applied landed one, write_failed
    // landed none.
    if receipt.outcome == "applied" && receipt.patches == 0 {
        return Err(refuse("states `applied` with no patch landed"));
    }
    if receipt.outcome == "write_failed" && receipt.patches > 0 {
        return Err(refuse("states `write_failed` beside a landed patch"));
    }
    // ADR-586: the receipt states the patch its
    // slice landed, beside the wire attempts
    // ADR-583 judges and the quota signal
    // ADR-584 judges. The accumulator folds
    // PatchApplied events, which only
    // finish_file_write emits, once for the one
    // write action an engine step takes, and
    // the sink receipts and resets at that
    // step's StepFinished or flushes the same
    // slice at the terminal event, so a slice
    // lands at most one patch and only a write
    // or hashline slice lands it: an applied
    // write and a verified or judge-rejected
    // hashline landed theirs, a failed or
    // cancelled write slice may have landed
    // before it died, an unverified hashline
    // states either, and every other stated
    // slice landed none. A crafted receipt
    // stating two patches in one slice, a patch
    // inside a done, verify, abort, chat, or
    // unfinished slice, or a verified hashline
    // that landed nothing validated clean, and
    // the receipt certified a write no slice
    // made.
    let landed = receipt.outcome == "applied"
        || (hashline_action && matches!(receipt.outcome.as_str(), "verified" | "judge_rejected"));
    let may_land = landed
        || (hashline_action && receipt.outcome == "unverified")
        || ((write_action || hashline_action)
            && matches!(receipt.outcome.as_str(), "failed" | "cancelled"));
    if receipt.patches > 1
        || (landed && receipt.patches != 1)
        || (!may_land && receipt.patches != 0)
    {
        return Err(refuse(&format!(
            "states {} patch(es) beside action `{action}` and outcome `{}`; \
             a stated patch is the one its slice landed",
            receipt.patches, receipt.outcome
        )));
    }
    if receipt
        .gate_command
        .as_deref()
        .is_some_and(|c| c.trim().is_empty())
    {
        return Err(refuse("states a blank gate command"));
    }
    if receipt.gate_passed.is_some() && receipt.gate_command.is_none() {
        return Err(refuse("states a gate verdict with no gate command"));
    }
    // ADR-569: a stated gate command is the verify
    // label's own command or the evidence a Done
    // certified, beside an outcome a gate can end;
    // no other slice ran a verification.
    if let Some(command) = &receipt.gate_command {
        let binds = match verify_command {
            Some(label) => command == label,
            None => action == "done",
        } && !matches!(
            receipt.outcome.as_str(),
            "applied" | "write_failed" | "aborted" | "judge_rejected" | "unverified"
        );
        if !binds {
            return Err(refuse(&format!(
                "states gate command `{command}` beside action `{action}` and outcome `{}`; \
                 a stated gate is the verification its step ran",
                receipt.outcome
            )));
        }
    }
    if let Some(tree) = &receipt.gate_tree {
        // A tree certifies a terminal gate pass or an accepted
        // Done (ADR-142); no other outcome ends on one, and
        // a judge-passed write ends on no tree at all.
        if !gate_tree_hash_shaped(tree)
            || !(receipt.outcome == "done_verified"
                || (receipt.outcome == "verified" && verify_action))
        {
            return Err(refuse(&format!(
                "states a gate tree beside outcome `{}` and action `{action}`",
                receipt.outcome
            )));
        }
    }
    // Terminal detail rides only a failed slice; step receipts
    // and completed/cancelled flushes state none, truncated
    // to 300 chars at minting.
    if receipt.detail.chars().count() > 300
        || (!receipt.detail.is_empty() && receipt.outcome != "failed")
    {
        return Err(refuse(&format!(
            "states terminal detail beside outcome `{}`",
            receipt.outcome
        )));
    }
    for (i, signal) in receipt.quota_signals.iter().enumerate() {
        if signal.model.trim().is_empty()
            || !matches!(signal.kind.as_str(), "rate_limited" | "quota_exhausted")
            || signal.detail.trim().is_empty()
            || signal.detail.chars().count() > 200
            || receipt.quota_signals[..i]
                .iter()
                .any(|s| s.model == signal.model && s.kind == signal.kind)
        {
            return Err(refuse(
                "states a quota signal outside the rate_limited/quota_exhausted                  vocabulary, blank, overlong, or duplicated per model and kind",
            ));
        }
        if signal.model != "unknown" && !receipt.models.contains(&signal.model) {
            return Err(refuse(&format!(
                "states a quota signal for model `{}`, which the slice never called",
                signal.model
            )));
        }
        // ADR-584: the signal states the note its
        // writer took, beside the wire attempts
        // ADR-583 judges. The accumulator notes a
        // signal only when classify_quota_signal
        // reads the upstream text as that kind
        // (quota phrases first, since ADR-143), and
        // stamps the text truncated to 200 chars;
        // the terminal flush names the last called
        // model, or `unknown` only beside no called
        // model. A crafted receipt stating quota
        // exhausted beside a detail classifying as
        // nothing or as a rate limit, a rate limit
        // beside a quota detail, or an unknown model
        // beside models the slice called validated
        // clean, and the digest certified a quota
        // signal no upstream stated. A detail at the
        // truncation bound binds beside either kind
        // when its classifying phrase may lie past
        // the bound, except a quota phrase inside
        // the bound, which classifies first over
        // the whole text; a model literally named
        // `unknown` binds as the called model it is.
        let detail_chars = signal.detail.chars().count();
        let classified = classify_quota_signal(&signal.detail);
        let detail_binds = if detail_chars < 200 {
            classified == Some(signal.kind.as_str())
        } else {
            !(classified == Some("quota_exhausted") && signal.kind != "quota_exhausted")
        };
        if !detail_binds {
            return Err(refuse(&format!(
                "states a quota signal kind `{}` beside detail `{}`; \
                 a stated signal is the note its writer classified",
                signal.kind, signal.detail
            )));
        }
        if signal.model == "unknown"
            && !receipt.models.is_empty()
            && !receipt.models.iter().any(|model| model == "unknown")
        {
            return Err(refuse(
                "states a quota signal for model `unknown` beside called \
                 models; unknown names no model only beside no call",
            ));
        }
    }
    Ok(())
}

fn is_zero<T: Default + PartialEq>(n: &T) -> bool {
    *n == T::default()
}

impl SliceReceipt {
    /// The honest one-line cost label for this receipt.
    pub fn cost_label(&self) -> String {
        cost_label(
            self.cost_state,
            self.measured_cost_micros,
            Some(self.unknown_cost_calls),
            self.calls,
        )
    }
}

/// The honest cost label shared by receipts, run summaries, and
/// `runs show`: a measured sum, a floor with the unpriced count,
/// or an explicit unknown. Never a bare `0 µ$` for unpriced work.
pub fn cost_label(
    state: CostState,
    measured_cost_micros: Option<u64>,
    unknown_cost_calls: Option<u64>,
    calls: u64,
) -> String {
    match state {
        CostState::Measured => match measured_cost_micros {
            Some(0) if calls == 0 => "0 µ$ (measured: no wire calls)".to_string(),
            Some(0) => "0 µ$ (measured)".to_string(),
            Some(micros) => format!("{micros} µ$ (measured)"),
            // Measured with no sum recorded is a contradiction;
            // state the unknown rather than inventing the zero.
            None => "unknown (cost not recorded — not $0)".to_string(),
        },
        CostState::Partial => {
            let floor = measured_cost_micros.unwrap_or(0);
            match unknown_cost_calls {
                Some(n) => {
                    format!("≥{floor} µ$ measured · {n} call(s) unpriced (their cost is unknown)")
                }
                None => format!("≥{floor} µ$ measured · some calls unpriced (cost unknown)"),
            }
        }
        CostState::Unknown => match unknown_cost_calls {
            Some(n) if n > 0 => {
                format!("unknown ({n} call(s) unpriced — not $0)")
            }
            _ => "unknown (cost not recorded — not $0)".to_string(),
        },
    }
}

/// Accumulates one slice's events until the slice ends. Fed by
/// the run layer's event sink, which sees planner and engine
/// events in wire order; `finish` mints the receipt and resets.
#[derive(Debug, Default)]
pub struct SliceAccumulator {
    models: Vec<String>,
    calls: u64,
    failed_calls: u64,
    prompt_bytes: u64,
    completion_bytes: u64,
    boss_calls: u64,
    boss_prompt_bytes: u64,
    boss_completion_bytes: u64,
    coder_calls: u64,
    coder_prompt_bytes: u64,
    coder_completion_bytes: u64,
    latency_ms_total: u64,
    latency_ms_max: u64,
    patches: u32,
    gate_command: Option<String>,
    gate_passed: Option<bool>,
    priced_calls: u64,
    measured_cost_micros: u64,
    /// The last wire attempt targeted a `local:` endpoint, so a
    /// `Completion` arriving next prices that same attempt and
    /// must not double-count it (local zero already counted).
    last_call_local: bool,
    quota_signals: Vec<QuotaSignal>,
    started: bool,
    started_action: Option<String>,
}

impl SliceAccumulator {
    pub fn new() -> Self {
        Self::default()
    }

    /// Whether anything worth receipting has happened since the
    /// last receipt: a step started, a call was sent, a patch
    /// landed, or a quota signal arrived. A run that dies before
    /// any of that has no slice to receipt.
    pub fn pending(&self) -> bool {
        self.started || self.calls > 0 || self.patches > 0 || !self.quota_signals.is_empty()
    }

    /// Fold one event into the open slice. Events that carry no
    /// receipt facts are ignored.
    pub fn observe(&mut self, kind: &AgentEventKind) {
        match kind {
            AgentEventKind::StepStarted { action, .. } => {
                self.started = true;
                self.started_action = Some(action.clone());
            }
            AgentEventKind::ModelCall {
                role,
                model,
                system_bytes,
                user_bytes,
                completion_bytes,
                latency_ms,
                succeeded,
                ..
            } => {
                self.calls = self.calls.saturating_add(1);
                if !succeeded {
                    self.failed_calls = self.failed_calls.saturating_add(1);
                }
                let prompt = system_bytes.saturating_add(*user_bytes);
                self.prompt_bytes = self.prompt_bytes.saturating_add(prompt);
                self.completion_bytes = self.completion_bytes.saturating_add(*completion_bytes);
                if role == "boss" {
                    self.boss_calls = self.boss_calls.saturating_add(1);
                    self.boss_prompt_bytes = self.boss_prompt_bytes.saturating_add(prompt);
                    self.boss_completion_bytes =
                        self.boss_completion_bytes.saturating_add(*completion_bytes);
                } else {
                    self.coder_calls = self.coder_calls.saturating_add(1);
                    self.coder_prompt_bytes = self.coder_prompt_bytes.saturating_add(prompt);
                    self.coder_completion_bytes = self
                        .coder_completion_bytes
                        .saturating_add(*completion_bytes);
                }
                self.latency_ms_total = self.latency_ms_total.saturating_add(*latency_ms);
                self.latency_ms_max = self.latency_ms_max.max(*latency_ms);
                if !self.models.contains(model) {
                    self.models.push(model.clone());
                }
                // ADR-113: a local target is the operator's own
                // endpoint, priced $0 by construction — a known
                // zero, success or failure. Every other attempt
                // is unpriced until a Completion prices it.
                self.last_call_local = model.starts_with("local:");
                if self.last_call_local {
                    self.priced_calls = self.priced_calls.saturating_add(1);
                }
            }
            AgentEventKind::Completion { cost_micros, .. } => {
                // Emitted immediately after the ModelCall it
                // prices, only when telemetry reported a cost.
                self.measured_cost_micros = self.measured_cost_micros.saturating_add(*cost_micros);
                if self.last_call_local {
                    self.last_call_local = false;
                } else {
                    self.priced_calls = self.priced_calls.saturating_add(1);
                }
            }
            AgentEventKind::FallbackUsed {
                failed_model,
                reason,
                ..
            } => {
                self.note_quota_signal(failed_model, reason);
            }
            AgentEventKind::PatchApplied { .. } => {
                self.patches = self.patches.saturating_add(1);
            }
            AgentEventKind::Verification {
                command, passed, ..
            } => {
                self.gate_command = Some(command.clone());
                self.gate_passed = Some(*passed);
            }
            _ => {}
        }
    }

    /// Record a quota/rate-limit signal from an upstream failure
    /// text, when it classifies as one. Deduplicated per
    /// (model, kind) within the slice: a retry storm is one
    /// signal, stated once.
    pub fn note_quota_signal(&mut self, model: &str, text: &str) {
        let Some(kind) = classify_quota_signal(text) else {
            return;
        };
        if self
            .quota_signals
            .iter()
            .any(|s| s.model == model && s.kind == kind)
        {
            return;
        }
        self.quota_signals.push(QuotaSignal {
            model: model.to_string(),
            kind: kind.to_string(),
            detail: text.chars().take(200).collect(),
        });
    }

    /// Patches landed in the open slice so far.
    pub fn patches(&self) -> u32 {
        self.patches
    }

    /// The action label the open slice started with, when a
    /// `StepStarted` was seen.
    pub fn started_action(&self) -> Option<&str> {
        self.started_action.as_deref()
    }

    /// The last model called in the open slice, for attributing
    /// a terminal quota signal when the chain exhausted.
    pub fn last_model(&self) -> Option<&str> {
        self.models.last().map(String::as_str)
    }

    /// Mint the receipt for the open slice and reset. `gate_tree`
    /// is the tree-bound evidence the slice ended on (ADR-142);
    /// `gate_command` overrides the observed verification command
    /// when the engine knows the evidence command directly (an
    /// accepted `Done` whose gate ran in an earlier slice).
    pub fn finish(
        &mut self,
        step: u32,
        action: String,
        outcome: String,
        gate_command: Option<String>,
        gate_tree: Option<String>,
        detail: String,
    ) -> SliceReceipt {
        let acc = std::mem::take(self);
        let unknown_cost_calls = acc.calls.saturating_sub(acc.priced_calls);
        let (cost_state, measured_cost_micros) = if unknown_cost_calls == 0 {
            // Includes the no-wire-call slice: nothing sent,
            // nothing spent — a measured zero.
            (CostState::Measured, Some(acc.measured_cost_micros))
        } else if acc.priced_calls > 0 {
            (CostState::Partial, Some(acc.measured_cost_micros))
        } else {
            (CostState::Unknown, None)
        };
        SliceReceipt {
            step,
            action,
            outcome,
            models: acc.models,
            calls: acc.calls,
            failed_calls: acc.failed_calls,
            prompt_bytes: acc.prompt_bytes,
            completion_bytes: acc.completion_bytes,
            boss_calls: acc.boss_calls,
            boss_prompt_bytes: acc.boss_prompt_bytes,
            boss_completion_bytes: acc.boss_completion_bytes,
            coder_calls: acc.coder_calls,
            coder_prompt_bytes: acc.coder_prompt_bytes,
            coder_completion_bytes: acc.coder_completion_bytes,
            latency_ms_total: acc.latency_ms_total,
            latency_ms_max: acc.latency_ms_max,
            patches: acc.patches,
            gate_command: gate_command.or(acc.gate_command),
            gate_passed: acc.gate_passed,
            gate_tree,
            cost_state,
            measured_cost_micros,
            priced_calls: acc.priced_calls,
            unknown_cost_calls,
            quota_signals: acc.quota_signals,
            detail: detail.chars().take(300).collect(),
        }
    }
}

/// The outcome a finished step receipts as, from its
/// `StepFinished` facts and whether a patch actually landed.
/// A patch step with no landed patch is a write failure, not an
/// unverified success — the two must not read alike.
pub fn outcome_for_step(action: &str, verified: bool, judge: Option<&str>, patches: u32) -> String {
    if action == "done" && verified {
        "done_verified".to_string()
    } else if (action.starts_with("patch ") || action.starts_with("rewrite ")) && patches > 0 {
        // A landed patch's StepFinished `verified` is the
        // judge's pass, not a gate pass — calling it verified
        // would claim evidence that does not exist yet.
        "applied".to_string()
    } else if verified {
        "verified".to_string()
    } else if judge.is_some() {
        "judge_rejected".to_string()
    } else if action.starts_with("verify ") {
        "gate_failed".to_string()
    } else if action.starts_with("abort") {
        "aborted".to_string()
    } else if (action.starts_with("patch ") || action.starts_with("rewrite ")) && patches == 0 {
        "write_failed".to_string()
    } else {
        "unverified".to_string()
    }
}

/// Run-level aggregation of slice receipts: the summary's view.
/// Cost combines honestly — any unknown slice makes the run at
/// best partial, and a run with no priced slice at all (and
/// calls sent) reads unknown, never $0.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ReceiptAggregate {
    pub receipts: usize,
    pub calls: u64,
    pub failed_calls: u64,
    pub prompt_bytes: u64,
    pub completion_bytes: u64,
    pub boss_calls: u64,
    pub boss_prompt_bytes: u64,
    pub boss_completion_bytes: u64,
    pub coder_calls: u64,
    pub coder_prompt_bytes: u64,
    pub coder_completion_bytes: u64,
    pub latency_ms_total: u64,
    pub cost_state: CostState,
    pub measured_cost_micros: Option<u64>,
    pub priced_calls: u64,
    pub unknown_cost_calls: u64,
    pub quota_signals: Vec<QuotaSignal>,
    /// The newest gate-evidence tree any receipt certified.
    pub last_gate_tree: Option<String>,
    /// Outcome counts, in first-seen order.
    pub outcomes: Vec<(String, u32)>,
}

impl ReceiptAggregate {
    pub fn from_receipts(receipts: &[SliceReceipt]) -> Self {
        let mut agg = ReceiptAggregate {
            receipts: receipts.len(),
            ..Default::default()
        };
        let mut measured_sum: u64 = 0;
        let mut any_measured = false;
        for receipt in receipts {
            agg.calls = agg.calls.saturating_add(receipt.calls);
            agg.failed_calls = agg.failed_calls.saturating_add(receipt.failed_calls);
            agg.prompt_bytes = agg.prompt_bytes.saturating_add(receipt.prompt_bytes);
            agg.completion_bytes = agg
                .completion_bytes
                .saturating_add(receipt.completion_bytes);
            agg.boss_calls = agg.boss_calls.saturating_add(receipt.boss_calls);
            agg.boss_prompt_bytes = agg
                .boss_prompt_bytes
                .saturating_add(receipt.boss_prompt_bytes);
            agg.boss_completion_bytes = agg
                .boss_completion_bytes
                .saturating_add(receipt.boss_completion_bytes);
            agg.coder_calls = agg.coder_calls.saturating_add(receipt.coder_calls);
            agg.coder_prompt_bytes = agg
                .coder_prompt_bytes
                .saturating_add(receipt.coder_prompt_bytes);
            agg.coder_completion_bytes = agg
                .coder_completion_bytes
                .saturating_add(receipt.coder_completion_bytes);
            agg.latency_ms_total = agg
                .latency_ms_total
                .saturating_add(receipt.latency_ms_total);
            agg.priced_calls = agg.priced_calls.saturating_add(receipt.priced_calls);
            agg.unknown_cost_calls = agg
                .unknown_cost_calls
                .saturating_add(receipt.unknown_cost_calls);
            if let Some(micros) = receipt.measured_cost_micros {
                measured_sum = measured_sum.saturating_add(micros);
                any_measured = true;
            }
            for signal in &receipt.quota_signals {
                if !agg
                    .quota_signals
                    .iter()
                    .any(|s| s.model == signal.model && s.kind == signal.kind)
                {
                    agg.quota_signals.push(signal.clone());
                }
            }
            if receipt.gate_tree.is_some() {
                agg.last_gate_tree = receipt.gate_tree.clone();
            }
            match agg
                .outcomes
                .iter_mut()
                .find(|(name, _)| name == &receipt.outcome)
            {
                Some((_, count)) => *count += 1,
                None => agg.outcomes.push((receipt.outcome.clone(), 1)),
            }
        }
        agg.cost_state = if agg.unknown_cost_calls == 0 && (any_measured || agg.calls == 0) {
            CostState::Measured
        } else if agg.priced_calls > 0 || any_measured {
            CostState::Partial
        } else {
            CostState::Unknown
        };
        agg.measured_cost_micros = match agg.cost_state {
            CostState::Unknown => None,
            _ => Some(measured_sum),
        };
        agg
    }

    pub fn cost_label(&self) -> String {
        cost_label(
            self.cost_state,
            self.measured_cost_micros,
            Some(self.unknown_cost_calls),
            self.calls,
        )
    }
}

/// The baseline method behind every savings number (ADR-193).
/// A direct-Boss agent doing the coder work itself would have
/// to receive at least the context the coders received and
/// produce at least the output they produced, on top of the
/// planning/review bytes the Boss actually spent. The baseline
/// estimate is therefore measured Boss bytes + measured coder
/// bytes, and the saved estimate is the coder share. This is a
/// proxy, not a measurement: a direct agent re-reads files and
/// grows its context per turn (baseline understated), and it
/// may need fewer, larger turns than the slice loop (baseline
/// overstated). Tokens are bytes/4, a rough conversion, never
/// provider-reported usage.
pub const SAVINGS_BASELINE_METHOD: &str = "context-transfer proxy: direct-Boss baseline estimated as measured Boss bytes + measured coder prompt/completion bytes; saved estimate is the coder share; tokens estimated at bytes/4. Estimate, not measured usage.";

/// One run's (or period's) Boss/coder split with the savings
/// estimate derived from it. Byte fields are measured;
/// `baseline_estimate_*` and `saved_estimate_*` are estimates
/// under [`SAVINGS_BASELINE_METHOD`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SavingsEstimate {
    pub boss_calls: u64,
    pub boss_prompt_bytes: u64,
    pub boss_completion_bytes: u64,
    pub coder_calls: u64,
    pub coder_prompt_bytes: u64,
    pub coder_completion_bytes: u64,
    pub baseline_estimate_bytes: u64,
    pub saved_estimate_bytes: u64,
    pub saved_estimate_tokens: u64,
    pub baseline_method: String,
    /// Always `estimate`: the honesty label consumers switch on.
    pub kind: String,
}

impl SavingsEstimate {
    pub fn from_split(
        boss_calls: u64,
        boss_prompt_bytes: u64,
        boss_completion_bytes: u64,
        coder_calls: u64,
        coder_prompt_bytes: u64,
        coder_completion_bytes: u64,
    ) -> Self {
        let boss_bytes = boss_prompt_bytes.saturating_add(boss_completion_bytes);
        let coder_bytes = coder_prompt_bytes.saturating_add(coder_completion_bytes);
        Self {
            boss_calls,
            boss_prompt_bytes,
            boss_completion_bytes,
            coder_calls,
            coder_prompt_bytes,
            coder_completion_bytes,
            baseline_estimate_bytes: boss_bytes.saturating_add(coder_bytes),
            saved_estimate_bytes: coder_bytes,
            saved_estimate_tokens: coder_bytes / 4,
            baseline_method: SAVINGS_BASELINE_METHOD.to_string(),
            kind: "estimate".to_string(),
        }
    }

    /// The honest one-line label: measured split first, estimate
    /// named as an estimate with its method in short form.
    pub fn label(&self) -> String {
        format!(
            "boss/coder split (measured bytes): boss {} prompt + {} completion ({} calls) · coder {} prompt + {} completion ({} calls) · estimated saved ~{} B (~{} tokens, estimate: context-transfer proxy, not measured)",
            self.boss_prompt_bytes,
            self.boss_completion_bytes,
            self.boss_calls,
            self.coder_prompt_bytes,
            self.coder_completion_bytes,
            self.coder_calls,
            self.saved_estimate_bytes,
            self.saved_estimate_tokens,
        )
    }
}

/// Roles whose model equalling the Boss model makes the
/// subscription-saving mechanism minimal: the same seat pays
/// for planning and coding. Exact string equality only — no
/// identity guessing across providers or aliases (ADR-193).
pub fn same_model_as_boss(
    models_used: &std::collections::BTreeMap<String, String>,
) -> Vec<&'static str> {
    let Some(boss) = models_used.get("boss") else {
        return Vec::new();
    };
    ["code", "debug", "judge", "agent", "chat", "finder"]
        .into_iter()
        .filter(|role| models_used.get(*role) == Some(boss))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn model_call(model: &str, succeeded: bool) -> AgentEventKind {
        AgentEventKind::ModelCall {
            call_id: None,
            role: "code".to_string(),
            model: model.to_string(),
            system_bytes: 100,
            user_bytes: 900,
            completion_bytes: if succeeded { 50 } else { 0 },
            latency_ms: 1_200,
            succeeded,
        }
    }

    fn completion(cost_micros: u64) -> AgentEventKind {
        AgentEventKind::Completion {
            role: "code".to_string(),
            model: "m".to_string(),
            cost_micros,
            total_cost_micros: cost_micros,
            role_total_cost_micros: cost_micros,
        }
    }

    #[test]
    fn unpriced_calls_read_unknown_never_zero() {
        let mut acc = SliceAccumulator::new();
        acc.observe(&model_call("qwen4:free", true));
        let receipt = acc.finish(
            1,
            "patch a.rs".into(),
            "unverified".into(),
            None,
            None,
            String::new(),
        );
        assert_eq!(receipt.cost_state, CostState::Unknown);
        assert_eq!(receipt.measured_cost_micros, None);
        assert_eq!(receipt.unknown_cost_calls, 1);
        assert!(receipt.cost_label().contains("unknown"));
        assert!(receipt.cost_label().contains("not $0"));
    }

    #[test]
    fn priced_plus_unpriced_reads_partial_floor() {
        let mut acc = SliceAccumulator::new();
        acc.observe(&model_call("boss-model", true));
        acc.observe(&completion(420));
        acc.observe(&model_call("coder:free", true));
        let receipt = acc.finish(
            2,
            "patch a.rs".into(),
            "unverified".into(),
            None,
            None,
            String::new(),
        );
        assert_eq!(receipt.cost_state, CostState::Partial);
        assert_eq!(receipt.measured_cost_micros, Some(420));
        assert_eq!(receipt.priced_calls, 1);
        assert_eq!(receipt.unknown_cost_calls, 1);
        assert!(receipt.cost_label().starts_with("≥420 µ$"));
    }

    #[test]
    fn local_and_no_call_slices_are_measured_zero() {
        let mut acc = SliceAccumulator::new();
        acc.observe(&model_call("local:qwen3-1.7b", true));
        let receipt = acc.finish(
            1,
            "patch a.rs".into(),
            "unverified".into(),
            None,
            None,
            String::new(),
        );
        assert_eq!(receipt.cost_state, CostState::Measured);
        assert_eq!(receipt.measured_cost_micros, Some(0));

        let mut acc = SliceAccumulator::new();
        acc.observe(&AgentEventKind::StepStarted {
            action: "verify `cargo test`".into(),
            role: None,
        });
        let receipt = acc.finish(
            2,
            "verify `cargo test`".into(),
            "verified".into(),
            None,
            Some("0123456789abcdef0123456789abcdef01234567".into()),
            String::new(),
        );
        assert_eq!(receipt.calls, 0);
        assert_eq!(receipt.cost_state, CostState::Measured);
        assert_eq!(receipt.measured_cost_micros, Some(0));
        assert_eq!(
            receipt.gate_tree.as_deref(),
            Some("0123456789abcdef0123456789abcdef01234567")
        );
        assert!(receipt.cost_label().contains("no wire calls"));
    }

    #[test]
    fn failed_remote_attempt_is_unpriced_not_free() {
        let mut acc = SliceAccumulator::new();
        acc.observe(&model_call("coder", false));
        let receipt = acc.finish(
            1,
            "unfinished".into(),
            "failed".into(),
            None,
            None,
            "502".into(),
        );
        assert_eq!(receipt.failed_calls, 1);
        assert_eq!(receipt.cost_state, CostState::Unknown);
        assert_eq!(receipt.measured_cost_micros, None);
    }

    #[test]
    fn quota_signals_classify_and_deduplicate() {
        assert_eq!(
            classify_quota_signal("chat completion failed with HTTP 429: rate limited"),
            Some("rate_limited")
        );
        assert_eq!(
            classify_quota_signal("insufficient_quota: you exceeded your current quota"),
            Some("quota_exhausted")
        );
        assert_eq!(
            classify_quota_signal(
                "chat completion failed with HTTP 413: Request too large on tokens per minute (TPM): Limit 8000, Requested 9514"
            ),
            Some("rate_limited")
        );
        assert_eq!(classify_quota_signal("HTTP 502 bad gateway"), None);
        assert_eq!(classify_quota_signal("read timeout"), None);

        let mut acc = SliceAccumulator::new();
        acc.observe(&model_call("coder", false));
        acc.observe(&AgentEventKind::FallbackUsed {
            role: "code".into(),
            failed_model: "coder".into(),
            reason: "HTTP 429: rate limited".into(),
            next_model: "fallback".into(),
        });
        acc.note_quota_signal("coder", "HTTP 429 again");
        let receipt = acc.finish(
            1,
            "patch a.rs".into(),
            "unverified".into(),
            None,
            None,
            String::new(),
        );
        assert_eq!(receipt.quota_signals.len(), 1);
        assert_eq!(receipt.quota_signals[0].kind, "rate_limited");
        assert_eq!(receipt.quota_signals[0].model, "coder");
    }

    #[test]
    fn aggregate_combines_cost_honestly() {
        let mut acc = SliceAccumulator::new();
        acc.observe(&model_call("boss", true));
        acc.observe(&completion(100));
        let priced = acc.finish(
            1,
            "patch a.rs".into(),
            "unverified".into(),
            None,
            None,
            String::new(),
        );
        acc.observe(&model_call("coder:free", true));
        let unpriced = acc.finish(
            2,
            "done".into(),
            "done_verified".into(),
            None,
            Some("0123456789abcdef0123456789abcdef01234567".into()),
            String::new(),
        );
        let agg = ReceiptAggregate::from_receipts(&[priced, unpriced]);
        assert_eq!(agg.cost_state, CostState::Partial);
        assert_eq!(agg.measured_cost_micros, Some(100));
        assert_eq!(agg.unknown_cost_calls, 1);
        assert_eq!(
            agg.last_gate_tree.as_deref(),
            Some("0123456789abcdef0123456789abcdef01234567")
        );
        assert_eq!(agg.outcomes.len(), 2);
    }

    #[test]
    fn outcome_names_distinguish_write_failure() {
        assert_eq!(
            outcome_for_step("patch a.rs", false, None, 0),
            "write_failed"
        );
        assert_eq!(outcome_for_step("patch a.rs", false, None, 1), "applied");
        assert_eq!(outcome_for_step("patch a.rs", true, None, 1), "applied");
        assert_eq!(
            outcome_for_step("verify `cargo test`", true, None, 0),
            "verified"
        );
        assert_eq!(
            outcome_for_step("verify `cargo test`", false, None, 0),
            "gate_failed"
        );
        assert_eq!(outcome_for_step("done", true, None, 0), "done_verified");
        assert_eq!(
            outcome_for_step("done", false, Some("slop"), 0),
            "judge_rejected"
        );
    }
    #[test]
    fn receipt_splits_boss_and_coder_bytes() {
        let mut acc = SliceAccumulator::new();
        acc.observe(&AgentEventKind::ModelCall {
            call_id: None,
            role: "boss".to_string(),
            model: "boss-model".to_string(),
            system_bytes: 100,
            user_bytes: 900,
            completion_bytes: 200,
            latency_ms: 10,
            succeeded: true,
        });
        acc.observe(&model_call("coder:free", true));
        acc.observe(&AgentEventKind::ModelCall {
            call_id: None,
            role: "judge".to_string(),
            model: "judge-model".to_string(),
            system_bytes: 50,
            user_bytes: 50,
            completion_bytes: 10,
            latency_ms: 10,
            succeeded: true,
        });
        let receipt = acc.finish(
            1,
            "patch".into(),
            "applied".into(),
            None,
            None,
            String::new(),
        );
        assert_eq!(receipt.boss_calls, 1);
        assert_eq!(receipt.boss_prompt_bytes, 1_000);
        assert_eq!(receipt.boss_completion_bytes, 200);
        assert_eq!(receipt.coder_calls, 2);
        assert_eq!(receipt.coder_prompt_bytes, 1_100);
        assert_eq!(receipt.coder_completion_bytes, 60);
        let agg = ReceiptAggregate::from_receipts(&[receipt]);
        assert_eq!(agg.boss_prompt_bytes, 1_000);
        assert_eq!(agg.coder_prompt_bytes, 1_100);
    }

    #[test]
    fn savings_estimate_labels_itself_an_estimate() {
        let est = SavingsEstimate::from_split(2, 4_000, 1_000, 5, 20_000, 4_000);
        assert_eq!(est.kind, "estimate");
        assert_eq!(est.baseline_estimate_bytes, 29_000);
        assert_eq!(est.saved_estimate_bytes, 24_000);
        assert_eq!(est.saved_estimate_tokens, 6_000);
        assert!(est.baseline_method.contains("Estimate, not measured"));
        let label = est.label();
        assert!(label.contains("measured bytes"), "{label}");
        assert!(label.contains("estimate:"), "{label}");
        assert!(label.contains("not measured"), "{label}");
    }

    #[test]
    fn same_model_as_boss_is_exact_equality_only() {
        let mut models = std::collections::BTreeMap::new();
        models.insert("boss".to_string(), "big-model".to_string());
        models.insert("code".to_string(), "big-model".to_string());
        models.insert("debug".to_string(), "big-model:free".to_string());
        assert_eq!(same_model_as_boss(&models), vec!["code"]);
        models.remove("boss");
        assert!(same_model_as_boss(&models).is_empty());
    }

    #[test]
    fn receipt_must_state_a_step_its_writer_took() {
        // ADR-567: the outcome, action, gate verdict, and
        // model list state one slice the sink minted.
        fn honest() -> SliceReceipt {
            SliceReceipt {
                step: 1,
                action: "patch a.rs".to_string(),
                outcome: "applied".to_string(),
                models: vec!["coder".to_string()],
                calls: 1,
                failed_calls: 0,
                prompt_bytes: 1_000,
                completion_bytes: 50,
                boss_calls: 0,
                boss_prompt_bytes: 0,
                boss_completion_bytes: 0,
                coder_calls: 0,
                coder_prompt_bytes: 0,
                coder_completion_bytes: 0,
                latency_ms_total: 900,
                latency_ms_max: 900,
                patches: 1,
                gate_command: None,
                gate_passed: None,
                gate_tree: None,
                cost_state: CostState::Unknown,
                measured_cost_micros: None,
                priced_calls: 0,
                unknown_cost_calls: 1,
                quota_signals: Vec::new(),
                detail: String::new(),
            }
        }
        let mut refused: Vec<SliceReceipt> = Vec::new();
        let mut r = honest();
        r.step = 0;
        refused.push(r);
        // A done-verified slice is the Done step, never a write.
        let mut r = honest();
        r.outcome = "done_verified".to_string();
        refused.push(r);
        // An applied slice is a patch/rewrite that landed.
        let mut r = honest();
        r.action = "hashline a.rs 1#AAAA-2#BBBB".to_string();
        refused.push(r);
        // A verified write that landed receipts as applied.
        let mut r = honest();
        r.outcome = "verified".to_string();
        refused.push(r);
        // A verified abort never happens: abort ends unverified.
        let mut r = honest();
        r.action = "abort: no".to_string();
        r.outcome = "verified".to_string();
        r.patches = 0;
        refused.push(r);
        // A gate failure is the verify step, beside its verdict.
        let mut r = honest();
        r.outcome = "gate_failed".to_string();
        r.patches = 0;
        refused.push(r);
        let mut r = honest();
        r.action = "verify `cargo test`".to_string();
        r.outcome = "gate_failed".to_string();
        r.patches = 0;
        refused.push(r);
        let mut r = honest();
        r.action = "verify `cargo test`".to_string();
        r.outcome = "verified".to_string();
        r.patches = 0;
        r.gate_command = Some("cargo test".to_string());
        r.gate_passed = Some(false);
        refused.push(r);
        // A judge rejection of a landed patch receipts applied.
        let mut r = honest();
        r.outcome = "judge_rejected".to_string();
        refused.push(r);
        // An unverified patch slice is applied or write_failed.
        let mut r = honest();
        r.outcome = "unverified".to_string();
        r.patches = 0;
        refused.push(r);
        // Flush labels bind to their terminal outcome.
        let mut r = honest();
        r.action = "unfinished".to_string();
        r.outcome = "completed".to_string();
        r.patches = 0;
        refused.push(r);
        let mut r = honest();
        r.action = "chat".to_string();
        r.outcome = "failed".to_string();
        r.patches = 0;
        r.detail = "boom".to_string();
        refused.push(r);
        // More distinct models than wire attempts.
        let mut r = honest();
        r.models = vec!["a".to_string(), "b".to_string()];
        refused.push(r);
        // A quota signal for a model the slice never called.
        let mut r = honest();
        r.quota_signals = vec![QuotaSignal {
            model: "other".to_string(),
            kind: "rate_limited".to_string(),
            detail: "HTTP 429".to_string(),
        }];
        refused.push(r);
        for (index, receipt) in refused.iter().enumerate() {
            assert!(
                validate_receipt_shape(receipt).is_err(),
                "seeded receipt {index} validated clean: {receipt:?}"
            );
        }
        // Stated histories bind: every outcome its writer mints.
        let mut bound: Vec<SliceReceipt> = Vec::new();
        bound.push(honest());
        let mut r = honest();
        r.action = "done".to_string();
        r.outcome = "done_verified".to_string();
        r.patches = 0;
        bound.push(r);
        let mut r = honest();
        r.action = "verify `cargo test`".to_string();
        r.outcome = "verified".to_string();
        r.patches = 0;
        r.gate_command = Some("cargo test".to_string());
        r.gate_passed = Some(true);
        bound.push(r);
        let mut r = honest();
        r.action = "verify `cargo test`".to_string();
        r.outcome = "gate_failed".to_string();
        r.patches = 0;
        r.gate_command = Some("cargo test".to_string());
        r.gate_passed = Some(false);
        bound.push(r);
        let mut r = honest();
        r.action = "hashline a.rs 1#AAAA-2#BBBB".to_string();
        r.outcome = "verified".to_string();
        bound.push(r);
        let mut r = honest();
        r.action = "done".to_string();
        r.outcome = "judge_rejected".to_string();
        r.patches = 0;
        bound.push(r);
        let mut r = honest();
        r.outcome = "write_failed".to_string();
        r.patches = 0;
        bound.push(r);
        let mut r = honest();
        r.action = "abort: no".to_string();
        r.outcome = "aborted".to_string();
        r.patches = 0;
        bound.push(r);
        let mut r = honest();
        r.action = "hashline a.rs 1#AAAA-2#BBBB".to_string();
        r.outcome = "unverified".to_string();
        bound.push(r);
        let mut r = honest();
        r.action = "chat".to_string();
        r.outcome = "completed".to_string();
        r.patches = 0;
        bound.push(r);
        let mut r = honest();
        r.action = "unfinished".to_string();
        r.outcome = "failed".to_string();
        r.patches = 0;
        r.detail = "boom".to_string();
        // ADR-584: the flush names the last called
        // model; `unknown` beside the called coder
        // was restated to the honest shape.
        r.quota_signals = vec![QuotaSignal {
            model: "coder".to_string(),
            kind: "rate_limited".to_string(),
            detail: "HTTP 429".to_string(),
        }];
        bound.push(r);
        for (index, receipt) in bound.iter().enumerate() {
            assert!(
                validate_receipt_shape(receipt).is_ok(),
                "stated receipt {index} refused: {:?}",
                validate_receipt_shape(receipt)
            );
        }
    }

    #[test]
    fn receipt_must_state_gate_evidence_its_step_ran() {
        // ADR-569: the gate command, verdict, and tree state
        // the verification the slice's own step ran, and a
        // hashline label states its anchored range.
        fn honest() -> SliceReceipt {
            SliceReceipt {
                step: 1,
                action: "patch a.rs".to_string(),
                outcome: "applied".to_string(),
                models: vec!["coder".to_string()],
                calls: 1,
                failed_calls: 0,
                prompt_bytes: 1_000,
                completion_bytes: 50,
                boss_calls: 0,
                boss_prompt_bytes: 0,
                boss_completion_bytes: 0,
                coder_calls: 0,
                coder_prompt_bytes: 0,
                coder_completion_bytes: 0,
                latency_ms_total: 900,
                latency_ms_max: 900,
                patches: 1,
                gate_command: None,
                gate_passed: None,
                gate_tree: None,
                cost_state: CostState::Unknown,
                measured_cost_micros: None,
                priced_calls: 0,
                unknown_cost_calls: 1,
                quota_signals: Vec::new(),
                detail: String::new(),
            }
        }
        fn gated(action: &str, outcome: &str, command: &str, passed: bool) -> SliceReceipt {
            let mut r = honest();
            r.action = action.to_string();
            r.outcome = outcome.to_string();
            r.patches = 0;
            r.gate_command = Some(command.to_string());
            r.gate_passed = Some(passed);
            r
        }
        let mut refused: Vec<SliceReceipt> = Vec::new();
        // A hashline label states path and anchored range.
        for action in [
            "hashline a.rs",
            "hashline a.rs 1#aaaa-2#bbbb",
            "hashline a.rs 1#AAA-2#BBB",
            "hashline 1#AAAA-2#BBBB",
            "hashline a.rs 1#AAAA",
        ] {
            let mut r = honest();
            r.action = action.to_string();
            r.outcome = "unverified".to_string();
            refused.push(r);
        }
        // The gate command is the verify label's command.
        refused.push(gated(
            "verify `cargo test`",
            "verified",
            "cargo check",
            true,
        ));
        refused.push(gated(
            "verify `cargo test`",
            "gate_failed",
            "cargo check",
            false,
        ));
        refused.push(gated("verify `cargo test`", "failed", "cargo check", false));
        // No verification runs inside a write, hashline,
        // abort, chat, or unfinished slice.
        let mut r = gated("patch a.rs", "applied", "cargo test", true);
        r.patches = 1;
        refused.push(r);
        let mut r = gated(
            "hashline a.rs 1#AAAA-2#BBBB",
            "verified",
            "cargo test",
            true,
        );
        r.patches = 1;
        refused.push(r);
        refused.push(gated("abort: no", "aborted", "cargo test", false));
        refused.push(gated("chat", "completed", "cargo test", true));
        refused.push(gated("unfinished", "failed", "cargo test", false));
        // A judge rejection or unverified Done ends before
        // any gate runs in its slice.
        refused.push(gated("done", "judge_rejected", "cargo test", true));
        refused.push(gated("done", "unverified", "cargo test", false));
        // A gate tree certifies a Done or a verify pass,
        // never a write the judge passed.
        let mut r = honest();
        r.action = "hashline a.rs 1#AAAA-2#BBBB".to_string();
        r.outcome = "verified".to_string();
        r.gate_tree = Some("0123456789abcdef0123456789abcdef01234567".to_string());
        refused.push(r);
        let mut r = honest();
        r.outcome = "verified".to_string();
        r.patches = 0;
        r.gate_tree = Some("0123456789abcdef0123456789abcdef01234567".to_string());
        refused.push(r);
        for (index, receipt) in refused.iter().enumerate() {
            assert!(
                validate_receipt_shape(receipt).is_err(),
                "seeded receipt {index} validated clean: {receipt:?}"
            );
        }
        // Stated histories bind: the gate shapes each
        // minting path leaves.
        let mut bound: Vec<SliceReceipt> = Vec::new();
        bound.push(honest());
        let mut r = gated("verify `cargo test`", "verified", "cargo test", true);
        r.gate_tree = Some("0123456789abcdef0123456789abcdef01234567".to_string());
        bound.push(r);
        bound.push(gated(
            "verify `cargo test`",
            "gate_failed",
            "cargo test",
            false,
        ));
        // A Done certifies its evidence command, or a tree
        // no evidence command covers.
        let mut r = honest();
        r.action = "done".to_string();
        r.outcome = "done_verified".to_string();
        r.patches = 0;
        r.gate_command = Some("cargo test".to_string());
        r.gate_tree = Some("0123456789abcdef0123456789abcdef01234567".to_string());
        bound.push(r);
        let mut r = honest();
        r.action = "done".to_string();
        r.outcome = "done_verified".to_string();
        r.patches = 0;
        r.gate_tree = Some("0123456789abcdef0123456789abcdef01234567".to_string());
        bound.push(r);
        // A hashline path may carry spaces; its anchored
        // range is the label's last word.
        let mut r = honest();
        r.action = "hashline my file.rs 1#AAAA-2#BBBB".to_string();
        r.outcome = "unverified".to_string();
        bound.push(r);
        // Flush receipts keep the gate their started step
        // ran: a Done whose fresh gate failed, a verify
        // that passed before the run died, a cancelled
        // verify.
        let mut r = gated("done", "failed", "cargo test", false);
        r.detail = "gate failed".to_string();
        bound.push(r);
        let mut r = gated("verify `cargo test`", "failed", "cargo test", true);
        r.detail = "died".to_string();
        bound.push(r);
        bound.push(gated(
            "verify `cargo test`",
            "cancelled",
            "cargo test",
            false,
        ));
        for (index, receipt) in bound.iter().enumerate() {
            assert!(
                validate_receipt_shape(receipt).is_ok(),
                "stated receipt {index} refused: {:?}",
                validate_receipt_shape(receipt)
            );
        }
    }
    #[test]
    fn receipt_must_state_wire_attempts_its_writer_sent() {
        // ADR-583: the receipt states the wire attempts
        // its accumulator folded, as a ModelCall event
        // states the attempt its writer sent (ADR-577).
        // The validator judged the call count against
        // the models, the priced split, and the seat
        // partition, but never the bytes those attempts
        // carried or the local pricing the accumulator
        // stamps, so a crafted receipt stating a call
        // under no prompt, completion bytes beside
        // every attempt failed, a seat call under no
        // prompt, and an unpriced local attempt
        // validated clean, and the digest certified
        // usage and cost honesty no wire attempt made.
        fn honest() -> SliceReceipt {
            SliceReceipt {
                step: 1,
                action: "patch a.rs".to_string(),
                outcome: "applied".to_string(),
                models: vec!["coder".to_string()],
                calls: 1,
                failed_calls: 0,
                prompt_bytes: 1_000,
                completion_bytes: 50,
                boss_calls: 0,
                boss_prompt_bytes: 0,
                boss_completion_bytes: 0,
                coder_calls: 0,
                coder_prompt_bytes: 0,
                coder_completion_bytes: 0,
                latency_ms_total: 900,
                latency_ms_max: 900,
                patches: 1,
                gate_command: None,
                gate_passed: None,
                gate_tree: None,
                cost_state: CostState::Unknown,
                measured_cost_micros: None,
                priced_calls: 0,
                unknown_cost_calls: 1,
                quota_signals: Vec::new(),
                detail: String::new(),
            }
        }
        let mut refused: Vec<SliceReceipt> = Vec::new();
        // A stated call sent the system prompt its
        // writer always renders.
        let mut r = honest();
        r.prompt_bytes = 0;
        refused.push(r);
        // Every attempt failed, yet completion bytes
        // came back.
        let mut r = honest();
        r.failed_calls = 1;
        refused.push(r);
        // A seat call under no prompt, beside the
        // other seat's stated prompt.
        for boss in [true, false] {
            let mut r = honest();
            r.models = vec!["boss-model".to_string(), "coder".to_string()];
            r.calls = 2;
            r.unknown_cost_calls = 2;
            r.boss_calls = 1;
            r.coder_calls = 1;
            if boss {
                r.boss_prompt_bytes = 0;
                r.boss_completion_bytes = 50;
                r.coder_prompt_bytes = 1_000;
                r.coder_completion_bytes = 0;
            } else {
                r.boss_prompt_bytes = 1_000;
                r.boss_completion_bytes = 0;
                r.coder_prompt_bytes = 0;
                r.coder_completion_bytes = 50;
            }
            refused.push(r);
        }
        // A local attempt is priced zero by
        // construction, never unpriced: unknown beside
        // only local models, and partial beside them.
        let mut r = honest();
        r.models = vec!["local:qwen".to_string()];
        refused.push(r);
        let mut r = honest();
        r.models = vec!["local:qwen".to_string()];
        r.calls = 2;
        r.priced_calls = 1;
        r.unknown_cost_calls = 1;
        r.cost_state = CostState::Partial;
        r.measured_cost_micros = Some(0);
        refused.push(r);
        for (index, receipt) in refused.iter().enumerate() {
            assert!(
                validate_receipt_shape(receipt).is_err(),
                "seeded receipt {index} validated clean: {receipt:?}"
            );
        }
        // Stated histories bind: the honest slice, a
        // local slice at its measured zero, a mixed
        // local/remote slice stating its unpriced
        // remote attempt, every attempt failed beside
        // no completion, an exact seat split, a
        // no-call slice, and an empty successful reply.
        let mut bound: Vec<SliceReceipt> = Vec::new();
        bound.push(honest());
        let mut r = honest();
        r.models = vec!["local:qwen".to_string()];
        r.priced_calls = 1;
        r.unknown_cost_calls = 0;
        r.cost_state = CostState::Measured;
        r.measured_cost_micros = Some(0);
        bound.push(r);
        let mut r = honest();
        r.models = vec!["local:qwen".to_string(), "coder".to_string()];
        r.calls = 2;
        r.priced_calls = 1;
        r.unknown_cost_calls = 1;
        r.cost_state = CostState::Partial;
        r.measured_cost_micros = Some(0);
        bound.push(r);
        let mut r = honest();
        r.failed_calls = 1;
        r.completion_bytes = 0;
        bound.push(r);
        let mut r = honest();
        r.models = vec!["boss-model".to_string(), "coder".to_string()];
        r.calls = 2;
        r.unknown_cost_calls = 2;
        r.boss_calls = 1;
        r.boss_prompt_bytes = 400;
        r.boss_completion_bytes = 20;
        r.coder_calls = 1;
        r.coder_prompt_bytes = 600;
        r.coder_completion_bytes = 30;
        bound.push(r);
        let mut r = honest();
        r.models = Vec::new();
        r.calls = 0;
        r.prompt_bytes = 0;
        r.completion_bytes = 0;
        r.latency_ms_total = 0;
        r.latency_ms_max = 0;
        r.priced_calls = 0;
        r.unknown_cost_calls = 0;
        r.cost_state = CostState::Measured;
        r.measured_cost_micros = Some(0);
        bound.push(r);
        let mut r = honest();
        r.completion_bytes = 0;
        bound.push(r);
        for (index, receipt) in bound.iter().enumerate() {
            assert!(
                validate_receipt_shape(receipt).is_ok(),
                "stated receipt {index} refused: {:?}",
                validate_receipt_shape(receipt)
            );
        }
    }
    #[test]
    fn receipt_must_state_a_quota_signal_its_writer_noted() {
        // ADR-584: the receipt states a quota signal
        // its writer noted, beside the wire attempts
        // ADR-583 judges. The validator judged a
        // signal's kind vocabulary, detail bound,
        // duplication, and called model, but never
        // the detail against the kind, so a crafted
        // receipt stating quota exhausted beside a
        // detail classifying as nothing, a rate limit
        // beside a quota detail, and an unknown model
        // beside models the slice called validated
        // clean, and the digest certified a quota
        // signal no upstream stated.
        fn honest() -> SliceReceipt {
            SliceReceipt {
                step: 1,
                action: "patch a.rs".to_string(),
                outcome: "applied".to_string(),
                models: vec!["coder".to_string()],
                calls: 1,
                failed_calls: 1,
                prompt_bytes: 1_000,
                completion_bytes: 0,
                boss_calls: 0,
                boss_prompt_bytes: 0,
                boss_completion_bytes: 0,
                coder_calls: 0,
                coder_prompt_bytes: 0,
                coder_completion_bytes: 0,
                latency_ms_total: 900,
                latency_ms_max: 900,
                patches: 1,
                gate_command: None,
                gate_passed: None,
                gate_tree: None,
                cost_state: CostState::Unknown,
                measured_cost_micros: None,
                priced_calls: 0,
                unknown_cost_calls: 1,
                quota_signals: Vec::new(),
                detail: String::new(),
            }
        }
        fn signal(model: &str, kind: &str, detail: String) -> QuotaSignal {
            QuotaSignal {
                model: model.to_string(),
                kind: kind.to_string(),
                detail,
            }
        }
        let mut refused: Vec<SliceReceipt> = Vec::new();
        // An untruncated detail classifies as the
        // kind it states: nothing, the other kind,
        // and the other kind again.
        for (kind, detail) in [
            ("quota_exhausted", "all good"),
            ("rate_limited", "insufficient_quota: exceeded"),
            ("quota_exhausted", "HTTP 429: rate limited"),
        ] {
            let mut r = honest();
            r.quota_signals = vec![signal("coder", kind, detail.to_string())];
            refused.push(r);
        }
        // A truncated detail stating a quota phrase
        // inside the bound cannot read rate-limited:
        // the quota phrase classifies first over the
        // whole text the writer noted.
        let mut r = honest();
        let mut detail = "insufficient_quota ".to_string();
        detail.push_str(&"x".repeat(200 - detail.chars().count()));
        r.quota_signals = vec![signal("coder", "rate_limited", detail)];
        refused.push(r);
        // Unknown names no model only beside no
        // called model; beside a called coder it
        // states a signal for a model never called.
        let mut r = honest();
        r.quota_signals = vec![signal("unknown", "rate_limited", "HTTP 429".to_string())];
        refused.push(r);
        for (index, receipt) in refused.iter().enumerate() {
            assert!(
                validate_receipt_shape(receipt).is_err(),
                "seeded receipt {index} validated clean: {receipt:?}"
            );
        }
        // Stated histories bind: no signal, each kind
        // beside its classifying detail, an unknown
        // model beside no call, a model literally
        // named unknown, and truncated details whose
        // classifying phrase may lie past the bound.
        let mut bound: Vec<SliceReceipt> = Vec::new();
        bound.push(honest());
        let mut r = honest();
        r.quota_signals = vec![signal(
            "coder",
            "rate_limited",
            "HTTP 429: rate limited".to_string(),
        )];
        bound.push(r);
        let mut r = honest();
        r.quota_signals = vec![signal(
            "coder",
            "quota_exhausted",
            "insufficient_quota: exceeded".to_string(),
        )];
        bound.push(r);
        let mut r = honest();
        r.action = "unfinished".to_string();
        r.outcome = "failed".to_string();
        r.models = Vec::new();
        r.calls = 0;
        r.failed_calls = 0;
        r.prompt_bytes = 0;
        r.latency_ms_total = 0;
        r.latency_ms_max = 0;
        r.patches = 0;
        r.priced_calls = 0;
        r.unknown_cost_calls = 0;
        r.cost_state = CostState::Measured;
        r.measured_cost_micros = Some(0);
        r.detail = "HTTP 429".to_string();
        r.quota_signals = vec![signal("unknown", "rate_limited", "HTTP 429".to_string())];
        bound.push(r);
        let mut r = honest();
        r.models = vec!["unknown".to_string()];
        r.quota_signals = vec![signal("unknown", "rate_limited", "HTTP 429".to_string())];
        bound.push(r);
        // Truncated at the bound: a quota phrase past
        // it classifies first over the whole text, so
        // a rate detail can state quota exhausted,
        // and a detail stating no phrase can state
        // either kind.
        let mut r = honest();
        let mut detail = "HTTP 429 ".to_string();
        detail.push_str(&"x".repeat(200 - detail.chars().count()));
        r.quota_signals = vec![signal("coder", "quota_exhausted", detail)];
        bound.push(r);
        let mut r = honest();
        r.quota_signals = vec![signal("coder", "rate_limited", "x".repeat(200))];
        bound.push(r);
        for (index, receipt) in bound.iter().enumerate() {
            assert!(
                validate_receipt_shape(receipt).is_ok(),
                "stated receipt {index} refused: {:?}",
                validate_receipt_shape(receipt)
            );
        }
    }

    #[test]
    fn receipt_must_state_a_patch_its_slice_landed() {
        // ADR-586: the landed-patch twin of the
        // wire-attempt shape (ADR-583 judged the
        // calls and ADR-584 the quota signal), but
        // the patch count beside the action and
        // outcome was judged only for applied and
        // write_failed, so a crafted receipt
        // stating two patches in one slice, a patch
        // landed inside a done, verify, abort,
        // chat, or unfinished slice, and a verified
        // or judge-rejected hashline that landed
        // nothing validated clean, and the receipt
        // certified a write no slice made. The
        // accumulator folds PatchApplied events,
        // which only finish_file_write emits, once
        // for the one write action an engine step
        // takes, and the sink receipts and resets
        // at that step's StepFinished or flushes
        // the same slice at the terminal event, so
        // a slice lands at most one patch, and
        // only a write or hashline slice lands it:
        // an applied write and a verified or
        // judge-rejected hashline landed theirs,
        // a failed or cancelled write slice may
        // have landed before it died, and every
        // other stated slice landed none.
        fn honest() -> SliceReceipt {
            SliceReceipt {
                step: 1,
                action: "patch a.rs".to_string(),
                outcome: "applied".to_string(),
                models: vec!["coder".to_string()],
                calls: 1,
                failed_calls: 0,
                prompt_bytes: 1_000,
                completion_bytes: 50,
                boss_calls: 0,
                boss_prompt_bytes: 0,
                boss_completion_bytes: 0,
                coder_calls: 0,
                coder_prompt_bytes: 0,
                coder_completion_bytes: 0,
                latency_ms_total: 900,
                latency_ms_max: 900,
                patches: 1,
                gate_command: None,
                gate_passed: None,
                gate_tree: None,
                cost_state: CostState::Unknown,
                measured_cost_micros: None,
                priced_calls: 0,
                unknown_cost_calls: 1,
                quota_signals: Vec::new(),
                detail: String::new(),
            }
        }
        fn stated(action: &str, outcome: &str, patches: u32) -> SliceReceipt {
            let mut r = honest();
            r.action = action.to_string();
            r.outcome = outcome.to_string();
            r.patches = patches;
            if outcome == "failed" {
                r.detail = "boom".to_string();
            }
            if action.starts_with("verify ") {
                r.gate_command = Some("cargo test".to_string());
                r.gate_passed = Some(outcome == "verified");
            }
            r
        }
        let hashline = "hashline a.rs 1#AAAA-2#BBBB";
        let refused = vec![
            stated("patch a.rs", "applied", 2),
            stated("patch a.rs", "applied", 7),
            stated("done", "done_verified", 1),
            stated("verify `cargo test`", "verified", 1),
            stated("verify `cargo test`", "gate_failed", 1),
            stated("abort: no", "aborted", 1),
            stated("chat", "completed", 1),
            stated("patch a.rs", "completed", 1),
            stated("unfinished", "failed", 1),
            stated(hashline, "verified", 0),
            stated(hashline, "judge_rejected", 0),
            stated("done", "judge_rejected", 1),
            stated(hashline, "unverified", 2),
        ];
        for (index, receipt) in refused.iter().enumerate() {
            assert!(
                validate_receipt_shape(receipt).is_err(),
                "seeded receipt {index} validated clean: {receipt:?}"
            );
        }
        // Stated histories bind: the one landed
        // patch each write slice can state, a
        // failed or cancelled write slice that
        // landed or died first, and the slices
        // that land nothing.
        let bound = vec![
            stated("patch a.rs", "applied", 1),
            stated("rewrite a.rs", "applied", 1),
            stated(hashline, "verified", 1),
            stated(hashline, "judge_rejected", 1),
            stated(hashline, "unverified", 1),
            stated(hashline, "unverified", 0),
            stated("patch a.rs", "failed", 1),
            stated("patch a.rs", "failed", 0),
            stated("patch a.rs", "cancelled", 1),
            stated("done", "done_verified", 0),
            stated("verify `cargo test`", "verified", 0),
            stated("chat", "completed", 0),
        ];
        for (index, receipt) in bound.iter().enumerate() {
            assert!(
                validate_receipt_shape(receipt).is_ok(),
                "stated receipt {index} refused: {:?}",
                validate_receipt_shape(receipt)
            );
        }
    }
}
