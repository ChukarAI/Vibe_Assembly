//! Model strength tiers: how much harness a coder model gets (ADR-081).
//!
//! The Boss splits work by coder-model strength — a weak coder gets
//! much finer steps under the full scaffolding, a stronger coder gets
//! bigger steps under a lighter prompt. The evidence is Freehand v2
//! (Microsoft Research): a heavy harness lifts lower-tier models by
//! 5–7 points and chokes frontier models, where a light harness wins
//! by ~5 points at ~45% lower cost. No studied harness (Pi, DeepSeek
//! Harness, mini-swe-agent, OpenCode) carries a strength score; this
//! module is Assembly's, derived only from data the Router already
//! advertises — never from a guess dressed as a measurement.
//!
//! Signals, in the order the ecosystem can supply them today:
//! - assignment `class` (`flagship` / `coder` / `reasoner` / `fast`, …)
//! - assignment `context_window`
//! - assignment `recommended_ticket_size` (`S` / `M`, `L` reserved)
//! - `/v1/models` `effort_levels` (presence and depth)
//! - a parameter count parsed from the model id (`1.7b`, `32b`,
//!   `550b`, MoE `120b-a12b` / `8x7b` by active parameters) — the
//!   weakest signal, used only because free-endpoint ids carry it
//!   when nothing else is advertised.
//!
//! Derivation is a documented score (see [`ModelSignals::score`]):
//! `>= 3` is [`StrengthTier::Strong`], `<= -2` is
//! [`StrengthTier::Weak`], anything between is
//! [`StrengthTier::Standard`]. Two fail-closed rules bound it:
//! a profile source that exists but yields no informative signal
//! derives Weak (heavy harness, finer steps — the safe side for an
//! unknown free endpoint), while *no profile source at all* derives
//! `None` and the caller keeps today's Standard behaviour exactly.
//! An operator pin in the role map (`"tier": "weak|standard|strong"`)
//! beats derivation entirely.

use std::fmt;
use std::str::FromStr;

use serde::{Deserialize, Serialize};

/// How strong a role's model is judged to be, for step sizing and
/// harness weight. Ordered `Weak < Standard < Strong` so callers can
/// take the minimum of two roles (the step must fit its weakest
/// author).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StrengthTier {
    /// Weak/free coder: finest steps, full scaffolding.
    Weak,
    /// Today's behaviour: the ADR-035 caps and the dieted prompt.
    Standard,
    /// Strong coder: bigger steps, lighter prompt. The gate,
    /// hash anchoring and recovery stack never lighten.
    Strong,
}

impl StrengthTier {
    /// Canonical slug (`weak` / `standard` / `strong`), as written in
    /// the role map and named in prompts and reports.
    pub fn as_str(&self) -> &'static str {
        match self {
            StrengthTier::Weak => "weak",
            StrengthTier::Standard => "standard",
            StrengthTier::Strong => "strong",
        }
    }

    /// Maximum targets (file + block) and distinct files one
    /// Boss-planned step may carry for a coder of this tier
    /// (ADR-081, scaling ADR-035).
    ///
    /// Weak is one file and three blocks — a function, its test and
    /// one call site in the same file, the largest coherent edit a
    /// weak model reliably finishes in one reply; a second file is
    /// a second context to hold and the first thing dropped.
    /// Standard is ADR-035 unchanged (6/2), the shape the live
    /// trials proved. Strong doubles it (12/4): a frontier coder
    /// plans coherently across a feature's files, and slicing it
    /// finer only multiplies Boss rounds and re-sent context —
    /// the Freehand result in cap form.
    pub fn step_caps(&self) -> (usize, usize) {
        match self {
            StrengthTier::Weak => (3, 1),
            StrengthTier::Standard => (6, 2),
            StrengthTier::Strong => (12, 4),
        }
    }

    /// Raised caps for one Boss-declared atomic step (ADR-098):
    /// a signature / enum-variant change whose definition and
    /// every site must land together or nothing compiles. The
    /// raise is bounded and tier-aware — at most 6 files for
    /// any tier, fewer targets for weaker coders — and it
    /// applies to that step only. The slice byte budget is
    /// deliberately NOT raised: a bigger file set still has to
    /// fit the tier's prompt budget, eliding blocks past it.
    pub fn atomic_step_caps(&self) -> (usize, usize) {
        match self {
            StrengthTier::Weak => (8, 4),
            StrengthTier::Standard => (12, 6),
            StrengthTier::Strong => (18, 6),
        }
    }

    /// Aggregate byte budget for block/full-file content in one
    /// code/debug slice (ADR-076), scaled with the step caps: a
    /// Weak step is one file, so one whole-file reference inline
    /// (≤16 KiB) is the whole budget; Standard keeps ADR-076's
    /// 28 KiB; Strong's four files need room for two whole files
    /// plus blocks, 48 KiB, still bounded well under a strong
    /// model's context.
    pub fn slice_budget_bytes(&self) -> usize {
        match self {
            StrengthTier::Weak => 16 * 1024,
            StrengthTier::Standard => 28 * 1024,
            StrengthTier::Strong => 48 * 1024,
        }
    }
}

impl Default for StrengthTier {
    /// Standard: today's behaviour, and the absence default
    /// everywhere a tier is optional.
    fn default() -> Self {
        StrengthTier::Standard
    }
}

impl fmt::Display for StrengthTier {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for StrengthTier {
    type Err = String;

    /// Fail-closed: only the three canonical slugs parse. A typo in
    /// the role map is an error naming the value, never a silent
    /// Standard.
    fn from_str(text: &str) -> Result<Self, Self::Err> {
        match text.trim().to_ascii_lowercase().as_str() {
            "weak" => Ok(StrengthTier::Weak),
            "standard" => Ok(StrengthTier::Standard),
            "strong" => Ok(StrengthTier::Strong),
            other => Err(format!(
                "unknown tier `{}` (expected weak|standard|strong)",
                echoed_value(other)
            )),
        }
    }
}

/// What is known about one model, from Router-advertised data.
/// Every field is optional because every source is: an absent field
/// means "not advertised", never zero. Constructed by the run layer
/// from the assignment and `/v1/models` payloads; the planner also
/// records what its own assignment fetch returned.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ModelSignals {
    /// Assignment class (`flagship`, `coder`, `reasoner`, `fast`, …).
    pub class: Option<String>,
    /// Assignment context window in tokens.
    pub context_window: Option<u64>,
    /// Assignment recommended ticket size (`S` / `M` / `L`).
    pub ticket_size: Option<String>,
    /// `/v1/models` effort ladder. `None` = not advertised (unknown);
    /// `Some(vec![])` = advertised as none — a stated absence, scored
    /// differently from silence.
    pub effort_levels: Option<Vec<String>>,
    /// Stated strength tier from Router/Radar model intelligence
    /// (`tier` / `strength_tier` / `quality_tier`, ADR-094). When
    /// present it beats every heuristic below: a measured/stated
    /// quality is evidence, an id substring is a guess.
    pub stated_tier: Option<StrengthTier>,
    /// Stated coding strength, permille 0..=1000 (normalized from
    /// a 0..=1 or 0..=100 score by the parser). Second only to
    /// `stated_tier`.
    pub coding_strength_permille: Option<u32>,
    /// Model family (`family`), when advertised. Recorded for
    /// placement/reporting; scores nothing by itself.
    pub family: Option<String>,
    /// Stated free/paid (`free`). A price, not a strength: scores
    /// nothing (ADR-081), recorded so placement can see it.
    pub free: Option<bool>,
    /// Stated tool support (`supports_tools`). Scores nothing;
    /// recorded for placement.
    pub supports_tools: Option<bool>,
    /// Router-advertised p50 latency in ms (`latency_p50_ms`,
    /// ADR-111). Scores nothing — latency is not strength —
    /// but seeds deadline-aware call sizing until the first
    /// real attempt measures this model.
    pub latency_p50_ms: Option<u64>,
}

/// A config value echoed in an error: bounded, control and
/// bidi characters neutralized, so a hostile role map cannot
/// forge terminal output through a parse error (ADR-192).
pub(crate) fn echoed_value(value: &str) -> String {
    value
        .chars()
        .take(64)
        .map(|c| {
            if c.is_control()
                || matches!(
                    c,
                    '\u{2028}' | '\u{2029}' | '\u{202a}'..='\u{202e}' | '\u{2066}'..='\u{2069}'
                )
            {
                ' '
            } else {
                c
            }
        })
        .collect()
}

/// Whether `class` carries one of `words` as a whole segment
/// (split on `-`/`_`/space/`/`/`.`), not negated by a preceding
/// `non`/`not`/`no`/`never` segment. ADR-192: substring matching
/// scored `elite` as fast (contains `lite`), `minimum` as mini,
/// `decode` as code, and `non-flagship` as flagship (+3, Strong
/// on that alone).
fn class_has_segment(class: &str, words: &[&str]) -> bool {
    let segments: Vec<&str> = class
        .split(['-', '_', ' ', '/', '.'])
        .filter(|segment| !segment.is_empty())
        .collect();
    segments.iter().enumerate().any(|(index, segment)| {
        // A negator within the two preceding segments
        // (`non-flagship`, `not-a-coder`) cancels the word.
        words.contains(segment)
            && !segments[index.saturating_sub(2)..index]
                .iter()
                .any(|prev| matches!(*prev, "non" | "not" | "no" | "never"))
    })
}

impl ModelSignals {
    /// Merge another source's fields into this one: a field already
    /// present wins, an absent field takes the other's value. The
    /// assignment and the models list describe the same model from
    /// two sides; neither may erase the other's evidence.
    pub fn merge(&mut self, other: ModelSignals) {
        // A blank class/ticket or an out-of-range permille is
        // silence, not evidence: it must not block the other
        // source's real value (ADR-192).
        if self.class.as_deref().is_none_or(|c| c.trim().is_empty()) {
            self.class = other.class.filter(|c| !c.trim().is_empty());
        }
        if self.context_window.is_none() {
            self.context_window = other.context_window;
        }
        if self
            .ticket_size
            .as_deref()
            .is_none_or(|t| t.trim().is_empty())
        {
            self.ticket_size = other.ticket_size.filter(|t| !t.trim().is_empty());
        }
        if self.effort_levels.is_none() {
            self.effort_levels = other.effort_levels;
        }
        if self.stated_tier.is_none() {
            self.stated_tier = other.stated_tier;
        }
        if self
            .coding_strength_permille
            .is_none_or(|permille| permille > 1000)
        {
            self.coding_strength_permille = other
                .coding_strength_permille
                .filter(|permille| *permille <= 1000);
        }
        if self.family.is_none() {
            self.family = other.family;
        }
        if self.free.is_none() {
            self.free = other.free;
        }
        if self.supports_tools.is_none() {
            self.supports_tools = other.supports_tools;
        }
        if self.latency_p50_ms.is_none() {
            self.latency_p50_ms = other.latency_p50_ms;
        }
    }

    /// The derivation score for `model_id` under these signals, and
    /// whether any signal was informative. The table:
    ///
    /// | signal | value | points |
    /// |---|---|---|
    /// | class | flagship/frontier | +3 |
    /// | class | coder/code/reasoner | +1 |
    /// | class | fast/small/mini/lite/tiny | −2 |
    /// | context | ≥256k / ≥128k | +2 / +1 |
    /// | context | <64k / ≤32k | −1 / −2 |
    /// | ticket | L / M / S | +2 / +1 / −1 |
    /// | effort | ladder with `xhigh` or ≥4 levels | +1 |
    /// | effort | advertised empty | −1 |
    /// | params | ≥100b / ≥30b / ≥14b | +3 / +2 / +1 |
    /// | params | ≤9b / ≤4b | −1 / −2 |
    ///
    /// Context 64k–128k scores 0 and is not informative on its own:
    /// it is the Router's unconfigured default, not evidence. A
    /// `:free` suffix scores nothing — free is a price, not a
    /// strength (a free GLM is strong; a paid 1.7b is not).
    pub fn score(&self, model_id: &str) -> (i32, bool, i32) {
        let mut points = 0i32;
        let mut positive = 0i32;
        let mut informative = false;

        if let Some(class) = &self.class {
            let class = class.to_ascii_lowercase();
            if class_has_segment(&class, &["flagship", "frontier"]) {
                points += 3;
                positive += 3;
                informative = true;
            } else if class_has_segment(&class, &["coder", "code", "reasoner"]) {
                points += 1;
                positive += 1;
                informative = true;
            } else if class_has_segment(&class, &["fast", "small", "mini", "lite", "tiny"]) {
                points -= 2;
                informative = true;
            }
            // An unrecognized class string is a present-but-silent
            // signal: it makes the profile exist (so derivation
            // runs) without claiming evidence either way.
        }

        // Zero and absurd (>16M, the allocator's cap) context
        // windows are not evidence either way.
        if let Some(context) = self
            .context_window
            .filter(|context| (1..=16_777_216).contains(context))
        {
            let context_points = if context >= 262_144 {
                2
            } else if context >= 131_072 {
                1
            } else if context <= 32_768 {
                -2
            } else if context < 65_536 {
                -1
            } else {
                0
            };
            points += context_points;
            positive += context_points.max(0);
            if context_points != 0 {
                informative = true;
            }
        }

        if let Some(ticket) = &self.ticket_size {
            match ticket.trim().to_ascii_uppercase().as_str() {
                "L" => {
                    points += 2;
                    positive += 2;
                    informative = true;
                }
                "M" => {
                    points += 1;
                    positive += 1;
                    informative = true;
                }
                "S" => {
                    points -= 1;
                    informative = true;
                }
                _ => {}
            }
        }

        if let Some(levels) = &self.effort_levels {
            // Depth counts distinct stated levels: four copies of
            // `low` (or blanks) are not a four-level ladder.
            let mut distinct: Vec<String> = Vec::new();
            for level in levels {
                let level = level.trim().to_ascii_lowercase();
                if !level.is_empty() && !distinct.contains(&level) {
                    distinct.push(level);
                }
            }
            if distinct.is_empty() {
                points -= 1;
                informative = true;
            } else if distinct.len() >= 4 || distinct.iter().any(|level| level == "xhigh") {
                points += 1;
                positive += 1;
                informative = true;
            } else {
                // A short stated ladder is still stated capability.
                informative = true;
            }
        }

        if let Some(params) = parse_param_billions(model_id) {
            let param_points = if params >= 100.0 {
                3
            } else if params >= 30.0 {
                2
            } else if params >= 14.0 {
                1
            } else if params <= 4.0 {
                -2
            } else if params <= 9.0 {
                -1
            } else {
                0
            };
            points += param_points;
            positive += param_points.max(0);
            informative = true;
        }

        (points, informative, positive)
    }

    /// Whether any profile source said anything at all about this
    /// model (including a parameter count in its id). No source at
    /// all is the absence case: derivation returns `None` and the
    /// caller keeps today's Standard behaviour byte-identical.
    pub fn has_source(&self, model_id: &str) -> bool {
        self.class.is_some()
            || self.context_window.is_some()
            || self.ticket_size.is_some()
            || self.effort_levels.is_some()
            || self.stated_tier.is_some()
            || self.coding_strength_permille.is_some()
            || parse_param_billions(model_id).is_some()
    }

    /// Derive the tier for `model_id`, or `None` when no profile
    /// source exists. Fail-closed edges: a source with no
    /// informative signal and no positive score is Weak, and so is
    /// a lone negative signal with no positive evidence beside it
    /// (ticket `S` alone, an advertised-empty effort ladder alone,
    /// an 8b id alone) — an unknown free endpoint gets finer steps
    /// and the full scaffolding, never the benefit of the doubt.
    /// Mixed evidence nets out in the score: the Router's code
    /// defaults (coder +1, ticket S −1) stay Standard.
    pub fn derive(&self, model_id: &str) -> Option<StrengthTier> {
        // ADR-094: stated intelligence first. A Router/Radar tier
        // or coding-strength score is measured evidence; the
        // heuristic score below is only the fallback for models
        // nobody has measured yet.
        if let Some(tier) = self.stated_tier {
            return Some(tier);
        }
        // A permille outside 0..=1000 is not a measurement; it
        // falls through to the heuristic score (and to Weak when
        // nothing else informs) instead of claiming Strong.
        if let Some(permille) = self
            .coding_strength_permille
            .filter(|permille| *permille <= 1000)
        {
            return Some(if permille >= 700 {
                StrengthTier::Strong
            } else if permille <= 350 {
                StrengthTier::Weak
            } else {
                StrengthTier::Standard
            });
        }
        if !self.has_source(model_id) {
            return None;
        }
        let (points, informative, positive) = self.score(model_id);
        Some(if points >= 3 {
            StrengthTier::Strong
        } else if points <= -2 || (points < 0 && positive == 0) || (points <= 0 && !informative) {
            StrengthTier::Weak
        } else {
            StrengthTier::Standard
        })
    }
}

/// Parse a parameter count in billions from a model id, or `None`
/// when the id carries none. Recognized shapes (case-insensitive,
/// separators `-`, `_`, `/`, `:`):
///
/// - `32b`, `1.7b`, `550b` — a standalone figure;
/// - `120b-a12b` — MoE total/active: the **active** figure wins,
///   it is what runs per token;
/// - `8x7b` — MoE experts×size: the per-expert figure wins.
///
/// A figure must stand alone: preceded by a separator (or the id's
/// start) and followed by a separator or the id's end, so version
/// numbers (`v2.5`, `3.5-super`), dates and words containing `b`
/// never parse. Figures over 2000b are rejected as not-a-size.
/// When several standalone figures appear, the largest wins.
pub fn parse_param_billions(model_id: &str) -> Option<f64> {
    let id = model_id.to_ascii_lowercase();
    let bytes = id.as_bytes();

    // MoE active forms first: they override any total figure.
    // `-a12b` (also `_a`, `/a`, `:a`) and `8x7b`.
    for (index, &byte) in bytes.iter().enumerate() {
        if byte == b'a'
            && index > 0
            && is_separator(bytes[index - 1])
            && bytes.get(index + 1).is_some_and(u8::is_ascii_digit)
        {
            if let Some((value, _)) = parse_figure(&id, index + 1) {
                return Some(value);
            }
        }
        if byte == b'x'
            && index > 0
            && bytes[index - 1].is_ascii_digit()
            && bytes.get(index + 1).is_some_and(u8::is_ascii_digit)
        {
            // The expert count must itself stand alone (`8x7b`, not
            // the tail of some longer token).
            let mut start = index;
            while start > 0 && bytes[start - 1].is_ascii_digit() {
                start -= 1;
            }
            if start == 0 || is_separator(bytes[start - 1]) {
                if let Some((value, _)) = parse_figure(&id, index + 1) {
                    return Some(value);
                }
            }
        }
    }

    let mut largest: Option<f64> = None;
    let mut index = 0;
    while index < bytes.len() {
        if bytes[index].is_ascii_digit() && (index == 0 || is_separator(bytes[index - 1])) {
            if let Some((value, end)) = parse_figure(&id, index) {
                largest = Some(largest.map_or(value, |current: f64| current.max(value)));
                index = end;
                continue;
            }
        }
        index += 1;
    }
    largest
}

fn is_separator(byte: u8) -> bool {
    matches!(byte, b'-' | b'_' | b'/' | b':' | b'.')
}

/// Parse `<number>b` at `start` in a lowercased id: digits with an
/// optional single decimal point, then `b`, then a separator or the
/// end. Returns the value and the index just past the `b`.
fn parse_figure(id: &str, start: usize) -> Option<(f64, usize)> {
    let bytes = id.as_bytes();
    let mut index = start;
    let mut seen_digit = false;
    let mut seen_dot = false;
    while index < bytes.len() {
        match bytes[index] {
            b'0'..=b'9' => {
                seen_digit = true;
                index += 1;
            }
            b'.' if seen_digit && !seen_dot => {
                seen_dot = true;
                index += 1;
            }
            _ => break,
        }
    }
    if !seen_digit || bytes.get(index) != Some(&b'b') {
        return None;
    }
    // The `b` must end the figure: a separator or the id's end,
    // never another letter or digit (`32bit`, `7beta`).
    if let Some(&next) = bytes.get(index + 1) {
        if next.is_ascii_alphanumeric() {
            return None;
        }
    }
    let value: f64 = id[start..index].parse().ok()?;
    if !(value > 0.0 && value <= 2000.0) {
        return None;
    }
    Some((value, index + 1))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn signals(
        class: Option<&str>,
        context_window: Option<u64>,
        ticket_size: Option<&str>,
        effort_levels: Option<Vec<&str>>,
    ) -> ModelSignals {
        ModelSignals {
            class: class.map(str::to_string),
            context_window,
            ticket_size: ticket_size.map(str::to_string),
            effort_levels: effort_levels
                .map(|levels| levels.into_iter().map(str::to_string).collect()),
            ..ModelSignals::default()
        }
    }

    #[test]
    fn param_counts_parse_from_real_id_shapes() {
        for (id, expected) in [
            ("qwen3-1.7b", Some(1.7)),
            ("qwen2.5-coder-32b-instruct", Some(32.0)),
            ("some-550b-model", Some(550.0)),
            ("llama-3.1-8b-instant", Some(8.0)),
            ("meta-llama/llama-3.3-70b-instruct:free", Some(70.0)),
            // MoE: active parameters win over the total.
            ("nvidia/nemotron-3.5-super-vl-120b-a12b", Some(12.0)),
            ("mixtral-8x7b-instruct", Some(7.0)),
            ("gemma-3-27b-it", Some(27.0)),
            ("QWEN3-32B", Some(32.0)),
            // No figure: versions, dates and words never parse.
            ("claude-sonnet-4.6", None),
            ("gpt-4o-mini", None),
            ("deepseek-v3", None),
            ("minimaxai/minimax-m3.1-flash", None),
            ("qwen3-coder:free", None),
            ("model-32bit-quant", None),
            ("offline-script", None),
        ] {
            assert_eq!(parse_param_billions(id), expected, "{id}");
        }
    }

    #[test]
    fn live_router_assignment_shapes_derive_expected_tiers() {
        // ADR-111 live proof shape (Router on 127.0.0.1:20140,
        // 2026-12-17): assignment class/context/ticket are the
        // only sizing signals stated — tier/quality/latency are
        // null on every advertised model — and they derive:
        // boss flagship/1M Strong, code coder/1M/M Strong,
        // debug reasoner/256k Standard (30b-a3b active params score -2
        // against reasoner+1/context+2), chat fast/1M Standard.
        assert_eq!(
            signals(Some("flagship"), Some(1_048_576), None, None)
                .derive("cline/z-ai/glm-5.3:free"),
            Some(StrengthTier::Strong)
        );
        assert_eq!(
            signals(Some("coder"), Some(1_048_576), Some("M"), None)
                .derive("cline/z-ai/glm-5.3:free"),
            Some(StrengthTier::Strong)
        );
        assert_eq!(
            signals(Some("reasoner"), Some(262_144), None, None)
                .derive("kilo/nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free"),
            Some(StrengthTier::Standard)
        );
        assert_eq!(
            signals(Some("fast"), Some(1_048_576), None, None)
                .derive("bazaarlink/deepseek/deepseek-flash-free:free"),
            Some(StrengthTier::Standard)
        );
        // Latency alone is not a strength source: a p50 with no
        // other signal derives nothing (absence behaviour).
        let latency_only = ModelSignals {
            latency_p50_ms: Some(1_000),
            ..ModelSignals::default()
        };
        assert_eq!(latency_only.derive("some-model"), None);
    }

    #[test]
    fn derivation_table() {
        // (signals, model id, expected tier)
        let cases: Vec<(ModelSignals, &str, Option<StrengthTier>)> = vec![
            // Absence: no source at all derives None (today's
            // Standard behaviour is the caller's default).
            (signals(None, None, None, None), "claude-sonnet-4.6", None),
            (signals(None, None, None, None), "offline-script", None),
            // The Router's unconfigured defaults for code: coder
            // class, 64k context, ticket S — Standard, today.
            (
                signals(Some("coder"), Some(65_536), Some("S"), None),
                "some-coder",
                Some(StrengthTier::Standard),
            ),
            // Boss defaults: flagship, 128k — Strong.
            (
                signals(Some("flagship"), Some(131_072), None, None),
                "some-boss",
                Some(StrengthTier::Strong),
            ),
            // Chat defaults: fast — Weak.
            (
                signals(Some("fast"), Some(32_768), None, None),
                "some-chat",
                Some(StrengthTier::Weak),
            ),
            // A small free coder by id alone — Weak.
            (
                signals(None, None, None, None),
                "qwen3-1.7b:free",
                Some(StrengthTier::Weak),
            ),
            // The owner's primary coder shape: 120b-a12b active
            // 12b scores 0; with code defaults it stays Standard.
            (
                signals(Some("coder"), Some(65_536), Some("S"), None),
                "nvidia/nemotron-3.5-super-vl-120b-a12b",
                Some(StrengthTier::Standard),
            ),
            // A big dense coder by id alone: params are the weakest
            // signal, so 32b/70b alone reach only Standard; a
            // frontier-scale figure reaches Strong.
            (
                signals(None, None, None, None),
                "qwen2.5-coder-32b-instruct",
                Some(StrengthTier::Standard),
            ),
            (
                signals(None, None, None, None),
                "llama-3.3-70b-instruct",
                Some(StrengthTier::Standard),
            ),
            (
                signals(None, None, None, None),
                "some-550b-model",
                Some(StrengthTier::Strong),
            ),
            // Effort ladder depth is evidence, stated absence is
            // evidence the other way.
            (
                signals(
                    Some("coder"),
                    Some(131_072),
                    Some("M"),
                    Some(vec!["low", "medium", "high", "xhigh"]),
                ),
                "some-coder",
                Some(StrengthTier::Strong),
            ),
            (
                signals(None, None, None, Some(vec![])),
                "some-model",
                Some(StrengthTier::Weak),
            ),
            // A source with no informative signal fails closed.
            (
                signals(Some("mystery"), None, None, None),
                "some-model",
                Some(StrengthTier::Weak),
            ),
            (
                signals(None, Some(65_536), None, None),
                "some-model",
                Some(StrengthTier::Weak),
            ),
            // Ticket size alone: M is Standard, S alone is Weak
            // (the Router itself says plan small).
            (
                signals(None, None, Some("M"), None),
                "some-model",
                Some(StrengthTier::Standard),
            ),
            (
                signals(None, None, Some("S"), None),
                "some-model",
                Some(StrengthTier::Weak),
            ),
        ];
        for (signals, id, expected) in cases {
            assert_eq!(signals.derive(id), expected, "{id} with {signals:?}");
        }
    }

    #[test]
    fn stated_intelligence_beats_heuristics() {
        // ADR-094: a stated tier wins over a tiny id; a stated
        // coding strength wins over class/context heuristics.
        let mut s = signals(Some("fast"), Some(32_768), Some("S"), None);
        s.stated_tier = Some(StrengthTier::Strong);
        assert_eq!(s.derive("qwen3-1.7b"), Some(StrengthTier::Strong));
        let mut s = signals(Some("flagship"), Some(262_144), None, None);
        s.coding_strength_permille = Some(200);
        assert_eq!(s.derive("big-model"), Some(StrengthTier::Weak));
        let mut s = ModelSignals {
            coding_strength_permille: Some(850),
            ..ModelSignals::default()
        };
        assert_eq!(s.derive("mystery"), Some(StrengthTier::Strong));
        s.coding_strength_permille = Some(500);
        assert_eq!(s.derive("mystery"), Some(StrengthTier::Standard));
        // family/free/supports_tools alone are not a source.
        let s = ModelSignals {
            family: Some("deepseek".into()),
            free: Some(true),
            supports_tools: Some(true),
            ..ModelSignals::default()
        };
        assert_eq!(s.derive("mystery"), None);
    }

    #[test]
    fn tier_caps_and_budgets_are_pinned() {
        assert_eq!(StrengthTier::Weak.step_caps(), (3, 1));
        assert_eq!(StrengthTier::Standard.step_caps(), (6, 2));
        assert_eq!(StrengthTier::Strong.step_caps(), (12, 4));
        assert_eq!(StrengthTier::Weak.slice_budget_bytes(), 16 * 1024);
        assert_eq!(StrengthTier::Standard.slice_budget_bytes(), 28 * 1024);
        assert_eq!(StrengthTier::Strong.slice_budget_bytes(), 48 * 1024);
        // ADR-098 atomic caps: raised, bounded at 6 files.
        assert_eq!(StrengthTier::Weak.atomic_step_caps(), (8, 4));
        assert_eq!(StrengthTier::Standard.atomic_step_caps(), (12, 6));
        assert_eq!(StrengthTier::Strong.atomic_step_caps(), (18, 6));
        assert!(StrengthTier::Weak < StrengthTier::Standard);
        assert!(StrengthTier::Standard < StrengthTier::Strong);
    }

    #[test]
    fn tier_parse_is_fail_closed() {
        assert_eq!("weak".parse::<StrengthTier>(), Ok(StrengthTier::Weak));
        assert_eq!(
            "standard".parse::<StrengthTier>(),
            Ok(StrengthTier::Standard)
        );
        assert_eq!("strong".parse::<StrengthTier>(), Ok(StrengthTier::Strong));
        assert!("huge".parse::<StrengthTier>().is_err());
        assert!("".parse::<StrengthTier>().is_err());
    }

    #[test]
    fn merge_keeps_present_fields() {
        let mut merged = signals(Some("coder"), None, None, None);
        merged.merge(signals(
            Some("flagship"),
            Some(131_072),
            Some("M"),
            Some(vec!["low"]),
        ));
        assert_eq!(merged.class.as_deref(), Some("coder"));
        assert_eq!(merged.context_window, Some(131_072));
        assert_eq!(merged.ticket_size.as_deref(), Some("M"));
        assert_eq!(merged.effort_levels, Some(vec!["low".to_string()]));
    }
    #[test]
    fn class_segments_are_whole_and_unnegated() {
        // ADR-192 glued/negated class names claim nothing: the
        // source exists but is uninformative, so Weak.
        for class in [
            "elite",
            "minimum",
            "decode",
            "encoder",
            "smalltalk",
            "non-flagship",
            "not-a-coder",
            "flagshipish",
        ] {
            assert_eq!(
                signals(Some(class), None, None, None).derive("some-model"),
                Some(StrengthTier::Weak),
                "{class}"
            );
        }
        assert_eq!(
            signals(Some("frontier-coder"), None, None, None).derive("some-model"),
            Some(StrengthTier::Strong)
        );
    }

    #[test]
    fn effort_depth_counts_distinct_levels() {
        let dup = signals(None, None, None, Some(vec!["low", "low", " LOW ", "low"]));
        // One distinct level: stated capability, no depth point.
        assert_eq!(dup.score("some-model").0, 0);
        assert_eq!(dup.derive("some-model"), Some(StrengthTier::Standard));
        let blank = signals(None, None, None, Some(vec!["", " "]));
        assert_eq!(blank.derive("some-model"), Some(StrengthTier::Weak));
        let real = signals(
            Some("coder"),
            Some(131_072),
            Some("M"),
            Some(vec!["low", "medium", "high", " xhigh "]),
        );
        assert_eq!(real.derive("some-coder"), Some(StrengthTier::Strong));
    }

    #[test]
    fn invalid_signals_claim_nothing_and_do_not_block_merge() {
        let mut s = ModelSignals {
            coding_strength_permille: Some(5000),
            ..ModelSignals::default()
        };
        assert_eq!(s.derive("some-model"), Some(StrengthTier::Weak));
        s.merge(ModelSignals {
            coding_strength_permille: Some(850),
            class: Some("coder".into()),
            ..ModelSignals::default()
        });
        assert_eq!(s.derive("some-model"), Some(StrengthTier::Strong));

        let mut blank = signals(Some("  "), None, Some(""), None);
        blank.merge(signals(Some("flagship"), None, Some("M"), None));
        assert_eq!(blank.class.as_deref(), Some("flagship"));
        assert_eq!(blank.ticket_size.as_deref(), Some("M"));

        // Zero / absurd context does not drag a flagship down.
        assert_eq!(
            signals(Some("flagship"), Some(0), None, None).derive("some-model"),
            Some(StrengthTier::Strong)
        );
        assert_eq!(
            signals(Some("flagship"), Some(u64::MAX), None, None).derive("some-model"),
            Some(StrengthTier::Strong)
        );
    }
}
