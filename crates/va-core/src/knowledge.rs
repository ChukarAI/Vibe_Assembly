//! Model fitness scoring and version-aware heuristics.
//!
//! Two jobs:
//!
//! 1. **Curated benchmarks** for frontier models, so a known model gets a
//!    grounded score rather than a guess.
//! 2. **Heuristic inference for unknown models** - when Vibe Router surfaces a
//!    model this build has never seen (`gemini-3.8-flash`, `glm-5.3`,
//!    `deepseek-v3.2`), parse its name for family, version, and behavioural
//!    tags, then score it from those.
//!
//! Scoring is deliberately explainable: every score carries the factors that
//! produced it, so an allocation can always be justified to the user.

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// A role a model can be allocated to. Judge is included for the harness.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum Role {
    Boss,
    Code,
    Debug,
    Judge,
    /// Docs/release-notes role. Renamed from `Hermes`; the old variant
    /// name stays as a serde alias so previously serialized data still loads.
    #[serde(alias = "Hermes")]
    Agent,
    Chat,
    /// Search-only role (ADR-146): ranks deterministically found
    /// `file:line` candidates for the Boss when the graph cannot
    /// answer (textual/conceptual location, ambiguous symbol).
    /// Read-only, hard-capped, output verified against the
    /// workspace before use. Not a mode: `prompts::Role` (the
    /// 5-mode registry) deliberately has no Finder.
    Finder,
}

impl Role {
    pub fn all() -> &'static [Role] {
        &[
            Role::Boss,
            Role::Code,
            Role::Debug,
            Role::Judge,
            Role::Agent,
            Role::Chat,
            Role::Finder,
        ]
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Role::Boss => "boss",
            Role::Code => "code",
            Role::Debug => "debug",
            Role::Judge => "judge",
            Role::Agent => "agent",
            Role::Chat => "chat",
            Role::Finder => "finder",
        }
    }

    pub fn parse(s: &str) -> Option<Role> {
        match s.trim().to_lowercase().as_str() {
            "boss" => Some(Role::Boss),
            "code" => Some(Role::Code),
            "debug" => Some(Role::Debug),
            "judge" => Some(Role::Judge),
            "agent" => Some(Role::Agent),
            // Legacy alias: the role was called Hermes before the rename.
            "hermes" => Some(Role::Agent),
            "chat" => Some(Role::Chat),
            "finder" => Some(Role::Finder),
            _ => None,
        }
    }
}

/// Curated benchmark data for a model we know by name.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Benchmark {
    pub name: String,
    /// SWE-bench Verified, percentage.
    pub swe_bench: Option<f32>,
    /// Arena Elo.
    pub arena_elo: Option<u32>,
    /// Aider polyglot score - a coding metric.
    pub aider: Option<f32>,
    /// Tokens per second, for the speed axis. Curated models only.
    pub tps: Option<u32>,
    /// Canonical capability class, if curated.
    pub class: Option<String>,
}

/// The embedded knowledge base of known models.
pub fn benchmarks() -> Vec<Benchmark> {
    vec![
        Benchmark {
            name: "claude-opus".into(),
            swe_bench: Some(72.5),
            arena_elo: Some(1560),
            aider: Some(88.0),
            tps: Some(45),
            class: Some("flagship".into()),
        },
        Benchmark {
            name: "claude-sonnet".into(),
            swe_bench: Some(69.0),
            arena_elo: Some(1470),
            aider: Some(84.0),
            tps: Some(75),
            class: Some("coder".into()),
        },
        Benchmark {
            name: "gpt-5".into(),
            swe_bench: Some(74.0),
            arena_elo: Some(1530),
            aider: Some(86.0),
            tps: Some(60),
            class: Some("flagship".into()),
        },
        Benchmark {
            name: "gpt-5-mini".into(),
            swe_bench: Some(68.0),
            arena_elo: Some(1400),
            aider: Some(80.0),
            tps: Some(150),
            class: Some("fast".into()),
        },
        Benchmark {
            name: "gemini-2.5-pro".into(),
            swe_bench: Some(63.0),
            arena_elo: Some(1450),
            aider: Some(78.0),
            tps: Some(80),
            class: Some("flagship".into()),
        },
        Benchmark {
            name: "gemini-2.0-flash".into(),
            swe_bench: Some(38.0),
            arena_elo: Some(1300),
            aider: Some(58.0),
            tps: Some(250),
            class: Some("fast".into()),
        },
        Benchmark {
            name: "deepseek-r1".into(),
            swe_bench: Some(57.0),
            arena_elo: Some(1400),
            aider: Some(68.0),
            tps: Some(40),
            class: Some("reasoner".into()),
        },
        Benchmark {
            name: "qwen3-coder".into(),
            swe_bench: Some(60.0),
            arena_elo: Some(1380),
            aider: Some(76.0),
            tps: Some(90),
            class: Some("coder".into()),
        },
        Benchmark {
            name: "llama-4-scout".into(),
            swe_bench: Some(32.0),
            arena_elo: Some(1250),
            aider: Some(52.0),
            tps: Some(200),
            class: Some("workhorse".into()),
        },
    ]
}

/// Look up a curated benchmark by name, cloning the match.
///
/// The benchmark table is rebuilt on each call so the result can be owned -
/// a `'static` reference would require leaking a temporary `Vec`.
pub fn find_benchmark(name: &str) -> Option<Benchmark> {
    let norm = normalize(name);
    // Longest boundary-aware match wins: `gpt-5-mini` is the mini
    // benchmark, never the earlier-listed `gpt-5` flagship, and a
    // curated name embedded in a longer segment (`notgpt-5`,
    // `gpt-5x`, `claude-sonnetish`) claims no curated data.
    benchmarks()
        .into_iter()
        .filter(|b| boundary_contains(&norm, &normalize(&b.name)))
        .max_by_key(|b| normalize(&b.name).len())
}

/// True when `needle` occurs in `norm` (both already normalized)
/// starting and ending on a segment boundary: start/end of string
/// or a `-` / `.` separator. Version and provider suffixes still
/// match (`claude-sonnet-4-5`, `anthropic/claude-sonnet` after
/// normalization, `deepseek-r1-free`); glued-on letters do not.
pub(crate) fn boundary_contains(norm: &str, needle: &str) -> bool {
    if needle.is_empty() || needle.len() > norm.len() {
        return false;
    }
    let bytes = norm.as_bytes();
    let mut from = 0usize;
    while let Some(rel) = norm[from..].find(needle) {
        let start = from + rel;
        let end = start + needle.len();
        let before_ok = start == 0 || matches!(bytes[start - 1], b'-' | b'.');
        let after_ok = end == norm.len() || matches!(bytes[end], b'-' | b'.');
        if before_ok && after_ok {
            return true;
        }
        from = start + 1;
    }
    false
}

/// Lowercase and strip everything that is not `[a-z0-9.]`, so `DeepSeek-R1:free`
/// and `deepseek-r1` compare equal.
pub fn normalize(name: &str) -> String {
    name.to_lowercase()
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '.' {
                c
            } else {
                '-'
            }
        })
        .collect()
}

/// Why a score was assigned - surfaced so allocations are explainable.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Factor {
    pub name: String,
    pub value: f32,
    pub why: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Fitness {
    pub model: String,
    pub reasoning: f32,
    pub coding: f32,
    pub speed: f32,
    /// Capability class, curated or inferred.
    pub class: String,
    /// Whether the score came from curated data or from name heuristics.
    pub curated: bool,
    pub factors: Vec<Factor>,
}

impl Fitness {
    pub fn score_for(&self, role: Role) -> f32 {
        match role {
            Role::Boss => self.reasoning * 0.75 + self.coding * 0.25,
            Role::Code => self.coding,
            Role::Debug => self.reasoning * 0.7 + self.coding * 0.3,
            // A judge must be strict and fast, not clever-but-sloppy.
            Role::Judge => self.speed * 0.4 + self.reasoning * 0.4 + self.coding * 0.2,
            Role::Agent => self.speed * 0.6 + self.coding * 0.2 + self.reasoning * 0.2,
            Role::Chat => self.speed,
            // Finder ranks short candidate lists: speed first,
            // enough reasoning to tell a decoy from the site.
            Role::Finder => self.speed * 0.7 + self.reasoning * 0.3,
        }
    }
}

/// Tags that signal deliberate reasoning.
const REASONING_TAGS: &[&str] = &["r1", "reason", "think", "reasoning", "pro", "opus", "max"];
/// Tags that signal code-specialisation or speed.
const CODE_TAGS: &[&str] = &["coder", "code", "dev", "stark", "swe"];
const SPEED_TAGS: &[&str] = &["flash", "mini", "lite", "turbo", "haiku", "nano", "air"];

/// Multiplier applied when a reasoning tag is present (per the spec).
pub const REASONING_BOOST: f32 = 1.3;
/// Multiplier applied when a speed/coding tag is present.
pub const SPEED_BOOST: f32 = 1.25;

/// Score a model, preferring curated data and falling back to its name.
///
/// `baseline` is the score a model with no signal at all receives, so
/// unknown models are neither rewarded nor punished into oblivion.
pub fn score_model(name: &str, baseline: f32) -> Fitness {
    // A hostile or buggy caller baseline never poisons ordering:
    // non-finite falls back to the neutral 0.5 every caller uses,
    // finite values clamp into the documented 0..=1 score range.
    let baseline = if baseline.is_finite() {
        baseline.clamp(0.0, 1.0)
    } else {
        0.5
    };
    if let Some(b) = find_benchmark(name) {
        return Fitness {
            model: name.to_string(),
            reasoning: b.arena_elo.unwrap_or(1200) as f32 / 1600.0,
            coding: b.swe_bench.unwrap_or(40.0) / 100.0,
            // Throughput, not a coding metric: a fast model is fast at
            // everything, and Chat/Agent are latency-bound.
            speed: b.tps.unwrap_or(60) as f32 / 250.0,
            class: b.class.clone().unwrap_or_else(|| "workhorse".into()),
            curated: true,
            factors: vec![
                Factor {
                    name: "swe-bench".into(),
                    value: b.swe_bench.unwrap_or(0.0),
                    why: format!("{} SWE-bench Verified", b.name),
                },
                Factor {
                    name: "arena-elo".into(),
                    value: b.arena_elo.unwrap_or(0) as f32,
                    why: format!("{} Arena Elo", b.name),
                },
            ],
        };
    }

    let norm = normalize(name);
    let mut factors = Vec::new();
    let mut reasoning = baseline;
    let mut coding = baseline;
    let mut speed = baseline;

    if REASONING_TAGS.iter().any(|t| contains_tag(&norm, t)) {
        reasoning *= REASONING_BOOST;
        factors.push(Factor {
            name: "reasoning-tag".into(),
            value: REASONING_BOOST,
            why: format!("name contains a reasoning tag ({name})"),
        });
    }
    if CODE_TAGS.iter().any(|t| contains_tag(&norm, t)) {
        coding *= SPEED_BOOST;
        factors.push(Factor {
            name: "code-tag".into(),
            value: SPEED_BOOST,
            why: format!("name contains a coding tag ({name})"),
        });
    }
    if SPEED_TAGS.iter().any(|t| contains_tag(&norm, t)) {
        speed *= SPEED_BOOST;
        factors.push(Factor {
            name: "speed-tag".into(),
            value: SPEED_BOOST,
            why: format!("name contains a speed tag ({name})"),
        });
    }

    // A version bump implies a newer model than the family average.
    if let Some(version) = parse_version(&norm) {
        let bump = version_multiplier(version);
        if bump != 1.0 {
            reasoning *= bump;
            coding *= bump;
            factors.push(Factor {
                name: "version".into(),
                value: bump,
                why: format!(
                    "parsed version {}.{} from the model name",
                    version.0, version.1
                ),
            });
        }
    }

    let class = infer_class(&norm).to_string();

    Fitness {
        model: name.to_string(),
        reasoning: reasoning.min(1.0),
        coding: coding.min(1.0),
        speed: speed.min(1.0),
        class,
        curated: false,
        factors,
    }
}

/// Tag matching on whole hyphen segments, so `r1` never matches
/// inside `xr10` or `r10`, `pro` never matches `product`, `max`
/// never matches `maximum`, and `air` never matches `aircraft`.
fn contains_tag(norm: &str, tag: &str) -> bool {
    norm.split(['-', '.']).any(|segment| {
        segment == tag
            // Inflected forms of the same tag.
            || (tag == "reason" && matches!(segment, "reasoner" | "reasoning"))
            || (tag == "code" && matches!(segment, "coder" | "coding"))
            || (tag == "think" && matches!(segment, "thinking" | "thinker"))
            // Glued specialist suffixes are real model naming
            // (`starcoder`, `deepcoder`); short tags never glue
            // (`gemini` is not `mini`, `repair` is not `air`).
            || (tag == "code" && segment.len() > 5 && segment.ends_with("coder"))
            || (tag == "reason" && segment.len() > 8 && segment.ends_with("reasoner"))
    })
}

/// Parse a dotted version such as `3.8` or `4.0` out of a normalized name.
/// Majors above 20 are not model versions (dates, sizes, ids) and
/// never earn a version bump.
pub fn parse_version(norm: &str) -> Option<(u32, u32)> {
    for part in norm.split('-') {
        let mut bits = part.split('.');
        if let (Some(major), Some(minor)) = (bits.next(), bits.next()) {
            if let (Ok(ma), Ok(mi)) = (major.parse::<u32>(), minor.parse::<u32>()) {
                if (1..=20).contains(&ma) && mi <= 99 {
                    return Some((ma, mi));
                }
            }
        }
    }
    None
}

/// Each major version above the first bumps overall capability.
pub fn version_multiplier(version: (u32, u32)) -> f32 {
    let (major, minor) = version;
    if major == 0 {
        return 1.0;
    }
    1.0 + (major.saturating_sub(1) as f32) * 0.15 + (minor.min(9) as f32) * 0.01
}

/// Infer a capability class purely from the name.
pub fn infer_class(norm: &str) -> &'static str {
    if REASONING_TAGS.iter().any(|t| contains_tag(norm, t)) {
        "reasoner"
    } else if CODE_TAGS.iter().any(|t| contains_tag(norm, t)) {
        "coder"
    } else if SPEED_TAGS.iter().any(|t| contains_tag(norm, t)) {
        "fast"
    } else {
        "workhorse"
    }
}

/// A computed zero-config allocation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Assignment {
    pub role: Role,
    pub model: String,
    pub score: f32,
}

/// The usable distinct model ids in a stated pool, in
/// first-stated order. Blank, whitespace-bearing (ADR-378),
/// spoof-bearing (ADR-386), oversize, and duplicate ids
/// from a hostile catalogue are not models: they never
/// fill a role, and a duplicate (padded alias included)
/// never counts as a distinct model. Every pool count a
/// surface states reads this list, never the raw stated
/// list (ADR-488).
pub fn usable_distinct_models(models: &[String]) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for model in models {
        let id = model.trim();
        if crate::allocator::usable_model_id(id) && !out.iter().any(|seen| seen == id) {
            out.push(id.to_string());
        }
    }
    out
}

/// Auto-assign `models` to the seven roles by fitness, with no configuration.
///
/// Each model is used at most once; a second pass reuses the best remaining
/// model for any role left unfilled, so the result always covers every role.
pub fn auto_combo(models: &[String], baseline: f32) -> Vec<Assignment> {
    let fitness: Vec<Fitness> = usable_distinct_models(models)
        .iter()
        .map(|m| score_model(m, baseline))
        .collect();

    let mut out: Vec<Assignment> = Vec::new();
    let mut used: Vec<usize> = Vec::new();

    for role in Role::all() {
        let best = fitness
            .iter()
            .enumerate()
            .filter(|(i, _)| !used.contains(i))
            .max_by(|a, b| {
                a.1.score_for(*role)
                    .partial_cmp(&b.1.score_for(*role))
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
        if let Some((idx, f)) = best {
            used.push(idx);
            out.push(Assignment {
                role: *role,
                model: f.model.clone(),
                score: f.score_for(*role),
            });
        }
    }

    // Fill any gaps by reusing the best available model, mirroring the
    // offline allocator's "share rather than leave a role unassigned".
    let missing: Vec<Role> = Role::all()
        .iter()
        .copied()
        .filter(|r| !out.iter().any(|a| a.role == *r))
        .collect();
    for role in missing {
        if let Some(f) = fitness.iter().max_by(|a, b| {
            a.score_for(role)
                .partial_cmp(&b.score_for(role))
                .unwrap_or(std::cmp::Ordering::Equal)
        }) {
            out.push(Assignment {
                role,
                model: f.model.clone(),
                score: f.score_for(role),
            });
        }
    }

    out
}

/// Convenience: scores for every role keyed by role name, for JSON output.
pub fn scores_by_role(assignments: &[Assignment]) -> BTreeMap<String, (String, f32)> {
    assignments
        .iter()
        .map(|a| (a.role.as_str().to_string(), (a.model.clone(), a.score)))
        .collect()
}

/// Best-effort context window for a model id, in tokens.
///
/// Free-tier routers rarely expose this, so the heuristic reads an explicit
/// `NNk` / `NNm` marker from the name first, then falls back to family sizes.
/// The default (128k) is deliberately conservative: compaction triggers at 75%
/// of the *believed* window, so under-estimating wastes a little budget while
/// over-estimating risks a context cliff.
pub fn context_window_tokens(model: &str) -> usize {
    context_evidence_tokens(model).unwrap_or(128_000)
}

/// Context window from name evidence only, or `None` when the id
/// carries none. An explicit marker must be a whole hyphen
/// segment (`model-128k`, `model-1m`, `model-262144`): a decimal
/// parameter count (`model-0.5m`, `model-1.5m`) is not a context
/// claim, and neither is a marker glued inside a longer segment.
/// Family evidence likewise needs a whole segment (or the family
/// glued to its version digits, `qwen3`): `notclaude` and
/// carries no evidence. Shared with
/// `model_recommend::curated_context_tokens` so the two surfaces
/// can never disagree.
pub(crate) fn context_evidence_tokens(model: &str) -> Option<usize> {
    let norm = normalize(model);
    for segment in norm.split('-') {
        if let Some(num) = segment.strip_suffix('k') {
            if let Ok(n) = num.parse::<usize>() {
                if (4..=2_000).contains(&n) {
                    return Some(n * 1024);
                }
            }
        }
        if let Some(num) = segment.strip_suffix('m') {
            if let Ok(n) = num.parse::<usize>() {
                if (1..=10).contains(&n) {
                    return Some(n * 1_048_576);
                }
            }
        }
        if let Ok(n) = segment.parse::<usize>() {
            if (32_000..=2_000_000).contains(&n) {
                return Some(n);
            }
        }
    }
    let family = |name: &str| {
        norm.split(['-', '.']).any(|segment| {
            segment == name
                || (!name.chars().any(|c| c.is_ascii_digit())
                    && segment.starts_with(name)
                    && segment[name.len()..]
                        .chars()
                        .all(|c| c.is_ascii_digit() || c == '.')
                    && segment.len() > name.len())
        })
    };
    if family("claude") {
        return Some(200_000);
    }
    if family("gemini") {
        return Some(1_048_576);
    }
    if family("kimi") || family("nemotron") {
        return Some(262_144);
    }
    if family("gpt") || family("o1") || family("o3") {
        return Some(128_000);
    }
    if family("deepseek") || family("qwen") || family("llama") {
        return Some(128_000);
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn curated_models_are_preferred() {
        let f = score_model("deepseek-r1:free", 0.5);
        assert!(f.curated);
        assert_eq!(f.class, "reasoner");
        assert!(!f.factors.is_empty());
    }

    #[test]
    fn unknown_model_is_scored_from_its_name() {
        let f = score_model("gemini-3.8-flash", 0.5);
        assert!(!f.curated, "must not claim to be curated");
        assert!(f.speed > 0.5, "the flash tag raises speed");
        assert_eq!(f.class, "fast");
    }

    #[test]
    fn reasoning_tag_applies_the_documented_boost() {
        let base = score_model("mystery-reasoner-v9", 0.5);
        let with_tag = score_model("deepseek-r1", 0.5);
        // Both go through the same path for the tag; assert the factor exists.
        assert!(base
            .factors
            .iter()
            .any(|f| f.name == "reasoning-tag" && (f.value - REASONING_BOOST).abs() < 1e-6));
        assert!(with_tag.curated);
    }

    #[test]
    fn version_progression_raises_the_score() {
        let v1 = version_multiplier((1, 0));
        let v3 = version_multiplier((3, 0));
        assert!(v3 > v1, "a newer major version must score higher");
        assert!((version_multiplier((1, 5)) - version_multiplier((1, 0))) > 0.0);
    }

    #[test]
    fn versions_are_parsed_from_names() {
        assert_eq!(parse_version("gemini-3.8-flash"), Some((3, 8)));
        assert_eq!(parse_version("glm-5.3"), Some((5, 3)));
        assert_eq!(
            parse_version("deepseek-v3.2"),
            None,
            "a prefixed v is not a version"
        );
        assert_eq!(parse_version("no-version-here"), None);
    }

    #[test]
    fn tags_do_not_match_inside_longer_words() {
        assert!(!contains_tag("xr10-model", "r1"), "r1 must not match xr10");
        assert!(contains_tag("r1-model", "r1"));
    }

    #[test]
    fn auto_combo_covers_every_role_exactly_once() {
        // ADR-378: a whitespace-bearing id is not a model and
        // never fills a role.
        assert!(auto_combo(&["hello world".to_string()], 0.5).is_empty());
        let models = vec![
            "gemini-2.0-flash".to_string(),
            "deepseek-r1".to_string(),
            "qwen3-coder".to_string(),
            "claude-sonnet".to_string(),
            "gpt-5".to_string(),
            "llama-4-scout".to_string(),
        ];
        let plan = auto_combo(&models, 0.5);
        assert_eq!(plan.len(), Role::all().len());
        let mut roles: Vec<&str> = plan.iter().map(|a| a.role.as_str()).collect();
        roles.sort_unstable();
        let mut expected: Vec<&str> = Role::all().iter().map(|r| r.as_str()).collect();
        expected.sort_unstable();
        assert_eq!(roles, expected);
    }

    #[test]
    fn auto_combo_gives_each_role_a_distinct_model_when_possible() {
        let models = vec![
            "gemini-2.0-flash".to_string(),
            "deepseek-r1".to_string(),
            "qwen3-coder".to_string(),
        ];
        let plan = auto_combo(&models, 0.5);
        let unique: std::collections::HashSet<&str> =
            plan.iter().map(|a| a.model.as_str()).collect();
        assert_eq!(unique.len(), 3, "three models must serve three roles each");
    }

    #[test]
    fn auto_combo_gap_fill_uses_the_best_model_for_each_role() {
        let plan = auto_combo(
            &["qwen3-coder".to_string(), "gemini-2.0-flash".to_string()],
            0.5,
        );
        let chat = plan.iter().find(|a| a.role == Role::Chat).unwrap();
        let agent = plan.iter().find(|a| a.role == Role::Agent).unwrap();
        let boss = plan.iter().find(|a| a.role == Role::Boss).unwrap();
        assert_eq!(chat.model, "gemini-2.0-flash");
        assert_eq!(agent.model, "gemini-2.0-flash");
        assert_eq!(boss.model, "qwen3-coder");
    }

    #[test]
    fn auto_combo_degrades_gracefully_with_few_models() {
        let plan = auto_combo(&["llama-4-scout".to_string()], 0.5);
        assert_eq!(
            plan.len(),
            Role::all().len(),
            "every role is still assigned"
        );
        assert!(plan.iter().all(|a| a.model == "llama-4-scout"));
    }

    #[test]
    fn empty_model_list_yields_nothing_to_allocate() {
        assert!(auto_combo(&[], 0.5).is_empty());
    }

    #[test]
    fn role_scoring_prefers_the_intended_strength() {
        let coder = score_model("qwen3-coder", 0.5);
        let speedster = score_model("gemini-2.0-flash", 0.5);
        assert!(coder.score_for(Role::Code) > speedster.score_for(Role::Code));
        assert!(speedster.score_for(Role::Chat) > coder.score_for(Role::Chat));
    }
    #[test]
    fn curated_lookup_is_longest_boundary_match() {
        // gpt-5-mini is the mini benchmark, never gpt-5 flagship.
        let mini = find_benchmark("gpt-5-mini").expect("mini curated");
        assert_eq!(mini.name, "gpt-5-mini");
        assert_eq!(score_model("gpt-5-mini", 0.5).class, "fast");
        assert_eq!(
            find_benchmark("openai/gpt-5-mini:free").unwrap().name,
            "gpt-5-mini"
        );
        assert_eq!(
            find_benchmark("claude-sonnet-4-5").unwrap().name,
            "claude-sonnet"
        );
        // Glued-on letters claim no curated data.
        for spoof in ["notgpt-5", "gpt-5x", "claude-sonnetish", "xdeepseek-r1"] {
            assert!(find_benchmark(spoof).is_none(), "{spoof}");
            assert!(!score_model(spoof, 0.5).curated, "{spoof}");
        }
    }

    #[test]
    fn tags_are_whole_segments_only() {
        assert_eq!(infer_class("product-maximum-aircraft"), "workhorse");
        assert_eq!(infer_class("model-r10"), "workhorse");
        assert_eq!(infer_class("model-pro"), "reasoner");
        assert_eq!(infer_class("model-flash"), "fast");
        let f = score_model("product-launch", 0.5);
        assert!(f.factors.is_empty(), "{:?}", f.factors);
    }

    #[test]
    fn hostile_baseline_and_version_never_poison_scores() {
        for baseline in [f32::NAN, f32::INFINITY, -3.0, 7.0] {
            let f = score_model("mystery-model", baseline);
            for score in [f.reasoning, f.coding, f.speed] {
                assert!((0.0..=1.0).contains(&score), "{baseline} -> {score}");
            }
        }
        assert_eq!(parse_version("model-99.9"), None);
        assert_eq!(parse_version("model-2026.12"), None);
        assert_eq!(parse_version("glm-5.3"), Some((5, 3)));
    }

    #[test]
    fn context_evidence_needs_whole_segments() {
        assert_eq!(context_window_tokens("model-128k"), 131_072);
        assert_eq!(context_window_tokens("model-262144"), 262_144);
        // Decimal parameter counts are not context claims.
        assert_eq!(context_evidence_tokens("model-0.5m"), None);
        assert_eq!(context_evidence_tokens("model-1.5m"), None);
        assert_eq!(context_evidence_tokens("notclaude-xyz"), None);
        assert_eq!(context_evidence_tokens("proto1-model"), None);
        assert_eq!(
            context_evidence_tokens("anthropic/claude-sonnet"),
            Some(200_000)
        );
        assert_eq!(context_evidence_tokens("qwen3-coder"), Some(128_000));
        assert_eq!(context_window_tokens("mystery"), 128_000);
    }

    #[test]
    fn auto_combo_skips_blank_control_and_duplicate_ids() {
        let models = vec![
            "".to_string(),
            "  ".to_string(),
            "evil\u{1b}[31mmodel".to_string(),
            "qwen3-coder".to_string(),
            "qwen3-coder".to_string(),
        ];
        let plan = auto_combo(&models, 0.5);
        assert_eq!(plan.len(), Role::all().len());
        assert!(plan.iter().all(|a| a.model == "qwen3-coder"));
        assert!(auto_combo(&["".to_string()], 0.5).is_empty());
    }
}
