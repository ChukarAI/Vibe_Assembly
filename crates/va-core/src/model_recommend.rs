//! Model metadata and per-role recommendations from the Router's live
//! catalogue (ADR-024).
//!
//! Only two kinds of data exist here, and they are labelled as such:
//! - LIVE: what the Router advertised (`effort_levels`, combo `members`,
//!   derived free-ness). Never stale, never guessed.
//! - CURATED ESTIMATE: the repo's knowledge table (`score_model` fitness,
//!   context window by name evidence). Labelled as curated/estimate;
//!   `context_tokens_curated` is `None` when the id carries no evidence.
//! - UNKNOWN unless advertised: price. The Router publishes no
//!   per-model pricing today, so the price field is `null` with a
//!   `price_source` that says so — never invented. If the Router
//!   states a `price_micros` annotation (ADR-064) it is reported
//!   as-is and labelled Router-advertised.

use serde::Serialize;

use crate::agent_roles::is_free_model;
use crate::knowledge::{context_evidence_tokens, score_model, Role};
use crate::router_client::GatewayModel;

/// Context window from name evidence only: an explicit size marker
/// (`32k`, `128k`, `1m`, `262144`) or a known family. Returns `None`
/// when the id carries no evidence — the knowledge table's 128k fallback
/// for unknown names is a guess and must never be reported as metadata.
pub fn curated_context_tokens(id: &str) -> Option<usize> {
    context_evidence_tokens(id)
}

/// One model's metadata: live Router facts plus labelled curated
/// estimates. `price_micros` is `None` unless the Router advertised
/// one (ADR-064) — it publishes none today, and this module never
/// invents a price.
#[derive(Debug, Clone, Serialize)]
pub struct ModelMeta {
    pub id: String,
    pub effort_levels: Option<Vec<String>>,
    pub members: Option<Vec<String>>,
    pub free: bool,
    pub is_combo: bool,
    pub context_tokens_curated: Option<usize>,
    pub context_source: &'static str,
    pub price_micros: Option<u64>,
    pub price_source: &'static str,
    /// Whether the knowledge table holds benchmark data for this id
    /// (`true`) or the fitness is name heuristics (`false`).
    pub curated: bool,
    /// Capability class from the knowledge table (`reasoner`, `coder`,
    /// `workhorse`, ...).
    pub class: String,
    /// Router-stated strength tier (ADR-094), when advertised.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stated_tier: Option<crate::model_profile::StrengthTier>,
    /// Router-stated coding strength, permille (ADR-094).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub coding_strength_permille: Option<u32>,
    /// Router-advertised p50 latency in ms (ADR-111).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub latency_p50_ms: Option<u64>,
}

pub fn metadata_for(model: &GatewayModel, advertised: &[GatewayModel]) -> ModelMeta {
    let fitness = score_model(&model.id, 0.5);
    let context = curated_context_tokens(&model.id);
    ModelMeta {
        id: model.id.clone(),
        effort_levels: model.effort_levels.clone(),
        members: model.members.clone(),
        free: is_free_model(&model.id, advertised),
        is_combo: model.members.is_some(),
        context_tokens_curated: context,
        context_source: if context.is_some() {
            "curated-estimate"
        } else {
            "unknown"
        },
        price_micros: model.price_micros,
        price_source: if model.price_micros.is_some() {
            "Router-advertised price_micros"
        } else {
            "unknown — the Router does not publish per-model pricing"
        },
        curated: fitness.curated,
        class: fitness.class.clone(),
        stated_tier: model.stated_tier,
        coding_strength_permille: model.coding_strength_permille,
        latency_p50_ms: model.latency_p50_ms,
    }
}

/// One ranked recommendation for a role. The rank order plus the reasons
/// IS the signal — no invented numeric scores are printed.
#[derive(Debug, Clone, Serialize)]
pub struct ModelRecommendation {
    pub rank: usize,
    pub id: String,
    pub free: bool,
    pub effort_levels: Option<Vec<String>>,
    pub context_tokens_curated: Option<usize>,
    pub reasons: Vec<String>,
}

/// Recommend models for one role from the live pool, best first.
///
/// Ranking is transparent and ordinal:
/// - boss / code / agent: capability first (curated per-role fitness),
///   then free, then context window.
/// - debug / judge / chat: free first (these roles must be cheap), then
///   capability, then context window.
///
/// Combos stay in the pool — the Router resolves them — and are labelled
/// as such in the reasons. Returns at most `top_n` entries; the full
/// pool stays available via `agent models`.
pub fn recommend(
    role: &Role,
    advertised: &[GatewayModel],
    top_n: usize,
) -> Vec<ModelRecommendation> {
    // Duplicate, blank, control-character, and oversize ids from a
    // hostile catalogue never rank twice (or at all).
    let mut seen_ids: Vec<&str> = Vec::new();
    let pool: Vec<&GatewayModel> = advertised
        .iter()
        .filter(|m| {
            let id = m.id.trim();
            !id.is_empty()
                && id.len() <= 512
                && !id.chars().any(char::is_control)
                && !seen_ids.contains(&id)
                && {
                    seen_ids.push(id);
                    true
                }
        })
        .collect();
    let mut scored: Vec<(f32, bool, usize, &GatewayModel)> = pool
        .iter()
        .copied()
        .map(|m| {
            let fitness = score_model(&m.id, 0.5);
            (
                fitness.score_for(*role),
                is_free_model(&m.id, advertised),
                curated_context_tokens(&m.id).unwrap_or(0),
                m,
            )
        })
        .collect();
    let free_first = matches!(role, Role::Debug | Role::Judge | Role::Chat | Role::Finder);
    scored.sort_by(|a, b| {
        let ord = if free_first {
            b.1.cmp(&a.1)
                .then_with(|| b.0.total_cmp(&a.0))
                .then_with(|| b.2.cmp(&a.2))
        } else {
            b.0.total_cmp(&a.0)
                .then_with(|| b.1.cmp(&a.1))
                .then_with(|| b.2.cmp(&a.2))
        };
        ord.then_with(|| a.3.id.cmp(&b.3.id))
    });
    scored
        .into_iter()
        .take(top_n)
        .enumerate()
        .map(|(i, (score, free, context, model))| {
            let fitness = score_model(&model.id, 0.5);
            let mut reasons: Vec<String> = Vec::new();
            if free {
                reasons.push("free via the Router — this role costs nothing to run".to_string());
            } else if let Some(price) = model.price_micros {
                reasons.push(format!("paid model (Router-advertised price {price} µ$)"));
            } else {
                reasons.push(
                    "paid model (price unknown — the Router publishes no pricing)".to_string(),
                );
            }
            match &model.effort_levels {
                Some(levels) if !levels.is_empty() => {
                    reasons.push(format!("advertises effort levels: {}", levels.join(", ")));
                    if matches!(role, Role::Boss | Role::Code)
                        && levels.iter().any(|l| l == "high" || l == "xhigh")
                    {
                        reasons.push(
                            "supports high reasoning effort, which this role needs".to_string(),
                        );
                    }
                }
                _ => reasons.push(
                    "effort levels unknown — the Router did not advertise any for this model"
                        .to_string(),
                ),
            }
            if model.members.is_some() {
                reasons.push("combo id — the Router chooses a member model".to_string());
            }
            if fitness.curated {
                reasons.push(format!(
                    "curated benchmark data: class {} (per-role fitness {:.2})",
                    fitness.class, score
                ));
            } else {
                reasons
                    .push("no curated benchmark data — ranked on name heuristics only".to_string());
            }
            if context > 0 {
                reasons.push(format!(
                    "context ~{}k tokens (curated estimate)",
                    context / 1024
                ));
            } else {
                reasons.push("context window unknown".to_string());
            }
            ModelRecommendation {
                rank: i + 1,
                id: model.id.clone(),
                free,
                effort_levels: model.effort_levels.clone(),
                context_tokens_curated: curated_context_tokens(&model.id),
                reasons,
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn advertised() -> Vec<GatewayModel> {
        vec![
            GatewayModel {
                id: "gpt-5.2".to_string(),
                effort_levels: Some(vec![
                    "low".to_string(),
                    "medium".to_string(),
                    "high".to_string(),
                ]),
                members: None,
                price_micros: None,
                ..Default::default()
            },
            GatewayModel {
                id: "deepseek-r1:free".to_string(),
                effort_levels: None,
                members: None,
                price_micros: None,
                ..Default::default()
            },
            GatewayModel {
                id: "daily-free".to_string(),
                effort_levels: None,
                members: Some(vec!["deepseek-r1:free".to_string()]),
                price_micros: None,
                ..Default::default()
            },
            GatewayModel {
                id: "mystery-model-xyz".to_string(),
                effort_levels: None,
                members: None,
                price_micros: None,
                ..Default::default()
            },
        ]
    }

    #[test]
    fn context_needs_evidence() {
        assert_eq!(curated_context_tokens("model-128k"), Some(131_072));
        assert_eq!(curated_context_tokens("model-1m"), Some(1_048_576));
        assert_eq!(curated_context_tokens("claude-sonnet-4.6"), Some(200_000));
        assert_eq!(curated_context_tokens("qwen3-coder"), Some(128_000));
        assert_eq!(curated_context_tokens("mystery-model-xyz"), None);
    }

    #[test]
    fn metadata_never_invents_a_price() {
        let list = advertised();
        let meta = metadata_for(&list[0], &list);
        assert_eq!(meta.price_micros, None);
        assert!(meta.price_source.contains("does not publish"));
        assert!(!meta.free);
        assert_eq!(meta.context_source, "curated-estimate");
        let free = metadata_for(&list[1], &list);
        assert!(free.free);
        let unknown = metadata_for(&list[3], &list);
        assert_eq!(unknown.context_tokens_curated, None);
        assert_eq!(unknown.context_source, "unknown");
        let combo = metadata_for(&list[2], &list);
        assert!(combo.is_combo);
        assert!(combo.free);
    }

    #[test]
    fn recommendations_rank_free_first_for_cheap_roles() {
        let list = advertised();
        let recs = recommend(&Role::Chat, &list, 5);
        assert_eq!(recs.len(), 4);
        assert!(recs[0].free, "chat must prefer a free model first");
        assert_eq!(recs[0].rank, 1);
        assert!(!recs.iter().any(|r| r.reasons.is_empty()));
    }

    #[test]
    fn recommendations_rank_capability_first_for_boss() {
        let list = advertised();
        let recs = recommend(&Role::Boss, &list, 5);
        assert_eq!(recs[0].id, "gpt-5.2");
        assert!(recs[0]
            .reasons
            .iter()
            .any(|r| r.contains("supports high reasoning effort")));
    }

    #[test]
    fn recommendations_are_capped_at_top_n() {
        let list = advertised();
        assert_eq!(recommend(&Role::Code, &list, 2).len(), 2);
        assert!(recommend(&Role::Code, &[], 5).is_empty());
    }
    #[test]
    fn curated_context_shares_the_evidence_rule() {
        assert_eq!(curated_context_tokens("model-0.5m"), None);
        assert_eq!(curated_context_tokens("notclaude-xyz"), None);
        assert_eq!(curated_context_tokens("model-262144"), Some(262_144));
    }

    #[test]
    fn recommendations_skip_duplicate_and_blank_ids() {
        let mut pool = advertised();
        pool.push(pool[0].clone());
        pool.push(GatewayModel {
            id: "  ".to_string(),
            ..Default::default()
        });
        let recs = recommend(&Role::Boss, &pool, 10);
        assert_eq!(recs.len(), 4);
        assert_eq!(recs.iter().filter(|r| r.id == "gpt-5.2").count(), 1);
    }
}
