//! Model-combo allocator - assigns user-available models to the five modes
//! using the curated knowledge base (.ai/model_knowledge.json).
//!
//! Pure native Rust implementation mirroring `bin/allocate-models.js`.

use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::path::Path;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelKnowledgeEntry {
    pub name: String,
    pub aliases: Vec<String>,
    pub class: String,
    pub context_tokens: Option<usize>,
    pub notes: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModeRequirement {
    pub primary_class: String,
    pub fallback_classes: Vec<String>,
    #[serde(default)]
    pub why: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelKnowledge {
    pub version: Option<usize>,
    pub classes: BTreeMap<String, String>,
    pub mode_requirements: BTreeMap<String, ModeRequirement>,
    pub models: Vec<ModelKnowledgeEntry>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ClassifiedModel {
    pub raw: String,
    pub name: String,
    pub class: String,
    pub context_tokens: Option<usize>,
    pub matched: bool,
    pub notes: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModeAssignment {
    pub model: String,
    pub class: String,
    pub matched: bool,
    #[serde(default)]
    pub locked: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct AllocationResult {
    pub assignments: BTreeMap<String, ModeAssignment>,
    pub unassigned: Vec<String>,
    pub warnings: Vec<String>,
}

const MAX_KNOWLEDGE_BYTES: u64 = 256 * 1024;
const MAX_KNOWLEDGE_MODELS: usize = 512;
const MAX_ALIASES_PER_MODEL: usize = 32;
const KNOWN_MODES: &[&str] = &["boss", "chat", "code", "debug", "agent"];

fn has_control(s: &str) -> bool {
    s.chars()
        .any(|c| c.is_control() || matches!(c, '\u{2028}' | '\u{2029}'))
}

/// The one usable model-id rule every stated boundary binds
/// (ADR-378, ADR-386): a single token of at most 512 bytes
/// with no whitespace, no control character, and no
/// direction embedding/override/isolate or invisible
/// zero-width character, the spoof set ADR-285 refuses in a
/// desktop provider model_id. Such an id renders as another
/// model in menus and reports while the request states a
/// different identity, so it is never allocated, parsed, or
/// accepted as a stated override. Callers trim surrounding
/// whitespace first where their shape allows padding;
/// direction marks and non-Latin letters stay ordinary id
/// text.
pub fn usable_model_id(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= 512
        && !id.chars().any(|c| {
            c.is_control()
                || c.is_whitespace()
                || matches!(
                    c,
                    '\u{200b}' | '\u{feff}' | '\u{202a}'..='\u{202e}' | '\u{2066}'..='\u{2069}'
                )
        })
}

/// Load and validate `.ai/model_knowledge.json`. The file is
/// stranger-repo input: bounded, regular-file only, symlinked
/// `.ai` or file refused, and every shape that used to apply
/// silently (unknown field/mode/class, duplicate or ambiguous
/// alias, empty name, zero context, control characters) refuses named
/// instead of allocating on a misread table.
pub fn load_knowledge(root: &Path) -> Result<ModelKnowledge, String> {
    let direct = root.ends_with("model_knowledge.json");
    let p = if direct {
        root.to_path_buf()
    } else {
        root.join(".ai").join("model_knowledge.json")
    };
    if !direct {
        // ADR-418: a stated table that cannot bind where it
        // sits refuses before the canonical read, instead of
        // the canonical table reading as the whole. A direct
        // file path is the caller's stated table and binds.
        if let Some(detail) = crate::router::misplaced_model_files(root).knowledge {
            return Err(detail);
        }
        let ai = root.join(".ai");
        if let Ok(meta) = fs::symlink_metadata(&ai) {
            if meta.file_type().is_symlink() {
                return Err(format!(
                    "Refusing symlinked {}: replace it with a real directory",
                    ai.display()
                ));
            }
        }
    }
    let meta =
        fs::symlink_metadata(&p).map_err(|e| format!("Could not read {}: {}", p.display(), e))?;
    if meta.file_type().is_symlink() || !meta.is_file() {
        return Err(format!(
            "Refusing {}: model knowledge must be a regular file, not a symlink or special file",
            p.display()
        ));
    }
    if meta.len() > MAX_KNOWLEDGE_BYTES {
        return Err(format!(
            "Refusing {}: {} bytes exceeds the {}-byte model-knowledge cap",
            p.display(),
            meta.len(),
            MAX_KNOWLEDGE_BYTES
        ));
    }
    let content = crate::router::read_bounded_text(&p, MAX_KNOWLEDGE_BYTES)
        .map_err(|e| format!("Could not read {}: {}", p.display(), e))?;
    // ADR-380: one leading BOM binds, as in the role map.
    let content = crate::router::strip_one_bom(&content);
    let value: serde_json::Value = serde_json::from_str(content)
        .map_err(|e| format!("Could not parse {}: {}", p.display(), e))?;
    // ADR-252: the derive rejects a repeated struct field,
    // but repeated class/mode map keys last-wins inside the
    // BTreeMaps, discarding the first entry written.
    if crate::router_client::has_duplicate_keys(content) {
        return Err(format!(
            "Invalid {}: duplicate JSON key; send each field once",
            p.display()
        ));
    }
    // ADR-402: a stated field no reader binds refuses
    // instead of being dropped. The seeded metadata keys
    // state provenance and bind as metadata; the classes
    // map and the metadata values state their own keys.
    reject_unknown_knowledge_fields(&value).map_err(|e| format!("Invalid {}: {e}", p.display()))?;
    let mut knowledge: ModelKnowledge = serde_json::from_value(value)
        .map_err(|e| format!("Could not parse {}: {}", p.display(), e))?;
    validate_knowledge(&mut knowledge).map_err(|e| format!("Invalid {}: {}", p.display(), e))?;
    Ok(knowledge)
}

/// ADR-402: close the table, each mode requirement, and
/// each model entry against their exact field sets,
/// judged explicitly so the refusal names the shape and
/// the field. A shape of the wrong type is left to the
/// typed parse, which names it.
fn reject_unknown_knowledge_fields(value: &serde_json::Value) -> Result<(), String> {
    fn close(
        object: &serde_json::Map<String, serde_json::Value>,
        context: &str,
        allowed: &[&str],
    ) -> Result<(), String> {
        for field in object.keys() {
            if !allowed.contains(&field.as_str()) {
                return Err(format!(
                    "{context} carries unknown field `{field}`; refusing to drop stated configuration"
                ));
            }
        }
        Ok(())
    }
    let Some(table) = value.as_object() else {
        return Ok(());
    };
    close(
        table,
        "model knowledge",
        &[
            "$schema_note",
            "version",
            "curated",
            "SOURCES",
            "classes",
            "mode_requirements",
            "models",
            "routers",
        ],
    )?;
    if let Some(requirements) = table
        .get("mode_requirements")
        .and_then(serde_json::Value::as_object)
    {
        for (mode, requirement) in requirements {
            if let Some(requirement) = requirement.as_object() {
                close(
                    requirement,
                    &format!("mode requirement `{mode}`"),
                    &["primary_class", "fallback_classes", "why"],
                )?;
            }
        }
    }
    if let Some(models) = table.get("models").and_then(serde_json::Value::as_array) {
        for (index, entry) in models.iter().enumerate() {
            if let Some(entry) = entry.as_object() {
                close(
                    entry,
                    &format!("model entry {index}"),
                    &["name", "aliases", "class", "context_tokens", "notes"],
                )?;
            }
        }
    }
    Ok(())
}

fn validate_knowledge(k: &mut ModelKnowledge) -> Result<(), String> {
    // ADR-314: a version this allocator does not state is a
    // table it cannot claim to have read.
    if !matches!(k.version, None | Some(1)) {
        return Err(format!(
            "model knowledge version {:?} is not supported (expected 1)",
            k.version
        ));
    }
    if k.classes.is_empty() {
        return Err("classes must not be empty".to_string());
    }
    for (class, desc) in &k.classes {
        if class.trim().is_empty() || has_control(class) || has_control(desc) {
            return Err(format!(
                "class {class:?} is empty or carries control characters"
            ));
        }
    }
    if k.mode_requirements.is_empty() {
        return Err("mode_requirements must not be empty".to_string());
    }
    // Legacy `hermes` key normalizes to `agent` (router.rs does
    // the same); both present is ambiguous and refuses.
    if k.mode_requirements.contains_key("hermes") {
        if k.mode_requirements.contains_key("agent") {
            return Err("mode_requirements has both \"hermes\" and \"agent\"".to_string());
        }
        let req = k.mode_requirements.remove("hermes").unwrap();
        k.mode_requirements.insert("agent".to_string(), req);
    }
    for (mode, req) in &k.mode_requirements {
        if !KNOWN_MODES.contains(&mode.as_str()) {
            return Err(format!(
                "unknown mode {mode:?} in mode_requirements (known: {})",
                KNOWN_MODES.join(", ")
            ));
        }
        if !k.classes.contains_key(&req.primary_class) {
            return Err(format!(
                "mode {mode:?} primary_class {:?} is not a declared class",
                req.primary_class
            ));
        }
        let mut seen_fallbacks: Vec<&str> = Vec::new();
        for fallback in &req.fallback_classes {
            if !k.classes.contains_key(fallback) {
                return Err(format!(
                    "mode {mode:?} fallback_class {fallback:?} is not a declared class"
                ));
            }
            if fallback == &req.primary_class || seen_fallbacks.contains(&fallback.as_str()) {
                return Err(format!(
                    "mode {mode:?} fallback_classes repeats {fallback:?}"
                ));
            }
            seen_fallbacks.push(fallback);
        }
        if req.why.as_deref().is_some_and(has_control) {
            return Err(format!("mode {mode:?} why carries control characters"));
        }
    }
    if k.models.len() > MAX_KNOWLEDGE_MODELS {
        return Err(format!(
            "{} models exceeds the {MAX_KNOWLEDGE_MODELS}-model cap",
            k.models.len()
        ));
    }
    let mut seen_names: Vec<String> = Vec::new();
    // ADR-314: an alias claiming another entry's name ties the
    // longest match and lets table order decide the class.
    let name_owners: Vec<(String, String)> = k
        .models
        .iter()
        .map(|m| (normalize_name(&m.name), m.name.clone()))
        .collect();
    let mut seen_keys: Vec<(String, String)> = Vec::new();
    for model in &k.models {
        if model.name.trim().is_empty() || has_control(&model.name) {
            return Err("a model name is empty or carries control characters".to_string());
        }
        if !k.classes.contains_key(&model.class) {
            return Err(format!(
                "model {:?} class {:?} is not a declared class",
                model.name, model.class
            ));
        }
        if model
            .context_tokens
            .is_some_and(|n| n == 0 || n > 16_777_216)
        {
            return Err(format!(
                "model {:?} context_tokens {:?} is outside 1..=16777216",
                model.name, model.context_tokens
            ));
        }
        if model.notes.as_deref().is_some_and(has_control) {
            return Err(format!(
                "model {:?} notes carry control characters",
                model.name
            ));
        }
        if model.aliases.len() > MAX_ALIASES_PER_MODEL {
            return Err(format!(
                "model {:?} has {} aliases, over the {MAX_ALIASES_PER_MODEL} cap",
                model.name,
                model.aliases.len()
            ));
        }
        let norm_name = normalize_name(&model.name);
        if norm_name.is_empty() || seen_names.contains(&norm_name) {
            return Err(format!(
                "duplicate or unmatchable model name {:?}",
                model.name
            ));
        }
        seen_names.push(norm_name);
        for alias in &model.aliases {
            if alias.trim().is_empty() || has_control(alias) {
                return Err(format!(
                    "model {:?} has an empty or control alias",
                    model.name
                ));
            }
            let key = normalize_name(alias);
            if key.is_empty() {
                return Err(format!(
                    "model {:?} alias {alias:?} normalizes to nothing",
                    model.name
                ));
            }
            if let Some((_, owner)) = name_owners.iter().find(|(n, _)| *n == key) {
                if owner != &model.name {
                    return Err(format!(
                        "alias {alias:?} is claimed by both {owner:?} (its name) and {:?}",
                        model.name
                    ));
                }
            }
            // The same alias claimed by two entries is ambiguous:
            // longest-match would silently pick the first.
            if let Some((_, owner)) = seen_keys.iter().find(|(k, _)| *k == key) {
                if owner != &model.name {
                    return Err(format!(
                        "alias {alias:?} is claimed by both {owner:?} and {:?}",
                        model.name
                    ));
                }
            } else {
                seen_keys.push((key, model.name.clone()));
            }
        }
    }
    // ADR-314: classify_model's heuristic fallback states one
    // of these classes for every unknown model; a table that
    // does not declare them would publish assignments in a
    // class it never defined.
    for class in ["reasoner", "coder", "fast", "flagship", "workhorse"] {
        if !k.classes.contains_key(class) {
            return Err(format!(
                "classes does not declare heuristic class {class:?}; unknown models would be assigned to an undeclared class"
            ));
        }
    }
    Ok(())
}

pub fn normalize_name(name: &str) -> String {
    // Separators become `-` (never vanish), so `anthropic/claude`
    // and `claude_sonnet` keep their segment boundaries for the
    // boundary-aware alias match below.
    let mut out = String::with_capacity(name.len());
    for c in name.to_lowercase().chars() {
        if c.is_ascii_alphanumeric() || c == '.' || c == '+' {
            out.push(c);
        } else if !out.is_empty() && !out.ends_with('-') {
            out.push('-');
        }
    }
    out.trim_end_matches('-').to_string()
}

/// Match a user model string to a knowledge-base entry via aliases/substring.
pub fn classify_model(model_name: &str, knowledge: &ModelKnowledge) -> ClassifiedModel {
    let norm = normalize_name(model_name);
    let mut best: Option<(&ModelKnowledgeEntry, usize)> = None;

    for model in &knowledge.models {
        let mut keys: Vec<String> = Vec::with_capacity(model.aliases.len() + 1);
        keys.push(normalize_name(&model.name));
        for a in &model.aliases {
            keys.push(normalize_name(a));
        }

        let mut match_len = 0;
        for k in keys {
            // Boundary-aware: alias `r1` never matches `model-r10`
            // or `xr1`, `gpt-5` never matches `gpt-5x`; a provider
            // or version suffix still matches (`deepseek-r1:free`,
            // `anthropic/claude-sonnet`). The old reverse-containment
            // arm (`k.contains(norm)`) is gone: a fragment of an
            // alias is not evidence for the whole entry.
            if crate::knowledge::boundary_contains(&norm, &k) && k.len() > match_len {
                match_len = k.len();
            }
        }

        if match_len > 0 {
            match best {
                None => best = Some((model, match_len)),
                Some((_, prev_len)) if match_len > prev_len => {
                    best = Some((model, match_len));
                }
                _ => {}
            }
        }
    }

    if let Some((m, _)) = best {
        return ClassifiedModel {
            raw: model_name.to_string(),
            name: m.name.clone(),
            class: m.class.clone(),
            context_tokens: m.context_tokens,
            matched: true,
            notes: m.notes.clone(),
        };
    }

    // Heuristics sweep for unknown names: whole-segment tags only,
    // so `product` is not flagship (`pro`), `minimum` is not fast
    // (`mini`), `elite` is not fast (`lite`), `device` is not a
    // coder (`dev`), and `maximum` is not flagship (`max`).
    let segments: Vec<&str> = norm.split(['-', '.']).collect();
    let has_tag = |tags: &[&str]| segments.iter().any(|seg| tags.contains(seg));
    let reasoner = has_tag(&["reason", "reasoner", "reasoning", "think", "thinking"])
        || segments
            .iter()
            .any(|seg| seg.len() > 8 && seg.ends_with("reasoner"))
        || segments.iter().any(|seg| {
            seg.len() >= 2 && seg.starts_with('r') && seg[1..].chars().all(|c| c.is_ascii_digit())
        });
    let class = if reasoner {
        "reasoner"
    } else if has_tag(&["code", "coder", "coding", "dev"])
        || segments
            .iter()
            .any(|seg| seg.len() > 5 && seg.ends_with("coder"))
    {
        "coder"
    } else if has_tag(&["flash", "nano", "mini", "lite", "turbo", "haiku"]) {
        "fast"
    } else if has_tag(&["pro", "ultra", "opus", "max", "flagship"]) {
        "flagship"
    } else {
        "workhorse"
    };

    ClassifiedModel {
        raw: model_name.to_string(),
        name: model_name.to_string(),
        class: class.to_string(),
        context_tokens: None,
        matched: false,
        notes: None,
    }
}

/// Allocate user combo models to modes honoring primary requirements,
/// user locks, and fallback chains.
pub fn allocate(
    combo: &[String],
    knowledge: &ModelKnowledge,
    locked: &BTreeMap<String, String>,
) -> AllocationResult {
    let mut warnings = Vec::new();
    // Blank, whitespace-bearing (ADR-378), spoof-bearing
    // (ADR-386), oversize, and duplicate combo entries are
    // not models: never assigned, and a duplicate never
    // counts as a second distinct model.
    let mut seen_combo: Vec<&str> = Vec::new();
    let classified: Vec<ClassifiedModel> = combo
        .iter()
        .filter(|m| {
            let id = m.trim();
            usable_model_id(id) && !seen_combo.contains(&id) && {
                seen_combo.push(id);
                true
            }
        })
        .map(|m| classify_model(m.trim(), knowledge))
        .collect();
    // ADR-314: `agent` and its legacy `hermes` spelling are
    // one mode; locking both to different models states two
    // answers, so the canonical lock wins named, never silently.
    if let (Some(agent), Some(hermes)) = (locked.get("agent"), locked.get("hermes")) {
        if agent != hermes {
            warnings.push(format!(
                "locks for agent and hermes (the same mode) disagree: agent lock \"{agent}\" wins, hermes lock \"{hermes}\" ignored."
            ));
        }
    }
    for mode in locked.keys() {
        let canonical = if mode == "hermes" {
            "agent"
        } else {
            mode.as_str()
        };
        if !knowledge.mode_requirements.contains_key(canonical) {
            warnings.push(format!(
                "lock for unknown mode \"{mode}\" ignored - known modes: {}",
                knowledge
                    .mode_requirements
                    .keys()
                    .cloned()
                    .collect::<Vec<_>>()
                    .join(", ")
            ));
        }
    }

    let mut by_class: BTreeMap<String, Vec<ClassifiedModel>> = BTreeMap::new();
    for c in &classified {
        by_class.entry(c.class.clone()).or_default().push(c.clone());
    }

    // Rank within class: matched entries first, then longer names
    for pool in by_class.values_mut() {
        pool.sort_by(|a, b| {
            b.matched
                .cmp(&a.matched)
                .then_with(|| b.raw.len().cmp(&a.raw.len()))
        });
    }

    let mut assignments: BTreeMap<String, ModeAssignment> = BTreeMap::new();
    let mut used: HashSet<String> = HashSet::new();

    // Explicit user locks win first
    for mode in knowledge.mode_requirements.keys() {
        let lock_target = locked
            .get(mode)
            .or_else(|| (mode == "agent").then(|| locked.get("hermes")).flatten());
        if let Some(lock_target) = lock_target {
            if let Some(found) = classified.iter().find(|c| &c.raw == lock_target) {
                // ADR-314: sharing is judged against the locks
                // already placed, never against this lock itself.
                if assignments.values().any(|a| a.model == found.raw) {
                    warnings.push(format!(
                        "lock for {mode} shares \"{}\" with another locked mode.",
                        found.raw
                    ));
                }
                assignments.insert(
                    mode.clone(),
                    ModeAssignment {
                        model: found.raw.clone(),
                        class: found.class.clone(),
                        matched: found.matched,
                        locked: true,
                    },
                );
                used.insert(found.raw.clone());
            } else {
                warnings.push(format!(
                    "lock for {} references \"{}\", which is not in the combo - allocating automatically instead.",
                    mode, lock_target
                ));
            }
        }
    }

    // Pass 1: Every mode claims its PRIMARY class when available
    for (mode, req) in &knowledge.mode_requirements {
        if assignments.contains_key(mode) {
            continue;
        }
        if let Some(pool) = by_class.get(&req.primary_class) {
            if let Some(picked) = pool.iter().find(|c| !used.contains(&c.raw)) {
                used.insert(picked.raw.clone());
                assignments.insert(
                    mode.clone(),
                    ModeAssignment {
                        model: picked.raw.clone(),
                        class: picked.class.clone(),
                        matched: picked.matched,
                        locked: false,
                    },
                );
            }
        }
    }

    // Pass 2: Remaining modes walk their fallback chain
    for (mode, req) in &knowledge.mode_requirements {
        if assignments.contains_key(mode) {
            continue;
        }
        let mut picked: Option<&ClassifiedModel> = None;
        for cls in &req.fallback_classes {
            if let Some(pool) = by_class.get(cls) {
                if let Some(p) = pool.iter().find(|c| !used.contains(&c.raw)) {
                    picked = Some(p);
                    break;
                }
            }
        }

        let final_picked = if let Some(p) = picked {
            p.clone()
        } else {
            // Global fallback: any unused model in classified
            if let Some(unused) = classified.iter().find(|c| !used.contains(&c.raw)) {
                warnings.push(format!(
                    "{}: no {}-class model in your combo - using {} as a fallback.",
                    mode, req.primary_class, unused.raw
                ));
                unused.clone()
            } else if !classified.is_empty() {
                let share_idx = assignments.len() % classified.len();
                let shared = &classified[share_idx];
                warnings.push(format!(
                    "{}: combo has only {} model(s); sharing \"{}\".",
                    mode,
                    classified.len(),
                    shared.raw
                ));
                shared.clone()
            } else {
                continue;
            }
        };

        used.insert(final_picked.raw.clone());
        assignments.insert(
            mode.clone(),
            ModeAssignment {
                model: final_picked.raw,
                class: final_picked.class,
                matched: final_picked.matched,
                locked: false,
            },
        );
    }

    let assigned_set: HashSet<String> = assignments.values().map(|a| a.model.clone()).collect();
    let unassigned: Vec<String> = classified
        .iter()
        .filter(|c| !assigned_set.contains(&c.raw))
        .map(|c| c.raw.clone())
        .collect();

    AllocationResult {
        assignments,
        unassigned,
        warnings,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_knowledge() -> ModelKnowledge {
        let mut mode_requirements = BTreeMap::new();
        mode_requirements.insert(
            "boss".to_string(),
            ModeRequirement {
                primary_class: "flagship".to_string(),
                fallback_classes: vec!["reasoner".to_string(), "workhorse".to_string()],
                why: None,
            },
        );
        mode_requirements.insert(
            "chat".to_string(),
            ModeRequirement {
                primary_class: "fast".to_string(),
                fallback_classes: vec!["workhorse".to_string(), "flagship".to_string()],
                why: None,
            },
        );
        mode_requirements.insert(
            "code".to_string(),
            ModeRequirement {
                primary_class: "coder".to_string(),
                fallback_classes: vec!["flagship".to_string(), "reasoner".to_string()],
                why: None,
            },
        );
        mode_requirements.insert(
            "debug".to_string(),
            ModeRequirement {
                primary_class: "reasoner".to_string(),
                fallback_classes: vec!["flagship".to_string(), "coder".to_string()],
                why: None,
            },
        );
        mode_requirements.insert(
            "agent".to_string(),
            ModeRequirement {
                primary_class: "workhorse".to_string(),
                fallback_classes: vec!["fast".to_string(), "flagship".to_string()],
                why: None,
            },
        );

        let models = vec![
            ModelKnowledgeEntry {
                name: "DeepSeek R-series".to_string(),
                aliases: vec!["deepseek-r1".to_string(), "r1".to_string()],
                class: "reasoner".to_string(),
                context_tokens: Some(128000),
                notes: None,
            },
            ModelKnowledgeEntry {
                name: "Qwen Coder".to_string(),
                aliases: vec!["qwen3-coder".to_string(), "qwen-coder".to_string()],
                class: "coder".to_string(),
                context_tokens: Some(128000),
                notes: None,
            },
            ModelKnowledgeEntry {
                name: "Gemini Flash".to_string(),
                aliases: vec!["gemini-2.0-flash".to_string(), "gemini-flash".to_string()],
                class: "fast".to_string(),
                context_tokens: Some(1000000),
                notes: None,
            },
            ModelKnowledgeEntry {
                name: "Llama 4 Scout".to_string(),
                aliases: vec!["llama-4-scout".to_string()],
                class: "workhorse".to_string(),
                context_tokens: Some(128000),
                notes: None,
            },
            ModelKnowledgeEntry {
                name: "GPT-5 Mini".to_string(),
                aliases: vec!["gpt-5-mini".to_string()],
                class: "fast".to_string(),
                context_tokens: Some(128000),
                notes: None,
            },
        ];

        let mut classes = BTreeMap::new();
        classes.insert("reasoner".to_string(), "desc".to_string());
        classes.insert("coder".to_string(), "desc".to_string());
        classes.insert("flagship".to_string(), "desc".to_string());
        classes.insert("workhorse".to_string(), "desc".to_string());
        classes.insert("fast".to_string(), "desc".to_string());

        ModelKnowledge {
            version: Some(1),
            classes,
            mode_requirements,
            models,
        }
    }

    #[test]
    fn longest_matching_alias_wins() {
        let kb = sample_knowledge();
        assert_eq!(classify_model("deepseek-r1:free", &kb).class, "reasoner");
        assert_eq!(classify_model("qwen3-coder", &kb).class, "coder");
        assert_eq!(classify_model("gemini-2.0-flash", &kb).class, "fast");
    }

    #[test]
    fn unmatched_names_fall_back_to_heuristics() {
        let kb = sample_knowledge();
        assert_eq!(classify_model("mystery-reasoner-v9", &kb).class, "reasoner");
        assert_eq!(classify_model("somecoder-x", &kb).class, "coder");
        assert_eq!(
            classify_model("totally-unknown-model", &kb).class,
            "workhorse"
        );
    }

    #[test]
    fn stray_short_fragments_never_produce_confident_matches() {
        let kb = sample_knowledge();
        assert!(!classify_model("r", &kb).matched);
        assert!(!classify_model("q", &kb).matched);
    }

    #[test]
    fn assigns_primary_classes_first() {
        let kb = sample_knowledge();
        let combo = vec![
            "gemini-2.0-flash".to_string(),
            "deepseek-r1:free".to_string(),
            "qwen3-coder".to_string(),
            "llama-4-scout".to_string(),
            "gpt-5-mini".to_string(),
        ];
        let r = allocate(&combo, &kb, &BTreeMap::new());
        assert_eq!(r.assignments["debug"].model, "deepseek-r1:free");
        assert_eq!(r.assignments["code"].model, "qwen3-coder");
        assert_eq!(r.assignments["chat"].model, "gemini-2.0-flash");
        assert!(r.warnings.iter().any(|w| w.starts_with("boss:")));
    }

    #[test]
    fn user_locks_always_win() {
        let kb = sample_knowledge();
        let mut locked = BTreeMap::new();
        locked.insert("code".to_string(), "custom-code-model".to_string());
        let combo = vec!["custom-code-model".to_string(), "other".to_string()];
        let r = allocate(&combo, &kb, &locked);
        assert_eq!(r.assignments["code"].model, "custom-code-model");
        assert!(r.assignments["code"].locked);
    }

    #[test]
    fn degenerate_single_model_combo_shares() {
        let kb = sample_knowledge();
        let combo = vec!["llama-4".to_string()];
        let r = allocate(&combo, &kb, &BTreeMap::new());
        assert_eq!(r.assignments.len(), 5);
        assert!(r.warnings.len() >= 4);
    }

    #[test]
    fn empty_combo_yields_empty_assignments() {
        let kb = sample_knowledge();
        let r = allocate(&[], &kb, &BTreeMap::new());
        assert_eq!(r.assignments.len(), 0);
    }
    #[test]
    fn alias_match_needs_a_boundary() {
        let kb = sample_knowledge();
        // r1 glued inside a longer segment is not DeepSeek R.
        assert!(!classify_model("model-r10", &kb).matched);
        assert!(!classify_model("xr1-model", &kb).matched);
        assert!(classify_model("provider/deepseek-r1:free", &kb).matched);
        assert_eq!(
            classify_model("provider/deepseek-r1:free", &kb).class,
            "reasoner"
        );
        // A fragment of an alias is not evidence for the entry.
        assert!(!classify_model("deepseek", &kb).matched);
    }

    #[test]
    fn heuristic_tags_are_whole_segments() {
        let kb = sample_knowledge();
        for (name, class) in [
            ("product-maximum", "workhorse"),
            ("minimum-elite-device", "workhorse"),
            ("model-r2", "reasoner"),
            ("model-pro", "flagship"),
            ("model-mini", "fast"),
        ] {
            let c = classify_model(name, &kb);
            assert_eq!(c.class, class, "{name}");
            assert!(!c.matched, "{name}");
        }
    }

    #[test]
    fn allocate_skips_blank_duplicate_and_unknown_locks_warn() {
        let kb = sample_knowledge();
        let combo = vec![
            "".to_string(),
            // ADR-378: a whitespace-bearing id is not a model
            // and is never assigned.
            "hello world".to_string(),
            "llama-4-scout".to_string(),
            "llama-4-scout".to_string(),
        ];
        let mut locked = BTreeMap::new();
        locked.insert("judge".to_string(), "llama-4-scout".to_string());
        locked.insert("hermes".to_string(), "llama-4-scout".to_string());
        let r = allocate(&combo, &kb, &locked);
        assert_eq!(r.assignments.len(), 5);
        assert!(r.assignments.values().all(|a| a.model == "llama-4-scout"));
        assert!(r.unassigned.is_empty(), "{:?}", r.unassigned);
        assert!(
            r.warnings.iter().any(|w| w.contains("unknown mode")),
            "{:?}",
            r.warnings
        );
        // The legacy hermes lock lands on agent.
        assert!(r.assignments["agent"].locked);
    }

    #[test]
    fn spoof_model_ids_never_allocate_or_parse() {
        // ADR-386: ADR-378 made a model id one token and
        // ADR-285 refused direction/invisible characters in
        // a desktop provider model_id, but the allocation
        // boundaries still accepted them: a combo or roles
        // id carrying U+202E renders as another model in
        // every menu and report while the request states a
        // different identity.
        let kb = sample_knowledge();
        for spoof in [
            "gpt\u{202e}4o",
            "gpt\u{200b}4o",
            "gpt\u{2066}4o",
            "gpt\u{feff}4o",
            "gpt\u{202a}4o",
        ] {
            let r = allocate(&[spoof.to_string()], &kb, &BTreeMap::new());
            assert!(
                r.assignments.is_empty(),
                "{spoof:?} allocated: {:?}",
                r.assignments
            );
            assert!(
                crate::knowledge::auto_combo(&[spoof.to_string()], 0.5).is_empty(),
                "{spoof:?} filled a role"
            );
            assert!(
                crate::router::parse_combo(&format!("{spoof}\n")).is_err(),
                "{spoof:?} parsed as a combo model"
            );
            assert!(
                crate::router::parse_combo(&format!("boss={spoof}\n")).is_err(),
                "{spoof:?} parsed as a combo lock"
            );
            let doc =
                format!("{{\"version\": 3, \"roles\": {{\"boss\": {{\"model\": \"{spoof}\"}}}}}}");
            assert!(
                crate::agent_roles::parse_agent_roles(&doc).is_err(),
                "{spoof:?} parsed as a role model"
            );
            let doc = format!(
                "{{\"version\": 3, \"roles\": {{\"boss\": {{\"model\": \"real\", \"fallbacks\": [\"{spoof}\"]}}}}}}"
            );
            assert!(
                crate::agent_roles::parse_agent_roles(&doc).is_err(),
                "{spoof:?} parsed as a fallback"
            );
        }
        // Survivors: the usual separators and non-Latin
        // letters state as written and still allocate.
        for real in ["qwen/qwen3-coder:free", "model_v2.1+beta"] {
            let r = allocate(&[real.to_string()], &kb, &BTreeMap::new());
            assert_eq!(r.assignments.len(), 5, "{real}");
            assert!(
                crate::router::parse_combo(&format!("{real}\n")).is_ok(),
                "{real}"
            );
        }
    }

    fn write_knowledge(tag: &str, body: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("va-alloc-{tag}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(dir.join(".ai")).unwrap();
        fs::write(dir.join(".ai").join("model_knowledge.json"), body).unwrap();
        dir
    }

    #[test]
    fn load_knowledge_validates_the_table() {
        let good = r#"{"classes":{"fast":"f","reasoner":"r","coder":"c","flagship":"g","workhorse":"w"},"mode_requirements":{"chat":{"primary_class":"fast","fallback_classes":[]}},"models":[{"name":"M","aliases":["m1"],"class":"fast","context_tokens":128000}]}"#;
        let dir = write_knowledge("good", good);
        assert!(load_knowledge(&dir).is_ok());
        let _ = fs::remove_dir_all(&dir);

        for (tag, body, needle) in [
            (
                "unknown-mode",
                r#"{"classes":{"fast":"f"},"mode_requirements":{"judge":{"primary_class":"fast","fallback_classes":[]}},"models":[]}"#,
                "unknown mode",
            ),
            (
                "unknown-class",
                r#"{"classes":{"fast":"f"},"mode_requirements":{"chat":{"primary_class":"nope","fallback_classes":[]}},"models":[]}"#,
                "not a declared class",
            ),
            (
                "dup-alias",
                r#"{"classes":{"fast":"f","coder":"c"},"mode_requirements":{"chat":{"primary_class":"fast","fallback_classes":[]}},"models":[{"name":"A","aliases":["x1"],"class":"fast"},{"name":"B","aliases":["x1"],"class":"coder"}]}"#,
                "claimed by both",
            ),
            (
                "zero-context",
                r#"{"classes":{"fast":"f"},"mode_requirements":{"chat":{"primary_class":"fast","fallback_classes":[]}},"models":[{"name":"A","aliases":[],"class":"fast","context_tokens":0}]}"#,
                "context_tokens",
            ),
        ] {
            let dir = write_knowledge(tag, body);
            let err = load_knowledge(&dir).unwrap_err();
            assert!(err.contains(needle), "{tag}: {err}");
            let _ = fs::remove_dir_all(&dir);
        }
    }

    #[test]
    fn load_knowledge_refuses_fields_no_reader_binds() {
        // ADR-402: the knowledge table is hand-stated
        // configuration doctor certifies, but a field no
        // reader binds was dropped at success: a typo'd
        // `context_token` lost the stated context, a typo'd
        // `versoin` bypassed the version judgement, and a
        // typo'd `whyy` lost the stated reason. The seeded
        // metadata keys state provenance and still bind as
        // metadata; every other stated field must bind.
        let base = |extra_top: &str, requirement: &str, entry: &str| {
            format!(
                "{{\"version\":1{extra_top},\"classes\":{{\"fast\":\"f\",\"reasoner\":\"r\",\"coder\":\"c\",\"flagship\":\"g\",\"workhorse\":\"w\"}},\"mode_requirements\":{{\"chat\":{requirement}}},\"models\":[{entry}]}}"
            )
        };
        let requirement = r#"{"primary_class":"fast","fallback_classes":[],"why":"quick"}"#;
        let entry =
            r#"{"name":"M","aliases":["m1"],"class":"fast","context_tokens":128000,"notes":"n"}"#;
        let good = base(
            r#","$schema_note":"s","curated":"c","SOURCES":{},"routers":{}"#,
            requirement,
            entry,
        );
        let dir = write_knowledge("unknown-field-good", &good);
        let kb = load_knowledge(&dir).expect("seeded metadata shape binds");
        assert_eq!(kb.models[0].context_tokens, Some(128000));
        let _ = fs::remove_dir_all(&dir);

        for (tag, body, field) in [
            (
                "unknown-field-top",
                base(r#","bogus":1"#, requirement, entry),
                "bogus",
            ),
            (
                "unknown-field-version-typo",
                base("", requirement, entry).replacen("\"version\":1", "\"versoin\":99", 1),
                "versoin",
            ),
            (
                "unknown-field-requirement",
                base(
                    "",
                    r#"{"primary_class":"fast","fallback_classes":[],"whyy":"quick"}"#,
                    entry,
                ),
                "whyy",
            ),
            (
                "unknown-field-entry-typo",
                base(
                    "",
                    requirement,
                    r#"{"name":"M","aliases":["m1"],"class":"fast","context_token":128000}"#,
                ),
                "context_token",
            ),
            (
                "unknown-field-entry",
                base(
                    "",
                    requirement,
                    r#"{"name":"M","aliases":["m1"],"class":"fast","bogus":1}"#,
                ),
                "bogus",
            ),
        ] {
            let dir = write_knowledge(tag, &body);
            let err = load_knowledge(&dir).unwrap_err();
            assert!(err.contains("unknown field"), "{tag}: {err}");
            assert!(err.contains(field), "{tag}: {err}");
            let _ = fs::remove_dir_all(&dir);
        }
    }

    #[cfg(unix)]
    #[test]
    fn load_knowledge_refuses_symlink_and_oversize() {
        let dir = write_knowledge("link", "{}");
        let target = dir.join("elsewhere.json");
        fs::write(&target, "{}").unwrap();
        let link = dir.join(".ai").join("model_knowledge.json");
        fs::remove_file(&link).unwrap();
        std::os::unix::fs::symlink(&target, &link).unwrap();
        assert!(load_knowledge(&dir).unwrap_err().contains("regular file"));
        let _ = fs::remove_dir_all(&dir);

        let big = " ".repeat((MAX_KNOWLEDGE_BYTES + 1) as usize);
        let dir = write_knowledge("big", &big);
        assert!(load_knowledge(&dir).unwrap_err().contains("cap"));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn seeded_knowledge_classifies_flagships_honestly() {
        // The shipped table (init seeds it verbatim): generic
        // family aliases used to claim claude-opus as coder and
        // gemini-2.5-pro as fast.
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let kb = load_knowledge(&root).expect("seeded knowledge validates");
        assert_eq!(classify_model("claude-opus-4.6", &kb).class, "flagship");
        assert_eq!(classify_model("gemini-2.5-pro", &kb).class, "flagship");
        assert_eq!(classify_model("gemini-2.5-flash", &kb).class, "fast");
        assert_eq!(classify_model("deepseek-r2", &kb).class, "reasoner");
        assert_eq!(classify_model("gpt-5-mini", &kb).class, "fast");
    }

    #[test]
    fn allocator_lock_and_alias_incoherence_fails_closed() {
        let kb = sample_knowledge();
        // One lock shares with nobody: the share warning must
        // not fire on the lock's own assignment.
        let combo = vec!["custom-code-model".to_string(), "other".to_string()];
        let mut locked = BTreeMap::new();
        locked.insert("code".to_string(), "custom-code-model".to_string());
        let r = allocate(&combo, &kb, &locked);
        assert!(
            !r.warnings.iter().any(|w| w.contains("shares")),
            "{:?}",
            r.warnings
        );
        // Two modes locking one model share exactly once.
        locked.insert("debug".to_string(), "custom-code-model".to_string());
        let r = allocate(&combo, &kb, &locked);
        assert_eq!(
            r.warnings.iter().filter(|w| w.contains("shares")).count(),
            1,
            "{:?}",
            r.warnings
        );
        // `agent` and its legacy `hermes` spelling locking
        // different models is ambiguous, never silent precedence.
        let mut locked = BTreeMap::new();
        locked.insert("agent".to_string(), "custom-code-model".to_string());
        locked.insert("hermes".to_string(), "other".to_string());
        let r = allocate(&combo, &kb, &locked);
        assert_eq!(r.assignments["agent"].model, "custom-code-model");
        assert!(
            r.warnings
                .iter()
                .any(|w| w.contains("hermes") && w.contains("agent")),
            "{:?}",
            r.warnings
        );
        // An alias claiming another entry's name makes the
        // longest-match tie order-dependent; validation refuses.
        let mut kb = sample_knowledge();
        kb.models[1].aliases.push("DeepSeek R-series".to_string());
        assert!(validate_knowledge(&mut kb)
            .unwrap_err()
            .contains("claimed by both"));
        // An unknown knowledge version and a class table missing
        // a heuristic class refuse instead of allocating on a
        // misread table (unknown models would state a class the
        // table never declared).
        let mut kb = sample_knowledge();
        kb.version = Some(999);
        assert!(validate_knowledge(&mut kb).unwrap_err().contains("version"));
        let mut kb = sample_knowledge();
        kb.classes.remove("fast");
        kb.mode_requirements.get_mut("chat").unwrap().primary_class = "workhorse".to_string();
        for req in kb.mode_requirements.values_mut() {
            req.fallback_classes
                .retain(|c| c != "fast" && c != &req.primary_class);
        }
        kb.models.retain(|m| m.class != "fast");
        assert!(validate_knowledge(&mut kb)
            .unwrap_err()
            .contains("heuristic"));
        // Survivors: the honest table validates, an alias
        // restating its own entry's name is unambiguous.
        let mut kb = sample_knowledge();
        kb.models[0].aliases.push("DeepSeek R-series".to_string());
        assert!(validate_knowledge(&mut kb).is_ok());
    }
}
