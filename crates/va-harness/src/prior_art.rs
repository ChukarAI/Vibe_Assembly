//! Prior-art gate (ADR-425, wave 340): before implementing an
//! idea or wave, search the workspace archive for what was
//! already tried. The archive is the experience lessons, the
//! decision record, the changelog, and the known-bugs log;
//! the gate answers with ranked matches and one exact
//! `next_action`, or states honestly that no precedent
//! matched. Read-only; nothing is written. An archive file
//! that cannot be read refuses by name instead of answering
//! as an empty archive, so a broken record never reads as
//! "never tried".

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::experience::ExperienceStore;
use crate::repomap::{orient_segments, orient_stem, ORIENT_STOPWORDS};

/// Query bound, the orient bound (ADR-425).
pub const PRIOR_ART_MAX_QUERY_BYTES: usize = 4_096;
/// Matches returned at most; the omitted count is stated.
pub const PRIOR_ART_MAX_MATCHES: usize = 10;
/// Excerpt bound per match, in chars.
pub const PRIOR_ART_MAX_EXCERPT_CHARS: usize = 400;
/// Archive documents judged at most per source; past the cap
/// the source states truncation instead of silently
/// searching a prefix as the whole.
pub const PRIOR_ART_MAX_DOCS_PER_SOURCE: usize = 20_000;

/// One ranked archive match.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PriorArtMatch {
    /// `experience` | `decisions` | `changelog` | `known_bugs`
    /// | `incidents`.
    pub source: String,
    /// The archive file the match lives in.
    pub file: String,
    /// Heading or first line identifying the record.
    pub title: String,
    /// Query tokens this record matched, stated.
    pub matched_tokens: Vec<String>,
    /// Inverse-document-frequency strength, the orient
    /// matcher basis (ADR-423).
    pub strength: f64,
    /// Bounded excerpt around the first matched token.
    pub excerpt: String,
}

/// The prior-art document every surface returns (ADR-425).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PriorArtDoc {
    /// `precedent_found` | `no_precedent` | `empty_archive`
    /// | `truncated_archive` (no match in the searched
    /// prefix of a source past the document cap, so no
    /// precedent verdict can be claimed either way).
    pub status: String,
    pub query: String,
    /// Archive documents judged, per source stated in basis.
    pub documents_searched: usize,
    pub sources_searched: Vec<String>,
    /// Sources absent from this workspace, stated, never
    /// silently skipped.
    pub sources_absent: Vec<String>,
    /// Sources stating more documents than the per-source
    /// cap judged, so only a prefix was searched; stated,
    /// never silently searched as the whole (ADR-441).
    pub sources_truncated: Vec<String>,
    pub matches: Vec<PriorArtMatch>,
    pub matches_omitted: usize,
    /// `read_precedent` | `proceed` | `seed_archive`
    /// | `search_truncated_sources`.
    pub next_action: String,
    pub next_action_detail: String,
}

struct ArchiveDoc {
    source: &'static str,
    file: &'static str,
    title: String,
    text: String,
}

fn split_sections(raw: &str) -> Vec<(String, String)> {
    let mut out: Vec<(String, String)> = Vec::new();
    let mut title = String::new();
    let mut body = String::new();
    for line in raw.lines() {
        if line.starts_with("## ") || line.starts_with("### ") {
            if !body.trim().is_empty() {
                out.push((title.clone(), body.clone()));
            }
            title = line.trim_start_matches('#').trim().to_string();
            body = String::new();
        }
        body.push_str(line);
        body.push('\n');
    }
    if !body.trim().is_empty() {
        out.push((title, body));
    }
    out
}

fn excerpt_around(text: &str, tokens: &BTreeSet<String>) -> String {
    // ADR-442: the anchor is a matched segment in the
    // original text, never a byte offset taken from a
    // `to_lowercase()` copy. Unicode lowercase changes
    // byte length (dotted capital I U+0130 grows 2 bytes
    // to 3, Kelvin sign U+212A shrinks 3 bytes to 1), so
    // an offset from the copy sliced the original at a
    // shifted position and panicked on a non-char
    // boundary, the shape ADR-235 closed for think tags.
    // A segment anchor also keeps a stem from anchoring
    // inside a longer word that merely contains it
    // (`tax` inside `syntax` is not the taxes record).
    let mut at = 0usize;
    let mut run_start: Option<usize> = None;
    for (index, ch) in text.char_indices().chain([(text.len(), ' ')]) {
        if ch.is_alphanumeric() {
            if run_start.is_none() {
                run_start = Some(index);
            }
            continue;
        }
        if let Some(start) = run_start.take() {
            let matched = orient_segments(&text[start..index])
                .iter()
                .any(|segment| tokens.contains(&orient_stem(segment)));
            if matched {
                at = start;
                break;
            }
        }
    }
    let start = text[..at]
        .char_indices()
        .rev()
        .nth(PRIOR_ART_MAX_EXCERPT_CHARS / 4)
        .map(|(i, _)| i)
        .unwrap_or(0);
    let excerpt: String = text[start..]
        .chars()
        .take(PRIOR_ART_MAX_EXCERPT_CHARS)
        .collect();
    excerpt.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Validate the stated prior-art query (ADR-465): every
/// refusal here is a stated argument the caller can correct,
/// so a surface can label it `fix_arguments` before the
/// archive state is read, whose failures stay `inspect`.
/// Returns the searchable tokens the search binds.
pub fn validate_prior_art_query(query: &str) -> Result<BTreeSet<String>, String> {
    let query = query.trim();
    if query.is_empty() {
        return Err(
            "`query` (--query) is empty; state the idea or wave to check for precedent".to_string(),
        );
    }
    if query.len() > PRIOR_ART_MAX_QUERY_BYTES {
        return Err(format!(
            "`query` (--query) is {} bytes, over the {PRIOR_ART_MAX_QUERY_BYTES}-byte cap; state a shorter idea",
            query.len()
        ));
    }
    if query.contains('\0') {
        return Err("`query` (--query) contains a NUL byte; state plain text".to_string());
    }
    let tokens: BTreeSet<String> = orient_segments(query)
        .into_iter()
        .filter(|token| token.len() >= 3 && !ORIENT_STOPWORDS.contains(&token.as_str()))
        .map(|token| orient_stem(&token))
        .collect();
    if tokens.is_empty() {
        return Err(
            "`query` (--query) states no searchable token past stopwords; name the idea's own words (the mechanism, surface, or file it touches)"
                .to_string(),
        );
    }
    Ok(tokens)
}

/// Search the workspace archive for precedent on `query`
/// (ADR-425, wave 340). Fail-closed: an archive file that
/// exists but cannot be read (symlink, special file, over
/// cap) refuses naming the file; a misplaced experience file
/// refuses through the checked experience load. Absent
/// sources are stated in the document.
pub fn prior_art(root: &Path, query: &str) -> Result<PriorArtDoc, String> {
    let query = query.trim();
    let tokens = validate_prior_art_query(query)?;

    // A stated incident store that cannot bind refuses
    // here too (ADR-430), instead of an empty archive or
    // the canonical store read as the whole.
    crate::incident::refuse_misplaced_incident_files(root)?;
    // A stated decisions, changelog, or known-bugs record
    // that cannot bind refuses here too (ADR-432), instead
    // of an absent source or the canonical archive read as
    // the whole.
    refuse_misplaced_archive_source_files(root)?;
    // A recorded incident store that cannot state itself
    // coherently refuses here too (ADR-434), instead of
    // precedent read from a duplicate signature or a
    // stated line no reader binds. The raw text below is
    // still the searched document grain.
    crate::incident::load_incidents(root)?;

    let mut docs: Vec<ArchiveDoc> = Vec::new();
    let mut sources_searched: Vec<String> = Vec::new();
    let mut sources_absent: Vec<String> = Vec::new();
    let mut sources_truncated: Vec<String> = Vec::new();

    // Experience lessons through the checked load: a stated
    // lesson file that cannot bind refuses here too.
    let store = ExperienceStore::load_checked(root)?;
    if store.entries().is_empty()
        && va_core::router::read_ai_text(
            root,
            "EXPERIENCE.md",
            va_core::router::AI_STATE_MAX_BYTES,
        )?
        .is_none()
    {
        sources_absent.push("experience".to_string());
    } else {
        sources_searched.push("experience".to_string());
        if store.entries().len() > PRIOR_ART_MAX_DOCS_PER_SOURCE {
            sources_truncated.push("experience".to_string());
        }
        for entry in store.entries().iter().take(PRIOR_ART_MAX_DOCS_PER_SOURCE) {
            docs.push(ArchiveDoc {
                source: "experience",
                file: ".ai/EXPERIENCE.md",
                title: format!("{} - {} / {}", entry.date, entry.language, entry.domain),
                text: format!(
                    "{} {} {} {}",
                    entry.signature,
                    entry.lesson,
                    entry.evidence.join(" "),
                    entry.rationale
                ),
            });
        }
    }

    for (source, file, name) in [
        ("decisions", ".ai/decisions.md", "decisions.md"),
        ("changelog", ".ai/changelog.md", "changelog.md"),
        ("known_bugs", ".ai/known_bugs.md", "known_bugs.md"),
        ("incidents", ".ai/INCIDENTS.md", "INCIDENTS.md"),
    ] {
        let raw = va_core::router::read_ai_text(root, name, va_core::router::AI_STATE_MAX_BYTES)?;
        let Some(raw) = raw else {
            sources_absent.push(source.to_string());
            continue;
        };
        sources_searched.push(source.to_string());
        if source == "changelog" {
            // The cap judges documents, not raw lines, so
            // blank and short lines never spend it, and a
            // document past the cap states the source as
            // truncated instead of dropping silently
            // (ADR-441).
            let mut stated = 0usize;
            for line in raw.lines() {
                let line = line.trim();
                if line.len() < 8 {
                    continue;
                }
                stated += 1;
                if stated > PRIOR_ART_MAX_DOCS_PER_SOURCE {
                    continue;
                }
                docs.push(ArchiveDoc {
                    source,
                    file,
                    title: line.chars().take(120).collect(),
                    text: line.to_string(),
                });
            }
            if stated > PRIOR_ART_MAX_DOCS_PER_SOURCE {
                sources_truncated.push(source.to_string());
            }
        } else {
            let sections = split_sections(&raw);
            if sections.len() > PRIOR_ART_MAX_DOCS_PER_SOURCE {
                sources_truncated.push(source.to_string());
            }
            for (title, body) in sections.into_iter().take(PRIOR_ART_MAX_DOCS_PER_SOURCE) {
                docs.push(ArchiveDoc {
                    source,
                    file,
                    title,
                    text: body,
                });
            }
        }
    }

    let total = docs.len();
    let mut token_df: BTreeMap<String, usize> = BTreeMap::new();
    let mut matched: Vec<(usize, BTreeSet<String>)> = Vec::new();
    for (index, doc) in docs.iter().enumerate() {
        let segments: BTreeSet<String> = orient_segments(&doc.text)
            .into_iter()
            .map(|segment| orient_stem(&segment))
            .collect();
        let hits: BTreeSet<String> = tokens
            .iter()
            .filter(|token| segments.contains(*token))
            .cloned()
            .collect();
        for token in &hits {
            *token_df.entry(token.clone()).or_default() += 1;
        }
        if !hits.is_empty() {
            matched.push((index, hits));
        }
    }
    let mut matches: Vec<PriorArtMatch> = matched
        .into_iter()
        .map(|(index, hits)| {
            let doc = &docs[index];
            let strength: f64 = hits
                .iter()
                .map(|token| {
                    let df = token_df.get(token).copied().unwrap_or(1) as f64;
                    (1.0 + total as f64 / df).ln()
                })
                .sum();
            PriorArtMatch {
                source: doc.source.to_string(),
                file: doc.file.to_string(),
                title: doc.title.clone(),
                matched_tokens: hits.iter().cloned().collect(),
                strength: (strength * 1_000_000.0).round() / 1_000_000.0,
                excerpt: excerpt_around(&doc.text, &hits),
            }
        })
        .collect();
    matches.sort_by(|a, b| {
        b.strength
            .total_cmp(&a.strength)
            .then(b.matched_tokens.len().cmp(&a.matched_tokens.len()))
            .then(a.source.cmp(&b.source))
            .then(a.title.cmp(&b.title))
    });
    let matches_omitted = matches.len().saturating_sub(PRIOR_ART_MAX_MATCHES);
    matches.truncate(PRIOR_ART_MAX_MATCHES);

    let (status, next_action, next_action_detail) = if total == 0 {
        (
            "empty_archive",
            "seed_archive",
            "the archive holds no documents to judge (absent sources stated above), so no precedent can be claimed either way; proceed, and record the outcome as experience or an incident so the next check has something to find"
                .to_string(),
        )
    } else if matches.is_empty() && !sources_truncated.is_empty() {
        // A no-match prefix is not proof of no precedent:
        // the precedent may be stated past the cap, so
        // the gate states the truncation and the exact
        // search still owed instead of certifying proceed
        // over documents it never judged (ADR-441).
        (
            "truncated_archive",
            "search_truncated_sources",
            format!(
                "no record in the {total} archive documents searched matched the query tokens, but {} state more documents than the {PRIOR_ART_MAX_DOCS_PER_SOURCE} per-source cap judged, so only a prefix was searched and no precedent verdict can be claimed; search the truncated source file(s) directly for the query tokens before implementing, and record the outcome so the next check finds it",
                sources_truncated.join(", ")
            ),
        )
    } else if matches.is_empty() {
        (
            "no_precedent",
            "proceed",
            format!(
                "no record in {total} archive documents matched the query tokens; proceed with the idea, and record the outcome so the next check finds it"
            ),
        )
    } else {
        let truncated_note = if sources_truncated.is_empty() {
            String::new()
        } else {
            format!(
                "; {} truncated past the {PRIOR_ART_MAX_DOCS_PER_SOURCE} per-source cap, so further precedent may be stated past the searched prefix",
                sources_truncated.join(", ")
            )
        };
        (
            "precedent_found",
            "read_precedent",
            format!(
                "{} archive records matched ({} omitted past the cap); read the closest precedent before implementing, and state in the wave record how this attempt differs or why it repeats{truncated_note}",
                matches.len() + matches_omitted,
                matches_omitted
            ),
        )
    };

    Ok(PriorArtDoc {
        status: status.to_string(),
        query: query.to_string(),
        documents_searched: total,
        sources_searched,
        sources_absent,
        sources_truncated,
        matches,
        matches_omitted,
        next_action: next_action.to_string(),
        next_action_detail,
    })
}

/// Human rendering of one prior-art document.
pub fn render_prior_art_text(doc: &PriorArtDoc) -> String {
    let mut out = String::new();
    out.push_str(&format!(
        "prior-art for {:?}: {} ({} documents searched, sources {}, absent {}, truncated {})\n",
        doc.query,
        doc.status,
        doc.documents_searched,
        doc.sources_searched.join(","),
        doc.sources_absent.join(","),
        doc.sources_truncated.join(",")
    ));
    for m in &doc.matches {
        out.push_str(&format!(
            "- [{}] {} (strength {}, tokens {})\n  {}\n",
            m.source,
            m.title,
            m.strength,
            m.matched_tokens.join(","),
            m.excerpt
        ));
    }
    if doc.matches_omitted > 0 {
        out.push_str(&format!("{} more matches omitted\n", doc.matches_omitted));
    }
    out.push_str(&format!(
        "next_action: {} — {}\n",
        doc.next_action, doc.next_action_detail
    ));
    out
}

/// Archive-as-baseline (ADR-429, wave 344): the archive is
/// the eval baseline, so its fingerprint plus the environment
/// fingerprint decide whether a canary re-run is owed. No
/// drift, no canary; drift states exactly which source moved.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ArchiveBaselineDoc {
    /// `recorded` | `no_drift` | `drift` | `no_baseline`.
    pub status: String,
    pub archive_fingerprint: String,
    pub environment_fingerprint: String,
    /// Per-source hash or `absent`, stated.
    pub sources: std::collections::BTreeMap<String, String>,
    /// Sources whose hash moved since the recorded baseline.
    pub drifted_sources: Vec<String>,
    /// `run_canary` | `none` | `record_baseline`.
    pub next_action: String,
    pub next_action_detail: String,
}

const ARCHIVE_SOURCES: &[(&str, &str)] = &[
    ("experience", "EXPERIENCE.md"),
    ("decisions", "decisions.md"),
    ("changelog", "changelog.md"),
    ("known_bugs", "known_bugs.md"),
    ("incidents", "INCIDENTS.md"),
];

fn archive_sources(root: &Path) -> Result<std::collections::BTreeMap<String, String>, String> {
    // Fingerprinting incidents as absent beside a stated
    // store that cannot bind would record a baseline the
    // archive never stated (ADR-430).
    crate::incident::refuse_misplaced_incident_files(root)?;
    // Fingerprinting a source as absent beside a stated
    // record that cannot bind would record a baseline the
    // archive never stated (ADR-432).
    refuse_misplaced_archive_source_files(root)?;
    // Fingerprinting an incident store or a lesson file
    // that cannot state itself coherently would record
    // it as the eval baseline and then certify no_drift
    // beside the prior-art gate refusing the same store
    // by name (ADR-440), so both coherent loads bind
    // before any source hash is taken.
    crate::incident::load_incidents(root)?;
    ExperienceStore::load_checked(root)?;
    let mut sources = std::collections::BTreeMap::new();
    for (source, name) in ARCHIVE_SOURCES {
        let raw = va_core::router::read_ai_text(root, name, va_core::router::AI_STATE_MAX_BYTES)?;
        sources.insert(
            source.to_string(),
            match raw {
                Some(text) => crate::sync_bundle::sha256_hex(text.as_bytes()),
                None => "absent".to_string(),
            },
        );
    }
    Ok(sources)
}

/// Refuse a stated archive baseline that cannot bind
/// where it sits (ADR-431): a baseline stated at the
/// workspace root, or under an underscore, case-variant,
/// or backup json name inside `.ai/`, in the shapes a
/// cold agent guesses first beside the one hyphenated
/// name in a directory of underscore names. The check
/// judged only `.ai/archive-baseline.json`, so a stated
/// baseline read as no baseline and owed a record, a
/// record beside it claimed success while the stated
/// copy still could not bind, and beside a coherent
/// canonical baseline the canonical read as the whole
/// while the stated copy kept an older fingerprint. The
/// scan covers the two flat shapes only, bounded per
/// directory like the incident scan (ADR-430); a nested
/// document and an unrelated stray state no baseline. A
/// missing directory states nothing, and a `.ai` wearing
/// a plain-file or symlink shape keeps the canonical
/// read refusal that owns it.
fn refuse_misplaced_archive_baseline_files(root: &Path) -> Result<(), String> {
    const BASELINE_DIR_MAX_ENTRIES: usize = 8_192;
    fn cannot_bind(name: &str, in_ai: bool) -> bool {
        if in_ai && name == "archive-baseline.json" {
            return false;
        }
        // On a case-insensitive filesystem a case-variant
        // name inside `.ai/` is the canonical file itself,
        // so it binds instead of refusing a file the
        // canonical read would open.
        if in_ai && cfg!(windows) && name.eq_ignore_ascii_case("archive-baseline.json") {
            return false;
        }
        let lower = name.to_ascii_lowercase();
        ["archive-baseline.json", "archive_baseline.json"]
            .iter()
            .any(|stem| {
                lower == *stem
                    || lower.starts_with(&format!("{stem}."))
                    || lower == format!("{stem}~")
            })
    }
    let mut unknown: Vec<String> = Vec::new();
    for (dir, in_ai) in [(root.to_path_buf(), false), (root.join(".ai"), true)] {
        if in_ai {
            match std::fs::symlink_metadata(&dir) {
                Ok(meta) if meta.is_dir() && !meta.file_type().is_symlink() => {}
                _ => continue,
            }
        }
        let entries = match std::fs::read_dir(&dir) {
            Ok(entries) => entries,
            Err(error) if !in_ai && error.kind() == std::io::ErrorKind::NotFound => {
                continue;
            }
            Err(error) => {
                return Err(format!(
                    "cannot judge stated archive baseline files in {}: {error}; \
                     fix it or move it aside and retry",
                    dir.display()
                ));
            }
        };
        let mut scanned = 0usize;
        for entry in entries {
            scanned += 1;
            if scanned > BASELINE_DIR_MAX_ENTRIES {
                return Err(format!(
                    "{} holds more than {BASELINE_DIR_MAX_ENTRIES} entries; \
                     refusing to judge it as archive baseline state",
                    dir.display()
                ));
            }
            let entry = entry.map_err(|error| {
                format!(
                    "cannot judge stated archive baseline files in {}: {error}; \
                     fix it or move it aside and retry",
                    dir.display()
                )
            })?;
            let name = entry.file_name().to_string_lossy().into_owned();
            if cannot_bind(&name, in_ai) {
                unknown.push(if in_ai { format!(".ai/{name}") } else { name });
            }
        }
    }
    if unknown.is_empty() {
        return Ok(());
    }
    unknown.sort();
    let shown = unknown
        .iter()
        .take(8)
        .map(|name| format!("`{name}`"))
        .collect::<Vec<_>>()
        .join(", ");
    let more = if unknown.len() > 8 {
        format!(" and {} more", unknown.len() - 8)
    } else {
        String::new()
    };
    Err(format!(
        "archive baseline file(s) that cannot bind {shown}{more}; the recorded \
         baseline lives in .ai/archive-baseline.json; move the stated file \
         there, or remove it, nothing was judged or recorded"
    ))
}

/// Refuse a stated archive source that cannot bind where
/// it sits (ADR-432): a decisions, changelog, or known
/// bugs record inside `.ai/` under a case-variant, hyphen,
/// or backup markdown name, or a known-bugs record at the
/// workspace root under either spelling. The archive
/// readers judged only the canonical `.ai/` names, so a
/// stated record read as an absent source: prior-art
/// answered `empty_archive` or `no_precedent` beside the
/// very precedent it exists to find, and the baseline
/// fingerprinted the source as absent and recorded
/// success beside a stated copy that still could not
/// bind. Experience and incidents keep their own guards
/// (ADR-416, ADR-430). Generic root documents
/// (`decisions.md`, `CHANGELOG.md`) state no archive
/// source and stay unjudged (ADR-419); the distinctive
/// known-bugs name binds at the root as it does for the
/// core contract. The scan covers the two flat shapes
/// only, bounded per directory like the baseline scan
/// (ADR-431); a nested document and an unrelated stray
/// state no archive source. A missing directory states
/// nothing, and a `.ai` wearing a plain-file or symlink
/// shape keeps the canonical read refusal that owns it.
fn refuse_misplaced_archive_source_files(root: &Path) -> Result<(), String> {
    const SOURCE_DIR_MAX_ENTRIES: usize = 8_192;
    // Canonical archive source, the spellings a cold agent
    // guesses first, and whether the name is distinctive
    // enough to bind at the workspace root too.
    const SOURCES: &[(&str, &[&str], bool)] = &[
        ("decisions.md", &["decisions.md"], false),
        ("changelog.md", &["changelog.md"], false),
        ("known_bugs.md", &["known_bugs.md", "known-bugs.md"], true),
    ];
    fn cannot_bind(
        name: &str,
        in_ai: bool,
        canonical: &str,
        spellings: &[&str],
        at_root: bool,
    ) -> bool {
        if in_ai && name == canonical {
            return false;
        }
        // On a case-insensitive filesystem a case-variant
        // name inside `.ai/` is the canonical file itself,
        // so it binds instead of refusing a file the
        // canonical read would open.
        if in_ai && cfg!(windows) && name.eq_ignore_ascii_case(canonical) {
            return false;
        }
        if !in_ai && !at_root {
            return false;
        }
        let lower = name.to_ascii_lowercase();
        spellings.iter().any(|stem| {
            lower == *stem || lower.starts_with(&format!("{stem}.")) || lower == format!("{stem}~")
        })
    }
    let mut unknown: Vec<String> = Vec::new();
    for (dir, in_ai) in [(root.to_path_buf(), false), (root.join(".ai"), true)] {
        if in_ai {
            match std::fs::symlink_metadata(&dir) {
                Ok(meta) if meta.is_dir() && !meta.file_type().is_symlink() => {}
                _ => continue,
            }
        }
        let entries = match std::fs::read_dir(&dir) {
            Ok(entries) => entries,
            Err(error) if !in_ai && error.kind() == std::io::ErrorKind::NotFound => {
                continue;
            }
            Err(error) => {
                return Err(format!(
                    "cannot judge stated archive source files in {}: {error}; \
                     fix it or move it aside and retry",
                    dir.display()
                ));
            }
        };
        let mut scanned = 0usize;
        for entry in entries {
            scanned += 1;
            if scanned > SOURCE_DIR_MAX_ENTRIES {
                return Err(format!(
                    "{} holds more than {SOURCE_DIR_MAX_ENTRIES} entries; \
                     refusing to judge it as archive source state",
                    dir.display()
                ));
            }
            let entry = entry.map_err(|error| {
                format!(
                    "cannot judge stated archive source files in {}: {error}; \
                     fix it or move it aside and retry",
                    dir.display()
                )
            })?;
            let name = entry.file_name().to_string_lossy().into_owned();
            if SOURCES.iter().any(|(canonical, spellings, at_root)| {
                cannot_bind(&name, in_ai, canonical, spellings, *at_root)
            }) {
                unknown.push(if in_ai { format!(".ai/{name}") } else { name });
            }
        }
    }
    if unknown.is_empty() {
        return Ok(());
    }
    unknown.sort();
    let shown = unknown
        .iter()
        .take(8)
        .map(|name| format!("`{name}`"))
        .collect::<Vec<_>>()
        .join(", ");
    let more = if unknown.len() > 8 {
        format!(" and {} more", unknown.len() - 8)
    } else {
        String::new()
    };
    Err(format!(
        "archive source file(s) that cannot bind {shown}{more}; the archive \
         lives in .ai/decisions.md, .ai/changelog.md, and \
         .ai/known_bugs.md; move the stated file there, or remove it, \
         nothing was judged or recorded"
    ))
}

fn environment_fingerprint() -> String {
    crate::sync_bundle::sha256_hex(
        format!(
            "os {} arch {} family {}",
            std::env::consts::OS,
            std::env::consts::ARCH,
            std::env::consts::FAMILY
        )
        .as_bytes(),
    )
}

/// Judge the archive against its recorded baseline
/// (ADR-429). `record` writes `.ai/archive-baseline.json`
/// through the bounded `.ai` boundary; without it the check
/// is read-only. A baseline file that cannot be read or
/// parsed refuses by name instead of reading as no baseline.
pub fn archive_baseline(root: &Path, record: bool) -> Result<ArchiveBaselineDoc, String> {
    refuse_misplaced_archive_baseline_files(root)?;
    let sources = archive_sources(root)?;
    let mut material = String::new();
    for (source, hash) in &sources {
        material.push_str(&format!("{source} {hash}\n"));
    }
    let archive_fingerprint = crate::sync_bundle::sha256_hex(material.as_bytes());
    let environment_fingerprint = environment_fingerprint();

    if record {
        let stored = serde_json::json!({
            "archive_fingerprint": archive_fingerprint,
            "environment_fingerprint": environment_fingerprint,
            "sources": sources,
        });
        va_core::router::write_ai_text(
            root,
            "archive-baseline.json",
            &serde_json::to_string_pretty(&stored).unwrap_or_default(),
            va_core::router::AI_STATE_MAX_BYTES,
        )?;
        return Ok(ArchiveBaselineDoc {
            status: "recorded".to_string(),
            archive_fingerprint,
            environment_fingerprint,
            sources,
            drifted_sources: Vec::new(),
            next_action: "none".to_string(),
            next_action_detail:
                "archive baseline recorded; a canary is owed only when a later check states drift"
                    .to_string(),
        });
    }

    let raw = va_core::router::read_ai_text(
        root,
        "archive-baseline.json",
        va_core::router::AI_STATE_MAX_BYTES,
    )?;
    let Some(raw) = raw else {
        return Ok(ArchiveBaselineDoc {
            status: "no_baseline".to_string(),
            archive_fingerprint,
            environment_fingerprint,
            sources,
            drifted_sources: Vec::new(),
            next_action: "record_baseline".to_string(),
            next_action_detail:
                "no archive baseline is recorded, so drift cannot be judged; record one, then a canary is owed only on drift"
                    .to_string(),
        });
    };
    let stored_sources = parse_archive_baseline(&raw)?;
    let mut drifted_sources: Vec<String> = Vec::new();
    for (source, hash) in &sources {
        if stored_sources.sources.get(source) != Some(hash) {
            drifted_sources.push(source.clone());
        }
    }
    let env_drift = stored_sources.environment_fingerprint != environment_fingerprint;
    if env_drift {
        drifted_sources.push("environment".to_string());
    }
    if drifted_sources.is_empty() {
        Ok(ArchiveBaselineDoc {
            status: "no_drift".to_string(),
            archive_fingerprint,
            environment_fingerprint,
            sources,
            drifted_sources,
            next_action: "none".to_string(),
            next_action_detail:
                "archive and environment match the recorded baseline; no canary is owed".to_string(),
        })
    } else {
        Ok(ArchiveBaselineDoc {
            status: "drift".to_string(),
            archive_fingerprint,
            environment_fingerprint,
            sources,
            next_action_detail: format!(
                "drift in {}; run the canary eval against the archive baseline, then record the new baseline",
                drifted_sources.join(", ")
            ),
            drifted_sources,
            next_action: "run_canary".to_string(),
        })
    }
}

/// One coherent recorded baseline, proven whole before
/// any drift is judged (ADR-433).
struct StoredArchiveBaseline {
    environment_fingerprint: String,
    sources: std::collections::BTreeMap<String, String>,
}

/// Parse the recorded baseline fail-closed (ADR-433): the
/// check judged only the sources map it could find, so a
/// baseline whose archive fingerprint did not match its
/// own stated sources, carrying a field or a source no
/// reader binds, missing a source or stating a non-string
/// hash read as absent, or repeating a key last-wins,
/// still certified `no_drift` and owed no canary beside a
/// record that could not state itself. The record now
/// binds whole or refuses by name: exactly the three
/// recorded fields, exactly the five archive sources,
/// each hash `absent` or a sha256 hex digest, both
/// fingerprints sha256 hex digests, and the archive
/// fingerprint the digest of its own stated sources, the
/// same material the record path writes. A coherent
/// baseline from another environment is not incoherent:
/// it states drift, judged by the caller.
fn parse_archive_baseline(raw: &str) -> Result<StoredArchiveBaseline, String> {
    fn refuse(why: String) -> String {
        format!(
            ".ai/archive-baseline.json {why}; refusing instead of judging \
             drift against a baseline that cannot state itself, record a \
             fresh baseline with archive-baseline --record"
        )
    }
    fn is_hash(value: &str) -> bool {
        value.len() == 64
            && value
                .bytes()
                .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
    }
    if va_core::router_client::has_duplicate_keys(raw) {
        return Err(refuse(
            "states a duplicate JSON key; send each field once".to_string(),
        ));
    }
    let stored: serde_json::Value = serde_json::from_str(raw).map_err(|e| {
        format!(
            ".ai/archive-baseline.json is unreadable ({e}); refusing \
             instead of reading it as no baseline"
        )
    })?;
    let Some(object) = stored.as_object() else {
        return Err(refuse("states no baseline object".to_string()));
    };
    for field in object.keys() {
        if !matches!(
            field.as_str(),
            "archive_fingerprint" | "environment_fingerprint" | "sources"
        ) {
            return Err(refuse(format!("states field `{field}` no reader binds")));
        }
    }
    let fingerprint = |field: &str| -> Result<String, String> {
        match object.get(field).and_then(|v| v.as_str()) {
            Some(value) if is_hash(value) => Ok(value.to_string()),
            _ => Err(refuse(format!("states no sha256 hex `{field}`"))),
        }
    };
    let archive_fingerprint = fingerprint("archive_fingerprint")?;
    let environment_fingerprint = fingerprint("environment_fingerprint")?;
    let Some(stated_sources) = object.get("sources").and_then(|v| v.as_object()) else {
        return Err(refuse("states no sources map".to_string()));
    };
    for source in stated_sources.keys() {
        if !ARCHIVE_SOURCES.iter().any(|(name, _)| name == source) {
            return Err(refuse(format!(
                "states source `{source}` the archive does not hold"
            )));
        }
    }
    let mut sources = std::collections::BTreeMap::new();
    for (source, _) in ARCHIVE_SOURCES {
        match stated_sources.get(*source).and_then(|v| v.as_str()) {
            Some(hash) if hash == "absent" || is_hash(hash) => {
                sources.insert(source.to_string(), hash.to_string());
            }
            _ => {
                return Err(refuse(format!(
                    "states no absent-or-sha256 hash for source `{source}`"
                )));
            }
        }
    }
    let mut material = String::new();
    for (source, hash) in &sources {
        material.push_str(&format!("{source} {hash}\n"));
    }
    if crate::sync_bundle::sha256_hex(material.as_bytes()) != archive_fingerprint {
        return Err(refuse(
            "states an `archive_fingerprint` that does not match its own \
             stated sources"
                .to_string(),
        ));
    }
    Ok(StoredArchiveBaseline {
        environment_fingerprint,
        sources,
    })
}

pub fn render_archive_baseline_text(doc: &ArchiveBaselineDoc) -> String {
    let mut out = format!(
        "archive-baseline: {} (archive {}, environment {})\n",
        doc.status,
        &doc.archive_fingerprint[..12.min(doc.archive_fingerprint.len())],
        &doc.environment_fingerprint[..12.min(doc.environment_fingerprint.len())]
    );
    for (source, hash) in &doc.sources {
        out.push_str(&format!("- {source}: {}\n", &hash[..12.min(hash.len())]));
    }
    if !doc.drifted_sources.is_empty() {
        out.push_str(&format!("drifted: {}\n", doc.drifted_sources.join(", ")));
    }
    out.push_str(&format!(
        "next_action: {} — {}\n",
        doc.next_action, doc.next_action_detail
    ));
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn temp_root(tag: &str) -> PathBuf {
        let root = std::env::temp_dir().join(format!("va-prior-art-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(root.join(".ai")).unwrap();
        root
    }

    #[test]
    fn prior_art_finds_precedent_and_states_absent_sources() {
        // ADR-425: a decided idea is found in decisions, an
        // unrelated idea answers no_precedent honestly, and
        // absent sources are stated, never silently skipped.
        let root = temp_root("finds");
        std::fs::write(
            root.join(".ai/decisions.md"),
            "# Decisions\n\n## [ADR-1] Receipted orientation chunks\n- **Decision:** orientation reveals ranked chunks inside a byte budget with a receipt.\n\n## [ADR-2] Offline mock\n- **Decision:** a local mock answers without a Router.\n",
        )
        .unwrap();
        let doc = prior_art(&root, "receipted orientation budget chunks").unwrap();
        assert_eq!(doc.status, "precedent_found", "{doc:?}");
        assert_eq!(doc.next_action, "read_precedent");
        assert_eq!(doc.matches[0].source, "decisions");
        assert!(doc.matches[0].title.contains("ADR-1"), "{doc:?}");
        assert!(doc.sources_absent.contains(&"experience".to_string()));
        assert!(doc.sources_absent.contains(&"incidents".to_string()));

        let doc = prior_art(&root, "quantum telescope scheduling").unwrap();
        assert_eq!(doc.status, "no_precedent", "{doc:?}");
        assert_eq!(doc.next_action, "proceed");
        assert!(doc.matches.is_empty());
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn prior_art_empty_archive_and_bad_queries_are_honest() {
        // ADR-425: an empty archive states empty_archive
        // instead of no_precedent, and empty/stopword-only
        // queries refuse by name.
        let root = temp_root("empty");
        let doc = prior_art(&root, "receipted orientation").unwrap();
        assert_eq!(doc.status, "empty_archive", "{doc:?}");
        assert_eq!(doc.next_action, "seed_archive");
        assert_eq!(doc.documents_searched, 0);

        assert!(prior_art(&root, "  ").unwrap_err().contains("query"));
        assert!(prior_art(&root, "how does it work")
            .unwrap_err()
            .contains("stopwords"));
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn archive_baseline_drift_owes_canary_only_on_drift() {
        // ADR-429: no baseline states record_baseline, a
        // recorded baseline with no change owes no canary,
        // and a moved archive source states drift naming it.
        let root = temp_root("baseline");
        std::fs::write(root.join(".ai/decisions.md"), "# Decisions\n").unwrap();
        let doc = archive_baseline(&root, false).unwrap();
        assert_eq!(doc.status, "no_baseline", "{doc:?}");
        assert_eq!(doc.next_action, "record_baseline");

        let doc = archive_baseline(&root, true).unwrap();
        assert_eq!(doc.status, "recorded", "{doc:?}");
        let doc = archive_baseline(&root, false).unwrap();
        assert_eq!(doc.status, "no_drift", "{doc:?}");
        assert_eq!(doc.next_action, "none");
        assert!(doc.drifted_sources.is_empty());

        std::fs::write(
            root.join(".ai/decisions.md"),
            "# Decisions\n\n## [ADR-1] New\n",
        )
        .unwrap();
        let doc = archive_baseline(&root, false).unwrap();
        assert_eq!(doc.status, "drift", "{doc:?}");
        assert_eq!(doc.next_action, "run_canary");
        assert_eq!(doc.drifted_sources, vec!["decisions".to_string()]);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn misplaced_archive_baseline_refuses_instead_of_no_baseline() {
        // ADR-431: a stated baseline at the root, or under
        // an underscore, case-variant, or backup json name
        // inside `.ai/`, refuses by name on check and on
        // record, beside a coherent canonical baseline and
        // beside none alike, instead of reading as
        // no_baseline or recording beside a stated copy
        // that still cannot bind. The canonical baseline
        // beside a stray still binds.
        let root = temp_root("baseline-misplaced");
        std::fs::write(root.join(".ai/decisions.md"), "# Decisions\n").unwrap();
        assert_eq!(archive_baseline(&root, true).unwrap().status, "recorded");
        for stated in [
            "archive-baseline.json",
            "archive_baseline.json",
            ".ai/archive_baseline.json",
            ".ai/Archive-Baseline.json",
            ".ai/archive-baseline.json.bak",
            ".ai/archive_baseline.json~",
        ] {
            if cfg!(windows) && stated.eq_ignore_ascii_case(".ai/archive-baseline.json") {
                continue;
            }
            let path = root.join(stated);
            std::fs::write(&path, "{}\n").unwrap();
            let err = archive_baseline(&root, false).unwrap_err();
            assert!(err.contains(stated), "{stated}: {err}");
            assert!(err.contains(".ai/archive-baseline.json"), "{stated}: {err}");
            assert!(archive_baseline(&root, true).unwrap_err().contains(stated));
            std::fs::remove_file(&path).unwrap();
            // The canonical baseline survived every refusal.
            assert_eq!(archive_baseline(&root, false).unwrap().status, "no_drift");
        }
        // A folder wearing a misplaced name refuses too.
        std::fs::create_dir(root.join(".ai/archive_baseline.json")).unwrap();
        assert!(archive_baseline(&root, false)
            .unwrap_err()
            .contains(".ai/archive_baseline.json"));
        std::fs::remove_dir(root.join(".ai/archive_baseline.json")).unwrap();
        // An unrelated stray states no baseline.
        std::fs::write(root.join("notes.json"), "{}\n").unwrap();
        std::fs::write(root.join(".ai/archive-baseline.txt"), "hello\n").unwrap();
        assert_eq!(archive_baseline(&root, false).unwrap().status, "no_drift");
        let _ = std::fs::remove_dir_all(&root);

        // Beside no canonical baseline the stated copy is
        // named instead of no_baseline, and record creates
        // no canonical file beside it.
        let root = temp_root("baseline-misplaced-none");
        std::fs::write(root.join(".ai/archive_baseline.json"), "{}\n").unwrap();
        assert!(archive_baseline(&root, false)
            .unwrap_err()
            .contains(".ai/archive_baseline.json"));
        assert!(archive_baseline(&root, true)
            .unwrap_err()
            .contains(".ai/archive_baseline.json"));
        assert!(!root.join(".ai/archive-baseline.json").exists());
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn misplaced_archive_source_refuses_instead_of_empty_archive() {
        // ADR-432: a stated decisions, changelog, or known
        // bugs record inside `.ai/` under a case-variant,
        // hyphen, or backup name, or a known-bugs record at
        // the root, refuses by name on prior-art and on the
        // baseline check and record, beside a coherent
        // canonical archive and beside none alike, instead
        // of reading as an absent source, an empty archive,
        // or an absent fingerprint. A generic root
        // decisions or changelog document states no archive
        // source and stays unjudged, as does an unrelated
        // stray inside `.ai/`.
        let root = temp_root("source-misplaced");
        std::fs::write(root.join(".ai/decisions.md"), "# Decisions\n").unwrap();
        assert_eq!(archive_baseline(&root, true).unwrap().status, "recorded");
        for stated in [
            ".ai/Decisions.md",
            ".ai/decisions.md.bak",
            ".ai/CHANGELOG.md",
            ".ai/changelog.md~",
            ".ai/known-bugs.md",
            ".ai/Known_Bugs.md.bak",
            "known_bugs.md",
            "known-bugs.md",
        ] {
            // On a case-insensitive filesystem a case-variant
            // of any canonical source is that source itself,
            // whether or not the canonical file already
            // exists, so it binds instead of refusing.
            if cfg!(windows)
                && [".ai/decisions.md", ".ai/changelog.md", ".ai/known_bugs.md"]
                    .iter()
                    .any(|canonical| stated.eq_ignore_ascii_case(canonical))
            {
                continue;
            }
            let path = root.join(stated);
            std::fs::write(&path, "## frobnicator widget\n").unwrap();
            let err = prior_art(&root, "frobnicator widget").unwrap_err();
            assert!(err.contains(stated), "{stated}: {err}");
            assert!(archive_baseline(&root, false).unwrap_err().contains(stated));
            assert!(archive_baseline(&root, true).unwrap_err().contains(stated));
            std::fs::remove_file(&path).unwrap();
            assert_eq!(archive_baseline(&root, false).unwrap().status, "no_drift");
        }
        // Generic root documents and unrelated strays bind
        // or stay unjudged as before.
        std::fs::write(root.join("CHANGELOG.md"), "# Changelog\n").unwrap();
        std::fs::write(root.join("decisions.md"), "# Decisions\n").unwrap();
        std::fs::write(root.join(".ai/notes.md"), "hello\n").unwrap();
        assert_eq!(archive_baseline(&root, false).unwrap().status, "no_drift");
        assert!(prior_art(&root, "frobnicator widget").is_ok());
        let _ = std::fs::remove_dir_all(&root);

        // Beside no canonical archive the stated copy is
        // named instead of empty_archive, and record
        // creates no baseline beside it.
        let root = temp_root("source-misplaced-none");
        // A backup name, not a case-variant: on a
        // case-insensitive filesystem `.ai/Decisions.md`
        // beside no canonical archive is the canonical
        // decisions file itself and binds.
        std::fs::write(root.join(".ai/decisions.md.bak"), "## frobnicator\n").unwrap();
        assert!(prior_art(&root, "frobnicator widget")
            .unwrap_err()
            .contains(".ai/decisions.md.bak"));
        assert!(archive_baseline(&root, true)
            .unwrap_err()
            .contains(".ai/decisions.md.bak"));
        assert!(!root.join(".ai/archive-baseline.json").exists());
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn incoherent_archive_baseline_refuses_instead_of_no_drift() {
        // ADR-433: a recorded baseline that cannot state
        // itself coherently refuses by name instead of
        // certifying no_drift: an archive fingerprint that
        // does not match its own stated sources, a field no
        // reader binds, a source no archive states, a
        // missing or non-string source hash read as absent,
        // a repeated key last-wins, and a fingerprint that
        // is not a hash at all. The coherent recorded
        // baseline still binds, and a coherent baseline
        // from another environment still states drift.
        let root = temp_root("baseline-incoherent");
        std::fs::write(root.join(".ai/decisions.md"), "# Decisions\n").unwrap();
        assert_eq!(archive_baseline(&root, true).unwrap().status, "recorded");
        let path = root.join(".ai/archive-baseline.json");
        let coherent = std::fs::read_to_string(&path).unwrap();
        assert_eq!(archive_baseline(&root, false).unwrap().status, "no_drift");

        let stored: serde_json::Value = serde_json::from_str(&coherent).unwrap();
        let mut cases: Vec<(String, String)> = Vec::new();
        let mut tampered = stored.clone();
        tampered["archive_fingerprint"] = serde_json::json!("0".repeat(64));
        cases.push((
            serde_json::to_string_pretty(&tampered).unwrap(),
            "archive_fingerprint".to_string(),
        ));
        let mut tampered = stored.clone();
        tampered["bogus_field"] = serde_json::json!(1);
        cases.push((
            serde_json::to_string_pretty(&tampered).unwrap(),
            "bogus_field".to_string(),
        ));
        let mut tampered = stored.clone();
        tampered["sources"]["bogus_source"] = serde_json::json!("f".repeat(64));
        cases.push((
            serde_json::to_string_pretty(&tampered).unwrap(),
            "bogus_source".to_string(),
        ));
        let mut tampered = stored.clone();
        tampered["sources"]
            .as_object_mut()
            .unwrap()
            .remove("changelog");
        cases.push((
            serde_json::to_string_pretty(&tampered).unwrap(),
            "changelog".to_string(),
        ));
        let mut tampered = stored.clone();
        tampered["sources"]["changelog"] = serde_json::json!(7);
        cases.push((
            serde_json::to_string_pretty(&tampered).unwrap(),
            "changelog".to_string(),
        ));
        let mut tampered = stored.clone();
        tampered["sources"]["decisions"] = serde_json::json!("not-a-hash");
        cases.push((
            serde_json::to_string_pretty(&tampered).unwrap(),
            "decisions".to_string(),
        ));
        let mut tampered = stored.clone();
        tampered["environment_fingerprint"] = serde_json::json!("laptop");
        cases.push((
            serde_json::to_string_pretty(&tampered).unwrap(),
            "environment_fingerprint".to_string(),
        ));
        cases.push((
            coherent.replacen(
                "\"archive_fingerprint\"",
                &format!(
                    "\"archive_fingerprint\": \"{}\", \"archive_fingerprint\"",
                    "0".repeat(64)
                ),
                1,
            ),
            "duplicate".to_string(),
        ));
        for (body, named) in cases {
            std::fs::write(&path, &body).unwrap();
            let err = archive_baseline(&root, false).unwrap_err();
            assert!(err.contains(&named), "{named}: {err}");
            assert!(err.contains(".ai/archive-baseline.json"), "{named}: {err}");
        }
        // The coherent baseline survived every refusal, and
        // a coherent other-environment baseline states
        // drift rather than refusing.
        std::fs::write(&path, &coherent).unwrap();
        assert_eq!(archive_baseline(&root, false).unwrap().status, "no_drift");
        let mut other = stored.clone();
        other["environment_fingerprint"] = serde_json::json!("e".repeat(64));
        std::fs::write(&path, serde_json::to_string_pretty(&other).unwrap()).unwrap();
        let doc = archive_baseline(&root, false).unwrap();
        assert_eq!(doc.status, "drift", "{doc:?}");
        assert_eq!(doc.drifted_sources, vec!["environment".to_string()]);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn incoherent_archive_source_refuses_instead_of_baseline_no_drift() {
        // ADR-440: the baseline fingerprint judged the raw
        // archive bytes alone, so an incident store or a
        // lesson file that cannot state itself coherently
        // recorded as the eval baseline and then certified
        // no_drift, beside the prior-art gate refusing the
        // same store by name. Check and record alike refuse
        // the incoherent source, the recorded baseline
        // survives untouched, and the coherent archive
        // still binds at no_drift.
        let root = temp_root("source-incoherent");
        std::fs::write(root.join(".ai/decisions.md"), "# Decisions\n").unwrap();
        assert_eq!(archive_baseline(&root, true).unwrap().status, "recorded");
        let baseline_path = root.join(".ai/archive-baseline.json");
        let coherent_baseline = std::fs::read_to_string(&baseline_path).unwrap();
        assert_eq!(archive_baseline(&root, false).unwrap().status, "no_drift");

        std::fs::write(
            root.join(".ai/INCIDENTS.md"),
            "# INCIDENTS\n\n### 2026-02-31 - dup-sig\n- **Symptom:** first symptom stated\n- **Symptom:** second symptom wins\n- **Severity:** high\n- **Root cause:** cause stated\n- **Verified fix:** fix stated\n- **Regression guard:** guard stated\n\n### 2026-12-25 - dup-sig\n- **Symptom:** other symptom\n- **Root cause:** cause stated\n- **Verified fix:** fix stated\n- **Regression guard:** guard stated\n",
        )
        .unwrap();
        for record in [false, true] {
            let err = archive_baseline(&root, record).unwrap_err();
            assert!(err.contains(".ai/INCIDENTS.md"), "{err}");
            assert!(err.contains("dup-sig"), "{err}");
        }
        assert_eq!(
            std::fs::read_to_string(&baseline_path).unwrap(),
            coherent_baseline
        );
        std::fs::remove_file(root.join(".ai/INCIDENTS.md")).unwrap();
        assert_eq!(archive_baseline(&root, false).unwrap().status, "no_drift");

        std::fs::write(
            root.join(".ai/EXPERIENCE.md"),
            "# EXPERIENCE\n\n### 2026-02-31 - rust / harness\n- **Signature:** `sig-one`\n- **Candidate:** invariant\n- **Lesson:** first lesson stated\n- **Lesson:** second lesson wins\n- **Rationale:** rationale stated\n",
        )
        .unwrap();
        for record in [false, true] {
            let err = archive_baseline(&root, record).unwrap_err();
            assert!(err.contains(".ai/EXPERIENCE.md"), "{err}");
            assert!(err.contains("incoherent"), "{err}");
        }
        assert_eq!(
            std::fs::read_to_string(&baseline_path).unwrap(),
            coherent_baseline
        );
        std::fs::remove_file(root.join(".ai/EXPERIENCE.md")).unwrap();
        assert_eq!(archive_baseline(&root, false).unwrap().status, "no_drift");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn truncated_archive_source_states_itself_instead_of_no_precedent() {
        // ADR-441: the per-source document cap searched a
        // prefix as the whole, so a precedent stated past
        // the cap answered no_precedent with proceed, the
        // exact false proof the gate exists to prevent.
        // A truncated source now states itself, a
        // no-match prefix never certifies proceed, a
        // matched prefix still states precedent, and an
        // archive exactly at the cap still binds whole.
        let root = temp_root("truncated");
        let mut lines: Vec<String> = (0..PRIOR_ART_MAX_DOCS_PER_SOURCE)
            .map(|i| format!("- filler record {i} about unrelated work"))
            .collect();
        lines.push("- quantum telescope scheduling precedent decided".to_string());
        std::fs::write(root.join(".ai/changelog.md"), lines.join("\n") + "\n").unwrap();

        let doc = prior_art(&root, "quantum telescope scheduling").unwrap();
        assert_eq!(doc.status, "truncated_archive", "{doc:?}");
        assert_eq!(doc.next_action, "search_truncated_sources", "{doc:?}");
        assert_eq!(doc.sources_truncated, vec!["changelog".to_string()]);
        assert_eq!(doc.documents_searched, PRIOR_ART_MAX_DOCS_PER_SOURCE);
        assert!(doc.matches.is_empty(), "{doc:?}");
        assert!(
            doc.next_action_detail.contains("changelog"),
            "{}",
            doc.next_action_detail
        );

        // Precedent inside the searched prefix still binds,
        // with the truncation stated beside it.
        let doc = prior_art(&root, "filler record unrelated").unwrap();
        assert_eq!(doc.status, "precedent_found", "{doc:?}");
        assert_eq!(doc.next_action, "read_precedent", "{doc:?}");
        assert_eq!(doc.sources_truncated, vec!["changelog".to_string()]);
        assert!(
            doc.next_action_detail.contains("truncated"),
            "{}",
            doc.next_action_detail
        );

        // Exactly at the cap the archive binds whole: no
        // truncation, and no match honestly proceeds.
        lines.pop();
        std::fs::write(root.join(".ai/changelog.md"), lines.join("\n") + "\n").unwrap();
        let doc = prior_art(&root, "quantum telescope scheduling").unwrap();
        assert_eq!(doc.status, "no_precedent", "{doc:?}");
        assert_eq!(doc.next_action, "proceed", "{doc:?}");
        assert!(doc.sources_truncated.is_empty(), "{doc:?}");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn prior_art_excerpt_survives_length_changing_lowercase() {
        // ADR-442: the excerpt anchor was searched in a
        // `to_lowercase()` copy and its byte offsets were
        // applied to the original text, the shape ADR-235
        // closed for think tags. A character whose
        // lowercase form changes byte length before the
        // match (dotted capital I U+0130 grows 2 bytes to
        // 3, Kelvin sign U+212A shrinks 3 bytes to 1)
        // shifted the excerpt start into the middle of a
        // character and panicked at exit 101 instead of
        // stating the precedent. The anchor is now a
        // matched segment in the original text, so a stem
        // also never anchors inside a longer word that
        // merely contains it.
        let root = temp_root("excerpt-unicode");
        for filler in ["\u{130}".repeat(91), "\u{212A}".repeat(91)] {
            std::fs::write(
                root.join(".ai/decisions.md"),
                format!(
                    "# Decisions\n\n## [ADR-1] Telescope\n{filler} quantum telescope scheduling precedent decided\n"
                ),
            )
            .unwrap();
            let doc = prior_art(&root, "quantum telescope scheduling").unwrap();
            assert_eq!(doc.status, "precedent_found", "{doc:?}");
            assert!(
                doc.matches[0]
                    .excerpt
                    .contains("quantum telescope scheduling"),
                "{doc:?}"
            );
        }

        // The stem `tax` inside `syntax` is not the match:
        // the excerpt anchors on the taxes record itself,
        // stated far past the excerpt window from syntax.
        std::fs::write(
            root.join(".ai/decisions.md"),
            format!(
                "# Decisions\n\n## [ADR-2] Billing\nsyntax highlighting notes {} taxes and invoices decided\n",
                "filler ".repeat(80)
            ),
        )
        .unwrap();
        let doc = prior_art(&root, "taxes invoices").unwrap();
        assert_eq!(doc.status, "precedent_found", "{doc:?}");
        assert!(
            doc.matches[0].excerpt.contains("taxes and invoices"),
            "{doc:?}"
        );
        assert!(!doc.matches[0].excerpt.contains("syntax"), "{doc:?}");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn prior_art_unreadable_archive_refuses_by_name() {
        // ADR-425: a symlinked decisions file refuses naming
        // it instead of answering as an empty archive.
        let root = temp_root("symlink");
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink("/etc/hostname", root.join(".ai/decisions.md")).unwrap();
            let err = prior_art(&root, "orientation budget").unwrap_err();
            assert!(err.contains("decisions.md"), "{err}");
        }
        let _ = std::fs::remove_dir_all(&root);
    }
}
