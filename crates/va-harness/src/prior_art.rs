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
use crate::repomap::{orient_segments, ORIENT_STOPWORDS};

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
    /// `precedent_found` | `no_precedent` | `empty_archive`.
    pub status: String,
    pub query: String,
    /// Archive documents judged, per source stated in basis.
    pub documents_searched: usize,
    pub sources_searched: Vec<String>,
    /// Sources absent from this workspace, stated, never
    /// silently skipped.
    pub sources_absent: Vec<String>,
    pub matches: Vec<PriorArtMatch>,
    pub matches_omitted: usize,
    /// `read_precedent` | `proceed` | `seed_archive`.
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
    let lower = text.to_lowercase();
    let mut at = 0usize;
    for token in tokens {
        if let Some(pos) = lower.find(token.as_str()) {
            at = pos;
            break;
        }
    }
    let start = lower[..at]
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

/// Search the workspace archive for precedent on `query`
/// (ADR-425, wave 340). Fail-closed: an archive file that
/// exists but cannot be read (symlink, special file, over
/// cap) refuses naming the file; a misplaced experience file
/// refuses through the checked experience load. Absent
/// sources are stated in the document.
pub fn prior_art(root: &Path, query: &str) -> Result<PriorArtDoc, String> {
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
        .filter(|token| token.len() >= 4 && !ORIENT_STOPWORDS.contains(&token.as_str()))
        .collect();
    if tokens.is_empty() {
        return Err(
            "`query` (--query) states no searchable token past stopwords; name the idea's own words (the mechanism, surface, or file it touches)"
                .to_string(),
        );
    }

    let mut docs: Vec<ArchiveDoc> = Vec::new();
    let mut sources_searched: Vec<String> = Vec::new();
    let mut sources_absent: Vec<String> = Vec::new();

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
            for line in raw.lines().take(PRIOR_ART_MAX_DOCS_PER_SOURCE) {
                let line = line.trim();
                if line.len() < 8 {
                    continue;
                }
                docs.push(ArchiveDoc {
                    source,
                    file,
                    title: line.chars().take(120).collect(),
                    text: line.to_string(),
                });
            }
        } else {
            for (title, body) in split_sections(&raw)
                .into_iter()
                .take(PRIOR_ART_MAX_DOCS_PER_SOURCE)
            {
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
        let segments = orient_segments(&doc.text);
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
    } else if matches.is_empty() {
        (
            "no_precedent",
            "proceed",
            format!(
                "no record in {total} archive documents matched the query tokens; proceed with the idea, and record the outcome so the next check finds it"
            ),
        )
    } else {
        (
            "precedent_found",
            "read_precedent",
            format!(
                "{} archive records matched ({} omitted past the cap); read the closest precedent before implementing, and state in the wave record how this attempt differs or why it repeats",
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
        "prior-art for {:?}: {} ({} documents searched, sources {}, absent {})\n",
        doc.query,
        doc.status,
        doc.documents_searched,
        doc.sources_searched.join(","),
        doc.sources_absent.join(",")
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
