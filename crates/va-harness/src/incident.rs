//! Incident knowledge base (ADR-427, wave 342): each error or
//! bug recorded once with symptom, root cause, verified fix,
//! and regression guard, searchable through the prior-art
//! gate (ADR-425) so the same bug is never debugged twice.
//! The store is `.ai/INCIDENTS.md`, bounded and fail-closed,
//! beside the experience lessons it complements: experience
//! teaches recovery, incidents name the exact failure. No new
//! dependency; the same bounded `.ai` read/write boundary.

use std::path::Path;

use serde::{Deserialize, Serialize};

/// Incidents kept at most; past the cap recording refuses
/// instead of silently dropping the oldest.
pub const INCIDENT_MAX_ENTRIES: usize = 1_000;
/// Field bound, in bytes, per stated field.
pub const INCIDENT_MAX_FIELD_BYTES: usize = 2_000;

/// Today's date, the experience store's stamp.
pub fn today() -> String {
    crate::experience::today()
}

const INCIDENT_HEADER: &str = "# INCIDENTS\n\nRecorded failures: symptom, root cause, verified fix, and the\nregression guard that keeps each from returning. Newest first.\nSearched by the prior-art gate before implementing or debugging.\n\n";

/// One recorded incident.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct IncidentEntry {
    pub date: String,
    /// Stable short name, unique in the store; recording a
    /// duplicate signature refuses instead of double-recording.
    pub signature: String,
    pub symptom: String,
    pub root_cause: String,
    pub verified_fix: String,
    pub regression_guard: String,
}

impl IncidentEntry {
    pub fn render_markdown(&self) -> String {
        format!(
            "### {} - {}\n- **Symptom:** {}\n- **Root cause:** {}\n- **Verified fix:** {}\n- **Regression guard:** {}\n\n",
            self.date,
            self.signature,
            self.symptom,
            self.root_cause,
            self.verified_fix,
            self.regression_guard
        )
    }
}

/// Shape bounds every incident must satisfy (ADR-427): one
/// line per field, stated exactly, so a field carrying a
/// newline cannot forge a second entry on round-trip, and a
/// blank root cause or guard cannot record a bug nobody
/// actually diagnosed or protected against.
pub fn validate_incident_shape(entry: &IncidentEntry) -> Result<(), String> {
    for (name, value) in [
        ("signature", &entry.signature),
        ("symptom", &entry.symptom),
        ("root_cause", &entry.root_cause),
        ("verified_fix", &entry.verified_fix),
        ("regression_guard", &entry.regression_guard),
    ] {
        if value.trim().is_empty() || value.trim() != value || value.chars().any(|c| c.is_control())
        {
            return Err(format!(
                "incident states a blank, padded, or multi-line {name}; refusing"
            ));
        }
        if value.len() > INCIDENT_MAX_FIELD_BYTES {
            return Err(format!(
                "incident {name} is {} bytes, over the {INCIDENT_MAX_FIELD_BYTES}-byte cap; refusing",
                value.len()
            ));
        }
    }
    if entry.signature.contains(" - ") || entry.signature.starts_with('#') {
        return Err("incident signature states a heading separator; refusing".to_string());
    }
    let date = entry.date.as_bytes();
    let digits = |range: std::ops::Range<usize>| {
        date.get(range)
            .filter(|part| part.iter().all(|b| b.is_ascii_digit()))
            .map(|part| part.iter().fold(0u32, |n, b| n * 10 + u32::from(b - b'0')))
    };
    let ok = matches!(
        (digits(0..4), digits(5..7), digits(8..10)),
        (Some(_), Some(1..=12), Some(1..=31))
    ) && entry.date.len() == 10
        && date[4] == b'-'
        && date[7] == b'-';
    if !ok {
        return Err(format!(
            "incident states date `{}`, not YYYY-MM-DD; refusing",
            entry.date
        ));
    }
    Ok(())
}

fn parse_incidents(raw: &str) -> Vec<IncidentEntry> {
    let mut out = Vec::new();
    let mut current: Option<IncidentEntry> = None;
    for line in raw.lines() {
        if let Some(rest) = line.strip_prefix("### ") {
            if let Some(entry) = current.take() {
                out.push(entry);
            }
            let (date, signature) = match rest.split_once(" - ") {
                Some((date, signature)) => (date.trim(), signature.trim()),
                None => ("", rest.trim()),
            };
            current = Some(IncidentEntry {
                date: date.to_string(),
                signature: signature.to_string(),
                symptom: String::new(),
                root_cause: String::new(),
                verified_fix: String::new(),
                regression_guard: String::new(),
            });
            continue;
        }
        let Some(entry) = current.as_mut() else {
            continue;
        };
        for (label, slot) in [
            ("- **Symptom:** ", &mut entry.symptom),
            ("- **Root cause:** ", &mut entry.root_cause),
            ("- **Verified fix:** ", &mut entry.verified_fix),
            ("- **Regression guard:** ", &mut entry.regression_guard),
        ] {
            if let Some(value) = line.strip_prefix(label) {
                *slot = value.trim().to_string();
            }
        }
    }
    if let Some(entry) = current.take() {
        out.push(entry);
    }
    out
}

/// Load the incident store; absent is empty, unreadable
/// refuses by name (ADR-427).
pub fn load_incidents(root: &Path) -> Result<Vec<IncidentEntry>, String> {
    let raw =
        va_core::router::read_ai_text(root, "INCIDENTS.md", va_core::router::AI_STATE_MAX_BYTES)?;
    let Some(raw) = raw else {
        return Ok(Vec::new());
    };
    let entries = parse_incidents(&raw);
    if entries.len() > INCIDENT_MAX_ENTRIES {
        return Err(format!(
            ".ai/INCIDENTS.md states {} incidents, over the {INCIDENT_MAX_ENTRIES} cap; refusing",
            entries.len()
        ));
    }
    for entry in &entries {
        validate_incident_shape(entry).map_err(|why| format!(".ai/INCIDENTS.md {why}"))?;
    }
    Ok(entries)
}

/// Record one incident, newest first (ADR-427). A duplicate
/// signature refuses naming the recorded entry, so the same
/// bug is stated once and found by the prior-art gate
/// instead of being recorded, or debugged, twice.
pub fn record_incident(root: &Path, entry: IncidentEntry) -> Result<IncidentEntry, String> {
    validate_incident_shape(&entry)?;
    let mut entries = load_incidents(root)?;
    if let Some(existing) = entries
        .iter()
        .find(|existing| existing.signature == entry.signature)
    {
        return Err(format!(
            "incident `{}` is already recorded ({}); read it through prior-art instead of recording or debugging it twice",
            entry.signature, existing.date
        ));
    }
    if entries.len() >= INCIDENT_MAX_ENTRIES {
        return Err(format!(
            "incident store is at the {INCIDENT_MAX_ENTRIES} cap; refusing instead of dropping the oldest"
        ));
    }
    entries.insert(0, entry.clone());
    let mut text = INCIDENT_HEADER.to_string();
    for item in &entries {
        text.push_str(&item.render_markdown());
    }
    va_core::router::write_ai_text(
        root,
        "INCIDENTS.md",
        &text,
        va_core::router::AI_STATE_MAX_BYTES,
    )?;
    Ok(entry)
}

/// The incident document surfaces return (ADR-427).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct IncidentDoc {
    /// `recorded` | `listed`.
    pub status: String,
    pub total: usize,
    pub entries: Vec<IncidentEntry>,
    /// `search_prior_art` | `record_incident`.
    pub next_action: String,
    pub next_action_detail: String,
}

pub fn list_incidents(root: &Path) -> Result<IncidentDoc, String> {
    let entries = load_incidents(root)?;
    let total = entries.len();
    Ok(IncidentDoc {
        status: "listed".to_string(),
        total,
        entries,
        next_action: "search_prior_art".to_string(),
        next_action_detail:
            "search these incidents with prior-art before debugging or implementing; a matching symptom names its verified fix and regression guard"
                .to_string(),
    })
}

pub fn render_incident_text(doc: &IncidentDoc) -> String {
    let mut out = format!("incidents: {} ({} total)\n", doc.status, doc.total);
    for entry in &doc.entries {
        out.push_str(&format!(
            "- {} {}: {} | fix: {} | guard: {}\n",
            entry.date, entry.signature, entry.symptom, entry.verified_fix, entry.regression_guard
        ));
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
        let root = std::env::temp_dir().join(format!("va-incident-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(root.join(".ai")).unwrap();
        root
    }

    fn entry(signature: &str) -> IncidentEntry {
        IncidentEntry {
            date: "2026-12-25".to_string(),
            signature: signature.to_string(),
            symptom: "orient seeded on work symbols".to_string(),
            root_cause: "question stopwords seeded matching".to_string(),
            verified_fix: "stopword filter plus confidence widening".to_string(),
            regression_guard: "matcher fixture corpus test pins precision".to_string(),
        }
    }

    #[test]
    fn incident_record_round_trips_and_duplicate_refuses() {
        // ADR-427: record, list, and prior-art search find
        // the same incident; a duplicate signature refuses
        // instead of double-recording.
        let root = temp_root("roundtrip");
        let recorded = record_incident(&root, entry("orient-stopword-seeding")).unwrap();
        assert_eq!(recorded.signature, "orient-stopword-seeding");
        let doc = list_incidents(&root).unwrap();
        assert_eq!(doc.total, 1);
        assert_eq!(doc.entries[0], recorded);

        let err = record_incident(&root, entry("orient-stopword-seeding")).unwrap_err();
        assert!(err.contains("already recorded"), "{err}");

        let prior = crate::prior_art::prior_art(&root, "stopwords seeded matching").unwrap();
        assert_eq!(prior.status, "precedent_found", "{prior:?}");
        assert_eq!(prior.matches[0].source, "incidents");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn incident_shape_refuses_blank_and_forged_fields() {
        // ADR-427: a blank root cause and a newline-forged
        // field refuse by name; nothing is written.
        let root = temp_root("shape");
        let mut bad = entry("blank-cause");
        bad.root_cause = "  ".to_string();
        assert!(record_incident(&root, bad)
            .unwrap_err()
            .contains("root_cause"));
        let mut forged = entry("forged");
        forged.symptom = "x\n### 2026-01-01 - forged-entry".to_string();
        assert!(record_incident(&root, forged)
            .unwrap_err()
            .contains("symptom"));
        assert_eq!(list_incidents(&root).unwrap().total, 0);
        let _ = std::fs::remove_dir_all(&root);
    }
}
