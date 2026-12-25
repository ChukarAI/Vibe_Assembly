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
    // ADR-434: the date must be a real calendar day, not
    // merely digit-shaped: 2026-02-31 states no day an
    // incident could have been recorded on.
    let leap = |year: u32| year % 4 == 0 && (year % 100 != 0 || year % 400 == 0);
    let days_in_month = |year: u32, month: u32| match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 if leap(year) => 29,
        2 => 28,
        _ => 0,
    };
    let ok = entry.date.len() == 10
        && date[4] == b'-'
        && date[7] == b'-'
        && matches!(
            (digits(0..4), digits(5..7), digits(8..10)),
            (Some(year), Some(month), Some(day))
                if year >= 1 && day >= 1 && day <= days_in_month(year, month)
        );
    if !ok {
        return Err(format!(
            "incident states date `{}`, not YYYY-MM-DD; refusing",
            entry.date
        ));
    }
    Ok(())
}

/// Parse the recorded store whole or refuse by name
/// (ADR-434): every stated line binds or the store is
/// incoherent. A repeated field never last-wins, a stated
/// line inside an entry that no reader binds (an extra
/// field, a note, a continuation) never drops, a field
/// before any heading never orphans, and a signature
/// states one incident exactly once, case variants
/// included, so the uniqueness the record path promises
/// holds for the store as recorded, not only for the next
/// record. The preamble before the first heading is the
/// store header and prose; it states no incident.
fn parse_incidents(raw: &str) -> Result<Vec<IncidentEntry>, String> {
    const LABELS: [(&str, &str); 4] = [
        ("- **Symptom:** ", "symptom"),
        ("- **Root cause:** ", "root_cause"),
        ("- **Verified fix:** ", "verified_fix"),
        ("- **Regression guard:** ", "regression_guard"),
    ];
    let mut out: Vec<IncidentEntry> = Vec::new();
    let mut current: Option<IncidentEntry> = None;
    let mut seen_fields: Vec<&str> = Vec::new();
    for line in raw.lines() {
        if line.trim().is_empty() {
            continue;
        }
        if let Some(rest) = line.strip_prefix("### ") {
            if let Some(entry) = current.take() {
                out.push(entry);
            }
            seen_fields.clear();
            let Some((date, signature)) = rest.split_once(" - ") else {
                return Err(format!(
                    "incident heading `{line}` states no `YYYY-MM-DD - signature`; refusing"
                ));
            };
            if date.trim() != date || signature.trim() != signature {
                return Err(format!(
                    "incident heading `{line}` states a padded date or signature; refusing"
                ));
            }
            if out
                .iter()
                .any(|entry| entry.signature.eq_ignore_ascii_case(signature))
            {
                return Err(format!(
                    "incident signature `{signature}` is recorded twice; a signature states one incident, so merge or rename the duplicate entry"
                ));
            }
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
        let stated_field = LABELS
            .iter()
            .find_map(|(label, name)| line.strip_prefix(label).map(|value| (*name, value)));
        let Some(entry) = current.as_mut() else {
            if let Some((name, _)) = stated_field {
                return Err(format!(
                    "incident {name} line `{line}` states a field before any incident heading; refusing"
                ));
            }
            continue;
        };
        let Some((name, value)) = stated_field else {
            return Err(format!(
                "incident `{}` states a line no reader binds: `{line}`; state only the four recorded fields, or move the line out of the entry",
                entry.signature
            ));
        };
        if seen_fields.contains(&name) {
            return Err(format!(
                "incident `{}` states {name} twice; refusing instead of letting the second value win",
                entry.signature
            ));
        }
        seen_fields.push(name);
        if value.trim() != value {
            return Err(format!(
                "incident `{}` states a padded {name}; refusing",
                entry.signature
            ));
        }
        let slot = match name {
            "symptom" => &mut entry.symptom,
            "root_cause" => &mut entry.root_cause,
            "verified_fix" => &mut entry.verified_fix,
            _ => &mut entry.regression_guard,
        };
        *slot = value.to_string();
    }
    if let Some(entry) = current.take() {
        out.push(entry);
    }
    Ok(out)
}

/// Refuse a stated incident store that cannot bind where
/// it sits (ADR-430): incidents stated at the workspace
/// root, or under a case-variant, long, or backup markdown
/// name inside `.ai/`, in the shapes a cold agent guesses
/// first beside the uppercase canonical name. Every reader
/// judged only `.ai/INCIDENTS.md`, so those incidents
/// listed as zero, prior-art answered an empty archive,
/// and a record claimed success beside a stated store
/// that still could not bind, even beside a coherent
/// canonical store whose entries then read as the whole.
/// The scan covers the two flat shapes only, bounded per
/// directory like the experience scan (ADR-416); a nested
/// document and an unrelated stray state no incidents. A
/// missing directory states nothing, and a `.ai` wearing
/// a plain-file or symlink shape keeps the canonical read
/// refusal that owns it.
pub(crate) fn refuse_misplaced_incident_files(root: &Path) -> Result<(), String> {
    const INCIDENT_DIR_MAX_ENTRIES: usize = 8_192;
    fn cannot_bind(name: &str, in_ai: bool) -> bool {
        if in_ai && name == "INCIDENTS.md" {
            return false;
        }
        // On a case-insensitive filesystem a case-variant
        // name inside `.ai/` is the canonical file itself,
        // so it binds instead of refusing a file the
        // canonical read would open.
        if in_ai && cfg!(windows) && name.eq_ignore_ascii_case("INCIDENTS.md") {
            return false;
        }
        let lower = name.to_ascii_lowercase();
        lower == "incidents.md"
            || lower == "incidents.markdown"
            || lower.starts_with("incidents.md.")
            || lower.starts_with("incidents.markdown.")
            || lower == "incidents.md~"
            || lower == "incidents.markdown~"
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
                    "cannot judge stated incident files in {}: {error}; \
                     fix it or move it aside and retry",
                    dir.display()
                ));
            }
        };
        let mut scanned = 0usize;
        for entry in entries {
            scanned += 1;
            if scanned > INCIDENT_DIR_MAX_ENTRIES {
                return Err(format!(
                    "{} holds more than {INCIDENT_DIR_MAX_ENTRIES} entries; \
                     refusing to judge it as incident state",
                    dir.display()
                ));
            }
            let entry = entry.map_err(|error| {
                format!(
                    "cannot judge stated incident files in {}: {error}; \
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
        "incident file(s) that cannot bind {shown}{more}; recorded incidents \
         live in .ai/INCIDENTS.md; move the stated file there, or remove \
         it, nothing was loaded or recorded"
    ))
}

/// Load the incident store; absent is empty, unreadable
/// refuses by name (ADR-427), a stated store that cannot
/// bind refuses by name (ADR-430), and a recorded store
/// that cannot state itself coherently refuses by name
/// instead of dropping stated lines (ADR-434).
pub fn load_incidents(root: &Path) -> Result<Vec<IncidentEntry>, String> {
    refuse_misplaced_incident_files(root)?;
    let raw =
        va_core::router::read_ai_text(root, "INCIDENTS.md", va_core::router::AI_STATE_MAX_BYTES)?;
    let Some(raw) = raw else {
        return Ok(Vec::new());
    };
    let entries = parse_incidents(&raw).map_err(|why| format!(".ai/INCIDENTS.md {why}"))?;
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
    if let Some(existing) = entries.iter().find(|existing| {
        existing
            .signature
            .eq_ignore_ascii_case(&entry.signature)
    }) {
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
    fn misplaced_incident_store_refuses_instead_of_empty() {
        // ADR-430: a stated incident store at the root, or
        // under a case-variant, long, or backup markdown
        // name inside `.ai/`, refuses by name on load, list,
        // record, and prior-art, beside a coherent canonical
        // store and beside none alike, instead of reading
        // as zero incidents or an empty archive. The
        // canonical store beside a stray still binds.
        let root = temp_root("misplaced");
        record_incident(&root, entry("canonical-one")).unwrap();
        for stated in [
            "INCIDENTS.md",
            "incidents.md",
            ".ai/incidents.md",
            ".ai/Incidents.md",
            ".ai/incidents.markdown",
            ".ai/INCIDENTS.md.bak",
            ".ai/incidents.md~",
        ] {
            if cfg!(windows) && stated.eq_ignore_ascii_case(".ai/incidents.md") {
                continue;
            }
            let path = root.join(stated);
            std::fs::write(&path, "# INCIDENTS\n").unwrap();
            let err = load_incidents(&root).unwrap_err();
            assert!(err.contains(stated), "{stated}: {err}");
            assert!(err.contains(".ai/INCIDENTS.md"), "{stated}: {err}");
            assert!(list_incidents(&root).unwrap_err().contains(stated));
            assert!(record_incident(&root, entry("second-one"))
                .unwrap_err()
                .contains(stated));
            assert!(
                crate::prior_art::prior_art(&root, "stopwords seeded matching")
                    .unwrap_err()
                    .contains(stated)
            );
            std::fs::remove_file(&path).unwrap();
            // The canonical store survived every refusal.
            assert_eq!(list_incidents(&root).unwrap().total, 1);
        }
        // A folder wearing a misplaced name refuses too.
        if !cfg!(windows) {
            std::fs::create_dir(root.join(".ai/incidents.md")).unwrap();
            assert!(load_incidents(&root)
                .unwrap_err()
                .contains(".ai/incidents.md"));
            std::fs::remove_dir(root.join(".ai/incidents.md")).unwrap();
        }
        // An unrelated stray states no incidents.
        std::fs::write(root.join("notes.md"), "hello\n").unwrap();
        std::fs::write(root.join(".ai/incidents.txt"), "hello\n").unwrap();
        assert_eq!(list_incidents(&root).unwrap().total, 1);
        let _ = std::fs::remove_dir_all(&root);

        // Beside no canonical store the stated copy is named
        // instead of an empty list or an empty archive.
        let root = temp_root("misplaced-none");
        let stated = if cfg!(windows) {
            "incidents.md"
        } else {
            ".ai/incidents.md"
        };
        std::fs::write(root.join(stated), "# INCIDENTS\n").unwrap();
        assert!(list_incidents(&root).unwrap_err().contains(stated));
        assert!(
            crate::prior_art::prior_art(&root, "stopwords seeded matching")
                .unwrap_err()
                .contains(stated)
        );
        assert!(!root.join(".ai/INCIDENTS.md").exists());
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

    #[test]
    fn incoherent_incident_store_refuses_instead_of_dropping_stated_lines() {
        // ADR-434: the recorded store binds whole or refuses
        // by name on load, list, record, and prior-art. A
        // duplicate signature, a repeated field, an unbound
        // stated line inside an entry, an impossible date, a
        // padded field, or a field before any heading must
        // never read as a coherent store with the stated
        // line dropped or last-won, and a record must never
        // rewrite the file dropping it.
        let root = temp_root("incoherent");
        let coherent = "# INCIDENTS\n\n### 2026-12-25 - alpha-bug\n\
            - **Regression guard:** guard alpha\n\
            - **Symptom:** alpha symptom\n\
            - **Root cause:** cause alpha\n\
            - **Verified fix:** fix alpha\n";
        let store = root.join(".ai/INCIDENTS.md");
        std::fs::write(&store, coherent).unwrap();
        assert_eq!(list_incidents(&root).unwrap().total, 1);

        let second = "\n### 2026-12-24 - alpha-bug\n\
            - **Symptom:** beta symptom\n\
            - **Root cause:** cause beta\n\
            - **Verified fix:** fix beta\n\
            - **Regression guard:** guard beta\n";
        let shapes: Vec<(String, &str)> = vec![
            (format!("{coherent}{second}"), "alpha-bug"),
            (
                format!("{coherent}{}", second.replace("alpha-bug", "ALPHA-BUG")),
                "ALPHA-BUG",
            ),
            (
                coherent.replace(
                    "- **Root cause:**",
                    "- **Symptom:** second symptom wins\n- **Root cause:**",
                ),
                "symptom",
            ),
            (
                coherent.replace(
                    "- **Root cause:**",
                    "- **Severity:** high\n- **Root cause:**",
                ),
                "Severity",
            ),
            (
                coherent.replace(
                    "- **Root cause:**",
                    "a stated note no reader binds\n- **Root cause:**",
                ),
                "a stated note",
            ),
            (coherent.replace("2026-12-25", "2026-02-31"), "2026-02-31"),
            (
                coherent.replace("alpha symptom", "alpha symptom "),
                "symptom",
            ),
            (
                format!("- **Symptom:** orphan symptom\n{coherent}"),
                "orphan symptom",
            ),
        ];
        for (raw, needle) in shapes {
            std::fs::write(&store, &raw).unwrap();
            let err = load_incidents(&root).unwrap_err();
            assert!(err.contains(needle), "{needle}: {err}");
            assert!(list_incidents(&root).unwrap_err().contains(needle));
            assert!(record_incident(&root, entry("gamma-bug"))
                .unwrap_err()
                .contains(needle));
            assert!(crate::prior_art::prior_art(&root, "alpha symptom")
                .unwrap_err()
                .contains(needle));
            // Nothing was rewritten or dropped by a refusal.
            assert_eq!(std::fs::read_to_string(&store).unwrap(), raw);
        }

        // The coherent store survived every refusal and a
        // case-variant of its signature cannot record beside
        // it into a store the next load would refuse.
        std::fs::write(&store, coherent).unwrap();
        assert_eq!(list_incidents(&root).unwrap().total, 1);
        assert!(record_incident(&root, entry("ALPHA-BUG"))
            .unwrap_err()
            .contains("already recorded"));
        record_incident(&root, entry("gamma-bug")).unwrap();
        assert_eq!(list_incidents(&root).unwrap().total, 2);
        let _ = std::fs::remove_dir_all(&root);
    }
}
