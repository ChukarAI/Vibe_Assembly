//! Contract-semantics tests for the Rust parser.
//!
//! These mirror `bin/lib/parser.js` exactly. The two implementations
//! must never disagree: the `vibe-assembly` CLI reports state in a terminal while this
//! app reports it on screen, and a divergence would make one of them lie.

use va_core::parser::*;

fn step(n: i64) -> Step {
    Step {
        n,
        text: format!("step {n}"),
        verify_command: None,
        verify_expected: None,
    }
}

const QUIESCENT: &str = r#"
# Active Task Assignment Blueprint

## Wave
- **Name:** Vibe Assembly Desktop Launch
- **Status:** planning_complete

## Status Snapshot
- **current_ticket:** T-401
- **completed_tickets:** T-401
- **remaining_tickets:** none

## Active Ticket
- **id:** none

## Queue
| order | id | title | status | effort | depends_on |
|------:|----|-------|--------|--------|------------|
| 1 | T-401 | Launch Vibe Assembly Desktop in Dev Mode | done | S | none |
"#;

#[test]
fn parses_quiescent_workspace() {
    let p = parse_active_task(QUIESCENT);
    assert_eq!(p.wave_name.as_deref(), Some("Vibe Assembly Desktop Launch"));
    // "none" is a real pointer value, not a missing one.
    assert_eq!(p.active_id.as_deref(), Some("none"));
    assert_eq!(p.queue.len(), 1);
    assert!(!p.has_work());
    assert_eq!(
        validate_contract(&p),
        None,
        "a finished workspace is coherent"
    );
}

#[test]
fn detects_none_with_open_work() {
    let raw = QUIESCENT.replace("| done | S | none |", "| pending | S | none |");
    let p = parse_active_task(&raw);
    let v = validate_contract(&p).expect("must fail closed");
    assert!(v.contains("none") && v.contains("T-401"), "got: {v}");
}

#[test]
fn snapshot_stating_phantom_or_contradicted_tickets_fails_closed() {
    // ADR-501: the Status Snapshot is synchronized state
    // the relay protocol tells a cold agent to resume
    // from, but validate_contract never judged it against
    // the Queue and the Active Ticket pointer: a snapshot
    // stating a current or remaining ticket no Queue row
    // states, a completed ticket whose row is unfinished,
    // or a remaining ticket whose row is done certified
    // as coherent beside the queue that contradicted it.
    let base = r#"
## Status Snapshot
- **current_ticket:** T-500
- **completed_tickets:** T-499
- **remaining_tickets:** T-500, T-501

## Active Ticket
- **id:** T-500

## Queue
| order | id | title | status | effort | depends_on |
|------:|----|-------|--------|--------|------------|
| 1 | T-499 | Done work | done | S | none |
| 2 | T-500 | Current work | in_progress | S | T-499 |
| 3 | T-501 | Next work | pending | S | T-500 |

## Ticket T-500
### Meta
- **status:** in_progress
### Steps
1. Do it.
"#;
    assert_eq!(validate_contract(&parse_active_task(base)), None);
    for (stated, named) in [
        // Phantom current ticket: no Queue row states it.
        (
            base.replace("current_ticket:** T-500", "current_ticket:** T-777"),
            "T-777",
        ),
        // Current ticket is unfinished work the pointer
        // does not state.
        (
            base.replace("current_ticket:** T-500", "current_ticket:** T-501"),
            "T-501",
        ),
        // Completed ticket whose Queue row is unfinished.
        (
            base.replace("completed_tickets:** T-499", "completed_tickets:** T-501"),
            "T-501",
        ),
        // Remaining ticket whose Queue row is done.
        (
            base.replace(
                "remaining_tickets:** T-500, T-501",
                "remaining_tickets:** T-499",
            ),
            "T-499",
        ),
        // Phantom remaining ticket: stated future work no
        // Queue row states.
        (
            base.replace(
                "remaining_tickets:** T-500, T-501",
                "remaining_tickets:** T-777",
            ),
            "T-777",
        ),
    ] {
        let violation = validate_contract(&parse_active_task(&stated))
            .unwrap_or_else(|| panic!("snapshot stating {named} must fail closed"));
        assert!(
            violation.contains("Status Snapshot") && violation.contains(named),
            "violation names the snapshot field and ticket: {violation}"
        );
    }
    // Survivors: a quiescent snapshot naming the last done
    // ticket as current beside a `none` pointer, a
    // historical completed id no Queue row states any
    // more, and prose remaining text state no ticket the
    // queue contradicts.
    assert_eq!(validate_contract(&parse_active_task(QUIESCENT)), None);
    let historical = QUIESCENT
        .replace(
            "completed_tickets:** T-401",
            "completed_tickets:** T-400, T-401",
        )
        .replace(
            "remaining_tickets:** none",
            "remaining_tickets:** none scoped yet - the next ticket is the owner's call",
        );
    assert_eq!(validate_contract(&parse_active_task(&historical)), None);
}

#[test]
fn ticket_section_stating_ticket_no_queue_row_states_fails_closed() {
    // ADR-504: the Queue is the complete ordered work
    // list, but the ticket-section census judged only a
    // section stated twice: a `## Ticket T-99` section
    // stating a ticket no Queue row states certified
    // beside the queue, so status resumed the pointed
    // ticket and both doctors passed a workspace whose
    // stated work list omitted stated work a human reads
    // in full (Meta, allowlist, steps).
    let base = r#"
## Status Snapshot
- **current_ticket:** T-500
- **completed_tickets:** T-499
- **remaining_tickets:** T-500, T-501

## Active Ticket
- **id:** T-500

## Queue
| order | id | title | status | effort | depends_on |
|------:|----|-------|--------|--------|------------|
| 1 | T-499 | Done work | done | S | none |
| 2 | T-500 | Current work | in_progress | S | T-499 |
| 3 | T-501 | Next work | pending | S | T-500 |

## Ticket T-500
### Meta
- **status:** in_progress
### Steps
1. Do it.

## Ticket T-501
### Meta
- **status:** pending
### Steps
1. Do it next.
"#;
    // Survivors: a section for a non-active Queue row is
    // scoped work stated ahead, and a heading stating no
    // ticket id (`## Ticket Schema`, the contract file's
    // own heading shape) states no ticket.
    assert_eq!(validate_contract(&parse_active_task(base)), None);
    let schema = format!("{base}\n## Ticket Schema\nField rules, not a ticket.\n");
    assert_eq!(validate_contract(&parse_active_task(&schema)), None);
    // A fenced example section is content, not stated work.
    let fenced = format!("{base}\n```\n## Ticket T-777\n```\n");
    assert_eq!(validate_contract(&parse_active_task(&fenced)), None);
    // The orphan section fails by name, beside an active
    // queue and beside a quiescent one alike.
    let orphan = format!(
        "{base}\n## Ticket T-99\n### Meta\n- **status:** pending\n### Steps\n1. Phantom work.\n"
    );
    let violation = validate_contract(&parse_active_task(&orphan))
        .expect("orphan ticket section must fail closed");
    assert!(
        violation.contains("T-99") && violation.contains("no Queue row"),
        "violation names the orphan ticket: {violation}"
    );
    let quiescent_orphan = format!(
        "{QUIESCENT}\n## Ticket T-99\n### Meta\n- **status:** pending\n### Steps\n1. Phantom work.\n"
    );
    let violation = validate_contract(&parse_active_task(&quiescent_orphan))
        .expect("orphan ticket section beside a quiescent queue must fail closed");
    assert!(violation.contains("T-99"), "got: {violation}");
    // Restoring the stated work list binds again.
    assert_eq!(validate_contract(&parse_active_task(base)), None);
}

#[test]
fn parses_steps_and_verify_commands() {
    let raw = r#"
## Active Ticket
- **id:** T-500

## Queue
| order | id | title | status | effort | depends_on |
|------:|----|-------|--------|--------|------------|
| 1 | T-500 | Wire the relay | in_progress | S | none |

## Ticket T-500
### Meta
- **status:** in_progress
- **effort:** S
- **depends_on:** none
- **files_allowed:**
   - .ai/active_task.md
   - app/desktop-rust/src/parser.rs
- **files_forbidden:** (default: all other paths)

### context_inline
Some durable context.

### Steps
1. Install dependencies.
   - **Verify:** `bun install` -> expected successful installation.
2. Run the build.
   - **Verify:** `cargo build --release` -> expected a binary.
3. Launch.
   - **Verify:** `cargo run` -> expected a window.

### done_when
- The window opens.

### stop_when
- The build fails.

### relay_notes
- **Step 1 (bun install):** PASS. exited 0 (prior session).
- **Step 2 (cargo build):** FAILED, exit 1.
"#;
    let p = parse_active_task(raw);
    let t = p.active.as_ref().expect("active ticket parsed");
    assert_eq!(t.steps.len(), 3);
    assert_eq!(t.steps[0].verify_command.as_deref(), Some("bun install"));
    assert_eq!(
        t.steps[2].verify_expected.as_deref(),
        Some("expected a window.")
    );
    // files_allowed must not absorb the Steps bullets.
    assert_eq!(t.files_allowed.len(), 2);
    assert_eq!(validate_contract(&p), None);
}

#[test]
fn resume_point_is_first_unverified_step() {
    let steps = vec![step(1), step(2), step(3)];
    let notes = vec!["Step 1: PASS exited 0".to_string()];
    assert_eq!(verified_steps(&steps, &notes), vec![1]);
}

#[test]
fn step_prefix_trap_is_not_a_match() {
    // "Step 12" must never verify step 1.
    let steps = vec![step(1), step(12)];
    let notes = vec!["Step 12 (cargo build): PASS exited 0".to_string()];
    assert_eq!(verified_steps(&steps, &notes), vec![12]);
}

#[test]
fn evidence_must_be_in_the_same_note() {
    // One note says step 1, another says PASS. Neither alone qualifies.
    let steps = vec![step(1)];
    let notes = vec![
        "Working on step 1 now.".to_string(),
        "All good. PASS".to_string(),
    ];
    assert!(verified_steps(&steps, &notes).is_empty());
}

#[test]
fn detects_status_mismatch() {
    let raw = r#"
## Active Ticket
- **id:** T-500

## Queue
| order | id | title | status | effort | depends_on |
|------:|----|-------|--------|--------|------------|
| 1 | T-500 | Mismatch | pending | S | none |

## Ticket T-500
### Meta
- **status:** in_progress
### Steps
1. Do it.
"#;
    let v = validate_contract(&parse_active_task(raw)).expect("must fail closed");
    assert!(v.contains("Status mismatch"), "got: {v}");
}

#[test]
fn detects_unfinished_dependency() {
    let raw = r#"
## Active Ticket
- **id:** T-501

## Queue
| order | id | title | status | effort | depends_on |
|------:|----|-------|--------|--------|------------|
| 1 | T-500 | First | pending | S | none |
| 2 | T-501 | Second | in_progress | S | T-500 |

## Ticket T-501
### Meta
- **status:** in_progress
### Steps
1. Do it.
"#;
    let v = validate_contract(&parse_active_task(raw)).expect("must fail closed");
    assert!(v.contains("T-500") && v.contains("done"), "got: {v}");
}

#[test]
fn detects_duplicate_queue_ids() {
    let raw = r#"
## Active Ticket
- **id:** T-500

## Queue
| order | id | title | status | effort | depends_on |
|------:|----|-------|--------|--------|------------|
| 1 | T-500 | A | pending | S | none |
| 2 | T-500 | B | pending | S | none |
"#;
    let v = validate_contract(&parse_active_task(raw)).expect("must fail closed");
    assert!(v.contains("duplicate"), "got: {v}");
}

#[test]
fn crlf_checkouts_do_not_break_parsing() {
    let crlf = QUIESCENT.replace('\n', "\r\n");
    let p = parse_active_task(&crlf);
    assert_eq!(p.active_id.as_deref(), Some("none"));
    assert_eq!(p.queue[0].status, "done");
    assert_eq!(validate_contract(&p), None);
}

#[test]
fn log_entries_split_on_headings() {
    let bugs = "# Log\n\n## KB-001 - Electron crash\n- **Symptom:** boom\n\n## KB-002 - Second\n- **Symptom:** bang\n";
    let entries = parse_log_entries(bugs);
    assert_eq!(entries.len(), 2);
    assert_eq!(entries[0].id, "KB-001");
    assert!(entries[0].body.contains("boom"));
    assert!(!entries[1].body.contains("boom"), "bodies must not bleed");
}

#[test]
fn bracketed_adr_headings_parse() {
    let adrs = "## [ADR-008] Sanitize env\n- **Date:** 2026-08-25\n";
    let e = parse_log_entries(adrs);
    assert_eq!(e.len(), 1);
    assert_eq!(e[0].id, "ADR-008");
    assert_eq!(e[0].title, "Sanitize env");
}

#[test]
fn state_file_keeps_duplicate_keys() {
    let s = parse_state_file("# T\n- **Date:** one\n- **Date:** two\n- **Blockers:** None.\n");
    assert_eq!(s.get("Date"), Some("one"));
    assert_eq!(s.all("Date"), vec!["one", "two"]);
    assert_eq!(s.get("Blockers"), Some("None."));
}

/// The template writes `None.` with a trailing period. Treating that as a real
/// blocker made the dashboard headline read BLOCKED on a healthy workspace.
#[test]
fn none_with_a_period_is_not_a_blocker() {
    use va_core::state::Workspace;
    let dir = std::env::temp_dir().join(format!("va-blockers-test-{}", std::process::id()));
    let ai = dir.join(".ai");
    std::fs::create_dir_all(&ai).unwrap();
    std::fs::write(
        ai.join("current_state.md"),
        "# Current Operational State\n- **Blockers:** None.\n",
    )
    .unwrap();
    std::fs::write(ai.join("active_task.md"), QUIESCENT).unwrap();
    let ws = Workspace::load(&dir);
    assert_eq!(ws.blockers(), None, "`None.` must not read as a blocker");
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn a_real_blocker_is_reported() {
    use va_core::state::Workspace;
    let dir = std::env::temp_dir().join(format!("va-blockers-real-{}", std::process::id()));
    let ai = dir.join(".ai");
    std::fs::create_dir_all(&ai).unwrap();
    std::fs::write(
        ai.join("current_state.md"),
        "# S\n- **Blockers:** KB-002 unresolved.\n",
    )
    .unwrap();
    std::fs::write(ai.join("active_task.md"), QUIESCENT).unwrap();
    let ws = Workspace::load(&dir);
    assert_eq!(ws.blockers(), Some("KB-002 unresolved."));
    std::fs::remove_dir_all(&dir).ok();
}

/// Namespaced ticket ids (e.g. `VA-RUST-001`) must parse alongside the legacy
/// `T-NNN` form, so a new wave can introduce its own prefix without a parser
/// change. Bare numbers and lowercase junk must still be rejected.
#[test]
fn accepts_namespaced_ticket_ids() {
    let raw = r#"
## Active Ticket
- **id:** VA-RUST-001

## Queue
| order | id | title | status | effort | depends_on |
|------:|----|-------|--------|--------|------------|
| 1 | VA-RUST-001 | Scaffold the harness | pending | S | none |
| 2 | not-a-ticket | lowercase junk | pending | S | none |
| 3 | 42 | bare number | pending | S | none |

## Ticket VA-RUST-001
### Meta
- **status:** pending
- **effort:** S
- **depends_on:** none
- **files_allowed:**
   - crates/va-harness/src/lib.rs

### Steps
1. Create the crate.
"#;
    let p = parse_active_task(raw);
    assert_eq!(p.active_id.as_deref(), Some("VA-RUST-001"));
    // Only the well-formed id is accepted as a queue row.
    assert_eq!(p.queue.len(), 1, "junk ids must be rejected: {:?}", p.queue);
    assert_eq!(p.queue[0].id, "VA-RUST-001");
    // ADR-446: the junk rows state no row, but they are
    // named as a violation instead of dropping in silence
    // under a coherent verdict.
    let v = validate_contract(&p).expect("junk stated rows must fail closed");
    assert!(v.contains("not-a-ticket"), "got: {v}");
}

#[test]
fn legacy_t_prefix_still_parses() {
    let raw = r#"
## Active Ticket
- **id:** T-001

## Queue
| order | id | title | status | effort | depends_on |
|------:|----|-------|--------|--------|------------|
| 1 | T-001 | Legacy ticket | pending | S | none |

## Ticket T-001
### Meta
- **status:** pending
### Steps
1. Do the thing.
"#;
    let p = parse_active_task(raw);
    assert_eq!(p.active_id.as_deref(), Some("T-001"));
    assert_eq!(p.queue.len(), 1);
    assert_eq!(validate_contract(&p), None);
}

#[test]
fn fields_after_prose_lines_still_parse() {
    // A prose or plain-bullet line before the first `- **field:**`
    // line must not abort the field search for the whole section.
    let raw = r#"
## Wave
Some prose about the wave.
- a plain bullet
- **Name:** Prose First

## Status Snapshot
Notes before the fields.
- **current_ticket:** T-500

## Active Ticket
- **id:** T-500

## Queue
| order | id | title | status | effort | depends_on |
|------:|----|-------|--------|--------|------------|
| 1 | T-500 | Prose | pending | S | none |

## Ticket T-500
### Meta
Meta prose line.
- **status:** pending
### Steps
1. Do it.
"#;
    let p = parse_active_task(raw);
    assert_eq!(p.wave_name.as_deref(), Some("Prose First"));
    assert_eq!(p.snapshot.current_ticket.as_deref(), Some("T-500"));
    assert_eq!(
        p.active.as_ref().and_then(|t| t.status.as_deref()),
        Some("pending")
    );
    assert_eq!(validate_contract(&p), None);
}

#[test]
fn ticket_section_heading_must_match_the_whole_id() {
    // `## Ticket T-10` appearing first must not be read as the
    // section for active ticket T-1.
    let raw = r#"
## Active Ticket
- **id:** T-1

## Queue
| order | id | title | status | effort | depends_on |
|------:|----|-------|--------|--------|------------|
| 1 | T-1 | One | pending | S | none |
| 2 | T-10 | Ten | pending | S | none |

## Ticket T-10
### Meta
- **status:** pending
### Steps
1. Ten step.

## Ticket T-1
### Meta
- **status:** pending
### Steps
1. One step.
"#;
    let p = parse_active_task(raw);
    let t = p.active.as_ref().expect("active ticket parsed");
    assert_eq!(t.steps.len(), 1);
    assert_eq!(t.steps[0].text, "One step.");
    assert_eq!(validate_contract(&p), None);
}

#[test]
fn missing_ticket_section_and_meta_status_fail_closed() {
    let no_section = r#"
## Active Ticket
- **id:** T-500

## Queue
| order | id | title | status | effort | depends_on |
|------:|----|-------|--------|--------|------------|
| 1 | T-500 | Ghost | pending | S | none |
"#;
    let v = validate_contract(&parse_active_task(no_section)).expect("must fail closed");
    assert!(v.contains("T-500") && v.contains("section"), "got: {v}");

    let no_meta_status = r#"
## Active Ticket
- **id:** T-500

## Queue
| order | id | title | status | effort | depends_on |
|------:|----|-------|--------|--------|------------|
| 1 | T-500 | Ghost | pending | S | none |

## Ticket T-500
### Meta
- **effort:** S
### Steps
1. Do it.
"#;
    let v = validate_contract(&parse_active_task(no_meta_status)).expect("must fail closed");
    assert!(v.contains("status"), "got: {v}");
}

#[test]
fn unknown_queue_status_and_duplicate_steps_fail_closed() {
    let bad_status = QUIESCENT.replace("| done |", "| Done |");
    let v = validate_contract(&parse_active_task(&bad_status)).expect("must fail closed");
    assert!(v.contains("Done"), "got: {v}");

    let dup_steps = r#"
## Active Ticket
- **id:** T-500

## Queue
| order | id | title | status | effort | depends_on |
|------:|----|-------|--------|--------|------------|
| 1 | T-500 | Dup | pending | S | none |

## Ticket T-500
### Meta
- **status:** pending
### Steps
1. First.
1. Again.
"#;
    let v = validate_contract(&parse_active_task(dup_steps)).expect("must fail closed");
    assert!(v.contains("step 1"), "got: {v}");
}

#[test]
fn negated_or_expected_evidence_never_verifies_a_step() {
    let steps = vec![step(1), step(2), step(3), step(4)];
    let notes = vec![
        "Step 1: did not pass; exit 1".to_string(),
        "Step 2: expected exit 0, got exit 1".to_string(),
        "Step 3: PASS, exit 0".to_string(),
        "Step 4: no pass yet".to_string(),
    ];
    assert_eq!(verified_steps(&steps, &notes), vec![3]);
}

#[test]
fn relay_notes_do_not_absorb_later_subsections() {
    let raw = r#"
## Active Ticket
- **id:** T-500

## Queue
| order | id | title | status | effort | depends_on |
|------:|----|-------|--------|--------|------------|
| 1 | T-500 | Relay | in_progress | S | none |

## Ticket T-500
### Meta
- **status:** in_progress
### Steps
1. Do it.
### relay_notes
- (empty until Code runs)
### appendix
- Step 1: PASS, exit 0 (example only)
"#;
    let p = parse_active_task(raw);
    assert!(p.verified_steps().is_empty(), "appendix forged evidence");
    assert_eq!(p.resume_step(), Some(1));
}

#[test]
fn resume_step_uses_actual_step_numbers() {
    let task = ActiveTask {
        active: Some(Ticket {
            steps: vec![step(5), step(6)],
            relay_notes: vec!["Step 5: PASS, exit 0".to_string()],
            ..Default::default()
        }),
        ..Default::default()
    };
    assert_eq!(task.resume_step(), Some(6));
}

#[test]
fn bom_and_inline_files_allowed_parse() {
    let raw = "\u{feff}## Active Ticket\n- **id:** T-500\n\n## Queue\n| order | id | title | status | effort | depends_on |\n|------:|----|-------|--------|--------|------------|\n| 1 | T-500 | Bom | pending | S | none |\n\n## Ticket T-500\n### Meta\n- **status:** pending\n- **files_allowed:** src/lib.rs\n### Steps\n1. Do it.\n";
    let p = parse_active_task(raw);
    let t = p.active.as_ref().expect("active ticket parsed");
    assert_eq!(t.files_allowed, vec!["src/lib.rs".to_string()]);
    assert_eq!(validate_contract(&p), None);
    let state = parse_state_file("\u{feff}# Title\n- **Blockers:** None.\n");
    assert_eq!(state.title, "Title");
}

#[test]
fn ambiguous_active_task_duplicates_fail_closed() {
    // ADR-262: every singleton section/field of active_task.md
    // used to keep a silent first-wins (or union) reading, so a
    // second statement a human reads at the bottom was dropped:
    // a repeated Active Ticket pointer, id line, Queue, Ticket
    // section, Meta status, files_allowed block (unioned),
    // Steps/relay_notes subsection, Verify line (last-wins),
    // snapshot/wave field, and queue order all parsed coherent.
    let base = r#"
## Wave
- **Name:** W

## Status Snapshot
- **current_ticket:** T-500
- **completed_tickets:** none
- **remaining_tickets:** T-500

## Active Ticket
- **id:** T-500

## Queue
| order | id | title | status | effort | depends_on |
|------:|----|-------|--------|--------|------------|
| 1 | T-500 | Wire | in_progress | S | none |

## Ticket T-500
### Meta
- **status:** in_progress
- **effort:** S
- **files_allowed:** src/lib.rs

### Steps
1. Do it.
   - **Verify:** `cargo test` -> pass

### done_when
- Done.

### relay_notes
- (empty until Code runs)
"#;
    assert_eq!(validate_contract(&parse_active_task(base)), None);
    let cases: Vec<(&str, String)> = vec![
        (
            "second pointer section",
            format!("{base}\n## Active Ticket\n- **id:** none\n"),
        ),
        (
            "second id line",
            base.replace("- **id:** T-500", "- **id:** T-500\n- **id:** none"),
        ),
        (
            "case-variant second id line",
            base.replace("- **id:** T-500", "- **id:** T-500\n- **ID:** none"),
        ),
        (
            "second queue section",
            format!("{base}\n## Queue\n| 2 | T-501 | Other | pending | S | none |\n"),
        ),
        (
            "second ticket section",
            format!("{base}\n## Ticket T-500\n### Meta\n- **status:** done\n"),
        ),
        (
            "second meta status",
            base.replace(
                "- **status:** in_progress",
                "- **status:** in_progress\n- **status:** done",
            ),
        ),
        (
            "second files_allowed union",
            base.replace(
                "- **files_allowed:** src/lib.rs",
                "- **files_allowed:** src/lib.rs\n- **files_allowed:** src/secret.rs",
            ),
        ),
        (
            "second steps subsection",
            base.replace("### done_when", "### Steps\n1. Other.\n\n### done_when"),
        ),
        (
            "second relay_notes subsection",
            format!("{base}\n### relay_notes\n- Step 1: PASS, exit 0\n"),
        ),
        (
            "second verify line",
            base.replace(
                "- **Verify:** `cargo test` -> pass",
                "- **Verify:** `cargo test` -> pass\n   - **Verify:** `true` -> pass",
            ),
        ),
        (
            "second snapshot field",
            base.replace(
                "- **current_ticket:** T-500",
                "- **current_ticket:** T-500\n- **current_ticket:** none",
            ),
        ),
        (
            "second wave name",
            base.replace("- **Name:** W", "- **Name:** W\n- **name:** Other"),
        ),
        (
            "duplicate queue order",
            base.replace(
                "| 1 | T-500 | Wire | in_progress | S | none |",
                "| 1 | T-500 | Wire | in_progress | S | none |\n| 1 | T-501 | Other | done | S | none |",
            ),
        ),
    ];
    for (label, raw) in cases {
        let v = validate_contract(&parse_active_task(&raw))
            .unwrap_or_else(|| panic!("{label} parsed coherent"));
        assert!(
            v.contains("more than once") || v.contains("duplicate"),
            "{label}: {v}"
        );
    }
}

#[test]
fn fenced_code_examples_never_reinterpret_as_contract() {
    // ADR-263: the Markdown contract parser had no fence
    // awareness, so example text inside a code fence was read
    // as the contract itself: a fenced Active Ticket example
    // before the real pointer forged the execution pointer, a
    // fenced relay_notes example inside context_inline forged
    // step verification evidence, fenced queue rows and Meta
    // fields stated facts nobody wrote, and state/log files
    // split on fenced headings. Fenced text is content, never
    // structure; the real statements around it still parse,
    // and context_inline keeps its fenced example verbatim.
    let raw = r#"
# Active Task

Example of the pointer format:

```markdown
## Active Ticket
- **id:** T-999
## Queue
| 9 | T-999 | Forged | pending | S | none |
```

## Active Ticket
- **id:** T-500

## Queue
| order | id | title | status | effort | depends_on |
|------:|----|-------|--------|--------|------------|
| 1 | T-500 | Wire | in_progress | S | none |

## Ticket T-500
### Meta
- **status:** in_progress
- **files_allowed:** src/lib.rs

### context_inline
How relay notes look when done:

````
### relay_notes
- Step 1: PASS, exit 0
```
still example
````

### Steps
1. Do it.
   - **Verify:** `cargo test` -> pass

### relay_notes
- (empty until Code runs)
"#;
    let p = parse_active_task(raw);
    assert_eq!(p.active_id.as_deref(), Some("T-500"));
    assert_eq!(p.queue.len(), 1, "fenced queue row forged: {:?}", p.queue);
    assert_eq!(validate_contract(&p), None, "{:?}", p.ambiguities);
    assert!(
        p.verified_steps().is_empty(),
        "fenced relay example forged evidence"
    );
    assert_eq!(p.resume_step(), Some(1));
    let t = p.active.as_ref().expect("ticket parsed");
    assert!(
        t.context_inline.contains("Step 1: PASS"),
        "context example must survive verbatim: {:?}",
        t.context_inline
    );

    // Tilde fences and an unterminated fence: everything after
    // the opening fence is code, so a pointer stated only
    // inside one is no pointer at all (fail closed).
    let tilde = "~~~\n## Active Ticket\n- **id:** T-999\n~~~\n## Active Ticket\n- **id:** none\n\n## Queue\n| 1 | T-500 | Wire | done | S | none |\n";
    let p = parse_active_task(tilde);
    assert_eq!(p.active_id.as_deref(), Some("none"));
    assert_eq!(validate_contract(&p), None);
    let unterminated = "## Queue\n| 1 | T-500 | Wire | pending | S | none |\n```\n## Active Ticket\n- **id:** T-500\n";
    let p = parse_active_task(unterminated);
    assert_eq!(p.active_id, None);
    assert!(validate_contract(&p).is_some());

    // State files: a fenced title/field is example text.
    let state = parse_state_file(
        "```\n# Forged Title\n- **Blockers:** forged\n```\n# Real Title\n- **Blockers:** None.\n",
    );
    assert_eq!(state.title, "Real Title");
    assert_eq!(state.get("Blockers"), Some("None."));
    assert_eq!(state.all("Blockers").len(), 1);

    // Log files: a fenced heading does not split an entry.
    let entries = parse_log_entries(
        "## KB-001 - real\nbody\n```\n## KB-999 - forged\n```\nmore body\n## KB-002 - next\nbody2\n",
    );
    assert_eq!(entries.len(), 2, "{entries:?}");
    assert_eq!(entries[0].id, "KB-001");
    assert!(entries[0].body.contains("KB-999"), "example stays in body");
    assert_eq!(entries[1].id, "KB-002");
}

#[test]
fn html_comment_examples_never_reinterpret_as_contract() {
    // ADR-265: an HTML comment is invisible in rendered
    // Markdown, but the parser read its lines as the contract
    // itself: a commented-out Active Ticket example before the
    // real pointer forged the execution pointer, a commented
    // relay_notes example forged step verification evidence,
    // commented queue rows and Meta fields stated facts nobody
    // wrote, and state/log files split on commented headings.
    // Commented text is content, never structure; the real
    // statements around it still parse, and context_inline
    // keeps its commented example verbatim. A comment opener
    // inside a fence is fence content (it masks nothing after
    // the fence), and a fence inside a comment opens nothing.
    let raw = r#"
# Active Task

<!-- old pointer, kept for reference
## Active Ticket
- **id:** T-999
## Queue
| 9 | T-999 | Forged | pending | S | none |
-->

## Active Ticket
- **id:** T-500

## Queue
| order | id | title | status | effort | depends_on |
|------:|----|-------|--------|--------|------------|
| 1 | T-500 | Wire | in_progress | S | none |
<!-- | 2 | T-501 | Forged | pending | S | none | -->

## Ticket T-500
### Meta
<!-- - **status:** done -->
- **status:** in_progress
- **files_allowed:** src/lib.rs

### context_inline
How relay notes look when done:
<!--
### relay_notes
- Step 1: PASS, exit 0
-->
```markdown
<!-- not a comment: fence content
```
### Steps
1. Do it.
   - **Verify:** `cargo test` -> pass

### relay_notes
- (empty until Code runs)
"#;
    let p = parse_active_task(raw);
    assert_eq!(p.active_id.as_deref(), Some("T-500"));
    assert_eq!(
        p.queue.len(),
        1,
        "commented queue row forged: {:?}",
        p.queue
    );
    assert_eq!(validate_contract(&p), None, "{:?}", p.ambiguities);
    assert!(
        p.verified_steps().is_empty(),
        "commented relay example forged evidence"
    );
    assert_eq!(p.resume_step(), Some(1));
    let t = p.active.as_ref().expect("ticket parsed");
    assert!(
        t.context_inline.contains("Step 1: PASS"),
        "context example must survive verbatim: {:?}",
        t.context_inline
    );

    // A fence inside a comment opens nothing, and an
    // unterminated comment masks to the end: a pointer stated
    // only inside one is no pointer at all (fail closed).
    let fenced_in_comment = "<!--\n```\n-->\n## Active Ticket\n- **id:** none\n\n## Queue\n| 1 | T-500 | Wire | done | S | none |\n";
    let p = parse_active_task(fenced_in_comment);
    assert_eq!(p.active_id.as_deref(), Some("none"));
    assert_eq!(validate_contract(&p), None);
    let unterminated = "## Queue\n| 1 | T-500 | Wire | pending | S | none |\n<!--\n## Active Ticket\n- **id:** T-500\n";
    let p = parse_active_task(unterminated);
    assert_eq!(p.active_id, None);
    assert!(validate_contract(&p).is_some());

    // State files: a commented title/field is example text.
    let state = parse_state_file(
        "<!--\n# Forged Title\n- **Blockers:** forged\n-->\n# Real Title\n- **Blockers:** None.\n",
    );
    assert_eq!(state.title, "Real Title");
    assert_eq!(state.get("Blockers"), Some("None."));
    assert_eq!(state.all("Blockers").len(), 1);

    // Log files: a commented heading does not split an entry.
    let entries = parse_log_entries(
        "## KB-001 - real\nbody\n<!--\n## KB-999 - forged\n-->\nmore body\n## KB-002 - next\nbody2\n",
    );
    assert_eq!(entries.len(), 2, "{entries:?}");
    assert_eq!(entries[0].id, "KB-001");
    assert!(entries[0].body.contains("KB-999"), "example stays in body");
    assert_eq!(entries[1].id, "KB-002");
}

#[test]
fn indented_code_examples_never_reinterpret_as_contract() {
    // ADR-266: a four-space indented block is code in rendered
    // Markdown, but the parser trimmed every line before
    // reading it, so an indented example was read as the
    // contract itself: an indented id example before the real
    // pointer forged the execution pointer, an indented queue
    // row stated work nobody queued, an indented Meta field
    // shadowed the real status, and an indented relay bullet
    // forged step verification evidence. Indented structure is
    // content, never contract; the load-bearing list shapes
    // still parse (files_allowed paths and a step Verify line
    // indented under their parent), and context_inline keeps
    // its indented example verbatim.
    let raw = "
# Active Task

## Active Ticket
Example pointer:

    - **id:** T-999

- **id:** T-500

## Queue
| order | id | title | status | effort | depends_on |
|------:|----|-------|--------|--------|------------|
| 1 | T-500 | Wire | in_progress | S | none |

    | 2 | T-501 | Forged | pending | S | none |

## Ticket T-500
### Meta
Example status:

    - **status:** done

- **status:** in_progress
- **files_allowed:**
    - src/lib.rs
    - src/main.rs

### context_inline
Indented example stays:

    - Step 1: PASS, exit 0

### Steps
Example step:

    9. Forged step.

1. Do it.
    - **Verify:** `cargo test` -> pass

### relay_notes

    - Step 1: PASS, exit 0

- (empty until Code runs)
";
    let p = parse_active_task(raw);
    assert_eq!(p.active_id.as_deref(), Some("T-500"));
    assert_eq!(p.queue.len(), 1, "indented queue row forged: {:?}", p.queue);
    assert_eq!(validate_contract(&p), None, "{:?}", p.ambiguities);
    assert!(
        p.verified_steps().is_empty(),
        "indented relay example forged evidence"
    );
    assert_eq!(p.resume_step(), Some(1));
    let t = p.active.as_ref().expect("ticket parsed");
    assert_eq!(t.status.as_deref(), Some("in_progress"));
    assert_eq!(t.files_allowed, ["src/lib.rs", "src/main.rs"]);
    assert_eq!(t.steps.len(), 1, "indented step forged: {:?}", t.steps);
    assert_eq!(t.steps[0].verify_command.as_deref(), Some("cargo test"));
    assert!(
        t.context_inline.contains("Step 1: PASS"),
        "context example must survive verbatim: {:?}",
        t.context_inline
    );

    // Tab indentation is the same code block, and a pointer
    // stated only indented is no pointer at all (fail closed).
    let tabbed = "## Queue\n| 1 | T-500 | Wire | pending | S | none |\n\n## Active Ticket\n\n\t- **id:** T-500\n";
    let p = parse_active_task(tabbed);
    assert_eq!(p.active_id, None);
    assert!(validate_contract(&p).is_some());

    // State files: an indented field is example text.
    let state =
        parse_state_file("# Real Title\n\n    - **Blockers:** forged\n\n- **Blockers:** None.\n");
    assert_eq!(state.title, "Real Title");
    assert_eq!(state.get("Blockers"), Some("None."));
    assert_eq!(state.all("Blockers").len(), 1);
}

#[test]
fn html_block_examples_never_reinterpret_as_contract() {
    // A raw HTML block is not Markdown until it ends: lines
    // inside <div>/<details> (no blank line), <pre>/<script>
    // (blank lines included), CDATA, or a processing
    // instruction are example text a human reads as HTML,
    // never contract structure (ADR-267).
    let raw = r#"
## Active Ticket
<details>
- **id:** T-999
</details>

- **id:** T-500

## Queue
| order | id | title | status | effort | depends_on |
|------:|----|-------|--------|--------|------------|
| 1 | T-500 | Wire the relay | in_progress | S | none |
<div>
| 2 | T-501 | Forged | pending | S | none |
</div>

## Ticket T-500
### Meta
<pre>

- **status:** done

</pre>
- **status:** in_progress
- **files_allowed:**
   - src/lib.rs

### context_inline
<div>
- **id:** T-999
</div>

### Steps
1. Do it.
   - **Verify:** `cargo test` -> pass

### relay_notes
<script>
- Step 1: PASS, exit 0

</script>
- (empty until Code runs)
"#;
    let p = parse_active_task(raw);
    assert_eq!(p.active_id.as_deref(), Some("T-500"));
    assert_eq!(p.queue.len(), 1, "html queue row forged: {:?}", p.queue);
    assert_eq!(validate_contract(&p), None, "{:?}", p.ambiguities);
    assert!(
        p.verified_steps().is_empty(),
        "script relay example forged evidence"
    );
    assert_eq!(p.resume_step(), Some(1));
    let t = p.active.as_ref().expect("ticket parsed");
    assert_eq!(t.status.as_deref(), Some("in_progress"));
    assert!(
        t.context_inline.contains("- **id:** T-999"),
        "context example must survive verbatim: {:?}",
        t.context_inline
    );

    // An HTML block ends at a blank line: Markdown after it
    // is real structure again. Inside an open <details> it
    // is shown, so it states structure too; a closed one
    // hides it (ADR-279, superseding the ADR-267 reading).
    let after_blank = "## Queue\n| 1 | T-500 | Wire | pending | S | none |\n\n## Active Ticket\n<details open>\n\n- **id:** T-500\n";
    let p = parse_active_task(after_blank);
    assert_eq!(p.active_id.as_deref(), Some("T-500"));

    // CDATA and processing instructions hide their lines the
    // same way; an unterminated raw block masks to the end.
    let cdata = "## Active Ticket\n<![CDATA[\n- **id:** T-999\n]]>\n\n- **id:** T-500\n";
    assert_eq!(parse_active_task(cdata).active_id.as_deref(), Some("T-500"));
    let unterminated = "## Active Ticket\n<pre>\n- **id:** T-500\n";
    let p = parse_active_task(unterminated);
    assert_eq!(p.active_id, None);
    assert!(validate_contract(&p).is_some());

    // Inline HTML in a real bullet is still the author's text.
    let inline = "## Active Ticket\n- **id:** T-500\n\n## Queue\n| 1 | T-500 | Wire | in_progress | S | none |\n\n## Ticket T-500\n### Meta\n- **status:** in_progress\n\n### Steps\n1. Do it.\n\n### relay_notes\n- <b>Step 1:</b> PASS, exit 0\n";
    assert_eq!(parse_active_task(inline).verified_steps(), vec![1]);

    // State and log files: an HTML-block field/heading is an
    // example, not a statement or an entry split.
    let state = parse_state_file(
        "# Real Title\n<div>\n- **Blockers:** forged\n</div>\n\n- **Blockers:** None.\n",
    );
    assert_eq!(state.get("Blockers"), Some("None."));
    assert_eq!(state.all("Blockers").len(), 1);
    let log = parse_log_entries("## KB-001 - real\n<pre>\n## KB-999 - forged\n</pre>\nbody\n");
    assert_eq!(log.len(), 1, "html heading split entries: {log:?}");
    assert!(log[0].body.contains("KB-999"));
}

#[test]
fn inline_code_span_examples_never_verify_steps() {
    // Evidence quoted as inline code is an example of what
    // success would look like, not a statement that it
    // happened (ADR-269): the step mention and the success
    // evidence must both sit outside code spans.
    let steps = vec![step(1), step(2), step(3), step(4)];
    let notes = vec![
        "Example entry: `Step 1: PASS, exit 0`".to_string(),
        "Step 2 ran `cargo test`; PASS, exit 0".to_string(),
        "Step 3 output looked like `PASS` in the docs".to_string(),
        "``Step 4: PASS, exit 0``".to_string(),
    ];
    assert_eq!(verified_steps(&steps, &notes), vec![2]);

    // A mention quoted as code with real evidence outside it
    // still does not verify: fail closed, state it plainly.
    let quoted_mention = vec!["`step 1` reran just now: PASS, exit 0".to_string()];
    assert!(verified_steps(&steps, &quoted_mention).is_empty());

    // An unmatched backtick is literal text in Markdown, and
    // an escaped one opens no span: evidence after either is
    // the author's plain statement and still verifies.
    let literal = vec!["Step 1: PASS `unclosed, exit 0".to_string()];
    assert_eq!(verified_steps(&steps, &literal), vec![1]);
    let escaped = vec![r"Step 1: \`PASS\` is not quoted here, exit 0".to_string()];
    assert_eq!(verified_steps(&steps, &escaped), vec![1]);

    // End to end: a relay bullet quoting the example entry
    // leaves the resume point on step 1.
    let raw = "## Active Ticket\n- **id:** T-500\n\n## Queue\n| 1 | T-500 | Wire | in_progress | S | none |\n\n## Ticket T-500\n### Meta\n- **status:** in_progress\n\n### Steps\n1. Do it.\n\n### relay_notes\n- Write entries like `Step 1: PASS, exit 0` when done.\n";
    let p = parse_active_task(raw);
    assert!(
        p.verified_steps().is_empty(),
        "quoted example forged evidence"
    );
    assert_eq!(p.resume_step(), Some(1));
}

#[test]
fn heading_forms_end_sections_and_state_duplicates() {
    // A heading the parser does not recognise must not let the
    // section after it bleed into the contract section before
    // it (ADR-270): an H1 appendix after relay_notes is not
    // relay evidence, however the heading is spelled.
    let base = "## Active Ticket\n- **id:** T-500\n\n## Queue\n| 1 | T-500 | Wire | in_progress | S | none |\n\n## Ticket T-500\n### Meta\n- **status:** in_progress\n\n### Steps\n1. Do it.\n\n### relay_notes\n- Working on it.\n";
    for appendix in [
        "\n# Appendix\n- Step 1: PASS, exit 0\n",
        "\n   # Appendix\n- Step 1: PASS, exit 0\n",
        "\n#\tAppendix\n- Step 1: PASS, exit 0\n",
        "\nAppendix\n========\n- Step 1: PASS, exit 0\n",
        "\nAppendix\n--------\n- Step 1: PASS, exit 0\n",
        "\n   ## Appendix\n- Step 1: PASS, exit 0\n",
    ] {
        let p = parse_active_task(&format!("{base}{appendix}"));
        assert!(
            p.verified_steps().is_empty(),
            "appendix forged evidence: {appendix:?}"
        );
        assert_eq!(p.resume_step(), Some(1));
    }

    // The same bleed forged the pointer itself: an id stated
    // only under a following H1/setext appendix is not the
    // Active Ticket pointer.
    for raw in [
        "## Active Ticket\n\n# Appendix\n- **id:** T-999\n",
        "## Active Ticket\n\nAppendix\n========\n- **id:** T-999\n",
        "## Queue\n| 1 | T-500 | Wire | done | S | none |\n\nAppendix\n--------\n| 2 | T-999 | Forged | pending | S | none |\n",
    ] {
        let p = parse_active_task(raw);
        assert_ne!(p.active_id.as_deref(), Some("T-999"), "raw: {raw:?}");
        assert!(
            p.queue.iter().all(|r| r.id != "T-999"),
            "appendix queue row forged: {raw:?}"
        );
    }

    // An indented or tab-separated duplicate heading is a real
    // second statement to a human reader: the ambiguity census
    // must see it, not silently prefer the column-0 copy.
    for dup in [
        "   ## Active Ticket\n- **id:** T-999\n",
        "##\tActive Ticket\n- **id:** T-999\n",
    ] {
        let raw = format!(
            "## Active Ticket\n- **id:** none\n\n## Queue\n| 1 | T-500 | Wire | done | S | none |\n\n{dup}"
        );
        let p = parse_active_task(&raw);
        assert!(
            validate_contract(&p).is_some_and(|v| v.contains("more than once")),
            "duplicate heading form hid: {dup:?} -> {:?}",
            validate_contract(&p)
        );
    }

    // A section stated in setext form is the section, and a
    // setext duplicate is counted like an ATX one.
    let setext = "Active Ticket\n-------------\n- **id:** T-500\n\nQueue\n-----\n| 1 | T-500 | Wire | done | S | none |\n";
    let p = parse_active_task(setext);
    assert_eq!(p.active_id.as_deref(), Some("T-500"));
    assert_eq!(p.queue.len(), 1);
    let dup = format!("{setext}\nActive Ticket\n-------------\n- **id:** T-999\n");
    assert!(
        validate_contract(&parse_active_task(&dup)).is_some_and(|v| v.contains("more than once")),
        "setext duplicate hid"
    );

    // Survivors: a thematic break after a blank line, and a
    // divider under a list item, end nothing; real evidence
    // after either still verifies. A deeper heading inside
    // relay_notes is still relay_notes.
    for raw in [
        format!("{base}\n---\n\n- Step 1: PASS, exit 0\n"),
        format!("{base}---\n- Step 1: PASS, exit 0\n"),
        format!("{base}\n#### Detail\n- Step 1: PASS, exit 0\n"),
    ] {
        assert_eq!(
            parse_active_task(&raw).verified_steps(),
            vec![1],
            "real evidence lost: {raw:?}"
        );
    }

    // State/log files read the same heading forms: an indented
    // title is the title, an indented entry heading splits.
    let state = parse_state_file("   # Real Title\n- **Blockers:** None.\n");
    assert_eq!(state.title, "Real Title");
    let log = parse_log_entries("## KB-001 - real\nbody\n   ## KB-002 - next\nmore\n");
    assert_eq!(log.len(), 2, "indented heading hid: {log:?}");
    assert_eq!(log[1].id, "KB-002");
}

#[test]
fn struck_through_evidence_never_verifies_steps() {
    // Struck-through text is retracted, not stated (ADR-271):
    // a relay note crossing out its own pass claim must not
    // move the resume point past the step.
    let steps = vec![step(1), step(2), step(3), step(4), step(5), step(6)];
    let notes = vec![
        "~~Step 1: PASS, exit 0~~".to_string(),
        "Step 2: ~~PASS, exit 0~~".to_string(),
        "~Step 3: PASS, exit 0~".to_string(),
        "<del>Step 4: PASS, exit 0</del>".to_string(),
        "<s>Step 5: PASS</s>, exit 0 was the old claim".to_string(),
        "Step 6 ran the suite; PASS, exit 0".to_string(),
    ];
    assert_eq!(verified_steps(&steps, &notes), vec![6]);

    // An unclosed deletion strikes to the end of the note,
    // fail-closed; a struck mention with real evidence
    // outside it does not verify until stated plainly.
    let unclosed = vec!["<del>Step 1: PASS, exit 0".to_string()];
    assert!(verified_steps(&steps, &unclosed).is_empty());
    let struck_mention = vec!["~~Step 1~~ reran just now: PASS, exit 0".to_string()];
    assert!(verified_steps(&steps, &struck_mention).is_empty());

    // Survivors: an unmatched or escaped tilde is literal
    // text as rendered, spaces inside the delimiters make
    // no strikethrough, and a struck command with plain
    // evidence outside still verifies.
    let literal = vec!["Step 1 took ~5s: PASS, exit 0".to_string()];
    assert_eq!(verified_steps(&steps, &literal), vec![1]);
    let escaped = vec![r"Step 1: \~~PASS\~~ is not struck here, exit 0".to_string()];
    assert_eq!(verified_steps(&steps, &escaped), vec![1]);
    let spaced = vec!["Step 1: ~~ PASS ~~ exit 0".to_string()];
    assert_eq!(verified_steps(&steps, &spaced), vec![1]);
    let struck_command = vec!["Step 1 ran ~~cargo test~~ the suite; PASS, exit 0".to_string()];
    assert_eq!(verified_steps(&steps, &struck_command), vec![1]);

    // End to end: a relay bullet retracting its pass claim
    // leaves the resume point on step 1.
    let raw = "## Active Ticket\n- **id:** T-500\n\n## Queue\n| 1 | T-500 | Wire | in_progress | S | none |\n\n## Ticket T-500\n### Meta\n- **status:** in_progress\n\n### Steps\n1. Do it.\n\n### relay_notes\n- ~~Step 1: PASS, exit 0~~ (that was the old run)\n";
    let p = parse_active_task(raw);
    assert!(
        p.verified_steps().is_empty(),
        "retracted evidence forged verification"
    );
    assert_eq!(p.resume_step(), Some(1));
}

#[test]
fn markup_internals_never_verify_steps() {
    // Markup internals are not stated text (ADR-273): a link
    // destination/title, a reference label, an HTML attribute,
    // or a comment is invisible on the rendered page, so
    // evidence hiding there must not move the resume point.
    let steps = vec![step(1), step(2), step(3), step(4), step(5), step(6)];
    let notes = vec![
        "[Step 1](https://example.com/pass)".to_string(),
        "[Step 2](/run \"PASS, exit 0\")".to_string(),
        "[Step 3][pass]".to_string(),
        "![Step 4](pass.png)".to_string(),
        "<span title=\"PASS, exit 0\">Step 5</span>".to_string(),
        "Step 6 ran the suite; PASS, exit 0".to_string(),
    ];
    assert_eq!(verified_steps(&steps, &notes), vec![6]);

    // The mention can hide in markup too, with real evidence
    // outside it; a comment and a reference definition state
    // nothing at all.
    let hidden_mention = vec!["[ran](/x \"Step 1\") PASS, exit 0".to_string()];
    assert!(verified_steps(&steps, &hidden_mention).is_empty());
    let comment = vec!["<!-- Step 1: PASS, exit 0 -->".to_string()];
    assert!(verified_steps(&steps, &comment).is_empty());
    let ref_def = vec!["[Step 1]: /pass \"exit 0\"".to_string()];
    assert!(verified_steps(&steps, &ref_def).is_empty());
    let href = vec!["<a href=\"/pass\">Step 1</a>".to_string()];
    assert!(verified_steps(&steps, &href).is_empty());

    // Survivors: link text and HTML inner text are the
    // rendered statement, an autolink shows its URL, and an
    // escaped bracket is literal text as rendered.
    let link_text = vec!["[Step 1: PASS, exit 0](/run)".to_string()];
    assert_eq!(verified_steps(&steps, &link_text), vec![1]);
    let inner = vec!["<b>Step 1: PASS</b>, exit 0".to_string()];
    assert_eq!(verified_steps(&steps, &inner), vec![1]);
    let autolink = vec!["Step 1 see <https://example.com/pass>".to_string()];
    assert_eq!(verified_steps(&steps, &autolink), vec![1]);
    let escaped = vec![r"\[Step 1: PASS, exit 0\]".to_string()];
    assert_eq!(verified_steps(&steps, &escaped), vec![1]);

    // End to end: a relay bullet whose only evidence is a
    // link destination leaves the resume point on step 1.
    let raw = "## Active Ticket\n- **id:** T-500\n\n## Queue\n| 1 | T-500 | Wire | in_progress | S | none |\n\n## Ticket T-500\n### Meta\n- **status:** in_progress\n\n### Steps\n1. Do it.\n\n### relay_notes\n- [Step 1](/run \"PASS, exit 0\")\n";
    let p = parse_active_task(raw);
    assert!(
        p.verified_steps().is_empty(),
        "link-title evidence forged verification"
    );
    assert_eq!(p.resume_step(), Some(1));
}

#[test]
fn escaped_pipe_queue_title_never_shifts_cells() {
    // An escaped pipe is title text, not a cell boundary
    // (ADR-274): the rendered row below states status `done`,
    // so the pointer at it must refuse, however the title's
    // escaped fragments line up with the status vocabulary.
    let raw = "## Active Ticket\n- **id:** T-500\n\n## Queue\n| order | id | title | status | effort | depends_on |\n|------:|----|-------|--------|--------|------------|\n| 1 | T-500 | Wire \\| pending \\| S \\| none \\| x | done | S | none |\n\n## Ticket T-500\n### Meta\n- **status:** pending\n\n### Steps\n1. Do it.\n";
    let p = parse_active_task(raw);
    assert_eq!(p.queue.len(), 1);
    assert_eq!(p.queue[0].title, "Wire | pending | S | none | x");
    assert_eq!(p.queue[0].status, "done");
    assert!(
        validate_contract(&p).is_some(),
        "escaped-pipe title forged a pending status"
    );

    // The depends_on cell is read where the header puts it:
    // an escaped fragment cannot state `none` over a real
    // dependency that is not done.
    let raw = "## Active Ticket\n- **id:** T-500\n\n## Queue\n| 1 | T-499 | Base | pending | S | none |\n| 2 | T-500 | Wire \\| in_progress \\| S \\| none \\| x | in_progress | S | T-499 |\n\n## Ticket T-500\n### Meta\n- **status:** in_progress\n\n### Steps\n1. Do it.\n";
    let p = parse_active_task(raw);
    assert_eq!(p.queue[1].depends_on, "T-499");
    assert!(
        validate_contract(&p).is_some_and(|v| v.contains("depends_on T-499")),
        "escaped-pipe title hid the dependency"
    );

    // Survivors: a plain escaped pipe in a title parses as
    // rendered and a coherent row still validates; a row with
    // an extra unescaped cell is malformed and states no row,
    // fail-closed, instead of dropping the surplus cell.
    let raw = "## Active Ticket\n- **id:** T-500\n\n## Queue\n| 1 | T-500 | Wire a \\| b | pending | S | none |\n\n## Ticket T-500\n### Meta\n- **status:** pending\n\n### Steps\n1. Do it.\n";
    let p = parse_active_task(raw);
    assert_eq!(p.queue[0].title, "Wire a | b");
    assert_eq!(validate_contract(&p), None);
    let raw = "## Active Ticket\n- **id:** T-500\n\n## Queue\n| 1 | T-500 | Wire | extra | pending | S | none |\n\n## Ticket T-500\n### Meta\n- **status:** pending\n\n### Steps\n1. Do it.\n";
    let p = parse_active_task(raw);
    assert!(p.queue.is_empty(), "surplus cell silently dropped");
    assert!(validate_contract(&p).is_some());
}

#[test]
fn hidden_html_evidence_never_verifies_steps() {
    // Hidden HTML is not stated text (ADR-275): markup
    // internals blanked the tag (ADR-273) but kept its inner
    // text, so evidence inside a hidden element, a
    // display:none span, or a script/style/template body
    // verified a step no reader ever sees.
    let steps = vec![step(1), step(2), step(3), step(4), step(5), step(6)];
    let notes = vec![
        "<span hidden>Step 1: PASS, exit 0</span>".to_string(),
        "<span style=\"display:none\">Step 2: PASS, exit 0</span>".to_string(),
        "<span style='visibility: hidden !important'>Step 3: PASS</span>".to_string(),
        "<script>Step 4: PASS, exit 0</script>".to_string(),
        "<template>Step 5: PASS, exit 0</template>".to_string(),
        "Step 6 ran the suite; PASS, exit 0".to_string(),
    ];
    assert_eq!(verified_steps(&steps, &notes), vec![6]);

    // Nested same-name elements, a style body, a hidden
    // mention with real evidence outside, and an unclosed
    // hidden element (blanked to the end, fail-closed).
    let nested = vec!["<span hidden><span>Step 1: PASS</span> exit 0</span>".to_string()];
    assert!(verified_steps(&steps, &nested).is_empty());
    let style = vec!["<style>Step 1: PASS, exit 0</style>".to_string()];
    assert!(verified_steps(&steps, &style).is_empty());
    let hidden_mention = vec!["<span hidden>Step 1</span> reran: PASS, exit 0".to_string()];
    assert!(verified_steps(&steps, &hidden_mention).is_empty());
    let unclosed = vec!["<span hidden>Step 1: PASS, exit 0".to_string()];
    assert!(verified_steps(&steps, &unclosed).is_empty());

    // Survivors: the word hidden in an attribute value or a
    // data attribute hides nothing, aria-hidden text is
    // still shown to a reader, a visible style stays, and
    // plain inner text verifies as rendered.
    let title = vec!["<span title=\"hidden\">Step 1: PASS</span>, exit 0".to_string()];
    assert_eq!(verified_steps(&steps, &title), vec![1]);
    let data = vec!["<span data-hidden=\"1\">Step 1: PASS</span>, exit 0".to_string()];
    assert_eq!(verified_steps(&steps, &data), vec![1]);
    let aria = vec!["<span aria-hidden=\"true\">Step 1: PASS</span>, exit 0".to_string()];
    assert_eq!(verified_steps(&steps, &aria), vec![1]);
    let visible = vec!["<span style=\"display:block\">Step 1: PASS</span>, exit 0".to_string()];
    assert_eq!(verified_steps(&steps, &visible), vec![1]);
    let after = vec!["<span hidden>old claim</span> Step 1 reran: PASS, exit 0".to_string()];
    assert_eq!(verified_steps(&steps, &after), vec![1]);

    // End to end: a relay bullet whose only evidence is
    // hidden leaves the resume point on step 1.
    let raw = "## Active Ticket\n- **id:** T-500\n\n## Queue\n| 1 | T-500 | Wire | in_progress | S | none |\n\n## Ticket T-500\n### Meta\n- **status:** in_progress\n\n### Steps\n1. Do it.\n\n### relay_notes\n- <span hidden>Step 1: PASS, exit 0</span>\n";
    let p = parse_active_task(raw);
    assert!(
        p.verified_steps().is_empty(),
        "hidden evidence forged verification"
    );
    assert_eq!(p.resume_step(), Some(1));
}

#[test]
fn queue_header_order_never_reinterprets_cells() {
    // The Queue header states which column is which
    // (ADR-276): rows were read positionally, so a table
    // whose header puts depends_on and status in other
    // columns was read as the opposite of what it renders.
    let raw = "## Active Ticket\n- **id:** T-500\n\n## Queue\n| order | id | title | depends_on | effort | status |\n|------:|----|-------|------------|--------|--------|\n| 1 | T-499 | Base | none | S | pending |\n| 2 | T-500 | Wire | T-499 | S | in_progress |\n\n## Ticket T-500\n### Meta\n- **status:** in_progress\n\n### Steps\n1. Do it.\n";
    let p = parse_active_task(raw);
    assert_eq!(p.queue.len(), 2);
    assert_eq!(p.queue[1].status, "in_progress");
    assert_eq!(p.queue[1].depends_on, "T-499");
    assert!(
        validate_contract(&p).is_some_and(|v| v.contains("depends_on T-499")),
        "reordered header hid the dependency"
    );

    // A reordered header can also state done where the
    // positional read forged pending work.
    let raw = "## Active Ticket\n- **id:** T-500\n\n## Queue\n| status | effort | depends_on | title | id | order |\n|--------|--------|------------|-------|----|------:|\n| done | S | none | Wire | T-500 | 1 |\n\n## Ticket T-500\n### Meta\n- **status:** pending\n\n### Steps\n1. Do it.\n";
    let p = parse_active_task(raw);
    assert_eq!(p.queue[0].status, "done");
    assert_eq!(p.queue[0].id, "T-500");
    assert!(validate_contract(&p).is_some());

    // A malformed header states no rows, fail-closed: a
    // duplicated status column, a missing column, an
    // unknown extra column, and a delimiter row that does
    // not match the header all refuse the table instead of
    // guessing which cell the author meant.
    for header in [
        "| order | id | title | status | effort | status |\n|------:|----|-------|--------|--------|--------|",
        "| order | id | title | status | depends_on |\n|------:|----|-------|--------|------------|",
        "| order | id | title | status | effort | depends_on | owner |\n|------:|----|-------|--------|--------|------------|-------|",
        "| order | id | title | status | effort | depends_on |\n|------:|----|-------|--------|--------|",
    ] {
        let raw = format!(
            "## Active Ticket\n- **id:** T-500\n\n## Queue\n{header}\n| 1 | T-500 | Wire | pending | S | none |\n\n## Ticket T-500\n### Meta\n- **status:** pending\n\n### Steps\n1. Do it.\n"
        );
        let p = parse_active_task(&raw);
        assert!(p.queue.is_empty(), "malformed header stated rows: {header}");
        assert!(validate_contract(&p).is_some());
    }

    // Survivors: a formatted canonical header (case, bold,
    // code span, alignment colons) parses as rendered, a
    // headerless legacy row still parses positionally, and
    // a second table's header remaps its own rows.
    let raw = "## Active Ticket\n- **id:** T-500\n\n## Queue\n| **Order** | `id` | Title | STATUS | effort | depends_on |\n|:------:|----|-------|--------|--------|------------|\n| 1 | T-500 | Wire | pending | S | none |\n\n## Ticket T-500\n### Meta\n- **status:** pending\n\n### Steps\n1. Do it.\n";
    let p = parse_active_task(raw);
    assert_eq!(p.queue[0].status, "pending");
    assert_eq!(validate_contract(&p), None);
    let raw = "## Active Ticket\n- **id:** T-500\n\n## Queue\n| 1 | T-500 | Wire | pending | S | none |\n\n## Ticket T-500\n### Meta\n- **status:** pending\n\n### Steps\n1. Do it.\n";
    let p = parse_active_task(raw);
    assert_eq!(p.queue[0].status, "pending");
    assert_eq!(validate_contract(&p), None);
    let raw = "## Active Ticket\n- **id:** T-500\n\n## Queue\n| order | id | title | depends_on | effort | status |\n|------:|----|-------|------------|--------|--------|\n| 1 | T-499 | Base | none | S | done |\n\n| order | id | title | status | effort | depends_on |\n|------:|----|-------|--------|--------|------------|\n| 2 | T-500 | Wire | pending | S | T-499 |\n\n## Ticket T-500\n### Meta\n- **status:** pending\n\n### Steps\n1. Do it.\n";
    let p = parse_active_task(raw);
    assert_eq!(p.queue.len(), 2);
    assert_eq!(p.queue[0].status, "done");
    assert_eq!(p.queue[1].depends_on, "T-499");
    assert_eq!(validate_contract(&p), None);
}

#[test]
fn list_marker_forms_never_reinterpret_contract_items() {
    // List markers are dressing, not meaning (ADR-278):
    // Markdown renders `1)` as the same ordered item as
    // `1.`, and `*`/`+` as the same bullet as `-`. Reading
    // only the canonical spellings made a whole Steps list
    // vanish (zero steps, no resume point, contract clean)
    // and dropped relay evidence and stop conditions a
    // human reads as stated.
    let raw = "## Active Ticket\n+ **id:** T-500\n\n## Queue\n| 1 | T-500 | Wire | in_progress | S | none |\n\n## Ticket T-500\n### Meta\n* **status:** in_progress\n+ **files_allowed:**\n  * src/lib.rs\n  + src/main.rs\n\n### Steps\n1) First.\n  * **Verify:** `cargo test` -> exit 0\n2) Second.\n\n### done_when\n* Suite green\n\n### stop_when\n+ Router unreachable\n\n### relay_notes\n* Step 1: PASS, exit 0\n";
    let p = parse_active_task(raw);
    assert_eq!(p.active_id.as_deref(), Some("T-500"));
    assert_eq!(validate_contract(&p), None);
    let ticket = p.active.as_ref().expect("ticket");
    assert_eq!(ticket.status.as_deref(), Some("in_progress"));
    assert_eq!(ticket.files_allowed, vec!["src/lib.rs", "src/main.rs"]);
    assert_eq!(ticket.steps.len(), 2);
    assert_eq!(
        ticket.steps[0].verify_command.as_deref(),
        Some("cargo test")
    );
    assert_eq!(ticket.done_when, vec!["Suite green"]);
    assert_eq!(ticket.stop_when, vec!["Router unreachable"]);
    assert_eq!(p.verified_steps(), vec![1]);
    assert_eq!(p.resume_step(), Some(2));

    // Mixed spellings state the same items, so duplicates
    // across spellings are still duplicates: step `1.` and
    // step `1)` collide, and a second Verify under another
    // bullet marker is ambiguous, never last-wins.
    let raw = "## Active Ticket\n- **id:** T-500\n\n## Queue\n| 1 | T-500 | Wire | pending | S | none |\n\n## Ticket T-500\n### Meta\n- **status:** pending\n\n### Steps\n1. First.\n1) Again.\n";
    let p = parse_active_task(raw);
    assert!(
        validate_contract(&p).is_some_and(|v| v.contains("step 1")),
        "paren step hid the duplicate: {:?}",
        validate_contract(&p)
    );
    let raw = "## Active Ticket\n- **id:** T-500\n\n## Queue\n| 1 | T-500 | Wire | pending | S | none |\n\n## Ticket T-500\n### Meta\n- **status:** pending\n\n### Steps\n1. First.\n  - **Verify:** `cargo test` -> exit 0\n  * **Verify:** `true` -> exit 0\n";
    let p = parse_active_task(raw);
    assert!(
        validate_contract(&p).is_some_and(|v| v.contains("Verify")),
        "star Verify hid the duplicate: {:?}",
        validate_contract(&p)
    );

    // A state file states its fields under any bullet
    // marker, as rendered.
    let state = parse_state_file("# State\n* **Active Milestone:** launch\n+ **Owner:** ops\n");
    assert_eq!(state.get("Active Milestone"), Some("launch"));
    assert_eq!(state.get("Owner"), Some("ops"));

    // Survivors: emphasis and arithmetic are not list
    // items. `*not a bullet*` states no relay note, and a
    // decimal or a signed number states no step.
    let raw = "## Active Ticket\n- **id:** T-500\n\n## Queue\n| 1 | T-500 | Wire | in_progress | S | none |\n\n## Ticket T-500\n### Meta\n- **status:** in_progress\n\n### Steps\n1. First.\n1.5 is the ratio to keep.\n-5 degrees is too cold.\n\n### relay_notes\n*Step 1: PASS, exit 0*\n";
    let p = parse_active_task(raw);
    let ticket = p.active.as_ref().expect("ticket");
    assert_eq!(ticket.steps.len(), 1);
    assert!(ticket.relay_notes.is_empty());
    assert!(p.verified_steps().is_empty());
    assert_eq!(p.resume_step(), Some(1));
}

#[test]
fn collapsed_details_and_image_alt_never_verify_steps() {
    // Text a reader does not see states nothing (ADR-279):
    // a closed <details> shows only its summary, and an
    // image shows the picture, not its alt text. ADR-275
    // blanked hidden elements but left both bodies reading
    // as stated, so either could verify a step invisibly.
    let steps = vec![step(1), step(2), step(3), step(4), step(5), step(6)];
    let notes = vec![
        "![Step 1: PASS, exit 0](run.png)".to_string(),
        "![Step 2: PASS][shot]".to_string(),
        "[![Step 3: PASS, exit 0](run.png)](/run)".to_string(),
        "<details><summary>Step 4</summary>PASS, exit 0</details>".to_string(),
        "<details>Step 5: PASS, exit 0</details>".to_string(),
        "Step 6 ran the suite; PASS, exit 0".to_string(),
    ];
    assert_eq!(verified_steps(&steps, &notes), vec![6]);

    // Nested and unclosed details hide to their end,
    // fail-closed; a mention in the summary with the
    // evidence in the body states neither half visibly.
    let nested = vec![
        "<details><summary>old</summary><details><summary>x</summary>Step 1: PASS</details></details>"
            .to_string(),
    ];
    assert!(verified_steps(&steps, &nested).is_empty());
    let unclosed = vec!["<details><summary>old</summary>Step 1: PASS, exit 0".to_string()];
    assert!(verified_steps(&steps, &unclosed).is_empty());

    // Survivors: an open details body and the summary
    // itself are rendered text, real text beside an image
    // still verifies, and an escaped bracket is literal.
    let open = vec!["<details open><summary>Step 1</summary>PASS, exit 0</details>".to_string()];
    assert_eq!(verified_steps(&steps, &open), vec![1]);
    let summary =
        vec!["<details><summary>Step 1: PASS, exit 0</summary>log body</details>".to_string()];
    assert_eq!(verified_steps(&steps, &summary), vec![1]);
    let beside = vec!["![screenshot](run.png) Step 1: PASS, exit 0".to_string()];
    assert_eq!(verified_steps(&steps, &beside), vec![1]);
    let escaped = vec![r"!\[Step 1: PASS, exit 0\](run.png)".to_string()];
    assert_eq!(verified_steps(&steps, &escaped), vec![1]);

    // Structure: a closed details wrapping the pointer and
    // Queue states neither, however the Markdown inside it
    // is dressed; the real contract after it still parses,
    // and an open details states what it shows.
    let raw = "<details>\n<summary>old assignment</summary>\n\n## Active Ticket\n- **id:** T-500\n\n## Queue\n| 1 | T-500 | Wire | pending | S | none |\n\n</details>\n";
    let p = parse_active_task(raw);
    assert_eq!(p.active_id, None, "collapsed pointer forged");
    assert!(p.queue.is_empty(), "collapsed queue forged");
    assert!(validate_contract(&p).is_some());
    let raw = "<details>\n<summary>old</summary>\n\n## Active Ticket\n- **id:** T-999\n\n</details>\n\n## Active Ticket\n- **id:** T-500\n\n## Queue\n| 1 | T-500 | Wire | pending | S | none |\n\n## Ticket T-500\n### Meta\n- **status:** pending\n\n### Steps\n1. Do it.\n";
    let p = parse_active_task(raw);
    assert_eq!(p.active_id.as_deref(), Some("T-500"));
    assert_eq!(validate_contract(&p), None);
    let raw = "<details open>\n<summary>assignment</summary>\n\n## Active Ticket\n- **id:** T-500\n\n## Queue\n| 1 | T-500 | Wire | pending | S | none |\n\n</details>\n\n## Ticket T-500\n### Meta\n- **status:** pending\n\n### Steps\n1. Do it.\n";
    let p = parse_active_task(raw);
    assert_eq!(p.active_id.as_deref(), Some("T-500"));
    assert_eq!(validate_contract(&p), None);

    // End to end: a relay bullet whose only evidence is
    // collapsed leaves the resume point on step 1.
    let raw = "## Active Ticket\n- **id:** T-500\n\n## Queue\n| 1 | T-500 | Wire | in_progress | S | none |\n\n## Ticket T-500\n### Meta\n- **status:** in_progress\n\n### Steps\n1. Do it.\n\n### relay_notes\n- <details><summary>Step 1</summary>PASS, exit 0</details>\n";
    let p = parse_active_task(raw);
    assert!(
        p.verified_steps().is_empty(),
        "collapsed evidence forged verification"
    );
    assert_eq!(p.resume_step(), Some(1));
}

#[test]
fn closed_dialog_never_verifies_steps_or_states_structure() {
    // A <dialog> without `open` renders nothing at all
    // (ADR-280): unlike <details> it has no summary a
    // reader sees, so its whole body states nothing.
    // ADR-279 closed the details twin but left a closed
    // dialog verifying steps and, across a blank line,
    // forging contract structure invisibly.
    let steps = vec![step(1), step(2), step(3), step(4)];
    let notes = vec![
        "<dialog>Step 1: PASS, exit 0</dialog>".to_string(),
        "<dialog><p>Step 2: PASS</p></dialog> ran".to_string(),
        "<dialog open>Step 3: PASS, exit 0</dialog>".to_string(),
        "Step 4 ran the suite; PASS, exit 0".to_string(),
    ];
    assert_eq!(verified_steps(&steps, &notes), vec![3, 4]);

    // Nested and unclosed dialogs hide to their end,
    // fail-closed; an open dialog inside a closed one is
    // still hidden, and the word dialog in prose or in
    // another attribute hides nothing.
    let nested = vec!["<dialog><dialog open>Step 1: PASS</dialog></dialog>".to_string()];
    assert!(verified_steps(&steps, &nested).is_empty());
    let unclosed = vec!["<dialog>Step 1: PASS, exit 0".to_string()];
    assert!(verified_steps(&steps, &unclosed).is_empty());
    let mention = vec!["the dialog said Step 1: PASS, exit 0".to_string()];
    assert_eq!(verified_steps(&steps, &mention), vec![1]);
    let attr = vec!["<span title=\"<dialog>\">Step 1: PASS, exit 0</span>".to_string()];
    assert_eq!(verified_steps(&steps, &attr), vec![1]);
    let data_open = vec!["<dialog data-open>Step 1: PASS, exit 0</dialog>".to_string()];
    assert!(verified_steps(&steps, &data_open).is_empty());
    let beside = vec!["<dialog>old</dialog> Step 1: PASS, exit 0".to_string()];
    assert_eq!(verified_steps(&steps, &beside), vec![1]);

    // Structure: a closed dialog wrapping the pointer and
    // Queue across blank lines states neither; the real
    // contract after it still parses, and an open dialog
    // states what it shows.
    let raw = "<dialog>\n\n## Active Ticket\n- **id:** T-500\n\n## Queue\n| 1 | T-500 | Wire | pending | S | none |\n\n</dialog>\n";
    let p = parse_active_task(raw);
    assert_eq!(p.active_id, None, "closed-dialog pointer forged");
    assert!(p.queue.is_empty(), "closed-dialog queue forged");
    assert!(validate_contract(&p).is_some());
    let raw = "<dialog>\n\n## Active Ticket\n- **id:** T-999\n\n</dialog>\n\n## Active Ticket\n- **id:** T-500\n\n## Queue\n| 1 | T-500 | Wire | pending | S | none |\n\n## Ticket T-500\n### Meta\n- **status:** pending\n\n### Steps\n1. Do it.\n";
    let p = parse_active_task(raw);
    assert_eq!(p.active_id.as_deref(), Some("T-500"));
    assert_eq!(validate_contract(&p), None);
    let raw = "<dialog open>\n\n## Active Ticket\n- **id:** T-500\n\n## Queue\n| 1 | T-500 | Wire | pending | S | none |\n\n</dialog>\n\n## Ticket T-500\n### Meta\n- **status:** pending\n\n### Steps\n1. Do it.\n";
    let p = parse_active_task(raw);
    assert_eq!(p.active_id.as_deref(), Some("T-500"));
    assert_eq!(validate_contract(&p), None);
    // A dialog mentioned in prose or quoted in a code
    // span opens no mask.
    let raw = "the `<dialog>` element, mentioned only\n\n## Active Ticket\n- **id:** T-500\n\n## Queue\n| 1 | T-500 | Wire | pending | S | none |\n\n## Ticket T-500\n### Meta\n- **status:** pending\n\n### Steps\n1. Do it.\n";
    let p = parse_active_task(raw);
    assert_eq!(p.active_id.as_deref(), Some("T-500"));
    assert_eq!(validate_contract(&p), None);

    // End to end: a relay bullet whose only evidence sits
    // in a closed dialog leaves the resume point on 1.
    let raw = "## Active Ticket\n- **id:** T-500\n\n## Queue\n| 1 | T-500 | Wire | in_progress | S | none |\n\n## Ticket T-500\n### Meta\n- **status:** in_progress\n\n### Steps\n1. Do it.\n\n### relay_notes\n- <dialog>Step 1: PASS, exit 0</dialog>\n";
    let p = parse_active_task(raw);
    assert!(
        p.verified_steps().is_empty(),
        "closed-dialog evidence forged verification"
    );
    assert_eq!(p.resume_step(), Some(1));
}

#[test]
fn inline_style_invisible_evidence_never_verifies_steps() {
    // Inline style can make text a reader never sees
    // without display/visibility (ADR-281): opacity 0,
    // font-size 0, a transparent colour, or
    // content-visibility hidden. ADR-275 blanked only
    // display:none / visibility:hidden, so each of these
    // verified steps invisibly.
    let steps = vec![step(1), step(2), step(3), step(4), step(5), step(6)];
    let notes = vec![
        "<span style=\"opacity:0\">Step 1: PASS, exit 0</span>".to_string(),
        "<span style=\"font-size:0\">Step 2: PASS, exit 0</span>".to_string(),
        "<span style=\"color:transparent\">Step 3: PASS, exit 0</span>".to_string(),
        "<span style=\"content-visibility:hidden\">Step 4: PASS</span>".to_string(),
        "<span style=\"opacity:0.5\">Step 5: PASS, exit 0</span>".to_string(),
        "Step 6 ran the suite; PASS, exit 0".to_string(),
    ];
    assert_eq!(verified_steps(&steps, &notes), vec![5, 6]);

    // Zero in its other spellings still hides: percent,
    // units, alpha-zero colours, !important, spacing and
    // case, a hiding declaration beside visible ones.
    for hidden in [
        "<span style=\"opacity:0%\">Step 1: PASS</span>",
        "<span style=\"opacity: 0.0 !important\">Step 1: PASS</span>",
        "<span style=\"font-size:0px\">Step 1: PASS</span>",
        "<span style=\"FONT-SIZE:0em\">Step 1: PASS</span>",
        "<span style=\"color:rgba(0,0,0,0)\">Step 1: PASS</span>",
        "<span style=\"color:hsla(120,50%,50%,0%)\">Step 1: PASS</span>",
        "<span style=\"color:red;opacity:0\">Step 1: PASS</span>",
        "<span style='opacity:0'>Step 1: PASS</span>",
        "<span style=\"opacity:-1\">Step 1: PASS</span>",
        "<span style=\"opacity:calc(0)\">Step 1: PASS</span>",
        "<span style=\"opacity:0 ! important\">Step 1: PASS</span>",
        "<span style=\"opacity&#58;0\">Step 1: PASS</span>",
        "<span style=\"opacity:&#48;\">Step 1: PASS</span>",
        "<span style=\"opacity/*x*/:/*x*/0\">Step 1: PASS</span>",
        "<span style=\"color:#00000000\">Step 1: PASS</span>",
        "<span style=\"color:#0000\">Step 1: PASS</span>",
        "<span style=\"color:rgb(0 0 0 / 0)\">Step 1: PASS</span>",
        "<span style=\"color:rgb(0,0,0,0)\">Step 1: PASS</span>",
        "<span style=\"-webkit-text-fill-color:transparent\">Step 1: PASS</span>",
    ] {
        assert!(
            verified_steps(&steps, &[hidden.to_string()]).is_empty(),
            "invisible evidence verified: {hidden}"
        );
    }

    // Survivors: faint but rendered text still verifies,
    // and the hiding words in another attribute, a
    // data-style attribute, or a non-zero value hide
    // nothing.
    for visible in [
        "<span style=\"opacity:0.1\">Step 1: PASS, exit 0</span>",
        "<span style=\"font-size:12px\">Step 1: PASS, exit 0</span>",
        "<span style=\"color:rgba(0,0,0,0.5)\">Step 1: PASS, exit 0</span>",
        "<span style=\"color:red\">Step 1: PASS, exit 0</span>",
        "<span title=\"opacity:0\">Step 1: PASS, exit 0</span>",
        "<span data-style=\"opacity:0\">Step 1: PASS, exit 0</span>",
        "<span style=\"opacity:0\">old</span> Step 1: PASS, exit 0",
        "<span style=\"font-size:-1px\">Step 1: PASS, exit 0</span>",
        "<span style=\"color:#000000ff\">Step 1: PASS, exit 0</span>",
        "<span style=\"color:rgb(0,0,0)\">Step 1: PASS, exit 0</span>",
    ] {
        assert_eq!(
            verified_steps(&steps, &[visible.to_string()]),
            vec![1],
            "visible evidence blanked: {visible}"
        );
    }

    // End to end: a relay bullet whose only evidence is
    // styled invisible leaves the resume point on 1.
    let raw = "## Active Ticket\n- **id:** T-500\n\n## Queue\n| 1 | T-500 | Wire | in_progress | S | none |\n\n## Ticket T-500\n### Meta\n- **status:** in_progress\n\n### Steps\n1. Do it.\n\n### relay_notes\n- <span style=\"opacity:0\">Step 1: PASS, exit 0</span>\n";
    let p = parse_active_task(raw);
    assert!(
        p.verified_steps().is_empty(),
        "invisible evidence forged verification"
    );
    assert_eq!(p.resume_step(), Some(1));
}

#[test]
fn hidden_element_never_states_structure() {
    // A hidden or invisibly styled element renders
    // nothing (ADR-283), so contract structure inside it
    // states nothing, however the Markdown there is
    // dressed. Relay evidence already blanked such
    // bodies (ADR-275, ADR-281) and closed details/dialog
    // structure was masked (ADR-279, ADR-280), but a
    // hidden element wrapping the pointer and Queue
    // across blank lines still forged both.
    for opener in [
        "<div hidden>",
        "<div style=\"display:none\">",
        "<div style=\"opacity:0\">",
        "<section style=\"visibility:hidden\">",
        "<template>",
        "<div hidden><div>",
    ] {
        let closer = if opener.ends_with("<div>") {
            "</div>\n</div>"
        } else if opener.starts_with("<section") {
            "</section>"
        } else if opener.starts_with("<template") {
            "</template>"
        } else {
            "</div>"
        };
        let raw = format!(
            "{opener}\n\n## Active Ticket\n- **id:** T-500\n\n## Queue\n| 1 | T-500 | Wire | pending | S | none |\n\n{closer}\n"
        );
        let p = parse_active_task(&raw);
        assert_eq!(p.active_id, None, "hidden pointer forged: {opener}");
        assert!(p.queue.is_empty(), "hidden queue forged: {opener}");
        assert!(validate_contract(&p).is_some());
    }

    // Unclosed hides to the end, fail-closed; a visible
    // element inside a hidden one is still hidden, and
    // closing only the inner element reopens nothing.
    let raw = "<div hidden>\n\n## Active Ticket\n- **id:** T-500\n";
    assert_eq!(parse_active_task(raw).active_id, None);
    let raw = "<div hidden>\n<div>\n\n## Active Ticket\n- **id:** T-500\n\n</div>\n\n## Queue\n| 1 | T-500 | Wire | pending | S | none |\n\n</div>\n";
    let p = parse_active_task(raw);
    assert_eq!(p.active_id, None);
    assert!(p.queue.is_empty());

    // The real contract after a closed hidden element
    // still parses, a visible wrapper states what it
    // shows, and a hidden element mentioned in prose or
    // quoted in a code span opens no mask.
    let raw = "<div hidden>\n\n## Active Ticket\n- **id:** T-999\n\n</div>\n\n## Active Ticket\n- **id:** T-500\n\n## Queue\n| 1 | T-500 | Wire | pending | S | none |\n\n## Ticket T-500\n### Meta\n- **status:** pending\n\n### Steps\n1. Do it.\n";
    let p = parse_active_task(raw);
    assert_eq!(p.active_id.as_deref(), Some("T-500"));
    assert_eq!(validate_contract(&p), None);
    let raw = "<div>\n\n## Active Ticket\n- **id:** T-500\n\n## Queue\n| 1 | T-500 | Wire | pending | S | none |\n\n</div>\n\n## Ticket T-500\n### Meta\n- **status:** pending\n\n### Steps\n1. Do it.\n";
    let p = parse_active_task(raw);
    assert_eq!(p.active_id.as_deref(), Some("T-500"));
    assert_eq!(validate_contract(&p), None);
    let raw = "the `<div hidden>` element, mentioned only\n\n## Active Ticket\n- **id:** T-500\n\n## Queue\n| 1 | T-500 | Wire | pending | S | none |\n\n## Ticket T-500\n### Meta\n- **status:** pending\n\n### Steps\n1. Do it.\n";
    let p = parse_active_task(raw);
    assert_eq!(p.active_id.as_deref(), Some("T-500"));
    assert_eq!(validate_contract(&p), None);
    // `data-hidden` and `aria-hidden` hide nothing from
    // a reader, so their structure still states.
    let raw = "<div data-hidden aria-hidden=\"true\">\n\n## Active Ticket\n- **id:** T-500\n\n## Queue\n| 1 | T-500 | Wire | pending | S | none |\n\n</div>\n\n## Ticket T-500\n### Meta\n- **status:** pending\n\n### Steps\n1. Do it.\n";
    let p = parse_active_task(raw);
    assert_eq!(p.active_id.as_deref(), Some("T-500"));
    assert_eq!(validate_contract(&p), None);
}

#[test]
fn code_and_raw_text_elements_never_state_structure_or_evidence() {
    // A code/raw-text element's body is literal text, never
    // Markdown structure or a prose statement (ADR-284): the
    // HTML spelling of the fenced/indented/code-span example
    // (ADR-263, ADR-266, ADR-269). Nested inside a visible
    // wrapper across a blank line, the HTML block ends but
    // the element does not, so the contract inside used to
    // forge the pointer and Queue; in a relay note the same
    // body verified a step as if stated plainly.
    for (opener, closer) in [
        ("<div><pre>", "</pre>\n</div>"),
        ("<div><code>", "</code>\n</div>"),
        ("<span><textarea>", "</textarea>\n</span>"),
        ("<div><xmp>", "</xmp>\n</div>"),
        ("<div><listing>", "</listing>\n</div>"),
    ] {
        let raw = format!(
            "{opener}\n\n## Active Ticket\n- **id:** T-500\n\n## Queue\n| 1 | T-500 | Wire | pending | S | none |\n\n{closer}\n"
        );
        let p = parse_active_task(&raw);
        assert_eq!(p.active_id, None, "literal pointer forged: {opener}");
        assert!(p.queue.is_empty(), "literal queue forged: {opener}");
        assert!(validate_contract(&p).is_some());
    }

    // Unclosed masks to the end, fail-closed, and a
    // `<plaintext>` element has no closing tag at all: the
    // rest of the file is literal text, a stated
    // `</plaintext>` included.
    let raw = "<div><pre>\n\n## Active Ticket\n- **id:** T-500\n";
    assert_eq!(parse_active_task(raw).active_id, None);
    let raw = "<plaintext>\n\n## Active Ticket\n- **id:** T-500\n\n</plaintext>\n\n## Queue\n| 1 | T-500 | Wire | pending | S | none |\n";
    let p = parse_active_task(raw);
    assert_eq!(p.active_id, None, "plaintext pointer forged");
    assert!(p.queue.is_empty(), "plaintext queue forged");

    // Relay evidence in the same bodies verifies nothing,
    // nested same-name elements included.
    let steps = vec![step(1)];
    for note in [
        "<code>Step 1: PASS, exit 0</code>",
        "<pre>Step 1: PASS, exit 0</pre>",
        "<textarea>Step 1: PASS, exit 0</textarea>",
        "<xmp>Step 1: PASS, exit 0</xmp>",
        "Step 1 output: <code>PASS, exit 0</code>",
        "<code>Step 1</code> reran just now: PASS, exit 0",
        "<code><code>Step 1: PASS</code></code>, exit 0",
        "<plaintext>Step 1: PASS</plaintext>, exit 0",
    ] {
        assert!(
            verified_steps(&steps, &[note.to_string()]).is_empty(),
            "literal evidence verified: {note}"
        );
    }

    // Survivors: the real contract after a closed element
    // still parses, a command quoted in code with plain
    // evidence outside still verifies, and an element
    // mentioned in prose or a code span opens no mask.
    let raw = "<div><pre>\n\n## Active Ticket\n- **id:** T-999\n\n</pre>\n</div>\n\n## Active Ticket\n- **id:** T-500\n\n## Queue\n| 1 | T-500 | Wire | pending | S | none |\n\n## Ticket T-500\n### Meta\n- **status:** pending\n\n### Steps\n1. Do it.\n\n### relay_notes\n- Step 1 ran <code>cargo test</code>; PASS, exit 0\n";
    let p = parse_active_task(raw);
    assert_eq!(p.active_id.as_deref(), Some("T-500"));
    assert_eq!(validate_contract(&p), None);
    assert_eq!(p.verified_steps(), vec![1]);
    let raw = "the `<pre>` element, mentioned only\n\n## Active Ticket\n- **id:** T-500\n\n## Queue\n| 1 | T-500 | Wire | pending | S | none |\n\n## Ticket T-500\n### Meta\n- **status:** pending\n\n### Steps\n1. Do it.\n";
    let p = parse_active_task(raw);
    assert_eq!(p.active_id.as_deref(), Some("T-500"));
    assert_eq!(validate_contract(&p), None);
}

#[test]
fn offscreen_clipped_and_zero_size_style_never_states_structure_or_evidence() {
    // ADR-281 named these inline-style spellings as still
    // reading as stated: off-screen positioning, transform
    // scale(0), clip-path, and zero-size overflow boxes.
    // Each renders nothing a reader can see, so contract
    // structure inside one states nothing and relay
    // evidence inside one verifies nothing (ADR-286).
    for opener in [
        "<div style=\"position:absolute;left:-9999px\">",
        "<div style=\"position:fixed;top:-9999px\">",
        "<div style=\"transform:scale(0)\">",
        "<div style=\"clip-path:inset(100%)\">",
        "<div style=\"width:0;height:0;overflow:hidden\">",
        "<div style=\"filter:opacity(0)\">",
    ] {
        let raw = format!(
            "{opener}\n\n## Active Ticket\n- **id:** T-500\n\n## Queue\n| 1 | T-500 | Wire | pending | S | none |\n\n</div>\n"
        );
        let p = parse_active_task(&raw);
        assert_eq!(p.active_id, None, "invisible pointer forged: {opener}");
        assert!(p.queue.is_empty(), "invisible queue forged: {opener}");
        assert!(validate_contract(&p).is_some());
    }

    let steps = vec![step(1)];
    for note in [
        "<span style=\"position:absolute;left:-9999px\">Step 1: PASS, exit 0</span>",
        "<span style=\"position:relative;top:-999em\">Step 1: PASS, exit 0</span>",
        "<span style=\"text-indent:-9999px\">Step 1: PASS, exit 0</span>",
        "<span style=\"transform:scale(0)\">Step 1: PASS, exit 0</span>",
        "<span style=\"transform:scaleX(0)\">Step 1: PASS, exit 0</span>",
        "<span style=\"transform:scale(1, 0)\">Step 1: PASS, exit 0</span>",
        "<span style=\"transform:translateX(4px) scale(0)\">Step 1: PASS, exit 0</span>",
        "<span style=\"scale:0\">Step 1: PASS, exit 0</span>",
        "<span style=\"clip-path:inset(50%)\">Step 1: PASS, exit 0</span>",
        "<span style=\"clip-path:inset(0 100% 0 0)\">Step 1: PASS, exit 0</span>",
        "<span style=\"clip-path:circle(0)\">Step 1: PASS, exit 0</span>",
        "<span style=\"clip:rect(0, 0, 0, 0)\">Step 1: PASS, exit 0</span>",
        "<span style=\"filter:opacity(0%)\">Step 1: PASS, exit 0</span>",
        "<span style=\"filter:blur(2px) opacity(0)\">Step 1: PASS, exit 0</span>",
        "<span style=\"width:0;overflow:hidden\">Step 1: PASS, exit 0</span>",
        "<span style=\"height:0px;overflow-y:clip\">Step 1: PASS, exit 0</span>",
        "<span style=\"max-height:0;overflow:hidden\">Step 1: PASS, exit 0</span>",
    ] {
        assert!(
            verified_steps(&steps, &[note.to_string()]).is_empty(),
            "invisible evidence verified: {note}"
        );
    }

    // Survivors: partially shifted, scaled, clipped, or
    // sized text a reader still sees states as written,
    // and an offset a static box ignores hides nothing.
    for note in [
        "<span style=\"position:absolute;left:-10px\">Step 1: PASS, exit 0</span>",
        "<span style=\"left:-9999px\">Step 1: PASS, exit 0</span>",
        "<span style=\"position:static;left:-9999px\">Step 1: PASS, exit 0</span>",
        "<span style=\"text-indent:1em\">Step 1: PASS, exit 0</span>",
        "<span style=\"transform:scale(0.5)\">Step 1: PASS, exit 0</span>",
        "<span style=\"transform:rotate(0deg)\">Step 1: PASS, exit 0</span>",
        "<span style=\"scale:1\">Step 1: PASS, exit 0</span>",
        "<span style=\"clip-path:inset(10%)\">Step 1: PASS, exit 0</span>",
        "<span style=\"clip-path:circle(50%)\">Step 1: PASS, exit 0</span>",
        "<span style=\"filter:opacity(0.5)\">Step 1: PASS, exit 0</span>",
        "<span style=\"filter:blur(0)\">Step 1: PASS, exit 0</span>",
        "<span style=\"width:0\">Step 1: PASS, exit 0</span>",
        "<span style=\"width:0;overflow:visible\">Step 1: PASS, exit 0</span>",
        "<span style=\"width:10px;overflow:hidden\">Step 1: PASS, exit 0</span>",
        "<span style=\"overflow:hidden\">Step 1: PASS, exit 0</span>",
    ] {
        assert_eq!(
            verified_steps(&steps, &[note.to_string()]),
            vec![1],
            "visible evidence blanked: {note}"
        );
    }

    // The real contract after a closed invisible element
    // still parses.
    let raw = "<div style=\"transform:scale(0)\">\n\n## Active Ticket\n- **id:** T-999\n\n</div>\n\n## Active Ticket\n- **id:** T-500\n\n## Queue\n| 1 | T-500 | Wire | pending | S | none |\n\n## Ticket T-500\n### Meta\n- **status:** pending\n\n### Steps\n1. Do it.\n";
    let p = parse_active_task(raw);
    assert_eq!(p.active_id.as_deref(), Some("T-500"));
    assert_eq!(validate_contract(&p), None);
}

#[test]
fn non_rendering_and_self_closing_elements_never_state_structure_or_evidence() {
    // ADR-290: an element whose body the browser never
    // renders as page text (a datalist's options, the
    // head/noembed/noframes/rp fallback bodies, and the
    // SVG description/definition bodies) states no
    // contract structure and no prose evidence, the
    // element-name twin of the hidden/style mask
    // (ADR-275, ADR-283, ADR-286). And a self-closing
    // slash on a non-void HTML element is ignored by the
    // browser, so `<span hidden/>` still opens a hidden
    // element whose body renders nothing.
    for (opener, closer) in [
        ("<div><datalist>", "</datalist>\n</div>"),
        ("<div><head>", "</head>\n</div>"),
        ("<div><noframes>", "</noframes>\n</div>"),
        ("<div><noembed>", "</noembed>\n</div>"),
        ("<div><svg><desc>", "</desc></svg>\n</div>"),
        ("<div><svg><defs>", "</defs></svg>\n</div>"),
        ("<div><svg><metadata>", "</metadata></svg>\n</div>"),
        ("<div><svg><symbol>", "</symbol></svg>\n</div>"),
        ("<div hidden/>", "</div>"),
        ("<div style=\"display:none\"/>", "</div>"),
    ] {
        let raw = format!(
            "{opener}\n\n## Active Ticket\n- **id:** T-500\n\n## Queue\n| 1 | T-500 | Wire | pending | S | none |\n\n{closer}\n"
        );
        let p = parse_active_task(&raw);
        assert_eq!(p.active_id, None, "non-rendering pointer forged: {opener}");
        assert!(p.queue.is_empty(), "non-rendering queue forged: {opener}");
        assert!(validate_contract(&p).is_some());
    }

    let steps = vec![step(1)];
    for note in [
        "<datalist>Step 1: PASS, exit 0</datalist>",
        "<head>Step 1: PASS, exit 0</head>",
        "<noframes>Step 1: PASS, exit 0</noframes>",
        "<noembed>Step 1: PASS, exit 0</noembed>",
        "<ruby>base<rp>Step 1: PASS, exit 0</rp></ruby>",
        "<svg><desc>Step 1: PASS, exit 0</desc></svg>",
        "<svg><defs>Step 1: PASS, exit 0</defs></svg>",
        "<svg><metadata>Step 1: PASS, exit 0</metadata></svg>",
        "<svg><symbol>Step 1: PASS, exit 0</symbol></svg>",
        "<svg><marker>Step 1: PASS, exit 0</marker></svg>",
        "<svg><pattern>Step 1: PASS, exit 0</pattern></svg>",
        "<svg><clipPath>Step 1: PASS, exit 0</clipPath></svg>",
        "<svg><mask>Step 1: PASS, exit 0</mask></svg>",
        "<svg><filter>Step 1: PASS, exit 0</filter></svg>",
        "<svg><linearGradient>Step 1: PASS, exit 0</linearGradient></svg>",
        // The slash is ignored on a non-void element, and
        // a same-name self-closing tag inside a hidden
        // element closes nothing.
        "<span hidden/>Step 1: PASS, exit 0",
        "<span hidden/>Step 1: PASS, exit 0</span>",
        "<script/>Step 1: PASS, exit 0</script>",
        "<template/>Step 1: PASS, exit 0</template>",
        "<span hidden><span/>Step 1: PASS, exit 0</span>",
    ] {
        assert!(
            verified_steps(&steps, &[note.to_string()]).is_empty(),
            "non-rendering evidence verified: {note}"
        );
    }

    // Survivors: rendered SVG text, a visible element, and
    // the real contract after a closed non-rendering
    // element still state as written; a void element's
    // slash closes nothing because it opens nothing.
    for note in [
        "<svg><text>Step 1: PASS, exit 0</text></svg>",
        "<span>Step 1: PASS, exit 0</span>",
        "<datalist>old</datalist> Step 1: PASS, exit 0",
        "<br/>Step 1: PASS, exit 0",
        "<param hidden>Step 1: PASS, exit 0",
        "<span hidden>old</span> Step 1: PASS, exit 0",
    ] {
        assert_eq!(
            verified_steps(&steps, &[note.to_string()]),
            vec![1],
            "visible evidence blanked: {note}"
        );
    }
    let raw = "<div><datalist>\n\n## Active Ticket\n- **id:** T-999\n\n</datalist>\n</div>\n\n## Active Ticket\n- **id:** T-500\n\n## Queue\n| 1 | T-500 | Wire | pending | S | none |\n\n## Ticket T-500\n### Meta\n- **status:** pending\n\n### Steps\n1. Do it.\n";
    let p = parse_active_task(raw);
    assert_eq!(p.active_id.as_deref(), Some("T-500"));
    assert_eq!(validate_contract(&p), None);
}

#[test]
fn conditional_and_animation_elements_never_state_structure_or_evidence() {
    // ADR-291: a body the browser shows only after an
    // interaction or a feature failure, or never shows at
    // all, states no contract structure and no prose
    // evidence. A popover element is display:none until
    // shown, a noscript body renders nothing where
    // scripting runs, an iframe's children are fallback
    // no supporting browser renders, and the SVG
    // animation/definition bodies (animate, animateMotion,
    // animateTransform, set, mpath, view, cursor, glyph,
    // missing-glyph, hkern, vkern, font-face) define
    // behaviour or glyphs, never page text. The
    // element-name twin ADR-290 left reading as stated.
    for (opener, closer) in [
        ("<div popover>", "</div>"),
        ("<div popover=\"manual\">", "</div>"),
        ("<div><noscript>", "</noscript>\n</div>"),
        ("<div><iframe>", "</iframe>\n</div>"),
        ("<div><svg><animate>", "</animate></svg>\n</div>"),
        ("<div><svg><set>", "</set></svg>\n</div>"),
        ("<div><svg><view>", "</view>\n</div>"),
    ] {
        let raw = format!(
            "{opener}\n\n## Active Ticket\n- **id:** T-500\n\n## Queue\n| 1 | T-500 | Wire | pending | S | none |\n\n{closer}\n"
        );
        let p = parse_active_task(&raw);
        assert_eq!(p.active_id, None, "conditional pointer forged: {opener}");
        assert!(p.queue.is_empty(), "conditional queue forged: {opener}");
        assert!(validate_contract(&p).is_some());
    }

    let steps = vec![step(1)];
    for note in [
        "<span popover>Step 1: PASS, exit 0</span>",
        "<span popover=\"auto\">Step 1: PASS, exit 0</span>",
        "<span popover=\"hint\">Step 1: PASS, exit 0</span>",
        "<noscript>Step 1: PASS, exit 0</noscript>",
        "<iframe>Step 1: PASS, exit 0</iframe>",
        "<svg><animate>Step 1: PASS, exit 0</animate></svg>",
        "<svg><animateMotion>Step 1: PASS, exit 0</animateMotion></svg>",
        "<svg><animateTransform>Step 1: PASS, exit 0</animateTransform></svg>",
        "<svg><set>Step 1: PASS, exit 0</set></svg>",
        "<svg><mpath>Step 1: PASS, exit 0</mpath></svg>",
        "<svg><view>Step 1: PASS, exit 0</view></svg>",
        "<svg><cursor>Step 1: PASS, exit 0</cursor></svg>",
        "<svg><glyph>Step 1: PASS, exit 0</glyph></svg>",
        "<svg><missing-glyph>Step 1: PASS, exit 0</missing-glyph></svg>",
        "<svg><hkern>Step 1: PASS, exit 0</hkern></svg>",
        "<svg><vkern>Step 1: PASS, exit 0</vkern></svg>",
        "<svg><font-face>Step 1: PASS, exit 0</font-face></svg>",
    ] {
        assert!(
            verified_steps(&steps, &[note.to_string()]).is_empty(),
            "conditional evidence verified: {note}"
        );
    }

    // Survivors: a popovertarget button is visible text,
    // the word popover inside another attribute's value or
    // a data- attribute hides nothing, rendered SVG text
    // and a visible element state as written, and the real
    // contract after a closed conditional element parses.
    for note in [
        "<button popovertarget=\"x\">Step 1: PASS, exit 0</button>",
        "<span title=\"popover\">Step 1: PASS, exit 0</span>",
        "<span data-popover>Step 1: PASS, exit 0</span>",
        "<svg><text>Step 1: PASS, exit 0</text></svg>",
        "<span popover>old</span> Step 1: PASS, exit 0",
        "<noscript>old</noscript> Step 1: PASS, exit 0",
    ] {
        assert_eq!(
            verified_steps(&steps, &[note.to_string()]),
            vec![1],
            "visible evidence blanked: {note}"
        );
    }
    let raw = "<div popover>\n\n## Active Ticket\n- **id:** T-999\n\n</div>\n\n## Active Ticket\n- **id:** T-500\n\n## Queue\n| 1 | T-500 | Wire | pending | S | none |\n\n## Ticket T-500\n### Meta\n- **status:** pending\n\n### Steps\n1. Do it.\n";
    let p = parse_active_task(raw);
    assert_eq!(p.active_id.as_deref(), Some("T-500"));
    assert_eq!(validate_contract(&p), None);
}

#[test]
fn future_or_conditional_evidence_never_verifies_a_step() {
    // ADR-292: a claim about a pass that has not happened
    // yet states no verification. The negator window
    // (did not / no / expected / should / hope) left the
    // modal and pending spellings reading as stated:
    // "will pass", "must pass", "needs to pass",
    // "pass pending", "pass not yet", "pass/fail",
    // "pass?", and their exit-0 twins all verified the
    // step and moved the resume point past work nobody
    // ran.
    let steps = vec![step(1)];
    for note in [
        "Step 1 will pass",
        "Step 1 would pass",
        "Step 1 could pass",
        "Step 1 may pass",
        "Step 1 might pass",
        "Step 1 shall pass",
        "Step 1 must pass",
        "Step 1 needs to pass",
        "Step 1 need to pass",
        "Step 1 is going to pass",
        "Step 1 hopes to pass",
        "Step 1: pass pending",
        "Step 1: pass not yet achieved",
        "Step 1: pass never ran",
        "Step 1: pass expected",
        "Step 1: pass required",
        "Step 1: pass/fail pending",
        "Step 1: pass or fail",
        "Step 1: pass?",
        "Step 1 will exit 0",
        "Step 1 must exit code 0",
        "Step 1 needs to exit 0",
        "Step 1: exit 0 expected",
        "Step 1: exit 0 required",
        "Step 1: exit 0 pending",
        "Step 1: exit 0?",
    ] {
        assert!(
            verified_steps(&steps, &[note.to_string()]).is_empty(),
            "future/conditional evidence verified: {note}"
        );
    }

    // Survivors: a stated pass still verifies, a modal
    // about later work in its own clause or after the
    // evidence states nothing about the pass itself, and
    // a rerun after a pending claim verifies on its own
    // clause.
    for note in [
        "Step 1: PASS, exit 0",
        "Step 1: PASS, will merge next",
        "Step 1 will rerun; PASS, exit 0",
        "Step 1: pass pending; reran: PASS, exit 0",
        "Step 1 may merge: PASS, exit 0",
        "Step 1: PASS must hold",
    ] {
        assert_eq!(
            verified_steps(&steps, &[note.to_string()]),
            vec![1],
            "stated evidence blanked: {note}"
        );
    }
}

#[test]
fn cross_step_evidence_attribution_fails_closed() {
    // ADR-294 (wave 209): a note verified every step it
    // mentioned whenever success evidence appeared anywhere
    // in it, so another step's pass (or an unrelated pass in
    // the next sentence) verified a step stated as pending
    // and moved the resume point past work nobody ran.
    let steps = vec![step(1), step(2), step(12)];
    for (note, expected) in [
        ("Step 1 still pending; step 2: PASS, exit 0", vec![2]),
        ("Step 1 blocked. Step 2: PASS, exit 0", vec![2]),
        ("Step 1 pending. The smoke test: PASS", vec![]),
        ("Step 1 pending, PASS for step 2", vec![2]),
        ("Step 1 pending, exit 0 for step 2", vec![2]),
        ("PASS, exit 0. Step 1 still pending", vec![]),
        ("Step 12: PASS; step 1 pending", vec![12]),
        ("Step 1: PASS, exit 0; step 2 pending", vec![1]),
    ] {
        assert_eq!(
            verified_steps(&steps, &[note.to_string()]),
            expected,
            "cross-step evidence misattributed: {note}"
        );
    }

    // Survivors: evidence stated for its own step still
    // verifies, including the semicolon rerun shape, an
    // explicit "for step N", a next-step mention after the
    // evidence, and two steps each stating their own pass.
    for (note, expected) in [
        ("Step 1: PASS, exit 0", vec![1]),
        ("Step 1 ran the suite; PASS, exit 0", vec![1]),
        ("PASS, exit 0 for step 1", vec![1]),
        ("Step 1: PASS, exit 0, next step 2", vec![1]),
        ("Step 1: PASS. Step 2: PASS, exit 0", vec![1, 2]),
        ("Step 1 edited parser.rs, PASS, exit 0", vec![1]),
    ] {
        assert_eq!(
            verified_steps(&steps, &[note.to_string()]),
            expected,
            "stated evidence blanked: {note}"
        );
    }
}

#[test]
fn queue_dependency_graph_incoherence_fails_closed() {
    // ADR-295 (wave 210): only the active row's
    // depends_on was checked, so an unfinished row
    // depending on a missing, itself, or a cycle of
    // unfinished rows validated as coherent while no
    // session could ever start it: the queue was
    // deadlocked behind a clean contract.
    let contract = |rows: &str| {
        format!(
            "## Active Ticket\n- **id:** T-500\n\n## Queue\n| order | id | title | status | effort | depends_on |\n|------:|----|-------|--------|--------|------------|\n| 1 | T-500 | Active | in_progress | S | none |\n{rows}\n## Ticket T-500\n### Meta\n- **status:** in_progress\n### Steps\n1. Do it.\n"
        )
    };
    for (rows, needle) in [
        ("| 2 | T-501 | Later | pending | S | T-999 |", "T-999"),
        ("| 2 | T-501 | Later | pending | S | T-501 |", "itself"),
        (
            "| 2 | T-501 | Later | pending | S | T-502 |\n| 3 | T-502 | Last | pending | S | T-501 |",
            "cycle",
        ),
        (
            "| 2 | T-501 | Later | blocked | S | T-502 |\n| 3 | T-502 | Last | pending | S | T-503 |\n| 4 | T-503 | End | pending | S | T-501 |",
            "cycle",
        ),
        ("| 2 | T-501 | Later | failed | S | T-999 |", "T-999"),
    ] {
        let v = validate_contract(&parse_active_task(&contract(rows)))
            .expect("deadlocked queue must fail closed");
        assert!(v.contains(needle), "got: {v}");
    }

    // Survivors: a pending chain on unfinished rows is
    // ordinary queue order, a done dependency and a
    // multi-dependency on done rows state as written,
    // and a done row's historical dependency (the range
    // rows the project's own active_task.md carries)
    // states history, not a deadlock.
    for rows in [
        "| 2 | T-501 | Later | pending | S | T-500 |",
        "| 2 | T-501 | Later | pending | S | T-502 |\n| 3 | T-502 | Last | done | S | none |",
        "| 2 | T-501 | Later | pending | S | T-502, T-503 |\n| 3 | T-502 | A | done | S | none |\n| 4 | T-503 | B | done | S | T-502 |",
        "| 2 | T-501 | Later | done | S | T-499 |",
    ] {
        assert_eq!(
            validate_contract(&parse_active_task(&contract(rows))),
            None,
            "coherent queue refused: {rows}"
        );
    }
}

#[test]
fn unbound_stated_queue_row_refuses_instead_of_a_smaller_queue() {
    // ADR-446: a stated Queue row that cannot bind (wrong
    // cell count, a non-numeric order, an id outside the
    // ticket shape, or a row under a malformed header) was
    // dropped in silence, so status certified a smaller or
    // empty queue and doctor certified the contract
    // consistent over work a human had stated. The row must
    // be named as a contract violation instead; a fenced
    // example row states nothing and a coherent queue still
    // validates.
    let head = "# Active Task\n\n## Active Ticket\n- **id:** none\n\n## Queue\n| order | id | title | status | effort | depends_on |\n|------:|----|-------|--------|--------|------------|\n";
    for (label, row, needle) in [
        ("short row", "| 2 | T-502 | Other | pending |\n", "T-502"),
        (
            "surplus row",
            "| 2 | T-502 | Other | pending | S | none | extra |\n",
            "T-502",
        ),
        (
            "non-numeric order",
            "| two | T-502 | Other | pending | S | none |\n",
            "T-502",
        ),
        (
            "id outside ticket shape",
            "| 2 | t-502 | Other | pending | S | none |\n",
            "t-502",
        ),
    ] {
        let raw = format!("{head}| 1 | T-501 | Done thing | done | S | none |\n{row}");
        let p = parse_active_task(&raw);
        assert_eq!(p.queue.len(), 1, "{label}: unbound row must state no row");
        let v = validate_contract(&p)
            .unwrap_or_else(|| panic!("{label}: dropped stated row validated coherent"));
        assert!(
            v.contains(needle) && v.contains("Queue"),
            "{label}: violation must name the stated row, got: {v}"
        );
    }

    // A malformed header (a duplicated column) leaves every
    // row under it unbound; the first such row is named
    // instead of the table reading as an empty queue.
    let malformed = "# Active Task\n\n## Active Ticket\n- **id:** none\n\n## Queue\n| order | id | title | status | effort | effort |\n|------:|----|-------|--------|--------|--------|\n| 1 | T-501 | Thing | pending | S | none |\n";
    let p = parse_active_task(malformed);
    assert!(p.queue.is_empty());
    let v = validate_contract(&p).expect("rows under a malformed header must fail closed");
    assert!(v.contains("T-501"), "got: {v}");

    // Survivors: the coherent queue alone, and a fenced
    // example of a malformed row, state no violation.
    let coherent = format!("{head}| 1 | T-501 | Done thing | done | S | none |\n");
    assert_eq!(validate_contract(&parse_active_task(&coherent)), None);
    let fenced = format!("{coherent}\n```\n| 2 | T-502 | Other | pending |\n```\n");
    assert_eq!(validate_contract(&parse_active_task(&fenced)), None);
}

#[test]
fn large_stated_state_parses_in_linear_time_instead_of_hanging() {
    // ADR-458: a stranger-seeded active_task.md well under
    // the 16 MiB state cap hung every first-touch surface
    // (status, doctor, desktop load) for tens of seconds in
    // a debug build: the ticket-heading census, the Queue
    // duplicate and dependency checks, and the HTML element
    // scan each rescanned what they had already read, so
    // cost grew with the square of the stated rows,
    // headings, and tags. The same shapes must parse and
    // validate with the same verdicts, in linear time.
    let started = std::time::Instant::now();

    // 10,000 done Queue rows under a none pointer validate
    // coherent; the duplicate id/order scan was quadratic.
    let mut queue = String::from(
        "# Active Task\n\n## Active Ticket\n- **id:** none\n\n## Queue\n| order | id | title | status | effort | depends_on |\n|------:|----|-------|--------|--------|------------|\n",
    );
    for n in 1..=10_000 {
        queue.push_str(&format!("| {n} | T-{n} | Thing | done | S | none |\n"));
    }
    let parsed = parse_active_task(&queue);
    assert_eq!(parsed.queue.len(), 10_000);
    assert_eq!(validate_contract(&parsed), None);

    // The first duplicate stated still refuses by name, in
    // statement order, exactly as the pairwise scan named it.
    let mut dup = queue.clone();
    dup.push_str("| 10001 | T-7 | Again | done | S | none |\n");
    let violation = validate_contract(&parse_active_task(&dup)).expect("duplicate id refuses");
    assert!(violation.contains("duplicate id T-7"), "got: {violation}");

    // 20,000 distinct ticket headings beside their Queue
    // rows state no ambiguity (ADR-504: a heading no row
    // states is an orphan section); the census membership
    // scan was quadratic.
    let mut headings = String::from(
        "# Active Task\n\n## Active Ticket\n- **id:** none\n\n## Queue\n| order | id | title | status | effort | depends_on |\n|------:|----|-------|--------|--------|------------|\n",
    );
    for n in 1..=20_000 {
        headings.push_str(&format!("| {n} | T-{n} | Thing | done | S | none |\n"));
    }
    for n in 1..=20_000 {
        headings.push_str(&format!("## Ticket T-{n}\n"));
    }
    let parsed = parse_active_task(&headings);
    assert!(
        parsed.ambiguities.is_empty(),
        "got: {:?}",
        parsed.ambiguities
    );

    // One line of 20,000 open elements closed by a name
    // that matches none of them: the closing-tag stack
    // search and the code-span prefix scan were quadratic.
    // The unclosed elements mask to the end, fail-closed,
    // so no contract structure is read from the line.
    let tags = format!(
        "{}## Queue\n",
        "<div> ".repeat(20_000) + &"</span> ".repeat(20_000)
    );
    let parsed = parse_active_task(&tags);
    assert!(parsed.queue.is_empty());

    assert!(
        started.elapsed() < std::time::Duration::from_secs(10),
        "large stated state took {:?}; a quadratic scan is back",
        started.elapsed()
    );
}
