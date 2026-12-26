//! Project initialization, template application, and pristine state reset.
//! Native Rust implementation of `reset-template-state.js` and `bin/cli.js`.

use std::fs;
use std::path::Path;

use crate::lock::acquire_task_lock;

pub const DEFAULT_ACTIVE_TASK: &str = r#"# Active Task Assignment Blueprint

## Wave
- **Name:** First Feature
- **Objective:** Define and deliver the first feature of this project. Replace this blueprint with your real task via 👑 Boss Mode.
- **Status:** awaiting_boss
- **User paste:** n/a - Boss has not scoped any tickets yet.

## Status Snapshot
- **current_ticket:** none
- **completed_tickets:** none
- **remaining_tickets:** none
- **resume_rule:** Open the explicit Active Ticket, read its `relay_notes`, and continue at the first step without successful verification evidence.

## Active Ticket
- **id:** none

## Queue
| order | id | title | status | effort | depends_on |
|------:|----|-------|--------|--------|------------|

(No tickets yet. 👑 Boss fills this table per `.ai/ticket_contract.md`.)
"#;

pub const DEFAULT_CURRENT_STATE: &str = r#"# Current Operational State
- **Active Milestone:** Project Initialization
- **Current Assignment:** none - awaiting first Boss blueprint.
- **Planning Status:** No tickets defined yet.
- **Implementation Status:** Not started.
- **Verification Status:** Nothing to verify yet.
- **Resume Anchor:** n/a - no active tickets.
- **Blockers:** None.
"#;

pub const DEFAULT_PROGRESS: &str = r#"# Project Progress

## Active Wave
- (none yet - 👑 Boss records the first wave here)

## Scope Guard
- (👑 Boss narrows this when the first wave is scoped)

## Historical Waves
- (empty)
"#;

pub const DEFAULT_SESSION_CONTEXT: &str = r#"# ⏳ Active Session Context Handoff
Last Session Status: Fresh template - no sessions yet.
Active Blockers: None
Next Immediate Action Step: Switch to 💬 Chat to shape your idea, or 👑 Boss to scope the first feature.
"#;

pub const DEFAULT_KNOWN_BUGS: &str = r#"# 🐞 Forensic Anomaly Log
No active anomalies detected. Code and Debug modes can append records directly here.
"#;

pub const DEFAULT_CHANGELOG: &str = r#"# Changelog (agent OS)
- Template initialized.
"#;

pub const DEFAULT_VERIFICATION: &str = r#"# Verification Record & Proven Baselines
Current Feature Proven: Base AI Operating System Initialized
Test Suites & Checks Executed:
[x] Template initialized with native Rust tooling.

Runtime Environment Specs:
Engine Host: Standalone Rust Engine
Persistence: None

Last Date Proven Working: never - nothing executed yet.
"#;

pub const DEFAULT_TICKET_CONTRACT: &str = r#"# Ticket Contract

## Purpose

Chat brainstorms → Boss emits S-sized machine-checkable micro-tickets → weak/cheap Code models execute one ticket per session. **Disk is source of truth.** Chat history is never required for correctness. When a model hits rate-limit or context death mid-ticket, the next session resumes from disk `relay_notes` — no replay needed.

## Ticket Schema

| Field | Rules |
|-------|-------|
| `id` | `T-NNN` (e.g. T-001) |
| `title` | Imperative verb phrase; one outcome |
| `status` | `pending` \| `in_progress` \| `blocked` \| `done` \| `failed` |
| `order` | Integer execution order |
| `depends_on` | Ticket id(s) or `none` |
| `effort` | Prefer `S`; if M/L, Boss must split before handoff |
| `files_allowed` | Explicit path list — **hard allowlist**; Code may only edit these |
| `files_forbidden` | Optional; default = everything not in allowlist |
| `context_inline` | Facts + short excerpts; never "as discussed" |
| `steps` | 3–12 steps; each step ends with verification command + expected result |
| `done_when` | Machine-checkable (commands, exit codes, greps) |
| `stop_when` | Escalate to Boss/Debug; no improvisation outside allowlist |
| `relay_notes` | Starts empty; Code appends durable per-step verification evidence |

**Hard rules:**
- The Queue is the complete ordered work list; it does not select work for Code.
- `## Active Ticket` is the sole execution pointer and contains exactly one `- **id:** T-NNN` entry while work remains.
- The pointed Queue row and ticket Meta must exist exactly once, use the same status and dependencies, have status `pending` or `in_progress`, and have every dependency `done`.
- When all Queue rows are `done`, the Active Ticket id must be `none`; `none` is invalid while work remains.
- Missing, duplicate, stale, blocked, failed, or contradictory state fails closed. Code stops and returns to Boss; it never infers or falls back to another Queue ticket.
- **Completion Gate:** a ticket may be marked `done` ONLY after every step has an exit-code-0 relay entry AND the resulting file still passes these consistency rules (pointer ↔ Queue ↔ Meta agree). If marking done would create inconsistent state, fix the state first — a broken `done` is worse than an honest `in_progress`.
- One ticket ≈ one weak-model session budget.
- No ticket may require whole-repo recon; only allowlisted files + named commands.
- Everything not in `files_allowed` is off-limits for edits.

## `active_task.md` Canonical Layout

Every Boss blueprint for Code uses this skeleton:

```markdown
# 🎯 Active Task Assignment Blueprint

## Wave
- **Name:** …
- **Objective:** … (one paragraph)
- **Status:** planning_complete
- **User paste:** `Execute active task`

## Status Snapshot
- **current_ticket:** T-001
- **completed_tickets:** none
- **remaining_tickets:** T-001
- **resume_rule:** Open the explicit Active Ticket, read its `relay_notes`, and continue at the first step without successful verification evidence.

## Active Ticket
- **id:** T-001

## Queue
| order | id | title | status | effort | depends_on |
|------:|----|-------|--------|--------|------------|
| 1 | T-001 | … | pending | S | none |

## Ticket T-001
### Meta
- **status:** pending
- **effort:** S
- **depends_on:** none
- **files_allowed:**
  - path/one
- **files_forbidden:** (default: all other paths)

### context_inline
…

### Steps
1. …
   - **Verify:** `command` → expected …
2. …

### done_when
- …

### stop_when
- …

### relay_notes
- (empty until Code runs)
```

## Relay Protocol

1. **Source of truth:** `.ai/active_task.md` only (plus files listed in the Active Ticket's allowlist). Optional read of this file if schema is unclear is not a substitute for the ticket body.
2. **On Code session start:**
   - Read `## Active Ticket`; do not scan the Queue to choose a ticket.
   - Validate the pointer, Queue row, ticket Meta, status, and dependencies against the hard rules. On any conflict, stop and return to Boss without editing production files.
   - If its synchronized status is `pending`, change both Queue and Meta status to `in_progress` in one edit.
   - Read `relay_notes`; resume at the first step without successful verification evidence.
3. **After each completed step:** append an entry to `relay_notes` before starting the next step. Every entry contains the step number, changed paths, exact verification command, exit code, and next step. Only exit code 0 advances the resume point.
4. **On ticket completion:** in one edit, append final evidence, mark Queue and Meta status `done`, point `## Active Ticket` to the next dependency-ready `pending` ticket, and refresh every Status Snapshot field. If no work remains, use Active Ticket id `none`.
5. **On STOP / rate-limit / context pressure:** preserve synchronized status, append the latest evidence and exact next step, then tell the user to switch to Code and say `Continue relay`. Use `Execute active task` for a fresh pending Active Ticket.
6. **Never** depend on chat history for correctness.

## Sample Ticket (EXAMPLE ONLY — not for execution)

```
## Status Snapshot
- **current_ticket:** T-999
- **completed_tickets:** none
- **remaining_tickets:** T-999
- **resume_rule:** Open the explicit Active Ticket, read its `relay_notes`, and continue at the first step without successful verification evidence.

## Active Ticket
- **id:** T-999

## Queue
| order | id | title | status | effort | depends_on |
|------:|----|-------|--------|--------|------------|
| 1 | T-999 | Record the Current Relay | pending | S | none |

## Ticket T-999
### Meta
- **status:** pending
- **effort:** S
- **depends_on:** none
- **files_allowed:**
  - .ai/current_state.md
- **files_forbidden:** (default: all other paths)

### context_inline
current_state.md tracks the active milestone and blocked-on field.
The file uses YAML-like frontmatter with a "Blocked On:" line.

### Steps
1. Read `.ai/current_state.md` and find the "Blocked On:" line.
   - **Verify:** `findstr "Blocked On:" .ai\current_state.md` → non-empty output
2. Append a new line after "Blocked On:" that reads: "Relay: T-999 in progress".
   - **Verify:** `findstr "Relay:" .ai\current_state.md` → "Relay: T-999 in progress"
3. Update the Queue row for T-999 to status "done".
   - **Verify:** `findstr "T-999" .ai\active_task.md` → status "done"

### done_when
- `findstr "Relay:" .ai\current_state.md` exits 0
- Queue row for T-999 shows "done"

### stop_when
- current_state.md is not in files_allowed
- Need to modify any file outside .ai/current_state.md

### relay_notes
- (empty until Code runs)
```
"#;

pub const DEFAULT_PROJECT_CONFIG: &str = r#"# ⚙️ Static Project Configuration Metadata

## Stack Configuration
- Project Name: CHANGE_ME_PROJECT_NAME
- Primary Language: (not set yet — 👑 Boss records it when scoping the first feature)
- Core Framework: (none yet)
- Storage Engine: (none yet)
- Package Manager: (none yet)

## Environment Parameters
- Local Base URL: (none yet)
- Repository Host: (not set yet — 👑 Boss records it when the repo is published)
- Source Root: ./

> Note: this project was bootstrapped with the default Vibe Assembly template set.
> Fill in the remaining values when scoping your first feature with 👑 Boss.
"#;

pub const DEFAULT_PROJECT_OVERVIEW: &str = r#"# 📝 Project Overview
Core Vision: CHANGE_ME_PROJECT_NAME — (👑 Boss records the one-line vision when scoping the first feature)
Target Core Features:
- [ ] (first feature — 👑 Boss scopes it into .ai/active_task.md)
Strategic Non-Goals: (none recorded yet)
"#;

pub fn pristine_template_files() -> Vec<(&'static str, &'static str)> {
    vec![
        ("active_task.md", DEFAULT_ACTIVE_TASK),
        ("current_state.md", DEFAULT_CURRENT_STATE),
        ("progress.md", DEFAULT_PROGRESS),
        ("session_context.md", DEFAULT_SESSION_CONTEXT),
        ("known_bugs.md", DEFAULT_KNOWN_BUGS),
        ("changelog.md", DEFAULT_CHANGELOG),
        ("verification.md", DEFAULT_VERIFICATION),
    ]
}

/// Files `init_workspace` writes on top of the pristine set: durable
/// contract/configuration documents that Boss and Code read but that are
/// not volatile state. `reset_template_state` deliberately does NOT
/// rewrite these — reset restores volatile state only and must never
/// clobber durable, template-seeded files (project configuration above
/// all). A named template's own seeded copies, applied after these
/// defaults, win over them.
/// The repo's curated model-knowledge base, embedded so `init` can seed
/// it into fresh workspaces. Without it the `models` command fails on a
/// fresh workspace (the offline allocator has nothing to read), which is
/// exactly what an agent hitting a fresh workspace sees first.
pub const DEFAULT_MODEL_KNOWLEDGE: &str = include_str!("../../../.ai/model_knowledge.json");

pub fn init_seed_files() -> Vec<(&'static str, &'static str)> {
    let mut files = pristine_template_files();
    files.push(("ticket_contract.md", DEFAULT_TICKET_CONTRACT));
    files.push(("project_config.md", DEFAULT_PROJECT_CONFIG));
    files.push(("project_overview.md", DEFAULT_PROJECT_OVERVIEW));
    files.push(("model_knowledge.json", DEFAULT_MODEL_KNOWLEDGE));
    files
}

/// Reset volatile .ai/ state to pristine template defaults while holding
/// the single-writer task lock to preserve ADR-007. The
/// unguarded entry point is the forced form; the CLI binds
/// the guarded one so stated content is never destroyed
/// unstated (ADR-445).
pub fn reset_template_state(project_dir: &Path) -> Result<(), String> {
    reset_template_state_guarded(project_dir, true).map(|_| ())
}

/// Guarded reset (ADR-445): a stated state file whose
/// contents differ from the pristine template, the ticket
/// queue and the prior-art archive among them, refuses the
/// whole reset without `force`, naming each differing file,
/// because the bare reset destroyed that content and
/// reported a bare ok naming none of it. Pristine and
/// missing files reset without force. Returns every file
/// reset, as `.ai/<name>`, so success states its scope.
pub fn reset_template_state_guarded(
    project_dir: &Path,
    force: bool,
) -> Result<Vec<String>, String> {
    let ai_dir = project_dir.join(".ai");
    if !ai_dir.is_dir() {
        return Err(format!(
            "No .ai/ directory found in {}",
            project_dir.display()
        ));
    }

    let lock = acquire_task_lock(project_dir, "reset-template-state")?;
    // ADR-187: preflight every target before writing any, so a
    // hostile shape (a state file swapped for a symlink out of
    // the workspace, or a directory in its place) refuses the
    // whole reset instead of following the link or leaving a
    // half-reset .ai/. Writes are atomic (mode-preserving).
    for (filename, _) in pristine_template_files() {
        let p = ai_dir.join(filename);
        if let Ok(meta) = fs::symlink_metadata(&p) {
            if meta.file_type().is_symlink() || !meta.is_file() {
                return Err(format!(
                    "Refusing to reset {}: it is not a regular file (symlink or directory in its place); nothing was written.",
                    p.display()
                ));
            }
        }
    }
    if !force {
        // ADR-445: judge every stated file before writing
        // any. A length mismatch already proves difference,
        // so a huge stated file is never slurped to prove
        // it; an equal-length file is read whole (the
        // template bounds that read) and compared byte for
        // byte. An unreadable stated file differs by
        // definition: its content cannot bind as pristine.
        let mut differing: Vec<String> = Vec::new();
        for (filename, content) in pristine_template_files() {
            let p = ai_dir.join(filename);
            let Ok(meta) = fs::symlink_metadata(&p) else {
                continue;
            };
            let differs = meta.len() != content.len() as u64
                || fs::read(&p)
                    .map(|bytes| bytes != content.as_bytes())
                    .unwrap_or(true);
            if differs {
                differing.push(format!(".ai/{filename}"));
            }
        }
        if !differing.is_empty() {
            return Err(format!(
                "Refusing to reset stated state that differs from the pristine template: {}; \
                 reset would overwrite that content, the ticket queue and archive among it. \
                 Pass --force to overwrite it anyway; nothing was written.",
                differing.join(", ")
            ));
        }
    }
    let mut reset: Vec<String> = Vec::new();
    for (filename, content) in pristine_template_files() {
        let p = ai_dir.join(filename);
        crate::runtime::AtomicStateSync::write_atomic(&p, content.as_bytes())
            .map_err(|e| format!("Failed to reset {}: {e}", p.display()))?;
        reset.push(format!(".ai/{filename}"));
    }
    lock.release();
    Ok(reset)
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct TemplateInfo {
    pub name: String,
    pub description: String,
    pub entry: String,
}

pub fn load_template_catalog(templates_dir: &Path) -> Vec<TemplateInfo> {
    let catalog_path = templates_dir.join("catalog.json");
    // ADR-212: bounded regular-file read; a symlinked/FIFO/
    // huge catalog is no catalog, never a hang or OOM.
    // ADR-214: growth-capped too, not metadata-then-slurp.
    let bounded = crate::router::read_bounded_text(&catalog_path, 1024 * 1024).ok();
    if let Some(c) = bounded.as_deref().map(crate::router::strip_one_bom) {
        #[derive(serde::Deserialize)]
        struct Cat {
            templates: Vec<TemplateInfo>,
        }
        if let Ok(cat) = serde_json::from_str::<Cat>(c) {
            // ADR-257: a repeated object key (an unknown field
            // the typed shape drops, escaped spelling likewise)
            // or one template name stated twice (case variants
            // collide on case-insensitive filesystems) makes
            // the catalog ambiguous about which entry a name
            // means; an ambiguous catalog is no catalog, the
            // same refusal a malformed one already got.
            let mut names: std::collections::HashSet<String> = std::collections::HashSet::new();
            let duplicate_name = cat
                .templates
                .iter()
                .any(|template| !names.insert(template.name.to_ascii_lowercase()));
            if !duplicate_name && !crate::router_client::has_duplicate_keys(c) {
                return cat.templates;
            }
        }
    }
    Vec::new()
}

pub fn is_safe_project_name(name: &str) -> bool {
    if name.is_empty() || name == "." || name == ".." {
        return false;
    }
    if name.contains('/') || name.contains('\\') {
        return false;
    }
    // ADR-334: a name Windows cannot create as stated is not
    // safe on the launch platform. A trailing dot is stripped
    // by Windows, so `init foo.` created `foo` while the
    // printed next command said `cd foo.`; a reserved device
    // stem (`con`, `aux.txt`, `com1`) and a name past the
    // 255-byte component limit failed inside create_dir_all
    // with a raw OS error and no next_action. The stem binds
    // with any extension and any case; ordinary dotted names
    // (`app.test`, `console`) survive.
    if name.len() > 255 || name.ends_with('.') {
        return false;
    }
    // ADR-375: a leading hyphen creates a directory the
    // printed next command cannot enter as stated (`cd -`
    // goes to the previous directory, `cd --` goes home,
    // `cd -foo` is an option error), and the name `.ai`
    // plants the workspace marker in the parent directory,
    // so the parent then reads as a broken workspace. The
    // marker name binds in any case, as on the
    // case-insensitive launch platform. Ordinary hyphenated
    // and dotted names (`my-app`, `.hidden`) survive.
    if name.starts_with('-') || name.eq_ignore_ascii_case(".ai") {
        return false;
    }
    let stem = name.split('.').next().unwrap_or(name).to_ascii_lowercase();
    let reserved = matches!(stem.as_str(), "con" | "prn" | "aux" | "nul")
        || ((stem.starts_with("com") || stem.starts_with("lpt"))
            && stem.len() == 4
            && stem.as_bytes()[3].is_ascii_digit());
    if reserved {
        return false;
    }
    name.chars()
        .all(|c| c.is_ascii_alphanumeric() || c == '.' || c == '_' || c == '-')
}

/// A planned template copy (ADR-218): every source and
/// destination shape is proven before any byte lands, so a
/// refusal is whole. `init_workspace` runs the same plan
/// before seeding `.ai/`, so a hostile template cannot leave
/// a half-initialised workspace behind either.
enum TemplateSource {
    File(std::path::PathBuf),
    Embedded(&'static str),
}

struct TemplatePlan {
    app_files: Vec<(TemplateSource, std::path::PathBuf)>,
    seed_files: Vec<(TemplateSource, std::path::PathBuf)>,
    target_ai: std::path::PathBuf,
}

/// The starters shipped in the binary (ADR-362), embedded
/// from the same `templates/` files a checkout copies, the
/// way the model-knowledge seed already is: an installed
/// binary outside a repository checkout used to refuse
/// `init site --template website` because ./templates was
/// the only place a shipped name could resolve.
pub const SHIPPED_TEMPLATE_NAMES: &[&str] = &["planner", "todo", "website"];

fn shipped_template_files(template_name: &str) -> Option<Vec<(&'static str, &'static str)>> {
    let files: &[(&str, &str)] = match template_name {
        "planner" => &[
            (
                "app/index.html",
                include_str!("../../../templates/planner/app/index.html"),
            ),
            (
                "app/style.css",
                include_str!("../../../templates/planner/app/style.css"),
            ),
            (
                "app/app.js",
                include_str!("../../../templates/planner/app/app.js"),
            ),
            (
                ".ai/project_config.md",
                include_str!("../../../templates/planner/.ai/project_config.md"),
            ),
            (
                ".ai/project_overview.md",
                include_str!("../../../templates/planner/.ai/project_overview.md"),
            ),
        ],
        "todo" => &[
            (
                "app/index.html",
                include_str!("../../../templates/todo/app/index.html"),
            ),
            (
                "app/style.css",
                include_str!("../../../templates/todo/app/style.css"),
            ),
            (
                "app/app.js",
                include_str!("../../../templates/todo/app/app.js"),
            ),
            (
                ".ai/project_config.md",
                include_str!("../../../templates/todo/.ai/project_config.md"),
            ),
            (
                ".ai/project_overview.md",
                include_str!("../../../templates/todo/.ai/project_overview.md"),
            ),
        ],
        "website" => &[
            (
                "app/index.html",
                include_str!("../../../templates/website/app/index.html"),
            ),
            (
                "app/style.css",
                include_str!("../../../templates/website/app/style.css"),
            ),
            (
                ".ai/project_config.md",
                include_str!("../../../templates/website/.ai/project_config.md"),
            ),
            (
                ".ai/project_overview.md",
                include_str!("../../../templates/website/.ai/project_overview.md"),
            ),
        ],
        _ => return None,
    };
    Some(files.to_vec())
}

/// Refuse a path that exists as a symlink or a non-directory
/// where a real directory is required (ADR-218): the
/// destination roots (`app/`, `.ai/`) and the template source
/// roots were the unchecked components, so a seeded
/// `app -> /outside` copied template files out of the
/// workspace and a symlinked template `app/` pulled outside
/// content in. Absent is fine; the copy creates it.
fn refuse_symlink_or_non_dir(path: &Path, what: &str) -> Result<(), String> {
    match fs::symlink_metadata(path) {
        Ok(meta) if meta.file_type().is_symlink() || !meta.is_dir() => Err(format!(
            "{what} {} is a symlink or not a directory; refusing the whole template, nothing was written. next_action: replace it with a real directory or retry without --template.",
            path.display()
        )),
        _ => Ok(()),
    }
}

/// Plan one template (ADR-362): a stated templates dir binds
/// alone, so a shipped name it does not hold refuses instead
/// of falling back. With no stated dir, a `./templates`
/// directory holding the name (a checkout, or the operator's
/// own starters) binds as before, hostile shapes included;
/// only its absence reaches the embedded shipped starters,
/// so an installed binary needs no checkout. An unknown name
/// refuses naming the shipped set.
fn plan_project_template(
    template_name: &str,
    templates_dir: Option<&Path>,
    project_dir: &Path,
) -> Result<TemplatePlan, String> {
    if let Some(dir) = templates_dir {
        return plan_filesystem_template(template_name, dir, project_dir);
    }
    let default_dir = Path::new("templates");
    if fs::symlink_metadata(default_dir.join(template_name)).is_ok() {
        return plan_filesystem_template(template_name, default_dir, project_dir);
    }
    plan_embedded_template(template_name, project_dir)
}

fn plan_embedded_template(template_name: &str, project_dir: &Path) -> Result<TemplatePlan, String> {
    if !is_safe_project_name(template_name) {
        return Err(format!(
            "Template '{template_name}' is not a plain template name. next_action: retry without --template, or name a directory inside the templates dir; nothing was written."
        ));
    }
    let Some(files) = shipped_template_files(template_name) else {
        return Err(format!(
            "Template '{template_name}' not found. Shipped templates: {}. next_action: retry with a shipped name, without --template, or point --templates-dir at the directory holding it; nothing was written.",
            SHIPPED_TEMPLATE_NAMES.join(", ")
        ));
    };
    // The same destination preflight as a filesystem
    // template: an in-place init must never clobber the
    // user's app/, and a seeded app/ or .ai/ symlink must
    // not redirect a write out of the workspace.
    let app_dst = project_dir.join("app");
    let target_ai = project_dir.join(".ai");
    refuse_symlink_or_non_dir(&app_dst, "Destination app directory")?;
    refuse_symlink_or_non_dir(&target_ai, "Destination .ai directory")?;
    let mut app_files = Vec::new();
    let mut seed_files = Vec::new();
    for (relative, content) in files {
        let dst = project_dir.join(relative);
        if relative.starts_with("app/") {
            if fs::symlink_metadata(&dst).is_ok() {
                return Err(format!(
                    "Template file {relative} would overwrite the existing {}; refusing to clobber it, nothing was written. next_action: move the existing file aside or retry without --template.",
                    dst.display()
                ));
            }
            app_files.push((TemplateSource::Embedded(content), dst));
        } else {
            if let Ok(meta) = fs::symlink_metadata(&dst) {
                if meta.file_type().is_symlink() || !meta.is_file() {
                    return Err(format!(
                        "Template seed destination {} is a symlink or not a regular file; refusing the whole template, nothing was written.",
                        dst.display()
                    ));
                }
            }
            seed_files.push((TemplateSource::Embedded(content), dst));
        }
    }
    Ok(TemplatePlan {
        app_files,
        seed_files,
        target_ai,
    })
}

fn plan_filesystem_template(
    template_name: &str,
    templates_dir: &Path,
    project_dir: &Path,
) -> Result<TemplatePlan, String> {
    // ADR-187: the name is one directory name, never a path —
    // enforced here too, not only in init_workspace, so a direct
    // caller cannot point the copy outside the templates dir.
    if !is_safe_project_name(template_name) {
        return Err(format!(
            "Template '{template_name}' is not a plain template name. next_action: retry without --template, or name a directory inside the templates dir; nothing was written."
        ));
    }
    let src = templates_dir.join(template_name);
    refuse_symlink_or_non_dir(&src, "Template directory")?;
    if !src.is_dir() {
        return Err(format!(
            "Template '{}' not found at {}. next_action: retry without --template, or point --templates-dir at the directory holding it; nothing was written.",
            template_name,
            src.display()
        ));
    }

    // ADR-377: only `app/` files and `.ai/` seeds copy, so an
    // entry outside those two roots (a stranger's top-level
    // `index.html`, a `src/` tree, a README) used to be
    // silently dropped while init reported success. Refuse
    // whole naming the entry and the copied shape instead.
    // Sorted so the named entry is deterministic.
    let mut top_level: Vec<String> = Vec::new();
    let entries =
        fs::read_dir(&src).map_err(|e| format!("Failed to read dir {}: {}", src.display(), e))?;
    for entry in entries {
        let entry = entry.map_err(|e| e.to_string())?;
        top_level.push(entry.file_name().to_string_lossy().into_owned());
    }
    top_level.sort();
    for name in &top_level {
        if name != "app" && name != ".ai" {
            return Err(format!(
                "Template '{template_name}' holds '{name}' outside the copied roots; only app/ files and .ai/ seed files copy, so '{name}' would be silently dropped. next_action: move template files under app/ (and workspace seeds under .ai/), or retry without --template; nothing was written."
            ));
        }
    }

    // Preflight the whole app tree before copying any of it:
    // symlinks (a template link must not pull outside content
    // in), depth, entry count, and destination shapes (an
    // in-place init must never clobber the user's app/, and a
    // seeded app/ symlink must not redirect the copy out).
    let app_src = src.join("app");
    let app_dst = project_dir.join("app");
    refuse_symlink_or_non_dir(&app_src, "Template app directory")?;
    let mut app_files: Vec<(TemplateSource, std::path::PathBuf)> = Vec::new();
    if app_src.is_dir() {
        refuse_symlink_or_non_dir(&app_dst, "Destination app directory")?;
        let mut examined = 0usize;
        collect_template_copy(&app_src, &app_dst, 0, &mut examined, &mut app_files)?;
    }
    // Same preflight for the .ai seeds: regular files only, no
    // symlinks, destination root and each seed destination
    // proven before the app copy lands (the old copy-time
    // symlink check refused only after app files were in).
    let seed_ai = src.join(".ai");
    let target_ai = project_dir.join(".ai");
    refuse_symlink_or_non_dir(&seed_ai, "Template .ai directory")?;
    let mut seed_files: Vec<(TemplateSource, std::path::PathBuf)> = Vec::new();
    if seed_ai.is_dir() {
        refuse_symlink_or_non_dir(&target_ai, "Destination .ai directory")?;
        let entries = fs::read_dir(&seed_ai)
            .map_err(|e| format!("Failed to read dir {}: {}", seed_ai.display(), e))?;
        for entry in entries {
            let entry = entry.map_err(|e| e.to_string())?;
            let ft = entry.file_type().map_err(|e| e.to_string())?;
            if ft.is_symlink() || !ft.is_file() {
                return Err(format!(
                    "Template seed {} is not a regular file; refusing the whole template, nothing was written.",
                    entry.path().display()
                ));
            }
            let dst = target_ai.join(entry.file_name());
            if let Ok(meta) = fs::symlink_metadata(&dst) {
                if meta.file_type().is_symlink() || !meta.is_file() {
                    return Err(format!(
                        "Template seed destination {} is a symlink or not a regular file; refusing the whole template, nothing was written.",
                        dst.display()
                    ));
                }
            }
            seed_files.push((TemplateSource::File(entry.path()), dst));
        }
    }
    // ADR-377: a template carrying no copied file at all is
    // empty, not a plain workspace wearing its name.
    if app_files.is_empty() && seed_files.is_empty() {
        return Err(format!(
            "Template '{template_name}' is empty: it holds no app/ file and no .ai/ seed file to copy. next_action: put template files under app/ (and workspace seeds under .ai/), or retry without --template; nothing was written."
        ));
    }
    Ok(TemplatePlan {
        app_files,
        seed_files,
        target_ai,
    })
}

pub fn apply_project_template(
    template_name: &str,
    templates_dir: Option<&Path>,
    project_dir: &Path,
) -> Result<(), String> {
    let plan = plan_project_template(template_name, templates_dir, project_dir)?;
    let write_one = |from: &TemplateSource, to: &Path| -> Result<(), String> {
        match from {
            TemplateSource::File(path) => fs::copy(path, to)
                .map(|_| ())
                .map_err(|e| format!("Failed to copy file {}: {}", path.display(), e)),
            TemplateSource::Embedded(content) => fs::write(to, content)
                .map_err(|e| format!("Failed to write file {}: {}", to.display(), e)),
        }
    };
    for (from, to) in &plan.app_files {
        if let Some(parent) = to.parent() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("Failed to create dir {}: {}", parent.display(), e))?;
        }
        write_one(from, to)?;
    }
    if !plan.seed_files.is_empty() {
        fs::create_dir_all(&plan.target_ai)
            .map_err(|e| format!("Failed to create dir {}: {}", plan.target_ai.display(), e))?;
        for (from, to) in &plan.seed_files {
            write_one(from, to)?;
        }
    }
    Ok(())
}

/// Template app-tree caps: a template nested deeper than the
/// depth cap, or carrying more entries than the entry cap, is
/// hostile or broken, and unbounded recursion/allocation on
/// it would overflow the stack or memory instead of refusing.
const MAX_TEMPLATE_DEPTH: usize = 32;
const MAX_TEMPLATE_ENTRIES: usize = 100_000;

fn collect_template_copy(
    src: &Path,
    dst: &Path,
    depth: usize,
    examined: &mut usize,
    plan: &mut Vec<(TemplateSource, std::path::PathBuf)>,
) -> Result<(), String> {
    if depth > MAX_TEMPLATE_DEPTH {
        return Err(format!(
            "Template tree under {} is nested over {MAX_TEMPLATE_DEPTH} levels; refusing the whole template, nothing was written.",
            src.display()
        ));
    }
    let entries =
        fs::read_dir(src).map_err(|e| format!("Failed to read dir {}: {}", src.display(), e))?;
    for entry in entries {
        *examined += 1;
        if *examined > MAX_TEMPLATE_ENTRIES {
            return Err(format!(
                "Template tree under {} carries over {MAX_TEMPLATE_ENTRIES} entries; refusing the whole template, nothing was written.",
                src.display()
            ));
        }
        let entry = entry.map_err(|e| e.to_string())?;
        let ft = entry.file_type().map_err(|e| e.to_string())?;
        let src_path = entry.path();
        let dst_path = dst.join(entry.file_name());
        if ft.is_symlink() {
            return Err(format!(
                "Template entry {} is a symlink; refusing the whole template, nothing was written.",
                src_path.display()
            ));
        } else if ft.is_dir() {
            if fs::symlink_metadata(&dst_path)
                .map(|m| !m.is_dir())
                .unwrap_or(false)
            {
                return Err(format!(
                    "Template directory {} would replace the existing non-directory {}; refusing, nothing was written.",
                    src_path.display(),
                    dst_path.display()
                ));
            }
            collect_template_copy(&src_path, &dst_path, depth + 1, examined, plan)?;
        } else if ft.is_file() {
            if fs::symlink_metadata(&dst_path).is_ok() {
                return Err(format!(
                    "Template file {} would overwrite the existing {}; refusing to clobber it, nothing was written. next_action: move the existing file aside or retry without --template.",
                    src_path.display(),
                    dst_path.display()
                ));
            }
            plan.push((TemplateSource::File(src_path), dst_path));
        } else {
            return Err(format!(
                "Template entry {} is not a regular file or directory; refusing the whole template, nothing was written.",
                src_path.display()
            ));
        }
    }
    Ok(())
}

pub fn init_metadata(project_name: &str, project_dir: &Path) {
    // ADR-212: bounded, symlink-refusing read/write; a seeded
    // symlinked config/overview must not be read from or
    // truncated outside the new workspace.
    for name in ["project_config.md", "project_overview.md"] {
        if let Ok(Some(c)) =
            crate::router::read_ai_text(project_dir, name, crate::router::AI_STATE_MAX_BYTES)
        {
            let updated = c.replace("CHANGE_ME_PROJECT_NAME", project_name);
            let _ = crate::router::write_ai_text(
                project_dir,
                name,
                &updated,
                crate::router::AI_STATE_MAX_BYTES,
            );
        }
    }
}

/// `init .` (or `init ./`): initialise the current directory in
/// place instead of creating a new one (ADR-163). Cold-drive
/// agents guessed this twice (waves 76-77): a stranger standing
/// in an existing project directory reaches for `init .` first,
/// the way `git init` works.
pub fn is_current_dir_init(name: &str) -> bool {
    name == "." || name == "./"
}

/// Project name for an in-place init: the directory's own name,
/// reduced to the safe-name alphabet; `workspace` when nothing
/// usable remains (filesystem root, punctuation-only names).
fn derived_project_name(project_dir: &Path) -> String {
    let base = fs::canonicalize(project_dir)
        .ok()
        .and_then(|p| p.file_name().map(|n| n.to_string_lossy().into_owned()))
        .unwrap_or_default();
    let cleaned: String = base
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '.' || c == '_' || c == '-' {
                c
            } else {
                '-'
            }
        })
        .collect();
    let cleaned = cleaned.trim_matches(|c| c == '.' || c == '-');
    if is_safe_project_name(cleaned) {
        cleaned.to_string()
    } else {
        "workspace".to_string()
    }
}

pub fn init_workspace(
    project_dir: &Path,
    project_name: &str,
    template: Option<&str>,
    templates_dir: Option<&Path>,
) -> Result<(), String> {
    let in_place = is_current_dir_init(project_name);
    if !in_place && !is_safe_project_name(project_name) {
        return Err(format!(
            "Invalid project name '{}'. Allowed: letters, numbers, dots, underscores, hyphens (not '..', not '.ai', no leading hyphen, not a reserved device name like `con`/`aux`/`nul`/`com1`, no trailing dot, at most 255 bytes). next_action: retry as `init <name>` with a new directory name like `my-project`, or `init .` to initialise the current directory in place.",
            project_name
        ));
    }

    // ADR-179/217: validate the whole template plan before
    // writing anything. A bogus `--template` on a new project
    // used to create the directory and seed `.ai/`, then fail
    // — leaving a partial workspace whose retry refused as
    // "already exists"; a hostile destination shape (seeded
    // `app/`/`.ai/` symlink) must refuse just as early.
    // ADR-362: a stated template binds whether or not a
    // templates dir was stated; with no dir the shipped
    // starters resolve from the binary, never drop silently.
    if let Some(t_name) = template {
        plan_project_template(t_name, templates_dir, project_dir)?;
    }

    if in_place {
        // Fail closed: in-place init seeds `.ai/` into a directory
        // the user already has, so it must never clobber an
        // existing `.ai/` (workspace or not), and a bad template
        // must refuse before anything is written.
        if !project_dir.is_dir() {
            return Err(format!(
                "Current directory '{}' does not exist. next_action: cd into an existing directory and retry `init .`, or use `init <name>` to create a new one.",
                project_dir.display()
            ));
        }
        // ADR-218: any existing .ai shape refuses, dangling
        // symlink included — `exists()` read it as absent and
        // seeding followed it outside the workspace.
        if let Ok(meta) = project_dir.join(".ai").symlink_metadata() {
            // ADR-376: the prescription names the stated
            // target, never "here": under a stated --root
            // elsewhere the caller does not stand in it.
            // ADR-477: a marker that is not a directory is
            // named by its shape; claiming a `.ai/`
            // directory is already there sent the caller
            // to a doctor that read the marker as absent
            // and prescribed this same init.
            if meta.is_dir() && !meta.file_type().is_symlink() {
                return Err(format!(
                    "'{}' already has a .ai/ directory; refusing to overwrite it. next_action: run `doctor` in '{}' if it is already a workspace, or move the existing .ai/ aside and retry `init .`.",
                    project_dir.display(),
                    project_dir.display()
                ));
            }
            let shape = if meta.file_type().is_symlink() {
                if project_dir.join(".ai").exists() {
                    "a symlink, not a directory"
                } else {
                    "a dangling symlink, not a directory"
                }
            } else if meta.is_file() {
                "a regular file, not a directory"
            } else {
                "not a directory"
            };
            return Err(format!(
                "'{}' has a broken .ai marker: it is {shape}; refusing to overwrite it. next_action: inspect '{}/.ai', move it aside or remove it, then retry `init .`.",
                project_dir.display(),
                project_dir.display()
            ));
        }
        // ADR-500: a case-variant marker (`.AI`) states a
        // workspace that cannot bind under that name;
        // seeding a canonical `.ai/` beside it forked the
        // stated state into a second, empty workspace.
        if let Some(marker) = crate::state::case_variant_ai_marker(project_dir) {
            return Err(format!(
                "'{}' has a case-variant workspace marker at '{}': it is not `.ai`, so no workspace binds there; refusing to seed a second `.ai/` beside the stated state. next_action: rename '{}' to '{}/.ai' to bind the stated workspace, then run `doctor` in '{}'; or move it aside and retry `init .` for a fresh workspace. Nothing was written.",
                project_dir.display(),
                marker.display(),
                marker.display(),
                project_dir.display(),
                project_dir.display()
            ));
        }
    } else if project_dir.exists() || project_dir.symlink_metadata().is_ok() {
        // Wave-92 bug hunt: a regular file (or dangling symlink)
        // at the target got the directory message, whose fix
        // (`init .` inside it, `cd` into it) is impossible to
        // follow. Name what is actually there.
        if project_dir.is_dir() {
            // ADR-376: enter the stated target, never the bare
            // name: under a stated --root elsewhere the bare
            // name names a directory the caller does not have.
            return Err(format!(
                "Directory '{}' already exists. next_action: choose another name, run `init .` inside it to initialise it in place, or `cd \"{}\"` and run `doctor` if it is already a workspace.",
                project_dir.display(),
                project_dir.display()
            ));
        }
        return Err(format!(
            "'{}' already exists and is not a directory. next_action: choose another name for `init <name>`, or move that file aside first; nothing was written.",
            project_dir.display()
        ));
    } else {
        fs::create_dir_all(project_dir)
            .map_err(|e| format!("Could not create directory: {}", e))?;
    }

    let ai_dir = project_dir.join(".ai");
    fs::create_dir_all(&ai_dir).map_err(|e| format!("Could not create .ai directory: {}", e))?;

    // Write pristine state files plus the durable init seeds
    // (ticket contract, project config, project overview) so a fresh
    // workspace is complete enough to pass `doctor` before Boss runs.
    for (filename, content) in init_seed_files() {
        let p = ai_dir.join(filename);
        // ADR-187: a seed that cannot be written fails init
        // here, named — reporting success with missing seeds
        // left doctor to fail later with no cause stated.
        crate::runtime::AtomicStateSync::write_atomic(&p, content.as_bytes())
            .map_err(|e| format!("Failed to write seed {}: {e}", p.display()))?;
    }

    if let Some(t_name) = template {
        apply_project_template(t_name, templates_dir, project_dir)?;
    }

    let effective_name = if in_place {
        derived_project_name(project_dir)
    } else {
        project_name.to_string()
    };
    init_metadata(&effective_name, project_dir);

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validates_safe_project_names() {
        assert!(is_safe_project_name("my-app"));
        assert!(is_safe_project_name("app_123.test"));
        assert!(!is_safe_project_name(""));
        assert!(!is_safe_project_name("."));
        assert!(!is_safe_project_name(".."));
        assert!(!is_safe_project_name("foo/bar"));
        assert!(!is_safe_project_name("foo\\bar"));
        // ADR-163: the rejection itself carries both next steps.
        let err = init_workspace(Path::new("no-such-dir-xyz"), "..", None, None).unwrap_err();
        assert!(err.contains("next_action: retry as `init <name>`"), "{err}");
        assert!(err.contains("`init .`"), "{err}");
        // Wave-92 bug hunt: init onto an existing file must not
        // prescribe cd-ing into it.
        let file_dir = std::env::temp_dir().join(format!(
            "va-bootstrap-test-init-file-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&file_dir);
        fs::create_dir_all(&file_dir).unwrap();
        let file_path = file_dir.join("afile");
        fs::write(&file_path, "x").unwrap();
        let err = init_workspace(&file_path, "afile", None, None).unwrap_err();
        assert!(err.contains("not a directory"), "{err}");
        assert!(!err.contains("cd afile"), "{err}");
        let _ = fs::remove_dir_all(&file_dir);
        assert!(is_current_dir_init("."));
        assert!(is_current_dir_init("./"));
        assert!(!is_current_dir_init(".."));
    }

    #[test]
    fn reserved_and_uncreatable_project_names_fail_closed() {
        // ADR-334: the safe-name alphabet alone accepted names
        // Windows cannot create as stated, so a first-touch
        // `init con` or `init aux.txt` on the launch platform
        // failed inside create_dir_all with a raw OS error and
        // no next_action, `init foo.` created `foo` while the
        // printed next command said `cd foo.`, and a name past
        // the 255-byte component limit did the same. Reserved
        // device stems bind with any extension and any case,
        // a trailing dot refuses, and the length cap is named
        // by the same refusal. Ordinary dotted names survive.
        for name in [
            "con", "CON", "aux.txt", "Nul.md", "prn", "com1", "LPT9.log", "com0", "lpt0", "foo.",
            "...", "con.",
        ] {
            assert!(!is_safe_project_name(name), "{name} accepted");
        }
        assert!(!is_safe_project_name(&"a".repeat(256)));
        for name in ["console", "auxiliary", "com10", "lpt", "my-app", "app.test"] {
            assert!(is_safe_project_name(name), "{name} refused");
        }
        assert!(is_safe_project_name(&"a".repeat(255)));
        // The refusal carries the next step, before any write.
        let err = init_workspace(Path::new("no-such-dir-xyz"), "con", None, None).unwrap_err();
        assert!(err.contains("next_action: retry as `init <name>`"), "{err}");
    }

    #[test]
    fn unenterable_and_marker_project_names_fail_closed() {
        // ADR-375: a leading hyphen creates a directory the
        // printed next command cannot enter as stated (`cd -`
        // goes to the previous directory, `cd --` goes home,
        // `cd -foo` is an option error), and the name `.ai`
        // plants the workspace marker in the parent, so the
        // parent then reads as a broken workspace. Both refuse
        // before any write; ordinary hyphenated and dotted
        // names survive.
        for name in ["-", "--", "-foo", "-.x", ".ai", ".AI", ".Ai"] {
            assert!(!is_safe_project_name(name), "{name} accepted");
        }
        for name in ["my-app", "app.test", ".hidden", "ai", "a-i"] {
            assert!(is_safe_project_name(name), "{name} refused");
        }
        let err = init_workspace(Path::new("no-such-dir-xyz"), "-foo", None, None).unwrap_err();
        assert!(err.contains("no leading hyphen"), "{err}");
        assert!(err.contains("next_action: retry as `init <name>`"), "{err}");
    }

    #[test]
    fn duplicate_keys_or_names_in_template_catalog_yield_no_catalog() {
        // ADR-257: the template catalog parsed into a typed
        // shape, so a repeated unknown field was dropped
        // silently and two entries naming one template both
        // listed: a reader resolving the name to the first entry
        // and a reader resolving it to the last disagreed on
        // which description/entry the name meant, while the
        // catalog loaded as clean. An ambiguous catalog is no
        // catalog, the same refusal a malformed one already got.
        let dir = std::env::temp_dir().join(format!(
            "va-bootstrap-duplicate-catalog-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let load = |catalog: &str| {
            fs::write(dir.join("catalog.json"), catalog).unwrap();
            load_template_catalog(&dir)
        };
        // Clean catalogs load as before, unknown single fields
        // (the shipped `$comment`) included.
        let clean = load(
            r#"{"$comment":"starters","templates":[{"name":"todo","description":"d","entry":"app/index.html"}]}"#,
        );
        assert_eq!(clean.len(), 1);
        assert_eq!(clean[0].name, "todo");
        for catalog in [
            // Repeated unknown field, top level and per entry.
            r#"{"$comment":"a","$comment":"b","templates":[{"name":"todo","description":"d","entry":"app/index.html"}]}"#,
            r#"{"templates":[{"name":"todo","description":"d","entry":"app/index.html","note":"a","note":"b"}]}"#,
            // Escaped spelling of a repeated field.
            r#"{"templates":[{"name":"todo","description":"d","entry":"app/index.html","note":"a","n\u006fte":"b"}]}"#,
            // One template name, two entries disagreeing on it.
            r#"{"templates":[{"name":"todo","description":"first","entry":"app/index.html"},{"name":"todo","description":"second","entry":"other.html"}]}"#,
            // Case variants collide on case-insensitive
            // filesystems, where both names are one directory.
            r#"{"templates":[{"name":"Todo","description":"first","entry":"app/index.html"},{"name":"todo","description":"second","entry":"other.html"}]}"#,
        ] {
            assert!(
                load(catalog).is_empty(),
                "ambiguous catalog loaded: {catalog}"
            );
        }
        // Key-shaped text inside a description stays content.
        let survivor = load(
            r#"{"templates":[{"name":"todo","description":"\"note\":\"a\",\"note\":\"b\"","entry":"app/index.html"}]}"#,
        );
        assert_eq!(survivor.len(), 1);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn one_leading_bom_binds_in_stated_json_config() {
        // Wave 295 hostile hunt: a Windows editor saving a
        // hand-edited JSON config writes one UTF-8 BOM, the
        // shape the markdown parser and the combo parser
        // already strip, but the stated JSON loaders refused
        // it as "expected value at line 1 column 1" (roles,
        // knowledge) or silently read no catalog at all
        // (templates), so the same editor touch that binds in
        // .ai/active_task.md broke every JSON config beside it.
        // One leading BOM binds; a second one is garbage and
        // still refuses, and a BOM never masks a duplicate key.
        let roles = "{\"version\":3,\"roles\":{\"boss\":{\"model\":\"some-model\"}}}";
        let parsed = crate::agent_roles::parse_agent_roles(&format!("\u{feff}{roles}"))
            .expect("one BOM before the role map binds");
        assert_eq!(parsed.roles["boss"].model, "some-model");
        assert!(
            crate::agent_roles::parse_agent_roles(&format!("\u{feff}\u{feff}{roles}")).is_err(),
            "a second BOM is not an editor shape"
        );
        let duplicate = "{\"version\":3,\"version\":3}";
        let err =
            crate::agent_roles::parse_agent_roles(&format!("\u{feff}{duplicate}")).unwrap_err();
        assert!(err.contains("duplicate"), "{err}");

        let dir =
            std::env::temp_dir().join(format!("va-bootstrap-bom-json-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(dir.join(".ai")).unwrap();
        let knowledge = "{\"classes\":{\"fast\":\"f\",\"reasoner\":\"r\",\"coder\":\"c\",\"flagship\":\"g\",\"workhorse\":\"w\"},\"mode_requirements\":{\"chat\":{\"primary_class\":\"fast\",\"fallback_classes\":[]}},\"models\":[]}";
        fs::write(
            dir.join(".ai").join("model_knowledge.json"),
            format!("\u{feff}{knowledge}"),
        )
        .unwrap();
        assert!(
            crate::allocator::load_knowledge(&dir).is_ok(),
            "one BOM before the knowledge table binds"
        );
        fs::write(
            dir.join(".ai").join("model_knowledge.json"),
            format!("\u{feff}\u{feff}{knowledge}"),
        )
        .unwrap();
        assert!(crate::allocator::load_knowledge(&dir).is_err());

        let catalog = "{\"templates\":[{\"name\":\"todo\",\"description\":\"d\",\"entry\":\"app/index.html\"}]}";
        fs::write(dir.join("catalog.json"), format!("\u{feff}{catalog}")).unwrap();
        assert_eq!(load_template_catalog(&dir).len(), 1);
        fs::write(
            dir.join("catalog.json"),
            format!("\u{feff}\u{feff}{catalog}"),
        )
        .unwrap();
        assert!(load_template_catalog(&dir).is_empty());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn init_current_dir_seeds_in_place_and_never_clobbers() {
        // ADR-163: `init .` in an existing project directory seeds
        // .ai/ in place, keeps the user's files, names the project
        // after the directory, and a second run refuses instead of
        // overwriting the workspace it just made.
        let temp_dir =
            std::env::temp_dir().join(format!("va-bootstrap-test-init-dot-{}", std::process::id()));
        let _ = fs::remove_dir_all(&temp_dir);
        let project_dir = temp_dir.join("my existing project");
        fs::create_dir_all(&project_dir).unwrap();
        fs::write(project_dir.join("main.rs"), "fn main() {}\n").unwrap();

        init_workspace(&project_dir, ".", None, None).expect("init . must succeed");
        assert_eq!(
            fs::read_to_string(project_dir.join("main.rs")).unwrap(),
            "fn main() {}\n",
            "existing files are untouched"
        );
        let ai = project_dir.join(".ai");
        for f in ["active_task.md", "current_state.md", "project_config.md"] {
            assert!(ai.join(f).is_file(), "init . must seed {f}");
        }
        let config = fs::read_to_string(ai.join("project_config.md")).unwrap();
        assert!(
            config.contains("my-existing-project"),
            "project name derives from the directory: {config}"
        );
        assert!(!config.contains("CHANGE_ME_"));

        fs::write(ai.join("active_task.md"), "hand edited\n").unwrap();
        let err = init_workspace(&project_dir, ".", None, None).unwrap_err();
        assert!(err.contains("refusing to overwrite"), "{err}");
        assert!(err.contains("next_action"), "{err}");
        assert_eq!(
            fs::read_to_string(ai.join("active_task.md")).unwrap(),
            "hand edited\n",
            "refused re-init must not clobber"
        );

        // A bad template refuses before anything is written.
        let other = temp_dir.join("other");
        fs::create_dir_all(&other).unwrap();
        let err = init_workspace(
            &other,
            ".",
            Some("nope"),
            Some(Path::new("no-such-templates")),
        )
        .unwrap_err();
        assert!(err.contains("nothing was written"), "{err}");
        assert!(!other.join(".ai").exists());

        let _ = fs::remove_dir_all(&temp_dir);
    }

    #[test]
    fn resets_template_state_with_task_lock() {
        let temp_dir =
            std::env::temp_dir().join(format!("va-bootstrap-test-reset-{}", std::process::id()));
        let ai = temp_dir.join(".ai");
        let _ = fs::create_dir_all(&ai);
        let _ = fs::write(ai.join("active_task.md"), "mutated content");

        reset_template_state(&temp_dir).expect("must reset successfully");
        let content = fs::read_to_string(ai.join("active_task.md")).unwrap();
        assert!(content.contains("First Feature"));

        let _ = fs::remove_dir_all(&temp_dir);
    }

    #[test]
    fn init_seeds_every_file_doctor_requires() {
        let temp_dir =
            std::env::temp_dir().join(format!("va-bootstrap-test-init-{}", std::process::id()));
        let _ = fs::remove_dir_all(&temp_dir);
        let project_dir = temp_dir.join("demo");

        init_workspace(&project_dir, "demo", None, None).expect("init must succeed");

        let ai = project_dir.join(".ai");
        // The files `doctor` hard-requires, plus the overview seed that
        // init_metadata post-processes.
        for f in [
            "active_task.md",
            "current_state.md",
            "ticket_contract.md",
            "project_config.md",
            "project_overview.md",
            "model_knowledge.json",
        ] {
            assert!(ai.join(f).is_file(), "fresh init must seed {f}");
        }

        // The seeded knowledge base must parse: `models` reads it offline
        // on a fresh workspace.
        let knowledge = crate::allocator::load_knowledge(&project_dir)
            .expect("seeded model_knowledge.json must parse");
        assert!(
            !knowledge.models.is_empty(),
            "seeded model_knowledge.json must not be empty"
        );

        // init_metadata fills the project name, so no placeholder remains
        // for doctor's "project configured" check to trip on.
        let config = fs::read_to_string(ai.join("project_config.md")).unwrap();
        assert!(config.contains("demo"), "project name must be filled in");
        assert!(
            !config.contains("CHANGE_ME_"),
            "no CHANGE_ME_ placeholder may survive init"
        );

        let _ = fs::remove_dir_all(&temp_dir);
    }

    #[test]
    fn reset_never_clobbers_durable_seed_files() {
        let temp_dir = std::env::temp_dir().join(format!(
            "va-bootstrap-test-reset-seeds-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&temp_dir);
        let project_dir = temp_dir.join("demo");
        init_workspace(&project_dir, "demo", None, None).expect("init must succeed");

        let ai = project_dir.join(".ai");
        let configured =
            "# ⚙️ Static Project Configuration Metadata\n- Project Name: demo (hand-tuned)\n";
        fs::write(ai.join("project_config.md"), configured).unwrap();
        let contract = fs::read_to_string(ai.join("ticket_contract.md")).unwrap();

        reset_template_state(&project_dir).expect("reset must succeed");

        // Volatile state is reset, durable seeds are untouched.
        let state = fs::read_to_string(ai.join("current_state.md")).unwrap();
        assert!(state.contains("Project Initialization"));
        assert_eq!(
            fs::read_to_string(ai.join("project_config.md")).unwrap(),
            configured
        );
        assert_eq!(
            fs::read_to_string(ai.join("ticket_contract.md")).unwrap(),
            contract
        );

        let _ = fs::remove_dir_all(&temp_dir);
    }

    /// ADR-187 installer edges: a template may not traverse out
    /// of the templates dir, pull outside content in through a
    /// symlink, or clobber an existing app file; a reset may not
    /// follow a state-file symlink out of the workspace. Every
    /// refusal is whole: nothing is written first.
    #[test]
    fn template_and_reset_refuse_hostile_shapes_whole() {
        let temp_dir =
            std::env::temp_dir().join(format!("va-bootstrap-test-hostile-{}", std::process::id()));
        let _ = fs::remove_dir_all(&temp_dir);
        let templates = temp_dir.join("templates");
        let tpl_app = templates.join("tpl").join("app");
        fs::create_dir_all(&tpl_app).unwrap();
        fs::write(tpl_app.join("main.txt"), "from template\n").unwrap();
        let project = temp_dir.join("project");
        fs::create_dir_all(project.join("app")).unwrap();
        fs::write(project.join("app").join("main.txt"), "mine\n").unwrap();

        // Traversal name refuses even for a direct caller.
        let err = apply_project_template("../tpl", Some(&templates), &project).unwrap_err();
        assert!(err.contains("nothing was written"), "{err}");
        // Existing app file: refuse, keep the user's bytes.
        let err = apply_project_template("tpl", Some(&templates), &project).unwrap_err();
        assert!(err.contains("refusing to clobber"), "{err}");
        assert_eq!(
            fs::read_to_string(project.join("app").join("main.txt")).unwrap(),
            "mine\n"
        );

        #[cfg(unix)]
        {
            // Symlink inside the template app tree refuses whole.
            let outside = temp_dir.join("outside.txt");
            fs::write(&outside, "outside\n").unwrap();
            std::os::unix::fs::symlink(&outside, tpl_app.join("link.txt")).unwrap();
            let fresh = temp_dir.join("fresh");
            fs::create_dir_all(&fresh).unwrap();
            let err = apply_project_template("tpl", Some(&templates), &fresh).unwrap_err();
            assert!(err.contains("symlink"), "{err}");
            assert!(!fresh.join("app").exists(), "partial copy landed");

            // Reset refuses a state-file symlink and writes none
            // of the other state files either.
            let ws = temp_dir.join("ws");
            init_workspace(&ws, "ws", None, None).expect("init");
            let victim = temp_dir.join("victim.md");
            fs::write(&victim, "victim\n").unwrap();
            fs::remove_file(ws.join(".ai").join("current_state.md")).unwrap();
            std::os::unix::fs::symlink(&victim, ws.join(".ai").join("current_state.md")).unwrap();
            fs::write(ws.join(".ai").join("active_task.md"), "hand edited\n").unwrap();
            let err = reset_template_state(&ws).unwrap_err();
            assert!(err.contains("not a regular file"), "{err}");
            assert_eq!(fs::read_to_string(&victim).unwrap(), "victim\n");
            assert_eq!(
                fs::read_to_string(ws.join(".ai").join("active_task.md")).unwrap(),
                "hand edited\n",
                "half-reset landed before the refusal"
            );
        }

        let _ = fs::remove_dir_all(&temp_dir);
    }

    /// ADR-218: template destination/source roots and the
    /// in-place `.ai` shape were the unchecked components:
    /// a seeded `app/` or `.ai/` symlink copied template
    /// files outside the workspace, a symlinked template
    /// source pulled outside content in, a seed destination
    /// symlink refused only after app files landed, and a
    /// dangling `.ai` symlink seeded through. Every refusal
    /// is whole.
    #[cfg(unix)]
    #[test]
    fn template_destination_symlink_escapes_refuse_whole() {
        let temp_dir =
            std::env::temp_dir().join(format!("va-bootstrap-test-dst-link-{}", std::process::id()));
        let _ = fs::remove_dir_all(&temp_dir);
        let templates = temp_dir.join("templates");
        let tpl = templates.join("tpl");
        fs::create_dir_all(tpl.join("app")).unwrap();
        fs::create_dir_all(tpl.join(".ai")).unwrap();
        fs::write(tpl.join("app").join("main.txt"), "from template\n").unwrap();
        fs::write(tpl.join(".ai").join("seed.md"), "seed\n").unwrap();
        let outside = temp_dir.join("outside");
        fs::create_dir_all(&outside).unwrap();
        fs::write(outside.join("victim.md"), "victim\n").unwrap();

        // Destination app/ symlink: copy must not land outside.
        let project = temp_dir.join("project");
        fs::create_dir_all(&project).unwrap();
        std::os::unix::fs::symlink(&outside, project.join("app")).unwrap();
        let err = apply_project_template("tpl", Some(&templates), &project).unwrap_err();
        assert!(err.contains("symlink"), "{err}");
        assert!(!outside.join("main.txt").exists(), "copy escaped via app/");

        // Destination .ai/ symlink: seeds must not land
        // outside, and the app copy must not land either.
        let project2 = temp_dir.join("project2");
        fs::create_dir_all(&project2).unwrap();
        std::os::unix::fs::symlink(&outside, project2.join(".ai")).unwrap();
        let err = apply_project_template("tpl", Some(&templates), &project2).unwrap_err();
        assert!(err.contains("symlink"), "{err}");
        assert!(!outside.join("seed.md").exists(), "seed escaped via .ai/");
        assert!(
            !project2.join("app").exists(),
            "partial copy landed before the refusal"
        );

        // Seed destination symlink: refused in the plan,
        // victim untouched, app copy not landed.
        let project3 = temp_dir.join("project3");
        fs::create_dir_all(project3.join(".ai")).unwrap();
        std::os::unix::fs::symlink(
            outside.join("victim.md"),
            project3.join(".ai").join("seed.md"),
        )
        .unwrap();
        let err = apply_project_template("tpl", Some(&templates), &project3).unwrap_err();
        assert!(err.contains("symlink"), "{err}");
        assert_eq!(
            fs::read_to_string(outside.join("victim.md")).unwrap(),
            "victim\n"
        );
        assert!(!project3.join("app").exists(), "partial copy landed");

        // Symlinked template app/ source pulls nothing in.
        let templates2 = temp_dir.join("templates2");
        fs::create_dir_all(templates2.join("tpl")).unwrap();
        std::os::unix::fs::symlink(&outside, templates2.join("tpl").join("app")).unwrap();
        let project4 = temp_dir.join("project4");
        fs::create_dir_all(&project4).unwrap();
        let err = apply_project_template("tpl", Some(&templates2), &project4).unwrap_err();
        assert!(err.contains("symlink"), "{err}");
        assert!(!project4.join("app").exists());

        // Dangling .ai symlink: init . refuses, creates nothing.
        let project5 = temp_dir.join("project5");
        fs::create_dir_all(&project5).unwrap();
        let ghost = temp_dir.join("ghost-ai");
        std::os::unix::fs::symlink(&ghost, project5.join(".ai")).unwrap();
        let err = init_workspace(&project5, ".", None, None).unwrap_err();
        // ADR-477: the dangling marker is named by shape,
        // not claimed as an existing `.ai/` directory.
        assert!(err.contains("broken .ai marker"), "{err}");
        assert!(err.contains("dangling symlink"), "{err}");
        assert!(!ghost.exists(), "init seeded through a dangling .ai link");

        let _ = fs::remove_dir_all(&temp_dir);
    }

    #[test]
    fn shipped_template_init_needs_no_checkout_templates_dir() {
        // ADR-362: the shipped starters resolved only from
        // ./templates, so an installed binary outside a
        // repository checkout refused `init site --template
        // website` and wrote nothing, and a direct caller
        // stating a template with no templates dir had it
        // silently dropped. The shipped names now bind from
        // the embedded starters when no templates dir is
        // stated; an explicitly stated dir still binds alone,
        // an unknown name refuses naming the shipped set, and
        // a destination clash refuses whole before seeding.
        let temp_dir =
            std::env::temp_dir().join(format!("va-bootstrap-test-shipped-{}", std::process::id()));
        let _ = fs::remove_dir_all(&temp_dir);
        fs::create_dir_all(&temp_dir).unwrap();

        for template in ["planner", "todo", "website"] {
            let project = temp_dir.join(format!("{template}-proj"));
            init_workspace(&project, &format!("{template}-proj"), Some(template), None)
                .unwrap_or_else(|e| panic!("{template} must init without a checkout: {e}"));
            assert!(
                project.join("app/index.html").is_file(),
                "{template}: starter entry missing"
            );
            let config = fs::read_to_string(project.join(".ai/project_config.md")).unwrap();
            assert!(
                config.contains(&format!("{template}-proj")) && !config.contains("CHANGE_ME_"),
                "{template}: seeded config must bind the project name: {config}"
            );
        }

        // A stated templates dir binds alone: a shipped name
        // it does not hold refuses instead of falling back.
        let explicit = temp_dir.join("explicit");
        fs::create_dir_all(&explicit).unwrap();
        let refused = temp_dir.join("refused-proj");
        let err =
            init_workspace(&refused, "refused-proj", Some("website"), Some(&explicit)).unwrap_err();
        assert!(err.contains("nothing was written"), "{err}");
        assert!(!refused.exists(), "refused init created the project");

        // An unknown name with no stated dir names the
        // shipped set a stranger can actually choose from.
        let unknown = temp_dir.join("unknown-proj");
        let err = init_workspace(&unknown, "unknown-proj", Some("bogus"), None).unwrap_err();
        for shipped in ["planner", "todo", "website"] {
            assert!(err.contains(shipped), "{err}");
        }
        assert!(!unknown.exists(), "refused init created the project");

        // In-place over an existing starter file refuses
        // whole: the user's file stands and no .ai/ is seeded.
        let in_place = temp_dir.join("in-place");
        fs::create_dir_all(in_place.join("app")).unwrap();
        fs::write(in_place.join("app/index.html"), "mine\n").unwrap();
        let err = init_workspace(&in_place, ".", Some("website"), None).unwrap_err();
        assert!(err.contains("refusing to clobber"), "{err}");
        assert_eq!(
            fs::read_to_string(in_place.join("app/index.html")).unwrap(),
            "mine\n"
        );
        assert!(!in_place.join(".ai").exists(), "partial init seeded .ai/");

        let _ = fs::remove_dir_all(&temp_dir);
    }

    #[test]
    fn filesystem_template_entries_outside_app_and_ai_refuse_whole() {
        // ADR-377: only `app/` files and `.ai/` seeds copy, so a
        // stranger's custom template holding its files at the top
        // level (or an empty template directory) initialised a
        // plain workspace at success with every template file
        // silently dropped. An entry outside the two copied
        // roots refuses whole naming it, a template carrying no
        // copied file at all refuses as empty, and the ordinary
        // app-plus-seeds shape still lands.
        let temp_dir = std::env::temp_dir().join(format!(
            "va-bootstrap-test-template-shape-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&temp_dir);
        let templates = temp_dir.join("templates");

        // Top-level files beside nothing copied: refused whole,
        // no project created.
        let flat = templates.join("flat");
        fs::create_dir_all(&flat).unwrap();
        fs::write(flat.join("index.html"), "mine\n").unwrap();
        let project = temp_dir.join("flat-proj");
        let err =
            init_workspace(&project, "flat-proj", Some("flat"), Some(&templates)).unwrap_err();
        assert!(err.contains("index.html"), "{err}");
        assert!(err.contains("app/"), "{err}");
        assert!(err.contains("nothing was written"), "{err}");
        assert!(!project.exists(), "refused init created the project");

        // An ignored entry beside a valid app tree refuses too:
        // the copy must not silently drop half the template.
        let mixed = templates.join("mixed");
        fs::create_dir_all(mixed.join("app")).unwrap();
        fs::write(mixed.join("app/main.txt"), "from template\n").unwrap();
        fs::write(mixed.join("README.md"), "about\n").unwrap();
        let project = temp_dir.join("mixed-proj");
        let err =
            init_workspace(&project, "mixed-proj", Some("mixed"), Some(&templates)).unwrap_err();
        assert!(err.contains("README.md"), "{err}");
        assert!(!project.exists(), "refused init created the project");

        // Empty template, and app/.ai roots holding no file:
        // refused as empty instead of a plain workspace wearing
        // the template's name.
        for name in ["empty", "hollow"] {
            let dir = templates.join(name);
            fs::create_dir_all(&dir).unwrap();
            if name == "hollow" {
                fs::create_dir_all(dir.join("app")).unwrap();
                fs::create_dir_all(dir.join(".ai")).unwrap();
            }
            let project = temp_dir.join(format!("{name}-proj"));
            let err = init_workspace(
                &project,
                &format!("{name}-proj"),
                Some(name),
                Some(&templates),
            )
            .unwrap_err();
            assert!(err.contains("empty"), "{err}");
            assert!(!project.exists(), "refused init created the project");
        }

        // The ordinary shape survives: app files plus .ai seeds.
        let good = templates.join("good");
        fs::create_dir_all(good.join("app")).unwrap();
        fs::create_dir_all(good.join(".ai")).unwrap();
        fs::write(good.join("app/main.txt"), "from template\n").unwrap();
        fs::write(good.join(".ai/project_overview.md"), "overview\n").unwrap();
        let project = temp_dir.join("good-proj");
        init_workspace(&project, "good-proj", Some("good"), Some(&templates))
            .expect("app-plus-seeds template must init");
        assert_eq!(
            fs::read_to_string(project.join("app/main.txt")).unwrap(),
            "from template\n"
        );
        assert_eq!(
            fs::read_to_string(project.join(".ai/project_overview.md")).unwrap(),
            "overview\n"
        );

        let _ = fs::remove_dir_all(&temp_dir);
    }

    #[test]
    fn reset_reports_template_write_failures() {
        let temp_dir = std::env::temp_dir().join(format!(
            "va-bootstrap-test-reset-error-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&temp_dir);
        let ai = temp_dir.join(".ai");
        fs::create_dir_all(&ai).unwrap();
        fs::create_dir_all(ai.join("active_task.md")).unwrap();

        let result = reset_template_state(&temp_dir);
        assert!(result.is_err());
        assert!(result.unwrap_err().contains("active_task.md"));

        let _ = fs::remove_dir_all(&temp_dir);
    }

    #[test]
    fn reset_refuses_differing_stated_state_without_force() {
        // ADR-445: reset overwrote every stated state file,
        // the ticket queue and the prior-art archive among
        // them, and reported a bare ok naming none of them.
        let temp_dir = std::env::temp_dir().join(format!(
            "va-bootstrap-test-reset-guard-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&temp_dir);
        let project_dir = temp_dir.join("demo");
        init_workspace(&project_dir, "demo", None, None).expect("init must succeed");
        let ai = project_dir.join(".ai");

        // Pristine state resets without force and states
        // every file it reset.
        let reset =
            reset_template_state_guarded(&project_dir, false).expect("pristine reset must succeed");
        assert_eq!(reset.len(), pristine_template_files().len(), "{reset:?}");
        assert!(
            reset.contains(&".ai/active_task.md".to_string()),
            "{reset:?}"
        );
        assert!(reset.contains(&".ai/changelog.md".to_string()), "{reset:?}");

        // Stated content that differs refuses whole without
        // force, naming each differing file, and no file is
        // rewritten behind the refusal.
        fs::write(ai.join("active_task.md"), "my queue\n").unwrap();
        fs::write(ai.join("changelog.md"), "my archive\n").unwrap();
        fs::remove_file(ai.join("progress.md")).unwrap();
        let err = reset_template_state_guarded(&project_dir, false)
            .expect_err("differing stated state must refuse without force");
        assert!(err.contains(".ai/active_task.md"), "{err}");
        assert!(err.contains(".ai/changelog.md"), "{err}");
        assert!(!err.contains(".ai/progress.md"), "{err}");
        assert!(err.contains("--force"), "{err}");
        assert!(err.contains("nothing was written"), "{err}");
        assert_eq!(
            fs::read_to_string(ai.join("active_task.md")).unwrap(),
            "my queue\n"
        );
        assert_eq!(
            fs::read_to_string(ai.join("changelog.md")).unwrap(),
            "my archive\n"
        );
        assert!(
            !ai.join("progress.md").exists(),
            "half-reset landed behind the refusal"
        );

        // Force resets and states the files, the missing one
        // restored among them.
        let reset =
            reset_template_state_guarded(&project_dir, true).expect("forced reset must succeed");
        assert_eq!(reset.len(), pristine_template_files().len(), "{reset:?}");
        assert!(fs::read_to_string(ai.join("active_task.md"))
            .unwrap()
            .contains("First Feature"));
        assert!(ai.join("progress.md").is_file());

        let _ = fs::remove_dir_all(&temp_dir);
    }
}
