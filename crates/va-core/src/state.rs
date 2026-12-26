//! Workspace state loading. Reads the `.ai/` files from disk and derives
//! everything the UI needs, so the render path never touches the filesystem.

use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

use crate::parser::*;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Workspace {
    pub root: PathBuf,
    pub exists: bool,
    pub active_task: ActiveTask,
    pub state_file: StateFile,
    pub bugs: Vec<LogEntry>,
    pub adrs: Vec<LogEntry>,
    pub progress_lines: Vec<String>,
    pub violation: Option<String>,
    pub missing: Vec<String>,
    pub router_assignment: crate::router::RouterAssignment,
}

/// ADR-346: a stated `--root` must name an existing directory.
/// Discovery already refuses a non-directory start (ADR-179),
/// but the commands that fall back to the start path when no
/// workspace is found (graph, repomap, harness inspect, up,
/// the delegated discovery commands) reinterpreted a typo'd
/// root as an empty project and reported success, so the
/// caller could not tell a wrong path from an empty workspace.
/// Both binaries check this before dispatch; `init` is exempt
/// because its stated root is the parent it creates under.
pub fn explicit_root_error(root: &Path) -> Option<String> {
    if root.is_dir() {
        None
    } else {
        Some(format!(
            "--root '{}' is not an existing directory; point --root at the workspace directory (or a directory inside it), or drop --root to search upward from the current directory",
            root.display()
        ))
    }
}

/// The shape name a case-variant marker states (ADR-500),
/// so refusal surfaces can prescribe the rename that
/// binds it instead of the move-aside a broken marker
/// needs.
pub const AI_MARKER_CASE_VARIANT_SHAPE: &str = "a case-variant marker, not `.ai`";

/// A stated workspace marker under a case-variant name
/// (`.AI`, `.Ai`, `.aI`) directly in `dir`, when the
/// canonical `.ai` is absent there (ADR-500). On a
/// case-insensitive filesystem the variant is `.ai`
/// itself, so an absent canonical name means no variant
/// exists either and this returns `None` there by
/// construction.
pub fn case_variant_ai_marker(dir: &Path) -> Option<PathBuf> {
    if dir.join(".ai").symlink_metadata().is_ok() {
        return None;
    }
    [".AI", ".Ai", ".aI"]
        .into_iter()
        .map(|name| dir.join(name))
        .find(|marker| marker.symlink_metadata().is_ok())
}

/// ADR-477: the nearest `.ai` marker at or above `start`
/// when it exists but cannot bind as a workspace directory
/// (a regular file, a symlink, a dangling symlink — the
/// shapes ADR-332 stops discovery at), as the marker path
/// and a plain shape name. ADR-500: a case-variant marker
/// (`.AI`) with no canonical `.ai` beside it states the
/// same refusal: it read as absent, so status prescribed
/// an `init .` that seeded a second workspace beside the
/// stated state, and discovery ascended past it to an
/// ancestor workspace. `None` when the nearest marker
/// is a real directory (discovery binds it) or no marker
/// exists at or above `start` (genuinely absent, so the
/// init prescription binds). Refusal surfaces name this
/// marker instead of reading it as absent and prescribing
/// an `init .` that then refuses over it.
pub fn broken_ai_marker(start: &Path) -> Option<(PathBuf, &'static str)> {
    if !start.is_dir() {
        return None;
    }
    let physical = start.canonicalize().ok()?;
    for dir in physical.ancestors() {
        let marker = dir.join(".ai");
        match std::fs::symlink_metadata(&marker) {
            Ok(meta) if meta.is_dir() && !meta.file_type().is_symlink() => return None,
            Ok(meta) => {
                let shape = if meta.file_type().is_symlink() {
                    if marker.exists() {
                        "a symlink, not a directory"
                    } else {
                        "a dangling symlink, not a directory"
                    }
                } else if meta.is_file() {
                    "a regular file, not a directory"
                } else {
                    "not a directory"
                };
                return Some((marker, shape));
            }
            Err(_) => {
                if let Some(variant) = case_variant_ai_marker(dir) {
                    return Some((variant, AI_MARKER_CASE_VARIANT_SHAPE));
                }
            }
        }
    }
    None
}

/// ADR-349: a relative path argument beside a stated
/// `--root` resolves under that root, never the cwd. ADR-346
/// bound blocks/patch/sync, but the other path arguments
/// (graph export-diagram --out/--check, computer-use plans,
/// agent --file and eval paths, init --templates-dir) still
/// read, wrote, compared, or executed the cwd file in the
/// stated workspace. Without a stated root, and for absolute
/// paths, the path stands as given (cwd-relative).
pub fn resolve_under_stated_root(stated_root: Option<&Path>, path: &Path) -> PathBuf {
    match stated_root {
        Some(root) if path.is_relative() => root.join(path),
        _ => path.to_path_buf(),
    }
}

/// Stated core contract files that cannot bind where they
/// sit (ADR-419), judged per file so each doctor check
/// fails under its own name: the canonical `.ai/` name and
/// the refusal naming the stated file. A scan that cannot
/// judge a directory returns one entry with an empty
/// canonical name, stated whole rather than per file.
pub fn misplaced_core_contract_files(root: &Path) -> Vec<(&'static str, String)> {
    const CORE_FILE_DIR_MAX_ENTRIES: usize = 8_192;
    // The distinctive underscore names init seeds and the
    // state surfaces bind. Generic root documents
    // (changelog.md, decisions.md, progress.md) state no
    // contract file and stay unjudged.
    const CORE_FILES: [&str; 7] = [
        "active_task.md",
        "current_state.md",
        "ticket_contract.md",
        "project_config.md",
        "project_overview.md",
        "known_bugs.md",
        "session_context.md",
    ];
    fn cannot_bind(name: &str, in_ai: bool, canonical: &str) -> bool {
        if in_ai && name == canonical {
            return false;
        }
        let lower = name.to_ascii_lowercase();
        let hyphen = canonical.replace('_', "-");
        [canonical, hyphen.as_str()].iter().any(|stem| {
            lower == *stem || lower.starts_with(&format!("{stem}.")) || lower == format!("{stem}~")
        })
    }
    let mut unknown: Vec<(&'static str, Vec<String>)> =
        CORE_FILES.iter().map(|name| (*name, Vec::new())).collect();
    for (dir, in_ai) in [(root.to_path_buf(), false), (root.join(".ai"), true)] {
        if in_ai {
            match std::fs::symlink_metadata(&dir) {
                Ok(meta) if meta.is_dir() && !meta.file_type().is_symlink() => {}
                _ => continue,
            }
        }
        let entries = match std::fs::read_dir(&dir) {
            Ok(entries) => entries,
            Err(error) if !in_ai && error.kind() == std::io::ErrorKind::NotFound => continue,
            Err(error) => {
                return vec![(
                    "",
                    format!(
                        "cannot judge stated core contract files in {}: {error}; \
                         fix it or move it aside and retry",
                        dir.display()
                    ),
                )];
            }
        };
        let mut scanned = 0usize;
        for entry in entries {
            scanned += 1;
            if scanned > CORE_FILE_DIR_MAX_ENTRIES {
                return vec![(
                    "",
                    format!(
                        "{} holds more than {CORE_FILE_DIR_MAX_ENTRIES} entries; \
                         refusing to judge it as core contract state",
                        dir.display()
                    ),
                )];
            }
            let entry = match entry {
                Ok(entry) => entry,
                Err(error) => {
                    return vec![(
                        "",
                        format!(
                            "cannot judge stated core contract files in {}: {error}; \
                             fix it or move it aside and retry",
                            dir.display()
                        ),
                    )];
                }
            };
            let name = entry.file_name().to_string_lossy().into_owned();
            let shown = if in_ai {
                format!(".ai/{name}")
            } else {
                name.clone()
            };
            for (canonical, stated) in unknown.iter_mut() {
                if cannot_bind(&name, in_ai, canonical) {
                    stated.push(shown.clone());
                }
            }
        }
    }
    let mut errors = Vec::new();
    for (canonical, mut stated) in unknown {
        if stated.is_empty() {
            continue;
        }
        stated.sort();
        let shown = stated
            .iter()
            .take(8)
            .map(|name| format!("`{name}`"))
            .collect::<Vec<_>>()
            .join(", ");
        let more = if stated.len() > 8 {
            format!(" and {} more", stated.len() - 8)
        } else {
            String::new()
        };
        errors.push((
            canonical,
            format!(
                "core contract file(s) that cannot bind {shown}{more}; it lives in \
                 .ai/{canonical}; move the stated file there, or remove it"
            ),
        ));
    }
    errors
}

/// ADR-482: a stated session trajectory that cannot bind
/// where it sits: at the workspace root, or inside `.ai/`
/// under a case-variant, hyphen, backup, or `.json` name.
/// Every session loader judged only the canonical
/// `.ai/session.jsonl`, so a restored or moved trajectory
/// stated in one of those shapes read as an empty session
/// and the next persist planted a fresh canonical file
/// beside the stated history. Bounded per directory like
/// the other stated-file scans; a generic root
/// `session.json` is not Assembly state and stays
/// unjudged, and a missing or non-directory `.ai` states
/// nothing inside it.
pub fn misplaced_session_file_error(root: &Path) -> Option<String> {
    const SESSION_DIR_MAX_ENTRIES: usize = 8_192;
    let mut unknown: Vec<String> = Vec::new();
    for (dir, in_ai) in [(root.to_path_buf(), false), (root.join(".ai"), true)] {
        if in_ai
            && !matches!(
                std::fs::symlink_metadata(&dir),
                Ok(meta) if meta.is_dir() && !meta.file_type().is_symlink()
            )
        {
            continue;
        }
        let entries = match std::fs::read_dir(&dir) {
            Ok(entries) => entries,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => continue,
            Err(error) => {
                return Some(format!(
                    "cannot judge stated session trajectories in {}: {error}; \
                     fix it or move it aside and retry",
                    dir.display()
                ));
            }
        };
        let mut scanned = 0usize;
        for entry in entries {
            scanned += 1;
            if scanned > SESSION_DIR_MAX_ENTRIES {
                return Some(format!(
                    "{} holds more than {SESSION_DIR_MAX_ENTRIES} entries; \
                     refusing to judge it as session state",
                    dir.display()
                ));
            }
            let entry = match entry {
                Ok(entry) => entry,
                Err(error) => {
                    return Some(format!(
                        "cannot judge stated session trajectories in {}: {error}; \
                         fix it or move it aside and retry",
                        dir.display()
                    ));
                }
            };
            let name = entry.file_name().to_string_lossy().into_owned();
            if in_ai && name == "session.jsonl" {
                continue;
            }
            let lower = name.to_ascii_lowercase();
            let stems: &[&str] = if in_ai {
                &["session.jsonl", "session-jsonl", "session.json"]
            } else {
                &["session.jsonl", "session-jsonl"]
            };
            let cannot_bind = stems.iter().any(|stem| {
                lower == *stem
                    || lower.starts_with(&format!("{stem}."))
                    || lower == format!("{stem}~")
            });
            if cannot_bind {
                unknown.push(if in_ai { format!(".ai/{name}") } else { name });
            }
        }
    }
    if unknown.is_empty() {
        return None;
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
    Some(format!(
        "session trajectory file(s) that cannot bind {shown}{more}; it lives \
         in .ai/session.jsonl; move the stated file there, or remove it"
    ))
}

/// The named ambiguity when `current_state.md` states an
/// operational singleton more than once (ADR-499), or
/// `None` when each singleton is stated at most once.
/// Shared by the workspace load (status, summary, desktop)
/// and both doctors, so no surface certifies the first
/// statement beside a second it dropped.
pub fn state_singleton_ambiguity(state: &StateFile) -> Option<String> {
    let duplicates = state.duplicate_singletons();
    if duplicates.is_empty() {
        return None;
    }
    let named = duplicates
        .iter()
        .map(|(key, count)| format!("`{key}` stated {count} times"))
        .collect::<Vec<_>>()
        .join(", ");
    Some(format!(
        "Ambiguous current_state.md: {named}; state each singleton once, \
         editing the existing line instead of appending another"
    ))
}

/// The ADR-499 judgement for the doctors, which do not load
/// the whole workspace: read `.ai/current_state.md` through
/// the bounded state reader and name a repeated singleton.
/// An absent or unreadable file states no ambiguity here;
/// the core-contract checks own those shapes.
pub fn current_state_singleton_error(root: &Path) -> Option<String> {
    let raw =
        crate::router::read_ai_text(root, "current_state.md", crate::router::AI_STATE_MAX_BYTES)
            .ok()??;
    state_singleton_ambiguity(&parse_state_file(&raw))
}

/// The ticket-contract judgement for the surfaces that do
/// not load the whole workspace (ADR-503): the agent
/// doctor and `up` certified a workspace whose
/// `.ai/active_task.md` status and the human doctor
/// refuse, because neither judged the contract the relay
/// protocol resumes from. Reads the file through the
/// bounded state reader and names the violation
/// `validate_contract` states. A missing contract beside
/// a stated `.ai/` is named too, never read as no work
/// scoped; a marker that is not a real directory states
/// nothing here, the workspace-initialised check owns
/// that shape, and no `.ai/` at all is its verdict too.
pub fn ticket_contract_error(root: &Path) -> Option<String> {
    let marker = std::fs::symlink_metadata(root.join(".ai")).ok()?;
    if marker.file_type().is_symlink() || !marker.is_dir() {
        return None;
    }
    match crate::router::read_ai_text(
        root,
        "active_task.md",
        crate::router::AI_STATE_MAX_BYTES,
    ) {
        Ok(Some(raw)) => validate_contract(&parse_active_task(&raw)),
        Ok(None) => Some(
            ".ai/active_task.md is missing - the ticket contract the relay protocol resumes from does not bind; run `vibe-assembly-agent init .` in an empty directory, or restore .ai/active_task.md"
                .to_string(),
        ),
        Err(reason) => Some(format!(".ai/active_task.md cannot be read: {reason}")),
    }
}

impl Workspace {
    /// Walk up from `start` looking for a `.ai/` directory, mirroring the
    /// `vibe-assembly` CLI's discovery rule.
    pub fn discover(start: &Path) -> Option<PathBuf> {
        // Fail closed on a start that is not an existing directory
        // (ADR-179): an explicit `--root <file>` or `--root <missing>`
        // must not silently resolve to whatever workspace happens to
        // contain the current directory. The ancestor walk below
        // would otherwise reach the empty relative path, whose
        // `.ai` is the cwd's — doctoring/running the wrong workspace
        // with root `""`.
        if !start.is_dir() {
            return None;
        }
        // ADR-405: walk physical ancestors, never lexical
        // parents. A stated root carrying `..` (`--root
        // ../sibling` from inside a workspace) invented the
        // cwd as an ancestor through the empty path and
        // discovered the workspace just pointed away from,
        // and a symlinked start pointing outside claimed its
        // lexical parent's workspace. Canonicalising the
        // start first makes every step a real parent; a start
        // that cannot canonicalise refuses.
        let physical = start.canonicalize().ok()?;
        for dir in physical.ancestors() {
            // ADR-332: the nearest stated `.ai` marker decides.
            // A real directory is the workspace; any other
            // existing shape (a regular file, a dangling link, a
            // link to a directory) is a broken or refused marker
            // (ADR-212 refuses a symlinked `.ai` on every state
            // surface), never an absence to ascend past: the old
            // `is_dir()` walk claimed a symlinked target as this
            // workspace, and walked past a file or dangling
            // marker in a nested project to operate on an
            // ancestor workspace instead. Only an absent marker
            // ascends.
            match std::fs::symlink_metadata(dir.join(".ai")) {
                Ok(meta) if meta.is_dir() && !meta.file_type().is_symlink() => {
                    // Name the root the way the operator stated
                    // it when a lexical ancestor is that same
                    // directory (`--root ../ws/sub` reports
                    // `../ws`, a bare `sub` reports `.`); the
                    // physical path only decides, it does not
                    // rename a stated root that already binds.
                    for stated in start.ancestors() {
                        let stated = if stated.as_os_str().is_empty() {
                            Path::new(".")
                        } else {
                            stated
                        };
                        if stated.canonicalize().is_ok_and(|same| same == dir) {
                            return Some(stated.to_path_buf());
                        }
                    }
                    return Some(dir.to_path_buf());
                }
                Ok(_) => return None,
                Err(_) => {
                    // ADR-500: a case-variant marker states a
                    // workspace that cannot bind under that
                    // name; ascending past it operated on an
                    // ancestor workspace instead.
                    if case_variant_ai_marker(dir).is_some() {
                        return None;
                    }
                }
            }
        }
        None
    }

    pub fn load(root: &Path) -> Workspace {
        let mut missing = Vec::new();
        // ADR-212: bounded regular-file reads; a symlinked
        // .ai/state file or an over-cap file is refused and
        // stated as a violation, never read from outside the
        // workspace or slurped whole into status/desktop.
        let mut refusal: Option<String> = None;
        let mut read = |name: &str, missing: &mut Vec<String>| -> String {
            match crate::router::read_ai_text(root, name, crate::router::AI_STATE_MAX_BYTES) {
                Ok(Some(s)) => s,
                Ok(None) => {
                    missing.push(name.to_string());
                    String::new()
                }
                Err(reason) => {
                    missing.push(name.to_string());
                    if refusal.is_none() {
                        refusal = Some(format!(".ai/{name} refused: {reason}"));
                    }
                    String::new()
                }
            }
        };

        let active_raw = read("active_task.md", &mut missing);
        let state_raw = read("current_state.md", &mut missing);
        let bugs_raw = read("known_bugs.md", &mut missing);
        let adr_raw = read("decisions.md", &mut missing);
        let progress_raw = read("progress.md", &mut missing);

        let active_task = parse_active_task(&active_raw);
        let state_file = parse_state_file(&state_raw);
        // A refused state file is the root cause; the contract
        // verdict on the empty substitute would mask it.
        // ADR-419: a stated core contract file that cannot
        // bind where it sits is a violation too, never a
        // healthy load beside the canonical files alone.
        // ADR-499: a singleton stated twice is ambiguous the
        // same way ADR-262 judged active_task.md; the first
        // statement must not certify a file whose second
        // statement disagrees.
        let misplaced = misplaced_core_contract_files(root);
        let violation = refusal
            .or_else(|| {
                if misplaced.is_empty() {
                    None
                } else {
                    Some(
                        misplaced
                            .iter()
                            .map(|(_, error)| error.as_str())
                            .collect::<Vec<_>>()
                            .join("; "),
                    )
                }
            })
            .or_else(|| state_singleton_ambiguity(&state_file))
            .or_else(|| validate_contract(&active_task))
            // ADR-507: a stated role map that cannot bind is
            // a violation too; status certified a run_task
            // verdict over defaults beside a garbage
            // .ai/agent_roles.json both doctors and `up`
            // fail, because the load never judged it.
            .or_else(|| {
                crate::agent_roles::load_agent_roles(root)
                    .err()
                    .map(|e| format!("{e}; edit .ai/agent_roles.json or delete it to use defaults"))
            })
            // ADR-511: a stated model file that cannot bind
            // is a violation too; status certified a
            // run_task verdict beside a garbage combo,
            // knowledge table, per-mode pin, or misplaced
            // combo that `models` refuses and both doctors
            // and `up` fail, because the load judged the
            // role map (ADR-507) but never the model files
            // beside it.
            .or_else(|| {
                let failing: Vec<String> = crate::router::model_file_checks(root)
                    .into_iter()
                    .filter(|check| !check.ok)
                    .map(|check| format!("{}; {}", check.detail, check.fix))
                    .collect();
                if failing.is_empty() {
                    None
                } else {
                    Some(failing.join("; "))
                }
            });

        // Progress is a git-log-shaped list; keep only the historical lines
        // and drop the section scaffolding.
        let progress_lines = progress_raw
            .lines()
            .filter_map(crate::parser::bullet_rest)
            .map(str::trim)
            .filter(|l| !l.starts_with('('))
            .map(str::to_string)
            .rev()
            .collect();

        let router_assignment = crate::router::resolve_assignment(root);

        Workspace {
            root: root.to_path_buf(),
            exists: true,
            active_task,
            state_file,
            bugs: parse_log_entries(&bugs_raw),
            adrs: parse_log_entries(&adr_raw),
            progress_lines,
            violation,
            missing,
            router_assignment,
        }
    }

    /// The phrase a human pastes back to Boss to start work. Mirrors the
    /// `vibe-assembly` CLI's suggestion rule.
    pub fn suggested_phrase(&self) -> Option<&'static str> {
        let status = self
            .active_task
            .active
            .as_ref()
            .and_then(|t| t.status.as_deref());
        match status {
            Some("pending") => Some("Execute active task"),
            Some("in_progress") => Some("Continue relay"),
            _ => None,
        }
    }

    /// Real blockers only. The template writes `None.` with a trailing period,
    /// so compare against the trimmed, punctuation-stripped value.
    pub fn blockers(&self) -> Option<&str> {
        self.state_file.get("Blockers").filter(|b| {
            let v = b.trim().trim_end_matches(['.', '!']).trim();
            !v.is_empty() && !v.eq_ignore_ascii_case("none") && !v.eq_ignore_ascii_case("n/a")
        })
    }

    pub fn milestone(&self) -> Option<&str> {
        self.state_file.get("Active Milestone")
    }

    pub fn queue_done(&self) -> usize {
        self.active_task
            .queue
            .iter()
            .filter(|r| r.is_done())
            .count()
    }

    pub fn queue_total(&self) -> usize {
        self.active_task.queue.len()
    }

    pub fn progress_pct(&self) -> usize {
        let total = self.active_task.steps_total();
        if total == 0 {
            return 0;
        }
        (self.active_task.verified_steps().len() * 100) / total
    }
}

#[cfg(test)]
mod discover_tests {
    use super::*;

    fn temp_workspace(tag: &str) -> PathBuf {
        let dir =
            std::env::temp_dir().join(format!("va-discover-test-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join(".ai")).unwrap();
        std::fs::create_dir_all(dir.join("sub/deep")).unwrap();
        std::fs::write(dir.join("afile"), "x").unwrap();
        dir
    }

    #[test]
    fn discover_refuses_file_and_missing_starts() {
        // ADR-179: `--root afile` / `--root nope` inside a workspace
        // used to doctor the cwd workspace with root `""`.
        let root = temp_workspace("refuse");
        assert_eq!(Workspace::discover(&root.join("afile")), None);
        assert_eq!(Workspace::discover(&root.join("nope")), None);
        assert_eq!(Workspace::discover(&root.join("nope/deeper")), None);
        assert_eq!(
            Workspace::discover(&root.join("sub/deep")),
            Some(root.clone())
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn discover_broken_marker_stops_ascent_and_symlink_is_no_workspace() {
        // ADR-332: the nearest stated `.ai` marker decides. A
        // regular file, a dangling link, or a link to a real
        // directory is a broken or refused marker (ADR-212), not
        // an absence: discovery must not ascend past it to an
        // ancestor workspace and operate on the wrong project,
        // and must not claim the symlinked target as this
        // workspace. An absent marker still ascends, and a real
        // `.ai` directory still discovers.
        let root = temp_workspace("marker");
        let nested = root.join("sub");
        // Absent marker in the nested project: ancestor wins.
        assert_eq!(
            Workspace::discover(&nested.join("deep")),
            Some(root.clone())
        );
        // Regular-file marker: ascent stops, no workspace.
        std::fs::write(nested.join(".ai"), "not a directory").unwrap();
        assert_eq!(Workspace::discover(&nested.join("deep")), None);
        std::fs::remove_file(nested.join(".ai")).unwrap();
        #[cfg(unix)]
        {
            // Dangling symlink marker: ascent stops.
            std::os::unix::fs::symlink(root.join("no-such-target"), nested.join(".ai")).unwrap();
            assert_eq!(Workspace::discover(&nested.join("deep")), None);
            std::fs::remove_file(nested.join(".ai")).unwrap();
            // Symlink to a real `.ai` directory: the target is
            // not this workspace, and the ancestor is not either.
            std::os::unix::fs::symlink(root.join(".ai"), nested.join(".ai")).unwrap();
            assert_eq!(Workspace::discover(&nested.join("deep")), None);
            assert_eq!(Workspace::discover(&nested), None);
            std::fs::remove_file(nested.join(".ai")).unwrap();
        }
        // Real marker in the nested project discovers itself.
        std::fs::create_dir_all(nested.join(".ai")).unwrap();
        assert_eq!(Workspace::discover(&nested.join("deep")), Some(nested));
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn discover_parent_components_never_invent_the_cwd_workspace() {
        // ADR-405: the ancestor walk was lexical, so a stated
        // root carrying `..` invented ancestors that are not
        // physical parents: `--root ../sibling` from inside a
        // workspace walked `..` then the empty path, named
        // `.`, and discovered the cwd workspace the operator
        // had just pointed away from; `sub/../..` likewise
        // claimed the workspace through `sub/..`. A symlinked
        // start pointing outside did the same through its
        // lexical parent. Discovery must walk physical
        // ancestors, while a stated path that does reach the
        // workspace still discovers it.
        let base = std::env::temp_dir().join(format!("va-discover-parent-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        let workspace = base.join("ws");
        let other = base.join("other");
        std::fs::create_dir_all(workspace.join(".ai")).unwrap();
        std::fs::create_dir_all(workspace.join("sub")).unwrap();
        std::fs::create_dir_all(other.join("deep")).unwrap();
        // Through `..` to a sibling with no workspace: no
        // discovery, never the workspace left behind.
        assert_eq!(
            Workspace::discover(&workspace.join("sub/../../other")),
            None
        );
        assert_eq!(Workspace::discover(&workspace.join("sub/../..")), None);
        // Through `..` back into the workspace: still found,
        // and the returned root is that workspace.
        let found = Workspace::discover(&other.join("../ws/sub")).unwrap();
        assert_eq!(
            found.canonicalize().unwrap(),
            workspace.canonicalize().unwrap()
        );
        #[cfg(unix)]
        {
            // A symlinked start whose target is outside the
            // workspace is not inside it, whatever its lexical
            // parent says.
            std::os::unix::fs::symlink(other.join("deep"), workspace.join("link")).unwrap();
            assert_eq!(Workspace::discover(&workspace.join("link")), None);
        }
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn misplaced_core_contract_files_state_a_violation_instead_of_healthy() {
        // ADR-419: a stated core contract file at the
        // workspace root, or under a hyphen, case-variant, or
        // backup name inside `.ai/`, used to read as absent
        // beside coherent canonical files, so status and
        // doctor certified the canonical files as the whole
        // while the stated ticket, state, or configuration
        // never bound. Generic root documents state no
        // contract file and stay unjudged.
        let root = temp_workspace("misplaced-core");
        for name in [
            "active_task.md",
            "current_state.md",
            "ticket_contract.md",
            "project_config.md",
            "project_overview.md",
            "known_bugs.md",
            "session_context.md",
        ] {
            std::fs::write(root.join(".ai").join(name), "# canonical\n").unwrap();
        }
        std::fs::write(root.join("changelog.md"), "# mine\n").unwrap();
        std::fs::write(root.join("decisions.md"), "# mine\n").unwrap();
        assert!(misplaced_core_contract_files(&root).is_empty());
        for (stated, canonical) in [
            ("active_task.md", "active_task.md"),
            (".ai/current-state.md", "current_state.md"),
            (".ai/Ticket_Contract.MD", "ticket_contract.md"),
            (".ai/project_config.md.bak", "project_config.md"),
            ("project_overview.md", "project_overview.md"),
            (".ai/known-bugs.md", "known_bugs.md"),
            ("session_context.md~", "session_context.md"),
        ] {
            // On a case-insensitive filesystem a case-variant
            // name inside .ai/ is the canonical file itself.
            if cfg!(windows)
                && stated.to_ascii_lowercase().starts_with(".ai/")
                && stated != stated.to_ascii_lowercase()
                && !stated.contains('-')
                && !stated.contains(".bak")
            {
                continue;
            }
            std::fs::write(root.join(stated), "# stated\n").unwrap();
            let errors = misplaced_core_contract_files(&root);
            assert_eq!(errors.len(), 1, "{stated} -> {errors:?}");
            assert_eq!(errors[0].0, canonical, "{stated}");
            assert!(
                errors[0].1.contains(&format!("`{stated}`")),
                "{stated} -> {}",
                errors[0].1
            );
            let violation = Workspace::load(&root).violation.unwrap_or_default();
            assert!(
                violation.contains(&format!("`{stated}`")),
                "{stated} -> {violation}"
            );
            std::fs::remove_file(root.join(stated)).unwrap();
        }
        // A folder wearing a misplaced name states a file too.
        std::fs::create_dir(root.join(".ai/active-task.md")).unwrap();
        let errors = misplaced_core_contract_files(&root);
        assert_eq!(errors.len(), 1, "{errors:?}");
        assert!(errors[0].1.contains("`.ai/active-task.md`"), "{errors:?}");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn discover_dot_terminates_and_relative_missing_refuses() {
        // ADR-179: `.`'s parent is the empty path; mapping it back
        // to `.` must not loop forever, and a relative missing
        // start refuses instead of resolving to the cwd workspace.
        let found = Workspace::discover(Path::new("."));
        assert!(found.as_deref() != Some(Path::new("")));
        assert_eq!(Workspace::discover(Path::new("va-no-such-dir-179")), None);
    }
}
