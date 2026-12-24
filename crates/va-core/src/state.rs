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
                Err(_) => {}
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
        // A refused state file is the root cause; the contract
        // verdict on the empty substitute would mask it.
        let violation = refusal.or_else(|| validate_contract(&active_task));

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
            state_file: parse_state_file(&state_raw),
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
    fn discover_dot_terminates_and_relative_missing_refuses() {
        // ADR-179: `.`'s parent is the empty path; mapping it back
        // to `.` must not loop forever, and a relative missing
        // start refuses instead of resolving to the cwd workspace.
        let found = Workspace::discover(Path::new("."));
        assert!(found.as_deref() != Some(Path::new("")));
        assert_eq!(Workspace::discover(Path::new("va-no-such-dir-179")), None);
    }
}
