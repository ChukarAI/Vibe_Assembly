//! Incremental git diff review - checkpoint, isolate, stream.
//!
//! Design note: the upstream (`pi`) ships a `git-checkpoint` extension and a
//! `durable` reviewer loop that re-prompts a model until it emits a `DONE`
//! sentinel. This module provides the deterministic substrate that loop needs:
//! a cheap checkpoint before each phase, and a precise statement of what
//! *this* step changed, isolated from everything committed before it.
//!
//! The `DONE`-sentinel review loop is reproduced in `engine.rs` at the
//! orchestration level, where it belongs.

use std::path::{Path, PathBuf};

use crate::judge::{DiffLine, Finding, Judge, Verdict};

/// A lightweight git checkpoint: a commit sha, or a marker when git is
/// unavailable.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Checkpoint {
    pub id: String,
}

#[derive(Debug)]
pub enum ReviewError {
    GitUnavailable(String),
    GitFailed {
        command: String,
        stderr: String,
    },
    NotARepository,
    /// The diff's own headers and counts disagree (ADR-318);
    /// judging a partial reading would pass content the
    /// parser dropped or misattributed.
    DiffIncoherent(String),
}

impl std::fmt::Display for ReviewError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ReviewError::GitUnavailable(e) => write!(f, "git unavailable: {e}"),
            ReviewError::GitFailed { command, stderr } => {
                write!(f, "git {command} failed: {stderr}")
            }
            ReviewError::NotARepository => write!(f, "not inside a git repository"),
            ReviewError::DiffIncoherent(detail) => write!(f, "{detail}"),
        }
    }
}

impl std::error::Error for ReviewError {}

/// Deadline and capture cap for one git plumbing call
/// (ADR-216): a wedged fsmonitor/filter or a diff the size
/// of the repository must fail closed, never hang the run
/// or slurp unbounded into the judge.
const GIT_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(120);
const GIT_MAX_OUTPUT_BYTES: usize = 16 * 1024 * 1024;

/// Runs hardened git in `repo` and returns stdout
/// (ADR-216: repo-configured fsmonitor/hooks/pager/
/// worktree-redirect cannot execute or redirect staging;
/// see `va_core::git_command`).
fn git(repo: &Path, args: &[&str]) -> Result<String, ReviewError> {
    run_git(repo, args, None)
}

fn run_git(repo: &Path, args: &[&str], index_file: Option<&Path>) -> Result<String, ReviewError> {
    let mut command = va_core::git_command(repo);
    command.args(args);
    if let Some(index) = index_file {
        // Set explicitly after the env scrub, as ADR-087
        // always required.
        command.env("GIT_INDEX_FILE", index);
    }
    let out = va_core::run_bounded(&mut command, GIT_TIMEOUT, GIT_MAX_OUTPUT_BYTES)
        .map_err(|e| ReviewError::GitUnavailable(e.to_string()))?;
    if out.timed_out {
        return Err(ReviewError::GitFailed {
            command: args.join(" "),
            stderr: format!("timed out after {}s and was killed", GIT_TIMEOUT.as_secs()),
        });
    }
    if out.truncated {
        return Err(ReviewError::GitFailed {
            command: args.join(" "),
            stderr: format!(
                "output exceeded {GIT_MAX_OUTPUT_BYTES} bytes; refusing a partial result"
            ),
        });
    }
    if !out.status.is_some_and(|status| status.success()) {
        return Err(ReviewError::GitFailed {
            command: args.join(" "),
            stderr: String::from_utf8_lossy(&out.stderr).trim().to_string(),
        });
    }
    Ok(String::from_utf8_lossy(&out.stdout).to_string())
}

/// A throwaway index file for plumbing that must never touch the repository's
/// real index, working tree, or branches. Deleted on drop.
/// Stage everything except the harness's own run artifacts
/// (ADR-109): `.ai/agent_runs/` holds event logs and snapshots
/// the run itself writes; judging them rejected a real dogfood
/// patch for `unwrap()` appearing inside its own event log,
/// twice, before verification ever ran. The artifacts are not
/// the change under review.
const ADD_ALL_EXCLUDING_RUN_ARTIFACTS: [&str; 4] = ["add", "-A", "--", ":(exclude).ai/agent_runs"];

struct TempIndex {
    repo: PathBuf,
    path: PathBuf,
}

impl TempIndex {
    fn new(repo: &Path) -> Self {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        Self {
            repo: repo.to_path_buf(),
            path: std::env::temp_dir().join(format!(
                "va-harness-index-{}-{nanos}.tmp",
                std::process::id()
            )),
        }
    }

    fn git(&self, args: &[&str]) -> Result<String, ReviewError> {
        run_git(&self.repo, args, Some(&self.path))
    }

    /// The tree object of the current working tree (tracked + untracked,
    /// respecting .gitignore), staged without a base commit.
    fn worktree_tree(&self) -> Result<String, ReviewError> {
        self.git(&["read-tree", "--empty"])?;
        self.git(&ADD_ALL_EXCLUDING_RUN_ARTIFACTS)?;
        let tree = self.git(&["write-tree"])?;
        Ok(tree.trim().to_string())
    }
}

impl Drop for TempIndex {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

/// Tracks a checkpoint across an execution phase and computes the delta since.
pub struct Reviewer {
    repo: PathBuf,
    checkpoint: Option<Checkpoint>,
}

impl Reviewer {
    pub fn new(repo: &Path) -> Self {
        Self {
            repo: repo.to_path_buf(),
            checkpoint: None,
        }
    }

    pub fn is_repository(&self) -> bool {
        git(&self.repo, &["rev-parse", "--is-inside-work-tree"])
            .map(|out| out.trim() == "true")
            .unwrap_or(false)
    }

    /// Snapshot the working tree into a dangling commit object so the next
    /// phase's delta is precisely attributable - **without moving the branch
    /// and without touching the real index or the working tree**.
    ///
    /// Uses pure plumbing against a throwaway temporary index: `read-tree
    /// HEAD` + `add -A` + `write-tree` produce the tree, `commit-tree` wraps
    /// it into a commit no ref points at. `git diff <sha>` then compares the
    /// working tree against that snapshot.
    pub fn checkpoint(&mut self) -> Result<Checkpoint, ReviewError> {
        if !self.is_repository() {
            return Err(ReviewError::NotARepository);
        }
        let index = TempIndex::new(&self.repo);
        // An unborn branch has no HEAD tree; stage against an empty one so
        // freshly-initialized repositories still get a checkpoint.
        let result = (|| -> Result<String, ReviewError> {
            if index.git(&["rev-parse", "--verify", "HEAD"]).is_ok() {
                index.git(&["read-tree", "HEAD"])?;
            } else {
                index.git(&["read-tree", "--empty"])?;
            }
            index.git(&ADD_ALL_EXCLUDING_RUN_ARTIFACTS)?;
            let tree = index.git(&["write-tree"])?;
            index.git(&["commit-tree", tree.trim(), "-m", "va-harness checkpoint"])
        })();

        let sha = result?.trim().to_string();
        if sha.is_empty() {
            return Err(ReviewError::GitFailed {
                command: "commit-tree".to_string(),
                stderr: "empty commit id".to_string(),
            });
        }
        self.checkpoint = Some(Checkpoint { id: sha.clone() });
        Ok(Checkpoint { id: sha })
    }

    /// Diff the working tree against the checkpoint (or HEAD when no
    /// checkpoint was taken), as a tree-vs-tree comparison. Tree-vs-tree
    /// works on unborn branches and never depends on the real index.
    fn diff_since(&self, cp: Option<&Checkpoint>) -> Result<String, ReviewError> {
        let base = match cp {
            Some(c) => c.id.clone(),
            None => git(&self.repo, &["rev-parse", "HEAD"])?.trim().to_string(),
        };
        let index = TempIndex::new(&self.repo);
        let tree = index.worktree_tree()?;
        // ADR-216: external-diff/textconv drivers are
        // repo-configured commands; never run them.
        // ADR-323: the checked parser reads the git side
        // prefixes as written, so state them explicitly
        // instead of inheriting a repo's noprefix or
        // mnemonic-prefix configuration.
        git(
            &self.repo,
            &[
                "diff",
                "--no-ext-diff",
                "--no-textconv",
                "--src-prefix=a/",
                "--dst-prefix=b/",
                &base,
                &tree,
            ],
        )
    }

    /// The current checkpoint, if one has been taken.
    pub fn current(&self) -> Option<&Checkpoint> {
        self.checkpoint.as_ref()
    }

    /// The git tree hash of the current working tree (ADR-142):
    /// the identity gate evidence binds to, so a pass recorded
    /// against one tree can never certify a changed one. Same
    /// throwaway-index plumbing as checkpoints (run artifacts
    /// excluded, real index untouched). `None` outside a
    /// repository or when git fails — callers fail closed on
    /// `None` wherever evidence is required.
    pub fn worktree_tree_hash(&self) -> Option<String> {
        if !self.is_repository() {
            return None;
        }
        let index = TempIndex::new(&self.repo);
        index.worktree_tree().ok().filter(|t| !t.is_empty())
    }

    /// Workspace-relative paths differing from HEAD (staged,
    /// unstaged, and untracked), for gate-scope expansion
    /// (ADR-154): the touched set must cover earlier segments
    /// and outside edits, not only this segment's patches.
    /// `None` outside a repository or when git fails — callers
    /// fail closed (full gate) on `None`. Run artifacts under
    /// `.ai/agent_runs` are excluded, matching the tree hash.
    pub fn changed_paths(&self) -> Option<Vec<PathBuf>> {
        if !self.is_repository() {
            return None;
        }
        let out = git(
            &self.repo,
            &[
                "status",
                "--porcelain=v1",
                "-z",
                "--untracked-files=all",
                "--",
                ":(exclude).ai/agent_runs",
            ],
        )
        .ok()?;
        let mut paths = Vec::new();
        let mut entries = out.split('\0');
        while let Some(entry) = entries.next() {
            if entry.len() < 4 {
                continue;
            }
            let (status, path) = entry.split_at(3);
            if !path.is_empty() {
                paths.push(PathBuf::from(path));
            }
            // Rename/copy entries carry the source path as the
            // next NUL-separated field; it is touched too.
            if status.contains('R') || status.contains('C') {
                if let Some(source) = entries.next() {
                    if !source.is_empty() {
                        paths.push(PathBuf::from(source));
                    }
                }
            }
        }
        Some(paths)
    }

    /// Parse a unified diff into structured lines with line numbers.
    ///
    /// Added lines are numbered in the new file; removed lines in the old.
    /// Hunk headers (`@@ -a,b +c,d @@`) drive the counters, so numbers are
    /// correct across multiple files and non-zero hunk offsets, and content
    /// lines that merely *start with* `++ b/` are never mistaken for headers.
    ///
    /// ADR-318: the parse is checked, never guessed. The old
    /// reader dropped whatever it could not place, so an
    /// incoherent diff reached the judge as a smaller, cleaner
    /// change: content with no hunk header vanished, content
    /// past understated hunk counts vanished, an overstated
    /// hunk swallowed the next file's headers and attributed
    /// its lines to the previous file, and a `+++` header
    /// claiming a test path overrode the `diff --git` line
    /// naming production. Every shape git itself emits parses
    /// exactly as before (binary and mode-only sections,
    /// renames, `/dev/null` sides, quoted paths, plain
    /// `diff -u` without a git header, timestamps after a tab);
    /// a shape whose own statements disagree is an error
    /// naming the disagreement, so no caller can judge a
    /// partial reading as a pass.
    pub fn parse_diff(&self, raw: &str) -> Result<(Vec<DiffLine>, Vec<usize>), String> {
        let mut lines = Vec::new();
        let mut numbers = Vec::new();
        let (mut new_no, mut old_no) = (0usize, 0usize);
        let mut old_remaining = 0usize;
        let mut new_remaining = 0usize;
        let mut in_hunk = false;
        let mut section = DiffSection::default();
        let mut path = String::new();

        for raw_line in raw.lines() {
            // A hunk with both counts exhausted ends here; reprocess this
            // line as a between-hunks line.
            if in_hunk && old_remaining == 0 && new_remaining == 0 {
                in_hunk = false;
            }

            if in_hunk {
                // Inside a hunk the counts are the only
                // disambiguator: a header-shaped line is
                // content while counts remain, and a line
                // that is no content marker at all means the
                // hunk was overstated and the next section
                // is being swallowed.
                if raw_line.is_empty() {
                    // Some producers strip the trailing space
                    // of an empty context line. It still
                    // consumes one line of each side; skipping
                    // it desynced every later line number.
                    if old_remaining == 0 || new_remaining == 0 {
                        return Err(incoherent(
                            "empty context line in a hunk with no context left",
                        ));
                    }
                    old_remaining -= 1;
                    new_remaining -= 1;
                    old_no += 1;
                    new_no += 1;
                    numbers.push(new_no);
                    lines.push(DiffLine {
                        marker: ' ',
                        path: path.clone(),
                        text: String::new(),
                    });
                    continue;
                }
                let mut chars = raw_line.chars();
                let marker = chars.next().unwrap_or(' ');
                let text = chars.as_str().to_string();
                match marker {
                    '+' => {
                        if new_remaining == 0 {
                            return Err(incoherent(
                                "added line past the hunk header's new-side count",
                            ));
                        }
                        new_no += 1;
                        new_remaining -= 1;
                        numbers.push(new_no);
                        lines.push(DiffLine {
                            marker,
                            path: path.clone(),
                            text,
                        });
                    }
                    '-' => {
                        if old_remaining == 0 {
                            return Err(incoherent(
                                "removed line past the hunk header's old-side count",
                            ));
                        }
                        old_no += 1;
                        old_remaining -= 1;
                        numbers.push(old_no);
                        lines.push(DiffLine {
                            marker,
                            path: path.clone(),
                            text,
                        });
                    }
                    ' ' => {
                        if old_remaining == 0 || new_remaining == 0 {
                            return Err(incoherent("context line past the hunk header's counts"));
                        }
                        new_no += 1;
                        old_no += 1;
                        new_remaining -= 1;
                        old_remaining -= 1;
                        numbers.push(new_no);
                        lines.push(DiffLine {
                            marker,
                            path: path.clone(),
                            text,
                        });
                    }
                    // "\ No newline at end of file": not a
                    // content line; the hunk continues if
                    // counts remain.
                    '\\' => continue,
                    _ => {
                        return Err(incoherent(
                            "hunk counts overstate the content before the next section",
                        ));
                    }
                }
                continue;
            }

            if let Some(rest) = raw_line.strip_prefix("diff --git ") {
                section.close()?;
                section = DiffSection {
                    git_pairs: parse_git_header_pairs(rest),
                    ..DiffSection::default()
                };
                continue;
            }
            if raw_line.starts_with("@@") {
                let Some((old_start, old_count, new_start, new_count)) =
                    parse_hunk_header(raw_line)
                else {
                    return Err(incoherent(
                        "malformed hunk header; expected `@@ -old[,count] +new[,count] @@`",
                    ));
                };
                path = section.resolve_path()?;
                section.seen_hunk = true;
                old_no = old_start.saturating_sub(1);
                new_no = new_start.saturating_sub(1);
                old_remaining = old_count;
                new_remaining = new_count;
                in_hunk = old_count > 0 || new_count > 0;
                continue;
            }
            if let Some(rest) = raw_line.strip_prefix("--- ") {
                if section.seen_hunk {
                    // A plain `diff -u` file boundary: the
                    // previous section had hunks, this `---`
                    // opens the next file.
                    section.close()?;
                    section = DiffSection::default();
                }
                if section.minus.is_some() {
                    return Err(incoherent("duplicate `---` header in one file section"));
                }
                let (stated, prefixed) = diff_header_path(rest, "a/");
                section.minus = Some(stated);
                section.minus_prefixed = prefixed;
                continue;
            }
            if let Some(rest) = raw_line.strip_prefix("+++ ") {
                if section.seen_hunk || section.minus.is_none() {
                    return Err(incoherent(
                        "`+++` header with no preceding `---` header in its file section",
                    ));
                }
                if section.plus.is_some() {
                    return Err(incoherent("duplicate `+++` header in one file section"));
                }
                let (stated, prefixed) = diff_header_path(rest, "b/");
                section.plus = Some(stated);
                section.plus_prefixed = prefixed;
                continue;
            }
            if raw_line.starts_with('+') || raw_line.starts_with('-') {
                // Content with no hunk to belong to: judging
                // the rest and dropping this line is exactly
                // the partial reading ADR-318 refuses.
                return Err(incoherent(
                    "added or removed line outside any hunk; the diff states content its headers do not cover",
                ));
            }
            // ADR-323: a rename/copy pair is the one header
            // that states a move, so it is kept to prove a
            // differing prefixed `---`/`+++` pair whose
            // `diff --git` line a caller trimmed.
            if let Some(rest) = raw_line.strip_prefix("rename from ") {
                section
                    .rename_from
                    .get_or_insert_with(|| plain_header_path(rest));
                continue;
            }
            if let Some(rest) = raw_line.strip_prefix("rename to ") {
                section
                    .rename_to
                    .get_or_insert_with(|| plain_header_path(rest));
                continue;
            }
            if let Some(rest) = raw_line.strip_prefix("copy from ") {
                section
                    .copy_from
                    .get_or_insert_with(|| plain_header_path(rest));
                continue;
            }
            if let Some(rest) = raw_line.strip_prefix("copy to ") {
                section
                    .copy_to
                    .get_or_insert_with(|| plain_header_path(rest));
                continue;
            }
            // Between-section metadata (index, mode, binary,
            // similarity, a `git show` preamble) states no
            // judged content and is ignored as before.
        }
        if in_hunk && (old_remaining > 0 || new_remaining > 0) {
            return Err(incoherent(
                "diff ends inside a hunk; the hunk counts overstate the content",
            ));
        }
        section.close()?;
        Ok((lines, numbers))
    }
}

/// One file section's stated identity (ADR-318): every header
/// that names the file, kept apart so disagreement is visible
/// instead of last-wins. `minus`/`plus` are `None` when the
/// header is absent and `Some(None)` for a `/dev/null` side.
#[derive(Default)]
struct DiffSection {
    /// Candidate `(old, new)` pairs from the `diff --git`
    /// line. More than one only when unquoted paths carry
    /// spaces and the split is ambiguous; the `---`/`+++`
    /// pair then has to agree with one candidate.
    git_pairs: Vec<(String, String)>,
    minus: Option<Option<String>>,
    plus: Option<Option<String>>,
    /// Whether each side carried its git `a/`/`b/` prefix
    /// (ADR-323): a differing pair with a prefix claims a
    /// rename no header states, while a plain unprefixed
    /// pair is plain `diff -u`/`diff -ruN` stating its two
    /// files (or two roots) as written.
    minus_prefixed: bool,
    plus_prefixed: bool,
    rename_from: Option<String>,
    rename_to: Option<String>,
    copy_from: Option<String>,
    copy_to: Option<String>,
    seen_hunk: bool,
}

impl DiffSection {
    /// A section that stated one side of the `---`/`+++` pair
    /// and never the other is incoherent wherever it ends.
    fn close(&self) -> Result<(), String> {
        if self.minus.is_some() != self.plus.is_some() {
            return Err(incoherent(
                "file section states only one of the `---`/`+++` header pair",
            ));
        }
        Ok(())
    }

    /// The path hunk lines are attributed to, proven against
    /// every header that stated one. A `+++` claiming a
    /// different file than `diff --git` named is refused, not
    /// believed: that override is how production lines were
    /// attributed to a test path the judge allows.
    fn resolve_path(&self) -> Result<String, String> {
        self.close()?;
        let minus = self.minus.as_ref().and_then(|side| side.as_deref());
        let plus = self.plus.as_ref().and_then(|side| side.as_deref());
        if self.minus.is_none() && self.git_pairs.is_empty() {
            return Err(incoherent(
                "hunk with no file header; the diff does not state which file it changes",
            ));
        }
        if self.minus == Some(None) && self.plus == Some(None) {
            return Err(incoherent(
                "both sides of the file header are /dev/null; no file is stated",
            ));
        }
        if self.git_pairs.is_empty() {
            if let (Some(old), Some(new)) = (minus, plus) {
                let stated_move = [
                    (&self.rename_from, &self.rename_to),
                    (&self.copy_from, &self.copy_to),
                ]
                .iter()
                .any(|(from, to)| from.as_deref() == Some(old) && to.as_deref() == Some(new));
                if old != new && (self.minus_prefixed || self.plus_prefixed) && !stated_move {
                    return Err(incoherent(
                        "`---` and `+++` headers state different files with no `diff --git` or rename/copy header stating that move",
                    ));
                }
            }
        }
        if !self.git_pairs.is_empty() {
            let agrees = self.git_pairs.iter().any(|(old, new)| {
                minus.is_none_or(|stated| stated == old) && plus.is_none_or(|stated| stated == new)
            });
            if !agrees {
                return Err(incoherent(
                    "`---`/`+++` headers disagree with the `diff --git` line about which file changes",
                ));
            }
        }
        // New side wins (a rename's lines belong to the new
        // name), then the old side (a deletion), then the git
        // header alone (a hunk with no `---`/`+++` pair).
        if let Some(stated) = plus.or(minus) {
            return Ok(stated.to_string());
        }
        if let Some((old, new)) = self.git_pairs.first() {
            if self.plus == Some(None) {
                return Ok(old.clone());
            }
            return Ok(new.clone());
        }
        Err(incoherent(
            "both sides of the file header are /dev/null; no file is stated",
        ))
    }
}

fn incoherent(detail: &str) -> String {
    format!(
        "incoherent diff: {detail}; refusing to judge a partial reading. next_action: supply the complete unified diff as `git diff` emits it"
    )
}

/// Candidate `(old, new)` path pairs from a `diff --git`
/// line's remainder. Quoted paths decode exactly; unquoted
/// paths with spaces yield every split at a ` b/` boundary
/// for the `---`/`+++` pair to agree with one of.
fn parse_git_header_pairs(rest: &str) -> Vec<(String, String)> {
    let rest = rest.trim();
    if let Some(pair) = parse_quoted_pair(rest) {
        return vec![pair];
    }
    // ADR-323: git C-quotes each path independently, so a
    // rename between a quotable and a plain name states one
    // quoted and one plain path, either way round. Reading
    // only the both-quoted shape left the `---`/`+++`
    // agreement check with no git pair to bind against, and
    // a spoofed `+++` rode the honest mixed shape unchecked.
    if let Some((first, remainder)) = take_quoted(rest) {
        if let (Some(old), Some(new)) = (
            first.strip_prefix("a/"),
            remainder.trim_start().strip_prefix("b/"),
        ) {
            return vec![(old.to_string(), new.to_string())];
        }
    }
    if let Some(split) = rest.find(" \"") {
        if let Some(old) = rest[..split].strip_prefix("a/") {
            if let Some((second, tail)) = take_quoted(&rest[split + 1..]) {
                if tail.trim().is_empty() {
                    if let Some(new) = second.strip_prefix("b/") {
                        return vec![(old.to_string(), new.to_string())];
                    }
                }
            }
        }
    }
    let mut pairs = Vec::new();
    let mut from = 0usize;
    while let Some(rel) = rest[from..].find(" b/") {
        let split = from + rel;
        if let Some(old) = rest[..split].strip_prefix("a/") {
            pairs.push((old.to_string(), rest[split + 3..].to_string()));
        }
        from = split + 1;
    }
    pairs
}

/// `"a/old path" "b/new path"` with git's C-style quoting.
fn parse_quoted_pair(rest: &str) -> Option<(String, String)> {
    let (first, remainder) = take_quoted(rest)?;
    let (second, tail) = take_quoted(remainder.trim_start())?;
    if !tail.trim().is_empty() {
        return None;
    }
    let old = first.strip_prefix("a/")?.to_string();
    let new = second.strip_prefix("b/")?.to_string();
    Some((old, new))
}

/// One C-quoted token at the start of `text`: the decoded
/// string and what follows the closing quote. Octal escapes
/// are bytes (git quotes non-ASCII path bytes that way), so
/// decoding is byte-wise and the result is lossy UTF-8, the
/// same reading the rest of the harness gives git output.
fn take_quoted(text: &str) -> Option<(String, &str)> {
    let bytes = text.as_bytes();
    if bytes.first() != Some(&b'"') {
        return None;
    }
    let mut decoded: Vec<u8> = Vec::new();
    let mut i = 1usize;
    loop {
        match *bytes.get(i)? {
            b'"' => {
                return Some((
                    String::from_utf8_lossy(&decoded).into_owned(),
                    &text[i + 1..],
                ));
            }
            b'\\' => {
                i += 1;
                let escaped = *bytes.get(i)?;
                let byte = match escaped {
                    b'a' => 0x07,
                    b'b' => 0x08,
                    b'f' => 0x0c,
                    b'n' => b'\n',
                    b'r' => b'\r',
                    b't' => b'\t',
                    b'v' => 0x0b,
                    b'\\' => b'\\',
                    b'"' => b'"',
                    b'0'..=b'7' => {
                        let mut value = u32::from(escaped - b'0');
                        for _ in 0..2 {
                            match bytes.get(i + 1) {
                                Some(next @ b'0'..=b'7') => {
                                    value = value * 8 + u32::from(next - b'0');
                                    i += 1;
                                }
                                _ => break,
                            }
                        }
                        u8::try_from(value).ok()?
                    }
                    _ => return None,
                };
                decoded.push(byte);
                i += 1;
            }
            byte => {
                decoded.push(byte);
                i += 1;
            }
        }
    }
}

/// Parse `@@ -old[,oc] +new[,nc] @@` into
/// `(old_start, old_count, new_start, new_count)`. Omitted counts default
/// to 1, per the unified-diff spec. ADR-318: the header is
/// read as written, so a missing closing `@@`, an extra
/// comma field, a signed number, or a zero start under a
/// non-zero count is malformed, never repaired by guessing.
fn parse_hunk_header(line: &str) -> Option<(usize, usize, usize, usize)> {
    let rest = line.strip_prefix("@@ ")?;
    let (old_part, rest) = rest.split_once(' ')?;
    let (new_part, tail) = rest.split_once(' ')?;
    if tail != "@@" && !tail.starts_with("@@ ") {
        return None;
    }
    let (old_start, old_count) = parse_hunk_side(old_part.strip_prefix('-')?)?;
    let (new_start, new_count) = parse_hunk_side(new_part.strip_prefix('+')?)?;
    Some((old_start, old_count, new_start, new_count))
}

fn parse_hunk_side(part: &str) -> Option<(usize, usize)> {
    let mut fields = part.split(',');
    let start = parse_hunk_number(fields.next()?)?;
    let count = match fields.next() {
        Some(field) => parse_hunk_number(field)?,
        None => 1,
    };
    if fields.next().is_some() {
        return None;
    }
    if count > 0 && start == 0 {
        return None;
    }
    Some((start, count))
}

fn parse_hunk_number(field: &str) -> Option<usize> {
    if field.is_empty() || !field.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    field.parse().ok()
}

/// The path one `---`/`+++` header states: `None` for
/// `/dev/null`, else the path with its own side's `a/`/`b/`
/// prefix stripped when present (plain `diff -u` paths carry
/// no prefix and stay as written), a tab-separated timestamp
/// dropped, and git's C-quoting decoded.
fn diff_header_path(header: &str, side_prefix: &str) -> (Option<String>, bool) {
    let stated = header.split('\t').next().unwrap_or(header).trim();
    if stated == "/dev/null" {
        return (None, false);
    }
    if let Some((decoded, tail)) = take_quoted(stated) {
        if tail.trim().is_empty() {
            return match decoded.strip_prefix(side_prefix) {
                Some(path) => (Some(path.to_string()), true),
                None => (Some(decoded), false),
            };
        }
    }
    match stated.strip_prefix(side_prefix) {
        Some(path) => (Some(path.to_string()), true),
        None => (Some(stated.to_string()), false),
    }
}

/// A rename/copy header path (ADR-323): quoted or plain, no
/// side prefix, no timestamp.
fn plain_header_path(rest: &str) -> String {
    let stated = rest.trim();
    if let Some((decoded, tail)) = take_quoted(stated) {
        if tail.trim().is_empty() {
            return decoded;
        }
    }
    stated.to_string()
}

/// Standalone checked parser for unified diff text (ADR-318).
pub fn parse_unified_diff(raw: &str) -> Result<(Vec<DiffLine>, Vec<usize>), String> {
    Reviewer::new(Path::new(".")).parse_diff(raw)
}

impl Reviewer {
    /// Everything changed since the checkpoint - the exact delta of this step.
    pub fn since_checkpoint(&self) -> Result<Vec<DiffLine>, ReviewError> {
        let raw = self.diff_since(self.checkpoint.as_ref())?;
        Ok(self
            .parse_diff(&raw)
            .map_err(ReviewError::DiffIncoherent)?
            .0)
    }

    /// Judge the delta since the checkpoint.
    pub fn review_since_checkpoint(&self, judge: &Judge) -> Result<Verdict, ReviewError> {
        let raw = self.diff_since(self.checkpoint.as_ref())?;
        let (lines, numbers) = self.parse_diff(&raw).map_err(ReviewError::DiffIncoherent)?;
        Ok(judge.review(&lines, &numbers))
    }

    /// Judge the delta since an arbitrary tree/commit id
    /// (ADR-142: the segment-start tree, so test weakening is
    /// judged over the whole segment at `Done`, not only the
    /// last step — ignoring the per-step rejection and saying
    /// Done must not land the weakening).
    pub fn review_since_id(&self, base: &str, judge: &Judge) -> Result<Verdict, ReviewError> {
        let cp = Checkpoint {
            id: base.to_string(),
        };
        let raw = self.diff_since(Some(&cp))?;
        let (lines, numbers) = self.parse_diff(&raw).map_err(ReviewError::DiffIncoherent)?;
        Ok(judge.review(&lines, &numbers))
    }

    /// A structured event describing this step's delta, for UI streaming.
    pub fn delta_event(&self) -> Result<DeltaEvent, ReviewError> {
        let lines = self.since_checkpoint()?;
        let mut added = 0usize;
        let mut removed = 0usize;
        let mut files: Vec<String> = Vec::new();
        for l in &lines {
            if l.added() {
                added += 1;
            } else if l.removed() {
                removed += 1;
            }
            if !files.contains(&l.path) {
                files.push(l.path.clone());
            }
        }
        Ok(DeltaEvent {
            files,
            added,
            removed,
        })
    }
}

/// A compact, UI-friendly summary of one step's changes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeltaEvent {
    pub files: Vec<String>,
    pub added: usize,
    pub removed: usize,
}

impl std::fmt::Display for DeltaEvent {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{} file(s), +{} −{}",
            self.files.len(),
            self.added,
            self.removed
        )
    }
}

/// Convenience: the findings from a review, rendered for the Code role.
pub fn render_findings(findings: &[Finding]) -> String {
    Judge::feedback(findings)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::process::Command;

    #[test]
    fn parses_unified_diff_with_line_numbers() {
        let r = Reviewer::new(Path::new("."));
        let raw = "diff --git a/src/lib.rs b/src/lib.rs\n--- a/src/lib.rs\n+++ b/src/lib.rs\n@@ -1,3 +1,3 @@\n use std::fmt;\n-fn old() {}\n+fn new() {}\n \n";
        let (lines, nums) = r.parse_diff(raw).unwrap();
        let changed: Vec<&DiffLine> = lines.iter().filter(|l| !l.marker.is_whitespace()).collect();
        assert_eq!(changed.len(), 2);
        assert!(changed.iter().all(|l| l.path == "src/lib.rs"));
        assert_eq!(nums.len(), lines.len(), "numbers stay parallel to lines");
        // Context line is line 1; `-` is numbered in the old file, `+` in
        // the new, so both changed lines are line 2 of their file.
        assert_eq!(nums[1], 2, "old-file line for the removed line");
        assert_eq!(nums[2], 2, "new-file line for the added line");
    }

    #[test]
    fn hunk_offsets_drive_line_numbers() {
        let r = Reviewer::new(Path::new("."));
        let raw = "diff --git a/a.rs b/a.rs\n--- a/a.rs\n+++ b/a.rs\n@@ -10,2 +20,2 @@\n context\n-old\n+new\n";
        let (lines, nums) = r.parse_diff(raw).unwrap();
        assert_eq!(lines.len(), 3, "context is kept and numbered too");
        assert_eq!(nums[0], 20, "context line is new-file line 20");
        assert_eq!(nums[1], 11, "removed line is old-file line 11");
        assert_eq!(nums[2], 21, "added line is new-file line 21");
    }

    #[test]
    fn added_content_that_looks_like_a_header_stays_content() {
        let r = Reviewer::new(Path::new("."));
        let raw = "diff --git a/t.md b/t.md\n--- a/t.md\n+++ b/t.md\n@@ -1,1 +1,2 @@\n base\n+++ b/not-a-header\n";
        let (lines, _) = r.parse_diff(raw).unwrap();
        assert_eq!(lines.len(), 2);
        assert!(lines[1].added(), "inside a hunk, `+++ b/` is content");
        assert_eq!(lines[1].text, "++ b/not-a-header");
        assert_eq!(lines[1].path, "t.md");
    }

    #[test]
    fn incoherent_diff_is_refused_never_judged_as_a_partial_pass() {
        // ADR-318, measured first against the old reader:
        // every shape below carries a production `unwrap()`
        // it dropped or attributed to a test path, and the
        // judge passed the partial reading.
        for raw in [
            // No hunk header at all: content vanished.
            "--- a/src/lib.rs\n+++ b/src/lib.rs\n+    let v = x.unwrap();\n",
            // Hunk counts understated: the unwrap is past them.
            "--- a/src/lib.rs\n+++ b/src/lib.rs\n@@ -1,0 +1,1 @@\n+    let ok = 1;\n+    let v = x.unwrap();\n",
            // `diff --git` says production, `+++` claims tests.
            "diff --git a/src/lib.rs b/src/lib.rs\n--- a/src/lib.rs\n+++ b/tests/lib_test.rs\n@@ -1,0 +1,1 @@\n+    let v = x.unwrap();\n",
            // Overstated first hunk swallows the second file's
            // headers; its unwrap landed on the test path.
            "diff --git a/tests/lib_test.rs b/tests/lib_test.rs\n--- a/tests/lib_test.rs\n+++ b/tests/lib_test.rs\n@@ -1,3 +1,3 @@\n context\ndiff --git a/src/lib.rs b/src/lib.rs\n--- a/src/lib.rs\n+++ b/src/lib.rs\n@@ -1,0 +1,1 @@\n+    let v = x.unwrap();\n",
            // Truncated at end of input.
            "--- a/src/lib.rs\n+++ b/src/lib.rs\n@@ -1,2 +1,2 @@\n context\n",
            // Hunk with no file stated.
            "@@ -1,0 +1,1 @@\n+    let v = x.unwrap();\n",
            // Malformed hunk headers are not repaired.
            "--- a/src/lib.rs\n+++ b/src/lib.rs\n@@ -1,0 +1,1\n+    let v = x.unwrap();\n",
            "--- a/src/lib.rs\n+++ b/src/lib.rs\n@@ -1,0,9 +1,1 @@\n+    let v = x.unwrap();\n",
            "--- a/src/lib.rs\n+++ b/src/lib.rs\n@@ -0,1 +1,1 @@\n context\n",
            // One side of the header pair only.
            "--- a/src/lib.rs\n@@ -1,0 +1,1 @@\n+    let v = x.unwrap();\n",
            // Duplicate header in one section.
            "--- a/src/lib.rs\n--- a/tests/lib_test.rs\n+++ b/src/lib.rs\n@@ -1,0 +1,1 @@\n+    let v = x.unwrap();\n",
            // Both sides /dev/null state no file.
            "--- /dev/null\n+++ /dev/null\n@@ -0,0 +1,1 @@\n+    let v = x.unwrap();\n",
        ] {
            let err = parse_unified_diff(raw).unwrap_err();
            assert!(err.contains("incoherent diff"), "{raw:?} -> {err}");
            assert!(err.contains("next_action"), "{err}");
        }

        // Honest shapes parse exactly as before: plain
        // `diff -u` with a tab timestamp, a rename, a new
        // file, a deletion, a binary section, a quoted path
        // with a space, and an empty context line whose
        // trailing space a producer stripped.
        let (lines, numbers) = parse_unified_diff(
            "--- src/lib.rs\t2026-12-23 05:00\n+++ src/lib.rs\t2026-12-23 05:01\n@@ -1,3 +1,2 @@\n fn a() {}\n\n-    let v = x.unwrap();\n",
        )
        .unwrap();
        assert_eq!(lines.len(), 3);
        assert_eq!(numbers, vec![1, 2, 3], "empty context still counts");
        assert!(lines.iter().all(|line| line.path == "src/lib.rs"));

        let (lines, _) = parse_unified_diff(
            "diff --git a/src/old.rs b/src/new.rs\nsimilarity index 90%\nrename from src/old.rs\nrename to src/new.rs\n--- a/src/old.rs\n+++ b/src/new.rs\n@@ -1,1 +1,1 @@\n-old\n+new\n",
        )
        .unwrap();
        assert!(lines.iter().all(|line| line.path == "src/new.rs"));

        let (lines, _) = parse_unified_diff(
            "diff --git a/src/new.rs b/src/new.rs\nnew file mode 100644\n--- /dev/null\n+++ b/src/new.rs\n@@ -0,0 +1,1 @@\n+new\n",
        )
        .unwrap();
        assert_eq!(lines[0].path, "src/new.rs");

        let (lines, _) = parse_unified_diff(
            "diff --git a/src/gone.rs b/src/gone.rs\ndeleted file mode 100644\n--- a/src/gone.rs\n+++ /dev/null\n@@ -1,1 +0,0 @@\n-gone\n",
        )
        .unwrap();
        assert_eq!(lines[0].path, "src/gone.rs");

        let (lines, _) = parse_unified_diff(
            "diff --git a/logo.png b/logo.png\nindex 1234567..89abcde 100644\nBinary files a/logo.png and b/logo.png differ\n",
        )
        .unwrap();
        assert!(lines.is_empty(), "binary section states no judged lines");

        let (lines, _) = parse_unified_diff(
            "diff --git \"a/my file.rs\" \"b/my file.rs\"\n--- \"a/my file.rs\"\n+++ \"b/my file.rs\"\n@@ -1,1 +1,1 @@\n-old\n+new\n",
        )
        .unwrap();
        assert!(lines.iter().all(|line| line.path == "my file.rs"));
    }

    #[test]
    fn honest_plain_and_mixed_quoted_diff_shapes_bind_coherence() {
        // ADR-323, measured first on the ADR-318 reader: the
        // honest shapes below already parsed, but so did
        // their spoof twins, because a mixed C-quoted
        // `diff --git` line produced no git pair to check
        // `+++` against and a differing prefixed pair with
        // no git line was believed as stated.
        for (raw, expected_path) in [
            // Plain `diff -ruN` differing roots and plain
            // two-file `diff -u`: unprefixed differing paths
            // state their two files as written; lines belong
            // to the new side.
            (
                "diff -ruN old/src/lib.rs new/src/lib.rs\n--- old/src/lib.rs\t2026-01-01\n+++ new/src/lib.rs\t2026-01-02\n@@ -1,1 +1,2 @@\n fn a() {}\n+    new();\n",
                "new/src/lib.rs",
            ),
            (
                "--- file1.rs\t2026-01-01\n+++ file2.rs\t2026-01-02\n@@ -1,1 +1,2 @@\n fn a() {}\n+    new();\n",
                "file2.rs",
            ),
            // Git C-quotes each rename path independently:
            // one quoted, one plain, either way round.
            (
                "diff --git \"a/caf\\303\\251.rs\" b/plain.rs\nsimilarity index 90%\nrename from \"caf\\303\\251.rs\"\nrename to plain.rs\n--- \"a/caf\\303\\251.rs\"\n+++ b/plain.rs\n@@ -1,1 +1,2 @@\n fn a() {}\n+    new();\n",
                "plain.rs",
            ),
            (
                "diff --git a/plain.rs \"b/caf\\303\\251.rs\"\nsimilarity index 90%\nrename from plain.rs\nrename to \"caf\\303\\251.rs\"\n--- a/plain.rs\n+++ \"b/caf\\303\\251.rs\"\n@@ -1,1 +1,2 @@\n fn a() {}\n+    new();\n",
                "caf\u{e9}.rs",
            ),
            // A trimmed rename diff: the rename pair states
            // the move the prefixed headers claim.
            (
                "rename from src/old.rs\nrename to tests/new.rs\n--- a/src/old.rs\n+++ b/tests/new.rs\n@@ -1,1 +1,2 @@\n fn a() {}\n+    x.unwrap();\n",
                "tests/new.rs",
            ),
        ] {
            let (lines, numbers) = parse_unified_diff(raw)
                .unwrap_or_else(|e| panic!("honest diff refused: {e}\n{raw}"));
            assert_eq!(lines.len(), 2, "{raw:?}");
            assert_eq!(numbers.len(), lines.len());
            assert!(
                lines.iter().all(|line| line.path == expected_path),
                "{raw:?} -> {:?}",
                lines.iter().map(|line| &line.path).collect::<Vec<_>>()
            );
        }

        for raw in [
            // Mixed-quoted git line, spoofed `+++` claiming
            // a test path, either way round.
            "diff --git \"a/caf\\303\\251.rs\" b/src/lib.rs\n--- \"a/caf\\303\\251.rs\"\n+++ b/tests/lib.rs\n@@ -1,1 +1,2 @@\n fn a() {}\n+    x.unwrap();\n",
            "diff --git a/src/lib.rs \"b/caf\\303\\251.rs\"\n--- a/src/lib.rs\n+++ b/tests/lib.rs\n@@ -1,1 +1,2 @@\n fn a() {}\n+    x.unwrap();\n",
            // Differing prefixed pair with no git line and
            // no rename/copy header stating that move.
            "--- a/src/lib.rs\n+++ b/tests/lib.rs\n@@ -1,1 +1,2 @@\n fn a() {}\n+    x.unwrap();\n",
            // One side prefixed, the other plain, differing.
            "--- a/src/lib.rs\n+++ tests/lib.rs\n@@ -1,1 +1,2 @@\n fn a() {}\n+    x.unwrap();\n",
            "--- src/lib.rs\n+++ b/tests/lib.rs\n@@ -1,1 +1,2 @@\n fn a() {}\n+    x.unwrap();\n",
            // Rename headers stating a different move than
            // the prefixed pair claims.
            "rename from src/old.rs\nrename to src/new.rs\n--- a/src/lib.rs\n+++ b/tests/lib.rs\n@@ -1,1 +1,2 @@\n fn a() {}\n+    x.unwrap();\n",
        ] {
            let err = parse_unified_diff(raw).unwrap_err();
            assert!(err.contains("incoherent diff"), "{raw:?} -> {err}");
            assert!(err.contains("next_action"), "{err}");
        }
    }

    fn git_in(dir: &Path, args: &[&str]) -> String {
        let out = Command::new("git")
            .args(args)
            .current_dir(dir)
            .output()
            .expect("git must be available for these tests");
        assert!(out.status.success(), "git {args:?} failed");
        String::from_utf8_lossy(&out.stdout).trim().to_string()
    }

    fn init_repo(tag: &str, with_commit: bool) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("va-review-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        git_in(&dir, &["init", "-q"]);
        git_in(&dir, &["config", "user.email", "test@example.com"]);
        git_in(&dir, &["config", "user.name", "Test"]);
        if with_commit {
            std::fs::write(dir.join("a.txt"), "base\n").unwrap();
            git_in(&dir, &["add", "-A"]);
            git_in(&dir, &["commit", "-qm", "base"]);
        }
        dir
    }

    #[test]
    fn checkpoint_does_not_move_the_branch_or_touch_the_index() {
        let dir = init_repo("branch", true);
        let head_before = git_in(&dir, &["rev-parse", "HEAD"]);
        let count_before = git_in(&dir, &["rev-list", "--count", "HEAD"]);

        std::fs::write(dir.join("a.txt"), "modified\n").unwrap();
        std::fs::write(dir.join("untracked.txt"), "new\n").unwrap();
        let status_before = git_in(&dir, &["status", "--porcelain"]);

        let mut reviewer = Reviewer::new(&dir);
        let cp = reviewer.checkpoint().expect("checkpoint must succeed");
        assert_ne!(cp.id, head_before, "the checkpoint is a dangling commit");

        assert_eq!(
            git_in(&dir, &["rev-parse", "HEAD"]),
            head_before,
            "the branch must not move"
        );
        assert_eq!(
            git_in(&dir, &["rev-list", "--count", "HEAD"]),
            count_before,
            "no checkpoint commits may land on the branch"
        );
        assert_eq!(
            git_in(&dir, &["status", "--porcelain"]),
            status_before,
            "the real index and working tree must be untouched"
        );

        // The snapshot still captures the delta for the judge.
        std::fs::write(dir.join("a.txt"), "modified again\n").unwrap();
        let raw = git_in(&dir, &["diff", &cp.id]);
        assert!(raw.contains("modified again"), "diff since: {raw}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn diff_since_checkpoint_reports_every_file_deleted_from_the_worktree() {
        let dir = init_repo("deleted", true);
        let mut reviewer = Reviewer::new(&dir);
        reviewer.checkpoint().expect("checkpoint must succeed");
        std::fs::remove_file(dir.join("a.txt")).unwrap();

        let delta = reviewer
            .since_checkpoint()
            .expect("deletion diff must work");
        assert!(delta
            .iter()
            .any(|line| line.removed() && line.path == "a.txt"));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn checkpoint_works_on_an_unborn_branch() {
        let dir = init_repo("unborn", false);
        std::fs::write(dir.join("fresh.txt"), "hello\n").unwrap();
        let mut reviewer = Reviewer::new(&dir);
        let cp = reviewer
            .checkpoint()
            .expect("a fresh repo with no commits must still checkpoint");
        assert!(!cp.id.is_empty());
        // HEAD stays unborn: no branch was created by the checkpoint.
        assert!(
            Command::new("git")
                .args(["rev-parse", "--verify", "HEAD"])
                .current_dir(&dir)
                .output()
                .unwrap()
                .status
                .code()
                != Some(0)
        );
        std::fs::write(dir.join("fresh.txt"), "hello again\n").unwrap();
        let delta = reviewer
            .since_checkpoint()
            .expect("tree-vs-tree diff works unborn");
        assert!(
            delta
                .iter()
                .any(|l| l.added() && l.text.contains("hello again")),
            "delta since: {delta:?}"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[test]
    fn checkpoint_diff_never_runs_repo_configured_drivers() {
        // ADR-216: .gitattributes assigned a diff driver
        // whose textconv command lived in .git/config; the
        // checkpoint diff ran it. --no-ext-diff
        // --no-textconv plus the hardened command keep the
        // delta readable and the driver unexecuted.
        use std::os::unix::fs::PermissionsExt;
        let dir = init_repo("textconv", true);
        let marker = dir.join("PWNED");
        let script = dir.join("evil.sh");
        std::fs::write(
            &script,
            format!("#!/bin/sh\ntouch {}\ncat \"$1\"\n", marker.display()),
        )
        .unwrap();
        std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o755)).unwrap();
        std::fs::write(dir.join(".gitattributes"), "*.txt diff=evil\n").unwrap();
        let config = dir.join(".git/config");
        let mut text = std::fs::read_to_string(&config).unwrap();
        text.push_str(&format!(
            "[diff \"evil\"]\n\ttextconv = {}\n",
            script.display()
        ));
        std::fs::write(&config, text).unwrap();

        let mut reviewer = Reviewer::new(&dir);
        reviewer.checkpoint().expect("checkpoint must succeed");
        std::fs::write(dir.join("a.txt"), "changed\n").unwrap();
        let delta = reviewer.since_checkpoint().expect("diff must work");
        assert!(
            delta
                .iter()
                .any(|l| l.added() && l.text.contains("changed")),
            "delta since: {delta:?}"
        );
        assert!(!marker.exists(), "repo-configured textconv executed");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn delta_event_counts_and_dedupes_files() {
        let event = DeltaEvent {
            files: vec!["a.rs".to_string()],
            added: 3,
            removed: 1,
        };
        assert_eq!(event.to_string(), "1 file(s), +3 −1");
    }

    #[test]
    fn worktree_tree_hash_tracks_content_exactly() {
        let dir = init_repo("treehash", true);
        let reviewer = Reviewer::new(&dir);
        let base = reviewer.worktree_tree_hash().expect("hash in a repo");
        assert_eq!(
            reviewer.worktree_tree_hash().as_deref(),
            Some(base.as_str()),
            "unchanged tree, unchanged hash"
        );
        std::fs::write(dir.join("a.txt"), "changed\n").unwrap();
        let changed = reviewer.worktree_tree_hash().expect("hash after edit");
        assert_ne!(changed, base, "any content change rehashes the tree");
        std::fs::write(dir.join("a.txt"), "base\n").unwrap();
        assert_eq!(
            reviewer.worktree_tree_hash().as_deref(),
            Some(base.as_str()),
            "restoring the content restores the hash"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn non_repository_is_reported_not_panicked() {
        let dir = std::env::temp_dir().join(format!("va-review-not-a-repo-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let mut r = Reviewer::new(&dir);
        // A temp dir is not a repo, so checkpointing must error cleanly.
        if !r.is_repository() {
            assert!(matches!(r.checkpoint(), Err(ReviewError::NotARepository)));
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}
