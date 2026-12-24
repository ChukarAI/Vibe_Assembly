//! Multi-Branch Speculative Tournament Mode (`va-harness::tournament`).
//!
//! Evaluates multiple competing patch candidates in parallel across forked DAG branches:
//! * Forks $N$ candidate branches from the last verified node in `va-harness::session`.
//! * Tests candidates in isolated memory buffers/sandboxes.
//! * Disqualifies candidates that fail verification or trigger `judge` slop violations.
//! * Scores surviving candidates by (1) zero warnings, (2) minimal diff churn, (3) lowest cost/latency.
//! * Commits the winner and records a multi-parent merge node in the trajectory DAG.

use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashSet};
use std::path::{Component, Path, PathBuf};

use crate::judge::{DiffLine, Judge, Verdict};
use crate::patcher::{apply_patch, PatchOp};
use crate::sandbox::{SandboxConfig, SandboxExecutor};
use crate::session::{NodeId, NodeKind, Session, SessionError};

/// Tournament bounds (ADR-184): candidate/patch counts and
/// replacement size are capped so one MCP call cannot fork
/// unbounded branches, run unbounded verifications, or carry
/// unbounded patch text.
pub const MAX_TOURNAMENT_CANDIDATES: usize = 16;
pub const MAX_TOURNAMENT_PATCHES: usize = 32;
pub const MAX_TOURNAMENT_REPLACEMENT_BYTES: usize = 1024 * 1024;

/// A candidate solution proposed for a task step.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CandidatePatch {
    pub id: String,
    pub description: String,
    pub patches: Vec<(PathBuf, PatchOp)>,
    #[serde(default)]
    pub cost_micros: u64,
    #[serde(default)]
    pub latency_ms: u64,
}

/// The evaluation outcome for one candidate branch.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CandidateEvaluation {
    pub candidate_id: String,
    pub branch_node_id: NodeId,
    pub verified: bool,
    pub judge_passed: bool,
    pub findings: Vec<String>,
    pub warnings_count: usize,
    pub lines_churn: usize,
    pub cost_micros: u64,
    pub latency_ms: u64,
    pub disqualified: bool,
    pub disqualification_reason: Option<String>,
}

/// The final outcome of a speculative tournament.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TournamentOutcome {
    pub winner_id: Option<String>,
    pub winner_branch_id: Option<NodeId>,
    pub merge_node_id: Option<NodeId>,
    pub evaluations: Vec<CandidateEvaluation>,
}

#[derive(Debug)]
pub enum TournamentError {
    Session(SessionError),
    Io(std::io::Error),
    NoCandidates,
    PatchFailed(String),
}

impl std::fmt::Display for TournamentError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            TournamentError::Session(e) => write!(f, "session error: {e}"),
            TournamentError::Io(e) => write!(f, "io error: {e}"),
            TournamentError::NoCandidates => {
                write!(f, "no candidate patches provided for tournament")
            }
            TournamentError::PatchFailed(s) => write!(f, "patch failed: {s}"),
        }
    }
}

impl std::error::Error for TournamentError {}

impl From<SessionError> for TournamentError {
    fn from(e: SessionError) -> Self {
        TournamentError::Session(e)
    }
}

impl From<std::io::Error> for TournamentError {
    fn from(e: std::io::Error) -> Self {
        TournamentError::Io(e)
    }
}

pub struct SpeculativeTournament {
    repo_root: PathBuf,
    sandbox: SandboxExecutor,
    judge: Judge,
    verification_commands: Vec<String>,
}

impl SpeculativeTournament {
    pub fn new(repo_root: &Path) -> Self {
        let sandbox_config = SandboxConfig::default_for(repo_root);
        Self {
            repo_root: repo_root.to_path_buf(),
            sandbox: SandboxExecutor::new(sandbox_config),
            judge: Judge::with_defaults(),
            verification_commands: Vec::new(),
        }
    }

    pub fn with_verification_command(mut self, cmd: impl Into<String>) -> Self {
        self.verification_commands.push(cmd.into());
        self
    }

    pub fn with_judge(mut self, judge: Judge) -> Self {
        self.judge = judge;
        self
    }

    /// Run the speculative tournament across candidate patches.
    ///
    /// Hostile-input contract (ADR-184): every candidate is
    /// validated and precomputed in memory before any file is
    /// written. Patch paths must be workspace-relative,
    /// non-secret, existing regular files (no symlink escape,
    /// no traversal, no binary target treated as empty);
    /// duplicate ids and empty patch sets are disqualified,
    /// never silently merged or crowned; patches to one file
    /// apply cumulatively, so the bytes verification judged
    /// are exactly the bytes the winner lands; a write or
    /// verification failure disqualifies and restores, it does
    /// not abort mid-tree leaving a candidate applied.
    pub fn run(
        &mut self,
        session: &mut Session,
        candidates: &[CandidatePatch],
    ) -> Result<TournamentOutcome, TournamentError> {
        if candidates.is_empty() {
            return Err(TournamentError::NoCandidates);
        }
        if candidates.len() > MAX_TOURNAMENT_CANDIDATES {
            return Err(TournamentError::PatchFailed(format!(
                "{} candidates, over the {MAX_TOURNAMENT_CANDIDATES}-candidate tournament cap",
                candidates.len()
            )));
        }
        let canonical_root = self.repo_root.canonicalize().map_err(TournamentError::Io)?;

        // ADR-373: an empty session has no node to fork
        // from, and pushing the first candidate fork
        // marker as the root built a checkpoint the loader
        // refuses (a fork marker branches from one node),
        // so a fresh-workspace tournament persisted a
        // session no later tool could load. Seed a root
        // first, as the recursive loop does, and fork
        // every candidate from the base.
        let base_node = match session.last_verified()?.or_else(|| session.head()) {
            Some(id) => id,
            None => {
                let id = session.push(NodeKind::Prompt {
                    role: "system".into(),
                    text: "tournament base".into(),
                });
                session.commit()?;
                id
            }
        };

        let mut evaluations = Vec::with_capacity(candidates.len());
        // Precomputed (original, final) per file, per candidate:
        // the winner lands these exact bytes or nothing.
        let mut prepared: Vec<Option<BTreeMap<PathBuf, (String, String)>>> =
            Vec::with_capacity(candidates.len());
        let mut seen_ids: HashSet<String> = HashSet::new();

        for candidate in candidates {
            let branch_id = session.fork(
                base_node,
                &format!(
                    "tournament candidate {}: {}",
                    candidate.id, candidate.description
                ),
            )?;

            let mut eval = CandidateEvaluation {
                candidate_id: candidate.id.clone(),
                branch_node_id: branch_id,
                verified: true,
                judge_passed: true,
                findings: Vec::new(),
                warnings_count: 0,
                lines_churn: 0,
                cost_micros: candidate.cost_micros,
                latency_ms: candidate.latency_ms,
                disqualified: false,
                disqualification_reason: None,
            };

            let files = match self.prepare_candidate(candidate, &canonical_root, &mut seen_ids) {
                Ok(files) => files,
                Err(reason) => {
                    eval.disqualified = true;
                    eval.verified = false;
                    eval.disqualification_reason = Some(reason);
                    evaluations.push(eval);
                    prepared.push(None);
                    continue;
                }
            };

            // Write the precomputed finals for judging and
            // verification; any failure restores every original
            // before the next candidate is touched.
            let mut write_error: Option<String> = None;
            for (rel_path, (_original, final_content)) in &files {
                if let Err(e) = write_tournament_file(&self.repo_root, rel_path, final_content) {
                    write_error = Some(format!(
                        "cannot write {}: {e}",
                        crate::display_rel_path(rel_path)
                    ));
                    break;
                }
            }
            if let Some(reason) = write_error {
                self.restore_originals(&files)?;
                eval.disqualified = true;
                eval.verified = false;
                eval.disqualification_reason = Some(reason);
                evaluations.push(eval);
                prepared.push(None);
                continue;
            }

            let mut diff_lines = Vec::new();
            let mut line_numbers = Vec::new();
            for (rel_path, (original, final_content)) in &files {
                for (line, lineno) in compute_diff(rel_path, original, final_content) {
                    diff_lines.push(line);
                    line_numbers.push(lineno);
                }
            }
            eval.lines_churn = diff_lines
                .iter()
                .filter(|l| l.marker == '+' || l.marker == '-')
                .count();

            match self.judge.review(&diff_lines, &line_numbers) {
                Verdict::Pass => {
                    eval.judge_passed = true;
                }
                Verdict::Reject(findings) => {
                    eval.judge_passed = false;
                    eval.disqualified = true;
                    eval.findings = findings.iter().map(|f| format!("{f}")).collect();
                    eval.disqualification_reason =
                        Some(format!("judge rejection: {}", Judge::feedback(&findings)));
                }
            }

            if !eval.disqualified {
                for cmd in &self.verification_commands {
                    match self.sandbox.execute(cmd, None) {
                        Ok(res) if res.success => {
                            eval.warnings_count += res
                                .stderr
                                .lines()
                                .chain(res.stdout.lines())
                                .filter(|l| l.contains("warning:") || l.contains("warning["))
                                .count();
                        }
                        Ok(res) => {
                            eval.verified = false;
                            eval.disqualified = true;
                            eval.disqualification_reason = Some(format!(
                                "verification `{cmd}` failed (code {:?}): {}",
                                res.exit_code, res.stderr
                            ));
                            break;
                        }
                        Err(e) => {
                            // A verification that could not run
                            // disqualifies this candidate; it
                            // must not abort the tournament with
                            // the candidate still applied.
                            eval.verified = false;
                            eval.disqualified = true;
                            eval.disqualification_reason =
                                Some(format!("verification `{cmd}` could not run: {e}"));
                            break;
                        }
                    }
                }
            }

            // Restore the clean baseline before the next
            // candidate, whatever the verdict was. A restore
            // failure is loud: the workspace is dirty and no
            // outcome may claim otherwise.
            self.restore_originals(&files)?;
            prepared.push(if eval.disqualified { None } else { Some(files) });
            evaluations.push(eval);
        }

        let winner_opt = TournamentScorer::select_winner(&evaluations);
        if let Some(winner) = winner_opt {
            let winner_index = evaluations
                .iter()
                .position(|e| e.candidate_id == winner.candidate_id && !e.disqualified)
                .expect("winner evaluation must exist");
            let winning_candidate = &candidates[winner_index];
            let files = prepared[winner_index]
                .as_ref()
                .expect("qualified candidate carries precomputed files");

            // Drift check: if a target moved since evaluation
            // (verification side effect, external edit), landing
            // the winner would overwrite that change blind.
            for (rel_path, (original, _final)) in files {
                let current = va_core::router::read_workspace_text(
                    &self.repo_root,
                    rel_path,
                    crate::repomap::MAX_GRAPH_FILE_BYTES,
                )
                .map_err(|e| TournamentError::Io(std::io::Error::other(e)))?;
                if current != *original {
                    return Err(TournamentError::PatchFailed(format!(
                        "{} changed during the tournament; winner not applied over drift",
                        crate::display_rel_path(rel_path)
                    )));
                }
            }
            for (rel_path, (_original, final_content)) in files {
                if let Err(e) = write_tournament_file(&self.repo_root, rel_path, final_content) {
                    // Best-effort rollback, then fail loud: no
                    // winner is claimed for bytes that did not land.
                    let _ = self.restore_originals(files);
                    return Err(TournamentError::PatchFailed(format!(
                        "winner patch could not land on {}: {e}",
                        crate::display_rel_path(rel_path)
                    )));
                }
            }

            let candidate_branch_ids: Vec<NodeId> =
                evaluations.iter().map(|e| e.branch_node_id).collect();
            let merge_node_id = session.push_merging(
                candidate_branch_ids,
                NodeKind::Thought {
                    text: format!(
                        "Tournament winner: candidate `{}` ({}) - churn: {} lines, warnings: {}, cost: {} micros",
                        winner.candidate_id,
                        winning_candidate.description,
                        winner.lines_churn,
                        winner.warnings_count,
                        winner.cost_micros
                    ),
                },
            );
            session.commit()?;
            let _ = session.record_telemetry(
                merge_node_id,
                Some(winner.cost_micros),
                Some(winner.latency_ms),
            );

            Ok(TournamentOutcome {
                winner_id: Some(winner.candidate_id.clone()),
                winner_branch_id: Some(winner.branch_node_id),
                merge_node_id: Some(merge_node_id),
                evaluations,
            })
        } else {
            Ok(TournamentOutcome {
                winner_id: None,
                winner_branch_id: None,
                merge_node_id: None,
                evaluations,
            })
        }
    }

    /// Validate one candidate and precompute its final file
    /// contents in memory. Nothing is written here; an `Err`
    /// is the disqualification reason.
    fn prepare_candidate(
        &self,
        candidate: &CandidatePatch,
        canonical_root: &Path,
        seen_ids: &mut HashSet<String>,
    ) -> Result<BTreeMap<PathBuf, (String, String)>, String> {
        if candidate.id.trim().is_empty()
            || candidate.id.len() > 128
            || candidate.id.chars().any(|c| c.is_control())
        {
            return Err("candidate id is empty, overlong, or control-bearing".to_string());
        }
        if !seen_ids.insert(candidate.id.clone()) {
            return Err(format!(
                "duplicate candidate id `{}`; ids must be unique or the winner lookup lands the wrong patches",
                candidate.id
            ));
        }
        if candidate.patches.is_empty() {
            return Err(
                "candidate carries no patches; an empty candidate must not win on zero churn"
                    .to_string(),
            );
        }
        if candidate.patches.len() > MAX_TOURNAMENT_PATCHES {
            return Err(format!(
                "{} patches, over the {MAX_TOURNAMENT_PATCHES}-patch tournament cap",
                candidate.patches.len()
            ));
        }
        let mut files: BTreeMap<PathBuf, (String, String)> = BTreeMap::new();
        for (rel_path, op) in &candidate.patches {
            if op.replacement.len() > MAX_TOURNAMENT_REPLACEMENT_BYTES {
                return Err(format!(
                    "replacement for {} is over the {MAX_TOURNAMENT_REPLACEMENT_BYTES}-byte cap",
                    crate::display_rel_path(rel_path)
                ));
            }
            // Workspace-relative normal components only:
            // absolute paths, `..`, and prefixes never reach a
            // join that could escape the workspace.
            let mut normalized = PathBuf::new();
            for component in rel_path.components() {
                match component {
                    Component::Normal(part) => normalized.push(part),
                    Component::CurDir => {}
                    _ => {
                        return Err(format!(
                            "patch path {} is not workspace-relative",
                            rel_path.display()
                        ))
                    }
                }
            }
            if normalized.as_os_str().is_empty() {
                return Err("patch path is empty".to_string());
            }
            if crate::is_secret_path(&normalized) {
                return Err(format!(
                    "patch path {} is a secret-looking path",
                    crate::display_rel_path(&normalized)
                ));
            }
            if !files.contains_key(&normalized) {
                let full = self.repo_root.join(&normalized);
                let metadata = std::fs::symlink_metadata(&full).map_err(|e| {
                    format!(
                        "patch target {} cannot be read: {e}",
                        crate::display_rel_path(&normalized)
                    )
                })?;
                if metadata.file_type().is_symlink() || !metadata.is_file() {
                    return Err(format!(
                        "patch target {} is not a regular file (symlinks are not followed)",
                        crate::display_rel_path(&normalized)
                    ));
                }
                if metadata.len() > crate::repomap::MAX_GRAPH_FILE_BYTES {
                    return Err(format!(
                        "patch target {} is over the {}-byte cap",
                        crate::display_rel_path(&normalized),
                        crate::repomap::MAX_GRAPH_FILE_BYTES
                    ));
                }
                let canonical = full.canonicalize().map_err(|e| {
                    format!(
                        "patch target {} cannot be resolved: {e}",
                        crate::display_rel_path(&normalized)
                    )
                })?;
                if !canonical.starts_with(canonical_root) {
                    return Err(format!(
                        "patch target {} resolves outside the workspace",
                        crate::display_rel_path(&normalized)
                    ));
                }
                // ADR-214: an innocent alias to a secret file
                // is a secret patch target, whatever its name.
                if canonical
                    .strip_prefix(canonical_root)
                    .map(crate::is_secret_path)
                    .unwrap_or(true)
                {
                    return Err(format!(
                        "patch target {} is a secret-looking path",
                        crate::display_rel_path(&normalized)
                    ));
                }
                // Binary/non-UTF-8 targets refuse: treating an
                // unreadable file as empty used to destroy it
                // with no original to restore.
                let original = va_core::router::read_bounded_text(
                    &canonical,
                    crate::repomap::MAX_GRAPH_FILE_BYTES,
                )
                .map_err(|e| {
                    format!(
                        "patch target {} is unreadable or non-UTF-8: {e}",
                        crate::display_rel_path(&normalized)
                    )
                })?;
                files.insert(normalized.clone(), (original.clone(), original));
            }
            let entry = files.get_mut(&normalized).expect("inserted above");
            entry.1 = apply_patch(&entry.1, op).map_err(|e| {
                format!(
                    "patch failed for {}: {e}",
                    crate::display_rel_path(&normalized)
                )
            })?;
        }
        Ok(files)
    }

    fn restore_originals(
        &self,
        files: &BTreeMap<PathBuf, (String, String)>,
    ) -> Result<(), TournamentError> {
        let mut failures = Vec::new();
        for (rel_path, (original, _final)) in files {
            if let Err(e) = write_tournament_file(&self.repo_root, rel_path, original) {
                failures.push(format!("{}: {e}", crate::display_rel_path(rel_path)));
            }
        }
        if failures.is_empty() {
            Ok(())
        } else {
            Err(TournamentError::PatchFailed(format!(
                "could not restore original file(s) after tournament candidate: {}",
                failures.join("; ")
            )))
        }
    }
}

/// Write one tournament file through the ADR-213 boundary
/// (ADR-214): confined parent, no symlinked final component,
/// atomic rename instead of a truncating `fs::write` that
/// follows a swapped symlink outside.
fn write_tournament_file(root: &Path, rel: &Path, content: &str) -> std::io::Result<()> {
    let target =
        va_core::router::workspace_write_target(root, rel).map_err(std::io::Error::other)?;
    va_core::runtime::AtomicStateSync::write_atomic(&target, content.as_bytes())
}

pub struct TournamentScorer;

impl TournamentScorer {
    /// Select the highest-ranking candidate among survivors.
    ///
    /// Ranking criteria:
    /// 1. Qualified (verified && judge_passed)
    /// 2. Lowest `warnings_count` (zero warnings preferred)
    /// 3. Minimal diff churn (`lines_churn` - fewest lines touched)
    /// 4. Lowest `cost_micros` / latency
    pub fn select_winner(evaluations: &[CandidateEvaluation]) -> Option<&CandidateEvaluation> {
        let mut survivors: Vec<&CandidateEvaluation> = evaluations
            .iter()
            .filter(|e| !e.disqualified && e.verified && e.judge_passed)
            .collect();

        if survivors.is_empty() {
            return None;
        }

        survivors.sort_by(|a, b| {
            a.warnings_count
                .cmp(&b.warnings_count)
                .then_with(|| a.lines_churn.cmp(&b.lines_churn))
                .then_with(|| a.cost_micros.cmp(&b.cost_micros))
                .then_with(|| a.latency_ms.cmp(&b.latency_ms))
        });

        survivors.first().copied()
    }
}

/// Order-aware line diff for judging and churn (ADR-311),
/// reusing the run-diff LCS (`agent_runs::diff_ops`, capped
/// with a whole-block-replace fallback). The previous
/// set-based diff never showed the judge a second copy of an
/// existing line (a duplicated production `unwrap()` or a
/// removed duplicate assertion was invisible) and stated
/// zero churn for a pure reorder, so such a candidate won on
/// minimality it never had. Line equality includes the line
/// ending, so a final-newline-only change is judged and
/// counted too; the rendered text strips the ending. Each
/// line carries its real 1-based number (old file for
/// removals, new file for additions), not its diff position.
fn compute_diff(rel_path: &Path, before: &str, after: &str) -> Vec<(DiffLine, usize)> {
    use crate::agent_runs::DiffOp;
    let before_lines: Vec<&str> = before.split_inclusive('\n').collect();
    let after_lines: Vec<&str> = after.split_inclusive('\n').collect();
    let path_str = crate::display_rel_path(rel_path);
    let text_of = |line: &str| {
        line.strip_suffix('\n')
            .map(|l| l.strip_suffix('\r').unwrap_or(l))
            .unwrap_or(line)
            .to_string()
    };
    let mut lines = Vec::new();
    for op in crate::agent_runs::diff_ops(&before_lines, &after_lines) {
        match op {
            DiffOp::Equal(..) => {}
            DiffOp::Delete(b, _) => lines.push((
                DiffLine {
                    marker: '-',
                    path: path_str.clone(),
                    text: text_of(before_lines[b]),
                },
                b + 1,
            )),
            DiffOp::Insert(_, a) => lines.push((
                DiffLine {
                    marker: '+',
                    path: path_str.clone(),
                    text: text_of(after_lines[a]),
                },
                a + 1,
            )),
        }
    }
    lines
}
