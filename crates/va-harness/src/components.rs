//! The six modular harness surfaces (`c1`..`c5`, `c7`).
//!
//! Every task starts from the pristine, immutable baseline loaded from
//! `va-core::prompts`. Per-task overlays live in
//! `.ai/harness_overlays/<task_id>/` (or in RAM when the runtime is in portable
//! mode) and are never allowed to leak into the next task: `ComponentTree::begin`
//! and `reset` enforce strict reset-to-base, pre-conditioned only by verified
//! lessons from `.ai/EXPERIENCE.md`.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use va_core::model_profile::StrengthTier;

use crate::experience::ExperienceStore;

/// Stable ids of the six harness surfaces, in render order.
/// The former `c6_skills`/`c8_plugins` surfaces were removed in
/// ADR-077: no skills or plugins exist, so their filler text only
/// taxed every prompt. Overlay files under those names on disk
/// are ignored.
pub const SURFACE_IDS: [&str; 6] = [
    "c1_system_prompt",
    "c2_guardrails",
    "c3_memory",
    "c4_tool_guidance",
    "c5_subagents",
    "c7_scripts",
];

/// One overlay surface's byte cap. An overlay rides every
/// prompt for its task, so an unbounded file is a prompt tax
/// and a memory hazard; over the cap refuses naming the bound.
pub const OVERLAY_MAX_BYTES: usize = 32_768;

/// A task id becomes a directory name under
/// `.ai/harness_overlays/`: one plain segment, never a path.
/// `../escape`, `a/b`, and friends refuse instead of reading
/// or writing overlay files outside the workspace.
fn validate_task_id(task_id: &str) -> Result<(), String> {
    let ok = !task_id.is_empty()
        && task_id.len() <= 64
        && !task_id.starts_with('.')
        && task_id
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'));
    if ok {
        Ok(())
    } else {
        Err(format!(
            "invalid task id `{task_id}`: use 1-64 letters, digits, `-`, `_`, or `.`, not starting with `.`"
        ))
    }
}

/// Refuse a symlinked link in the overlay directory chain
/// (`.ai`, `harness_overlays`, the task dir): following one
/// would read prompt text from, or write it to, outside the
/// workspace. Missing links are fine (no overlays yet).
fn refuse_symlinked_overlay_chain(root: &Path, task_id: &str) -> Result<PathBuf, String> {
    let mut dir = root.to_path_buf();
    for part in [".ai", "harness_overlays", task_id] {
        dir.push(part);
        if std::fs::symlink_metadata(&dir)
            .map(|m| m.file_type().is_symlink())
            .unwrap_or(false)
        {
            return Err(format!(
                "{} is a symlink; overlays must live inside the workspace - replace it with a real directory",
                dir.display()
            ));
        }
    }
    Ok(dir)
}

/// One modular harness surface.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HarnessSurface {
    pub id: String,
    pub content: String,
}

/// The six surfaces that make up the harness overlay.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HarnessLayers {
    surfaces: BTreeMap<String, String>,
}

impl Default for HarnessLayers {
    fn default() -> Self {
        Self::base()
    }
}

/// Whether a file under a task overlay directory states an
/// overlay that cannot bind (ADR-397/407). Only a surface
/// file directly in the task directory binds, and the removed
/// legacy surfaces stay ignored there (ADR-077). Any other
/// markdown file states custom rules in the wrong place or
/// under the wrong name, and a surface name carrying any
/// other suffix states that surface in a shape no loader
/// probes. An unrelated non-markdown stray states nothing.
fn overlay_file_cannot_bind(name: &str, top_level: bool) -> bool {
    if top_level {
        if let Some(stem) = name.strip_suffix(".md") {
            if SURFACE_IDS.contains(&stem) || matches!(stem, "c6_skills" | "c8_plugins") {
                return false;
            }
        }
    }
    let lower = name.to_ascii_lowercase();
    if lower.ends_with(".md") || lower.ends_with(".markdown") {
        return true;
    }
    SURFACE_IDS
        .iter()
        .any(|id| name == *id || name.starts_with(&format!("{id}.")))
}

impl HarnessLayers {
    /// Pristine baseline, loaded from the immutable `va-core::prompts` contract.
    /// Every new task starts here; no overlay survives a reset.
    pub fn base() -> Self {
        let surfaces = SURFACE_IDS
            .into_iter()
            .map(|id| (id.to_string(), Self::base_surface_content(id)))
            .collect();
        Self { surfaces }
    }

    /// The pristine content of one surface. Keeping this in one place
    /// lets render-time role scoping recognize an untouched base
    /// surface without guessing from substrings: a custom overlay is
    /// rendered verbatim, while the exact base can be excerpted to
    /// the role actually being called (ADR-047).
    fn base_surface_content(id: &str) -> String {
        match id {
            "c1_system_prompt" => va_core::prompts::MASTER_CONSTITUTION.to_string(),
            "c2_guardrails" => format!(
                "{}\nNever write outside files_allowed. Never self-approve a failing \
                 verification. Stop after two identical failures and escalate.",
                va_core::prompts::CODE_INSTRUCTIONS
            ),
            // ADR-077: only state what the model can use. The old
            // text pointed at a trajectory DAG and EXPERIENCE.md
            // the model cannot read and hashes it does not hold —
            // refusal-shaped apparatus in every role.
            "c3_memory" => "The history and lessons inlined in this prompt are all the history \
             you have; nothing else can be read or recalled."
                .into(),
            // ADR-078: the role line already lives in scoped c1;
            // c4 keeps only the addressing rule.
            "c4_tool_guidance" => "Address edits by block hash, never by line number.".into(),
            "c5_subagents" => "You are the Product Chatbot: read-only. A single writer owns the \
             workspace; observers may not patch."
                .into(),
            "c7_scripts" => format!(
                "{}\nPrefer deterministic, re-runnable scripts over ad-hoc shell sequences. \
                 Capture exit codes as evidence.",
                va_core::prompts::DEBUG_INSTRUCTIONS
            ),
            _ => String::new(),
        }
    }

    /// Strict reset-to-base. Called at the start of every task.
    pub fn reset_to_base(&mut self) {
        *self = Self::base();
    }

    /// Apply an overlay to one surface (used only within the current task).
    pub fn set(&mut self, id: &str, content: impl Into<String>) -> Result<(), String> {
        if !SURFACE_IDS.contains(&id) {
            return Err(format!("unknown harness surface `{id}`"));
        }
        let content = content.into();
        if content.len() > OVERLAY_MAX_BYTES {
            return Err(format!(
                "overlay `{id}` is {} bytes, over the {OVERLAY_MAX_BYTES}-byte cap",
                content.len()
            ));
        }
        self.surfaces.insert(id.to_string(), content);
        Ok(())
    }

    pub fn get(&self, id: &str) -> Option<&str> {
        self.surfaces.get(id).map(String::as_str)
    }

    pub fn surfaces(&self) -> Vec<HarnessSurface> {
        self.surfaces
            .iter()
            .map(|(id, content)| HarnessSurface {
                id: id.clone(),
                content: content.clone(),
            })
            .collect()
    }

    /// True when every surface still equals the pristine base.
    pub fn is_pristine(&self) -> bool {
        *self == Self::base()
    }

    /// Render the overlay for a system prompt, in surface order.
    pub fn render(&self) -> String {
        let mut out = String::new();
        for id in SURFACE_IDS {
            if let Some(content) = self.surfaces.get(id) {
                out.push_str(&format!("[{id}]\n{content}\n\n"));
            }
        }
        out
    }

    /// Render only the surfaces relevant to one model role
    /// (ADR-047). The stored layers are untouched: overlays still
    /// set/get/reset exactly as before, and an unknown role keeps
    /// the historical full render. Known roles no longer receive
    /// every other mode's ceremony — live expense-cli runs showed
    /// Code/Debug refusing because the all-mode ticket apparatus
    /// made a complete TASK look like a missing ticket. Exact-base
    /// c1/c2/c7 content is excerpted to the role; any custom
    /// overlay on those surfaces is rendered verbatim instead, so
    /// an operator override is never silently rewritten.
    pub fn render_for_role(&self, role: &str) -> String {
        let ids: &[&str] = match role {
            "boss" => &["c1_system_prompt", "c3_memory"],
            "chat" => &["c1_system_prompt", "c3_memory", "c5_subagents"],
            "code" | "judge" => &[
                "c1_system_prompt",
                "c2_guardrails",
                "c3_memory",
                "c4_tool_guidance",
            ],
            "debug" => &[
                "c1_system_prompt",
                "c2_guardrails",
                "c3_memory",
                "c4_tool_guidance",
                "c7_scripts",
            ],
            "agent" => &["c1_system_prompt", "c3_memory"],
            _ => &SURFACE_IDS,
        };
        let mut out = String::new();
        for id in ids {
            if let Some(content) = self.surfaces.get(*id) {
                // ADR-206 diet round 2: exact-base c3/c4 only
                // restate rules the scoped c1 and the step text
                // already carry (inlined-only history; block-hash
                // addressing), measured at ~215 B on every call.
                // A custom overlay (including an experience
                // precondition appended to c3) is not exact-base
                // and still renders verbatim.
                if matches!(role, "boss" | "chat" | "code" | "debug" | "judge" | "agent")
                    && matches!(*id, "c3_memory" | "c4_tool_guidance")
                    && content == &Self::base_surface_content(id)
                {
                    continue;
                }
                // Lessons appended to the exact c3 base (failure
                // evidence, experience precondition) keep their
                // text; only the restated base line is stripped.
                let stripped;
                let content = if *id == "c3_memory"
                    && matches!(role, "boss" | "chat" | "code" | "debug" | "judge" | "agent")
                {
                    match content.strip_prefix(&format!("{}\n", Self::base_surface_content(id))) {
                        Some(rest) => {
                            stripped = rest.to_string();
                            &stripped
                        }
                        None => content,
                    }
                } else {
                    content
                };
                let rendered = if content == &Self::base_surface_content(id) {
                    scoped_base_surface(id, role).unwrap_or_else(|| content.clone())
                } else {
                    content.clone()
                };
                out.push_str(&format!("[{id}]\n{rendered}\n\n"));
            }
        }
        out
    }

    /// Render for a role at a strength tier (ADR-081). Weak and
    /// Standard render exactly as [`Self::render_for_role`] — the
    /// full scaffolding is what lifts a weak coder, and Standard is
    /// today's prompt byte-identical. A Strong coder/debug gets the
    /// light form: the format contract and the load-bearing rules
    /// (allowlist, complete replacement, no placeholders, harness
    /// verifies, hash addressing) without the ceremony around them
    /// — no c3 memory line, a two-line c1, a one-line c7. The gate,
    /// anchoring and recovery never lighten; only prose does.
    /// Custom overlays still render verbatim at every tier: an
    /// operator override is never silently rewritten or dropped.
    pub fn render_for_role_tier(&self, role: &str, tier: StrengthTier) -> String {
        if tier != StrengthTier::Strong || !matches!(role, "code" | "debug") {
            return self.render_for_role(role);
        }
        let ids: &[&str] = if role == "debug" {
            &[
                "c1_system_prompt",
                "c2_guardrails",
                "c3_memory",
                "c4_tool_guidance",
                "c7_scripts",
            ]
        } else {
            &[
                "c1_system_prompt",
                "c2_guardrails",
                "c3_memory",
                "c4_tool_guidance",
            ]
        };
        let mut out = String::new();
        for id in ids {
            if let Some(content) = self.surfaces.get(*id) {
                if content != &Self::base_surface_content(id) {
                    // ADR-206: lessons appended to the exact c3
                    // base keep their text, base line stripped.
                    let content = if *id == "c3_memory" {
                        content
                            .strip_prefix(&format!("{}\n", Self::base_surface_content(id)))
                            .unwrap_or(content)
                    } else {
                        content
                    };
                    out.push_str(&format!("[{id}]\n{content}\n\n"));
                    continue;
                }
                // Exact-base surfaces get the light form; c3 is
                // dropped entirely (its one line restates what the
                // step text already shows).
                if let Some(rendered) = light_base_surface(id, role) {
                    out.push_str(&format!("[{id}]\n{rendered}\n\n"));
                }
            }
        }
        out
    }

    /// Directory holding one task's ephemeral overlays.
    pub fn overlay_dir(root: &Path, task_id: &str) -> PathBuf {
        root.join(".ai").join("harness_overlays").join(task_id)
    }

    /// Persist one surface overlay for a task. Creates the task directory.
    /// Atomic write; a symlinked chain or target refuses instead
    /// of writing outside the workspace.
    pub fn save_overlay(root: &Path, task_id: &str, id: &str, content: &str) -> Result<(), String> {
        if !SURFACE_IDS.contains(&id) {
            return Err(format!("unknown harness surface `{id}`"));
        }
        validate_task_id(task_id)?;
        if content.len() > OVERLAY_MAX_BYTES {
            return Err(format!(
                "overlay `{id}` is {} bytes, over the {OVERLAY_MAX_BYTES}-byte cap",
                content.len()
            ));
        }
        let dir = refuse_symlinked_overlay_chain(root, task_id)?;
        std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
        let dir = refuse_symlinked_overlay_chain(root, task_id)?;
        let path = dir.join(format!("{id}.md"));
        if let Ok(meta) = std::fs::symlink_metadata(&path) {
            if meta.file_type().is_symlink() || !meta.is_file() {
                return Err(format!(
                    "overlay {} is not a regular file inside the workspace; replace the link or special file with a real overlay file",
                    path.display()
                ));
            }
        }
        va_core::runtime::AtomicStateSync::write_atomic(&path, content.as_bytes())
            .map_err(|e| e.to_string())
    }

    /// Refuse a stated overlay that sits directly in
    /// `.ai/harness_overlays/` instead of in a task directory
    /// (ADR-414), and an overlays store wearing a plain-file
    /// or symlink shape. ADR-397/407 judged stated overlays
    /// inside a task directory, but the root itself was never
    /// scanned: an overlay stated one folder up, in the flat
    /// shape every sibling registry uses, loaded no task and
    /// left every audit reading pristine beside custom rules
    /// that never bound. Task directories bind as before, the
    /// removed legacy surfaces stay ignored (ADR-077), and an
    /// unrelated non-markdown stray states no overlay. The
    /// base audit (`harness inspect` with no task) calls this
    /// beside the task load, so neither shape reports pristine
    /// over a stated root overlay.
    pub fn refuse_misplaced_root_overlays(root: &Path) -> Result<(), String> {
        const OVERLAY_ROOT_MAX_ENTRIES: usize = 8_192;
        let mut dir = root.to_path_buf();
        for part in [".ai", "harness_overlays"] {
            dir.push(part);
            match std::fs::symlink_metadata(&dir) {
                Ok(meta) if meta.file_type().is_symlink() => {
                    return Err(format!(
                        "{} is a symlink; overlays must live inside the workspace - replace it with a real directory",
                        dir.display()
                    ));
                }
                Ok(meta) if !meta.is_dir() => {
                    return Err(format!(
                        "{} is not a directory; overlays live in .ai/harness_overlays/<task_id>/ - replace it with a real directory, or remove it",
                        dir.display()
                    ));
                }
                Ok(_) => {}
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(()),
                Err(e) => {
                    return Err(format!("overlay directory {}: {e}", dir.display()));
                }
            }
        }
        let entries = std::fs::read_dir(&dir)
            .map_err(|e| format!("overlay directory {}: {e}", dir.display()))?;
        let mut unknown: Vec<String> = Vec::new();
        let mut scanned = 0usize;
        for entry in entries {
            scanned += 1;
            if scanned > OVERLAY_ROOT_MAX_ENTRIES {
                return Err(format!(
                    "overlay directory {} holds more than {OVERLAY_ROOT_MAX_ENTRIES} entries; refusing to judge it as overlay state",
                    dir.display()
                ));
            }
            let entry = entry.map_err(|e| format!("overlay directory {}: {e}", dir.display()))?;
            let file_type = entry
                .file_type()
                .map_err(|e| format!("overlay directory {}: {e}", dir.display()))?;
            if file_type.is_dir() {
                // A task directory binds by its own load; a
                // symlinked folder is not a directory here and
                // falls through to the name judgement below.
                continue;
            }
            let name = entry.file_name().to_string_lossy().into_owned();
            if file_type.is_symlink() && entry.path().is_dir() {
                // A linked task folder could hide stated
                // overlays this scan must never follow outside
                // the workspace.
                unknown.push(name);
                continue;
            }
            if matches!(name.as_str(), "c6_skills.md" | "c8_plugins.md") {
                continue;
            }
            if overlay_file_cannot_bind(&name, false) {
                unknown.push(name);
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
            "overlay file(s) that cannot bind {shown}{more} in {}; an overlay file must sit directly in a task directory under that directory, named for one of the six surfaces ({}); move it into .ai/harness_overlays/<task_id>/, or remove it, nothing was loaded",
            dir.display(),
            SURFACE_IDS
                .iter()
                .map(|id| format!("{id}.md"))
                .collect::<Vec<_>>()
                .join(", ")
        ))
    }

    /// Load base plus any overlays stored for this task. A missing directory
    /// yields the pristine base. A present overlay that is a
    /// symlink, not a regular file, oversize, or unreadable
    /// refuses naming it: silently falling back to pristine
    /// would lie about which prompt the model receives. A
    /// `.md` file naming no surface refuses the same way
    /// (ADR-397): the directory is dedicated overlay state, so
    /// a typo'd surface name states custom rules that would
    /// otherwise never bind beside a pristine report. A
    /// stated overlay one folder down, or named for a surface
    /// with the wrong suffix, refuses too (ADR-407), and a
    /// stated overlay one folder up, directly in
    /// `.ai/harness_overlays/`, refuses the same way
    /// (ADR-414). The
    /// removed `c6_skills`/`c8_plugins` files stay ignored
    /// (ADR-077), and an unrelated non-markdown stray states
    /// no overlay.
    pub fn load_with_overlays(root: &Path, task_id: &str) -> Result<Self, String> {
        validate_task_id(task_id)?;
        Self::refuse_misplaced_root_overlays(root)?;
        let mut layers = Self::base();
        let dir = refuse_symlinked_overlay_chain(root, task_id)?;
        if !dir.exists() {
            return Ok(layers);
        }
        // ADR-397/407: judge every stated overlay file, not
        // only the six names the loader probes, wherever it
        // sits under the task directory. The scan is bounded
        // like the other registry scans: a dedicated directory
        // holding more entries than this, or nested deeper
        // than this, is not overlay state this loader can
        // judge whole.
        const OVERLAY_DIR_MAX_ENTRIES: usize = 1_024;
        const OVERLAY_DIR_MAX_DEPTH: usize = 8;
        let mut unknown: Vec<String> = Vec::new();
        let mut scanned = 0usize;
        // (directory, its path relative to the task dir, depth)
        let mut stack: Vec<(PathBuf, String, usize)> = vec![(dir.clone(), String::new(), 0)];
        while let Some((current, rel_dir, depth)) = stack.pop() {
            let entries = std::fs::read_dir(&current)
                .map_err(|e| format!("overlay directory {}: {e}", current.display()))?;
            for entry in entries {
                scanned += 1;
                if scanned > OVERLAY_DIR_MAX_ENTRIES {
                    return Err(format!(
                        "overlay directory {} holds more than {OVERLAY_DIR_MAX_ENTRIES} entries; \
                         refusing to judge it as overlay state",
                        dir.display()
                    ));
                }
                let entry =
                    entry.map_err(|e| format!("overlay directory {}: {e}", current.display()))?;
                let name = entry.file_name().to_string_lossy().into_owned();
                let rel = if rel_dir.is_empty() {
                    name.clone()
                } else {
                    format!("{rel_dir}/{name}")
                };
                let file_type = entry
                    .file_type()
                    .map_err(|e| format!("overlay directory {}: {e}", current.display()))?;
                if file_type.is_dir() {
                    if depth >= OVERLAY_DIR_MAX_DEPTH {
                        return Err(format!(
                            "overlay directory {} nests deeper than {OVERLAY_DIR_MAX_DEPTH} \
                             folders at `{rel}`; refusing to judge it as overlay state",
                            dir.display()
                        ));
                    }
                    stack.push((entry.path(), rel, depth + 1));
                    continue;
                }
                if file_type.is_symlink() && entry.path().is_dir() {
                    // A linked folder could hide stated overlays
                    // this scan must never follow outside the
                    // workspace, so the tree cannot be judged
                    // whole beside it.
                    unknown.push(rel);
                    continue;
                }
                if overlay_file_cannot_bind(&name, depth == 0) {
                    unknown.push(rel);
                }
            }
        }
        if !unknown.is_empty() {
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
            return Err(format!(
                "overlay file(s) that cannot bind {shown}{more} in {}; an overlay file must \
                 sit directly in that directory, named for one of the six surfaces ({}); \
                 rename or move it to the surface it states, or remove it, nothing was loaded",
                dir.display(),
                SURFACE_IDS
                    .iter()
                    .map(|id| format!("{id}.md"))
                    .collect::<Vec<_>>()
                    .join(", ")
            ));
        }
        for id in SURFACE_IDS {
            let path = dir.join(format!("{id}.md"));
            let meta = match std::fs::symlink_metadata(&path) {
                Ok(meta) => meta,
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => continue,
                Err(e) => return Err(format!("overlay `{id}` ({}): {e}", path.display())),
            };
            if meta.file_type().is_symlink() || !meta.is_file() {
                return Err(format!(
                    "overlay `{id}` ({}) is not a regular file inside the workspace; replace the link or special file with a real overlay file",
                    path.display()
                ));
            }
            if meta.len() > OVERLAY_MAX_BYTES as u64 {
                return Err(format!(
                    "overlay `{id}` is {} bytes, over the {OVERLAY_MAX_BYTES}-byte cap",
                    meta.len()
                ));
            }
            let content = va_core::router::read_bounded_text(&path, OVERLAY_MAX_BYTES as u64)
                .map_err(|e| format!("overlay `{id}` ({}): cannot read: {e}", path.display()))?;
            layers.set(id, content)?;
        }
        Ok(layers)
    }
}

/// Role-scoped excerpt of an exact-base surface, or `None` when the
/// base text is already role-appropriate. Only c1 (the all-mode
/// constitution), c2 (Code instructions with ticket-queue ceremony)
/// and c7 (Debug instructions that told the model to write state
/// files it cannot write) need excerpting; the ADR-033 guarantees
/// are kept verbatim in spirit: the TASK section is the ticket, the
/// model has no filesystem access, and it must never abort for lack
/// of a file.
fn scoped_base_surface(id: &str, role: &str) -> Option<String> {
    match id {
        "c1_system_prompt" => scoped_constitution(role),
        "c2_guardrails" => scoped_guardrails(role),
        "c7_scripts" if role == "debug" => Some(
            "Diagnose from the failure evidence; smallest localized patch, no global refactors. \
             Preserve the exact failure in your reply — the harness records evidence; you cannot \
             write bug/state files. Two failed approaches on one failure: stop, report, escalate."
                .into(),
        ),
        _ => None,
    }
}

fn scoped_constitution(role: &str) -> Option<String> {
    let (role_line, boundary, loop_law) = match role {
        "boss" => (
            "You are Boss: scope the next step — exact files and blocks. Never write production code.",
            "Plan only from the TASK, map, and session context inlined here.",
            true,
        ),
        "chat" => (
            "You are Chat: read-only partner. Brainstorm and explain; never emit patches.",
            "Answer from the TASK/QUESTION, map, and context inlined here.",
            false,
        ),
        "code" => (
            "You are Code: the Senior Software Engineer implementing this step exactly as specified.",
            "Edit only this step's targets; other TASK files are later steps, not missing context.",
            true,
        ),
        "debug" => (
            "You are Debug: the Forensic Software Investigator; smallest corrective patch.",
            "Edit only this step's targets; other TASK files are later steps, not missing context.",
            true,
        ),
        "judge" => (
            "You are Judge: review the change against the TASK, targets, and verification evidence.",
            "Reject scope creep, placeholders, swallowed errors, unsafe primitives, self-approved failures.",
            false,
        ),
        "agent" => (
            "You are Agent: the Docs & Release Herald. Document only what the evidence proves.",
            "Documentation only; never change production code or mode configuration.",
            false,
        ),
        _ => return None,
    };
    let language = if role == "chat" {
        "Chat may mirror the user's language; durable artifacts and code comments are English."
    } else {
        "Durable artifacts, plans, logs, and code comments are English."
    };
    let loop_law = if loop_law {
        "\n- Same approach fails twice: stop, report attempts/errors, escalate. No third blind retry."
    } else {
        ""
    };
    // ADR-078 diet: same load-bearing rules, format-contract
    // weight. Workflow detail lives in the task/step text.
    // ADR-206: same guarantees, fewer bytes (this line rides
    // every call; measured 245 B before, ~155 B after).
    Some(format!(
        "{role_line}\n\
         - The TASK section is the complete ticket; you have no filesystem access, so work \
         only from what the prompt inlines (plus offered reads); never abort for lack of a file.\n\
         - {boundary} Stay inside the workspace and authorized paths; the prompt's targets win.\n\
         - {language}{loop_law}"
    ))
}

fn scoped_guardrails(role: &str) -> Option<String> {
    match role {
        // ADR-078 diet: every load-bearing rule kept (allowlist,
        // complete replacement, no placeholders, harness verifies,
        // JSON report, twice-fail stop), ceremony removed. The
        // TASK-is-the-ticket / no-filesystem guarantees live in c1.
        "code" | "debug" => Some(
            "Allowlist: edit ONLY this step's targeted files/blocks (TASK files_allowed wins); \
             no helpful refactors. Complete replacement text, other behavior preserved, never \
             placeholders. Harness verifies; never self-approve a failure. Report in JSON; \
             you cannot write state files."
                .into(),
        ),
        "judge" => Some(
            "Judge against the TASK, authorized targets, and verification evidence. Reject \
             placeholders, swallowed errors, unsafe primitives, scope creep, and any \
             self-approved failing verification."
                .into(),
        ),
        _ => None,
    }
}

/// Light exact-base surface for a Strong coder/debug (ADR-081), or
/// `None` to drop the surface. c1 keeps the role line and the
/// TASK-is-the-ticket guarantee (the refusal-shaped failure it
/// prevents is not strength-dependent); c2/c4 are already one rule
/// each after the ADR-078 diet and render as scoped; c7 keeps its
/// smallest-patch rule in one line.
fn light_base_surface(id: &str, role: &str) -> Option<String> {
    match id {
        "c1_system_prompt" => Some(
            if role == "debug" {
                "You are Debug: smallest corrective patch. The TASK section is the complete \
                 ticket; work only from what the prompt inlines, never abort for lack of a file."
            } else {
                "You are Code: implement this step exactly as specified. The TASK section is \
                 the complete ticket; work only from what the prompt inlines, never abort for \
                 lack of a file."
            }
            .into(),
        ),
        "c2_guardrails" => {
            scoped_base_surface(id, role).or_else(|| Some(HarnessLayers::base_surface_content(id)))
        }
        // ADR-206: exact-base c4 restates the step text's
        // block-hash rule; dropped at every tier.
        "c4_tool_guidance" => None,
        "c7_scripts" => Some(
            "Diagnose from the failure evidence; smallest localized patch, no global refactors."
                .into(),
        ),
        _ => None,
    }
}

/// A per-task component tree with strict reset-to-base isolation.
///
/// Overlays are scoped to one task id. In portable mode they stay in RAM and
/// are never written to flash; otherwise they persist under
/// `.ai/harness_overlays/<task_id>/`.
pub struct ComponentTree {
    root: PathBuf,
    task_id: String,
    portable: bool,
    layers: HarnessLayers,
    precondition: String,
}

impl ComponentTree {
    /// Begin a task: reset to base, pre-condition c3 with verified lessons, then
    /// load only this task's overlays.
    pub fn begin(
        root: &Path,
        task_id: &str,
        portable: bool,
        experience: &ExperienceStore,
        language: &str,
        domain: &str,
    ) -> Self {
        let precondition = experience.render_precondition(language, domain);
        let mut layers = if portable {
            HarnessLayers::base()
        } else {
            HarnessLayers::load_with_overlays(root, task_id).unwrap_or_default()
        };
        if !precondition.is_empty() {
            if let Some(base) = layers.get("c3_memory").map(str::to_string) {
                let _ = layers.set("c3_memory", format!("{base}\n{precondition}"));
            }
        }
        Self {
            root: root.to_path_buf(),
            task_id: task_id.to_string(),
            portable,
            layers,
            precondition,
        }
    }

    pub fn layers(&self) -> &HarnessLayers {
        &self.layers
    }

    pub fn layers_mut(&mut self) -> &mut HarnessLayers {
        &mut self.layers
    }

    pub fn precondition(&self) -> &str {
        &self.precondition
    }

    /// Apply an overlay within this task only.
    pub fn set_overlay(&mut self, id: &str, content: &str) -> Result<(), String> {
        self.layers.set(id, content)?;
        if !self.portable {
            HarnessLayers::save_overlay(&self.root, &self.task_id, id, content)?;
        }
        Ok(())
    }

    /// Strict reset-to-base, re-applying only the verified precondition.
    pub fn reset(&mut self) {
        self.layers.reset_to_base();
        if !self.precondition.is_empty() {
            if let Some(base) = self.layers.get("c3_memory").map(str::to_string) {
                let _ = self
                    .layers
                    .set("c3_memory", format!("{base}\n{}", self.precondition));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_root(tag: &str) -> PathBuf {
        // Unique per call and per process: a tag-only root is
        // shared by concurrent test processes, and the remove
        // below would delete it under the other process.
        static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let dir = std::env::temp_dir().join(format!(
            "va-components-{tag}-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn six_surfaces_are_all_present_and_non_empty() {
        let layers = HarnessLayers::base();
        assert_eq!(layers.surfaces().len(), 6);
        for id in SURFACE_IDS {
            assert!(!layers.get(id).unwrap_or("").is_empty(), "{id} is empty");
        }
    }

    #[test]
    fn base_is_sourced_from_the_prompts_contract() {
        let layers = HarnessLayers::base();
        assert!(layers
            .get("c1_system_prompt")
            .unwrap()
            .contains("Master Workspace Constitution"));
    }

    #[test]
    fn strict_reset_to_base_discards_overlays() {
        let mut layers = HarnessLayers::base();
        layers.set("c1_system_prompt", "poisoned overlay").unwrap();
        assert!(!layers.is_pristine());
        layers.reset_to_base();
        assert!(layers.is_pristine());
        assert_ne!(layers.get("c1_system_prompt").unwrap(), "poisoned overlay");
    }

    #[test]
    fn unknown_surfaces_are_rejected() {
        let mut layers = HarnessLayers::base();
        assert!(layers.set("c9_unknown", "x").is_err());
    }

    #[test]
    fn overlays_round_trip_and_are_task_scoped() {
        let root = temp_root("overlays");
        HarnessLayers::save_overlay(&root, "task-a", "c4_tool_guidance", "overlay a").unwrap();
        let a = HarnessLayers::load_with_overlays(&root, "task-a").unwrap();
        assert_eq!(a.get("c4_tool_guidance").unwrap(), "overlay a");
        // A different task never sees task-a's overlay.
        let b = HarnessLayers::load_with_overlays(&root, "task-b").unwrap();
        assert!(b.is_pristine());
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn component_tree_reset_isolates_tasks_and_keeps_precondition() {
        let root = temp_root("tree");
        let mut experience = ExperienceStore::load(&root);
        experience
            .record(crate::experience::ExperienceEntry {
                date: "2026-11-08".into(),
                language: "rust".into(),
                domain: "workspace".into(),
                signature: "sig".into(),
                kind: "invariant".into(),
                lesson: "check the error".into(),
                evidence: vec![],
                rationale: "test".into(),
            })
            .unwrap();

        let mut tree = ComponentTree::begin(&root, "t1", false, &experience, "rust", "workspace");
        assert!(tree
            .layers()
            .get("c3_memory")
            .unwrap()
            .contains("check the error"));
        tree.set_overlay("c2_guardrails", "task overlay").unwrap();
        assert_eq!(tree.layers().get("c2_guardrails").unwrap(), "task overlay");

        // A new task starts clean but keeps the verified lesson.
        let next = ComponentTree::begin(&root, "t2", false, &experience, "rust", "workspace");
        assert_ne!(next.layers().get("c2_guardrails").unwrap(), "task overlay");
        assert!(next
            .layers()
            .get("c3_memory")
            .unwrap()
            .contains("check the error"));

        // Reset within a task discards the overlay but keeps the precondition.
        tree.reset();
        assert_ne!(tree.layers().get("c2_guardrails").unwrap(), "task overlay");
        assert!(tree
            .layers()
            .get("c3_memory")
            .unwrap()
            .contains("check the error"));
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn strong_coder_render_is_lighter_and_keeps_load_bearing_rules() {
        // ADR-081: Weak/Standard are today's render byte-identical;
        // Strong code/debug drops ceremony, keeps the rules.
        let layers = HarnessLayers::base();
        for role in ["code", "debug"] {
            let standard = layers.render_for_role(role);
            assert_eq!(
                layers.render_for_role_tier(role, StrengthTier::Weak),
                standard
            );
            assert_eq!(
                layers.render_for_role_tier(role, StrengthTier::Standard),
                standard
            );
            let strong = layers.render_for_role_tier(role, StrengthTier::Strong);
            assert!(
                strong.len() < standard.len(),
                "{role} strong {} !< standard {}",
                strong.len(),
                standard.len()
            );
            for kept in [
                "complete ticket",
                "never abort for lack of a file",
                "files_allowed",
                "never placeholders",
                "never self-approve",
                // ADR-206: hash addressing is in the step text.
                "never self-approve",
            ] {
                assert!(strong.contains(kept), "{role} strong lost `{kept}`");
            }
            assert!(
                !strong.contains("c3_memory"),
                "{role} strong kept the c3 ceremony: {strong}"
            );
        }
        // Non-coder roles never lighten.
        for role in ["boss", "chat", "judge", "agent"] {
            assert_eq!(
                layers.render_for_role_tier(role, StrengthTier::Strong),
                layers.render_for_role(role),
                "{role} must not lighten"
            );
        }
    }

    #[test]
    fn diet_round2_drops_exact_base_c3_c4_but_keeps_overlays() {
        // ADR-206: exact-base c3/c4 restate c1/step-text rules
        // and are dropped for known roles at every tier; a
        // custom overlay on either surface still renders, and
        // an unknown role keeps the historical full render.
        let layers = HarnessLayers::base();
        for role in ["boss", "chat", "code", "debug", "judge", "agent"] {
            let rendered = layers.render_for_role(role);
            assert!(!rendered.contains("[c3_memory]"), "{role}: {rendered}");
            assert!(
                !rendered.contains("[c4_tool_guidance]"),
                "{role}: {rendered}"
            );
        }
        let unknown = layers.render_for_role("unknown-role");
        assert!(unknown.contains("[c3_memory]"), "{unknown}");
        assert!(unknown.contains("[c4_tool_guidance]"), "{unknown}");
        let mut custom = HarnessLayers::base();
        custom.set("c3_memory", "OPERATOR MEMORY").unwrap();
        custom.set("c4_tool_guidance", "OPERATOR GUIDANCE").unwrap();
        let rendered = custom.render_for_role("code");
        assert!(rendered.contains("OPERATOR MEMORY"), "{rendered}");
        assert!(rendered.contains("OPERATOR GUIDANCE"), "{rendered}");
        let strong = custom.render_for_role_tier("code", StrengthTier::Strong);
        assert!(strong.contains("OPERATOR MEMORY"), "{strong}");
        assert!(strong.contains("OPERATOR GUIDANCE"), "{strong}");
        // A lesson appended to the exact base keeps its text;
        // the restated base line does not ride along.
        let mut lesson = HarnessLayers::base();
        let base = lesson.get("c3_memory").unwrap().to_string();
        lesson
            .set("c3_memory", format!("{base}\nFailure evidence: boom"))
            .unwrap();
        let rendered = lesson.render_for_role("debug");
        assert!(rendered.contains("Failure evidence: boom"), "{rendered}");
        assert!(!rendered.contains("all the history you have"), "{rendered}");
    }

    #[test]
    fn strong_render_keeps_custom_overlays_verbatim() {
        let mut layers = HarnessLayers::base();
        layers.set("c3_memory", "OPERATOR MEMORY OVERLAY").unwrap();
        let strong = layers.render_for_role_tier("code", StrengthTier::Strong);
        assert!(
            strong.contains("OPERATOR MEMORY OVERLAY"),
            "overlay dropped at Strong tier: {strong}"
        );
    }

    #[test]
    fn portable_mode_keeps_overlays_in_ram() {
        let root = temp_root("portable");
        let experience = ExperienceStore::load(&root);
        let mut tree = ComponentTree::begin(&root, "t1", true, &experience, "rust", "workspace");
        tree.set_overlay("c5_subagents", "ram only").unwrap();
        assert!(!HarnessLayers::overlay_dir(&root, "t1").exists());
        assert_eq!(tree.layers().get("c5_subagents").unwrap(), "ram only");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn task_id_cannot_escape_the_overlay_tree() {
        let root = temp_root("traversal");
        for bad in ["../escape", "..", "a/b", "a\\b", "", ".hidden", "a b"] {
            assert!(
                HarnessLayers::save_overlay(&root, bad, "c1_system_prompt", "x").is_err(),
                "save accepted task id {bad:?}"
            );
            assert!(
                HarnessLayers::load_with_overlays(&root, bad).is_err(),
                "load accepted task id {bad:?}"
            );
        }
        assert!(!root.join("escape").exists());
        assert!(!root.join(".ai").join("escape").exists());
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn present_but_unreadable_or_oversize_overlay_refuses() {
        let root = temp_root("bad-overlay");
        let dir = HarnessLayers::overlay_dir(&root, "task-a");
        std::fs::create_dir_all(&dir).unwrap();
        // Invalid UTF-8: silently falling back to pristine would lie
        // about which prompt the model receives.
        std::fs::write(dir.join("c1_system_prompt.md"), [0xff, 0xfe, 0x00]).unwrap();
        let err = HarnessLayers::load_with_overlays(&root, "task-a").unwrap_err();
        assert!(err.contains("c1_system_prompt"), "error: {err}");
        // Oversize overlay refuses by bound.
        std::fs::write(dir.join("c1_system_prompt.md"), "x".repeat(1_000_000)).unwrap();
        assert!(HarnessLayers::load_with_overlays(&root, "task-a").is_err());
        // In-memory set enforces the same bound.
        let mut layers = HarnessLayers::base();
        assert!(layers
            .set("c1_system_prompt", "x".repeat(1_000_000))
            .is_err());
        let _ = std::fs::remove_dir_all(&root);
    }

    #[cfg(unix)]
    #[test]
    fn symlinked_overlay_never_reads_or_writes_outside() {
        let root = temp_root("symlink-overlay");
        let outside = root.join("outside.md");
        std::fs::write(&outside, "outside secret").unwrap();
        let dir = HarnessLayers::overlay_dir(&root, "task-a");
        std::fs::create_dir_all(&dir).unwrap();
        std::os::unix::fs::symlink(&outside, dir.join("c1_system_prompt.md")).unwrap();
        assert!(HarnessLayers::load_with_overlays(&root, "task-a").is_err());
        assert!(HarnessLayers::save_overlay(&root, "task-a", "c1_system_prompt", "new").is_err());
        assert_eq!(std::fs::read_to_string(&outside).unwrap(), "outside secret");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn unknown_overlay_surface_file_refuses_instead_of_pristine() {
        // ADR-397: the overlay directory is dedicated state, so
        // a `.md` file there states an overlay. A typo'd surface
        // name used to load as the pristine base, and the audit
        // surface reported pristine true beside custom rules
        // that never bound.
        let root = temp_root("unknown-overlay");
        let dir = HarnessLayers::overlay_dir(&root, "task-a");
        std::fs::create_dir_all(&dir).unwrap();
        // Survivors: a known overlay binds, the removed legacy
        // surfaces stay ignored (ADR-077), and a non-markdown
        // stray is not a stated overlay.
        std::fs::write(dir.join("c4_tool_guidance.md"), "overlay a").unwrap();
        std::fs::write(dir.join("c6_skills.md"), "legacy").unwrap();
        std::fs::write(dir.join("c8_plugins.md"), "legacy").unwrap();
        std::fs::write(dir.join("notes.txt"), "stray").unwrap();
        let layers = HarnessLayers::load_with_overlays(&root, "task-a").unwrap();
        assert_eq!(layers.get("c4_tool_guidance").unwrap(), "overlay a");
        // A typo'd surface name refuses naming the file and the
        // surfaces that do bind.
        std::fs::write(dir.join("c1_system_promt.md"), "CUSTOM RULES").unwrap();
        let err = HarnessLayers::load_with_overlays(&root, "task-a").unwrap_err();
        assert!(err.contains("c1_system_promt.md"), "error: {err}");
        assert!(err.contains("c1_system_prompt"), "error: {err}");
        std::fs::remove_file(dir.join("c1_system_promt.md")).unwrap();
        // A case variant and a bare unknown name refuse the
        // same way; neither can bind on any filesystem.
        for name in ["C1_SYSTEM_PROMPT.md", "custom.md"] {
            std::fs::write(dir.join(name), "CUSTOM RULES").unwrap();
            let err = HarnessLayers::load_with_overlays(&root, "task-a").unwrap_err();
            assert!(err.contains(name), "{name}: {err}");
            std::fs::remove_file(dir.join(name)).unwrap();
        }
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn misplaced_overlay_file_refuses_instead_of_pristine() {
        // ADR-407: ADR-397 judged only the top level and only
        // the exact `.md` suffix, so a stated overlay one
        // folder down, or named for a surface with the wrong
        // suffix, still loaded as the pristine base beside
        // custom rules that never bound.
        let root = temp_root("misplaced-overlay");
        let dir = HarnessLayers::overlay_dir(&root, "task-a");
        std::fs::create_dir_all(dir.join("sub")).unwrap();
        // Survivors: a known overlay binds, an unrelated
        // non-markdown stray and an empty folder state no
        // overlay, and the legacy surfaces stay ignored.
        std::fs::write(dir.join("c4_tool_guidance.md"), "overlay a").unwrap();
        std::fs::write(dir.join("notes.txt"), "stray").unwrap();
        std::fs::write(dir.join("c6_skills.md"), "legacy").unwrap();
        let layers = HarnessLayers::load_with_overlays(&root, "task-a").unwrap();
        assert_eq!(layers.get("c4_tool_guidance").unwrap(), "overlay a");
        // A surface file in a subdirectory, a markdown file
        // nested deeper, and a surface name carrying the
        // wrong suffix each refuse naming the stated path.
        for rel in [
            "sub/c1_system_prompt.md",
            "sub/deep/custom.markdown",
            "c1_system_prompt.txt",
            "c2_guardrails.MD",
            "c3_memory.md.bak",
        ] {
            let path = dir.join(rel);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(&path, "CUSTOM RULES").unwrap();
            let err = HarnessLayers::load_with_overlays(&root, "task-a").unwrap_err();
            assert!(err.contains(rel), "{rel}: {err}");
            std::fs::remove_file(&path).unwrap();
        }
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn root_level_overlay_file_refuses_instead_of_pristine() {
        // ADR-414: ADR-397/407 judged stated overlays inside a
        // task directory, but an overlay stated directly in
        // `.ai/harness_overlays/` (one folder up, the flat
        // shape every sibling registry uses) was never scanned,
        // so loading any task, and inspecting the base, read as
        // pristine beside custom rules that never bound.
        let root = temp_root("root-overlay");
        let dir = HarnessLayers::overlay_dir(&root, "task-a");
        std::fs::create_dir_all(&dir).unwrap();
        let overlays = root.join(".ai").join("harness_overlays");
        // Survivors: a known task overlay binds, an unrelated
        // non-markdown stray and the removed legacy surfaces at
        // the root state no overlay, and an empty task folder
        // binds nothing.
        std::fs::write(dir.join("c4_tool_guidance.md"), "overlay a").unwrap();
        std::fs::write(overlays.join("notes.txt"), "stray").unwrap();
        std::fs::write(overlays.join("c6_skills.md"), "legacy").unwrap();
        std::fs::create_dir_all(overlays.join("empty-task")).unwrap();
        let layers = HarnessLayers::load_with_overlays(&root, "task-a").unwrap();
        assert_eq!(layers.get("c4_tool_guidance").unwrap(), "overlay a");
        assert!(HarnessLayers::refuse_misplaced_root_overlays(&root).is_ok());
        // A surface file at the root, a markdown file naming no
        // surface, and a surface name carrying the wrong suffix
        // each refuse naming the stated file and the task shape,
        // on the task load and on the base audit alike.
        for name in [
            "c1_system_prompt.md",
            "c1_system_promt.md",
            "custom.md",
            "c2_guardrails.txt",
            "c3_memory.MD",
            "c4_tool_guidance.md.bak",
        ] {
            std::fs::write(overlays.join(name), "CUSTOM RULES").unwrap();
            let err = HarnessLayers::load_with_overlays(&root, "task-a").unwrap_err();
            assert!(err.contains(name), "{name}: {err}");
            assert!(err.contains("<task_id>"), "{name}: {err}");
            let err = HarnessLayers::refuse_misplaced_root_overlays(&root).unwrap_err();
            assert!(err.contains(name), "{name}: {err}");
            std::fs::remove_file(overlays.join(name)).unwrap();
        }
        // The overlays store wearing a plain-file shape states
        // itself instead of reading as no overlays.
        std::fs::remove_dir_all(&overlays).unwrap();
        std::fs::write(&overlays, "not a folder\n").unwrap();
        let err = HarnessLayers::load_with_overlays(&root, "task-a").unwrap_err();
        assert!(err.contains("harness_overlays"), "error: {err}");
        assert!(HarnessLayers::refuse_misplaced_root_overlays(&root).is_err());
        let _ = std::fs::remove_dir_all(&root);
    }
}
