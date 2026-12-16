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
            "c4_tool_guidance" => format!(
                "{}\nAddress edits by block hash, never by line number. Verify with the \
                 language lens command before claiming success.",
                va_core::prompts::CODE_ROLE_DEFINITION
            ),
            "c5_subagents" => format!(
                "{}\nA single writer owns the workspace. Observers (chat/audit) are read-only \
                 and may not patch.",
                va_core::prompts::CHAT_ROLE_DEFINITION
            ),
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
        self.surfaces.insert(id.to_string(), content.into());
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

    /// Directory holding one task's ephemeral overlays.
    pub fn overlay_dir(root: &Path, task_id: &str) -> PathBuf {
        root.join(".ai").join("harness_overlays").join(task_id)
    }

    /// Persist one surface overlay for a task. Creates the task directory.
    pub fn save_overlay(root: &Path, task_id: &str, id: &str, content: &str) -> Result<(), String> {
        if !SURFACE_IDS.contains(&id) {
            return Err(format!("unknown harness surface `{id}`"));
        }
        let dir = Self::overlay_dir(root, task_id);
        std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
        std::fs::write(dir.join(format!("{id}.md")), content).map_err(|e| e.to_string())
    }

    /// Load base plus any overlays stored for this task. A missing directory
    /// yields the pristine base.
    pub fn load_with_overlays(root: &Path, task_id: &str) -> Result<Self, String> {
        let mut layers = Self::base();
        let dir = Self::overlay_dir(root, task_id);
        if !dir.exists() {
            return Ok(layers);
        }
        for id in SURFACE_IDS {
            let path = dir.join(format!("{id}.md"));
            if let Ok(content) = std::fs::read_to_string(&path) {
                layers.set(id, content)?;
            }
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
            "1. Diagnose from the failure evidence in the prompt; isolate the root cause and \
             apply the smallest localized patch. Do not perform global refactors while fixing bugs.\n\
             2. Preserve the exact failure in your reply. The harness records evidence and run \
             state; you cannot write bug or state files yourself.\n\
             3. Prefer deterministic, re-runnable verification over ad-hoc sequences, and treat \
             exit codes and output as evidence.\n\
             4. Two failed fix approaches on the same failure means the diagnosis is wrong: stop, \
             report the attempts and errors, and escalate. Never brute-force a third time."
                .into(),
        ),
        _ => None,
    }
}

fn scoped_constitution(role: &str) -> Option<String> {
    let (role_line, boundary, loop_law) = match role {
        "boss" => (
            "You are Boss: own task scoping, architecture, and the next step. Identify the exact \
             files and blocks needed; never write production code.",
            "Plan only from the TASK, repository map, and session context inlined in the prompt.",
            true,
        ),
        "chat" => (
            "You are Chat: a read-only product and architecture partner. Brainstorm, validate, \
             and explain; never emit patches or mutating commands.",
            "Answer from the TASK or QUESTION, repository map, and session context inlined in the prompt.",
            false,
        ),
        "code" => (
            "You are Code: the Senior Software Engineer implementing the current step exactly \
             as specified.",
            "Edit only the files and blocks this step targets. Other files named by the TASK may \
             belong to later steps; their absence from this step is not missing context.",
            true,
        ),
        "debug" => (
            "You are Debug: the Forensic Software Investigator repairing the evidenced failure \
             with the smallest corrective patch.",
            "Edit only the files and blocks this step targets. Other files named by the TASK may \
             belong to later steps; their absence from this step is not missing context.",
            true,
        ),
        "judge" => (
            "You are Judge: independently review the proposed change against the TASK, its \
             authorized targets, and the verification evidence.",
            "Reject scope creep, placeholders, swallowed errors, unsafe primitives, and any \
             self-approved failing verification.",
            false,
        ),
        "agent" => (
            "You are Agent: the Docs & Release Herald. Document only what the evidence in the \
             prompt proves; never invent features.",
            "Documentation only; never change production code or mode configuration.",
            false,
        ),
        _ => return None,
    };
    let language = if role == "chat" {
        "Chat may mirror the user's language for ephemeral conversation; durable artifacts, \
         handoffs, and code comments are professional technical English."
    } else {
        "Durable artifacts, explanations, plans, logs, and code comments are professional \
         technical English."
    };
    let loop_law = if loop_law {
        "\n- Loop prevention: after the same approach or verification fails twice, stop that \
         approach, report what was tried and the exact errors, and escalate. Never run a third \
         blind retry."
    } else {
        ""
    };
    Some(format!(
        "# Master Workspace Constitution (role-scoped)\n\n\
         {role_line}\n\n\
         - The TASK section of the user prompt is the complete ticket/specification for this \
         call. These instructions supplement it; they do not replace it, and no separate ticket \
         file, queue row, or blueprint is required.\n\
         - You have no filesystem access. Work only from what the harness inlines in the prompt \
         (plus any context read the harness explicitly offers); never abort for lack of a file.\n\
         - {boundary}\n\
         - Stay inside the workspace and the paths the prompt authorizes. The prompt's targets \
         are authoritative; do not infer an additional directory or ticket requirement.\n\
         - {language}{loop_law}"
    ))
}

fn scoped_guardrails(role: &str) -> Option<String> {
    match role {
        "code" | "debug" => Some(
            "1. Start from the ticket in the TASK section of this prompt — that IS the active \
             ticket (the harness inlined it there). You have no filesystem access and cannot read \
             ticket files yourself; never abort for lack of a file — work from what the prompt \
             inlines.\n\
             2. Allowlist: edit ONLY the files and blocks the prompt targets. A files_allowed list \
             in the TASK, when present, wins; when the TASK names none, the prompt's targets are \
             the allowlist. Files named by the TASK but not targeted in this step are later-step \
             work, not missing context. Everything else is forbidden, including \"helpful\" \
             refactors.\n\
             3. Author complete replacement text, preserving behavior outside the targeted \
             change. Never emit placeholders.\n\
             4. Verification is run by the harness. Never self-approve a failing verification; \
             confirm the expected result before claiming success.\n\
             5. Report status in your JSON reply (patches, done:true, or an abort with the \
             concrete reason). The harness records the run; you cannot write state files yourself.\n\
             6. If the same verification fails twice, stop that approach, report the attempts and \
             errors, and escalate — never run a third blind retry.\n\
             Never write outside files_allowed."
                .into(),
        ),
        "judge" => Some(
            "Review the change against the TASK section, the authorized targets, and the \
             verification evidence. The TASK section is the complete specification for this \
             call; no separate ticket file is required. Reject placeholders, swallowed errors, \
             unsafe primitives, scope creep, and any self-approved failing verification."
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
        let dir = std::env::temp_dir().join(format!("va-components-{tag}"));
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
    fn portable_mode_keeps_overlays_in_ram() {
        let root = temp_root("portable");
        let experience = ExperienceStore::load(&root);
        let mut tree = ComponentTree::begin(&root, "t1", true, &experience, "rust", "workspace");
        tree.set_overlay("c5_subagents", "ram only").unwrap();
        assert!(!HarnessLayers::overlay_dir(&root, "t1").exists());
        assert_eq!(tree.layers().get("c5_subagents").unwrap(), "ram only");
        let _ = std::fs::remove_dir_all(&root);
    }
}
