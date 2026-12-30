//! Workbench state and the six-zone root composition.
//!
//! The pure state transitions live in `WorkbenchState` so they can be tested
//! without a window. `Workbench` only owns GPUI focus handles and the render
//! tree. This split is the main reason the old single-file dashboard could be
//! replaced without losing keyboard behaviour.

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::process::Command;

use gpui::prelude::*;
use gpui::{div, px, Context, FocusHandle, KeyDownEvent, Render, Window, WindowControlArea};
use va_core::knowledge::context_window_tokens;
use va_core::lock::{check_task_lock, LockStatus};
use va_core::modes::{ExecutionMode, LanguageLens, ReasoningEffort};
use va_core::router_client::resolve_router_endpoint;
use va_core::runtime::AtomicStateSync;
use va_core::state::Workspace;
use va_harness::chat_store::ChatCall;
use va_harness::components::HarnessLayers;
use va_harness::diagnostics::{DiagnosticPinpointer, PinnedDiagnostic};
use va_harness::engine::{Engine, StagnationPolicy};
use va_harness::experience::ExperienceStore;
use va_harness::judge::{DiffLine as JudgeDiffLine, Judge, Verdict};
use va_harness::live_planner::{ChatDelivery, LivePlannerConfig, LiveRouterPlanner};
use va_harness::patcher::{apply_patch, find_blocks_by_hash, segment_blocks, Block, PatchOp};
use va_harness::repomap::{GraphData, RepoMap};
use va_harness::sandbox::{SandboxConfig, SandboxExecutor};
use va_harness::session::{ContextWindowConfig, NodeId, NodeKind, Session};

use crate::command_palette::PaletteAction;
use crate::design::icon::icon;
use crate::graph_view::{layout_graph, layout_graph_stable, GraphLayout};
use crate::widgets::{self, hash8};
use crate::{theme, ui_kit};

// --------------------------------------------------------------------- views

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LeftView {
    Files,
    Outline,
    Dag,
}

impl LeftView {
    pub const ALL: [LeftView; 3] = [LeftView::Files, LeftView::Outline, LeftView::Dag];

    pub fn label(self) -> &'static str {
        match self {
            LeftView::Files => "Files",
            LeftView::Outline => "Symbols",
            LeftView::Dag => "DAG",
        }
    }

    pub fn icon(self) -> &'static str {
        match self {
            LeftView::Files => "files",
            LeftView::Outline => "braces",
            LeftView::Dag => "git-branch",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BottomTab {
    Problems,
    Verify,
    Harness,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EditorView {
    Code,
    Diff,
    /// Node-link dependency graph (ADR-093) over the ADR-082
    /// `GraphData` in `WorkbenchState::graph`.
    Graph,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StepPhase {
    Observe,
    Think,
    Patch,
    Verify,
    Judge,
}

impl StepPhase {
    pub fn label(self) -> &'static str {
        match self {
            StepPhase::Observe => "Observe",
            StepPhase::Think => "Think",
            StepPhase::Patch => "Patch",
            StepPhase::Verify => "Verify",
            StepPhase::Judge => "Judge",
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            StepPhase::Observe => "observe",
            StepPhase::Think => "think",
            StepPhase::Patch => "patch",
            StepPhase::Verify => "verify",
            StepPhase::Judge => "judge",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PatchSource {
    WorkingTree,
    RecentCommit,
    Session,
}

impl PatchSource {
    pub fn label(self) -> &'static str {
        match self {
            PatchSource::WorkingTree => "Working tree",
            PatchSource::RecentCommit => "HEAD commit",
            PatchSource::Session => "Session DAG",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SubmitOutcome {
    Empty,
    ReadOnly,
    Queued,
}

// -------------------------------------------------------------------- records

#[derive(Debug, Clone)]
pub struct FileNode {
    pub path: PathBuf,
    pub name: String,
    pub is_dir: bool,
    pub children: Vec<FileNode>,
}

#[derive(Debug, Clone)]
pub struct FileRow {
    pub path: PathBuf,
    pub name: String,
    pub depth: usize,
    pub is_dir: bool,
    pub expanded: bool,
}

#[derive(Debug, Clone)]
pub struct OutlineRow {
    pub file_path: PathBuf,
    pub name: String,
    pub kind: String,
    pub line: usize,
    pub block_hash: u64,
    pub is_active: bool,
}

#[derive(Debug, Clone)]
pub struct DagNodeView {
    pub id: NodeId,
    pub label: String,
    pub detail: String,
    pub cost_micros: Option<u64>,
    pub latency_ms: Option<u64>,
    pub verified: bool,
    pub active: bool,
}

#[derive(Debug, Clone)]
pub struct OpenBuffer {
    pub path: PathBuf,
    pub rel_path: String,
    pub content: String,
    pub lines: Vec<String>,
    pub blocks: Vec<Block>,
}

impl OpenBuffer {
    fn new(path: PathBuf, rel_path: String, content: String) -> Self {
        let lines = content.lines().map(ToString::to_string).collect();
        let blocks = segment_blocks(&content);
        Self {
            path,
            rel_path,
            content,
            lines,
            blocks,
        }
    }
}

#[derive(Debug, Clone)]
pub struct ExecutionStep {
    pub phase: StepPhase,
    pub title: String,
    pub detail: String,
    pub tokens: usize,
    pub cost_micros: u64,
    pub latency_ms: u64,
    pub think_evicted: bool,
    pub expanded: bool,
    pub status: String,
}

#[derive(Debug, Clone)]
pub enum ThreadItem {
    User { text: String },
    Assistant { text: String, read_only: bool },
    Step(ExecutionStep),
    System { text: String },
}

#[derive(Debug, Clone)]
pub struct DiffLineView {
    pub marker: char,
    pub text: String,
}

#[derive(Debug, Clone)]
pub struct PatchPreview {
    pub rel_path: String,
    pub source: PatchSource,
    pub summary: String,
    pub lines: Vec<DiffLineView>,
    pub block_hash: Option<u64>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PaletteCommand {
    Mode(ExecutionMode),
    Language(LanguageLens),
    Compact,
    Tournament,
    Rollback,
    ToggleLeft,
    ToggleBottom,
    ToggleAssistant,
    RefreshRepoMap,
    CloseTab,
}

impl PaletteCommand {
    pub fn group(self) -> &'static str {
        match self {
            PaletteCommand::Mode(_) => "Mode",
            PaletteCommand::Language(_) => "Language",
            PaletteCommand::Compact | PaletteCommand::Tournament | PaletteCommand::Rollback => {
                "Harness"
            }
            PaletteCommand::ToggleLeft
            | PaletteCommand::ToggleBottom
            | PaletteCommand::ToggleAssistant
            | PaletteCommand::RefreshRepoMap
            | PaletteCommand::CloseTab => "View",
        }
    }

    pub fn label(self) -> String {
        match self {
            PaletteCommand::Mode(mode) => format!("Mode: {}", mode.short_label()),
            PaletteCommand::Language(language) => format!("Language: {}", language.label()),
            PaletteCommand::Compact => "Auto-Compact Context Surface".to_string(),
            PaletteCommand::Tournament => "Run Speculative Tournament".to_string(),
            PaletteCommand::Rollback => "Rollback DAG to Last Verified".to_string(),
            PaletteCommand::ToggleLeft => "Toggle Left Dock".to_string(),
            PaletteCommand::ToggleBottom => "Toggle Bottom Drawer".to_string(),
            PaletteCommand::ToggleAssistant => "Toggle Changes Panel".to_string(),
            PaletteCommand::RefreshRepoMap => "Refresh RepoMap".to_string(),
            PaletteCommand::CloseTab => "Close Active Tab".to_string(),
        }
    }

    pub fn shortcut(self) -> &'static str {
        match self {
            PaletteCommand::ToggleLeft => "Ctrl+B",
            PaletteCommand::ToggleBottom => "Ctrl+J",
            PaletteCommand::ToggleAssistant => "Ctrl+Shift+A",
            PaletteCommand::CloseTab => "Ctrl+W",
            PaletteCommand::Mode(ExecutionMode::Code) => "Ctrl+1",
            PaletteCommand::Mode(ExecutionMode::Web) => "Ctrl+2",
            PaletteCommand::Mode(ExecutionMode::Chat) => "Ctrl+3",
            PaletteCommand::Mode(ExecutionMode::Debug) => "Ctrl+4",
            PaletteCommand::Compact => "Ctrl+K",
            PaletteCommand::Language(_)
            | PaletteCommand::Tournament
            | PaletteCommand::Rollback
            | PaletteCommand::RefreshRepoMap => "",
        }
    }

    pub fn is_active(self, state: &WorkbenchState) -> bool {
        match self {
            PaletteCommand::Mode(mode) => state.mode == mode,
            PaletteCommand::Language(language) => state.language == language,
            PaletteCommand::ToggleLeft => state.show_left,
            PaletteCommand::ToggleBottom => state.show_bottom,
            PaletteCommand::ToggleAssistant => state.show_assistant,
            _ => false,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PaletteScope {
    All,
    Mode,
    Language,
    Model,
}

// ---------------------------------------------------------------------- state

/// ADR-116: one message from the background chat-stream
/// thread to the UI poll.
enum ChatStreamMsg {
    Delta(String),
    Done(Box<ChatStreamDone>),
}

struct ChatStreamDone {
    result: Result<va_harness::live_planner::AskOutcome, String>,
    call: Option<ChatCall>,
    tok_per_sec: Option<f32>,
    backend: Option<String>,
}

/// The finished streamed reply, for the surface that started
/// it to caption and persist.
pub struct ChatStreamFinished {
    pub text: String,
    pub system: bool,
    pub delivery: Option<String>,
}

pub struct WorkbenchState {
    pub root: PathBuf,
    pub workspace: Workspace,
    pub error: Option<String>,
    pub tree: Vec<FileNode>,
    pub expanded_dirs: HashSet<PathBuf>,
    pub repo_map: RepoMap,
    /// ADR-082: file-level dependency graph derived from the
    /// RepoMap (nodes grouped by crate/module, import/call edges).
    /// Data surface for the graph view; refreshed with the map.
    pub graph: GraphData,
    /// ADR-096: cached stable layout for `graph`; surviving
    /// nodes keep identity-keyed positions across refreshes.
    pub graph_layout: GraphLayout,
    pub open_buffers: Vec<OpenBuffer>,
    pub active_tab: Option<usize>,
    pub active_block: Option<usize>,
    pub cursor_line: usize,
    pub left_view: LeftView,
    pub show_left: bool,
    pub show_bottom: bool,
    pub show_assistant: bool,
    pub show_palette: bool,
    pub palette_query: String,
    pub palette_index: usize,
    pub palette_scope: PaletteScope,
    pub context_file: bool,
    pub pinned_block: Option<(PathBuf, u64)>,
    pub expanded_dag: HashSet<NodeId>,
    pub expanded_messages: HashSet<usize>,
    pub expanded_rules: HashSet<String>,
    pub show_inspector: bool,
    pub bottom_tab: BottomTab,
    pub editor_view: EditorView,
    /// Selected node in the graph view (workspace-relative
    /// path), if any (ADR-093).
    pub graph_selected: Option<String>,
    pub mode: ExecutionMode,
    pub language: LanguageLens,
    pub model: String,
    pub models: Vec<String>,
    pub reasoning_effort: ReasoningEffort,
    pub judge_on: bool,
    pub prompt_input: String,
    pub thread: Vec<ThreadItem>,
    pub diagnostics: Vec<PinnedDiagnostic>,
    pub session: Session,
    pub dag: Vec<DagNodeView>,
    pub experience: ExperienceStore,
    pub harness: HarnessLayers,
    pub verify_output: String,
    pub context_tokens: usize,
    pub context_window: usize,
    pub context_pct: usize,
    pub spend_micros: u64,
    pub latency_ms: u64,
    /// Direct Vibe Local / LAN worker endpoint for the selected local model
    /// when the router is offline; `None` routes through the router.
    pub local_endpoint: Option<String>,
    /// Base URL of the selected custom provider (model menu, Add Provider);
    /// `Some` bypasses the router entirely for the prompt. http goes over
    /// the raw TcpStream transport; https goes over WinHTTP on Windows
    /// builds and fails closed to the offline mock elsewhere (see
    /// `planner_config`) instead of leaking the model id to the router.
    pub direct_endpoint: Option<String>,
    /// Per-model API key for the custom provider: its Bearer token for
    /// OpenAI-shaped providers, its `x-api-key` for Anthropic ones.
    pub direct_api_key: Option<String>,
    /// Wire protocol of the selected custom provider (OpenAI chat
    /// completions vs Anthropic Messages); `None` means OpenAI.
    pub direct_wire: Option<va_core::router_client::WireFormat>,
    /// Decode throughput reported by the last local completion.
    pub last_tok_per_sec: Option<f32>,
    /// Inference backend reported by the last local completion.
    pub last_backend: Option<String>,
    /// ADR-112: the model call behind the last reply (model,
    /// latency, prompt bytes), for the chat surface's per-reply
    /// caption and the persisted conversation record. `None`
    /// when no wire call produced the reply (offline mock):
    /// unknown, never a fabricated zero. Reset at the start of
    /// every send so a stale call never captions a new reply.
    pub last_chat_call: Option<ChatCall>,
    /// ADR-116: how the last chat reply arrived (streamed
    /// vs stated synchronous fallback), for the caption.
    pub last_chat_delivery: Option<ChatDelivery>,
    /// ADR-116: background chat-stream channel + the raw
    /// partial reply accumulated from its deltas. One stream
    /// at a time; `None` when idle (zero idle cost).
    chat_stream_rx: Option<std::sync::mpsc::Receiver<ChatStreamMsg>>,
    pub chat_partial: String,
    pub lock: LockStatus,
    pub git_branch: String,
    pub router_endpoint: String,
    pub router_live: bool,
    pub status_message: String,
    pub patch_preview: Option<PatchPreview>,
    pub pending_patch: Option<(PathBuf, PatchOp)>,
    pub tournament_runs: usize,
    pub last_verified: Option<NodeId>,
    pub head: Option<NodeId>,
}

impl WorkbenchState {
    pub fn new(
        workspace: Workspace,
        error: Option<String>,
        mode: ExecutionMode,
        language: LanguageLens,
        model: String,
    ) -> Self {
        let root = workspace.root.clone();
        let tree = scan_project_tree(&root);
        let mut expanded_dirs = HashSet::new();
        for dir in ["crates", "src"] {
            let path = root.join(dir);
            if path.is_dir() {
                expanded_dirs.insert(path);
            }
        }

        let repo_map = RepoMap::scan(&root);
        // ADR-082: graph data from the same scan; text edges only
        // here (resolved edges are a planner/CLI concern, cached).
        let graph = repo_map.graph(&[]);
        let graph_layout = layout_graph(&graph);
        let session = load_session(&root);
        let experience = ExperienceStore::load(&root);
        let harness = HarnessLayers::base();
        let models = model_choices(&root, &model);
        let model = if model.trim().is_empty() {
            "auto-combo".to_string()
        } else {
            model
        };
        // The one resolved Router endpoint (ADR-057). A malformed
        // override keeps its reason as the endpoint string: the
        // liveness probe fails on it, and `planner_config` surfaces
        // the refusal instead of silently using the default Router.
        let router_endpoint = match resolve_router_endpoint() {
            Ok(endpoint) => endpoint.authority(),
            Err(e) => format!("invalid router endpoint: {e}"),
        };
        let router_live = workspace.router_assignment.is_live;
        let lock = check_task_lock(&root);
        let git_branch = read_git_branch(&root);
        let context_window = context_window_tokens(&model).max(1);
        let verify_output = read_verification_file(&root);

        let mut state = Self {
            root,
            workspace,
            error,
            tree,
            expanded_dirs,
            repo_map,
            graph,
            graph_layout,
            open_buffers: Vec::new(),
            active_tab: None,
            active_block: None,
            cursor_line: 1,
            left_view: LeftView::Files,
            show_left: true,
            show_bottom: false,
            show_assistant: true,
            show_palette: false,
            palette_query: String::new(),
            palette_index: 0,
            palette_scope: PaletteScope::All,
            context_file: true,
            pinned_block: None,
            expanded_dag: HashSet::new(),
            expanded_messages: HashSet::new(),
            expanded_rules: HashSet::new(),
            show_inspector: false,
            bottom_tab: BottomTab::Problems,
            editor_view: EditorView::Code,
            graph_selected: None,
            mode,
            language,
            model,
            models,
            reasoning_effort: ReasoningEffort::Auto,
            judge_on: true,
            prompt_input: String::new(),
            thread: Vec::new(),
            diagnostics: Vec::new(),
            session,
            dag: Vec::new(),
            experience,
            harness,
            verify_output,
            context_tokens: 0,
            context_window,
            context_pct: 0,
            spend_micros: 0,
            latency_ms: 0,
            local_endpoint: None,
            direct_endpoint: None,
            direct_api_key: None,
            direct_wire: None,
            last_tok_per_sec: None,
            last_backend: None,
            last_chat_call: None,
            last_chat_delivery: None,
            chat_stream_rx: None,
            chat_partial: String::new(),
            lock,
            git_branch,
            router_endpoint,
            router_live,
            status_message: "Workbench ready · Ctrl+P for commands".to_string(),
            patch_preview: None,
            pending_patch: None,
            tournament_runs: 0,
            last_verified: None,
            head: None,
        };

        state.refresh_session_views();
        state.open_initial_buffer();
        state.refresh_context_usage();
        let greeting = state.greeting();
        state.thread.push(ThreadItem::Assistant {
            text: greeting,
            read_only: false,
        });
        state.status_message = "Workbench ready · Ctrl+P for commands".to_string();
        state
    }

    // ------------------------------------------------------------- workspace

    pub fn rel_path(&self, path: &Path) -> String {
        path.strip_prefix(&self.root)
            .unwrap_or(path)
            .to_string_lossy()
            .replace('\\', "/")
    }

    pub fn active_buffer(&self) -> Option<&OpenBuffer> {
        self.active_tab.and_then(|idx| self.open_buffers.get(idx))
    }

    pub fn active_rel_path(&self) -> Option<String> {
        self.active_buffer().map(|buffer| buffer.rel_path.clone())
    }

    pub fn active_file_path(&self) -> Option<PathBuf> {
        self.active_buffer().map(|buffer| buffer.path.clone())
    }

    pub fn open_file(&mut self, path: &Path) -> Result<(), String> {
        let absolute = if path.is_absolute() {
            path.to_path_buf()
        } else {
            self.root.join(path)
        };

        if absolute.is_dir() {
            return Err(format!("{} is a directory", self.rel_path(&absolute)));
        }

        if let Some(idx) = self.open_buffers.iter().position(|b| b.path == absolute) {
            self.active_tab = Some(idx);
            self.active_block = None;
            self.cursor_line = 1;
            self.status_message = format!("Switched to {}", self.rel_path(&absolute));
            if self.editor_view == EditorView::Diff {
                self.refresh_patch_preview();
            }
            return Ok(());
        }

        // ADR-214: canonicalize the operator/tree-named path
        // and read bounded before constructing a buffer; the
        // old whole-file read enforced the editor limit only
        // after slurping, so a FIFO/huge file hung or OOMed.
        let canonical = absolute
            .canonicalize()
            .map_err(|err| format!("Cannot open {}: {err}", self.rel_path(&absolute)))?;
        let content = va_core::router::read_bounded_text(&canonical, 1_048_576).map_err(|err| {
            if err.contains("over the 1048576-byte cap")
                || err.contains("grew past the 1048576-byte cap")
            {
                format!(
                    "{} is larger than the 1 MiB editor limit",
                    self.rel_path(&absolute)
                )
            } else {
                format!("Cannot open {}: {err}", self.rel_path(&absolute))
            }
        })?;
        if content.contains('\0') {
            return Err(format!(
                "{} looks binary; the workbench only opens UTF-8 text",
                self.rel_path(&absolute)
            ));
        }

        let rel_path = self.rel_path(&absolute);
        let buffer = OpenBuffer::new(absolute.clone(), rel_path.clone(), content);
        self.open_buffers.push(buffer);
        self.active_tab = Some(self.open_buffers.len() - 1);
        self.active_block = None;
        self.cursor_line = 1;
        self.status_message = format!(
            "Opened {} · {} blocks",
            rel_path,
            self.active_buffer().map_or(0, |b| b.blocks.len())
        );
        if self.editor_view == EditorView::Diff {
            self.refresh_patch_preview();
        }
        Ok(())
    }

    pub fn open_initial_buffer(&mut self) {
        let active_file = self
            .workspace
            .active_task
            .active
            .as_ref()
            .and_then(|ticket| {
                ticket.files_allowed.iter().find_map(|candidate| {
                    let path = self.root.join(candidate);
                    path.is_file().then_some(path)
                })
            });
        let readme = self.root.join("README.md");
        let path = active_file
            .or_else(|| readme.is_file().then_some(readme))
            .or_else(|| first_file(&self.tree));

        if let Some(path) = path {
            if let Err(err) = self.open_file(&path) {
                self.status_message = err;
            }
        }
    }

    pub fn close_tab(&mut self, index: usize) {
        if index >= self.open_buffers.len() {
            return;
        }
        let previous_active = self.active_tab;
        self.open_buffers.remove(index);
        let len = self.open_buffers.len();
        self.active_tab = match previous_active {
            Some(active) if active == index => {
                if len == 0 {
                    None
                } else {
                    Some(index.min(len - 1))
                }
            }
            Some(active) if active > index => Some(active - 1),
            other => other,
        };
        self.active_block = None;
        self.cursor_line = 1;
        self.patch_preview = None;
        self.status_message = if self.open_buffers.is_empty() {
            "All tabs closed".to_string()
        } else {
            "Closed tab".to_string()
        };
        if self.editor_view == EditorView::Diff && self.active_buffer().is_some() {
            self.refresh_patch_preview();
        }
    }

    pub fn close_active_tab(&mut self) {
        match self.active_tab {
            Some(index) => self.close_tab(index),
            None => self.status_message = "No active tab to close".to_string(),
        }
    }

    pub fn visible_rows(&self) -> Vec<FileRow> {
        let mut rows = Vec::new();
        collect_visible_rows(&self.tree, 0, &self.expanded_dirs, &mut rows);
        rows
    }

    pub fn toggle_dir(&mut self, path: &Path) {
        if self.expanded_dirs.contains(path) {
            self.expanded_dirs.remove(path);
        } else {
            self.expanded_dirs.insert(path.to_path_buf());
        }
    }

    // --------------------------------------------------------------- selection

    pub fn select_block(&mut self, index: usize) {
        let Some(buffer) = self.active_buffer() else {
            return;
        };
        let Some(block) = buffer.blocks.get(index) else {
            return;
        };
        let start = block.start_line;
        let end = block.end_line;
        let hash = block.hash;
        self.pinned_block = self.active_file_path().map(|path| (path, hash));
        self.active_block = Some(index);
        self.cursor_line = start;
        self.status_message = format!("Pinned block {} · lines {start}–{end}", hash8(hash));
    }

    pub fn block_index_at_line(&self, line: usize) -> Option<usize> {
        let buffer = self.active_buffer()?;
        buffer
            .blocks
            .iter()
            .position(|block| block.start_line <= line && line <= block.end_line)
    }

    pub fn current_block_index(&self) -> Option<usize> {
        self.active_block
            .or_else(|| self.block_index_at_line(self.cursor_line))
    }

    pub fn current_block_hash(&self) -> Option<u64> {
        let index = self.current_block_index()?;
        self.active_buffer()?
            .blocks
            .get(index)
            .map(|block| block.hash)
    }

    pub fn active_symbol_name(&self) -> Option<String> {
        let rel = self.active_rel_path()?;
        let entry = self.repo_map.files.get(Path::new(&rel))?;
        entry
            .symbols
            .iter()
            .filter(|symbol| symbol.line <= self.cursor_line)
            .max_by_key(|symbol| symbol.line)
            .map(|symbol| symbol.name.clone())
    }

    pub fn breadcrumb(&self) -> (String, Option<String>, Option<String>) {
        let path = self
            .active_rel_path()
            .unwrap_or_else(|| "No file open".to_string());
        let symbol = self.active_symbol_name();
        let hash = self.current_block_hash().map(hash8);
        (path, symbol, hash)
    }

    pub fn open_at_block(&mut self, path: &Path, hash: u64) -> Result<(), String> {
        self.open_file(path)?;
        let index = self
            .active_buffer()
            .and_then(|buffer| buffer.blocks.iter().position(|block| block.hash == hash));
        if let Some(index) = index {
            self.select_block(index);
            self.editor_view = EditorView::Code;
            self.status_message = format!("Jumped to block {}", hash8(hash));
            Ok(())
        } else {
            Err(format!(
                "Block {} is not present in {}",
                hash8(hash),
                self.rel_path(path)
            ))
        }
    }

    pub fn outline_rows(&self) -> Vec<OutlineRow> {
        let active_rel = self.active_rel_path();
        let mut rows = Vec::new();

        if let Some(rel) = active_rel.as_deref() {
            if let Some(entry) = self.repo_map.files.get(Path::new(rel)) {
                if entry.symbols.is_empty() {
                    for block in &entry.blocks {
                        let name = if block.signature.is_empty() {
                            format!("block {}–{}", block.start_line, block.end_line)
                        } else {
                            widgets::truncate(&block.signature, 56)
                        };
                        rows.push(OutlineRow {
                            file_path: entry.file_path.clone(),
                            name,
                            kind: "block".to_string(),
                            line: block.start_line,
                            block_hash: block.hash,
                            is_active: self.current_block_hash() == Some(block.hash),
                        });
                    }
                } else {
                    for symbol in &entry.symbols {
                        rows.push(OutlineRow {
                            file_path: entry.file_path.clone(),
                            name: symbol.name.clone(),
                            kind: symbol.kind.as_str().to_string(),
                            line: symbol.line,
                            block_hash: symbol.block_hash,
                            is_active: self.cursor_line >= symbol.block_range.0
                                && self.cursor_line <= symbol.block_range.1,
                        });
                    }
                }
            }
        }

        if rows.is_empty() {
            for (path, entry) in &self.repo_map.files {
                for symbol in entry.symbols.iter().take(80) {
                    rows.push(OutlineRow {
                        file_path: path.clone(),
                        name: symbol.name.clone(),
                        kind: symbol.kind.as_str().to_string(),
                        line: symbol.line,
                        block_hash: symbol.block_hash,
                        is_active: false,
                    });
                    if rows.len() >= 80 {
                        break;
                    }
                }
                if rows.len() >= 80 {
                    break;
                }
            }
        }

        rows
    }

    // ---------------------------------------------------------------- session

    fn push_session(&mut self, kind: NodeKind) {
        self.session.push(kind);
        let _ = self.session.commit();
    }

    pub fn refresh_session_views(&mut self) {
        let path: HashSet<NodeId> = self
            .session
            .current_path()
            .unwrap_or_default()
            .into_iter()
            .collect();
        let head = self.session.head();
        let mut latest_verification = None;

        self.dag = self
            .session
            .nodes()
            .map(|node| {
                if let NodeKind::Verification { detail, .. } = &node.kind {
                    latest_verification = Some(detail.clone());
                }
                let detail = match &node.kind {
                    NodeKind::Prompt { role, text } => {
                        format!("{role}: {}", widgets::first_line(text))
                    }
                    NodeKind::Thought { text } => widgets::first_line(text),
                    NodeKind::ToolCall { name, arguments } => {
                        format!("{name} · {}", widgets::truncate(arguments, 72))
                    }
                    NodeKind::Observation { text } => widgets::first_line(text),
                    NodeKind::Patch { path, summary } => {
                        format!("{path} · {summary}")
                    }
                    NodeKind::Verification { passed, detail } => {
                        let verdict = if *passed { "passed" } else { "failed" };
                        format!("{verdict} · {}", widgets::first_line(detail))
                    }
                    NodeKind::Fork { reason } => widgets::first_line(reason),
                    NodeKind::Compacted {
                        start,
                        end,
                        summary,
                    } => {
                        format!("{start}–{end} · {}", widgets::first_line(summary))
                    }
                };
                DagNodeView {
                    id: node.id,
                    label: node.kind.label().to_string(),
                    detail,
                    cost_micros: node.cost_micros,
                    latency_ms: node.latency_ms,
                    verified: node.judge_verified_hash.is_some()
                        || matches!(&node.kind, NodeKind::Verification { passed: true, .. }),
                    active: path.contains(&node.id),
                }
            })
            .collect();

        self.head = head;
        self.last_verified = self.session.last_verified().ok().flatten();
        self.spend_micros = self.session.total_cost_micros();
        self.latency_ms = self.session.total_latency_ms();

        if self.verify_output.trim().is_empty() {
            self.verify_output = latest_verification
                .or_else(|| {
                    va_core::router::read_ai_text(
                        &self.root,
                        "verification.md",
                        va_core::router::AI_STATE_MAX_BYTES,
                    )
                    .ok()
                    .flatten()
                })
                .unwrap_or_default();
        }
    }

    pub fn refresh_context_usage(&mut self) {
        let window = context_window_tokens(&self.model).max(1);
        let config = ContextWindowConfig::new(window);
        let tokens = self
            .session
            .context_surface_with_budget(&config)
            .map(|(surface, _)| surface.estimate_tokens())
            .unwrap_or(0);
        self.context_window = window;
        self.context_tokens = tokens;
        self.context_pct = tokens
            .saturating_mul(100)
            .checked_div(window)
            .unwrap_or(0)
            .min(100);
    }

    pub fn compact_context(&mut self) {
        let config = ContextWindowConfig::new(self.context_window.max(1));
        match self.session.context_surface_with_budget(&config) {
            Ok((surface, compacted)) => {
                self.context_tokens = surface.estimate_tokens();
                self.context_pct = self
                    .context_tokens
                    .saturating_mul(100)
                    .checked_div(self.context_window.max(1))
                    .unwrap_or(0)
                    .min(100);
                let message = if compacted > 0 {
                    format!(
                        "Auto-compacted {compacted} context item(s) to the 75% watermark · {} tokens",
                        self.context_tokens
                    )
                } else {
                    format!(
                        "Context surface is already below the 75% watermark · {} tokens",
                        self.context_tokens
                    )
                };
                self.thread.push(ThreadItem::System {
                    text: message.clone(),
                });
                self.status_message = message;
            }
            Err(err) => {
                self.status_message = format!("Context compaction unavailable: {err}");
            }
        }
    }

    // ------------------------------------------------------------------- input

    #[cfg(test)]
    pub fn push_char(&mut self, ch: char) {
        if self.prompt_input.chars().count() < 2_000 {
            self.prompt_input.push(ch);
        }
    }

    #[cfg(test)]
    pub fn push_str(&mut self, text: &str) {
        if self.prompt_input.len() + text.len() <= 4_000 {
            self.prompt_input.push_str(text);
        }
    }

    #[cfg(test)]
    pub fn backspace(&mut self) {
        self.prompt_input.pop();
    }

    pub fn submit_prompt(&mut self) -> SubmitOutcome {
        let text = self.prompt_input.trim().to_string();
        self.prompt_input.clear();
        self.execute_live(&text)
    }

    /// Execute one prompt through `va-harness`'s live planner + engine. When the
    /// router is offline this falls back to deterministic local synthesis so the
    /// workbench still functions without a network.
    pub fn execute_live(&mut self, text: &str) -> SubmitOutcome {
        if text.trim().is_empty() {
            self.status_message = "Prompt is empty".to_string();
            return SubmitOutcome::Empty;
        }
        self.thread.push(ThreadItem::User {
            text: text.to_string(),
        });
        self.push_session(NodeKind::Prompt {
            role: "user".to_string(),
            text: text.to_string(),
        });

        let read_only = !self.mode.allows_writes();
        self.last_chat_call = None;
        let mut planner = LiveRouterPlanner::with_config(self.planner_config(text));
        planner.begin_task();

        if read_only {
            match planner.ask(text, &self.session) {
                Ok(answer) => {
                    let cleaned = va_core::router_client::strip_think_blocks(&answer);
                    self.push_session(NodeKind::Thought {
                        text: answer.clone(),
                    });
                    self.thread.push(ThreadItem::Assistant {
                        text: cleaned,
                        read_only: true,
                    });
                }
                Err(err) => {
                    self.thread.push(ThreadItem::System {
                        text: format!("Read-only query failed: {err}"),
                    });
                }
            }
            self.last_chat_call = planner.last_model_call.clone();
            self.persist_session();
            self.refresh_session_views();
            self.refresh_context_usage();
            self.status_message = "Read-only response; no patch staged".to_string();
            self.capture_local_telemetry(&planner);
            return SubmitOutcome::ReadOnly;
        }

        // ADR-620: the role map's tool scopes and sandbox mode
        // bind on the desktop exactly as on the agent surface;
        // an invalid map refuses before any model spend.
        let (scopes, sandbox_mode) = match va_core::agent_roles::engine_tool_policy(&self.root) {
            Ok(policy) => policy,
            Err(e) => {
                let message = format!(
                        "Live run refused: invalid role map: {e}; fix .ai/agent_roles.json or delete it to use defaults; nothing ran"
                    );
                self.thread.push(ThreadItem::System {
                    text: message.clone(),
                });
                self.status_message = message;
                self.persist_session();
                self.refresh_session_views();
                self.refresh_context_usage();
                return SubmitOutcome::Queued;
            }
        };
        // ADR-626: the planner prompt follows the same scopes
        // the engine enforces.
        planner = planner.with_tool_scopes(scopes.clone());
        let reference = self.context_reference();
        let context = ContextWindowConfig::new(self.context_window.max(1));
        let mut engine = Engine::new(&self.root)
            .with_sandbox_mode(sandbox_mode)
            .with_tool_scopes(scopes)
            .with_max_steps(20)
            .with_profile(self.mode, self.language)
            .with_context_window(context)
            .with_stagnation_policy(StagnationPolicy::Fail);
        let result = engine.run(&mut self.session, &mut planner);
        let stats = engine.stats().clone();

        match result {
            Ok(records) => {
                for record in &records {
                    self.thread.push(ThreadItem::Step(ExecutionStep {
                        phase: phase_for_action(&record.action),
                        title: record.action.clone(),
                        detail: record
                            .judge
                            .clone()
                            .unwrap_or_else(|| "verified".to_string()),
                        tokens: stats.context_tokens,
                        cost_micros: self.session.total_cost_micros(),
                        latency_ms: self.session.total_latency_ms(),
                        think_evicted: true,
                        expanded: false,
                        status: if record.verified { "pass" } else { "fail" }.to_string(),
                    }));
                }
                self.thread.push(ThreadItem::Assistant {
                    text: format!(
                        "Live run complete: {} step(s), {} patch(es), {} verification(s), {} judge rejection(s). Context: {reference}.",
                        records.len(),
                        stats.patches_applied,
                        stats.verifications_run,
                        stats.judge_rejections
                    ),
                    read_only: false,
                });
                self.status_message = format!(
                    "Live run: {} patch(es), {} verification(s)",
                    stats.patches_applied, stats.verifications_run
                );
            }
            Err(err) => {
                self.thread.push(ThreadItem::System {
                    text: format!("Live run stopped: {err}"),
                });
                self.status_message = format!("Live run stopped: {err}");
            }
        }

        self.last_chat_call = planner.last_model_call.clone();
        self.spend_micros = self.session.total_cost_micros();
        self.latency_ms = self.session.total_latency_ms();
        self.capture_local_telemetry(&planner);
        self.persist_session();
        self.refresh_session_views();
        self.refresh_context_usage();
        SubmitOutcome::Queued
    }

    /// ADR-116: start a read-only chat reply on a background
    /// thread, streaming deltas into `chat_partial` for the
    /// UI poll. Returns false when a stream is already
    /// running or the text is empty — one reply at a time,
    /// never queued silently. The planner, session clone,
    /// and channel move to the thread; nothing blocks the UI.
    pub fn start_chat_stream(&mut self, text: &str) -> bool {
        if text.trim().is_empty() || self.chat_stream_rx.is_some() {
            return false;
        }
        self.thread.push(ThreadItem::User {
            text: text.to_string(),
        });
        self.push_session(NodeKind::Prompt {
            role: "user".to_string(),
            text: text.to_string(),
        });
        self.last_chat_call = None;
        self.last_chat_delivery = None;
        self.chat_partial.clear();
        // The planner itself is not Send (its event sink is
        // a plain FnMut); its config is, so the planner is
        // built inside the background thread.
        let config = self.planner_config(text);
        let session = self.session.clone();
        let question = text.to_string();
        let (tx, rx) = std::sync::mpsc::channel::<ChatStreamMsg>();
        self.chat_stream_rx = Some(rx);
        self.status_message = "Receiving reply\u{2026}".to_string();
        std::thread::spawn(move || {
            let mut planner = LiveRouterPlanner::with_config(config);
            planner.begin_task();
            let delta_tx = tx.clone();
            let result = planner
                .ask_streaming(&question, &session, &mut |delta| {
                    let _ = delta_tx.send(ChatStreamMsg::Delta(delta.to_string()));
                })
                .map_err(|e| e.to_string());
            let _ = tx.send(ChatStreamMsg::Done(Box::new(ChatStreamDone {
                result,
                call: planner.last_model_call.clone(),
                tok_per_sec: planner.last_tok_per_sec,
                backend: planner.last_backend.clone(),
            })));
        });
        true
    }

    pub fn chat_stream_active(&self) -> bool {
        self.chat_stream_rx.is_some()
    }

    /// Drain pending stream deltas into `chat_partial`.
    /// Returns the finished reply once, when the background
    /// thread completes; the thread/session/telemetry state
    /// is applied here exactly as the synchronous read-only
    /// path applies it.
    pub fn poll_chat_stream(&mut self) -> Option<ChatStreamFinished> {
        let rx = self.chat_stream_rx.as_ref()?;
        let mut done: Option<ChatStreamDone> = None;
        loop {
            match rx.try_recv() {
                Ok(ChatStreamMsg::Delta(delta)) => self.chat_partial.push_str(&delta),
                Ok(ChatStreamMsg::Done(finished)) => {
                    done = Some(*finished);
                    break;
                }
                Err(std::sync::mpsc::TryRecvError::Empty) => break,
                Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                    done = Some(ChatStreamDone {
                        result: Err("chat stream thread ended without a reply".to_string()),
                        call: None,
                        tok_per_sec: None,
                        backend: None,
                    });
                    break;
                }
            }
        }
        let done = done?;
        self.chat_stream_rx = None;
        self.last_chat_call = done.call;
        self.last_tok_per_sec = done.tok_per_sec;
        self.last_backend = done.backend;
        let finished = match done.result {
            Ok(outcome) => {
                let cleaned = va_core::router_client::strip_think_blocks(&outcome.text);
                self.push_session(NodeKind::Thought {
                    text: outcome.text.clone(),
                });
                self.thread.push(ThreadItem::Assistant {
                    text: cleaned.clone(),
                    read_only: true,
                });
                self.last_chat_delivery = Some(outcome.delivery.clone());
                self.status_message = "Read-only response; no patch staged".to_string();
                ChatStreamFinished {
                    text: cleaned,
                    system: false,
                    delivery: Some(outcome.delivery.label()),
                }
            }
            Err(error) => {
                let text = format!("Read-only query failed: {error}");
                self.thread.push(ThreadItem::System { text: text.clone() });
                self.status_message = "Read-only query failed".to_string();
                ChatStreamFinished {
                    text,
                    system: true,
                    delivery: None,
                }
            }
        };
        self.chat_partial.clear();
        self.persist_session();
        self.refresh_session_views();
        self.refresh_context_usage();
        Some(finished)
    }

    /// Build the live planner configuration for one prompt. Router liveness
    /// is re-probed here (not trusted from launch time) so a router that came
    /// up after launch is used immediately. A selected local model with a
    /// reachable endpoint bypasses an offline router and talks directly to
    /// Vibe Local (or a LAN Pocket Worker). A selected custom provider
    /// bypasses the router unconditionally: its base URL is the destination,
    /// not a fallback.
    fn planner_config(&mut self, text: &str) -> LivePlannerConfig {
        self.router_live = probe_router_alive(&self.router_endpoint);
        let mut config = LivePlannerConfig::default_for(&self.root);
        config.mode = self.mode;
        config.language = self.language;
        config.model = if self.model == "auto-combo" {
            None
        } else {
            Some(self.model.clone())
        };
        config.offline_mock = !self.router_live;
        config.task_prompt = Some(text.to_string());
        config.reasoning_effort = self.reasoning_effort;
        if let Some(endpoint) = &self.direct_endpoint {
            match parse_direct_target(endpoint) {
                Some((host, port, prefix, tls)) if !tls || cfg!(windows) => {
                    // The provider's wire format picks the path and the
                    // auth shape: Bearer + /chat/completions for OpenAI,
                    // x-api-key (carried in the api_key slot) + /messages
                    // for Anthropic. https rides the WinHTTP transport,
                    // which exists on Windows builds — hence the guard:
                    // elsewhere an https target falls through to the
                    // fail-closed arm below.
                    let kind = self
                        .direct_wire
                        .unwrap_or(va_core::router_client::WireFormat::OpenAi);
                    config.router_host = host;
                    config.router_port = port;
                    config.router_path = match kind {
                        va_core::router_client::WireFormat::Anthropic => {
                            format!("{prefix}/messages")
                        }
                        va_core::router_client::WireFormat::OpenAi => {
                            format!("{prefix}/chat/completions")
                        }
                    };
                    let direct_key = self.direct_api_key.clone();
                    config.auth = match kind {
                        va_core::router_client::WireFormat::Anthropic => {
                            va_core::router_client::RouterAuth {
                                bearer: None,
                                api_key: direct_key,
                            }
                        }
                        va_core::router_client::WireFormat::OpenAi => {
                            va_core::router_client::RouterAuth {
                                bearer: self.direct_api_key.clone(),
                                api_key: None,
                            }
                        }
                    };
                    config.wire_format = kind;
                    config.tls = tls;
                    config.offline_mock = false;
                    // The direct provider replaces the Router
                    // destination; a malformed VIBE_ROUTER_* override
                    // no longer decides where completions go.
                    config.endpoint_error = None;
                }
                _ => {
                    // Malformed — or https on a build without the WinHTTP
                    // transport: fail closed to the offline mock rather
                    // than sending a foreign model id to the router or
                    // downgrading to plain HTTP.
                    config.offline_mock = true;
                }
            }
            return config;
        }
        if !self.router_live {
            if let Some((host, port)) = self.local_endpoint.as_deref().and_then(parse_local_target)
            {
                config.router_host = host;
                config.router_port = port;
                config.router_path = "/v1/chat/completions".to_string();
                config.auth = va_core::router_client::RouterAuth {
                    bearer: va_core::local_node::local_token(),
                    api_key: None,
                };
                config.offline_mock = false;
                config.endpoint_error = None;
            }
        }
        if config.endpoint_error.is_some() {
            // Malformed VIBE_ROUTER_* override and no direct/local
            // destination replaced it (ADR-057): do not fabricate an
            // offline-mock answer — let the planner refuse with the
            // reason before any call.
            config.offline_mock = false;
        }
        config
    }

    /// Record tok/s and backend from the last local turn and surface them in
    /// the status strip next to the zero-cost spend.
    fn capture_local_telemetry(&mut self, planner: &LiveRouterPlanner) {
        self.last_tok_per_sec = planner.last_tok_per_sec;
        self.last_backend = planner.last_backend.clone();
        if let Some(backend) = &self.last_backend {
            let tps = self.last_tok_per_sec.unwrap_or(0.0);
            self.status_message = format!(
                "{} · {tps:.1} tok/s · {backend} · $0.00",
                self.status_message
            );
        }
    }

    /// Accept the staged patch: write it atomically and advance the DAG.
    pub fn apply_staged_patch(&mut self) -> Result<(), String> {
        let Some((path, op)) = self.pending_patch.take() else {
            return Err("no staged patch to accept".to_string());
        };
        // ADR-214: a staged path outside the root, or through
        // an escaping/symlinked component, patches nothing.
        let (relative, target) = desktop_confined_target(&self.root, &path)?;
        let source = va_harness::read_model_source(
            &self.root,
            &relative,
            va_core::router::SOURCE_MAX_BYTES,
        )?;
        if find_blocks_by_hash(&source, op.target_hash()).len() > 1 {
            return Err("duplicate anchor: refusing to apply".to_string());
        }
        let patched = apply_patch(&source, &op).map_err(|e| e.to_string())?;
        AtomicStateSync::write_atomic(&target, patched.as_bytes()).map_err(|e| e.to_string())?;
        self.push_session(NodeKind::Patch {
            // ADR-591: state the confined relative path
            // the write landed at, never the stated
            // spelling a root alias could leave absolute.
            path: relative.to_string_lossy().replace('\\', "/"),
            summary: format!("accepted block {}", hash8(op.target_hash())),
        });
        let _ = self.session.commit();
        self.last_verified = self.session.head();
        let _ = self.open_file(&path);
        self.patch_preview = None;
        self.persist_session();
        self.refresh_session_views();
        self.status_message = "Patch applied and recorded in the session DAG".to_string();
        Ok(())
    }

    /// Revert the DAG to the last verified node and restore the active file.
    pub fn revert_to_verified(&mut self) -> Result<(), String> {
        let node = self
            .session
            .rollback_to_last_verified()
            .map_err(|e| e.to_string())?;
        if let Some(path) = self.active_file_path() {
            // ADR-214: rollback writes only through the
            // confined target; an outside-root active buffer
            // is left untouched.
            if let Ok((relative, target)) = desktop_confined_target(&self.root, &path) {
                let rel = relative.to_string_lossy().replace('\\', "/");
                if let Ok(original) = read_git_file(&self.root, &rel) {
                    let _ = AtomicStateSync::write_atomic(&target, original.as_bytes());
                    let _ = self.open_file(&path);
                }
            }
        }
        self.pending_patch = None;
        self.patch_preview = None;
        self.persist_session();
        self.refresh_session_views();
        self.status_message = format!("Rolled back to verified node {node:?}");
        Ok(())
    }

    /// Run the independent judge plus sandbox verification on the active diff.
    pub fn run_judge_on_diff(&mut self) -> Verdict {
        let diff: Vec<JudgeDiffLine> = self
            .patch_preview
            .as_ref()
            .map(|p| {
                p.lines
                    .iter()
                    .map(|l| JudgeDiffLine {
                        marker: l.marker,
                        path: p.rel_path.clone(),
                        text: l.text.clone(),
                    })
                    .collect()
            })
            .unwrap_or_default();
        let numbers: Vec<usize> = (1..=diff.len()).collect();
        let verdict = Judge::with_defaults().review(&diff, &numbers);

        let command = self.resolved_language().verification_command(&self.root);
        let sandbox = SandboxExecutor::new(SandboxConfig::default_for(&self.root));
        let output = sandbox
            .execute(&command, None)
            .map(|r| format!("{}\n{}", r.stdout, r.stderr))
            .unwrap_or_else(|e| e.to_string());
        self.verify_output = va_harness::session::slice_observation(&output);
        self.diagnostics = DiagnosticPinpointer::pin_from_output(&self.root, &output);
        self.push_session(NodeKind::Verification {
            passed: matches!(verdict, Verdict::Pass),
            detail: format!("judge + `{command}`"),
        });
        let _ = self.session.commit();
        self.persist_session();
        self.refresh_session_views();
        self.bottom_tab = BottomTab::Verify;
        self.show_bottom = true;
        verdict
    }

    fn persist_session(&self) {
        // ADR-482: never plant a canonical session beside a
        // stated trajectory that cannot bind where it sits;
        // the checked loaders refuse that workspace by name.
        if va_core::state::misplaced_session_file_error(&self.root).is_some() {
            return;
        }
        // ADR-212: bounded, symlink-refusing session write.
        let _ = va_core::router::write_ai_text(
            &self.root,
            "session.jsonl",
            &self.session.to_jsonl(),
            va_core::router::AI_SESSION_MAX_BYTES,
        );
    }

    pub fn clear_thread(&mut self) {
        self.prompt_input.clear();
        self.thread.clear();
        self.expanded_messages.clear();
        self.thread.push(ThreadItem::Assistant {
            text: "New thread. The session DAG and file buffers are unchanged.".to_string(),
            read_only: false,
        });
        self.status_message = "New assistant thread".to_string();
    }

    pub fn context_reference(&self) -> String {
        let mut references = Vec::new();
        if self.context_file {
            if let Some(path) = self.active_rel_path() {
                references.push(path);
            }
        }
        if let Some((path, hash)) = &self.pinned_block {
            references.push(format!("{} [#{}]", self.rel_path(path), hash8(*hash)));
        }
        if references.is_empty() {
            "workspace".into()
        } else {
            references.join(" · ")
        }
    }

    pub fn context_label(&self) -> String {
        format!(
            "Context: {}% · {}/{} · Auto-Compact @ 75%",
            self.context_pct,
            compact_number(self.context_tokens),
            compact_number(self.context_window)
        )
    }

    pub fn model_label(&self) -> String {
        if self.model == "auto-combo" {
            "Auto-Combo".to_string()
        } else {
            self.model.clone()
        }
    }

    pub fn resolved_language(&self) -> LanguageLens {
        self.language.resolve(&self.root)
    }

    pub fn language_label(&self) -> String {
        if self.language == LanguageLens::Auto {
            format!("{} (Auto)", self.resolved_language().short_label())
        } else {
            self.language.short_label().to_string()
        }
    }

    pub fn ticket_label(&self) -> String {
        match (
            self.workspace.active_task.active_id.as_deref(),
            self.workspace.active_task.active.as_ref(),
        ) {
            (Some(id), Some(ticket)) => {
                format!("{id} · {}", widgets::truncate(&ticket.title, 34))
            }
            (Some(id), None) if id != "none" => id.to_string(),
            _ => "No active ticket".to_string(),
        }
    }

    pub fn lock_label(&self) -> &'static str {
        match self.lock {
            LockStatus::Unlocked => "FREE",
            LockStatus::Held(_) => "HELD",
            LockStatus::Stale(_) => "STALE",
            LockStatus::Malformed(_) => "MALFORMED",
        }
    }

    pub fn symbol_count(&self) -> usize {
        self.repo_map
            .files
            .values()
            .map(|entry| entry.symbols.len())
            .sum()
    }

    pub fn block_count(&self) -> usize {
        self.repo_map
            .files
            .values()
            .map(|entry| entry.blocks.len())
            .sum()
    }

    pub fn file_count(&self) -> usize {
        self.repo_map.files.len()
    }

    // -------------------------------------------------------------- transitions

    #[cfg(test)]
    pub fn cycle_mode(&mut self) {
        let index = ExecutionMode::ALL
            .iter()
            .position(|mode| *mode == self.mode)
            .unwrap_or(0);
        self.set_mode(ExecutionMode::ALL[(index + 1) % ExecutionMode::ALL.len()]);
    }

    pub fn set_mode(&mut self, mode: ExecutionMode) {
        self.mode = mode;
        self.status_message = if mode.allows_writes() {
            format!("Mode: {} · writes enabled", mode.label())
        } else {
            format!("Mode: {} · read-only contract enforced", mode.label())
        };
    }

    #[cfg(test)]
    pub fn cycle_language(&mut self) {
        let index = LanguageLens::ALL
            .iter()
            .position(|language| *language == self.language)
            .unwrap_or(0);
        self.set_language(LanguageLens::ALL[(index + 1) % LanguageLens::ALL.len()]);
    }

    pub fn set_language(&mut self, language: LanguageLens) {
        self.language = language;
        self.status_message = format!("Language lens: {}", self.language_label());
    }

    #[cfg(test)]
    pub fn cycle_model(&mut self) {
        if self.models.is_empty() {
            self.models.push("auto-combo".to_string());
        }
        let index = self
            .models
            .iter()
            .position(|model| *model == self.model)
            .unwrap_or(0);
        let next = self.models[(index + 1) % self.models.len()].clone();
        self.set_model(next);
    }

    pub fn set_model(&mut self, model: String) {
        if !self.models.contains(&model) {
            self.models.push(model.clone());
        }
        self.model = model;
        self.refresh_context_usage();
        self.status_message = format!("Model: {} · {}", self.model_label(), self.context_label());
    }

    pub fn toggle_judge(&mut self) {
        self.judge_on = !self.judge_on;
        self.status_message = if self.judge_on {
            "Independent judge enabled".to_string()
        } else {
            "Independent judge disabled".to_string()
        };
    }

    pub fn toggle_left(&mut self) {
        self.show_left = !self.show_left;
    }

    pub fn toggle_bottom(&mut self) {
        self.show_bottom = !self.show_bottom;
    }

    pub fn toggle_assistant(&mut self) {
        self.show_assistant = !self.show_assistant;
    }

    pub fn toggle_palette(&mut self) {
        self.show_palette = !self.show_palette;
        self.palette_query.clear();
        self.palette_index = 0;
        self.palette_scope = PaletteScope::All;
    }

    pub fn set_left_view(&mut self, view: LeftView) {
        self.left_view = view;
        self.show_left = true;
    }

    pub fn set_bottom_tab(&mut self, tab: BottomTab) {
        self.bottom_tab = tab;
        self.show_bottom = true;
    }

    pub fn set_editor_view(&mut self, view: EditorView) {
        self.editor_view = view;
        if view == EditorView::Diff {
            self.refresh_patch_preview();
        }
        if view == EditorView::Graph {
            // ADR-096: entering the graph checks for external
            // edits immediately; the view timer keeps checking
            // while it stays open.
            self.refresh_graph_if_changed();
        }
    }

    /// ADR-096 live graph check: stat-sweep + incremental
    /// rescan of changed files only. Rebuilds graph data and
    /// the stable layout only when the generation moved (or
    /// staleness appeared/cleared). Returns whether anything
    /// visible changed.
    pub fn refresh_graph_if_changed(&mut self) -> bool {
        let report = self.repo_map.refresh_incremental();
        let stale_changed = self.graph.stale_reason != report.stale_reason;
        self.graph.checked_at_ms = self.repo_map.checked_at_ms;
        if !report.changed() && !stale_changed {
            return false;
        }
        self.graph = self.repo_map.graph(&[]);
        self.graph_layout = layout_graph_stable(&self.graph, &self.graph_layout);
        if let Some(selected) = &self.graph_selected {
            if !self.graph.nodes.iter().any(|node| &node.id == selected) {
                self.graph_selected = None;
            }
        }
        true
    }

    pub fn execute_palette(&mut self, command: PaletteCommand) {
        match command {
            PaletteCommand::Mode(mode) => self.set_mode(mode),
            PaletteCommand::Language(language) => self.set_language(language),
            PaletteCommand::Compact => self.compact_context(),
            PaletteCommand::Tournament => self.run_tournament(),
            PaletteCommand::Rollback => self.rollback(),
            PaletteCommand::ToggleLeft => self.toggle_left(),
            PaletteCommand::ToggleBottom => self.toggle_bottom(),
            PaletteCommand::ToggleAssistant => self.toggle_assistant(),
            PaletteCommand::RefreshRepoMap => self.refresh(),
            PaletteCommand::CloseTab => self.close_active_tab(),
        }
        self.show_palette = false;
    }

    pub fn apply_palette_action(&mut self, action: PaletteAction) {
        match action {
            PaletteAction::Command(command) => self.execute_palette(command),
            PaletteAction::Model(model) => self.set_model(model),
            PaletteAction::File(path) => {
                if let Err(error) = self.open_file(&path) {
                    self.status_message = error;
                }
            }
            PaletteAction::Symbol(path, hash) => {
                if let Err(error) = self.open_at_block(&path, hash) {
                    self.status_message = error;
                }
            }
        }
        self.show_palette = false;
    }

    /// Point this workbench at another root, re-reading everything that
    /// belongs to the root: the repo map, the `.ai/` state (session,
    /// verification, model combos), the task lock, the branch, and the
    /// session views. The open buffers, thread, and patch state are
    /// rebuilt from the new root — they name files under the old one,
    /// so carrying them over would leak the old context into the new.
    /// Mode, language lens, and the selected model survive the move:
    /// they are the user's choices, not the root's. Returns false,
    /// leaving the state untouched, when `root` is not a directory on
    /// disk, so a deleted folder can never strand the workbench on a
    /// dead root.
    pub fn retarget(&mut self, root: &Path) -> bool {
        if !root.is_dir() {
            return false;
        }
        let mode = self.mode;
        let language = self.language;
        let model = self.model.clone();
        *self = Self::new(Workspace::load(root), None, mode, language, model);
        true
    }

    pub fn refresh(&mut self) {
        self.tree = scan_project_tree(&self.root);
        // ADR-096: manual refresh is the same incremental
        // live-graph check (added/removed/changed files are
        // picked up; unchanged files are not rescanned), and
        // the layout stays stable across it.
        self.refresh_graph_if_changed();
        self.lock = check_task_lock(&self.root);
        self.git_branch = read_git_branch(&self.root);
        self.status_message = format!(
            "Refreshed · {} files · {} symbols · {} blocks",
            self.file_count(),
            self.symbol_count(),
            self.block_count()
        );
    }

    pub fn run_tournament(&mut self) {
        self.tournament_runs += 1;
        self.thread.push(ThreadItem::Step(ExecutionStep {
            phase: StepPhase::Think,
            title: format!("Speculative tournament #{}", self.tournament_runs),
            detail: "Three candidate branches · judge gate remains independent · no branch is applied by the desktop preview.".to_string(),
            tokens: self.context_tokens,
            cost_micros: 0,
            latency_ms: 0,
            think_evicted: false,
            expanded: false,
            status: "preview".to_string(),
        }));
        self.status_message = format!("Speculative tournament #{} staged", self.tournament_runs);
    }

    pub fn rollback(&mut self) {
        match self.session.rollback_to_last_verified() {
            Ok(Some(id)) => {
                if let Some(path) = self.active_file_path() {
                    let rel = self.rel_path(&path);
                    if let Ok(original) = read_git_file(&self.root, &rel) {
                        let _ = AtomicStateSync::write_atomic(&path, original.as_bytes());
                        let _ = self.open_file(&path);
                    }
                }
                self.pending_patch = None;
                self.refresh_session_views();
                self.refresh_context_usage();
                let message = format!(
                    "Rolled DAG head back to verified node {id} and restored the active file."
                );
                self.thread.push(ThreadItem::System {
                    text: message.clone(),
                });
                self.status_message = message;
            }
            Ok(None) => {
                self.status_message = "No verified checkpoint in the session DAG".to_string();
            }
            Err(err) => {
                self.status_message = format!("Rollback failed: {err}");
            }
        }
    }

    pub fn reset_harness(&mut self) {
        self.harness.reset_to_base();
        let message = "Harness² surfaces reset to the pristine base overlays".to_string();
        self.thread.push(ThreadItem::System {
            text: message.clone(),
        });
        self.status_message = message;
    }

    pub fn run_diagnostics(&mut self) {
        self.show_bottom = true;
        self.bottom_tab = BottomTab::Problems;
        self.status_message = "Running cargo check --workspace…".to_string();
        // ADR-221: the resolved absolute cargo, never a
        // bare name a planted `./cargo` in the workspace
        // could answer for through a relative PATH entry.
        let mut command = Command::new(va_core::trusted_program("cargo"));
        va_core::quiet_command(&mut command);
        // ADR-216: scrubbed environment, deadline, capped
        // capture — the desktop diagnostics spawn was the
        // last bare `output()` slurp.
        va_core::scrub_env(&mut command);
        command
            .args(["check", "--workspace", "--message-format=json"])
            .current_dir(&self.root);
        let output = va_core::run_bounded(
            &mut command,
            std::time::Duration::from_secs(300),
            4 * 1024 * 1024,
        );

        match output {
            Ok(output) => {
                let mut combined = String::new();
                combined.push_str(&String::from_utf8_lossy(&output.stdout));
                if !output.stderr.is_empty() {
                    combined.push('\n');
                    combined.push_str(&String::from_utf8_lossy(&output.stderr));
                }
                if output.truncated {
                    combined.push_str("\n[cargo check output truncated at 4 MiB per stream]");
                }
                if output.timed_out {
                    combined.push_str("\n[cargo check timed out after 300s and was killed]");
                }
                self.verify_output = if combined.trim().is_empty() {
                    "cargo check produced no output.".to_string()
                } else {
                    combined
                };
                self.diagnostics =
                    DiagnosticPinpointer::pin_from_output(&self.root, &self.verify_output);
                let message = if self.diagnostics.is_empty() {
                    "cargo check finished with no pinned diagnostics".to_string()
                } else {
                    format!(
                        "cargo check pinned {} diagnostic(s) to block hashes",
                        self.diagnostics.len()
                    )
                };
                self.thread.push(ThreadItem::System {
                    text: message.clone(),
                });
                self.status_message = message;
            }
            Err(err) => {
                self.status_message = format!("cargo check could not start: {err}");
            }
        }
    }

    pub fn refresh_patch_preview(&mut self) {
        let Some(path) = self.active_file_path() else {
            self.patch_preview = None;
            return;
        };
        let rel_path = self.rel_path(&path);
        let block_hash = self.current_block_hash();

        let mut source = PatchSource::WorkingTree;
        let mut lines = git_diff(&self.root, &rel_path, false);
        if lines.is_empty() {
            source = PatchSource::RecentCommit;
            lines = git_diff(&self.root, &rel_path, true);
        }

        if lines.is_empty() {
            if let Some((session_path, summary)) = self.latest_session_patch() {
                if session_path == rel_path {
                    self.patch_preview = Some(PatchPreview {
                        rel_path,
                        source: PatchSource::Session,
                        summary,
                        lines: Vec::new(),
                        block_hash,
                    });
                    return;
                }
            }
            self.patch_preview = None;
            return;
        }

        let summary = match source {
            PatchSource::WorkingTree => "Uncommitted working-tree patch".to_string(),
            PatchSource::RecentCommit => "Most recent commit touching this file".to_string(),
            PatchSource::Session => "Session DAG patch summary".to_string(),
        };
        self.patch_preview = Some(PatchPreview {
            rel_path,
            source,
            summary,
            lines,
            block_hash,
        });
    }

    fn latest_session_patch(&self) -> Option<(String, String)> {
        self.session
            .nodes()
            .filter_map(|node| match &node.kind {
                NodeKind::Patch { path, summary } => {
                    Some((path.replace('\\', "/"), summary.clone()))
                }
                _ => None,
            })
            .last()
    }

    pub fn accept_patch(&mut self) {
        if self.pending_patch.is_some() {
            let message = match self.apply_staged_patch() {
                Ok(()) => "Hash-verified patch written to disk and recorded in the DAG".to_string(),
                Err(err) => format!("Patch rejected: {err}"),
            };
            self.thread.push(ThreadItem::System {
                text: message.clone(),
            });
            self.status_message = message;
            return;
        }
        let Some(patch) = self.patch_preview.as_ref() else {
            self.status_message = "No patch preview to accept".to_string();
            return;
        };
        let message = match patch.source {
            PatchSource::WorkingTree => {
                "Working-tree patch accepted; the files already contain these changes".to_string()
            }
            PatchSource::RecentCommit => {
                "This patch is already committed at HEAD; nothing to apply".to_string()
            }
            PatchSource::Session => {
                "The session DAG patch summary has no line-level replacement to apply".to_string()
            }
        };
        self.thread.push(ThreadItem::System {
            text: message.clone(),
        });
        self.status_message = message;
    }

    pub fn run_judge_preview(&mut self) {
        let Some(patch) = self.patch_preview.as_ref() else {
            self.status_message = "No patch preview to judge".to_string();
            return;
        };
        let diff: Vec<JudgeDiffLine> = patch
            .lines
            .iter()
            .filter(|line| line.marker == '+' || line.marker == '-')
            .map(|line| JudgeDiffLine {
                marker: line.marker,
                path: patch.rel_path.clone(),
                text: line.text.clone(),
            })
            .collect();
        if diff.is_empty() {
            let message =
                "Judge needs added or removed lines; the current preview is a DAG summary"
                    .to_string();
            self.thread.push(ThreadItem::System {
                text: message.clone(),
            });
            self.status_message = message;
            return;
        }

        let line_numbers = vec![0usize; diff.len()];
        let verdict = Judge::with_defaults().review(&diff, &line_numbers);
        let message = match &verdict {
            Verdict::Pass => format!(
                "Judge PASS · {} changed line(s) · {}",
                diff.len(),
                patch.rel_path
            ),
            Verdict::Reject(findings) => {
                let detail = findings
                    .iter()
                    .map(ToString::to_string)
                    .collect::<Vec<_>>()
                    .join("\n");
                format!("Judge REJECT · {} finding(s)\n{detail}", findings.len())
            }
        };
        let command = self.resolved_language().verification_command(&self.root);
        let sandbox = SandboxExecutor::new(SandboxConfig::default_for(&self.root));
        let output = sandbox
            .execute(&command, None)
            .map(|r| format!("{}\n{}", r.stdout, r.stderr))
            .unwrap_or_else(|e| e.to_string());
        self.verify_output = va_harness::session::slice_observation(&output);
        self.diagnostics = DiagnosticPinpointer::pin_from_output(&self.root, &output);
        self.push_session(NodeKind::Verification {
            passed: matches!(verdict, Verdict::Pass),
            detail: format!("judge + `{command}`"),
        });
        let _ = self.session.commit();
        self.persist_session();
        self.refresh_session_views();
        self.show_bottom = true;
        self.bottom_tab = BottomTab::Verify;

        self.thread.push(ThreadItem::System {
            text: message.clone(),
        });
        self.status_message = message
            .lines()
            .next()
            .unwrap_or("Judge finished")
            .to_string();
    }

    // --------------------------------------------------------------- greeting

    fn greeting(&self) -> String {
        "What would you like to build?\n\nPin a block from the editor or add a file for context. I’ll help you plan the next change.\n\nThis desktop stages previews; the CLI runs edits and verification.".to_string()
    }
}

// ---------------------------------------------------------------- GPUI entity

pub struct Workbench {
    pub state: WorkbenchState,
    pub composer_focus: FocusHandle,
    pub root_focus: FocusHandle,
    pub palette_focus: FocusHandle,
    pub prompt_selection: ui_kit::InputSelection,
    pub palette_selection: ui_kit::InputSelection,
    pub palette_scroll: gpui::ScrollHandle,
    pub thread_scroll: gpui::ScrollHandle,
    /// ADR-096: one graph liveness timer at a time, alive
    /// only while the Graph view is open.
    pub graph_timer_active: bool,
}

impl Workbench {
    pub fn new(state: WorkbenchState, cx: &mut Context<Self>) -> Self {
        Self {
            state,
            composer_focus: cx.focus_handle(),
            root_focus: cx.focus_handle(),
            palette_focus: cx.focus_handle(),
            prompt_selection: Default::default(),
            palette_selection: Default::default(),
            palette_scroll: Default::default(),
            thread_scroll: Default::default(),
            graph_timer_active: false,
        }
    }

    /// ADR-096: while the Graph view is open, check for
    /// external edits every two seconds (cheap stat sweep,
    /// no watcher thread) and redraw so generation/age stay
    /// honest. The loop stops itself when the view closes.
    pub fn ensure_graph_timer(&mut self, cx: &mut Context<Self>) {
        if self.graph_timer_active {
            return;
        }
        self.graph_timer_active = true;
        cx.spawn(async move |this, cx| loop {
            cx.background_executor()
                .timer(std::time::Duration::from_secs(2))
                .await;
            let keep_going = this.update(cx, |this, cx| {
                if this.state.editor_view != EditorView::Graph {
                    this.graph_timer_active = false;
                    return false;
                }
                this.state.refresh_graph_if_changed();
                cx.notify();
                true
            });
            match keep_going {
                Ok(true) => {}
                _ => break,
            }
        })
        .detach();
    }

    fn handle_shortcut(
        &mut self,
        keystroke: &gpui::Keystroke,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> bool {
        if !keystroke.modifiers.control {
            return false;
        }
        match keystroke.key.as_str() {
            "p" => {
                if self.state.show_palette {
                    self.state.toggle_palette();
                    self.restore_focus(window);
                } else {
                    self.open_palette(PaletteScope::All, window, cx);
                }
                true
            }
            "1" | "2" | "3" | "4" => {
                let index = keystroke.key.parse::<usize>().unwrap_or(1) - 1;
                self.state.set_mode(ExecutionMode::ALL[index]);
                true
            }
            "k" => {
                self.state.compact_context();
                true
            }
            "b" => {
                self.state.toggle_left();
                true
            }
            "j" => {
                self.state.toggle_bottom();
                true
            }
            "w" => {
                self.state.close_active_tab();
                true
            }
            "a" if keystroke.modifiers.shift => {
                self.state.toggle_assistant();
                self.restore_focus(window);
                true
            }
            "q" => {
                cx.quit();
                true
            }
            _ => false,
        }
    }

    pub fn on_composer_key(
        &mut self,
        event: &KeyDownEvent,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        if self.handle_shortcut(&event.keystroke, window, cx) {
            cx.stop_propagation();
            cx.notify();
            return;
        }
        if self.text_shortcut(&event.keystroke, cx) {
            cx.stop_propagation();
            cx.notify();
            return;
        }
        let key = &event.keystroke;
        if key.modifiers.control || key.modifiers.alt || key.modifiers.platform {
            return;
        }
        if key.key == "enter" {
            if key.modifiers.shift {
                self.edit_input(|text, selection| {
                    selection.replace(text, None, "\n");
                });
            } else {
                self.state.submit_prompt();
                self.prompt_selection = Default::default();
                self.thread_scroll.scroll_to_bottom();
            }
            cx.stop_propagation();
            cx.notify();
        }
    }

    pub fn on_root_key(
        &mut self,
        event: &KeyDownEvent,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        if self.handle_shortcut(&event.keystroke, window, cx) {
            cx.stop_propagation();
            cx.notify();
            return;
        }
        if event.keystroke.key == "escape" && self.state.show_palette {
            self.state.show_palette = false;
            cx.stop_propagation();
            cx.notify();
        }
    }

    pub fn restore_focus(&self, window: &mut Window) {
        window.focus(&self.composer_focus);
    }

    pub fn open_palette(
        &mut self,
        scope: PaletteScope,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        self.state.show_palette = true;
        self.state.palette_scope = scope;
        self.state.palette_query.clear();
        self.palette_selection = Default::default();
        self.palette_scroll
            .set_offset(gpui::point(px(0.0), px(0.0)));
        self.state.palette_index = 0;
        window.focus(&self.palette_focus);
        cx.notify();
    }

    pub fn on_palette_key(
        &mut self,
        event: &KeyDownEvent,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        if self.handle_shortcut(&event.keystroke, window, cx) {
            cx.stop_propagation();
            cx.notify();
            return;
        }
        let key = &event.keystroke;
        if self.text_shortcut(key, cx) {
            cx.stop_propagation();
            cx.notify();
            return;
        }
        if key.modifiers.control || key.modifiers.alt || key.modifiers.platform {
            return;
        }
        match key.key.as_str() {
            "escape" => {
                self.state.show_palette = false;
                self.restore_focus(window);
            }
            "up" => {
                self.state.palette_index = self.state.palette_index.saturating_sub(1);
            }
            "down" => {
                let count = crate::command_palette::items(&self.state).len();
                self.state.palette_index =
                    (self.state.palette_index + 1).min(count.saturating_sub(1));
            }
            "enter" => {
                let items = crate::command_palette::items(&self.state);
                if let Some(item) = items.get(self.state.palette_index) {
                    self.state.apply_palette_action(item.action.clone());
                    self.restore_focus(window);
                }
            }
            _ => return,
        }
        let items = crate::command_palette::items(&self.state);
        let mut groups = 0;
        let mut previous = "";
        for item in items.iter().take(self.state.palette_index + 1) {
            if previous != item.group {
                groups += 1;
                previous = item.group;
            }
        }
        self.palette_scroll
            .scroll_to_item(self.state.palette_index + groups);
        cx.stop_propagation();
        cx.notify();
    }

    fn render_titlebar(
        &self,
        accent: gpui::Rgba,
        _accent_strong: gpui::Rgba,
        cx: &mut Context<Self>,
    ) -> gpui::Div {
        let (path, symbol, hash) = self.state.breadcrumb();
        let workspace = self
            .state
            .root
            .file_name()
            .and_then(|name| name.to_str())
            .unwrap_or("workspace")
            .to_string();
        let router_color = if self.state.router_live {
            theme::success()
        } else {
            theme::text_muted()
        };
        let left = div()
            .flex_1()
            .min_w_0()
            .flex()
            .items_center()
            .gap(px(10.0))
            .child(
                div()
                    .window_control_area(WindowControlArea::Drag)
                    .child(crate::branding::logo(22.0)),
            )
            .child(
                ui_kit::button("workspace-pill", workspace)
                    .bg(theme::elevated())
                    .text_size(px(11.5))
                    .on_click(cx.listener(|this, _, _, cx| {
                        this.state.set_left_view(LeftView::Files);
                        cx.notify();
                    })),
            )
            .child(
                div()
                    .min_w_0()
                    .truncate()
                    .text_size(px(theme::MICRO))
                    .text_color(theme::text_muted())
                    .child(path.rsplit('/').next().unwrap_or(&path).to_string()),
            )
            .when_some(symbol, |this, symbol| {
                this.child(
                    div()
                        .max_w(px(110.0))
                        .truncate()
                        .text_size(px(theme::MICRO))
                        .text_color(theme::text_secondary())
                        .child(format!("› {symbol}")),
                )
            })
            .when_some(hash, |this, hash| {
                this.child(
                    ui_kit::button("breadcrumb-hash", format!("#{hash}"))
                        .font_family(theme::code_font())
                        .text_size(px(theme::MICRO))
                        .px(px(6.0))
                        .text_color(accent)
                        .on_click(cx.listener(|this, _, _, cx| {
                            if let Some(index) = this.state.current_block_index() {
                                this.state.select_block(index);
                            }
                            if let Some(hash) = this.state.current_block_hash() {
                                cx.write_to_clipboard(gpui::ClipboardItem::new_string(hash8(hash)));
                            }
                            cx.notify();
                        })),
                )
            });
        let search = ui_kit::button("command-search", "")
            .w(px(360.0))
            .h(px(30.0))
            .justify_start()
            .gap(px(8.0))
            .px(px(10.0))
            .rounded(px(8.0))
            .bg(theme::elevated())
            .border_1()
            .border_color(theme::border())
            .text_size(px(11.5))
            .text_color(theme::text_muted())
            .child(icon("search", 14.0, theme::text_muted()))
            .child(div().flex_1().child("Search files, symbols, or commands…"))
            .child(widgets::keycap("Ctrl+P"))
            .on_click(
                cx.listener(|this, _, window, cx| this.open_palette(PaletteScope::All, window, cx)),
            );
        let right = div()
            .flex_1()
            .min_w_0()
            .flex()
            .items_center()
            .justify_end()
            .gap(px(4.0))
            .child(
                ui_kit::icon_button("toggle-left", "panel-left", self.state.show_left).on_click(
                    cx.listener(|this, _, _, cx| {
                        this.state.toggle_left();
                        cx.notify();
                    }),
                ),
            )
            .child(
                ui_kit::icon_button("toggle-bottom", "panel-bottom", self.state.show_bottom)
                    .on_click(cx.listener(|this, _, _, cx| {
                        this.state.toggle_bottom();
                        cx.notify();
                    })),
            )
            .child(
                ui_kit::icon_button("toggle-assistant", "panel-right", self.state.show_assistant)
                    .on_click(cx.listener(|this, _, window, cx| {
                        this.state.toggle_assistant();
                        this.restore_focus(window);
                        cx.notify();
                    })),
            )
            .child(
                ui_kit::button(
                    "router-status",
                    if self.state.router_live {
                        "Live"
                    } else {
                        "Offline"
                    },
                )
                .text_size(px(theme::MICRO))
                .text_color(router_color)
                .child(widgets::dot(router_color))
                .on_click(cx.listener(|this, _, _, cx| {
                    this.state.show_inspector = !this.state.show_inspector;
                    cx.notify();
                })),
            )
            .when(self.state.error.is_some(), |this| {
                this.child(icon("triangle-alert", 14.0, theme::warning()))
            })
            .child(
                div()
                    .id("window-min")
                    .window_control_area(WindowControlArea::Min)
                    .w(px(30.0))
                    .h(px(28.0))
                    .flex()
                    .items_center()
                    .justify_center()
                    .text_color(theme::text_muted())
                    .hover(|style| style.bg(theme::elevated_alt()))
                    .child(icon("minus", 14.0, theme::text_muted())),
            )
            .child(
                div()
                    .id("window-max")
                    .window_control_area(WindowControlArea::Max)
                    .w(px(30.0))
                    .h(px(28.0))
                    .flex()
                    .items_center()
                    .justify_center()
                    .text_color(theme::text_muted())
                    .hover(|style| style.bg(theme::elevated_alt()))
                    .child(icon("square", 12.0, theme::text_muted())),
            )
            .child(
                div()
                    .id("window-close")
                    .window_control_area(WindowControlArea::Close)
                    .w(px(30.0))
                    .h(px(28.0))
                    .flex()
                    .items_center()
                    .justify_center()
                    .text_color(theme::text_muted())
                    .hover(|style| style.bg(theme::danger_soft()).text_color(theme::danger()))
                    .child(icon("x", 15.0, theme::text_muted())),
            );
        div()
            .h(px(44.0))
            .flex_shrink_0()
            .flex()
            .items_center()
            .gap(px(12.0))
            .px(px(14.0))
            .bg(theme::sunken())
            .border_b_1()
            .border_color(theme::border())
            .child(left)
            .child(search)
            .child(right)
    }

    fn render_status_bar(&self, accent: gpui::Rgba, cx: &mut Context<Self>) -> gpui::Div {
        div()
            .h(px(30.0))
            .flex_shrink_0()
            .flex()
            .items_center()
            .gap(px(14.0))
            .px(px(16.0))
            .bg(theme::sunken())
            .border_t_1()
            .border_color(theme::border())
            .text_size(px(theme::MICRO))
            .text_color(theme::text_muted())
            .child(ui_kit::TintedBadge::render(
                self.state.mode.short_label(),
                accent,
            ))
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(5.0))
                    .child(icon("git-branch", 13.0, theme::text_muted()))
                    .child(self.state.git_branch.clone()),
            )
            .child(format!("{} problems", self.state.diagnostics.len()))
            .child(
                div()
                    .flex_1()
                    .min_w_0()
                    .truncate()
                    .child(self.state.status_message.clone()),
            )
            .child(format!("Ln {}", self.state.cursor_line))
            .child(self.state.language_label())
            .child(
                div()
                    .id("status-inspector")
                    .flex()
                    .items_center()
                    .gap(px(5.0))
                    .h(px(24.0))
                    .px(px(7.0))
                    .rounded(px(6.0))
                    .cursor_pointer()
                    .text_size(px(theme::MICRO))
                    .text_color(theme::text_muted())
                    .hover(|style| style.bg(theme::elevated_alt()))
                    .on_click(cx.listener(|this, _, _, cx| {
                        this.state.show_inspector = !this.state.show_inspector;
                        cx.notify();
                    }))
                    .child(format!("{}% context", self.state.context_pct))
                    .child(icon("info", 13.0, theme::text_muted())),
            )
    }

    fn render_inspector(&self, cx: &mut Context<Self>) -> gpui::Div {
        let state = &self.state;
        let mut panel = div()
            .absolute()
            .right(px(14.0))
            .bottom(px(40.0))
            .w(px(400.0))
            .p(px(18.0))
            .flex()
            .flex_col()
            .gap(px(12.0))
            .rounded(px(14.0))
            .bg(theme::elevated())
            .border_1()
            .border_color(theme::border_strong())
            .shadow(widgets::lifted_shadow())
            .text_size(px(theme::BODY))
            .text_color(theme::text_secondary())
            .child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .child(widgets::section_label("Workspace details"))
                    .child(ui_kit::icon_button("inspector-close", "x", false).on_click(
                        cx.listener(|this, _, _, cx| {
                            this.state.show_inspector = false;
                            cx.notify();
                        }),
                    )),
            );
        for (label, value) in [
            (
                "Router",
                format!(
                    "{} · {}",
                    state.router_endpoint,
                    if state.router_live { "live" } else { "offline" }
                ),
            ),
            ("Workspace lock", state.lock_label().to_string()),
            ("Ticket", state.ticket_label()),
            (
                "Index",
                format!(
                    "{} files · {} symbols · {} blocks",
                    state.file_count(),
                    state.symbol_count(),
                    state.block_count()
                ),
            ),
            (
                "Session",
                format!(
                    "{} nodes · {}ms · ${:.4}",
                    state.session.len(),
                    state.latency_ms,
                    state.spend_micros as f64 / 1_000_000.0
                ),
            ),
            ("Context", state.context_label()),
            (
                "Active file",
                state
                    .active_buffer()
                    .map(|buffer| format!("{} · {} bytes", buffer.rel_path, buffer.content.len()))
                    .unwrap_or_else(|| "No file selected".into()),
            ),
            (
                "Experience",
                format!("{} durable lessons", state.experience.entries().len()),
            ),
        ] {
            panel = panel.child(
                div()
                    .flex()
                    .flex_col()
                    .gap(px(3.0))
                    .child(widgets::section_label(label))
                    .child(value),
            );
        }
        if let Some(error) = &state.error {
            panel = panel.child(div().text_color(theme::warning()).child(error.clone()));
        }
        panel
    }
}

impl Render for Workbench {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl gpui::IntoElement {
        let accent = theme::accent_for(self.state.mode);
        let accent_strong = theme::accent_strong_for(self.state.mode);
        let composer_focused = self.composer_focus.is_focused(window);

        let titlebar = self.render_titlebar(accent, accent_strong, cx);

        let left = self
            .state
            .show_left
            .then(|| crate::left_dock::render(self, accent, cx));
        let center = div()
            .flex_1()
            .min_w_0()
            .min_h_0()
            .flex()
            .flex_col()
            .child(crate::assistant_panel::render(
                self,
                accent,
                accent_strong,
                composer_focused,
                cx,
            ))
            .when(self.state.show_bottom, |this| {
                this.child(crate::bottom_drawer::render(self, accent, cx))
            });
        let changes = self
            .state
            .show_assistant
            .then(|| crate::editor_pane::render(self, accent, accent_strong, cx));
        let body = div()
            .flex_1()
            .min_h_0()
            .flex()
            .when_some(left, |this, left| this.child(left))
            .child(center)
            .when_some(changes, |this, changes| this.child(changes));
        let status = self.render_status_bar(accent, cx);

        div()
            .size_full()
            .flex()
            .flex_col()
            .bg(theme::sunken())
            .text_color(theme::text_primary())
            .track_focus(&self.root_focus)
            .font_family(theme::ui_font())
            .text_size(px(theme::BODY))
            .relative()
            .key_context("Workbench")
            .on_key_down(cx.listener(Self::on_root_key))
            .child(titlebar)
            .child(body)
            .child(status)
            .when(self.state.show_inspector, |this| {
                this.child(self.render_inspector(cx))
            })
            .when(self.state.show_palette, |this| {
                this.child(crate::command_palette::render(
                    self,
                    accent,
                    accent_strong,
                    cx,
                ))
            })
    }
}

// --------------------------------------------------------------------- helpers

fn compact_number(value: usize) -> String {
    if value >= 1_048_576 {
        format!("{:.1}m", value as f64 / 1_048_576.0)
    } else if value >= 1_000 {
        format!("{:.1}k", value as f64 / 1_000.0)
    } else {
        value.to_string()
    }
}

fn scan_project_tree(root: &Path) -> Vec<FileNode> {
    let mut budget = 3_000usize;
    scan_dir(root, 0, &mut budget)
}

fn scan_dir(dir: &Path, depth: usize, budget: &mut usize) -> Vec<FileNode> {
    if depth > 12 || *budget == 0 {
        return Vec::new();
    }
    let Ok(entries) = std::fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut nodes = Vec::new();
    for entry in entries.flatten() {
        if *budget == 0 {
            break;
        }
        let path = entry.path();
        let Ok(file_type) = entry.file_type() else {
            continue;
        };
        if file_type.is_symlink() {
            continue;
        }
        let name = entry.file_name().to_string_lossy().to_string();
        if file_type.is_dir() {
            if matches!(
                name.as_str(),
                ".git"
                    | "target"
                    | "node_modules"
                    | "dist"
                    | "build"
                    | ".venv"
                    | "venv"
                    | "__pycache__"
                    | ".cargo"
                    | "portable_data"
                    | "references"
            ) {
                continue;
            }
            *budget = budget.saturating_sub(1);
            nodes.push(FileNode {
                path: path.clone(),
                name,
                is_dir: true,
                children: scan_dir(&path, depth + 1, budget),
            });
        } else if file_type.is_file() {
            *budget = budget.saturating_sub(1);
            nodes.push(FileNode {
                path,
                name,
                is_dir: false,
                children: Vec::new(),
            });
        }
    }
    nodes.sort_by(|left, right| {
        right
            .is_dir
            .cmp(&left.is_dir)
            .then_with(|| left.name.to_lowercase().cmp(&right.name.to_lowercase()))
    });
    nodes
}

fn collect_visible_rows(
    nodes: &[FileNode],
    depth: usize,
    expanded: &HashSet<PathBuf>,
    rows: &mut Vec<FileRow>,
) {
    for node in nodes {
        let is_expanded = node.is_dir && expanded.contains(&node.path);
        rows.push(FileRow {
            path: node.path.clone(),
            name: node.name.clone(),
            depth,
            is_dir: node.is_dir,
            expanded: is_expanded,
        });
        if is_expanded {
            collect_visible_rows(&node.children, depth + 1, expanded, rows);
        }
    }
}

fn first_file(nodes: &[FileNode]) -> Option<PathBuf> {
    for node in nodes {
        if node.is_dir {
            if let Some(path) = first_file(&node.children) {
                return Some(path);
            }
        } else {
            return Some(node.path.clone());
        }
    }
    None
}

/// Workspace-relative spelling for a desktop buffer/staged
/// path (ADR-214): lexical under the root, or canonical under
/// the canonical root for a symlinked checkout spelling.
/// Anything else is outside and refuses.
fn desktop_workspace_relative(root: &Path, path: &Path) -> Result<PathBuf, String> {
    let candidate = if path.is_absolute() {
        path.to_path_buf()
    } else {
        root.join(path)
    };
    if candidate
        .components()
        .any(|c| matches!(c, std::path::Component::ParentDir))
    {
        return Err(format!(
            "{} is outside the workspace; refusing",
            path.display()
        ));
    }
    if let Ok(relative) = candidate.strip_prefix(root) {
        if !relative.as_os_str().is_empty() {
            return Ok(relative.to_path_buf());
        }
    }
    let canonical_root = root
        .canonicalize()
        .map_err(|e| format!("cannot resolve workspace root {}: {e}", root.display()))?;
    if let Ok(relative) = candidate.strip_prefix(&canonical_root) {
        if !relative.as_os_str().is_empty() {
            return Ok(relative.to_path_buf());
        }
    }
    if let Ok(canonical) = candidate.canonicalize() {
        if let Ok(relative) = canonical.strip_prefix(&canonical_root) {
            if !relative.as_os_str().is_empty() {
                return Ok(relative.to_path_buf());
            }
        }
    }
    Err(format!(
        "{} is outside the workspace; refusing",
        path.display()
    ))
}

/// Confined bounded source read + validated write target for
/// a staged desktop patch/rollback (ADR-214).
fn desktop_confined_target(root: &Path, path: &Path) -> Result<(PathBuf, PathBuf), String> {
    let relative = desktop_workspace_relative(root, path)?;
    // ADR-591: the engine write path refuses a colon
    // stream before any write; the desktop staged
    // write states the same boundary.
    if relative.to_string_lossy().contains(':') {
        return Err(format!(
            "{} is outside the workspace; refusing",
            path.display()
        ));
    }
    let target = va_core::router::workspace_write_target(root, &relative)?;
    Ok((relative, target))
}

fn load_session(root: &Path) -> Session {
    // ADR-212: bounded, symlink-refusing session read.
    va_core::router::read_ai_text(root, "session.jsonl", va_core::router::AI_SESSION_MAX_BYTES)
        .ok()
        .flatten()
        .and_then(|raw| Session::from_jsonl(&raw).ok())
        .unwrap_or_default()
}

fn read_git_branch(root: &Path) -> String {
    // ADR-214: bounded regular-file read. `.git` may
    // legitimately be a worktree file or linked directory, so
    // canonicalize first instead of imposing source
    // confinement; a FIFO/huge HEAD simply yields no branch.
    root.join(".git")
        .join("HEAD")
        .canonicalize()
        .ok()
        .and_then(|head| va_core::router::read_bounded_text(&head, 64 * 1024).ok())
        .and_then(|head| {
            let head = head.trim();
            head.strip_prefix("ref: refs/heads/")
                .map(str::to_string)
                .or_else(|| Some(head.to_string()))
        })
        .unwrap_or_else(|| "main".to_string())
}

fn read_verification_file(root: &Path) -> String {
    va_core::router::read_ai_text(root, "verification.md", va_core::router::AI_STATE_MAX_BYTES)
        .ok()
        .flatten()
        .unwrap_or_default()
}

fn read_git_file(root: &Path, rel: &str) -> Result<String, String> {
    // ADR-216: hardened git, deadline, capped capture (a
    // huge HEAD blob must not slurp whole into the editor).
    let mut command = va_core::git_command(root);
    command.args(["show", &format!("HEAD:{rel}")]);
    let output = va_core::run_bounded(
        &mut command,
        std::time::Duration::from_secs(15),
        16 * 1024 * 1024,
    )
    .map_err(|e| e.to_string())?;
    if output.timed_out || output.truncated {
        return Err("file at HEAD is too large or git timed out".to_string());
    }
    if !output.status.is_some_and(|status| status.success()) {
        return Err("file not present at HEAD".to_string());
    }
    Ok(String::from_utf8_lossy(&output.stdout).into_owned())
}

fn phase_for_action(action: &str) -> StepPhase {
    let lower = action.to_lowercase();
    if lower.contains("patch") {
        StepPhase::Patch
    } else if lower.contains("verify") || lower.contains("check") {
        StepPhase::Verify
    } else if lower.contains("judge") {
        StepPhase::Judge
    } else if lower.contains("think") || lower.contains("plan") || lower.contains("boss") {
        StepPhase::Think
    } else {
        StepPhase::Observe
    }
}

/// Cheap TCP liveness probe of the configured router endpoint, so a router
/// started after the workbench launched is picked up on the next submit.
fn probe_router_alive(endpoint: &str) -> bool {
    use std::net::{TcpStream, ToSocketAddrs};
    endpoint
        .to_socket_addrs()
        .ok()
        .and_then(|mut a| a.next())
        .map(|addr| {
            TcpStream::connect_timeout(&addr, std::time::Duration::from_millis(200)).is_ok()
        })
        .unwrap_or(false)
}

/// Parse a local chat endpoint (`http://host:port` or `host:port`) into a
/// host/port pair. Anything malformed fails closed to `None` so the request
/// stays on the configured router instead of guessing a target.
fn parse_local_target(endpoint: &str) -> Option<(String, u16)> {
    let trimmed = endpoint.trim();
    // ADR-204: userinfo/query/fragment/whitespace shapes refuse
    // instead of landing in the host slot, the port is decimal
    // digits only, and a colon-bearing host must be bracketed
    // IPv6 (a bare `::1:20129` is ambiguous with the port).
    if trimmed
        .chars()
        .any(|c| c.is_whitespace() || c.is_control() || matches!(c, '@' | '?' | '#' | '\\'))
    {
        return None;
    }
    let rest = trimmed
        .strip_prefix("http://")
        .unwrap_or(trimmed)
        .trim_end_matches('/');
    if rest.contains('/') {
        return None;
    }
    let (host, port) = if let Some(inside) = rest.strip_prefix('[') {
        let (inside, after) = inside.split_once(']')?;
        let port = after.strip_prefix(':')?;
        (format!("[{inside}]"), port)
    } else {
        let (host, port) = rest.rsplit_once(':')?;
        if host.contains(':') {
            return None;
        }
        (host.to_string(), port)
    };
    if !va_core::local_node::usable_host(&host) {
        return None;
    }
    if port.is_empty() || !port.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let port: u16 = port.parse().ok()?;
    if port == 0 {
        return None;
    }
    Some((host, port))
}

/// Parse a custom provider base URL into (host, port, path prefix, tls).
/// Delegates to the one va-core parser (ADR-204): the desktop
/// copy had drifted from the model-fetch parser, and both
/// accepted userinfo/query/CRLF shapes the Router URL parser
/// refuses. One parser, one contract, on every surface.
fn parse_direct_target(endpoint: &str) -> Option<(String, u16, String, bool)> {
    va_core::router_client::parse_provider_base_url(endpoint)
}

fn model_choices(root: &Path, current: &str) -> Vec<String> {
    let mut models = vec![
        "auto-combo".to_string(),
        "deepseek-v4.1-flash".to_string(),
        "claude-sonnet".to_string(),
        "gemini-flash".to_string(),
        "qwen-coder".to_string(),
    ];
    for file in ["model_combo.txt", "model_combo.example.txt"] {
        if let Ok(Some(raw)) =
            va_core::router::read_ai_text(root, file, va_core::router::MAX_COMBO_BYTES)
        {
            for line in raw.lines() {
                let line = line.trim();
                if line.is_empty() || line.starts_with('#') || line.contains('=') {
                    continue;
                }
                if line.len() <= 80 && !models.iter().any(|model| model == line) {
                    models.push(line.to_string());
                }
            }
        }
    }
    if !current.trim().is_empty() && !models.iter().any(|model| model == current) {
        models.push(current.to_string());
    }
    models
}

fn git_diff(root: &Path, rel_path: &str, commit: bool) -> Vec<DiffLineView> {
    // ADR-216: hardened git with external-diff/textconv
    // drivers disabled (repo-configured commands), a
    // deadline, and capped capture.
    let mut command = va_core::git_command(root);
    if commit {
        command.args([
            "show",
            "--format=",
            "--no-ext-diff",
            "--no-textconv",
            "--unified=3",
            "HEAD",
            "--",
            rel_path,
        ]);
    } else {
        command.args([
            "diff",
            "--no-ext-diff",
            "--no-textconv",
            "--unified=3",
            "--",
            rel_path,
        ]);
    }
    let Ok(output) = va_core::run_bounded(
        &mut command,
        std::time::Duration::from_secs(15),
        4 * 1024 * 1024,
    ) else {
        return Vec::new();
    };
    if output.timed_out || !output.status.is_some_and(|status| status.success()) {
        return Vec::new();
    }
    parse_diff(&String::from_utf8_lossy(&output.stdout))
}

fn parse_diff(text: &str) -> Vec<DiffLineView> {
    let mut lines = Vec::new();
    for line in text.lines() {
        if line.starts_with("diff --git")
            || line.starts_with("index ")
            || line.starts_with("--- ")
            || line.starts_with("+++ ")
            || line.starts_with("@@")
            || line.starts_with("\\ No newline")
            || line.starts_with("commit ")
            || line.starts_with("Author:")
            || line.starts_with("Date:")
        {
            continue;
        }
        let parsed = if let Some(rest) = line.strip_prefix('+') {
            Some(DiffLineView {
                marker: '+',
                text: rest.to_string(),
            })
        } else if let Some(rest) = line.strip_prefix('-') {
            Some(DiffLineView {
                marker: '-',
                text: rest.to_string(),
            })
        } else {
            line.strip_prefix(' ').map(|rest| DiffLineView {
                marker: ' ',
                text: rest.to_string(),
            })
        };
        if let Some(parsed) = parsed {
            lines.push(parsed);
            if lines.len() >= 260 {
                break;
            }
        }
    }
    lines
}

// ----------------------------------------------------------------------- tests

#[cfg(test)]
mod tests {
    use std::fs;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::*;
    use crate::theme;
    use va_core::router_client::WireFormat;
    use va_harness::patcher::hash_file;

    static COUNTER: AtomicUsize = AtomicUsize::new(0);

    fn temp_workspace(name: &str) -> PathBuf {
        let counter = COUNTER.fetch_add(1, Ordering::SeqCst);
        let dir = std::env::temp_dir().join(format!(
            "va-desktop-test-{}-{name}-{counter}",
            std::process::id()
        ));
        fs::create_dir_all(dir.join(".ai")).expect("create .ai");
        fs::create_dir_all(dir.join("src")).expect("create src");
        fs::write(dir.join("README.md"), "# Demo\n\nRead me.\n").expect("write README");
        fs::write(
            dir.join("src/lib.rs"),
            "pub fn alpha() {\n    let x = 1;\n}\n\npub fn beta() {\n    let y = 2;\n}\n",
        )
        .expect("write source");
        dir
    }

    fn state_for(dir: &Path) -> WorkbenchState {
        let mut state = WorkbenchState::new(
            Workspace::load(dir),
            None,
            ExecutionMode::Code,
            LanguageLens::Auto,
            "auto-combo".to_string(),
        );
        state.router_endpoint = "127.0.0.1:1".to_string();
        state.router_live = false;
        state
    }

    #[test]
    fn local_endpoints_parse_and_fail_closed() {
        assert_eq!(
            parse_local_target("http://127.0.0.1:20129"),
            Some(("127.0.0.1".to_string(), 20129))
        );
        assert_eq!(
            parse_local_target("192.168.1.40:20129/"),
            Some(("192.168.1.40".to_string(), 20129))
        );
        assert_eq!(parse_local_target("garbage"), None);
        assert_eq!(parse_local_target("http://host:0"), None);
        assert_eq!(parse_local_target("http://host:99999"), None);
        assert_eq!(parse_local_target("http://:20129"), None);
        assert_eq!(parse_local_target("http://host/path:20129"), None);
        // ADR-204: userinfo/query/CRLF and bare IPv6 refuse;
        // bracketed IPv6 parses.
        assert_eq!(parse_local_target("http://user@host:20129"), None);
        assert_eq!(parse_local_target("http://host:20129?x=1"), None);
        assert_eq!(parse_local_target("::1:20129"), None);
        assert_eq!(parse_local_target("http://host:+20129"), None);
        assert_eq!(
            parse_local_target("http://[::1]:20129"),
            Some(("[::1]".to_string(), 20129))
        );
    }

    #[test]
    fn direct_targets_parse_and_fail_closed() {
        assert_eq!(
            parse_direct_target("http://localhost:1234/v1"),
            Some(("localhost".to_string(), 1234, "/v1".to_string(), false))
        );
        assert_eq!(
            parse_direct_target("http://127.0.0.1:20128/v1"),
            Some(("127.0.0.1".to_string(), 20128, "/v1".to_string(), false))
        );
        assert_eq!(
            parse_direct_target("http://example.com"),
            Some(("example.com".to_string(), 80, String::new(), false))
        );
        assert_eq!(
            parse_direct_target("http://localhost:11434/v1/"),
            Some(("localhost".to_string(), 11434, "/v1".to_string(), false))
        );
        // https parses with the TLS flag and the 443 default port; the
        // planner decides per platform whether it can serve it.
        assert_eq!(
            parse_direct_target("https://api.openai.com/v1"),
            Some(("api.openai.com".to_string(), 443, "/v1".to_string(), true))
        );
        assert_eq!(
            parse_direct_target("https://api.anthropic.com:8443/v1/"),
            Some((
                "api.anthropic.com".to_string(),
                8443,
                "/v1".to_string(),
                true
            ))
        );
        assert_eq!(parse_direct_target("http://host:0/v1"), None);
        assert_eq!(parse_direct_target("https://host:0/v1"), None);
        assert_eq!(parse_direct_target("http://:1234/v1"), None);
        assert_eq!(parse_direct_target("ftp://example.com/v1"), None);
        assert_eq!(parse_direct_target("garbage"), None);
    }

    #[test]
    fn direct_endpoint_routes_the_planner_to_the_provider_with_its_key() {
        let dir = temp_workspace("direct-route");
        let mut state = state_for(&dir);
        state.router_endpoint = "127.0.0.1:1".to_string(); // provably offline
        state.router_live = false;
        state.set_model("deepseek-chat".to_string());
        state.direct_endpoint = Some("http://localhost:9999/v1".to_string());
        state.direct_api_key = Some("sk-test".to_string());

        let config = state.planner_config("hello");
        assert_eq!(config.router_host, "localhost");
        assert_eq!(config.router_port, 9999);
        assert_eq!(config.router_path, "/v1/chat/completions");
        assert!(
            !config.offline_mock,
            "an http provider target is a live run"
        );
        assert_eq!(config.model.as_deref(), Some("deepseek-chat"));
        assert_eq!(config.auth.bearer.as_deref(), Some("sk-test"));

        // An https provider rides the WinHTTP TLS transport: live on
        // Windows builds, fail-closed to the mock on builds without it —
        // never downgraded to plain HTTP and never sent to the router.
        state.direct_endpoint = Some("https://api.example.com/v1".to_string());
        let config = state.planner_config("hello");
        #[cfg(windows)]
        {
            assert!(!config.offline_mock, "https is live via WinHTTP");
            assert_eq!(config.router_host, "api.example.com");
            assert_eq!(config.router_port, 443);
            assert_eq!(config.router_path, "/v1/chat/completions");
            assert!(config.tls);
            assert_eq!(config.wire_format, WireFormat::OpenAi);
            assert_eq!(config.auth.bearer.as_deref(), Some("sk-test"));
        }
        #[cfg(not(windows))]
        assert!(config.offline_mock, "https fails closed without WinHTTP");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn anthropic_direct_endpoint_uses_the_messages_route_and_key_slot() {
        let dir = temp_workspace("anthropic-route");
        let mut state = state_for(&dir);
        state.router_endpoint = "127.0.0.1:1".to_string(); // provably offline
        state.router_live = false;
        state.set_model("claude-sonnet-4-5".to_string());
        // http keeps the routing assertions platform-independent; the
        // https variant only adds the tls flag (covered above).
        state.direct_endpoint = Some("http://localhost:9999/v1".to_string());
        state.direct_api_key = Some("sk-ant-test".to_string());
        state.direct_wire = Some(WireFormat::Anthropic);

        let config = state.planner_config("hello");
        assert_eq!(config.router_path, "/v1/messages");
        assert!(!config.offline_mock);
        assert!(!config.tls);
        assert_eq!(config.wire_format, WireFormat::Anthropic);
        // The key rides the api_key slot (sent as x-api-key), never Bearer.
        assert_eq!(config.auth.api_key.as_deref(), Some("sk-ant-test"));
        assert_eq!(config.auth.bearer, None);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn local_endpoint_routes_the_planner_directly_to_vibe_local() {
        let dir = temp_workspace("local-route");
        let mut state = state_for(&dir);
        state.router_endpoint = "127.0.0.1:1".to_string(); // provably offline
        state.router_live = false;
        state.set_model("qwen3-8b".to_string());
        state.local_endpoint = Some("http://127.0.0.1:20129".to_string());

        let config = state.planner_config("hello");
        assert_eq!(config.router_host, "127.0.0.1");
        assert_eq!(config.router_port, 20129);
        assert_eq!(config.router_path, "/v1/chat/completions");
        assert!(!config.offline_mock, "a reachable local node is a live run");
        assert_eq!(config.model.as_deref(), Some("qwen3-8b"));

        state.local_endpoint = Some("http://192.168.1.40:20129".to_string());
        let lan = state.planner_config("hello");
        assert_eq!(lan.router_host, "192.168.1.40");
        assert_eq!(lan.router_port, 20129);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn without_a_local_endpoint_the_router_config_is_untouched() {
        let dir = temp_workspace("router-route");
        let mut state = state_for(&dir);
        state.router_endpoint = "127.0.0.1:1".to_string();
        state.router_live = false;
        state.local_endpoint = None;
        let config = state.planner_config("hello");
        assert_eq!(config.router_port, 20128);
        assert!(
            config.offline_mock,
            "offline router without local falls back"
        );

        state.local_endpoint = Some("not an endpoint".to_string());
        let config = state.planner_config("hello");
        assert_eq!(config.router_port, 20128);
        assert!(config.offline_mock, "malformed endpoints fail closed");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn router_liveness_is_reprobed_at_submit_time() {
        let dir = temp_workspace("reprobe");
        let mut state = state_for(&dir);
        state.router_live = false;
        state.local_endpoint = Some("http://127.0.0.1:20129".to_string());

        // A router that came up after launch must win over the local override.
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        state.router_endpoint = listener.local_addr().unwrap().to_string();
        let config = state.planner_config("hello");
        assert!(state.router_live, "the live router must be detected");
        assert!(!config.offline_mock);
        assert_eq!(config.router_port, 20128, "cloud path stays on the router");
        drop(listener);

        // Once it goes away, the local endpoint takes over again.
        state.router_endpoint = "127.0.0.1:1".to_string();
        let config = state.planner_config("hello");
        assert!(!state.router_live);
        assert_eq!(config.router_port, 20129);
        assert!(!config.offline_mock);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn opens_files_and_computes_live_block_hashes() {
        let dir = temp_workspace("hashes");
        let mut state = state_for(&dir);

        state
            .open_file(Path::new("src/lib.rs"))
            .expect("open source file");
        assert_eq!(state.active_rel_path().as_deref(), Some("src/lib.rs"));

        let blocks = state.active_buffer().expect("buffer").blocks.clone();
        assert!(!blocks.is_empty(), "segment_blocks must produce anchors");
        let hash = blocks[0].hash;
        assert_eq!(widgets::hash8(hash).len(), 8);
        assert_ne!(hash, 0);

        state.select_block(0);
        assert_eq!(state.current_block_hash(), Some(hash));
        assert!(state.active_symbol_name().is_some());
        assert_eq!(
            state.breadcrumb().2,
            Some(widgets::hash8(hash)),
            "breadcrumb carries the selected block hash"
        );

        drop(state);
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn cycles_modes_and_enforces_chat_read_only() {
        let dir = temp_workspace("modes");
        let mut state = state_for(&dir);
        assert_eq!(state.mode, ExecutionMode::Code);

        state.cycle_mode();
        assert_eq!(state.mode, ExecutionMode::Web);
        assert_eq!(theme::accent_hex(state.mode), "#0F6E7D");

        state.cycle_mode();
        assert_eq!(state.mode, ExecutionMode::Chat);
        assert_eq!(theme::accent_hex(state.mode), "#5B4DBF");
        assert!(!state.mode.allows_writes());

        state.prompt_input = "Review the block".to_string();
        assert_eq!(state.submit_prompt(), SubmitOutcome::ReadOnly);
        assert!(matches!(
            state.thread.last(),
            Some(ThreadItem::Assistant {
                read_only: true,
                ..
            })
        ));

        state.cycle_mode();
        assert_eq!(state.mode, ExecutionMode::Debug);
        assert_eq!(theme::accent_hex(state.mode), "#A33B2E");
        state.cycle_mode();
        assert_eq!(state.mode, ExecutionMode::Code);
        assert_eq!(theme::accent_hex(state.mode), "#7A5F00");

        drop(state);
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn desktop_live_run_refuses_invalid_role_map_before_spend() {
        // ADR-620: the desktop engine used to ignore the role
        // map entirely; an invalid map now refuses in-thread
        // instead of running unrestricted.
        let dir = temp_workspace("tool-policy");
        fs::write(dir.join(".ai/agent_roles.json"), "not json").unwrap();
        let mut state = state_for(&dir);
        state.prompt_input = "change it".to_string();
        assert_eq!(state.submit_prompt(), SubmitOutcome::Queued);
        assert!(
            state.status_message.contains("invalid role map"),
            "{}",
            state.status_message
        );
        assert!(matches!(
            state.thread.last(),
            Some(ThreadItem::System { text }) if text.contains("nothing ran")
        ));
        drop(state);
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn cycles_language_and_model_lenses() {
        let dir = temp_workspace("lenses");
        let mut state = state_for(&dir);

        state.cycle_language();
        assert_eq!(state.language, LanguageLens::Rust);
        assert_eq!(state.language_label(), "Rust");

        state.cycle_language();
        assert_eq!(state.language, LanguageLens::C);
        state.set_language(LanguageLens::Auto);
        assert_eq!(state.language, LanguageLens::Auto);
        assert_eq!(state.language_label(), "Rust (Auto)");

        let first_model = state.model.clone();
        state.cycle_model();
        assert_ne!(state.model, first_model);
        assert!(state.context_window > 0);

        state.set_model("claude-sonnet".to_string());
        assert_eq!(state.model_label(), "claude-sonnet");
        assert!(state.models.iter().any(|model| model == "claude-sonnet"));

        drop(state);
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn toggles_docks_and_executes_palette_commands() {
        let dir = temp_workspace("docks");
        let mut state = state_for(&dir);

        assert!(state.show_left);
        state.toggle_left();
        assert!(!state.show_left);
        state.toggle_bottom();
        assert!(state.show_bottom);
        state.toggle_assistant();
        assert!(!state.show_assistant);

        state.show_palette = true;
        state.execute_palette(PaletteCommand::ToggleLeft);
        assert!(state.show_left);
        assert!(!state.show_palette);

        state.execute_palette(PaletteCommand::Mode(ExecutionMode::Debug));
        assert_eq!(state.mode, ExecutionMode::Debug);
        state.execute_palette(PaletteCommand::Language(LanguageLens::Python));
        assert_eq!(state.language, LanguageLens::Python);

        state.execute_palette(PaletteCommand::ToggleBottom);
        assert!(!state.show_bottom);
        state.set_bottom_tab(BottomTab::Harness);
        assert_eq!(state.bottom_tab, BottomTab::Harness);

        drop(state);
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn composer_buffer_accepts_text_backspace_and_submit() {
        let dir = temp_workspace("composer");
        let mut state = state_for(&dir);

        state.push_str("hello");
        state.backspace();
        state.push_char('!');
        assert_eq!(state.prompt_input, "hell!");

        assert_eq!(state.submit_prompt(), SubmitOutcome::Queued);
        assert!(state.prompt_input.is_empty());
        assert!(matches!(
            state.thread.last(),
            Some(ThreadItem::Assistant {
                read_only: false,
                ..
            })
        ));
        assert!(state
            .thread
            .iter()
            .any(|item| matches!(item, ThreadItem::User { text } if text == "hell!")));
        assert_eq!(state.submit_prompt(), SubmitOutcome::Empty);

        drop(state);
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn context_compaction_and_harness_reset_are_safe() {
        let dir = temp_workspace("context");
        let mut state = state_for(&dir);

        state.compact_context();
        assert!(state.context_pct <= 100);
        state.reset_harness();
        assert!(state.harness.is_pristine());
        state.run_tournament();
        assert_eq!(state.tournament_runs, 1);

        drop(state);
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn chat_stream_polls_to_a_stated_delivery() {
        // ADR-116: the background chat stream lands through
        // the poll with its delivery stated; with the Router
        // dead the offline mock answers synchronously and
        // says so instead of faking streamed tokens.
        let dir = temp_workspace("chat-stream");
        let mut state = state_for(&dir);
        state.set_mode(ExecutionMode::Chat);
        assert!(state.start_chat_stream("describe the workspace"));
        assert!(
            !state.start_chat_stream("second while busy"),
            "one streamed reply at a time"
        );
        let mut finished = None;
        for _ in 0..200 {
            if let Some(done) = state.poll_chat_stream() {
                finished = Some(done);
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        let finished = finished.expect("stream finishes");
        assert!(!finished.system, "{}", finished.text);
        assert!(finished.text.contains("Offline mock"), "{}", finished.text);
        assert!(
            finished
                .delivery
                .as_deref()
                .unwrap_or("")
                .contains("synchronous fallback"),
            "{:?}",
            finished.delivery
        );
        assert!(!state.chat_stream_active());
        drop(state);
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn context_chips_remove_independently_and_pin_survives_tab_switch() {
        let dir = temp_workspace("context-chips");
        let mut state = state_for(&dir);
        state.open_file(Path::new("src/lib.rs")).unwrap();
        state.select_block(0);
        let pinned = state.pinned_block.clone().unwrap();
        state.open_file(Path::new("README.md")).unwrap();
        assert_eq!(state.pinned_block.as_ref(), Some(&pinned));
        assert!(state.context_reference().contains("src/lib.rs"));
        state.context_file = false;
        assert!(!state.context_reference().contains("README.md"));
        state.pinned_block = None;
        assert_eq!(state.context_reference(), "workspace");
        state.context_file = true;
        assert_eq!(state.context_reference(), "README.md");
        drop(state);
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn palette_finds_closed_files_symbols_and_scoped_models() {
        let dir = temp_workspace("palette-search");
        let mut state = state_for(&dir);
        state.palette_query = "src lib.rs".into();
        let results = crate::command_palette::items(&state);
        let file = results
            .iter()
            .find(|item| matches!(item.action, PaletteAction::File(_)))
            .unwrap();
        state.apply_palette_action(file.action.clone());
        assert_eq!(state.active_rel_path().as_deref(), Some("src/lib.rs"));
        state.palette_query = "beta".into();
        let results = crate::command_palette::items(&state);
        let symbol = results
            .iter()
            .find(|item| matches!(item.action, PaletteAction::Symbol(_, _)))
            .unwrap();
        state.apply_palette_action(symbol.action.clone());
        assert!(state.current_block_hash().is_some());
        state.palette_scope = PaletteScope::Model;
        state.palette_query = "claude".into();
        let results = crate::command_palette::items(&state);
        assert!(!results.is_empty());
        assert!(results
            .iter()
            .all(|item| matches!(item.action, PaletteAction::Model(_))));
        state.apply_palette_action(results[0].action.clone());
        assert!(state.model.contains("claude"));
        assert!(!state.show_palette);
        state.palette_query = "no-such-match-zzzz".into();
        assert!(crate::command_palette::items(&state).is_empty());
        drop(state);
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn real_file_loading_computes_fnv1a_block_hashes() {
        let dir = temp_workspace("hashes");
        let mut state = state_for(&dir);
        state.open_file(&dir.join("src/lib.rs")).unwrap();
        let buffer = state.active_buffer().unwrap();
        assert!(!buffer.blocks.is_empty());
        let expected = segment_blocks(&buffer.content);
        assert_eq!(buffer.blocks.len(), expected.len());
        assert_eq!(buffer.blocks[0].hash, expected[0].hash);
        assert!(state.current_block_hash().is_some());
        drop(state);
        let _ = fs::remove_dir_all(dir);
    }

    #[cfg(unix)]
    #[test]
    fn staged_patch_through_escaping_symlink_refuses() {
        // ADR-214: desktop staged writes use the confined
        // target; an escaping parent patches nothing outside.
        let dir = temp_workspace("staged-escape");
        let outside = std::env::temp_dir().join(format!(
            "va-desktop-outside-{}-{}",
            std::process::id(),
            COUNTER.fetch_add(1, Ordering::SeqCst)
        ));
        fs::create_dir_all(&outside).unwrap();
        let victim = "pub fn victim() {\n    let x = 1;\n}\n";
        fs::write(outside.join("victim.rs"), victim).unwrap();
        std::os::unix::fs::symlink(&outside, dir.join("escape")).unwrap();
        let mut state = state_for(&dir);
        let hash = segment_blocks(victim)[0].hash;
        state.pending_patch = Some((
            dir.join("escape/victim.rs"),
            PatchOp::new(hash, "pub fn victim() {\n    let x = 2;\n}"),
        ));
        assert!(state.apply_staged_patch().is_err());
        assert_eq!(
            fs::read_to_string(outside.join("victim.rs")).unwrap(),
            victim
        );
        drop(state);
        let _ = fs::remove_dir_all(dir);
        let _ = fs::remove_dir_all(outside);
    }

    #[test]
    fn duplicate_anchor_is_rejected_before_staging() {
        let dir = temp_workspace("dup");
        let dup = "pub fn dup() {\n    let z = 1;\n}\npub fn dup() {\n    let z = 1;\n}\n";
        fs::write(dir.join("src/dup.rs"), dup).unwrap();
        let mut state = state_for(&dir);
        let blocks = segment_blocks(dup);
        let hash = blocks[0].hash;
        state.pending_patch = Some((
            dir.join("src/dup.rs"),
            PatchOp::new(hash, "pub fn dup() {}"),
        ));
        let result = state.apply_staged_patch();
        assert!(result.is_err(), "repeated anchor must be rejected");
        assert_eq!(fs::read_to_string(dir.join("src/dup.rs")).unwrap(), dup);
        drop(state);
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn staged_patch_accept_writes_atomically_and_advances_dag() {
        let dir = temp_workspace("accept");
        let mut state = state_for(&dir);
        let path = dir.join("src/lib.rs");
        let source = fs::read_to_string(&path).unwrap();
        let hash = segment_blocks(&source)[0].hash;
        state.pending_patch = Some((
            path.clone(),
            PatchOp::new(hash, "pub fn alpha() {\n    let x = 42;\n}")
                .with_expected_file_hash(hash_file(&source)),
        ));
        state.accept_patch();
        let after = fs::read_to_string(&path).unwrap();
        assert!(after.contains("let x = 42;"));
        assert!(state.pending_patch.is_none());
        assert!(state
            .session
            .nodes()
            .any(|n| matches!(n.kind, NodeKind::Patch { .. })));
        drop(state);
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn live_prompt_records_trajectory_and_chat_is_read_only() {
        let dir = temp_workspace("live");
        let mut state = state_for(&dir);
        let before = state.session.len();
        state.execute_live("describe the workspace");
        assert!(state.session.len() > before);
        assert!(state
            .thread
            .iter()
            .any(|i| matches!(i, ThreadItem::User { .. })));

        state.set_mode(ExecutionMode::Chat);
        let patches_before = state
            .session
            .nodes()
            .filter(|n| matches!(n.kind, NodeKind::Patch { .. }))
            .count();
        let outcome = state.execute_live("how is state persisted?");
        assert_eq!(outcome, SubmitOutcome::ReadOnly);
        let patches_after = state
            .session
            .nodes()
            .filter(|n| matches!(n.kind, NodeKind::Patch { .. }))
            .count();
        assert_eq!(patches_before, patches_after, "Chat must not add patches");
        drop(state);
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn mode_and_language_switching_update_lens_and_verification() {
        let dir = temp_workspace("lens");
        let mut state = state_for(&dir);
        state.set_mode(ExecutionMode::Web);
        assert_eq!(state.mode, ExecutionMode::Web);
        state.set_language(LanguageLens::Python);
        assert_eq!(state.resolved_language(), LanguageLens::Python);
        assert!(state
            .resolved_language()
            .verification_command(&dir)
            .contains("python"));
        state.set_language(LanguageLens::Rust);
        assert!(state
            .resolved_language()
            .verification_command(&dir)
            .contains("cargo"));
        drop(state);
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn rollback_clears_pending_patch_and_moves_head() {
        let dir = temp_workspace("rollback");
        let mut state = state_for(&dir);
        let path = dir.join("src/lib.rs");
        let source = fs::read_to_string(&path).unwrap();
        let hash = segment_blocks(&source)[0].hash;
        state.pending_patch = Some((path.clone(), PatchOp::new(hash, "pub fn alpha() {}")));
        state.accept_patch();
        state.rollback();
        assert!(state.pending_patch.is_none());
        assert!(state.patch_preview.is_none());
        drop(state);
        let _ = fs::remove_dir_all(dir);
    }

    /// Two fixture roots with distinguishable `.ai/` state, for the
    /// retarget tests: distinct sources, verification notes, model
    /// combos, and one recorded session prompt each.
    fn retarget_fixture(name: &str, marker: &str) -> PathBuf {
        let dir = temp_workspace(name);
        fs::write(
            dir.join("src").join(format!("{marker}.rs")),
            format!("pub fn {marker}() {{\n    1\n}}\n"),
        )
        .expect("write marker source");
        fs::write(
            dir.join(".ai").join("verification.md"),
            format!("verification for {marker}\n"),
        )
        .expect("write verification");
        fs::write(
            dir.join(".ai").join("model_combo.txt"),
            format!("combo-{marker}-model\n"),
        )
        .expect("write model combo");
        let mut state = state_for(&dir);
        state.push_session(NodeKind::Prompt {
            role: "user".to_string(),
            text: format!("prompt for {marker}"),
        });
        state.persist_session();
        drop(state);
        dir
    }

    fn session_prompt_texts(state: &WorkbenchState) -> Vec<String> {
        state
            .session
            .nodes()
            .filter_map(|node| match &node.kind {
                NodeKind::Prompt { text, .. } => Some(text.clone()),
                _ => None,
            })
            .collect()
    }

    #[test]
    fn retarget_swaps_repo_map_and_ai_state_between_roots() {
        let dir_a = retarget_fixture("retarget-a", "alpha");
        let dir_b = retarget_fixture("retarget-b", "beta");
        let mut state = state_for(&dir_a);
        assert_eq!(state.root, dir_a);
        assert_eq!(state.repo_map.root, dir_a);
        assert!(state
            .repo_map
            .files
            .contains_key(&PathBuf::from("src/alpha.rs")));
        assert!(state.verify_output.contains("verification for alpha"));
        assert!(state
            .models
            .iter()
            .any(|model| model == "combo-alpha-model"));
        assert_eq!(session_prompt_texts(&state), vec!["prompt for alpha"]);

        assert!(state.retarget(&dir_b));
        assert_eq!(state.root, dir_b);
        assert_eq!(state.repo_map.root, dir_b);
        assert!(state
            .repo_map
            .files
            .contains_key(&PathBuf::from("src/beta.rs")));
        assert!(!state
            .repo_map
            .files
            .contains_key(&PathBuf::from("src/alpha.rs")));
        assert!(state.verify_output.contains("verification for beta"));
        assert!(state.models.iter().any(|model| model == "combo-beta-model"));
        assert_eq!(session_prompt_texts(&state), vec!["prompt for beta"]);
        // The thread is rebuilt from the new root, not carried over.
        assert!(!state.thread.is_empty());
        assert_eq!(state.dag.len(), state.session.len());

        // And back again: the swap is symmetric, nothing is lost.
        assert!(state.retarget(&dir_a));
        assert_eq!(state.root, dir_a);
        assert_eq!(session_prompt_texts(&state), vec!["prompt for alpha"]);
        assert!(state.verify_output.contains("verification for alpha"));

        drop(state);
        let _ = fs::remove_dir_all(dir_a);
        let _ = fs::remove_dir_all(dir_b);
    }

    #[test]
    fn retarget_preserves_mode_language_and_model() {
        let dir_a = retarget_fixture("retarget-choices-a", "alpha");
        let dir_b = retarget_fixture("retarget-choices-b", "beta");
        let mut state = state_for(&dir_a);
        state.set_mode(ExecutionMode::Debug);
        state.set_model("claude-sonnet".to_string());
        assert!(state.retarget(&dir_b));
        assert_eq!(state.mode, ExecutionMode::Debug);
        assert_eq!(state.language, LanguageLens::Auto);
        assert_eq!(state.model, "claude-sonnet");
        drop(state);
        let _ = fs::remove_dir_all(dir_a);
        let _ = fs::remove_dir_all(dir_b);
    }

    #[test]
    fn retarget_to_a_missing_folder_fails_closed() {
        let dir = retarget_fixture("retarget-missing", "alpha");
        let mut state = state_for(&dir);
        let gone = dir.join("gone");
        assert!(!state.retarget(&gone));
        assert_eq!(state.root, dir);
        assert_eq!(state.repo_map.root, dir);
        assert_eq!(session_prompt_texts(&state), vec!["prompt for alpha"]);
        drop(state);
        let _ = fs::remove_dir_all(dir);
    }
}
