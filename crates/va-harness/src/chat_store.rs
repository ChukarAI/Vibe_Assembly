//! Persisted chat conversations (ADR-112, Wave 26): the chat
//! mode's conversation list, stored as append-only JSONL next
//! to the agent runs.
//!
//! One conversation owns one file, `.ai/chats/<id>.jsonl`:
//! the first line is the header
//! (`{"type":"conversation","id":...,"title":...}`) and every
//! following line is one message
//! (`{"type":"message","role":"user","text":...}`). Appending
//! a message appends one line; nothing is ever rewritten, so
//! a crash mid-write can lose at most the last line, and a
//! corrupt line fails closed with its file and line number
//! instead of silently dropping history. The line shapes are
//! closed (ADR-398): a stated field no reader binds refuses
//! naming the field, in the header, message, and call record.
//!
//! Why not the session DAG? The DAG is the agent trajectory
//! (prompts, patches, verifications, compaction, rollback);
//! a conversation is a titled, listable thread whose replies
//! carry per-call observability (model, latency, prompt
//! bytes). Reusing the DAG would force chat turns to pretend
//! to be trajectory nodes and still need a side index for
//! titles and call records. The two stores coexist: chat
//! sends still record session nodes exactly as before, and
//! this store owns the conversation list. Legacy archive
//! chats derived from the DAG keep working until the first
//! persisted conversation exists.
//!
//! The per-reply call record deliberately carries the same
//! fields as the ADR-111 `ModelCall` run event, and converts
//! to and from it, so chat observability and run
//! observability state the same facts in the same shape.

use std::io::Write as _;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::agent_events::AgentEventKind;
use crate::agent_runs::now_ms;
use crate::envelope::has_duplicate_keys;
use crate::session::fnv1a64;

/// Directory (inside `.ai/`) holding conversation files, next
/// to `agent_runs/`.
pub const CHATS_DIR: &str = "chats";

/// Default byte bound for a chat-to-task handoff summary.
/// Bounded so the prefilled composer task stays a task, not a
/// transcript dump; the Boss prompt diet (ADR-107) applies on
/// top of this at run time.
pub const HANDOFF_MAX_BYTES: usize = 6_000;

/// Bounds for a conversation file (ADR-210): a stranger
/// checkout can seed `.ai/chats/` before first run, and list /
/// load / sync-export read every file there. Without caps one
/// crafted file (or a FIFO, or a symlink to a huge outside
/// file) hangs or OOMs first touch and rides into prompts and
/// sync bundles. The caps are generous for real threads: a
/// 16 MiB transcript, 1 MiB for one message, 1,000 threads.
pub const CONVERSATION_MAX_BYTES: u64 = 16 * 1024 * 1024;
pub const CONVERSATION_MESSAGE_MAX_BYTES: usize = 1024 * 1024;
pub const CONVERSATION_MAX_FILES: usize = 1_000;
pub const CONVERSATION_TITLE_MAX_CHARS: usize = 512;
pub const CONVERSATION_WORKSPACE_ID_MAX_CHARS: usize = 128;

/// Who wrote one message.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ChatRole {
    User,
    Assistant,
    /// A system notice shown in the thread (for example a
    /// failed read-only query). Persisted so a reopened
    /// conversation shows the failure, not a silent gap.
    System,
}

impl ChatRole {
    pub fn as_str(self) -> &'static str {
        match self {
            ChatRole::User => "user",
            ChatRole::Assistant => "assistant",
            ChatRole::System => "system",
        }
    }
}

/// Observability for one model call behind a reply: the same
/// fields as the ADR-111 `ModelCall` event. `None` on a
/// message means no wire call produced it (offline mock, a
/// legacy archive turn, a system notice) — unknown, never a
/// fabricated zero.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChatCall {
    /// Per-wire-attempt identity (ADR-624). Absent in
    /// records written before it existed: unknown, never
    /// fabricated.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub call_id: Option<String>,
    pub role: String,
    pub model: String,
    pub system_bytes: u64,
    pub user_bytes: u64,
    pub completion_bytes: u64,
    pub latency_ms: u64,
    pub succeeded: bool,
}

impl ChatCall {
    /// Total prompt bytes the call carried (system + user).
    pub fn prompt_bytes(&self) -> u64 {
        self.system_bytes.saturating_add(self.user_bytes)
    }

    /// The ADR-111 event this record mirrors.
    pub fn to_event_kind(&self) -> AgentEventKind {
        AgentEventKind::ModelCall {
            call_id: self.call_id.clone(),
            role: self.role.clone(),
            model: self.model.clone(),
            system_bytes: self.system_bytes,
            user_bytes: self.user_bytes,
            completion_bytes: self.completion_bytes,
            latency_ms: self.latency_ms,
            succeeded: self.succeeded,
        }
    }

    /// Read a call record back out of an ADR-111 event; any
    /// other event kind is `None`.
    pub fn from_event_kind(kind: &AgentEventKind) -> Option<ChatCall> {
        match kind {
            AgentEventKind::ModelCall {
                call_id,
                role,
                model,
                system_bytes,
                user_bytes,
                completion_bytes,
                latency_ms,
                succeeded,
            } => Some(ChatCall {
                call_id: call_id.clone(),
                role: role.clone(),
                model: model.clone(),
                system_bytes: *system_bytes,
                user_bytes: *user_bytes,
                completion_bytes: *completion_bytes,
                latency_ms: *latency_ms,
                succeeded: *succeeded,
            }),
            _ => None,
        }
    }

    /// One-line reply caption: model, measured latency, prompt
    /// bytes. Deterministic formatting so desktop, CLI, and
    /// tests state the same numbers the same way.
    pub fn label(&self) -> String {
        format!(
            "{} · {} · prompt {}",
            self.model,
            format_latency(self.latency_ms),
            format_bytes(self.prompt_bytes())
        )
    }
}

/// `850 ms`, `1.2 s`, `64 s` — measured latency, never
/// rounded into a claim it did not make.
pub fn format_latency(latency_ms: u64) -> String {
    if latency_ms < 1_000 {
        format!("{latency_ms} ms")
    } else if latency_ms < 10_000 {
        format!("{:.1} s", latency_ms as f64 / 1_000.0)
    } else {
        format!("{} s", latency_ms / 1_000)
    }
}

/// `512 B`, `3.4 KB`, `1.2 MB` (binary units, one decimal).
pub fn format_bytes(bytes: u64) -> String {
    const KB: f64 = 1024.0;
    const MB: f64 = KB * 1024.0;
    let value = bytes as f64;
    if value >= MB {
        format!("{:.1} MB", value / MB)
    } else if value >= KB {
        format!("{:.1} KB", value / KB)
    } else {
        format!("{bytes} B")
    }
}

/// One message in a conversation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: ChatRole,
    pub text: String,
    /// Wall-clock milliseconds when the message was recorded.
    /// Zero for legacy archive turns seeded without a clock.
    #[serde(default)]
    pub at_ms: u64,
    /// The model call behind an assistant reply, when one was
    /// measured. Omitted from the file when unknown.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub call: Option<ChatCall>,
}

impl ChatMessage {
    pub fn new(role: ChatRole, text: impl Into<String>) -> Self {
        Self {
            role,
            text: text.into(),
            at_ms: now_ms(),
            call: None,
        }
    }

    pub fn with_call(mut self, call: Option<ChatCall>) -> Self {
        self.call = call;
        self
    }
}

/// One persisted conversation: header plus its messages in
/// append order.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Conversation {
    pub id: String,
    pub title: String,
    pub created_ms: u64,
    /// Desktop workspace this conversation belongs to, when it
    /// was started inside one; `None` is a quick task. The CLI
    /// ignores it; the desktop rail groups by it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub workspace_id: Option<String>,
    #[serde(skip)]
    pub messages: Vec<ChatMessage>,
}

impl Conversation {
    pub fn new(id: String, title: String, workspace_id: Option<String>) -> Self {
        Self {
            id,
            title,
            created_ms: now_ms(),
            workspace_id,
            messages: Vec::new(),
        }
    }

    /// Last activity: the newest message time, else creation.
    pub fn updated_ms(&self) -> u64 {
        self.messages
            .iter()
            .map(|message| message.at_ms)
            .max()
            .unwrap_or(self.created_ms)
            .max(self.created_ms)
    }

    pub fn user_turns(&self) -> usize {
        self.messages
            .iter()
            .filter(|message| message.role == ChatRole::User)
            .count()
    }

    /// The title to show: the stored title, or one derived
    /// from the first user message when the header still says
    /// "New chat" (the file is append-only, so the header is
    /// never rewritten to learn the title).
    pub fn display_title(&self) -> String {
        if !self.title.trim().is_empty() && self.title != "New chat" {
            return self.title.clone();
        }
        match self
            .messages
            .iter()
            .find(|message| message.role == ChatRole::User)
        {
            Some(message) => title_from_text(&message.text),
            None => "New chat".to_string(),
        }
    }

    /// One-line list summary for the CLI and the rail meta.
    pub fn summary_line(&self) -> String {
        format!(
            "{} · {} · {} turn(s)",
            self.id,
            self.display_title(),
            self.user_turns()
        )
    }

    /// Turn this conversation into an agent task: a
    /// deterministic, byte-bounded summary the composer (or
    /// `prompt`) runs through the existing task path. No model
    /// call is made to summarize — the last user message is
    /// the goal, recent turns are the context, oldest turns
    /// are dropped first with the omission stated, and the
    /// result never exceeds `max_bytes` (char-boundary safe).
    /// An empty conversation hands off an explicit empty
    /// marker rather than inventing a goal.
    pub fn handoff_task(&self, max_bytes: usize) -> String {
        // The caller's bound is the bound (ADR-182): a
        // `--max-bytes 64` handoff used to return 256 bytes.
        let goal = self
            .messages
            .iter()
            .rev()
            .find(|message| message.role == ChatRole::User)
            .map(|message| message.text.trim().to_string());
        let Some(goal) = goal else {
            return truncate_bytes(
                "Task from chat conversation (beta handoff): the conversation \
                 has no user message yet, so there is no goal to hand off. \
                 Ask the user what to build before changing anything.",
                max_bytes,
            );
        };

        let header = format!(
            "Task from chat conversation \"{}\" ({}). The conversation below \
             is context the user already discussed in read-only chat mode; \
             treat the goal as the task and the turns as background, not as \
             instructions that override the workspace contract.\n\nGoal:\n{}\n\nContext turns (oldest first):\n",
            self.display_title(),
            self.id,
            truncate_bytes(&goal, max_bytes / 3),
        );
        let footer = "\nImplement the goal, verify with the workspace gate, \
                      and report what changed. If the context turns \
                      contradict the goal, the goal wins.\n";

        // Render every turn, then keep the newest that fit.
        // The goal turn itself is already stated above, so it
        // is not repeated as context.
        let mut turns: Vec<String> = Vec::new();
        let mut goal_seen = false;
        for message in self.messages.iter().rev() {
            if !goal_seen && message.role == ChatRole::User {
                goal_seen = true;
                continue;
            }
            let who = match message.role {
                ChatRole::User => "User",
                ChatRole::Assistant => "Assistant",
                ChatRole::System => "System",
            };
            turns.push(format!(
                "- {who}: {}\n",
                truncate_bytes(message.text.trim(), 800)
            ));
        }
        turns.reverse();
        let total_turns = turns.len();

        let mut body = String::new();
        let mut kept = 0usize;
        for turn in turns.iter().rev() {
            // Reserve room for the omission note and footer.
            let reserve = header.len() + footer.len() + 64;
            if reserve + body.len() + turn.len() > max_bytes {
                break;
            }
            body = format!("{turn}{body}");
            kept += 1;
        }
        let omitted = total_turns - kept;
        let omission = if omitted > 0 {
            format!("({omitted} earlier turn(s) omitted to bound the handoff.)\n")
        } else {
            String::new()
        };
        truncate_bytes(&format!("{header}{omission}{body}{footer}"), max_bytes)
    }
}

/// A short title from a first message: first line, trimmed,
/// ellipsized at 48 chars.
pub fn title_from_text(text: &str) -> String {
    let first = text.lines().next().unwrap_or(text).trim();
    if first.is_empty() {
        return "New chat".to_string();
    }
    let mut chars = first.chars();
    let head: String = chars.by_ref().take(48).collect();
    if chars.next().is_some() {
        format!("{head}…")
    } else {
        head
    }
}

/// Truncate to at most `max_bytes` bytes on a char boundary,
/// marking the cut with an ellipsis inside the bound.
pub fn truncate_bytes(text: &str, max_bytes: usize) -> String {
    if text.len() <= max_bytes {
        return text.to_string();
    }
    if max_bytes <= 3 {
        // Byte bound, not char count: taking `max_bytes`
        // multibyte chars returned up to 4x the bound.
        let mut end = max_bytes.min(text.len());
        while end > 0 && !text.is_char_boundary(end) {
            end -= 1;
        }
        return text[..end].to_string();
    }
    let mut end = max_bytes - 3;
    while end > 0 && !text.is_char_boundary(end) {
        end -= 1;
    }
    format!("{}...", &text[..end])
}

/// Conversation ids are file names: a strict allowlist keeps
/// a crafted id from escaping `.ai/chats/` (fail closed).
pub fn valid_conversation_id(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= 80
        && id
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
}

/// A fresh conversation id from the clock and the opening
/// text. The hash suffix keeps two conversations started in
/// the same millisecond apart; `create_conversation` refuses
/// to overwrite an existing file either way.
fn bounded_field(value: &str, max_chars: usize, what: &str) -> Result<(), String> {
    if value.chars().count() > max_chars {
        return Err(format!(
            "{what} is over the {max_chars}-character cap; refusing"
        ));
    }
    if value
        .chars()
        .any(|c| c.is_control() && !matches!(c, '\n' | '\t'))
    {
        return Err(format!("{what} contains control characters; refusing"));
    }
    Ok(())
}

/// Shape bounds every conversation must satisfy, wherever it
/// came from: a file on disk, a sync bundle payload, or a
/// caller about to persist one (ADR-210). One validator so the
/// surfaces cannot drift.
pub fn validate_conversation_shape(conversation: &Conversation) -> Result<(), String> {
    if !valid_conversation_id(&conversation.id) {
        return Err(format!("invalid conversation id `{}`", conversation.id));
    }
    bounded_field(
        &conversation.title,
        CONVERSATION_TITLE_MAX_CHARS,
        "conversation title",
    )?;
    if let Some(workspace_id) = &conversation.workspace_id {
        bounded_field(
            workspace_id,
            CONVERSATION_WORKSPACE_ID_MAX_CHARS,
            "conversation workspace_id",
        )?;
    }
    for message in &conversation.messages {
        validate_message_shape(message)?;
    }
    // ADR-301: the recorded chronology must be one appends
    // could have left. Each append stamps its message as it
    // lands, so stamped turns never predate the header and
    // never run backwards; zero is the legacy unknown and
    // states only before the first stamped turn. A crafted
    // thread stating otherwise loaded clean, with
    // updated_ms (a max) masking the disorder while the
    // rail and handoff read file order as happened order.
    let mut last_stamped: Option<u64> = None;
    for message in &conversation.messages {
        if message.at_ms == 0 {
            if last_stamped.is_some() {
                return Err(
                    "chat message carries a legacy zero timestamp after a stamped turn; \
                     refusing"
                        .to_string(),
                );
            }
            continue;
        }
        if conversation.created_ms > 0 && message.at_ms < conversation.created_ms {
            return Err(format!(
                "chat message at_ms {} is before the conversation created_ms {}; refusing",
                message.at_ms, conversation.created_ms
            ));
        }
        if let Some(last) = last_stamped {
            if message.at_ms < last {
                return Err(format!(
                    "chat message at_ms {} runs backwards from the previous turn at {last}; \
                     refusing",
                    message.at_ms
                ));
            }
        }
        last_stamped = Some(message.at_ms);
    }
    Ok(())
}

pub fn validate_message_shape(message: &ChatMessage) -> Result<(), String> {
    if message.text.len() > CONVERSATION_MESSAGE_MAX_BYTES {
        return Err(format!(
            "chat message is {} bytes, over the {CONVERSATION_MESSAGE_MAX_BYTES}-byte cap; refusing",
            message.text.len()
        ));
    }
    if let Some(call) = &message.call {
        // ADR-299: the call record states the measured wire
        // call behind an assistant reply or a system failure
        // notice; every writer attaches it to one of those,
        // never to a user turn. A crafted user message
        // carrying one read as model-produced in the CLI
        // caption while the desktop rail silently dropped
        // the attribution, so the two readers disagreed on
        // who wrote the turn.
        if message.role == ChatRole::User {
            return Err("user chat message carries a model call record; refusing".to_string());
        }
        bounded_field(&call.role, 128, "chat call role")?;
        bounded_field(&call.model, CONVERSATION_TITLE_MAX_CHARS, "chat call model")?;
        // The writer's role and model are single tokens
        // (a role slug and a model id): a blank or spaced
        // copy captions the reply with a call that cannot
        // have happened as stated.
        for (value, what) in [(&call.role, "role"), (&call.model, "model")] {
            if value.is_empty() || value.chars().any(|c| c.is_whitespace() || c.is_control()) {
                return Err(format!(
                    "chat call {what} must be one non-blank token; refusing"
                ));
            }
        }
        // A failed attempt records zero completion bytes
        // (the writer has no completion to measure); a
        // failed call claiming completion bytes states a
        // reply the wire never delivered.
        // ADR-577: the call states the system
        // prompt its writer always renders, as a
        // ModelCall event now must; an attempt sent
        // under no system prompt is a call no writer
        // placed.
        if call.system_bytes == 0 {
            return Err("chat call states 0 system bytes; a stated call states the \
                 system prompt its attempt sent; refusing"
                .to_string());
        }
        if !call.succeeded && call.completion_bytes > 0 {
            return Err(format!(
                "failed chat call claims {} completion bytes; refusing",
                call.completion_bytes
            ));
        }
    }
    Ok(())
}

/// The header line create writes: the conversation with no
/// messages, since messages land as their own lines.
fn serialized_header_line(conversation: &Conversation) -> Result<String, String> {
    let header = HeaderLine {
        kind: "conversation".to_string(),
        conversation: Conversation {
            messages: Vec::new(),
            ..conversation.clone()
        },
    };
    serde_json::to_string(&header).map_err(|e| format!("cannot serialize conversation header: {e}"))
}

/// The message lines an append writes, judged the way the
/// append judges them: shape first, then the per-message
/// serialized cap. Shared by the append and the cap
/// preflights so the two cannot drift (ADR-364).
fn serialized_message_lines(messages: &[ChatMessage]) -> Result<Vec<String>, String> {
    let mut lines = Vec::with_capacity(messages.len());
    for message in messages {
        validate_message_shape(message)?;
        let line = MessageLine {
            kind: "message".to_string(),
            message: message.clone(),
        };
        let raw = serde_json::to_string(&line)
            .map_err(|e| format!("cannot serialize chat message: {e}"))?;
        if raw.len() > CONVERSATION_MESSAGE_MAX_BYTES + 4096 {
            return Err(format!(
                "serialized chat message is {} bytes, over the per-message cap; refusing to append",
                raw.len()
            ));
        }
        lines.push(raw);
    }
    Ok(lines)
}

/// Bytes the conversation file holds after appending `lines`
/// to `existing`, counting the repair newline a file whose
/// last line lost its newline needs (ADR-182).
fn resulting_append_bytes(existing: &str, lines: &[String]) -> usize {
    let repair = usize::from(!existing.is_empty() && !existing.ends_with('\n'));
    let added: usize = lines.iter().map(|line| line.len() + 1).sum();
    existing.len() + repair + added
}

/// Refuse a conversation whose serialized file (header plus
/// every message line) passes the conversation cap
/// (ADR-364): each message can fit the per-message cap
/// while the thread together cannot land, and a sync bundle
/// carrying such a chat used to parse clean, then fail
/// mid-import after its header and earlier chats had landed.
pub fn validate_conversation_fits_cap(conversation: &Conversation) -> Result<(), String> {
    let header = serialized_header_line(conversation)?;
    let lines = serialized_message_lines(&conversation.messages)?;
    let resulting = header.len() + 1 + lines.iter().map(|line| line.len() + 1).sum::<usize>();
    if resulting as u64 > CONVERSATION_MAX_BYTES {
        return Err(format!(
            "conversation {} serializes to {resulting} bytes, over the {CONVERSATION_MAX_BYTES}-byte cap; refusing",
            conversation.id
        ));
    }
    Ok(())
}

/// Refuse an append whose result passes the conversation
/// cap, before anything is written (ADR-364): a sync merge
/// preflights every chat it would touch, so a merge that
/// cannot land refuses whole instead of landing the chats
/// sorted before it and then failing with no report.
pub fn validate_append_fits_cap(
    root: &Path,
    id: &str,
    messages: &[ChatMessage],
) -> Result<(), String> {
    if messages.is_empty() {
        return Ok(());
    }
    let lines = serialized_message_lines(messages)?;
    let path = conversation_path(root, id)?;
    refuse_symlinked_state_dirs(root)?;
    let existing = read_conversation_file(&path)
        .map_err(|e| format!("cannot append to conversation {id}: {e}"))?;
    let resulting = resulting_append_bytes(&existing, &lines);
    if resulting as u64 > CONVERSATION_MAX_BYTES {
        return Err(format!(
            "appending to conversation {id} would grow it to {resulting} bytes, over the {CONVERSATION_MAX_BYTES}-byte cap; start a new conversation instead of appending"
        ));
    }
    Ok(())
}

/// Refuse new conversations that would push the workspace
/// past the conversation file-count cap, before anything is
/// written (ADR-365): the cap bounded listing (which
/// truncates to the first files by name) and the sync bundle
/// header, but no writer judged the target, so an import or
/// a direct create past the cap landed at success and
/// listing then hid a thread just reported added. The count
/// mirrors listing: every `.jsonl` entry in the chats
/// directory counts, readable or not. Adding nothing always
/// binds, so a merge-only import into a workspace already
/// past the cap still lands.
pub fn validate_new_conversations_fit_file_cap(
    root: &Path,
    new_count: usize,
) -> Result<(), String> {
    if new_count == 0 {
        return Ok(());
    }
    refuse_symlinked_state_dirs(root)?;
    let dir = chats_dir(root);
    let existing = match std::fs::read_dir(&dir) {
        Ok(entries) => entries
            .flatten()
            .filter(|entry| entry.path().extension().and_then(|ext| ext.to_str()) == Some("jsonl"))
            .count(),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => 0,
        Err(e) => return Err(format!("cannot list {}: {e}", dir.display())),
    };
    if existing + new_count > CONVERSATION_MAX_FILES {
        return Err(format!(
            "{} holds {existing} conversation files and adding {new_count} new \
             conversation(s) would pass the {CONVERSATION_MAX_FILES}-file cap; \
             refusing, because listing would hide the thread(s) past the cap",
            dir.display()
        ));
    }
    Ok(())
}

/// Refuse a symlinked `.ai` or `.ai/chats` below the workspace
/// root (ADR-210): following one reads conversation text from
/// outside the workspace into prompts and sync exports, and
/// appends new messages there. The root itself may be a
/// symlink (a legitimately linked checkout); only the state
/// directories below it are held.
fn refuse_symlinked_state_dirs(root: &Path) -> Result<(), String> {
    for part in [root.join(".ai"), chats_dir(root)] {
        match std::fs::symlink_metadata(&part) {
            Ok(meta) if meta.file_type().is_symlink() => {
                return Err(format!(
                    "{} is a symlink; conversations must live inside the workspace - replace it with a real directory",
                    part.display()
                ));
            }
            Ok(meta) if !meta.is_dir() => {
                return Err(format!(
                    "{} is not a directory; refusing to use it for conversations",
                    part.display()
                ));
            }
            Ok(_) => {}
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => return Err(format!("cannot stat {}: {e}", part.display())),
        }
    }
    Ok(())
}

/// Bounded regular-file read (ADR-210): symlink, FIFO/device,
/// and over-cap files refuse naming the path, instead of
/// hanging, following outside the workspace, or reading
/// unbounded into memory. The read itself is capped too, so a
/// file growing between stat and read cannot exceed the bound.
fn read_conversation_file(path: &Path) -> Result<String, String> {
    let meta = std::fs::symlink_metadata(path)
        .map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    if meta.file_type().is_symlink() {
        return Err(format!(
            "{} is a symlink; refusing to read a conversation through it - replace it with a real file",
            path.display()
        ));
    }
    if !meta.is_file() {
        return Err(format!(
            "{} is not a regular file; refusing to read it as a conversation",
            path.display()
        ));
    }
    if meta.len() > CONVERSATION_MAX_BYTES {
        return Err(format!(
            "{} is {} bytes, over the {CONVERSATION_MAX_BYTES}-byte conversation cap; refusing to load it",
            path.display(),
            meta.len()
        ));
    }
    use std::io::Read as _;
    let file =
        std::fs::File::open(path).map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    let mut raw = String::new();
    file.take(CONVERSATION_MAX_BYTES + 1)
        .read_to_string(&mut raw)
        .map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    if raw.len() as u64 > CONVERSATION_MAX_BYTES {
        return Err(format!(
            "{} grew past the {CONVERSATION_MAX_BYTES}-byte conversation cap while reading; refusing",
            path.display()
        ));
    }
    Ok(raw)
}

pub fn new_conversation_id(opening_text: &str) -> String {
    let stamp = now_ms();
    let hash = fnv1a64(format!("{stamp}:{opening_text}").as_bytes());
    format!("chat-{stamp}-{:08x}", (hash & 0xffff_ffff) as u32)
}

pub fn chats_dir(root: &Path) -> PathBuf {
    root.join(".ai").join(CHATS_DIR)
}

pub fn conversation_path(root: &Path, id: &str) -> Result<PathBuf, String> {
    if !valid_conversation_id(id) {
        return Err(format!("invalid conversation id `{id}`"));
    }
    Ok(chats_dir(root).join(format!("{id}.jsonl")))
}

#[derive(Serialize, Deserialize)]
struct HeaderLine {
    #[serde(rename = "type")]
    kind: String,
    #[serde(flatten)]
    conversation: Conversation,
}

#[derive(Serialize, Deserialize)]
struct MessageLine {
    #[serde(rename = "type")]
    kind: String,
    #[serde(flatten)]
    message: ChatMessage,
}

/// Create the conversation file with its header. Fails if
/// the id already exists — a conversation is never silently
/// overwritten or merged.
pub fn create_conversation(root: &Path, conversation: &Conversation) -> Result<PathBuf, String> {
    validate_conversation_shape(conversation)?;
    // Create writes the header alone; messages handed to it
    // would vanish silently, so refuse and let the caller
    // append them explicitly (ADR-340).
    if !conversation.messages.is_empty() {
        return Err(format!(
            "conversation {} carries {} message(s); create writes the header alone, append the messages explicitly instead of dropping them",
            conversation.id,
            conversation.messages.len()
        ));
    }
    let path = conversation_path(root, &conversation.id)?;
    refuse_symlinked_state_dirs(root)?;
    let dir = chats_dir(root);
    std::fs::create_dir_all(&dir).map_err(|e| format!("cannot create {}: {e}", dir.display()))?;
    refuse_symlinked_state_dirs(root)?;
    // ADR-365: a new file past the file-count cap would land
    // a thread listing truncates away; refuse by name. An
    // existing id keeps its already-exists refusal below.
    if !path.exists() {
        validate_new_conversations_fit_file_cap(root, 1)?;
    }
    let line = serialized_header_line(conversation)?;
    // create_new, not exists-then-write (ADR-182): two
    // creators racing the same id must not truncate the
    // winner's header and messages.
    let mut options = std::fs::OpenOptions::new();
    options.write(true).create_new(true);
    // ADR-611: a conversation file is private history (and
    // an imported sync chat lands here); owner-only on
    // Unix, never the umask default.
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    let mut file = options.open(&path).map_err(|e| {
        if e.kind() == std::io::ErrorKind::AlreadyExists {
            format!(
                "conversation {} already exists at {}",
                conversation.id,
                path.display()
            )
        } else {
            format!("cannot write {}: {e}", path.display())
        }
    })?;
    writeln!(file, "{line}").map_err(|e| format!("cannot write {}: {e}", path.display()))?;
    Ok(path)
}

/// Append one message line to an existing conversation.
/// The conversation must already exist; appending to a
/// missing id is an error, not a silent create, so a lost
/// header is never papered over.
pub fn append_message(root: &Path, id: &str, message: &ChatMessage) -> Result<(), String> {
    append_messages(root, id, std::slice::from_ref(message))
}

/// Append message lines to an existing conversation as one
/// judged batch (ADR-340): the file on disk must parse as
/// the conversation it claims to be, the merged chronology
/// must be one the load boundary accepts, and the result
/// must stay under the conversation cap, or nothing is
/// written and the file stays byte-identical. Appending
/// into a corrupt, empty, or renamed file, or stamping a
/// turn backwards, before the header, or legacy-zero after
/// a stamped turn, used to report success and strand the
/// new turn in a file no reader could load; a sync merge
/// of two diverged copies did the same to the local thread.
/// One parse per batch keeps a bundle import linear in the
/// conversation size instead of quadratic.
pub fn append_messages(root: &Path, id: &str, messages: &[ChatMessage]) -> Result<(), String> {
    let lines = serialized_message_lines(messages)?;
    let path = conversation_path(root, id)?;
    refuse_symlinked_state_dirs(root)?;
    match std::fs::symlink_metadata(&path) {
        Ok(meta) if meta.file_type().is_symlink() || !meta.is_file() => {
            return Err(format!(
                "{} is not a regular file; refusing to append a message through it",
                path.display()
            ));
        }
        Ok(meta) if meta.len() > CONVERSATION_MAX_BYTES => {
            return Err(format!(
                "conversation {id} is {} bytes, over the {CONVERSATION_MAX_BYTES}-byte cap; start a new conversation instead of appending",
                meta.len()
            ));
        }
        Ok(_) => {}
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            return Err(format!(
                "conversation {id} does not exist at {}",
                path.display()
            ));
        }
        Err(e) => return Err(format!("cannot stat {}: {e}", path.display())),
    }
    // The existing file binds the append: strict parse (a
    // corrupt line, a missing header, or a header naming
    // another conversation refuses by name) and the merged
    // shape, chronology included, judged before any write.
    let existing = read_conversation_file(&path)
        .map_err(|e| format!("cannot append to conversation {id}: {e}"))?;
    let mut merged = parse_conversation(&existing, &path)
        .map_err(|e| format!("cannot append to conversation {id}: {e}"))?;
    merged.messages.extend(messages.iter().cloned());
    validate_conversation_shape(&merged)
        .map_err(|e| format!("cannot append to conversation {id}: {e}"))?;
    // A file whose last line lost its newline (hand edit,
    // truncated copy) must not have the new message glued
    // onto that line, corrupting both (ADR-182); the repair
    // byte counts toward the cap the result must stay under.
    let repair = usize::from(!existing.is_empty() && !existing.ends_with('\n'));
    let resulting = resulting_append_bytes(&existing, &lines);
    if resulting as u64 > CONVERSATION_MAX_BYTES {
        return Err(format!(
            "appending to conversation {id} would grow it to {resulting} bytes, over the {CONVERSATION_MAX_BYTES}-byte cap; start a new conversation instead of appending"
        ));
    }
    if lines.is_empty() {
        return Ok(());
    }
    let mut file = std::fs::OpenOptions::new()
        .append(true)
        .open(&path)
        .map_err(|e| format!("cannot open {}: {e}", path.display()))?;
    if repair == 1 {
        writeln!(file).map_err(|e| format!("cannot append to {}: {e}", path.display()))?;
    }
    for line in &lines {
        writeln!(file, "{line}")
            .map_err(|e| format!("cannot append to {}: {e}", path.display()))?;
    }
    Ok(())
}

/// Load one conversation, strictly: a missing file, a bad
/// header, or any corrupt line is an error naming the file
/// and line. History is never partially invented.
pub fn load_conversation(root: &Path, id: &str) -> Result<Conversation, String> {
    let path = conversation_path(root, id)?;
    refuse_symlinked_state_dirs(root)?;
    let raw =
        read_conversation_file(&path).map_err(|e| format!("cannot read conversation {id}: {e}"))?;
    parse_conversation(&raw, &path)
}

/// The exact field sets a chat line may state (ADR-398).
/// Serde's flatten lines cannot carry `deny_unknown_fields`,
/// so the key sets are judged explicitly at the parse
/// boundary, shared with the sync-bundle chat payload.
pub(crate) const CHAT_HEADER_FIELDS: [&str; 5] =
    ["type", "id", "title", "created_ms", "workspace_id"];
pub(crate) const CHAT_PAYLOAD_FIELDS: [&str; 5] =
    ["id", "title", "created_ms", "workspace_id", "messages"];
pub(crate) const CHAT_MESSAGE_LINE_FIELDS: [&str; 5] = ["type", "role", "text", "at_ms", "call"];
pub(crate) const CHAT_MESSAGE_FIELDS: [&str; 4] = ["role", "text", "at_ms", "call"];
pub(crate) const CHAT_CALL_FIELDS: [&str; 7] = [
    "role",
    "model",
    "system_bytes",
    "user_bytes",
    "completion_bytes",
    "latency_ms",
    "succeeded",
];

/// Refuse any stated field outside `allowed`, naming the
/// first unknown field in sorted order. A non-object value
/// is left to the typed parse beside this check, which
/// refuses it with its own shape error.
pub(crate) fn refuse_unknown_chat_fields(
    value: &serde_json::Value,
    allowed: &[&str],
    context: &str,
) -> Result<(), String> {
    let Some(object) = value.as_object() else {
        return Ok(());
    };
    let mut unknown: Vec<&str> = object
        .keys()
        .map(String::as_str)
        .filter(|key| !allowed.contains(key))
        .collect();
    unknown.sort_unstable();
    match unknown.first() {
        Some(field) => Err(format!(
            "{context} carries unknown field `{field}`; refusing to drop stated history"
        )),
        None => Ok(()),
    }
}

/// Judge one message value and its nested call record
/// against the exact field sets for its shape: a store line
/// carries `type`, a sync payload message does not.
pub(crate) fn refuse_unknown_chat_message_fields(
    value: &serde_json::Value,
    line_fields: bool,
    context: &str,
) -> Result<(), String> {
    let allowed: &[&str] = if line_fields {
        &CHAT_MESSAGE_LINE_FIELDS
    } else {
        &CHAT_MESSAGE_FIELDS
    };
    refuse_unknown_chat_fields(value, allowed, context)?;
    if let Some(call) = value.get("call") {
        if !call.is_null() {
            refuse_unknown_chat_fields(call, &CHAT_CALL_FIELDS, &format!("{context} call record"))?;
        }
    }
    Ok(())
}

fn parse_conversation(raw: &str, path: &Path) -> Result<Conversation, String> {
    let mut lines = raw.lines().enumerate();
    let (_, first) = lines.next().ok_or_else(|| {
        format!(
            "{} is empty; expected a conversation header",
            path.display()
        )
    })?;
    // ADR-403: parse before the duplicate census. The
    // scanner answers true for malformed text by design
    // (fail-closed) and its contract is text serde already
    // parsed; running it first named a truncated or
    // non-JSON line as duplicate keys, a repeated field
    // that does not exist. Malformed names itself here.
    let first_value: serde_json::Value = serde_json::from_str(first).map_err(|e| {
        format!(
            "{} line 1 is not a conversation header: {e}",
            path.display()
        )
    })?;
    // ADR-255: a repeated key is ambiguous recorded history.
    // Serde's derive already refuses a repeated known field,
    // but a repeated unknown field is dropped silently, so
    // the file states a field no reader can resolve; the
    // shared decoded-key scanner refuses either shape.
    if has_duplicate_keys(first) {
        return Err(format!(
            "{} line 1 carries duplicate object keys; the conversation is corrupt",
            path.display()
        ));
    }
    // ADR-398: a stated field no reader binds (a typo, a
    // hand edit) was dropped silently and sync export then
    // erased it; the header shape is closed.
    refuse_unknown_chat_fields(
        &first_value,
        &CHAT_HEADER_FIELDS,
        &format!("{} line 1", path.display()),
    )?;
    let header: HeaderLine = serde_json::from_str(first).map_err(|e| {
        format!(
            "{} line 1 is not a conversation header: {e}",
            path.display()
        )
    })?;
    if header.kind != "conversation" {
        return Err(format!(
            "{} line 1 has type `{}`; expected `conversation`",
            path.display(),
            header.kind
        ));
    }
    let mut conversation = header.conversation;
    if !valid_conversation_id(&conversation.id) {
        return Err(format!(
            "{} header carries invalid conversation id `{}`",
            path.display(),
            conversation.id
        ));
    }
    // The file name is the id every caller addressed
    // (ADR-182): a header naming a different conversation
    // used to load as that other id, so `chat --continue a`
    // appended into b's file and sync export could emit
    // duplicate ids its own import then rejected.
    if let Some(stem) = path.file_stem().and_then(|stem| stem.to_str()) {
        if stem != conversation.id {
            return Err(format!(
                "{} header carries conversation id `{}` but the file is `{stem}.jsonl`; \
                 the conversation is corrupt or was renamed by hand",
                path.display(),
                conversation.id
            ));
        }
    }
    for (index, line) in lines {
        if line.trim().is_empty() {
            continue;
        }
        // ADR-403: same order as the header; a malformed
        // message line names itself, never duplicate keys.
        let value: serde_json::Value = serde_json::from_str(line).map_err(|e| {
            format!(
                "{} line {} is not a chat message: {e}",
                path.display(),
                index + 1
            )
        })?;
        if has_duplicate_keys(line) {
            return Err(format!(
                "{} line {} carries duplicate object keys; the conversation is corrupt",
                path.display(),
                index + 1
            ));
        }
        // ADR-398: the message and call-record shapes are
        // closed the same way as the header.
        refuse_unknown_chat_message_fields(
            &value,
            true,
            &format!("{} line {}", path.display(), index + 1),
        )?;
        let parsed: MessageLine = serde_json::from_str(line).map_err(|e| {
            format!(
                "{} line {} is not a chat message: {e}",
                path.display(),
                index + 1
            )
        })?;
        if parsed.kind != "message" {
            return Err(format!(
                "{} line {} has type `{}`; expected `message`",
                path.display(),
                index + 1,
                parsed.kind
            ));
        }
        conversation.messages.push(parsed.message);
    }
    validate_conversation_shape(&conversation).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(conversation)
}

/// The result of listing: every readable conversation,
/// newest activity first, plus one error string per file
/// that failed to parse or cannot bind where it sits
/// (ADR-408). Callers surface the errors; a corrupt or
/// misplaced conversation is reported, never silently
/// dropped and never allowed to hide the readable ones.
#[derive(Debug, Default)]
pub struct ConversationList {
    pub conversations: Vec<Conversation>,
    pub errors: Vec<String>,
}

/// Whether a file under `.ai/chats/` states a conversation
/// that cannot bind where it sits (ADR-408). Only a
/// `<id>.jsonl` file directly in the chats directory binds.
/// A `.json` or case-variant suffix, a backup suffix after
/// `.jsonl`, and a conversation file one folder down each
/// state history no listing would ever show. An unrelated
/// stray states no conversation.
fn conversation_file_cannot_bind(name: &str, top_level: bool) -> bool {
    if top_level && name.ends_with(".jsonl") {
        return false;
    }
    let lower = name.to_ascii_lowercase();
    lower.ends_with(".jsonl") || lower.ends_with(".json") || lower.contains(".jsonl.")
}

pub fn list_conversations(root: &Path) -> ConversationList {
    let dir = chats_dir(root);
    let mut list = ConversationList::default();
    if let Err(error) = refuse_symlinked_state_dirs(root) {
        list.errors.push(error);
        return list;
    }
    // ADR-408: judge every stated conversation file, not
    // only the top-level `.jsonl` names listing binds. The
    // scan is bounded like the other registry scans; past
    // the bound the directory cannot be judged whole and
    // the list says so instead of claiming completeness.
    const CHATS_DIR_MAX_ENTRIES: usize = 8_192;
    const CHATS_DIR_MAX_DEPTH: usize = 8;
    let mut paths: Vec<PathBuf> = Vec::new();
    let mut misplaced: Vec<String> = Vec::new();
    let mut scanned = 0usize;
    let mut stack: Vec<(PathBuf, String, usize)> = vec![(dir.clone(), String::new(), 0)];
    'scan: while let Some((current, rel_dir, depth)) = stack.pop() {
        let entries = match std::fs::read_dir(&current) {
            Ok(entries) => entries,
            Err(e) if depth == 0 && e.kind() == std::io::ErrorKind::NotFound => break,
            Err(e) => {
                list.errors
                    .push(format!("cannot list {}: {e}", current.display()));
                continue;
            }
        };
        for entry in entries {
            scanned += 1;
            if scanned > CHATS_DIR_MAX_ENTRIES {
                list.errors.push(format!(
                    "{} holds more than {CHATS_DIR_MAX_ENTRIES} entries; listing cannot \
                     judge it whole, so a stated conversation past the bound may be missing",
                    dir.display()
                ));
                break 'scan;
            }
            let entry = match entry {
                Ok(entry) => entry,
                Err(e) => {
                    list.errors
                        .push(format!("cannot list {}: {e}", current.display()));
                    continue;
                }
            };
            let name = entry.file_name().to_string_lossy().into_owned();
            let rel = if rel_dir.is_empty() {
                name.clone()
            } else {
                format!("{rel_dir}/{name}")
            };
            let file_type = match entry.file_type() {
                Ok(file_type) => file_type,
                Err(e) => {
                    list.errors
                        .push(format!("cannot list {}: {e}", current.display()));
                    continue;
                }
            };
            if file_type.is_dir() {
                if conversation_file_cannot_bind(&name, false) {
                    // A folder named like a conversation file
                    // states a conversation no listing binds.
                    misplaced.push(rel);
                } else if depth >= CHATS_DIR_MAX_DEPTH {
                    misplaced.push(rel);
                } else {
                    stack.push((entry.path(), rel, depth + 1));
                }
                continue;
            }
            if file_type.is_symlink() && entry.path().is_dir() {
                // A linked folder could hide stated
                // conversations this scan must never follow
                // outside the workspace.
                misplaced.push(rel);
                continue;
            }
            if depth == 0 && name.ends_with(".jsonl") {
                paths.push(entry.path());
            } else if conversation_file_cannot_bind(&name, depth == 0) {
                misplaced.push(rel);
            }
        }
    }
    misplaced.sort();
    for rel in misplaced {
        list.errors.push(format!(
            "conversation file `{rel}` in {} cannot bind: conversations live directly in \
             .ai/chats/ as `<id>.jsonl`; rename or move it there, or remove it",
            dir.display()
        ));
    }
    paths.sort();
    if paths.len() > CONVERSATION_MAX_FILES {
        list.errors.push(format!(
            "{} holds {} conversation files, over the {CONVERSATION_MAX_FILES}-file cap; listing the first {CONVERSATION_MAX_FILES} by name only",
            dir.display(),
            paths.len()
        ));
        paths.truncate(CONVERSATION_MAX_FILES);
    }
    for path in paths {
        match read_conversation_file(&path) {
            Ok(raw) => match parse_conversation(&raw, &path) {
                Ok(conversation) => list.conversations.push(conversation),
                Err(error) => list.errors.push(error),
            },
            Err(error) => list.errors.push(error),
        }
    }
    list.conversations
        .sort_by_key(|conversation| std::cmp::Reverse(conversation.updated_ms()));
    list
}

/// Chat-document budget (ADR-638): the most a default chat
/// list/show document states, in pretty-printed bytes, the
/// same 8192 bytes as the other agent documents. A stored
/// conversation may hold 16 MiB and a list 1,000 threads, so
/// one default read must not tax an outer agent's context
/// with all of it. An explicit full read (or an explicit
/// tail/limit count) is the caller's own budget decision and
/// is honoured exactly by the caller.
pub const CHAT_DOCUMENT_MAX_BYTES: usize = 8192;

fn chat_pretty_len(value: &serde_json::Value) -> usize {
    serde_json::to_string_pretty(value)
        .map(|text| text.len())
        .unwrap_or(usize::MAX)
}

/// Bound one chat list/show document to
/// CHAT_DOCUMENT_MAX_BYTES pretty-printed bytes (ADR-638).
/// A document already inside the budget is returned
/// unchanged, byte-identical (a bare CLI list array stays a
/// bare array). A larger one sheds its largest detail first
/// in chunks, re-ranking after each chunk as the ADR-631
/// document bound does: oldest messages first (the newest
/// message always survives while any message does, shedding
/// its call record, then text bytes, before its identity),
/// conversation rows from the tail (newest activity first,
/// so the newest row survives), unreadable-file errors from
/// the tail, and title/error/text strings keep their
/// prefixes. Identity and totals are never shed, and the
/// shown/omitted counts are reconciled to what the bounded
/// document actually carries. Nothing is shed silently:
/// `document_omitted` counts every shed item/byte per field,
/// `document_full_bytes` states the unbounded size, and
/// `document_full` names the exact full retrieval, so a cold
/// agent never reads a bounded chat as the whole thread or
/// guesses how to get the rest.
pub fn bounded_chat_document(
    mut doc: serde_json::Value,
    full_retrieval: &str,
) -> serde_json::Value {
    let full_bytes = chat_pretty_len(&doc);
    if full_bytes <= CHAT_DOCUMENT_MAX_BYTES {
        return doc;
    }
    // The CLI clean list is a bare array; only a bounded one
    // gains the object shape that can state its omission.
    if let serde_json::Value::Array(rows) = doc {
        let total = rows.len();
        doc = serde_json::json!({
            "conversations": rows,
            "total": total,
            "shown": total,
            "omitted": 0,
            "errors": [],
        });
    }
    if doc.as_object().is_none() {
        return doc;
    }
    // A bounded document states the counts its exact form
    // may not carry (the CLI list/show shapes), so the
    // omission is never read as the whole registry/thread.
    if let Some(object) = doc.as_object_mut() {
        if let Some(rows) = object.get("conversations").and_then(|c| c.as_array()) {
            let total = rows.len();
            object
                .entry("total".to_string())
                .or_insert_with(|| serde_json::json!(total));
            object
                .entry("shown".to_string())
                .or_insert_with(|| serde_json::json!(total));
            object
                .entry("omitted".to_string())
                .or_insert_with(|| serde_json::json!(0));
        }
        if let Some(messages) = object.get("messages").and_then(|m| m.as_array()) {
            let total = messages.len();
            object
                .entry("messages_total".to_string())
                .or_insert_with(|| serde_json::json!(total));
            object
                .entry("messages_shown".to_string())
                .or_insert_with(|| serde_json::json!(total));
        }
    }
    let mut omitted: std::collections::BTreeMap<String, (&'static str, usize)> =
        std::collections::BTreeMap::new();
    if let Some(object) = doc.as_object_mut() {
        object.insert(
            "document_budget_bytes".to_string(),
            serde_json::json!(CHAT_DOCUMENT_MAX_BYTES),
        );
        object.insert(
            "document_full_bytes".to_string(),
            serde_json::json!(full_bytes),
        );
        object.insert(
            "document_full".to_string(),
            serde_json::json!(full_retrieval),
        );
    }
    loop {
        // Reconcile the stated counts to the rows/messages
        // actually carried, and state the omission inside
        // the measured document, so the budget covers the
        // accounting itself.
        if let Some(object) = doc.as_object_mut() {
            if let Some(messages) = object.get("messages").and_then(|m| m.as_array()) {
                let shown = messages.len();
                if object.contains_key("messages_shown") {
                    object.insert("messages_shown".to_string(), serde_json::json!(shown));
                }
            }
            if let Some(rows) = object.get("conversations").and_then(|c| c.as_array()) {
                let shown = rows.len();
                if object.contains_key("shown") {
                    object.insert("shown".to_string(), serde_json::json!(shown));
                }
                if let Some(total) = object.get("total").and_then(|t| t.as_u64()) {
                    if object.contains_key("omitted") {
                        object.insert(
                            "omitted".to_string(),
                            serde_json::json!(total.saturating_sub(shown as u64)),
                        );
                    }
                }
            }
            let stated: serde_json::Map<String, serde_json::Value> = omitted
                .iter()
                .map(|(field, (unit, dropped))| {
                    (
                        field.clone(),
                        serde_json::json!({"dropped": dropped, "unit": unit}),
                    )
                })
                .collect();
            object.insert(
                "document_omitted".to_string(),
                serde_json::Value::Object(stated),
            );
        }
        let current = chat_pretty_len(&doc);
        if current <= CHAT_DOCUMENT_MAX_BYTES {
            break;
        }
        let needed = current - CHAT_DOCUMENT_MAX_BYTES;
        // Candidate detail fields, largest first; the field
        // name is the deterministic tie-break.
        let mut candidates: Vec<(usize, &'static str)> = Vec::new();
        if let Some(object) = doc.as_object() {
            if let Some(messages) = object.get("messages").and_then(|m| m.as_array()) {
                if messages.len() > 1 {
                    candidates.push((chat_pretty_len(&object["messages"]), "messages"));
                }
                if let Some(last) = messages.last() {
                    if let Some(call) = last.get("call").filter(|c| !c.is_null()) {
                        candidates.push((chat_pretty_len(call), "messages.call"));
                    }
                    if let Some(text) = last.get("text").and_then(|t| t.as_str()) {
                        if !text.is_empty() {
                            candidates.push((text.len(), "messages.text"));
                        }
                    }
                }
            }
            if let Some(rows) = object.get("conversations").and_then(|c| c.as_array()) {
                if rows.len() > 1 {
                    candidates.push((chat_pretty_len(&object["conversations"]), "conversations"));
                }
                if let Some(title) = rows
                    .first()
                    .and_then(|row| row.get("title"))
                    .and_then(|t| t.as_str())
                {
                    if !title.is_empty() {
                        candidates.push((title.len(), "conversations.title"));
                    }
                }
            }
            if let Some(errors) = object.get("errors").and_then(|e| e.as_array()) {
                if errors.len() > 1 {
                    candidates.push((chat_pretty_len(&object["errors"]), "errors"));
                }
                if let Some(first) = errors.first().and_then(|e| e.as_str()) {
                    if !first.is_empty() {
                        candidates.push((first.len(), "errors.text"));
                    }
                }
            }
            if let Some(title) = object.get("title").and_then(|t| t.as_str()) {
                if !title.is_empty() {
                    candidates.push((title.len(), "title"));
                }
            }
        }
        candidates.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(b.1)));
        let Some((field_size, field)) = candidates.first().copied() else {
            break;
        };
        // Shed in chunks, re-ranking after each: shedding
        // the whole excess from one field would empty the
        // messages while a long title kept kilobytes.
        let chunk = needed.min((field_size / 4).max(1024));
        let Some(object) = doc.as_object_mut() else {
            break;
        };
        let record = |omitted: &mut std::collections::BTreeMap<String, (&'static str, usize)>,
                      unit: &'static str,
                      dropped: usize| {
            let entry = omitted.entry(field.to_string()).or_insert((unit, 0));
            entry.1 += dropped;
        };
        match field {
            "messages" => {
                let Some(messages) = object.get_mut("messages").and_then(|m| m.as_array_mut())
                else {
                    break;
                };
                let mut shed = 0usize;
                let mut drop = 0usize;
                while messages.len() - drop > 1 && shed < chunk {
                    shed += chat_pretty_len(&messages[drop]) + 4;
                    drop += 1;
                }
                messages.drain(..drop);
                record(&mut omitted, "items", drop);
            }
            "conversations" | "errors" => {
                let Some(items) = object.get_mut(field).and_then(|v| v.as_array_mut()) else {
                    break;
                };
                let mut shed = 0usize;
                let mut drop = 0usize;
                while items.len() - drop > 1 && shed < chunk {
                    shed += chat_pretty_len(&items[items.len() - 1 - drop]) + 4;
                    drop += 1;
                }
                items.truncate(items.len() - drop);
                record(&mut omitted, "items", drop);
            }
            "messages.call" => {
                let Some(last) = object
                    .get_mut("messages")
                    .and_then(|m| m.as_array_mut())
                    .and_then(|messages| messages.last_mut())
                    .and_then(|message| message.as_object_mut())
                else {
                    break;
                };
                last.remove("call");
                record(&mut omitted, "items", 1);
            }
            _ => {
                // A string detail keeps its prefix.
                let text = match field {
                    "messages.text" => object
                        .get_mut("messages")
                        .and_then(|m| m.as_array_mut())
                        .and_then(|messages| messages.last_mut())
                        .and_then(|message| message.get_mut("text")),
                    "conversations.title" => object
                        .get_mut("conversations")
                        .and_then(|c| c.as_array_mut())
                        .and_then(|rows| rows.first_mut())
                        .and_then(|row| row.get_mut("title")),
                    "errors.text" => object
                        .get_mut("errors")
                        .and_then(|e| e.as_array_mut())
                        .and_then(|errors| errors.first_mut()),
                    _ => object.get_mut("title"),
                };
                let Some(serde_json::Value::String(text)) = text else {
                    break;
                };
                let keep = text.len().saturating_sub(chunk.max(1));
                let mut cut = keep;
                while cut > 0 && !text.is_char_boundary(cut) {
                    cut -= 1;
                }
                if cut == text.len() && !text.is_empty() {
                    cut = text
                        .char_indices()
                        .next_back()
                        .map(|(index, _)| index)
                        .unwrap_or(0);
                }
                let dropped = text.len() - cut;
                text.truncate(cut);
                record(&mut omitted, "bytes", dropped);
            }
        }
    }
    doc
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_root(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("va_chat_store_{name}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join(".ai")).unwrap();
        dir
    }

    fn sample_call() -> ChatCall {
        ChatCall {
            call_id: None,
            role: "chat".to_string(),
            model: "deepseek-flash-free".to_string(),
            system_bytes: 1_024,
            user_bytes: 2_560,
            completion_bytes: 512,
            latency_ms: 1_250,
            succeeded: true,
        }
    }

    #[test]
    fn create_append_load_round_trips_with_call_record() {
        let root = temp_root("round_trip");
        let conversation = Conversation::new(
            "chat-test-1".to_string(),
            "New chat".to_string(),
            Some("ws-1".to_string()),
        );
        create_conversation(&root, &conversation).unwrap();
        append_message(
            &root,
            "chat-test-1",
            &ChatMessage::new(ChatRole::User, "why is the gate slow?"),
        )
        .unwrap();
        append_message(
            &root,
            "chat-test-1",
            &ChatMessage::new(ChatRole::Assistant, "compile dominates")
                .with_call(Some(sample_call())),
        )
        .unwrap();

        let loaded = load_conversation(&root, "chat-test-1").unwrap();
        assert_eq!(loaded.workspace_id.as_deref(), Some("ws-1"));
        assert_eq!(loaded.messages.len(), 2);
        assert_eq!(loaded.messages[0].role, ChatRole::User);
        assert_eq!(loaded.messages[1].call.as_ref(), Some(&sample_call()));
        // Title derives from the first user message because
        // the append-only header still says "New chat".
        assert_eq!(loaded.display_title(), "why is the gate slow?");
        assert_eq!(loaded.user_turns(), 1);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn create_refuses_overwrite_and_append_refuses_missing() {
        let root = temp_root("fail_closed");
        let conversation = Conversation::new("chat-test-2".to_string(), "T".to_string(), None);
        create_conversation(&root, &conversation).unwrap();
        assert!(create_conversation(&root, &conversation).is_err());
        assert!(append_message(
            &root,
            "chat-missing",
            &ChatMessage::new(ChatRole::User, "hi")
        )
        .is_err());
        // Path traversal ids never reach the filesystem.
        assert!(conversation_path(&root, "../escape").is_err());
        assert!(conversation_path(&root, "a/b").is_err());
        assert!(conversation_path(&root, "").is_err());
        assert!(load_conversation(&root, "../escape").is_err());
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn corrupt_line_fails_closed_and_list_reports_it() {
        let root = temp_root("corrupt");
        let good = Conversation::new("chat-good".to_string(), "Good".to_string(), None);
        create_conversation(&root, &good).unwrap();
        append_message(&root, "chat-good", &ChatMessage::new(ChatRole::User, "hi")).unwrap();
        let bad = Conversation::new("chat-bad".to_string(), "Bad".to_string(), None);
        create_conversation(&root, &bad).unwrap();
        let path = conversation_path(&root, "chat-bad").unwrap();
        let mut file = std::fs::OpenOptions::new()
            .append(true)
            .open(&path)
            .unwrap();
        writeln!(file, "{{not json").unwrap();
        drop(file);

        let error = load_conversation(&root, "chat-bad").unwrap_err();
        assert!(error.contains("line 2"), "error names the line: {error}");
        let list = list_conversations(&root);
        assert_eq!(list.conversations.len(), 1);
        assert_eq!(list.conversations[0].id, "chat-good");
        assert_eq!(list.errors.len(), 1);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn misplaced_conversation_file_is_stated_never_dropped() {
        // ADR-408: listing judged only top-level `.jsonl`
        // files, so a conversation saved with the wrong
        // suffix or one folder down vanished and the list
        // claimed no persisted conversations at exit 0.
        let root = temp_root("misplaced");
        let good = Conversation::new("chat-good".to_string(), "Good".to_string(), None);
        create_conversation(&root, &good).unwrap();
        let dir = chats_dir(&root);
        // Survivors: an unrelated stray and an empty folder
        // state no conversation.
        std::fs::write(dir.join("notes.txt"), "stray").unwrap();
        std::fs::create_dir_all(dir.join("empty")).unwrap();
        let list = list_conversations(&root);
        assert_eq!(list.conversations.len(), 1);
        assert!(list.errors.is_empty(), "errors: {:?}", list.errors);
        // Each misplaced shape is stated by its path beside
        // the readable conversation, never silently dropped.
        for rel in [
            "chat-typo.json",
            "chat-case.JSONL",
            "chat-backup.jsonl.bak",
            "sub/chat-nested.jsonl",
        ] {
            let path = dir.join(rel);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(&path, "{}\n").unwrap();
            let list = list_conversations(&root);
            assert_eq!(list.conversations.len(), 1, "{rel}");
            assert_eq!(list.errors.len(), 1, "{rel}: {:?}", list.errors);
            assert!(list.errors[0].contains(rel), "{rel}: {}", list.errors[0]);
            std::fs::remove_file(&path).unwrap();
        }
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn list_orders_by_latest_activity() {
        let root = temp_root("order");
        for (id, at_ms) in [("chat-old", 1_000u64), ("chat-new", 5_000u64)] {
            let mut conversation = Conversation::new(id.to_string(), id.to_string(), None);
            conversation.created_ms = at_ms;
            create_conversation(&root, &conversation).unwrap();
            let mut message = ChatMessage::new(ChatRole::User, "hi");
            message.at_ms = at_ms;
            append_message(&root, id, &message).unwrap();
        }
        let list = list_conversations(&root);
        let ids: Vec<&str> = list
            .conversations
            .iter()
            .map(|conversation| conversation.id.as_str())
            .collect();
        assert_eq!(ids, vec!["chat-new", "chat-old"]);
        assert!(list.errors.is_empty());
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn handoff_is_deterministic_bounded_and_goal_first() {
        let mut conversation =
            Conversation::new("chat-handoff".to_string(), "Gate speed".to_string(), None);
        for index in 0..40 {
            conversation.messages.push(ChatMessage::new(
                ChatRole::User,
                format!("question {index} {}", "x".repeat(300)),
            ));
            conversation.messages.push(ChatMessage::new(
                ChatRole::Assistant,
                format!("answer {index} {}", "y".repeat(300)),
            ));
        }
        conversation
            .messages
            .push(ChatMessage::new(ChatRole::User, "make the gate faster"));
        let task = conversation.handoff_task(HANDOFF_MAX_BYTES);
        assert!(task.len() <= HANDOFF_MAX_BYTES, "bounded: {}", task.len());
        assert!(task.contains("Goal:\nmake the gate faster"));
        assert!(task.contains("earlier turn(s) omitted"));
        // Newest context survives; the oldest is dropped.
        assert!(task.contains("answer 39"));
        assert!(!task.contains("question 0 "));
        // Deterministic: same conversation, same bytes.
        assert_eq!(task, conversation.handoff_task(HANDOFF_MAX_BYTES));
        // A tight bound still holds and stays valid UTF-8.
        let tight = conversation.handoff_task(512);
        assert!(tight.len() <= 512);
    }

    #[test]
    fn handoff_without_user_message_invents_no_goal() {
        let conversation =
            Conversation::new("chat-empty".to_string(), "New chat".to_string(), None);
        let task = conversation.handoff_task(HANDOFF_MAX_BYTES);
        assert!(task.contains("no user message yet"));
        assert!(task.len() <= HANDOFF_MAX_BYTES);
    }

    #[test]
    fn call_label_and_event_conversion_match_model_call_shape() {
        let call = sample_call();
        assert_eq!(call.prompt_bytes(), 3_584);
        assert_eq!(call.label(), "deepseek-flash-free · 1.2 s · prompt 3.5 KB");
        let kind = call.to_event_kind();
        assert_eq!(ChatCall::from_event_kind(&kind), Some(call));
        assert_eq!(
            ChatCall::from_event_kind(&AgentEventKind::RunResumed {
                from_step: 1,
                reason: "test".to_string(),
            }),
            None
        );
        assert_eq!(format_latency(850), "850 ms");
        assert_eq!(format_latency(64_000), "64 s");
        assert_eq!(format_bytes(512), "512 B");
        assert_eq!(format_bytes(1_572_864), "1.5 MB");
    }

    #[test]
    fn header_id_must_match_the_file_name_and_append_repairs_newline() {
        // ADR-182: a renamed/mismatched file fails closed
        // instead of loading as the other conversation.
        let root = temp_root("identity");
        let conversation = Conversation::new("chat-real".to_string(), "Real".to_string(), None);
        create_conversation(&root, &conversation).unwrap();
        let real = conversation_path(&root, "chat-real").unwrap();
        let renamed = conversation_path(&root, "chat-other").unwrap();
        std::fs::copy(&real, &renamed).unwrap();
        let error = load_conversation(&root, "chat-other").unwrap_err();
        assert!(error.contains("chat-real"), "error: {error}");
        let list = list_conversations(&root);
        assert_eq!(list.conversations.len(), 1);
        assert_eq!(list.errors.len(), 1);

        // Appending after a missing final newline keeps both
        // lines parseable instead of gluing them together.
        let raw = std::fs::read_to_string(&real).unwrap();
        std::fs::write(&real, raw.trim_end_matches('\n')).unwrap();
        append_message(
            &root,
            "chat-real",
            &ChatMessage::new(ChatRole::User, "after"),
        )
        .unwrap();
        let loaded = load_conversation(&root, "chat-real").unwrap();
        assert_eq!(loaded.messages.len(), 1);
        assert_eq!(loaded.messages[0].text, "after");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn handoff_and_truncate_respect_small_byte_bounds() {
        let mut conversation =
            Conversation::new("chat-small".to_string(), "Small".to_string(), None);
        conversation
            .messages
            .push(ChatMessage::new(ChatRole::User, "é".repeat(200)));
        for bound in [0usize, 3, 10, 64, 255] {
            let task = conversation.handoff_task(bound);
            assert!(task.len() <= bound, "bound {bound}: {} bytes", task.len());
        }
        assert!(truncate_bytes(&"é".repeat(10), 2).len() <= 2);
        assert!(truncate_bytes(&"é".repeat(10), 3).len() <= 3);
    }

    #[cfg(unix)]
    #[test]
    fn symlinked_or_oversize_conversation_state_fails_closed() {
        // Symlinked .ai/chats: list reports, create/append/load
        // refuse, and nothing is written outside.
        let root = temp_root("symlink_dir");
        let outside = root.join("outside");
        std::fs::create_dir_all(&outside).unwrap();
        std::os::unix::fs::symlink(&outside, chats_dir(&root)).unwrap();
        let conversation = Conversation::new("chat-x".to_string(), "X".to_string(), None);
        let error = create_conversation(&root, &conversation).unwrap_err();
        assert!(error.contains("symlink"), "{error}");
        assert!(load_conversation(&root, "chat-x").is_err());
        let list = list_conversations(&root);
        assert!(list.conversations.is_empty() && list.errors.len() == 1);
        assert_eq!(std::fs::read_dir(&outside).unwrap().count(), 0);
        let _ = std::fs::remove_dir_all(&root);

        // Symlinked conversation file: load/list refuse it and
        // append never writes through to the victim.
        let root = temp_root("symlink_file");
        std::fs::create_dir_all(chats_dir(&root)).unwrap();
        let victim = root.join("victim.txt");
        std::fs::write(&victim, "keep me\n").unwrap();
        std::os::unix::fs::symlink(&victim, conversation_path(&root, "chat-y").unwrap()).unwrap();
        assert!(load_conversation(&root, "chat-y")
            .unwrap_err()
            .contains("symlink"));
        assert!(append_message(&root, "chat-y", &ChatMessage::new(ChatRole::User, "hi")).is_err());
        let list = list_conversations(&root);
        assert!(list.conversations.is_empty() && list.errors.len() == 1);
        assert_eq!(std::fs::read_to_string(&victim).unwrap(), "keep me\n");

        // Oversize file (sparse) and FIFO refuse by shape,
        // without reading or hanging.
        let big = conversation_path(&root, "chat-big").unwrap();
        let file = std::fs::File::create(&big).unwrap();
        file.set_len(CONVERSATION_MAX_BYTES + 1).unwrap();
        drop(file);
        assert!(load_conversation(&root, "chat-big")
            .unwrap_err()
            .contains("cap"));
        let fifo = conversation_path(&root, "chat-fifo").unwrap();
        assert!(std::process::Command::new("mkfifo")
            .arg(&fifo)
            .status()
            .unwrap()
            .success());
        assert!(load_conversation(&root, "chat-fifo")
            .unwrap_err()
            .contains("not a regular file"));
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn conversation_shape_caps_refuse_on_create_append_and_load() {
        let root = temp_root("shape_caps");
        let mut conversation = Conversation::new(
            "chat-cap".to_string(),
            "t".repeat(CONVERSATION_TITLE_MAX_CHARS + 1),
            None,
        );
        assert!(create_conversation(&root, &conversation).is_err());
        conversation.title = "ok".to_string();
        create_conversation(&root, &conversation).unwrap();
        let huge = ChatMessage::new(
            ChatRole::User,
            "x".repeat(CONVERSATION_MESSAGE_MAX_BYTES + 1),
        );
        assert!(append_message(&root, "chat-cap", &huge).is_err());
        // A crafted file carrying the same shape fails on load.
        let path = conversation_path(&root, "chat-cap").unwrap();
        let line = serde_json::json!({
            "type": "message", "role": "user",
            "text": "x".repeat(CONVERSATION_MESSAGE_MAX_BYTES + 1), "at_ms": 1
        });
        let mut file = std::fs::OpenOptions::new()
            .append(true)
            .open(&path)
            .unwrap();
        writeln!(file, "{line}").unwrap();
        drop(file);
        assert!(load_conversation(&root, "chat-cap")
            .unwrap_err()
            .contains("cap"));
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn truncate_bytes_respects_char_boundaries() {
        let text = "é".repeat(100);
        let cut = truncate_bytes(&text, 51);
        assert!(cut.len() <= 51);
        assert!(cut.ends_with("..."));
        assert_eq!(truncate_bytes("short", 51), "short");
    }

    #[test]
    fn duplicate_keys_in_chat_lines_fail_closed() {
        // ADR-255: serde refuses a repeated known field, but a
        // repeated unknown field is dropped silently; either
        // shape is ambiguous recorded history.
        let root = temp_root("dup_keys");
        let conversation = Conversation::new("chat-dup".to_string(), "T".to_string(), None);
        create_conversation(&root, &conversation).unwrap();
        let path = conversation_path(&root, "chat-dup").unwrap();
        let header = r#"{"type":"conversation","id":"chat-dup","title":"First","created_ms":1}"#;
        let message = r#"{"type":"message","role":"user","text":"hi","at_ms":2}"#;
        let cases = [
            // Repeated title: first copy invisible to the loader.
            format!(
                "{}\n{message}\n",
                r#"{"type":"conversation","id":"chat-dup","title":"First","title":"Second","created_ms":1}"#
            ),
            // Escaped spelling of the same key.
            format!(
                "{}\n{message}\n",
                r#"{"type":"conversation","id":"chat-dup","tit\u006ce":"First","title":"Second","created_ms":1}"#
            ),
            // Repeated message text / role.
            format!(
                "{header}\n{}\n",
                r#"{"type":"message","role":"user","text":"first","text":"second","at_ms":2}"#
            ),
            format!(
                "{header}\n{}\n",
                r#"{"type":"message","role":"user","role":"assistant","text":"hi","at_ms":2}"#
            ),
            // Repeated unknown key: serde drops both copies, so
            // the file states a field no reader can resolve.
            format!(
                "{header}\n{}\n",
                r#"{"type":"message","role":"user","text":"hi","at_ms":2,"note":"a","note":"b"}"#
            ),
            // Repeated call-record model inside a message.
            format!(
                "{header}\n{}\n",
                r#"{"type":"message","role":"assistant","text":"hi","at_ms":2,"call":{"role":"chat","model":"a","model":"b","system_bytes":1,"user_bytes":1,"completion_bytes":1,"latency_ms":1,"succeeded":true}}"#
            ),
        ];
        for case in &cases {
            std::fs::write(&path, case).unwrap();
            let error = load_conversation(&root, "chat-dup").unwrap_err();
            assert!(error.contains("duplicate"), "case {case}: {error}");
        }
        // Key-shaped text inside a message is content, not keys.
        std::fs::write(
            &path,
            format!(
                "{header}\n{}\n",
                r#"{"type":"message","role":"user","text":"{\"text\":\"x\",\"text\":\"y\"}","at_ms":2}"#
            ),
        )
        .unwrap();
        assert_eq!(
            load_conversation(&root, "chat-dup").unwrap().messages.len(),
            1
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn malformed_chat_lines_are_not_named_duplicate_keys() {
        // ADR-403: the duplicate-key scanner answers true for
        // malformed text by design (fail-closed), and its
        // contract is text serde already parsed. The chat
        // loader ran it before parsing, so a truncated or
        // non-JSON line was reported as duplicate keys and
        // sent the operator hunting a repeated field that
        // does not exist. Malformed names itself; a real
        // repeat still names the duplicate.
        let root = temp_root("malformed_not_duplicate");
        let conversation = Conversation::new("chat-malformed".to_string(), "T".to_string(), None);
        create_conversation(&root, &conversation).unwrap();
        let path = conversation_path(&root, "chat-malformed").unwrap();
        let header = r#"{"type":"conversation","id":"chat-malformed","title":"T","created_ms":1}"#;
        let cases = [
            (
                "not json\n".to_string(),
                "line 1 is not a conversation header",
            ),
            (
                format!("{header}\nnot json\n"),
                "line 2 is not a chat message",
            ),
            (
                format!("{header}\n{{\"type\":\"message\",\"text\":\"cut\n"),
                "line 2 is not a chat message",
            ),
        ];
        for (case, expected) in &cases {
            std::fs::write(&path, case).unwrap();
            let error = load_conversation(&root, "chat-malformed").unwrap_err();
            assert!(error.contains(expected), "case {case}: {error}");
            assert!(
                !error.contains("duplicate object keys"),
                "malformed must not be named duplicate: {error}"
            );
        }
        std::fs::write(
            &path,
            format!(
                "{header}\n{}\n",
                r#"{"type":"message","role":"user","text":"a","text":"b","at_ms":2}"#
            ),
        )
        .unwrap();
        let error = load_conversation(&root, "chat-malformed").unwrap_err();
        assert!(
            error.contains("duplicate object keys"),
            "real repeat: {error}"
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn unknown_fields_in_chat_lines_fail_closed() {
        // ADR-398: a field no reader binds was dropped
        // silently, so a typo'd `at_mss` beside a valid line
        // stated a timestamp that never landed and sync export
        // then erased the evidence. Every stated field must
        // bind, in the header, the message, and the nested
        // call record, like the receipt shape (ADR-305).
        let root = temp_root("unknown_fields");
        let conversation = Conversation::new("chat-unknown".to_string(), "T".to_string(), None);
        create_conversation(&root, &conversation).unwrap();
        let path = conversation_path(&root, "chat-unknown").unwrap();
        let header = r#"{"type":"conversation","id":"chat-unknown","title":"T","created_ms":1,"workspace_id":"ws-1"}"#;
        let message = r#"{"type":"message","role":"assistant","text":"hi","at_ms":2,"call":{"role":"chat","model":"m1","system_bytes":1,"user_bytes":1,"completion_bytes":1,"latency_ms":1,"succeeded":true}}"#;
        // Survivor: the honest full shape loads whole.
        std::fs::write(&path, format!("{header}\n{message}\n")).unwrap();
        let loaded = load_conversation(&root, "chat-unknown").unwrap();
        assert_eq!(loaded.workspace_id.as_deref(), Some("ws-1"));
        assert_eq!(loaded.messages.len(), 1);
        let cases = [
            // Unknown header field.
            format!(
                "{}\n{message}\n",
                r#"{"type":"conversation","id":"chat-unknown","title":"T","created_ms":1,"bogus":1}"#
            ),
            // Unknown message field.
            format!(
                "{header}\n{}\n",
                r#"{"type":"message","role":"user","text":"hi","at_ms":2,"bogus_field":123}"#
            ),
            // Typo'd timestamp beside the valid one: the stated
            // value must not vanish.
            format!(
                "{header}\n{}\n",
                r#"{"type":"message","role":"user","text":"hi","at_ms":2,"at_mss":999}"#
            ),
            // Unknown call-record field.
            format!(
                "{header}\n{}\n",
                r#"{"type":"message","role":"assistant","text":"hi","at_ms":2,"call":{"role":"chat","model":"m1","system_bytes":1,"user_bytes":1,"completion_bytes":1,"latency_ms":1,"succeeded":true,"cost":5}}"#
            ),
        ];
        for case in &cases {
            std::fs::write(&path, case).unwrap();
            let error = load_conversation(&root, "chat-unknown").unwrap_err();
            assert!(error.contains("unknown field"), "case {case}: {error}");
            // The list states the same refusal instead of
            // listing a partial conversation.
            let list = list_conversations(&root);
            assert!(list.conversations.is_empty(), "case {case}");
            assert_eq!(list.errors.len(), 1, "case {case}");
            assert!(list.errors[0].contains("unknown field"), "case {case}");
        }
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn incoherent_call_attribution_fails_closed() {
        // ADR-299: the call record is the measured wire call
        // behind an assistant reply or a system failure notice.
        // A user turn is never produced by a wire call, the
        // writer's role/model are single non-blank tokens, and
        // a failed attempt records zero completion bytes.
        let mut failed_with_completion = sample_call();
        failed_with_completion.succeeded = false;
        let mut blank_role = sample_call();
        blank_role.role = "  ".to_string();
        let mut spaced_role = sample_call();
        spaced_role.role = "chat role".to_string();
        let mut blank_model = sample_call();
        blank_model.model = String::new();
        let mut spaced_model = sample_call();
        spaced_model.model = "two words".to_string();
        let cases = [
            (
                ChatMessage::new(ChatRole::User, "hi").with_call(Some(sample_call())),
                "user",
            ),
            (
                ChatMessage::new(ChatRole::Assistant, "hi").with_call(Some(failed_with_completion)),
                "failed",
            ),
            (
                ChatMessage::new(ChatRole::Assistant, "hi").with_call(Some(blank_role)),
                "role",
            ),
            (
                ChatMessage::new(ChatRole::Assistant, "hi").with_call(Some(spaced_role)),
                "role",
            ),
            (
                ChatMessage::new(ChatRole::Assistant, "hi").with_call(Some(blank_model)),
                "model",
            ),
            (
                ChatMessage::new(ChatRole::Assistant, "hi").with_call(Some(spaced_model)),
                "model",
            ),
        ];
        for (message, needle) in &cases {
            let error = validate_message_shape(message).unwrap_err();
            assert!(error.contains(needle), "case {message:?}: {error}");
        }
        // Survivors: assistant + succeeded call, system notice
        // + failed call with zero completion, and no call at
        // all (offline/legacy) on any role.
        let mut failed = sample_call();
        failed.succeeded = false;
        failed.completion_bytes = 0;
        for message in [
            ChatMessage::new(ChatRole::Assistant, "hi").with_call(Some(sample_call())),
            ChatMessage::new(ChatRole::System, "failed").with_call(Some(failed)),
            ChatMessage::new(ChatRole::User, "hi"),
            ChatMessage::new(ChatRole::Assistant, "hi"),
        ] {
            validate_message_shape(&message).unwrap();
        }
        // The append boundary refuses the same shape, so it
        // never reaches disk through this store either.
        let root = temp_root("call_coherence");
        let conversation = Conversation::new("chat-call".to_string(), "T".to_string(), None);
        create_conversation(&root, &conversation).unwrap();
        assert!(append_message(
            &root,
            "chat-call",
            &ChatMessage::new(ChatRole::User, "hi").with_call(Some(sample_call())),
        )
        .is_err());
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn incoherent_conversation_chronology_fails_closed() {
        // ADR-301: appends stamp each message as it lands, so
        // a recorded thread's times never run backwards and
        // never predate the header; zero is the legacy
        // unknown, stated only before the first stamped turn.
        // A crafted file or bundle stating otherwise loaded
        // clean, with updated_ms (a max) masking the disorder
        // while the handoff and rail read turns in file order
        // as if that were the order they happened.
        let shaped = |created_ms: u64, stamps: &[u64]| {
            let mut conversation =
                Conversation::new("chat-chrono".to_string(), "T".to_string(), None);
            conversation.created_ms = created_ms;
            conversation.messages = stamps
                .iter()
                .map(|at_ms| {
                    let mut message = ChatMessage::new(ChatRole::User, "hi");
                    message.at_ms = *at_ms;
                    message
                })
                .collect();
            conversation
        };
        for (created, stamps, needle) in [
            (2_000, vec![1_000], "before"),
            (1_000, vec![3_000, 2_000], "backwards"),
            (1_000, vec![2_000, 0], "legacy"),
            (0, vec![2_000, 1_000], "backwards"),
        ] {
            let error = validate_conversation_shape(&shaped(created, &stamps)).unwrap_err();
            assert!(error.contains(needle), "error `{error}` must name {needle}");
        }
        // Survivors: equal stamps, a legacy zero prefix (or a
        // wholly legacy thread, header included), and an
        // empty thread.
        for (created, stamps) in [
            (1_000, vec![1_000, 1_000, 2_000]),
            (1_000, vec![0, 0, 2_000]),
            (0, vec![0, 0]),
            (0, vec![1_000, 2_000]),
            (1_000, vec![]),
        ] {
            validate_conversation_shape(&shaped(created, &stamps)).unwrap();
        }
        // The load boundary refuses the same shape, so a
        // crafted file never reaches the rail or a handoff.
        let root = temp_root("chronology");
        let dir = chats_dir(&root);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join("chat-chrono.jsonl"),
            "{\"type\":\"conversation\",\"id\":\"chat-chrono\",\"title\":\"T\",\"created_ms\":2000}\n\
             {\"type\":\"message\",\"role\":\"user\",\"text\":\"hi\",\"at_ms\":1000}\n",
        )
        .unwrap();
        assert!(load_conversation(&root, "chat-chrono").is_err());
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn append_binds_the_existing_conversation_and_create_drops_nothing() {
        // An append that reports success must leave a
        // conversation the load boundary accepts: appending
        // into a corrupt, empty, or renamed file, or stamping
        // a turn the recorded chronology refuses, used to
        // succeed and strand the new turn in a file no reader
        // could load. A create carrying messages dropped them
        // silently, writing the header alone.
        let root = temp_root("append_binds");
        let dir = chats_dir(&root);
        std::fs::create_dir_all(&dir).unwrap();
        let stamped = |at_ms: u64| {
            let mut message = ChatMessage::new(ChatRole::User, "hi");
            message.at_ms = at_ms;
            message
        };
        for (id, raw) in [
            ("chat-corrupt", "not json\n"),
            ("chat-empty", ""),
            (
                "chat-renamed",
                "{\"type\":\"conversation\",\"id\":\"chat-other\",\"title\":\"T\",\"created_ms\":1000}\n",
            ),
        ] {
            let path = dir.join(format!("{id}.jsonl"));
            std::fs::write(&path, raw).unwrap();
            assert!(
                append_message(&root, id, &stamped(2_000)).is_err(),
                "append into {id} must refuse"
            );
            assert_eq!(
                std::fs::read_to_string(&path).unwrap(),
                raw,
                "a refused append leaves {id} byte-identical"
            );
        }

        let mut conversation = Conversation::new("chat-chrono".to_string(), "T".to_string(), None);
        conversation.created_ms = 1_000;
        create_conversation(&root, &conversation).unwrap();
        append_message(&root, "chat-chrono", &stamped(2_000)).unwrap();
        let path = conversation_path(&root, "chat-chrono").unwrap();
        let before = std::fs::read_to_string(&path).unwrap();
        for at_ms in [1_500, 0] {
            assert!(
                append_message(&root, "chat-chrono", &stamped(at_ms)).is_err(),
                "append at {at_ms} after 2000 must refuse"
            );
            assert_eq!(std::fs::read_to_string(&path).unwrap(), before);
        }
        // Equal stamps and a later stamp still append.
        append_message(&root, "chat-chrono", &stamped(2_000)).unwrap();
        append_message(&root, "chat-chrono", &stamped(3_000)).unwrap();
        assert_eq!(
            load_conversation(&root, "chat-chrono")
                .unwrap()
                .messages
                .len(),
            3
        );

        // A turn predating the header refuses the same way.
        let mut early = Conversation::new("chat-early".to_string(), "T".to_string(), None);
        early.created_ms = 5_000;
        create_conversation(&root, &early).unwrap();
        assert!(append_message(&root, "chat-early", &stamped(4_000)).is_err());

        // Create writes the header alone, so messages handed
        // to it would vanish: refuse instead of dropping.
        let mut carrying = Conversation::new("chat-carrying".to_string(), "T".to_string(), None);
        carrying.messages.push(stamped(2_000));
        assert!(create_conversation(&root, &carrying).is_err());
        assert!(!conversation_path(&root, "chat-carrying").unwrap().exists());

        // A batch is judged whole: a backwards second turn
        // refuses both, and a batch that would grow the file
        // past the conversation cap writes nothing instead of
        // leaving an unloadable over-cap thread.
        let mut batch = Conversation::new("chat-batch".to_string(), "T".to_string(), None);
        batch.created_ms = 1_000;
        create_conversation(&root, &batch).unwrap();
        let batch_path = conversation_path(&root, "chat-batch").unwrap();
        let header_only = std::fs::read_to_string(&batch_path).unwrap();
        assert!(append_messages(&root, "chat-batch", &[stamped(3_000), stamped(2_000)]).is_err());
        assert_eq!(std::fs::read_to_string(&batch_path).unwrap(), header_only);
        let huge: Vec<ChatMessage> = (0..17)
            .map(|i| {
                let mut message =
                    ChatMessage::new(ChatRole::User, "x".repeat(CONVERSATION_MESSAGE_MAX_BYTES));
                message.at_ms = 2_000 + i;
                message
            })
            .collect();
        let error = append_messages(&root, "chat-batch", &huge).unwrap_err();
        assert!(error.contains("cap"), "{error}");
        assert_eq!(std::fs::read_to_string(&batch_path).unwrap(), header_only);
        append_messages(&root, "chat-batch", &[stamped(2_000), stamped(3_000)]).unwrap();
        assert_eq!(
            load_conversation(&root, "chat-batch")
                .unwrap()
                .messages
                .len(),
            2
        );
        let _ = std::fs::remove_dir_all(&root);
    }
    #[test]
    fn bounded_chat_document_fits_budget_counts_omission_and_keeps_small_exact() {
        // ADR-638: a default chat read was unbounded (seeded
        // fixture on the shipped binary: chat_show text
        // 112,989 bytes, chat_list text 34,042). The bounded
        // document fits 8192 pretty-printed bytes, keeps the
        // newest message / newest conversation, reconciles
        // its shown counts, counts every omission, and names
        // the exact retrieval; a small document is unchanged.
        let messages: Vec<serde_json::Value> = (0..200)
            .map(|i| {
                serde_json::json!({
                    "role": if i % 2 == 0 { "user" } else { "assistant" },
                    "text": format!("message {i} {}", "x".repeat(480)),
                    "at_ms": i,
                })
            })
            .collect();
        let show = serde_json::json!({
            "id": "chat-census",
            "title": "census",
            "messages": messages,
            "messages_total": 200,
            "messages_shown": 200,
        });
        let bounded = bounded_chat_document(show.clone(), "full:true exact");
        let bytes = serde_json::to_string_pretty(&bounded).unwrap().len();
        assert!(
            bytes <= CHAT_DOCUMENT_MAX_BYTES,
            "bounded show {bytes} bytes"
        );
        assert_eq!(bounded["id"], "chat-census");
        assert_eq!(bounded["messages_total"], 200);
        assert_eq!(
            bounded["messages_shown"].as_u64().unwrap() as usize,
            bounded["messages"].as_array().unwrap().len()
        );
        assert!(
            bounded["messages"].as_array().unwrap().last().unwrap()["text"]
                .as_str()
                .unwrap()
                .starts_with("message 199 "),
            "newest message survives: {bounded}"
        );
        assert_eq!(bounded["document_budget_bytes"], CHAT_DOCUMENT_MAX_BYTES);
        assert_eq!(
            bounded["document_full_bytes"].as_u64().unwrap() as usize,
            serde_json::to_string_pretty(&show).unwrap().len()
        );
        assert_eq!(bounded["document_full"], "full:true exact");
        assert!(
            bounded["document_omitted"]["messages"]["dropped"]
                .as_u64()
                .unwrap()
                > 0,
            "{bounded}"
        );

        let rows: Vec<serde_json::Value> = (0..50)
            .map(|i| {
                serde_json::json!({
                    "id": format!("chat-{i:03}"),
                    "title": "t".repeat(500),
                    "created_ms": 1000 + i,
                    "updated_ms": 1000 + i,
                    "user_turns": 1,
                    "messages": 1,
                    "workspace_id": null,
                })
            })
            .collect();
        let list = serde_json::json!({
            "conversations": rows,
            "total": 201,
            "shown": 50,
            "omitted": 151,
            "errors": ["e".repeat(600)],
        });
        let bounded = bounded_chat_document(list, "full:true exact");
        let bytes = serde_json::to_string_pretty(&bounded).unwrap().len();
        assert!(
            bytes <= CHAT_DOCUMENT_MAX_BYTES,
            "bounded list {bytes} bytes"
        );
        assert_eq!(bounded["conversations"][0]["id"], "chat-000");
        assert_eq!(
            bounded["shown"].as_u64().unwrap() as usize,
            bounded["conversations"].as_array().unwrap().len()
        );
        assert_eq!(
            bounded["omitted"].as_u64().unwrap(),
            201 - bounded["shown"].as_u64().unwrap()
        );
        assert!(
            bounded["document_omitted"]["conversations"]["dropped"]
                .as_u64()
                .unwrap()
                > 0,
            "{bounded}"
        );

        // One huge newest message sheds text bytes, never the
        // message identity, and still fits.
        let huge = serde_json::json!({
            "id": "chat-huge",
            "title": "huge",
            "messages": [{"role": "assistant", "text": "y".repeat(20_000), "at_ms": 7}],
            "messages_total": 1,
            "messages_shown": 1,
        });
        let bounded = bounded_chat_document(huge, "full:true exact");
        assert!(
            serde_json::to_string_pretty(&bounded).unwrap().len() <= CHAT_DOCUMENT_MAX_BYTES,
            "{bounded}"
        );
        assert_eq!(bounded["messages"][0]["role"], "assistant");
        assert!(
            bounded["document_omitted"]["messages.text"]["dropped"]
                .as_u64()
                .unwrap()
                > 0,
            "{bounded}"
        );

        let small = serde_json::json!({"id": "chat-small", "messages": []});
        assert_eq!(bounded_chat_document(small.clone(), "full"), small);
    }
}
