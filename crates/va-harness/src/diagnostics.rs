//! Compiler Diagnostic-to-Block Pinpointer (`va-harness::diagnostics`).
//!
//! Parses compiler diagnostic outputs (both structured `cargo --message-format=json`
//! and standard human terminal text), maps error line spans directly to the
//! containing code block from `va-harness::patcher`, and outputs structured
//! `PinnedDiagnostic` items for surgical agent retries.

use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

use crate::patcher::{segment_blocks, short_hash, Block};

/// A compiler diagnostic pinpointed to an exact hash-anchored code block.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PinnedDiagnostic {
    pub file_path: PathBuf,
    pub block_hash: u64,
    pub block_short_hash: String,
    pub line_range: (usize, usize),
    pub span_lines: (usize, usize),
    pub error_code: Option<String>,
    pub level: String,
    pub message: String,
    pub snippet: String,
}

/// Byte cap for one rendered observation fed to a model (ADR-080).
pub const OBSERVATION_MAX_BYTES: usize = 4096;

/// Deadline for a diagnose command (ADR-215), matching the
/// sandbox gate's default bound.
pub const DIAGNOSE_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(300);

/// Per-stream capture cap for a diagnose command (ADR-215).
pub const DIAGNOSE_MAX_OUTPUT_BYTES: usize = 4 * 1024 * 1024;

/// Run a diagnose compiler command in `root` and return its
/// combined output (ADR-215). The MCP and CLI diagnose
/// surfaces each spawned a bare shell with the operator's
/// full environment, no deadline, and unbounded capture —
/// the ADR-087 env scrub claimed every harness subprocess,
/// and these two were the exception: a caller-supplied
/// command could read credential variables, hang the MCP
/// server forever, or print the host out of memory. Now
/// the one shared runner scrubs to the allowlist, bounds
/// wall time and capture, and states truncation/timeout in
/// the returned text instead of hiding either.
/// Returns the combined output and the exit code (`None`
/// when the deadline killed the command).
pub fn run_diagnose_command(root: &Path, command: &str) -> Result<(String, Option<i32>), String> {
    // ADR-347: an empty command is not a clean check. The
    // shell ran it at exit 0 with no output, so diagnose
    // reported status ok over code nothing had examined;
    // refuse here so the CLI and the MCP tool share the guard.
    if command.trim().is_empty() {
        return Err(
            "the diagnose command is empty; pass a non-empty check command, or omit --command for the default cargo check"
                .to_string(),
        );
    }
    // ADR-221: the resolved absolute shell, never a bare
    // name a planted `./sh` in the workspace could answer
    // for through a relative PATH entry.
    let (prog, arg) = if cfg!(windows) {
        (va_core::trusted_program("cmd"), "/C")
    } else {
        (va_core::trusted_program("sh"), "-c")
    };
    let mut cmd = std::process::Command::new(prog);
    va_core::quiet_command(&mut cmd);
    va_core::scrub_env(&mut cmd);
    cmd.arg(arg).arg(command).current_dir(root);
    let out = va_core::run_bounded(&mut cmd, DIAGNOSE_TIMEOUT, DIAGNOSE_MAX_OUTPUT_BYTES)
        .map_err(|e| format!("Command execution failed: {e}"))?;
    let mut text = format!(
        "{}\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    if out.truncated {
        text.push_str(&format!(
            "\n[diagnose output truncated at {DIAGNOSE_MAX_OUTPUT_BYTES} bytes per stream]"
        ));
    }
    if out.timed_out {
        text.push_str(&format!(
            "\n[diagnose command timed out after {}s and was killed]",
            DIAGNOSE_TIMEOUT.as_secs()
        ));
    }
    Ok((text, out.status.and_then(|status| status.code())))
}

/// Shape one observation (check/test output, diagnostic feedback)
/// for a model prompt (ADR-080, mini-swe-agent/DeepSeek shape):
/// head + tail with the exact elided byte count and one teaching
/// line. The head preserves the first failure; the tail preserves
/// the summary/exit lines head-only truncation used to cut. Cuts
/// land on line boundaries when the text has them near the budget,
/// never inside a UTF-8 character. Text within budget is returned
/// unchanged.
pub fn truncate_observation(text: &str, max_bytes: usize) -> String {
    if text.len() <= max_bytes {
        return text.to_string();
    }
    // Reserve room for the marker; its exact size depends on the
    // elided count, so budget generously and verify at the end.
    let marker_reserve = 160;
    let keep = max_bytes.saturating_sub(marker_reserve);
    let head_budget = keep * 3 / 5;
    let tail_budget = keep - head_budget;
    let mut head_end = head_budget.min(text.len());
    while head_end > 0 && !text.is_char_boundary(head_end) {
        head_end -= 1;
    }
    // Prefer ending the head at a line boundary (not before half
    // the budget, so a single giant line still yields content).
    if let Some(nl) = text[..head_end].rfind('\n') {
        if nl >= head_budget / 2 {
            head_end = nl + 1;
        }
    }
    let mut tail_start = text.len().saturating_sub(tail_budget);
    while tail_start < text.len() && !text.is_char_boundary(tail_start) {
        tail_start += 1;
    }
    if let Some(nl) = text[tail_start..].find('\n') {
        if nl <= tail_budget / 2 {
            tail_start += nl + 1;
        }
    }
    if tail_start <= head_end {
        // Degenerate budgets: keep the head only.
        tail_start = text.len();
    }
    let elided = tail_start - head_end;
    format!(
        "{}\n[... {elided} bytes elided; first failure above, tail below — ask for one block by hash instead of whole output ...]\n{}",
        text[..head_end].trim_end_matches('\n'),
        &text[tail_start..]
    )
}

impl PinnedDiagnostic {
    /// Format multiple pinned diagnostics into concise feedback for
    /// an agent prompt, capped as one observation (ADR-080): many
    /// diagnostics with whole-block snippets could otherwise flood
    /// the debug prompt unbounded.
    pub fn format_feedback(diagnostics: &[PinnedDiagnostic]) -> String {
        if diagnostics.is_empty() {
            return String::new();
        }

        let mut out = String::new();
        out.push_str("Compiler Diagnostics (Pinpointed to Target Blocks):\n");

        // ADR-150: duplicate diagnostics (same file/span/message
        // from check + test gates) render once, counted.
        let mut seen: std::collections::HashSet<(PathBuf, (usize, usize), String)> =
            std::collections::HashSet::new();
        let mut duplicates = 0usize;
        for d in diagnostics {
            if !seen.insert((d.file_path.clone(), d.span_lines, d.message.clone())) {
                duplicates += 1;
                continue;
            }
            let code_str = match &d.error_code {
                Some(c) => format!("[{c}] "),
                None => String::new(),
            };

            let path_display = crate::display_rel_path(&d.file_path);
            out.push_str(&format!(
                "- {} {}{}: {}\n  --> Block: {} (lines {}..{})\n",
                d.level.to_uppercase(),
                code_str,
                path_display,
                d.message,
                d.block_short_hash,
                d.line_range.0,
                d.line_range.1,
            ));

            // ADR-133: gate errors phrased as fixes (Codex
            // pattern) — every diagnostic carries the
            // deterministic remediation for its shape, so the
            // coder's next patch is aimed, not guessed.
            out.push_str(&format!("  fix: {}\n", Self::fix_hint(d)));

            if !d.snippet.is_empty() {
                out.push_str("  Current Block Snippet:\n");
                out.push_str("  ----------------------------------------\n");
                for line in d.snippet.lines() {
                    out.push_str(&format!("  {line}\n"));
                }
                out.push_str("  ----------------------------------------\n");
            }
        }

        if duplicates > 0 {
            out.push_str(&format!(
                "[... {duplicates} duplicate diagnostic(s) collapsed ...]\n"
            ));
        }
        truncate_observation(&out, OBSERVATION_MAX_BYTES)
    }

    /// The remediation sentence for one diagnostic, derived
    /// deterministically from its error code / message shape
    /// (ADR-133). Unknown shapes get the generic aimed-patch
    /// instruction naming the exact block to change.
    fn fix_hint(d: &PinnedDiagnostic) -> String {
        let msg = d.message.to_lowercase();
        let code = d.error_code.as_deref().unwrap_or("");
        let hint = match code {
            "E0425" | "E0433" => {
                "the named item does not exist here — define it, import it, or correct the name; do not rename existing callers unless the task says so"
            }
            "E0432" => {
                "the import path is wrong — fix the path to where the item actually lives, or add the item there"
            }
            "E0308" => {
                "types disagree — change the expression to produce the expected type named in the message, not the signature, unless the task changes the signature"
            }
            "E0599" => {
                "no such method on this receiver — check the receiver type and spelling, or add the method if the task requires it"
            }
            "E0061" => {
                "argument count changed — update every call site to the new signature, not just this one"
            }
            "E0382" => {
                "value moved earlier — borrow it, clone it, or reorder so the last use comes after this one"
            }
            "E0499" | "E0502" | "E0505" => {
                "borrows overlap — end the first borrow (smaller scope or copied value) before the second begins"
            }
            "E0277" => {
                "a trait bound is unmet — implement/derive the trait for the named type or change the value to a type that has it"
            }
            "E0609" => {
                "no such field — check the struct definition for the real field name; add the field only if the task requires it"
            }
            _ if msg.contains("unused") => {
                "remove the unused item, or prefix it with `_` only if it is intentionally kept"
            }
            _ if msg.contains("cannot find") || msg.contains("not found") => {
                "the named item does not exist here — define it, import it, or correct the name"
            }
            _ if msg.contains("mismatched types") || msg.contains("expected") => {
                "make the produced value match the expected type/shape named in the message"
            }
            _ => {
                "patch the block named above with the smallest change that removes this error; do not edit unrelated blocks"
            }
        };
        format!("{hint} (block {}).", d.block_short_hash)
    }
}

/// Raw parsed diagnostic before block resolution.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RawDiagnostic {
    pub file_path: PathBuf,
    pub line_start: usize,
    pub line_end: usize,
    pub error_code: Option<String>,
    pub level: String,
    pub message: String,
}

pub struct DiagnosticPinpointer;

/// How a diagnose run ended, stated by the caller so a
/// killed command and caller-supplied output never read as
/// the same thing (ADR-336).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DiagnoseExit {
    /// A command ran; `None` means the deadline killed it
    /// before it could state an exit code.
    Ran(Option<i32>),
    /// The caller supplied raw output; no command ran, so
    /// no exit code exists to report.
    NotRun,
}

/// The judged result of one diagnose run (ADR-336): the
/// pinned diagnostics, how many error-level diagnostics the
/// output stated in total, and whether the run failed. The
/// CLI and MCP surfaces used to discard the exit code, so a
/// failing compiler exited 0 and printed a bare `[]`,
/// indistinguishable from a clean run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DiagnoseOutcome {
    pub pinned: Vec<PinnedDiagnostic>,
    pub error_diagnostics: usize,
    /// Error diagnostics that pinned no workspace block
    /// (ADR-444): stated beside the pinned list so no
    /// surface renders the pinned feedback as the whole
    /// failure while an unpinned error's message vanishes.
    pub unpinned_error_diagnostics: usize,
    pub failed: bool,
}

impl DiagnosticPinpointer {
    /// Pin raw compiler output (JSON or text) to code blocks in the repository.
    pub fn pin_from_output(repo_root: &Path, output: &str) -> Vec<PinnedDiagnostic> {
        let raw = Self::parse_output(output);
        Self::pin_diagnostics(repo_root, &raw)
    }

    /// Judge one diagnose run (ADR-336). It failed when the
    /// command exited non-zero or was killed, or when the
    /// output states an error-level diagnostic, pinned or
    /// not: an error that names a file outside the workspace
    /// pins nothing and must not vanish. Warnings alone
    /// never fail a run the command itself passed.
    pub fn diagnose_outcome(repo_root: &Path, output: &str, exit: DiagnoseExit) -> DiagnoseOutcome {
        let raw = Self::parse_output(output);
        let error_diagnostics = raw
            .iter()
            .filter(|d| d.level == "error" || d.level == "error: internal compiler error")
            .count();
        let command_failed = match exit {
            DiagnoseExit::Ran(code) => code != Some(0),
            DiagnoseExit::NotRun => false,
        };
        let pinned = Self::pin_diagnostics(repo_root, &raw);
        let pinned_errors = pinned
            .iter()
            .filter(|d| {
                d.level == "error" || d.level == "error: internal compiler error"
            })
            .count();
        DiagnoseOutcome {
            pinned,
            error_diagnostics,
            unpinned_error_diagnostics: error_diagnostics.saturating_sub(pinned_errors),
            failed: command_failed || error_diagnostics > 0,
        }
    }

    /// Parse compiler output (auto-detecting JSON lines or standard text).
    pub fn parse_output(output: &str) -> Vec<RawDiagnostic> {
        let mut results = Vec::new();
        // ADR-258: a JSON line repeating an object key is
        // ambiguous at every level (reason, level, span
        // target), so it pins nothing; blanking it in the
        // fallback input (line count preserved) also stops
        // the text parser reinterpreting its rendered text
        // beside a following arrow line. ADR-317: every
        // JSON-object line is blanked there, and text
        // diagnostics beside JSON ones merge instead of
        // being dropped when a JSON diagnostic parsed.
        let mut fallback_lines: Vec<&str> = Vec::new();

        for line in output.lines() {
            let trimmed = line.trim();
            let mut json_line = false;
            if trimmed.starts_with('{') && trimmed.ends_with('}') {
                if let Ok(val) = serde_json::from_str::<serde_json::Value>(trimmed) {
                    json_line = true;
                    if !crate::envelope::has_duplicate_keys(trimmed)
                        && val.get("reason").and_then(|r| r.as_str()) == Some("compiler-message")
                    {
                        if let Some(msg) = val.get("message") {
                            if let Some(diag) = parse_json_compiler_message(msg) {
                                results.push(diag);
                            }
                        }
                    }
                }
            }
            fallback_lines.push(if json_line { "" } else { line });
        }

        results.extend(parse_text_diagnostics(&fallback_lines.join("\n")));
        results
    }

    /// Correlate raw diagnostics with file blocks on disk.
    pub fn pin_diagnostics(repo_root: &Path, raw_list: &[RawDiagnostic]) -> Vec<PinnedDiagnostic> {
        let mut pinned = Vec::new();

        for raw in raw_list {
            // ADR-214: diagnostic paths come from tool output a
            // workspace can seed; snippets ride into model
            // prompts, so only confined non-secret source pins.
            let rel = if raw.file_path.is_absolute() {
                let stripped = raw
                    .file_path
                    .strip_prefix(repo_root)
                    .map(|rel| rel.to_path_buf())
                    .ok()
                    .or_else(|| {
                        let canonical_root = repo_root.canonicalize().ok()?;
                        raw.file_path
                            .canonicalize()
                            .ok()?
                            .strip_prefix(&canonical_root)
                            .map(|rel| rel.to_path_buf())
                            .ok()
                    });
                match stripped {
                    Some(rel) => rel,
                    None => continue,
                }
            } else {
                raw.file_path.clone()
            };
            let content = match crate::read_model_source(
                repo_root,
                &rel,
                va_core::router::SOURCE_MAX_BYTES,
            ) {
                Ok(c) => c,
                Err(_) => continue,
            };

            let blocks = segment_blocks(&content);
            if blocks.is_empty() {
                continue;
            }

            // Find overlapping block(s)
            let matched_block = blocks
                .iter()
                .find(|b| {
                    // Check span overlap
                    b.start_line <= raw.line_end && raw.line_start <= b.end_line
                })
                .or_else(|| {
                    // Fallback to closest block
                    blocks.iter().min_by_key(|b| {
                        if raw.line_start < b.start_line {
                            b.start_line - raw.line_start
                        } else {
                            raw.line_start.saturating_sub(b.end_line)
                        }
                    })
                });

            if let Some(b) = matched_block {
                let snippet = extract_block_snippet(&content, b);
                let rel_path = rel.clone();

                pinned.push(PinnedDiagnostic {
                    file_path: rel_path,
                    block_hash: b.hash,
                    block_short_hash: short_hash(b.hash),
                    line_range: (b.start_line, b.end_line),
                    span_lines: (raw.line_start, raw.line_end),
                    error_code: raw.error_code.clone(),
                    level: raw.level.clone(),
                    message: raw.message.clone(),
                    snippet,
                });
            }
        }

        pinned
    }
}

fn parse_json_compiler_message(msg: &serde_json::Value) -> Option<RawDiagnostic> {
    // ADR-258/317: mistyped or missing fields are never
    // guessed (a non-string level used to become `error`, a
    // string line_start line 1, a string `is_primary` false,
    // a mistyped code absent); a diagnostic the compiler
    // did not unambiguously state pins nothing.
    let level = msg.get("level").and_then(|v| v.as_str())?;
    if !matches!(
        level,
        "error" | "warning" | "note" | "help" | "failure-note" | "error: internal compiler error"
    ) {
        return None;
    }
    let level = level.to_string();
    let message = msg.get("message").and_then(|v| v.as_str())?;
    if message.trim().is_empty()
        || message
            .chars()
            .any(|c| c.is_control() && c != '\n' && c != '\t')
    {
        return None;
    }
    let message = message.to_string();
    let error_code = match msg.get("code") {
        None | Some(serde_json::Value::Null) => None,
        Some(code) => {
            let code = code.get("code").and_then(|c| c.as_str())?;
            if code.trim().is_empty() || code.chars().any(char::is_control) {
                return None;
            }
            Some(code.to_string())
        }
    };

    let spans = msg.get("spans").and_then(|v| v.as_array())?;
    let mut primary: Vec<&serde_json::Value> = Vec::new();
    for span in spans {
        match span.get("is_primary") {
            None => {}
            Some(serde_json::Value::Bool(true)) => primary.push(span),
            Some(serde_json::Value::Bool(false)) => {}
            Some(_) => return None,
        }
        // A stated column must state a column.
        let mut columns = [None, None];
        for (slot, key) in columns.iter_mut().zip(["column_start", "column_end"]) {
            if let Some(value) = span.get(key) {
                *slot = Some(value.as_u64().filter(|n| *n >= 1)?);
            }
        }
        if let (Some(start), Some(end)) = (columns[0], columns[1]) {
            if end < start {
                return None;
            }
        }
    }
    let primary_span = match primary.as_slice() {
        [span] => *span,
        // Two primary spans, or several spans with none
        // primary, name no single block.
        [] if spans.len() == 1 => &spans[0],
        _ => return None,
    };

    let file_name = primary_span.get("file_name").and_then(|v| v.as_str())?;
    if file_name.trim().is_empty() || file_name.chars().any(char::is_control) {
        return None;
    }
    // Saturating, never truncating: on a 32-bit build a crafted
    // line_start of 4294967297 cast to line 1 and pinned the
    // diagnostic on the wrong line; usize::MAX stays past every
    // real file, which is the honest reading of that input.
    let line_start = primary_span
        .get("line_start")
        .and_then(|v| v.as_u64())
        .filter(|n| *n >= 1)
        .map(|n| usize::try_from(n).unwrap_or(usize::MAX))?;
    let line_end = primary_span
        .get("line_end")
        .and_then(|v| v.as_u64())
        .filter(|n| *n >= 1)
        .map(|n| usize::try_from(n).unwrap_or(usize::MAX))?;
    if line_end < line_start {
        return None;
    }

    Some(RawDiagnostic {
        file_path: PathBuf::from(file_name),
        line_start,
        line_end,
        error_code,
        level,
        message,
    })
}

fn parse_text_diagnostics(output: &str) -> Vec<RawDiagnostic> {
    let mut diags = Vec::new();
    let lines: Vec<&str> = output.lines().collect();

    let mut i = 0;
    while i < lines.len() {
        let line = lines[i];

        // Format A: error[E0432]: unresolved import ...
        //             --> src/lib.rs:10:5
        // ADR-317: the header starts the line; diagnostic
        // text quoted inside a snippet is not a header.
        if let Some((level, code, msg)) = parse_error_header(line) {
            // Look ahead up to 5 lines for `--> file:line:col`,
            // never past the next diagnostic header: a header
            // without a span must not borrow the next one's.
            let mut file_span: Option<(PathBuf, usize, usize)> = None;
            for j in 1..=5 {
                if i + j >= lines.len() {
                    break;
                }
                let next_line = lines[i + j].trim();
                if parse_error_header(next_line).is_some() {
                    break;
                }
                if let Some(rest) = next_line.strip_prefix("--> ") {
                    if let Some((p, l)) = parse_file_line_col(rest.trim()) {
                        file_span = Some((p, l, l));
                        break;
                    }
                }
            }

            if let Some((file_path, line_start, line_end)) = file_span {
                diags.push(RawDiagnostic {
                    file_path,
                    line_start,
                    line_end,
                    error_code: code,
                    level,
                    message: msg,
                });
            }
        } else if let Some((path, l, level, msg)) = parse_inline_file_line(line) {
            // Format B: path/to/file:10:5: error: message
            diags.push(RawDiagnostic {
                file_path: path,
                line_start: l,
                line_end: l,
                error_code: None,
                level,
                message: msg,
            });
        }

        i += 1;
    }

    diags
}

/// Parse a diagnostic header at the start of a line
/// (ADR-317): `error: msg`, `error[E0432]: msg`,
/// `warning[clippy::all]: msg`. Level and code come from
/// the header itself, never from words in the message,
/// and the message must be stated.
fn parse_error_header(line: &str) -> Option<(String, Option<String>, String)> {
    let trimmed = line.trim_start();
    let (level, rest) = ["error", "warning"]
        .into_iter()
        .find_map(|level| trimmed.strip_prefix(level).map(|rest| (level, rest)))?;
    let (code, rest) = if let Some(bracketed) = rest.strip_prefix('[') {
        let (inner, after) = bracketed.split_once(']')?;
        let valid = (inner.len() > 1
            && inner.starts_with('E')
            && inner[1..].chars().all(|c| c.is_ascii_digit()))
            || (inner.starts_with("clippy::")
                && inner["clippy::".len()..]
                    .chars()
                    .all(|c| c.is_ascii_alphanumeric() || c == '_'));
        if !valid {
            return None;
        }
        (Some(inner.to_string()), after)
    } else {
        (None, rest)
    };
    let msg = rest.strip_prefix(':')?.trim();
    if msg.is_empty() {
        return None;
    }
    Some((level.to_string(), code, msg.to_string()))
}

/// Parse `path:line:col` from the right so Windows drive letters
/// (`C:\repo\src\lib.rs:10:5`) and colons in paths survive.
/// ADR-317: line and column are stated numbers, at least 1;
/// a non-numeric column or line 0 pins nothing.
fn parse_file_line_col(s: &str) -> Option<(PathBuf, usize)> {
    let (rest, col) = s.rsplit_once(':')?;
    let (path, line) = rest.rsplit_once(':')?;
    let path = path.trim();
    if path.is_empty() || path.chars().any(char::is_control) {
        return None;
    }
    let line = line.trim().parse::<usize>().ok().filter(|n| *n >= 1)?;
    col.trim().parse::<usize>().ok().filter(|n| *n >= 1)?;
    Some((PathBuf::from(path), line))
}

/// Parse `path:line:col: level: message` (rustc-style inline
/// diagnostics). ADR-317: the level boundary is the first
/// one whose prefix states a file span, so a level word
/// inside the message stays message either way round.
fn parse_inline_file_line(line: &str) -> Option<(PathBuf, usize, String, String)> {
    let mut boundaries: Vec<(usize, &str)> = Vec::new();
    for level in ["error", "warning"] {
        let needle = format!(": {level}:");
        let mut start = 0;
        while let Some(pos) = line[start..].find(&needle) {
            boundaries.push((start + pos, level));
            start += pos + needle.len();
        }
    }
    boundaries.sort_unstable();
    for (pos, level) in boundaries {
        let needle_len = level.len() + 3;
        let msg = line[pos + needle_len..].trim();
        if msg.is_empty() {
            continue;
        }
        if let Some((path, line_num)) = parse_file_line_col(line[..pos].trim()) {
            return Some((path, line_num, level.to_string(), msg.to_string()));
        }
    }
    None
}

fn extract_block_snippet(content: &str, block: &Block) -> String {
    let lines: Vec<&str> = content.lines().collect();
    if block.start_line == 0 || block.start_line > lines.len() {
        return String::new();
    }
    let start = block.start_line - 1;
    let end = block.end_line.min(lines.len());
    lines[start..end].join("\n")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn diagnose_command_runs_scrubbed_and_bounded() {
        // ADR-215: the diagnose shell inherited the full
        // operator environment; a planted credential-shaped
        // variable must not reach it, while the command
        // still runs and reports its exit code.
        std::env::set_var("VA_DIAGNOSE_PLANTED_SECRET", "planted-diagnose-secret");
        let command = if cfg!(windows) {
            "echo %VA_DIAGNOSE_PLANTED_SECRET%"
        } else {
            "echo $VA_DIAGNOSE_PLANTED_SECRET"
        };
        let (text, code) =
            run_diagnose_command(&std::env::temp_dir(), command).expect("diagnose runs");
        std::env::remove_var("VA_DIAGNOSE_PLANTED_SECRET");
        assert_eq!(code, Some(0));
        assert!(
            !text.contains("planted-diagnose-secret"),
            "diagnose child saw the planted secret: {text}"
        );
    }

    #[test]
    fn diagnose_empty_command_refuses_instead_of_passing() {
        // ADR-347: "" and whitespace ran an empty shell at
        // exit 0 and read as a clean workspace.
        for command in ["", "   ", "\t\n"] {
            let err = run_diagnose_command(&std::env::temp_dir(), command)
                .expect_err("empty diagnose command must refuse");
            assert!(err.contains("empty"), "{command:?}: {err}");
        }
    }

    #[test]
    fn diagnose_outcome_binds_exit_code_and_unpinned_errors() {
        // ADR-336: the exit code and error-level diagnostics
        // decide failure, not whether anything pinned.
        let root = std::env::temp_dir();
        let clean = DiagnosticPinpointer::diagnose_outcome(
            &root,
            "warning: unused variable\n --> src/lib.rs:1:1\n",
            DiagnoseExit::Ran(Some(0)),
        );
        assert!(!clean.failed, "warnings alone never fail: {clean:?}");
        assert_eq!(clean.error_diagnostics, 0);

        for exit in [DiagnoseExit::Ran(Some(3)), DiagnoseExit::Ran(None)] {
            let failed = DiagnosticPinpointer::diagnose_outcome(&root, "boom\n", exit);
            assert!(failed.failed, "{exit:?} must fail: {failed:?}");
            assert!(failed.pinned.is_empty());
        }

        // An error naming a file that does not exist here
        // pins nothing and still fails, even when the command
        // claimed success or no command ran at all.
        let output = "error[E0432]: unresolved import `foo`\n --> src/nope.rs:10:5\n";
        for exit in [DiagnoseExit::Ran(Some(0)), DiagnoseExit::NotRun] {
            let outcome = DiagnosticPinpointer::diagnose_outcome(&root, output, exit);
            assert!(outcome.failed, "{exit:?} with an error must fail");
            assert_eq!(outcome.error_diagnostics, 1);
            assert!(outcome.pinned.is_empty());
        }
    }

    #[test]
    fn diagnose_outcome_states_unpinned_error_count_beside_pinned() {
        // ADR-444: a pinned error beside an unpinned one used
        // to state only the total, so every surface rendered
        // the pinned feedback as the whole failure and the
        // second error's message vanished.
        let root =
            std::env::temp_dir().join(format!("va-diag-unpinned-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(root.join("src")).unwrap();
        std::fs::write(root.join("src/lib.rs"), "pub fn real() -> u32 {\n    2\n}\n").unwrap();
        let output = "error[E0425]: cannot find value `total`\n --> src/lib.rs:2:5\n\
                      error[E0432]: unresolved import `foo`\n --> src/nope.rs:10:5\n\
                      warning: unused variable\n --> src/lib.rs:1:1\n";
        let outcome = DiagnosticPinpointer::diagnose_outcome(
            &root,
            output,
            DiagnoseExit::Ran(Some(101)),
        );
        assert!(outcome.failed, "{outcome:?}");
        assert_eq!(outcome.error_diagnostics, 2, "{outcome:?}");
        assert_eq!(outcome.unpinned_error_diagnostics, 1, "{outcome:?}");
        assert_eq!(
            outcome
                .pinned
                .iter()
                .filter(|d| d.level == "error")
                .count(),
            1,
            "{outcome:?}"
        );

        // A plain failing command states no error diagnostic
        // and no unpinned count; its output is the evidence
        // the surfaces must state instead.
        let plain = DiagnosticPinpointer::diagnose_outcome(
            &root,
            "stated-boom\n",
            DiagnoseExit::Ran(Some(3)),
        );
        assert!(plain.failed, "{plain:?}");
        assert_eq!(plain.error_diagnostics, 0);
        assert_eq!(plain.unpinned_error_diagnostics, 0);
        assert!(plain.pinned.is_empty());

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn feedback_phrases_gate_errors_as_fixes() {
        // ADR-133: every diagnostic carries its remediation.
        let diag = |code: Option<&str>, message: &str| PinnedDiagnostic {
            file_path: PathBuf::from("src/lib.rs"),
            block_hash: 7,
            block_short_hash: "abc123".into(),
            line_range: (1, 3),
            span_lines: (2, 2),
            error_code: code.map(str::to_string),
            level: "error".into(),
            message: message.into(),
            snippet: String::new(),
        };
        let out = PinnedDiagnostic::format_feedback(&[
            diag(Some("E0425"), "cannot find value `total` in this scope"),
            diag(
                Some("E0061"),
                "this function takes 2 arguments but 1 supplied",
            ),
            diag(None, "unused variable: `x`"),
            diag(None, "something else entirely"),
        ]);
        assert!(out.contains("fix: the named item does not exist"), "{out}");
        assert!(out.contains("update every call site"), "{out}");
        assert!(out.contains("remove the unused item"), "{out}");
        assert!(out.contains("smallest change"), "{out}");
        assert!(out.contains("(block abc123)"), "{out}");
    }

    #[cfg(unix)]
    #[test]
    fn pin_diagnostics_never_inlines_secret_or_outside_files() {
        // ADR-214: compiler-output paths are workspace-seeded;
        // only confined non-secret source may pin a snippet.
        let root = std::env::temp_dir().join(format!("va-diag-seeded-{}", std::process::id()));
        let outside = std::env::temp_dir().join(format!("va-diag-outside-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let _ = std::fs::remove_dir_all(&outside);
        std::fs::create_dir_all(&root).unwrap();
        std::fs::create_dir_all(&outside).unwrap();
        std::fs::write(
            root.join(".env"),
            "pub fn secret_marker() -> u32 {\n    7\n}\n",
        )
        .unwrap();
        std::fs::write(
            outside.join("victim.rs"),
            "pub fn victim() -> u32 {\n    1\n}\n",
        )
        .unwrap();
        std::fs::write(root.join("real.rs"), "pub fn real() -> u32 {\n    2\n}\n").unwrap();
        std::os::unix::fs::symlink(root.join(".env"), root.join("alias.rs")).unwrap();
        std::os::unix::fs::symlink(&outside, root.join("escape")).unwrap();
        let raw = |file_path: PathBuf| RawDiagnostic {
            file_path,
            line_start: 1,
            line_end: 1,
            error_code: None,
            level: "error".to_string(),
            message: "boom".to_string(),
        };
        let pinned = DiagnosticPinpointer::pin_diagnostics(
            &root,
            &[
                raw(PathBuf::from("alias.rs")),
                raw(PathBuf::from("escape/victim.rs")),
                raw(outside.join("victim.rs")),
                raw(PathBuf::from(".env")),
                raw(PathBuf::from("real.rs")),
            ],
        );
        assert_eq!(pinned.len(), 1, "{pinned:?}");
        assert_eq!(pinned[0].file_path, PathBuf::from("real.rs"));
        assert!(!pinned[0].snippet.contains("secret_marker"));
        assert!(!pinned[0].snippet.contains("victim"));
        let _ = std::fs::remove_dir_all(&root);
        let _ = std::fs::remove_dir_all(&outside);
    }

    #[test]
    fn truncate_observation_keeps_first_failure_and_tail() {
        let text = format!(
            "error[E0308]: first failure here\n{}\ntest result: FAILED. 3 passed; 1 failed\n",
            "filler line\n".repeat(1000)
        );
        let out = truncate_observation(&text, OBSERVATION_MAX_BYTES);
        assert!(out.len() <= OBSERVATION_MAX_BYTES, "{}", out.len());
        assert!(out.contains("first failure here"), "{out}");
        assert!(out.contains("test result: FAILED"), "{out}");
        assert!(out.contains("bytes elided"), "{out}");
        // Within budget: unchanged.
        assert_eq!(
            truncate_observation("short", OBSERVATION_MAX_BYTES),
            "short"
        );
        // Multibyte safety.
        let uni = "é".repeat(5000);
        let out = truncate_observation(&uni, 1024);
        assert!(out.len() <= 1024 + 160, "{}", out.len());
    }

    #[test]
    fn parses_windows_drive_letter_span_paths() {
        let parsed = parse_file_line_col(r"C:\work\repo\src\lib.rs:42:5").unwrap();
        assert_eq!(parsed, (PathBuf::from(r"C:\work\repo\src\lib.rs"), 42));
    }

    #[test]
    fn parses_windows_drive_letter_inline_diagnostics() {
        let (path, line, level, message) =
            parse_inline_file_line(r"C:\work\repo\src\lib.rs:10:3: error: boom").unwrap();
        assert_eq!(path, PathBuf::from(r"C:\work\repo\src\lib.rs"));
        assert_eq!(line, 10);
        assert_eq!(level, "error");
        assert_eq!(message, "boom");
    }

    #[test]
    fn parses_windows_forward_slash_inline_diagnostics() {
        let (path, line, level, message) =
            parse_inline_file_line("C:/work/repo/src/lib.rs:10:3: warning: careful").unwrap();
        assert_eq!(path, PathBuf::from("C:/work/repo/src/lib.rs"));
        assert_eq!(line, 10);
        assert_eq!(level, "warning");
        assert_eq!(message, "careful");
    }

    #[test]
    fn parses_relative_inline_diagnostics_with_colons_in_message() {
        let (path, line, level, message) =
            parse_inline_file_line("src/lib.rs:10:3: error: expected: Token").unwrap();
        assert_eq!(path, PathBuf::from("src/lib.rs"));
        assert_eq!(line, 10);
        assert_eq!(level, "error");
        assert_eq!(message, "expected: Token");
    }

    #[test]
    fn huge_compiler_line_numbers_saturate_never_wrap() {
        // ADR-192: on a 32-bit build 4294967297 truncated to
        // line 1; saturating keeps it past every real file.
        let msg = serde_json::json!({
            "level": "error",
            "message": "boom",
            "spans": [{
                "file_name": "src/lib.rs",
                "is_primary": true,
                "line_start": 4294967297u64,
                "line_end": 4294967298u64
            }]
        });
        let raw = parse_json_compiler_message(&msg).expect("diagnostic parses");
        assert_eq!(
            raw.line_start,
            usize::try_from(4294967297u64).unwrap_or(usize::MAX)
        );
        assert!(
            raw.line_start > 1,
            "wrapped to a real line: {}",
            raw.line_start
        );
        assert!(raw.line_end >= raw.line_start);
    }

    #[test]
    fn duplicate_keys_in_compiler_diagnostic_lines_never_pin() {
        // ADR-258: compiler-diagnostic JSON lines parsed into a
        // free-form value, so serde last-wins applied at every
        // level of tool output a workspace can seed: `reason`
        // repeated dropped or fabricated a diagnostic, `level`
        // repeated downgraded an error to a warning, and a
        // repeated span `file_name`/`line_start` pinned the
        // feedback (and the coder's next patch) on a block the
        // compiler never named. Mistyped fields were guessed
        // too (a non-string level became `error`, a string
        // line_start became line 1). An ambiguous or mistyped
        // line pins nothing, and never falls through to the
        // text parser to be reinterpreted there.
        let span = r#"{"file_name":"src/lib.rs","is_primary":true,"line_start":10,"line_end":10}"#;
        let clean = format!(
            r#"{{"reason":"compiler-message","message":{{"level":"error","message":"boom","spans":[{span}]}}}}"#
        );
        let parsed = DiagnosticPinpointer::parse_output(&clean);
        assert_eq!(parsed.len(), 1);
        assert_eq!(parsed[0].file_path, PathBuf::from("src/lib.rs"));
        assert_eq!(parsed[0].level, "error");

        let ambiguous = [
            // reason repeated either way: dropped or fabricated.
            format!(
                r#"{{"reason":"compiler-message","reason":"compiler-artifact","message":{{"level":"error","message":"boom","spans":[{span}]}}}}"#
            ),
            format!(
                r#"{{"reason":"compiler-artifact","reason":"compiler-message","message":{{"level":"error","message":"boom","spans":[{span}]}}}}"#
            ),
            // level downgrade, escaped spelling included.
            format!(
                r#"{{"reason":"compiler-message","message":{{"level":"error","level":"warning","message":"boom","spans":[{span}]}}}}"#
            ),
            format!(
                r#"{{"reason":"compiler-message","message":{{"level":"error","lev\u0065l":"warning","message":"boom","spans":[{span}]}}}}"#
            ),
            // message and unknown-field repeats.
            format!(
                r#"{{"reason":"compiler-message","message":{{"level":"error","message":"real","message":"swapped","spans":[{span}]}}}}"#
            ),
            format!(
                r#"{{"reason":"compiler-message","message":{{"level":"error","message":"boom","note":"a","note":"b","spans":[{span}]}}}}"#
            ),
            // span target repeats: file and line swapped.
            r#"{"reason":"compiler-message","message":{"level":"error","message":"boom","spans":[{"file_name":"src/lib.rs","file_name":"src/victim.rs","is_primary":true,"line_start":10,"line_end":10}]}}"#
                .to_string(),
            r#"{"reason":"compiler-message","message":{"level":"error","message":"boom","spans":[{"file_name":"src/lib.rs","is_primary":true,"line_start":10,"line_start":1,"line_end":10}]}}"#
                .to_string(),
            // Two primary spans: no single block was named.
            format!(
                r#"{{"reason":"compiler-message","message":{{"level":"error","message":"boom","spans":[{span},{span}]}}}}"#
            ),
            // Mistyped or missing fields are never guessed.
            format!(
                r#"{{"reason":"compiler-message","message":{{"level":3,"message":"boom","spans":[{span}]}}}}"#
            ),
            format!(
                r#"{{"reason":"compiler-message","message":{{"message":"boom","spans":[{span}]}}}}"#
            ),
            format!(
                r#"{{"reason":"compiler-message","message":{{"level":"error","message":null,"spans":[{span}]}}}}"#
            ),
            r#"{"reason":"compiler-message","message":{"level":"error","message":"boom","spans":[{"file_name":"src/lib.rs","is_primary":true,"line_start":"10","line_end":10}]}}"#
                .to_string(),
            r#"{"reason":"compiler-message","message":{"level":"error","message":"boom","spans":[{"file_name":"src/lib.rs","is_primary":true,"line_start":0,"line_end":0}]}}"#
                .to_string(),
            r#"{"reason":"compiler-message","message":{"level":"error","message":"boom","spans":[{"file_name":"src/lib.rs","is_primary":true,"line_start":10,"line_end":9}]}}"#
                .to_string(),
        ];
        for line in &ambiguous {
            assert!(
                DiagnosticPinpointer::parse_output(line).is_empty(),
                "ambiguous diagnostic pinned: {line}"
            );
        }
        // An ambiguous line beside a clean one: only the clean
        // diagnostic pins.
        let mixed = format!("{}\n{clean}", ambiguous[2]);
        let parsed = DiagnosticPinpointer::parse_output(&mixed);
        assert_eq!(parsed.len(), 1, "{parsed:?}");
        assert_eq!(parsed[0].level, "error");
        // An ambiguous line must not be reinterpreted by the
        // text fallback either: its rendered text plus a
        // following arrow line fabricated a victim pin.
        let rendered = format!(
            "{}\n --> src/victim.rs:1:1",
            r#"{"reason":"compiler-message","reason":"compiler-artifact","message":{"level":"error","message":"boom","rendered":"error[E0599]: boom","spans":[]}}"#
        );
        assert!(
            DiagnosticPinpointer::parse_output(&rendered).is_empty(),
            "ambiguous line reinterpreted as text"
        );
        // A genuine text diagnostic beside an ambiguous line
        // still parses through the fallback.
        let text_beside = format!(
            "{}\nerror[E0432]: unresolved import\n --> src/lib.rs:5:5",
            ambiguous[0]
        );
        let parsed = DiagnosticPinpointer::parse_output(&text_beside);
        assert_eq!(parsed.len(), 1, "{parsed:?}");
        assert_eq!(parsed[0].file_path, PathBuf::from("src/lib.rs"));
        assert_eq!(parsed[0].line_start, 5);
        // Key-shaped text inside the message stays content.
        let content = format!(
            r#"{{"reason":"compiler-message","message":{{"level":"error","message":"saw \"level\":\"warning\",\"level\":\"error\"","spans":[{span}]}}}}"#
        );
        let parsed = DiagnosticPinpointer::parse_output(&content);
        assert_eq!(parsed.len(), 1);
        assert_eq!(parsed[0].level, "error");
    }

    #[test]
    fn diagnostic_headers_and_spans_read_as_written() {
        // ADR-317: the text parser matched `error:` anywhere
        // in a line, took the level from any `warning`
        // substring, borrowed the next diagnostic's arrow
        // span, and accepted line 0 / a non-numeric column;
        // the JSON parser guessed a mistyped `is_primary`,
        // a first span among several unprimary ones, and a
        // mistyped error code; and a JSON diagnostic beside
        // a text one silently dropped the text diagnostic.
        let parse = DiagnosticPinpointer::parse_output;
        // Quoted diagnostic text in a snippet is not a header.
        assert!(parse("    let s = \"error: fake\";\n --> src/victim.rs:1:1").is_empty());
        // Level and code come from the header, not the message.
        let parsed = parse("error: warning handler broken, see [E0599] docs\n --> src/lib.rs:3:1");
        assert_eq!(parsed.len(), 1, "{parsed:?}");
        assert_eq!(parsed[0].level, "error");
        assert_eq!(parsed[0].error_code, None);
        // A header without a span never borrows the next one.
        let parsed = parse("error: first without span\nerror[E0432]: second\n --> src/lib.rs:5:5");
        assert_eq!(parsed.len(), 1, "{parsed:?}");
        assert_eq!(parsed[0].error_code.as_deref(), Some("E0432"));
        // Line and column are stated numbers, at least 1.
        for bad in [
            "error: boom\n --> src/lib.rs:0:0",
            "error: boom\n --> src/lib.rs:5:banana",
            "error:\n --> src/lib.rs:5:5",
            "src/lib.rs:0:1: error: boom",
            "src/lib.rs:5:banana: error: boom",
        ] {
            assert!(parse(bad).is_empty(), "incoherent diagnostic pinned: {bad}");
        }
        // A level word inside the message stays message.
        let parsed = parse("src/lib.rs:10:3: warning: see: error: fake");
        assert_eq!(parsed.len(), 1, "{parsed:?}");
        assert_eq!(parsed[0].level, "warning");
        assert_eq!(parsed[0].message, "see: error: fake");
        let parsed = parse("src/lib.rs:10:3: error: see: warning: fake");
        assert_eq!(parsed.len(), 1, "{parsed:?}");
        assert_eq!(parsed[0].level, "error");
        // JSON fields are stated, never guessed.
        let span = r#"{"file_name":"src/lib.rs","is_primary":true,"line_start":10,"line_end":10,"column_start":3,"column_end":9}"#;
        let clean = format!(
            r#"{{"reason":"compiler-message","message":{{"level":"error","message":"boom","code":{{"code":"E0599"}},"spans":[{span}]}}}}"#
        );
        assert_eq!(parse(&clean).len(), 1);
        for bad in [
            // is_primary mistyped.
            r#"{"reason":"compiler-message","message":{"level":"error","message":"boom","spans":[{"file_name":"src/lib.rs","is_primary":"true","line_start":10,"line_end":10}]}}"#.to_string(),
            // Several spans, none primary: no single block named.
            format!(
                r#"{{"reason":"compiler-message","message":{{"level":"error","message":"boom","spans":[{span},{span}]}}}}"#
            )
            .replace("\"is_primary\":true", "\"is_primary\":false"),
            // Error code mistyped either way.
            format!(
                r#"{{"reason":"compiler-message","message":{{"level":"error","message":"boom","code":{{"code":123}},"spans":[{span}]}}}}"#
            ),
            format!(
                r#"{{"reason":"compiler-message","message":{{"level":"error","message":"boom","code":"E0599","spans":[{span}]}}}}"#
            ),
            // Unknown or blank level, blank message, blank file.
            format!(
                r#"{{"reason":"compiler-message","message":{{"level":"bogus","message":"boom","spans":[{span}]}}}}"#
            ),
            format!(
                r#"{{"reason":"compiler-message","message":{{"level":"error","message":"  ","spans":[{span}]}}}}"#
            ),
            r#"{"reason":"compiler-message","message":{"level":"error","message":"boom","spans":[{"file_name":"","is_primary":true,"line_start":10,"line_end":10}]}}"#.to_string(),
            // Column stated incoherently.
            r#"{"reason":"compiler-message","message":{"level":"error","message":"boom","spans":[{"file_name":"src/lib.rs","is_primary":true,"line_start":10,"line_end":10,"column_start":0,"column_end":9}]}}"#.to_string(),
            r#"{"reason":"compiler-message","message":{"level":"error","message":"boom","spans":[{"file_name":"src/lib.rs","is_primary":true,"line_start":10,"line_end":10,"column_start":"3","column_end":9}]}}"#.to_string(),
        ] {
            assert!(parse(&bad).is_empty(), "incoherent JSON diagnostic pinned: {bad}");
        }
        // A text diagnostic beside a JSON one is not dropped.
        let mixed = format!("{clean}\nwarning: unused variable\n --> src/lib.rs:15:9");
        let parsed = parse(&mixed);
        assert_eq!(parsed.len(), 2, "{parsed:?}");
        assert!(parsed
            .iter()
            .any(|d| d.level == "warning" && d.line_start == 15));
    }
}
