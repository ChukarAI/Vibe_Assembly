//! Deterministic, reversible tool/gate-output compression (ADR-150).
//!
//! Landscape candidate 4 (Headroom / context-mode), deterministic
//! subset only: no ML model, no proxy. ADR-132 masks *old* session
//! observations; ADR-080 head+tail-truncates one observation. This
//! module shrinks a *fresh* large gate/tool output before it enters
//! a prompt: progress noise and passing-test lines collapse to a
//! count, consecutive repeated lines and duplicate diagnostic
//! headers collapse to their first (byte-exact) occurrence, blank
//! runs collapse to one. Error lines are never rewritten.
//!
//! Reversible, fail-closed: whenever the rendered text differs
//! from the original (compression or truncation), the full
//! original is spilled to disk first and the render carries a
//! re-fetch pointer to that file. If the spill write fails, the
//! caller gets the old ADR-080 truncation with no pointer — a
//! lossy render never claims a recovery path that does not exist.

use std::collections::HashSet;
use std::path::{Path, PathBuf};

use crate::diagnostics::truncate_observation;
use crate::patcher::hash_file;

/// Minimum saving before compression is worth a spill + pointer;
/// below this the original renders verbatim (within budget).
const MIN_SAVING_BYTES: usize = 128;

/// One compressed render plus its accounting.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompressedOutput {
    pub text: String,
    pub original_bytes: usize,
    /// Lines removed by collapsing (noise, repeats, duplicates).
    pub collapsed_lines: usize,
    /// Where the full original was spilled, when it was.
    pub spill_path: Option<PathBuf>,
}

fn is_progress_noise(trimmed: &str) -> bool {
    const PREFIXES: &[&str] = &[
        "Compiling ",
        "Checking ",
        "Downloading ",
        "Downloaded ",
        "Updating ",
        "Blocking waiting for file lock",
        "Fresh ",
        "Dirty ",
    ];
    PREFIXES.iter().any(|p| trimmed.starts_with(p))
}

fn is_passing_test(trimmed: &str) -> bool {
    trimmed.starts_with("test ") && trimmed.ends_with("... ok")
}

fn is_diagnostic_header(trimmed: &str) -> bool {
    trimmed.starts_with("error")
        || trimmed.starts_with("warning")
        || trimmed.contains(": error")
        || trimmed.contains(": warning")
        || trimmed.starts_with("note:")
        || trimmed.starts_with("help:")
}

/// Collapse one output deterministically. Returns the compressed
/// text and how many lines were collapsed away. The first
/// occurrence of every kept line is byte-exact.
pub fn compress_tool_output(text: &str) -> (String, usize) {
    let mut out: Vec<String> = Vec::new();
    let mut collapsed = 0usize;
    let mut seen_diagnostics: HashSet<String> = HashSet::new();
    let mut dup_diagnostics = 0usize;
    let mut lines = text.lines().peekable();
    while let Some(raw) = lines.next() {
        // Progress bars rewrite one line with \r; only the final
        // segment was ever visible.
        let line = raw.rsplit('\r').next().unwrap_or(raw);
        let trimmed = line.trim();
        if trimmed.is_empty() {
            if out.last().is_some_and(|l: &String| l.is_empty()) {
                collapsed += 1;
            } else {
                out.push(String::new());
            }
            continue;
        }
        // Runs of progress noise / passing tests collapse to one
        // counted marker; a lone such line stays (it may be the
        // only signal in a short output).
        let noise = is_progress_noise(trimmed);
        if noise || is_passing_test(trimmed) {
            let mut run_lines = vec![line.to_string()];
            while let Some(next) = lines.peek() {
                let next_line = next.rsplit('\r').next().unwrap_or(next);
                let same_kind = if noise {
                    is_progress_noise(next_line.trim())
                } else {
                    is_passing_test(next_line.trim())
                };
                if !same_kind {
                    break;
                }
                run_lines.push(next_line.to_string());
                lines.next();
            }
            let run = run_lines.len();
            if run >= 3 {
                collapsed += run;
                out.push(if noise {
                    format!("[... {run} progress lines collapsed ...]")
                } else {
                    format!("[... {run} passing tests collapsed ...]")
                });
            } else {
                out.extend(run_lines);
            }
            continue;
        }
        // Duplicate diagnostic headers (same error reported by
        // check + test, or per-target repeats) keep the first.
        if is_diagnostic_header(trimmed)
            && trimmed.len() >= 24
            && !seen_diagnostics.insert(trimmed.to_string())
        {
            dup_diagnostics += 1;
            collapsed += 1;
            continue;
        }
        // Consecutive exact repeats keep the first + a count.
        if line.len() >= 8 && out.last().is_some_and(|l| l == line) {
            let mut run = 1usize;
            while let Some(next) = lines.peek() {
                if *next != line {
                    break;
                }
                lines.next();
                run += 1;
            }
            collapsed += run;
            out.push(format!(
                "[... previous line repeated {run} more time(s) ...]"
            ));
            continue;
        }
        out.push(line.to_string());
    }
    if dup_diagnostics > 0 {
        out.push(format!(
            "[... {dup_diagnostics} duplicate diagnostic line(s) collapsed ...]"
        ));
    }
    let mut rendered = out.join("\n");
    if text.ends_with('\n') && !rendered.ends_with('\n') {
        rendered.push('\n');
    }
    (rendered, collapsed)
}

fn spill_original(text: &str, spill_dir: &Path) -> Option<PathBuf> {
    std::fs::create_dir_all(spill_dir).ok()?;
    let name = format!("gate-output-{:016x}.txt", hash_file(text));
    let path = spill_dir.join(&name);
    if let Ok(existing) = std::fs::read_to_string(&path) {
        if existing == text {
            return Some(path);
        }
        // Hash collision with different content: never overwrite
        // another output's recovery file.
        let alt = spill_dir.join(format!(
            "gate-output-{:016x}-{}.txt",
            hash_file(text),
            text.len()
        ));
        std::fs::write(&alt, text).ok()?;
        return Some(alt);
    }
    std::fs::write(&path, text).ok()?;
    Some(path)
}

/// Render gate/tool output for a prompt within `max_bytes`:
/// compress deterministically, spill the full original under
/// `spill_dir`, and carry the re-fetch pointer. Verbatim when the
/// saving is trivial and the text fits; ADR-080 truncation (no
/// pointer) when the spill cannot be written.
pub fn render_gate_output(text: &str, max_bytes: usize, spill_dir: &Path) -> CompressedOutput {
    let (compressed, collapsed) = compress_tool_output(text);
    let saving = text.len().saturating_sub(compressed.len());
    if text.len() <= max_bytes && saving < MIN_SAVING_BYTES {
        return CompressedOutput {
            text: text.to_string(),
            original_bytes: text.len(),
            collapsed_lines: 0,
            spill_path: None,
        };
    }
    let Some(spill_path) = spill_original(text, spill_dir) else {
        return CompressedOutput {
            text: truncate_observation(text, max_bytes),
            original_bytes: text.len(),
            collapsed_lines: 0,
            spill_path: None,
        };
    };
    let pointer = format!(
        "\n[full output spilled to {} ({} bytes, {collapsed} line(s) collapsed) — re-fetch by reading that file]",
        spill_path.display(),
        text.len()
    );
    let budget = max_bytes.saturating_sub(pointer.len());
    let body = truncate_observation(&compressed, budget);
    CompressedOutput {
        text: format!("{body}{pointer}"),
        original_bytes: text.len(),
        collapsed_lines: collapsed,
        spill_path: Some(spill_path),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("va-compress-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn collapses_progress_passing_repeats_and_duplicate_diagnostics() {
        let mut text = String::new();
        for i in 0..10 {
            text.push_str(&format!("   Compiling crate{i} v0.1.0\n"));
        }
        for i in 0..20 {
            text.push_str(&format!("test suite::case_{i} ... ok\n"));
        }
        text.push_str("error[E0308]: mismatched types in the widget\n");
        text.push_str("error[E0308]: mismatched types in the widget\n");
        text.push_str(
            "same repeated line here\nsame repeated line here\nsame repeated line here\n",
        );
        text.push_str("test result: FAILED. 20 passed; 1 failed\n");
        let (out, collapsed) = compress_tool_output(&text);
        assert!(
            out.contains("[... 10 progress lines collapsed ...]"),
            "{out}"
        );
        assert!(
            out.contains("[... 20 passing tests collapsed ...]"),
            "{out}"
        );
        assert_eq!(out.matches("error[E0308]").count(), 1, "{out}");
        assert!(out.contains("duplicate diagnostic"), "{out}");
        assert!(out.contains("previous line repeated 2 more"), "{out}");
        // Failure lines byte-exact, summary kept.
        assert!(
            out.contains("test result: FAILED. 20 passed; 1 failed"),
            "{out}"
        );
        assert!(collapsed >= 33, "{collapsed}");
        assert!(
            out.len() < text.len() / 2,
            "{} vs {}",
            out.len(),
            text.len()
        );
    }

    #[test]
    fn spill_pointer_recovers_full_original() {
        let dir = temp_dir("spill");
        let text = "   Compiling a v0.1.0\n".repeat(50) + "error: the real failure\n";
        let rendered = render_gate_output(&text, 4096, &dir);
        let spill = rendered.spill_path.expect("spilled");
        assert_eq!(std::fs::read_to_string(&spill).unwrap(), text);
        assert!(
            rendered.text.contains("re-fetch by reading that file"),
            "{}",
            rendered.text
        );
        assert!(rendered.text.contains("error: the real failure"));
        assert!(rendered.text.len() < text.len());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn small_output_verbatim_no_spill() {
        let dir = temp_dir("small");
        let rendered = render_gate_output("error: boom\n", 4096, &dir);
        assert_eq!(rendered.text, "error: boom\n");
        assert!(rendered.spill_path.is_none());
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 0);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn spill_failure_falls_back_without_pointer() {
        // spill_dir is a file: create_dir_all fails, so no lossy
        // render may claim a recovery path.
        let dir = temp_dir("blocked");
        let blocker = dir.join("blocker");
        std::fs::write(&blocker, "x").unwrap();
        let text = "   Compiling a v0.1.0\n".repeat(200);
        let rendered = render_gate_output(&text, 512, &blocker);
        assert!(rendered.spill_path.is_none());
        assert!(!rendered.text.contains("re-fetch"), "{}", rendered.text);
        assert!(rendered.text.len() <= 512 + 160, "{}", rendered.text.len());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn over_budget_render_stays_bounded_with_pointer() {
        let dir = temp_dir("budget");
        let text = (0..500)
            .map(|i| format!("unique filler line number {i} with some bytes\n"))
            .collect::<String>();
        let rendered = render_gate_output(&text, 1024, &dir);
        assert!(rendered.text.len() <= 1024 + 160, "{}", rendered.text.len());
        assert!(rendered.spill_path.is_some());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
