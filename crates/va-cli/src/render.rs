//! Terminal rendering helpers for the `vibe-assembly` CLI.

use va_core::parser::{ActiveTask, QueueRow};

pub struct Palette {
    pub green: &'static str,
    pub yellow: &'static str,
    pub red: &'static str,
    pub blue: &'static str,
    pub dim: &'static str,
    pub bold: &'static str,
    pub reset: &'static str,
}

impl Palette {
    pub fn detect() -> Palette {
        // NO_COLOR and TERM=dumb are explicit operator opt-outs;
        // a TTY alone never overrides them.
        let color_allowed = std::env::var_os("NO_COLOR").is_none()
            && std::env::var("TERM").map(|t| t != "dumb").unwrap_or(true);
        if color_allowed && std::io::IsTerminal::is_terminal(&std::io::stdout()) {
            Palette {
                green: "\x1b[32m",
                yellow: "\x1b[33m",
                red: "\x1b[31m",
                blue: "\x1b[36m",
                dim: "\x1b[2m",
                bold: "\x1b[1m",
                reset: "\x1b[0m",
            }
        } else {
            Palette {
                green: "",
                yellow: "",
                red: "",
                blue: "",
                dim: "",
                bold: "",
                reset: "",
            }
        }
    }

    pub fn status_color(&self, status: &str) -> &'static str {
        match status {
            "done" => self.green,
            "in_progress" => self.yellow,
            "blocked" | "failed" | "blocked_escalated" => self.red,
            _ => self.dim,
        }
    }
}

/// Strip terminal-control and text-direction forgeries from
/// untrusted text (queue titles from a stranger repo, model ids
/// and gateway text from a Router) before it reaches the
/// terminal: ESC/OSC sequences, C0/C1 controls, DEL, bidi
/// overrides/isolates, and line/paragraph separators become a
/// plain space. Ordinary Unicode text is untouched.
pub fn sanitize_terminal_text(text: &str) -> String {
    text.chars()
        .map(|c| {
            if c.is_control()
                || matches!(
                    c,
                    '\u{2028}' | '\u{2029}' | '\u{202a}'..='\u{202e}' | '\u{2066}'..='\u{2069}'
                )
            {
                ' '
            } else {
                c
            }
        })
        .collect()
}

pub fn role_icon(mode: &str) -> &'static str {
    match mode {
        "boss" => "👑",
        "chat" => "💬",
        "code" => "💻",
        "debug" => "🐞",
        // "hermes" is the legacy name of the docs mode, renamed to Agent.
        "agent" | "hermes" => "📣",
        _ => "•",
    }
}

/// Render the queue as an aligned table.
pub fn queue_lines(at: &ActiveTask, p: &Palette) -> Vec<String> {
    at.queue
        .iter()
        .map(|r: &QueueRow| {
            let mark = if Some(&r.id) == at.active_id.as_ref() {
                format!("{}▸{}", p.blue, p.reset)
            } else {
                " ".to_string()
            };
            let status = if r.status.is_empty() {
                "-".to_string()
            } else {
                sanitize_terminal_text(&r.status)
            };
            format!(
                " {} {:<7} {}{:<18}{}{}",
                mark,
                sanitize_terminal_text(&r.id),
                p.status_color(&r.status),
                status,
                p.reset,
                sanitize_terminal_text(&r.title)
            )
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use va_core::parser::QueueRow;

    fn plain_palette() -> Palette {
        Palette {
            green: "",
            yellow: "",
            red: "",
            blue: "",
            dim: "",
            bold: "",
            reset: "",
        }
    }

    #[test]
    fn sanitize_strips_terminal_and_bidi_forgeries() {
        let evil =
            "ok\u{1b}[31mred\u{1b}]8;;https://example.invalid\u{7}link\u{202e}gpj.exe\u{2028}next";
        let clean = sanitize_terminal_text(evil);
        assert!(!clean.chars().any(char::is_control), "{clean:?}");
        assert!(!clean.contains('\u{202e}'), "{clean:?}");
        assert!(!clean.contains('\u{2028}'), "{clean:?}");
        assert!(clean.contains("ok"), "{clean:?}");
        // Ordinary Unicode is untouched.
        assert_eq!(sanitize_terminal_text("café — نیکان"), "café — نیکان");
    }

    #[test]
    fn queue_lines_sanitize_stranger_repo_text() {
        let at = ActiveTask {
            queue: vec![QueueRow {
                order: 1,
                id: "T-1\u{1b}[2J".to_string(),
                title: "wipe\u{1b}[31m the screen".to_string(),
                status: "done\u{202e}".to_string(),
                effort: String::new(),
                depends_on: String::new(),
            }],
            ..Default::default()
        };
        let lines = queue_lines(&at, &plain_palette());
        assert_eq!(lines.len(), 1);
        assert!(!lines[0].contains('\u{1b}'), "{:?}", lines[0]);
        assert!(!lines[0].contains('\u{202e}'), "{:?}", lines[0]);
        assert!(lines[0].contains("wipe"), "{:?}", lines[0]);
    }
}
