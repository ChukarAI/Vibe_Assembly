//! Port of `bin/lib/parser.js` to Rust.
//!
//! The contract semantics are load-bearing: `verified_steps` decides where
//! Code resumes, and `validate_contract` fails closed. Both are ported
//! literally rather than "improved" so the native app and the `vibe-assembly` CLI can
//! never disagree about what state a workspace is in.

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct QueueRow {
    pub order: i64,
    pub id: String,
    pub title: String,
    pub status: String,
    pub effort: String,
    pub depends_on: String,
}

impl QueueRow {
    pub fn is_done(&self) -> bool {
        self.status == "done"
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Step {
    pub n: i64,
    pub text: String,
    pub verify_command: Option<String>,
    pub verify_expected: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Ticket {
    pub id: String,
    pub title: String,
    pub status: Option<String>,
    pub effort: Option<String>,
    pub files_allowed: Vec<String>,
    pub context_inline: String,
    pub steps: Vec<Step>,
    pub done_when: Vec<String>,
    pub stop_when: Vec<String>,
    pub relay_notes: Vec<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Snapshot {
    pub current_ticket: Option<String>,
    pub completed_tickets: Option<String>,
    pub remaining_tickets: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ActiveTask {
    pub wave_name: Option<String>,
    pub snapshot: Snapshot,
    pub active_id: Option<String>,
    pub queue: Vec<QueueRow>,
    pub active: Option<Ticket>,
    /// Singleton sections/fields stated more than once
    /// (ADR-262), stated Queue rows that cannot bind
    /// (ADR-446), and ticket sections stating a ticket no
    /// Queue row states (ADR-504): the parsed values
    /// above keep the first statement so callers can
    /// still render, but
    /// `validate_contract` refuses on the first ambiguity —
    /// a second pointer/status/allowlist a human reads must
    /// never be silently dropped or unioned.
    #[serde(default)]
    pub ambiguities: Vec<String>,
}

impl ActiveTask {
    /// The resume point: the first step without durable verification evidence.
    /// This is the single most decision-relevant number in the whole dataset.
    pub fn verified_steps(&self) -> Vec<i64> {
        match &self.active {
            Some(t) => verified_steps(&t.steps, &t.relay_notes),
            None => Vec::new(),
        }
    }

    pub fn resume_step(&self) -> Option<i64> {
        let verified = self.verified_steps();
        // Step numbers are the author's, not 1..=len: a ticket whose
        // steps are numbered 5, 6 resumes at 6, never at a phantom 1.
        self.active
            .as_ref()?
            .steps
            .iter()
            .map(|s| s.n)
            .find(|n| !verified.contains(n))
    }

    pub fn steps_total(&self) -> usize {
        self.active.as_ref().map_or(0, |t| t.steps.len())
    }

    pub fn has_work(&self) -> bool {
        self.queue.iter().any(|r| !r.is_done())
    }
}

/// A line with at most three leading spaces stripped: the
/// indent Markdown still reads as a heading (ADR-270). Four
/// or more is indented code, already masked when it states
/// structure (ADR-266).
fn strip_heading_indent(line: &str) -> Option<&str> {
    let indent = line.len() - line.trim_start_matches(' ').len();
    (indent <= 3).then(|| &line[indent..])
}

/// The ATX heading level of a line (`#`..`######`, up to
/// three leading spaces, a space/tab or end of line after
/// the hashes), or `None` when the line is not a heading.
fn atx_heading_level(line: &str) -> Option<usize> {
    let rest = strip_heading_indent(line)?;
    let level = rest.bytes().take_while(|b| *b == b'#').count();
    if level == 0 || level > 6 {
        return None;
    }
    let after = &rest[level..];
    (after.is_empty() || after.starts_with([' ', '\t'])).then_some(level)
}

/// The level and text of an ATX heading line, in any
/// spelling Markdown renders as one (ADR-270): up to three
/// leading spaces, a tab after the hashes, a closing run.
fn heading_text(line: &str) -> Option<(usize, &str)> {
    let level = atx_heading_level(line)?;
    let rest = strip_heading_indent(line)?;
    Some((level, strip_atx_closing(rest[level..].trim_start())))
}

/// The level a setext underline states (`===` is 1, `---`
/// is 2), or `None` when the line is no underline. It only
/// makes a heading directly under a paragraph.
fn setext_underline_level(line: &str) -> Option<usize> {
    let underline = strip_heading_indent(line)?.trim_end();
    if !underline.is_empty() && underline.bytes().all(|b| b == b'=') {
        Some(1)
    } else if !underline.is_empty() && underline.bytes().all(|b| b == b'-') {
        Some(2)
    } else {
        None
    }
}

/// Is this line paragraph text a setext underline could
/// turn into a heading title? List, table, quote, heading,
/// and HTML lines are not, and neither is an underline
/// itself (a `---` after a blank line is a thematic break).
fn is_paragraph_line(line: &str) -> bool {
    let trimmed = line.trim_start();
    !trimmed.is_empty()
        && setext_underline_level(line).is_none()
        && !trimmed.starts_with(['-', '*', '+', '|', '>', '#', '<'])
        && !trimmed.split_once(['.', ')']).is_some_and(|(head, tail)| {
            !head.is_empty()
                && head.chars().all(|c| c.is_ascii_digit())
                && tail.starts_with([' ', '\t'])
        })
}

/// A heading's text without its optional closing hash run
/// (`## Title ##` states `Title`).
fn strip_atx_closing(title: &str) -> &str {
    let title = title.trim_end();
    let hashes = title.len() - title.trim_end_matches('#').len();
    if hashes > 0 && title[..title.len() - hashes].ends_with([' ', '\t']) {
        title[..title.len() - hashes].trim_end()
    } else {
        title
    }
}

/// Where a section body ends: the first heading at or above
/// `end_level`, in any spelling Markdown renders as one
/// (ADR-270) — ATX with up to three leading spaces or a tab
/// after the hashes, a higher-level `#` appendix, or a
/// setext title (`Appendix` underlined with `===`/`---`).
/// A section that only ended at the literal `\n## ` let an
/// appendix stated in any other heading form bleed into the
/// contract section before it, forging the pointer, queue
/// rows, and relay evidence. A thematic break (a `---`
/// after a blank line or a list item) ends nothing, and a
/// deeper heading is still inside the section. `rest` is
/// the text after the start marker, so its first fragment
/// is the remainder of the start heading's own line.
fn section_end(rest: &str, end_level: usize, skip_first: bool) -> usize {
    let mut offset = 0usize;
    // Start of the current contiguous paragraph, for setext.
    let mut paragraph_start: Option<usize> = None;
    for (index, chunk) in rest.split_inclusive('\n').enumerate() {
        let line_start = offset;
        offset += chunk.len();
        if index == 0 && skip_first {
            continue;
        }
        let body = chunk.strip_suffix('\n').unwrap_or(chunk);
        if let Some(level) = atx_heading_level(body) {
            if level <= end_level {
                return line_start.saturating_sub(1);
            }
            paragraph_start = None;
            continue;
        }
        // Setext underline: `===` (level 1) or `---` (level
        // 2) directly under a paragraph makes that paragraph
        // a heading, and the section ends before its title.
        if let Some(title_start) = paragraph_start {
            if let Some(level) = setext_underline_level(body) {
                if level <= end_level {
                    return title_start.saturating_sub(1);
                }
                paragraph_start = None;
                continue;
            }
        }
        if is_paragraph_line(body) {
            paragraph_start.get_or_insert(line_start);
        } else {
            paragraph_start = None;
        }
    }
    rest.len()
}

/// Text between `start_marker` and the first heading at or
/// above the end marker's level after it (ADR-270). The
/// marker must start a line (up to three leading spaces,
/// as Markdown reads a heading) and end at a heading
/// boundary (end of text, whitespace, or newline):
/// `## Ticket T-1` must never match the `## Ticket T-10`
/// section, `## Queue` must never match `## Queueing`, and
/// a marker mentioned inline in prose is not a section.
fn between<'a>(text: &'a str, start_marker: &str, end_marker: Option<&str>) -> Option<&'a str> {
    let (start, end) = between_span(text, start_marker, end_marker)?;
    Some(&text[start..end])
}

/// Byte range `between` returns, so a caller holding a
/// same-length masked twin (ADR-263) can slice the original
/// text at the structurally-read span.
fn between_span(
    text: &str,
    start_marker: &str,
    end_marker: Option<&str>,
) -> Option<(usize, usize)> {
    between_span_trim(text, start_marker, end_marker, true)
}

/// Untrimmed span: a masked fence at either edge of the
/// section is spaces in the twin, so trimming there would
/// cut the original's fenced content (ADR-263).
fn between_span_untrimmed(
    text: &str,
    start_marker: &str,
    end_marker: Option<&str>,
) -> Option<(usize, usize)> {
    between_span_trim(text, start_marker, end_marker, false)
}

fn between_span_trim(
    text: &str,
    start_marker: &str,
    end_marker: Option<&str>,
    trim: bool,
) -> Option<(usize, usize)> {
    // The start heading in any spelling Markdown renders
    // as one (ADR-270): ATX with up to three leading spaces
    // or a tab after the hashes, or a setext title for the
    // level-1/2 markers. `skip_first` tells `section_end`
    // whether the body's first fragment is the remainder of
    // the heading's own line (ATX) or a body line (setext,
    // whose underline is already consumed).
    let marker_level = start_marker.bytes().take_while(|b| *b == b'#').count();
    let marker_title = start_marker[marker_level..].trim_start();
    let lines: Vec<(usize, &str, usize)> = {
        let mut out = Vec::new();
        let mut offset = 0usize;
        for chunk in text.split_inclusive('\n') {
            let body = chunk.strip_suffix('\n').unwrap_or(chunk);
            out.push((offset, body, offset + chunk.len()));
            offset += chunk.len();
        }
        out
    };
    let mut rest_start = None;
    let mut skip_first = true;
    let mut prev_is_paragraph = false;
    for (index, &(line_start, body, _)) in lines.iter().enumerate() {
        if let Some((level, heading)) = heading_text(body) {
            if level == marker_level
                && (heading == marker_title
                    || heading
                        .strip_prefix(marker_title)
                        .is_some_and(|tail| tail.starts_with([' ', '\t'])))
            {
                let title_at = heading.as_ptr() as usize - body.as_ptr() as usize;
                rest_start = Some(line_start + title_at + marker_title.len());
                break;
            }
        } else if marker_level <= 2
            && !prev_is_paragraph
            && strip_heading_indent(body).is_some_and(|t| t.trim_end() == marker_title)
            && lines
                .get(index + 1)
                .is_some_and(|&(_, next, _)| setext_underline_level(next) == Some(marker_level))
        {
            rest_start = Some(lines[index + 1].2);
            skip_first = false;
            break;
        }
        prev_is_paragraph = is_paragraph_line(body);
    }
    let rest_start = rest_start?;
    let rest = &text[rest_start..];
    let raw = match end_marker {
        None => rest,
        Some(end) => {
            let end_level = end.bytes().filter(|b| *b == b'#').count();
            &rest[..section_end(rest, end_level, skip_first)]
        }
    };
    if !trim {
        return Some((rest_start, rest_start + raw.len()));
    }
    let trimmed = raw.trim();
    let start = rest_start + (raw.len() - raw.trim_start().len());
    Some((start, start + trimmed.len()))
}

/// The content of a bullet item, under any marker Markdown
/// renders as the same bullet (`-`, `*`, `+` — ADR-278).
/// The marker must be followed by a space or tab, so
/// emphasis (`*not a bullet*`) and a signed number state
/// no item. `None` when the line is no bullet.
pub(crate) fn bullet_rest(line: &str) -> Option<&str> {
    let line = line.trim_start();
    let mut chars = line.char_indices();
    let (_, marker) = chars.next()?;
    if !matches!(marker, '-' | '*' | '+') {
        return None;
    }
    let rest = &line[marker.len_utf8()..];
    if !rest.starts_with([' ', '\t']) {
        return None;
    }
    Some(rest.trim_start_matches([' ', '\t']))
}

/// A `- **name:** value` field line under any bullet
/// marker (ADR-278): the field name and its trimmed value.
/// Split at the first `:**` so field names may contain ':'.
fn field_line(line: &str) -> Option<(&str, &str)> {
    let rest = bullet_rest(line)?.strip_prefix("**")?;
    let end = rest.find(":**")?;
    Some((&rest[..end], rest[end + 3..].trim()))
}

/// An ordered item `N. text` or `N) text` (ADR-278): both
/// delimiters render as the same list item, so a Steps
/// list written with `)` states its steps instead of
/// vanishing. A decimal (`1.5 is...`) states no item: the
/// delimiter must be followed by a space or tab.
fn ordered_item(line: &str) -> Option<(i64, &str)> {
    let line = line.trim_start();
    let digits = line.bytes().take_while(|b| b.is_ascii_digit()).count();
    if digits == 0 {
        return None;
    }
    let rest = &line[digits..];
    let rest = rest.strip_prefix(['.', ')'])?;
    if !rest.starts_with([' ', '\t']) {
        return None;
    }
    let n: i64 = line[..digits].parse().ok()?;
    Some((n, rest.trim_start_matches([' ', '\t'])))
}

/// Parse a `- **field:** value` line (any bullet marker,
/// ADR-278), case-insensitively.
fn field(text: &str, name: &str) -> Option<String> {
    for line in text.lines() {
        let line = line.trim_start();
        // Prose and plain bullets before the field are skipped,
        // never an abort: one note line used to hide every field
        // in the section.
        let Some((field_name, value)) = field_line(line) else {
            continue;
        };
        if !field_name.eq_ignore_ascii_case(name) {
            continue;
        }
        return Some(value.to_string());
    }
    None
}

/// Windows checkouts produce CRLF; strip it so captures never carry a
/// trailing `\r` and silently fail status comparisons.
fn normalize(raw: &str) -> String {
    // A UTF-8 BOM (Windows editors) must not hide the first heading.
    raw.trim_start_matches('\u{feff}')
        .replace("\r\n", "\n")
        .replace('\r', "\n")
}

/// Shared by relay evidence and the structural mask
/// (ADR-283): one reading of what renders nothing, so
/// the two boundaries cannot drift apart.
/// Does this opening tag hide its body (ADR-275)? A
/// script/style/template/title body renders nothing, a
/// datalist/head/noembed/noframes/rp or SVG
/// desc/metadata/defs/symbol/marker/pattern/clipPath/
/// mask/filter/gradient body renders nothing (ADR-290), a
/// code/pre/textarea/xmp/listing/plaintext body is
/// literal text stating no structure and no prose
/// evidence (ADR-284, the HTML spelling of the fenced
/// and code-span example), a noscript body renders
/// nothing where scripting runs, an iframe's children
/// are fallback no supporting browser renders, and the
/// SVG animation/definition bodies (animate, set,
/// mpath, view, cursor, glyph, kerning, font-face,
/// altGlyphDef, color-profile) define behaviour or
/// glyphs, never page text (ADR-291),
/// and so does any element carrying the boolean
/// `hidden` attribute (present hides, whatever its
/// value), a `popover` attribute (the UA stylesheet
/// keeps a popover display:none until it is shown,
/// ADR-291), or an inline style that renders nothing:
/// `display:none`, `visibility:hidden`,
/// `content-visibility:hidden`, zero `opacity` or
/// `font-size`, or a transparent `color` (ADR-281), and
/// the spellings ADR-281 left reading as stated
/// (ADR-286): off-screen positioning or text-indent, a
/// zero `transform: scale(...)` / `scale` / `filter:
/// opacity(...)`, a `clip-path`/`clip` that clips the
/// whole box, or a zero-size box with hidden/clipped
/// overflow. The word hidden inside another
/// attribute's value, a `data-hidden` attribute, and
/// `aria-hidden` (shown to a reader, hidden only from
/// assistive tech) hide nothing. `attrs` is the text
/// between the tag name and its `>`, already lowered.
fn tag_hides_body(name: &str, attrs: &str) -> bool {
    let attrs: Vec<char> = attrs.chars().collect();
    let attrs = &attrs[..];
    if matches!(
        name,
        "script"
            | "style"
            | "template"
            | "title"
            | "code"
            | "pre"
            | "textarea"
            | "xmp"
            | "listing"
            | "plaintext"
            // ADR-290: bodies the browser never renders as
            // page text: a datalist's options, the
            // head/noembed/noframes/rp fallback bodies,
            // and the SVG description/definition bodies
            // (names arrive lowered, so clipPath and the
            // gradients state in their lowered spelling).
            | "datalist"
            | "head"
            | "noembed"
            | "noframes"
            | "rp"
            | "desc"
            | "metadata"
            | "defs"
            | "symbol"
            | "marker"
            | "pattern"
            | "clippath"
            | "mask"
            | "filter"
            | "lineargradient"
            | "radialgradient"
            // ADR-291: bodies shown only after an
            // interaction or a feature failure, or never:
            // noscript where scripting runs, iframe
            // fallback children, and the SVG
            // animation/definition bodies (names arrive
            // lowered, so animateMotion and
            // animateTransform state in their lowered
            // spelling).
            | "noscript"
            | "iframe"
            | "animate"
            | "animatemotion"
            | "animatetransform"
            | "set"
            | "mpath"
            | "view"
            | "cursor"
            | "glyph"
            | "missing-glyph"
            | "hkern"
            | "vkern"
            | "font-face"
            | "font-face-src"
            | "font-face-uri"
            | "font-face-format"
            | "font-face-name"
            | "altglyphdef"
            | "altglyphitem"
            | "color-profile"
    ) {
        return true;
    }
    let mut i = 0;
    while i < attrs.len() {
        while i < attrs.len() && (attrs[i].is_whitespace() || attrs[i] == '/') {
            i += 1;
        }
        let start = i;
        while i < attrs.len()
            && (attrs[i].is_ascii_alphanumeric() || matches!(attrs[i], '-' | '_' | ':' | '.'))
        {
            i += 1;
        }
        if start == i {
            i += 1;
            continue;
        }
        let attr: String = attrs[start..i].iter().collect();
        while i < attrs.len() && attrs[i].is_whitespace() {
            i += 1;
        }
        let mut value = String::new();
        if i < attrs.len() && attrs[i] == '=' {
            i += 1;
            while i < attrs.len() && attrs[i].is_whitespace() {
                i += 1;
            }
            if i < attrs.len() && (attrs[i] == '"' || attrs[i] == '\'') {
                let quote = attrs[i];
                i += 1;
                let value_start = i;
                while i < attrs.len() && attrs[i] != quote {
                    i += 1;
                }
                value = attrs[value_start..i].iter().collect();
                i = (i + 1).min(attrs.len());
            } else {
                let value_start = i;
                while i < attrs.len() && !attrs[i].is_whitespace() {
                    i += 1;
                }
                value = attrs[value_start..i].iter().collect();
            }
        }
        if attr == "hidden" || attr == "popover" {
            return true;
        }
        if attr == "style" {
            // The browser decodes character references
            // in an attribute value before CSS sees it,
            // so `opacity&#58;0` hides exactly like
            // `opacity:0`; decode numeric references
            // and the punctuation names CSS needs.
            fn decode_refs(value: &str) -> String {
                let mut out = String::with_capacity(value.len());
                let mut rest = value;
                while let Some(at) = rest.find('&') {
                    out.push_str(&rest[..at]);
                    let tail = &rest[at..];
                    let Some(end) = tail.find(';').filter(|end| *end <= 10) else {
                        out.push('&');
                        rest = &tail[1..];
                        continue;
                    };
                    let body = &tail[1..end];
                    let decoded = match body {
                        "colon" => Some(':'),
                        "semi" => Some(';'),
                        "equals" => Some('='),
                        "percnt" => Some('%'),
                        "lpar" => Some('('),
                        "rpar" => Some(')'),
                        "sol" => Some('/'),
                        "num" => Some('#'),
                        "excl" => Some('!'),
                        _ => body
                            .strip_prefix("#x")
                            .and_then(|hex| u32::from_str_radix(hex, 16).ok())
                            .or_else(|| {
                                body.strip_prefix('#')
                                    .and_then(|dec| dec.parse::<u32>().ok())
                            })
                            .and_then(char::from_u32),
                    };
                    match decoded {
                        Some(ch) => out.push(ch),
                        None => out.push_str(&tail[..=end]),
                    }
                    rest = &tail[end + 1..];
                }
                out.push_str(rest);
                out
            }
            // CSS comments vanish before parsing, so
            // `opacity/*x*/:/*x*/0` still hides; an
            // unterminated comment eats the rest.
            fn strip_css_comments(value: &str) -> String {
                let mut out = String::with_capacity(value.len());
                let mut rest = value;
                while let Some(at) = rest.find("/*") {
                    out.push_str(&rest[..at]);
                    match rest[at + 2..].find("*/") {
                        Some(end) => rest = &rest[at + 2 + end + 2..],
                        None => return out,
                    }
                }
                out.push_str(rest);
                out
            }
            // A numeric setting, in any spelling: `0`,
            // `0.0`, `0%`, `0px`, `calc(0px)` (ADR-281).
            fn number(setting: &str) -> Option<f64> {
                let setting = setting
                    .strip_prefix("calc(")
                    .and_then(|rest| rest.strip_suffix(')'))
                    .unwrap_or(setting)
                    .trim();
                setting
                    .trim_end_matches(|c: char| c.is_ascii_alphabetic() || c == '%')
                    .trim()
                    .parse::<f64>()
                    .ok()
            }
            // A non-zero value is faint or small text
            // a reader still sees, never hidden. A
            // negative opacity or alpha clamps to zero
            // and hides; a negative font-size is an
            // invalid declaration the browser drops.
            fn is_zero(setting: &str) -> bool {
                number(setting).is_some_and(|n| n == 0.0)
            }
            fn clamped_zero(setting: &str) -> bool {
                number(setting).is_some_and(|n| n <= 0.0)
            }
            // A colour whose alpha is zero: the
            // `transparent` keyword, a hex colour with
            // a zero alpha digit/pair, or an rgb/hsl
            // alpha component (comma or slash form).
            fn transparent(setting: &str) -> bool {
                if setting == "transparent" {
                    return true;
                }
                if let Some(hex) = setting.strip_prefix('#') {
                    let alpha = match hex.len() {
                        4 => &hex[3..],
                        8 => &hex[6..],
                        _ => return false,
                    };
                    return hex.bytes().all(|b| b.is_ascii_hexdigit())
                        && alpha.bytes().all(|b| b == b'0');
                }
                let Some(inner) = ["rgba(", "hsla(", "rgb(", "hsl("]
                    .iter()
                    .find_map(|prefix| setting.strip_prefix(prefix))
                    .and_then(|rest| rest.strip_suffix(')'))
                else {
                    return false;
                };
                let alpha = match inner.rsplit_once('/') {
                    Some((_, alpha)) => Some(alpha),
                    None if inner.matches(',').count() == 3 => {
                        inner.rsplit_once(',').map(|(_, alpha)| alpha)
                    }
                    None => None,
                };
                alpha.is_some_and(|alpha| clamped_zero(alpha.trim()))
            }
            // The argument lists of every `wanted(...)` call
            // in a setting, so `translateX(4px) scale(0)`
            // and `blur(2px) opacity(0)` read as written
            // (ADR-286). A longer function name ending in
            // the wanted word is a different function.
            fn call_args<'a>(setting: &'a str, wanted: &str) -> Vec<&'a str> {
                let mut found = Vec::new();
                let mut rest = setting;
                while let Some(at) = rest.find(wanted) {
                    let tail = &rest[at + wanted.len()..];
                    let before_ok = rest[..at]
                        .chars()
                        .next_back()
                        .is_none_or(|c| !c.is_ascii_alphanumeric() && c != '-');
                    if before_ok {
                        if let Some(inner) = tail
                            .trim_start()
                            .strip_prefix('(')
                            .and_then(|args| args.split_once(')'))
                            .map(|(args, _)| args)
                        {
                            found.push(inner);
                        }
                    }
                    rest = tail;
                }
                found
            }
            fn tokens(setting: &str) -> Vec<&str> {
                setting
                    .split(|c: char| c.is_whitespace() || c == ',' || c == '/')
                    .filter(|token| !token.is_empty())
                    .collect()
            }
            // A zero scale factor in any spelling; percent
            // zero is zero (`number` strips the unit).
            fn zero_factor(setting: &str, count: usize) -> bool {
                tokens(setting)
                    .iter()
                    .take(count)
                    .any(|token| is_zero(token))
            }
            // A clip that leaves no box: `inset` percents
            // meeting from opposite sides, a zero-radius
            // circle/ellipse, or the legacy all-zero rect.
            fn clips_all(property: &str, setting: &str) -> bool {
                if property == "clip" {
                    return call_args(setting, "rect").iter().any(|args| {
                        let args = tokens(args);
                        args.len() == 4 && args.iter().all(|token| is_zero(token))
                    });
                }
                if call_args(setting, "circle")
                    .iter()
                    .any(|args| zero_factor(args, 1))
                    || call_args(setting, "ellipse")
                        .iter()
                        .any(|args| zero_factor(args, 2))
                {
                    return true;
                }
                call_args(setting, "inset").iter().any(|args| {
                    // A `round <radius>` tail clips corners,
                    // never the box the insets leave.
                    let args = tokens(args.split("round").next().unwrap_or(args));
                    let percent = |token: &str| {
                        // A bare zero is zero in every unit.
                        if is_zero(token) {
                            return Some(0.0);
                        }
                        token
                            .strip_suffix('%')
                            .and_then(|value| value.parse::<f64>().ok())
                    };
                    let sides: Vec<Option<f64>> =
                        args.iter().map(|token| percent(token)).collect();
                    let (top, right, bottom, left) = match sides.len() {
                        1 => (sides[0], sides[0], sides[0], sides[0]),
                        2 => (sides[0], sides[1], sides[0], sides[1]),
                        3 => (sides[0], sides[1], sides[2], sides[1]),
                        4 => (sides[0], sides[1], sides[2], sides[3]),
                        _ => return false,
                    };
                    let meets = |a: Option<f64>, b: Option<f64>| {
                        matches!((a, b), (Some(a), Some(b)) if a + b >= 100.0)
                    };
                    meets(top, bottom) || meets(left, right)
                })
            }
            // Pushed wholly off the page: the -9999px
            // idiom (any unit), or a full containing-block
            // width past the edge in percent. A small
            // negative offset still shows most of the box.
            fn offscreen(setting: &str) -> bool {
                let setting = setting.trim();
                match setting.strip_suffix('%') {
                    Some(value) => value
                        .trim()
                        .parse::<f64>()
                        .is_ok_and(|value| value <= -100.0),
                    None => number(setting).is_some_and(|value| value <= -999.0),
                }
            }
            let value = strip_css_comments(&decode_refs(&value));
            let mut declarations: Vec<(&str, &str)> = Vec::new();
            for declaration in value.split(';') {
                let Some((property, setting)) = declaration.split_once(':') else {
                    continue;
                };
                // `!important`, with any spacing.
                let setting = setting.trim();
                let setting = match setting.strip_suffix("important") {
                    Some(head) => head.trim_end().strip_suffix('!').unwrap_or(setting),
                    None => setting,
                }
                .trim();
                declarations.push((property.trim(), setting));
            }
            // Combinations no single declaration states
            // (ADR-286): a zero-size box hides only with
            // clipped overflow (visible overflow spills
            // the text out where a reader sees it), and an
            // off-screen offset hides only on a positioned
            // box (a static box ignores the offset).
            let zero_size = declarations.iter().any(|(property, setting)| {
                matches!(*property, "width" | "height" | "max-width" | "max-height")
                    && is_zero(setting)
            });
            let clipped_overflow = declarations.iter().any(|(property, setting)| {
                matches!(*property, "overflow" | "overflow-x" | "overflow-y")
                    && tokens(setting)
                        .iter()
                        .any(|token| matches!(*token, "hidden" | "clip"))
            });
            if zero_size && clipped_overflow {
                return true;
            }
            let positioned = declarations.iter().any(|(property, setting)| {
                *property == "position" && matches!(*setting, "absolute" | "fixed" | "relative")
            });
            if positioned
                && declarations.iter().any(|(property, setting)| {
                    matches!(*property, "left" | "right" | "top" | "bottom") && offscreen(setting)
                })
            {
                return true;
            }
            for (property, setting) in declarations {
                let hides = match property {
                    "display" => setting == "none",
                    "visibility" => matches!(setting, "hidden" | "collapse"),
                    "content-visibility" => setting == "hidden",
                    "opacity" => clamped_zero(setting),
                    "font-size" => is_zero(setting),
                    "color" | "-webkit-text-fill-color" => transparent(setting),
                    "text-indent" => offscreen(setting),
                    "scale" => zero_factor(setting, 2),
                    "transform" => {
                        call_args(setting, "scalex")
                            .iter()
                            .chain(call_args(setting, "scaley").iter())
                            .any(|args| zero_factor(args, 1))
                            || call_args(setting, "scale")
                                .iter()
                                .chain(call_args(setting, "scale3d").iter())
                                .any(|args| zero_factor(args, 2))
                            || call_args(setting, "matrix").iter().any(|args| {
                                let args = tokens(args);
                                args.len() >= 4 && args[..4].iter().all(|token| is_zero(token))
                            })
                    }
                    "filter" => call_args(setting, "opacity")
                        .iter()
                        .any(|args| clamped_zero(args.trim())),
                    "clip-path" | "clip" => clips_all(property, setting),
                    _ => false,
                };
                if hides {
                    return true;
                }
            }
        }
    }
    false
}

/// Does this opening tag carry the boolean attribute
/// `wanted`? Present counts whatever its value;
/// `data-open` and the word inside another
/// attribute's value do not (ADR-279, ADR-283).
fn has_bool_attr(attrs: &str, wanted: &str) -> bool {
    let attrs: Vec<char> = attrs.chars().collect();
    let attrs = &attrs[..];
    let mut i = 0;
    while i < attrs.len() {
        while i < attrs.len() && (attrs[i].is_whitespace() || attrs[i] == '/') {
            i += 1;
        }
        let start = i;
        while i < attrs.len()
            && (attrs[i].is_ascii_alphanumeric() || matches!(attrs[i], '-' | '_' | ':' | '.'))
        {
            i += 1;
        }
        if start == i {
            i += 1;
            continue;
        }
        let attr: String = attrs[start..i].iter().collect();
        while i < attrs.len() && attrs[i].is_whitespace() {
            i += 1;
        }
        if i < attrs.len() && attrs[i] == '=' {
            i += 1;
            while i < attrs.len() && attrs[i].is_whitespace() {
                i += 1;
            }
            if i < attrs.len() && (attrs[i] == '"' || attrs[i] == '\'') {
                let quote = attrs[i];
                i += 1;
                while i < attrs.len() && attrs[i] != quote {
                    i += 1;
                }
                i = (i + 1).min(attrs.len());
            } else {
                while i < attrs.len() && !attrs[i].is_whitespace() {
                    i += 1;
                }
            }
        }
        if attr == wanted {
            return true;
        }
    }
    false
}

/// Blank every fenced code block, HTML comment, indented
/// code example, and raw HTML block
/// (delimiters included) to spaces, preserving byte length
/// and line structure (ADR-263, ADR-265, ADR-266, ADR-267):
/// example text inside a fence, text a comment hides from
/// the rendered page, a four-space indented block, and
/// lines inside a raw HTML block (Markdown resumes only
/// where the block ends) are
/// content, never contract structure, so a fenced,
/// commented-out, indented, or HTML-wrapped
/// `## Active Ticket` or
/// relay-notes example cannot forge the pointer or step
/// evidence. Structural parsing reads the masked twin;
/// prose that is content (`context_inline`, log bodies) is
/// sliced from the original at the same offsets. A fence is
/// a line whose first non-space run (at most three leading
/// spaces) is 3+ backticks or tildes; it closes on a run of
/// the same character at least as long with nothing after
/// it but spaces. An unterminated fence or comment masks to
/// the end: everything after it is not structure,
/// fail-closed. The two states never reinterpret each
/// other: a comment opener inside a fence is fence content,
/// and a fence inside a comment opens nothing.
/// Open HTML elements and whether each masks structure
/// (ADR-279, ADR-280, ADR-283), with the position of each
/// open element by name and the masking count kept beside
/// the stack (ADR-458): a closing tag searched the whole
/// stack for its match and every line rescanned it for a
/// masking element, so a stated file of tens of thousands
/// of unclosed elements hung the state parse quadratically
/// well under the state size cap. Each element is pushed
/// and popped once, so both questions stay O(1).
#[derive(Default)]
struct ElementStack {
    open: Vec<(String, bool)>,
    positions: std::collections::HashMap<String, Vec<usize>>,
    masking: usize,
}

impl ElementStack {
    fn any_masking(&self) -> bool {
        self.masking > 0
    }

    fn push(&mut self, name: String, masks: bool) {
        self.positions
            .entry(name.clone())
            .or_default()
            .push(self.open.len());
        if masks {
            self.masking += 1;
        }
        self.open.push((name, masks));
    }

    /// A closing tag pops through its matching open
    /// element; a name with no open element pops nothing.
    fn pop_through(&mut self, name: &str) {
        let Some(at) = self
            .positions
            .get(name)
            .and_then(|positions| positions.last().copied())
        else {
            return;
        };
        for (popped, masks) in self.open.drain(at..) {
            if masks {
                self.masking -= 1;
            }
            if let Some(positions) = self.positions.get_mut(&popped) {
                positions.pop();
            }
        }
    }
}

fn mask_fenced(text: &str) -> String {
    fn fence_run(line: &str) -> Option<(u8, usize, &str)> {
        let indent = line.len() - line.trim_start_matches(' ').len();
        if indent > 3 {
            return None;
        }
        let rest = &line[indent..];
        let marker = *rest.as_bytes().first()?;
        if marker != b'`' && marker != b'~' {
            return None;
        }
        let run = rest.bytes().take_while(|b| *b == marker).count();
        if run < 3 {
            return None;
        }
        Some((marker, run, &rest[run..]))
    }
    /// Is this line indented code stating contract structure
    /// (ADR-266)? `prev_is_list` is whether the previous
    /// non-blank line was a list or step line, under which a
    /// plain bullet, a step, and a Verify line are the
    /// contract's own nested shapes, not examples.
    fn indented_structure(line: &str, prev_is_list: bool) -> bool {
        let mut columns = 0usize;
        let mut rest = line;
        loop {
            match rest.strip_prefix(' ') {
                Some(tail) => {
                    columns += 1;
                    rest = tail;
                }
                None => match rest.strip_prefix('\t') {
                    Some(tail) => {
                        columns += 4 - columns % 4;
                        rest = tail;
                    }
                    None => break,
                },
            }
        }
        if columns < 4 || rest.is_empty() {
            return false;
        }
        if rest.starts_with('|') || rest.starts_with('#') {
            return true;
        }
        if field_line(rest).is_some() {
            let is_verify =
                field_line(rest).is_some_and(|(name, _)| name.eq_ignore_ascii_case("verify"));
            return !(prev_is_list && is_verify);
        }
        if bullet_rest(rest).is_some() {
            return !prev_is_list;
        }
        // A step line `N. text` or `N) text` (ADR-278).
        !prev_is_list && ordered_item(rest).is_some()
    }
    fn is_list_line(line: &str) -> bool {
        bullet_rest(line).is_some() || ordered_item(line).is_some()
    }
    /// How a raw HTML block ends (ADR-267).
    enum HtmlEnd {
        BlankLine,
        Marker(&'static str),
        CloseTag(String),
    }
    const HTML_BLOCK_TAGS: &[&str] = &[
        "address",
        "article",
        "aside",
        "base",
        "basefont",
        "blockquote",
        "body",
        "caption",
        "center",
        "col",
        "colgroup",
        "dd",
        "details",
        "dialog",
        "dir",
        "div",
        "dl",
        "dt",
        "fieldset",
        "figcaption",
        "figure",
        "footer",
        "form",
        "frame",
        "frameset",
        "h1",
        "h2",
        "h3",
        "h4",
        "h5",
        "h6",
        "head",
        "header",
        "hr",
        "html",
        "iframe",
        "legend",
        "li",
        "link",
        "main",
        "menu",
        "menuitem",
        "nav",
        "noframes",
        "ol",
        "optgroup",
        "option",
        "p",
        "param",
        "search",
        "section",
        "summary",
        "table",
        "tbody",
        "td",
        "tfoot",
        "th",
        "thead",
        "title",
        "tr",
        "track",
        "ul",
    ];
    /// Is this line the start of a raw HTML block, and how
    /// does it end? `paragraph_open` is whether the previous
    /// line was prose a non-block tag would be inline in.
    fn html_block_start(line: &str, paragraph_open: bool) -> Option<HtmlEnd> {
        let indent = line.len() - line.trim_start_matches(' ').len();
        if indent > 3 {
            return None;
        }
        let rest = line[indent..].strip_prefix('<')?;
        if let Some(tail) = rest.strip_prefix('?') {
            let _ = tail;
            return Some(HtmlEnd::Marker("?>"));
        }
        if rest.starts_with("![CDATA[") {
            return Some(HtmlEnd::Marker("]]>"));
        }
        if let Some(tail) = rest.strip_prefix('!') {
            // A declaration; `<!--` is the comment state, not this.
            if tail.starts_with(|c: char| c.is_ascii_uppercase()) {
                return Some(HtmlEnd::Marker(">"));
            }
            return None;
        }
        let (closing, rest) = match rest.strip_prefix('/') {
            Some(tail) => (true, tail),
            None => (false, rest),
        };
        let name_len = rest
            .bytes()
            .take_while(|b| b.is_ascii_alphanumeric() || *b == b'-')
            .count();
        if name_len == 0 || !rest.as_bytes()[0].is_ascii_alphabetic() {
            return None;
        }
        let name = rest[..name_len].to_ascii_lowercase();
        let after = &rest[name_len..];
        // The tag name must end at whitespace, `>`, `/>`, or
        // end of line; `<div:x>` and kin are not tags here.
        if !(after.is_empty() || after.starts_with([' ', '\t', '>']) || after.starts_with("/>")) {
            return None;
        }
        if !closing && matches!(name.as_str(), "script" | "pre" | "style" | "textarea") {
            return Some(HtmlEnd::CloseTag(format!("</{name}")));
        }
        if HTML_BLOCK_TAGS.contains(&name.as_str()) {
            return Some(HtmlEnd::BlankLine);
        }
        // Any other tag starts a block only where no paragraph
        // is open, and only as a complete tag on the line.
        if !paragraph_open && after.contains('>') {
            return Some(HtmlEnd::BlankLine);
        }
        None
    }
    fn html_block_ends(end: &HtmlEnd, line: &str) -> bool {
        match end {
            HtmlEnd::BlankLine => line.trim().is_empty(),
            HtmlEnd::Marker(marker) => line.contains(marker),
            HtmlEnd::CloseTag(close) => line.to_ascii_lowercase().contains(close.as_str()),
        }
    }
    /// Track open elements on a line (ADR-279, ADR-280,
    /// ADR-283): the stack holds each element's name and
    /// whether it masks structure, because a closed
    /// details shows only its summary, a closed dialog
    /// and a hidden or invisibly styled element show
    /// nothing, so contract structure inside any of them
    /// states nothing, however the Markdown there is
    /// dressed. With `leading_only`, a tag counts only
    /// where nothing but tags and whitespace precede it
    /// on the line (at most three spaces of indent), so
    /// an element mentioned in prose or an indented
    /// example opens no mask; while already masking,
    /// every tag on the blanked line counts. A closing
    /// tag pops through its matching open element; void
    /// elements never open.
    fn scan_elements(line: &str, stack: &mut ElementStack, leading_only: bool) {
        const VOID: &[&str] = &[
            "area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "param",
            "source", "track", "wbr",
        ];
        let lower = line.to_ascii_lowercase();
        let bytes = lower.as_bytes();
        let indent = line.len() - line.trim_start_matches(' ').len();
        let mut i = 0;
        let mut leading = true;
        // Backticks before the current tag, counted once
        // as the scan advances (ADR-458): recounting the
        // line prefix per tag made a line of many tags
        // quadratic. An odd count puts the tag inside an
        // inline code span, where a quoted `<details>`
        // example opens no element.
        let mut backticks = 0usize;
        let mut counted_to = 0usize;
        while i < bytes.len() {
            if bytes[i] != b'<' {
                if !bytes[i].is_ascii_whitespace() {
                    leading = false;
                }
                i += 1;
                continue;
            }
            // A comment opener hides the rest of the line's
            // tags from the rendered page.
            if lower[i..].starts_with("<!--") {
                return;
            }
            let closing = bytes.get(i + 1) == Some(&b'/');
            let name_at = i + 1 + usize::from(closing);
            let name_len = bytes[name_at..]
                .iter()
                .take_while(|b| b.is_ascii_alphanumeric() || **b == b'-')
                .count();
            let name = &lower[name_at..name_at + name_len];
            // The tag ends at the first unquoted `>`.
            let mut quote: Option<u8> = None;
            let mut j = name_at + name_len;
            while j < bytes.len() {
                match quote {
                    Some(q) if bytes[j] == q => quote = None,
                    Some(_) => {}
                    None if bytes[j] == b'"' || bytes[j] == b'\'' => quote = Some(bytes[j]),
                    None if bytes[j] == b'>' => break,
                    None => {}
                }
                j += 1;
            }
            let tag_end = (j + 1).min(bytes.len());
            let boundary = bytes
                .get(name_at + name_len)
                .is_some_and(|b| b.is_ascii_whitespace() || *b == b'>' || *b == b'/');
            let named = name_len > 0 && bytes[name_at].is_ascii_alphabetic();
            if named && boundary && j < bytes.len() {
                backticks += bytes[counted_to..i]
                    .iter()
                    .filter(|byte| **byte == b'`')
                    .count();
                counted_to = i;
                if (!leading_only || (leading && indent <= 3)) && backticks % 2 == 0 {
                    if closing {
                        // `<plaintext>` has no closing tag
                        // (ADR-284): a stated one is literal
                        // text and pops nothing.
                        if name != "plaintext" {
                            stack.pop_through(name);
                        }
                    } else if !VOID.contains(&name) {
                        let attrs = &lower[name_at + name_len..j];
                        let masks = tag_hides_body(name, attrs)
                            || (matches!(name, "details" | "dialog")
                                && !has_bool_attr(attrs, "open"));
                        stack.push(name.to_string(), masks);
                    }
                }
            }
            i = tag_end.max(i + 1);
        }
    }
    fn blank(out: &mut String, span: &str) {
        for byte in span.bytes() {
            out.push(if byte == b'\n' { '\n' } else { ' ' });
        }
    }
    let mut out = String::with_capacity(text.len());
    let mut open: Option<(u8, usize)> = None;
    let mut in_comment = false;
    let mut in_html: Option<HtmlEnd> = None;
    let mut prev_is_list = false;
    // Whether the previous line was prose a tag would be
    // inline in (not blank, heading, list, or table line).
    let mut paragraph_open = false;
    // Open elements and whether each masks structure
    // (ADR-279, ADR-280, ADR-283).
    let mut elements = ElementStack::default();
    for line in text.split_inclusive('\n') {
        let body = line.strip_suffix('\n').unwrap_or(line);
        if let Some((marker, len)) = open {
            if let Some((close_marker, close_len, tail)) = fence_run(body) {
                if close_marker == marker && close_len >= len && tail.trim().is_empty() {
                    open = None;
                }
            }
            blank(&mut out, line);
            prev_is_list = false;
            paragraph_open = false;
            continue;
        }
        if elements.any_masking() {
            // Inside a closed details element only the
            // summary shows, and inside a closed dialog or
            // a hidden element nothing does; every line
            // states no structure until the element closes
            // (ADR-279, ADR-280, ADR-283).
            // An unclosed element masks to the end,
            // fail-closed.
            scan_elements(body, &mut elements, false);
            if matches!(in_html, Some(HtmlEnd::BlankLine)) && body.trim().is_empty() {
                in_html = None;
            }
            blank(&mut out, line);
            prev_is_list = false;
            paragraph_open = false;
            continue;
        }
        if let Some(end) = &in_html {
            if matches!(end, HtmlEnd::BlankLine) && body.trim().is_empty() {
                in_html = None;
                out.push_str(line);
                prev_is_list = false;
                paragraph_open = false;
                continue;
            }
            let ends = html_block_ends(end, body);
            scan_elements(body, &mut elements, true);
            blank(&mut out, line);
            if ends {
                in_html = None;
            }
            prev_is_list = false;
            paragraph_open = false;
            continue;
        }
        if !in_comment {
            scan_elements(body, &mut elements, true);
            if elements.any_masking() {
                blank(&mut out, line);
                prev_is_list = false;
                paragraph_open = false;
                continue;
            }
            if let Some(end) = html_block_start(body, paragraph_open) {
                let ends = html_block_ends(&end, body);
                blank(&mut out, line);
                if !ends {
                    in_html = Some(end);
                }
                prev_is_list = false;
                paragraph_open = false;
                continue;
            }
            match fence_run(body) {
                // A backtick fence's info string may not itself
                // contain backticks (that line is prose with
                // inline code, not a fence opening).
                Some((b'`', _, info)) if info.contains('`') => {}
                Some((marker, len, _)) => {
                    open = Some((marker, len));
                    blank(&mut out, line);
                    prev_is_list = false;
                    paragraph_open = false;
                    continue;
                }
                None => {}
            }
            if indented_structure(body, prev_is_list) {
                blank(&mut out, line);
                // The block's own lines do not become the
                // parent a following indented line nests under.
                prev_is_list = false;
                paragraph_open = false;
                continue;
            }
        }
        // Outside a fence, mask each comment span on the line;
        // a comment may open and close several times per line
        // or span lines (unterminated masks to the end).
        let mut rest = line;
        loop {
            if in_comment {
                match rest.find("-->") {
                    Some(end) => {
                        blank(&mut out, &rest[..end + 3]);
                        rest = &rest[end + 3..];
                        in_comment = false;
                    }
                    None => {
                        blank(&mut out, rest);
                        break;
                    }
                }
            } else {
                match rest.find("<!--") {
                    Some(start) => {
                        out.push_str(&rest[..start]);
                        rest = &rest[start..];
                        in_comment = true;
                    }
                    None => {
                        out.push_str(rest);
                        break;
                    }
                }
            }
        }
        if body.trim().is_empty() {
            paragraph_open = false;
        } else {
            prev_is_list = is_list_line(body);
            let trimmed = body.trim_start();
            paragraph_open =
                !prev_is_list && !trimmed.starts_with('#') && !trimmed.starts_with('|');
        }
    }
    debug_assert_eq!(out.len(), text.len());
    out
}

/// A ticket id is `PREFIX-NNN` - an uppercase alphanumeric/hyphen prefix ending
/// in a numeric segment. Accepts both the legacy `T-401` form and namespaced
/// ids like `VA-RUST-001`, so a new wave does not require a parser change.
/// Rejects bare numbers, lowercase junk, and the literal `none`.
fn is_ticket_id(id: &str) -> bool {
    let id = id.trim();
    if id.is_empty() || id.eq_ignore_ascii_case("none") {
        return false;
    }
    let (prefix, last) = match id.rsplit_once('-') {
        Some(parts) => parts,
        None => return false,
    };
    if prefix.is_empty() || last.is_empty() {
        return false;
    }
    if !last.chars().all(|c| c.is_ascii_digit()) {
        return false;
    }
    prefix
        .chars()
        .all(|c| c.is_ascii_uppercase() || c.is_ascii_digit() || c == '-')
}

fn parse_queue_rows(section: &str) -> (Vec<QueueRow>, Vec<String>) {
    // Split one table line into trimmed cells. An escaped
    // pipe is title text, not a cell boundary (ADR-274):
    // splitting on it shifted every later cell, so a title
    // whose escaped fragments lined up with the status
    // vocabulary forged the row's status and depends_on.
    fn cells_of(line: &str) -> Vec<String> {
        let body = line.strip_prefix('|').unwrap_or(line);
        let body = match body.strip_suffix('|') {
            Some(head) if !head.ends_with('\\') => head,
            _ => body,
        };
        let mut cells: Vec<String> = vec![String::new()];
        let mut chars = body.chars().peekable();
        while let Some(c) = chars.next() {
            match c {
                '\\' if chars.peek() == Some(&'|') => {
                    chars.next();
                    cells.last_mut().expect("cell").push('|');
                }
                '|' => cells.push(String::new()),
                _ => cells.last_mut().expect("cell").push(c),
            }
        }
        cells.iter().map(|c| c.trim().to_string()).collect()
    }
    // A header cell as the contract names it: case, bold,
    // and code-span dressing state the same column.
    fn header_name(cell: &str) -> String {
        cell.trim()
            .trim_matches('*')
            .trim_matches('`')
            .trim()
            .to_ascii_lowercase()
    }
    fn is_delimiter(cells: &[String]) -> bool {
        !cells.is_empty()
            && cells.iter().all(|cell| {
                let cell = cell.trim().trim_start_matches(':').trim_end_matches(':');
                !cell.is_empty() && cell.bytes().all(|b| b == b'-')
            })
    }
    const COLUMNS: [&str; 6] = ["order", "id", "title", "status", "effort", "depends_on"];
    let mut rows = Vec::new();
    // ADR-446: a stated row that cannot bind is recorded
    // here for validate_contract to refuse by name. Dropping
    // it in silence certified a smaller or empty queue over
    // work a human had stated.
    let mut unbound: Vec<String> = Vec::new();
    let mut note_unbound = |line: &str, reason: String| {
        let excerpt: String = line.chars().take(120).collect();
        unbound.push(format!(
            "stated Queue row `{excerpt}` cannot bind: {reason}; fix the row to the six contract columns (order | id | title | status | effort | depends_on) or remove it"
        ));
    };
    // The column map the current table's header states
    // (ADR-276): canonical column -> cell index. `None` is
    // the headerless legacy shape, read positionally as
    // before; `Some(None)` is a malformed header (a
    // duplicated, missing, or unknown column, or a
    // delimiter row that does not match it), whose rows
    // state nothing, fail-closed, instead of being guessed
    // positionally against the rendered table. A non-table
    // line ends the table and its map.
    let mut columns: Option<Option<[usize; 6]>> = None;
    let lines: Vec<&str> = section.lines().collect();
    let mut index = 0;
    while index < lines.len() {
        let line = lines[index].trim();
        index += 1;
        if !line.starts_with('|') {
            columns = None;
            continue;
        }
        let cells = cells_of(line);
        // A header is a row naming the contract columns
        // directly above a delimiter row, as Markdown
        // renders a table. A data row cannot name four of
        // them, so it is never mistaken for a header.
        let names: Vec<String> = cells.iter().map(|c| header_name(c)).collect();
        let named = names
            .iter()
            .filter(|n| COLUMNS.contains(&n.as_str()))
            .count();
        if named >= 4 {
            if let Some(next) = lines.get(index) {
                let next = next.trim();
                if next.starts_with('|') && is_delimiter(&cells_of(next)) {
                    index += 1;
                    let mut map = [usize::MAX; 6];
                    let mut malformed =
                        cells.len() != COLUMNS.len() || cells_of(next).len() != cells.len();
                    for (cell_index, name) in names.iter().enumerate() {
                        match COLUMNS.iter().position(|c| c == name) {
                            Some(column) if map[column] == usize::MAX => {
                                map[column] = cell_index;
                            }
                            _ => malformed = true,
                        }
                    }
                    if map.contains(&usize::MAX) {
                        malformed = true;
                    }
                    columns = Some((!malformed).then_some(map));
                    continue;
                }
            }
        }
        if is_delimiter(&cells) {
            continue;
        }
        let map = match columns {
            Some(Some(map)) => map,
            Some(None) => {
                note_unbound(
                    line,
                    "the table header above it does not state the six contract columns exactly once"
                        .to_string(),
                );
                continue;
            }
            None => [0, 1, 2, 3, 4, 5],
        };
        // A surplus or missing unescaped cell is malformed
        // and states no row, fail-closed, never a dropped
        // cell (ADR-274) and never a dropped row (ADR-446).
        if cells.len() != 6 {
            note_unbound(line, format!("it states {} cells, expected 6", cells.len()));
            continue;
        }
        let cell = |column: usize| cells[map[column]].as_str();
        let order: i64 = match cell(0).parse() {
            Ok(n) => n,
            Err(_) => {
                note_unbound(
                    line,
                    format!("its order cell `{}` is not an integer", cell(0)),
                );
                continue;
            }
        };
        // Ticket ids are PREFIX-NNN (e.g. T-401, VA-RUST-001). Accept any
        // uppercase alphanumeric prefix ending in a numeric segment so new
        // waves can introduce their own namespaces without a parser change.
        if !is_ticket_id(cell(1)) {
            note_unbound(
                line,
                format!(
                    "its id cell `{}` is not a ticket id (uppercase prefix ending in a numeric segment, e.g. T-501)",
                    cell(1)
                ),
            );
            continue;
        }
        rows.push(QueueRow {
            order,
            id: cell(1).to_string(),
            title: cell(2).to_string(),
            status: cell(3).to_string(),
            effort: cell(4).to_string(),
            depends_on: cell(5).to_string(),
        });
    }
    (rows, unbound)
}

fn parse_steps(section: &str) -> Vec<Step> {
    let mut steps: Vec<Step> = Vec::new();
    for line in section.lines() {
        let trimmed = line.trim_start();
        // A step is `N. text` or `N) text` (ADR-278).
        if let Some((n, text)) = ordered_item(trimmed) {
            if n > 0 {
                steps.push(Step {
                    n,
                    text: text.trim().to_string(),
                    verify_command: None,
                    verify_expected: None,
                });
                continue;
            }
        }
        // `  - **Verify:** \`cmd\` -> expected` (any bullet
        // marker, ADR-278)
        if let Some(cur) = steps.last_mut() {
            if let Some((cmd, expected)) = parse_verify(trimmed) {
                cur.verify_command = Some(cmd);
                cur.verify_expected = Some(expected);
            }
        }
    }
    steps
}

fn parse_verify(line: &str) -> Option<(String, String)> {
    let (name, after) = field_line(line)?;
    if !name.eq_ignore_ascii_case("verify") {
        return None;
    }
    // The command is the text between the first pair of backticks.
    let inner = after.strip_prefix('`')?;
    let end = inner.find('`')?;
    let cmd = inner[..end].to_string();
    let rest = inner[end + 1..].trim_start();
    // Tolerate both the ASCII `->` and the Unicode `→` separator.
    let rest = rest
        .trim_start_matches("->")
        .trim_start_matches('\u{2192}')
        .trim();
    Some((cmd, rest.to_string()))
}

fn bullets(section: &str) -> Vec<String> {
    section
        .lines()
        .filter_map(bullet_rest)
        .map(str::trim)
        .map(|l| {
            // The contract tells authors to leave an empty relay_notes marker.
            let lower = l.to_ascii_lowercase();
            match lower.find("(empty until code runs)") {
                Some(i) => format!("{}{}", &l[..i], &l[i + "(empty until code runs)".len()..])
                    .trim()
                    .to_string(),
                None => l.to_string(),
            }
        })
        .filter(|l| !l.is_empty())
        .collect()
}

/// How many times a heading marker starts a line at a heading
/// boundary — the same recognition `between` uses, so the
/// ambiguity census counts exactly the sections the parser
/// could have read (ADR-262).
fn heading_count(text: &str, marker: &str) -> usize {
    let marker_level = marker.bytes().take_while(|b| *b == b'#').count();
    let marker_title = marker[marker_level..].trim_start();
    let lines: Vec<&str> = text.lines().collect();
    let mut count = 0;
    let mut prev_is_paragraph = false;
    for (index, line) in lines.iter().enumerate() {
        if let Some((level, heading)) = heading_text(line) {
            if level == marker_level
                && (heading == marker_title
                    || heading
                        .strip_prefix(marker_title)
                        .is_some_and(|tail| tail.starts_with([' ', '\t'])))
            {
                count += 1;
            }
        } else if marker_level <= 2
            && !prev_is_paragraph
            && strip_heading_indent(line).is_some_and(|t| t.trim_end() == marker_title)
            && lines
                .get(index + 1)
                .is_some_and(|next| setext_underline_level(next) == Some(marker_level))
        {
            count += 1;
        }
        prev_is_paragraph = is_paragraph_line(line);
    }
    count
}

/// How many `- **name:**` field lines (any bullet marker,
/// ADR-278) a section carries,
/// case-insensitively — the same recognition `field` uses,
/// plus the exact-spelling readers (`id`, `files_allowed`)
/// whose case variants state the same field to a human.
fn field_count(section: &str, name: &str) -> usize {
    section
        .lines()
        .filter(|line| {
            field_line(line).is_some_and(|(field_name, _)| field_name.eq_ignore_ascii_case(name))
        })
        .count()
}

fn note_duplicate(ambiguities: &mut Vec<String>, label: &str, count: usize) {
    if count > 1 {
        ambiguities.push(format!(
            "{label} is stated more than once ({count} times) - state it once; \
             the first statement is not silently preferred"
        ));
    }
}

pub fn parse_active_task(raw: &str) -> ActiveTask {
    // ADR-263/265/266/267: structure is read from the masked twin;
    // `original` is kept only to slice content prose
    // (context_inline) verbatim at the same offsets.
    let original = normalize(raw);
    let text = mask_fenced(&original);
    let queue_section = between(&text, "## Queue", Some("\n## ")).unwrap_or("");
    let (queue, unbound_queue_rows) = parse_queue_rows(queue_section);

    // The Active Ticket pointer is the sole execution pointer. The literal
    // value "none" is meaningful (no work assigned) and must survive here -
    // dropping it would turn a quiescent workspace into a false violation.
    let active_id = between(&text, "## Active Ticket", Some("\n## "))
        .and_then(|rest| {
            rest.lines().find_map(|l| {
                field_line(l)
                    .filter(|(name, _)| name.eq_ignore_ascii_case("id"))
                    .map(|(_, v)| v.to_string())
            })
        })
        .filter(|v| !v.is_empty());

    let mut active = None;
    if let Some(id) = active_id.as_deref() {
        if id != "none" {
            if let Some((sec_start, sec_end)) =
                between_span(&text, &format!("## Ticket {id}"), Some("\n## "))
            {
                let sec = &text[sec_start..sec_end];
                let sec_original = &original[sec_start..sec_end];
                let meta = between(sec, "### Meta", Some("\n### ")).unwrap_or("");
                let title = queue
                    .iter()
                    .find(|r| r.id == id)
                    .map(|r| r.title.clone())
                    .unwrap_or_default();

                // files_allowed is a multi-line list under its own Meta key.
                // Collect only the indented bullets that follow that key, so
                // sibling keys (status/effort/depends_on) are never absorbed.
                let files_allowed = {
                    let mut out = Vec::new();
                    let mut in_block = false;
                    for line in meta.lines() {
                        let t = line.trim();
                        // The key line itself opens the block, then continues.
                        if let Some((_, value)) = field_line(t)
                            .filter(|(name, _)| name.eq_ignore_ascii_case("files_allowed"))
                        {
                            in_block = true;
                            // An inline value (`- **files_allowed:** src/lib.rs`)
                            // is an allowlist too; dropping it silently
                            // would empty the hard allowlist.
                            let value = value.trim();
                            if !value.is_empty()
                                && !value.eq_ignore_ascii_case("none")
                                && !value.starts_with('(')
                            {
                                for path in value.split(',').map(str::trim) {
                                    if !path.is_empty() {
                                        out.push(path.to_string());
                                    }
                                }
                            }
                            continue;
                        }
                        if bullet_rest(t).is_none() {
                            // Prose closes the block: a plain bullet
                            // after it belongs to whatever follows,
                            // never to the allowlist.
                            if !t.is_empty() {
                                in_block = false;
                            }
                            continue;
                        }
                        // Any other `- **key:**` line closes it.
                        if bullet_rest(t).is_some_and(|rest| rest.starts_with("**")) {
                            in_block = false;
                            continue;
                        }
                        if in_block {
                            if let Some(v) = bullet_rest(t) {
                                let v = v.trim();
                                if v != "none" && !v.starts_with('(') && !v.is_empty() {
                                    out.push(v.to_string());
                                }
                            }
                        }
                    }
                    out
                };

                // Bounded by the next subsection: an appendix after
                // relay_notes must not forge verification evidence.
                let relay = between(sec, "### relay_notes", Some("\n### "));

                active = Some(Ticket {
                    id: id.to_string(),
                    title,
                    status: field(meta, "status"),
                    effort: field(meta, "effort"),
                    files_allowed,
                    // Content, not structure: sliced from the
                    // original so a fenced example inside the
                    // context survives verbatim (ADR-263).
                    context_inline: between_span_untrimmed(
                        sec,
                        "### context_inline",
                        Some("\n### "),
                    )
                    .map(|(start, end)| sec_original[start..end].trim().to_string())
                    .unwrap_or_default(),
                    steps: parse_steps(between(sec, "### Steps", Some("\n### ")).unwrap_or("")),
                    done_when: bullets(between(sec, "### done_when", Some("\n### ")).unwrap_or("")),
                    stop_when: bullets(between(sec, "### stop_when", Some("\n### ")).unwrap_or("")),
                    relay_notes: bullets(relay.unwrap_or("")),
                });
            }
        }
    }

    let snap_section = between(&text, "## Status Snapshot", Some("\n## ")).unwrap_or("");
    let snapshot = Snapshot {
        current_ticket: field(snap_section, "current_ticket"),
        completed_tickets: field(snap_section, "completed_tickets"),
        remaining_tickets: field(snap_section, "remaining_tickets"),
    };
    let wave_section = between(&text, "## Wave", Some("\n## ")).unwrap_or("");
    let wave_name = field(wave_section, "name");

    // ADR-262 ambiguity census: every singleton the parser
    // reads first-wins (or unions, for files_allowed) is
    // counted with the parser's own recognition rules; a
    // repeat is recorded for validate_contract to refuse,
    // never silently preferred or merged.
    let mut ambiguities = unbound_queue_rows;
    for marker in [
        "## Wave",
        "## Status Snapshot",
        "## Active Ticket",
        "## Queue",
    ] {
        note_duplicate(
            &mut ambiguities,
            &format!("`{marker}` section"),
            heading_count(&text, marker),
        );
    }
    // Any ticket section stated twice, pointed at or not: the
    // pointer may move to it next, and which copy is the
    // ticket must not depend on file order. A section
    // stating a ticket no Queue row states is judged in
    // the same census (ADR-504): the Queue is the complete
    // ordered work list, so stated work (Meta, allowlist,
    // steps) outside it certified beside a queue that
    // omitted it. Only a ticket-id-shaped heading states a
    // ticket here; `## Ticket Schema` and prose headings
    // state none, and a section for a non-active Queue row
    // is scoped work stated ahead.
    // Membership only (ADR-458): a Vec scan per heading
    // made a file of tens of thousands of ticket sections
    // quadratic in the census.
    let queue_ids: std::collections::HashSet<&str> =
        queue.iter().map(|row| row.id.as_str()).collect();
    let mut ticket_headings: std::collections::HashSet<&str> = std::collections::HashSet::new();
    let census_lines: Vec<&str> = text.lines().collect();
    let mut prev_is_paragraph = false;
    for (index, line) in census_lines.iter().enumerate() {
        let rest = match heading_text(line) {
            Some((2, heading)) => heading.strip_prefix("Ticket "),
            Some(_) => None,
            None if !prev_is_paragraph
                && census_lines
                    .get(index + 1)
                    .is_some_and(|next| setext_underline_level(next) == Some(2)) =>
            {
                strip_heading_indent(line).and_then(|t| t.trim_end().strip_prefix("Ticket "))
            }
            None => None,
        };
        prev_is_paragraph = is_paragraph_line(line);
        let Some(rest) = rest else {
            continue;
        };
        let id = rest.split_whitespace().next().unwrap_or("");
        if id.is_empty() {
            continue;
        }
        if ticket_headings.insert(id) {
            if is_ticket_id(id) && !queue_ids.contains(id) {
                ambiguities.push(format!(
                    "`## Ticket {id}` section states a ticket no Queue row states - \
                     scope {id} in the Queue or remove the section; the Queue is \
                     the complete ordered work list"
                ));
            }
        } else {
            note_duplicate(&mut ambiguities, &format!("`## Ticket {id}` section"), 2);
        }
    }
    let pointer_section = between(&text, "## Active Ticket", Some("\n## ")).unwrap_or("");
    note_duplicate(
        &mut ambiguities,
        "Active Ticket `id`",
        field_count(pointer_section, "id"),
    );
    for name in ["current_ticket", "completed_tickets", "remaining_tickets"] {
        note_duplicate(
            &mut ambiguities,
            &format!("Status Snapshot `{name}`"),
            field_count(snap_section, name),
        );
    }
    note_duplicate(
        &mut ambiguities,
        "Wave `name`",
        field_count(wave_section, "name"),
    );
    if let Some(id) = active_id.as_deref().filter(|id| *id != "none") {
        if let Some(sec) = between(&text, &format!("## Ticket {id}"), Some("\n## ")) {
            for marker in [
                "### Meta",
                "### context_inline",
                "### Steps",
                "### done_when",
                "### stop_when",
                "### relay_notes",
            ] {
                note_duplicate(
                    &mut ambiguities,
                    &format!("Ticket {id} `{marker}` subsection"),
                    heading_count(sec, marker),
                );
            }
            let meta = between(sec, "### Meta", Some("\n### ")).unwrap_or("");
            for name in ["status", "effort", "depends_on", "files_allowed"] {
                note_duplicate(
                    &mut ambiguities,
                    &format!("Ticket {id} Meta `{name}`"),
                    field_count(meta, name),
                );
            }
            // A second Verify line for one step last-wins in
            // parse_steps, swapping the command that proves it.
            let steps_section = between(sec, "### Steps", Some("\n### ")).unwrap_or("");
            let mut verify_for_current = 0usize;
            for line in steps_section.lines() {
                let trimmed = line.trim_start();
                let is_step = ordered_item(trimmed).is_some_and(|(n, _)| n > 0);
                if is_step {
                    verify_for_current = 0;
                } else if parse_verify(trimmed).is_some() {
                    verify_for_current += 1;
                    note_duplicate(
                        &mut ambiguities,
                        &format!("Ticket {id} step `Verify` line"),
                        verify_for_current,
                    );
                }
            }
        }
    }

    ActiveTask {
        wave_name,
        snapshot,
        active_id,
        queue,
        active,
        ambiguities,
    }
}

/// A simple `# Title` + `- **k:** v` file. Duplicate keys become a Vec so
/// per-entry fields (each KB's `Date:`) do not overwrite one another.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct StateFile {
    pub title: String,
    pub fields: Vec<(String, String)>,
}

impl StateFile {
    pub fn get(&self, key: &str) -> Option<&str> {
        self.fields
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(key))
            .map(|(_, v)| v.as_str())
    }

    pub fn all(&self, key: &str) -> Vec<&str> {
        self.fields
            .iter()
            .filter(|(k, _)| k.eq_ignore_ascii_case(key))
            .map(|(_, v)| v.as_str())
            .collect()
    }

    /// The operational singleton fields stated more than
    /// once, with their statement counts (ADR-499).
    /// `Blockers` and `Active Milestone` are read through
    /// the first statement only (`Workspace::blockers` /
    /// `milestone`), so a second statement, the
    /// append-instead-of-edit shape, was dropped while
    /// every surface certified the first as the whole.
    /// Per-entry fields (`Date:` and the wave log) keep
    /// repeating freely; only these singletons are judged.
    pub fn duplicate_singletons(&self) -> Vec<(&'static str, usize)> {
        ["Blockers", "Active Milestone"]
            .into_iter()
            .filter_map(|key| {
                let count = self.all(key).len();
                (count > 1).then_some((key, count))
            })
            .collect()
    }
}

pub fn parse_state_file(raw: &str) -> StateFile {
    // ADR-263/265/266/267: a fenced/commented title/field is content.
    let text = mask_fenced(&normalize(raw));
    let title = {
        let lines: Vec<&str> = text.lines().collect();
        let mut title = "";
        let mut prev_is_paragraph = false;
        for (index, line) in lines.iter().enumerate() {
            if let Some((1, heading)) = heading_text(line) {
                title = heading;
                break;
            }
            if !prev_is_paragraph
                && is_paragraph_line(line)
                && lines
                    .get(index + 1)
                    .is_some_and(|next| setext_underline_level(next) == Some(1))
            {
                title = strip_heading_indent(line).unwrap_or(line).trim_end();
                break;
            }
            prev_is_paragraph = is_paragraph_line(line);
        }
        title.trim().to_string()
    };
    let mut fields = Vec::new();
    for line in text.lines() {
        let Some((name, value)) = field_line(line) else {
            continue;
        };
        fields.push((name.trim().to_string(), value.to_string()));
    }
    StateFile { title, fields }
}

/// Split a `## KB-NNN - title` log into discrete entries. The old Electron
/// UI rendered one entry's field labels as if they were separate bugs, so the
/// native app parses entries properly.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LogEntry {
    pub id: String,
    pub title: String,
    pub body: String,
}

pub fn parse_log_entries(raw: &str) -> Vec<LogEntry> {
    // ADR-263/265/266/267: headings are detected on the masked
    // twin (a fenced example heading splits nothing); body
    // lines come from the original, example included.
    let original = normalize(raw);
    let masked = mask_fenced(&original);
    let mut out: Vec<LogEntry> = Vec::new();
    let original_lines: Vec<&str> = original.lines().collect();
    let masked_lines: Vec<&str> = masked.lines().collect();
    let mut prev_is_paragraph = false;
    let mut index = 0;
    while index < masked_lines.len() {
        let line = original_lines[index];
        let masked_line = masked_lines[index];
        // Only an unfenced heading splits entries; a fenced
        // one falls through to the body below. Any heading
        // spelling Markdown renders counts (ADR-270): an
        // indented or tab-separated ATX heading, or a setext
        // title underlined with `---`.
        let heading = match heading_text(masked_line) {
            Some((2, heading)) => Some(heading),
            Some(_) => None,
            None if !prev_is_paragraph
                && is_paragraph_line(masked_line)
                && masked_lines
                    .get(index + 1)
                    .is_some_and(|next| setext_underline_level(next) == Some(2)) =>
            {
                // The underline is part of the heading, not
                // the new entry's body.
                index += 1;
                Some(
                    strip_heading_indent(masked_line)
                        .unwrap_or(masked_line)
                        .trim_end(),
                )
            }
            None => None,
        };
        prev_is_paragraph = is_paragraph_line(masked_line);
        if let Some(heading) = heading {
            let heading = heading.trim();
            // Expected shape: `KB-001 - title` or `[ADR-008] title`.
            let (id, title) = if let Some(rest) = heading.strip_prefix('[') {
                match rest.split_once(']') {
                    Some((id, title)) => (id.trim().to_string(), title.trim().to_string()),
                    None => (String::new(), heading.to_string()),
                }
            } else {
                match heading.split_once(" - ") {
                    Some((id, title)) => (id.trim().to_string(), title.trim().to_string()),
                    None => (String::new(), heading.to_string()),
                }
            };
            out.push(LogEntry {
                id,
                title,
                body: String::new(),
            });
        } else if let Some(last) = out.last_mut() {
            last.body.push_str(line);
            last.body.push('\n');
        }
        index += 1;
    }
    out
}

/// Fail-closed consistency checks mirroring `.ai/ticket_contract.md`.
/// Returns a human-readable violation, or `None` when state is coherent.
pub fn validate_contract(parsed: &ActiveTask) -> Option<String> {
    let q = &parsed.queue;
    let id = parsed.active_id.as_deref();

    // ADR-262: a singleton stated twice is ambiguous before
    // any other check — the parsed first statement must not
    // certify a file whose second statement disagrees.
    if let Some(ambiguity) = parsed.ambiguities.first() {
        return Some(format!("Ambiguous active_task.md: {ambiguity}."));
    }

    // Duplicate ids make the pointer ambiguous before any other check.
    // ADR-458: the pairwise scan was quadratic in stated
    // rows; last-occurrence maps answer "stated again
    // later" in O(1) while the verdict still names the
    // first row, in statement order, whose id (then order)
    // repeats, exactly as the pairwise scan did.
    let mut last_id_at: std::collections::HashMap<&str, usize> = std::collections::HashMap::new();
    let mut last_order_at: std::collections::HashMap<i64, usize> = std::collections::HashMap::new();
    for (i, r) in q.iter().enumerate() {
        last_id_at.insert(r.id.as_str(), i);
        last_order_at.insert(r.order, i);
    }
    for (i, r) in q.iter().enumerate() {
        if last_id_at.get(r.id.as_str()).is_some_and(|last| *last > i) {
            return Some(format!("Queue contains duplicate id {}.", r.id));
        }
        if last_order_at.get(&r.order).is_some_and(|last| *last > i) {
            return Some(format!(
                "Queue order {} is stated more than once - orders must be unique.",
                r.order
            ));
        }
    }
    // Row lookup by id for the dependency checks below
    // (ADR-458): ids are unique past the duplicate check,
    // so the map states the same row a linear find did.
    let row_by_id: std::collections::HashMap<&str, &QueueRow> =
        q.iter().map(|r| (r.id.as_str(), r)).collect();

    // Status vocabulary is the contract's; a typo or capitalised
    // `Done` is named here instead of reading as unfinished work
    // forever with no explanation.
    for r in q {
        if !matches!(
            r.status.as_str(),
            "pending" | "in_progress" | "blocked" | "done" | "failed"
        ) {
            return Some(format!(
                "Queue row {} has status \"{}\" - expected pending/in_progress/blocked/done/failed.",
                r.id, r.status
            ));
        }
    }

    // ADR-501: the Status Snapshot is synchronized state
    // a cold agent resumes from, so a snapshot ticket the
    // Queue contradicts fails closed instead of certifying
    // beside it: a current or remaining ticket no Queue
    // row states, an unfinished current ticket the Active
    // Ticket pointer does not state, a completed ticket
    // whose row is unfinished, or a remaining ticket whose
    // row is done. Only bare ticket ids are judged: prose
    // (`none scoped yet - ...`) states no ticket, a
    // historical completed id no row states any more is
    // history, and a quiescent snapshot naming the last
    // done ticket as current beside a `none` pointer is
    // the finished shape, not a contradiction.
    fn snapshot_ids(value: Option<&str>) -> Vec<String> {
        value
            .unwrap_or("")
            .split([',', ';', ' ', '\t'])
            .map(|token| token.trim_matches(['`', '*', '(', ')', '[', ']', '.']))
            .filter(|token| is_ticket_id(token))
            .map(str::to_string)
            .collect()
    }
    if let Some(current) = snapshot_ids(parsed.snapshot.current_ticket.as_deref())
        .into_iter()
        .next()
    {
        match row_by_id.get(current.as_str()) {
            None => {
                return Some(format!(
                    "Status Snapshot current_ticket {current} is not in the Queue - refresh the snapshot to state the pointed ticket, or scope {current} in the Queue."
                ));
            }
            Some(row) if !row.is_done() && id != Some(current.as_str()) => {
                return Some(format!(
                    "Status Snapshot current_ticket {current} is unfinished (Queue status \"{}\") but the Active Ticket pointer states {} - refresh the snapshot or move the pointer so they agree.",
                    row.status,
                    id.unwrap_or("nothing")
                ));
            }
            Some(_) => {}
        }
    }
    for completed in snapshot_ids(parsed.snapshot.completed_tickets.as_deref()) {
        if let Some(row) = row_by_id.get(completed.as_str()) {
            if !row.is_done() {
                return Some(format!(
                    "Status Snapshot completed_tickets states {completed}, whose Queue status is \"{}\" - a ticket is completed only when its Queue row is done; refresh the snapshot.",
                    row.status
                ));
            }
        }
    }
    for remaining in snapshot_ids(parsed.snapshot.remaining_tickets.as_deref()) {
        match row_by_id.get(remaining.as_str()) {
            None => {
                return Some(format!(
                    "Status Snapshot remaining_tickets states {remaining}, which is not in the Queue - scope it in the Queue or refresh the snapshot."
                ));
            }
            Some(row) if row.is_done() => {
                return Some(format!(
                    "Status Snapshot remaining_tickets states {remaining}, whose Queue row is done - refresh the snapshot so remaining work is the unfinished Queue rows."
                ));
            }
            Some(_) => {}
        }
    }

    // ADR-295: the dependency graph of unfinished rows
    // must be startable. Only the active row's depends_on
    // was checked, so a pending row depending on a missing
    // id, on itself, or on a cycle of unfinished rows
    // validated as coherent while no session could ever
    // start it. A pending chain on unfinished rows is
    // ordinary queue order and a done row's dependency
    // states history, so neither is refused here; the
    // active row's stricter done-dependency rule below
    // is unchanged.
    let deps_of = |row: &QueueRow| -> Vec<String> {
        row.depends_on
            .split(',')
            .map(str::trim)
            .filter(|d| !d.is_empty() && !d.eq_ignore_ascii_case("none"))
            .map(str::to_string)
            .collect()
    };
    for row in q.iter().filter(|r| !r.is_done()) {
        for dep in deps_of(row) {
            if dep == row.id {
                return Some(format!(
                    "Queue row {} depends_on itself - a ticket cannot wait on its own completion.",
                    row.id
                ));
            }
            if !row_by_id.contains_key(dep.as_str()) {
                return Some(format!(
                    "{} depends_on {dep}, which is not in the Queue.",
                    row.id
                ));
            }
        }
    }
    // Cycle check over unfinished rows only: an edge to a
    // done row terminates, since that dependency is met.
    fn visit(
        id: &str,
        row_by_id: &std::collections::HashMap<&str, &QueueRow>,
        deps_of: &dyn Fn(&QueueRow) -> Vec<String>,
        path: &mut Vec<String>,
        settled: &mut std::collections::HashSet<String>,
    ) -> Option<Vec<String>> {
        if settled.contains(id) {
            return None;
        }
        if let Some(at) = path.iter().position(|s| s == id) {
            let mut cycle = path[at..].to_vec();
            cycle.push(id.to_string());
            return Some(cycle);
        }
        let row = row_by_id.get(id)?;
        path.push(id.to_string());
        for dep in deps_of(row) {
            if row_by_id.get(dep.as_str()).is_some_and(|r| !r.is_done()) {
                if let Some(cycle) = visit(&dep, row_by_id, deps_of, path, settled) {
                    return Some(cycle);
                }
            }
        }
        path.pop();
        settled.insert(id.to_string());
        None
    }
    let mut settled: std::collections::HashSet<String> = std::collections::HashSet::new();
    for row in q.iter().filter(|r| !r.is_done()) {
        let mut path: Vec<String> = Vec::new();
        if let Some(cycle) = visit(&row.id, &row_by_id, &deps_of, &mut path, &mut settled) {
            return Some(format!(
                "Queue dependency cycle: {} - no row in the cycle can start.",
                cycle.join(" -> ")
            ));
        }
    }

    let work_remains = q.iter().any(|r| !r.is_done());

    let id = match id {
        None => return Some("Active Ticket pointer section is missing.".to_string()),
        Some("none") => {
            return if work_remains {
                let open = q
                    .iter()
                    .filter(|r| !r.is_done())
                    .map(|r| r.id.as_str())
                    .collect::<Vec<_>>()
                    .join(", ");
                Some(format!(
                    "Active Ticket is \"none\" but unfinished Queue rows remain: {open}."
                ))
            } else {
                None
            }
        }
        Some(other) => other,
    };

    let pointed: Vec<&QueueRow> = q.iter().filter(|r| r.id == id).collect();
    if pointed.len() != 1 {
        return Some(format!(
            "Queue must contain exactly one row for Active Ticket {id}, found {}.",
            pointed.len()
        ));
    }
    let row = pointed[0];
    if row.status != "pending" && row.status != "in_progress" {
        return Some(format!(
            "Active Ticket {id} has Queue status \"{}\" - expected pending/in_progress.",
            row.status
        ));
    }
    // The contract: the pointed ticket Meta must exist exactly
    // once. A pointer at a queue row with no ticket section is
    // contradictory state, not a coherent workspace.
    let Some(ticket) = &parsed.active else {
        return Some(format!(
            "Active Ticket {id} has no `## Ticket {id}` section - the pointed Meta must exist."
        ));
    };
    match &ticket.status {
        None => {
            return Some(format!(
                "Ticket {id} Meta has no status - expected \"{}\" to match the Queue.",
                row.status
            ));
        }
        Some(status) if status != &row.status => {
            return Some(format!(
                "Status mismatch: Meta \"{status}\" vs Queue \"{}\" for {id}.",
                row.status
            ));
        }
        Some(_) => {}
    }
    // Duplicate step numbers make the resume point ambiguous.
    // ADR-458: counted once instead of rescanned per step;
    // the first stated number that repeats is still named.
    let mut step_counts: std::collections::HashMap<i64, usize> = std::collections::HashMap::new();
    for step in &ticket.steps {
        *step_counts.entry(step.n).or_insert(0) += 1;
    }
    for step in &ticket.steps {
        if step_counts.get(&step.n).is_some_and(|count| *count > 1) {
            return Some(format!(
                "Ticket {id} declares step {} more than once - step numbers must be unique.",
                step.n
            ));
        }
    }

    // Every dependency must exist and be done.
    for dep in row
        .depends_on
        .split(',')
        .map(str::trim)
        .filter(|d| !d.is_empty() && !d.eq_ignore_ascii_case("none"))
    {
        match row_by_id.get(dep).copied() {
            None => return Some(format!("{id} depends_on {dep}, which is not in the Queue.")),
            Some(dep_row) if dep_row.status != "done" => {
                return Some(format!(
                    "{id} depends_on {dep}, whose status is \"{}\" - must be done.",
                    dep_row.status
                ))
            }
            Some(_) => {}
        }
    }

    None
}

/// A step counts as verified ONLY when a SINGLE relay note
/// states success evidence FOR that exact step (ADR-294):
/// evidence is attributed to the nearest preceding step
/// mention in its sentence (word-boundary matched, so
/// "step 12" never satisfies "step 1"), or to an explicit
/// "for/on step N" after it in its clause. Another step's
/// pass, or an unrelated pass in the next sentence, states
/// nothing about a step mentioned as pending. Cross-note
/// leakage is impossible.
pub fn verified_steps(steps: &[Step], relay_notes: &[String]) -> Vec<i64> {
    // ADR-269/271/273/275: mention and evidence must sit
    // outside inline code spans, struck-through text, markup
    // internals, and hidden HTML - a quoted example entry
    // states what success would look like, a crossed-out
    // claim is retracted, and a link destination, an HTML
    // attribute, or a hidden element's body is never
    // rendered; none of them states that it happened. Code spans blank
    // first, so a tilde or tag quoted as code strikes nothing
    // outside it, and struck text blanks before markup so a
    // deletion tag is read as retraction, not as a bare tag.
    let lowered: Vec<String> = relay_notes
        .iter()
        .map(|n| strip_markup_internals(&strip_struck(&strip_code_spans(&n.to_lowercase()))))
        .collect();
    let attributed: Vec<i64> = lowered
        .iter()
        .flat_map(|note| attributed_evidence_steps(note))
        .collect();
    steps
        .iter()
        .filter(|s| attributed.contains(&s.n))
        .map(|s| s.n)
        .collect()
}

/// Blank inline code spans (delimiters included) to spaces
/// (ADR-269). A span opens on a run of backticks and closes
/// on the next run of the same length; an unmatched or
/// backslash-escaped backtick is literal text, as rendered.
fn strip_code_spans(note: &str) -> String {
    let chars: Vec<char> = note.chars().collect();
    let mut out: Vec<char> = chars.clone();
    let mut i = 0;
    while i < chars.len() {
        if chars[i] != '`' {
            i += 1;
            continue;
        }
        // An odd run of backslashes before it escapes it.
        let backslashes = chars[..i].iter().rev().take_while(|c| **c == '\\').count();
        let run = chars[i..].iter().take_while(|c| **c == '`').count();
        if backslashes % 2 == 1 {
            i += run;
            continue;
        }
        // Find the closing run of exactly this length.
        let mut j = i + run;
        let mut close = None;
        while j < chars.len() {
            if chars[j] == '`' {
                let len = chars[j..].iter().take_while(|c| **c == '`').count();
                if len == run {
                    close = Some(j + len);
                    break;
                }
                j += len;
            } else {
                j += 1;
            }
        }
        match close {
            Some(end) => {
                for slot in &mut out[i..end] {
                    *slot = ' ';
                }
                i = end;
            }
            None => i += run,
        }
    }
    out.into_iter().collect()
}

/// Blank struck-through text (delimiters included) to
/// spaces (ADR-271): GFM `~~...~~` / `~...~` and the HTML
/// `<del>`/`<s>`/`<strike>` forms. Struck text is retracted,
/// not stated, so a crossed-out pass claim verifies nothing.
/// An unmatched or backslash-escaped tilde is literal text
/// as rendered, spaces just inside the delimiters make no
/// strikethrough, and an unclosed deletion tag strikes to
/// the end of the note, fail-closed.
fn strip_struck(note: &str) -> String {
    // A struck HTML tag opening at `i`: its name and the
    // index just past its `>`, when it is a complete tag.
    fn struck_tag(chars: &[char], i: usize, closing: bool) -> Option<(&'static str, usize)> {
        let mut j = i + 1;
        if closing {
            if chars.get(j) != Some(&'/') {
                return None;
            }
            j += 1;
        }
        for name in ["del", "strike", "s"] {
            let name_chars: Vec<char> = name.chars().collect();
            if chars[j..].starts_with(&name_chars) {
                let after = j + name_chars.len();
                let boundary = chars
                    .get(after)
                    .is_some_and(|c| *c == '>' || *c == '/' || c.is_whitespace());
                if !boundary {
                    continue;
                }
                let end = chars[after..].iter().position(|c| *c == '>')? + after + 1;
                return Some((name, end));
            }
        }
        None
    }
    let chars: Vec<char> = note.chars().collect();
    let mut out: Vec<char> = chars.clone();
    let mut open_tag: Option<(&'static str, usize)> = None;
    let mut i = 0;
    while i < chars.len() {
        if let Some((name, depth)) = open_tag {
            if chars[i] == '<' {
                if let Some((close_name, end)) = struck_tag(&chars, i, true) {
                    if close_name == name {
                        for slot in &mut out[i..end] {
                            *slot = ' ';
                        }
                        open_tag = (depth > 1).then_some((name, depth - 1));
                        i = end;
                        continue;
                    }
                }
                if let Some((open_name, end)) = struck_tag(&chars, i, false) {
                    if open_name == name {
                        for slot in &mut out[i..end] {
                            *slot = ' ';
                        }
                        open_tag = Some((name, depth + 1));
                        i = end;
                        continue;
                    }
                }
            }
            out[i] = ' ';
            i += 1;
            continue;
        }
        if chars[i] == '<' {
            if let Some((name, end)) = struck_tag(&chars, i, false) {
                for slot in &mut out[i..end] {
                    *slot = ' ';
                }
                open_tag = Some((name, 1));
                i = end;
                continue;
            }
        }
        if chars[i] == '~' {
            let run = chars[i..].iter().take_while(|c| **c == '~').count();
            let backslashes = chars[..i].iter().rev().take_while(|c| **c == '\\').count();
            let opener_ok = run <= 2
                && backslashes % 2 == 0
                && chars
                    .get(i + run)
                    .is_some_and(|c| !c.is_whitespace() && *c != '~');
            if opener_ok {
                // Find the closing run of the same length,
                // not escaped and not preceded by a space.
                let mut j = i + run;
                let mut close = None;
                while j < chars.len() {
                    if chars[j] == '~' {
                        let len = chars[j..].iter().take_while(|c| **c == '~').count();
                        let escaped =
                            chars[..j].iter().rev().take_while(|c| **c == '\\').count() % 2 == 1;
                        if len == run && !escaped && !chars[j - 1].is_whitespace() {
                            close = Some(j + len);
                            break;
                        }
                        j += len;
                    } else {
                        j += 1;
                    }
                }
                if let Some(end) = close {
                    for slot in &mut out[i..end] {
                        *slot = ' ';
                    }
                    i = end;
                    continue;
                }
            }
            i += run;
            continue;
        }
        i += 1;
    }
    out.into_iter().collect()
}

/// Blank markup internals (ADR-273, ADR-275, ADR-279): link
/// destinations and titles, reference labels and
/// definitions, HTML tags with their attributes, HTML
/// comments, and the body of an element that renders
/// nothing (a `hidden` attribute, invisibility styling
/// such as `display:none` or zero `opacity`, or a
/// script/style/
/// template/title body, or a code/pre/textarea/xmp/
/// listing/plaintext literal body, ADR-284), a closed
/// details element's
/// body beyond its summary, a closed dialog element's
/// whole body, and an image's alt text.
/// None of that text is rendered,
/// so evidence hiding in `[Step 1](/pass)`, a link title,
/// `<span title="PASS">`, or `<span hidden>Step 1: PASS`
/// states nothing; the link text and visible HTML inner
/// text stay, as rendered. An autolink (`<https://...>`)
/// shows its URL and stays, and an escaped bracket is
/// literal text.
fn strip_markup_internals(note: &str) -> String {
    fn escaped(chars: &[char], i: usize) -> bool {
        chars[..i].iter().rev().take_while(|c| **c == '\\').count() % 2 == 1
    }
    /// Is the `[` at `i` an image's alt-text bracket: an
    /// unescaped `!` directly before it (ADR-279)?
    fn is_image(chars: &[char], i: usize) -> bool {
        i > 0 && chars[i - 1] == '!' && !escaped(chars, i - 1)
    }
    fn blank(out: &mut [char], from: usize, to: usize) {
        for slot in &mut out[from..to] {
            *slot = ' ';
        }
    }
    /// Index just past the `]` matching the `[` at `open`,
    /// honouring nesting and escapes, or `None`.
    fn bracket_end(chars: &[char], open: usize) -> Option<usize> {
        let mut depth = 0usize;
        let mut i = open;
        while i < chars.len() {
            match chars[i] {
                '[' if !escaped(chars, i) => depth += 1,
                ']' if !escaped(chars, i) => {
                    depth -= 1;
                    if depth == 0 {
                        return Some(i + 1);
                    }
                }
                _ => {}
            }
            i += 1;
        }
        None
    }

    /// Index just past the `>` ending the tag that starts
    /// at `i` (`<`), honouring quoted attribute values, or
    /// `None` when the tag never completes.
    fn tag_end(chars: &[char], i: usize) -> Option<usize> {
        let mut quote: Option<char> = None;
        let mut k = i + 1;
        while k < chars.len() {
            match quote {
                Some(q) if chars[k] == q && !escaped(chars, k) => quote = None,
                Some(_) => {}
                None if chars[k] == '"' || chars[k] == '\'' => quote = Some(chars[k]),
                None if chars[k] == '>' => return Some(k + 1),
                None => {}
            }
            k += 1;
        }
        None
    }
    fn hides_body(name: &str, attrs: &[char]) -> bool {
        let attrs: String = attrs.iter().collect();
        tag_hides_body(name, &attrs)
    }
    fn has_open_attr(attrs: &[char]) -> bool {
        let attrs: String = attrs.iter().collect();
        has_bool_attr(&attrs, "open")
    }
    /// The rendered summary text inside a closed details
    /// body (ADR-279): the first `<summary>` that is not
    /// itself hidden and does not belong to a nested
    /// element, with its own markup internals blanked.
    /// `None` when the element shows only the default
    /// label. Returns the char range and its stripped text.
    fn summary_text(chars: &[char], from: usize, to: usize) -> Option<(usize, usize, String)> {
        let mut i = from;
        while i < to {
            if chars[i] == '<' && !escaped(chars, i) {
                let closing = chars.get(i + 1) == Some(&'/');
                let name_at = i + 1 + usize::from(closing);
                let mut j = name_at;
                while chars
                    .get(j)
                    .is_some_and(|c| c.is_ascii_alphanumeric() || *c == '-')
                {
                    j += 1;
                }
                let name: String = chars[name_at..j].iter().collect();
                let boundary = chars
                    .get(j)
                    .is_some_and(|c| c.is_whitespace() || *c == '>' || *c == '/');
                if boundary && name == "details" && !closing {
                    return None;
                }
                if boundary && name == "summary" && !closing {
                    let end = tag_end(chars, i)?;
                    if hides_body(&name, &chars[j..end - 1]) {
                        return None;
                    }
                    let mut k = end;
                    while k < to {
                        if chars[k..].starts_with(&['<', '/', 's', 'u', 'm', 'm', 'a', 'r', 'y'])
                            && chars
                                .get(k + 9)
                                .is_some_and(|c| c.is_whitespace() || *c == '>' || *c == '/')
                        {
                            let inner: String = chars[end..k].iter().collect();
                            return Some((end, k, strip_markup_internals(&inner)));
                        }
                        k += 1;
                    }
                    return None;
                }
            }
            i += 1;
        }
        None
    }
    /// Index just past the close tag matching the hidden
    /// element `name` whose body starts at `from`, counting
    /// nested elements of the same name. An unclosed hidden
    /// element hides to the end of the note, fail-closed.
    fn hidden_body_end(chars: &[char], name: &str, from: usize) -> usize {
        // `<plaintext>` has no closing tag (ADR-284).
        if name == "plaintext" {
            return chars.len();
        }
        let name_chars: Vec<char> = name.chars().collect();
        let mut depth = 1usize;
        let mut i = from;
        while i < chars.len() {
            if chars[i] == '<' && !escaped(chars, i) {
                let closing = chars.get(i + 1) == Some(&'/');
                let name_at = i + 1 + usize::from(closing);
                if chars[name_at..].starts_with(&name_chars)
                    && chars
                        .get(name_at + name_chars.len())
                        .is_some_and(|c| c.is_whitespace() || *c == '>' || *c == '/')
                {
                    let Some(end) = tag_end(chars, i) else {
                        return chars.len();
                    };
                    if closing {
                        depth -= 1;
                        if depth == 0 {
                            return end;
                        }
                    } else {
                        // ADR-290: the slash is ignored on a
                        // non-void element, so a same-name
                        // self-closing tag still opens one
                        // more level the close must match.
                        depth += 1;
                    }
                    i = end;
                    continue;
                }
            }
            i += 1;
        }
        chars.len()
    }
    let chars: Vec<char> = note.chars().collect();
    let mut out: Vec<char> = chars.clone();
    // A link reference definition states nothing on the page:
    // `[label]: destination "title"` renders as nothing, so a
    // note in that shape is blanked whole, fail-closed.
    let first = chars.iter().position(|c| !c.is_whitespace()).unwrap_or(0);
    if chars.get(first) == Some(&'[') && chars.get(first + 1) != Some(&'^') {
        if let Some(end) = bracket_end(&chars, first) {
            if chars.get(end) == Some(&':') {
                blank(&mut out, 0, chars.len());
                return out.into_iter().collect();
            }
        }
    }
    let mut i = 0;
    while i < chars.len() {
        if chars[i] == '<' && !escaped(&chars, i) {
            // HTML comment: invisible, unclosed blanks to the
            // end of the note, fail-closed.
            if chars[i..].starts_with(&['<', '!', '-', '-']) {
                let close = (i + 4..chars.len().saturating_sub(2))
                    .find(|&j| chars[j..].starts_with(&['-', '-', '>']));
                let end = close.map_or(chars.len(), |j| j + 3);
                blank(&mut out, i, end);
                i = end;
                continue;
            }
            // A complete HTML tag: blank it with its attributes,
            // keep the visible inner text. An element that
            // renders nothing (ADR-275) blanks its body too,
            // nested same-name elements included. An autolink
            // is no tag (the name runs into `:`/`@`), and an
            // incomplete tag is literal text as rendered.
            let mut j = i + 1;
            let closing = chars.get(j) == Some(&'/');
            if closing {
                j += 1;
            }
            let name_start = j;
            while chars
                .get(j)
                .is_some_and(|c| c.is_ascii_alphanumeric() || *c == '-')
            {
                j += 1;
            }
            let is_tag = j > name_start
                && chars[name_start].is_ascii_alphabetic()
                && chars
                    .get(j)
                    .is_some_and(|c| c.is_whitespace() || *c == '>' || *c == '/');
            if is_tag {
                if let Some(end) = tag_end(&chars, i) {
                    let name: String = chars[name_start..j].iter().collect();
                    let void = matches!(
                        name.as_str(),
                        "area"
                            | "base"
                            | "br"
                            | "col"
                            | "embed"
                            | "hr"
                            | "img"
                            | "input"
                            | "link"
                            | "meta"
                            | "param"
                            | "source"
                            | "track"
                            | "wbr"
                    );
                    if !closing && name == "dialog" && !has_open_attr(&chars[j..end - 1]) {
                        // A closed dialog renders nothing at
                        // all (ADR-280): no summary shows,
                        // so the whole element blanks. An
                        // unclosed element hides to the end,
                        // fail-closed; an open dialog's body
                        // is rendered text and stays below.
                        let body_end = hidden_body_end(&chars, &name, end);
                        blank(&mut out, i, body_end);
                        i = body_end;
                        continue;
                    }
                    if !closing
                        && name == "details"
                        && !hides_body(&name, &chars[j..end - 1])
                        && !has_open_attr(&chars[j..end - 1])
                    {
                        // A closed details element shows only
                        // its summary (ADR-279): blank the
                        // whole element, then restore the
                        // rendered summary text. An unclosed
                        // element hides to the end, fail-closed.
                        let body_end = hidden_body_end(&chars, &name, end);
                        let summary = summary_text(&chars, end, body_end);
                        blank(&mut out, i, body_end);
                        if let Some((start, stop, text)) = summary {
                            for (slot, c) in out[start..stop].iter_mut().zip(text.chars()) {
                                *slot = c;
                            }
                        }
                        i = body_end;
                        continue;
                    }
                    // ADR-290: a self-closing slash on a
                    // non-void element is ignored by the
                    // browser, so `<span hidden/>` still
                    // opens a hidden element.
                    let end = if !closing && !void && hides_body(&name, &chars[j..end - 1]) {
                        hidden_body_end(&chars, &name, end)
                    } else {
                        end
                    };
                    blank(&mut out, i, end);
                    i = end;
                    continue;
                }
            }
            i += 1;
            continue;
        }
        if chars[i] == '[' && !escaped(&chars, i) {
            if let Some(text_end) = bracket_end(&chars, i) {
                match chars.get(text_end) {
                    // Inline link/image: blank the brackets and
                    // the `(destination "title")` tail, keep the
                    // rendered text (scanned on, so a nested
                    // image destination blanks too).
                    Some('(') => {
                        let mut depth = 0usize;
                        let mut quote: Option<char> = None;
                        let mut k = text_end;
                        let mut close = None;
                        while k < chars.len() {
                            let c = chars[k];
                            match quote {
                                Some(q) if c == q && !escaped(&chars, k) => quote = None,
                                Some(_) => {}
                                None if (c == '"' || c == '\'') && chars[k - 1].is_whitespace() => {
                                    quote = Some(c)
                                }
                                None if c == '<'
                                    && (chars[k - 1] == '(' || chars[k - 1].is_whitespace()) =>
                                {
                                    while k < chars.len() && chars[k] != '>' {
                                        k += 1;
                                    }
                                }
                                None if c == '(' && !escaped(&chars, k) => depth += 1,
                                None if c == ')' && !escaped(&chars, k) => {
                                    depth -= 1;
                                    if depth == 0 {
                                        close = Some(k + 1);
                                        break;
                                    }
                                }
                                None => {}
                            }
                            k += 1;
                        }
                        if let Some(end) = close {
                            if is_image(&chars, i) {
                                // An image shows the picture,
                                // not its alt text (ADR-279).
                                blank(&mut out, i - 1, end);
                                i = end;
                            } else {
                                out[i] = ' ';
                                blank(&mut out, text_end - 1, end);
                                i += 1;
                            }
                            continue;
                        }
                    }
                    // Reference link: the label is not rendered.
                    Some('[') => {
                        if let Some(label_end) = bracket_end(&chars, text_end) {
                            if is_image(&chars, i) {
                                blank(&mut out, i - 1, label_end);
                                i = label_end;
                            } else {
                                out[i] = ' ';
                                blank(&mut out, text_end - 1, label_end);
                                i += 1;
                            }
                            continue;
                        }
                    }
                    _ => {}
                }
            }
            i += 1;
            continue;
        }
        i += 1;
    }
    out.into_iter().collect()
}

/// Every "step N" mention in a masked note as
/// (start, end, n) char spans (ADR-294). The recognition
/// is the one mentions_step always used: a non-word char
/// before, exactly one space, then the number, so the
/// prefix trap ("step 1" inside "step 12") cannot fire.
fn step_mentions(chars: &[char]) -> Vec<(usize, usize, i64)> {
    let mut out = Vec::new();
    let mut i = 0;
    while i + 5 < chars.len() {
        if chars[i..i + 5] == ['s', 't', 'e', 'p', ' ']
            && (i == 0 || !is_word_char(chars[i - 1]))
            && chars[i + 5].is_ascii_digit()
        {
            let mut j = i + 5;
            while j < chars.len() && chars[j].is_ascii_digit() {
                j += 1;
            }
            let digits: String = chars[i + 5..j].iter().collect();
            if let Ok(n) = digits.parse::<i64>() {
                out.push((i, j, n));
            }
            i = j;
        } else {
            i += 1;
        }
    }
    out
}

/// Does a sentence end between two char offsets? A
/// newline, or `.`/`!`/`?` followed by whitespace or the
/// end, ends the sentence a mention can claim evidence
/// in; a dot inside a file name ("parser.rs, PASS") and
/// a semicolon (the rerun shape, "ran the suite; PASS")
/// do not (ADR-294).
fn sentence_break_between(chars: &[char], from: usize, to: usize) -> bool {
    (from..to).any(|i| {
        chars[i] == '\n'
            || (matches!(chars[i], '.' | '!' | '?')
                && chars.get(i + 1).is_none_or(|c| c.is_whitespace()))
    })
}

/// The steps one masked note states success evidence
/// for (ADR-294). Each evidence span is attributed to an
/// explicit "for/on step N" following it in its clause,
/// else to the nearest preceding step mention with no
/// sentence break between mention and evidence, else to
/// no step at all: "step 1 pending; step 2: PASS"
/// verifies step 2 only, and "step 1 pending. Smoke:
/// PASS" verifies nothing, while "step 1: PASS, next
/// step 2" still verifies step 1 because a bare following
/// mention claims no evidence.
fn attributed_evidence_steps(note: &str) -> Vec<i64> {
    let chars: Vec<char> = note.chars().collect();
    let mentions = step_mentions(&chars);
    let mut out = Vec::new();
    for (start, end) in success_evidence_spans(&chars) {
        let explicit = mentions
            .iter()
            .filter(|(m_start, _, _)| *m_start >= end)
            .take_while(|(m_start, _, _)| {
                !chars[end..*m_start]
                    .iter()
                    .any(|c| matches!(c, ';' | '.' | '!' | '?' | '\n'))
            })
            .find(|(m_start, _, _)| {
                let before: String = chars[..*m_start].iter().collect();
                matches!(
                    before
                        .split(|c: char| !(c.is_ascii_alphanumeric() || c == '\''))
                        .rfind(|w| !w.is_empty()),
                    Some("for" | "on")
                )
            });
        let owner = explicit.map(|(_, _, n)| *n).or_else(|| {
            mentions
                .iter()
                .rev()
                .find(|(_, m_end, _)| {
                    *m_end <= start && !sentence_break_between(&chars, *m_end, start)
                })
                .map(|(_, _, n)| *n)
        });
        if let Some(n) = owner {
            out.push(n);
        }
    }
    out
}

fn is_word_char(c: char) -> bool {
    c.is_ascii_alphanumeric() || c == '_'
}

/// Words that turn nearby success evidence into its opposite or
/// into a hope: "did not pass", "no pass yet", "expected exit 0,
/// got 1" must never verify a step. Only the same clause counts
/// (a `;`/`.` boundary resets), so "did not pass; reran: PASS"
/// still verifies on the second, unnegated evidence.
const EVIDENCE_NEGATORS: &[&str] = &[
    "not",
    "no",
    "never",
    "didn't",
    "didnt",
    "don't",
    "dont",
    "cannot",
    "can't",
    "cant",
    "without",
    "expected",
    "expect",
    "expecting",
    "should",
    "want",
    "wanted",
    "hoping",
    "hope",
    "failed",
    "failure",
];

fn evidence_negated(chars: &[char], evidence_start: usize) -> bool {
    let clause_start = chars[..evidence_start]
        .iter()
        .rposition(|c| matches!(c, ';' | '.' | '!' | '?' | '\n'))
        .map_or(0, |i| i + 1);
    let before: String = chars[clause_start..evidence_start].iter().collect();
    let words: Vec<&str> = before
        .split(|c: char| !(c.is_ascii_alphanumeric() || c == '\''))
        .filter(|w| !w.is_empty())
        .collect();
    words
        .iter()
        .rev()
        .take(4)
        .any(|w| EVIDENCE_NEGATORS.contains(w))
}

/// Is this evidence stated as a future, a requirement, a
/// question, or a pending outcome rather than an
/// occurrence (ADR-292)? A modal immediately before it
/// ("will pass", "must exit 0"), a "needs/going/hopes
/// to" infinitive, a `?` directly after it, or a
/// pending/not/never/expected/required/or/fail qualifier
/// directly after it states a pass that has not
/// happened. Only the words touching the evidence
/// count, so "may merge: PASS" and "PASS, will merge
/// next" still state the pass that ran, and a clause
/// boundary resets the modal exactly as it resets a
/// negator.
fn evidence_is_future(chars: &[char], start: usize, end: usize) -> bool {
    if chars.get(end) == Some(&'?') {
        return true;
    }
    let clause_start = chars[..start]
        .iter()
        .rposition(|c| matches!(c, ';' | '.' | '!' | '?' | '\n'))
        .map_or(0, |i| i + 1);
    let before: String = chars[clause_start..start].iter().collect();
    let words: Vec<&str> = before
        .split(|c: char| !(c.is_ascii_alphanumeric() || c == '\''))
        .filter(|w| !w.is_empty())
        .collect();
    let modal = matches!(
        words.last(),
        Some(&"will" | &"would" | &"could" | &"can" | &"may" | &"might" | &"shall" | &"must")
    ) || (words.last() == Some(&"to")
        && matches!(
            words.get(words.len().saturating_sub(2)),
            Some(
                &"needs"
                    | &"need"
                    | &"has"
                    | &"have"
                    | &"ought"
                    | &"going"
                    | &"about"
                    | &"hopes"
                    | &"hope"
                    | &"hoping"
                    | &"aims"
                    | &"aim"
                    | &"plans"
                    | &"plan"
                    | &"tries"
                    | &"trying"
                    | &"attempts"
            )
        ));
    if modal {
        return true;
    }
    let after: String = chars[end..].iter().collect();
    let next_word = after
        .split(|c: char| !(c.is_ascii_alphanumeric() || c == '\''))
        .find(|w| !w.is_empty());
    matches!(
        next_word,
        Some(
            "pending"
                | "not"
                | "never"
                | "expected"
                | "required"
                | "or"
                | "fail"
                | "failed"
                | "failure"
        )
    )
}

/// Every stated success-evidence span in a masked note
/// (ADR-294): \bpass\b and \bexit(\s*code)?\s*[:=]?\s*0\b,
/// each unnegated and not future/conditional (ADR-292).
/// Spans, not a boolean, so attribution can tell which
/// step each pass was stated for.
fn success_evidence_spans(chars: &[char]) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    for start in word_occurrence_starts(chars, "pass") {
        if evidence_negated(chars, start) || evidence_is_future(chars, start, start + 4) {
            continue;
        }
        out.push((start, start + 4));
    }
    for i in 0..chars.len() {
        if !chars[i..].starts_with(&['e', 'x', 'i', 't']) {
            continue;
        }
        if i > 0 && is_word_char(chars[i - 1]) {
            continue;
        }
        if evidence_negated(chars, i) {
            continue;
        }
        let mut j = i + 4;
        // optional whitespace then "code"
        while j < chars.len() && chars[j].is_whitespace() {
            j += 1;
        }
        if chars[j..].starts_with(&['c', 'o', 'd', 'e']) {
            j += 4;
        }
        // optional whitespace, optional :/=, optional whitespace, then '0'
        while j < chars.len() && chars[j].is_whitespace() {
            j += 1;
        }
        if j < chars.len() && (chars[j] == ':' || chars[j] == '=') {
            j += 1;
        }
        while j < chars.len() && chars[j].is_whitespace() {
            j += 1;
        }
        if j < chars.len() && chars[j] == '0' {
            let after_ok = j + 1 >= chars.len() || !is_word_char(chars[j + 1]);
            if after_ok && !evidence_is_future(chars, i, j + 1) {
                out.push((i, j + 1));
            }
        }
    }
    out.sort_unstable();
    out
}

fn word_occurrence_starts(chars: &[char], needle: &str) -> Vec<usize> {
    let nd: Vec<char> = needle.chars().collect();
    let mut out = Vec::new();
    if chars.len() < nd.len() {
        return out;
    }
    for start in 0..=chars.len() - nd.len() {
        if chars[start..start + nd.len()] != nd[..] {
            continue;
        }
        let before_ok = start == 0 || !is_word_char(chars[start - 1]);
        let after = start + nd.len();
        let after_ok = after >= chars.len() || !is_word_char(chars[after]);
        if before_ok && after_ok {
            out.push(start);
        }
    }
    out
}
