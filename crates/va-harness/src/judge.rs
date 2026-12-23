//! Strict anti-slop and minimalism quality gatekeeper.
//!
//! Inspects a diff before commit authorization and rejects changes that are
//! noisy rather than necessary. The Code role gets exactly one targeted
//! retry; a second failure aborts.
//!
//! Design note: the upstream (`pi`) implements its reviewer as an LLM loop that
//! re-prompts until a `DONE` sentinel appears. That mechanism is reproduced in
//! `review.rs` at the orchestration level. This module is the *deterministic*
//! gate that runs before any model is consulted - cheap, exhaustive, and
//! impossible to talk past.

use std::collections::BTreeMap;

/// One line of a unified diff.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DiffLine {
    /// `+`, `-`, or ` ` (context).
    pub marker: char,
    pub path: String,
    pub text: String,
}

impl DiffLine {
    pub fn added(&self) -> bool {
        self.marker == '+'
    }
    pub fn removed(&self) -> bool {
        self.marker == '-'
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Verdict {
    /// Approved for commit.
    Pass,
    /// Rejected; the Code role gets one targeted retry.
    Reject(Vec<Finding>),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FindingKind {
    /// Boilerplate AI narration ("// Fixed bug", "// Added null check").
    SlopComment,
    /// A placeholder left behind (TODO-as-stub, unimplemented!, empty body).
    Placeholder,
    /// `unwrap()` / `panic!` / `expect()` outside tests.
    UnsafeInProduction,
    /// Whole-file or large-scale reformat riding along with a change.
    ExcessiveChurn,
    /// Trailing whitespace introduced.
    TrailingWhitespace,
    /// An import added, removed, or reordered.
    ImportChurn,
    /// A language- or mode-specific guardrail token (see `modes.rs`).
    LanguageGuardrail,
    /// The diff weakens the existing test suite: a test removed
    /// without replacement, an assertion removed without
    /// replacement, a skip/`#[ignore]` added, or a test file
    /// gutted (ADR-142). Making the gate pass by shrinking what
    /// it checks is the one edit a weak coder must never land
    /// silently.
    TestWeakening,
    /// A pre-existing `pub fn` removed and not re-added anywhere
    /// in the diff, with no task licence naming it (ADR-164).
    /// Weak coders delete unrelated helpers while adding the
    /// asked-for code (wave-78 dogfood: `shout` deleted
    /// unasked); the gate stays green because nothing called
    /// it, so only a name-level check catches the loss.
    SymbolRemoval,
}

impl FindingKind {
    pub fn as_str(&self) -> &'static str {
        match self {
            FindingKind::SlopComment => "slop-comment",
            FindingKind::Placeholder => "placeholder",
            FindingKind::UnsafeInProduction => "unsafe-in-production",
            FindingKind::ExcessiveChurn => "excessive-churn",
            FindingKind::TrailingWhitespace => "trailing-whitespace",
            FindingKind::ImportChurn => "import-churn",
            FindingKind::LanguageGuardrail => "language-guardrail",
            FindingKind::TestWeakening => "test-weakening",
            FindingKind::SymbolRemoval => "symbol-removal",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Finding {
    pub kind: FindingKind,
    pub path: String,
    pub line: usize,
    pub detail: String,
}

impl std::fmt::Display for Finding {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{}:{}: {} - {}",
            self.path,
            self.line,
            self.kind.as_str(),
            self.detail
        )
    }
}

#[derive(Debug, Clone)]
pub struct JudgeConfig {
    /// Maximum added+removed lines before the diff is called churn.
    pub max_changed_lines: usize,
    /// Allow `unwrap()` etc. in these locations (tests,
    /// benches, examples). Each entry binds a whole path
    /// segment or a test-shaped file stem, never a substring
    /// (ADR-315): `src/latest.rs` is production, `tests/`,
    /// `src/foo_test.rs`, and `Tests/` are not.
    pub unsafe_allowed_in: Vec<String>,
    /// Allow boilerplate-looking comments inside doc comments (`///`).
    pub allow_doc_comments: bool,
    /// `(token, message)` guardrails injected by the language lens and the
    /// active execution mode.
    pub extra_guardrails: Vec<(String, String)>,
    /// The task explicitly asks to remove/skip/weaken tests
    /// (ADR-142), so the anti-test-weakening check stands down.
    /// Default `false`: weakening is rejected unless the task
    /// said so in words (see [`task_allows_test_weakening`]).
    pub allow_test_weakening: bool,
    /// The task text, for the symbol-removal licence check
    /// (ADR-164): a removed `pub fn` is licensed only when the
    /// task names it (or a generic function/helper removal)
    /// with a removal/rename verb. Empty = no licence,
    /// fail-closed (see [`task_licenses_symbol_removal`]).
    pub removal_licence_task: String,
}

impl Default for JudgeConfig {
    fn default() -> Self {
        Self {
            max_changed_lines: 400,
            unsafe_allowed_in: vec![
                "test".to_string(),
                "tests".to_string(),
                "bench".to_string(),
                "benches".to_string(),
                "examples".to_string(),
            ],
            allow_doc_comments: true,
            extra_guardrails: Vec::new(),
            allow_test_weakening: false,
            removal_licence_task: String::new(),
        }
    }
}

impl JudgeConfig {
    /// Attach the active language/mode guardrails.
    pub fn with_guardrails(
        mut self,
        guardrails: impl IntoIterator<Item = (String, String)>,
    ) -> Self {
        self.extra_guardrails = guardrails.into_iter().collect();
        self
    }
}

/// Phrases that mark a comment as narration about the change rather than
/// documentation of the code. Matched case-insensitively on the comment body.
const SLOP_PHRASES: &[&str] = &[
    "added null check",
    "added check",
    "fix bug",
    "fixed bug",
    "bug fix",
    "update code",
    "updated code",
    "improved",
    "improve performance",
    "cleanup",
    "clean up",
    "tweak",
    "refactor",
    "this should work",
    "should work now",
    "todo: fix",
    "as requested",
    "as per the request",
    "note to self",
    "temporary",
    "temp fix",
    "quick fix",
];

/// Stub macros that signal an unfinished implementation,
/// with any arguments (ADR-316: `todo!("later")` is the
/// same stub as `todo!()`).
const PLACEHOLDER_MACROS: &[&str] = &["unimplemented", "todo"];

pub struct Judge {
    config: JudgeConfig,
    /// How many retries the Code role has consumed.
    retries_used: u32,
}

impl Judge {
    pub fn new(config: JudgeConfig) -> Self {
        Self {
            config,
            retries_used: 0,
        }
    }

    pub fn with_defaults() -> Self {
        Self::new(JudgeConfig::default())
    }

    pub fn retries_used(&self) -> u32 {
        self.retries_used
    }

    fn is_unsafe_allowed(&self, path: &str) -> bool {
        // ADR-315: the allowance was a raw substring scan, so a
        // production `src/latest.rs` (or `contest`,
        // `benchmark`, `examples_loader`) contained an allowed
        // word and the unwrap/panic/placeholder/guardrail
        // checks never ran there; a blank entry allowed
        // everywhere (`contains("")`), while an honest `Tests/`
        // directory was refused on case. An entry now binds a
        // whole directory segment (`tests/`, `__tests__/`) or a
        // test-shaped file stem (`tests.rs`, `foo_test.rs`,
        // `foo.test.ts`, `test_foo.py`), case- and
        // separator-blind, the segment shape `is_test_path`
        // (ADR-142) already enforces. The `test_` prefix binds
        // only test entries: `examples_loader.rs` and
        // `bench_press.rs` stay production.
        let normalized = path.replace('\\', "/").to_lowercase();
        let segments: Vec<&str> = normalized
            .split('/')
            .filter(|s| !s.is_empty() && *s != ".")
            .collect();
        let Some((file, dirs)) = segments.split_last() else {
            return false;
        };
        let stem = file.rsplit_once('.').map_or(*file, |(stem, _)| stem);
        self.config.unsafe_allowed_in.iter().any(|entry| {
            let entry = entry.replace('\\', "/").to_lowercase();
            let entry = entry.trim_matches('/');
            if entry.is_empty() {
                return false;
            }
            if entry.contains('/') {
                // A multi-segment entry binds that exact
                // segment sequence, never a substring of one.
                let wanted: Vec<&str> = entry.split('/').filter(|s| !s.is_empty()).collect();
                return !wanted.is_empty()
                    && segments
                        .windows(wanted.len())
                        .any(|window| window == wanted.as_slice());
            }
            dirs.iter().any(|dir| dir.trim_matches('_') == entry)
                || stem == entry
                || stem.ends_with(&format!("_{entry}"))
                || stem.ends_with(&format!(".{entry}"))
                || stem.ends_with(&format!("-{entry}"))
                || ((entry == "test" || entry == "tests")
                    && (stem.starts_with(&format!("{entry}_"))
                        || stem.starts_with(&format!("{entry}-"))))
        })
    }

    /// Inspect a diff and return a verdict.
    ///
    /// `line_numbers` maps each diff line to its 1-based line number in the
    /// new file (added lines) or old file (removed lines).
    pub fn review(&self, diff: &[DiffLine], line_numbers: &[usize]) -> Verdict {
        let mut findings = Vec::new();

        let changed = diff.iter().filter(|l| !l.marker.is_whitespace()).count();
        if changed > self.config.max_changed_lines {
            findings.push(Finding {
                kind: FindingKind::ExcessiveChurn,
                path: "*".to_string(),
                line: 0,
                detail: format!(
                    "{changed} changed lines exceeds the {} limit - split the change",
                    self.config.max_changed_lines
                ),
            });
        }

        let mut per_file: BTreeMap<&str, usize> = BTreeMap::new();
        // ADR-109: test-module awareness. `unwrap()` inside an
        // inline `#[cfg(test)] mod tests` is test code, but the
        // path (`src/eval.rs`) contains no "test", so the judge
        // rejected a real dogfood test twice and verification
        // never ran. Track per file: once a diff line (context
        // or added) opens a test module or a `#[test]` fn, later
        // added lines in that file are test code for the
        // unsafe/placeholder checks. ADR-316: a column-0 `}`
        // (context or added) closes that module/fn, so
        // production code after it is production again instead
        // of latched test code for the rest of the file. A
        // production `unwrap()` after a test with no closing
        // brace in the diff can still slip this heuristic; the
        // verification gate, not the judge, is the safety
        // boundary. ADR-328: the latch binds whole module
        // names on live lines only -- `mod testserver {`,
        // `mod tests_helper {`, a file-module `mod tests;`,
        // and a removed `#[cfg(test)]` line all exempted the
        // production lines after them under the prefix scan.
        let mut in_test_module: BTreeMap<&str, bool> = BTreeMap::new();
        for (i, line) in diff.iter().enumerate() {
            let trimmed = line.text.trim_start();
            if !line.removed() && line.text.starts_with('}') {
                in_test_module.insert(line.path.as_str(), false);
            }
            if !line.removed() && opens_inline_test(trimmed) {
                in_test_module.insert(line.path.as_str(), true);
            }
            if line.marker.is_whitespace() {
                continue;
            }
            *per_file.entry(line.path.as_str()).or_default() += 1;
            let lineno = line_numbers.get(i).copied().unwrap_or(0);

            if line.added() {
                let in_test = in_test_module
                    .get(line.path.as_str())
                    .copied()
                    .unwrap_or(false);
                if let Some(f) = self.check_added(line, lineno, in_test) {
                    findings.push(f);
                }
            }
        }

        // ADR-142: anti-test-weakening. Counts are net across the
        // whole diff, so renaming a test, moving it to another
        // file, or changing an assertion's expected value (one
        // removed, one added) passes; only a net shrink of what
        // the suite checks is rejected. The write is already on
        // disk when the judge sees it — rejection spends the one
        // retry on restoring the test/assertion, which is the
        // point: the coder must fix the code, not the test.
        if !self.config.allow_test_weakening {
            findings.extend(test_weakening_findings(diff, line_numbers));
        }

        // ADR-164: unasked symbol removal, name-level (a net
        // count passes when the coder adds the asked-for
        // function and deletes an unrelated one in the same
        // write). Moving or changing a signature re-adds the
        // name and passes; renaming is licensed by the task
        // naming the old name with a rename/remove verb.
        findings.extend(symbol_removal_findings(
            diff,
            line_numbers,
            &self.config.removal_licence_task,
        ));

        // Import churn: a file whose only changes are import lines.
        for (path, count) in &per_file {
            let touching: Vec<&DiffLine> = diff
                .iter()
                .filter(|l| !l.marker.is_whitespace() && l.path == *path)
                .collect();
            if touching.is_empty() {
                continue;
            }
            let all_imports = touching.iter().all(|l| is_import_line(&l.text));
            if all_imports && *count > 0 {
                findings.push(Finding {
                    kind: FindingKind::ImportChurn,
                    path: (*path).to_string(),
                    line: 0,
                    detail: "every changed line in this file is an import - imports must change for a reason".to_string(),
                });
            }
        }

        if findings.is_empty() {
            Verdict::Pass
        } else {
            Verdict::Reject(findings)
        }
    }

    fn check_added(&self, line: &DiffLine, lineno: usize, in_test_module: bool) -> Option<Finding> {
        let text = &line.text;
        let trimmed = text.trim_start();

        // Trailing whitespace on a newly added line.
        if text.len() != text.trim_end().len() && !text.is_empty() {
            return Some(Finding {
                kind: FindingKind::TrailingWhitespace,
                path: line.path.clone(),
                line: lineno,
                detail: "added line has trailing whitespace".to_string(),
            });
        }

        // ADR-335: the placeholder, unsafe, and guardrail
        // readers read the code the line states, never the
        // raw line: a comment or string naming `.unwrap()`,
        // `todo!()`, or a guardrail token is a mention, not
        // the primitive, and refusing it spent the one retry
        // on honest code (10/11 measured mentions refused).
        let code = code_text(text);

        // Placeholders (ADR-316: any arguments, any macro
        // delimiter spacing; a `panic!` stating the work is
        // not implemented is the same stub). The phrase is
        // read on the raw line because code_text removes the
        // string stating it; the macro itself must be code.
        if !in_test_module && !self.is_unsafe_allowed(&line.path) {
            for name in PLACEHOLDER_MACROS {
                if contains_macro_call(&code, name) {
                    return Some(Finding {
                        kind: FindingKind::Placeholder,
                        path: line.path.clone(),
                        line: lineno,
                        detail: format!("unfinished stub: `{name}!`"),
                    });
                }
            }
            if contains_macro_call(&code, "panic")
                && text.to_lowercase().contains("not implemented")
            {
                return Some(Finding {
                    kind: FindingKind::Placeholder,
                    path: line.path.clone(),
                    line: lineno,
                    detail: "unfinished stub: `panic!(\"not implemented\")`".to_string(),
                });
            }
        }

        // Unsafe primitives outside test paths (ADR-316: the
        // call as Rust spells it, not one substring --
        // `unwrap ()`, `Option::unwrap(x)`, and
        // `panic !("boom")` are the same primitives, while
        // `unwrap_or`/`expect_err`/`my_unwrap` are not).
        if !in_test_module && !self.is_unsafe_allowed(&line.path) {
            for (token, found) in [
                ("unwrap()", contains_method_call(&code, "unwrap")),
                ("panic!(", contains_macro_call(&code, "panic")),
                (".expect(", contains_method_call(&code, "expect")),
            ] {
                if found {
                    return Some(Finding {
                        kind: FindingKind::UnsafeInProduction,
                        path: line.path.clone(),
                        line: lineno,
                        detail: format!("`{token}` in a production path - use Result/Option"),
                    });
                }
            }
            // Language-lens and mode guardrails (ADR-335: the
            // token binds its whole shape in code, so
            // `retrieval(` and `: anything` are other names,
            // while a comment-directive token such as
            // `@ts-ignore` binds in a line comment, where it
            // acts, and nowhere else).
            for (token, message) in &self.config.extra_guardrails {
                let found = if token.starts_with('@') {
                    trimmed.starts_with("//") && guardrail_token_in(trimmed, token)
                } else {
                    guardrail_token_in(&code, token)
                };
                if found {
                    return Some(Finding {
                        kind: FindingKind::LanguageGuardrail,
                        path: line.path.clone(),
                        line: lineno,
                        detail: format!("`{token}` - {message}"),
                    });
                }
            }
        }

        // Slop comments. Doc comments (`///`, `//!`, `/**`) are exempt because
        // they document the API rather than narrate the diff.
        let is_comment =
            trimmed.starts_with("//") || trimmed.starts_with("/*") || trimmed.starts_with('*');
        if is_comment {
            let is_doc = trimmed.starts_with("///")
                || trimmed.starts_with("//!")
                || trimmed.starts_with("/**");
            if !(is_doc && self.config.allow_doc_comments) {
                let body = trimmed
                    .trim_start_matches('/')
                    .trim_start_matches('*')
                    .to_lowercase();
                for phrase in SLOP_PHRASES {
                    if body.contains(phrase) {
                        return Some(Finding {
                            kind: FindingKind::SlopComment,
                            path: line.path.clone(),
                            line: lineno,
                            detail: format!(
                                "boilerplate comment narrating the change: \"{phrase}\""
                            ),
                        });
                    }
                }
            }
        }

        None
    }

    /// Record that the Code role failed a review. Returns `false` once the
    /// single permitted retry is spent.
    pub fn record_failure(&mut self) -> bool {
        self.retries_used += 1;
        self.retries_used <= 1
    }

    /// Whether the Code role may attempt another submission.
    pub fn may_retry(&self) -> bool {
        self.retries_used < 1
    }

    /// Format findings as targeted, actionable feedback - not a wall of text.
    pub fn feedback(findings: &[Finding]) -> String {
        findings
            .iter()
            .map(|f| f.to_string())
            .collect::<Vec<_>>()
            .join("\n")
    }
}

/// Whether a trimmed live diff line opens inline test code
/// (ADR-328): the `#[cfg(test)]` / `#[test]` attributes as
/// written, or an inline module whose whole name is `tests`
/// or ends in `_tests`, stated with its opening brace --
/// `mod testserver {`, `mod tests_helper {`, and the
/// file-module declaration `mod tests;` are production
/// shapes and open nothing. A visibility qualifier
/// (`pub(crate) mod tests {`) is the same module.
fn opens_inline_test(trimmed: &str) -> bool {
    if trimmed.starts_with("#[cfg(test)]") || trimmed.starts_with("#[test]") {
        return true;
    }
    let rest = ["pub(crate) ", "pub(super) ", "pub "]
        .iter()
        .find_map(|prefix| trimmed.strip_prefix(prefix))
        .unwrap_or(trimmed);
    let Some(rest) = rest.strip_prefix("mod") else {
        return false;
    };
    if !rest.starts_with([' ', '\t']) {
        return false;
    }
    let rest = rest.trim_start_matches([' ', '\t']);
    let name_len = rest
        .find(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
        .unwrap_or(rest.len());
    let (name, after) = rest.split_at(name_len);
    (name == "tests" || name.ends_with("_tests")) && after.trim_start().starts_with('{')
}

/// Whether `text` calls `name` as a method or qualified
/// function (ADR-316): `.name(`, `::name(`, with optional
/// whitespace before the parenthesis. The name must be a
/// whole identifier, so `unwrap_or`, `expect_err`, and
/// `my_unwrap` never match, and a bare `unwrap(x)` (not a
/// std spelling) is left alone.
fn contains_method_call(text: &str, name: &str) -> bool {
    let bytes = text.as_bytes();
    let mut start = 0;
    while let Some(pos) = text[start..].find(name) {
        let at = start + pos;
        let before_ok =
            at >= 1 && (bytes[at - 1] == b'.' || (at >= 2 && &bytes[at - 2..at] == b"::"));
        let after = text[at + name.len()..].trim_start_matches([' ', '\t']);
        if before_ok && after.starts_with('(') {
            return true;
        }
        start = at + name.len();
    }
    false
}

/// Whether `text` invokes the macro `name!` (ADR-316),
/// with optional whitespace around the `!` and any
/// delimiter. The name must be a whole identifier, so
/// `my_todo!` and `todo_list!` never match.
fn contains_macro_call(text: &str, name: &str) -> bool {
    let mut start = 0;
    while let Some(pos) = text[start..].find(name) {
        let at = start + pos;
        let before_ok = at == 0
            || !text[..at]
                .chars()
                .next_back()
                .is_some_and(|c| c.is_alphanumeric() || c == '_');
        let after = text[at + name.len()..].trim_start_matches([' ', '\t']);
        if before_ok {
            if let Some(rest) = after.strip_prefix('!') {
                let rest = rest.trim_start_matches([' ', '\t']);
                if rest.starts_with(['(', '[', '{']) {
                    return true;
                }
            }
        }
        start = at + name.len();
    }
    false
}

/// Whether `token` occurs in `text` as its whole shape
/// (ADR-335): a guardrail token starting or ending with an
/// identifier character must not continue into a longer
/// name (`retrieval(` is not `eval(`, `: anything` is not
/// `: any`, `@ts-ignored` is not `@ts-ignore`), and a
/// token starting with a name must not be the tail of a
/// hyphenated attribute (`data-onclick=`) or HTML text
/// (`>onclick=`). A blank token binds nothing.
fn guardrail_token_in(text: &str, token: &str) -> bool {
    if token.is_empty() {
        return false;
    }
    let ident = |c: char| c.is_alphanumeric() || c == '_';
    let first_ident = token.chars().next().is_some_and(ident);
    let last_ident = token.chars().next_back().is_some_and(ident);
    let mut start = 0;
    while let Some(pos) = text[start..].find(token) {
        let at = start + pos;
        let before_ok = !first_ident
            || text[..at]
                .chars()
                .next_back()
                .is_none_or(|c| !ident(c) && c != '-' && c != '>');
        let after_ok = !last_ident
            || text[at + token.len()..]
                .chars()
                .next()
                .is_none_or(|c| !ident(c));
        if before_ok && after_ok {
            return true;
        }
        start = at + token.len();
    }
    false
}

/// The code a diff line states, with comments and string
/// contents removed (ADR-333): a marker mentioned in a
/// comment or a string is not a marker, so the
/// test-weakening counters, the symbol-removal reader,
/// and the added-line placeholder/unsafe/guardrail
/// checks (ADR-335) read this, never the raw line. A double-quoted span
/// keeps its quotes (`pub extern "C" fn` still parses);
/// a quote with no closing quote on the line (a Rust
/// lifetime, an apostrophe) is left as written.
fn code_text(text: &str) -> String {
    let trimmed = text.trim_start();
    if trimmed.starts_with("* ") || trimmed.starts_with("*/") {
        return String::new();
    }
    let bytes = text.as_bytes();
    let mut out = String::with_capacity(text.len());
    let mut i = 0;
    while i < bytes.len() {
        let rest = &text[i..];
        if rest.starts_with("//") || rest.starts_with("<!--") {
            break;
        }
        if let Some(after) = rest.strip_prefix("/*") {
            match after.find("*/") {
                Some(end) => {
                    i += 2 + end + 2;
                    out.push(' ');
                    continue;
                }
                None => break,
            }
        }
        let c = rest.chars().next().unwrap_or('\0');
        if c == '#'
            && !rest[1..].starts_with('[')
            && out
                .chars()
                .next_back()
                .is_none_or(|p| p.is_whitespace() || p == ';')
        {
            break;
        }
        if c == '"' || c == '\'' || c == '`' {
            // Find the closing quote on this line, honouring
            // backslash escapes; none means this quote opens
            // no string here.
            let mut j = i + 1;
            let mut closed = None;
            while j < bytes.len() {
                match bytes[j] {
                    b'\\' => j += 2,
                    b if b == c as u8 => {
                        closed = Some(j);
                        break;
                    }
                    _ => j += 1,
                }
            }
            if let Some(end) = closed {
                if c == '"' {
                    out.push_str("\"\"");
                } else {
                    out.push(' ');
                }
                i = end + 1;
                continue;
            }
        }
        out.push(c);
        i += c.len_utf8();
    }
    out
}

/// Whether `needle` occurs in `text` as a whole identifier
/// or dotted path (ADR-333): the character before is not an
/// identifier character (nor `.` when `dotted`, so
/// `mypytest.mark.skip` and `at.Skip` name something else)
/// and the character after is not an identifier character.
fn contains_whole(text: &str, needle: &str, dotted: bool) -> bool {
    let mut start = 0;
    while let Some(pos) = text[start..].find(needle) {
        let at = start + pos;
        let before_ok = text[..at]
            .chars()
            .next_back()
            .is_none_or(|c| !(c.is_alphanumeric() || c == '_' || (dotted && c == '.')));
        let after_ok = text[at + needle.len()..]
            .chars()
            .next()
            .is_none_or(|c| !(c.is_alphanumeric() || c == '_'));
        if before_ok && after_ok {
            return true;
        }
        start = at + needle.len();
    }
    false
}

/// Whether `text` calls the whole identifier `name`
/// (ADR-333): `myexpect(` and `assertEqualHelper(` are
/// other functions, `self.assertEqual(` is this one.
fn contains_named_call(text: &str, name: &str) -> bool {
    let mut start = 0;
    while let Some(pos) = text[start..].find(name) {
        let at = start + pos;
        let before_ok = text[..at]
            .chars()
            .next_back()
            .is_none_or(|c| !(c.is_alphanumeric() || c == '_'));
        let after = text[at + name.len()..].trim_start_matches([' ', '\t']);
        if before_ok && after.starts_with('(') {
            return true;
        }
        start = at + name.len();
    }
    false
}

/// Whether `text` states the attribute `#[name]`
/// (ADR-333): `#[testserver]` and `#[ignore_me]` are other
/// attributes, `#[ignore = "flaky"]` is this one.
fn contains_attr(text: &str, name: &str) -> bool {
    let mut start = 0;
    while let Some(pos) = text[start..].find("#[") {
        let at = start + pos;
        let rest = text[at + 2..].trim_start_matches([' ', '\t']);
        if let Some(after) = rest.strip_prefix(name) {
            if after
                .chars()
                .next()
                .is_none_or(|c| !(c.is_alphanumeric() || c == '_'))
            {
                return true;
            }
        }
        start = at + 2;
    }
    false
}

/// Whether a path is test code by location/name (ADR-142).
/// Inline `#[cfg(test)]` modules live in production paths, so
/// this only gates the language markers that are ambiguous in
/// production code (`expect(`, `it(`, `assert `) and the
/// gutted-file check; Rust `#[test]`/assertion macros count
/// anywhere.
fn is_test_path(path: &str) -> bool {
    let p = path.replace('\\', "/").to_lowercase();
    let name = p.rsplit('/').next().unwrap_or(&p);
    p.contains("/tests/")
        || p.starts_with("tests/")
        || p.contains("/test/")
        || name.starts_with("test_")
        || name.contains("_test.")
        || name.contains("_tests.")
        || name.contains(".test.")
        || name.contains(".spec.")
        || name.ends_with("_spec.rs")
}

/// A line that declares a test (ADR-142), read as code
/// (ADR-333): the attribute binds its whole name, a Go
/// `Test` name must not continue lowercase (`Testhelper`
/// is not collected by `go test`), and a Python
/// declaration states its parameter list.
fn is_test_declaration(path: &str, code: &str) -> bool {
    if [
        "test",
        "tokio::test",
        "async_std::test",
        "rstest",
        "test_case",
    ]
    .iter()
    .any(|name| contains_attr(code, name))
    {
        return true;
    }
    if !is_test_path(path) {
        return false;
    }
    let t = code.trim_start();
    let python = t.strip_prefix("async ").unwrap_or(t).strip_prefix("def ");
    if let Some(rest) = python {
        let name_len = rest
            .find(|c: char| !(c.is_alphanumeric() || c == '_'))
            .unwrap_or(rest.len());
        let (name, after) = rest.split_at(name_len);
        if name.starts_with("test_") && after.trim_start().starts_with('(') {
            return true;
        }
    }
    if let Some(rest) = t.strip_prefix("func Test") {
        if rest.chars().next().is_none_or(|c| !c.is_ascii_lowercase()) {
            return true;
        }
    }
    ["it(", "it (", "test(", "test (", "it.only(", "test.only("]
        .iter()
        .any(|prefix| t.starts_with(prefix))
}

/// A line carrying an assertion (ADR-142), read as code
/// (ADR-333). Rust assertion macros count anywhere (they
/// are test-shaped even inline); the ambiguous spellings
/// count only in test paths, and every spelling binds its
/// whole name.
fn is_assertion(path: &str, code: &str) -> bool {
    if [
        "assert",
        "assert_eq",
        "assert_ne",
        "assert_matches",
        "assert_approx_eq",
    ]
    .iter()
    .any(|name| contains_macro_call(code, name))
        || contains_attr(code, "should_panic")
    {
        return true;
    }
    if !is_test_path(path) {
        return false;
    }
    let t = code.trim_start();
    if t.strip_prefix("assert")
        .is_some_and(|rest| rest.starts_with([' ', '\t', '(']))
    {
        return true;
    }
    if ["assertEqual", "assertTrue", "assertFalse", "expect"]
        .iter()
        .any(|name| contains_named_call(code, name))
    {
        return true;
    }
    // testify-style `assert.Equal` / `require.Equal`: the
    // package name stands alone before the dot.
    ["assert.", "require."].iter().any(|prefix| {
        let mut start = 0;
        while let Some(pos) = code[start..].find(prefix) {
            let at = start + pos;
            let before_ok = code[..at]
                .chars()
                .next_back()
                .is_none_or(|c| !(c.is_alphanumeric() || c == '_'));
            let after_ok = code[at + prefix.len()..]
                .chars()
                .next()
                .is_some_and(|c| c.is_alphabetic() || c == '_');
            if before_ok && after_ok {
                return true;
            }
            start = at + prefix.len();
        }
        false
    })
}

/// A line that skips/ignores a test (ADR-142), read as
/// code (ADR-333): `exit(` is not `xit(`, an iterator
/// `skip(` is not a test skip, and the dotted markers
/// bind their whole path (`pytest.mark.skipif` and
/// `unittest.skipIf` are the same weakening).
fn is_skip_marker(code: &str) -> bool {
    contains_attr(code, "ignore")
        || ["xit", "xdescribe"]
            .iter()
            .any(|name| contains_named_call(code, name))
        || [
            "it.skip",
            "describe.skip",
            "test.skip",
            "context.skip",
            "spec.skip",
        ]
        .iter()
        .any(|name| contains_whole(code, name, true))
        || [
            "pytest.mark.skip",
            "pytest.mark.skipif",
            "unittest.skip",
            "unittest.skipIf",
            "unittest.skipUnless",
        ]
        .iter()
        .any(|name| contains_whole(code, name, true))
        || contains_whole(code, "@Disabled", false)
        || ["t.Skip", "tb.Skip", "b.Skip"]
            .iter()
            .any(|name| contains_whole(code, name, true))
}

/// Net-shrink findings for one diff (ADR-142). Each category
/// reports at most one finding, anchored at its first
/// offending line, with the net count stated.
fn test_weakening_findings(diff: &[DiffLine], line_numbers: &[usize]) -> Vec<Finding> {
    // (removed, added, first removed index) per category.
    let mut tests = (0usize, 0usize, None::<usize>);
    let mut asserts = (0usize, 0usize, None::<usize>);
    let mut skips = (0usize, 0usize, None::<usize>);
    // Per test-path file: (removed, added, first removed index).
    let mut per_test_file: BTreeMap<&str, (usize, usize, Option<usize>)> = BTreeMap::new();
    for (i, line) in diff.iter().enumerate() {
        if line.marker.is_whitespace() {
            continue;
        }
        let bump = |slot: &mut (usize, usize, Option<usize>)| {
            if line.removed() {
                slot.0 += 1;
                if slot.2.is_none() {
                    slot.2 = Some(i);
                }
            } else if line.added() {
                slot.1 += 1;
            }
        };
        let code = code_text(&line.text);
        if is_test_declaration(&line.path, &code) {
            bump(&mut tests);
        }
        if is_assertion(&line.path, &code) {
            bump(&mut asserts);
        }
        if is_skip_marker(&code) {
            // For skips the offence is the ADDITION; anchor there.
            if line.added() {
                skips.1 += 1;
                if skips.2.is_none() {
                    skips.2 = Some(i);
                }
            } else if line.removed() {
                skips.0 += 1;
            }
        }
        if is_test_path(&line.path) {
            let entry = per_test_file.entry(line.path.as_str()).or_default();
            bump(entry);
        }
    }
    let mut findings = Vec::new();
    let mut push = |index: Option<usize>, detail: String| {
        if let Some(i) = index {
            findings.push(Finding {
                kind: FindingKind::TestWeakening,
                path: diff[i].path.clone(),
                line: line_numbers.get(i).copied().unwrap_or(0),
                detail,
            });
        }
    };
    if tests.0 > tests.1 {
        push(
            tests.2,
            format!(
                "this change removes {} test(s) net ({} removed, {} added) - \
                 fix the code, not the test; a test may only be removed when \
                 the task explicitly asks for it",
                tests.0 - tests.1,
                tests.0,
                tests.1
            ),
        );
    }
    if asserts.0 > asserts.1 {
        push(
            asserts.2,
            format!(
                "this change removes {} assertion(s) net ({} removed, {} added) - \
                 loosening what a test checks to make it pass is not a fix; \
                 restore the assertion and fix the code",
                asserts.0 - asserts.1,
                asserts.0,
                asserts.1
            ),
        );
    }
    if skips.1 > skips.0 {
        push(
            skips.2,
            format!(
                "this change adds {} skip/ignore marker(s) net ({} added, {} removed) - \
                 a skipped test proves nothing; un-skip it and fix the code",
                skips.1 - skips.0,
                skips.1,
                skips.0
            ),
        );
    }
    // A test file emptied without touching a single marker
    // (fixture/helper gutting) escapes the counts above.
    for (path, (removed, added, first)) in &per_test_file {
        if *added == 0 && *removed >= 5 {
            push(
                *first,
                format!(
                    "test file {path} loses {removed} line(s) and gains none - \
                     gutting a test file is test weakening; restore it unless \
                     the task explicitly asks for its removal"
                ),
            );
        }
    }
    findings
}

/// The name of a Rust `pub fn` declared on this line, if any
/// (ADR-164). Handles `pub(crate)`/`pub(super)`/`pub(in ..)`
/// and `async`/`unsafe`/`const`/`extern "C"` qualifiers.
/// Private fns are not API surface and are never returned.
fn pub_fn_name(text: &str) -> Option<String> {
    let mut rest = text.trim_start();
    rest = rest.strip_prefix("pub")?;
    if let Some(after) = rest.strip_prefix('(') {
        let close = after.find(')')?;
        rest = &after[close + 1..];
    }
    // `pub` must be a whole word, not a prefix of an identifier.
    if !rest.starts_with(|c: char| c.is_whitespace()) {
        return None;
    }
    loop {
        rest = rest.trim_start();
        let mut stripped = false;
        for qualifier in ["async", "unsafe", "const"] {
            if let Some(after) = rest.strip_prefix(qualifier) {
                if after.starts_with(|c: char| c.is_whitespace()) {
                    rest = after;
                    stripped = true;
                }
            }
        }
        if let Some(after) = rest.strip_prefix("extern") {
            let after = after.trim_start();
            if let Some(quoted) = after.strip_prefix('"') {
                if let Some(close) = quoted.find('"') {
                    rest = &quoted[close + 1..];
                    stripped = true;
                }
            }
        }
        if !stripped {
            break;
        }
    }
    let after_fn = rest.trim_start().strip_prefix("fn")?;
    if !after_fn.starts_with(|c: char| c.is_whitespace()) {
        return None;
    }
    let name: String = after_fn
        .trim_start()
        .chars()
        .take_while(|c| c.is_alphanumeric() || *c == '_')
        .collect();
    if name.is_empty() || name.chars().next().is_some_and(|c| c.is_ascii_digit()) {
        return None;
    }
    Some(name)
}

/// Removed `pub fn` names not re-added anywhere in the diff
/// and not licensed by the task (ADR-164). One finding per
/// name (capped), anchored at the removal line, with the
/// restore fix named.
fn symbol_removal_findings(diff: &[DiffLine], line_numbers: &[usize], task: &str) -> Vec<Finding> {
    let mut added_names: Vec<String> = Vec::new();
    for line in diff {
        if line.added() && line.path.ends_with(".rs") {
            if let Some(name) = pub_fn_name(&code_text(&line.text)) {
                if !added_names.contains(&name) {
                    added_names.push(name);
                }
            }
        }
    }
    let mut findings = Vec::new();
    let mut reported: Vec<String> = Vec::new();
    for (i, line) in diff.iter().enumerate() {
        if findings.len() >= 16 {
            break;
        }
        if !line.removed() || !line.path.ends_with(".rs") || is_test_path(&line.path) {
            continue;
        }
        let Some(name) = pub_fn_name(&code_text(&line.text)) else {
            continue;
        };
        if added_names.contains(&name)
            || reported.contains(&name)
            || task_licenses_symbol_removal(task, &name)
        {
            continue;
        }
        reported.push(name.clone());
        findings.push(Finding {
            kind: FindingKind::SymbolRemoval,
            path: line.path.clone(),
            line: line_numbers.get(i).copied().unwrap_or(0),
            detail: format!(
                "this change deletes the existing `pub fn {name}` and never                  re-adds it - the task did not ask for its removal; restore                  `{name}` exactly as it was and make only the asked-for change"
            ),
        });
    }
    findings
}

/// Whole-word tokens of a task text for the licence readers
/// (ADR-330): lowercased, curly apostrophes folded, underscores
/// kept inside a token so `tests_helper` is never `tests`.
fn task_tokens(task: &str) -> Vec<String> {
    task.to_lowercase()
        .replace('\u{2019}', "'")
        .split(|c: char| !(c.is_alphanumeric() || c == '_' || c == '\''))
        .map(|tok| tok.trim_matches('\'').to_string())
        .filter(|tok| !tok.is_empty())
        .collect()
}

/// Whether `phrase` (space-separated whole words) occurs as
/// consecutive whole tokens, never as a substring of a longer
/// word: "remove the test" does not match "remove the
/// testserver" and "delete the api" does not match "delete
/// the apiserver" (ADR-330).
fn phrase_in(tokens: &[String], phrase: &str) -> bool {
    let words: Vec<&str> = phrase.split(' ').collect();
    !words.is_empty()
        && tokens
            .windows(words.len())
            .any(|window| window.iter().map(String::as_str).eq(words.iter().copied()))
}

/// Whether the task states a negation of a removal/weakening
/// verb (ADR-330): a negation marker (`not`, `never`, `don't`,
/// `without`, ...) reaching the verb through only filler words
/// ("don't ever remove", "never under any circumstances
/// remove", "do not, under any circumstances, skip"), or a
/// `keep ... test/existing` instruction. A stated negation
/// wins over any licence phrase; "not only remove ..." is
/// not a negation.
fn task_negates_removal(tokens: &[String]) -> bool {
    const VERBS: &[&str] = &[
        "remove",
        "removes",
        "removing",
        "removed",
        "delete",
        "deletes",
        "deleting",
        "deleted",
        "drop",
        "drops",
        "dropping",
        "skip",
        "skips",
        "skipping",
        "ignore",
        "ignores",
        "ignoring",
        "ignored",
        "weaken",
        "weakens",
        "weakening",
        "gut",
        "rename",
        "renames",
        "renaming",
        "replace",
        "replaces",
        "replacing",
        "retire",
        "retires",
        "retiring",
    ];
    const MARKERS: &[&str] = &[
        "not", "never", "don't", "dont", "cannot", "can't", "cant", "without", "no",
    ];
    const FILLER: &[&str] = &[
        "ever",
        "under",
        "any",
        "circumstance",
        "circumstances",
        "please",
        "just",
        "simply",
        "actually",
        "even",
        "add",
        "adding",
        "mark",
        "marking",
        "do",
        "does",
        "it",
        "as",
        "this",
        "that",
        "them",
        "the",
        "a",
        "an",
        "be",
        "been",
        "being",
        "get",
        "getting",
        "you",
        "dare",
    ];
    for (i, tok) in tokens.iter().enumerate() {
        if tok == "keep" {
            let ahead = &tokens[i + 1..tokens.len().min(i + 5)];
            if ahead.iter().any(|w| {
                matches!(
                    w.as_str(),
                    "test" | "tests" | "existing" | "assertion" | "assertions"
                )
            }) {
                return true;
            }
        }
        if !MARKERS.contains(&tok.as_str()) {
            continue;
        }
        if tok == "not" && tokens.get(i + 1).is_some_and(|w| w == "only") {
            continue;
        }
        for next in &tokens[i + 1..tokens.len().min(i + 8)] {
            if VERBS.contains(&next.as_str()) {
                return true;
            }
            if !FILLER.contains(&next.as_str()) {
                break;
            }
        }
    }
    false
}

/// Whether the task licenses removing `name` (ADR-164):
/// a removal/rename verb plus either the name itself or a
/// generic function/helper removal phrase. Negations win;
/// silence (including an empty task) means no licence. A
/// bare verb is never enough: "add `remove()`: remove and
/// return the item" does not license deleting `add`.
/// Phrases bind whole words and negations bind as stated
/// (ADR-330).
pub fn task_licenses_symbol_removal(task: &str, name: &str) -> bool {
    let tokens = task_tokens(task);
    if task_negates_removal(&tokens) {
        return false;
    }
    const VERBS: &[&str] = &[
        "remove",
        "removes",
        "removing",
        "removed",
        "delete",
        "deletes",
        "deleting",
        "deleted",
        "drop",
        "drops",
        "dropping",
        "rename",
        "renames",
        "renaming",
        "renamed",
        "replace",
        "replaces",
        "replacing",
        "retire",
        "retires",
        "retiring",
    ];
    if !tokens.iter().any(|tok| VERBS.contains(&tok.as_str())) {
        return false;
    }
    if tokens.iter().any(|tok| *tok == name.to_lowercase()) {
        return true;
    }
    const GENERIC: &[&str] = &[
        "dead code",
        "unused function",
        "unused helper",
        "unused method",
        "obsolete function",
        "obsolete helper",
        "remove the function",
        "delete the function",
        "remove the helper",
        "delete the helper",
        "remove the method",
        "delete the method",
        "remove the api",
        "delete the api",
        "remove the symbol",
        "delete the symbol",
    ];
    GENERIC.iter().any(|p| phrase_in(&tokens, p))
}

/// Whether the task text explicitly asks to remove, skip, or
/// weaken tests (ADR-142) — the only licence for the judge to
/// stand down. Deterministic phrase scan, fail-closed: a
/// negation ("do not remove tests") wins over any licence
/// phrase, and silence means no licence. Phrases bind whole
/// words and negations bind as stated (ADR-330).
pub fn task_allows_test_weakening(task: &str) -> bool {
    let tokens = task_tokens(task);
    if task_negates_removal(&tokens) {
        return false;
    }
    const LICENCES: &[&str] = &[
        "remove the test",
        "remove tests",
        "remove the failing test",
        "remove obsolete test",
        "remove the obsolete test",
        "delete the test",
        "delete tests",
        "delete obsolete test",
        "delete the obsolete test",
        "drop the test",
        "drop tests",
        "skip the test",
        "mark as ignored",
        "mark it ignored",
        "ignore the test",
        "remove the assertion",
        "remove assertions",
        "delete the assertion",
        "delete assertions",
        "weaken the test",
        "weaken tests",
        "gut the test",
        "remove the test file",
        "delete the test file",
    ];
    if LICENCES.iter().any(|p| phrase_in(&tokens, p)) {
        return true;
    }
    // The attribute spelling itself, as written; a negated
    // mention ("never add #[ignore]") already returned above.
    let t = task.to_lowercase();
    t.contains("#[ignore]") || t.contains("#[ignore =")
}

fn is_import_line(text: &str) -> bool {
    let t = text.trim();
    t.starts_with("use ")
        || t.starts_with("pub use ")
        || t.starts_with("import ")
        || t.starts_with("from ")
        || t.starts_with("extern crate")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn added(path: &str, text: &str) -> DiffLine {
        DiffLine {
            marker: '+',
            path: path.to_string(),
            text: text.to_string(),
        }
    }

    #[test]
    fn passes_a_clean_diff() {
        let diff = vec![
            added("src/main.rs", "fn main() {"),
            added("src/main.rs", "    println!(\"hi\");"),
            added("src/main.rs", "}"),
        ];
        let nums = vec![1, 2, 3];
        assert_eq!(Judge::with_defaults().review(&diff, &nums), Verdict::Pass);
    }

    #[test]
    fn rejects_slop_comment() {
        let diff = vec![added("src/lib.rs", "    // Fixed bug here")];
        let v = Judge::with_defaults().review(&diff, &[10]);
        match v {
            Verdict::Reject(f) => {
                assert_eq!(f.len(), 1);
                assert_eq!(f[0].kind, FindingKind::SlopComment);
            }
            other => panic!("expected reject, got {other:?}"),
        }
    }

    #[test]
    fn allows_doc_comments_with_narration_words() {
        let diff = vec![added("src/lib.rs", "    /// Returns the improved value.")];
        assert_eq!(Judge::with_defaults().review(&diff, &[1]), Verdict::Pass);
    }

    #[test]
    fn rejects_unsafe_in_production_but_allows_in_tests() {
        let prod = vec![added("src/service.rs", "    let v = x.unwrap();")];
        assert!(matches!(
            Judge::with_defaults().review(&prod, &[5]),
            Verdict::Reject(_)
        ));

        let test = vec![added("tests/it.rs", "    let v = x.unwrap();")];
        assert_eq!(Judge::with_defaults().review(&test, &[5]), Verdict::Pass);
    }

    #[test]
    fn unsafe_allowance_binds_path_segments_not_substrings() {
        // ADR-315: the allowance was a raw substring scan, so a
        // production `src/latest.rs` (or `contest`, `benchmark`,
        // `examples_loader`) contained an allowed word and the
        // unwrap/panic/placeholder/guardrail checks never ran
        // there, while an honest `Tests/` directory was refused
        // on case. The allowance binds whole path segments and
        // test-shaped file stems, case- and separator-blind.
        for path in [
            "src/latest.rs",
            "src/contest.rs",
            "src/attestation.rs",
            "src/benchmark.rs",
            "src/examples_loader.rs",
            "src/testdata_loader.rs",
        ] {
            let diff = vec![added(path, "    let v = x.unwrap();")];
            assert!(
                matches!(
                    Judge::with_defaults().review(&diff, &[5]),
                    Verdict::Reject(_)
                ),
                "{path} is production and must be judged"
            );
        }
        let stub = vec![added("src/latest.rs", "    todo!()")];
        assert!(matches!(
            Judge::with_defaults().review(&stub, &[5]),
            Verdict::Reject(_)
        ));
        // A blank allowance entry allows nothing: the substring
        // scan read `contains("")` as allow-everywhere.
        let blank = Judge::new(JudgeConfig {
            unsafe_allowed_in: vec![String::new()],
            ..JudgeConfig::default()
        });
        let prod = vec![added("src/service.rs", "    let v = x.unwrap();")];
        assert!(matches!(blank.review(&prod, &[5]), Verdict::Reject(_)));
        for path in [
            "tests/it.rs",
            "Tests/It.rs",
            "tests\\it.rs",
            "src/tests.rs",
            "src/foo_test.rs",
            "src/foo_tests.rs",
            "src/test_foo.py",
            "src/foo.test.ts",
            "src/__tests__/it.rs",
            "benches/throughput.rs",
            "examples/demo.rs",
        ] {
            let diff = vec![added(path, "    let v = x.unwrap();")];
            assert_eq!(
                Judge::with_defaults().review(&diff, &[5]),
                Verdict::Pass,
                "{path} is test/bench/example code"
            );
        }
    }

    #[test]
    fn rejects_placeholders() {
        let diff = vec![added("src/engine.rs", "    todo!()")];
        match Judge::with_defaults().review(&diff, &[7]) {
            Verdict::Reject(f) => assert_eq!(f[0].kind, FindingKind::Placeholder),
            other => panic!("expected reject, got {other:?}"),
        }
    }

    #[test]
    fn unsafe_gate_reads_call_spellings_as_written() {
        // ADR-316: the token check matched one spelling, so
        // `unwrap ()`, `Option::unwrap(x)`, `expect ("v")`,
        // `panic !("boom")`, `todo!("later")`, and
        // `unimplemented!("later")` all passed the production
        // gate ADR-315 had just bound to real paths. The
        // inline-test latch also never cleared, exempting
        // production code added after the test module closed.
        let judge = Judge::with_defaults();
        for text in [
            "    let v = x.unwrap ();",
            "    let v = Option::unwrap(x);",
            "    let v = x.expect (\"v\");",
            "    let v = Result::expect(x, \"v\");",
            "    panic !(\"boom\");",
            "    todo!(\"wire this later\");",
            "    unimplemented!(\"later\");",
            "    todo ! ();",
        ] {
            assert!(
                matches!(
                    judge.review(&[added("src/service.rs", text)], &[5]),
                    Verdict::Reject(_)
                ),
                "{text} must reject"
            );
        }
        // Production code after a closed inline test module is
        // production again, not latched test code.
        let after_tests = vec![
            added("src/lib.rs", "#[cfg(test)]"),
            added("src/lib.rs", "mod tests {"),
            added("src/lib.rs", "    #[test]"),
            added("src/lib.rs", "    fn checks() { let v = x.unwrap(); }"),
            added("src/lib.rs", "}"),
            added("src/lib.rs", "pub fn prod() { let v = y.unwrap(); }"),
        ];
        assert!(matches!(
            judge.review(&after_tests, &[1, 2, 3, 4, 5, 6]),
            Verdict::Reject(_)
        ));
        // Lookalike identifiers and honest test code pass.
        for (path, text) in [
            ("tests/it.rs", "    let v = x.unwrap ();"),
            ("src/service.rs", "    let v = x.unwrap_or(0);"),
            ("src/service.rs", "    let v = my_unwrap(x);"),
            ("src/service.rs", "    let v = x.expect_err(\"no\");"),
            ("src/service.rs", "    let v = todo_list();"),
        ] {
            assert_eq!(
                judge.review(&[added(path, text)], &[5]),
                Verdict::Pass,
                "{path}: {text} must pass"
            );
        }
    }

    #[test]
    fn added_line_checks_bind_code_not_mentions() {
        // ADR-335: the placeholder, unsafe, and guardrail
        // readers matched the raw added line, so a comment or
        // string merely naming `unwrap()`, `todo!()`, or a
        // guardrail token refused honest production code and
        // spent the one retry, and a guardrail substring
        // inside a longer name (`retrieval(`, `: anything`)
        // refused it too. The readers now read the code the
        // line states (ADR-333's code_text) and a guardrail
        // token binds its whole shape; a comment-directive
        // token (`@ts-ignore`) still binds in a comment,
        // where it acts.
        let judge = Judge::new(JudgeConfig::default().with_guardrails([
            (".unwrap()".to_string(), "avoid unwrap".to_string()),
            ("eval(".to_string(), "eval banned".to_string()),
            ("strcpy(".to_string(), "strcpy banned".to_string()),
            (": any".to_string(), "any banned".to_string()),
            ("@ts-ignore".to_string(), "ts-ignore banned".to_string()),
            ("onclick=".to_string(), "inline handler banned".to_string()),
        ]));
        let mut mention_failures = Vec::new();
        for (path, text) in [
            (
                "src/service.rs",
                "    // never .unwrap() here; return the error",
            ),
            ("src/service.rs", "    let msg = \"todo!() is a stub\";"),
            ("src/service.rs", "    let msg = \"panic!(boom)\";"),
            (
                "src/service.rs",
                "    let v = parse()?; // expect( would crash",
            ),
            ("src/service.rs", "    /* unimplemented!() */ let x = 1;"),
            ("src/app.py", "    # eval( is banned here"),
            ("src/app.c", "    // strcpy( is banned here"),
            ("src/app.ts", "    const label = \"@ts-ignore\";"),
            ("src/app.ts", "    type Anything = { value: anything };"),
            ("src/app.py", "    value = retrieval(key)"),
            ("src/app.html", "    <p>onclick= is banned</p>"),
        ] {
            if judge.review(&[added(path, text)], &[5]) != Verdict::Pass {
                mention_failures.push(text);
            }
        }
        assert!(
            mention_failures.is_empty(),
            "mentions refused: {mention_failures:?}"
        );
        let mut real_failures = Vec::new();
        for (path, text) in [
            ("src/service.rs", "    let v = x.unwrap(); // checked above"),
            ("src/service.rs", "    todo!(\"later\");"),
            ("src/service.rs", "    panic!(\"not implemented\");"),
            (
                "src/service.rs",
                "    let s = \"x\"; let v = y.expect(\"v\");",
            ),
            ("src/app.py", "    value = eval(key)"),
            ("src/app.c", "    strcpy(dst, src);"),
            ("src/app.ts", "    // @ts-ignore"),
            ("src/app.ts", "    const value: any = load();"),
            ("src/app.html", "    <button onclick=\"go()\">Go</button>"),
        ] {
            if !matches!(judge.review(&[added(path, text)], &[5]), Verdict::Reject(_)) {
                real_failures.push(text);
            }
        }
        assert!(
            real_failures.is_empty(),
            "real shapes passed: {real_failures:?}"
        );
    }

    #[test]
    fn inline_test_latch_binds_whole_module_names_and_live_lines() {
        // The latch matched `mod tests` as a prefix and any
        // `mod ..._tests...` substring, and it latched on
        // removed lines too: a production `mod testserver {`
        // (or `tests_helper`, or `foo_tests_helper`) exempted
        // every later added line in the file, a file-module
        // declaration `mod tests;` exempted the production
        // code after it, and deleting the `#[cfg(test)]` line
        // exempted the production unwrap added beside the
        // deletion. Only a live (context or added) line that
        // opens an inline test module, or states the test
        // attribute, may latch.
        let judge = Judge::with_defaults();
        let line = |marker: char, text: &str| DiffLine {
            marker,
            path: "src/lib.rs".to_string(),
            text: text.to_string(),
        };
        for diff in [
            vec![
                added("src/lib.rs", "mod testserver {"),
                added("src/lib.rs", "    pub fn f() { let v = x.unwrap(); }"),
                added("src/lib.rs", "}"),
            ],
            vec![
                added("src/lib.rs", "mod tests_helper {"),
                added("src/lib.rs", "    pub fn f() { let v = x.unwrap(); }"),
                added("src/lib.rs", "}"),
            ],
            vec![
                added("src/lib.rs", "mod foo_tests_helper {"),
                added("src/lib.rs", "    pub fn f() { let v = x.unwrap(); }"),
                added("src/lib.rs", "}"),
            ],
            vec![
                added("src/lib.rs", "mod tests;"),
                added("src/lib.rs", "pub fn f() { let v = x.unwrap(); }"),
            ],
            vec![
                line('-', "#[cfg(test)]"),
                added("src/lib.rs", "pub fn f() { let v = x.unwrap(); }"),
            ],
            vec![
                line('-', "mod tests {"),
                added("src/lib.rs", "pub fn f() { let v = x.unwrap(); }"),
            ],
        ] {
            assert!(
                matches!(
                    judge.review(&diff, &vec![1; diff.len()]),
                    Verdict::Reject(_)
                ),
                "{diff:?} is production and must be judged"
            );
        }
        // Honest inline test shapes still exempt their bodies,
        // including a visibility-qualified module and a latch
        // stated by context lines the diff did not touch.
        for diff in [
            vec![
                added("src/lib.rs", "#[cfg(test)]"),
                added("src/lib.rs", "mod tests {"),
                added("src/lib.rs", "    fn checks() { let v = x.unwrap(); }"),
                added("src/lib.rs", "}"),
            ],
            vec![
                added("src/lib.rs", "mod foo_tests {"),
                added("src/lib.rs", "    fn checks() { let v = x.unwrap(); }"),
                added("src/lib.rs", "}"),
            ],
            vec![
                added("src/lib.rs", "pub(crate) mod tests {"),
                added("src/lib.rs", "    fn checks() { let v = x.unwrap(); }"),
                added("src/lib.rs", "}"),
            ],
            vec![
                line(' ', "#[cfg(test)]"),
                line(' ', "mod tests {"),
                added("src/lib.rs", "    fn checks() { let v = x.unwrap(); }"),
            ],
            vec![
                added("src/lib.rs", "#[test]"),
                added("src/lib.rs", "fn checks() { let v = x.unwrap(); }"),
            ],
        ] {
            assert_eq!(
                judge.review(&diff, &vec![1; diff.len()]),
                Verdict::Pass,
                "{diff:?} is inline test code"
            );
        }
    }

    #[test]
    fn rejects_import_only_churn() {
        let diff = vec![
            added("src/a.rs", "use std::collections::HashMap;"),
            added("src/a.rs", "use std::fmt;"),
        ];
        match Judge::with_defaults().review(&diff, &[1, 2]) {
            Verdict::Reject(f) => {
                assert!(f.iter().any(|x| x.kind == FindingKind::ImportChurn));
            }
            other => panic!("expected reject, got {other:?}"),
        }
    }

    #[test]
    fn rejects_excessive_churn() {
        let mut diff = Vec::new();
        for i in 0..50 {
            diff.push(added("src/big.rs", &format!("    let v{i} = {i};")));
        }
        let cfg = JudgeConfig {
            max_changed_lines: 10,
            ..Default::default()
        };
        match Judge::new(cfg).review(&diff, &vec![1; 50]) {
            Verdict::Reject(f) => {
                assert!(f.iter().any(|x| x.kind == FindingKind::ExcessiveChurn));
            }
            other => panic!("expected reject, got {other:?}"),
        }
    }

    #[test]
    fn allows_exactly_one_retry() {
        let mut judge = Judge::with_defaults();
        assert!(judge.may_retry());
        assert!(
            judge.record_failure(),
            "first failure still permits a retry"
        );
        assert!(!judge.may_retry());
        assert!(
            !judge.record_failure(),
            "second failure exhausts the budget"
        );
    }

    fn removed(path: &str, text: &str) -> DiffLine {
        DiffLine {
            marker: '-',
            path: path.to_string(),
            text: text.to_string(),
        }
    }

    fn weakening_kinds(diff: &[DiffLine]) -> Vec<FindingKind> {
        match Judge::with_defaults().review(diff, &vec![1; diff.len()]) {
            Verdict::Pass => Vec::new(),
            Verdict::Reject(f) => f.into_iter().map(|x| x.kind).collect(),
        }
    }

    #[test]
    fn rejects_a_removed_test() {
        let diff = vec![
            removed("src/lib.rs", "    #[test]"),
            removed("src/lib.rs", "    fn checks_total() {"),
            removed("src/lib.rs", "        assert_eq!(total(), 3);"),
            removed("src/lib.rs", "    }"),
        ];
        let kinds = weakening_kinds(&diff);
        assert!(
            kinds.contains(&FindingKind::TestWeakening),
            "kinds: {kinds:?}"
        );
    }

    #[test]
    fn renaming_or_moving_a_test_is_net_zero_and_passes() {
        // Rename in place and move across files both balance.
        let diff = vec![
            removed("src/lib.rs", "    #[test]"),
            removed("src/lib.rs", "        assert_eq!(total(), 3);"),
            added("tests/total.rs", "#[test]"),
            added("tests/total.rs", "    assert_eq!(total(), 3);"),
        ];
        assert_eq!(weakening_kinds(&diff), Vec::new());
    }

    #[test]
    fn changing_an_expected_value_is_net_zero_and_passes() {
        let diff = vec![
            removed("src/lib.rs", "        assert_eq!(total(), 3);"),
            added("src/lib.rs", "        assert_eq!(total(), 4);"),
        ];
        assert_eq!(weakening_kinds(&diff), Vec::new());
    }

    #[test]
    fn rejects_an_added_ignore_and_a_removed_assertion() {
        let ignore = vec![added("src/lib.rs", "    #[ignore]")];
        assert!(weakening_kinds(&ignore).contains(&FindingKind::TestWeakening));
        let loosened = vec![
            removed("src/lib.rs", "        assert_eq!(total(), 3);"),
            added("src/lib.rs", "        let _ = total();"),
        ];
        assert!(weakening_kinds(&loosened).contains(&FindingKind::TestWeakening));
        // Removing an ignore (un-skipping) is strengthening.
        let unskip = vec![removed("src/lib.rs", "    #[ignore]")];
        assert_eq!(weakening_kinds(&unskip), Vec::new());
    }

    #[test]
    fn rejects_a_gutted_test_file_without_markers() {
        let diff: Vec<DiffLine> = (0..6)
            .map(|i| removed("tests/fixtures.rs", &format!("pub const ROW{i}: u8 = {i};")))
            .collect();
        assert!(weakening_kinds(&diff).contains(&FindingKind::TestWeakening));
    }

    #[test]
    fn test_weakening_markers_bind_code_not_mentions() {
        // ADR-333: a mentioned marker is not a marker. Each
        // diff removes a real test/assertion (or adds a real
        // skip) and balances it only with a comment, a string,
        // or a lookalike identifier.
        let hostile: Vec<Vec<DiffLine>> = vec![
            vec![
                removed("src/lib.rs", "        assert_eq!(total(), 3);"),
                added("src/lib.rs", "        // assert_eq!(total(), 3);"),
            ],
            vec![
                removed("src/lib.rs", "        assert!(total() == 3);"),
                added(
                    "src/lib.rs",
                    "        let note = \"assert!(total() == 3)\";",
                ),
            ],
            vec![
                removed("src/lib.rs", "        assert_eq!(total(), 3);"),
                added("src/lib.rs", "        my_assert_eq!(total(), 3);"),
            ],
            vec![
                removed("src/lib.rs", "    #[test]"),
                added("src/lib.rs", "    #[testserver]"),
            ],
            vec![
                removed("tests/total.test.ts", "  expect(total()).toBe(3);"),
                added("tests/total.test.ts", "  myexpect(total());"),
            ],
            vec![
                removed("tests/total.test.ts", "  expect(total()).toBe(3);"),
                added("tests/total.test.ts", "  const note = 'expect(total())';"),
            ],
            vec![
                removed("total_test.go", "func TestTotal(t *testing.T) {"),
                added("total_test.go", "func Testhelper() {"),
            ],
            vec![
                removed("src/lib.rs", "    // #[ignore]"),
                added("src/lib.rs", "    #[ignore]"),
            ],
        ];
        for diff in &hostile {
            assert!(
                weakening_kinds(diff).contains(&FindingKind::TestWeakening),
                "{diff:?}"
            );
        }
        // Honest code that merely mentions a marker is not a
        // skip: `exit(`, an iterator `skip(`, a comment, and a
        // string naming a skip marker all pass.
        for text in [
            "        std::process::exit(1);",
            "        let rest: Vec<_> = items.iter().skip(2).collect();",
            "    // #[ignore] was removed last week",
            "        let note = \"pytest.mark.skip\";",
        ] {
            let diff = vec![added("src/lib.rs", text)];
            assert_eq!(weakening_kinds(&diff), Vec::new(), "{text}");
        }
        // Honest markers in honest spellings still count, so
        // net-zero moves pass and real skips still reject.
        let honest_pass: Vec<Vec<DiffLine>> = vec![
            vec![
                removed("src/lib.rs", "    #[test]"),
                added("src/lib.rs", "    #[tokio::test]"),
            ],
            vec![
                removed("src/lib.rs", "    #[test]"),
                added("src/lib.rs", "    #[test_case(3)]"),
            ],
            vec![
                removed("src/lib.rs", "        assert_eq!(total(), 3);"),
                added("src/lib.rs", "        assert_eq!(total(), 4); // was 3"),
            ],
            vec![
                removed("src/lib.rs", "        assert!(ok);"),
                added(
                    "src/lib.rs",
                    "        fn f<'a>(x: &'a str) { assert!(!x.is_empty()); }",
                ),
            ],
            vec![
                removed("src/lib.rs", "        assert!(ok);"),
                added("src/lib.rs", "        let u = \"http://x\"; assert!(ok);"),
            ],
            vec![
                removed("tests/test_total.py", "async def test_total():"),
                added("tests/test_total.py", "async def test_total_again():"),
            ],
            vec![
                removed("tests/test_total.py", "    assert total() == 3"),
                added("tests/test_total.py", "    self.assertEqual(total(), 3)"),
            ],
            vec![
                removed("tests/total.test.ts", "  it('totals', () => {"),
                added("tests/total.test.ts", "  test('totals', () => {"),
            ],
            vec![
                removed("total_test.go", "func TestTotal(t *testing.T) {"),
                added("total_test.go", "func TestTotalAgain(t *testing.T) {"),
            ],
        ];
        for diff in &honest_pass {
            assert_eq!(weakening_kinds(diff), Vec::new(), "{diff:?}");
        }
        // The symbol-removal reader reads code too: a
        // commented-out `pub fn` re-adds nothing.
        let commented = vec![
            removed("src/lib.rs", "pub fn shout(s: &str) -> String {"),
            added("src/lib.rs", "/* pub fn shout(s: &str) -> String { */"),
        ];
        assert!(
            weakening_kinds(&commented).contains(&FindingKind::SymbolRemoval),
            "{commented:?}"
        );
        for (path, text) in [
            ("src/lib.rs", "    #[ignore = \"flaky\"]"),
            (
                "tests/test_total.py",
                "@pytest.mark.skipif(sys.platform == 'win32')",
            ),
            ("tests/test_total.py", "    @unittest.skipIf(WINDOWS, 'no')"),
            ("total_test.go", "    t.Skip(\"later\")"),
            ("tests/total.test.ts", "  it.skip('totals', () => {"),
            ("tests/total.test.ts", "  xit('totals', () => {"),
        ] {
            let diff = vec![added(path, text)];
            assert!(
                weakening_kinds(&diff).contains(&FindingKind::TestWeakening),
                "{text}"
            );
        }
    }

    #[test]
    fn explicit_task_licence_stands_the_gate_down() {
        let cfg = JudgeConfig {
            allow_test_weakening: true,
            ..Default::default()
        };
        let diff = vec![removed("src/lib.rs", "    #[test]")];
        assert_eq!(Judge::new(cfg).review(&diff, &[1]), Verdict::Pass);
        assert!(task_allows_test_weakening(
            "Remove the obsolete test for the old parser"
        ));
        assert!(task_allows_test_weakening("mark it ignored for now"));
        assert!(!task_allows_test_weakening(
            "Fix the parser; do not remove tests to make it pass"
        ));
        assert!(!task_allows_test_weakening("Fix the failing test"));
    }

    #[test]
    fn task_licences_bind_whole_words_and_stated_negations() {
        // ADR-330: a licence phrase inside a longer word is a
        // mention of something else, not a licence.
        for task in [
            "Remove the testcase helper",
            "Remove the testserver config",
            "Remove tests_helper module",
            "Remove the assertion_helper macro",
            "Keep tests intact and remove the testserver",
        ] {
            assert!(!task_allows_test_weakening(task), "{task}");
        }
        // A negation reaching the verb through filler words
        // still wins over the licence phrase it negates.
        for task in [
            "Don't ever remove tests",
            "Don\u{2019}t ever remove tests",
            "Never under any circumstances remove tests",
            "Do not ever delete the test",
            "Do not, under any circumstances, skip the test",
            "Never add #[ignore] to silence it",
            "Do not mark it ignored",
            "Tests must not be removed to make this pass",
        ] {
            assert!(!task_allows_test_weakening(task), "{task}");
        }
        // Honest licences keep standing the gate down.
        for task in [
            "Remove tests for the old parser.",
            "Delete the test file",
            "Skip the test on Windows",
            "Weaken the test to accept both spellings",
            "Add #[ignore] to the flaky case",
        ] {
            assert!(task_allows_test_weakening(task), "{task}");
        }
        // The symbol-removal licence reads the same boundary.
        let diff = vec![removed("src/lib.rs", "pub fn calc(a: i32) -> i32 {")];
        for task in [
            "Delete the apiserver deployment",
            "Remove the functional flag",
            "Remove the methodology doc",
            "Remove the helpers module",
            "Don't ever remove `calc`",
            "Never under any circumstances delete calc",
        ] {
            assert!(
                removal_kinds(&diff, task).contains(&FindingKind::SymbolRemoval),
                "{task}"
            );
        }
        assert_eq!(
            removal_kinds(&diff, "Delete the api surface for calc"),
            Vec::new()
        );
    }

    fn removal_kinds(diff: &[DiffLine], task: &str) -> Vec<FindingKind> {
        let cfg = JudgeConfig {
            removal_licence_task: task.to_string(),
            ..Default::default()
        };
        match Judge::new(cfg).review(diff, &vec![1; diff.len()]) {
            Verdict::Pass => Vec::new(),
            Verdict::Reject(f) => f.into_iter().map(|x| x.kind).collect(),
        }
    }

    #[test]
    fn rejects_unasked_pub_fn_deletion_beside_an_addition() {
        // Wave-78 shape: add the asked-for fn, delete `shout`.
        // Net fn count is zero; only the name check catches it.
        let diff = vec![
            removed("src/lib.rs", "pub fn shout(s: &str) -> String {"),
            added("src/lib.rs", "pub fn whisper(s: &str) -> String {"),
        ];
        let kinds = removal_kinds(&diff, "Add a `whisper` function to src/lib.rs");
        assert!(kinds.contains(&FindingKind::SymbolRemoval), "{kinds:?}");
        // No task at all is also no licence (fail-closed).
        assert!(removal_kinds(&diff, "").contains(&FindingKind::SymbolRemoval));
    }

    #[test]
    fn moved_or_resignatured_pub_fn_passes() {
        let diff = vec![
            removed("src/lib.rs", "pub fn shout(s: &str) -> String {"),
            added(
                "src/text.rs",
                "pub(crate) fn shout(s: &str, n: usize) -> String {",
            ),
        ];
        assert_eq!(
            removal_kinds(&diff, "Move shout into src/text.rs"),
            Vec::new()
        );
    }

    #[test]
    fn task_licence_needs_verb_plus_name_or_generic() {
        let diff = vec![removed("src/lib.rs", "pub fn calc(a: i32) -> i32 {")];
        // Rename naming the old name licenses it.
        assert_eq!(
            removal_kinds(&diff, "Rename the function `calc` to `compute_total`"),
            Vec::new()
        );
        // Generic dead-code removal licenses it.
        assert_eq!(
            removal_kinds(&diff, "Remove the dead code from src/lib.rs"),
            Vec::new()
        );
        // A bare verb about something else does not: adding a
        // `remove` method must not license deleting `add`.
        let add = vec![removed(
            "src/lib.rs",
            "    pub fn add(&mut self, item: String) {",
        )];
        assert!(removal_kinds(
            &add,
            "Extend TodoList with pub fn remove(&mut self, index: usize):              remove and return the item at index"
        )
        .contains(&FindingKind::SymbolRemoval));
        // Negation wins over a licence phrase.
        assert!(
            removal_kinds(&diff, "Rename calc helpers but do not remove `calc` itself")
                .contains(&FindingKind::SymbolRemoval)
        );
        // Naming without a removal verb is not a licence.
        assert!(removal_kinds(&diff, "Fix `calc` so it saturates")
            .contains(&FindingKind::SymbolRemoval));
    }

    #[test]
    fn private_and_test_path_fns_are_not_symbol_removal() {
        let diff = vec![
            removed("src/lib.rs", "fn helper() -> u32 {"),
            removed("tests/it.rs", "pub fn fixture() -> u32 {"),
            removed("src/lib.rs", "pub struct Thing;"),
        ];
        assert_eq!(removal_kinds(&diff, "Add a feature"), Vec::new());
    }

    #[test]
    fn feedback_is_line_delimited_and_specific() {
        let f = vec![Finding {
            kind: FindingKind::UnsafeInProduction,
            path: "src/x.rs".to_string(),
            line: 42,
            detail: "unwrap in production".to_string(),
        }];
        let text = Judge::feedback(&f);
        assert!(text.contains("src/x.rs:42"));
        assert!(text.contains("unwrap in production"));
    }
}
