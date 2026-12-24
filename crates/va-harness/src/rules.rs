//! Glob-scoped workspace rules (`va-harness::rules`, ADR-136).
//!
//! Roo/Cline shape, adapted to the slice: a workspace may keep
//! standing guidance in `.ai/rules/*.md`, each file declaring the
//! paths it applies to in frontmatter:
//!
//! ```text
//! ---
//! globs: src/**/*.rs, Cargo.toml
//! ---
//! Body guidance for the coder slice.
//! ```
//!
//! A rule rides a coder prompt only when one of the slice's target
//! files matches one of its globs — a rule for `*.toml` never taxes
//! a Rust-only slice, and a workspace with no `.ai/rules/` renders
//! byte-identical prompts to before ADR-136. Unlike recipes
//! (ADR-086) there is no catalog and no Boss choice: matching is
//! deterministic, so the Boss prompt is unchanged and the coder
//! simply receives the rules its files trigger.
//!
//! Parsing is fail-closed like recipes: malformed frontmatter, an
//! unknown key, a missing/empty `globs`, an over-large body, or too
//! many rule files refuse naming the file, and a stated rule file
//! that cannot bind where it sits refuses the same way
//! (ADR-409): a broken or misplaced rule is an operator error
//! to fix, not text to silently skip or truncate into the
//! prompt. The rendered section is byte-capped the same way.
//!
//! Glob semantics (own matcher, zero dependencies): patterns and
//! paths are `/`-separated segments. `*` matches any run of
//! characters inside one segment, `?` one character inside one
//! segment, and a whole-segment `**` matches zero or more whole
//! segments. A pattern with no `/` matches the file name at any
//! depth (`*.rs` matches `src/lib.rs`), the spelling operators
//! reach for first. Matching is case-sensitive; paths are compared
//! in their forward-slash rendered form (ADR-056).

use std::path::{Path, PathBuf};

/// Body cap, in bytes (the guidance one rule contributes).
pub const RULE_BODY_MAX_BYTES: usize = 2048;
/// Rule files considered in one workspace. More than this is an
/// operator error, refused rather than silently truncated.
pub const RULE_MAX_FILES: usize = 16;
/// Rendered section cap, in bytes: header plus every matched
/// rule. A slice whose matched rules exceed it refuses naming the
/// bound instead of silently dropping guidance.
pub const RULE_SECTION_MAX_BYTES: usize = 3072;
/// One rule file's byte cap (frontmatter + body), checked
/// before the file is read into memory.
pub const RULE_FILE_MAX_BYTES: u64 = 16_384;
/// Globs one rule may declare, and one glob's length cap: the
/// matcher runs per slice file, so both stay bounded.
pub const RULE_MAX_GLOBS: usize = 32;
pub const RULE_GLOB_MAX_CHARS: usize = 256;

/// One workspace rule: the globs that trigger it and the guidance.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Rule {
    pub globs: Vec<String>,
    pub body: String,
    /// Workspace-relative path, for error messages and the prompt.
    pub source: String,
}

/// Parse one rule file. Fail-closed on every shape fault, naming
/// the source and the fault.
pub fn parse_rule(text: &str, source: &str) -> Result<Rule, String> {
    let fail = |reason: &str| format!("rule {source}: {reason}");
    // Windows editors: a BOM must not hide the frontmatter and
    // CRLF must not shift the body offset into the closing `---`.
    let normalized = text
        .trim_start_matches('\u{feff}')
        .replace("\r\n", "\n")
        .replace('\r', "\n");
    let text = normalized.as_str();
    let mut lines = text.lines();
    if lines.next().map(str::trim) != Some("---") {
        return Err(fail("missing frontmatter (file must start with ---)"));
    }
    let mut globs: Option<Vec<String>> = None;
    let mut body_start: Option<usize> = None;
    let mut offset = text.lines().next().map_or(0, |l| l.len() + 1);
    for line in lines {
        offset += line.len() + 1;
        let trimmed = line.trim();
        if trimmed == "---" {
            body_start = Some(offset.min(text.len()));
            break;
        }
        if trimmed.is_empty() {
            continue;
        }
        let Some((key, value)) = trimmed.split_once(':') else {
            return Err(fail(&format!("malformed frontmatter line `{trimmed}`")));
        };
        match key.trim() {
            "globs" => {
                if globs.is_some() {
                    return Err(fail("duplicate `globs` in frontmatter"));
                }
                let parsed: Vec<String> = value
                    .split(',')
                    .map(|g| g.trim().replace('\\', "/"))
                    .filter(|g| !g.is_empty())
                    .collect();
                if parsed.is_empty() {
                    return Err(fail("`globs` names no pattern"));
                }
                if parsed.len() > RULE_MAX_GLOBS {
                    return Err(fail(&format!(
                        "`globs` names {} patterns, over the {RULE_MAX_GLOBS}-pattern cap",
                        parsed.len()
                    )));
                }
                for glob in &parsed {
                    if glob.starts_with('/') || glob.split('/').any(|seg| seg == "..") {
                        return Err(fail(&format!(
                            "glob `{glob}` must be workspace-relative without `..`"
                        )));
                    }
                    // `./src/*.rs`, `src//*.rs`, and `src/` used to
                    // parse and then silently never match (or match
                    // a bare file name): name the fix instead.
                    if glob.split('/').any(|seg| seg.is_empty() || seg == ".") {
                        return Err(fail(&format!(
                            "glob `{glob}` has an empty or `.` segment; write it workspace-relative like `src/**/*.rs`"
                        )));
                    }
                    if glob.chars().count() > RULE_GLOB_MAX_CHARS
                        || glob.chars().any(|c| {
                            c.is_control()
                                || matches!(c, '\u{2028}' | '\u{2029}')
                                || crate::recipes::prompt_text_spoof(c)
                        })
                    {
                        return Err(fail(&format!(
                            "glob is over the {RULE_GLOB_MAX_CHARS}-character cap or contains control or spoofing characters"
                        )));
                    }
                }
                globs = Some(parsed);
            }
            other => {
                return Err(fail(&format!(
                    "unknown frontmatter key `{other}` (only globs)"
                )));
            }
        }
    }
    let Some(body_start) = body_start else {
        return Err(fail("unterminated frontmatter (missing closing ---)"));
    };
    let globs = globs.ok_or_else(|| fail("missing `globs`"))?;
    let body = text[body_start..].trim().to_string();
    if body.is_empty() {
        return Err(fail("empty body"));
    }
    if body.chars().any(|c| {
        (c.is_control() && !matches!(c, '\n' | '\t')) || crate::recipes::prompt_text_spoof(c)
    }) {
        return Err(fail("body contains control or spoofing characters"));
    }
    if body.len() > RULE_BODY_MAX_BYTES {
        return Err(fail(&format!(
            "body is {} bytes, over the {RULE_BODY_MAX_BYTES}-byte cap",
            body.len()
        )));
    }
    Ok(Rule {
        globs,
        body,
        source: source.to_string(),
    })
}

/// Discover a workspace's rules from `.ai/rules/*.md`, sorted by
/// file name. A missing directory is no rules; a present-but-
/// malformed rule refuses the whole set naming the file. A
/// stated rule that cannot bind where it sits (nested, a
/// case-variant or long markdown suffix, a backup suffix, a
/// folder named like a rule file, or `.ai/rules` itself as a
/// plain file) refuses the same way instead of reading as no
/// rules (ADR-409); an unrelated non-markdown stray and an
/// empty folder state no rule.
pub fn discover_rules(repo_root: &Path) -> Result<Vec<Rule>, String> {
    // A symlinked .ai or rules dir would read rule text from
    // outside the workspace into coder prompts, and a plain
    // file at either path is stated state that cannot bind.
    let Some(dir) = crate::recipes::stated_markdown_dir(repo_root, "rules", "rule")? else {
        return Ok(Vec::new());
    };
    let mut files = crate::recipes::scan_stated_markdown_dir(&dir, "rule")?;
    files.sort();
    if files.len() > RULE_MAX_FILES {
        return Err(format!(
            ".ai/rules holds {} rule files, over the {RULE_MAX_FILES}-file cap; merge or remove rules",
            files.len()
        ));
    }
    let mut rules = Vec::new();
    for path in files {
        let label = format!(
            ".ai/rules/{}",
            path.file_name().unwrap_or_default().to_string_lossy()
        );
        // ADR-309: the label rides the rendered rules
        // section; a spoofing file name states a source no
        // surface can name as written.
        if label.chars().any(crate::recipes::prompt_text_spoof) {
            return Err(format!(
                "rule {label}: file name contains spoofing characters; rename it plainly"
            ));
        }
        // Regular files only, size-checked before reading: a
        // symlink, FIFO, or device named *.md must not pull
        // outside content (or block forever) into discovery.
        let meta = std::fs::symlink_metadata(&path)
            .map_err(|e| format!("rule {label}: cannot read: {e}"))?;
        if meta.file_type().is_symlink() || !meta.is_file() {
            return Err(format!(
                "rule {label}: not a regular file inside the workspace; replace the link or special file with a real rule file"
            ));
        }
        if meta.len() > RULE_FILE_MAX_BYTES {
            return Err(format!(
                "rule {label}: {} bytes, over the {RULE_FILE_MAX_BYTES}-byte file cap",
                meta.len()
            ));
        }
        let text = va_core::router::read_bounded_text(&path, RULE_FILE_MAX_BYTES)
            .map_err(|e| format!("rule {label}: cannot read: {e}"))?;
        rules.push(parse_rule(&text, &label)?);
    }
    Ok(rules)
}

/// The rules section for one coder slice: every rule whose globs
/// match at least one slice file, in file-name order, or empty
/// when none match (the prompt stays byte-identical). Over the
/// section cap refuses naming the bound.
pub fn render_rules_section(repo_root: &Path, slice_files: &[PathBuf]) -> Result<String, String> {
    if slice_files.is_empty() {
        return Ok(String::new());
    }
    let rendered: Vec<String> = slice_files
        .iter()
        .map(|f| crate::display_rel_path(f))
        .collect();
    let matched: Vec<Rule> = discover_rules(repo_root)?
        .into_iter()
        .filter(|rule| {
            rule.globs
                .iter()
                .any(|glob| rendered.iter().any(|file| glob_matches(glob, file)))
        })
        .collect();
    if matched.is_empty() {
        return Ok(String::new());
    }
    let mut out = String::from(
        "RULES for this slice (workspace rules matching the files below; follow them while editing)\n",
    );
    for rule in &matched {
        out.push_str(&format!(
            "- {} ({}): {}\n",
            rule.source,
            rule.globs.join(", "),
            rule.body
        ));
    }
    if out.len() > RULE_SECTION_MAX_BYTES {
        return Err(format!(
            "matched workspace rules render {} bytes, over the {RULE_SECTION_MAX_BYTES}-byte section cap; shorten the matching rules in .ai/rules",
            out.len()
        ));
    }
    Ok(out)
}

/// Whether `glob` matches the forward-slash relative `path`.
/// See the module docs for the exact semantics.
pub fn glob_matches(glob: &str, path: &str) -> bool {
    let pattern: Vec<&str> = glob.split('/').filter(|seg| !seg.is_empty()).collect();
    let segments: Vec<&str> = path.split('/').filter(|seg| !seg.is_empty()).collect();
    if pattern.is_empty() || segments.is_empty() {
        return false;
    }
    if pattern.len() == 1 {
        // No `/`: match the file name at any depth.
        return segment_matches(pattern[0], segments[segments.len() - 1]);
    }
    match_segments(&pattern, &segments)
}

fn match_segments(pattern: &[&str], path: &[&str]) -> bool {
    // Memoised on (pattern index, path index): the naive `**`
    // recursion is exponential in repeated `**` segments, so a
    // hostile glob (`**/**/**/x.rs` against a deep path) hung
    // slice rendering. The table is pattern x path, both bounded.
    fn go(
        pattern: &[&str],
        path: &[&str],
        pi: usize,
        si: usize,
        memo: &mut std::collections::HashMap<(usize, usize), bool>,
    ) -> bool {
        if let Some(hit) = memo.get(&(pi, si)) {
            return *hit;
        }
        let result = match pattern.get(pi) {
            None => si == path.len(),
            Some(&"**") => {
                // Zero or more whole segments.
                (si..=path.len()).any(|skip| go(pattern, path, pi + 1, skip, memo))
            }
            Some(head) => {
                si < path.len()
                    && segment_matches(head, path[si])
                    && go(pattern, path, pi + 1, si + 1, memo)
            }
        };
        memo.insert((pi, si), result);
        result
    }
    go(pattern, path, 0, 0, &mut std::collections::HashMap::new())
}

/// `*`/`?` matching inside one path segment (no `/` in either).
fn segment_matches(pattern: &str, text: &str) -> bool {
    let pattern: Vec<char> = pattern.chars().collect();
    let text: Vec<char> = text.chars().collect();
    // Classic two-pointer wildcard match with `*` backtracking.
    let (mut p, mut t) = (0usize, 0usize);
    let (mut star, mut star_text) = (usize::MAX, 0usize);
    while t < text.len() {
        if p < pattern.len() && (pattern[p] == '?' || pattern[p] == text[t]) {
            p += 1;
            t += 1;
        } else if p < pattern.len() && pattern[p] == '*' {
            star = p;
            star_text = t;
            p += 1;
        } else if star != usize::MAX {
            p = star + 1;
            star_text += 1;
            t = star_text;
        } else {
            return false;
        }
    }
    while p < pattern.len() && pattern[p] == '*' {
        p += 1;
    }
    p == pattern.len()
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
            "va-rules-test-{tag}-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join(".ai").join("rules")).unwrap();
        dir
    }

    #[test]
    fn glob_semantics_are_segment_scoped() {
        // No slash: file name at any depth.
        assert!(glob_matches("*.rs", "src/lib.rs"));
        assert!(glob_matches("Cargo.toml", "crates/va-core/Cargo.toml"));
        assert!(!glob_matches("*.rs", "src/lib.toml"));
        // `*` stays inside one segment.
        assert!(glob_matches("src/*.rs", "src/lib.rs"));
        assert!(!glob_matches("src/*.rs", "src/nested/lib.rs"));
        // `**` crosses segments, including zero.
        assert!(glob_matches("src/**/*.rs", "src/lib.rs"));
        assert!(glob_matches("src/**/*.rs", "src/a/b/lib.rs"));
        assert!(!glob_matches("src/**/*.rs", "tests/lib.rs"));
        assert!(glob_matches("**/*.md", "README.md"));
        // `?` is exactly one character.
        assert!(glob_matches("src/?.rs", "src/a.rs"));
        assert!(!glob_matches("src/?.rs", "src/ab.rs"));
        // Literal segments must match whole.
        assert!(!glob_matches("src/lib.rs", "src/lib.rs.bak"));
        assert!(!glob_matches("", "src/lib.rs"));
    }

    #[test]
    fn section_renders_only_matching_rules_and_refuses_malformed() {
        let root = temp_root("section");
        std::fs::write(
            root.join(".ai/rules/rust.md"),
            "---\nglobs: src/**/*.rs\n---\nNever unwrap in library code.\n",
        )
        .unwrap();
        std::fs::write(
            root.join(".ai/rules/manifest.md"),
            "---\nglobs: Cargo.toml\n---\nPin exact versions.\n",
        )
        .unwrap();
        let rust_slice = vec![PathBuf::from("src/lib.rs")];
        let section = render_rules_section(&root, &rust_slice).expect("section renders");
        assert!(section.contains("Never unwrap"), "section: {section}");
        assert!(
            !section.contains("Pin exact"),
            "non-matching rule must not ride the slice: {section}"
        );
        // No matching file: empty, prompt byte-identical.
        let other = vec![PathBuf::from("docs/guide.md")];
        assert_eq!(render_rules_section(&root, &other).unwrap(), "");
        // Malformed rule refuses naming the file, even when it
        // would not match this slice (operator error, fail-closed).
        std::fs::write(
            root.join(".ai/rules/broken.md"),
            "---\nname: oops\n---\nBody.\n",
        )
        .unwrap();
        let err = render_rules_section(&root, &rust_slice).unwrap_err();
        assert!(err.contains(".ai/rules/broken.md"), "error: {err}");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn missing_rules_dir_is_no_rules() {
        let dir =
            std::env::temp_dir().join(format!("va-rules-test-missing-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let slice = vec![PathBuf::from("src/lib.rs")];
        assert_eq!(render_rules_section(&dir, &slice).unwrap(), "");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn crlf_and_bom_rules_parse_with_exact_body() {
        let text = "\u{feff}---\r\nglobs: src/**/*.rs\r\n---\r\nRule body.\r\nSecond line.\r\n";
        let rule = parse_rule(text, "test").expect("CRLF rule parses");
        assert_eq!(rule.body, "Rule body.\nSecond line.");
        assert_eq!(rule.globs, vec!["src/**/*.rs".to_string()]);
    }

    #[test]
    fn malformed_globs_refuse_instead_of_silently_never_matching() {
        for glob in ["./src/*.rs", "src//*.rs", "src/", "src/./lib.rs"] {
            let text = format!("---\nglobs: {glob}\n---\nBody.\n");
            assert!(parse_rule(&text, "test").is_err(), "glob {glob} accepted");
        }
        let many = (0..100)
            .map(|i| format!("src{i}/*.rs"))
            .collect::<Vec<_>>()
            .join(", ");
        let text = format!("---\nglobs: {many}\n---\nBody.\n");
        assert!(parse_rule(&text, "test").is_err(), "100 globs accepted");
        assert!(parse_rule("---\nglobs: src/*.rs\u{1b}[2J\n---\nBody.\n", "test").is_err());
    }

    #[test]
    fn repeated_double_star_glob_matches_in_bounded_time() {
        let glob = format!("{}/x.rs", ["**"; 12].join("/"));
        let path = format!("{}/y.rs", ["seg"; 24].join("/"));
        assert!(!glob_matches(&glob, &path));
        let hit = format!("{}/x.rs", ["seg"; 24].join("/"));
        assert!(glob_matches(&glob, &hit));
    }

    #[test]
    fn misplaced_rule_files_refuse_instead_of_no_rules() {
        // ADR-409: discovery judged only top-level exact `.md`
        // files, so a stated rule one folder down, with a
        // case-variant or long markdown suffix, or under a
        // backup suffix never bound and no surface said so;
        // the coder slice simply shipped without the guidance.
        // A `.ai/rules` that is a plain file read as no rules
        // the same way.
        let valid = "---\nglobs: src/**/*.rs\n---\nNever unwrap.\n";
        let root = temp_root("misplaced-survivors");
        std::fs::write(root.join(".ai/rules/rust.md"), valid).unwrap();
        std::fs::write(root.join(".ai/rules/notes.txt"), "not a rule\n").unwrap();
        std::fs::create_dir_all(root.join(".ai/rules/empty")).unwrap();
        let rules = discover_rules(&root).expect("stated rule binds beside a stray");
        assert_eq!(rules.len(), 1);
        let _ = std::fs::remove_dir_all(&root);

        for (tag, rel) in [
            ("nested", "sub/nested.md"),
            ("deep", "sub/deep/long.markdown"),
            ("upper", "UPPER.MD"),
            ("long", "long.markdown"),
            ("backup", "rust.md.bak"),
        ] {
            let root = temp_root(tag);
            std::fs::write(root.join(".ai/rules/rust.md"), valid).unwrap();
            let stated = root.join(".ai/rules").join(rel);
            std::fs::create_dir_all(stated.parent().unwrap()).unwrap();
            std::fs::write(&stated, valid).unwrap();
            let err = discover_rules(&root).unwrap_err();
            assert!(
                err.contains(rel) && err.contains("cannot bind"),
                "{rel} must refuse naming itself: {err}"
            );
            let _ = std::fs::remove_dir_all(&root);
        }

        // A folder named like a rule file states a rule that
        // cannot bind where it sits.
        let root = temp_root("folder");
        std::fs::create_dir_all(root.join(".ai/rules/folder.md")).unwrap();
        let err = discover_rules(&root).unwrap_err();
        assert!(
            err.contains("folder.md") && err.contains("cannot bind"),
            "folder.md must refuse naming itself: {err}"
        );
        let _ = std::fs::remove_dir_all(&root);

        // `.ai/rules` as a plain file is stated rule state
        // that cannot bind, not an empty rule set.
        let root = temp_root("plain-file");
        std::fs::remove_dir_all(root.join(".ai/rules")).unwrap();
        std::fs::write(root.join(".ai/rules"), valid).unwrap();
        let err = discover_rules(&root).unwrap_err();
        assert!(
            err.contains("not a directory"),
            "plain-file rules path must refuse: {err}"
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[cfg(unix)]
    #[test]
    fn symlinked_and_oversize_rule_files_refuse() {
        let root = temp_root("symlink");
        let outside = root.join("outside.md");
        std::fs::write(&outside, "---\nglobs: src/*.rs\n---\nOutside.\n").unwrap();
        std::os::unix::fs::symlink(&outside, root.join(".ai/rules/linked.md")).unwrap();
        let err = discover_rules(&root).unwrap_err();
        assert!(err.contains("linked.md"), "error: {err}");
        let _ = std::fs::remove_dir_all(&root);

        let root = temp_root("oversize");
        std::fs::write(root.join(".ai/rules/big.md"), "x".repeat(1_000_000)).unwrap();
        let err = discover_rules(&root).unwrap_err();
        assert!(err.contains("big.md"), "error: {err}");
        let _ = std::fs::remove_dir_all(&root);
    }
}
