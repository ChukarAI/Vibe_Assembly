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
//! many rule files refuse naming the file — a broken rule is an
//! operator error to fix, not text to silently skip or truncate
//! into the prompt. The rendered section is byte-capped the same
//! way.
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
                for glob in &parsed {
                    if glob.starts_with('/') || glob.split('/').any(|seg| seg == "..") {
                        return Err(fail(&format!(
                            "glob `{glob}` must be workspace-relative without `..`"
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
/// malformed rule refuses the whole set naming the file.
pub fn discover_rules(repo_root: &Path) -> Result<Vec<Rule>, String> {
    let dir = repo_root.join(".ai").join("rules");
    if !dir.is_dir() {
        return Ok(Vec::new());
    }
    let mut files: Vec<PathBuf> = Vec::new();
    let entries =
        std::fs::read_dir(&dir).map_err(|e| format!("cannot read {}: {e}", dir.display()))?;
    for entry in entries {
        let entry = entry.map_err(|e| format!("cannot read {}: {e}", dir.display()))?;
        let path = entry.path();
        if path.extension().is_some_and(|ext| ext == "md") {
            files.push(path);
        }
    }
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
        let text = std::fs::read_to_string(&path)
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
    match pattern.first() {
        None => path.is_empty(),
        Some(&"**") => {
            // Zero or more whole segments.
            (0..=path.len()).any(|skip| match_segments(&pattern[1..], &path[skip..]))
        }
        Some(head) => {
            !path.is_empty()
                && segment_matches(head, path[0])
                && match_segments(&pattern[1..], &path[1..])
        }
    }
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
        let dir = std::env::temp_dir().join(format!("va-rules-test-{tag}"));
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
        let dir = std::env::temp_dir().join("va-rules-test-missing");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let slice = vec![PathBuf::from("src/lib.rs")];
        assert_eq!(render_rules_section(&dir, &slice).unwrap(), "");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
