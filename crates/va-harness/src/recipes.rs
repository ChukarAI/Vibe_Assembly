//! Recipe catalog (`va-harness::recipes`, ADR-086).
//!
//! Catalog-then-load guidance for the Boss/coder split, after the
//! DeepSeek skills shape: the Boss prompt carries only the
//! catalog (name + one-line description per recipe, byte-bounded),
//! the Boss names at most one recipe per planned step, and that
//! recipe's body attaches to that step's coder slice only. The
//! coder never sees the catalog; a step with no recipe chosen
//! carries no recipe text at all.
//!
//! A recipe is a markdown file with frontmatter:
//!
//! ```text
//! ---
//! name: add-cli-command
//! description: One line, at most 500 characters.
//! ---
//! Body guidance for the coder slice.
//! ```
//!
//! Discovery merges built-ins shipped as data in this repo
//! (`crates/va-harness/recipes/*.md`, embedded) with workspace
//! recipes (`.ai/recipes/*.md`); a workspace recipe shadows a
//! built-in of the same name. Parsing is fail-closed: malformed
//! frontmatter, an unknown frontmatter key, an over-long
//! description, an over-large body, a non-slug name, or two
//! workspace files claiming one name refuse the catalog naming
//! the file, and a stated recipe file that cannot bind where
//! it sits refuses the same way (ADR-410): a broken or
//! misplaced recipe is an operator error to fix, not text to
//! silently skip or truncate into the prompt.

use std::path::{Path, PathBuf};

/// Description cap, in characters (the catalog line the Boss
/// reads for every recipe, every planning round).
pub const RECIPE_DESCRIPTION_MAX_CHARS: usize = 500;
/// Body cap, in bytes (the guidance one coder slice carries).
pub const RECIPE_BODY_MAX_BYTES: usize = 4096;
/// Catalog cap, in bytes: the whole rendered catalog section in
/// the Boss prompt, header and rule included. Discovery refuses
/// a catalog that would exceed it, naming the bound, instead of
/// silently dropping recipes the Boss might name.
pub const RECIPE_CATALOG_MAX_BYTES: usize = 6144;
/// Workspace recipe files considered. More than this is an
/// operator error, refused rather than read whole and dropped
/// by the catalog cap after the fact.
pub const RECIPE_MAX_FILES: usize = 64;
/// One recipe file's byte cap (frontmatter + body). A larger
/// file refuses by bound before it is read into memory.
pub const RECIPE_FILE_MAX_BYTES: u64 = 16_384;

/// One recipe: catalog identity plus slice guidance.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Recipe {
    pub name: String,
    pub description: String,
    pub body: String,
    /// Where it came from: `builtin` or the workspace-relative
    /// path, for error messages and the event log.
    pub source: String,
}

/// Built-in recipes, shipped as data files in the repo and
/// embedded so a workspace with no `.ai/recipes/` still gets
/// the catalog.
const BUILTIN_RECIPES: &[(&str, &str)] = &[
    (
        "add-cli-command",
        include_str!("../recipes/add-cli-command.md"),
    ),
    (
        "add-json-field",
        include_str!("../recipes/add-json-field.md"),
    ),
    (
        "fix-failing-test",
        include_str!("../recipes/fix-failing-test.md"),
    ),
    ("rename-symbol", include_str!("../recipes/rename-symbol.md")),
];

/// ADR-309: characters that state prompt text no reviewer
/// can read as written: bidi embeddings/overrides and
/// isolates reorder displayed guidance, zero-width space
/// and an interior BOM hide it. The desktop identity rule
/// (ADR-285/289) refuses the same set in names. ZWNJ/ZWJ
/// stay legal: Persian and Indic guidance needs them.
pub(crate) fn prompt_text_spoof(ch: char) -> bool {
    matches!(
        ch,
        '\u{200b}' | '\u{feff}' | '\u{202a}'..='\u{202e}' | '\u{2066}'..='\u{2069}'
    )
}

/// The stated directory for one markdown registry under
/// `.ai/` (recipes here, rules in `crate::rules`), or `None`
/// when nothing is stated. A present path that is a symlink
/// or a plain file is stated state that cannot bind, never
/// an empty registry: reading it as absent would drop the
/// guidance the operator placed there without a word
/// (ADR-409/410).
pub(crate) fn stated_markdown_dir(
    repo_root: &Path,
    leaf: &str,
    kind: &str,
) -> Result<Option<PathBuf>, String> {
    for part in [repo_root.join(".ai"), repo_root.join(".ai").join(leaf)] {
        let meta = match std::fs::symlink_metadata(&part) {
            Ok(meta) => meta,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(format!("cannot read {}: {e}", part.display())),
        };
        if meta.file_type().is_symlink() {
            return Err(format!(
                "{} is a symlink; {kind}s must live inside the workspace - replace it with a real directory",
                part.display()
            ));
        }
        if !meta.is_dir() {
            return Err(format!(
                "{} is not a directory; {kind}s must live in .ai/{leaf}/*.md inside the workspace - replace it with a real directory or remove it",
                part.display()
            ));
        }
    }
    Ok(Some(repo_root.join(".ai").join(leaf)))
}

/// Whether a stated markdown name cannot bind where it sits:
/// anything markdown-shaped that is not a top-level exact
/// `.md` file name, meaning a case-variant or long suffix, a
/// backup suffix after the markdown suffix, or markdown
/// below the top level. An unrelated non-markdown stray
/// states nothing and stays unjudged.
fn markdown_cannot_bind(name: &str, top_level: bool) -> bool {
    if top_level {
        if let Some(stem) = name.strip_suffix(".md") {
            if !stem.is_empty() {
                return false;
            }
        }
    }
    let lower = name.to_ascii_lowercase();
    if lower.ends_with(".md") || lower.ends_with(".markdown") {
        return true;
    }
    // A markdown segment before the final suffix is a backup
    // or renamed copy (`rust.md.bak`, `rust.md~`): stated
    // guidance under a name no loader binds.
    lower
        .split('.')
        .any(|segment| matches!(segment.trim_end_matches('~'), "md" | "markdown"))
}

/// Scan one stated markdown registry directory whole and
/// return its top-level exact `.md` files, refusing any
/// stated markdown that cannot bind where it sits
/// (ADR-409/410). The scan is bounded like the other registry
/// scans: a dedicated directory holding more entries than
/// this, or nested deeper than this, is not state this
/// loader can judge whole. Symlinked folders are refused
/// by name rather than followed outside the workspace; a
/// top-level `.md` symlink or special file is returned for
/// the caller's regular-file refusal, as before.
pub(crate) fn scan_stated_markdown_dir(dir: &Path, kind: &str) -> Result<Vec<PathBuf>, String> {
    const DIR_MAX_ENTRIES: usize = 1_024;
    const DIR_MAX_DEPTH: usize = 8;
    let mut files: Vec<PathBuf> = Vec::new();
    let mut unknown: Vec<String> = Vec::new();
    let mut scanned = 0usize;
    // (directory, its path relative to the registry dir, depth)
    let mut stack: Vec<(PathBuf, String, usize)> = vec![(dir.to_path_buf(), String::new(), 0)];
    while let Some((current, rel_dir, depth)) = stack.pop() {
        let entries = std::fs::read_dir(&current)
            .map_err(|e| format!("{kind} directory {}: {e}", current.display()))?;
        for entry in entries {
            scanned += 1;
            if scanned > DIR_MAX_ENTRIES {
                return Err(format!(
                    "{kind} directory {} holds more than {DIR_MAX_ENTRIES} entries; \
                     refusing to judge it as {kind} state",
                    dir.display()
                ));
            }
            let entry =
                entry.map_err(|e| format!("{kind} directory {}: {e}", current.display()))?;
            let name = entry.file_name().to_string_lossy().into_owned();
            let rel = if rel_dir.is_empty() {
                name.clone()
            } else {
                format!("{rel_dir}/{name}")
            };
            let file_type = entry
                .file_type()
                .map_err(|e| format!("{kind} directory {}: {e}", current.display()))?;
            if file_type.is_dir() {
                if markdown_cannot_bind(&name, false) {
                    // A folder named like a stated file cannot
                    // bind; the refusal already names it, so
                    // its contents need no judging.
                    unknown.push(rel);
                    continue;
                }
                if depth >= DIR_MAX_DEPTH {
                    return Err(format!(
                        "{kind} directory {} nests deeper than {DIR_MAX_DEPTH} \
                         folders at `{rel}`; refusing to judge it as {kind} state",
                        dir.display()
                    ));
                }
                stack.push((entry.path(), rel, depth + 1));
                continue;
            }
            if file_type.is_symlink() && entry.path().is_dir() {
                // A linked folder could hide stated files this
                // scan must never follow outside the
                // workspace, so the tree cannot be judged
                // whole beside it.
                unknown.push(rel);
                continue;
            }
            let binds = depth == 0
                && name
                    .strip_suffix(".md")
                    .is_some_and(|stem| !stem.is_empty());
            if binds {
                files.push(entry.path());
            } else if markdown_cannot_bind(&name, depth == 0) {
                unknown.push(rel);
            }
        }
    }
    if !unknown.is_empty() {
        unknown.sort();
        let shown = unknown
            .iter()
            .take(8)
            .map(|name| format!("`{name}`"))
            .collect::<Vec<_>>()
            .join(", ");
        let more = if unknown.len() > 8 {
            format!(" and {} more", unknown.len() - 8)
        } else {
            String::new()
        };
        return Err(format!(
            "{kind} file(s) that cannot bind {shown}{more} in {}; a {kind} file must \
             sit directly in that directory with a .md suffix; rename or move it, \
             or remove it, nothing was loaded",
            dir.display()
        ));
    }
    Ok(files)
}

/// Parse one recipe file. Fail-closed on every shape fault,
/// naming the source and the fault.
pub fn parse_recipe(text: &str, source: &str) -> Result<Recipe, String> {
    let fail = |reason: &str| format!("recipe {source}: {reason}");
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
    let mut name: Option<String> = None;
    let mut description: Option<String> = None;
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
        let value = value.trim().to_string();
        match key.trim() {
            "name" => {
                if name.replace(value).is_some() {
                    return Err(fail("duplicate `name` in frontmatter"));
                }
            }
            "description" => {
                if description.replace(value).is_some() {
                    return Err(fail("duplicate `description` in frontmatter"));
                }
            }
            other => {
                return Err(fail(&format!(
                    "unknown frontmatter key `{other}` (only name and description)"
                )));
            }
        }
    }
    let Some(body_start) = body_start else {
        return Err(fail("unterminated frontmatter (missing closing ---)"));
    };
    let name = name
        .filter(|n| !n.is_empty())
        .ok_or_else(|| fail("missing `name`"))?;
    if !is_recipe_name(&name) {
        return Err(fail(&format!(
            "name `{name}` is not a slug (lowercase letters, digits, hyphens)"
        )));
    }
    let description = description
        .filter(|d| !d.is_empty())
        .ok_or_else(|| fail("missing `description`"))?;
    // The description rides one catalog line in the Boss prompt:
    // control characters or Unicode line separators could forge
    // extra catalog lines or escape sequences.
    if description
        .chars()
        .any(|c| c.is_control() || matches!(c, '\u{2028}' | '\u{2029}') || prompt_text_spoof(c))
    {
        return Err(fail("description contains control or spoofing characters"));
    }
    if description.chars().count() > RECIPE_DESCRIPTION_MAX_CHARS {
        return Err(fail(&format!(
            "description is {} characters, over the {RECIPE_DESCRIPTION_MAX_CHARS}-character cap",
            description.chars().count()
        )));
    }
    let body = text[body_start..].trim().to_string();
    if body.is_empty() {
        return Err(fail("empty body"));
    }
    if body
        .chars()
        .any(|c| (c.is_control() && !matches!(c, '\n' | '\t')) || prompt_text_spoof(c))
    {
        return Err(fail("body contains control or spoofing characters"));
    }
    if body.len() > RECIPE_BODY_MAX_BYTES {
        return Err(fail(&format!(
            "body is {} bytes, over the {RECIPE_BODY_MAX_BYTES}-byte cap",
            body.len()
        )));
    }
    Ok(Recipe {
        name,
        description,
        body,
        source: source.to_string(),
    })
}

/// A recipe name the Boss can name in plan JSON: a slug.
fn is_recipe_name(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= 64
        && name
            .chars()
            .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '-')
        && !name.starts_with('-')
        && !name.ends_with('-')
}

/// Discover the catalog for a workspace: built-ins merged with
/// `.ai/recipes/*.md` (workspace shadows built-in by name),
/// sorted by name. A missing recipes directory is the built-ins
/// alone; a present-but-malformed recipe refuses the whole
/// catalog naming the file. A stated recipe that cannot bind
/// where it sits (nested, a case-variant or long markdown
/// suffix, a backup suffix, a folder named like a recipe file,
/// or `.ai/recipes` itself as a plain file) refuses the same
/// way instead of reading as the built-ins alone (ADR-410);
/// an unrelated non-markdown stray and an empty folder state
/// no recipe. The rendered catalog must fit
/// [`RECIPE_CATALOG_MAX_BYTES`].
pub fn discover_recipes(repo_root: &Path) -> Result<Vec<Recipe>, String> {
    let mut recipes: Vec<Recipe> = Vec::new();
    for (name, text) in BUILTIN_RECIPES {
        let recipe = parse_recipe(text, "builtin")?;
        debug_assert_eq!(recipe.name, *name);
        recipes.push(recipe);
    }
    // A symlinked .ai or recipes dir would read recipe text
    // from outside the workspace into the Boss prompt, and a
    // plain file at either path is stated state that cannot
    // bind.
    if let Some(dir) = stated_markdown_dir(repo_root, "recipes", "recipe")? {
        let mut files = scan_stated_markdown_dir(&dir, "recipe")?;
        files.sort();
        if files.len() > RECIPE_MAX_FILES {
            return Err(format!(
                ".ai/recipes holds {} recipe files, over the {RECIPE_MAX_FILES}-file cap; merge or remove recipes",
                files.len()
            ));
        }
        let mut workspace_names: Vec<String> = Vec::new();
        for path in files {
            let label = format!(
                ".ai/recipes/{}",
                path.file_name().unwrap_or_default().to_string_lossy()
            );
            // ADR-309: the label rides the event log and
            // error text; a spoofing file name states a
            // source no surface can name as written.
            if label.chars().any(prompt_text_spoof) {
                return Err(format!(
                    "recipe {label}: file name contains spoofing characters; rename it plainly"
                ));
            }
            // Regular files only, size-checked before reading: a
            // symlink, FIFO, or device named *.md must not pull
            // outside content (or block forever) into discovery.
            let meta = std::fs::symlink_metadata(&path)
                .map_err(|e| format!("recipe {label}: cannot read: {e}"))?;
            if meta.file_type().is_symlink() || !meta.is_file() {
                return Err(format!(
                    "recipe {label}: not a regular file inside the workspace; replace the link or special file with a real recipe file"
                ));
            }
            if meta.len() > RECIPE_FILE_MAX_BYTES {
                return Err(format!(
                    "recipe {label}: {} bytes, over the {RECIPE_FILE_MAX_BYTES}-byte file cap",
                    meta.len()
                ));
            }
            let text = va_core::router::read_bounded_text(&path, RECIPE_FILE_MAX_BYTES)
                .map_err(|e| format!("recipe {label}: cannot read: {e}"))?;
            let recipe = parse_recipe(&text, &label)?;
            if workspace_names.contains(&recipe.name) {
                return Err(format!(
                    "recipe {label}: duplicate workspace recipe name `{}`",
                    recipe.name
                ));
            }
            workspace_names.push(recipe.name.clone());
            // Workspace shadows built-in of the same name.
            recipes.retain(|r| r.name != recipe.name);
            recipes.push(recipe);
        }
    }
    recipes.sort_by(|a, b| a.name.cmp(&b.name));
    let catalog = render_catalog(&recipes);
    if catalog.len() > RECIPE_CATALOG_MAX_BYTES {
        return Err(format!(
            "recipe catalog is {} bytes, over the {RECIPE_CATALOG_MAX_BYTES}-byte cap; shorten descriptions or remove recipes",
            catalog.len()
        ));
    }
    Ok(recipes)
}

/// The catalog section for the Boss prompt: header, one
/// name+description line per recipe, and the naming rule. No
/// bodies — the Boss chooses by description, the coder reads
/// the body. Byte-bounded by [`RECIPE_CATALOG_MAX_BYTES`] at
/// discovery.
pub fn render_catalog(recipes: &[Recipe]) -> String {
    let mut out = String::from("RECIPE CATALOG (name: description; bodies hidden)\n");
    for recipe in recipes {
        out.push_str(&format!("- {}: {}\n", recipe.name, recipe.description));
    }
    out.push_str(
        "Name at most one clearly-fitting recipe in \"recipe\", else null; its guidance attaches to the coder slice only.\n",
    );
    out
}

/// The valid recipe names, for denial hints.
pub fn recipe_names(recipes: &[Recipe]) -> Vec<&str> {
    recipes.iter().map(|r| r.name.as_str()).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_root(tag: &str) -> std::path::PathBuf {
        // Unique per call and per process: a tag-only root is
        // shared by concurrent test processes, and the remove
        // below would delete it under the other process.
        static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let dir = std::env::temp_dir().join(format!(
            "va-recipes-test-{tag}-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join(".ai")).unwrap();
        dir
    }

    #[test]
    fn spoofing_characters_never_ride_recipe_or_rule_text() {
        // ADR-309: description/body/glob checks refused
        // control characters and line separators, but bidi
        // overrides/isolates, zero-width space, and an
        // interior BOM rode into the Boss catalog and coder
        // slices: guidance an operator reviewing the file
        // reads in one order (or not at all) while the
        // prompt carries another. The desktop identity rule
        // (ADR-285/289) already refuses this set in names.
        let spoofs = [
            '\u{202e}', '\u{202a}', '\u{2066}', '\u{2069}', '\u{200b}', '\u{feff}',
        ];
        for spoof in spoofs {
            let recipe = format!("---\nname: x\ndescription: safe{spoof}text\n---\nBody.\n");
            assert!(
                parse_recipe(&recipe, "test").is_err(),
                "description spoof {spoof:?} must refuse"
            );
            let recipe = format!("---\nname: x\ndescription: Safe.\n---\nDo{spoof}not do this.\n");
            assert!(
                parse_recipe(&recipe, "test").is_err(),
                "recipe body spoof {spoof:?} must refuse"
            );
            let rule = format!("---\nglobs: src/{spoof}*.rs\n---\nBody.\n");
            assert!(
                crate::rules::parse_rule(&rule, "test").is_err(),
                "glob spoof {spoof:?} must refuse"
            );
            let rule = format!("---\nglobs: src/**/*.rs\n---\nNever{spoof}unwrap.\n");
            assert!(
                crate::rules::parse_rule(&rule, "test").is_err(),
                "rule body spoof {spoof:?} must refuse"
            );
        }
        // The source label rendered into the prompt is the
        // file name: a spoofing name refuses discovery too.
        let root = temp_root("spoof-name");
        let dir = root.join(".ai/recipes");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join("safe\u{202e}gpj.md"),
            "---\nname: x\ndescription: Safe.\n---\nBody.\n",
        )
        .unwrap();
        assert!(discover_recipes(&root).is_err());
        let rules_dir = root.join(".ai/rules");
        std::fs::create_dir_all(&rules_dir).unwrap();
        std::fs::write(
            rules_dir.join("safe\u{200b}.md"),
            "---\nglobs: src/**/*.rs\n---\nBody.\n",
        )
        .unwrap();
        assert!(crate::rules::discover_rules(&root).is_err());
        let _ = std::fs::remove_dir_all(&root);
        // Survivors: ordinary Unicode guidance, including
        // the ZWNJ Persian text needs, parses as stated.
        let recipe =
            "---\nname: x\ndescription: راهنمای\u{200c}فارسی — café.\n---\nبدنه\u{200c}ی راهنما.\n";
        assert!(parse_recipe(recipe, "test").is_ok());
        let rule = "---\nglobs: src/**/*.rs\n---\nهرگز unwrap نکن\u{200c}ید.\n";
        assert!(crate::rules::parse_rule(rule, "test").is_ok());
    }

    #[test]
    fn builtins_discover_and_catalog_is_bounded() {
        let root = temp_root("builtins");
        let recipes = discover_recipes(&root).expect("builtins discover");
        let names = recipe_names(&recipes);
        assert_eq!(
            names,
            vec![
                "add-cli-command",
                "add-json-field",
                "fix-failing-test",
                "rename-symbol"
            ]
        );
        let catalog = render_catalog(&recipes);
        assert!(catalog.len() <= RECIPE_CATALOG_MAX_BYTES);
        // Catalog carries descriptions, never bodies.
        for recipe in &recipes {
            assert!(catalog.contains(&recipe.description));
            assert!(
                !catalog.contains(&recipe.body),
                "body of {} leaked into catalog",
                recipe.name
            );
        }
        // ADR-122: the rename recipe parses (discovery above is
        // fail-closed) and its body carries the import/re-export
        // and graph-callers-first guidance the wave-35 failure
        // shape needed.
        let rename = recipes.iter().find(|r| r.name == "rename-symbol").unwrap();
        for needle in [
            "Graph callers first",
            "import and re-export",
            "pub use crate::mod::old;",
            "keeps its alias",
        ] {
            assert!(
                rename.body.contains(needle),
                "missing {needle:?}: {}",
                rename.body
            );
        }
        assert!(rename.body.len() <= RECIPE_BODY_MAX_BYTES);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn workspace_recipe_shadows_builtin_and_adds_new() {
        let root = temp_root("workspace");
        let dir = root.join(".ai/recipes");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join("rename-symbol.md"),
            "---\nname: rename-symbol\ndescription: Workspace rename guidance.\n---\nWorkspace body.\n",
        )
        .unwrap();
        std::fs::write(
            dir.join("custom.md"),
            "---\nname: custom-recipe\ndescription: A custom one.\n---\nCustom body.\n",
        )
        .unwrap();
        let recipes = discover_recipes(&root).expect("workspace discovers");
        assert_eq!(recipes.len(), 5);
        let renamed = recipes.iter().find(|r| r.name == "rename-symbol").unwrap();
        assert_eq!(renamed.body, "Workspace body.");
        assert!(renamed.source.contains(".ai/recipes/"));
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn malformed_recipes_fail_closed() {
        // Over-long description.
        let long = format!(
            "---\nname: x\ndescription: {}\n---\nBody.\n",
            "d".repeat(RECIPE_DESCRIPTION_MAX_CHARS + 1)
        );
        let err = parse_recipe(&long, "test").unwrap_err();
        assert!(err.contains("500"), "error: {err}");
        // Unknown frontmatter key.
        let err = parse_recipe(
            "---\nname: x\ndescription: d\nauthor: me\n---\nBody.\n",
            "test",
        )
        .unwrap_err();
        assert!(err.contains("unknown frontmatter key"), "error: {err}");
        // Missing frontmatter, non-slug name, empty body.
        assert!(parse_recipe("no frontmatter\n", "test").is_err());
        assert!(parse_recipe(
            "---\nname: Not A Slug\ndescription: d\n---\nBody.\n",
            "test"
        )
        .is_err());
        assert!(parse_recipe("---\nname: x\ndescription: d\n---\n", "test").is_err());
        // A malformed workspace file refuses the whole catalog.
        let root = temp_root("malformed");
        let dir = root.join(".ai/recipes");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("bad.md"), "not a recipe\n").unwrap();
        let err = discover_recipes(&root).unwrap_err();
        assert!(err.contains(".ai/recipes/bad.md"), "error: {err}");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn crlf_and_bom_recipes_parse_with_exact_body() {
        let text = "\u{feff}---\r\nname: win-recipe\r\ndescription: Windows line endings.\r\n---\r\nBody line one.\r\nBody line two.\r\n";
        let recipe = parse_recipe(text, "test").expect("CRLF recipe parses");
        assert_eq!(recipe.body, "Body line one.\nBody line two.");
        assert_eq!(recipe.description, "Windows line endings.");
    }

    #[test]
    fn control_characters_and_hostile_files_refuse() {
        // ESC / line-separator in a description could forge catalog lines.
        assert!(parse_recipe(
            "---\nname: x\ndescription: ok\u{1b}[2Jforged\n---\nBody.\n",
            "test"
        )
        .is_err());
        assert!(parse_recipe(
            "---\nname: x\ndescription: ok\u{2028}- forged: line\n---\nBody.\n",
            "test"
        )
        .is_err());
        // Oversize workspace file refuses by bound, not by reading it whole.
        let root = temp_root("oversize");
        let dir = root.join(".ai/recipes");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("big.md"), "x".repeat(1_000_000)).unwrap();
        let err = discover_recipes(&root).unwrap_err();
        assert!(err.contains("big.md"), "error: {err}");
        let _ = std::fs::remove_dir_all(&root);
        // Too many workspace recipe files refuse by count.
        let root = temp_root("many");
        let dir = root.join(".ai/recipes");
        std::fs::create_dir_all(&dir).unwrap();
        for i in 0..200 {
            std::fs::write(
                dir.join(format!("r{i}.md")),
                format!("---\nname: r{i}\ndescription: d\n---\nBody.\n"),
            )
            .unwrap();
        }
        let err = discover_recipes(&root).unwrap_err();
        assert!(err.contains("recipe files"), "error: {err}");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn misplaced_recipe_files_refuse_instead_of_builtins_only() {
        // ADR-410: discovery judged only top-level exact
        // `.md` files, so a stated workspace recipe one
        // folder down, with a case-variant or long markdown
        // suffix, or under a backup suffix never entered
        // the catalog and no surface said so; the Boss
        // planned from the built-ins alone. A `.ai/recipes`
        // that is a plain file read as built-ins only the
        // same way.
        let valid = "---\nname: custom-recipe\ndescription: A custom one.\n---\nCustom body.\n";
        let root = temp_root("misplaced-survivors");
        let dir = root.join(".ai/recipes");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("custom.md"), valid).unwrap();
        std::fs::write(dir.join("notes.txt"), "not a recipe\n").unwrap();
        std::fs::create_dir_all(dir.join("empty")).unwrap();
        let recipes = discover_recipes(&root).expect("stated recipe binds beside a stray");
        assert_eq!(recipes.len(), 5);
        let _ = std::fs::remove_dir_all(&root);

        for (tag, rel) in [
            ("nested", "sub/nested.md"),
            ("deep", "sub/deep/long.markdown"),
            ("upper", "UPPER.MD"),
            ("long", "long.markdown"),
            ("backup", "custom.md.bak"),
        ] {
            let root = temp_root(tag);
            let dir = root.join(".ai/recipes");
            let stated = dir.join(rel);
            std::fs::create_dir_all(stated.parent().unwrap()).unwrap();
            std::fs::write(&stated, valid).unwrap();
            let err = discover_recipes(&root).unwrap_err();
            assert!(
                err.contains(rel) && err.contains("cannot bind"),
                "{rel} must refuse naming itself: {err}"
            );
            let _ = std::fs::remove_dir_all(&root);
        }

        // A folder named like a recipe file states a recipe
        // that cannot bind where it sits.
        let root = temp_root("folder");
        std::fs::create_dir_all(root.join(".ai/recipes/folder.md")).unwrap();
        let err = discover_recipes(&root).unwrap_err();
        assert!(
            err.contains("folder.md") && err.contains("cannot bind"),
            "folder.md must refuse naming itself: {err}"
        );
        let _ = std::fs::remove_dir_all(&root);

        // `.ai/recipes` as a plain file is stated recipe
        // state that cannot bind, not the built-ins alone.
        let root = temp_root("plain-file");
        std::fs::write(root.join(".ai/recipes"), valid).unwrap();
        let err = discover_recipes(&root).unwrap_err();
        assert!(
            err.contains("not a directory"),
            "plain-file recipes path must refuse: {err}"
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[cfg(unix)]
    #[test]
    fn symlinked_recipe_file_refuses() {
        let root = temp_root("symlink");
        let dir = root.join(".ai/recipes");
        std::fs::create_dir_all(&dir).unwrap();
        let outside = root.join("outside.md");
        std::fs::write(
            &outside,
            "---\nname: outside\ndescription: d\n---\nOutside body.\n",
        )
        .unwrap();
        std::os::unix::fs::symlink(&outside, dir.join("linked.md")).unwrap();
        let err = discover_recipes(&root).unwrap_err();
        assert!(err.contains("linked.md"), "error: {err}");
        let _ = std::fs::remove_dir_all(&root);
    }
}
