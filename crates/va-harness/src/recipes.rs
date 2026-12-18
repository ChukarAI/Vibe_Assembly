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
//! the file — a broken recipe is an operator error to fix, not
//! text to silently skip or truncate into the prompt.

use std::path::Path;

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

/// Parse one recipe file. Fail-closed on every shape fault,
/// naming the source and the fault.
pub fn parse_recipe(text: &str, source: &str) -> Result<Recipe, String> {
    let fail = |reason: &str| format!("recipe {source}: {reason}");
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
/// catalog naming the file. The rendered catalog must fit
/// [`RECIPE_CATALOG_MAX_BYTES`].
pub fn discover_recipes(repo_root: &Path) -> Result<Vec<Recipe>, String> {
    let mut recipes: Vec<Recipe> = Vec::new();
    for (name, text) in BUILTIN_RECIPES {
        let recipe = parse_recipe(text, "builtin")?;
        debug_assert_eq!(recipe.name, *name);
        recipes.push(recipe);
    }
    let dir = repo_root.join(".ai").join("recipes");
    if dir.is_dir() {
        let mut files: Vec<std::path::PathBuf> = Vec::new();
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
        let mut workspace_names: Vec<String> = Vec::new();
        for path in files {
            let label = format!(
                ".ai/recipes/{}",
                path.file_name().unwrap_or_default().to_string_lossy()
            );
            let text = std::fs::read_to_string(&path)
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
    let mut out = String::from("RECIPE CATALOG (name: description; bodies are not shown here)\n");
    for recipe in recipes {
        out.push_str(&format!("- {}: {}\n", recipe.name, recipe.description));
    }
    out.push_str(
        "Name at most one recipe for this step in the plan's \"recipe\" field when one clearly fits the step's work; otherwise reply \"recipe\":null. The chosen recipe's guidance is attached to the coder's slice only.\n",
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
        let dir = std::env::temp_dir().join(format!("va-recipes-test-{tag}"));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join(".ai")).unwrap();
        dir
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
}
