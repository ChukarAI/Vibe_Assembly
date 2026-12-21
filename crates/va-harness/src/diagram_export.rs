//! Diagram spec export from the workspace crate graph (ADR-201).
//!
//! Emits an architecture diagram spec (`candidate.json` shape:
//! components with positions, connections, boundaries, cards)
//! generated deterministically from the workspace `Cargo.toml`
//! manifests: one component per workspace crate (label = crate
//! name, sublabel = its manifest description), one connection per
//! intra-workspace path dependency, layered by dependency depth.
//! Zero new dependencies; the manifest reader is a strict
//! line parser that fails closed on shapes it does not understand
//! instead of guessing.
//!
//! Honesty boundary: only what the manifests prove is drawn. The
//! conceptual ecosystem diagram (Boss / Router / Radar / coders)
//! is NOT generated here, because those actors are not in this
//! repository's graph; claiming it source-backed would be false.
//! The committed spec (`docs/architecture.candidate.json`) is
//! guarded against drift by a test that regenerates it and
//! compares byte-for-byte, so the published diagram can never
//! silently disagree with the code.

use std::collections::BTreeMap;
use std::path::Path;

use serde::Serialize;

/// One workspace crate as proven by its manifest.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CrateNode {
    pub name: String,
    pub description: String,
    /// Intra-workspace dependencies (crate names), sorted.
    pub depends_on: Vec<String>,
}

#[derive(Debug, Serialize)]
struct Candidate {
    schema_version: u32,
    diagram_type: &'static str,
    meta: Meta,
    components: Vec<Component>,
    boundaries: Vec<Boundary>,
    connections: Vec<Connection>,
    cards: Vec<Card>,
}

#[derive(Debug, Serialize)]
struct Meta {
    title: &'static str,
    note: &'static str,
}

#[derive(Debug, Serialize)]
struct Component {
    id: String,
    #[serde(rename = "type")]
    kind: &'static str,
    label: String,
    sublabel: String,
    pos: [u32; 2],
    size: [u32; 2],
}

#[derive(Debug, Serialize)]
struct Boundary {
    kind: &'static str,
    label: &'static str,
    wraps: Vec<String>,
}

#[derive(Debug, Serialize)]
struct Connection {
    id: String,
    from: String,
    to: String,
    label: &'static str,
}

#[derive(Debug, Serialize)]
struct Card {
    dot: &'static str,
    title: &'static str,
    items: Vec<&'static str>,
}

/// Read the workspace crate graph from `root/Cargo.toml` and each
/// member manifest. Fails closed with the exact file/line problem.
pub fn read_workspace_crates(root: &Path) -> Result<Vec<CrateNode>, String> {
    let workspace_manifest = root.join("Cargo.toml");
    let text =
        va_core::router::read_workspace_text(root, std::path::Path::new("Cargo.toml"), 1024 * 1024)
            .map_err(|e| format!("read {}: {e}", workspace_manifest.display()))?;
    let members = parse_members(&text).ok_or_else(|| {
        format!(
            "{}: no [workspace] members list found",
            workspace_manifest.display()
        )
    })?;
    if members.is_empty() {
        return Err(format!(
            "{}: workspace members list is empty",
            workspace_manifest.display()
        ));
    }
    // ADR-202 hostile shapes: a member must stay inside the
    // workspace (no absolute path, no `..` escape, no glob the
    // line parser cannot expand) and must not repeat; two
    // members declaring one package name would draw duplicate
    // component ids and collapse the layer map, so that fails
    // closed too instead of publishing a false diagram.
    let mut seen_members: Vec<&str> = Vec::new();
    for member in &members {
        let path = Path::new(member);
        // Platform-neutral escape shapes: `/abs/path` is not
        // `is_absolute()` on Windows (root-relative, joins as
        // `C:/abs/path`), and `C:\\x` / `..\\x` are plain
        // strings on Unix. Refuse every spelling on every OS.
        let bytes = member.as_bytes();
        let drive_prefixed = bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':';
        let escapes = path.is_absolute()
            || member.starts_with(['/', '\\'])
            || drive_prefixed
            || member.split(['/', '\\']).any(|part| part == "..")
            || path.components().any(|c| {
                matches!(
                    c,
                    std::path::Component::ParentDir
                        | std::path::Component::RootDir
                        | std::path::Component::Prefix(_)
                )
            });
        if member.trim().is_empty() || escapes || member.contains(['*', '?']) {
            return Err(format!(
                "{}: workspace member {member:?} is not a plain relative path inside the workspace",
                workspace_manifest.display()
            ));
        }
        if seen_members.contains(&member.as_str()) {
            return Err(format!(
                "{}: workspace member {member:?} is listed twice",
                workspace_manifest.display()
            ));
        }
        seen_members.push(member);
    }
    let mut crates = Vec::new();
    for member in &members {
        let manifest = root.join(member).join("Cargo.toml");
        let text = va_core::router::read_workspace_text(
            root,
            &std::path::Path::new(member).join("Cargo.toml"),
            1024 * 1024,
        )
        .map_err(|e| format!("read {}: {e}", manifest.display()))?;
        crates
            .push(parse_crate_manifest(&text).map_err(|e| format!("{}: {e}", manifest.display()))?);
    }
    let mut seen_names: Vec<&str> = Vec::new();
    for krate in &crates {
        if seen_names.contains(&krate.name.as_str()) {
            return Err(format!(
                "workspace declares package {:?} more than once; diagram component ids would collide",
                krate.name
            ));
        }
        seen_names.push(&krate.name);
    }
    // Keep only intra-workspace edges; external dependencies are
    // not drawn (they are not this workspace's architecture).
    let names: Vec<String> = crates.iter().map(|c| c.name.clone()).collect();
    for krate in &mut crates {
        krate.depends_on.retain(|d| names.contains(d));
        krate.depends_on.sort();
        krate.depends_on.dedup();
    }
    crates.sort_by(|a, b| a.name.cmp(&b.name));
    Ok(crates)
}

/// `[workspace] members = [ "crates/a", ... ]` (may span lines).
fn parse_members(text: &str) -> Option<Vec<String>> {
    let mut in_workspace = false;
    let mut collecting: Option<String> = None;
    for line in text.lines() {
        let trimmed = line.trim();
        if let Some(buf) = &mut collecting {
            buf.push_str(trimmed);
            if trimmed.contains(']') {
                return Some(quoted_strings(buf));
            }
            continue;
        }
        if trimmed.starts_with('[') {
            in_workspace = trimmed == "[workspace]";
            continue;
        }
        if in_workspace && trimmed.starts_with("members") {
            let after_eq = trimmed.split_once('=')?.1.trim();
            if after_eq.contains(']') {
                return Some(quoted_strings(after_eq));
            }
            collecting = Some(after_eq.to_string());
        }
    }
    None
}

fn quoted_strings(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut rest = text;
    while let Some(start) = rest.find('"') {
        let after = &rest[start + 1..];
        match after.find('"') {
            Some(end) => {
                out.push(after[..end].to_string());
                rest = &after[end + 1..];
            }
            None => break,
        }
    }
    out
}

/// Parse `name`/`description` from `[package]` and path
/// dependency names from `[dependencies]` (ADR-202: only a
/// `path = ...` dependency can be an intra-workspace edge, so a
/// registry dependency that happens to share a workspace crate's
/// name is never drawn as one; a renamed dependency
/// `alias = { package = "va-core", path = ... }` draws the real
/// package name, and the `[dependencies.<name>]` table form is
/// read the same way). Duplicate or blank name/description keys
/// fail closed instead of silently keeping the last value.
fn parse_crate_manifest(text: &str) -> Result<CrateNode, String> {
    let mut section = "";
    let mut name: Option<String> = None;
    let mut description: Option<String> = None;
    let mut depends_on: Vec<String> = Vec::new();
    // `[dependencies.<name>]` table being read: (dep name, saw path).
    let mut dep_table: Option<(String, bool)> = None;
    let flush_dep_table = |dep_table: &mut Option<(String, bool)>, depends_on: &mut Vec<String>| {
        if let Some((dep, has_path)) = dep_table.take() {
            if has_path {
                depends_on.push(dep);
            }
        }
    };
    for (idx, line) in text.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        if trimmed.starts_with('[') {
            flush_dep_table(&mut dep_table, &mut depends_on);
            section = trimmed;
            if let Some(dep) = trimmed
                .strip_prefix("[dependencies.")
                .and_then(|rest| rest.strip_suffix(']'))
            {
                dep_table = Some((dep.trim().trim_matches('"').to_string(), false));
            }
            continue;
        }
        let Some((key, value)) = trimmed.split_once('=') else {
            return Err(format!("line {}: expected key = value", idx + 1));
        };
        let key = key.trim().trim_matches('"');
        let value = value.trim();
        if let Some((dep, has_path)) = &mut dep_table {
            match key {
                "path" => *has_path = true,
                "package" => *dep = unquote(value, idx)?,
                _ => {}
            }
            continue;
        }
        match section {
            "[package]" => match key {
                "name" | "description" => {
                    let slot = if key == "name" {
                        &mut name
                    } else {
                        &mut description
                    };
                    if slot.is_some() {
                        return Err(format!("line {}: duplicate [package] {key}", idx + 1));
                    }
                    let parsed = unquote(value, idx)?;
                    if parsed.trim().is_empty() {
                        return Err(format!(
                            "line {}: [package] {key} must not be blank",
                            idx + 1
                        ));
                    }
                    *slot = Some(parsed);
                }
                _ => {}
            },
            "[dependencies]" => {
                // Only path dependencies are workspace edges.
                if inline_string_field(value, "path").is_some() {
                    let dep = match inline_string_field(value, "package") {
                        Some(package) => package,
                        None => key.to_string(),
                    };
                    depends_on.push(dep);
                }
            }
            _ => {}
        }
    }
    flush_dep_table(&mut dep_table, &mut depends_on);
    Ok(CrateNode {
        name: name.ok_or("missing [package] name")?,
        description: description.ok_or("missing [package] description")?,
        depends_on,
    })
}

/// Read `field = "value"` out of an inline table, if present.
fn inline_string_field(table: &str, field: &str) -> Option<String> {
    let mut rest = table;
    while let Some(pos) = rest.find(field) {
        let after = rest[pos + field.len()..].trim_start();
        if let Some(after_eq) = after.strip_prefix('=') {
            let after_eq = after_eq.trim_start();
            if let Some(quoted) = after_eq.strip_prefix('"') {
                if let Some(end) = quoted.find('"') {
                    return Some(quoted[..end].to_string());
                }
            }
            return None;
        }
        rest = &rest[pos + field.len()..];
    }
    None
}

fn unquote(value: &str, line_idx: usize) -> Result<String, String> {
    value
        .strip_prefix('"')
        .and_then(|v| v.strip_suffix('"'))
        .map(str::to_string)
        .ok_or_else(|| {
            format!(
                "line {}: expected a quoted string, got {value:?}",
                line_idx + 1
            )
        })
}

/// Dependency depth per crate (0 = depends on no workspace
/// crate). A cycle fails closed naming the crates involved.
fn layers(crates: &[CrateNode]) -> Result<BTreeMap<String, u32>, String> {
    let by_name: BTreeMap<&str, &CrateNode> = crates.iter().map(|c| (c.name.as_str(), c)).collect();
    fn depth(
        name: &str,
        by_name: &BTreeMap<&str, &CrateNode>,
        memo: &mut BTreeMap<String, u32>,
        stack: &mut Vec<String>,
    ) -> Result<u32, String> {
        if let Some(d) = memo.get(name) {
            return Ok(*d);
        }
        if stack.iter().any(|s| s == name) {
            return Err(format!(
                "workspace dependency cycle through {}",
                stack.join(" -> ")
            ));
        }
        let node = by_name
            .get(name)
            .ok_or_else(|| format!("unknown workspace crate {name}"))?;
        stack.push(name.to_string());
        let mut d = 0;
        for dep in &node.depends_on {
            d = d.max(depth(dep, by_name, memo, stack)? + 1);
        }
        stack.pop();
        memo.insert(name.to_string(), d);
        Ok(d)
    }
    let mut memo = BTreeMap::new();
    for krate in crates {
        depth(&krate.name, &by_name, &mut memo, &mut Vec::new())?;
    }
    Ok(memo)
}

/// Render the deterministic diagram spec JSON (pretty, trailing
/// newline) for the given crate graph.
pub fn render_candidate_json(crates: &[CrateNode]) -> Result<String, String> {
    if crates.is_empty() {
        return Err("no workspace crates to draw".to_string());
    }
    let mut seen: Vec<&str> = Vec::new();
    for krate in crates {
        if krate.name.trim().is_empty() || seen.contains(&krate.name.as_str()) {
            return Err(format!(
                "duplicate or blank crate name {:?}; diagram component ids would collide",
                krate.name
            ));
        }
        seen.push(&krate.name);
    }
    let depth = layers(crates)?;
    // Components ordered by layer then name; position is a pure
    // function of that order, so regeneration is byte-stable.
    let mut ordered: Vec<&CrateNode> = crates.iter().collect();
    ordered.sort_by(|a, b| {
        depth[a.name.as_str()]
            .cmp(&depth[b.name.as_str()])
            .then_with(|| a.name.cmp(&b.name))
    });
    let mut per_layer: BTreeMap<u32, u32> = BTreeMap::new();
    let mut components = Vec::new();
    for krate in &ordered {
        let layer = depth[krate.name.as_str()];
        let row = per_layer.entry(layer).or_insert(0);
        components.push(Component {
            id: krate.name.clone(),
            kind: "backend",
            label: krate.name.clone(),
            sublabel: krate.description.clone(),
            pos: [40 + layer * 300, 40 + *row * 110],
            size: [230, 72],
        });
        *row += 1;
    }
    let mut connections = Vec::new();
    for krate in &ordered {
        for dep in &krate.depends_on {
            connections.push(Connection {
                id: format!("{}-{}", krate.name, dep),
                from: krate.name.clone(),
                to: dep.clone(),
                label: "depends on",
            });
        }
    }
    let candidate = Candidate {
        schema_version: 1,
        diagram_type: "architecture",
        meta: Meta {
            title: "Vibe Assembly workspace crates",
            note: "Generated from the workspace Cargo.toml manifests by `vibe-assembly graph export-diagram`; do not edit by hand. A drift-guard test regenerates this file and fails on any difference.",
        },
        components,
        boundaries: vec![Boundary {
            kind: "region",
            label: "Vibe Assembly workspace",
            wraps: ordered.iter().map(|c| c.name.clone()).collect(),
        }],
        connections,
        cards: vec![Card {
            dot: "cyan",
            title: "Source-backed",
            items: vec![
                "One component per workspace crate; sublabel is the manifest description",
                "One connection per intra-workspace path dependency; external crates are not drawn",
            ],
        }],
    };
    let mut json = serde_json::to_string_pretty(&candidate)
        .map_err(|e| format!("serialize diagram spec: {e}"))?;
    json.push('\n');
    Ok(json)
}

/// Generate the spec for the workspace at `root`.
pub fn export_diagram_json(root: &Path) -> Result<String, String> {
    render_candidate_json(&read_workspace_crates(root)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture() -> Vec<CrateNode> {
        vec![
            CrateNode {
                name: "va-cli".into(),
                description: "CLI".into(),
                depends_on: vec!["va-core".into(), "va-harness".into()],
            },
            CrateNode {
                name: "va-core".into(),
                description: "Core".into(),
                depends_on: vec![],
            },
            CrateNode {
                name: "va-harness".into(),
                description: "Harness".into(),
                depends_on: vec!["va-core".into()],
            },
        ]
    }

    #[test]
    fn export_is_deterministic_layered_and_source_backed() {
        let a = render_candidate_json(&fixture()).unwrap();
        let b = render_candidate_json(&fixture()).unwrap();
        assert_eq!(a, b, "regeneration must be byte-identical");
        let v: serde_json::Value = serde_json::from_str(&a).unwrap();
        assert_eq!(v["schema_version"], 1);
        let comps = v["components"].as_array().unwrap();
        // Layer order: va-core (0), va-harness (1), va-cli (2).
        assert_eq!(comps[0]["id"], "va-core");
        assert_eq!(comps[1]["id"], "va-harness");
        assert_eq!(comps[2]["id"], "va-cli");
        assert_eq!(comps[0]["pos"], serde_json::json!([40, 40]));
        assert_eq!(comps[2]["pos"], serde_json::json!([640, 40]));
        assert_eq!(comps[2]["sublabel"], "CLI");
        let conns = v["connections"].as_array().unwrap();
        assert_eq!(conns.len(), 3);
        assert!(a.ends_with('\n'));
    }

    #[test]
    fn export_fails_closed_on_cycle_and_bad_manifest() {
        let cyclic = vec![
            CrateNode {
                name: "a".into(),
                description: "A".into(),
                depends_on: vec!["b".into()],
            },
            CrateNode {
                name: "b".into(),
                description: "B".into(),
                depends_on: vec!["a".into()],
            },
        ];
        assert!(render_candidate_json(&cyclic)
            .unwrap_err()
            .contains("cycle"));
        assert!(parse_crate_manifest("[package]\ndescription = \"x\"\n")
            .unwrap_err()
            .contains("name"));
        assert!(
            parse_crate_manifest("[package]\nname = 3\ndescription = \"x\"\n")
                .unwrap_err()
                .contains("quoted")
        );
    }

    #[test]
    fn manifest_parser_reads_members_and_dependencies() {
        let ws = "[workspace]\nmembers = [\n    \"crates/va-core\",\n    \"crates/va-cli\",\n]\n";
        assert_eq!(
            parse_members(ws).unwrap(),
            ["crates/va-core", "crates/va-cli"]
        );
        let krate = parse_crate_manifest(
            "[package]\nname = \"va-cli\"\ndescription = \"CLI\"\n\n[dependencies]\nva-core = { path = \"../va-core\" }\nserde = { workspace = true }\n",
        )
        .unwrap();
        assert_eq!(krate.name, "va-cli");
        // ADR-202: only path dependencies are edge candidates;
        // the workspace-inherited serde is not drawn.
        assert_eq!(krate.depends_on, ["va-core"]);
    }

    #[test]
    fn manifest_parser_never_draws_false_or_missed_edges() {
        // Registry dep sharing a workspace name: no edge.
        // Renamed path dep: edge under the real package name.
        // [dependencies.x] table form with path: edge; without
        // path: no edge.
        let krate = parse_crate_manifest(
            "[package]\nname = \"va-cli\"\ndescription = \"CLI\"\n\n[dependencies]\nva-core = \"1.0\"\ncore = { package = \"va-harness\", path = \"../va-harness\" }\n\n[dependencies.va-agent]\npath = \"../va-agent\"\n\n[dependencies.serde]\nversion = \"1.0\"\n",
        )
        .unwrap();
        assert_eq!(krate.depends_on, ["va-harness", "va-agent"]);
        // Duplicate/blank package fields fail closed.
        assert!(parse_crate_manifest(
            "[package]\nname = \"a\"\nname = \"b\"\ndescription = \"x\"\n"
        )
        .unwrap_err()
        .contains("duplicate"));
        assert!(
            parse_crate_manifest("[package]\nname = \" \"\ndescription = \"x\"\n")
                .unwrap_err()
                .contains("blank")
        );
    }

    #[test]
    fn workspace_reader_refuses_escaping_duplicate_and_colliding_members() {
        let root = std::env::temp_dir().join(format!("va-diagram-hostile-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(root.join("crates/a")).unwrap();
        std::fs::create_dir_all(root.join("crates/b")).unwrap();
        let member = |name: &str| format!("[package]\nname = \"{name}\"\ndescription = \"x\"\n");
        std::fs::write(root.join("crates/a/Cargo.toml"), member("same")).unwrap();
        std::fs::write(root.join("crates/b/Cargo.toml"), member("same")).unwrap();
        for (members, needle) in [
            ("[\"../outside\"]", "inside the workspace"),
            ("[\"/abs/path\"]", "inside the workspace"),
            ("[\"\\\\server\\share\"]", "inside the workspace"),
            ("[\"C:/abs/path\"]", "inside the workspace"),
            ("[\"..\\\\outside\"]", "inside the workspace"),
            ("[\"crates/*\"]", "inside the workspace"),
            ("[\"crates/a\", \"crates/a\"]", "listed twice"),
            ("[\"crates/a\", \"crates/b\"]", "more than once"),
        ] {
            std::fs::write(
                root.join("Cargo.toml"),
                format!("[workspace]\nmembers = {members}\n"),
            )
            .unwrap();
            let err = read_workspace_crates(&root).unwrap_err();
            assert!(err.contains(needle), "{members}: {err}");
        }
        let _ = std::fs::remove_dir_all(&root);
        // Direct render callers get the same collision guard.
        let dup = vec![
            CrateNode {
                name: "a".into(),
                description: "A".into(),
                depends_on: vec![],
            },
            CrateNode {
                name: "a".into(),
                description: "A2".into(),
                depends_on: vec![],
            },
        ];
        assert!(render_candidate_json(&dup).unwrap_err().contains("collide"));
    }
}
