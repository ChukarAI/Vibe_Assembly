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
    let members = parse_members(&text)
        .map_err(|e| format!("{}: {e}", workspace_manifest.display()))?
        .ok_or_else(|| {
            format!(
                "{}: no [workspace] members list found",
                workspace_manifest.display()
            )
        })?;
    // ADR-313: a member inheriting `workspace = true` states
    // its edge (or lack of one) in [workspace.dependencies];
    // resolve it there instead of silently dropping the edge.
    let workspace_deps = parse_workspace_dependencies(&text)
        .map_err(|e| format!("{}: {e}", workspace_manifest.display()))?;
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
        let (mut krate, inherited) = parse_crate_manifest_inner(&text)
            .map_err(|e| format!("{}: {e}", manifest.display()))?;
        for key in inherited {
            match workspace_deps.get(&key) {
                Some(Some(package)) => krate.depends_on.push(package.clone()),
                Some(None) => {}
                None => {
                    return Err(format!(
                        "{}: dependency {key:?} inherits from the workspace, but [workspace.dependencies] states no such dependency",
                        manifest.display()
                    ));
                }
            }
        }
        crates.push(krate);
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

/// Strip a trailing `#` comment that sits outside any string.
/// A `#` inside a quoted value is data, never a comment.
fn strip_comment(text: &str) -> &str {
    let bytes = text.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b'"' => {
                i += 1;
                while i < bytes.len() && bytes[i] != b'"' {
                    if bytes[i] == b'\\' {
                        i += 1;
                    }
                    i += 1;
                }
                i += 1;
            }
            b'\'' => {
                i += 1;
                while i < bytes.len() && bytes[i] != b'\'' {
                    i += 1;
                }
                i += 1;
            }
            b'#' => return text[..i].trim_end(),
            _ => i += 1,
        }
    }
    text
}

/// Parse one TOML string at the start of `text` (basic `"..."`
/// with escapes decoded, or literal `'...'`), returning the
/// value and the unparsed rest. Anything else fails closed:
/// the diagram states what the manifest states, never a
/// substring of it.
fn parse_string_prefix(text: &str, line_idx: usize) -> Result<(String, &str), String> {
    let err = |what: &str| format!("line {}: {what}", line_idx + 1);
    if let Some(rest) = text.strip_prefix('\'') {
        let end = rest
            .find('\'')
            .ok_or_else(|| err("unterminated literal string"))?;
        let value = &rest[..end];
        if value.chars().any(|c| c.is_control()) {
            return Err(err("string carries control characters"));
        }
        return Ok((value.to_string(), &rest[end + 1..]));
    }
    let Some(mut rest) = text.strip_prefix('"') else {
        return Err(err(&format!("expected a quoted string, got {text:?}")));
    };
    let mut value = String::new();
    loop {
        let mut chars = rest.char_indices();
        let Some((i, c)) = chars.next() else {
            return Err(err("unterminated string"));
        };
        match c {
            '"' => return Ok((value, &rest[i + 1..])),
            '\\' => {
                let esc = rest[i + 1..]
                    .chars()
                    .next()
                    .ok_or_else(|| err("unterminated escape"))?;
                let (decoded, width) = match esc {
                    '"' => ('"', 1),
                    '\\' => ('\\', 1),
                    'b' => ('\u{8}', 1),
                    'f' => ('\u{c}', 1),
                    'n' => ('\n', 1),
                    'r' => ('\r', 1),
                    't' => ('\t', 1),
                    'u' | 'U' => {
                        let digits = if esc == 'u' { 4 } else { 8 };
                        let hex = rest[i + 2..]
                            .get(..digits)
                            .filter(|h| h.chars().all(|h| h.is_ascii_hexdigit()))
                            .ok_or_else(|| err("malformed unicode escape"))?;
                        let code = u32::from_str_radix(hex, 16)
                            .ok()
                            .and_then(char::from_u32)
                            .ok_or_else(|| err("unicode escape is not a character"))?;
                        (code, 1 + digits)
                    }
                    _ => return Err(err("unknown string escape")),
                };
                value.push(decoded);
                rest = &rest[i + 1 + width..];
            }
            c if c.is_control() => return Err(err("string carries control characters")),
            c => {
                value.push(c);
                rest = &rest[i + c.len_utf8()..];
            }
        }
    }
}

/// Exactly one quoted string, with only a comment after it.
/// `"a" "b"` is two strings, never one name.
fn unquote(value: &str, line_idx: usize) -> Result<String, String> {
    let (parsed, rest) = parse_string_prefix(value.trim(), line_idx)?;
    let rest = rest.trim();
    if rest.is_empty() || rest.starts_with('#') {
        Ok(parsed)
    } else {
        Err(format!(
            "line {}: trailing {rest:?} after the quoted string",
            line_idx + 1
        ))
    }
}

/// A bare or quoted TOML key, exactly. `members_extra` is not
/// `members`, and `"path"` is the `path` key.
fn parse_key(raw: &str, line_idx: usize) -> Result<String, String> {
    let raw = raw.trim();
    if raw.starts_with(['"', '\'']) {
        return unquote(raw, line_idx);
    }
    if !raw.is_empty()
        && raw
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
    {
        return Ok(raw.to_string());
    }
    Err(format!("line {}: malformed key {raw:?}", line_idx + 1))
}

/// A dotted TOML key as its exact parts: `version.workspace`
/// is two keys, never one malformed name.
fn parse_key_path(raw: &str, line_idx: usize) -> Result<Vec<String>, String> {
    split_top_level(raw, '.')
        .into_iter()
        .map(|part| parse_key(part, line_idx))
        .collect()
}

/// Split on `sep` at bracket depth zero, outside strings.
fn split_top_level(text: &str, sep: char) -> Vec<&str> {
    let mut parts = Vec::new();
    let mut depth = 0i32;
    let mut start = 0;
    let bytes = text.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b'"' => {
                i += 1;
                while i < bytes.len() && bytes[i] != b'"' {
                    if bytes[i] == b'\\' {
                        i += 1;
                    }
                    i += 1;
                }
            }
            b'\'' => {
                i += 1;
                while i < bytes.len() && bytes[i] != b'\'' {
                    i += 1;
                }
            }
            b'[' | b'{' => depth += 1,
            b']' | b'}' => depth -= 1,
            b if b == sep as u8 && depth == 0 => {
                parts.push(&text[start..i]);
                start = i + 1;
            }
            _ => {}
        }
        i += 1;
    }
    parts.push(&text[start..]);
    parts
}

/// Canonical section name: dotted parts unquoted and joined,
/// trailing comment dropped. `[package] # identity` is the
/// package table; `[dependencies."va-core"]` names va-core.
fn canonical_section(trimmed: &str, line_idx: usize) -> Result<String, String> {
    let header = strip_comment(trimmed);
    let inner = header
        .strip_prefix('[')
        .and_then(|h| h.strip_suffix(']'))
        .ok_or_else(|| format!("line {}: malformed table header {trimmed:?}", line_idx + 1))?;
    // An array-of-tables header ([[bin]]) is a section the
    // diagram does not read; keep its bracket marker so it
    // can never alias a plain table name.
    let array_table = inner.starts_with('[');
    let inner = if array_table {
        inner
            .strip_prefix('[')
            .and_then(|h| h.strip_suffix(']'))
            .ok_or_else(|| format!("line {}: malformed table header {trimmed:?}", line_idx + 1))?
    } else {
        inner
    };
    let mut parts = Vec::new();
    for part in split_top_level(inner, '.') {
        parts.push(parse_key(part, line_idx)?);
    }
    if array_table {
        Ok(format!("[{}]", parts.join(".")))
    } else {
        Ok(parts.join("."))
    }
}

/// `[workspace] members = [ "crates/a", ... ]` (may span lines,
/// comments between entries are not entries). A second
/// `members` key refuses instead of first-wins.
fn parse_members(text: &str) -> Result<Option<Vec<String>>, String> {
    let mut in_workspace = false;
    let mut members: Option<Vec<String>> = None;
    let mut collecting: Option<(String, usize)> = None;
    for (idx, line) in text.lines().enumerate() {
        let trimmed = line.trim();
        if let Some((buf, start_idx)) = &mut collecting {
            buf.push('\n');
            buf.push_str(line);
            if let Some(parsed) = parse_string_array(buf, *start_idx) {
                members = Some(parsed?);
                collecting = None;
            }
            continue;
        }
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        if trimmed.starts_with('[') {
            in_workspace = canonical_section(trimmed, idx)? == "workspace";
            continue;
        }
        if !in_workspace {
            continue;
        }
        let Some((key, value)) = split_key_value(trimmed) else {
            continue;
        };
        if parse_key_path(key, idx)? != ["members"] {
            continue;
        }
        if members.is_some() {
            return Err(format!(
                "line {}: duplicate [workspace] members; state the member list once",
                idx + 1
            ));
        }
        let value = value.trim().to_string();
        match parse_string_array(&value, idx) {
            Some(parsed) => members = Some(parsed?),
            None => collecting = Some((value, idx)),
        }
    }
    if collecting.is_some() {
        return Err("[workspace] members array never closes".to_string());
    }
    Ok(members)
}

/// Split `key = value` on the first `=` outside strings.
fn split_key_value(text: &str) -> Option<(&str, &str)> {
    let bytes = text.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b'"' => {
                i += 1;
                while i < bytes.len() && bytes[i] != b'"' {
                    if bytes[i] == b'\\' {
                        i += 1;
                    }
                    i += 1;
                }
            }
            b'\'' => {
                i += 1;
                while i < bytes.len() && bytes[i] != b'\'' {
                    i += 1;
                }
            }
            b'=' => return Some((&text[..i], &text[i + 1..])),
            b'#' => return None,
            _ => {}
        }
        i += 1;
    }
    None
}

/// Parse a complete `[ "a", 'b', ]` string array. `None`
/// means the text ends before the closing bracket (a
/// multi-line array still being collected); a malformed entry
/// is an error, never a skipped member.
fn parse_string_array(text: &str, line_idx: usize) -> Option<Result<Vec<String>, String>> {
    let mut rest = text.trim_start();
    if !rest.starts_with('[') {
        return Some(Err(format!(
            "line {}: expected an array, got {text:?}",
            line_idx + 1
        )));
    }
    rest = &rest[1..];
    let mut out = Vec::new();
    loop {
        rest = rest.trim_start();
        if rest.starts_with('#') {
            let nl = rest.find('\n')?;
            rest = &rest[nl + 1..];
            continue;
        }
        if rest.is_empty() {
            return None;
        }
        if let Some(after) = rest.strip_prefix(']') {
            let after = after.trim();
            if after.is_empty() || after.starts_with('#') {
                return Some(Ok(out));
            }
            return Some(Err(format!(
                "line {}: trailing {after:?} after the array",
                line_idx + 1
            )));
        }
        match parse_string_prefix(rest, line_idx) {
            Ok((value, after)) => {
                out.push(value);
                rest = after.trim_start();
                if let Some(after_comma) = rest.strip_prefix(',') {
                    rest = after_comma;
                } else if !rest.starts_with(']') && !rest.starts_with('#') {
                    if rest.is_empty() {
                        return None;
                    }
                    return Some(Err(format!(
                        "line {}: expected ',' or ']' in the array, got {rest:?}",
                        line_idx + 1
                    )));
                }
            }
            Err(e) => {
                if e.contains("unterminated") && !text.contains(']') {
                    return None;
                }
                return Some(Err(e));
            }
        }
    }
}

/// Fields of one inline table `{ path = "...", ... }`, keys
/// exact and stated once. `None` when the value is not a
/// table at all (a plain version string states no edge).
/// Substring lookalikes (`mypath`, a `path = "..."` spelling
/// inside another string) are not fields.
fn inline_fields(value: &str, line_idx: usize) -> Result<Option<Vec<(String, String)>>, String> {
    let value = strip_comment(value.trim());
    if !value.starts_with('{') {
        return Ok(None);
    }
    let inner = value
        .strip_prefix('{')
        .and_then(|v| v.strip_suffix('}'))
        .ok_or_else(|| format!("line {}: malformed inline table {value:?}", line_idx + 1))?;
    let mut fields: Vec<(String, String)> = Vec::new();
    if inner.trim().is_empty() {
        return Ok(Some(fields));
    }
    for part in split_top_level(inner, ',') {
        let part = part.trim();
        if part.is_empty() {
            return Err(format!(
                "line {}: empty field in inline table {value:?}",
                line_idx + 1
            ));
        }
        let Some((key, field_value)) = split_key_value(part) else {
            return Err(format!(
                "line {}: expected key = value in inline table, got {part:?}",
                line_idx + 1
            ));
        };
        let key = parse_key(key, line_idx)?;
        if fields.iter().any(|(k, _)| *k == key) {
            return Err(format!(
                "line {}: duplicate inline-table field {key:?}",
                line_idx + 1
            ));
        }
        fields.push((key, field_value.trim().to_string()));
    }
    Ok(Some(fields))
}

fn field_string(
    fields: &[(String, String)],
    field: &str,
    line_idx: usize,
) -> Result<Option<String>, String> {
    match fields.iter().find(|(k, _)| k == field) {
        Some((_, value)) => Ok(Some(unquote(value, line_idx)?)),
        None => Ok(None),
    }
}

fn field_bool(
    fields: &[(String, String)],
    field: &str,
    line_idx: usize,
) -> Result<Option<bool>, String> {
    match fields.iter().find(|(k, _)| k == field) {
        Some((_, value)) if value.trim() == "true" => Ok(Some(true)),
        Some((_, value)) if value.trim() == "false" => Ok(Some(false)),
        Some((_, value)) => Err(format!(
            "line {}: {field} must be true or false, got {value:?}",
            line_idx + 1
        )),
        None => Ok(None),
    }
}

/// What one dependency statement states: a path edge under a
/// package name, a workspace inheritance to resolve at the
/// root, or no edge. A path dependency in a table the diagram
/// cannot represent (dev/build/target/patch) refuses named
/// instead of silently vanishing from the published graph.
enum DepStatement {
    Edge(String),
    Inherited(String),
    None,
}

fn dep_statement(
    key: &str,
    fields: &[(String, String)],
    unsupported: Option<&str>,
    line_idx: usize,
) -> Result<DepStatement, String> {
    let path = field_string(fields, "path", line_idx)?;
    let package = field_string(fields, "package", line_idx)?;
    let workspace = field_bool(fields, "workspace", line_idx)?.unwrap_or(false);
    if workspace {
        if path.is_some() || package.is_some() {
            return Err(format!(
                "line {}: dependency {key:?} states workspace inheritance beside path/package; state one source",
                line_idx + 1
            ));
        }
        return Ok(DepStatement::Inherited(key.to_string()));
    }
    let Some(_path) = path else {
        return Ok(DepStatement::None);
    };
    if let Some(table) = unsupported {
        return Err(format!(
            "line {}: path dependency {key:?} in [{table}] cannot be drawn as a workspace edge; the diagram refuses rather than omit it",
            line_idx + 1
        ));
    }
    Ok(DepStatement::Edge(
        package.unwrap_or_else(|| key.to_string()),
    ))
}

/// The dependency table a section states, if any: the dep key
/// for the `[dependencies.<name>]` form, and whether the
/// diagram can represent its path edges.
fn dep_table_section(section: &str) -> Option<(String, Option<String>)> {
    if let Some(dep) = section.strip_prefix("dependencies.") {
        return Some((dep.to_string(), None));
    }
    for prefix in ["dev-dependencies.", "build-dependencies."] {
        if let Some(dep) = section.strip_prefix(prefix) {
            return Some((dep.to_string(), Some(section.to_string())));
        }
    }
    if section.starts_with("target.") {
        if let Some(pos) = section.find(".dependencies.") {
            return Some((
                section[pos + ".dependencies.".len()..].to_string(),
                Some(section.to_string()),
            ));
        }
    }
    for prefix in ["patch.", "replace."] {
        if let Some(rest) = section.strip_prefix(prefix) {
            if let Some((_, dep)) = rest.rsplit_once('.') {
                return Some((dep.to_string(), Some(section.to_string())));
            }
        }
    }
    None
}

/// Whether an inline-dependency section's path edges are
/// unrepresentable, naming the table.
fn unsupported_dep_section(section: &str) -> Option<String> {
    if matches!(section, "dev-dependencies" | "build-dependencies")
        || (section.starts_with("target.") && section.ends_with(".dependencies"))
        || (section.starts_with("patch.") && section.matches('.').count() == 1)
        || section == "replace"
    {
        Some(section.to_string())
    } else {
        None
    }
}

struct DepTable {
    key: String,
    unsupported: Option<String>,
    fields: Vec<(String, String)>,
}

fn flush_dep_table(
    dep_table: &mut Option<DepTable>,
    depends_on: &mut Vec<String>,
    inherited: &mut Vec<String>,
    line_idx: usize,
) -> Result<(), String> {
    if let Some(table) = dep_table.take() {
        match dep_statement(
            &table.key,
            &table.fields,
            table.unsupported.as_deref(),
            line_idx,
        )? {
            DepStatement::Edge(dep) => depends_on.push(dep),
            DepStatement::Inherited(key) => inherited.push(key),
            DepStatement::None => {}
        }
    }
    Ok(())
}

/// `[workspace.dependencies]` as stated at the root: each key
/// maps to the package name its path edge draws, or `None`
/// when it states no path. Duplicate keys refuse.
fn parse_workspace_dependencies(text: &str) -> Result<BTreeMap<String, Option<String>>, String> {
    let mut section = String::new();
    let mut deps: BTreeMap<String, Option<String>> = BTreeMap::new();
    let mut dep_table: Option<DepTable> = None;
    let mut dotted: Option<(String, Vec<(String, String)>)> = None;
    let record = |key: String,
                  statement: DepStatement,
                  idx: usize,
                  deps: &mut BTreeMap<String, Option<String>>|
     -> Result<(), String> {
        let value = match statement {
            DepStatement::Edge(package) => Some(package),
            DepStatement::None => None,
            DepStatement::Inherited(_) => {
                return Err(format!(
                    "line {}: [workspace.dependencies] {key:?} cannot itself inherit from the workspace",
                    idx + 1
                ));
            }
        };
        if deps.insert(key.clone(), value).is_some() {
            return Err(format!(
                "line {}: duplicate [workspace.dependencies] {key:?}",
                idx + 1
            ));
        }
        Ok(())
    };
    for (idx, line) in text.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        if trimmed.starts_with('[') {
            if let Some(table) = dep_table.take() {
                let statement = dep_statement(&table.key, &table.fields, None, idx)?;
                record(table.key.clone(), statement, idx, &mut deps)?;
            }
            if let Some((k, fields)) = dotted.take() {
                let statement = dep_statement(&k, &fields, None, idx)?;
                record(k, statement, idx, &mut deps)?;
            }
            section = canonical_section(trimmed, idx)?;
            if let Some(dep) = section.strip_prefix("workspace.dependencies.") {
                dep_table = Some(DepTable {
                    key: dep.to_string(),
                    unsupported: None,
                    fields: Vec::new(),
                });
            }
            continue;
        }
        let Some((key, value)) = split_key_value(trimmed) else {
            continue;
        };
        if let Some(table) = &mut dep_table {
            let key = parse_key(key, idx)?;
            if table.fields.iter().any(|(k, _)| *k == key) {
                return Err(format!(
                    "line {}: duplicate dependency field {key:?}",
                    idx + 1
                ));
            }
            table
                .fields
                .push((key, strip_comment(value.trim()).to_string()));
            continue;
        }
        if section != "workspace.dependencies" {
            continue;
        }
        let key = parse_key(key, idx)?;
        let statement = match inline_fields(value, idx)? {
            Some(fields) => dep_statement(&key, &fields, None, idx)?,
            None => DepStatement::None,
        };
        record(key, statement, idx, &mut deps)?;
    }
    if let Some(table) = dep_table.take() {
        let statement = dep_statement(&table.key, &table.fields, None, 0)?;
        record(table.key.clone(), statement, 0, &mut deps)?;
    }
    if let Some((k, fields)) = dotted.take() {
        let statement = dep_statement(&k, &fields, None, 0)?;
        record(k, statement, 0, &mut deps)?;
    }
    Ok(deps)
}

fn valid_crate_name(name: &str) -> bool {
    !name.is_empty()
        && name
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
}

type DottedDep = (String, Option<String>, Vec<(String, String)>);

/// Group one dotted dependency field (`va-core.path = "..."`)
/// with its dep key; a new dep key flushes the previous group
/// through the same statement boundary as every other form.
fn push_dotted(
    dotted: &mut Option<DottedDep>,
    key_path: Vec<String>,
    unsupported: Option<String>,
    value: &str,
    line_idx: usize,
) -> Result<Option<DottedDep>, String> {
    let dep = key_path[0].clone();
    let field = key_path[1..].join(".");
    let entry = (field, strip_comment(value.trim()).to_string());
    match dotted {
        Some((k, _, fields)) if *k == dep => {
            if fields.iter().any(|(f, _)| *f == entry.0) {
                return Err(format!(
                    "line {}: duplicate dependency field {:?}",
                    line_idx + 1,
                    entry.0
                ));
            }
            fields.push(entry);
            Ok(None)
        }
        slot => Ok(slot.replace((dep, unsupported, vec![entry]))),
    }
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
/// ADR-313: keys, fields, and strings read exactly as written
/// (no substring lookalikes, no comment text, no second string
/// glued to the first), duplicate dependency fields refuse,
/// unrepresentable path dependencies refuse named, and
/// `workspace = true` inheritances return for root resolution.
fn parse_crate_manifest_inner(text: &str) -> Result<(CrateNode, Vec<String>), String> {
    let mut section = String::new();
    let mut name: Option<String> = None;
    let mut description: Option<String> = None;
    let mut depends_on: Vec<String> = Vec::new();
    let mut inherited: Vec<String> = Vec::new();
    let mut dep_table: Option<DepTable> = None;
    // Dotted dependency fields grouped by dep key, with the
    // unrepresentable-table label when the section states one.
    let mut dotted: Option<DottedDep> = None;
    for (idx, line) in text.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        if trimmed.starts_with('[') {
            flush_dep_table(&mut dep_table, &mut depends_on, &mut inherited, idx)?;
            if let Some((k, unsupported, fields)) = dotted.take() {
                match dep_statement(&k, &fields, unsupported.as_deref(), idx)? {
                    DepStatement::Edge(dep) => depends_on.push(dep),
                    DepStatement::Inherited(key) => inherited.push(key),
                    DepStatement::None => {}
                }
            }
            section = canonical_section(trimmed, idx)?;
            if let Some((dep, unsupported)) = dep_table_section(&section) {
                dep_table = Some(DepTable {
                    key: dep,
                    unsupported,
                    fields: Vec::new(),
                });
            }
            continue;
        }
        let Some((key, value)) = split_key_value(trimmed) else {
            return Err(format!("line {}: expected key = value", idx + 1));
        };
        let value = value.trim();
        if let Some(table) = &mut dep_table {
            let key = parse_key_path(key, idx)?.join(".");
            if table.fields.iter().any(|(k, _)| *k == key) {
                return Err(format!(
                    "line {}: duplicate dependency field {key:?} for {:?}",
                    idx + 1,
                    table.key
                ));
            }
            table.fields.push((key, strip_comment(value).to_string()));
            continue;
        }
        match section.as_str() {
            "package" => {
                let key_path = parse_key_path(key, idx)?;
                if key_path.len() != 1 {
                    // `version.workspace = true` and kin state
                    // inherited fields, never identity; a dotted
                    // name/description is not the field itself.
                    if matches!(key_path[0].as_str(), "name" | "description") {
                        return Err(format!(
                            "line {}: [package] {} must be stated as one string",
                            idx + 1,
                            key_path[0]
                        ));
                    }
                    continue;
                }
                let key = key_path.into_iter().next().unwrap();
                if key != "name" && key != "description" {
                    continue;
                }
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
            "dependencies" => {
                let key_path = parse_key_path(key, idx)?;
                if key_path.len() > 1 {
                    if let Some((k, unsupported, fields)) =
                        push_dotted(&mut dotted, key_path, None, value, idx)?
                    {
                        match dep_statement(&k, &fields, unsupported.as_deref(), idx)? {
                            DepStatement::Edge(dep) => depends_on.push(dep),
                            DepStatement::Inherited(key) => inherited.push(key),
                            DepStatement::None => {}
                        }
                    }
                    continue;
                }
                if let Some((k, unsupported, fields)) = dotted.take() {
                    match dep_statement(&k, &fields, unsupported.as_deref(), idx)? {
                        DepStatement::Edge(dep) => depends_on.push(dep),
                        DepStatement::Inherited(key) => inherited.push(key),
                        DepStatement::None => {}
                    }
                }
                let key = key_path.into_iter().next().unwrap();
                if let Some(fields) = inline_fields(value, idx)? {
                    match dep_statement(&key, &fields, None, idx)? {
                        DepStatement::Edge(dep) => depends_on.push(dep),
                        DepStatement::Inherited(k) => inherited.push(k),
                        DepStatement::None => {}
                    }
                }
            }
            _ => {
                if let Some(table) = unsupported_dep_section(&section) {
                    let key_path = parse_key_path(key, idx)?;
                    if key_path.len() > 1 {
                        if let Some((k, unsupported, fields)) =
                            push_dotted(&mut dotted, key_path, Some(table), value, idx)?
                        {
                            let _ = dep_statement(&k, &fields, unsupported.as_deref(), idx)?;
                        }
                        continue;
                    }
                    let key = key_path.into_iter().next().unwrap();
                    if let Some(fields) = inline_fields(value, idx)? {
                        let _ = dep_statement(&key, &fields, Some(&table), idx)?;
                    }
                }
            }
        }
    }
    flush_dep_table(&mut dep_table, &mut depends_on, &mut inherited, 0)?;
    if let Some((k, unsupported, fields)) = dotted.take() {
        match dep_statement(&k, &fields, unsupported.as_deref(), 0)? {
            DepStatement::Edge(dep) => depends_on.push(dep),
            DepStatement::Inherited(key) => inherited.push(key),
            DepStatement::None => {}
        }
    }
    let name = name.ok_or("missing [package] name")?;
    if !valid_crate_name(&name) {
        return Err(format!(
            "[package] name {name:?} is not a plain crate name; diagram component ids would not state it"
        ));
    }
    let description = description.ok_or("missing [package] description")?;
    if description.chars().any(|c| c.is_control()) {
        return Err("[package] description carries control characters".to_string());
    }
    Ok((
        CrateNode {
            name,
            description,
            depends_on,
        },
        inherited,
    ))
}

#[cfg(test)]
fn parse_crate_manifest(text: &str) -> Result<CrateNode, String> {
    Ok(parse_crate_manifest_inner(text)?.0)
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
        if !valid_crate_name(&krate.name) || seen.contains(&krate.name.as_str()) {
            return Err(format!(
                "duplicate or blank crate name {:?}; diagram component ids would collide",
                krate.name
            ));
        }
        seen.push(&krate.name);
        if krate.description.trim().is_empty() || krate.description.chars().any(|c| c.is_control())
        {
            return Err(format!(
                "crate {:?} states a blank or control-carrying description",
                krate.name
            ));
        }
        let mut seen_deps: Vec<&str> = Vec::new();
        for dep in &krate.depends_on {
            if seen_deps.contains(&dep.as_str()) {
                return Err(format!(
                    "crate {:?} states duplicate dependency {dep:?}; connection ids would collide",
                    krate.name
                ));
            }
            seen_deps.push(dep);
        }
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
    let mut connection_ids: Vec<String> = Vec::new();
    for krate in &ordered {
        for dep in &krate.depends_on {
            // `a-b -> c` and `a -> b-c` both state `a-b-c`:
            // one id naming two edges publishes a false graph.
            let id = format!("{}-{}", krate.name, dep);
            if connection_ids.contains(&id) {
                return Err(format!(
                    "connection id {id:?} would collide between two edges; diagram connection ids must name one edge"
                ));
            }
            connection_ids.push(id);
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
            parse_members(ws).unwrap().unwrap(),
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
            ("[\"\\\\\\\\server\\\\share\"]", "inside the workspace"),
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

    #[test]
    fn manifest_reinterpretation_never_draws_a_false_diagram() {
        // A `members_extra` key or a quoted string inside a
        // comment is not a workspace member; a second `members`
        // key is ambiguous, never first-wins.
        assert_eq!(
            parse_members(
                "[workspace]\nmembers_extra = [\"crates/ghost\"]\nmembers = [\"crates/a\"] # \"crates/ghost\"\n"
            )
            .unwrap()
            .unwrap(),
            ["crates/a"]
        );
        assert!(
            parse_members("[workspace]\nmembers = [\"crates/a\"]\nmembers = [\"crates/b\"]\n")
                .is_err()
        );
        // Substring lookalikes are not fields: `mypath` and a
        // `path = "..."` spelling inside another string value
        // never turn a registry dependency into a path edge, and
        // `xpackage` never renames one.
        let krate = parse_crate_manifest(
            "[package] # identity\nname = \"va-cli\" # the cli\ndescription = \"say \\\"hi\\\"\"\n\n[dependencies]\nva-core = { version = \"1\", mypath = \"../va-core\" }\nva-harness = { version = \"1\", features = [\"path = \\\"../va-harness\\\"\"] }\ncore = { xpackage = \"va-agent\", path = \"../core\" }\n",
        )
        .unwrap();
        assert_eq!(krate.description, "say \"hi\"");
        assert_eq!(krate.depends_on, ["core"]);
        // Dotted keys read as written: inherited package fields
        // are not identity, and a dotted path dependency is an
        // edge exactly like the inline and table forms.
        let dotted = parse_crate_manifest(
            "[package]\nname = \"a\"\nversion.workspace = true\ndescription = \"x\"\n[dependencies]\nva-core.path = \"../va-core\"\nva-agent.workspace = true\n[[bin]]\nname = \"tool\"\npath = \"src/main.rs\"\n",
        )
        .unwrap();
        assert_eq!(dotted.depends_on, ["va-core"]);
        // Two quoted strings are not one name; duplicate fields
        // in a dependency table are not last-wins; a path
        // dependency the diagram cannot represent (dev/build/
        // target/patch) refuses instead of silently vanishing.
        for manifest in [
            "[package]\nname = \"a\" \"b\"\ndescription = \"x\"\n",
            "[package]\nname = \"a\"\ndescription = \"x\"\n[dependencies.va-core]\npath = \"../a\"\npath = \"../b\"\n",
            "[package]\nname = \"a\"\ndescription = \"x\"\n[dependencies.va-core]\npackage = \"va-core\"\npackage = \"va-agent\"\npath = \"../a\"\n",
            "[package]\nname = \"a\"\ndescription = \"x\"\n[dev-dependencies]\nva-core = { path = \"../va-core\" }\n",
            "[package]\nname = \"a\"\ndescription = \"x\"\n[target.'cfg(unix)'.dependencies]\nva-core = { path = \"../va-core\" }\n",
            "[package]\nname = \"a\"\ndescription = \"x\"\n[patch.crates-io]\nva-core = { path = \"../va-core\" }\n",
            "[package]\nname = \"a\"\ndescription = \"x\"\n[dev-dependencies]\nva-core.path = \"../va-core\"\n",
        ] {
            assert!(parse_crate_manifest(manifest).is_err(), "{manifest}");
        }
        // Direct render callers: a duplicated edge and two
        // edges whose connection ids collide (`a-b -> c` and
        // `a -> b-c` both state `a-b-c`) refuse, never publish
        // duplicate connection ids.
        let node = |name: &str, deps: &[&str]| CrateNode {
            name: name.into(),
            description: "x".into(),
            depends_on: deps.iter().map(|d| d.to_string()).collect(),
        };
        assert!(
            render_candidate_json(&[node("a", &["b", "b"]), node("b", &[])])
                .unwrap_err()
                .contains("duplicate")
        );
        assert!(render_candidate_json(&[
            node("a-b", &["c"]),
            node("a", &["b-c"]),
            node("b-c", &[]),
            node("c", &[]),
        ])
        .unwrap_err()
        .contains("collide"));
        // A workspace-inherited path dependency draws its edge;
        // inheriting a key the root never states refuses.
        let root = std::env::temp_dir().join(format!("va-diagram-inherit-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(root.join("crates/a")).unwrap();
        std::fs::create_dir_all(root.join("crates/b")).unwrap();
        std::fs::write(
            root.join("crates/a/Cargo.toml"),
            "[package]\nname = \"a\"\ndescription = \"x\"\n[dependencies]\nb = { workspace = true }\nserde = { workspace = true }\n",
        )
        .unwrap();
        std::fs::write(
            root.join("crates/b/Cargo.toml"),
            "[package]\nname = \"b\"\ndescription = \"x\"\n",
        )
        .unwrap();
        std::fs::write(
            root.join("Cargo.toml"),
            "[workspace]\nmembers = [\"crates/a\", \"crates/b\"]\n[workspace.dependencies]\nb = { path = \"crates/b\" }\nserde = \"1\"\n",
        )
        .unwrap();
        let crates = read_workspace_crates(&root).unwrap();
        assert_eq!(crates[0].depends_on, ["b"]);
        std::fs::write(
            root.join("Cargo.toml"),
            "[workspace]\nmembers = [\"crates/a\", \"crates/b\"]\n[workspace.dependencies]\nserde = \"1\"\n",
        )
        .unwrap();
        assert!(read_workspace_crates(&root)
            .unwrap_err()
            .contains("inherits"));
        let _ = std::fs::remove_dir_all(&root);
    }
}
