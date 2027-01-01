//! Semantics guard: documented claims vs behaviour for the top
//! agent surfaces. ADR-186 derived the README name lists from code
//! in one direction (code -> README presence). This guard closes
//! the other direction and the values: the `next_action`
//! vocabulary of every surface (run, doctor, up, runs list, plan)
//! is extracted from the function that produces it and must match
//! the README table and the MCP tool descriptions exactly, in both
//! directions, so a renamed or invented value fails here instead
//! of making a caller guess. The MCP `[workspace]` summary marker
//! must agree with the workspace guard that enforces it, the
//! doctor tool description must name the checks doctor runs, and
//! the README must not name an MCP tool the catalog does not have.
//! ADR-191 extends the guard to argument semantics: every catalog
//! argument's machine-readable minimum/maximum/default, its prose
//! description, the producer code that enforces/defaults it, and
//! the README's range/default claims must all agree.

use std::collections::BTreeSet;
use std::path::PathBuf;

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
}

fn read(rel: &str) -> String {
    let path = repo_root().join(rel);
    std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()))
}

/// Slice from `marker` to the next top-level `fn` after it, so a
/// producer function's own literals are read, not its neighbours'.
fn fn_slice<'a>(src: &'a str, marker: &str) -> &'a str {
    let start = src
        .find(marker)
        .unwrap_or_else(|| panic!("source must contain {marker}"));
    let rest = &src[start + marker.len()..];
    let mut end = rest.len();
    for needle in ["\npub fn ", "\nfn ", "\nimpl ", "\n#["] {
        if let Some(pos) = rest.find(needle) {
            end = end.min(pos);
        }
    }
    &rest[..end]
}

fn is_snake(value: &str) -> bool {
    !value.is_empty()
        && value
            .chars()
            .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_')
}

/// Every string literal in `slice` matching `prefix"value"suffix`
/// with a snake_case value: how each producer spells its
/// vocabulary in code.
fn vocab(slice: &str, prefix: &str, suffix: &str) -> BTreeSet<String> {
    let mut out = BTreeSet::new();
    let mut rest = slice;
    while let Some(pos) = rest.find(prefix) {
        rest = &rest[pos + prefix.len()..];
        let Some(close) = rest.find('"') else { break };
        let value = &rest[..close];
        if is_snake(value) && rest[close + 1..].starts_with(suffix) {
            out.insert(value.to_string());
        }
        rest = &rest[close + 1..];
    }
    out
}

fn run_vocab() -> BTreeSet<String> {
    let engine = read("crates/va-harness/src/engine.rs");
    // Anchor inside `impl NextAction`: other enums in this file
    // have their own `as_str` vocabularies (stop reasons).
    let impl_start = engine.find("impl NextAction {").expect("NextAction impl");
    vocab(
        fn_slice(&engine[impl_start..], "pub fn as_str(&self)"),
        "=> \"",
        "",
    )
}

fn doctor_vocab() -> BTreeSet<String> {
    let commands = read("crates/va-agent/src/commands.rs");
    vocab(
        fn_slice(&commands, "pub fn doctor_next_action("),
        "\"",
        ".to_string()",
    )
}

fn human_doctor_vocab() -> BTreeSet<String> {
    // ADR-544: the human doctor producer was outside the
    // guard, so its start_router value shipped undocumented.
    let commands = read("crates/va-agent/src/commands.rs");
    vocab(
        fn_slice(&commands, "pub fn human_doctor_report("),
        "\"",
        ".to_string()",
    )
}

fn up_vocab() -> BTreeSet<String> {
    let commands = read("crates/va-agent/src/commands.rs");
    vocab(fn_slice(&commands, "pub fn up_next_action("), "\"", ",")
}

fn runs_list_vocab() -> BTreeSet<String> {
    let commands = read("crates/va-agent/src/commands.rs");
    vocab(
        fn_slice(&commands, "pub fn runs_list_next_action("),
        "\"",
        ",",
    )
}

fn plan_vocab() -> BTreeSet<String> {
    let plan = read("crates/va-harness/src/agent_plan.rs");
    vocab(
        fn_slice(&plan, "pub fn derive_plan_next_action("),
        "\"",
        ",",
    )
}

fn init_vocab() -> BTreeSet<String> {
    let commands = read("crates/va-agent/src/commands.rs");
    vocab(
        fn_slice(&commands, "pub fn run_init("),
        "\"next_action\": \"",
        "",
    )
}

fn surfaces() -> Vec<(&'static str, BTreeSet<String>)> {
    vec![
        ("run", run_vocab()),
        ("doctor", doctor_vocab()),
        ("human doctor", human_doctor_vocab()),
        ("up", up_vocab()),
        ("runs list", runs_list_vocab()),
        ("plan", plan_vocab()),
        ("init", init_vocab()),
    ]
}

/// Backtick-quoted snake_case tokens in a README fragment.
fn backtick_tokens(fragment: &str) -> BTreeSet<String> {
    let mut out = BTreeSet::new();
    let mut rest = fragment;
    while let Some(open) = rest.find('`') {
        rest = &rest[open + 1..];
        let Some(close) = rest.find('`') else { break };
        let token = &rest[..close];
        if is_snake(token) {
            out.insert(token.to_string());
        }
        rest = &rest[close + 1..];
    }
    out
}

#[test]
fn readme_next_action_table_matches_the_producers() {
    let readme = read("README.md");
    let section = readme
        .split("**`next_action` vocabulary.**")
        .nth(1)
        .expect("README has a next_action vocabulary section");
    let section = section.split("\n\nEvery failure").next().unwrap();
    // Row label keyword -> surface name, in table order.
    let rows: Vec<(&str, &str)> = vec![
        ("run result", "run"),
        ("`doctor`", "doctor"),
        ("human `doctor --json`", "human doctor"),
        ("`up`", "up"),
        ("`runs` list", "runs list"),
        ("plan create", "plan"),
        ("`init --json`", "init"),
    ];
    for (label, surface) in rows {
        let row = section
            .lines()
            .find(|line| line.starts_with("| ") && line.contains(label))
            .unwrap_or_else(|| panic!("README vocabulary table needs a {label} row"));
        let values_cell = row.rsplit('|').nth(1).unwrap_or("");
        let documented = backtick_tokens(values_cell);
        let produced = surfaces()
            .into_iter()
            .find(|(name, _)| *name == surface)
            .unwrap()
            .1;
        assert!(
            produced.len() >= 2,
            "{surface} extraction found only {produced:?}; the guard itself is broken"
        );
        assert_eq!(
            documented, produced,
            "README {surface} next_action row must list exactly the values the code produces"
        );
    }
}

/// The full catalog description of one MCP tool, as served by
/// `vibe_assembly_tool_detail`.
fn tool_description(mcp: &str, tool: &str) -> String {
    let marker = format!("\"name\": \"{tool}\"");
    let start = mcp
        .find(&marker)
        .unwrap_or_else(|| panic!("catalog must declare {tool}"));
    let rest = &mcp[start..];
    let desc = rest
        .find("\"description\": \"")
        .unwrap_or_else(|| panic!("{tool} must carry a description"));
    let rest = &rest[desc + "\"description\": \"".len()..];
    // The description is one Rust string literal: scan honouring
    // backslash escapes so an escaped quote cannot end it early.
    let mut out = String::new();
    let mut chars = rest.chars();
    while let Some(c) = chars.next() {
        match c {
            '\\' => {
                if let Some(next) = chars.next() {
                    out.push(next);
                }
            }
            '"' => break,
            other => out.push(other),
        }
    }
    out
}

#[test]
fn mcp_descriptions_name_the_next_action_values_they_return() {
    let mcp = read("crates/va-agent/src/mcp.rs");
    let cases: Vec<(&str, Vec<BTreeSet<String>>)> = vec![
        ("vibe_assembly_run_task", vec![run_vocab()]),
        ("vibe_assembly_agent_doctor", vec![doctor_vocab()]),
        ("vibe_assembly_plan", vec![plan_vocab()]),
        (
            "vibe_assembly_agent_runs",
            vec![run_vocab(), runs_list_vocab()],
        ),
    ];
    for (tool, vocabs) in cases {
        let description = tool_description(&mcp, tool);
        for vocab in vocabs {
            assert!(vocab.len() >= 3, "vocab extraction broke: {vocab:?}");
            for value in &vocab {
                assert!(
                    description.contains(value.as_str()),
                    "{tool} description must name its next_action value {value}"
                );
            }
        }
    }
}

fn doctor_check_names() -> BTreeSet<String> {
    let doctor = read("crates/va-agent/src/doctor.rs");
    let mut names = BTreeSet::new();
    let mut rest = doctor.as_str();
    loop {
        let mut next: Option<usize> = None;
        for ctor in [
            "DoctorCheck::pass(",
            "DoctorCheck::warn(",
            "DoctorCheck::fail(",
        ] {
            if let Some(pos) = rest.find(ctor) {
                next = Some(match next {
                    None => pos,
                    Some(prev) => prev.min(pos),
                });
            }
        }
        let Some(pos) = next else { break };
        rest = &rest[pos..];
        let Some(open) = rest.find('"') else { break };
        let after = &rest[open + 1..];
        let Some(close) = after.find('"') else { break };
        names.insert(after[..close].to_string());
        rest = &after[close..];
    }
    names
}

#[test]
fn doctor_surfaces_name_exactly_the_checks_doctor_runs() {
    let checks = doctor_check_names();
    assert!(
        checks.len() >= 11,
        "doctor extraction found only {checks:?}; the guard itself is broken"
    );
    // MCP: the tool description an agent reads before calling.
    let mcp = read("crates/va-agent/src/mcp.rs");
    let description = tool_description(&mcp, "vibe_assembly_agent_doctor");
    for check in &checks {
        assert!(
            description.contains(check.as_str()),
            "doctor tool description must name the {check} check by its exact name"
        );
    }
    // README: exact set, both directions. `name` and `ready` are
    // the only non-check backtick tokens the paragraph may carry.
    let readme = read("README.md");
    let paragraph = readme
        .split("**Doctor.**")
        .nth(1)
        .expect("README has a Doctor paragraph");
    let paragraph = paragraph.split("\n\n").next().unwrap();
    let mut documented = backtick_tokens(paragraph);
    documented.remove("name");
    documented.remove("ready");
    assert_eq!(
        documented, checks,
        "README Doctor paragraph must name exactly the checks doctor runs"
    );
    // Exit semantics: a failed --probe proof exits non-zero too,
    // not only a failed check.
    let exit_claim = paragraph
        .split("Exit 0 unless")
        .nth(1)
        .expect("README Doctor paragraph states the exit rule");
    assert!(
        exit_claim.contains("--probe"),
        "README doctor exit rule must cover a failed --probe proof: {exit_claim}"
    );
}

#[test]
fn readme_names_no_mcp_tool_the_catalog_lacks() {
    let mcp = read("crates/va-agent/src/mcp.rs");
    let mut catalog = BTreeSet::new();
    let mut rest = mcp.as_str();
    while let Some(pos) = rest.find("\"name\": \"vibe_assembly_") {
        rest = &rest[pos + "\"name\": \"".len()..];
        let close = rest.find('"').unwrap();
        catalog.insert(rest[..close].to_string());
        rest = &rest[close..];
    }
    assert!(
        catalog.len() >= 26,
        "catalog extraction found only {}; the guard itself is broken",
        catalog.len()
    );
    let readme = read("README.md");
    let mut rest = readme.as_str();
    while let Some(pos) = rest.find("vibe_assembly_") {
        rest = &rest[pos..];
        let end = rest
            .find(|c: char| !(c.is_ascii_lowercase() || c == '_'))
            .unwrap_or(rest.len());
        let token = &rest[..end];
        assert!(
            catalog.contains(token),
            "README names {token}, which the MCP catalog does not declare"
        );
        rest = &rest[end..];
    }
}

/// Tool names quoted in one match arm segment of the workspace
/// guard, e.g. the unconditional `=> true` arm.
fn arm_tools(segment: &str) -> BTreeSet<String> {
    let mut out = BTreeSet::new();
    let mut rest = segment;
    while let Some(pos) = rest.find("\"vibe_assembly_") {
        rest = &rest[pos + 1..];
        let close = rest.find('"').unwrap();
        out.insert(rest[..close].to_string());
        rest = &rest[close..];
    }
    out
}

#[test]
fn workspace_marker_agrees_with_the_workspace_guard() {
    let mcp = read("crates/va-agent/src/mcp.rs");
    // The initialize instructions define the marker semantics; if
    // that sentence changes, this guard must be re-derived.
    assert!(
        mcp.contains("Tools whose summary ends in [workspace]"),
        "initialize instructions must define the [workspace] marker"
    );
    let guard = fn_slice(&mcp, "fn mcp_tool_requires_workspace(");
    let unbound_segment = guard.split("=> false").next().unwrap();
    let unbound = arm_tools(unbound_segment);
    let bound_segment = guard
        .rsplit("=> true")
        .nth(1)
        .expect("guard has an unconditional bound arm");
    let bound_segment = bound_segment.rsplit("local_offer").next().unwrap();
    let bound = arm_tools(bound_segment);
    assert!(
        bound.len() >= 15 && unbound.len() >= 5,
        "guard extraction broke: bound {bound:?} unbound {unbound:?}"
    );

    // Summaries: `"tool" => "summary",` or `"tool" => { "summary" }`.
    let summaries = fn_slice(&mcp, "fn tool_summary(");
    let summary_of = |tool: &str| -> String {
        let marker = format!("\"{tool}\" =>");
        let start = summaries
            .find(&marker)
            .unwrap_or_else(|| panic!("{tool} needs an explicit tool_summary arm"));
        let rest = &summaries[start + marker.len()..];
        let open = rest.find('"').expect("summary is a string literal");
        let rest = &rest[open + 1..];
        let close = rest.find('"').expect("summary literal closes");
        rest[..close].to_string()
    };
    for tool in &bound {
        let summary = summary_of(tool);
        assert!(
            summary.ends_with("[workspace]"),
            "{tool} refuses outside a workspace, so its summary must end in [workspace]: {summary}"
        );
    }
    for tool in &unbound {
        let summary = summary_of(tool);
        assert!(
            !summary.contains("[workspace]"),
            "{tool} works anywhere, so its summary must not carry [workspace]: {summary}"
        );
    }
    // The two argument-split tools the instructions name as
    // exceptions: roles marks only `set`, doctor is unmarked.
    assert!(
        summary_of("vibe_assembly_agent_roles").contains("set is [workspace]"),
        "roles summary must mark only the set action as workspace-bound"
    );
    assert!(
        !summary_of("vibe_assembly_agent_doctor").contains("[workspace]"),
        "doctor summary must stay unmarked; only local_offer is bound"
    );
    assert!(
        !summary_of("vibe_assembly_tool_detail").contains("[workspace]"),
        "tool_detail works anywhere and must stay unmarked"
    );
}

// ---------------------------------------------------------------------
// ADR-191: argument ranges/defaults semantics. The catalog schema
// carries machine-readable minimum/maximum/default (kept in the slim
// tools/list), the prose description states the same values, and both
// must equal what the producer code enforces/defaults. A description
// that misstates a range or default fails here instead of making a
// caller guess (the ADR-189 honest limit).

#[derive(Debug, Clone)]
struct ArgSpec {
    tool: String,
    key: String,
    ty: String,
    minimum: Option<u64>,
    maximum: Option<u64>,
    max_items: Option<u64>,
    default: Option<String>,
    enum_raw: Option<String>,
    description: String,
}

/// Top-level `"key": value` fields of one JSON object chunk in the
/// catalog source. Values are raw source text (strings keep their
/// quotes); nested objects are captured whole, never flattened, so a
/// nested candidate's `minimum` cannot masquerade as its parent's.
fn top_level_fields(chunk: &str) -> Vec<(String, String)> {
    let bytes = chunk.as_bytes();
    let mut fields = Vec::new();
    let mut i = 0usize;
    let mut depth = 0i32;
    while i < bytes.len() {
        match bytes[i] {
            b'"' => {
                // Scan the string literal honouring escapes.
                let start = i;
                i += 1;
                let mut text = String::new();
                while i < bytes.len() && bytes[i] != b'"' {
                    if bytes[i] == b'\\' && i + 1 < bytes.len() {
                        text.push(bytes[i + 1] as char);
                        i += 2;
                    } else {
                        text.push(bytes[i] as char);
                        i += 1;
                    }
                }
                i += 1; // closing quote
                if depth == 1 {
                    // A depth-1 string followed by `:` is a key.
                    let mut j = i;
                    while j < bytes.len() && (bytes[j] as char).is_whitespace() {
                        j += 1;
                    }
                    if j < bytes.len() && bytes[j] == b':' {
                        // Capture the value up to the depth-1 comma
                        // or the closing brace.
                        let vstart = j + 1;
                        let mut k = vstart;
                        let mut vdepth = 0i32;
                        while k < bytes.len() {
                            match bytes[k] {
                                b'"' => {
                                    k += 1;
                                    while k < bytes.len() && bytes[k] != b'"' {
                                        if bytes[k] == b'\\' {
                                            k += 1;
                                        }
                                        k += 1;
                                    }
                                }
                                b'{' | b'[' => vdepth += 1,
                                b'}' | b']' => {
                                    if vdepth == 0 {
                                        break;
                                    }
                                    vdepth -= 1;
                                }
                                b',' if vdepth == 0 => break,
                                _ => {}
                            }
                            k += 1;
                        }
                        fields.push((text, chunk[vstart..k].trim().to_string()));
                        i = k;
                        continue;
                    }
                }
                let _ = start;
            }
            b'{' | b'[' => {
                depth += 1;
                i += 1;
            }
            b'}' | b']' => {
                depth -= 1;
                i += 1;
                if depth == 0 {
                    break;
                }
            }
            _ => i += 1,
        }
    }
    fields
}

fn unquote(raw: &str) -> String {
    let raw = raw.trim();
    if raw.starts_with('"') && raw.ends_with('"') && raw.len() >= 2 {
        let mut out = String::new();
        let mut chars = raw[1..raw.len() - 1].chars();
        while let Some(c) = chars.next() {
            if c == '\\' {
                if let Some(next) = chars.next() {
                    out.push(next);
                }
            } else {
                out.push(c);
            }
        }
        out
    } else {
        raw.to_string()
    }
}

/// Every argument spec in the MCP catalog, parsed from the source
/// `tool_detail` serves verbatim.
fn catalog_args() -> Vec<ArgSpec> {
    let mcp = read("crates/va-agent/src/mcp.rs");
    let catalog = fn_slice(&mcp, "fn tool_catalog()");
    // Tool segment boundaries.
    let mut starts: Vec<(usize, String)> = Vec::new();
    let mut rest = catalog;
    let mut offset = 0usize;
    while let Some(pos) = rest.find("\"name\": \"vibe_assembly_") {
        let after = &rest[pos + "\"name\": \"".len()..];
        let close = after.find('"').unwrap();
        starts.push((offset + pos, after[..close].to_string()));
        offset += pos + "\"name\": \"".len() + close;
        rest = &after[close..];
    }
    assert!(starts.len() >= 26, "catalog extraction broke: {starts:?}");
    let mut specs = Vec::new();
    for (idx, (start, tool)) in starts.iter().enumerate() {
        let end = starts
            .get(idx + 1)
            .map(|(s, _)| *s)
            .unwrap_or(catalog.len());
        let segment = &catalog[*start..end];
        for (pos, _) in segment.match_indices("\": {") {
            // Key is the quoted string ending at pos.
            let before = &segment[..pos];
            let Some(open) = before.rfind('"') else {
                continue;
            };
            let key = &before[open + 1..];
            if matches!(key, "properties" | "items" | "inputSchema") || !is_snake(key) {
                continue;
            }
            let chunk = &segment[pos + 3..];
            let fields = top_level_fields(chunk);
            let get = |name: &str| {
                fields
                    .iter()
                    .find(|(k, _)| k == name)
                    .map(|(_, v)| v.clone())
            };
            let Some(ty) = get("type") else { continue };
            specs.push(ArgSpec {
                tool: tool.clone(),
                key: key.to_string(),
                ty: unquote(&ty),
                minimum: get("minimum").and_then(|v| v.parse().ok()),
                maximum: get("maximum").and_then(|v| v.parse().ok()),
                max_items: get("maxItems").and_then(|v| v.parse().ok()),
                default: get("default").map(|v| unquote(&v)),
                enum_raw: get("enum"),
                description: get("description").map(|v| unquote(&v)).unwrap_or_default(),
            });
        }
    }
    assert!(
        specs.len() >= 80,
        "argument extraction found only {}; the guard itself is broken",
        specs.len()
    );
    specs
}

fn arg<'a>(specs: &'a [ArgSpec], tool: &str, key: &str) -> &'a ArgSpec {
    specs
        .iter()
        .find(|s| s.tool == tool && s.key == key)
        .unwrap_or_else(|| panic!("catalog must declare {tool}.{key}"))
}

/// A `pub const NAME: TYPE = VALUE;` producer constant.
fn const_value(rel: &str, name: &str) -> u64 {
    let src = read(rel);
    let marker = format!("const {name}:");
    let start = src
        .find(&marker)
        .unwrap_or_else(|| panic!("{rel} must declare {name}"));
    let rest = &src[start + marker.len()..];
    let eq = rest.find('=').unwrap();
    let semi = rest.find(';').unwrap();
    rest[eq + 1..semi]
        .trim()
        .replace('_', "")
        .parse()
        .unwrap_or_else(|_| panic!("{name} must be a plain integer constant"))
}

/// The `A..=B` range in a producer error literal after `needle`.
fn range_literal(rel: &str, needle: &str) -> (u64, u64) {
    let src = read(rel);
    let start = src
        .find(needle)
        .unwrap_or_else(|| panic!("{rel} must contain {needle}"));
    let rest = &src[start + needle.len()..];
    let dots = rest.find("..=").unwrap();
    let lo: String = rest[..dots]
        .chars()
        .rev()
        .take_while(|c| c.is_ascii_digit())
        .collect::<String>()
        .chars()
        .rev()
        .collect();
    let hi: String = rest[dots + 3..]
        .chars()
        .take_while(|c| c.is_ascii_digit())
        .collect();
    (lo.parse().unwrap(), hi.parse().unwrap())
}

/// `(default, max)` from a `mcp_bounded_count_arg(args, "key", D, M)`
/// handler call site: the producer of a bounded count's semantics.
fn bounded_call(key: &str) -> (u64, u64) {
    let mcp = read("crates/va-agent/src/mcp.rs");
    let marker = format!("mcp_bounded_count_arg(args, \"{key}\", ");
    let start = mcp
        .find(&marker)
        .unwrap_or_else(|| panic!("handler must bound {key} via mcp_bounded_count_arg"));
    let rest = &mcp[start + marker.len()..];
    let close = rest.find(')').unwrap();
    let mut parts = rest[..close]
        .split(',')
        .map(|p| p.trim().parse::<u64>().unwrap());
    (parts.next().unwrap(), parts.next().unwrap())
}

fn ranges_in(text: &str) -> Vec<(u64, u64)> {
    let mut out = Vec::new();
    let mut rest = text;
    while let Some(dots) = rest.find("..=") {
        let lo: String = rest[..dots]
            .chars()
            .rev()
            .take_while(|c| c.is_ascii_digit())
            .collect::<String>()
            .chars()
            .rev()
            .collect();
        let hi: String = rest[dots + 3..]
            .chars()
            .take_while(|c| c.is_ascii_digit())
            .collect();
        if !lo.is_empty() && !hi.is_empty() {
            out.push((lo.parse().unwrap(), hi.parse().unwrap()));
        }
        rest = &rest[dots + 3..];
    }
    out
}

/// Numeric default claims in prose: `default N`, `default is N`,
/// and `N default`.
fn default_claims(text: &str) -> BTreeSet<String> {
    let mut out = BTreeSet::new();
    for (pos, _) in text.match_indices("default") {
        let after = text[pos + "default".len()..].trim_start();
        let after = after.strip_prefix("is ").unwrap_or(after);
        let num: String = after.chars().take_while(|c| c.is_ascii_digit()).collect();
        if !num.is_empty() {
            out.insert(num);
        }
        let before: String = text[..pos]
            .trim_end()
            .chars()
            .rev()
            .take_while(|c| c.is_ascii_digit())
            .collect::<String>()
            .chars()
            .rev()
            .collect();
        if !before.is_empty() {
            out.insert(before);
        }
    }
    out
}

#[test]
fn catalog_schema_and_prose_state_the_same_ranges_and_defaults() {
    let specs = catalog_args();
    // Arguments whose prose ALSO carries ranges/defaults for
    // their nested fields (role/limit objects, machine-readable
    // in the nested schema since ADR-192 and pinned below) or a
    // string length (run_id), so the parent schema itself has no
    // single minimum/maximum/default.
    type Nested = (
        &'static str,
        &'static str,
        Vec<(u64, u64)>,
        Vec<&'static str>,
    );
    let nested: Vec<Nested> = vec![
        (
            "vibe_assembly_agent_roles",
            "roles",
            vec![(1, 131072), (10000, 600000)],
            vec![],
        ),
        (
            "vibe_assembly_agent_roles",
            "limits",
            vec![(1, 1000), (1000, 3600000), (1, 5), (10000, 600000)],
            vec!["50", "1000000", "900000", "1", "180000"],
        ),
        ("vibe_assembly_run_task", "run_id", vec![(1, 80)], vec![]),
        // Plan steps: the 1..=50 prose range is the array's
        // minItems/maxItems (ADR-193), pinned to MAX_PLAN_STEPS
        // below, not a numeric minimum/maximum.
        ("vibe_assembly_plan", "steps", vec![(1, 50)], vec![]),
    ];
    // Conditional defaults: the schema default would be a lie
    // because an environment variable or the role map decides
    // first, so the prose states the fallback and the producer
    // table below pins it to the constant.
    let conditional: Vec<(&str, &str, &str)> = vec![
        ("vibe_assembly_router_models", "models_timeout_ms", "900"),
        ("vibe_assembly_agent_doctor", "models_timeout_ms", "900"),
        ("vibe_assembly_run_task", "max_steps", "50"),
        ("vibe_assembly_plan", "max_steps", "50"),
        ("vibe_assembly_agent_runs", "max_steps", "50"),
        ("vibe_assembly_run_task", "run_timeout_ms", "900000"),
        ("vibe_assembly_plan", "run_timeout_ms", "900000"),
        ("vibe_assembly_agent_runs", "run_timeout_ms", "900000"),
        ("vibe_assembly_run_task", "max_cost_micros", "1000000"),
        ("vibe_assembly_plan", "max_cost_micros", "1000000"),
        ("vibe_assembly_agent_runs", "max_cost_micros", "1000000"),
        ("vibe_assembly_run_task", "max_tokens", "16384"),
        ("vibe_assembly_run_task", "call_timeout_ms", "180000"),
    ];
    for spec in &specs {
        let id = format!("{}.{}", spec.tool, spec.key);
        let desc = spec.description.replace('`', "");
        assert!(
            !desc.is_empty(),
            "{id} must carry a description stating its semantics"
        );
        if spec.ty == "integer" {
            assert!(
                spec.minimum.is_some(),
                "{id} is an integer argument with no schema minimum; state its floor"
            );
        }
        if spec.ty == "boolean" {
            let is_confirm = spec.tool == "vibe_assembly_sync_import" && spec.key == "confirm";
            // ADR-197: a given computer-use target must state
            // is_password_or_payment explicitly; a schema default
            // false would claim the omitted flag reads as safe.
            let is_target_flag = spec.tool == "vibe_assembly_computer_use_dry_run"
                && spec.key == "is_password_or_payment";
            assert!(
                is_confirm || is_target_flag || spec.default.as_deref() == Some("false"),
                "{id} is a boolean with no schema default false (confirm and the required target flag are the exceptions)"
            );
        }
        match (spec.minimum, spec.maximum) {
            (Some(lo), Some(hi)) => assert!(
                desc.contains(&format!("{lo}..={hi}")),
                "{id} schema range {lo}..={hi} must be stated in its description: {desc}"
            ),
            (Some(lo), None) => assert!(
                desc.contains(&format!("minimum {lo}")),
                "{id} schema minimum {lo} must be stated in its description: {desc}"
            ),
            (None, Some(_)) => panic!("{id} has a maximum with no minimum"),
            (None, None) => {}
        }
        // Every range the prose states must be the schema range,
        // or a declared nested-field range.
        let nested_entry = nested
            .iter()
            .find(|(t, k, _, _)| *t == spec.tool && *k == spec.key);
        for range in ranges_in(&desc) {
            let ok = match (spec.minimum, spec.maximum) {
                (Some(lo), Some(hi)) => range == (lo, hi),
                _ => nested_entry.is_some_and(|(_, _, ranges, _)| ranges.contains(&range)),
            };
            assert!(
                ok,
                "{id} description states range {}..={} the schema does not carry: {desc}",
                range.0, range.1
            );
        }
        if let Some(default) = &spec.default {
            assert!(
                desc.contains(&format!("default {default}")),
                "{id} schema default {default} must be stated in its description: {desc}"
            );
            if let Some(enum_raw) = &spec.enum_raw {
                assert!(
                    enum_raw.contains(&format!("\"{default}\"")),
                    "{id} default {default} is not one of its enum values {enum_raw}"
                );
            }
        } else {
            // No schema default: every numeric default claim in
            // the prose must be a declared conditional/nested one.
            let mut allowed: BTreeSet<String> = conditional
                .iter()
                .filter(|(t, k, _)| *t == spec.tool && *k == spec.key)
                .map(|(_, _, v)| v.to_string())
                .collect();
            if let Some((_, _, _, defaults)) = nested_entry {
                allowed.extend(defaults.iter().map(|v| v.to_string()));
            }
            assert_eq!(
                default_claims(&desc),
                allowed,
                "{id} prose default claims must match its declared conditional defaults: {desc}"
            );
        }
    }
}

#[test]
fn catalog_ranges_and_defaults_match_their_producers() {
    let specs = catalog_args();
    let expect_range = |tool: &str, key: &str, lo: u64, hi: u64| {
        let spec = arg(&specs, tool, key);
        assert_eq!(
            (spec.minimum, spec.maximum),
            (Some(lo), Some(hi)),
            "{tool}.{key} schema range must equal the producer range {lo}..={hi}"
        );
    };
    let expect_default = |tool: &str, key: &str, want: &str| {
        let spec = arg(&specs, tool, key);
        assert_eq!(
            spec.default.as_deref(),
            Some(want),
            "{tool}.{key} schema default must equal the producer default {want}"
        );
    };

    // Producer constants (va-core / doctor).
    let max_tokens_hi = const_value("crates/va-core/src/router_client.rs", "MAX_MAX_TOKENS");
    let call_lo = const_value("crates/va-core/src/router_client.rs", "MIN_CALL_TIMEOUT_MS");
    let call_hi = const_value("crates/va-core/src/router_client.rs", "MAX_CALL_TIMEOUT_MS");
    let models_lo = const_value(
        "crates/va-core/src/router_client.rs",
        "MIN_MODELS_TIMEOUT_MS",
    );
    let models_hi = const_value(
        "crates/va-core/src/router_client.rs",
        "MAX_MODELS_TIMEOUT_MS",
    );
    let probe_lo = const_value("crates/va-agent/src/doctor.rs", "PROBE_MIN_TIMEOUT_MS");
    let probe_hi = const_value("crates/va-agent/src/doctor.rs", "PROBE_MAX_TIMEOUT_MS");
    let probe_default = const_value("crates/va-agent/src/doctor.rs", "PROBE_DEFAULT_TIMEOUT_MS");
    for tool in [
        "vibe_assembly_run_task",
        "vibe_assembly_plan",
        "vibe_assembly_agent_runs",
        "vibe_assembly_chat_ask",
    ] {
        expect_range(tool, "max_tokens", 1, max_tokens_hi);
        expect_range(tool, "call_timeout_ms", call_lo, call_hi);
    }
    for tool in ["vibe_assembly_router_models", "vibe_assembly_agent_doctor"] {
        expect_range(tool, "models_timeout_ms", models_lo, models_hi);
    }
    expect_range(
        "vibe_assembly_agent_doctor",
        "probe_timeout_ms",
        probe_lo,
        probe_hi,
    );
    expect_default(
        "vibe_assembly_agent_doctor",
        "probe_timeout_ms",
        &probe_default.to_string(),
    );

    // Producer error literals (run layer).
    let steps = range_literal("crates/va-harness/src/agent_run.rs", "max_steps must be ");
    let timeout = range_literal(
        "crates/va-harness/src/agent_run.rs",
        "run_timeout_ms must be ",
    );
    let wait = range_literal("crates/va-harness/src/agent_run.rs", "wait_ms must be ");
    for tool in [
        "vibe_assembly_run_task",
        "vibe_assembly_plan",
        "vibe_assembly_agent_runs",
    ] {
        expect_range(tool, "max_steps", steps.0, steps.1);
        expect_range(tool, "run_timeout_ms", timeout.0, timeout.1);
        expect_range(tool, "wait_ms", wait.0, wait.1);
        expect_default(tool, "wait_ms", "0");
        assert_eq!(
            arg(&specs, tool, "max_cost_micros").minimum,
            Some(0),
            "{tool}.max_cost_micros floor is 0 (0 = no cap)"
        );
    }

    // Boss orientation ranges/defaults pinned to the
    // va-harness producer constants (ADR-422).
    let orient = "crates/va-harness/src/repomap.rs";
    expect_range(
        "vibe_assembly_orient",
        "budget_bytes",
        const_value(orient, "ORIENT_MIN_BUDGET_BYTES"),
        const_value(orient, "ORIENT_MAX_BUDGET_BYTES"),
    );
    expect_range(
        "vibe_assembly_orient",
        "step_bytes",
        const_value(orient, "ORIENT_MIN_STEP_BYTES"),
        const_value(orient, "ORIENT_MAX_STEP_BYTES"),
    );
    expect_range(
        "vibe_assembly_orient",
        "step",
        0,
        const_value(orient, "ORIENT_MAX_STEP"),
    );
    expect_default("vibe_assembly_orient", "step", "0");
    expect_default("vibe_assembly_orient", "spent_bytes", "0");

    // Bounded-count handler call sites.
    for (tool, key) in [
        ("vibe_assembly_chat_list", "limit"),
        ("vibe_assembly_recommend_models", "top_n"),
        ("vibe_assembly_graph_health", "max_cycles"),
        ("vibe_assembly_graph_health", "max_candidates"),
    ] {
        let (default, max) = bounded_call(key);
        expect_range(tool, key, 1, max);
        expect_default(tool, key, &default.to_string());
    }
    // chat_show tail: the bounded call's default slot is never
    // used (omitted bounds the document to 8192 bytes, ADR-638),
    // so range only, and the schema must NOT invent a default.
    let (_, tail_max) = bounded_call("tail");
    expect_range("vibe_assembly_chat_show", "tail", 1, tail_max);
    assert_eq!(
        arg(&specs, "vibe_assembly_chat_show", "tail").default,
        None,
        "chat_show.tail omitted means the bounded default; a schema default would lie"
    );

    // Handler unwrap_or defaults: the producer snippet must exist
    // and the schema default must equal it.
    let mcp = read("crates/va-agent/src/mcp.rs");
    let plan = read("crates/va-harness/src/agent_plan.rs");
    for (tool, key, want, snippet, src) in [
        (
            "vibe_assembly_run_task",
            "mode",
            "code",
            ".unwrap_or(\"code\")",
            &mcp,
        ),
        (
            "vibe_assembly_plan",
            "status",
            "ok",
            ".unwrap_or(\"ok\")",
            &plan,
        ),
        (
            "vibe_assembly_repomap",
            "format",
            "text",
            ".unwrap_or(\"text\")",
            &mcp,
        ),
        (
            "vibe_assembly_session_dag",
            "reason",
            "agent fork",
            ".unwrap_or(\"agent fork\")",
            &mcp,
        ),
        (
            "vibe_assembly_diagnose_blocks",
            "command",
            "cargo check --message-format=json",
            ".unwrap_or(\"cargo check --message-format=json\")",
            &mcp,
        ),
        (
            "vibe_assembly_propose_probe_compose",
            "verification_command",
            "cargo check",
            ".unwrap_or(\"cargo check\")",
            &mcp,
        ),
        (
            "vibe_assembly_propose_probe_compose",
            "k",
            "0",
            "args.get(\"k\").and_then(|v| v.as_u64()).unwrap_or(0)",
            &mcp,
        ),
        (
            "vibe_assembly_repomap",
            "max_tokens",
            "2048",
            "None => 2048",
            &mcp,
        ),
    ] {
        assert!(
            src.contains(snippet),
            "producer default for {tool}.{key} must exist as {snippet}"
        );
        expect_default(tool, key, want);
    }
    // The propose default was documented as a language-lens
    // command while the handler always ran `cargo check`.
    assert!(
        !mcp.contains("default: language lens"),
        "propose verification_command default must not claim a language lens"
    );

    // Conditional defaults pinned to their constants: role-map
    // limit defaults and the models/max-tokens/call fallbacks the
    // prose states must be the producer constants.
    let roles = "crates/va-core/src/agent_roles.rs";
    let router = "crates/va-core/src/router_client.rs";
    for (tool, key, want) in [
        (
            "vibe_assembly_run_task",
            "max_steps",
            const_value(roles, "DEFAULT_MAX_STEPS"),
        ),
        (
            "vibe_assembly_run_task",
            "run_timeout_ms",
            const_value(roles, "DEFAULT_RUN_TIMEOUT_MS"),
        ),
        (
            "vibe_assembly_run_task",
            "max_cost_micros",
            const_value(roles, "DEFAULT_MAX_COST_MICROS"),
        ),
        (
            "vibe_assembly_router_models",
            "models_timeout_ms",
            const_value(router, "DEFAULT_MODELS_TIMEOUT_MS"),
        ),
        (
            "vibe_assembly_run_task",
            "max_tokens",
            const_value(router, "DEFAULT_MAX_TOKENS"),
        ),
        (
            "vibe_assembly_run_task",
            "call_timeout_ms",
            const_value(router, "DEFAULT_CHAT_TIMEOUT_MS"),
        ),
    ] {
        let desc = arg(&specs, tool, key).description.clone();
        assert!(
            default_claims(&desc).contains(&want.to_string()),
            "{tool}.{key} prose must state the producer fallback default {want}: {desc}"
        );
    }
    // Roles tool description: transport/max-tokens/call ranges and
    // defaults derived from the same constants.
    let description = tool_description(&mcp, "vibe_assembly_agent_roles");
    let transport_lo = const_value(roles, "MIN_TRANSPORT_RETRY_BUDGET_MS");
    let transport_hi = const_value(roles, "MAX_TRANSPORT_RETRY_BUDGET_MS");
    let transport_default = const_value(roles, "DEFAULT_TRANSPORT_RETRY_BUDGET_MS");
    for claim in [
        format!("{transport_lo}..={transport_hi}, default {transport_default}"),
        format!(
            "(1..={max_tokens_hi}) that wins over the {} default",
            const_value(router, "DEFAULT_MAX_TOKENS")
        ),
        format!(
            "({call_lo}..={call_hi}) that wins over the {} default",
            const_value(router, "DEFAULT_CHAT_TIMEOUT_MS")
        ),
    ] {
        assert!(
            description.contains(&claim),
            "agent_roles description must state {claim}"
        );
    }

    // Nested roles/limits schema (ADR-192): the inner fields are
    // catalog arguments in their own right now, pinned to the
    // same producers as their top-level twins. `arg` finds the
    // first spec of a key within the tool; the duplicated
    // max_cost_micros (role + limits) states minimum 0 in both.
    let roles_tool = "vibe_assembly_agent_roles";
    expect_range(roles_tool, "max_steps", steps.0, steps.1);
    expect_range(roles_tool, "run_timeout_ms", timeout.0, timeout.1);
    expect_range(
        roles_tool,
        "max_depth",
        1,
        const_value(roles, "MAX_DEPTH_LIMIT"),
    );
    expect_range(
        roles_tool,
        "transport_retry_budget_ms",
        transport_lo,
        transport_hi,
    );
    expect_range(roles_tool, "max_tokens", 1, max_tokens_hi);
    expect_range(roles_tool, "call_timeout_ms", call_lo, call_hi);
    assert_eq!(
        arg(&specs, roles_tool, "max_cost_micros").minimum,
        Some(0),
        "nested max_cost_micros floor is 0 (0 = no cap)"
    );
    // Omitted limits keep current values, so a nested schema
    // default would lie about resetting an existing map; the
    // fresh-map values live in the parent prose, pinned above.
    for key in [
        "max_steps",
        "run_timeout_ms",
        "max_depth",
        "transport_retry_budget_ms",
    ] {
        assert_eq!(
            arg(&specs, roles_tool, key).default,
            None,
            "nested limits.{key} omitted keeps the current value; no schema default"
        );
    }
    // Effort: canonical values plus the aliases the producer
    // parser accepts, defaulting to auto when omitted.
    let effort = arg(&specs, roles_tool, "effort");
    assert_eq!(effort.default.as_deref(), Some("auto"));
    let modes = read("crates/va-core/src/modes.rs");
    let effort_enum = effort.enum_raw.clone().expect("effort states its enum");
    for value in [
        "auto", "minimal", "low", "fast", "medium", "balanced", "high", "deep", "xhigh", "x-high",
        "max",
    ] {
        assert!(
            effort_enum.contains(&format!("\"{value}\"")),
            "effort enum must carry producer value {value}: {effort_enum}"
        );
        assert!(
            modes.contains(&format!("\"{value}\"")),
            "modes.rs producer must accept effort {value}"
        );
    }
    assert!(
        mcp.contains("None => ReasoningEffort::Auto"),
        "handler producer: omitted effort resets to auto"
    );
    // A given tools object replaces the scope whole from
    // read-only, so patch/verify default false inside it.
    for key in ["patch", "verify"] {
        assert_eq!(
            arg(&specs, roles_tool, key).default.as_deref(),
            Some("false"),
            "nested tools.{key} defaults false inside a given tools object"
        );
    }
    assert!(
        mcp.contains("let mut scope = RoleScope::read_only();"),
        "handler producer: a given tools object starts read-only"
    );
    // Array caps from their producers.
    assert_eq!(
        arg(&specs, roles_tool, "fallbacks").max_items,
        Some(const_value(roles, "MAX_FALLBACKS")),
        "fallbacks maxItems must equal MAX_FALLBACKS"
    );
    let roles_src = read(roles);
    assert!(
        roles_src.contains("arr.len() > 64"),
        "gate_exclude_packages producer cap must exist in agent_roles.rs"
    );
    assert_eq!(
        arg(&specs, roles_tool, "gate_exclude_packages").max_items,
        Some(64),
        "gate_exclude_packages maxItems must equal the producer cap"
    );
    // Unknown nested keys refuse: role entry, its tools object,
    // limits, a plan step, a tournament candidate and its patch
    // (ADR-197), the computer-use target, and each of the ten
    // action variants each close their key set in the schema
    // (the top level is closed programmatically for every tool).
    assert_eq!(
        mcp.matches("\"additionalProperties\": false").count(),
        17,
        "nested roles/tools/limits/steps/candidate/patch/target/action schemas must each state additionalProperties false"
    );
    assert!(
        mcp.contains("\"required\": [\"model\"]"),
        "a nested role entry must require model in the schema"
    );

    // Free-form maps and plan steps (ADR-193): every map
    // argument closes its key set with a propertyNames enum
    // (roles set, run_task and plan role_models/role_effort),
    // pinned to the Role producer vocabulary; plan steps state
    // their cap from MAX_PLAN_STEPS and their six-role enum
    // from the plan producer, which refuses finder.
    assert_eq!(
        mcp.matches("\"propertyNames\": {").count(),
        5,
        "roles/role_models/role_effort maps must each state propertyNames"
    );
    let knowledge = read("crates/va-core/src/knowledge.rs");
    for role in ["boss", "code", "debug", "judge", "agent", "chat", "finder"] {
        assert!(
            knowledge.contains(&format!("\"{role}\" => Some(Role::")),
            "knowledge.rs producer must parse role {role}"
        );
    }
    assert!(
        mcp.contains(
            "\"propertyNames\": { \"enum\": [\"boss\", \"code\", \"debug\", \"judge\", \"agent\", \"chat\", \"finder\"] }"
        ),
        "propertyNames enum must carry the producer role set"
    );
    assert_eq!(
        arg(&specs, "vibe_assembly_plan", "steps").max_items,
        Some(const_value(
            "crates/va-harness/src/agent_plan.rs",
            "MAX_PLAN_STEPS"
        )),
        "steps maxItems must equal MAX_PLAN_STEPS"
    );
    assert!(
        mcp.contains("\"minItems\": 1"),
        "steps must state minItems 1 (the empty_plan producer)"
    );
    let plan_src = read("crates/va-harness/src/agent_plan.rs");
    assert!(
        plan_src.contains("finder is not a plan step")
            || plan_src.contains("Finder is a role-map role, not a plan step"),
        "plan producer must refuse a finder step"
    );
    let step_role = arg(&specs, "vibe_assembly_plan", "role");
    let step_role_enum = step_role
        .enum_raw
        .clone()
        .expect("a plan step role states its enum");
    for role in ["boss", "code", "debug", "judge", "agent", "chat"] {
        assert!(
            step_role_enum.contains(&format!("\"{role}\"")),
            "plan step role enum must carry {role}: {step_role_enum}"
        );
    }
    assert!(
        !step_role_enum.contains("\"finder\""),
        "plan step role enum must not carry finder: {step_role_enum}"
    );
    assert!(
        mcp.contains("\"required\": [\"role\", \"task\"]"),
        "a plan step must require role and task in the schema"
    );

    // Tournament + computer-use closure (ADR-197), the last
    // free-form family: candidate cap from its producer
    // constant, action batch cap from the default policy's
    // max_steps, key/text/reason caps from their producer
    // constants, and the ten action `type` consts exactly the
    // set parse_actions_value accepts.
    assert_eq!(
        arg(&specs, "vibe_assembly_tournament_step", "candidates").max_items,
        Some(const_value(
            "crates/va-harness/src/tournament.rs",
            "MAX_TOURNAMENT_CANDIDATES"
        )),
        "candidates maxItems must equal MAX_TOURNAMENT_CANDIDATES"
    );
    let cu = read("crates/va-harness/src/computer_use.rs");
    assert!(
        cu.contains("max_steps: 50,"),
        "default policy max_steps producer must exist in computer_use.rs"
    );
    assert_eq!(
        arg(&specs, "vibe_assembly_computer_use_dry_run", "actions").max_items,
        Some(50),
        "actions maxItems must equal the default policy max_steps"
    );
    assert_eq!(
        arg(&specs, "vibe_assembly_computer_use_dry_run", "keys").max_items,
        Some(const_value(
            "crates/va-harness/src/computer_use.rs",
            "MAX_KEYPRESS_KEYS"
        )),
        "keys maxItems must equal MAX_KEYPRESS_KEYS"
    );
    for (key, name) in [
        ("text", "MAX_TYPE_CHARS"),
        ("reason", "MAX_TAKEOVER_REASON_CHARS"),
    ] {
        let cap = const_value("crates/va-harness/src/computer_use.rs", name);
        assert!(
            mcp.contains(&format!("\"maxLength\": {cap}")),
            "{key} maxLength must equal {name} ({cap})"
        );
    }
    for kind in [
        "screenshot",
        "move",
        "click",
        "double_click",
        "drag",
        "scroll",
        "keypress",
        "type",
        "wait",
        "takeover",
    ] {
        assert!(
            cu.contains(&format!("\"{kind}\"")),
            "parse_actions_value producer must accept action type {kind}"
        );
        assert!(
            mcp.contains(&format!("\"const\": \"{kind}\"")),
            "actions schema must state the {kind} variant"
        );
    }
    assert!(
        mcp.contains("\"required\": [\"app_name\", \"window_title\", \"is_password_or_payment\"]"),
        "a given target must require app_name, window_title, is_password_or_payment"
    );
}

fn grouped(n: u64) -> String {
    let digits = n.to_string();
    let mut out = String::new();
    for (i, c) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(c);
    }
    out
}

#[test]
fn readme_range_and_default_claims_match_the_producers() {
    let readme = read("README.md");
    let roles = "crates/va-core/src/agent_roles.rs";
    let router = "crates/va-core/src/router_client.rs";
    // The role-map example is the defaults, exactly.
    for (key, name) in [
        ("max_steps", "DEFAULT_MAX_STEPS"),
        ("max_cost_micros", "DEFAULT_MAX_COST_MICROS"),
        ("run_timeout_ms", "DEFAULT_RUN_TIMEOUT_MS"),
        ("max_depth", "DEFAULT_MAX_DEPTH"),
    ] {
        let claim = format!("\"{key}\": {}", const_value(roles, name));
        assert!(readme.contains(&claim), "README example must state {claim}");
    }
    let claims = [
        format!(
            "(default {}, settable via",
            const_value(roles, "DEFAULT_TRANSPORT_RETRY_BUDGET_MS")
        ),
        format!(
            "<{}..={}>",
            const_value(roles, "MIN_TRANSPORT_RETRY_BUDGET_MS"),
            const_value(roles, "MAX_TRANSPORT_RETRY_BUDGET_MS")
        ),
        format!(
            "`{}..={}` (default `{}`)",
            const_value(router, "MIN_MODELS_TIMEOUT_MS"),
            const_value(router, "MAX_MODELS_TIMEOUT_MS"),
            const_value(router, "DEFAULT_MODELS_TIMEOUT_MS")
        ),
        format!(
            "default **{} µ$",
            grouped(const_value(roles, "DEFAULT_MAX_COST_MICROS"))
        ),
        format!("default max {}", const_value(roles, "DEFAULT_MAX_DEPTH")),
        format!(
            "`max_tokens` 1..={} (default {}",
            const_value(router, "MAX_MAX_TOKENS"),
            const_value(router, "DEFAULT_MAX_TOKENS")
        ),
        format!(
            "{}..={} (default {})",
            const_value(router, "MIN_CALL_TIMEOUT_MS"),
            const_value(router, "MAX_CALL_TIMEOUT_MS"),
            const_value(router, "DEFAULT_CHAT_TIMEOUT_MS")
        ),
        "`minimum`/`maximum`/`default` kept".to_string(),
    ];
    for claim in claims {
        assert!(readme.contains(&claim), "README must state {claim}");
    }
    let wait = range_literal("crates/va-harness/src/agent_run.rs", "wait_ms must be ");
    let wait_claim = format!("({}..={})", wait.0, grouped(wait.1));
    assert!(
        readme.contains(&wait_claim),
        "README must state {wait_claim}"
    );
    // The stale claim this wave removed: a per-call token cap
    // exists and is documented above.
    assert!(
        !readme.contains("no token cap"),
        "README must not claim there is no token cap"
    );
}

/// ADR-198: null semantics are stated where a caller forms the
/// call (initialize instructions + README) and the schema's
/// nullable set stays exactly the computer-use target's
/// domain/field_hint, so a new nullable field, or a surface
/// that stops stating the rule, fails here instead of making a
/// caller guess whether null means omitted at nested depth.
#[test]
fn null_semantics_stated_and_nullable_set_pinned() {
    let mcp = read("crates/va-agent/src/mcp.rs");
    let readme = read("README.md");
    assert!(
        mcp.contains("A top-level argument given as null counts as omitted; a nested null"),
        "initialize instructions must state the null rule"
    );
    assert!(
        readme.contains("A top-level argument\ngiven as `null` counts as omitted"),
        "README must state the null rule"
    );
    assert_eq!(
        mcp.matches("\"type\": \"string\", \"nullable\": true")
            .count(),
        2,
        "only target domain/field_hint may be schema-nullable"
    );
    for field in [
        "\"domain\": { \"type\": \"string\", \"nullable\": true",
        "\"field_hint\": { \"type\": \"string\", \"nullable\": true",
    ] {
        assert!(mcp.contains(field), "nullable field missing: {field}");
    }
}

#[test]
fn honest_labels_stated_on_every_claiming_surface() {
    // ADR-494, wave 409: Computer Use Windows is
    // compile-checked only and unverified live, Linux is
    // trial-verified on Xvfb only, chat and sync are beta,
    // and the sync bundle is plaintext with no transport
    // and no encryption. Every surface that claims the
    // capability states the label, so no caller reads a
    // stronger claim than the proof behind it.
    let readme = read("README.md");
    let cli = read("crates/va-cli/src/main.rs");
    let mcp = read("crates/va-agent/src/mcp.rs");
    for (surface, text) in [("README", &readme), ("CLI help", &cli), ("MCP", &mcp)] {
        assert!(
            text.contains("unverified") && text.contains("Xvfb"),
            "{surface} must state the Computer Use platform honesty"
        );
        assert!(
            text.contains("plaintext") && text.contains("no transport"),
            "{surface} must state sync is plaintext with no transport"
        );
        assert!(
            text.contains("beta"),
            "{surface} must carry the chat/sync beta label"
        );
    }
    assert!(
        mcp.contains("beta chat mode"),
        "MCP chat_ask must state the beta label"
    );
    assert!(
        readme.contains("Chat mode stays labelled beta"),
        "README must keep the chat beta label"
    );
}
