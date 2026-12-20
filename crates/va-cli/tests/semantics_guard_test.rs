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
