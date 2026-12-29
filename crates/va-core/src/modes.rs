//! Execution modes and the programming-language lens.
//!
//! Vibe Assembly exposes four practical modes. They share one harness but
//! differ in permission boundary, prompt contract, verification command and
//! UI accent colour. Exactly one writer exists at a time (Code / Web / Debug);
//! Chat / Architect is strictly read-only.

use std::fmt;
use std::path::Path;
use std::str::FromStr;

use serde::{Deserialize, Serialize};

/// The four production execution modes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ExecutionMode {
    /// Observe → Think → Patch → Verify → Judge.
    Code,
    /// HTML5 / CSS / Tailwind / TypeScript / React and `templates/`.
    Web,
    /// Read-only architecture, explanation and planning mode.
    Chat,
    /// Compiler diagnostics, root-cause analysis, security audit.
    Debug,
}

impl ExecutionMode {
    pub const ALL: [ExecutionMode; 4] = [
        ExecutionMode::Code,
        ExecutionMode::Web,
        ExecutionMode::Chat,
        ExecutionMode::Debug,
    ];

    pub fn as_str(self) -> &'static str {
        match self {
            ExecutionMode::Code => "code",
            ExecutionMode::Web => "web",
            ExecutionMode::Chat => "chat",
            ExecutionMode::Debug => "debug",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            ExecutionMode::Code => "Code",
            ExecutionMode::Web => "Web / Site Builder",
            ExecutionMode::Chat => "Chat / Architect",
            ExecutionMode::Debug => "Debug / Audit",
        }
    }

    /// Compact label for tab-like selectors.
    pub fn short_label(self) -> &'static str {
        match self {
            ExecutionMode::Code => "Code",
            ExecutionMode::Web => "Web",
            ExecutionMode::Chat => "Chat",
            ExecutionMode::Debug => "Debug",
        }
    }

    /// UI accent for headers, active borders, badges and buttons.
    pub fn accent_hex(self) -> &'static str {
        match self {
            ExecutionMode::Code => "#F5B800",
            ExecutionMode::Web => "#06B6D4",
            ExecutionMode::Chat => "#3B82F6",
            ExecutionMode::Debug => "#EF4444",
        }
    }

    /// Accent as 0xRRGGBB.
    pub fn accent_rgb(self) -> u32 {
        match self {
            ExecutionMode::Code => 0x00F5_B800,
            ExecutionMode::Web => 0x0006_B6D4,
            ExecutionMode::Chat => 0x003B_82F6,
            ExecutionMode::Debug => 0x00EF_4444,
        }
    }

    /// Chat / Architect is a hard read-only boundary: the engine refuses to
    /// apply patches in this mode.
    pub fn allows_writes(self) -> bool {
        !matches!(self, ExecutionMode::Chat)
    }

    /// Short role contract injected into the system prompt.
    pub fn contract(self) -> &'static str {
        match self {
            ExecutionMode::Code => {
                "Implement the active ticket with minimal, verifiable edits. \
                 One writer only; every change must pass verification and the judge."
            }
            ExecutionMode::Web => {
                "Build clean, accessible web frontends (HTML5, CSS, Tailwind, TypeScript, React). \
                 Prefer semantic markup, no inline event handlers, and responsive layouts."
            }
            ExecutionMode::Chat => {
                "You are strictly read-only. Explain, review and design using the repository map. \
                 Never emit patches, never write files, never run mutating commands."
            }
            ExecutionMode::Debug => {
                "Diagnose compiler and runtime failures from evidence, isolate the root cause, \
                 audit unsafe code, and propose the smallest corrective patch."
            }
        }
    }

    /// Banned tokens for this mode, enforced by the judge in addition to the
    /// language guardrails.
    pub fn mode_guardrails(self) -> Vec<(&'static str, &'static str)> {
        match self {
            ExecutionMode::Web => vec![
                ("onclick=", "inline event handlers are not allowed"),
                ("document.write(", "document.write is not allowed"),
                ("<font", "legacy <font> markup is not allowed"),
            ],
            ExecutionMode::Chat => Vec::new(),
            ExecutionMode::Code => Vec::new(),
            ExecutionMode::Debug => Vec::new(),
        }
    }
}

impl fmt::Display for ExecutionMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for ExecutionMode {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "code" | "coder" => Ok(ExecutionMode::Code),
            "web" | "site" | "website" => Ok(ExecutionMode::Web),
            "chat" | "architect" | "plan" => Ok(ExecutionMode::Chat),
            "debug" | "audit" => Ok(ExecutionMode::Debug),
            other => Err(format!(
                "unknown mode `{other}` (expected code|web|chat|debug)"
            )),
        }
    }
}

/// The two top-level desktop surfaces (ADR-112, Wave 26): the
/// agent workbench (code/web/debug execution modes, patches,
/// verification) and chat mode (read-only conversation, beta).
/// This is a surface switch, not a fifth execution mode: chat
/// maps to `ExecutionMode::Chat` and its hard read-only
/// boundary, agent keeps whichever writing mode was selected.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum SurfaceMode {
    Agent,
    Chat,
}

impl SurfaceMode {
    pub const ALL: [SurfaceMode; 2] = [SurfaceMode::Agent, SurfaceMode::Chat];

    pub fn as_str(self) -> &'static str {
        match self {
            SurfaceMode::Agent => "agent",
            SurfaceMode::Chat => "chat",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            SurfaceMode::Agent => "Agent",
            SurfaceMode::Chat => "Chat",
        }
    }

    /// Chat mode is beta until the owner visual verdict on
    /// Windows (plan-3.0.0); the label says so wherever the
    /// surface is named in full.
    pub fn full_label(self) -> &'static str {
        match self {
            SurfaceMode::Agent => "Agent",
            SurfaceMode::Chat => "Chat (beta)",
        }
    }

    pub fn is_chat(self) -> bool {
        matches!(self, SurfaceMode::Chat)
    }

    /// The execution mode a send runs under on this surface.
    /// Chat is always the read-only architect mode; agent keeps
    /// the selected writing mode, and a stale chat selection
    /// falls back to code rather than silently staying
    /// read-only on the agent surface.
    pub fn execution_mode(self, selected: ExecutionMode) -> ExecutionMode {
        match self {
            SurfaceMode::Chat => ExecutionMode::Chat,
            SurfaceMode::Agent => match selected {
                ExecutionMode::Chat => ExecutionMode::Code,
                other => other,
            },
        }
    }

    /// The surface a launch execution mode opens on when no
    /// stored preference exists.
    pub fn from_execution_mode(mode: ExecutionMode) -> SurfaceMode {
        match mode {
            ExecutionMode::Chat => SurfaceMode::Chat,
            _ => SurfaceMode::Agent,
        }
    }
}

impl fmt::Display for SurfaceMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for SurfaceMode {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "agent" => Ok(SurfaceMode::Agent),
            "chat" => Ok(SurfaceMode::Chat),
            other => Err(format!("unknown surface `{other}` (expected agent|chat)")),
        }
    }
}

/// Programming-language lens. `Auto` infers from the workspace.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum LanguageLens {
    Auto,
    Rust,
    /// C and C++ share one lens; `Cpp` is an accepted alias.
    C,
    Python,
    TypeScript,
    Go,
}

/// Total directory entries the language census examines at
/// most (ADR-218): enough to describe a real project, small
/// enough that a directory bomb cannot stall startup. The
/// file-count cap inside the census is separate.
const CENSUS_ENTRY_CAP: usize = 10_000;

impl LanguageLens {
    pub const ALL: [LanguageLens; 6] = [
        LanguageLens::Auto,
        LanguageLens::Rust,
        LanguageLens::C,
        LanguageLens::Python,
        LanguageLens::TypeScript,
        LanguageLens::Go,
    ];

    pub fn as_str(self) -> &'static str {
        match self {
            LanguageLens::Auto => "auto",
            LanguageLens::Rust => "rust",
            LanguageLens::C => "c",
            LanguageLens::Python => "python",
            LanguageLens::TypeScript => "ts",
            LanguageLens::Go => "go",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            LanguageLens::Auto => "Auto-Detect",
            LanguageLens::Rust => "Rust",
            LanguageLens::C => "C / C++",
            LanguageLens::Python => "Python",
            LanguageLens::TypeScript => "TypeScript / JS",
            LanguageLens::Go => "Go",
        }
    }

    /// Compact label for UI selectors.
    pub fn short_label(self) -> &'static str {
        match self {
            LanguageLens::Auto => "Auto",
            LanguageLens::Rust => "Rust",
            LanguageLens::C => "C/C++",
            LanguageLens::Python => "Python",
            LanguageLens::TypeScript => "TS/JS",
            LanguageLens::Go => "Go",
        }
    }

    /// Resolve `Auto` against the workspace contents.
    pub fn resolve(self, root: &Path) -> LanguageLens {
        match self {
            LanguageLens::Auto => Self::detect(root),
            other => other,
        }
    }

    /// Whether `name` at the workspace root is a manifest: a
    /// regular file, never mere existence (ADR-218, ADR-329).
    /// A directory, FIFO, or device wearing a manifest name
    /// declares nothing; a symlink to a regular file still
    /// counts, matching the source boundary. One rule for
    /// detection, the canonical gate commands, and the gate
    /// baseline, so no surface reads a marker another refuses.
    fn manifest_is_file(root: &Path, name: &str) -> bool {
        std::fs::metadata(root.join(name))
            .map(|meta| meta.is_file())
            .unwrap_or(false)
    }

    /// Infer the dominant language from manifest files, then file extensions.
    pub fn detect(root: &Path) -> LanguageLens {
        let manifest = |name: &str| Self::manifest_is_file(root, name);
        if manifest("Cargo.toml") {
            return LanguageLens::Rust;
        }
        if manifest("go.mod") {
            return LanguageLens::Go;
        }
        if manifest("pyproject.toml") || manifest("requirements.txt") || manifest("setup.py") {
            return LanguageLens::Python;
        }
        if manifest("package.json") || manifest("tsconfig.json") {
            return LanguageLens::TypeScript;
        }
        if manifest("CMakeLists.txt") || manifest("Makefile") || manifest("meson.build") {
            return LanguageLens::C;
        }

        let (counts, _examined) = Self::extension_census(root, CENSUS_ENTRY_CAP);
        // ADR-614: `max_by_key` returns the LAST maximum, so an
        // all-zero census (a fresh empty workspace) resolved to
        // Go and the first offline-mock answer stated
        // `language=go` for no reason a stranger could see. The
        // census winner is the first maximum in manifest
        // precedence order, and no signal at all is Rust, the
        // `_` arm below.
        let mut best = 0usize;
        for (i, count) in counts.iter().enumerate() {
            if *count > counts[best] {
                best = i;
            }
        }
        match best {
            1 => LanguageLens::C,
            2 => LanguageLens::Python,
            3 => LanguageLens::TypeScript,
            4 => LanguageLens::Go,
            _ => LanguageLens::Rust,
        }
    }

    /// Extension census (ADR-218), bounded in files counted
    /// AND total entries examined: the old walk followed
    /// symlinked directories (`path.is_dir()`) with only a
    /// file cap, so a symlink cycle or a tree of empty
    /// directories never terminated, and symlinked files
    /// inflated the count. Symlink entries are skipped
    /// entirely; past either cap the census returns the
    /// partial count it has. Returns the counts and how
    /// many entries were examined, so the cap is testable.
    fn extension_census(root: &Path, entry_cap: usize) -> ([usize; 5], usize) {
        let mut counts = [0usize; 5];
        let mut seen_files = 0usize;
        let mut examined = 0usize;
        let mut stack = vec![root.to_path_buf()];
        'walk: while let Some(dir) = stack.pop() {
            let Ok(entries) = std::fs::read_dir(&dir) else {
                continue;
            };
            for entry in entries.flatten() {
                examined += 1;
                if examined > entry_cap || seen_files > 2_000 {
                    break 'walk;
                }
                let Ok(kind) = entry.file_type() else {
                    continue;
                };
                if kind.is_symlink() {
                    continue;
                }
                let path = entry.path();
                if kind.is_dir() {
                    let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
                    if !matches!(
                        name,
                        ".git" | "target" | "node_modules" | ".venv" | "venv" | "dist" | "build"
                    ) {
                        stack.push(path);
                    }
                    continue;
                }
                if !kind.is_file() {
                    continue;
                }
                seen_files += 1;
                match path.extension().and_then(|e| e.to_str()).unwrap_or("") {
                    "rs" => counts[0] += 1,
                    "c" | "h" | "cc" | "cpp" | "cxx" | "hpp" => counts[1] += 1,
                    "py" => counts[2] += 1,
                    "ts" | "tsx" | "js" | "jsx" => counts[3] += 1,
                    "go" => counts[4] += 1,
                    _ => {}
                }
            }
        }
        (counts, examined)
    }

    /// Language-appropriate verification command.
    pub fn verification_command(self, root: &Path) -> String {
        match self.resolve(root) {
            LanguageLens::Rust => "cargo check --all-targets".to_string(),
            LanguageLens::Go => "go build ./...".to_string(),
            LanguageLens::Python => "python -m compileall -q .".to_string(),
            LanguageLens::TypeScript => {
                if Self::manifest_is_file(root, "tsconfig.json") {
                    "npx tsc --noEmit".to_string()
                } else {
                    "node --check .".to_string()
                }
            }
            LanguageLens::C => {
                if Self::manifest_is_file(root, "CMakeLists.txt") {
                    "cmake --build build".to_string()
                } else if Self::manifest_is_file(root, "Makefile") {
                    "make".to_string()
                } else {
                    "cc -fsyntax-only *.c".to_string()
                }
            }
            LanguageLens::Auto => "cargo check --all-targets".to_string(),
        }
    }

    /// Whether the workspace carries the manifest file the
    /// canonical gate commands need (ADR-329). Without one
    /// (an empty or scratch directory, or a directory wearing
    /// a manifest name), the gate tool failing for want of a
    /// manifest is not a baseline worth excluding anything
    /// for. Python needs none: compileall and unittest run
    /// without a manifest.
    pub fn has_gate_manifest(self, root: &Path) -> bool {
        match self.resolve(root) {
            LanguageLens::Rust => Self::manifest_is_file(root, "Cargo.toml"),
            LanguageLens::Go => Self::manifest_is_file(root, "go.mod"),
            LanguageLens::TypeScript => {
                Self::manifest_is_file(root, "package.json")
                    || Self::manifest_is_file(root, "tsconfig.json")
            }
            LanguageLens::C => {
                Self::manifest_is_file(root, "CMakeLists.txt")
                    || Self::manifest_is_file(root, "Makefile")
            }
            LanguageLens::Python | LanguageLens::Auto => true,
        }
    }

    /// Language-appropriate test command, if the language has a
    /// universal one (ADR-039). `None` means the language has no
    /// canonical test runner: the check gate alone stands and no
    /// test verification is emitted. The model may still run tests
    /// as its own planned check; only the *canonical* gate is
    /// affected. `Auto` resolves exactly like
    /// `verification_command`.
    ///
    /// Per-lens table:
    /// - Rust: `cargo test` — every Cargo project has it.
    /// - Go: `go test ./...` — the standard recursive runner.
    /// - Python: `pytest -q` when the project declares pytest
    ///   (`pytest.ini`, `conftest.py`, or a declared signal in
    ///   `pyproject.toml` / `setup.cfg` / `requirements.txt`,
    ///   ADR-327), else `python -m unittest`
    ///   — the stdlib runner, always installed, exits 0 on an
    ///   empty suite, so a test-less project still gates on
    ///   `compileall` alone. It only collects `TestCase` classes,
    ///   so pytest-style plain-function tests in an unmarked
    ///   project are not run by the gate (an honest limit, not a
    ///   silent pass: the marker check covers the common signal).
    /// - TypeScript: `npm test` only when `package.json` has a
    ///   `test` script — without one `npm test` exits 1, so
    ///   emitting it would block `ok` on projects with no tests.
    ///   A repeated `scripts`/`test` key resolves toward the
    ///   gate (ADR-257): any copy declaring a non-empty test
    ///   script keeps `npm test`, so ambiguity never silently
    ///   drops tests a reader of the raw manifest can see.
    /// - C: none — no universal test runner exists.
    pub fn test_command(self, root: &Path) -> Option<String> {
        match self.resolve(root) {
            LanguageLens::Rust => Some("cargo test".to_string()),
            LanguageLens::Go => Some("go test ./...".to_string()),
            LanguageLens::Python => {
                if Self::python_uses_pytest(root) {
                    Some("pytest -q".to_string())
                } else {
                    Some("python -m unittest".to_string())
                }
            }
            LanguageLens::TypeScript => {
                let manifest = crate::router::read_workspace_text(
                    root,
                    std::path::Path::new("package.json"),
                    1024 * 1024,
                )
                .ok()?;
                if Self::package_json_declares_test_script(&manifest) {
                    Some("npm test".to_string())
                } else {
                    None
                }
            }
            LanguageLens::C => None,
            LanguageLens::Auto => None,
        }
    }

    /// Whether a Python workspace signals pytest as its test
    /// runner (ADR-327): a pytest config file, a `conftest.py`,
    /// or a packaging manifest that declares pytest. A mention
    /// declares nothing: a comment, a description, a keyword, or
    /// a lookalike package name (`my-pytest`, `pytestx`) in
    /// `pyproject.toml` / `setup.cfg` used to choose the pytest
    /// gate for a unittest project by substring, while a
    /// capitalised `PyTest` dependency and a `requirements.txt`
    /// declaration were missed and plain-function tests were
    /// silently skipped by the unittest gate. The manifests are
    /// read as written: a `[tool.pytest]` table or `[tool:pytest]`
    /// section, or a dependency declaration naming pytest (or a
    /// `pytest-*` plugin, which installs the runner) in a
    /// dependency context, with the package name normalised the
    /// way packaging tools normalise it.
    fn python_uses_pytest(root: &Path) -> bool {
        if root.join("pytest.ini").is_file() || root.join("conftest.py").is_file() {
            return true;
        }
        for (manifest, declares) in [
            (
                "pyproject.toml",
                Self::pyproject_declares_pytest as fn(&str) -> bool,
            ),
            ("setup.cfg", Self::setup_cfg_declares_pytest),
            ("requirements.txt", Self::requirements_declares_pytest),
        ] {
            if let Ok(body) = crate::router::read_workspace_text(
                root,
                std::path::Path::new(manifest),
                1024 * 1024,
            ) {
                if declares(&body) {
                    return true;
                }
            }
        }
        false
    }

    /// Whether one requirement string names pytest or a
    /// `pytest-*` plugin: the package name is the leading token
    /// (before extras, a version spec, a direct reference, or a
    /// marker), normalised to lowercase with `_` and `.` folded
    /// to `-`. An editable or URL requirement names its package
    /// in the `egg=` fragment.
    fn requirement_declares_pytest(requirement: &str) -> bool {
        let requirement = requirement.trim();
        let first_word = requirement.split_whitespace().next().unwrap_or("");
        let name = if requirement.starts_with('-') || first_word.contains("://") {
            match requirement.split("egg=").nth(1) {
                Some(rest) => rest
                    .chars()
                    .take_while(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'))
                    .collect::<String>(),
                None => return false,
            }
        } else {
            requirement
                .chars()
                .take_while(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'))
                .collect::<String>()
        };
        let normalized: String = name
            .chars()
            .map(|c| match c {
                '_' | '.' => '-',
                c => c.to_ascii_lowercase(),
            })
            .collect();
        normalized == "pytest" || normalized.starts_with("pytest-")
    }

    /// Whether a `requirements.txt` body declares pytest: one
    /// requirement per line, comments and options declare
    /// nothing, and a `-r` include is not followed.
    fn requirements_declares_pytest(body: &str) -> bool {
        let mut logical = String::new();
        for line in body.lines() {
            let line = line.trim_end();
            if let Some(head) = line.strip_suffix('\\') {
                logical.push_str(head);
                continue;
            }
            logical.push_str(line);
            let text = match logical.find(" #") {
                Some(at) => &logical[..at],
                None => logical.as_str(),
            };
            let text = text.trim();
            if !text.is_empty() && !text.starts_with('#') && Self::requirement_declares_pytest(text)
            {
                return true;
            }
            logical.clear();
        }
        false
    }

    /// Whether a `setup.cfg` body declares pytest: a
    /// `[tool:pytest]` section, or a requirement naming pytest
    /// under `[options]` `install_requires` / `tests_require`
    /// or any `[options.extras_require]` extra. Indented lines
    /// continue the value above them, so a `long_description`
    /// quoting a pytest section declares nothing.
    fn setup_cfg_declares_pytest(body: &str) -> bool {
        let mut section = String::new();
        let mut collecting = false;
        for line in body.lines() {
            if line.starts_with('[') {
                if let Some(end) = line.find(']') {
                    section = line[1..end].trim().to_ascii_lowercase();
                    collecting = false;
                    if section == "tool:pytest" {
                        return true;
                    }
                    continue;
                }
            }
            let trimmed = line.trim();
            if trimmed.is_empty() || trimmed.starts_with('#') || trimmed.starts_with(';') {
                continue;
            }
            if line.starts_with(char::is_whitespace) {
                if collecting && Self::requirement_declares_pytest(trimmed) {
                    return true;
                }
                continue;
            }
            let Some(at) = line.find(['=', ':']) else {
                collecting = false;
                continue;
            };
            let key = line[..at].trim().to_ascii_lowercase();
            collecting = (section == "options"
                && (key == "install_requires" || key == "tests_require"))
                || section == "options.extras_require";
            if collecting && Self::requirement_declares_pytest(line[at + 1..].trim()) {
                return true;
            }
        }
        false
    }

    /// Whether a `pyproject.toml` body declares pytest: a
    /// `[tool.pytest]` table (or the dotted / inline spelling of
    /// the same path), or a dependency declaration naming pytest
    /// in a dependency context. Statements are split as TOML
    /// reads them, so a comment, a description string quoting a
    /// table header, a keyword, and a build-system requirement
    /// declare nothing.
    fn pyproject_declares_pytest(body: &str) -> bool {
        let mut table: Vec<String> = Vec::new();
        for statement in Self::toml_statements(body) {
            let statement = statement.trim();
            if statement.is_empty() {
                continue;
            }
            let header = if statement.starts_with("[[") && statement.ends_with("]]") {
                Some(&statement[2..statement.len() - 2])
            } else if statement.starts_with('[') && statement.ends_with(']') {
                Some(&statement[1..statement.len() - 1])
            } else {
                None
            };
            if let Some(header) = header {
                match Self::toml_key_path(header) {
                    Some(path) => {
                        if path.len() >= 2 && path[0] == "tool" && path[1] == "pytest" {
                            return true;
                        }
                        table = path;
                    }
                    None => table.clear(),
                }
                continue;
            }
            let Some((key, value)) = Self::toml_key_value(statement) else {
                continue;
            };
            let mut path = table.clone();
            path.extend(key);
            if Self::toml_value_declares_pytest(&path, value) {
                return true;
            }
        }
        false
    }

    /// Whether the TOML value at one full key path declares
    /// pytest. Inline tables recurse with the path extended, so
    /// `project = {dependencies = ["pytest"]}` and
    /// `tool = {pytest = {...}}` read exactly like their table
    /// spellings.
    fn toml_value_declares_pytest(path: &[String], value: &str) -> bool {
        let segments: Vec<&str> = path.iter().map(String::as_str).collect();
        if segments.len() >= 2 && segments[0] == "tool" && segments[1] == "pytest" {
            return true;
        }
        // Poetry names the package as the key itself.
        let poetry_key = match segments.as_slice() {
            ["tool", "poetry", "dependencies", name]
            | ["tool", "poetry", "dev-dependencies", name]
            | ["tool", "poetry", "group", _, "dependencies", name] => Some(*name),
            _ => None,
        };
        if let Some(name) = poetry_key {
            return Self::requirement_declares_pytest(name);
        }
        let value = value.trim();
        if value.starts_with('{') {
            if let Some(entries) = Self::toml_inline_table_entries(value) {
                return entries.iter().any(|(key, entry_value)| {
                    let mut entry_path = path.to_vec();
                    entry_path.extend(key.iter().cloned());
                    Self::toml_value_declares_pytest(&entry_path, entry_value)
                });
            }
            return false;
        }
        let dependency_array = matches!(
            segments.as_slice(),
            ["project", "dependencies"]
                | ["project", "optional-dependencies", ..]
                | ["dependency-groups", ..]
                | ["tool", "uv", "dev-dependencies"]
        );
        dependency_array
            && Self::toml_array_strings(value)
                .iter()
                .any(|item| Self::requirement_declares_pytest(item))
    }

    /// Split a TOML body into statements: comments come off,
    /// strings (including multiline strings quoting a table
    /// header) stay content, and a statement ends at a newline
    /// outside every array and inline table.
    fn toml_statements(body: &str) -> Vec<String> {
        #[derive(PartialEq)]
        enum State {
            Normal,
            Basic,
            Literal,
            MultiBasic,
            MultiLiteral,
            Comment,
        }
        let chars: Vec<char> = body.chars().collect();
        let mut statements = Vec::new();
        let mut current = String::new();
        let mut state = State::Normal;
        let mut depth = 0i32;
        let mut i = 0;
        while i < chars.len() {
            let c = chars[i];
            match state {
                State::Comment => {
                    if c == '\n' {
                        state = State::Normal;
                        if depth <= 0 {
                            statements.push(std::mem::take(&mut current));
                        } else {
                            current.push(c);
                        }
                    }
                }
                State::Basic => {
                    current.push(c);
                    if c == '\\' && i + 1 < chars.len() {
                        current.push(chars[i + 1]);
                        i += 1;
                    } else if c == '"' || c == '\n' {
                        state = State::Normal;
                    }
                }
                State::Literal => {
                    current.push(c);
                    if c == '\'' || c == '\n' {
                        state = State::Normal;
                    }
                }
                State::MultiBasic | State::MultiLiteral => {
                    let quote = if state == State::MultiBasic {
                        '"'
                    } else {
                        '\''
                    };
                    if state == State::MultiBasic && c == '\\' && i + 1 < chars.len() {
                        current.push(c);
                        current.push(chars[i + 1]);
                        i += 1;
                    } else if c == quote
                        && chars.get(i + 1) == Some(&quote)
                        && chars.get(i + 2) == Some(&quote)
                    {
                        current.push(quote);
                        current.push(quote);
                        current.push(quote);
                        i += 2;
                        state = State::Normal;
                    } else {
                        current.push(c);
                    }
                }
                State::Normal => {
                    if c == '#' {
                        state = State::Comment;
                    } else if c == '"' || c == '\'' {
                        let triple = chars.get(i + 1) == Some(&c) && chars.get(i + 2) == Some(&c);
                        if triple {
                            current.push(c);
                            current.push(c);
                            current.push(c);
                            i += 2;
                            state = if c == '"' {
                                State::MultiBasic
                            } else {
                                State::MultiLiteral
                            };
                        } else {
                            current.push(c);
                            state = if c == '"' {
                                State::Basic
                            } else {
                                State::Literal
                            };
                        }
                    } else if c == '\n' && depth <= 0 {
                        statements.push(std::mem::take(&mut current));
                    } else {
                        if c == '[' || c == '{' {
                            depth += 1;
                        } else if c == ']' || c == '}' {
                            depth -= 1;
                        }
                        current.push(c);
                    }
                }
            }
            i += 1;
        }
        if !current.trim().is_empty() {
            statements.push(current);
        }
        statements
    }

    /// Decode the TOML string starting at `start` in `chars`,
    /// returning its content and the index just past it.
    fn toml_string(chars: &[char], start: usize) -> Option<(String, usize)> {
        let quote = *chars.get(start)?;
        if quote != '"' && quote != '\'' {
            return None;
        }
        let triple = chars.get(start + 1) == Some(&quote) && chars.get(start + 2) == Some(&quote);
        let mut out = String::new();
        let mut i = if triple { start + 3 } else { start + 1 };
        while i < chars.len() {
            let c = chars[i];
            if triple {
                if c == quote
                    && chars.get(i + 1) == Some(&quote)
                    && chars.get(i + 2) == Some(&quote)
                {
                    return Some((out, i + 3));
                }
            } else if c == quote {
                return Some((out, i + 1));
            } else if c == '\n' {
                return None;
            }
            if quote == '"' && c == '\\' {
                let next = *chars.get(i + 1)?;
                match next {
                    'n' => out.push('\n'),
                    't' => out.push('\t'),
                    'r' => out.push('\r'),
                    '"' => out.push('"'),
                    '\\' => out.push('\\'),
                    'u' | 'U' => {
                        let digits = if next == 'u' { 4 } else { 8 };
                        let hex: String = chars.iter().skip(i + 2).take(digits).collect();
                        let code = u32::from_str_radix(&hex, 16).ok()?;
                        out.push(char::from_u32(code)?);
                        i += 2 + digits;
                        continue;
                    }
                    other => out.push(other),
                }
                i += 2;
                continue;
            }
            out.push(c);
            i += 1;
        }
        None
    }

    /// Parse a dotted TOML key into its segments. A quoted
    /// segment is one segment even when it carries a dot, so
    /// `["tool.pytest"]` is never the `[tool.pytest]` table.
    fn toml_key_path(text: &str) -> Option<Vec<String>> {
        let chars: Vec<char> = text.chars().collect();
        let mut segments = Vec::new();
        let mut i = 0;
        loop {
            while chars.get(i).is_some_and(|c| c.is_whitespace()) {
                i += 1;
            }
            match chars.get(i) {
                Some('"') | Some('\'') => {
                    let (segment, next) = Self::toml_string(&chars, i)?;
                    segments.push(segment);
                    i = next;
                }
                Some(_) => {
                    let start = i;
                    while chars
                        .get(i)
                        .is_some_and(|c| c.is_ascii_alphanumeric() || *c == '-' || *c == '_')
                    {
                        i += 1;
                    }
                    if i == start {
                        return None;
                    }
                    segments.push(chars[start..i].iter().collect());
                }
                None => return None,
            }
            while chars.get(i).is_some_and(|c| c.is_whitespace()) {
                i += 1;
            }
            match chars.get(i) {
                None => return Some(segments),
                Some('.') => i += 1,
                Some(_) => return None,
            }
        }
    }

    /// Split one TOML statement into its dotted key and value
    /// at the first top-level `=`.
    fn toml_key_value(statement: &str) -> Option<(Vec<String>, &str)> {
        let chars: Vec<char> = statement.chars().collect();
        let mut depth = 0i32;
        let mut i = 0;
        while i < chars.len() {
            match chars[i] {
                '"' | '\'' => {
                    let (_, next) = Self::toml_string(&chars, i)?;
                    i = next;
                    continue;
                }
                '[' | '{' => depth += 1,
                ']' | '}' => depth -= 1,
                '=' if depth == 0 => {
                    let key: String = chars[..i].iter().collect();
                    let byte_at = statement.char_indices().nth(i).map(|(at, _)| at)?;
                    return Some((Self::toml_key_path(&key)?, statement[byte_at + 1..].trim()));
                }
                _ => {}
            }
            i += 1;
        }
        None
    }

    /// The entries of a TOML inline table value, split at
    /// top-level commas.
    fn toml_inline_table_entries(value: &str) -> Option<Vec<(Vec<String>, String)>> {
        let inner = value.trim().strip_prefix('{')?.strip_suffix('}')?;
        let chars: Vec<char> = inner.chars().collect();
        let mut parts: Vec<String> = Vec::new();
        let mut current = String::new();
        let mut depth = 0i32;
        let mut i = 0;
        while i < chars.len() {
            match chars[i] {
                '"' | '\'' => {
                    let (_, next) = Self::toml_string(&chars, i)?;
                    current.extend(&chars[i..next]);
                    i = next;
                    continue;
                }
                '[' | '{' => depth += 1,
                ']' | '}' => depth -= 1,
                ',' if depth == 0 => {
                    parts.push(std::mem::take(&mut current));
                    i += 1;
                    continue;
                }
                _ => {}
            }
            current.push(chars[i]);
            i += 1;
        }
        if !current.trim().is_empty() {
            parts.push(current);
        }
        let mut entries = Vec::new();
        for part in parts {
            let (key, entry_value) = Self::toml_key_value(part.trim())?;
            entries.push((key, entry_value.to_string()));
        }
        Some(entries)
    }

    /// The strings stated directly in a TOML array value.
    /// Strings nested in an inline table inside the array (a
    /// dependency-group `include-group`) are not requirements.
    fn toml_array_strings(value: &str) -> Vec<String> {
        let chars: Vec<char> = value.chars().collect();
        let mut strings = Vec::new();
        let mut stack: Vec<char> = Vec::new();
        let mut i = 0;
        while i < chars.len() {
            match chars[i] {
                '"' | '\'' => match Self::toml_string(&chars, i) {
                    Some((text, next)) => {
                        if stack.last() == Some(&'[') {
                            strings.push(text);
                        }
                        i = next;
                        continue;
                    }
                    None => break,
                },
                '[' | '{' => stack.push(chars[i]),
                ']' | '}' => {
                    stack.pop();
                }
                _ => {}
            }
            i += 1;
        }
        strings
    }

    /// Whether any `scripts.test` copy in this manifest is a
    /// non-empty string (ADR-257). A free-form value parse
    /// last-wins a repeated `scripts`/`test`, so
    /// `{"scripts":{"test":"jest"},"scripts":{}}` dropped the
    /// test gate silently. These visitors see every copy
    /// (keys decoded, so an escaped spelling counts) and OR
    /// them: ambiguity resolves toward running `npm test`,
    /// which then runs or refuses the manifest in the open,
    /// never toward skipping tests. A malformed manifest, a
    /// non-object manifest/`scripts`, and a non-string `test`
    /// declare nothing, exactly as before.
    fn package_json_declares_test_script(manifest: &str) -> bool {
        use serde::de::{self, IgnoredAny, MapAccess, Visitor};

        /// One `scripts` value: a non-object declares nothing
        /// but must not poison a sibling copy that does.
        struct ScriptsProbe(bool);
        impl<'de> Deserialize<'de> for ScriptsProbe {
            fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
            where
                D: de::Deserializer<'de>,
            {
                struct ScriptsVisitor;
                impl<'de> Visitor<'de> for ScriptsVisitor {
                    type Value = ScriptsProbe;
                    fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
                        f.write_str("a scripts object")
                    }
                    fn visit_map<A>(self, mut map: A) -> Result<ScriptsProbe, A::Error>
                    where
                        A: MapAccess<'de>,
                    {
                        let mut declares = false;
                        while let Some(key) = map.next_key::<String>()? {
                            if key == "test" {
                                let script = map.next_value::<serde_json::Value>()?;
                                declares |= script
                                    .as_str()
                                    .is_some_and(|script| !script.trim().is_empty());
                            } else {
                                map.next_value::<IgnoredAny>()?;
                            }
                        }
                        Ok(ScriptsProbe(declares))
                    }
                    fn visit_bool<E>(self, _value: bool) -> Result<ScriptsProbe, E> {
                        Ok(ScriptsProbe(false))
                    }
                    fn visit_i64<E>(self, _value: i64) -> Result<ScriptsProbe, E> {
                        Ok(ScriptsProbe(false))
                    }
                    fn visit_u64<E>(self, _value: u64) -> Result<ScriptsProbe, E> {
                        Ok(ScriptsProbe(false))
                    }
                    fn visit_f64<E>(self, _value: f64) -> Result<ScriptsProbe, E> {
                        Ok(ScriptsProbe(false))
                    }
                    fn visit_str<E>(self, _value: &str) -> Result<ScriptsProbe, E> {
                        Ok(ScriptsProbe(false))
                    }
                    fn visit_unit<E>(self) -> Result<ScriptsProbe, E> {
                        Ok(ScriptsProbe(false))
                    }
                    fn visit_seq<A>(self, mut seq: A) -> Result<ScriptsProbe, A::Error>
                    where
                        A: de::SeqAccess<'de>,
                    {
                        while seq.next_element::<IgnoredAny>()?.is_some() {}
                        Ok(ScriptsProbe(false))
                    }
                }
                deserializer.deserialize_any(ScriptsVisitor)
            }
        }

        struct ManifestProbe(bool);
        impl<'de> Deserialize<'de> for ManifestProbe {
            fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
            where
                D: de::Deserializer<'de>,
            {
                struct ManifestVisitor;
                impl<'de> Visitor<'de> for ManifestVisitor {
                    type Value = ManifestProbe;
                    fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
                        f.write_str("a package.json object")
                    }
                    fn visit_map<A>(self, mut map: A) -> Result<ManifestProbe, A::Error>
                    where
                        A: MapAccess<'de>,
                    {
                        let mut declares = false;
                        while let Some(key) = map.next_key::<String>()? {
                            if key == "scripts" {
                                declares |= map.next_value::<ScriptsProbe>()?.0;
                            } else {
                                map.next_value::<IgnoredAny>()?;
                            }
                        }
                        Ok(ManifestProbe(declares))
                    }
                }
                deserializer.deserialize_map(ManifestVisitor)
            }
        }

        serde_json::from_str::<ManifestProbe>(manifest)
            .map(|probe| probe.0)
            .unwrap_or(false)
    }

    pub fn guardrails(self) -> Vec<(&'static str, &'static str)> {
        match self {
            LanguageLens::Rust => vec![
                (".unwrap()", "avoid unwrap() in production code"),
                ("panic!(", "avoid panic! in production code"),
                (".expect(", "avoid expect() in production code"),
            ],
            LanguageLens::Python => vec![
                (
                    "except:",
                    "bare except is not allowed; catch a specific exception",
                ),
                (
                    "except Exception: pass",
                    "swallowing exceptions is not allowed",
                ),
                ("eval(", "eval() is not allowed"),
            ],
            LanguageLens::C => vec![
                ("strcpy(", "strcpy() is unsafe; use a bounded copy"),
                ("strcat(", "strcat() is unsafe; use a bounded copy"),
                ("gets(", "gets() is unsafe and removed from modern C"),
                ("sprintf(", "sprintf() is unsafe; use snprintf()"),
                ("system(", "system() is not allowed in production code"),
            ],
            LanguageLens::TypeScript => vec![
                (": any", "avoid the any type"),
                ("@ts-ignore", "do not suppress type errors"),
                ("@ts-nocheck", "do not disable type checking"),
            ],
            LanguageLens::Go => vec![
                ("panic(", "avoid panic in production code"),
                ("_ = err", "do not discard errors"),
            ],
            LanguageLens::Auto => Vec::new(),
        }
    }

    /// Judge guidance appended to the review prompt for this language.
    pub fn judge_note(self) -> &'static str {
        match self {
            LanguageLens::Rust => {
                "Rust: reject unwrap/expect/panic in non-test code, and unsafe without justification."
            }
            LanguageLens::Python => {
                "Python: reject bare except, exception swallowing, eval, and mutable default arguments."
            }
            LanguageLens::C => {
                "C/C++: reject unbounded string functions, unchecked allocation, and pointer arithmetic without bounds."
            }
            LanguageLens::TypeScript => {
                "TypeScript: reject any, ts-ignore/ts-nocheck, and unhandled promise rejections."
            }
            LanguageLens::Go => "Go: reject discarded errors, panics in libraries, and goroutine leaks.",
            LanguageLens::Auto => "Reject placeholders, swallowed errors, and unsafe primitives.",
        }
    }
}

impl fmt::Display for LanguageLens {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for LanguageLens {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" | "detect" => Ok(LanguageLens::Auto),
            "rust" | "rs" => Ok(LanguageLens::Rust),
            "c" | "cpp" | "c++" | "cc" | "clang" => Ok(LanguageLens::C),
            "python" | "py" => Ok(LanguageLens::Python),
            "ts" | "typescript" | "js" | "javascript" | "tsx" | "jsx" => {
                Ok(LanguageLens::TypeScript)
            }
            "go" | "golang" => Ok(LanguageLens::Go),
            other => Err(format!(
                "unknown language `{other}` (expected auto|rust|c|python|ts|go)"
            )),
        }
    }
}

/// Provider-facing reasoning effort, sent as `reasoning_effort` on OpenAI-
/// compatible chat completions. `Auto` omits the field so the router/provider
/// keeps its native default; the other levels trade latency and cost for
/// deeper reasoning.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ReasoningEffort {
    /// Omit `reasoning_effort`; the model decides.
    #[default]
    Auto,
    Minimal,
    Low,
    Medium,
    High,
    XHigh,
}

impl ReasoningEffort {
    pub const ALL: [ReasoningEffort; 6] = [
        ReasoningEffort::Auto,
        ReasoningEffort::Minimal,
        ReasoningEffort::Low,
        ReasoningEffort::Medium,
        ReasoningEffort::High,
        ReasoningEffort::XHigh,
    ];

    /// Model-id classes that reject an explicit `reasoning_effort` outright:
    /// fast-tier models never receive the field. Shared by
    /// `resolve_for_model` and `supported_ladder` so the two never diverge.
    const NO_EFFORT_CLASSES: [&str; 9] = [
        "mini", "nano", "flash", "haiku", "fast", "llama", "mistral", "lite", "small",
    ];

    /// Families that honour `minimal`; elsewhere `Minimal` coerces up to
    /// `Low`, the least effort every reasoning model accepts.
    const MINIMAL_CAPABLE: [&str; 2] = ["gpt-5", "codex"];

    /// Families that honour `xhigh`; elsewhere `XHigh` coerces down to
    /// `High`.
    const XHIGH_CAPABLE: [&str; 5] = ["gpt-5", "codex", "o3", "o4", "opus"];

    /// Whether a model id states one of `classes` as a whole
    /// segment of the model component (after the last `/`, so a
    /// provider prefix naming a class claims nothing). Segments
    /// split on `-`, `_`, `:` and space with dots kept inside, so
    /// `gemini` and `minimax` are never the `mini` class,
    /// `breakfast` is never `fast`, and `notopus` never unlocks
    /// `xhigh`. Family names may carry a version digit (`llama3.1`,
    /// `opus4`), tier words must stand alone, the o-series must
    /// stand alone or carry a dotted version (`o3`, never `o30`),
    /// and `gpt-5` binds the `gpt` segment beside a `5` or `5.x`
    /// segment (never `gpt-55` or `gpt-5x`).
    fn in_class(id: &str, classes: &[&str]) -> bool {
        let model = id.rsplit('/').next().unwrap_or(id);
        let segments: Vec<&str> = model
            .split(['-', '_', ':', ' '])
            .filter(|segment| !segment.is_empty())
            .collect();
        classes.iter().any(|class| match *class {
            "gpt-5" => {
                segments.iter().any(|segment| {
                    *segment == "gpt5"
                        || segment
                            .strip_prefix("gpt5.")
                            .is_some_and(|rest| rest.starts_with(|c: char| c.is_ascii_digit()))
                }) || segments.windows(2).any(|pair| {
                    pair[0] == "gpt"
                        && (pair[1] == "5"
                            || pair[1]
                                .strip_prefix("5.")
                                .is_some_and(|rest| rest.starts_with(|c: char| c.is_ascii_digit())))
                })
            }
            "o3" | "o4" => segments.iter().any(|segment| {
                *segment == *class
                    || segment
                        .strip_prefix(class)
                        .and_then(|rest| rest.strip_prefix('.'))
                        .is_some_and(|rest| rest.starts_with(|c: char| c.is_ascii_digit()))
            }),
            "llama" | "mistral" | "haiku" | "opus" | "codex" => segments.iter().any(|segment| {
                *segment == *class
                    || segment
                        .strip_prefix(class)
                        .is_some_and(|rest| rest.starts_with(|c: char| c.is_ascii_digit()))
            }),
            _ => segments.iter().any(|segment| segment == class),
        })
    }

    pub fn as_str(self) -> &'static str {
        match self {
            ReasoningEffort::Auto => "auto",
            ReasoningEffort::Minimal => "minimal",
            ReasoningEffort::Low => "low",
            ReasoningEffort::Medium => "medium",
            ReasoningEffort::High => "high",
            ReasoningEffort::XHigh => "xhigh",
        }
    }

    /// UI ladder label (Auto / Minimal / Fast / Balanced / Deep / Max).
    pub fn label(self) -> &'static str {
        match self {
            ReasoningEffort::Auto => "Auto",
            ReasoningEffort::Minimal => "Minimal",
            ReasoningEffort::Low => "Fast",
            ReasoningEffort::Medium => "Balanced",
            ReasoningEffort::High => "Deep",
            ReasoningEffort::XHigh => "Max",
        }
    }

    /// Resolve the requested effort against a concrete model.
    ///
    /// Returns `(wire_level, effective_level)`:
    /// - `wire_level` is the string to put in the request body, or `None` to
    ///   omit the field entirely.
    /// - `effective_level` is what the UI may honestly display; `None` means
    ///   the provider default (Auto) is in charge.
    ///
    /// Fail-closed coercion: fast-tier models (mini/nano/flash/haiku/llama/
    /// mistral classes) reject explicit effort, and some models reject
    /// `reasoning_effort` combined with tools, so both cases omit the field.
    /// `Minimal` is only honoured by the newest OpenAI families; elsewhere
    /// it coerces up to `Low`. `XHigh` is only advertised by the newest
    /// reasoning families; elsewhere it coerces down to `High`.
    pub fn resolve_for_model(
        self,
        model_id: &str,
        has_tools: bool,
    ) -> (Option<&'static str>, Option<ReasoningEffort>) {
        if self == ReasoningEffort::Auto {
            return (None, None);
        }
        let id = model_id.to_ascii_lowercase();
        if has_tools || Self::in_class(&id, &Self::NO_EFFORT_CLASSES) {
            return (None, None);
        }
        let effective = match self {
            ReasoningEffort::Minimal if !Self::in_class(&id, &Self::MINIMAL_CAPABLE) => {
                ReasoningEffort::Low
            }
            ReasoningEffort::XHigh if !Self::in_class(&id, &Self::XHIGH_CAPABLE) => {
                ReasoningEffort::High
            }
            other => other,
        };
        (Some(effective.as_str()), Some(effective))
    }

    /// The effort a role actually runs at (ADR-109): an explicit
    /// configured level wins; `Auto` sizes by role — Low for the
    /// bounded-JSON planner roles, Auto (provider default) for
    /// the rest. Auto used to omit `reasoning_effort` entirely,
    /// and live dogfood showed reasoning models burning 60 KB of
    /// reasoning on a 12 KB coder prompt and timing out, while
    /// the same task at low effort answered in seconds. Low, not
    /// Medium, even for Boss: one upstream 502s on `medium` while
    /// answering `low` in ~1 s, and a bounded plan needs no deep
    /// trace. Shared by the planner and the doctor probe
    /// (ADR-141) so the probe sends the wire a run sends;
    /// `resolve_for_model` still omits the field for model
    /// classes that reject it.
    pub fn role_default(role: &str, configured: ReasoningEffort) -> ReasoningEffort {
        if configured != ReasoningEffort::Auto {
            return configured;
        }
        match role {
            "boss" | "code" | "debug" | "judge" | "finder" => ReasoningEffort::Low,
            _ => ReasoningEffort::Auto,
        }
    }

    /// The explicit levels a model supports, in ladder order, excluding
    /// `Auto` (which is always available: it just omits the field). This is
    /// the single source of truth UIs use to build a per-model effort
    /// ladder; it derives from the same class tables as `resolve_for_model`,
    /// so what the ladder offers is exactly what resolution honours.
    ///
    /// Fail-closed: fast-tier models support nothing, and unknown or custom
    /// ids get the conservative `[Low, Medium, High]` trio every reasoning
    /// model accepts — never `Minimal` or `XHigh` on a guess.
    pub fn supported_ladder(model_id: &str) -> Vec<ReasoningEffort> {
        let id = model_id.to_ascii_lowercase();
        if Self::in_class(&id, &Self::NO_EFFORT_CLASSES) {
            return Vec::new();
        }
        let mut ladder = Vec::with_capacity(5);
        if Self::in_class(&id, &Self::MINIMAL_CAPABLE) {
            ladder.push(ReasoningEffort::Minimal);
        }
        ladder.extend([
            ReasoningEffort::Low,
            ReasoningEffort::Medium,
            ReasoningEffort::High,
        ]);
        if Self::in_class(&id, &Self::XHIGH_CAPABLE) {
            ladder.push(ReasoningEffort::XHigh);
        }
        ladder
    }
}

impl fmt::Display for ReasoningEffort {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for ReasoningEffort {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(ReasoningEffort::Auto),
            "minimal" => Ok(ReasoningEffort::Minimal),
            "low" | "fast" => Ok(ReasoningEffort::Low),
            "medium" | "balanced" => Ok(ReasoningEffort::Medium),
            "high" | "deep" => Ok(ReasoningEffort::High),
            "xhigh" | "x-high" | "max" => Ok(ReasoningEffort::XHigh),
            other => Err(format!(
                "unknown effort `{other}` (expected auto|minimal|low|medium|high|xhigh)"
            )),
        }
    }
}

/// The pair selected for one run: execution mode + language lens.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WorkspaceProfile {
    pub mode: ExecutionMode,
    pub language: LanguageLens,
    pub model: Option<String>,
    pub judge_model: Option<String>,
}

impl WorkspaceProfile {
    pub fn new(mode: ExecutionMode, language: LanguageLens) -> Self {
        Self {
            mode,
            language,
            model: None,
            judge_model: None,
        }
    }

    pub fn resolved_language(&self, root: &Path) -> LanguageLens {
        self.language.resolve(root)
    }

    pub fn allows_writes(&self) -> bool {
        self.mode.allows_writes()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mode_accents_are_distinct_and_dark_theme_safe() {
        let accents: Vec<&str> = ExecutionMode::ALL.iter().map(|m| m.accent_hex()).collect();
        assert_eq!(accents.len(), 4);
        assert!(accents.iter().all(|a| a.starts_with('#')));
        for (i, a) in accents.iter().enumerate() {
            assert!(!accents[i + 1..].contains(a), "accents must be distinct");
        }
        assert_eq!(ExecutionMode::Code.accent_hex(), "#F5B800");
        assert_eq!(ExecutionMode::Web.accent_hex(), "#06B6D4");
        assert_eq!(ExecutionMode::Chat.accent_hex(), "#3B82F6");
        assert_eq!(ExecutionMode::Debug.accent_hex(), "#EF4444");
    }

    #[test]
    fn chat_mode_is_read_only() {
        assert!(!ExecutionMode::Chat.allows_writes());
        for mode in [
            ExecutionMode::Code,
            ExecutionMode::Web,
            ExecutionMode::Debug,
        ] {
            assert!(mode.allows_writes(), "{mode} must allow writes");
        }
    }

    #[test]
    fn mode_parsing_accepts_aliases_and_rejects_garbage() {
        assert_eq!("architect".parse(), Ok(ExecutionMode::Chat));
        assert_eq!("website".parse(), Ok(ExecutionMode::Web));
        assert_eq!("AUDIT".parse(), Ok(ExecutionMode::Debug));
        assert!("nope".parse::<ExecutionMode>().is_err());
    }

    #[test]
    fn surface_mode_maps_to_execution_modes_fail_closed() {
        // Chat surface is always the read-only architect mode,
        // whatever writing mode was selected before.
        for selected in ExecutionMode::ALL {
            assert_eq!(
                SurfaceMode::Chat.execution_mode(selected),
                ExecutionMode::Chat
            );
            assert!(!SurfaceMode::Chat.execution_mode(selected).allows_writes());
        }
        // Agent keeps the writing mode; a stale chat selection
        // must not leave the agent surface silently read-only.
        assert_eq!(
            SurfaceMode::Agent.execution_mode(ExecutionMode::Web),
            ExecutionMode::Web
        );
        assert_eq!(
            SurfaceMode::Agent.execution_mode(ExecutionMode::Chat),
            ExecutionMode::Code
        );
        assert_eq!(
            SurfaceMode::from_execution_mode(ExecutionMode::Chat),
            SurfaceMode::Chat
        );
        assert_eq!(
            SurfaceMode::from_execution_mode(ExecutionMode::Debug),
            SurfaceMode::Agent
        );
        assert_eq!("chat".parse(), Ok(SurfaceMode::Chat));
        assert_eq!(" AGENT ".parse(), Ok(SurfaceMode::Agent));
        assert!("code".parse::<SurfaceMode>().is_err());
        assert_eq!(SurfaceMode::Chat.full_label(), "Chat (beta)");
    }

    #[test]
    fn language_auto_detects_rust_manifests() {
        let dir = std::env::temp_dir().join(format!("va_lens_rust_detect-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("Cargo.toml"), "[package]\nname=\"x\"\n").unwrap();
        assert_eq!(LanguageLens::Auto.resolve(&dir), LanguageLens::Rust);
        assert_eq!(
            LanguageLens::Rust.verification_command(&dir),
            "cargo check --all-targets"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn language_detects_python_ts_go_c_by_manifest_and_extension() {
        // ADR-614: no manifest and no counted source file (the
        // fresh empty workspace a stranger inits) resolves to
        // Rust, never Go by census tie-break; a one-each tie
        // keeps manifest precedence order (Rust before Go).
        let dir = std::env::temp_dir().join(format!("va_lens_empty-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        assert_eq!(LanguageLens::Auto.resolve(&dir), LanguageLens::Rust);
        std::fs::write(dir.join("main.rs"), "fn main() {}\n").unwrap();
        std::fs::write(dir.join("main.go"), "package main\n").unwrap();
        assert_eq!(LanguageLens::Auto.resolve(&dir), LanguageLens::Rust);
        let _ = std::fs::remove_dir_all(&dir);
        let cases = [
            ("pyproject.toml", "x = 1", LanguageLens::Python),
            ("package.json", "{}", LanguageLens::TypeScript),
            ("go.mod", "module x", LanguageLens::Go),
            ("CMakeLists.txt", "project(x)", LanguageLens::C),
        ];
        for (file, body, expected) in cases {
            let dir = std::env::temp_dir().join(format!(
                "va_lens_{}-{}",
                expected.as_str(),
                std::process::id()
            ));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).unwrap();
            std::fs::write(dir.join(file), body).unwrap();
            assert_eq!(
                LanguageLens::Auto.resolve(&dir),
                expected,
                "manifest {file} should select {expected:?}"
            );
            let _ = std::fs::remove_dir_all(&dir);
        }
    }

    #[cfg(unix)]
    #[test]
    fn language_census_terminates_on_symlink_cycle_and_caps_entries() {
        // ADR-218: the census followed symlinked dirs with
        // only a file cap, so a cycle (or empty-dir bomb)
        // never terminated and a symlinked tree voted.
        let dir = std::env::temp_dir().join(format!("va_lens_cycle_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let outside = std::env::temp_dir().join(format!("va_lens_outside_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&outside);
        std::fs::create_dir_all(dir.join("src")).unwrap();
        std::fs::create_dir_all(&outside).unwrap();
        std::fs::write(dir.join("src/main.rs"), "fn main() {}\n").unwrap();
        for i in 0..5 {
            std::fs::write(outside.join(format!("mod{i}.py")), "x = 1\n").unwrap();
        }
        // Cycle back to the root, plus a symlinked Python tree.
        std::os::unix::fs::symlink(&dir, dir.join("loop")).unwrap();
        std::os::unix::fs::symlink(&outside, dir.join("pytree")).unwrap();
        std::os::unix::fs::symlink(outside.join("mod0.py"), dir.join("alias.py")).unwrap();
        assert_eq!(
            LanguageLens::Auto.resolve(&dir),
            LanguageLens::Rust,
            "symlinked Python tree must not vote, and the cycle must terminate"
        );
        // Entry cap: a bomb of empty dirs stops at the cap.
        for i in 0..200 {
            std::fs::create_dir_all(dir.join(format!("empty{i}"))).unwrap();
        }
        let (_counts, examined) = LanguageLens::extension_census(&dir, 50);
        assert!(examined <= 51, "examined {examined} past the entry cap");
        let _ = std::fs::remove_dir_all(&dir);
        let _ = std::fs::remove_dir_all(&outside);
    }

    #[test]
    fn language_test_command_table_is_pinned() {
        // ADR-039: the per-lens canonical test commands. Rust and
        // Go always have one; C has none; TypeScript only when a
        // test script exists; Python picks pytest on a pytest
        // signal, else the stdlib runner.
        let dir = std::env::temp_dir().join(format!("va_lens_test_table-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        assert_eq!(
            LanguageLens::Rust.test_command(&dir),
            Some("cargo test".to_string())
        );
        assert_eq!(
            LanguageLens::Go.test_command(&dir),
            Some("go test ./...".to_string())
        );
        assert_eq!(LanguageLens::C.test_command(&dir), None);
        // TypeScript with no manifest: no test runner to call.
        assert_eq!(LanguageLens::TypeScript.test_command(&dir), None);
        // Python with no pytest signal: the stdlib runner.
        assert_eq!(
            LanguageLens::Python.test_command(&dir),
            Some("python -m unittest".to_string())
        );
        // TypeScript with a test script: `npm test`.
        std::fs::write(
            dir.join("package.json"),
            "{\"scripts\":{\"test\":\"jest\",\"build\":\"tsc\"}}",
        )
        .unwrap();
        assert_eq!(
            LanguageLens::TypeScript.test_command(&dir),
            Some("npm test".to_string())
        );
        // …without one: no test gate, even with a manifest.
        std::fs::write(
            dir.join("package.json"),
            "{\"scripts\":{\"build\":\"tsc\"}}",
        )
        .unwrap();
        assert_eq!(LanguageLens::TypeScript.test_command(&dir), None);
        // A malformed manifest fails closed to no test command,
        // never to a guessed one.
        std::fs::write(dir.join("package.json"), "{not json").unwrap();
        assert_eq!(LanguageLens::TypeScript.test_command(&dir), None);
        let _ = std::fs::remove_file(dir.join("package.json"));
        // Python with a pytest signal: pytest, by marker file…
        std::fs::write(dir.join("pytest.ini"), "[pytest]\n").unwrap();
        assert_eq!(
            LanguageLens::Python.test_command(&dir),
            Some("pytest -q".to_string())
        );
        let _ = std::fs::remove_file(dir.join("pytest.ini"));
        // …by conftest.py…
        std::fs::write(dir.join("conftest.py"), "").unwrap();
        assert_eq!(
            LanguageLens::Python.test_command(&dir),
            Some("pytest -q".to_string())
        );
        let _ = std::fs::remove_file(dir.join("conftest.py"));
        // …and by a packaging manifest naming pytest.
        std::fs::write(
            dir.join("pyproject.toml"),
            "[tool.pytest.ini_options]\ntestpaths=[\"tests\"]\n",
        )
        .unwrap();
        assert_eq!(
            LanguageLens::Python.test_command(&dir),
            Some("pytest -q".to_string())
        );
        // A pyproject that never mentions pytest stays unittest.
        std::fs::write(dir.join("pyproject.toml"), "[project]\nname=\"x\"\n").unwrap();
        assert_eq!(
            LanguageLens::Python.test_command(&dir),
            Some("python -m unittest".to_string())
        );
        // Auto resolves like verification_command: a Cargo project
        // gates on `cargo test`, a C project on check alone.
        std::fs::write(dir.join("Cargo.toml"), "[package]\nname=\"x\"\n").unwrap();
        assert_eq!(
            LanguageLens::Auto.test_command(&dir),
            Some("cargo test".to_string())
        );
        let _ = std::fs::remove_file(dir.join("Cargo.toml"));
        let _ = std::fs::remove_file(dir.join("pyproject.toml"));
        std::fs::write(dir.join("Makefile"), "all:\n").unwrap();
        assert_eq!(LanguageLens::Auto.test_command(&dir), None);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn gate_marker_directories_do_not_choose_the_gate_command() {
        // A directory (or any non-file) wearing a manifest name
        // is not a manifest: detect and doctor already require a
        // regular file (ADR-218), but verification_command read
        // mere existence, so a tsconfig.json directory chose the
        // npx tsc gate, a CMakeLists.txt directory shadowed a
        // real Makefile, and a Makefile directory chose make
        // over the compiler check.
        let dir =
            std::env::temp_dir().join(format!("va_lens_gate_marker_shape_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("tsconfig.json")).unwrap();
        assert_eq!(
            LanguageLens::TypeScript.verification_command(&dir),
            "node --check ."
        );
        std::fs::create_dir_all(dir.join("CMakeLists.txt")).unwrap();
        std::fs::write(dir.join("Makefile"), "all:\n").unwrap();
        assert_eq!(LanguageLens::C.verification_command(&dir), "make");
        std::fs::remove_file(dir.join("Makefile")).unwrap();
        std::fs::create_dir_all(dir.join("Makefile")).unwrap();
        assert_eq!(
            LanguageLens::C.verification_command(&dir),
            "cc -fsyntax-only *.c"
        );
        // Honest marker files keep their gates.
        std::fs::remove_dir_all(dir.join("tsconfig.json")).unwrap();
        std::fs::write(dir.join("tsconfig.json"), "{}").unwrap();
        assert_eq!(
            LanguageLens::TypeScript.verification_command(&dir),
            "npx tsc --noEmit"
        );
        std::fs::remove_dir_all(dir.join("CMakeLists.txt")).unwrap();
        std::fs::write(dir.join("CMakeLists.txt"), "project(x)\n").unwrap();
        assert_eq!(
            LanguageLens::C.verification_command(&dir),
            "cmake --build build"
        );
        // The baseline manifest probe reads the same shape:
        // directories named Cargo.toml, go.mod, or package.json
        // earn no baseline, honest files do, and Python needs
        // no manifest at all.
        std::fs::create_dir_all(dir.join("Cargo.toml")).unwrap();
        std::fs::create_dir_all(dir.join("go.mod")).unwrap();
        std::fs::create_dir_all(dir.join("package.json")).unwrap();
        assert!(!LanguageLens::Rust.has_gate_manifest(&dir));
        assert!(!LanguageLens::Go.has_gate_manifest(&dir));
        assert!(LanguageLens::Python.has_gate_manifest(&dir));
        // tsconfig.json is an honest file here, so TypeScript
        // has its manifest even though package.json is a
        // directory; removing it leaves none.
        assert!(LanguageLens::TypeScript.has_gate_manifest(&dir));
        std::fs::remove_file(dir.join("tsconfig.json")).unwrap();
        assert!(!LanguageLens::TypeScript.has_gate_manifest(&dir));
        std::fs::remove_dir_all(dir.join("Cargo.toml")).unwrap();
        std::fs::write(dir.join("Cargo.toml"), "[package]\n").unwrap();
        assert!(LanguageLens::Rust.has_gate_manifest(&dir));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn duplicate_package_json_keys_never_drop_the_test_gate() {
        // ADR-257: the package.json probe parsed into a free-form
        // value, so a repeated `scripts`/`test` last-wins dropped
        // the test gate silently: a manifest declaring `jest`
        // first and an empty (or absent) test script second gated
        // on check alone, a silent pass over tests a reader of
        // the raw manifest can see. Ambiguity must resolve toward
        // running the gate (npm then runs or refuses the manifest
        // in the open), never toward skipping it.
        let dir = std::env::temp_dir().join(format!(
            "va_lens_duplicate_package_json_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let probe = |manifest: &str| {
            std::fs::write(dir.join("package.json"), manifest).unwrap();
            LanguageLens::TypeScript.test_command(&dir)
        };
        // Any copy declaring a non-empty test script keeps the
        // gate, whichever copy a last-wins reader would keep.
        for manifest in [
            r#"{"scripts":{"test":"jest","test":""}}"#,
            r#"{"scripts":{"test":"","test":"jest"}}"#,
            r#"{"scripts":{"test":"jest"},"scripts":{}}"#,
            r#"{"scripts":{},"scripts":{"test":"jest"}}"#,
            r#"{"scripts":{"test":"jest"},"scripts":"not-an-object"}"#,
            // Escaped spellings decode to the same key.
            r#"{"scr\u0069pts":{"test":"jest"},"scripts":{}}"#,
            r#"{"scripts":{"te\u0073t":"jest","test":""}}"#,
            // A duplicate unrelated field does not drop a clean
            // test script either.
            r#"{"name":"a","name":"b","scripts":{"test":"jest"}}"#,
        ] {
            assert_eq!(
                probe(manifest),
                Some("npm test".to_string()),
                "gate dropped for {manifest}"
            );
        }
        // No copy declares a test script: still no gate, exactly
        // as a clean manifest without one.
        for manifest in [
            r#"{"scripts":{"build":"tsc","build":"tsc -b"}}"#,
            r#"{"scripts":{"test":""},"scripts":{}}"#,
            r#"{"name":"a","name":"b"}"#,
            // Key-shaped text inside a string is content.
            r#"{"description":"\"scripts\":{\"test\":\"jest\"}"}"#,
        ] {
            assert_eq!(probe(manifest), None, "gate invented for {manifest}");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn python_pytest_gate_binds_declared_signals_not_mentions() {
        // ADR-327: python_uses_pytest read a `pytest` substring
        // anywhere in pyproject.toml / setup.cfg, so a comment, a
        // description, a keyword, or a lookalike package name
        // chose the pytest gate for a unittest project, while a
        // capitalised PyTest dependency and a requirements.txt
        // declaration were missed and plain-function tests were
        // silently skipped by the unittest gate.
        let dir =
            std::env::temp_dir().join(format!("va_lens_pytest_signal_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let probe = |file: &str, body: &str| {
            for name in ["pyproject.toml", "setup.cfg", "requirements.txt"] {
                let _ = std::fs::remove_file(dir.join(name));
            }
            std::fs::write(dir.join(file), body).unwrap();
            LanguageLens::Python.test_command(&dir)
        };
        let unittest = Some("python -m unittest".to_string());
        let pytest = Some("pytest -q".to_string());
        // Mentions and lookalikes declare nothing.
        for (file, body) in [
            ("pyproject.toml", "# we do not use pytest here\n[project]\nname = \"x\"\n"),
            ("pyproject.toml", "[project]\nname = \"pytest-helper\"\ndescription = \"a pytest alternative\"\nkeywords = [\"pytest\"]\n"),
            ("pyproject.toml", "[project]\nname = \"x\"\ndescription = \"\"\"\n[tool.pytest.ini_options]\n\"\"\"\n"),
            ("pyproject.toml", "[project]\nname = \"x\"\ndependencies = [\"my-pytest\", \"pytestx\", \"notpytest\"]\n"),
            ("pyproject.toml", "[build-system]\nrequires = [\"pytest\"]\n"),
            ("setup.cfg", "[metadata]\nname = x\ndescription = pytest alternative\n"),
            ("setup.cfg", "[metadata]\nname = x\nlong_description =\n    [tool:pytest]\n    testpaths = tests\n"),
            ("requirements.txt", "# pytest goes here one day\nrequests\n"),
            ("requirements.txt", "my-pytest\npytestx\n"),
        ] {
            assert_eq!(probe(file, body), unittest, "mention claimed the gate: {file} {body:?}");
        }
        // Declared signals keep the pytest gate, in every honest
        // spelling a packaging manifest uses.
        for (file, body) in [
            ("pyproject.toml", "[tool.pytest.ini_options]\ntestpaths = [\"tests\"]\n"),
            ("pyproject.toml", "[tool.\"pytest\".ini_options]\ntestpaths = [\"tests\"]\n"),
            ("pyproject.toml", "[project]\nname = \"x\"\ndependencies = [\n    \"PyTest>=8\", # the runner\n]\n"),
            ("pyproject.toml", "[project.optional-dependencies]\ntest = [\"pytest[testing]\"]\n"),
            ("pyproject.toml", "[dependency-groups]\ndev = [{include-group = \"lint\"}, \"pytest-cov\"]\n"),
            ("pyproject.toml", "[tool.poetry.dependencies]\npython = \"^3.11\"\npytest = \"^8\"\n"),
            ("pyproject.toml", "[tool.poetry.group.dev.dependencies]\npytest = \"^8\"\n"),
            ("pyproject.toml", "project = {name = \"x\", dependencies = [\"pytest @ https://example.invalid/pytest.whl\"]}\n"),
            ("pyproject.toml", "[tool.uv]\ndev-dependencies = [\"pytest\"]\n"),
            ("setup.cfg", "[tool:pytest]\ntestpaths = tests\n"),
            ("setup.cfg", "[options]\ninstall_requires =\n    requests\n    pytest>=8\n"),
            ("setup.cfg", "[options.extras_require]\ntest =\n    pytest\n"),
            ("requirements.txt", "requests\nPyTest>=8\n"),
            ("requirements.txt", "-e git+https://example.invalid/repo#egg=pytest\n"),
        ] {
            assert_eq!(probe(file, body), pytest, "declared signal missed: {file} {body:?}");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn language_guardrails_match_the_required_rules() {
        assert!(LanguageLens::Rust
            .guardrails()
            .iter()
            .any(|(p, _)| *p == ".unwrap()"));
        assert!(LanguageLens::Python
            .guardrails()
            .iter()
            .any(|(p, _)| *p == "except:"));
        assert!(LanguageLens::C
            .guardrails()
            .iter()
            .any(|(p, _)| *p == "strcpy("));
        assert!(LanguageLens::TypeScript
            .guardrails()
            .iter()
            .any(|(p, _)| *p == ": any"));
        assert!(LanguageLens::Go
            .guardrails()
            .iter()
            .any(|(p, _)| *p == "panic("));
    }

    #[test]
    fn language_parsing_accepts_cpp_and_golang() {
        assert_eq!("cpp".parse(), Ok(LanguageLens::C));
        assert_eq!("golang".parse(), Ok(LanguageLens::Go));
        assert_eq!("javascript".parse(), Ok(LanguageLens::TypeScript));
    }

    #[test]
    fn effort_parsing_accepts_wire_and_ui_names_and_rejects_garbage() {
        assert_eq!("auto".parse(), Ok(ReasoningEffort::Auto));
        assert_eq!("minimal".parse(), Ok(ReasoningEffort::Minimal));
        assert_eq!("low".parse(), Ok(ReasoningEffort::Low));
        assert_eq!("fast".parse(), Ok(ReasoningEffort::Low));
        assert_eq!("balanced".parse(), Ok(ReasoningEffort::Medium));
        assert_eq!("deep".parse(), Ok(ReasoningEffort::High));
        assert_eq!("XHIGH".parse(), Ok(ReasoningEffort::XHigh));
        assert_eq!("max".parse(), Ok(ReasoningEffort::XHigh));
        assert!("ultra".parse::<ReasoningEffort>().is_err());
        assert!("".parse::<ReasoningEffort>().is_err());
    }

    #[test]
    fn effort_wire_strings_and_labels_match_the_ladder() {
        let wire: Vec<&str> = ReasoningEffort::ALL.iter().map(|e| e.as_str()).collect();
        assert_eq!(
            wire,
            vec!["auto", "minimal", "low", "medium", "high", "xhigh"]
        );
        let labels: Vec<&str> = ReasoningEffort::ALL.iter().map(|e| e.label()).collect();
        assert_eq!(
            labels,
            vec!["Auto", "Minimal", "Fast", "Balanced", "Deep", "Max"]
        );
        assert_eq!(ReasoningEffort::default(), ReasoningEffort::Auto);
        for effort in ReasoningEffort::ALL {
            assert_eq!(effort.to_string().parse(), Ok(effort));
            let json = serde_json::to_string(&effort).unwrap();
            assert_eq!(json, format!("\"{}\"", effort.as_str()));
            assert_eq!(
                serde_json::from_str::<ReasoningEffort>(&json).unwrap(),
                effort
            );
        }
    }

    #[test]
    fn effort_auto_always_omits_the_field() {
        for model in ["gpt-5.2-codex", "claude-opus-4.6", "gpt-4o-mini", ""] {
            assert_eq!(
                ReasoningEffort::Auto.resolve_for_model(model, false),
                (None, None)
            );
        }
    }

    #[test]
    fn effort_passes_through_on_reasoning_models() {
        assert_eq!(
            ReasoningEffort::High.resolve_for_model("claude-sonnet-4.6", false),
            (Some("high"), Some(ReasoningEffort::High))
        );
        assert_eq!(
            ReasoningEffort::Low.resolve_for_model("gpt-5.2", false),
            (Some("low"), Some(ReasoningEffort::Low))
        );
        assert_eq!(
            ReasoningEffort::XHigh.resolve_for_model("gpt-5.2-codex", false),
            (Some("xhigh"), Some(ReasoningEffort::XHigh))
        );
        assert_eq!(
            ReasoningEffort::XHigh.resolve_for_model("claude-opus-4.6", false),
            (Some("xhigh"), Some(ReasoningEffort::XHigh))
        );
    }

    #[test]
    fn effort_xhigh_coerces_down_when_unsupported() {
        assert_eq!(
            ReasoningEffort::XHigh.resolve_for_model("claude-sonnet-4.6", false),
            (Some("high"), Some(ReasoningEffort::High))
        );
        assert_eq!(
            ReasoningEffort::XHigh.resolve_for_model("deepseek-r1", false),
            (Some("high"), Some(ReasoningEffort::High))
        );
    }

    #[test]
    fn effort_minimal_only_survives_on_capable_families() {
        // GPT-5 / Codex honour minimal on the wire.
        assert_eq!(
            ReasoningEffort::Minimal.resolve_for_model("gpt-5.5", false),
            (Some("minimal"), Some(ReasoningEffort::Minimal))
        );
        assert_eq!(
            ReasoningEffort::Minimal.resolve_for_model("gpt-5.2-codex", false),
            (Some("minimal"), Some(ReasoningEffort::Minimal))
        );
        // Everywhere else minimal coerces up to low, never down to omission.
        assert_eq!(
            ReasoningEffort::Minimal.resolve_for_model("claude-sonnet-4.6", false),
            (Some("low"), Some(ReasoningEffort::Low))
        );
        assert_eq!(
            ReasoningEffort::Minimal.resolve_for_model("some-custom-model", false),
            (Some("low"), Some(ReasoningEffort::Low))
        );
        // Fast-tier models still omit the field entirely.
        assert_eq!(
            ReasoningEffort::Minimal.resolve_for_model("gpt-4o-mini", false),
            (None, None)
        );
    }

    #[test]
    fn effort_ladder_is_empty_for_fast_tier_models() {
        for model in ["claude-haiku-4.5", "llama-3.3-70b", "gemini-2.5-flash"] {
            assert!(
                ReasoningEffort::supported_ladder(model).is_empty(),
                "{model} must offer no explicit levels"
            );
        }
        // "gpt-5-mini" names both a capable family and the mini class;
        // the no-effort class wins, fail-closed.
        assert!(ReasoningEffort::supported_ladder("gpt-5-mini").is_empty());
    }

    #[test]
    fn effort_ladder_matches_each_models_capabilities() {
        use ReasoningEffort::{High, Low, Medium, Minimal, XHigh};
        // GPT-5 family: the full ladder, minimal through xhigh.
        assert_eq!(
            ReasoningEffort::supported_ladder("gpt-5.5"),
            vec![Minimal, Low, Medium, High, XHigh]
        );
        // Opus honours xhigh but not minimal.
        assert_eq!(
            ReasoningEffort::supported_ladder("claude-opus-4.6"),
            vec![Low, Medium, High, XHigh]
        );
        // Unknown / custom ids get the conservative trio, nothing guessed.
        assert_eq!(
            ReasoningEffort::supported_ladder("some-custom-model"),
            vec![Low, Medium, High]
        );
        assert_eq!(
            ReasoningEffort::supported_ladder("claude-sonnet-4.6"),
            vec![Low, Medium, High]
        );
    }

    #[test]
    fn effort_ladder_agrees_with_resolution() {
        // Every offered level resolves to itself or a neighbour inside the
        // same ladder; every level outside the ladder coerces into it (or
        // omits, for Auto). The ladder and the resolver share class tables,
        // so this must hold for any id.
        for model in [
            "gpt-5.5",
            "claude-opus-4.6",
            "claude-sonnet-4.6",
            "some-custom-model",
            "deepseek-r1",
        ] {
            let ladder = ReasoningEffort::supported_ladder(model);
            assert!(!ladder.is_empty(), "{model} should offer levels");
            for effort in ReasoningEffort::ALL {
                let (_, effective) = effort.resolve_for_model(model, false);
                match effective {
                    None => assert_eq!(effort, ReasoningEffort::Auto),
                    Some(level) => assert!(
                        ladder.contains(&level),
                        "{model}: resolved {level} must be on its ladder {ladder:?}"
                    ),
                }
            }
            for level in &ladder {
                let (_, effective) = level.resolve_for_model(model, false);
                assert_eq!(
                    effective,
                    Some(*level),
                    "{model}: {level} must resolve to itself"
                );
            }
        }
    }

    #[test]
    fn effort_omitted_on_fast_tier_models_and_tool_conflicts() {
        for model in [
            "gpt-4o-mini",
            "gemini-2.5-flash",
            "gemini-2.5-nano",
            "claude-haiku-4.5",
            "llama-3.3-70b",
            "mistral-large",
        ] {
            assert_eq!(
                ReasoningEffort::High.resolve_for_model(model, false),
                (None, None),
                "{model} must not receive explicit reasoning_effort"
            );
        }
        assert_eq!(
            ReasoningEffort::Medium.resolve_for_model("gpt-5.2", true),
            (None, None),
            "tools + explicit effort must fail closed"
        );
    }

    #[test]
    fn effort_classes_bind_whole_segments_not_substrings() {
        use ReasoningEffort::{High, Low, Medium, Minimal, XHigh};
        // A class name buried inside a longer word is not the class:
        // gemini and minimax merely contain "mini", breakfast contains
        // "fast", satellite contains "lite", and a provider prefix
        // naming a class says nothing about the model after the slash.
        // These keep the conservative trio and honour explicit effort.
        for model in [
            "gemini-2.5-pro",
            "minimax-m2",
            "breakfast-1",
            "satellite-1",
            "flashlight-1",
            "smalltalk-1",
            "notllama-1",
            "mini/strong-model",
            "opus/strong-model",
            "gpt-5/strong-model",
        ] {
            assert_eq!(
                ReasoningEffort::supported_ladder(model),
                vec![Low, Medium, High],
                "{model} must not claim a class by substring"
            );
            assert_eq!(
                High.resolve_for_model(model, false),
                (Some("high"), Some(High)),
                "{model} must honour explicit effort"
            );
        }
        // Capable-family lookalikes never unlock minimal or xhigh:
        // the wire would carry a level the model never advertised.
        for model in [
            "notopus-1",
            "mycodexclone",
            "notgpt-5clone",
            "gpt-55",
            "gpt-5x",
            "foo3bar",
            "o30",
            "codexclone-1",
        ] {
            assert_eq!(
                ReasoningEffort::supported_ladder(model),
                vec![Low, Medium, High],
                "{model} must not claim a capable family by substring"
            );
            assert_eq!(
                XHigh.resolve_for_model(model, false),
                (Some("high"), Some(High)),
                "{model} xhigh must coerce down"
            );
            assert_eq!(
                Minimal.resolve_for_model(model, false),
                (Some("low"), Some(Low)),
                "{model} minimal must coerce up"
            );
        }
        // Honest spellings keep their classes: routed ids, versioned
        // families, underscore separators, and the o-series.
        for model in [
            "openai/gpt-4o-mini",
            "google/gemini-2.5-flash",
            "meta-llama/llama-3.3-70b",
            "llama3.1-8b",
            "mistral_large",
            "claude_haiku_4.5",
            "gpt-5-mini",
            "o3-mini",
            "o4-mini",
        ] {
            assert!(
                ReasoningEffort::supported_ladder(model).is_empty(),
                "{model} is fast-tier and must offer no explicit levels"
            );
        }
        assert_eq!(
            ReasoningEffort::supported_ladder("openai/gpt-5.2"),
            vec![Minimal, Low, Medium, High, XHigh]
        );
        assert_eq!(
            ReasoningEffort::supported_ladder("gpt-5.2-codex"),
            vec![Minimal, Low, Medium, High, XHigh]
        );
        assert_eq!(
            ReasoningEffort::supported_ladder("codex-mini-latest"),
            Vec::<ReasoningEffort>::new(),
            "the mini class still wins over the codex family"
        );
        assert_eq!(
            ReasoningEffort::supported_ladder("anthropic/claude-opus-4.6"),
            vec![Low, Medium, High, XHigh]
        );
        assert_eq!(
            ReasoningEffort::supported_ladder("o3"),
            vec![Low, Medium, High, XHigh]
        );
        assert_eq!(
            ReasoningEffort::supported_ladder("o4"),
            vec![Low, Medium, High, XHigh]
        );
    }
}
