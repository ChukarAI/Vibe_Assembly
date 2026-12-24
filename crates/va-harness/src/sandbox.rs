//! Sandboxed verification executor.
//!
//! Provides confined command execution for verification and tools:
//! * Configurable wall-clock timeouts.
//! * Working-directory confinement (prevents command execution outside workspace root).
//! * Environment sanitization (clears untrusted vars; passes whitelisted toolchain vars).
//! * Bounded stdout/stderr capture (prevents memory blowout from chatty processes).

use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::time::Duration;

use va_core::sandbox::SandboxMode;

#[derive(Debug, Clone)]
pub struct SandboxConfig {
    /// Workspace root that confines execution.
    pub root: PathBuf,
    /// Wall-clock timeout for the command.
    pub timeout: Duration,
    /// Maximum bytes of stdout/stderr to capture before truncating.
    pub max_output_bytes: usize,
    /// Whitelisted environment variables passed through to the child process.
    pub env_whitelist: Vec<String>,
    /// Confinement mode (ADR-095). Default workspace-write:
    /// confined where the platform probe passes, unconfined with
    /// a structured note in the result where it does not.
    pub mode: SandboxMode,
}

impl SandboxConfig {
    pub fn default_for(root: &Path) -> Self {
        Self {
            root: root.to_path_buf(),
            // Compile-style verification (cargo check, tsc, cmake) routinely
            // exceeds 30s on a cold workspace; a short default turns healthy
            // builds into false verification failures.
            timeout: Duration::from_secs(300),
            max_output_bytes: 64 * 1024,
            // ADR-087 allowlist (va_core::env_allowlisted is the
            // authority; this list may only narrow it). `LC_*`
            // is the locale family. RUST_LOG / processor / OS
            // vars the old list passed are stripped now: ambient
            // config must not reshape a verification command.
            env_whitelist: vec![
                "PATH".into(),
                "HOME".into(),
                "TMPDIR".into(),
                "LANG".into(),
                "LC_*".into(),
                "CARGO_HOME".into(),
                "RUSTUP_HOME".into(),
                "SYSTEMROOT".into(),
                "SYSTEMDRIVE".into(),
                "WINDIR".into(),
                "COMSPEC".into(),
                "PATHEXT".into(),
                "TEMP".into(),
                "TMP".into(),
                "USERPROFILE".into(),
                // The Assembly nesting-depth guard (agent runs): a
                // verification command must inherit the depth of the run
                // that spawned it, or a nested `vibe-assembly` call from
                // inside a run would look like a fresh top-level call.
                // Guard state, not config or a credential (ADR-087).
                "VIBE_ASSEMBLY_DEPTH".into(),
            ],
            mode: SandboxMode::default(),
        }
    }

    pub fn with_mode(mut self, mode: SandboxMode) -> Self {
        self.mode = mode;
        self
    }

    pub fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout;
        self
    }

    pub fn with_max_output_bytes(mut self, bytes: usize) -> Self {
        self.max_output_bytes = bytes;
        self
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SandboxResult {
    pub success: bool,
    pub exit_code: Option<i32>,
    pub stdout: String,
    pub stderr: String,
    pub timed_out: bool,
    pub duration: Duration,
    /// What confinement actually applied (ADR-095): e.g.
    /// `workspace-write via bwrap`, or the honest reason none
    /// did. Never claims confinement that was not enforced.
    pub confinement: String,
}

#[derive(Debug)]
pub enum SandboxError {
    OutsideRoot {
        path: PathBuf,
        root: PathBuf,
    },
    /// The command never started (ADR-169): the shell or
    /// sandbox wrapper binary is missing, or the working
    /// directory is gone. Program and cwd ride along so the
    /// operator sees which spawn failed, not a bare os error.
    SpawnFailed {
        program: String,
        cwd: PathBuf,
        source: std::io::Error,
    },
    Io(std::io::Error),
    /// ADR-384: a stated empty command never runs. An empty
    /// shell exits 0, so executing it manufactured a passed
    /// verification at every caller that did not pre-refuse
    /// its own stated command.
    EmptyCommand,
}

impl std::fmt::Display for SandboxError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            SandboxError::OutsideRoot { path, root } => {
                write!(
                    f,
                    "confinement violation: path `{}` is outside workspace root `{}`",
                    path.display(),
                    root.display()
                )
            }
            SandboxError::SpawnFailed {
                program,
                cwd,
                source,
            } => write!(
                f,
                "failed to spawn `{program}` in `{}`: {source}; the command did not run — check the workspace directory still exists and the shell/sandbox binary is installed",
                cwd.display()
            ),
            SandboxError::Io(e) => write!(f, "io error: {e}"),
            SandboxError::EmptyCommand => write!(
                f,
                "the command is empty; pass a non-empty verification command, an empty command verifies nothing"
            ),
        }
    }
}

impl std::error::Error for SandboxError {}

pub struct SandboxExecutor {
    config: SandboxConfig,
}

impl SandboxExecutor {
    pub fn new(config: SandboxConfig) -> Self {
        Self { config }
    }

    /// The configured per-command timeout, for callers that
    /// size a bound of their own against it (ADR-129).
    pub fn config_timeout(&self) -> Duration {
        self.config.timeout
    }

    /// Check if target_dir is strictly inside config.root.
    pub fn check_confinement(&self, target_dir: &Path) -> Result<PathBuf, SandboxError> {
        let canonical_root = self
            .config
            .root
            .canonicalize()
            .unwrap_or_else(|_| self.config.root.clone());
        let canonical_target = target_dir
            .canonicalize()
            .unwrap_or_else(|_| target_dir.to_path_buf());

        if canonical_target.starts_with(&canonical_root) {
            Ok(canonical_target)
        } else {
            Err(SandboxError::OutsideRoot {
                path: target_dir.to_path_buf(),
                root: self.config.root.clone(),
            })
        }
    }

    /// Execute a command line in cwd, confined and bounded
    /// by the configured timeout.
    pub fn execute(
        &self,
        command: &str,
        cwd: Option<&Path>,
    ) -> Result<SandboxResult, SandboxError> {
        self.execute_with_timeout(command, cwd, self.config.timeout)
    }

    /// Execute with a caller-chosen wall-clock bound instead
    /// of the configured timeout (ADR-129): the gate-baseline
    /// capture sizes each command to the run deadline's
    /// remaining budget, so a cold capture can never eat the
    /// whole segment. The bound is real even when the command
    /// spawns grandchildren (`cargo test` under `sh`): the
    /// child runs in its own process group, a timeout kills
    /// the group, and output collection waits only a bounded
    /// grace for pipes a surviving grandchild still holds —
    /// joining the drain threads unboundedly is how a 300 s
    /// timeout produced a 1,381 s baseline capture (wave 43).
    pub fn execute_with_timeout(
        &self,
        command: &str,
        cwd: Option<&Path>,
        timeout: Duration,
    ) -> Result<SandboxResult, SandboxError> {
        // ADR-384: refuse before any spawn; see EmptyCommand.
        if command.trim().is_empty() {
            return Err(SandboxError::EmptyCommand);
        }
        let work_dir = match cwd {
            Some(d) => self.check_confinement(d)?,
            None => self.config.root.clone(),
        };

        let start = std::time::Instant::now();

        // ADR-095: probe-then-wrap. `confinement` states what
        // actually applied; on any platform/probe failure the
        // command runs as before and the note says so.
        let (argv, confinement) = self.wrap(command, &work_dir);
        let mut cmd = std::process::Command::new(&argv[0]);
        // Verification commands are captured through pipes and bounded by
        // the sandbox timeout — never interactive, so never a console.
        va_core::quiet_command(&mut cmd);
        cmd.args(&argv[1..]);
        cmd.current_dir(&work_dir);

        // Sanitize environment (ADR-087): clear all, pass only
        // allowlisted vars the whitelist also names (an entry
        // ending in `*` is a prefix, e.g. `LC_*`). The whitelist
        // may narrow the allowlist, never widen it: a caller
        // listing a credential var still cannot pass it through.
        cmd.env_clear();
        for (name, value) in std::env::vars_os() {
            let name_text = name.to_string_lossy();
            if !va_core::env_allowlisted(&name_text) {
                continue;
            }
            let whitelisted =
                self.config
                    .env_whitelist
                    .iter()
                    .any(|entry| match entry.strip_suffix('*') {
                        Some(prefix) => name_text
                            .to_ascii_uppercase()
                            .starts_with(&prefix.to_ascii_uppercase()),
                        None => entry.eq_ignore_ascii_case(&name_text),
                    });
            // ADR-222: a relative/empty path base (HOME,
            // CARGO_HOME, TMPDIR, COMSPEC, ...) resolves
            // inside the workspace cwd; it never reaches
            // the gate child. PATH is never copied verbatim
            // either: only child_path() below may set it, so
            // an all-relative inherited PATH cannot survive
            // by child_path() coming back empty.
            if whitelisted
                && !name_text.eq_ignore_ascii_case("PATH")
                && va_core::child_env_value_allowed(&name_text, &value)
            {
                cmd.env(name, value);
            }
        }
        // ADR-168: gate children run with the augmented child
        // PATH (inherited entries plus existing toolchain bin
        // directories), so a launcher whose PATH lacks
        // ~/.cargo/bin cannot strand `cargo test` at
        // `cargo: not found`. The whitelist still governs: a
        // caller that narrows PATH out gets no PATH at all.
        if self
            .config
            .env_whitelist
            .iter()
            .any(|entry| entry.eq_ignore_ascii_case("PATH"))
        {
            let path = va_core::child_path();
            if !path.is_empty() {
                cmd.env("PATH", path);
            }
        }

        // ADR-109: point gate children at a dead Router
        // endpoint. The gate runs while the real Router is up
        // (the run needs it), so tests that assert
        // router-unreachable behaviour failed inside the gate
        // and the debug loop burned the whole step cap fixing
        // failures the change never caused (wave-23 dogfood:
        // check passed, `cargo test` failed on router-online
        // tests, 37 verifications, step cap). Port 9 (discard)
        // is closed on any sane host; the values carry no
        // credential and are set after the scrub.
        cmd.env("VIBE_ROUTER_HOST", "127.0.0.1");
        cmd.env("VIBE_ROUTER_PORT", "9");

        if confinement.contains("via bwrap") || confinement.contains("via sandbox-exec") {
            // The ambient TMPDIR may point outside the writable
            // set; give the confined child the private tmp. After
            // the scrub above, or env_clear would wipe it.
            cmd.env("TMPDIR", "/tmp");
        }
        // ADR-230: stdin is null, never inherited. This
        // process's stdin is the MCP protocol pipe under the
        // server, the operator's next chat line in the REPL,
        // and the terminal in the CLI: a verification command
        // reading stdin stole protocol frames or keystrokes,
        // or hung on a prompt until the gate timeout. A gate
        // command that needs input gets EOF, stated by its
        // own failure, instead of somebody else's stream.
        cmd.stdin(std::process::Stdio::null());
        cmd.stdout(std::process::Stdio::piped());
        cmd.stderr(std::process::Stdio::piped());
        // ADR-129: own process group on Unix, so a timeout can
        // kill the whole tree (shell + cargo + test binaries),
        // not just the shell whose grandchildren then hold the
        // output pipes open past the bound. The shared helper
        // (ADR-233) is the one statement of that shape.
        va_core::own_process_group(&mut cmd);

        let mut child = cmd.spawn().map_err(|source| SandboxError::SpawnFailed {
            program: argv[0].clone(),
            cwd: work_dir.clone(),
            source,
        })?;
        // ADR-234: Ctrl+C / SIGTERM to Assembly kills the
        // gate tree instead of orphaning it in its own
        // process group past the operator's stop.
        let _tree_guard = va_core::guard_child_tree(&child);

        // Drain both pipes concurrently while the child runs. Reading only
        // after exit deadlocks any command that outwrites the OS pipe buffer
        // (~4-64KB): the child blocks on write, never exits, and gets killed
        // as a "timeout" even though it was healthy. Keep the first
        // max_output_bytes and discard the rest so capture stays bounded.
        let max = self.config.max_output_bytes;
        let out_drain = child.stdout.take().map(|pipe| spawn_drain(pipe, max));
        let err_drain = child.stderr.take().map(|pipe| spawn_drain(pipe, max));
        // Bounded collection (ADR-129): after the child exits
        // or is killed, pipes normally reach EOF at once; a
        // grandchild that outlives the child can hold them
        // open indefinitely, so collection waits a short grace
        // and then snapshots what arrived. The drain threads
        // are detached and end when the pipes finally close.
        let collect = |drain: &Option<std::sync::Arc<std::sync::Mutex<DrainState>>>| -> Vec<u8> {
            match drain {
                Some(state) => collect_drain(state, max, Duration::from_secs(1)),
                None => Vec::new(),
            }
        };

        loop {
            match child.try_wait() {
                Ok(Some(status)) => {
                    let stdout_buf = collect(&out_drain);
                    let stderr_buf = collect(&err_drain);
                    let stdout = truncate_output(&stdout_buf, self.config.max_output_bytes);
                    let stderr = truncate_output(&stderr_buf, self.config.max_output_bytes);

                    return Ok(SandboxResult {
                        success: status.success(),
                        exit_code: status.code(),
                        stdout,
                        stderr,
                        timed_out: false,
                        duration: start.elapsed(),
                        confinement: confinement.clone(),
                    });
                }
                Ok(None) => {
                    if start.elapsed() >= timeout {
                        va_core::kill_child_tree(&mut child);
                        let _ = child.wait();
                        // The group kill closes the pipes in the
                        // normal case; collection is bounded
                        // either way (ADR-129).
                        let stdout_buf = collect(&out_drain);
                        let stderr_buf = collect(&err_drain);
                        return Ok(SandboxResult {
                            success: false,
                            exit_code: None,
                            stdout: truncate_output(&stdout_buf, self.config.max_output_bytes),
                            stderr: format!(
                                "Command timed out after {:?}\n{}",
                                timeout,
                                truncate_output(&stderr_buf, self.config.max_output_bytes)
                            ),
                            timed_out: true,
                            duration: start.elapsed(),
                            confinement: confinement.clone(),
                        });
                    }
                    std::thread::sleep(Duration::from_millis(30));
                }
                Err(e) => {
                    // ADR-233: a wait failure is not a
                    // licence to leave the tree running.
                    va_core::kill_child_tree(&mut child);
                    let _ = child.wait();
                    return Err(SandboxError::Io(e));
                }
            }
        }
    }
}

impl SandboxExecutor {
    /// Build the argv for `command` under the configured mode,
    /// plus the confinement note for the result. External
    /// binaries only (bwrap on Linux, sandbox-exec on macOS),
    /// functionally probed once per process with `true` under a
    /// read-only profile — a binary that exists but cannot
    /// enforce (container without user namespaces, rustup-style
    /// shim) fails the probe and confinement is not claimed.
    /// Windows: no-op with an honest note.
    fn wrap(&self, command: &str, work_dir: &Path) -> (Vec<String>, String) {
        // ADR-221: the resolved absolute shell, never a
        // bare name. The executor spawns argv[0] with the
        // workspace as cwd, so a planted `./sh` answered
        // for the shell itself through a relative PATH
        // entry; an unresolvable shell is an absolute
        // sentinel whose spawn fails closed and names it.
        let plain = || {
            if cfg!(windows) {
                vec![
                    va_core::trusted_program("cmd").display().to_string(),
                    "/C".into(),
                    command.to_string(),
                ]
            } else {
                vec![
                    va_core::trusted_program("sh").display().to_string(),
                    "-c".into(),
                    command.to_string(),
                ]
            }
        };
        match self.config.mode {
            SandboxMode::DangerFullAccess => (
                plain(),
                "danger-full-access: no confinement (operator opt-out)".into(),
            ),
            mode => {
                if cfg!(windows) {
                    return (
                        plain(),
                        format!("{mode} requested; no confinement backend on Windows — unconfined"),
                    );
                }
                if cfg!(target_os = "macos") {
                    return self.wrap_macos(mode, command, plain);
                }
                self.wrap_linux(mode, command, work_dir, plain)
            }
        }
    }

    fn wrap_linux(
        &self,
        mode: SandboxMode,
        command: &str,
        work_dir: &Path,
        plain: impl Fn() -> Vec<String>,
    ) -> (Vec<String>, String) {
        // ADR-221: only the resolved absolute bwrap is
        // probed or spawned. A bare name let a planted
        // `./bwrap` in the workspace answer for the
        // confinement wrapper itself (the executor spawns
        // argv[0] with the workspace as cwd), so the note
        // claimed `via bwrap` while the planted binary ran
        // unconfined with the operator's rights. The probe
        // is also deadline- and capture-bounded with the
        // scrubbed child environment: a wedged namesake
        // hung every gate forever on the old bare
        // `.status()` wait.
        static PROBE: OnceLock<Option<PathBuf>> = OnceLock::new();
        let probed = PROBE
            .get_or_init(|| {
                let binary = va_core::trusted_tool_on_child_path("bwrap")?;
                let mut probe = std::process::Command::new(&binary);
                va_core::quiet_command(&mut probe);
                va_core::scrub_env(&mut probe);
                probe.args([
                    "--die-with-parent",
                    "--ro-bind",
                    "/",
                    "/",
                    "--dev",
                    "/dev",
                    "--proc",
                    "/proc",
                    "--tmpfs",
                    "/tmp",
                    "true",
                ]);
                let ok = va_core::run_bounded(&mut probe, Duration::from_secs(10), 64 * 1024)
                    .map(|out| !out.timed_out && out.status.is_some_and(|status| status.success()))
                    .unwrap_or(false);
                ok.then_some(binary)
            })
            .clone();
        let Some(bwrap) = probed else {
            return (
                plain(),
                format!("{mode} requested; bwrap probe failed — unconfined"),
            );
        };
        let root = self
            .config
            .root
            .canonicalize()
            .unwrap_or_else(|_| self.config.root.clone());
        let mut argv: Vec<String> = vec![
            bwrap.display().to_string(),
            "--die-with-parent".into(),
            "--ro-bind".into(),
            "/".into(),
            "/".into(),
            "--dev".into(),
            "/dev".into(),
            "--proc".into(),
            "/proc".into(),
            "--tmpfs".into(),
            "/tmp".into(),
        ];
        if mode == SandboxMode::WorkspaceWrite {
            argv.push("--bind".into());
            argv.push(root.display().to_string());
            argv.push(root.display().to_string());
            // Cargo's package-cache lock lives in CARGO_HOME;
            // without it every cargo gate fails inside the
            // sandbox. Toolchain cache only, stated in the note.
            if let Some(cargo_home) = cargo_home() {
                if cargo_home.is_dir() {
                    argv.push("--bind".into());
                    argv.push(cargo_home.display().to_string());
                    argv.push(cargo_home.display().to_string());
                }
            }
        }
        argv.push("--chdir".into());
        // ADR-156 cold-drive: a relative workspace root (`--root .`)
        // made bwrap chdir relative to the sandbox root, so every
        // gate ran outside the workspace and failed with "could
        // not find Cargo.toml" — the chdir target is absolute.
        argv.push(
            work_dir
                .canonicalize()
                .unwrap_or_else(|_| work_dir.to_path_buf())
                .display()
                .to_string(),
        );
        // ADR-221: absolute shell inside the sandbox too
        // (the read-only bind of `/` keeps it reachable);
        // a bare `sh` would resolve through the confined
        // child's PATH in the workspace cwd.
        argv.push(va_core::trusted_program("sh").display().to_string());
        argv.push("-c".into());
        argv.push(command.to_string());
        (argv, format!("{mode} via bwrap"))
    }

    fn wrap_macos(
        &self,
        mode: SandboxMode,
        command: &str,
        plain: impl Fn() -> Vec<String>,
    ) -> (Vec<String>, String) {
        // ADR-221: the bwrap rule on macOS — only the
        // resolved absolute sandbox-exec is probed (bounded,
        // scrubbed) or spawned; a planted `./sandbox-exec`
        // must not answer for the confinement wrapper.
        static PROBE: OnceLock<Option<PathBuf>> = OnceLock::new();
        let probed = PROBE
            .get_or_init(|| {
                let binary = va_core::trusted_tool_on_child_path("sandbox-exec")?;
                let mut probe = std::process::Command::new(&binary);
                va_core::quiet_command(&mut probe);
                va_core::scrub_env(&mut probe);
                probe.args(["-p", "(version 1)(allow default)(deny file-write*)", "true"]);
                let ok = va_core::run_bounded(&mut probe, Duration::from_secs(10), 64 * 1024)
                    .map(|out| !out.timed_out && out.status.is_some_and(|status| status.success()))
                    .unwrap_or(false);
                ok.then_some(binary)
            })
            .clone();
        let Some(sandbox_exec) = probed else {
            return (
                plain(),
                format!("{mode} requested; sandbox-exec probe failed — unconfined"),
            );
        };
        let root = self
            .config
            .root
            .canonicalize()
            .unwrap_or_else(|_| self.config.root.clone());
        let escape = |path: &Path| {
            path.display()
                .to_string()
                .replace('\\', "\\\\")
                .replace('"', "\\\"")
        };
        let mut profile =
            "(version 1)(allow default)(deny file-write*)(allow file-write* (subpath \"/tmp\"))"
                .to_string();
        if mode == SandboxMode::WorkspaceWrite {
            profile.push_str(&format!(
                "(allow file-write* (subpath \"{}\"))",
                escape(&root)
            ));
            if let Some(cargo_home) = cargo_home() {
                profile.push_str(&format!(
                    "(allow file-write* (subpath \"{}\"))",
                    escape(&cargo_home)
                ));
            }
        }
        (
            vec![
                sandbox_exec.display().to_string(),
                "-p".into(),
                profile,
                va_core::trusted_program("sh").display().to_string(),
                "-c".into(),
                command.to_string(),
            ],
            format!("{mode} via sandbox-exec"),
        )
    }
}

/// The cargo home bind-mounted writable into the sandbox
/// (ADR-222): absolute bases only. A relative or empty
/// `CARGO_HOME`/`HOME` resolved against the executor's
/// workspace cwd, so `CARGO_HOME=../../.ssh` bind-mounted
/// that directory writable inside the confinement the note
/// claimed, and `HOME=` bound `./.cargo`. A malformed
/// `CARGO_HOME` falls through to a usable absolute `HOME`;
/// neither usable binds nothing.
fn cargo_home_from(
    cargo_home: Option<&std::ffi::OsStr>,
    home: Option<&std::ffi::OsStr>,
) -> Option<PathBuf> {
    if let Some(dir) = cargo_home {
        let path = PathBuf::from(dir);
        if path.is_absolute() {
            return Some(path);
        }
    }
    let home = PathBuf::from(home?);
    home.is_absolute().then(|| home.join(".cargo"))
}

fn cargo_home() -> Option<PathBuf> {
    cargo_home_from(
        std::env::var_os("CARGO_HOME").as_deref(),
        std::env::var_os("HOME").as_deref(),
    )
}

/// Shared state of one pipe drain (ADR-129): the drain thread
/// appends as bytes arrive, so the executor can snapshot what
/// it has after a bounded grace instead of joining a thread
/// whose pipe a surviving grandchild still holds open.
struct DrainState {
    kept: Vec<u8>,
    total: usize,
    done: bool,
}

/// Spawn a detached drain thread for one pipe, retaining a
/// bounded head+tail (ADR-109): head-only capture lost the
/// failure summary at the end of a long `cargo test` run, so
/// the baseline gate and diagnostics never saw which tests
/// failed. Memory stays bounded: once the buffer passes
/// twice the cap, the middle is dropped. The thread ends at
/// pipe EOF; nothing joins it.
fn spawn_drain(
    mut reader: impl Read + Send + 'static,
    max_bytes: usize,
) -> std::sync::Arc<std::sync::Mutex<DrainState>> {
    let state = std::sync::Arc::new(std::sync::Mutex::new(DrainState {
        kept: Vec::new(),
        total: 0,
        done: false,
    }));
    let thread_state = std::sync::Arc::clone(&state);
    std::thread::spawn(move || {
        let head_cap = max_bytes / 2;
        let tail_cap = max_bytes - head_cap;
        let mut chunk = [0u8; 8192];
        loop {
            match va_core::process::read_retry_interrupted(&mut reader, &mut chunk) {
                Ok(0) | Err(_) => break,
                Ok(n) => {
                    if let Ok(mut guard) = thread_state.lock() {
                        guard.total += n;
                        guard.kept.extend_from_slice(&chunk[..n]);
                        if guard.kept.len() > max_bytes.saturating_mul(2) {
                            let tail_start = guard.kept.len() - tail_cap;
                            guard.kept.drain(head_cap..tail_start);
                        }
                    }
                }
            }
        }
        if let Ok(mut guard) = thread_state.lock() {
            guard.done = true;
        }
    });
    state
}

/// Snapshot a drain's retained bytes, waiting at most
/// `grace` for pipe EOF (ADR-129). Applies the head+tail
/// elision marker exactly as the old join-based drain did.
fn collect_drain(
    state: &std::sync::Arc<std::sync::Mutex<DrainState>>,
    max_bytes: usize,
    grace: Duration,
) -> Vec<u8> {
    let deadline = std::time::Instant::now() + grace;
    loop {
        let done = state.lock().map(|guard| guard.done).unwrap_or(true);
        if done || std::time::Instant::now() >= deadline {
            break;
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    let (mut kept, total) = match state.lock() {
        Ok(guard) => (guard.kept.clone(), guard.total),
        Err(_) => return Vec::new(),
    };
    if kept.len() > max_bytes {
        let head_cap = max_bytes / 2;
        let tail_cap = max_bytes - head_cap;
        let tail_start = kept.len() - tail_cap;
        let marker = format!(
            "\n[... {} bytes elided ...]\n",
            total.saturating_sub(max_bytes)
        );
        let tail: Vec<u8> = kept[tail_start..].to_vec();
        kept.truncate(head_cap);
        kept.extend_from_slice(marker.as_bytes());
        kept.extend_from_slice(&tail);
    }
    kept
}

fn truncate_output(bytes: &[u8], max_bytes: usize) -> String {
    if bytes.len() <= max_bytes {
        String::from_utf8_lossy(bytes).into_owned()
    } else {
        // Head+tail, matching drain_bounded: the failure
        // summary lives at the end (ADR-109).
        let head = String::from_utf8_lossy(&bytes[..max_bytes / 2]);
        let tail = String::from_utf8_lossy(&bytes[bytes.len() - max_bytes / 2..]);
        format!("{head}\n[... output truncated at {max_bytes} bytes ...]\n{tail}")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_confinement_inside_root() {
        let temp = std::env::temp_dir();
        let config = SandboxConfig::default_for(&temp);
        let sandbox = SandboxExecutor::new(config);
        assert!(sandbox.check_confinement(&temp).is_ok());
    }

    #[test]
    fn test_confinement_rejects_outside_root() {
        let root =
            std::env::temp_dir().join(format!("va_sandbox_test_root_12345-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&root);
        let outside = std::env::temp_dir().join(format!(
            "va_sandbox_test_outside_12345-{}",
            std::process::id()
        ));
        let _ = std::fs::create_dir_all(&outside);

        let config = SandboxConfig::default_for(&root);
        let sandbox = SandboxExecutor::new(config);
        assert!(sandbox.check_confinement(&outside).is_err());

        let _ = std::fs::remove_dir_all(&root);
        let _ = std::fs::remove_dir_all(&outside);
    }

    /// ADR-230: a verification child must not inherit this
    /// process's stdin. Under the MCP server that descriptor
    /// is the protocol pipe, so a gate command reading stdin
    /// (`cat`, an interactive test) stole JSON-RPC frames;
    /// in chat it stole the operator's next line; on a
    /// terminal it hung until the gate timeout. The parent
    /// half re-executes this test binary with a piped stdin
    /// carrying a marker: the child half runs `cat` through
    /// the executor and the marker must never come back.
    #[cfg(unix)]
    #[test]
    fn gate_child_cannot_read_parent_stdin() {
        if std::env::var_os("VA_GATE_STDIN_PROBE").is_some() {
            let temp = std::env::temp_dir();
            let sandbox = SandboxExecutor::new(
                SandboxConfig::default_for(&temp).with_timeout(Duration::from_secs(10)),
            );
            let res = sandbox.execute("cat", None).unwrap();
            println!("gate-stdout=[{}] success={}", res.stdout, res.success);
            return;
        }
        use std::io::Write as _;
        let mut child = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "sandbox::tests::gate_child_cannot_read_parent_stdin",
                "--nocapture",
            ])
            .env("VA_GATE_STDIN_PROBE", "1")
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .spawn()
            .unwrap();
        child
            .stdin
            .take()
            .unwrap()
            .write_all(b"protocol-marker\n")
            .unwrap();
        let output = child.wait_with_output().unwrap();
        let text = String::from_utf8_lossy(&output.stdout);
        assert!(output.status.success(), "{text}");
        assert!(text.contains("gate-stdout=[] success=true"), "{text}");
        assert!(!text.contains("protocol-marker"), "{text}");
    }

    #[test]
    fn test_execution_success() {
        let temp = std::env::temp_dir();
        let config = SandboxConfig::default_for(&temp);
        let sandbox = SandboxExecutor::new(config);

        let cmd = "echo hello";
        let res = sandbox.execute(cmd, None).unwrap();
        assert!(res.success);
        assert!(res.stdout.contains("hello"));
        assert!(!res.timed_out);
    }

    #[test]
    fn empty_command_refuses_instead_of_passing() {
        // ADR-384: an empty shell exits 0, so a stated empty
        // verification command manufactured a passed gate at
        // every caller that did not pre-refuse it (the MCP
        // propose_probe_compose shape). The executor refuses
        // it whole; a real command still runs.
        let temp = std::env::temp_dir();
        let sandbox = SandboxExecutor::new(SandboxConfig::default_for(&temp));
        for command in ["", "   ", "\t\n"] {
            let err = sandbox.execute(command, None).unwrap_err();
            assert!(err.to_string().contains("empty"), "{err}");
        }
        let res = sandbox.execute("echo hello", None).unwrap();
        assert!(res.success);
    }

    #[test]
    fn test_bounded_output_truncates() {
        let bytes = b"0123456789abcdefghijklmnopqrstuvwxyz";
        let truncated = truncate_output(bytes, 10);
        // ADR-109 head+tail: both ends survive.
        assert!(truncated.starts_with("01234"), "{truncated}");
        assert!(truncated.contains("output truncated at 10 bytes"));
        assert!(truncated.ends_with("vwxyz"), "{truncated}");
    }

    #[test]
    fn chatty_commands_do_not_deadlock_on_full_pipes() {
        let temp = std::env::temp_dir();
        // ~120KB of stdout: far beyond any OS pipe buffer. Before concurrent
        // draining this blocked the child until the timeout killed it.
        let config = SandboxConfig::default_for(&temp).with_timeout(Duration::from_secs(15));
        let sandbox = SandboxExecutor::new(config);
        let command = if cfg!(windows) {
            "for /L %i in (1,1,3000) do @echo 0123456789012345678901234567890123456789"
        } else {
            "i=0; while [ $i -lt 3000 ]; do echo 0123456789012345678901234567890123456789; i=$((i+1)); done"
        };
        let res = sandbox.execute(command, None).unwrap();
        assert!(res.success, "chatty command must succeed: {}", res.stderr);
        assert!(!res.timed_out, "pipe deadlock masqueraded as a timeout");
        assert!(res.stdout.contains("output truncated"));
    }

    #[cfg(unix)]
    #[test]
    fn grandchild_holding_pipes_cannot_unbound_execution() {
        // ADR-129, wave-43 baseline shape: the shell exits (or
        // is killed at the timeout) while a grandchild keeps
        // the output pipes open. Joining the drain threads
        // blocked until the grandchild finished — a 300 s
        // timeout produced a 1,381 s capture. Collection is
        // grace-bounded and a timeout kills the process group.
        let temp = std::env::temp_dir();
        let sandbox = SandboxExecutor::new(SandboxConfig::default_for(&temp));

        // Child exits at once; the background grandchild holds
        // stdout open for 30 s.
        let started = std::time::Instant::now();
        let res = sandbox
            .execute_with_timeout("sleep 30 & echo hi", None, Duration::from_secs(10))
            .unwrap();
        assert!(res.success, "{}", res.stderr);
        assert!(res.stdout.contains("hi"), "{}", res.stdout);
        assert!(
            started.elapsed() < Duration::from_secs(10),
            "collection waited on the grandchild: {:?}",
            started.elapsed()
        );

        // Timeout path: shell waits on the grandchild; the
        // group kill must bound the whole execution.
        let started = std::time::Instant::now();
        let res = sandbox
            .execute_with_timeout("sleep 30 & wait", None, Duration::from_secs(1))
            .unwrap();
        assert!(res.timed_out, "{res:?}");
        assert!(
            started.elapsed() < Duration::from_secs(10),
            "timeout did not bound the tree: {:?}",
            started.elapsed()
        );
    }

    #[test]
    fn verification_child_cannot_see_planted_secret_but_keeps_path() {
        // ADR-087: the gate/check/test executor strips
        // credential-looking and config vars; PATH survives so
        // cargo still resolves.
        std::env::set_var("VA_WAVE10_PLANTED_SECRET", "planted-secret-value");
        let config =
            SandboxConfig::default_for(&std::env::temp_dir()).with_timeout(Duration::from_secs(15));
        let sandbox = SandboxExecutor::new(config);
        let command = if cfg!(windows) { "set" } else { "env" };
        let res = sandbox.execute(command, None).unwrap();
        std::env::remove_var("VA_WAVE10_PLANTED_SECRET");
        assert!(res.success, "env dump must succeed: {}", res.stderr);
        assert!(
            !res.stdout.contains("planted-secret-value"),
            "child saw the planted secret: {}",
            res.stdout
        );
        assert!(
            res.stdout
                .lines()
                .any(|l| l.to_ascii_uppercase().starts_with("PATH=")),
            "PATH must survive scrubbing: {}",
            res.stdout
        );
    }

    #[cfg(unix)]
    #[test]
    fn gate_child_path_is_the_augmented_child_path() {
        // ADR-168: the PATH a gate child sees is exactly
        // va_core::child_path(): inherited entries plus the
        // existing toolchain bin directories, never the raw
        // launcher PATH that stranded cargo in wave 81.
        let config =
            SandboxConfig::default_for(&std::env::temp_dir()).with_timeout(Duration::from_secs(15));
        let sandbox = SandboxExecutor::new(config);
        let res = sandbox.execute("printf %s \"$PATH\"", None).unwrap();
        assert!(res.success, "{}", res.stderr);
        assert_eq!(
            res.stdout,
            va_core::child_path().to_string_lossy(),
            "gate child PATH must be the augmented child PATH"
        );
    }

    #[test]
    fn confinement_note_states_what_applied() {
        // ADR-095: danger mode says so; the default mode either
        // confines via a probed backend or says it could not —
        // never a silent claim either way.
        let temp = std::env::temp_dir();
        let danger = SandboxExecutor::new(
            SandboxConfig::default_for(&temp)
                .with_mode(SandboxMode::DangerFullAccess)
                .with_timeout(Duration::from_secs(15)),
        );
        let res = danger.execute("echo hi", None).unwrap();
        assert!(res.success);
        assert!(
            res.confinement.contains("danger-full-access"),
            "{}",
            res.confinement
        );

        let confined = SandboxExecutor::new(
            SandboxConfig::default_for(&temp).with_timeout(Duration::from_secs(15)),
        );
        let res = confined.execute("echo hi", None).unwrap();
        assert!(res.success, "{}", res.stderr);
        assert!(
            res.confinement.contains("workspace-write via")
                || res.confinement.contains("unconfined"),
            "{}",
            res.confinement
        );
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn read_only_mode_blocks_writes_outside_tmp_when_bwrap_works() {
        // Live probe proof where bwrap enforces; where it cannot,
        // the note must admit unconfined instead of passing here.
        let root = std::env::temp_dir().join(format!("va_sandbox_ro_root-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&root);
        let outside = std::env::temp_dir().join(format!(
            "va_sandbox_ro_outside_marker-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_file(&outside);
        let sandbox = SandboxExecutor::new(
            SandboxConfig::default_for(&root)
                .with_mode(SandboxMode::ReadOnly)
                .with_timeout(Duration::from_secs(15)),
        );
        let res = sandbox
            .execute(&format!("touch {}", outside.display()), None)
            .unwrap();
        if res.confinement.contains("via bwrap") {
            assert!(
                !outside.exists(),
                "read-only write escaped: {}",
                res.confinement
            );
        } else {
            assert!(
                res.confinement.contains("unconfined"),
                "{}",
                res.confinement
            );
            let _ = std::fs::remove_file(&outside);
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn relative_root_gate_runs_inside_the_workspace() {
        // ADR-156 cold-drive: `--root .` from inside the workspace
        // must still run the gate there under bwrap confinement.
        let root =
            std::env::temp_dir().join(format!("va_sandbox_relative_root-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&root);
        std::fs::write(root.join("marker.txt"), "inside").unwrap();
        let sandbox = SandboxExecutor::new(
            SandboxConfig::default_for(Path::new(".")).with_timeout(Duration::from_secs(15)),
        );
        // The relative work dir resolves against this process's
        // cwd, exactly as `--root .` does for the CLI; `pwd` must
        // name a real directory, never the sandbox root.
        let res = sandbox.execute("pwd", Some(Path::new("."))).unwrap();
        assert!(res.success, "{}", res.stderr);
        let pwd = res.stdout.trim();
        assert!(
            Path::new(pwd).is_absolute() && pwd != "/",
            "gate cwd escaped the workspace: {pwd:?} ({})",
            res.confinement
        );
    }

    #[test]
    fn deleted_workspace_root_never_passes_and_names_the_spawn() {
        // ADR-169 sandbox spawn failure: the workspace root
        // is gone before the gate runs. Either the spawn
        // itself fails (named program + cwd, never a bare os
        // error) or the bwrap wrapper reports it — which the
        // did-not-run classifier catches. Never a success,
        // never a baseline-eligible failure.
        let root = std::env::temp_dir().join(format!("va-sandbox-gone-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let sandbox = SandboxExecutor::new(
            SandboxConfig::default_for(&root).with_timeout(Duration::from_secs(15)),
        );
        match sandbox.execute("echo hi", None) {
            Err(e) => {
                let text = e.to_string();
                assert!(text.contains("did not run"), "{text}");
                assert!(text.contains(&root.display().to_string()), "{text}");
            }
            Ok(res) => {
                assert!(!res.success, "{res:?}");
                let did = crate::baseline::gate_did_not_run(&res.stdout, &res.stderr)
                    .unwrap_or_else(|| panic!("wrapper failure must classify: {res:?}"));
                assert_eq!(did.kind, crate::baseline::DidNotRunKind::SandboxSpawn);
            }
        }
    }

    #[test]
    fn wrap_argv_zero_is_always_an_absolute_program() {
        // ADR-221: the executor spawns argv[0] with the
        // workspace as cwd, so a bare `sh`/`bwrap`/
        // `sandbox-exec` could resolve to a planted
        // namesake in the checkout through a relative PATH
        // entry — in the wrapper case claiming confinement
        // the planted binary never enforced. Every mode's
        // argv[0] (and the confined shell) is absolute.
        let temp = std::env::temp_dir();
        for mode in [
            SandboxMode::DangerFullAccess,
            SandboxMode::WorkspaceWrite,
            SandboxMode::ReadOnly,
        ] {
            let sandbox = SandboxExecutor::new(
                SandboxConfig::default_for(&temp)
                    .with_mode(mode)
                    .with_timeout(Duration::from_secs(15)),
            );
            let (argv, _note) = sandbox.wrap("echo hi", &temp);
            assert!(
                Path::new(&argv[0]).is_absolute(),
                "{mode} argv[0] must be absolute: {argv:?}"
            );
            if argv.iter().any(|arg| arg == "-c") {
                let shell = &argv[argv.len() - 3];
                assert!(
                    Path::new(shell).is_absolute(),
                    "{mode} shell must be absolute: {argv:?}"
                );
            }
        }
    }

    #[test]
    fn cargo_home_bind_needs_an_absolute_base() {
        // ADR-222: a relative CARGO_HOME bind-mounted a
        // directory outside the workspace writable inside
        // the confinement; empty HOME bound `./.cargo`.
        use std::ffi::OsStr;
        let abs = std::env::temp_dir();
        assert_eq!(
            cargo_home_from(Some(abs.as_os_str()), None),
            Some(abs.clone())
        );
        assert_eq!(cargo_home_from(Some(OsStr::new("../../.ssh")), None), None);
        assert_eq!(
            cargo_home_from(Some(OsStr::new("")), Some(OsStr::new(""))),
            None
        );
        assert_eq!(cargo_home_from(None, Some(OsStr::new("."))), None);
        // A malformed CARGO_HOME falls through to a usable
        // absolute HOME.
        assert_eq!(
            cargo_home_from(Some(OsStr::new("relative")), Some(abs.as_os_str())),
            Some(abs.join(".cargo"))
        );
    }

    #[test]
    fn whitelist_keeps_windows_command_resolution_vars() {
        let config = SandboxConfig::default_for(&std::env::temp_dir());
        for var in ["PATHEXT", "COMSPEC", "SYSTEMDRIVE", "WINDIR"] {
            assert!(
                config.env_whitelist.iter().any(|v| v == var),
                "{var} must survive env_clear or cmd/npx resolution breaks"
            );
        }
        assert_eq!(config.timeout, Duration::from_secs(300));
    }
}
