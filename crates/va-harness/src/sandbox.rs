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
    OutsideRoot { path: PathBuf, root: PathBuf },
    SpawnFailed(std::io::Error),
    Io(std::io::Error),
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
            SandboxError::SpawnFailed(e) => write!(f, "failed to spawn process: {e}"),
            SandboxError::Io(e) => write!(f, "io error: {e}"),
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

    /// Execute a command line in cwd, confined and bounded.
    pub fn execute(
        &self,
        command: &str,
        cwd: Option<&Path>,
    ) -> Result<SandboxResult, SandboxError> {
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
            if whitelisted {
                cmd.env(name, value);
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
        cmd.stdout(std::process::Stdio::piped());
        cmd.stderr(std::process::Stdio::piped());

        let mut child = cmd.spawn().map_err(SandboxError::SpawnFailed)?;

        // Drain both pipes concurrently while the child runs. Reading only
        // after exit deadlocks any command that outwrites the OS pipe buffer
        // (~4-64KB): the child blocks on write, never exits, and gets killed
        // as a "timeout" even though it was healthy. Keep the first
        // max_output_bytes and discard the rest so capture stays bounded.
        let max = self.config.max_output_bytes;
        let out_handle = child
            .stdout
            .take()
            .map(|pipe| std::thread::spawn(move || drain_bounded(pipe, max)));
        let err_handle = child
            .stderr
            .take()
            .map(|pipe| std::thread::spawn(move || drain_bounded(pipe, max)));
        let join = |handle: Option<std::thread::JoinHandle<Vec<u8>>>| -> Vec<u8> {
            handle.and_then(|h| h.join().ok()).unwrap_or_default()
        };

        let timeout = self.config.timeout;

        loop {
            match child.try_wait() {
                Ok(Some(status)) => {
                    let stdout_buf = join(out_handle);
                    let stderr_buf = join(err_handle);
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
                        let _ = child.kill();
                        let _ = child.wait();
                        // Killing closes the pipes, so the drain threads finish.
                        let stdout_buf = join(out_handle);
                        let stderr_buf = join(err_handle);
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
                Err(e) => return Err(SandboxError::Io(e)),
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
        let plain = || {
            if cfg!(windows) {
                vec!["cmd".into(), "/C".into(), command.to_string()]
            } else {
                vec!["sh".into(), "-c".into(), command.to_string()]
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
        static PROBE: OnceLock<bool> = OnceLock::new();
        let probed = *PROBE.get_or_init(|| {
            std::process::Command::new("bwrap")
                .args([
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
                ])
                .stdout(std::process::Stdio::null())
                .stderr(std::process::Stdio::null())
                .status()
                .map(|s| s.success())
                .unwrap_or(false)
        });
        if !probed {
            return (
                plain(),
                format!("{mode} requested; bwrap probe failed — unconfined"),
            );
        }
        let root = self
            .config
            .root
            .canonicalize()
            .unwrap_or_else(|_| self.config.root.clone());
        let mut argv: Vec<String> = vec![
            "bwrap".into(),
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
        argv.push(work_dir.display().to_string());
        argv.push("sh".into());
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
        static PROBE: OnceLock<bool> = OnceLock::new();
        let probed = *PROBE.get_or_init(|| {
            std::process::Command::new("sandbox-exec")
                .args(["-p", "(version 1)(allow default)(deny file-write*)", "true"])
                .stdout(std::process::Stdio::null())
                .stderr(std::process::Stdio::null())
                .status()
                .map(|s| s.success())
                .unwrap_or(false)
        });
        if !probed {
            return (
                plain(),
                format!("{mode} requested; sandbox-exec probe failed — unconfined"),
            );
        }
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
                "sandbox-exec".into(),
                "-p".into(),
                profile,
                "sh".into(),
                "-c".into(),
                command.to_string(),
            ],
            format!("{mode} via sandbox-exec"),
        )
    }
}

fn cargo_home() -> Option<PathBuf> {
    if let Ok(dir) = std::env::var("CARGO_HOME") {
        if !dir.is_empty() {
            return Some(PathBuf::from(dir));
        }
    }
    std::env::var("HOME")
        .ok()
        .map(|home| PathBuf::from(home).join(".cargo"))
}

/// Read a pipe to EOF, retaining at most `max_bytes + 1` (the extra byte
/// lets the caller detect and report overflow) and discarding the rest so a
/// chatty child never blocks on a full pipe.
fn drain_bounded(mut reader: impl Read, max_bytes: usize) -> Vec<u8> {
    // Head+tail (ADR-109): head-only capture lost the failure
    // summary at the end of a long `cargo test` run, so the
    // baseline gate and diagnostics never saw which tests
    // failed. Memory stays bounded: once the buffer passes
    // twice the cap, the middle is dropped.
    let head_cap = max_bytes / 2;
    let tail_cap = max_bytes - head_cap;
    let mut kept = Vec::new();
    let mut total = 0usize;
    let mut chunk = [0u8; 8192];
    loop {
        match reader.read(&mut chunk) {
            Ok(0) | Err(_) => break,
            Ok(n) => {
                total += n;
                kept.extend_from_slice(&chunk[..n]);
                if kept.len() > max_bytes.saturating_mul(2) {
                    let tail_start = kept.len() - tail_cap;
                    kept.drain(head_cap..tail_start);
                }
            }
        }
    }
    if kept.len() > max_bytes {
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
        let root = std::env::temp_dir().join("va_sandbox_test_root_12345");
        let _ = std::fs::create_dir_all(&root);
        let outside = std::env::temp_dir().join("va_sandbox_test_outside_12345");
        let _ = std::fs::create_dir_all(&outside);

        let config = SandboxConfig::default_for(&root);
        let sandbox = SandboxExecutor::new(config);
        assert!(sandbox.check_confinement(&outside).is_err());

        let _ = std::fs::remove_dir_all(&root);
        let _ = std::fs::remove_dir_all(&outside);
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
        let root = std::env::temp_dir().join("va_sandbox_ro_root");
        let _ = std::fs::create_dir_all(&root);
        let outside = std::env::temp_dir().join("va_sandbox_ro_outside_marker");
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
