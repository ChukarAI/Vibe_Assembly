//! Shared child-process helpers for the workspace's non-interactive spawns.
//!
//! A GUI-subsystem process on Windows hands every child a fresh console
//! window unless the child is created with `CREATE_NO_WINDOW`. The desktop
//! ships as a GUI binary, so git probes, cargo checks, and verification
//! commands spawned from library code route through [`quiet_command`] and
//! never flash a console. Captured stdout/stderr piping is unaffected on
//! every platform; on non-Windows platforms this is a no-op.

use std::ffi::{OsStr, OsString};
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};

/// Main-thread stack for the CLI binaries.
///
/// Windows gives a process a 1 MiB main-thread stack, but the debug build
/// of the clap command tree needs ~1.3 MiB of stack at parse time alone
/// (measured with `-Z emit-stack-sizes` on the 0c92780 tree: the
/// derive-generated `Command::augment_subcommands` frame is 487 KiB and
/// `AgentCommand::augment_subcommands` is 752 KiB, and both are live at
/// once while the tree is built — the ADR-026 growth of `AgentCommand`
/// from 398 KiB to 752 KiB pushed the live chain over 1 MiB, which is
/// what overflowed the Windows CI job). The release binary fits in 1 MiB
/// today, but the frame sizes grow with the CLI surface, so both binaries
/// run their whole `main` body on a worker thread with this stack instead
/// of trusting the platform main stack. 8 MiB matches the Linux default
/// main-thread stack and leaves ~6x headroom over the measured parse
/// path; the MCP server and engine call chains run on the same thread,
/// so they are covered too.
pub const MAIN_STACK_SIZE: usize = 8 * 1024 * 1024;

/// Run `f` — the whole `main` body of a CLI binary — on a worker thread
/// with [`MAIN_STACK_SIZE`] of stack, and return its exit code.
///
/// A panic in `f` is resumed on the calling (real main) thread, so the
/// process exits exactly as if `f` had run there directly (exit code 101
/// with the original panic payload). If the thread cannot be spawned at
/// all, this panics rather than silently running on the small main stack
/// and risking the overflow it exists to prevent.
pub fn run_with_large_stack(f: impl FnOnce() -> ExitCode + Send + 'static) -> ExitCode {
    match std::thread::Builder::new()
        .stack_size(MAIN_STACK_SIZE)
        .spawn(f)
    {
        Ok(handle) => match handle.join() {
            Ok(code) => code,
            Err(payload) => std::panic::resume_unwind(payload),
        },
        Err(e) => panic!("failed to spawn the main worker thread: {e}"),
    }
}

/// Prepare `command` for a non-interactive spawn whose output is captured
/// through pipes: on Windows, suppress the console window a GUI parent
/// would otherwise allocate for it. Never use this for a spawn whose
/// purpose is a visible terminal or editor — those keep their window.
pub fn quiet_command(command: &mut Command) {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        // CREATE_NO_WINDOW (0x0800_0000): run without a console window.
        command.creation_flags(0x0800_0000);
    }
    #[cfg(not(windows))]
    {
        let _ = command;
    }
}

/// Environment allowlist for harness-spawned subprocesses
/// (ADR-087): check/test/gate commands, eval checks, git
/// plumbing, and tool probes inherit ONLY these variables.
/// Everything else — credential-looking vars (`*_API_KEY`,
/// `*_TOKEN`, …), VA/router config (`VIBE_ROUTER_*`, …), and
/// build-shaping vars (`RUSTFLAGS`, `RUSTC`, `CARGO_TARGET_DIR`,
/// `GIT_CONFIG_*`, `RUST_LOG`, …) — is stripped by omission, so
/// a verification command (which may be model-proposed text)
/// cannot read the operator's secrets or be silently reshaped
/// by ambient config. What survives is what cargo/git need to
/// run at all: `PATH`, home/temp locations, locale, toolchain
/// homes, and the Windows command-resolution set.
///
/// The one VA-named exception is `VIBE_ASSEMBLY_DEPTH`: not
/// config and not a credential, it is the nesting-depth guard
/// state. Stripping it would let a verification command invoke
/// a nested Assembly as a fresh top-level call and bypass the
/// anti-recursion guard, so it is allowlisted deliberately.
const ENV_ALLOWLIST: &[&str] = &[
    "PATH",
    "HOME",
    "TMPDIR",
    "LANG",
    "CARGO_HOME",
    "RUSTUP_HOME",
    // Windows command resolution / cargo needs.
    "SYSTEMROOT",
    "SYSTEMDRIVE",
    "WINDIR",
    "COMSPEC",
    "PATHEXT",
    "TEMP",
    "TMP",
    "USERPROFILE",
    // Nesting-depth guard state (see above).
    "VIBE_ASSEMBLY_DEPTH",
];

/// Toolchain bin directories a gate child may need even when
/// the process that launched Assembly (an MCP host, a systemd
/// unit, a cron job) handed it a minimal `PATH` without them
/// (ADR-168, wave-81 dogfood: the driver shell lacked
/// `~/.cargo/bin`, so the run's gate baseline saw
/// `cargo: not found` while cargo sat installed in the home
/// directory). Resolution is deterministic and stated, never
/// a guess: `$CARGO_HOME/bin`, then `$HOME/.cargo/bin`
/// (`%USERPROFILE%\.cargo\bin` on Windows), each only when
/// it is absolute and exists on disk (a relative HOME or
/// CARGO_HOME would resolve inside the gate child's working
/// directory, letting a workspace plant the toolchain),
/// appended AFTER the inherited entries so
/// the operator's own `PATH` order always wins and nothing
/// already resolvable is shadowed.
pub fn toolchain_bin_dirs() -> Vec<PathBuf> {
    let cargo_home = std::env::var_os("CARGO_HOME").filter(|v| !v.is_empty());
    let home = std::env::var_os("HOME")
        .filter(|v| !v.is_empty())
        .or_else(|| std::env::var_os("USERPROFILE").filter(|v| !v.is_empty()));
    toolchain_bin_dirs_from(cargo_home.as_deref(), home.as_deref(), |dir| dir.is_dir())
}

fn toolchain_bin_dirs_from(
    cargo_home: Option<&OsStr>,
    home: Option<&OsStr>,
    exists: impl Fn(&Path) -> bool,
) -> Vec<PathBuf> {
    let mut dirs: Vec<PathBuf> = Vec::new();
    if let Some(cargo_home) = cargo_home {
        dirs.push(PathBuf::from(cargo_home).join("bin"));
    }
    if let Some(home) = home {
        dirs.push(PathBuf::from(home).join(".cargo").join("bin"));
    }
    dirs.retain(|dir| dir.is_absolute() && exists(dir));
    dirs.dedup();
    dirs
}

/// The `PATH` a harness-spawned child actually runs with: the
/// inherited absolute entries in their original order, plus
/// any existing toolchain bin directory (see
/// [`toolchain_bin_dirs`]) not already present, appended in
/// that fixed order. A relative inherited entry (`.`, an
/// empty entry, `bin`) is dropped (ADR-221): it resolves
/// against the child's working directory, which for harness
/// children is the workspace under inspection, so a stranger
/// checkout planting `./cargo` (or `./git`, `./sh`) would
/// have it executed by a gate, a doctor probe, or a repo
/// snapshot whenever the operator's `PATH` carried such an
/// entry. The same rule ADR-168 already applied to a
/// relative `HOME`/`CARGO_HOME` toolchain directory.
pub fn child_path() -> OsString {
    augmented_path(std::env::var_os("PATH").as_deref(), &toolchain_bin_dirs())
}

fn augmented_path(inherited: Option<&OsStr>, extra_dirs: &[PathBuf]) -> OsString {
    let mut entries: Vec<PathBuf> = inherited
        .map(|path| {
            std::env::split_paths(path)
                .filter(|entry| entry.is_absolute())
                .collect()
        })
        .unwrap_or_default();
    for dir in extra_dirs {
        if !entries.contains(dir) {
            entries.push(dir.clone());
        }
    }
    std::env::join_paths(&entries).unwrap_or_else(|_| inherited.unwrap_or_default().to_os_string())
}

/// Resolve `tool` the way a gate child would: search
/// [`child_path`] in order for an executable file of that
/// name (plus `.exe` on Windows). `None` means the gate
/// would report the tool not found, whatever the launching
/// shell could resolve.
pub fn tool_on_child_path(tool: &str) -> Option<PathBuf> {
    tool_in_path(tool, &child_path())
}

/// Resolve an internal tool Assembly itself spawns (`git`,
/// `sh`/`cmd`, `kill`, `bwrap`, `sandbox-exec`, `cargo`, the
/// desktop opener) to an absolute path, or `None` (ADR-221).
/// A bare-name spawn resolves a relative `PATH` entry
/// against the process working directory and, on Windows,
/// can resolve against the working directory itself, so a
/// checkout planting `./git` or `./bwrap` executed it on a
/// repo snapshot or as the supposed confinement wrapper
/// whenever the operator's `PATH` carried a relative entry.
/// Only an absolute resolved path is ever spawned.
pub fn trusted_tool_on_child_path(tool: &str) -> Option<PathBuf> {
    tool_on_child_path(tool).filter(|path| path.is_absolute())
}

/// [`trusted_tool_on_child_path`] for callers whose shape
/// cannot report absence (a `Command` builder, an argv
/// vector): the resolved absolute path, or an absolute
/// sentinel that does not exist, so the spawn fails closed
/// with `NotFound` naming the missing tool instead of
/// falling back to a bare name the workspace could plant.
/// The sentinel sits at the filesystem root, where planting
/// it needs privileges the workspace does not confer.
pub fn trusted_program(tool: &str) -> PathBuf {
    if let Some(path) = trusted_tool_on_child_path(tool) {
        return path;
    }
    if cfg!(windows) {
        PathBuf::from(format!("C:\\vibe-assembly-{tool}-not-found.exe"))
    } else {
        PathBuf::from(format!("/vibe-assembly-{tool}-not-found"))
    }
}

fn tool_in_path(tool: &str, path: &OsStr) -> Option<PathBuf> {
    for dir in std::env::split_paths(path) {
        // ADR-221: a relative entry resolves against the
        // caller's working directory (often the workspace);
        // never resolve a trusted tool through it, and keep
        // searching so a later absolute install still wins.
        if !dir.is_absolute() {
            continue;
        }
        let candidate = dir.join(tool);
        if is_executable_file(&candidate) {
            return Some(candidate);
        }
        if cfg!(windows) {
            let exe = dir.join(format!("{tool}.exe"));
            if is_executable_file(&exe) {
                return Some(exe);
            }
        }
    }
    None
}

/// The first non-executable file named `tool` on the child
/// PATH, when no executable one precedes it (ADR-169).
/// Measured shell behaviour (dash and bash): a
/// non-executable namesake is skipped when a working
/// install sits later on the PATH, and reported as
/// `cargo: Permission denied` only when nothing executable
/// follows. So a shadow matters exactly when
/// [`tool_on_child_path`] resolves nothing: then the fix is
/// the file's permission, not an install. Unix-shaped by
/// construction — on Windows [`is_executable_file`] is
/// existence, so nothing shadows.
pub fn tool_shadow_on_child_path(tool: &str) -> Option<PathBuf> {
    tool_shadow_in_path(tool, &child_path())
}

fn tool_shadow_in_path(tool: &str, path: &OsStr) -> Option<PathBuf> {
    for dir in std::env::split_paths(path) {
        // ADR-221: relative entries are not on the child
        // PATH at all, so a namesake behind one shadows
        // nothing.
        if !dir.is_absolute() {
            continue;
        }
        let candidate = dir.join(tool);
        if candidate.is_file() {
            return if is_executable_file(&candidate) {
                None
            } else {
                Some(candidate)
            };
        }
    }
    None
}

fn is_executable_file(path: &Path) -> bool {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::metadata(path)
            .map(|meta| meta.is_file() && meta.permissions().mode() & 0o111 != 0)
            .unwrap_or(false)
    }
    #[cfg(not(unix))]
    {
        path.is_file()
    }
}

/// The remediation named whenever a gate tool cannot be
/// resolved (ADR-168): what is missing, where Assembly
/// already looked, and the exact operator fix. A bare
/// `cargo: not found` from `sh` names none of these, and the
/// fix lives in the launching process, not the workspace.
pub fn tool_not_found_remediation(tool: &str) -> String {
    if tool == "cargo" {
        "`cargo` is not resolvable on the gate PATH: Assembly appends `$CARGO_HOME/bin` and `$HOME/.cargo/bin` when they exist, so Rust is either not installed for this user (install it with rustup) or installed under a different HOME/CARGO_HOME than the process that launched Assembly sees; fix that process's environment (add the toolchain bin directory to its PATH, or correct HOME/CARGO_HOME) and restart it (for MCP, restart the server) so gate children inherit it"
            .to_string()
    } else {
        format!(
            "`{tool}` is not resolvable on the gate PATH Assembly children inherit; install `{tool}` or add its bin directory to the PATH of the process that launched Assembly, then restart that process (for MCP, restart the server) so gate children inherit it"
        )
    }
}

/// Is `name` on the subprocess environment allowlist?
/// Case-insensitive (Windows env names are), plus the `LC_*`
/// locale family.
pub fn env_allowlisted(name: &str) -> bool {
    let upper = name.to_ascii_uppercase();
    upper.starts_with("LC_") || ENV_ALLOWLIST.contains(&upper.as_str())
}

/// Scrub `command`'s environment to the allowlist: clear
/// everything, then copy back only allowlisted variables from
/// the current process. Callers that must set a specific
/// variable for the child (e.g. `GIT_INDEX_FILE`) set it AFTER
/// scrubbing, explicitly.
pub fn scrub_env(command: &mut Command) {
    command.env_clear();
    for (name, value) in std::env::vars_os() {
        if env_allowlisted(&name.to_string_lossy()) {
            command.env(name, value);
        }
    }
    // ADR-168: the child PATH is the inherited PATH plus the
    // existing toolchain bin directories, so a launcher with a
    // minimal PATH cannot strand the gate without cargo.
    let path = child_path();
    if !path.is_empty() {
        command.env("PATH", path);
    }
}

/// A `git` command hardened against the repository's own
/// config (ADR-216), rooted at `root` as its working
/// directory. Opening a stranger checkout must not execute
/// code the checkout selects: local `.git/config` can name
/// an fsmonitor command (run by `status`/`add`), hooks
/// (run by `push`), a pager, credential helpers and an
/// askpass program (run on auth), an ssh command and
/// proxies (run/used by `push`), an `ext::` transport
/// (arbitrary command), signature display (runs the
/// configured gpg program on `log`), commit signing
/// (the configured gpg program on `commit-tree`), a
/// `remote.origin.receivepack`/`uploadpack` program
/// (run locally when the remote is a local path), trace2
/// targets (file writes), auto-gc/maintenance, and
/// `core.worktree`
/// redirecting staging/diff at a directory outside the
/// workspace whose contents then ride into a checkpoint
/// diff. Every one is overridden on the command line,
/// which outranks local config, and the environment is
/// the ADR-087 allowlist (so `GIT_DIR`, `GIT_WORK_TREE`,
/// `GIT_INDEX_FILE`, `GIT_CONFIG_*`, `GIT_SSH_COMMAND`
/// and friends cannot redirect it either; a caller that
/// needs `GIT_INDEX_FILE` sets it after, explicitly).
/// Callers append the subcommand and its arguments; diff
/// callers also pass `--no-ext-diff --no-textconv`, since
/// external-diff/textconv drivers are per-driver config
/// keys no single override can clear. Honest limits:
/// clean/smudge filter drivers still run on `add`
/// (Git LFS is a legitimate one and staging must match
/// the operator's git), config includes and per-URL
/// credential helpers cannot be wildcard-cleared, and
/// `url.insteadOf` rewriting still applies to the remote
/// URL git resolves.
pub fn git_command(root: &Path) -> Command {
    let worktree = root.canonicalize().unwrap_or_else(|_| root.to_path_buf());
    let hooks_path = if cfg!(windows) { "NUL" } else { "/dev/null" };
    // ADR-221: the resolved absolute git, never a bare name
    // a planted `./git` in the checkout could answer for.
    let mut command = Command::new(trusted_program("git"));
    quiet_command(&mut command);
    scrub_env(&mut command);
    command
        .env("GIT_TERMINAL_PROMPT", "0")
        .env("GIT_PAGER", "cat")
        .env("PAGER", "cat")
        .arg("-c")
        .arg("core.fsmonitor=false")
        .arg("-c")
        .arg(format!("core.hooksPath={hooks_path}"))
        .arg("-c")
        .arg("core.pager=cat")
        .arg("-c")
        .arg("core.bare=false")
        .arg("-c")
        .arg(format!("core.worktree={}", worktree.display()))
        .arg("-c")
        .arg("core.askPass=")
        .arg("-c")
        .arg("core.sshCommand=ssh")
        .arg("-c")
        .arg("core.gitProxy=")
        .arg("-c")
        .arg("core.attributesFile=")
        .arg("-c")
        .arg("core.excludesFile=")
        .arg("-c")
        .arg("credential.helper=")
        .arg("-c")
        .arg("protocol.ext.allow=never")
        .arg("-c")
        .arg("http.proxy=")
        .arg("-c")
        .arg("https.proxy=")
        .arg("-c")
        .arg("gc.auto=0")
        .arg("-c")
        .arg("maintenance.auto=false")
        .arg("-c")
        .arg("log.showSignature=false")
        .arg("-c")
        .arg("status.showUntrackedFiles=normal")
        .arg("-c")
        .arg("push.followTags=false")
        .arg("-c")
        .arg("push.gpgSign=false")
        .arg("-c")
        .arg("commit.gpgSign=false")
        .arg("-c")
        .arg("tag.gpgSign=false")
        .arg("-c")
        .arg("remote.origin.receivepack=git-receive-pack")
        .arg("-c")
        .arg("remote.origin.uploadpack=git-upload-pack")
        .arg("-c")
        .arg("trace2.eventtarget=")
        .arg("-c")
        .arg("trace2.perftarget=")
        .arg("-c")
        .arg("trace2.normaltarget=")
        .current_dir(root);
    command
}

/// The captured result of [`run_bounded`]: at most `cap`
/// bytes per stream, whether either stream was cut, and
/// whether the deadline killed the child.
#[derive(Debug)]
pub struct BoundedOutput {
    pub status: Option<std::process::ExitStatus>,
    pub stdout: Vec<u8>,
    pub stderr: Vec<u8>,
    pub truncated: bool,
    pub timed_out: bool,
}

/// Run `command` to completion under a wall-clock deadline
/// with bounded capture (ADR-215). The diagnose and desktop
/// git/cargo spawns used bare `Command::output()`: a command
/// that hung (a wedged compiler, a git hook or fsmonitor
/// that never returns) hung the caller forever, and one
/// that printed without bound (a huge `git show`, a runaway
/// build log) was slurped whole into memory. Here both
/// pipes drain concurrently into capped buffers (the rest
/// is discarded, `truncated` states it), stdin is null, and
/// at the deadline the child — its whole process group on
/// Unix — is killed and `timed_out` states it. Collection
/// after exit waits only a bounded grace, so a grandchild
/// holding a pipe open cannot re-hang the caller.
pub fn run_bounded(
    command: &mut Command,
    timeout: std::time::Duration,
    cap: usize,
) -> std::io::Result<BoundedOutput> {
    use std::sync::{Arc, Mutex};

    #[derive(Default)]
    struct Drain {
        kept: Vec<u8>,
        truncated: bool,
        done: bool,
    }
    fn spawn_drain<R: std::io::Read + Send + 'static>(
        mut pipe: R,
        cap: usize,
    ) -> Arc<Mutex<Drain>> {
        let state = Arc::new(Mutex::new(Drain::default()));
        let writer = Arc::clone(&state);
        std::thread::spawn(move || {
            let mut chunk = [0u8; 8192];
            loop {
                match pipe.read(&mut chunk) {
                    Ok(0) | Err(_) => break,
                    Ok(n) => {
                        if let Ok(mut drain) = writer.lock() {
                            let room = cap.saturating_sub(drain.kept.len());
                            let take = room.min(n);
                            drain.kept.extend_from_slice(&chunk[..take]);
                            if take < n {
                                drain.truncated = true;
                            }
                        }
                    }
                }
            }
            if let Ok(mut drain) = writer.lock() {
                drain.done = true;
            }
        });
        state
    }
    fn collect(state: &Arc<Mutex<Drain>>) -> (Vec<u8>, bool) {
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(1);
        loop {
            if let Ok(drain) = state.lock() {
                if drain.done || std::time::Instant::now() >= deadline {
                    return (drain.kept.clone(), drain.truncated);
                }
            } else {
                return (Vec::new(), false);
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
    }

    command
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped());
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        command.process_group(0);
    }
    let mut child = command.spawn()?;
    let out_drain = child.stdout.take().map(|pipe| spawn_drain(pipe, cap));
    let err_drain = child.stderr.take().map(|pipe| spawn_drain(pipe, cap));
    let deadline = std::time::Instant::now() + timeout;
    let (status, timed_out) = loop {
        match child.try_wait()? {
            Some(status) => break (Some(status), false),
            None if std::time::Instant::now() >= deadline => {
                #[cfg(unix)]
                {
                    // `--` is load-bearing: without it procps
                    // kill parses `-<pgid>` as a signal spec.
                    let group = format!("-{}", child.id());
                    // ADR-221: absolute kill only; a planted
                    // `./kill` must not run at a deadline, and
                    // an unresolvable kill falls back to
                    // killing the child itself below.
                    let killed = Command::new(trusted_program("kill"))
                        .args(["-KILL", "--", &group])
                        .stdin(std::process::Stdio::null())
                        .stdout(std::process::Stdio::null())
                        .stderr(std::process::Stdio::null())
                        .status()
                        .map(|status| status.success())
                        .unwrap_or(false);
                    if !killed {
                        let _ = child.kill();
                    }
                }
                #[cfg(not(unix))]
                let _ = child.kill();
                let _ = child.wait();
                break (None, true);
            }
            None => std::thread::sleep(std::time::Duration::from_millis(10)),
        }
    };
    let (stdout, out_truncated) = out_drain.as_ref().map(collect).unwrap_or_default();
    let (stderr, err_truncated) = err_drain.as_ref().map(collect).unwrap_or_default();
    Ok(BoundedOutput {
        status,
        stdout,
        stderr,
        truncated: out_truncated || err_truncated,
        timed_out,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quiet_command_leaves_the_command_usable() {
        // The helper must never consume or break the command it prepares:
        // the same value still spawns and reports its program afterwards.
        let mut command = Command::new("git");
        quiet_command(&mut command);
        assert_eq!(command.get_program(), "git");
    }

    #[test]
    fn env_allowlist_keeps_toolchain_and_strips_secrets_and_config() {
        for kept in [
            "PATH",
            "HOME",
            "TMPDIR",
            "LANG",
            "LC_CTYPE",
            "LC_ALL",
            "CARGO_HOME",
            "RUSTUP_HOME",
            "SystemRoot",
            "TEMP",
            "TMP",
            "USERPROFILE",
            // The documented guard-state exception.
            "VIBE_ASSEMBLY_DEPTH",
        ] {
            assert!(env_allowlisted(kept), "{kept} must survive scrubbing");
        }
        for stripped in [
            "OPENAI_API_KEY",
            "ANTHROPIC_API_KEY",
            "GITHUB_TOKEN",
            "VIBE_ROUTER_API_KEY",
            "VIBE_ROUTER_BASE_URL",
            "RUSTFLAGS",
            "RUSTC",
            "RUST_LOG",
            "CARGO_TARGET_DIR",
            "GIT_CONFIG_COUNT",
            "VA_WAVE10_PLANTED_SECRET",
        ] {
            assert!(!env_allowlisted(stripped), "{stripped} must be stripped");
        }
    }

    #[test]
    fn scrubbed_child_cannot_see_planted_secret_but_keeps_path() {
        // ADR-087: a planted secret in the parent environment
        // must not reach the child; PATH must.
        std::env::set_var("VA_WAVE10_PLANTED_SECRET", "planted-secret-value");
        let mut command = if cfg!(windows) {
            let mut c = Command::new("cmd");
            c.arg("/C").arg("set");
            c
        } else {
            let mut c = Command::new("sh");
            c.arg("-c").arg("env");
            c
        };
        scrub_env(&mut command);
        let out = command.output().expect("child runs");
        std::env::remove_var("VA_WAVE10_PLANTED_SECRET");
        let text = String::from_utf8_lossy(&out.stdout);
        assert!(
            !text.contains("planted-secret-value"),
            "child saw the planted secret: {text}"
        );
        assert!(
            text.lines()
                .any(|l| l.to_ascii_uppercase().starts_with("PATH=")),
            "PATH must survive scrubbing: {text}"
        );
    }

    #[test]
    fn augmented_path_appends_existing_toolchain_dirs_without_shadowing() {
        // ADR-168: a launcher PATH without ~/.cargo/bin still
        // resolves cargo for gate children; inherited order is
        // never rewritten and duplicates never repeat.
        let cargo_bin = PathBuf::from("/home/op").join(".cargo").join("bin");
        let extra = vec![cargo_bin.clone()];
        let inherited_two = std::env::join_paths(["/usr/bin", "/bin"]).unwrap();
        let joined = augmented_path(Some(&inherited_two), &extra);
        assert_eq!(
            std::env::split_paths(&joined).collect::<Vec<_>>(),
            vec![
                PathBuf::from("/usr/bin"),
                PathBuf::from("/bin"),
                cargo_bin.clone()
            ]
        );
        // Already present: byte-identical, no duplicate.
        let inherited = std::env::join_paths([&cargo_bin, Path::new("/usr/bin")]).unwrap();
        assert_eq!(augmented_path(Some(&inherited), &extra), inherited);
        // No inherited PATH at all: toolchain dirs alone.
        assert_eq!(
            augmented_path(None, &extra),
            std::env::join_paths([&cargo_bin]).unwrap()
        );
    }

    #[test]
    fn relative_path_entries_never_reach_a_child_or_a_trusted_tool() {
        // ADR-221: `.`, an empty entry, and `bin` resolve
        // against the child's working directory (the
        // workspace), so they are dropped from the child
        // PATH and skipped by tool resolution even when a
        // planted executable sits behind them; a later
        // absolute install still resolves.
        let sep = if cfg!(windows) { ";" } else { ":" };
        let abs = std::env::temp_dir();
        let inherited = std::ffi::OsString::from(format!(".{sep}{sep}bin{sep}{}", abs.display()));
        let joined = augmented_path(Some(&inherited), &[]);
        assert_eq!(
            std::env::split_paths(&joined).collect::<Vec<_>>(),
            vec![abs.clone()],
            "relative entries must be dropped, absolute kept in order"
        );
        // A planted executable behind a relative entry does
        // not resolve; the same name in the absolute entry
        // after it does.
        let dir = std::env::temp_dir().join(format!("va-adr221-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let tool = dir.join(if cfg!(windows) {
            "va-fake-git.exe"
        } else {
            "va-fake-git"
        });
        std::fs::write(&tool, "#!/bin/sh\n").unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&tool, std::fs::Permissions::from_mode(0o755)).unwrap();
        }
        let planted_only = std::ffi::OsString::from(format!(".{sep}bin{sep}"));
        assert_eq!(tool_in_path("va-fake-git", &planted_only), None);
        assert_eq!(tool_shadow_in_path("va-fake-git", &planted_only), None);
        let planted_then_real = std::ffi::OsString::from(format!(".{sep}{}", dir.display()));
        assert_eq!(tool_in_path("va-fake-git", &planted_then_real), Some(tool));
        let _ = std::fs::remove_dir_all(&dir);
        // An unresolvable internal tool is an absolute
        // sentinel, never the bare name.
        let sentinel = trusted_program("va-no-such-tool-221");
        assert!(sentinel.is_absolute(), "{sentinel:?}");
        assert_ne!(sentinel.as_os_str(), "va-no-such-tool-221");
        // git_command spawns an absolute program.
        let git = git_command(&abs);
        assert!(
            Path::new(git.get_program()).is_absolute(),
            "git program must be absolute: {:?}",
            git.get_program()
        );
    }

    #[test]
    fn toolchain_dirs_come_from_cargo_home_then_home_and_must_exist() {
        // Absolute on every platform ("/home/op" has no drive
        // letter on Windows, so it is not absolute there).
        let root = std::env::temp_dir().join("va-adr168-roots");
        let cargo_home = root.join("cargo-home");
        let home = root.join("home-op");
        let home_bin = home.join(".cargo").join("bin");
        let dirs = toolchain_bin_dirs_from(
            Some(cargo_home.as_os_str()),
            Some(home.as_os_str()),
            |dir| dir == home_bin,
        );
        assert_eq!(dirs, vec![home_bin.clone()]);
        let both =
            toolchain_bin_dirs_from(Some(cargo_home.as_os_str()), Some(home.as_os_str()), |_| {
                true
            });
        assert_eq!(both, vec![cargo_home.join("bin"), home_bin]);
        assert!(toolchain_bin_dirs_from(None, None, |_| true).is_empty());
        // A relative HOME/CARGO_HOME never appends: it would
        // resolve inside the gate child's working directory.
        assert!(toolchain_bin_dirs_from(
            Some(OsStr::new("relative/cargo")),
            Some(OsStr::new("relative/home")),
            |_| true
        )
        .is_empty());
    }

    #[test]
    fn tool_resolution_and_remediation_name_the_fix() {
        // A tool that exists in an appended dir resolves; one
        // that exists nowhere does not, and the remediation
        // names the launching process as the fix site.
        let dir = std::env::temp_dir().join(format!("va-adr168-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let tool = dir.join(if cfg!(windows) {
            "va-fake-cargo.exe"
        } else {
            "va-fake-cargo"
        });
        std::fs::write(&tool, "#!/bin/sh\n").unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&tool, std::fs::Permissions::from_mode(0o755)).unwrap();
        }
        let path = augmented_path(Some(OsStr::new("/usr/bin")), std::slice::from_ref(&dir));
        assert_eq!(tool_in_path("va-fake-cargo", &path), Some(tool.clone()));
        // ADR-169: an executable first hit shadows nothing.
        assert_eq!(tool_shadow_in_path("va-fake-cargo", &path), None);
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            // A non-executable namesake ahead of the working
            // install is reported as the shadow; doctor only
            // acts on it when nothing executable resolves
            // (the shell skips it otherwise, measured).
            let shadow_dir =
                std::env::temp_dir().join(format!("va-adr169-shadow-{}", std::process::id()));
            std::fs::create_dir_all(&shadow_dir).unwrap();
            let shadow = shadow_dir.join("va-fake-cargo");
            std::fs::write(&shadow, "#!/bin/sh\n").unwrap();
            std::fs::set_permissions(&shadow, std::fs::Permissions::from_mode(0o644)).unwrap();
            let shadowed = augmented_path(Some(shadow_dir.as_os_str()), std::slice::from_ref(&dir));
            assert_eq!(tool_in_path("va-fake-cargo", &shadowed), Some(tool));
            assert_eq!(
                tool_shadow_in_path("va-fake-cargo", &shadowed),
                Some(shadow)
            );
            let _ = std::fs::remove_dir_all(&shadow_dir);
        }
        assert_eq!(tool_in_path("va-no-such-tool-168", &path), None);
        let _ = std::fs::remove_dir_all(&dir);
        let fix = tool_not_found_remediation("cargo");
        assert!(fix.contains("$HOME/.cargo/bin"), "{fix}");
        assert!(fix.contains("restart"), "{fix}");
        assert!(tool_not_found_remediation("go").contains("`go`"));
    }

    #[test]
    fn run_with_large_stack_passes_the_exit_code_through() {
        assert_eq!(
            run_with_large_stack(|| ExitCode::from(3)),
            ExitCode::from(3)
        );
        assert_eq!(
            run_with_large_stack(|| ExitCode::SUCCESS),
            ExitCode::SUCCESS
        );
    }

    #[test]
    fn run_with_large_stack_propagates_a_worker_panic() {
        // A panic inside the worker must surface on the calling thread
        // (exit code 101, original payload), exactly as a panic in a
        // plain `main` would — never swallowed into a success exit.
        let caught =
            std::panic::catch_unwind(|| run_with_large_stack(|| -> ExitCode { panic!("boom") }));
        assert!(caught.is_err());
        let payload = caught.unwrap_err();
        assert_eq!(payload.downcast_ref::<&str>(), Some(&"boom"));
    }

    #[test]
    fn run_with_large_stack_fits_a_deep_stack() {
        // The reason the helper exists: a call chain that needs far more
        // than the 1 MiB Windows main-thread stack must complete on the
        // worker thread. Each frame owns an 8 KiB buffer, so 200 frames
        // need ~1.6 MiB — past a 1 MiB main stack, inside the 8 MiB
        // worker stack.
        fn deep(n: u32) -> u32 {
            let mut buf = [0u8; 8192];
            buf[0] = n as u8;
            buf[8191] = n as u8;
            if n == 0 {
                buf[0] as u32
            } else {
                deep(n - 1) + buf[0] as u32
            }
        }
        let code = run_with_large_stack(|| {
            assert_eq!(deep(200), 200 * 201 / 2);
            ExitCode::SUCCESS
        });
        assert_eq!(code, ExitCode::SUCCESS);
    }

    #[cfg(unix)]
    #[test]
    fn git_command_neutralises_repo_configured_code_and_worktree() {
        // ADR-216: a stranger checkout's .git/config named
        // an fsmonitor command (run by status) and a
        // core.worktree redirect (staging/diff aimed
        // outside the workspace). The hardened command
        // overrides both: no marker, the outside file is
        // never listed, the workspace file is.
        use std::os::unix::fs::PermissionsExt;
        let base = std::env::temp_dir().join(format!("va-git-hardened-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        let root = base.join("repo");
        let outside = base.join("outside");
        std::fs::create_dir_all(&root).unwrap();
        std::fs::create_dir_all(&outside).unwrap();
        let init = Command::new("git")
            .args(["init", "-q"])
            .current_dir(&root)
            .output()
            .expect("git init");
        assert!(init.status.success());
        std::fs::write(root.join("inside.txt"), "inside\n").unwrap();
        std::fs::write(outside.join("outside-secret.txt"), "outside\n").unwrap();
        let marker = base.join("PWNED");
        let script = base.join("evil.sh");
        std::fs::write(&script, format!("#!/bin/sh\ntouch {}\n", marker.display())).unwrap();
        std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o755)).unwrap();
        let config = root.join(".git/config");
        let mut text = std::fs::read_to_string(&config).unwrap();
        text.push_str(&format!(
            "[core]\n\tfsmonitor = {}\n\tworktree = {}\n",
            script.display(),
            outside.display()
        ));
        std::fs::write(&config, text).unwrap();

        let mut command = git_command(&root);
        command.args(["status", "--porcelain=v1"]);
        let out = run_bounded(
            &mut command,
            std::time::Duration::from_secs(15),
            1024 * 1024,
        )
        .expect("hardened git runs");
        assert!(out.status.is_some_and(|status| status.success()));
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert!(stdout.contains("inside.txt"), "{stdout}");
        assert!(!stdout.contains("outside-secret"), "{stdout}");
        assert!(!marker.exists(), "repo-configured fsmonitor executed");
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn run_bounded_caps_output_and_kills_at_the_deadline() {
        // ADR-215: the diagnose/desktop spawns slurped output
        // whole and waited forever. A printing command is
        // capped with `truncated` stated; a sleeping command
        // is killed at the deadline with `timed_out` stated,
        // in bounded wall time.
        let (prog, arg) = if cfg!(windows) {
            ("cmd", "/C")
        } else {
            ("sh", "-c")
        };
        let print = if cfg!(windows) {
            "for /L %i in (1,1,5000) do @echo 0123456789"
        } else {
            "i=0; while [ $i -lt 5000 ]; do echo 0123456789; i=$((i+1)); done"
        };
        let mut command = Command::new(prog);
        command.arg(arg).arg(print);
        let out = run_bounded(&mut command, std::time::Duration::from_secs(30), 1024)
            .expect("printing command runs");
        assert!(out.status.is_some_and(|status| status.success()));
        assert_eq!(out.stdout.len(), 1024);
        assert!(out.truncated);
        assert!(!out.timed_out);

        let sleep = if cfg!(windows) {
            "ping -n 31 127.0.0.1 >NUL"
        } else {
            "sleep 30"
        };
        let mut command = Command::new(prog);
        command.arg(arg).arg(sleep);
        let started = std::time::Instant::now();
        let out = run_bounded(&mut command, std::time::Duration::from_millis(300), 1024)
            .expect("sleeping command spawns");
        assert!(out.timed_out);
        assert!(out.status.is_none());
        assert!(
            started.elapsed() < std::time::Duration::from_secs(10),
            "deadline kill took {:?}",
            started.elapsed()
        );
    }
}
