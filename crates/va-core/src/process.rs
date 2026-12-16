//! Shared child-process helpers for the workspace's non-interactive spawns.
//!
//! A GUI-subsystem process on Windows hands every child a fresh console
//! window unless the child is created with `CREATE_NO_WINDOW`. The desktop
//! ships as a GUI binary, so git probes, cargo checks, and verification
//! commands spawned from library code route through [`quiet_command`] and
//! never flash a console. Captured stdout/stderr piping is unaffected on
//! every platform; on non-Windows platforms this is a no-op.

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
}
