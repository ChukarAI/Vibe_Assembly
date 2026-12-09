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
