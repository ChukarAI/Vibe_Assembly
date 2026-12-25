//! ADR-228: the desktop's --help/--version and early-exit
//! diagnostics print fail-closed like the CLI binaries
//! (ADR-227): ENOSPC/EBADF exit 1 naming the failure, a
//! closed pipe dies by SIGPIPE, never the std macros'
//! panic 101 or silent exit 0. Unix-only, for the measured
//! failure shapes. The workbench GUI is not launched here.
#![cfg(unix)]

use std::fs::File;
use std::os::fd::OwnedFd;
use std::os::unix::net::UnixStream;
use std::os::unix::process::ExitStatusExt as _;
use std::path::PathBuf;
use std::process::{Command, Output, Stdio};

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("va-desktop-stdout-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn command(cwd: &PathBuf, args: &[&str]) -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_vibe-assembly-desktop"));
    cmd.args(args).current_dir(cwd).stdin(Stdio::null());
    cmd
}

fn dev_full() -> Stdio {
    Stdio::from(File::options().write(true).open("/dev/full").unwrap())
}

fn stderr_of(output: &Output) -> String {
    String::from_utf8_lossy(&output.stderr).to_string()
}

#[test]
fn desktop_help_version_write_failure_is_fail_closed() {
    let cwd = temp_dir("desktop");

    // ENOSPC: exit 1, named on stderr, no panic (was 101).
    let output = command(&cwd, &["--help"])
        .stdout(dev_full())
        .stderr(Stdio::piped())
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(1), "{}", stderr_of(&output));
    assert!(stderr_of(&output).contains("failed to write to stdout"));
    assert!(!stderr_of(&output).contains("panicked"));

    // EBADF: a read-only stdout descriptor (was silent 0).
    let read_only_path = cwd.join("read-only.txt");
    std::fs::write(&read_only_path, "x").unwrap();
    let output = command(&cwd, &["--help"])
        .stdout(Stdio::from(File::open(&read_only_path).unwrap()))
        .stderr(Stdio::piped())
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(1), "{}", stderr_of(&output));
    assert!(stderr_of(&output).contains("Bad file descriptor"));

    // Closed pipe: conventional death by SIGPIPE, silent.
    let (peer, ours) = UnixStream::pair().unwrap();
    drop(peer);
    let output = command(&cwd, &["--version"])
        .stdout(Stdio::from(OwnedFd::from(ours)))
        .stderr(Stdio::piped())
        .output()
        .unwrap();
    assert_eq!(output.status.signal(), Some(13));
    assert_eq!(stderr_of(&output), "");

    // An argument error keeps exit 2 even when stderr
    // cannot take the diagnostic; never panic 101.
    let output = command(&cwd, &["--no-such-flag"])
        .stdout(Stdio::piped())
        .stderr(dev_full())
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(2));

    let _ = std::fs::remove_dir_all(&cwd);
}

#[cfg(target_os = "linux")]
#[test]
fn desktop_window_open_failure_is_fail_closed_not_a_panic() {
    // ADR-463: every window-open site used expect, so a
    // first launch with no display (SSH, a headless box, a
    // service unit) panicked at 101 with a thread message
    // instead of naming the failure like the overlay demo
    // and the argument parser already do.
    let cwd = temp_dir("window-open");
    for args in [&[][..], &["--design-preview"][..], &["--workbench"][..]] {
        let output = command(&cwd, args)
            .env_remove("DISPLAY")
            .env_remove("WAYLAND_DISPLAY")
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .output()
            .unwrap();
        assert_eq!(
            output.status.code(),
            Some(1),
            "{args:?}: {}",
            stderr_of(&output)
        );
        assert!(
            stderr_of(&output).contains("failed to open"),
            "{args:?}: {}",
            stderr_of(&output)
        );
        assert!(
            !stderr_of(&output).contains("panicked"),
            "{args:?}: {}",
            stderr_of(&output)
        );
    }
    let _ = std::fs::remove_dir_all(&cwd);
}
