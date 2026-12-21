//! ADR-227: stdout/stderr write failures are fail-closed
//! with exact exit behaviour, never a panic (101) and never
//! a silent success. Unix-only: `/dev/full` (ENOSPC), a
//! read-only descriptor (EBADF, which std's print macros
//! swallow), and a closed pipe (SIGPIPE) are the measured
//! failure shapes.
#![cfg(unix)]

use std::fs::File;
use std::os::fd::OwnedFd;
use std::os::unix::net::UnixStream;
use std::os::unix::process::ExitStatusExt as _;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("va-stdout-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn command(cwd: &Path, args: &[&str]) -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_vibe-assembly"));
    cmd.args(args)
        .current_dir(cwd)
        .env("VIBE_ROUTER_URL", "http://127.0.0.1:9")
        .stdin(Stdio::null());
    cmd
}

fn dev_full() -> Stdio {
    Stdio::from(File::options().write(true).open("/dev/full").unwrap())
}

fn read_only(cwd: &Path) -> Stdio {
    let path = cwd.join("read-only.txt");
    std::fs::write(&path, "x").unwrap();
    Stdio::from(File::open(path).unwrap())
}

fn closed_pipe() -> Stdio {
    let (peer, ours) = UnixStream::pair().unwrap();
    drop(peer);
    Stdio::from(OwnedFd::from(ours))
}

fn stderr_of(output: &Output) -> String {
    String::from_utf8_lossy(&output.stderr).to_string()
}

#[test]
fn stdout_write_failure_exits_1_or_sigpipe_never_101_or_0() {
    let cwd = temp_dir("cli-stdout");

    // ENOSPC: exit 1, the failure named on stderr, no panic.
    let output = command(&cwd, &["profile"])
        .stdout(dev_full())
        .stderr(Stdio::piped())
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(1), "{}", stderr_of(&output));
    assert!(
        stderr_of(&output).contains("failed to write to stdout"),
        "{}",
        stderr_of(&output)
    );
    assert!(!stderr_of(&output).contains("panicked"));

    // EBADF: std's println! swallowed this into exit 0.
    let output = command(&cwd, &["profile"])
        .stdout(read_only(&cwd))
        .stderr(Stdio::piped())
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(1), "{}", stderr_of(&output));
    assert!(
        stderr_of(&output).contains("Bad file descriptor"),
        "{}",
        stderr_of(&output)
    );

    // Closed pipe: conventional death by SIGPIPE, silent.
    let output = command(&cwd, &["profile"])
        .stdout(closed_pipe())
        .stderr(Stdio::piped())
        .output()
        .unwrap();
    assert_eq!(output.status.signal(), Some(13));
    assert_eq!(stderr_of(&output), "");

    let _ = std::fs::remove_dir_all(&cwd);
}

#[test]
fn clap_and_stderr_failures_keep_exact_codes() {
    let cwd = temp_dir("cli-clap");

    // --help to a full disk used to exit 0 undelivered.
    let output = command(&cwd, &["--help"])
        .stdout(dev_full())
        .stderr(Stdio::piped())
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(1), "{}", stderr_of(&output));
    assert!(stderr_of(&output).contains("failed to write to stdout"));

    // --version to a closed pipe dies by SIGPIPE.
    let output = command(&cwd, &["--version"])
        .stdout(closed_pipe())
        .stderr(Stdio::piped())
        .output()
        .unwrap();
    assert_eq!(output.status.signal(), Some(13));

    // A usage error keeps clap's exit 2 even when stderr
    // cannot take the diagnostic; never the old panic 101.
    let output = command(&cwd, &["--no-such-flag"])
        .stdout(Stdio::piped())
        .stderr(dev_full())
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(2));

    // A command refusal whose diagnostic cannot land keeps
    // its own exit 1 (stderr /dev/full used to panic 101).
    let output = command(&cwd, &["status"])
        .stdout(Stdio::piped())
        .stderr(dev_full())
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(1));

    let _ = std::fs::remove_dir_all(&cwd);
}
