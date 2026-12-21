//! ADR-229: human output on a terminal cannot carry
//! terminal-control forgeries from stranger text. A
//! workspace file named with an OSC 52 clipboard sequence
//! used to write the operator's clipboard when the repomap
//! printed it, and the same name in an error line did it
//! through stderr; only the queue/TUI renderers sanitised
//! their fields. The shared print layer now strips escape
//! sequences (plain SGR colour excepted) when the
//! descriptor is a terminal, and piped output stays
//! byte-exact. Unix-only, for the pty.
#![cfg(unix)]

use std::ffi::CStr;
use std::fs::File;
use std::io::Read as _;
use std::os::fd::{FromRawFd as _, OwnedFd};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

const EVIL_NAME: &str = "evil\u{1b}]52;c;aGVsbG8=\u{7}.rs";

fn temp_workspace(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("va-terminal-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join(".ai")).unwrap();
    std::fs::write(dir.join(EVIL_NAME), "pub fn hello() {}\n").unwrap();
    std::fs::write(dir.join("normal.rs"), "pub fn world() {}\n").unwrap();
    dir
}

fn command(root: &Path, args: &[&str]) -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_vibe-assembly"));
    cmd.arg("--root")
        .arg(root)
        .args(args)
        .env("VIBE_ROUTER_URL", "http://127.0.0.1:9")
        .stdin(Stdio::null());
    cmd
}

/// Run with stdout and stderr on a pty slave, as an
/// operator's terminal presents them, and return everything
/// the terminal received.
fn run_on_terminal(root: &Path, args: &[&str]) -> (Option<i32>, Vec<u8>) {
    // SAFETY: posix_openpt/grantpt/unlockpt/ptsname are the
    // libc pty allocation calls; the master fd is owned by
    // the File below, the slave path is copied out of the
    // static ptsname buffer before any other call, and the
    // slave File is handed to the child as its stdio.
    let (master, slave_path) = unsafe {
        extern "C" {
            fn posix_openpt(flags: i32) -> i32;
            fn grantpt(fd: i32) -> i32;
            fn unlockpt(fd: i32) -> i32;
            fn ptsname(fd: i32) -> *const std::ffi::c_char;
        }
        const O_RDWR: i32 = 0o2;
        const O_NOCTTY: i32 = 0o400;
        let fd = posix_openpt(O_RDWR | O_NOCTTY);
        assert!(fd >= 0, "posix_openpt failed");
        assert_eq!(grantpt(fd), 0, "grantpt failed");
        assert_eq!(unlockpt(fd), 0, "unlockpt failed");
        let name = ptsname(fd);
        assert!(!name.is_null(), "ptsname failed");
        let path = CStr::from_ptr(name).to_string_lossy().into_owned();
        (File::from(OwnedFd::from_raw_fd(fd)), path)
    };
    let slave = File::options()
        .read(true)
        .write(true)
        .open(&slave_path)
        .unwrap();
    let mut child = command(root, args)
        .stdout(Stdio::from(slave.try_clone().unwrap()))
        .stderr(Stdio::from(slave))
        .spawn()
        .unwrap();
    let mut received = Vec::new();
    let mut master = master;
    let mut chunk = [0u8; 8192];
    loop {
        match master.read(&mut chunk) {
            Ok(0) => break,
            Ok(n) => received.extend_from_slice(&chunk[..n]),
            // EIO is how a pty master reports the last slave
            // closing on Linux.
            Err(_) => break,
        }
    }
    let status = child.wait().unwrap();
    (status.code(), received)
}

#[test]
fn hostile_file_name_cannot_drive_the_terminal() {
    let root = temp_workspace("pty");

    // Stdout: the repomap prints the hostile name; the OSC
    // clipboard payload must not reach the terminal, while
    // the name's readable shape and the palette's SGR
    // colour survive.
    let (code, received) = run_on_terminal(&root, &["repomap"]);
    let text = String::from_utf8_lossy(&received);
    assert_eq!(code, Some(0), "{text}");
    assert!(!received.windows(4).any(|w| w == b"\x1b]52"), "{text:?}");
    assert!(!text.contains("aGVsbG8"), "{text:?}");
    assert!(text.contains("evil .rs"), "{text:?}");
    assert!(text.contains("normal.rs"), "{text:?}");

    // Stderr: an unreadable hostile path in an error line
    // takes the same boundary.
    let missing = format!("missing-{EVIL_NAME}");
    let (code, received) = run_on_terminal(&root, &["blocks", &missing]);
    let text = String::from_utf8_lossy(&received);
    assert_eq!(code, Some(1), "{text}");
    assert!(!received.windows(4).any(|w| w == b"\x1b]52"), "{text:?}");
    assert!(!text.contains("aGVsbG8"), "{text:?}");

    // Piped output is byte-exact: the same repomap through
    // a pipe keeps the name's raw bytes for whoever
    // consumes them as data.
    let output = command(&root, &["repomap"])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .unwrap();
    assert!(output.status.success());
    assert!(
        output.stdout.windows(4).any(|w| w == b"\x1b]52"),
        "piped repomap must stay byte-exact"
    );

    let _ = std::fs::remove_dir_all(&root);
}
