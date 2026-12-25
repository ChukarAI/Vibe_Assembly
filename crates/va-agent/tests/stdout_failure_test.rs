//! ADR-227: the agent binary shares the human CLI's
//! fail-closed stdout/stderr behaviour (its command surface
//! is the same `commands` module): ENOSPC/EBADF exit 1
//! naming the failure, a closed pipe dies by SIGPIPE, and
//! clap help/version never exit 0 undelivered. Unix-only,
//! for the measured failure shapes.
#![cfg(unix)]

use std::fs::File;
use std::os::fd::OwnedFd;
use std::os::unix::net::UnixStream;
use std::os::unix::process::ExitStatusExt as _;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("va-agent-stdout-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn command(cwd: &Path, args: &[&str]) -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_vibe-assembly-agent"));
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
    let cwd = temp_dir("agent-stdout");

    // ENOSPC on a plain report and on a JSON error report.
    for args in [&["roles"][..], &["models", "--json"][..]] {
        let output = command(&cwd, args)
            .stdout(dev_full())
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
            stderr_of(&output).contains("failed to write to stdout"),
            "{args:?}: {}",
            stderr_of(&output)
        );
        assert!(!stderr_of(&output).contains("panicked"));
    }

    // EBADF: std's println! swallowed this into exit 0.
    let output = command(&cwd, &["roles"])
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
    let output = command(&cwd, &["roles"])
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
    let cwd = temp_dir("agent-clap");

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

    // ADR-455: a stated argument after --help or --version
    // refuses at exit 2 instead of dropping silently behind
    // the display; one stated --json beside it still answers
    // the display document.
    for args in [
        vec!["--help", "roles"],
        vec!["--version", "bogus"],
        vec!["-hV"],
        vec!["roles", "--help", "bogus"],
    ] {
        let output = command(&cwd, &args)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .output()
            .unwrap();
        assert_eq!(output.status.code(), Some(2), "{args:?}");
        assert!(
            stderr_of(&output).contains("would be dropped"),
            "{args:?}: {}",
            stderr_of(&output)
        );
    }
    let output = command(&cwd, &["--help", "--json"])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(0), "{}", stderr_of(&output));

    // ADR-456: a stated --json before the display binds the
    // document too, as on the human CLI; the order of the two
    // stated flags is not a guess. Before a real subcommand,
    // or stated alone, it refuses by name at exit 2 and
    // executes nothing (a bare --json never starts the MCP
    // server, and --json init creates no directory).
    for args in [
        vec!["--json", "--help"],
        vec!["--json", "-h"],
        vec!["--json", "help"],
        vec!["--json", "help", "roles"],
    ] {
        let output = command(&cwd, &args)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .output()
            .unwrap();
        assert_eq!(output.status.code(), Some(0), "{args:?}");
        let stdout = String::from_utf8_lossy(&output.stdout).to_string();
        let doc: serde_json::Value = serde_json::from_str(&stdout).unwrap();
        assert_eq!(doc["kind"], "help", "{args:?}: {stdout}");
    }
    for args in [vec!["--json", "--version"], vec!["--json", "-V"]] {
        let output = command(&cwd, &args)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .output()
            .unwrap();
        assert_eq!(output.status.code(), Some(0), "{args:?}");
        let stdout = String::from_utf8_lossy(&output.stdout).to_string();
        let doc: serde_json::Value = serde_json::from_str(&stdout).unwrap();
        assert_eq!(doc["kind"], "version", "{args:?}: {stdout}");
        assert_eq!(doc["name"], "vibe-assembly-agent", "{args:?}: {stdout}");
    }
    for (args, phrase) in [
        (vec!["--json"], "beside --help"),
        (vec!["--json", "roles"], "put --json after the subcommand"),
        (
            vec!["--json", "roles", "--json"],
            "put --json after the subcommand",
        ),
        (
            vec!["--json", "up", "--json"],
            "put --json after the subcommand",
        ),
        (
            vec!["--json", "init", "demo456"],
            "put --json after the subcommand",
        ),
        (vec!["--json", "mcp"], "drop --json"),
    ] {
        let output = command(&cwd, &args)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .output()
            .unwrap();
        assert_eq!(output.status.code(), Some(2), "{args:?}");
        let stdout = String::from_utf8_lossy(&output.stdout).to_string();
        let doc: serde_json::Value = serde_json::from_str(&stdout).unwrap();
        assert_eq!(doc["kind"], "usage_error", "{args:?}: {stdout}");
        assert_eq!(doc["next_action"], "fix_arguments", "{args:?}: {stdout}");
        assert!(
            doc["error"].as_str().is_some_and(|e| e.contains(phrase)),
            "{args:?}: {stdout}"
        );
    }
    assert!(
        !cwd.join("demo456").exists(),
        "refused init created a directory"
    );

    // ADR-457: an exact human-CLI command stated on the
    // agent binary names its home instead of a bare
    // unrecognized subcommand or a misleading similar tip
    // (blocks tipped logs, version named nothing).
    for (args, phrase) in [
        (vec!["chat", "list", "--json"], "vibe-assembly chat"),
        (vec!["sync", "inspect", "x", "--json"], "vibe-assembly sync"),
        (vec!["profile", "--json"], "vibe-assembly profile"),
        (vec!["blocks", "x.rs", "--json"], "vibe-assembly blocks"),
        (vec!["reset", "--json"], "vibe-assembly reset"),
        (
            vec!["agent", "roles", "--json"],
            "vibe-assembly agent roles",
        ),
        (vec!["version", "--json"], "--version"),
        (vec!["summary", "--json"], "vibe-assembly --summary"),
    ] {
        let output = command(&cwd, &args)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .output()
            .unwrap();
        assert_eq!(output.status.code(), Some(2), "{args:?}");
        let stdout = String::from_utf8_lossy(&output.stdout).to_string();
        let doc: serde_json::Value = serde_json::from_str(&stdout).unwrap();
        assert_eq!(doc["kind"], "usage_error", "{args:?}: {stdout}");
        assert_eq!(doc["next_action"], "fix_arguments", "{args:?}: {stdout}");
        assert!(
            doc["error"]
                .as_str()
                .is_some_and(|e| { e.contains(phrase) && e.contains("nothing was executed") }),
            "{args:?}: {stdout}"
        );
        assert!(!stdout.contains("similar subcommand"), "{args:?}: {stdout}");
    }
    let output = command(&cwd, &["help", "chat"])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(2));
    assert!(
        stderr_of(&output).contains("vibe-assembly chat"),
        "{}",
        stderr_of(&output)
    );

    // ADR-459: the leaf placement on the one agent-binary
    // command with no --json shape names the fix, as the
    // top-level placement already did; a bound leaf --json
    // still binds.
    let output = command(&cwd, &["mcp", "--json"])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(2));
    let stdout = String::from_utf8_lossy(&output.stdout).to_string();
    let doc: serde_json::Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(doc["kind"], "usage_error", "{stdout}");
    assert_eq!(doc["next_action"], "fix_arguments", "{stdout}");
    assert!(
        doc["error"].as_str().is_some_and(|e| {
            e.contains("mcp speaks JSON-RPC")
                && e.contains("nothing was executed")
                && !e.contains("unexpected argument")
        }),
        "{stdout}"
    );
    let output = command(&cwd, &["roles", "--json"])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(0), "{}", stderr_of(&output));

    // A usage error keeps clap's exit 2 even when stderr
    // cannot take the diagnostic; never the old panic 101.
    let output = command(&cwd, &["--no-such-flag"])
        .stdout(Stdio::piped())
        .stderr(dev_full())
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(2));

    let _ = std::fs::remove_dir_all(&cwd);
}

#[test]
fn mcp_response_write_failure_is_a_server_error_never_silent() {
    // ADR-228: the MCP writer used io::stdout(), whose EBADF
    // swallow exited 0 with every response lost on a
    // read-only stdout. All three failure shapes now exit 1
    // with the server diagnostic on stderr; a protocol
    // server reports through its error channel, so even a
    // closed pipe is exit 1 here, not SIGPIPE death.
    use std::io::Write as _;
    let cwd = temp_dir("agent-mcp");
    let request = b"{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"initialize\",\"params\":{}}\n";

    for (label, stdout) in [
        ("dev-full", dev_full()),
        ("read-only", read_only(&cwd)),
        ("closed-pipe", closed_pipe()),
    ] {
        let mut child = command(&cwd, &["mcp"])
            .stdin(Stdio::piped())
            .stdout(stdout)
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        child.stdin.take().unwrap().write_all(request).unwrap();
        let output = child.wait_with_output().unwrap();
        assert_eq!(
            output.status.code(),
            Some(1),
            "{label}: {}",
            stderr_of(&output)
        );
        assert!(
            stderr_of(&output).contains("MCP server error"),
            "{label}: {}",
            stderr_of(&output)
        );
        assert!(!stderr_of(&output).contains("panicked"), "{label}");
    }

    let _ = std::fs::remove_dir_all(&cwd);
}
