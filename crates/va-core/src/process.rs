//! Shared child-process helpers for the workspace's non-interactive spawns.
//!
//! A GUI-subsystem process on Windows hands every child a fresh console
//! window unless the child is created with `CREATE_NO_WINDOW`. The desktop
//! ships as a GUI binary, so git probes, cargo checks, and verification
//! commands spawned from library code route through [`quiet_command`] and
//! never flash a console. Captured stdout/stderr piping is unaffected on
//! every platform; on non-Windows platforms this is a no-op.

use std::ffi::{OsStr, OsString};
use std::fmt;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};
use std::sync::atomic::{AtomicBool, Ordering};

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
    install_terminal_safe_panic_hook();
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

/// One `read` that retries `Interrupted` (ADR-226).
///
/// A signal landing during a blocking read surfaces as
/// `ErrorKind::Interrupted` (EINTR); it is not EOF, not a
/// timeout, and not a failure of the peer. `read_to_end`,
/// `read_exact`, and `write_all` retry it internally, but
/// every hand-rolled read loop in the workspace treated it
/// as terminal: the HTTP exchange failed with `read:
/// Interrupted system call`, pipe drains stopped early and
/// silently truncated captured output, and the MCP/stdin
/// frame readers exited. Measured first in the wave 140
/// suite run (`hostile_endpoint_shapes_fail_closed` under
/// load, green standalone). Callers with a total deadline
/// re-check it at their loop top, so the retry cannot
/// outlive the budget; per-read socket timeouts still bound
/// each attempt exactly as std's own retrying readers do.
pub fn read_retry_interrupted(
    reader: &mut impl std::io::Read,
    buf: &mut [u8],
) -> std::io::Result<usize> {
    loop {
        match reader.read(buf) {
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            other => return other,
        }
    }
}

/// Whether any stderr diagnostic failed to write (ADR-227).
/// Stderr is diagnostics, not the product: a failed diagnostic
/// never stops the command mid-flight (the work may still be
/// exactly what the operator asked for), but it must never
/// read as success either, so the binaries fold this into
/// their exit code through
/// [`exit_code_after_stderr_failure`].
static STDERR_WRITE_FAILED: AtomicBool = AtomicBool::new(false);

/// Exit code for a stdout consumer that closed the pipe:
/// 128 + SIGPIPE, the status a shell reports for the
/// conventional Unix death by that signal.
pub const BROKEN_PIPE_EXIT_CODE: u8 = 141;

/// Serialises whole print units across threads, the job
/// std's stdout lock did before ADR-227 bypassed it (see
/// [`write_stdout_bytes`]).
static STDOUT_PRINT_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
static STDERR_PRINT_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn print_lock(lock: &std::sync::Mutex<()>) -> std::sync::MutexGuard<'_, ()> {
    // A thread that panicked mid-print must not turn every
    // later print into a second panic.
    lock.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// One formatted unit as bytes, newline included, so the
/// write below is a single `write_all` (which retries
/// `Interrupted` internally, ADR-226's write side) and a
/// failure surfaces at this print, not at a later drain.
fn format_unit(args: fmt::Arguments<'_>, newline: bool) -> String {
    let mut text = args.to_string();
    if newline {
        text.push('\n');
    }
    text
}

/// Whether a descriptor is a terminal, probed once: a
/// process's stdout/stderr target does not change under it,
/// and streamed chat deltas print many small units.
fn stdout_is_terminal() -> bool {
    use std::io::IsTerminal as _;
    static IS_TERMINAL: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *IS_TERMINAL.get_or_init(|| std::io::stdout().is_terminal())
}

fn stderr_is_terminal() -> bool {
    use std::io::IsTerminal as _;
    static IS_TERMINAL: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *IS_TERMINAL.get_or_init(|| std::io::stderr().is_terminal())
}

/// Strip terminal-control forgeries from one print unit
/// (ADR-229). Human output interpolates stranger text
/// everywhere — workspace file names in the repomap, model
/// replies in chat, Router errors, seeded `.ai` state, argv
/// echoed by clap — and only the queue/TUI renderers
/// sanitised their fields, so a file named
/// `evil<ESC>]52;c;…<BEL>.rs` wrote the operator's clipboard
/// when the repomap printed it, and the same name in an
/// error line did it through stderr. The shared print layer
/// is the one place every human unit passes, so it is the
/// boundary: on a terminal, escape sequences are removed
/// except plain SGR colour (`ESC[…m`, digits/`;`/`:` only —
/// the palette's and clap's whole vocabulary), string
/// sequences (OSC/DCS/APC/PM/SOS, clipboard and hyperlink
/// carriers) are removed whole, and C0 controls other than
/// newline/tab, DEL, C1 controls (including the single-char
/// CSI/OSC introducers), and bidi/line-separator forgeries
/// become a space. An escape split across streamed print
/// units fails closed: the incomplete tail is dropped and
/// the next unit's continuation is inert text. Callers
/// apply this only when the descriptor is a terminal, so
/// piped output — JSON, diffs, file dumps — stays
/// byte-exact.
pub fn sanitize_terminal_output(text: &str) -> std::borrow::Cow<'_, str> {
    fn forged(c: char) -> bool {
        (c.is_control() && c != '\n' && c != '\t')
            || matches!(
                c,
                '\u{061c}'
                    | '\u{200e}'
                    | '\u{200f}'
                    | '\u{2028}'
                    | '\u{2029}'
                    | '\u{202a}'..='\u{202e}'
                    | '\u{2066}'..='\u{2069}'
            )
    }
    if !text.chars().any(|c| c == '\u{1b}' || forged(c)) {
        return std::borrow::Cow::Borrowed(text);
    }
    let mut out = String::with_capacity(text.len());
    let mut chars = text.chars().peekable();
    while let Some(c) = chars.next() {
        if c != '\u{1b}' {
            out.push(if forged(c) { ' ' } else { c });
            continue;
        }
        // One escape sequence, consumed whole or not at all.
        match chars.next() {
            None => out.push(' '),
            Some('[') => {
                // CSI: parameter bytes, intermediate bytes,
                // one final byte. Only plain SGR survives.
                let mut params = String::new();
                let mut plain = true;
                let mut final_byte = None;
                for next in chars.by_ref() {
                    match next {
                        '\u{30}'..='\u{3f}' => {
                            if !matches!(next, '0'..='9' | ';' | ':') {
                                plain = false;
                            }
                            params.push(next);
                        }
                        '\u{20}'..='\u{2f}' => plain = false,
                        '\u{40}'..='\u{7e}' => {
                            final_byte = Some(next);
                            break;
                        }
                        _ => {
                            // Malformed (a control or text byte
                            // inside the sequence): drop what
                            // was consumed, keep the byte itself
                            // under the ordinary rules.
                            plain = false;
                            final_byte = Some(next);
                            break;
                        }
                    }
                    if params.len() > 64 {
                        plain = false;
                    }
                }
                match final_byte {
                    Some('m') if plain && params.len() <= 64 => {
                        out.push_str("\u{1b}[");
                        out.push_str(&params);
                        out.push('m');
                    }
                    Some(next) if forged(next) || next == '\u{1b}' => out.push(' '),
                    Some(next) if !('\u{40}'..='\u{7e}').contains(&next) => {
                        out.push(' ');
                        out.push(next);
                    }
                    _ => out.push(' '),
                }
            }
            Some(kind @ (']' | 'P' | 'X' | '^' | '_')) => {
                // String sequence: runs to BEL (OSC only, the
                // clipboard/hyperlink terminator) or ST
                // (ESC \), or the end of the unit. The whole
                // payload is dropped, never printed.
                let mut previous_escape = false;
                for next in chars.by_ref() {
                    if kind == ']' && next == '\u{7}' {
                        break;
                    }
                    if previous_escape && next == '\\' {
                        break;
                    }
                    previous_escape = next == '\u{1b}';
                }
                out.push(' ');
            }
            Some(first) => {
                // Fe/Fs/nF escape: intermediate bytes then a
                // final byte. `first` may itself be the final
                // byte (ESC c, ESC 7, ESC =); intermediates
                // (ESC ( B, ESC # 8) run to their final.
                if ('\u{20}'..='\u{2f}').contains(&first) {
                    for next in chars.by_ref() {
                        if !('\u{20}'..='\u{2f}').contains(&next) {
                            break;
                        }
                    }
                }
                out.push(' ');
            }
        }
    }
    std::borrow::Cow::Owned(out)
}

/// One print unit made terminal-safe when its descriptor is
/// a terminal, byte-exact otherwise (ADR-229).
fn terminal_safe_unit(text: String, is_terminal: bool) -> String {
    if is_terminal {
        sanitize_terminal_output(&text).into_owned()
    } else {
        text
    }
}

/// Install the terminal-safe panic hook (ADR-229), once.
/// The default hook prints the panic payload and location
/// raw: a panic naming a hostile workspace path would carry
/// the same escape forgeries the print layer now strips,
/// through the one output path that bypasses it. The
/// replacement keeps the default shape (thread, location,
/// payload, backtrace note — and a real backtrace when
/// `RUST_BACKTRACE` asks for one) with the whole unit
/// sanitised on a terminal and byte-exact off one. A panic
/// is still a bug and still exits 101; this only refuses to
/// let its message drive the terminal.
pub fn install_terminal_safe_panic_hook() {
    static INSTALLED: std::sync::Once = std::sync::Once::new();
    INSTALLED.call_once(|| {
        std::panic::set_hook(Box::new(|info| {
            let thread = std::thread::current();
            let name = thread.name().unwrap_or("<unnamed>");
            let location = info
                .location()
                .map(|loc| format!("{}:{}:{}", loc.file(), loc.line(), loc.column()))
                .unwrap_or_else(|| "<unknown>".to_string());
            let payload: &str = if let Some(text) = info.payload().downcast_ref::<&str>() {
                text
            } else if let Some(text) = info.payload().downcast_ref::<String>() {
                text
            } else {
                "Box<dyn Any>"
            };
            let mut text = format!("thread '{name}' panicked at {location}:\n{payload}\n");
            let backtrace_asked = ["RUST_BACKTRACE", "RUST_LIB_BACKTRACE"]
                .iter()
                .any(|var| {
                    std::env::var_os(var).is_some_and(|value| value != "0" && !value.is_empty())
                });
            if backtrace_asked {
                text.push_str(&format!(
                    "stack backtrace:\n{}\n",
                    std::backtrace::Backtrace::force_capture()
                ));
            } else {
                text.push_str(
                    "note: run with `RUST_BACKTRACE=1` environment variable to display a backtrace\n",
                );
            }
            let text = terminal_safe_unit(text, stderr_is_terminal());
            let _ = write_stderr_bytes(text.as_bytes());
        }));
    });
}

/// Write to stdout itself, not through `io::stdout()`:
/// std's handle swallows EBADF by design, so a read-only
/// stdout descriptor measured exit 0 with every byte lost,
/// and no `io::stdout()` write can ever report it. On Unix
/// the descriptor is written directly (borrowed, never
/// closed here); a descriptor closed before startup is
/// still std-sanitised to `/dev/null` and indistinguishable
/// from an operator's `>/dev/null`, which stays success.
/// Non-Unix keeps the std handle, where ENOSPC and broken
/// pipe still surface and only the invalid-handle case
/// keeps std's swallow.
pub fn write_stdout_bytes(bytes: &[u8]) -> std::io::Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::io::FromRawFd as _;
        // SAFETY: descriptor 1 is borrowed for this write
        // only; ManuallyDrop keeps the File wrapper from
        // closing a descriptor this code does not own.
        let mut stdout = std::mem::ManuallyDrop::new(unsafe { std::fs::File::from_raw_fd(1) });
        stdout.write_all(bytes)
    }
    #[cfg(not(unix))]
    {
        let mut stdout = std::io::stdout().lock();
        stdout.write_all(bytes)?;
        stdout.flush()
    }
}

/// Write raw bytes to stdout, terminating exactly as a
/// failed print does (ADR-228). For writers with no error
/// channel of their own, above all the MCP streaming
/// notification sinks: they used to ignore every write
/// result, so a run kept mutating a workspace after its
/// only observer's pipe had closed. The lock is the print
/// lock, so a notification unit cannot interleave with a
/// print unit.
pub fn emit_stdout_bytes(bytes: &[u8]) {
    let result = {
        let _guard = print_lock(&STDOUT_PRINT_LOCK);
        write_stdout_bytes(bytes)
    };
    if let Err(error) = result {
        stdout_write_failure(&error);
    }
}

/// The stderr twin of [`write_stdout_bytes`], descriptor 2.
fn write_stderr_bytes(bytes: &[u8]) -> std::io::Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::io::FromRawFd as _;
        // SAFETY: as write_stdout_bytes, for descriptor 2.
        let mut stderr = std::mem::ManuallyDrop::new(unsafe { std::fs::File::from_raw_fd(2) });
        stderr.write_all(bytes)
    }
    #[cfg(not(unix))]
    {
        let mut stderr = std::io::stderr().lock();
        stderr.write_all(bytes)?;
        stderr.flush()
    }
}

/// Terminate for a broken stdout pipe the Unix way: die by
/// SIGPIPE itself, so pipelines and supervisors see the
/// conventional signal death, not a panic (101) and not a
/// success. The default disposition is restored only now,
/// at the point of termination: restoring it at startup
/// would also kill the process when a Router socket write
/// meets a closed peer, which must stay an ordinary
/// fail-closed error. Non-Unix has no SIGPIPE to raise, so
/// it exits with the same 141 a shell would report.
fn die_broken_pipe() -> ! {
    #[cfg(unix)]
    {
        // SAFETY: `signal`/`raise` are the libc calls every
        // Unix target links; SIGPIPE is 13 and SIG_DFL is 0
        // on Linux, macOS, and the BSDs. The process is
        // terminating either way, so no other thread can
        // observe the restored disposition in normal work.
        unsafe {
            extern "C" {
                fn signal(signum: i32, handler: usize) -> usize;
                fn raise(signum: i32) -> i32;
            }
            signal(13, 0);
            raise(13);
        }
    }
    std::process::exit(i32::from(BROKEN_PIPE_EXIT_CODE))
}

/// A stdout write failed (ADR-227): the product of a CLI
/// command is its output, so continuing unseen work (a run
/// mutating a workspace, a TUI looping) is the fail-open
/// path. A closed pipe is the consumer's deliberate choice
/// and dies by SIGPIPE with no diagnostic; every other
/// failure (ENOSPC on a full disk, EBADF on a read-only
/// descriptor, …) names itself on stderr, best-effort, and
/// exits 1. Never a panic, never a success. Immediate exit
/// skips destructors exactly as the old panic skipped the
/// rest of the command; the lock guards this can strand are
/// stale-by-dead-pid recoverable by design (ADR-192).
fn stdout_write_failure(error: &std::io::Error) -> ! {
    if error.kind() == std::io::ErrorKind::BrokenPipe {
        die_broken_pipe();
    }
    let _ = write_stderr_bytes(format!("error: failed to write to stdout: {error}\n").as_bytes());
    std::process::exit(1)
}

/// Print to stdout, fail-closed (ADR-227). This is the one
/// stdout path for both CLI binaries, reached through the
/// `va_println!`/`va_print!` macros they import as
/// `println!`/`print!`: std's macros panic on ENOSPC/EPIPE
/// (measured exit 101 for `profile`, `roles`, and
/// `models --json` to `/dev/full` and to a closed pipe) and
/// silently swallow EBADF (measured exit 0 with the output
/// lost on a read-only stdout descriptor).
pub fn print_stdout(args: fmt::Arguments<'_>, newline: bool) {
    let text = terminal_safe_unit(format_unit(args, newline), stdout_is_terminal());
    let result = {
        let _guard = print_lock(&STDOUT_PRINT_LOCK);
        write_stdout_bytes(text.as_bytes())
    };
    if let Err(error) = result {
        stdout_write_failure(&error);
    }
}

/// Flush stdout, fail-closed: the prompt/stream flushes
/// that used to ignore their result (`let _ = …flush()`)
/// now end the process exactly as a failed print does.
pub fn flush_stdout() {
    // Prints here are unbuffered descriptor writes, so
    // there is nothing of ours to drain; this still drains
    // any std-buffered write (the MCP writer's) and fails
    // closed if even that cannot land.
    if let Err(error) = std::io::stdout().lock().flush() {
        stdout_write_failure(&error);
    }
}

/// Print to stderr, fail-closed (ADR-227): std's `eprintln!`
/// panics when stderr is `/dev/full` (measured exit 101 on
/// a plain workspace refusal) and swallows EBADF. Here a
/// failed diagnostic is recorded and the command runs on;
/// [`exit_code_after_stderr_failure`] turns an otherwise
/// successful exit into 1 and leaves a real failure code
/// (1, 2, 3, …) exactly as the command chose it.
pub fn print_stderr(args: fmt::Arguments<'_>, newline: bool) {
    let text = terminal_safe_unit(format_unit(args, newline), stderr_is_terminal());
    let result = {
        let _guard = print_lock(&STDERR_PRINT_LOCK);
        write_stderr_bytes(text.as_bytes())
    };
    if result.is_err() {
        STDERR_WRITE_FAILED.store(true, Ordering::SeqCst);
    }
}

/// Whether argv stated `--json` as a flag (ADR-448): a bare
/// `--json` token, or `--json=<value>` (which clap refuses for
/// a boolean flag, but the caller plainly asked for a
/// document), before any bare `--` separator. A `--json`
/// after `--` is positional data, and one inside another
/// flag's `=` value is that flag's value, so neither counts.
/// The program name (argv[0]) never counts.
pub fn argv_requests_json(argv: &[OsString]) -> bool {
    for arg in argv.iter().skip(1) {
        let Some(text) = arg.to_str() else {
            continue;
        };
        if text == "--" {
            return false;
        }
        if text == "--json" || text.starts_with("--json=") {
            return true;
        }
    }
    false
}

/// The JSON document a clap usage error answers with when the
/// caller stated `--json` (ADR-448): the same
/// `status`/`error` shape every runtime refusal uses, plus
/// the kind and next_action a machine caller switches on,
/// carrying clap's own rendered diagnostic (the typo, the
/// tip, the usage line) as the error text. Nothing executed.
pub fn usage_error_json(rendered: &str) -> String {
    serde_json::json!({
        "status": "error",
        "kind": "usage_error",
        "error": rendered.trim(),
        "next_action": "fix_arguments",
        "next_action_detail": "correct the arguments named in the error, or rerun with --help for the exact shape; nothing was executed",
    })
    .to_string()
}

/// The JSON document a clap help or version display answers
/// with when the caller stated `--json` (ADR-451): wave 363
/// gave a stated --json usage error a document and left help
/// and version as prose, so the first-touch probe a machine
/// caller runs to learn the surface answered a parse error at
/// exit 0. Help carries clap's rendered text whole in `help`;
/// version splits the rendered `name version` line into its
/// two stated fields. Nothing executed either way.
pub fn display_json(rendered: &str, is_version: bool) -> String {
    if is_version {
        let line = rendered.trim();
        let (name, version) = match line.rsplit_once(' ') {
            Some((name, version)) => (name, version),
            None => (line, ""),
        };
        return serde_json::json!({
            "status": "ok",
            "kind": "version",
            "name": name,
            "version": version,
            "next_action": "inspect",
            "next_action_detail": "the stated version is in the version field; rerun without --json for the human rendering",
        })
        .to_string();
    }
    serde_json::json!({
        "status": "ok",
        "kind": "help",
        "help": rendered.trim_end(),
        "next_action": "inspect",
        "next_action_detail": "the help text is stated whole in the help field; rerun without --json for the human rendering",
    })
    .to_string()
}

/// The refusal for a stated argument after a help or version
/// display flag (ADR-455): clap answers `--help` and
/// `--version` the moment it reaches them and never validates
/// what follows, so `--help roles` printed the top-level help
/// at exit 0 with the stated subcommand dropped and `-hV`
/// dropped the `V`, a false success the cold caller had to
/// guess at. Called only from the display branch of each
/// binary's parse, where clap has already validated every
/// token before the display flag and the flag bound as a flag
/// (never as a value, and the `help <subcommand>` path states
/// no display flag, so it returns `None` and clap validates
/// that path whole). One stated `--json` beside the display
/// flag still binds (ADR-451); anything else after it, a
/// second `--json`, or extra letters in the same short token
/// would be dropped and refuses by name.
pub fn display_trailing_refusal(argv: &[OsString]) -> Option<String> {
    let args: Vec<&OsString> = argv.iter().skip(1).collect();
    let mut json_before = false;
    for (index, arg) in args.iter().enumerate() {
        let Some(text) = arg.to_str() else {
            continue;
        };
        if text == "--" {
            return None;
        }
        if text == "--json" {
            json_before = true;
            continue;
        }
        let display = match text {
            "--help" | "-h" => Some("--help"),
            "--version" | "-V" => Some("--version"),
            _ => None,
        };
        if let Some(flag) = display {
            let trailing = &args[index + 1..];
            let binds = trailing.is_empty()
                || (!json_before && trailing.len() == 1 && trailing[0].to_str() == Some("--json"));
            if binds {
                return None;
            }
            let dropped = trailing
                .iter()
                .find(|token| token.to_str() != Some("--json") || json_before)
                .unwrap_or(&trailing[0]);
            return Some(format!(
                "error: stated argument {dropped:?} after `{flag}` would be dropped: {flag} displays and exits, so drop the trailing argument(s), or state {flag} last (for one subcommand, `<subcommand> --help` or `help <subcommand>`); nothing was executed"
            ));
        }
        // A short cluster opening with the display letter
        // (`-hV`, `-hx`, `-h=x`) displays and drops the rest
        // of the token. A cluster opening with another letter
        // is that flag's business (`-th` states a template),
        // and clap has already judged it before any display.
        if let Some(rest) = text.strip_prefix("-h").or_else(|| text.strip_prefix("-V")) {
            if !rest.is_empty() {
                let flag = if text.starts_with("-h") {
                    "--help"
                } else {
                    "--version"
                };
                return Some(format!(
                    "error: stated argument {text:?} would be dropped past `{flag}`: {flag} displays and exits, so state {flag} on its own and last; nothing was executed"
                ));
            }
        }
    }
    None
}

/// Commands only the agent surface owns (ADR-457): stated at
/// the human CLI top level they belong under its `agent`
/// group (or on the agent binary).
const AGENT_ONLY_COMMANDS: &[&str] = &[
    "roles",
    "roles-set",
    "roles-validate",
    "plan-create",
    "plan-preview",
    "plan-run",
    "plan-step",
    "plan-status",
    "plan-cancel",
    "runs",
    "logs",
    "resume",
    "cancel",
    "eval",
    "recommend",
];

/// Commands only the human CLI owns (ADR-457): stated on the
/// agent binary, or inside the delegated `agent` group, they
/// belong at the human CLI top level.
const CLI_ONLY_COMMANDS: &[&str] = &[
    "reset",
    "repomap",
    "graph",
    "diagnose",
    "prompt",
    "chat",
    "sync",
    "tui",
    "top",
    "profile",
    "session",
    "patch",
    "blocks",
    "harness",
    "computer-use",
];

/// Commands both binaries own at their top level but the
/// delegated `agent` group does not carry (ADR-457): stated
/// inside the group they belong one level up.
const TOP_LEVEL_ONLY_COMMANDS: &[&str] = &["up", "init", "mcp"];

/// The positional tokens of argv, skipping the stated flags
/// that can stand before a subcommand on either binary
/// (`--json`, `--summary`, `--root <value>`). Scanning stops
/// at a bare `--`, an unknown flag, or a non-UTF8 token:
/// past those, clap's own diagnostic is the honest one, and
/// a name stated as a flag value is data, never a command.
fn positional_tokens(argv: &[OsString]) -> Vec<&str> {
    let mut tokens = Vec::new();
    let mut args = argv.iter().skip(1);
    while let Some(arg) = args.next() {
        let Some(text) = arg.to_str() else {
            break;
        };
        match text {
            "--json" | "--summary" => {}
            "--root" => {
                let _ = args.next();
            }
            _ if text.starts_with("--root=") => {}
            _ if text.starts_with('-') => break,
            _ => tokens.push(text),
        }
    }
    tokens
}

/// The refusal for an exact command name stated on the wrong
/// surface (ADR-457): the two binaries and the delegated
/// `agent` group share most names, so a cold agent states a
/// known command on the wrong one first, but clap answered a
/// bare unrecognized subcommand or a misleading similar tip
/// (`roles` tipped `models`, `version` tipped `session`,
/// `blocks` tipped `logs`, `agent up` named no twin), and
/// the caller had to guess which surface owned the name it
/// already knew. An exact cross-surface name, a `version` or
/// `summary` stated as a subcommand, and the same names
/// under `help` refuse by name stating the exact invocation
/// that binds. A genuine typo returns `None` and keeps
/// clap's similar tip; a bound command never reaches here.
pub fn cross_surface_refusal(argv: &[OsString], agent_binary: bool) -> Option<String> {
    let tokens = positional_tokens(argv);
    let flag_refusal = |name: &str| -> Option<String> {
        match name {
            "version" => Some(
                "error: unrecognized subcommand 'version' here: version is a flag, run `vibe-assembly --version` or `vibe-assembly-agent --version` (beside --json for a document); nothing was executed"
                    .to_string(),
            ),
            "summary" => Some(
                "error: unrecognized subcommand 'summary' here: summary is a flag, run `vibe-assembly --summary`; nothing was executed"
                    .to_string(),
            ),
            _ => None,
        }
    };
    if agent_binary {
        return match tokens.as_slice() {
            [name, ..] if CLI_ONLY_COMMANDS.contains(name) => Some(format!(
                "error: unrecognized subcommand '{name}' here: {name} is a human CLI command, run `vibe-assembly {name} ...`; nothing was executed"
            )),
            ["agent", next, ..] => Some(format!(
                "error: unrecognized subcommand 'agent' here: this binary is the agent surface, run `vibe-assembly agent {next} ...` or drop the prefix here, `vibe-assembly-agent {next} ...`; nothing was executed"
            )),
            ["agent"] => Some(
                "error: unrecognized subcommand 'agent' here: this binary is the agent surface, run `vibe-assembly agent ...` or state the subcommand here, e.g. `vibe-assembly-agent roles --json`; nothing was executed"
                    .to_string(),
            ),
            ["help", name, ..] if CLI_ONLY_COMMANDS.contains(name) => Some(format!(
                "error: unrecognized subcommand '{name}' here: {name} is a human CLI command, run `vibe-assembly {name} --help`; nothing was executed"
            )),
            ["help", name, ..] => flag_refusal(name),
            [name, ..] => flag_refusal(name),
            [] => None,
        };
    }
    match tokens.as_slice() {
        [name, ..] if AGENT_ONLY_COMMANDS.contains(name) => Some(format!(
            "error: unrecognized subcommand '{name}' here: {name} is an agent-surface command, run `vibe-assembly agent {name} ...` (or `vibe-assembly-agent {name} ...`); nothing was executed"
        )),
        ["agent", name, ..]
            if TOP_LEVEL_ONLY_COMMANDS.contains(name) || CLI_ONLY_COMMANDS.contains(name) =>
        {
            Some(format!(
                "error: unrecognized subcommand '{name}' in the agent group: {name} sits at the top level, run `vibe-assembly {name} ...`; nothing was executed"
            ))
        }
        ["agent", "help", name, ..]
            if TOP_LEVEL_ONLY_COMMANDS.contains(name) || CLI_ONLY_COMMANDS.contains(name) =>
        {
            Some(format!(
                "error: unrecognized subcommand '{name}' in the agent group: {name} sits at the top level, run `vibe-assembly {name} --help`; nothing was executed"
            ))
        }
        ["agent", "agent", next, ..] => Some(format!(
            "error: unrecognized subcommand 'agent' in the agent group: state the subcommand once, run `vibe-assembly agent {next} ...`; nothing was executed"
        )),
        ["agent", name, ..] => flag_refusal(name),
        ["help", name, ..] if AGENT_ONLY_COMMANDS.contains(name) => Some(format!(
            "error: unrecognized subcommand '{name}' here: {name} is an agent-surface command, run `vibe-assembly agent {name} --help` (or `vibe-assembly-agent {name} --help`); nothing was executed"
        )),
        ["help", name, ..] => flag_refusal(name),
        [name, ..] => flag_refusal(name),
        [] => None,
    }
}

/// The refusal for a leaf `--json` on a command with no
/// JSON shape (ADR-459): ADR-338 named the fix when
/// `--json` stood before the subcommand (`--json run`
/// names `--stream-jsonl`), but the leaf placement a cold
/// agent states by habit on every other command
/// (`run --json`, `mcp --json`, `tui --json`,
/// `chat --json`, `chat handoff <id> --json`) answered
/// clap's bare unexpected argument, and handoff tipped
/// passing '--json' as a value, so the caller had to guess
/// whether the flag, the placement, or the command was
/// wrong. Called only from each binary's usage-error
/// branch, and only when clap's own diagnostic names
/// `--json` as the unexpected argument, so an unknown
/// flag beside it keeps clap's diagnostic for that flag
/// and a bound leaf `--json` never reaches here. The
/// words are ADR-338's, so both placements answer alike.
pub fn leaf_json_refusal(argv: &[OsString], agent_binary: bool, rendered: &str) -> Option<String> {
    if !rendered.contains("unexpected argument '--json'") {
        return None;
    }
    let tokens = positional_tokens(argv);
    let message = if agent_binary {
        match tokens.as_slice() {
            ["mcp", ..] => {
                "error: mcp speaks JSON-RPC on stdio and takes no --json flag; drop --json; nothing was executed"
            }
            _ => return None,
        }
    } else {
        match tokens.as_slice() {
            ["run", ..] => {
                "error: run has no --json shape; use `run --stream-jsonl` for machine-readable events; nothing was executed"
            }
            ["tui", ..] | ["top", ..] => {
                "error: tui is interactive and has no --json shape; drop --json; nothing was executed"
            }
            ["mcp", ..] => {
                "error: mcp speaks JSON-RPC on stdio and takes no --json flag; drop --json; nothing was executed"
            }
            ["chat"] => {
                "error: interactive chat has no --json shape; use `chat list --json` or `chat show <id> --json`; nothing was executed"
            }
            ["chat", "handoff", ..] => {
                "error: chat handoff prints task text to pipe into prompt and has no --json shape; drop --json; nothing was executed"
            }
            _ => return None,
        }
    };
    Some(message.to_string())
}

/// The refusal for a `--root` stated more than once
/// (ADR-461): `--root` is a clap global, so it binds
/// before the subcommand, after it, and inside the
/// delegated agent group, but stating it in two placements
/// silently kept the last and dropped the first, even a
/// stated root that does not exist (`--root nope status
/// --root . --json` answered the status document at exit
/// 0), while the same placement twice refused cannot-be-
/// used-multiple-times, so a cold agent that restated
/// --root beside the leaf ran against a workspace it never
/// chose and had to guess which stated root bound. Called
/// only from each binary's successful-parse branch, where
/// clap has already bound every token: no surface allows a
/// hyphen value, so an exact `--root` or `--root=` token
/// before a bare `--` is a stated root, never data, and
/// data after `--` is never counted.
pub fn duplicate_root_refusal(argv: &[OsString]) -> Option<String> {
    let mut stated = 0usize;
    for arg in argv.iter().skip(1) {
        let Some(text) = arg.to_str() else {
            continue;
        };
        if text == "--" {
            break;
        }
        if text == "--root" || text.starts_with("--root=") {
            stated += 1;
        }
    }
    (stated > 1).then(|| {
        "error: --root stated more than once: state one --root in one placement, before or after the subcommand; nothing was executed"
            .to_string()
    })
}

/// Fold a recorded stderr failure into a binary's exit
/// code: success becomes 1, failure codes pass through.
pub fn exit_code_after_stderr_failure(code: ExitCode) -> ExitCode {
    adjust_for_stderr_failure(code, STDERR_WRITE_FAILED.load(Ordering::SeqCst))
}

fn adjust_for_stderr_failure(code: ExitCode, stderr_failed: bool) -> ExitCode {
    if stderr_failed && code == ExitCode::SUCCESS {
        ExitCode::from(1)
    } else {
        code
    }
}

/// `println!` for the CLI binaries, fail-closed (ADR-227).
/// Imported as `println` in the four files that print, so
/// every existing call site keeps its shape and gains the
/// exact exit behaviour of [`print_stdout`].
#[macro_export]
macro_rules! va_println {
    () => {
        $crate::process::print_stdout(format_args!(""), true)
    };
    ($($t:tt)*) => {
        $crate::process::print_stdout(format_args!($($t)*), true)
    };
}

/// `print!` for the CLI binaries, fail-closed (ADR-227);
/// see [`va_println!`]. Flushed like every print here, so a
/// prompt is visible, or its failure fatal, before stdin
/// is read.
#[macro_export]
macro_rules! va_print {
    ($($t:tt)*) => {
        $crate::process::print_stdout(format_args!($($t)*), false)
    };
}

/// `eprintln!` for the CLI binaries, fail-closed (ADR-227);
/// see [`print_stderr`].
#[macro_export]
macro_rules! va_eprintln {
    () => {
        $crate::process::print_stderr(format_args!(""), true)
    };
    ($($t:tt)*) => {
        $crate::process::print_stderr(format_args!($($t)*), true)
    };
}

/// Detach `command` from this process's stdio (ADR-230):
/// stdin, stdout, and stderr all null. For spawns whose
/// output nobody reads — companion daemons started by
/// `up`, the desktop's external-link opener, deadline
/// `kill` helpers. Inheriting was never neutral: a daemon
/// holding the MCP server's stdout pipe open kept the
/// client waiting for an EOF that never came and wrote its
/// logs into the protocol stream, one holding stdin read
/// the operator's keystrokes or protocol frames, and one
/// holding the terminal wrote over the CLI's own output
/// long after `up` returned. Captured spawns state their
/// pipes explicitly instead (the gate, `run_bounded`,
/// doctor, eval checks); this is the shape for the rest.
pub fn null_stdio(command: &mut Command) {
    command
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null());
}

/// Put `command` in its own process group on Unix
/// (ADR-233), so a deadline can kill the whole tree with
/// [`kill_child_tree`] instead of only the direct child.
/// Every bounded spawn states this the same way: the gate
/// (ADR-129), eval checks, `run_bounded`, and doctor's
/// gate-tool probe, which was the last hand-rolled
/// deadline missing it — its grandchildren outlived the
/// stated kill. No-op off Unix, where the deadline kill
/// reaches the child itself.
pub fn own_process_group(command: &mut Command) {
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        command.process_group(0);
        // ADR-234: the group that lets a deadline kill the
        // tree also shields it from the terminal: Ctrl+C
        // signals the foreground group only, and a SIGTERM
        // to this process (an MCP client stopping its
        // server) reached nobody else, so the bounded tree
        // outlived the process that was supposed to bound
        // it. Install the forwarding handler before the
        // child exists; `guard_child_tree` registers the
        // group once spawned.
        install_tree_signal_handlers();
    }
    #[cfg(not(unix))]
    {
        let _ = command;
    }
}

/// Process groups of bounded children currently being
/// waited on (ADR-234), as pgids; 0 is an empty slot. The
/// signal handler reads this, so it is plain atomics only:
/// no allocation, no locking, nothing that is not
/// async-signal-safe to touch from a handler.
#[cfg(unix)]
static GUARDED_TREE_GROUPS: [std::sync::atomic::AtomicI32; 128] =
    [const { std::sync::atomic::AtomicI32::new(0) }; 128];

/// ADR-234: this process is being terminated by a signal
/// whose default action is death (SIGHUP, SIGINT, SIGQUIT,
/// SIGTERM). Kill every guarded child tree first: those
/// children sit in their own process groups (ADR-233), so
/// the signal that reached this process never reached
/// them, and without this they outlive their bound holding
/// pipes, locks, and the workspace. Then restore the
/// default disposition and re-raise, so this process dies
/// by the same signal it would have died by anyway: exit
/// status, core dump, and shell reporting are unchanged.
/// Only async-signal-safe calls (`kill`, `signal`,
/// `raise`, `_exit`) and atomic loads happen here.
#[cfg(unix)]
extern "C" fn kill_guarded_trees(sig: i32) {
    unsafe {
        extern "C" {
            fn kill(pid: i32, sig: i32) -> i32;
            fn signal(sig: i32, handler: usize) -> usize;
            fn raise(sig: i32) -> i32;
            fn sigemptyset(set: *mut u64) -> i32;
            fn sigaddset(set: *mut u64, sig: i32) -> i32;
            fn sigprocmask(how: i32, set: *const u64, oldset: *mut u64) -> i32;
            fn _exit(code: i32) -> !;
        }
        const SIGKILL: i32 = 9;
        const SIG_DFL: usize = 0;
        for slot in &GUARDED_TREE_GROUPS {
            let pgid = slot.load(Ordering::SeqCst);
            // pgid 1 is init's group and 0 is never a group
            // leader this process spawned; neither is ours
            // to kill.
            if pgid > 1 {
                kill(-pgid, SIGKILL);
            }
        }
        signal(sig, SIG_DFL);
        // The signal is masked while its handler runs, so a
        // bare re-raise stays pending until handler return
        // and the `_exit` below would win, turning death by
        // signal into a plain exit 128+sig (measured).
        // Unblock it first; the buffer is oversized for
        // every Unix `sigset_t` (128 bytes on Linux, 4 on
        // macOS) and only the libc calls touch it.
        let mut set = [0u64; 16];
        sigemptyset(set.as_mut_ptr());
        sigaddset(set.as_mut_ptr(), sig);
        #[cfg(any(target_os = "linux", target_os = "android"))]
        const SIG_UNBLOCK: i32 = 1;
        #[cfg(not(any(target_os = "linux", target_os = "android")))]
        const SIG_UNBLOCK: i32 = 2;
        sigprocmask(SIG_UNBLOCK, set.as_ptr(), std::ptr::null_mut());
        raise(sig);
        _exit(128 + sig);
    }
}

/// Install [`kill_guarded_trees`] for the terminating
/// signals, once (ADR-234). A signal whose disposition is
/// not the default (ignored (a backgrounded or `nohup`
/// invocation) or owned by a handler the embedding
/// process installed) is left exactly as found: this
/// helper forwards a death the process was already going
/// to die, it does not invent one or steal another
/// handler's semantics.
#[cfg(unix)]
fn install_tree_signal_handlers() {
    static INSTALLED: std::sync::Once = std::sync::Once::new();
    INSTALLED.call_once(|| unsafe {
        extern "C" {
            fn signal(sig: i32, handler: usize) -> usize;
        }
        const SIG_DFL: usize = 0;
        // SIGHUP, SIGINT, SIGQUIT, SIGTERM, the same
        // numbers on Linux and macOS.
        for sig in [1, 2, 3, 15] {
            let previous = signal(sig, kill_guarded_trees as *const () as usize);
            if previous != SIG_DFL {
                signal(sig, previous);
            }
        }
    });
}

/// Register a spawned bounded child's process group so a
/// terminating signal to this process kills the tree
/// before dying (ADR-234). Hold the guard for as long as
/// the child is waited on (collection grace included: a
/// grandchild holding a pipe is part of the tree); dropping
/// it unregisters. The child must have been spawned after
/// [`own_process_group`]. Off Unix this is a no-op guard,
/// matching `kill_child_tree`'s reach there.
pub struct ChildTreeGuard {
    #[cfg(unix)]
    slot: Option<usize>,
    #[cfg(unix)]
    pgid: i32,
}

pub fn guard_child_tree(child: &std::process::Child) -> ChildTreeGuard {
    #[cfg(unix)]
    {
        install_tree_signal_handlers();
        let pgid = i32::try_from(child.id()).unwrap_or(0);
        let mut claimed = None;
        if pgid > 1 {
            for (index, slot) in GUARDED_TREE_GROUPS.iter().enumerate() {
                if slot
                    .compare_exchange(0, pgid, Ordering::SeqCst, Ordering::SeqCst)
                    .is_ok()
                {
                    claimed = Some(index);
                    break;
                }
            }
        }
        ChildTreeGuard {
            slot: claimed,
            pgid,
        }
    }
    #[cfg(not(unix))]
    {
        let _ = child;
        ChildTreeGuard {}
    }
}

impl Drop for ChildTreeGuard {
    fn drop(&mut self) {
        #[cfg(unix)]
        if let Some(index) = self.slot {
            // Clear only our own registration; the slot is
            // ours until cleared, so this cannot erase a
            // later child's group.
            let _ = GUARDED_TREE_GROUPS[index].compare_exchange(
                self.pgid,
                0,
                Ordering::SeqCst,
                Ordering::SeqCst,
            );
        }
    }
}

/// Kill a bounded child and, on Unix, its whole process
/// group (ADR-233; the gate's ADR-129 rule, shared):
/// `sh -c "cargo test"` killed alone leaves cargo and its
/// test binaries running — holding the output pipes, the
/// target-dir lock, and the CPU — long past the timeout
/// that was supposed to bound them, and a version probe's
/// backgrounded grandchild wrote on after doctor reported
/// the tool killed. The child must have been spawned
/// after [`own_process_group`] for the group to be its
/// own. Best-effort: the external `kill` is the std-only
/// route to `killpg`; any failure (including an
/// unresolvable `kill`, ADR-221) falls back to killing
/// the child itself.
pub fn kill_child_tree(child: &mut std::process::Child) {
    #[cfg(unix)]
    {
        // `--` is load-bearing: without it procps kill
        // parses `-<pgid>` as a signal spec and the group
        // survives (wave-44 test: a 30 s sleep outlived
        // the timeout).
        let group = format!("-{}", child.id());
        let killed = Command::new(trusted_program("kill"))
            .args(["-KILL", "--", &group])
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .status()
            .map(|status| status.success())
            .unwrap_or(false);
        if killed {
            return;
        }
    }
    let _ = child.kill();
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
        if dir.is_absolute() && !entries.contains(dir) {
            entries.push(dir.clone());
        }
    }
    // ADR-222: never fall back to the inherited PATH
    // verbatim. join_paths fails on an entry containing the
    // separator (or a quote on Windows), and the old
    // fallback re-admitted exactly the relative entries
    // ADR-221 dropped. Drop unjoinable entries instead;
    // an empty result means no PATH reaches the child.
    let separator = if cfg!(windows) { ';' } else { ':' };
    entries.retain(|entry| {
        let text = entry.to_string_lossy();
        !text.contains(separator) && !(cfg!(windows) && text.contains('"'))
    });
    std::env::join_paths(&entries).unwrap_or_default()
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

/// Whether an allowlisted variable's value may reach a
/// child (ADR-222). The path-valued bases (`HOME`,
/// `USERPROFILE`, `CARGO_HOME`, `RUSTUP_HOME`, `TMPDIR`,
/// `TEMP`, `TMP`, and the Windows resolution set
/// `SYSTEMROOT`/`WINDIR`/`COMSPEC`) must be absolute: a
/// relative or empty value resolves against the child's
/// working directory, the workspace under inspection, so
/// `HOME=.` made cargo/git read workspace-seeded config
/// (`.cargo/config.toml` can name a rustc wrapper) as the
/// operator's own, `TMPDIR=.` put child temp files in the
/// checkout, and a relative `COMSPEC` named a planted
/// command interpreter. Dropping the variable is the
/// fail-closed shape: tools fall back to their own
/// defaults (passwd home, system temp) instead of the
/// workspace. `SYSTEMDRIVE` is a drive designator, not a
/// path, so exactly `X:` counts. `PATH` passes verbatim
/// only when every entry is absolute: `scrub_env` and the
/// gate executor overwrite it with [`child_path`], but
/// only when that is non-empty, so a `PATH=.` with no
/// toolchain directory to append survived the scrub as
/// the child's PATH. A mixed PATH is dropped here and
/// re-set from `child_path` (its absolute entries plus
/// toolchain dirs). Non-path values pass.
pub fn child_env_value_allowed(name: &str, value: &OsStr) -> bool {
    let upper = name.to_ascii_uppercase();
    match upper.as_str() {
        "HOME" | "USERPROFILE" | "CARGO_HOME" | "RUSTUP_HOME" | "TMPDIR" | "TEMP" | "TMP"
        | "SYSTEMROOT" | "WINDIR" | "COMSPEC" => Path::new(value).is_absolute(),
        "PATH" => {
            !value.is_empty() && std::env::split_paths(value).all(|entry| entry.is_absolute())
        }
        "SYSTEMDRIVE" => {
            let text = value.to_string_lossy();
            text.len() == 2
                && text.as_bytes()[0].is_ascii_alphabetic()
                && text.as_bytes()[1] == b':'
        }
        _ => true,
    }
}

/// Copy allowlisted variables from `vars` onto `command`
/// (already cleared by the caller), applying the ADR-222
/// value rule. `PATH` is never copied verbatim: the only
/// PATH a child may see is [`child_path`], set by
/// [`scrub_env`] after this copy. Copying it here left the
/// raw inherited value in place whenever `child_path()`
/// came back empty (a PATH of only relative entries),
/// re-admitting the workspace-resolved entries ADR-221
/// dropped.
fn copy_allowlisted_env(
    command: &mut Command,
    vars: impl IntoIterator<Item = (OsString, OsString)>,
) {
    for (name, value) in vars {
        let name_text = name.to_string_lossy();
        if name_text.eq_ignore_ascii_case("PATH") {
            continue;
        }
        if env_allowlisted(&name_text) && child_env_value_allowed(&name_text, &value) {
            command.env(name, value);
        }
    }
}

/// Scrub `command`'s environment to the allowlist: clear
/// everything, then copy back only allowlisted variables from
/// the current process. Callers that must set a specific
/// variable for the child (e.g. `GIT_INDEX_FILE`) set it AFTER
/// scrubbing, explicitly.
pub fn scrub_env(command: &mut Command) {
    command.env_clear();
    copy_allowlisted_env(command, std::env::vars_os());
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
        // The worktree is pinned by environment and global
        // option, not only `-c core.worktree`: worktree
        // discovery reads the local config before command
        // config applies (measured on CI git 2.56, where a
        // seeded core.worktree redirected status outside
        // despite the -c override), while GIT_WORK_TREE
        // outranks local config during setup.
        .env("GIT_WORK_TREE", &worktree)
        .arg(format!("--work-tree={}", worktree.display()))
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
                match read_retry_interrupted(&mut pipe, &mut chunk) {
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
    own_process_group(command);
    let mut child = command.spawn()?;
    // ADR-234: a terminating signal to this process kills
    // the tree instead of orphaning it past its bound.
    let _tree_guard = guard_child_tree(&child);
    let out_drain = child.stdout.take().map(|pipe| spawn_drain(pipe, cap));
    let err_drain = child.stderr.take().map(|pipe| spawn_drain(pipe, cap));
    let deadline = std::time::Instant::now() + timeout;
    let (status, timed_out) = loop {
        match child.try_wait() {
            Ok(Some(status)) => break (Some(status), false),
            Ok(None) if std::time::Instant::now() >= deadline => {
                kill_child_tree(&mut child);
                let _ = child.wait();
                break (None, true);
            }
            Ok(None) => std::thread::sleep(std::time::Duration::from_millis(10)),
            Err(error) => {
                // ADR-233: a wait failure is not a licence
                // to leave the tree running.
                kill_child_tree(&mut child);
                let _ = child.wait();
                return Err(error);
            }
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

    /// ADR-230: a detached spawn reads EOF, not this
    /// process's stdin, and its output goes nowhere this
    /// process's stdout can see. The parent half re-executes
    /// this test binary with a piped stdin carrying a
    /// marker; the child half runs `cat` detached and only
    /// its own completion line may come back.
    #[cfg(unix)]
    #[test]
    fn null_stdio_detaches_child_from_parent_streams() {
        if std::env::var_os("VA_NULL_STDIO_PROBE").is_some() {
            let mut command = Command::new("cat");
            null_stdio(&mut command);
            let status = command.status().unwrap();
            println!("detached-done success={}", status.success());
            return;
        }
        use std::io::Write as _;
        let mut child = Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "process::tests::null_stdio_detaches_child_from_parent_streams",
                "--nocapture",
            ])
            .env("VA_NULL_STDIO_PROBE", "1")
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
        assert!(text.contains("detached-done success=true"), "{text}");
        assert!(!text.contains("protocol-marker"), "{text}");
    }

    /// ADR-234: a terminating signal to the process waiting
    /// on a bounded child kills the child's whole tree
    /// before the process dies by that signal. The bounded
    /// child sits in its own process group (ADR-233), so
    /// before this the signal never reached it: measured on
    /// the MCP diagnose surface, SIGTERM to the server left
    /// the diagnose command's backgrounded grandchild alive
    /// to write its marker seconds later, under a 300 s
    /// bound nobody was left to enforce. The parent half
    /// re-executes this test binary; the child half waits
    /// inside `run_bounded` on a shell that backgrounds a
    /// marker writer and sleeps, and the parent SIGTERMs
    /// the child half once the shell is provably running.
    #[cfg(unix)]
    #[test]
    fn terminating_signal_kills_guarded_child_tree() {
        if let Some(dir) = std::env::var_os("VA_TREE_GUARD_PROBE") {
            let dir = PathBuf::from(dir);
            let mut command = Command::new("sh");
            command.arg("-c").arg(format!(
                "touch {}; (sleep 1; touch {}) & sleep 30",
                dir.join("ready").display(),
                dir.join("orphan-ran").display()
            ));
            let _ = run_bounded(&mut command, std::time::Duration::from_secs(30), 1024);
            return;
        }
        use std::os::unix::process::ExitStatusExt as _;
        let dir = std::env::temp_dir().join(format!("va-adr234-guard-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let mut child = Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "process::tests::terminating_signal_kills_guarded_child_tree",
                "--nocapture",
            ])
            .env("VA_TREE_GUARD_PROBE", &dir)
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .spawn()
            .unwrap();
        // Wait until the bounded shell is running, so the
        // signal lands while the tree is guarded, not
        // during process startup.
        let ready = dir.join("ready");
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(15);
        while !ready.exists() {
            assert!(
                std::time::Instant::now() < deadline,
                "probe shell never started"
            );
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
        let killed = Command::new(trusted_program("kill"))
            .args(["-TERM", &child.id().to_string()])
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .status()
            .unwrap();
        assert!(killed.success(), "SIGTERM delivery failed");
        let status = child.wait().unwrap();
        assert_eq!(
            status.signal(),
            Some(15),
            "probe must still die by SIGTERM, not exit cleanly: {status}"
        );
        // Long enough for a surviving grandchild to write
        // its marker (1 s after its spawn).
        std::thread::sleep(std::time::Duration::from_millis(1_600));
        assert!(
            !dir.join("orphan-ran").exists(),
            "grandchild of a SIGTERMed waiter survived as an orphan"
        );
        let _ = std::fs::remove_dir_all(&dir);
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
        // Absolute on every platform: "/usr/bin" has no drive
        // letter on Windows, so ADR-221 drops it there.
        let base = std::env::temp_dir().join(format!("va-adr168-path-{}", std::process::id()));
        let cargo_bin = base.join("home-op").join(".cargo").join("bin");
        let usr_bin = base.join("usr").join("bin");
        let bin = base.join("bin");
        let extra = vec![cargo_bin.clone()];
        let inherited_two = std::env::join_paths([&usr_bin, &bin]).unwrap();
        let joined = augmented_path(Some(&inherited_two), &extra);
        assert_eq!(
            std::env::split_paths(&joined).collect::<Vec<_>>(),
            vec![usr_bin.clone(), bin, cargo_bin.clone()]
        );
        // Already present: byte-identical, no duplicate.
        let inherited = std::env::join_paths([&cargo_bin, &usr_bin]).unwrap();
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
    fn relative_env_bases_never_reach_a_child() {
        // ADR-222: path-valued allowlist bases must be
        // absolute; relative/empty resolves in the
        // workspace cwd. SYSTEMDRIVE is a drive designator.
        let abs = std::env::temp_dir();
        for name in [
            "HOME",
            "USERPROFILE",
            "CARGO_HOME",
            "RUSTUP_HOME",
            "TMPDIR",
            "TEMP",
            "TMP",
            "SYSTEMROOT",
            "WINDIR",
            "COMSPEC",
        ] {
            assert!(child_env_value_allowed(name, abs.as_os_str()), "{name}");
            assert!(
                !child_env_value_allowed(name, OsStr::new("")),
                "{name} empty"
            );
            assert!(
                !child_env_value_allowed(name, OsStr::new(".")),
                "{name} dot"
            );
            assert!(
                !child_env_value_allowed(name, OsStr::new("relative/dir")),
                "{name} relative"
            );
        }
        assert!(child_env_value_allowed("SYSTEMDRIVE", OsStr::new("C:")));
        assert!(!child_env_value_allowed("SYSTEMDRIVE", OsStr::new("C")));
        assert!(!child_env_value_allowed("SYSTEMDRIVE", OsStr::new(".")));
        // PATH passes verbatim only all-absolute; a mixed or
        // relative-only PATH is dropped and re-set from
        // child_path, so `PATH=.` cannot survive the scrub
        // when no toolchain directory exists to overwrite it.
        let joined = std::env::join_paths([abs.clone(), abs.clone()]).expect("join");
        assert!(child_env_value_allowed("PATH", &joined));
        assert!(!child_env_value_allowed("PATH", OsStr::new("")));
        assert!(!child_env_value_allowed("PATH", OsStr::new(".")));
        let mixed = std::env::join_paths([abs.clone(), PathBuf::from(".")]).expect("join");
        assert!(!child_env_value_allowed("PATH", &mixed));
        // Non-path values pass untouched.
        assert!(child_env_value_allowed("LANG", OsStr::new("en_US.UTF-8")));
        assert!(child_env_value_allowed(
            "VIBE_ASSEMBLY_DEPTH",
            OsStr::new("1")
        ));
    }

    #[test]
    fn verbatim_path_and_relative_bases_never_copy_to_a_child() {
        // ADR-222: PATH is set only from child_path(); the
        // verbatim copy survived whenever child_path() was
        // empty. Relative bases drop; absolute ones copy.
        let abs = std::env::temp_dir();
        let mut command = Command::new("git");
        command.env_clear();
        copy_allowlisted_env(
            &mut command,
            [
                (OsString::from("PATH"), OsString::from(".:bin")),
                (OsString::from("Path"), OsString::from(".")),
                (OsString::from("HOME"), OsString::from(".")),
                (OsString::from("TMPDIR"), abs.clone().into_os_string()),
                (OsString::from("LANG"), OsString::from("en_US.UTF-8")),
            ],
        );
        let copied: Vec<(&OsStr, Option<&OsStr>)> = command.get_envs().collect();
        assert!(
            copied
                .iter()
                .all(|(name, _)| !name.to_string_lossy().eq_ignore_ascii_case("PATH")),
            "verbatim PATH copied: {copied:?}"
        );
        assert!(
            copied
                .iter()
                .all(|(name, _)| name.to_string_lossy() != "HOME"),
            "relative HOME copied: {copied:?}"
        );
        assert!(copied.iter().any(|(name, value)| {
            name.to_string_lossy() == "TMPDIR" && *value == Some(abs.as_os_str())
        }));
        assert!(copied
            .iter()
            .any(|(name, _)| name.to_string_lossy() == "LANG"));
        // augmented_path never falls back to inherited
        // verbatim when an entry cannot be joined.
        let separator = if cfg!(windows) { ";" } else { ":" };
        let unjoinable = PathBuf::from(format!("{}{separator}planted", abs.to_string_lossy()));
        let joined = augmented_path(Some(OsStr::new(".:bin")), &[unjoinable]);
        assert_eq!(
            joined,
            OsString::new(),
            "fallback re-admitted relative PATH"
        );
    }

    #[test]
    fn toolchain_dirs_come_from_cargo_home_then_home_and_must_exist() {
        // Absolute on every platform ("/home/op" has no drive
        // letter on Windows, so it is not absolute there).
        let root = std::env::temp_dir().join(format!("va-adr168-roots-{}", std::process::id()));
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
    fn read_retry_interrupted_retries_eintr_and_passes_other_errors() {
        // ADR-226: a reader that answers Interrupted twice
        // before data must read as if the signals never
        // landed; a real error still surfaces at once.
        struct Flaky {
            interrupts_left: u32,
            fail: bool,
        }
        impl std::io::Read for Flaky {
            fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
                if self.interrupts_left > 0 {
                    self.interrupts_left -= 1;
                    return Err(std::io::Error::from(std::io::ErrorKind::Interrupted));
                }
                if self.fail {
                    return Err(std::io::Error::from(std::io::ErrorKind::BrokenPipe));
                }
                buf[..2].copy_from_slice(b"ok");
                Ok(2)
            }
        }
        let mut flaky = Flaky {
            interrupts_left: 2,
            fail: false,
        };
        let mut buf = [0u8; 8];
        assert_eq!(read_retry_interrupted(&mut flaky, &mut buf).unwrap(), 2);
        assert_eq!(&buf[..2], b"ok");
        let mut flaky = Flaky {
            interrupts_left: 1,
            fail: true,
        };
        assert_eq!(
            read_retry_interrupted(&mut flaky, &mut buf)
                .unwrap_err()
                .kind(),
            std::io::ErrorKind::BrokenPipe
        );
    }

    #[test]
    fn print_units_carry_exactly_one_newline_when_asked() {
        // ADR-227: the fail-closed print path formats one
        // unit and writes it whole; a println unit ends in
        // exactly one newline, a prompt unit in none, and
        // captured format arguments survive the macro shape.
        assert_eq!(format_unit(format_args!(""), true), "\n");
        assert_eq!(format_unit(format_args!("x={}", 7), true), "x=7\n");
        let name = "va";
        assert_eq!(format_unit(format_args!("{name}> "), false), "va> ");
    }

    #[test]
    fn terminal_output_strips_forgeries_and_keeps_colour_and_text() {
        // ADR-229: OSC clipboard/hyperlink payloads, CSI
        // screen control, single-char C1 introducers, C0
        // overwrites, and bidi forgeries never reach a
        // terminal; plain SGR colour (palette and clap),
        // newlines, tabs, and ordinary Unicode (Persian
        // ZWNJ included) survive untouched.
        let evil = "evil\u{1b}]52;c;aGVsbG8=\u{7}.rs \
                    \u{1b}[2J\u{1b}[Hwipe \
                    \u{1b}]8;;https://example.invalid\u{1b}\\link\u{1b}]8;;\u{1b}\\ \
                    \u{9b}31mred\u{9d}52;c;eA==\u{7} \
                    fake\rreal\u{8}\u{7f}\u{202e}gpj.exe\u{2066}x";
        let clean = sanitize_terminal_output(evil);
        assert!(
            !clean
                .chars()
                .any(|c| c.is_control() && c != '\n' && c != '\t'),
            "{clean:?}"
        );
        assert!(!clean.contains("aGVsbG8"), "{clean:?}");
        assert!(!clean.contains("example.invalid"), "{clean:?}");
        assert!(clean.contains("evil .rs"), "{clean:?}");
        assert!(clean.contains("link"), "{clean:?}");
        // SGR colour is the one escape that survives.
        assert_eq!(
            sanitize_terminal_output("\u{1b}[38;2;1;2;3mok\u{1b}[0m"),
            "\u{1b}[38;2;1;2;3mok\u{1b}[0m"
        );
        // Private-parameter and non-SGR CSI do not.
        assert_eq!(sanitize_terminal_output("\u{1b}[?25lhide"), " hide");
        assert_eq!(sanitize_terminal_output("\u{1b}[1;2Hpos"), " pos");
        // An escape split at a streamed unit boundary fails
        // closed: the tail drops, the next unit is inert.
        assert_eq!(sanitize_terminal_output("tail\u{1b}]52;c;eA"), "tail ");
        assert_eq!(sanitize_terminal_output("==\u{7}done"), "== done");
        // Ordinary text is borrowed, byte-exact.
        let plain = "café — نیکان\u{200c}ها\tok\n";
        assert!(matches!(
            sanitize_terminal_output(plain),
            std::borrow::Cow::Borrowed(_)
        ));
        assert_eq!(sanitize_terminal_output(plain), plain);
        // Off-terminal units are never rewritten.
        assert_eq!(
            terminal_safe_unit(evil.to_string(), false),
            evil.to_string()
        );
    }

    #[test]
    fn stderr_failure_turns_success_into_failure_only() {
        // ADR-227: a lost diagnostic must not read as
        // success, and must not mask the failure code the
        // command itself chose.
        assert_eq!(
            adjust_for_stderr_failure(ExitCode::SUCCESS, true),
            ExitCode::from(1)
        );
        assert_eq!(
            adjust_for_stderr_failure(ExitCode::SUCCESS, false),
            ExitCode::SUCCESS
        );
        assert_eq!(
            adjust_for_stderr_failure(ExitCode::from(2), true),
            ExitCode::from(2)
        );
        assert_eq!(
            adjust_for_stderr_failure(ExitCode::from(3), true),
            ExitCode::from(3)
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
