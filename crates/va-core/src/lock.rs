//! Single-writer lockfile guard (.ai/.task.lock) around .ai/active_task.md.
//! Preserves ADR-007 integrity by preventing concurrent mode writes and race conditions.
//!
//! ADR-192: a lock file is stranger-repo input. A malformed,
//! oversize, symlinked, or unreadable lock is `Malformed`, never
//! `Unlocked` — the old reader reported a garbage lock as free
//! while acquisition then failed on the existing file, and a
//! wrapped pid (`4294967297` truncating to init) read as held
//! forever. Locks publish atomically (temp file + hard link, so
//! the lock path never exists empty or half-written), carry the
//! holder's process start time (pid reuse reads stale, ADR-103)
//! and an owner token, and a guard releases only the exact lock
//! it published — never a replacement holder's file.

use serde::{Deserialize, Serialize};
use std::fs::{self, OpenOptions};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

/// A lock payload is a few hundred bytes; anything larger is not
/// a lock this build wrote.
pub const MAX_LOCK_BYTES: u64 = 16 * 1024;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LockInfo {
    pub pid: u32,
    pub holder: String,
    pub acquired_at: String,
    /// Holder process start time (ADR-103), so a reused pid is
    /// not mistaken for the live holder. Absent in old locks.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub proc_started_at_ms: Option<u64>,
    /// Ownership token of the publishing guard. Never serialized
    /// into status output: it is a release credential, not state.
    #[serde(default, skip_serializing)]
    pub owner_token: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum LockStatus {
    Unlocked,
    Held(LockInfo),
    Stale(LockInfo),
    /// A lock file exists but cannot be trusted (garbage,
    /// oversize, symlinked, unreadable, invalid fields). The
    /// reason names the fix; acquisition refuses until a human
    /// removes it, because stealing an unreadable lock is how
    /// two writers end up holding it at once.
    Malformed(String),
}

/// Whether `pid` is a pid this platform can name at all. Pids
/// above `i32::MAX` do not exist; casting one to the `i32` the
/// Unix `kill` takes wraps it negative, where `kill(-1, 0)`
/// probes every process the caller may signal instead.
pub fn pid_is_plausible(pid: u32) -> bool {
    pid != 0 && pid <= i32::MAX as u32
}

/// Check if a PID corresponds to an actively running process.
#[cfg(windows)]
pub fn is_pid_alive(pid: u32) -> bool {
    if !pid_is_plausible(pid) {
        return false;
    }
    unsafe {
        #[link(name = "kernel32")]
        extern "system" {
            fn OpenProcess(dwDesiredAccess: u32, bInheritHandle: i32, dwProcessId: u32) -> isize;
            fn GetExitCodeProcess(hProcess: isize, lpExitCode: *mut u32) -> i32;
            fn CloseHandle(hObject: isize) -> i32;
        }
        const PROCESS_QUERY_LIMITED_INFORMATION: u32 = 0x1000;
        const STILL_ACTIVE: u32 = 259;
        let handle = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid);
        if handle == 0 {
            return false;
        }
        // OpenProcess also succeeds on an exited process whose
        // object still has open handles (the Windows analogue of
        // a Unix zombie); only the exit code tells it apart. A
        // process that genuinely exited with code 259 reads as
        // alive — fail-closed, never steal from a maybe-owner.
        let mut exit_code: u32 = 0;
        let queried = GetExitCodeProcess(handle, &mut exit_code) != 0;
        CloseHandle(handle);
        !queried || exit_code == STILL_ACTIVE
    }
}

#[cfg(not(windows))]
pub fn is_pid_alive(pid: u32) -> bool {
    if !pid_is_plausible(pid) {
        return false;
    }
    // Unix signal 0 check. EPERM means the process exists but
    // belongs to another user: alive, and its lock is not ours
    // to steal. Only ESRCH (and success) decide.
    unsafe {
        extern "C" {
            fn kill(pid: i32, sig: i32) -> i32;
        }
        if kill(pid as i32, 0) == 0 {
            return true;
        }
        const EPERM: i32 = 1;
        std::io::Error::last_os_error().raw_os_error() == Some(EPERM)
    }
}

/// Process start time in unix milliseconds, where the platform
/// exposes it (Linux `/proc`, Windows `GetProcessTimes`). Used
/// to tell a live owner from a
/// reused pid: same pid, different start time = the owner died
/// and the pid was recycled (ADR-103). The tick rate is assumed
/// 100 Hz — the value only has to be computed the same way when
/// recorded and when checked, so a wrong rate still compares
/// equal for the same process and different for a recycled pid.
/// `None` where unknown (non-Linux, unreadable `/proc`): callers
/// fall back to pid liveness alone, never to assuming death.
#[cfg(target_os = "linux")]
pub fn process_start_ms(pid: u32) -> Option<u64> {
    if pid == 0 {
        return None;
    }
    let stat = fs::read_to_string(format!("/proc/{pid}/stat")).ok()?;
    // Field 2 (comm) may contain spaces/parens; fields after the
    // last ')' start at field 3, so starttime (field 22) is
    // index 19 of the remainder.
    let rest = stat.rsplit(')').next()?;
    let fields: Vec<&str> = rest.split_whitespace().collect();
    if fields.first() == Some(&"Z") {
        return None; // zombie: dead, awaiting reap
    }
    let start_ticks: u64 = fields.get(19)?.parse().ok()?;
    let proc_stat = fs::read_to_string("/proc/stat").ok()?;
    let btime_secs: u64 = proc_stat
        .lines()
        .find_map(|line| line.strip_prefix("btime "))?
        .trim()
        .parse()
        .ok()?;
    Some(btime_secs * 1000 + start_ticks * 10)
}

/// Windows: creation time from `GetProcessTimes`, converted
/// from FILETIME (100 ns ticks since 1601) to unix milliseconds.
/// `None` when the process cannot be opened or queried.
#[cfg(windows)]
pub fn process_start_ms(pid: u32) -> Option<u64> {
    if pid == 0 {
        return None;
    }
    #[repr(C)]
    #[derive(Default)]
    struct FileTime {
        low: u32,
        high: u32,
    }
    unsafe {
        #[link(name = "kernel32")]
        extern "system" {
            fn OpenProcess(dwDesiredAccess: u32, bInheritHandle: i32, dwProcessId: u32) -> isize;
            fn GetProcessTimes(
                hProcess: isize,
                lpCreationTime: *mut FileTime,
                lpExitTime: *mut FileTime,
                lpKernelTime: *mut FileTime,
                lpUserTime: *mut FileTime,
            ) -> i32;
            fn CloseHandle(hObject: isize) -> i32;
        }
        const PROCESS_QUERY_LIMITED_INFORMATION: u32 = 0x1000;
        let handle = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid);
        if handle == 0 {
            return None;
        }
        let mut creation = FileTime::default();
        let mut exit = FileTime::default();
        let mut kernel = FileTime::default();
        let mut user = FileTime::default();
        let ok = GetProcessTimes(handle, &mut creation, &mut exit, &mut kernel, &mut user) != 0;
        CloseHandle(handle);
        if !ok {
            return None;
        }
        let ticks = ((creation.high as u64) << 32) | creation.low as u64;
        // 11644473600000 ms between the FILETIME and unix epochs.
        (ticks / 10_000).checked_sub(11_644_473_600_000)
    }
}

#[cfg(not(any(target_os = "linux", windows)))]
pub fn process_start_ms(_pid: u32) -> Option<u64> {
    None
}

/// Whether a recorded owner process is provably dead (ADR-103):
/// the pid no longer exists, or it exists but started at a
/// different time than recorded (pid reuse — the owner died and
/// an unrelated process inherited the number). A live pid whose
/// start time cannot be read is NOT declared dead: fail-closed
/// means never stealing from a possibly-live owner.
pub fn owner_is_dead(pid: u32, recorded_start_ms: Option<u64>) -> bool {
    if !pid_is_plausible(pid) {
        return true;
    }
    if !is_pid_alive(pid) {
        return true;
    }
    match (recorded_start_ms, process_start_ms(pid)) {
        (Some(recorded), Some(current)) => recorded.abs_diff(current) > 2_000,
        // Zombie on Linux: alive to kill(pid,0), no start time.
        (Some(_), None) if cfg!(target_os = "linux") => {
            fs::read_to_string(format!("/proc/{pid}/stat"))
                .map(|stat| {
                    stat.rsplit(')')
                        .next()
                        .and_then(|rest| rest.split_whitespace().next())
                        == Some("Z")
                })
                .unwrap_or(true)
        }
        _ => false,
    }
}

pub fn lock_path(root: &Path) -> PathBuf {
    root.join(".ai").join(".task.lock")
}

/// Text that may appear in a lock payload and in terminal
/// output: bounded, non-blank, no control or bidi characters.
fn lock_text_ok(text: &str, max_chars: usize) -> bool {
    !text.trim().is_empty()
        && text.chars().count() <= max_chars
        && !text.chars().any(|c| {
            c.is_control()
                || matches!(
                    c,
                    '\u{2028}' | '\u{2029}' | '\u{202a}'..='\u{202e}' | '\u{2066}'..='\u{2069}'
                )
        })
}

fn unique_lock_token() -> String {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    format!("{}-{nanos}-{seq}", std::process::id())
}

/// Read a lock file's exact contents, bounded and regular-file
/// only. `Ok(None)` is absence; every other failure (symlink,
/// special file, oversize, unreadable, invalid UTF-8) is an
/// error naming the problem — never "no lock".
pub fn read_lock_contents(path: &Path) -> Result<Option<String>, String> {
    let meta = match fs::symlink_metadata(path) {
        Ok(meta) => meta,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(format!("cannot inspect lock file {}: {e}", path.display())),
    };
    if meta.file_type().is_symlink() || !meta.is_file() {
        return Err(format!(
            "lock file {} is a symlink or special file, not a regular file",
            path.display()
        ));
    }
    if meta.len() > MAX_LOCK_BYTES {
        return Err(format!(
            "lock file {} is {} bytes, over the {MAX_LOCK_BYTES}-byte lock cap",
            path.display(),
            meta.len()
        ));
    }
    let mut file = fs::File::open(path)
        .map_err(|e| format!("cannot read lock file {}: {e}", path.display()))?;
    let mut bytes = Vec::new();
    std::io::Read::by_ref(&mut file)
        .take(MAX_LOCK_BYTES + 1)
        .read_to_end(&mut bytes)
        .map_err(|e| format!("cannot read lock file {}: {e}", path.display()))?;
    if bytes.len() as u64 > MAX_LOCK_BYTES {
        return Err(format!(
            "lock file {} grew past the {MAX_LOCK_BYTES}-byte lock cap",
            path.display()
        ));
    }
    String::from_utf8(bytes)
        .map(Some)
        .map_err(|_| format!("lock file {} is not valid UTF-8", path.display()))
}

/// Publish `payload` as the lock at `path`, atomically: the
/// payload is written to a private temp file in the same
/// directory and hard-linked into place, so the lock path
/// never exists empty or half-written for a contender to
/// misread (the create-then-write window the run lock used to
/// steal through). An `owner_token` field is added; the token
/// is returned for token-verified release. `AlreadyExists`
/// means another holder won.
pub fn publish_lock_file(path: &Path, payload: &serde_json::Value) -> std::io::Result<String> {
    let token = unique_lock_token();
    let mut payload = payload.clone();
    if let Some(obj) = payload.as_object_mut() {
        obj.insert(
            "owner_token".to_string(),
            serde_json::Value::String(token.clone()),
        );
    }
    let parent = path.parent().unwrap_or_else(|| Path::new("."));
    let temp = parent.join(format!(".lock-publish-{token}.tmp"));
    let publish = (|| -> std::io::Result<()> {
        let mut options = OpenOptions::new();
        options.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            options.mode(0o600);
        }
        let mut file = options.open(&temp)?;
        file.write_all(payload.to_string().as_bytes())?;
        file.sync_all()?;
        drop(file);
        fs::hard_link(&temp, path)
    })();
    let _ = fs::remove_file(&temp);
    publish.map(|()| token)
}

/// Remove the lock at `path` only if it is still the exact lock
/// `token` published. A replacement holder's file (stolen after
/// this guard was presumed stale, or planted) is left alone:
/// dropping a guard must never unlock somebody else's run.
pub fn release_lock_file(path: &Path, token: &str) {
    if let Ok(Some(contents)) = read_lock_contents(path) {
        // ADR-252: a repeated owner_token last-wins parsed,
        // so a victim token followed by the caller's deleted
        // the victim's lock; an ambiguous payload is not ours.
        let owned = serde_json::from_str::<serde_json::Value>(&contents)
            .ok()
            .filter(|_| !crate::router_client::has_duplicate_keys(&contents))
            .and_then(|v| {
                v.get("owner_token")
                    .and_then(|t| t.as_str())
                    .map(|t| t == token)
            })
            .unwrap_or(false);
        if owned {
            let _ = fs::remove_file(path);
        }
    }
}

/// Claim a stale lock for removal: rename it aside (only one
/// stealer wins the rename) and delete it only if the renamed
/// file is byte-identical to what the stealer judged stale. If
/// a live holder replaced it in between, the file is linked
/// back untouched and the claim fails.
pub fn claim_lock_file_if_unchanged(path: &Path, expected_contents: &str) -> bool {
    let parent = path.parent().unwrap_or_else(|| Path::new("."));
    let trash = parent.join(format!(".lock-claim-{}.tmp", unique_lock_token()));
    if fs::rename(path, &trash).is_err() {
        return false;
    }
    let unchanged = read_lock_contents(&trash)
        .ok()
        .flatten()
        .is_some_and(|contents| contents == expected_contents);
    if unchanged {
        let _ = fs::remove_file(&trash);
        true
    } else {
        // Not the lock we judged: put it back if the path is
        // still free, and never delete another holder's lock.
        if fs::hard_link(&trash, path).is_ok() {
            let _ = fs::remove_file(&trash);
        }
        false
    }
}

fn parse_lock_info(contents: &str) -> Result<LockInfo, String> {
    let val: serde_json::Value = serde_json::from_str(contents)
        .map_err(|e| format!("lock payload is not valid JSON: {e}"))?;
    // ADR-252: a repeated pid/holder/token last-wins parsed,
    // so a live holder followed by a dead pid read as stale
    // and stealable; the payload is malformed, never a holder.
    if crate::router_client::has_duplicate_keys(contents) {
        return Err(
            "lock payload repeats a field (duplicate JSON key); send each field once".to_string(),
        );
    }
    let obj = val
        .as_object()
        .ok_or_else(|| "lock payload is not a JSON object".to_string())?;
    let pid_raw = obj
        .get("pid")
        .and_then(|v| v.as_u64())
        .ok_or_else(|| "lock payload has no integer pid".to_string())?;
    let pid = u32::try_from(pid_raw)
        .ok()
        .filter(|pid| pid_is_plausible(*pid))
        .ok_or_else(|| format!("lock payload pid {pid_raw} is not a plausible pid"))?;
    let holder = obj
        .get("holder")
        .and_then(|v| v.as_str())
        .filter(|h| lock_text_ok(h, 128))
        .ok_or_else(|| {
            "lock payload holder is missing, blank, or carries control characters".to_string()
        })?
        .to_string();
    let acquired_at = obj
        .get("acquired_at")
        .and_then(|v| v.as_str())
        .filter(|a| lock_text_ok(a, 64))
        .ok_or_else(|| "lock payload acquired_at is missing or invalid".to_string())?
        .to_string();
    let proc_started_at_ms = match obj.get("proc_started_at_ms") {
        None | Some(serde_json::Value::Null) => None,
        Some(v) => Some(
            v.as_u64()
                .filter(|n| *n > 0)
                .ok_or_else(|| "lock payload proc_started_at_ms is invalid".to_string())?,
        ),
    };
    let owner_token = match obj.get("owner_token") {
        None | Some(serde_json::Value::Null) => None,
        Some(v) => Some(
            v.as_str()
                .filter(|t| lock_text_ok(t, 128) && !t.chars().any(char::is_whitespace))
                .ok_or_else(|| "lock payload owner_token is invalid".to_string())?
                .to_string(),
        ),
    };
    Ok(LockInfo {
        pid,
        holder,
        acquired_at,
        proc_started_at_ms,
        owner_token,
    })
}

fn read_task_lock(root: &Path) -> (LockStatus, Option<String>) {
    let ai = root.join(".ai");
    if let Ok(meta) = fs::symlink_metadata(&ai) {
        if meta.file_type().is_symlink() {
            return (
                LockStatus::Malformed(format!(
                    "{} is a symlink; replace it with a real directory",
                    ai.display()
                )),
                None,
            );
        }
    }
    let p = lock_path(root);
    let contents = match read_lock_contents(&p) {
        Ok(None) => return (LockStatus::Unlocked, None),
        Ok(Some(contents)) => contents,
        Err(reason) => return (LockStatus::Malformed(reason), None),
    };
    match parse_lock_info(&contents) {
        Ok(info) => {
            let status = if owner_is_dead(info.pid, info.proc_started_at_ms) {
                LockStatus::Stale(info)
            } else {
                LockStatus::Held(info)
            };
            (status, Some(contents))
        }
        Err(reason) => (
            LockStatus::Malformed(format!("{}: {reason}", p.display())),
            Some(contents),
        ),
    }
}

pub fn check_task_lock(root: &Path) -> LockStatus {
    read_task_lock(root).0
}

#[derive(Debug)]
pub struct TaskLockGuard {
    lock_file: PathBuf,
    owner_token: String,
    active: bool,
}

impl TaskLockGuard {
    pub fn release(mut self) {
        if self.active {
            release_lock_file(&self.lock_file, &self.owner_token);
            self.active = false;
        }
    }
}

impl Drop for TaskLockGuard {
    fn drop(&mut self) {
        if self.active {
            release_lock_file(&self.lock_file, &self.owner_token);
            self.active = false;
        }
    }
}

/// Acquire the task lock exclusively. Fails closed if held by
/// another active process or if the existing lock is malformed.
pub fn acquire_task_lock(root: &Path, holder: &str) -> Result<TaskLockGuard, String> {
    if !lock_text_ok(holder, 128) {
        return Err(
            "lock holder name is blank, over 128 characters, or carries control characters"
                .to_string(),
        );
    }
    let ai_dir = root.join(".ai");
    if let Ok(meta) = fs::symlink_metadata(&ai_dir) {
        if meta.file_type().is_symlink() {
            return Err(format!(
                "🛑 Lock Acquisition Failed: {} is a symlink; replace it with a real directory",
                ai_dir.display()
            ));
        }
    }
    fs::create_dir_all(&ai_dir).map_err(|e| {
        format!(
            "🛑 Lock Acquisition Failed: cannot create {}: {e}",
            ai_dir.display()
        )
    })?;
    let p = lock_path(root);
    let payload = serde_json::json!({
        "pid": std::process::id(),
        "holder": holder,
        "acquired_at": iso8601_utc_now(),
        "proc_started_at_ms": process_start_ms(std::process::id()),
    });

    // One stale-claim retry: a contender that wins the claim
    // race publishes first and this call then reports Held.
    for _ in 0..2 {
        match publish_lock_file(&p, &payload) {
            Ok(owner_token) => {
                return Ok(TaskLockGuard {
                    lock_file: p,
                    owner_token,
                    active: true,
                })
            }
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                let (status, contents) = read_task_lock(root);
                match status {
                    LockStatus::Stale(info) => {
                        let claimed = contents
                            .as_deref()
                            .is_some_and(|c| claim_lock_file_if_unchanged(&p, c));
                        if !claimed {
                            return Err(format!(
                                "🛑 Lock Acquisition Failed: stale lock held by PID {} changed while recovering it; retry",
                                info.pid
                            ));
                        }
                    }
                    LockStatus::Held(info) => {
                        return Err(format!(
                            "🛑 Lock Acquisition Failed: .ai/.task.lock is held by PID {} ({}) acquired at {}.\n\
                             Execution halted to preserve ADR-007 single-writer integrity for active_task.md.\n\
                             If this is a stale lock from a terminated task, remove \"{}\".",
                            info.pid,
                            info.holder,
                            info.acquired_at,
                            p.display()
                        ))
                    }
                    LockStatus::Malformed(reason) => {
                        return Err(format!(
                            "🛑 Lock Acquisition Failed: {reason}.\n\
                             Execution halted to preserve ADR-007 single-writer integrity for active_task.md.\n\
                             If no task is running, remove \"{}\" and retry.",
                            p.display()
                        ))
                    }
                    LockStatus::Unlocked => {}
                }
            }
            Err(e) => {
                return Err(format!(
                    "🛑 Lock Acquisition Failed: cannot publish lockfile {}: {e}",
                    p.display()
                ))
            }
        }
    }
    Err(
        "🛑 Lock Acquisition Failed: .ai/.task.lock changed repeatedly while acquiring; retry"
            .to_string(),
    )
}

/// Current UTC time as ISO 8601 (`2026-12-21T01:14:33.123Z`)
/// without a date crate. The civil-date conversion is the
/// days-from-epoch algorithm (Hinnant), pinned by tests.
fn iso8601_utc_now() -> String {
    let duration = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default();
    iso8601_utc(duration.as_secs(), duration.subsec_millis())
}

fn iso8601_utc(secs: u64, millis: u32) -> String {
    let days = (secs / 86_400) as i64;
    let day_secs = secs % 86_400;
    let (hour, minute, second) = (day_secs / 3600, (day_secs % 3600) / 60, day_secs % 60);
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = if month <= 2 { y + 1 } else { y };
    format!("{year:04}-{month:02}-{day:02}T{hour:02}:{minute:02}:{second:02}.{millis:03}Z")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn acquires_and_releases_task_lock() {
        let dir = std::env::temp_dir().join(format!("va-lock-rust-test-{}", std::process::id()));
        let ai = dir.join(".ai");
        let _ = fs::create_dir_all(&ai);

        let lock = acquire_task_lock(&dir, "rust-test-holder").expect("must acquire lock");
        assert!(lock_path(&dir).exists());

        match check_task_lock(&dir) {
            LockStatus::Held(info) => {
                assert_eq!(info.holder, "rust-test-holder");
                assert_eq!(info.pid, std::process::id());
            }
            _ => panic!("lock must be held"),
        }

        lock.release();
        assert!(!lock_path(&dir).exists());
        assert_eq!(check_task_lock(&dir), LockStatus::Unlocked);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn owner_death_proof_live_self_and_exited_child() {
        // ADR-103: this process is alive with its recorded start
        // time; an exited child is dead even while its handle is
        // still held (Windows zombie analogue), and a live pid
        // with a mismatched recorded start reads as pid reuse.
        let me = std::process::id();
        assert!(is_pid_alive(me));
        assert!(!owner_is_dead(me, process_start_ms(me)));
        #[cfg(any(target_os = "linux", windows))]
        {
            let start = process_start_ms(me).expect("start time on this platform");
            assert!(owner_is_dead(me, Some(start - 3_600_000)));
        }
        let mut child = std::process::Command::new(if cfg!(windows) { "cmd" } else { "true" })
            .args(if cfg!(windows) {
                vec!["/C", "exit", "0"]
            } else {
                vec![]
            })
            .spawn()
            .expect("spawn short-lived child");
        let pid = child.id();
        let _ = child.wait();
        assert!(!is_pid_alive(pid), "exited child must read dead");
        assert!(owner_is_dead(pid, Some(1)));
    }

    #[test]
    fn fails_closed_on_active_lock() {
        let dir =
            std::env::temp_dir().join(format!("va-lock-rust-fail-closed-{}", std::process::id()));
        let ai = dir.join(".ai");
        let _ = fs::create_dir_all(&ai);

        let lock = acquire_task_lock(&dir, "holder-1").expect("must acquire");

        let second = acquire_task_lock(&dir, "holder-2");
        assert!(second.is_err());
        let err_msg = second.unwrap_err();
        assert!(err_msg.contains("Lock Acquisition Failed"));
        assert!(err_msg.contains("holder-1"));
        assert!(err_msg.contains("ADR-007"));

        lock.release();
        let _ = fs::remove_dir_all(&dir);
    }
    fn temp_root(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "va-lock-{name}-{}-{}",
            std::process::id(),
            unique_lock_token()
        ));
        fs::create_dir_all(dir.join(".ai")).unwrap();
        dir
    }

    #[test]
    fn malformed_locks_are_never_unlocked_and_refuse_acquisition() {
        // ADR-192: garbage, empty, wrapped/zero pid, and
        // control-bearing holder used to read Unlocked (or held
        // by init forever); acquisition then failed confusingly
        // or not at all.
        for (name, payload) in [
            ("empty", String::new()),
            ("garbage", "not json".to_string()),
            ("array", "[]".to_string()),
            (
                "wrapped-pid",
                serde_json::json!({"pid": 4_294_967_297u64, "holder": "x", "acquired_at": "t"})
                    .to_string(),
            ),
            (
                "zero-pid",
                serde_json::json!({"pid": 0, "holder": "x", "acquired_at": "t"}).to_string(),
            ),
            (
                "esc-holder",
                serde_json::json!({"pid": 1, "holder": "x\u{1b}[2J", "acquired_at": "t"})
                    .to_string(),
            ),
            (
                "no-holder",
                serde_json::json!({"pid": 1, "acquired_at": "t"}).to_string(),
            ),
            ("oversize", " ".repeat((MAX_LOCK_BYTES + 1) as usize)),
        ] {
            let dir = temp_root(name);
            fs::write(lock_path(&dir), &payload).unwrap();
            assert!(
                matches!(check_task_lock(&dir), LockStatus::Malformed(_)),
                "{name}: {:?}",
                check_task_lock(&dir)
            );
            let err = acquire_task_lock(&dir, "contender").unwrap_err();
            assert!(err.contains("remove"), "{name}: {err}");
            // The malformed file is left for a human, not stolen.
            assert_eq!(fs::read_to_string(lock_path(&dir)).unwrap(), payload);
            let _ = fs::remove_dir_all(&dir);
        }
    }

    #[cfg(unix)]
    #[test]
    fn symlinked_lock_and_ai_dir_are_malformed() {
        let dir = temp_root("symlink");
        let outside = dir.join("outside.lock");
        fs::write(
            &outside,
            serde_json::json!({"pid": 1, "holder": "x", "acquired_at": "t"}).to_string(),
        )
        .unwrap();
        std::os::unix::fs::symlink(&outside, lock_path(&dir)).unwrap();
        assert!(matches!(check_task_lock(&dir), LockStatus::Malformed(_)));
        assert!(acquire_task_lock(&dir, "contender").is_err());
        let _ = fs::remove_dir_all(&dir);

        let dir = temp_root("symlink-ai");
        fs::remove_dir_all(dir.join(".ai")).unwrap();
        let elsewhere = dir.join("elsewhere");
        fs::create_dir_all(&elsewhere).unwrap();
        std::os::unix::fs::symlink(&elsewhere, dir.join(".ai")).unwrap();
        assert!(matches!(check_task_lock(&dir), LockStatus::Malformed(_)));
        assert!(acquire_task_lock(&dir, "contender").is_err());
        assert!(!elsewhere.join(".task.lock").exists());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn reused_pid_lock_reads_stale_and_is_recovered() {
        // Our own live pid with a start time an hour off is a
        // recycled pid (ADR-103); the task lock now records and
        // checks the start time like the run lock does.
        let dir = temp_root("pid-reuse");
        fs::write(
            lock_path(&dir),
            serde_json::json!({
                "pid": std::process::id(),
                "holder": "previous",
                "acquired_at": "2026-01-01T00:00:00.000Z",
                "proc_started_at_ms": 1,
            })
            .to_string(),
        )
        .unwrap();
        #[cfg(any(target_os = "linux", windows))]
        {
            assert!(matches!(check_task_lock(&dir), LockStatus::Stale(_)));
            let guard = acquire_task_lock(&dir, "next").expect("stale lock recovered");
            match check_task_lock(&dir) {
                LockStatus::Held(info) => assert_eq!(info.holder, "next"),
                other => panic!("expected Held, got {other:?}"),
            }
            guard.release();
            assert_eq!(check_task_lock(&dir), LockStatus::Unlocked);
        }
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn guard_release_never_deletes_a_replacement_lock() {
        let dir = temp_root("replacement");
        let guard = acquire_task_lock(&dir, "first").unwrap();
        // A stealer/planter replaces the file; the first guard's
        // drop must not unlock the replacement holder.
        fs::remove_file(lock_path(&dir)).unwrap();
        let replacement = acquire_task_lock(&dir, "second").unwrap();
        drop(guard);
        assert!(lock_path(&dir).exists(), "replacement lock deleted");
        match check_task_lock(&dir) {
            LockStatus::Held(info) => assert_eq!(info.holder, "second"),
            other => panic!("expected Held(second), got {other:?}"),
        }
        replacement.release();
        assert_eq!(check_task_lock(&dir), LockStatus::Unlocked);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn implausible_pids_are_dead_without_probing() {
        assert!(!is_pid_alive(0));
        assert!(!is_pid_alive(u32::MAX));
        assert!(!is_pid_alive(i32::MAX as u32 + 1));
        assert!(owner_is_dead(u32::MAX, None));
        assert!(pid_is_plausible(1));
    }

    #[test]
    fn iso8601_utc_matches_known_instants() {
        assert_eq!(iso8601_utc(0, 0), "1970-01-01T00:00:00.000Z");
        assert_eq!(iso8601_utc(951_782_400, 5), "2000-02-29T00:00:00.005Z");
        assert_eq!(iso8601_utc(1_798_761_600, 123), "2027-01-01T00:00:00.123Z");
    }

    #[test]
    fn duplicate_keys_in_local_state_fail_closed() {
        // ADR-252: local state files parsed into a free-form
        // value (or a map) last-wins repeated keys, so the
        // first value written was silently discarded.
        let me = std::process::id();
        // A live holder's pid followed by a dead one read as
        // stale and stealable; an escaped spelling hid it.
        for dup in [
            format!(
                r#"{{"pid":{me},"pid":999999,"holder":"live","acquired_at":"2026-01-01T00:00:00.000Z"}}"#
            ),
            format!(
                r#"{{"pid":{me},"p\u0069d":999999,"holder":"live","acquired_at":"2026-01-01T00:00:00.000Z"}}"#
            ),
        ] {
            let err = parse_lock_info(&dup).unwrap_err();
            assert!(err.contains("duplicate"), "{err}");
        }
        // Release: a victim token followed by the caller's
        // token deleted the victim's lock.
        let dir = temp_root("dup-release");
        let path = dir.join("held.lock");
        fs::write(
            &path,
            r#"{"owner_token":"victim-token","owner_token":"caller-token"}"#,
        )
        .unwrap();
        release_lock_file(&path, "caller-token");
        assert!(path.exists(), "duplicate-token lock was released");
        // Role map: a repeated model (and a repeated role)
        // silently swapped the assignment.
        for dup in [
            r#"{"version":3,"roles":{"boss":{"model":"safe","model":"swapped"}}}"#,
            r#"{"version":3,"roles":{"boss":{"model":"safe"},"boss":{"model":"swapped"}}}"#,
        ] {
            let err = crate::agent_roles::parse_agent_roles(dup).unwrap_err();
            assert!(err.contains("duplicate"), "{err}");
        }
        // Local offer: declined followed by accepted (and a
        // repeated endpoint) flipped the recorded answer.
        for dup in [
            r#"{"version":1,"state":"declined","state":"accepted","host":"127.0.0.1","port":11434}"#,
            r#"{"version":1,"state":"accepted","host":"127.0.0.1","host":"evil.example","port":11434}"#,
        ] {
            let err = crate::local_node::parse_local_offer(dup).unwrap_err();
            assert!(err.contains("duplicate"), "{err}");
        }
        // Model knowledge: repeated map keys (class, mode)
        // last-wins inside the derive's BTreeMaps.
        let knowledge = dir.join("model_knowledge.json");
        for dup in [
            r#"{"classes":{"fast":"f","fast":"g"},"mode_requirements":{"chat":{"primary_class":"fast","fallback_classes":[]}},"models":[]}"#,
            r#"{"classes":{"fast":"f"},"mode_requirements":{"chat":{"primary_class":"fast","fallback_classes":[]},"chat":{"primary_class":"fast","fallback_classes":[]}},"models":[]}"#,
        ] {
            fs::write(&knowledge, dup).unwrap();
            let err = crate::allocator::load_knowledge(&knowledge).unwrap_err();
            assert!(err.contains("duplicate"), "{err}");
        }
        // Survivors: each field once, key-shaped text inside a
        // string value stays content.
        let ok = format!(
            r#"{{"pid":{me},"holder":"\"pid\":999999","acquired_at":"2026-01-01T00:00:00.000Z"}}"#
        );
        assert_eq!(parse_lock_info(&ok).unwrap().pid, me);
        assert!(crate::agent_roles::parse_agent_roles(
            r#"{"version":3,"roles":{"boss":{"model":"safe"}}}"#
        )
        .is_ok());
        assert!(crate::local_node::parse_local_offer(
            r#"{"version":1,"state":"declined","host":"127.0.0.1","port":11434}"#
        )
        .is_ok());
        fs::write(
            &knowledge,
            r#"{"classes":{"fast":"f","reasoner":"r","coder":"c","flagship":"g","workhorse":"w"},"mode_requirements":{"chat":{"primary_class":"fast","fallback_classes":[]}},"models":[]}"#,
        )
        .unwrap();
        assert!(crate::allocator::load_knowledge(&knowledge).is_ok());
        let _ = fs::remove_dir_all(&dir);
    }
}
