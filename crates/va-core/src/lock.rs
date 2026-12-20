//! Single-writer lockfile guard (.ai/.task.lock) around .ai/active_task.md.
//! Preserves ADR-007 integrity by preventing concurrent mode writes and race conditions.

use serde::{Deserialize, Serialize};
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LockInfo {
    pub pid: u32,
    pub holder: String,
    pub acquired_at: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum LockStatus {
    Unlocked,
    Held(LockInfo),
    Stale(LockInfo),
}

/// Check if a PID corresponds to an actively running process.
#[cfg(windows)]
pub fn is_pid_alive(pid: u32) -> bool {
    if pid == 0 {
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
    if pid == 0 {
        return false;
    }
    // Unix signal 0 check. Checked, never a truncating cast: a
    // recorded pid above i32::MAX cast to a negative i32, and
    // kill(-1, 0) probes every process the caller may signal —
    // a corrupt lockfile must read as dead, not as that probe.
    let Ok(pid) = i32::try_from(pid) else {
        return false;
    };
    unsafe {
        extern "C" {
            fn kill(pid: i32, sig: i32) -> i32;
        }
        kill(pid, 0) == 0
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
    if pid == 0 {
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

pub fn check_task_lock(root: &Path) -> LockStatus {
    let p = lock_path(root);
    if !p.exists() {
        return LockStatus::Unlocked;
    }

    let content = match fs::read_to_string(&p) {
        Ok(c) => c,
        Err(_) => return LockStatus::Unlocked,
    };

    if let Ok(val) = serde_json::from_str::<serde_json::Value>(&content) {
        // Checked: 4294967297 truncated to pid 1 (init, always
        // alive) and the lock read as held forever. An
        // out-of-range pid is unknown (0), which reads stale.
        let pid = val
            .get("pid")
            .and_then(|v| v.as_u64())
            .and_then(|n| u32::try_from(n).ok())
            .unwrap_or(0);
        let holder = val
            .get("holder")
            .and_then(|v| v.as_str())
            .unwrap_or("unknown")
            .to_string();
        let acquired_at = val
            .get("acquired_at")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();

        let info = LockInfo {
            pid,
            holder,
            acquired_at,
        };

        if is_pid_alive(pid) {
            LockStatus::Held(info)
        } else {
            LockStatus::Stale(info)
        }
    } else {
        LockStatus::Unlocked
    }
}

#[derive(Debug)]
pub struct TaskLockGuard {
    lock_file: PathBuf,
    active: bool,
}

impl TaskLockGuard {
    pub fn release(mut self) {
        if self.active {
            let _ = fs::remove_file(&self.lock_file);
            self.active = false;
        }
    }
}

impl Drop for TaskLockGuard {
    fn drop(&mut self) {
        if self.active {
            let _ = fs::remove_file(&self.lock_file);
            self.active = false;
        }
    }
}

/// Acquire the task lock exclusively. Fails closed if held by another active process.
pub fn acquire_task_lock(root: &Path, holder: &str) -> Result<TaskLockGuard, String> {
    let ai_dir = root.join(".ai");
    let _ = fs::create_dir_all(&ai_dir);
    let p = lock_path(root);

    let current_pid = std::process::id();
    let now = chrono_timestamp();

    let write_payload = |f: &mut fs::File| -> std::io::Result<()> {
        let payload = serde_json::json!({
            "pid": current_pid,
            "holder": holder,
            "acquired_at": now,
        });
        f.write_all(payload.to_string().as_bytes())
    };

    // Try creating exclusively
    match OpenOptions::new().write(true).create_new(true).open(&p) {
        Ok(mut f) => {
            let _ = write_payload(&mut f);
            Ok(TaskLockGuard {
                lock_file: p,
                active: true,
            })
        }
        Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
            // Check status of existing lock
            match check_task_lock(root) {
                LockStatus::Stale(info) => {
                    // Stale lock: remove and retry once
                    let _ = fs::remove_file(&p);
                    let mut f = OpenOptions::new()
                        .write(true)
                        .create_new(true)
                        .open(&p)
                        .map_err(|err| {
                            format!(
                                "🛑 Lock Acquisition Failed: Collision recovering stale lock held by PID {}: {}",
                                info.pid, err
                            )
                        })?;
                    let _ = write_payload(&mut f);
                    Ok(TaskLockGuard {
                        lock_file: p,
                        active: true,
                    })
                }
                LockStatus::Held(info) => Err(format!(
                    "🛑 Lock Acquisition Failed: .ai/.task.lock is held by PID {} ({}) acquired at {}.\n\
                     Execution halted to preserve ADR-007 single-writer integrity for active_task.md.\n\
                     If this is a stale lock from a terminated task, remove \"{}\".",
                    info.pid,
                    info.holder,
                    info.acquired_at,
                    p.display()
                )),
                LockStatus::Unlocked => {
                    let mut f = OpenOptions::new()
                        .write(true)
                        .create_new(true)
                        .open(&p)
                        .map_err(|err| format!("Failed to acquire lock: {}", err))?;
                    let _ = write_payload(&mut f);
                    Ok(TaskLockGuard {
                        lock_file: p,
                        active: true,
                    })
                }
            }
        }
        Err(e) => Err(format!("Failed to create lockfile {}: {}", p.display(), e)),
    }
}

fn chrono_timestamp() -> String {
    // Generate ISO8601-like timestamp without extra heavy crates
    use std::time::{SystemTime, UNIX_EPOCH};
    let duration = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default();
    format!("{}.{:03}Z", duration.as_secs(), duration.subsec_millis())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn acquires_and_releases_task_lock() {
        let dir = std::env::temp_dir().join("va-lock-rust-test");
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
        let dir = std::env::temp_dir().join("va-lock-rust-fail-closed");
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

    #[test]
    fn out_of_range_recorded_pid_reads_stale_never_truncated() {
        // ADR-192: 4294967297 truncated to pid 1 (init, always
        // alive) and held the lock forever; a pid above i32::MAX
        // cast negative for kill(). Both read dead/stale now.
        assert!(!is_pid_alive(u32::MAX));
        let dir = std::env::temp_dir().join(format!("va-lock-huge-pid-{}", std::process::id()));
        let ai = dir.join(".ai");
        let _ = fs::create_dir_all(&ai);
        fs::write(
            lock_path(&dir),
            r#"{"pid": 4294967297, "holder": "crafted", "acquired_at": ""}"#,
        )
        .unwrap();
        match check_task_lock(&dir) {
            LockStatus::Stale(info) => assert_eq!(info.pid, 0),
            other => panic!("crafted pid must read stale, got {other:?}"),
        }
        let _ = fs::remove_dir_all(&dir);
    }
}
