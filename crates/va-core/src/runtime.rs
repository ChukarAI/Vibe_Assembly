//! Hardware profiler and adaptive runtime engine.
//!
//! Enables optimal execution across diverse environments:
//! * **Disk-First (VPS Low-RAM Mode)**: Minimal in-memory footprint (< 35MB RSS), streaming DAG persistence.
//! * **RAM-First (Portable Zero-Wear Mode)**: In-memory hydration from USB flash drive, zero flash wear,
//!   crash-safe atomic flush on verified checkpoints.
//! * **Drive-Letter Independence**: Normalizes workspace paths using `{{PORTABLE_ROOT}}`.
//! * **Zero Host Footprint**: Temp directory redirection into portable storage or memory.

use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

pub const PORTABLE_ROOT_TOKEN: &str = "{{PORTABLE_ROOT}}";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HardwareProfile {
    Auto,
    Vps,
    Portable,
    Workstation,
}

impl HardwareProfile {
    pub fn as_str(&self) -> &'static str {
        match self {
            HardwareProfile::Auto => "auto",
            HardwareProfile::Vps => "vps",
            HardwareProfile::Portable => "portable",
            HardwareProfile::Workstation => "workstation",
        }
    }
}

impl std::str::FromStr for HardwareProfile {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_lowercase().as_str() {
            "auto" => Ok(HardwareProfile::Auto),
            "vps" => Ok(HardwareProfile::Vps),
            "portable" => Ok(HardwareProfile::Portable),
            "workstation" => Ok(HardwareProfile::Workstation),
            // ADR-207: the echoed value is bounded and
            // control-free; a hostile --profile / env value
            // must not forge terminal lines in the refusal.
            other => Err(format!(
                "unknown hardware profile `{}`, expected auto|vps|portable|workstation",
                bounded_value_echo(other)
            )),
        }
    }
}

/// Environment variable forcing the hardware profile
/// (ADR-207). A set-but-malformed value is named, never
/// silently read as auto.
pub const PROFILE_ENV: &str = "VIBE_ASSEMBLY_PROFILE";

/// Bounded, control-free echo of an operator-supplied value
/// for refusal text: at most 32 chars, controls and
/// backticks replaced, truncation marked.
pub fn bounded_value_echo(value: &str) -> String {
    let mut out: String = value
        .chars()
        .take(32)
        .map(|c| if c.is_control() || c == '`' { '?' } else { c })
        .collect();
    if value.chars().count() > 32 {
        out.push('…');
    }
    out
}

/// Resolve the profile environment value (ADR-207): absent
/// or blank means unset; a malformed or non-UTF8 value is
/// an error naming the variable, never a silent auto.
pub fn resolve_profile_env_value(
    value: Option<&std::ffi::OsStr>,
) -> Result<Option<HardwareProfile>, String> {
    let Some(value) = value else {
        return Ok(None);
    };
    let Some(text) = value.to_str() else {
        return Err(format!(
            "{PROFILE_ENV} is set to a non-UTF8 value; unset it or set auto|vps|portable|workstation"
        ));
    };
    if text.trim().is_empty() {
        return Ok(None);
    }
    text.parse::<HardwareProfile>()
        .map(Some)
        .map_err(|e| format!("{PROFILE_ENV}: {e}"))
}

/// Resolve [`PROFILE_ENV`] from the process environment.
pub fn resolve_profile_env() -> Result<Option<HardwareProfile>, String> {
    resolve_profile_env_value(std::env::var_os(PROFILE_ENV).as_deref())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StorageMode {
    /// Stream DAG and state directly to SSD with minimal buffering.
    DiskFirst,
    /// In-memory hydration, zero flash wear, atomic flush on verified checkpoints.
    RamFirst,
}

impl StorageMode {
    pub fn as_str(&self) -> &'static str {
        match self {
            StorageMode::DiskFirst => "disk_first",
            StorageMode::RamFirst => "ram_first",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SystemSpecs {
    pub total_ram_bytes: u64,
    pub available_ram_bytes: u64,
    pub cpu_cores: usize,
    pub is_portable: bool,
    pub active_profile: HardwareProfile,
    pub storage_mode: StorageMode,
    pub worker_threads: usize,
    /// ADR-207: set when [`PROFILE_ENV`] was set but
    /// malformed, so the auto resolution beside it is never
    /// mistaken for the operator's intent. Absent in JSON
    /// when the environment was clean or an explicit
    /// profile won (the environment is then not consulted).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub profile_env_error: Option<String>,
}

impl SystemSpecs {
    pub fn is_vps_mode(&self) -> bool {
        self.active_profile == HardwareProfile::Vps
    }

    pub fn is_portable_mode(&self) -> bool {
        self.active_profile == HardwareProfile::Portable
    }

    pub fn is_zero_wear_active(&self) -> bool {
        self.storage_mode == StorageMode::RamFirst
    }
}

#[cfg(windows)]
fn query_system_memory() -> (u64, u64) {
    #[repr(C)]
    struct MemoryStatusEx {
        length: u32,
        memory_load: u32,
        total_phys: u64,
        avail_phys: u64,
        total_page_file: u64,
        avail_page_file: u64,
        total_virtual: u64,
        avail_virtual: u64,
        avail_extended_virtual: u64,
    }

    extern "system" {
        fn GlobalMemoryStatusEx(stat: *mut MemoryStatusEx) -> i32;
    }

    let mut stat = MemoryStatusEx {
        length: std::mem::size_of::<MemoryStatusEx>() as u32,
        memory_load: 0,
        total_phys: 0,
        avail_phys: 0,
        total_page_file: 0,
        avail_page_file: 0,
        total_virtual: 0,
        avail_virtual: 0,
        avail_extended_virtual: 0,
    };

    let ok = unsafe { GlobalMemoryStatusEx(&mut stat) };
    if ok != 0 {
        (stat.total_phys, stat.avail_phys)
    } else {
        (8 * 1024 * 1024 * 1024, 4 * 1024 * 1024 * 1024)
    }
}

#[cfg(not(windows))]
fn query_system_memory() -> (u64, u64) {
    if let Ok(content) = std::fs::read_to_string("/proc/meminfo") {
        let mut total = 0u64;
        let mut avail = 0u64;
        for line in content.lines() {
            if line.starts_with("MemTotal:") {
                total = parse_meminfo_kb(line) * 1024;
            } else if line.starts_with("MemAvailable:") {
                avail = parse_meminfo_kb(line) * 1024;
            }
        }
        if total > 0 {
            let actual_avail = if avail > 0 { avail } else { total / 2 };
            return (total, actual_avail);
        }
    }
    // Safe default for unprobed Unix
    (8 * 1024 * 1024 * 1024, 4 * 1024 * 1024 * 1024)
}

#[cfg(not(windows))]
fn parse_meminfo_kb(line: &str) -> u64 {
    line.split_whitespace()
        .nth(1)
        .and_then(|val| val.parse::<u64>().ok())
        .unwrap_or(0)
}

/// Detect if running in portable mode by checking for `.portable` or `portable_data/`.
pub fn detect_portable_mode(exe_dir: Option<&Path>, workspace_root: Option<&Path>) -> bool {
    if let Some(dir) = exe_dir {
        if dir.join(".portable").exists() || dir.join("portable_data").is_dir() {
            return true;
        }
    }
    if let Some(root) = workspace_root {
        if root.join(".portable").exists() || root.join("portable_data").is_dir() {
            return true;
        }
    }
    false
}

/// Detect CPU cores.
pub fn detect_cpu_cores() -> usize {
    std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(2)
}

/// Detect system specifications with profile resolution.
pub fn detect_system_specs(
    requested: Option<HardwareProfile>,
    exe_dir: Option<&Path>,
    workspace_root: Option<&Path>,
) -> SystemSpecs {
    let (total_ram, avail_ram) = query_system_memory();
    let cores = detect_cpu_cores();
    let is_portable = detect_portable_mode(exe_dir, workspace_root);

    // ADR-207: an explicit profile wins and the
    // environment is not consulted behind it; a malformed
    // environment value resolves auto but is recorded on
    // the specs, never silently dropped.
    let (profile, profile_env_error) = match requested {
        Some(profile) => (profile, None),
        None => match resolve_profile_env() {
            Ok(Some(profile)) => (profile, None),
            Ok(None) => (HardwareProfile::Auto, None),
            Err(e) => (HardwareProfile::Auto, Some(e)),
        },
    };

    let mut specs = resolve_specs(profile, total_ram, avail_ram, cores, is_portable);
    specs.profile_env_error = profile_env_error;
    specs
}

/// Resolve profile and storage mode deterministically given hardware figures.
pub fn resolve_specs(
    requested: HardwareProfile,
    total_ram: u64,
    avail_ram: u64,
    cores: usize,
    is_portable: bool,
) -> SystemSpecs {
    let one_gb = 1024 * 1024 * 1024;
    let four_gb = 4 * one_gb;

    let (active_profile, storage_mode, worker_threads) = match requested {
        HardwareProfile::Vps => (HardwareProfile::Vps, StorageMode::DiskFirst, cores.min(2)),
        HardwareProfile::Workstation => (
            HardwareProfile::Workstation,
            StorageMode::DiskFirst,
            cores.max(1),
        ),
        HardwareProfile::Portable => {
            if avail_ram < one_gb {
                // Low-RAM Host Fallback
                (
                    HardwareProfile::Portable,
                    StorageMode::DiskFirst,
                    cores.min(2),
                )
            } else {
                (
                    HardwareProfile::Portable,
                    StorageMode::RamFirst,
                    cores.max(1),
                )
            }
        }
        HardwareProfile::Auto => {
            if is_portable {
                if avail_ram >= four_gb {
                    (
                        HardwareProfile::Portable,
                        StorageMode::RamFirst,
                        cores.max(1),
                    )
                } else if avail_ram < one_gb {
                    // Low-RAM Host Fallback
                    (
                        HardwareProfile::Portable,
                        StorageMode::DiskFirst,
                        cores.min(2),
                    )
                } else {
                    (
                        HardwareProfile::Portable,
                        StorageMode::DiskFirst,
                        cores.max(1),
                    )
                }
            } else if avail_ram < one_gb {
                (HardwareProfile::Vps, StorageMode::DiskFirst, cores.min(2))
            } else {
                (
                    HardwareProfile::Workstation,
                    StorageMode::DiskFirst,
                    cores.max(1),
                )
            }
        }
    };

    SystemSpecs {
        total_ram_bytes: total_ram,
        available_ram_bytes: avail_ram,
        cpu_cores: cores,
        is_portable,
        active_profile,
        storage_mode,
        worker_threads,
        profile_env_error: None,
    }
}

// ---- Drive-Letter Independence & Path Normalization -------------------------

fn normalize_path_str(path: &Path) -> String {
    let s = path.to_string_lossy().replace('\\', "/");
    let trimmed = s.strip_prefix("//?/").unwrap_or(&s);
    trimmed.to_string()
}

/// Convert a path inside root to a portable path string `{{PORTABLE_ROOT}}/rel_path`.
pub fn to_portable_path(path: &Path, root: &Path) -> String {
    let norm_root = normalize_path_str(root);
    let norm_path = normalize_path_str(path);

    let norm_root_trimmed = norm_root.trim_end_matches('/');

    if norm_path == norm_root_trimmed {
        return PORTABLE_ROOT_TOKEN.to_string();
    }

    if let Some(rel) = norm_path.strip_prefix(norm_root_trimmed) {
        if !rel.is_empty() && !rel.starts_with('/') {
            return norm_path;
        }
        let clean_rel = rel.trim_start_matches('/');
        format!("{PORTABLE_ROOT_TOKEN}/{clean_rel}")
    } else {
        norm_path
    }
}

/// Resolve a portable path string back to an absolute filesystem PathBuf against current_root.
pub fn from_portable_path(portable_str: &str, current_root: &Path) -> PathBuf {
    if portable_str == PORTABLE_ROOT_TOKEN {
        return current_root.to_path_buf();
    }
    if let Some(stripped) = portable_str.strip_prefix(PORTABLE_ROOT_TOKEN) {
        let clean = stripped.trim_start_matches(['/', '\\']);
        current_root.join(clean)
    } else {
        PathBuf::from(portable_str)
    }
}

/// Redirect process temporary directory to `{{PORTABLE_ROOT}}/portable_data/tmp` when in portable mode.
pub fn setup_portable_environment(root: &Path, is_portable: bool) -> Option<PathBuf> {
    if !is_portable {
        return None;
    }
    let tmp_dir = root.join("portable_data").join("tmp");
    let _ = std::fs::create_dir_all(&tmp_dir);
    std::env::set_var("TEMP", &tmp_dir);
    std::env::set_var("TMP", &tmp_dir);
    Some(tmp_dir)
}

// ---- Crash-Safe Atomic State Sync -------------------------------------------

pub struct AtomicStateSync;

impl AtomicStateSync {
    /// Write content to path using atomic write-to-temp + fsync +
    /// atomic rename + parent-directory fsync (ADR-232): fsyncing
    /// only the temp file makes the content durable, not the
    /// rename, so a crash after a success receipt could still
    /// revert or lose the state file on filesystems that do not
    /// journal the directory entry with the data. Measured with
    /// strace on `roles-set`: exactly one fsync (the temp), then
    /// rename, then exit 0. A failed directory sync is an error,
    /// never a silent success: the new content is in place, but
    /// its durability is unconfirmed and the caller must not
    /// report a durable receipt. Retrying the same write is
    /// idempotent. Non-Unix has no directory-fsync spelling in
    /// std, so it keeps the rename-only behaviour, stated not
    /// hidden.
    ///
    /// ADR-187: the temp name carries pid + a process counter
    /// beside the clock, so parallel writers in one directory
    /// cannot collide on the same nanosecond and fail spuriously.
    /// On Unix the temp is created owner-only (0600) so content
    /// is never briefly world-readable, and before the rename it
    /// takes the existing target's permission bits (masked to
    /// 0o777: a patched executable keeps its +x, a 0600 file
    /// stays 0600 instead of widening to the umask default, and
    /// setuid/setgid bits never survive a content rewrite). A
    /// brand-new target lands owner-only; every caller writes
    /// workspace/state files for the owner.
    pub fn write_atomic(target_path: &Path, content: &[u8]) -> std::io::Result<()> {
        Self::write_atomic_mode(target_path, content, true)
    }

    /// Like `write_atomic`, but the landed file is
    /// owner-only on Unix even when it replaces a
    /// world-readable file (ADR-611): a plaintext sync
    /// bundle must not inherit a previous file's wider
    /// mode. The temp is created 0600 and never widened,
    /// so there is no readable window. Non-Unix keeps the
    /// rename-only behaviour; no ACL is claimed there.
    pub fn write_atomic_owner_only(target_path: &Path, content: &[u8]) -> std::io::Result<()> {
        Self::write_atomic_mode(target_path, content, false)
    }

    fn write_atomic_mode(
        target_path: &Path,
        content: &[u8],
        preserve_mode: bool,
    ) -> std::io::Result<()> {
        #[cfg(not(unix))]
        let _ = preserve_mode;
        use std::sync::atomic::{AtomicU64, Ordering};
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let parent = target_path.parent().unwrap_or_else(|| Path::new("."));
        let mut attempt = 0u32;
        let (temp_path, mut file) = loop {
            let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
            let nanos = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos();
            let candidate =
                parent.join(format!(".atomic_{}_{seq}_{nanos}.tmp", std::process::id()));
            let mut options = std::fs::OpenOptions::new();
            options.write(true).create_new(true);
            #[cfg(unix)]
            {
                use std::os::unix::fs::OpenOptionsExt;
                options.mode(0o600);
            }
            match options.open(&candidate) {
                Ok(file) => break (candidate, file),
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists && attempt < 8 => {
                    attempt += 1;
                }
                Err(e) => return Err(e),
            }
        };

        use std::io::Write;
        let written = file.write_all(content).and_then(|()| file.sync_all());
        drop(file);
        if let Err(e) = written {
            let _ = std::fs::remove_file(&temp_path);
            return Err(e);
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            if preserve_mode {
                if let Ok(meta) = std::fs::metadata(target_path) {
                    let mode = meta.permissions().mode() & 0o777;
                    if let Err(e) =
                        std::fs::set_permissions(&temp_path, std::fs::Permissions::from_mode(mode))
                    {
                        let _ = std::fs::remove_file(&temp_path);
                        return Err(e);
                    }
                }
            } else if let Err(e) =
                std::fs::set_permissions(&temp_path, std::fs::Permissions::from_mode(0o600))
            {
                let _ = std::fs::remove_file(&temp_path);
                return Err(e);
            }
        }

        if let Err(e) = std::fs::rename(&temp_path, target_path) {
            if cfg!(windows) && target_path.exists() {
                let _ = std::fs::remove_file(target_path);
                if let Err(e) = std::fs::rename(&temp_path, target_path) {
                    let _ = std::fs::remove_file(&temp_path);
                    return Err(e);
                }
            } else {
                let _ = std::fs::remove_file(&temp_path);
                return Err(e);
            }
        }
        sync_parent_dir(parent)
    }
}

/// Fsync a directory so a rename inside it is durable
/// (ADR-232). An empty parent means the current directory
/// (a bare relative target name). Unix only: std cannot open
/// a directory as a `File` on Windows, so non-Unix returns
/// success without the guarantee, as documented on
/// [`AtomicStateSync::write_atomic`].
fn sync_parent_dir(parent: &Path) -> std::io::Result<()> {
    #[cfg(unix)]
    {
        let dir = if parent.as_os_str().is_empty() {
            Path::new(".")
        } else {
            parent
        };
        let handle = std::fs::File::open(dir).map_err(|e| {
            std::io::Error::new(
                e.kind(),
                format!(
                    "content renamed into place but cannot open parent directory {} to fsync it, durability unconfirmed: {e}",
                    dir.display()
                ),
            )
        })?;
        handle.sync_all().map_err(|e| {
            std::io::Error::new(
                e.kind(),
                format!(
                    "content renamed into place but fsync of parent directory {} failed, durability unconfirmed: {e}",
                    dir.display()
                ),
            )
        })
    }
    #[cfg(not(unix))]
    {
        let _ = parent;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn profile_env_malformed_is_named_never_silent_auto() {
        use std::ffi::OsStr;
        assert_eq!(resolve_profile_env_value(None).unwrap(), None);
        assert_eq!(
            resolve_profile_env_value(Some(OsStr::new("  "))).unwrap(),
            None
        );
        assert_eq!(
            resolve_profile_env_value(Some(OsStr::new(" VPS "))).unwrap(),
            Some(HardwareProfile::Vps)
        );
        let err = resolve_profile_env_value(Some(OsStr::new("vps2"))).unwrap_err();
        assert!(err.contains("VIBE_ASSEMBLY_PROFILE"), "{err}");
        assert!(err.contains("vps2"), "{err}");
        // Hostile echo: controls and length are bounded.
        let hostile = format!("bad\u{1b}[31m{}", "x".repeat(200));
        let err = resolve_profile_env_value(Some(OsStr::new(&hostile))).unwrap_err();
        assert!(!err.contains('\u{1b}'), "{err}");
        assert!(err.chars().count() < 140, "{err}");
        #[cfg(unix)]
        {
            use std::os::unix::ffi::OsStrExt;
            let err =
                resolve_profile_env_value(Some(OsStr::from_bytes(&[0xff, 0xfe]))).unwrap_err();
            assert!(err.contains("non-UTF8"), "{err}");
        }
    }

    #[test]
    fn test_vps_mode_selected_for_low_ram() {
        let specs = resolve_specs(
            HardwareProfile::Auto,
            512 * 1024 * 1024,
            256 * 1024 * 1024,
            2,
            false,
        );
        assert_eq!(specs.active_profile, HardwareProfile::Vps);
        assert_eq!(specs.storage_mode, StorageMode::DiskFirst);
        assert_eq!(specs.worker_threads, 2);
    }

    #[test]
    fn test_portable_zero_wear_on_high_ram_host() {
        let sixteen_gb = 16 * 1024 * 1024 * 1024;
        let specs = resolve_specs(
            HardwareProfile::Auto,
            sixteen_gb,
            8 * 1024 * 1024 * 1024,
            6,
            true,
        );
        assert_eq!(specs.active_profile, HardwareProfile::Portable);
        assert_eq!(specs.storage_mode, StorageMode::RamFirst);
        assert!(specs.is_zero_wear_active());
        assert_eq!(specs.worker_threads, 6);
    }

    #[test]
    fn test_portable_low_ram_host_fallback() {
        // Portable drive plugged into 512MB RAM machine must step down to DiskFirst
        let specs = resolve_specs(
            HardwareProfile::Portable,
            512 * 1024 * 1024,
            200 * 1024 * 1024,
            4,
            true,
        );
        assert_eq!(specs.active_profile, HardwareProfile::Portable);
        assert_eq!(specs.storage_mode, StorageMode::DiskFirst);
        assert_eq!(specs.worker_threads, 2);
    }

    #[test]
    fn test_drive_letter_independence_token_normalization() {
        let temp = std::env::temp_dir().join(format!(
            "va_test_portable_root_drive-{}",
            std::process::id()
        ));
        let _ = std::fs::create_dir_all(&temp);
        let sub = temp.join(".ai").join("active_task.md");

        let tokenized = to_portable_path(&sub, &temp);
        assert!(tokenized.starts_with(PORTABLE_ROOT_TOKEN));
        assert!(tokenized.ends_with(".ai/active_task.md"));

        // Simulate plugging into a completely different drive / directory
        let new_host_root = PathBuf::from("X:/Different/Drive/VibeAssembly");
        let resolved = from_portable_path(&tokenized, &new_host_root);
        assert_eq!(resolved, new_host_root.join(".ai").join("active_task.md"));

        let _ = std::fs::remove_dir_all(&temp);
    }

    #[test]
    fn test_portable_path_requires_a_root_path_boundary() {
        let root = Path::new("Q:/Vibe Coding/Vibe Assembly");
        let sibling = Path::new("Q:/Vibe Coding/Vibe Assembly2/file.rs");
        let inside = Path::new("Q:/Vibe Coding/Vibe Assembly/src/lib.rs");

        assert_eq!(to_portable_path(sibling, root), sibling.to_string_lossy());
        assert_eq!(
            to_portable_path(inside, root),
            format!("{PORTABLE_ROOT_TOKEN}/src/lib.rs")
        );
    }

    #[test]
    fn test_crash_safe_atomic_sync() {
        let temp =
            std::env::temp_dir().join(format!("va_atomic_sync_test-{}.txt", std::process::id()));
        let content = b"hello crash-safe atomic sync";
        assert!(AtomicStateSync::write_atomic(&temp, content).is_ok());
        let read_back = std::fs::read(&temp).unwrap();
        assert_eq!(read_back, content);
        let _ = std::fs::remove_file(&temp);
    }

    /// ADR-187: a rewrite must not change who can read or run
    /// the file. Before this, patching a 0755 script dropped
    /// +x and patching a 0600 file widened it to the umask
    /// default; a brand-new target was umask-default too.
    #[cfg(unix)]
    #[test]
    fn write_atomic_preserves_mode_and_new_files_are_owner_only() {
        use std::os::unix::fs::PermissionsExt;
        let dir = std::env::temp_dir().join(format!("va-atomic-mode-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let mode_of = |p: &Path| std::fs::metadata(p).unwrap().permissions().mode() & 0o777;

        let script = dir.join("run.sh");
        std::fs::write(&script, "#!/bin/sh\n").unwrap();
        std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o755)).unwrap();
        AtomicStateSync::write_atomic(&script, b"#!/bin/sh\necho hi\n").unwrap();
        assert_eq!(mode_of(&script), 0o755, "executable bit lost");

        let private = dir.join("private.txt");
        std::fs::write(&private, "secret").unwrap();
        std::fs::set_permissions(&private, std::fs::Permissions::from_mode(0o600)).unwrap();
        AtomicStateSync::write_atomic(&private, b"rotated").unwrap();
        assert_eq!(mode_of(&private), 0o600, "private file widened");

        let fresh = dir.join("fresh.txt");
        AtomicStateSync::write_atomic(&fresh, b"new").unwrap();
        assert_eq!(mode_of(&fresh), 0o600, "new file not owner-only");

        // Parallel writers in one directory: unique temps, no
        // spurious AlreadyExists, no temp left behind.
        let handles: Vec<_> = (0..8)
            .map(|i| {
                let target = dir.join(format!("parallel-{i}.txt"));
                std::thread::spawn(move || {
                    AtomicStateSync::write_atomic(&target, b"x").unwrap();
                })
            })
            .collect();
        for handle in handles {
            handle.join().unwrap();
        }
        let leftovers: Vec<_> = std::fs::read_dir(&dir)
            .unwrap()
            .flatten()
            .filter(|e| e.file_name().to_string_lossy().contains(".atomic_"))
            .collect();
        assert!(leftovers.is_empty(), "temp files left: {leftovers:?}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// ADR-232: the rename itself is made durable by fsyncing
    /// the parent directory. The helper succeeds on a real
    /// directory (and on the empty-parent spelling of the
    /// current directory) and fails closed, naming the
    /// unconfirmed durability, when the directory cannot be
    /// opened; `write_atomic` propagates that instead of
    /// reporting a durable success it did not earn.
    #[cfg(unix)]
    #[test]
    fn sync_parent_dir_fails_closed_when_directory_unopenable() {
        let dir = std::env::temp_dir().join(format!("va-atomic-dirsync-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        sync_parent_dir(&dir).unwrap();
        sync_parent_dir(Path::new("")).unwrap();

        let missing = dir.join("gone");
        let err = sync_parent_dir(&missing).unwrap_err();
        assert!(err.to_string().contains("durability unconfirmed"), "{err}");

        // And the full write still lands content in a real dir.
        let target = dir.join("state.json");
        AtomicStateSync::write_atomic(&target, b"{}").unwrap();
        assert_eq!(std::fs::read(&target).unwrap(), b"{}");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
