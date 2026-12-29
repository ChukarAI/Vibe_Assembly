//! Local-first sync bundle (ADR-114, Wave 28): one portable
//! file carrying conversations, run metadata, and a workspace
//! manifest between devices. Transport is deliberately not
//! here — the bundle is a file the user moves by any channel
//! (USB, Drive, a future Vibe Grid transfer); the phone
//! counterpart (Vibe Chat) implements the same format.
//!
//! Format v1 is JSONL, one JSON object per line, LF endings:
//!
//! ```text
//! {"type":"sync_bundle_header","format":"vibe-assembly-sync-bundle",
//!  "schema_version":1,"exported_at_ms":...,"origin":"<workspace name>",
//!  "includes_contents":false,
//!  "counts":{"chats":n,"runs":n,"manifest_files":n}}
//! {"type":"chat","id":"chat-...","checksum":"sha256:<hex>","payload":{...}}
//! {"type":"run","id":"run-...","checksum":"sha256:<hex>","payload":{...}}
//! {"type":"manifest_file","id":"src/main.rs","checksum":"sha256:<hex>",
//!  "payload":{"path":"src/main.rs","size":123,"sha256":"<hex>"}}
//! {"type":"sync_bundle_trailer","entry_count":n,
//!  "bundle_checksum":"sha256:<hex>"}
//! ```
//!
//! Why JSONL and not a tar/zip: zero new dependencies is a
//! hard rule, and a hand-rolled archive container would be a
//! new binary format every future reader (phone included)
//! must reimplement exactly. JSONL reuses the serde_json
//! stack the chats and runs already persist with, stays
//! inspectable with `head`/`grep`, and streams entry by
//! entry. The cost is size (base64 contents when opted in,
//! no compression) — accepted for v1 and stated, not hidden.
//!
//! Checksums are SHA-256, hand-rolled below (FIPS 180-4,
//! pinned by the standard test vectors) because no hashing
//! crate may be added. The repo's FNV-1a (`session::fnv1a64`)
//! is documented there as drift detection, not collision
//! resistance; a bundle that travels between devices and
//! gates writes on import needs the stronger digest, and
//! SHA-256 is the one digest every phone platform ships
//! built in, so the other side needs no hand-rolled hash.
//! Each entry checksum covers the canonical JSON of its
//! payload (object keys sorted recursively, compact), so it
//! does not depend on any writer's key order. The trailer
//! checksum covers every preceding line plus its LF, so a
//! truncated or edited bundle fails closed before anything
//! is imported.
//!
//! Merge semantics (append-only, conflicts stated, never a
//! silent overwrite):
//!
//! * Chats merge by conversation id. A new id is created
//!   whole. An existing id keeps its local header (a
//!   differing incoming header is a stated conflict) and
//!   gains every incoming message not already present
//!   (exact-match, count-aware, so a legitimately repeated
//!   "hi" still appends the second copy). Nothing is ever
//!   removed or rewritten.
//! * Runs merge by run id. A new id is written; an identical
//!   record is unchanged; a differing record is a stated
//!   conflict and the local record wins. Only the run
//!   *record* travels (metadata) — events, session
//!   checkpoints, and snapshots stay local in v1, and the
//!   owner pid/start fields are stripped on export so an
//!   imported `running` record can never be judged against
//!   a foreign process; it reads `interrupted` by heartbeat
//!   age, exactly like a local crashed run.
//! * The workspace manifest (relative paths, sizes,
//!   SHA-256) is informational on import: matching /
//!   missing / differing counts are reported and no
//!   workspace file is written. File contents travel only
//!   when export opted in (`--include-contents`, base64),
//!   and are written only when import also passes the
//!   explicit apply flag — and even then only to paths
//!   that do not exist yet. An existing differing file is
//!   a stated conflict, never overwritten.
//!
//! The ADR-042 secret denylist (`crate::is_secret_path`) is
//! enforced on export (denied paths are never read, never
//! listed in the manifest, and are named in the local
//! export report — deliberately not inside the bundle, so
//! the bundle does not advertise which secret files exist)
//! and again on import (a crafted bundle naming a denied
//! path is rejected whole, before any write).
//!
//! ADR-611 (sync safety): the bundle is plaintext and
//! unauthenticated, and every report states that in exact
//! words (`encryption: "none"` plus
//! `SYNC_PLAINTEXT_WARNING`) because the checksums are
//! unkeyed SHA-256 — they detect corruption, and an editor
//! who reseals them produces a bundle that imports. No
//! authenticated encryption is claimed: the tree holds no
//! AEAD, HMAC, KDF, CSPRNG, or key store to build one
//! from, and hand-rolling those primitives plus inventing
//! phone/desktop key sharing and recovery in a launch
//! wave would be inventing crypto. What landed instead:
//! embedded file contents carrying a high-confidence
//! secret shape (private-key block, known token prefixes)
//! are omitted at export with the omission stated, chat
//! and run payloads carrying one are named in the report
//! warnings (never the value), inspect/import name
//! secret-shaped material a bundle carries, and the
//! bundle file, imported contents, and imported chat
//! files land owner-only on Unix. The scanner is a narrow
//! shape check, not a proof that no secret travels: a
//! secret in an unlisted shape, or in a chat the user
//! exports anyway after the warning, still travels in
//! plaintext. Old schema-v1 bundles import unchanged; the
//! warning fields live in reports, not in the file.

use std::collections::BTreeMap;
use std::io::Read as _;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::agent_runs::{
    list_run_ids, load_record, misplaced_run_registry_files, now_ms, record_path,
    run_registry_error, runs_dir, save_record, validate_new_run_records_fit_registry_cap,
    validate_record_shape, RunRecord, RUN_REGISTRY_MAX_ENTRIES_SCANNED,
};
use crate::chat_store::{
    append_messages, chats_dir, create_conversation, list_conversations, load_conversation,
    refuse_unknown_chat_fields, refuse_unknown_chat_message_fields, valid_conversation_id,
    validate_append_fits_cap, validate_conversation_fits_cap, validate_conversation_shape,
    validate_new_conversations_fit_file_cap, ChatMessage, Conversation, CHAT_PAYLOAD_FIELDS,
    CONVERSATION_MAX_FILES,
};

/// Bundle format identifier written in the header line.
pub const SYNC_BUNDLE_FORMAT: &str = "vibe-assembly-sync-bundle";
/// The only schema version this build reads or writes.
pub const SYNC_SCHEMA_VERSION: u64 = 1;
/// Suggested bundle file suffix (a plain JSONL file).
pub const SYNC_BUNDLE_SUFFIX: &str = ".va-sync.jsonl";

/// ADR-611: the exact plaintext warning every sync report
/// (export, inspect, import; CLI human and `--json`, MCP)
/// states. One constant so no surface can soften it.
pub const SYNC_PLAINTEXT_WARNING: &str = "plaintext bundle: not encrypted and not authenticated; anyone who can read the file can read every conversation, run record, and included file content in it, and anyone who can edit it can reseal the checksums. Move and store it only by a channel you trust.";

fn default_encryption() -> String {
    "none".to_string()
}

fn default_plaintext_warning() -> String {
    SYNC_PLAINTEXT_WARNING.to_string()
}

/// High-confidence secret shapes in raw bytes (ADR-611):
/// a private-key block header and known token prefixes at
/// real-token lengths. Deliberately narrow — generic
/// `key = value` shapes false-positive all over ordinary
/// code — and placeholder-shaped tokens (example /
/// placeholder / changeme / your- / xxxx / redacted) do
/// not count. Returns shape names only, never values, so
/// a warning can name what was found without stating it.
/// This is a shape check, not a proof of absence.
pub fn secret_shaped_kinds(bytes: &[u8]) -> Vec<&'static str> {
    fn placeholder(token: &[u8]) -> bool {
        let lowered: Vec<u8> = token.iter().map(u8::to_ascii_lowercase).collect();
        [
            "example",
            "placeholder",
            "changeme",
            "your-",
            "your_",
            "xxxx",
            "redacted",
        ]
        .iter()
        .any(|word| {
            lowered
                .windows(word.len())
                .any(|window| window == word.as_bytes())
        })
    }
    fn token_after<'a>(bytes: &'a [u8], prefix: &[u8], min_tail: usize) -> Vec<&'a [u8]> {
        let mut found = Vec::new();
        if bytes.len() < prefix.len() {
            return found;
        }
        for start in 0..=bytes.len() - prefix.len() {
            if &bytes[start..start + prefix.len()] != prefix {
                continue;
            }
            let tail_start = start + prefix.len();
            let mut end = tail_start;
            while end < bytes.len()
                && (bytes[end].is_ascii_alphanumeric() || matches!(bytes[end], b'-' | b'_'))
            {
                end += 1;
            }
            if end - tail_start >= min_tail {
                found.push(&bytes[start..end]);
            }
        }
        found
    }
    let mut kinds: Vec<&'static str> = Vec::new();
    // Private-key block: header shape alone is definitive.
    if bytes.windows(11).any(|w| w == b"PRIVATE KEY")
        && bytes.windows(10).any(|w| w == b"-----BEGIN")
    {
        kinds.push("private-key block");
    }
    let checks: &[(&[u8], usize, &'static str)] = &[
        (b"ghp_", 36, "GitHub token"),
        (b"gho_", 36, "GitHub token"),
        (b"ghu_", 36, "GitHub token"),
        (b"ghs_", 36, "GitHub token"),
        (b"ghr_", 36, "GitHub token"),
        (b"github_pat_", 50, "GitHub token"),
        (b"sk-", 32, "API key (sk-)"),
        (b"AKIA", 16, "AWS access key id"),
        (b"AIza", 35, "Google API key"),
        (b"xoxb-", 10, "Slack token"),
        (b"xoxp-", 10, "Slack token"),
        (b"xoxa-", 10, "Slack token"),
        (b"xoxr-", 10, "Slack token"),
        (b"xoxs-", 10, "Slack token"),
    ];
    for (prefix, min_tail, kind) in checks {
        if kinds.contains(kind) {
            continue;
        }
        if token_after(bytes, prefix, *min_tail)
            .iter()
            .any(|token| !placeholder(token))
        {
            kinds.push(kind);
        }
    }
    kinds
}

fn secret_shaped_warning(section: &str, id: &str, kinds: &[&str]) -> String {
    format!(
        "{section} {id} carries secret-shaped material ({}); it travels in plaintext in this bundle - remove it before sharing the bundle",
        kinds.join(", ")
    )
}

/// Write one bundle file owner-only (ADR-611), shared by
/// CLI and MCP so the surfaces cannot drift. A symlink
/// destination resolves to its target (the operator named
/// it); the landed file never inherits a wider mode.
pub fn write_bundle_file(path: &Path, text: &str) -> Result<(), SyncError> {
    let target = match std::fs::symlink_metadata(path) {
        Ok(meta) if meta.file_type().is_symlink() || meta.is_file() => path
            .canonicalize()
            .map_err(|e| SyncError::new("io", format!("cannot write {}: {e}", path.display())))?,
        Ok(_) => {
            return Err(SyncError::new(
                "io",
                format!(
                    "{} is not a regular file; refusing to write it",
                    path.display()
                ),
            ))
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            let parent = path.parent().filter(|p| !p.as_os_str().is_empty());
            let canonical_parent = match parent {
                Some(parent) => parent.canonicalize().map_err(|e| {
                    SyncError::new("io", format!("cannot write {}: {e}", path.display()))
                })?,
                None => std::env::current_dir()
                    .and_then(|cwd| cwd.canonicalize())
                    .map_err(|e| {
                        SyncError::new("io", format!("cannot write {}: {e}", path.display()))
                    })?,
            };
            let Some(name) = path.file_name() else {
                return Err(SyncError::new(
                    "io",
                    format!(
                        "{} does not name a file; refusing to write it",
                        path.display()
                    ),
                ));
            };
            canonical_parent.join(name)
        }
        Err(e) => {
            return Err(SyncError::new(
                "io",
                format!("cannot write {}: {e}", path.display()),
            ))
        }
    };
    if std::fs::metadata(&target).is_ok_and(|meta| !meta.is_file()) {
        return Err(SyncError::new(
            "io",
            format!(
                "{} is not a regular file; refusing to write it",
                path.display()
            ),
        ));
    }
    va_core::runtime::AtomicStateSync::write_atomic_owner_only(&target, text.as_bytes())
        .map_err(|e| SyncError::new("io", format!("cannot write {}: {e}", path.display())))
}

/// Bounds, fail-closed: a workspace beyond them refuses to
/// export rather than silently truncating the manifest.
pub const MAX_MANIFEST_FILES: usize = 100_000;
pub const MAX_WALK_ENTRIES: usize = 250_000;
/// Opt-in contents caps: a file beyond the per-file cap, or
/// past the total cap, exports manifest-only with the
/// omission stated per file in the entry and the report.
pub const MAX_CONTENT_FILE_BYTES: u64 = 8 * 1024 * 1024;
pub const MAX_CONTENT_TOTAL_BYTES: u64 = 64 * 1024 * 1024;
/// Whole-bundle byte cap (ADR-210): CLI and MCP read the
/// bundle file whole before parsing, so an unbounded read let
/// a crafted multi-GB bundle OOM inspect/import. 128 MiB
/// covers the 64 MiB contents cap base64-expanded plus chats,
/// runs, and a 100k-file manifest with room to spare.
pub const MAX_BUNDLE_BYTES: u64 = 128 * 1024 * 1024;

/// Read one bundle file bounded (ADR-210), shared by CLI and
/// MCP so the surfaces cannot drift. The path is explicitly
/// named by the caller, so a symlink to a bundle is honoured;
/// a FIFO/device or an over-cap file refuses instead of
/// hanging or reading unbounded.
pub fn read_bundle_text(path: &Path) -> Result<String, SyncError> {
    let meta = std::fs::metadata(path)
        .map_err(|e| SyncError::new("io", format!("cannot read bundle {}: {e}", path.display())))?;
    if !meta.is_file() {
        return Err(SyncError::new(
            "io",
            format!(
                "bundle {} is not a regular file; refusing to read it",
                path.display()
            ),
        ));
    }
    if meta.len() > MAX_BUNDLE_BYTES {
        return Err(SyncError::new(
            "corrupt_bundle",
            format!(
                "bundle {} is {} bytes, over the {MAX_BUNDLE_BYTES}-byte bundle cap; refusing to read it",
                path.display(),
                meta.len()
            ),
        ));
    }
    let file = std::fs::File::open(path)
        .map_err(|e| SyncError::new("io", format!("cannot read bundle {}: {e}", path.display())))?;
    let mut bytes = Vec::new();
    file.take(MAX_BUNDLE_BYTES + 1)
        .read_to_end(&mut bytes)
        .map_err(|e| SyncError::new("io", format!("cannot read bundle {}: {e}", path.display())))?;
    if bytes.len() as u64 > MAX_BUNDLE_BYTES {
        return Err(SyncError::new(
            "corrupt_bundle",
            format!(
                "bundle {} grew past the {MAX_BUNDLE_BYTES}-byte bundle cap while reading; refusing",
                path.display()
            ),
        ));
    }
    String::from_utf8(bytes).map_err(|_| {
        SyncError::new(
            "corrupt_bundle",
            format!(
                "bundle {} is not UTF-8 text; a sync bundle is JSONL",
                path.display()
            ),
        )
    })
}

/// One structured sync failure. `kind` is stable for
/// scripting (`corrupt_bundle`, `checksum_mismatch`,
/// `unsupported_schema`, `invalid_entry`, `io`,
/// `workspace_too_large`); `message` names the exact line,
/// entry, or path.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SyncError {
    pub kind: String,
    pub message: String,
}

impl SyncError {
    fn new(kind: &str, message: impl Into<String>) -> Self {
        Self {
            kind: kind.to_string(),
            message: message.into(),
        }
    }
}

impl std::fmt::Display for SyncError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}: {}", self.kind, self.message)
    }
}

impl std::error::Error for SyncError {}

fn io_error(context: &str, error: &std::io::Error) -> SyncError {
    SyncError::new("io", format!("{context}: {error}"))
}

// ---------------------------------------------------------------------------
// SHA-256 (FIPS 180-4), hand-rolled: no hashing crate may be
// added (zero-new-dependencies rule), and every phone platform
// ships SHA-256 built in for the other side of the sync.
// ---------------------------------------------------------------------------

const SHA256_K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

/// Incremental SHA-256 so manifest hashing streams files
/// instead of loading them whole.
pub struct Sha256 {
    state: [u32; 8],
    buffer: [u8; 64],
    buffer_len: usize,
    total_len: u64,
}

impl Sha256 {
    pub fn new() -> Self {
        Self {
            state: [
                0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
                0x5be0cd19,
            ],
            buffer: [0; 64],
            buffer_len: 0,
            total_len: 0,
        }
    }

    pub fn update(&mut self, mut data: &[u8]) {
        self.total_len = self.total_len.wrapping_add(data.len() as u64);
        if self.buffer_len > 0 {
            let take = (64 - self.buffer_len).min(data.len());
            self.buffer[self.buffer_len..self.buffer_len + take].copy_from_slice(&data[..take]);
            self.buffer_len += take;
            data = &data[take..];
            if self.buffer_len == 64 {
                let block = self.buffer;
                self.compress(&block);
                self.buffer_len = 0;
            }
        }
        while data.len() >= 64 {
            let mut block = [0u8; 64];
            block.copy_from_slice(&data[..64]);
            self.compress(&block);
            data = &data[64..];
        }
        if !data.is_empty() {
            self.buffer[..data.len()].copy_from_slice(data);
            self.buffer_len = data.len();
        }
    }

    pub fn finalize_hex(mut self) -> String {
        let bit_len = self.total_len.wrapping_mul(8);
        self.update(&[0x80]);
        while self.buffer_len != 56 {
            self.update(&[0]);
        }
        // Append the length without counting it in total_len:
        // feed the 8 length bytes through the block buffer
        // directly (buffer_len is exactly 56 here).
        self.buffer[56..64].copy_from_slice(&bit_len.to_be_bytes());
        let block = self.buffer;
        self.compress(&block);
        let mut hex = String::with_capacity(64);
        for word in self.state {
            hex.push_str(&format!("{word:08x}"));
        }
        hex
    }

    fn compress(&mut self, block: &[u8; 64]) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                block[i * 4],
                block[i * 4 + 1],
                block[i * 4 + 2],
                block[i * 4 + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = self.state;
        for i in 0..64 {
            let big_s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ (!e & g);
            let temp1 = h
                .wrapping_add(big_s1)
                .wrapping_add(ch)
                .wrapping_add(SHA256_K[i])
                .wrapping_add(w[i]);
            let big_s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = big_s0.wrapping_add(maj);
            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }
        for (slot, value) in self.state.iter_mut().zip([a, b, c, d, e, f, g, h]) {
            *slot = slot.wrapping_add(value);
        }
    }
}

impl Default for Sha256 {
    fn default() -> Self {
        Self::new()
    }
}

/// SHA-256 of one byte slice, lowercase hex.
pub fn sha256_hex(data: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(data);
    hasher.finalize_hex()
}

fn sha256_file(path: &Path) -> Result<(u64, String), SyncError> {
    let mut file = std::fs::File::open(path)
        .map_err(|e| io_error(&format!("cannot open {}", path.display()), &e))?;
    let mut hasher = Sha256::new();
    let mut size = 0u64;
    let mut chunk = [0u8; 64 * 1024];
    loop {
        let read = va_core::process::read_retry_interrupted(&mut file, &mut chunk)
            .map_err(|e| io_error(&format!("cannot read {}", path.display()), &e))?;
        if read == 0 {
            break;
        }
        size += read as u64;
        hasher.update(&chunk[..read]);
    }
    Ok((size, hasher.finalize_hex()))
}

// ---------------------------------------------------------------------------
// Base64 (RFC 4648, padded), hand-rolled for opt-in contents:
// the standard encoding every phone platform ships built in.
// ---------------------------------------------------------------------------

const BASE64_ALPHABET: &[u8; 64] =
    b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

pub fn base64_encode(data: &[u8]) -> String {
    let mut out = String::with_capacity(data.len().div_ceil(3) * 4);
    for chunk in data.chunks(3) {
        let b0 = u32::from(chunk[0]);
        let b1 = u32::from(*chunk.get(1).unwrap_or(&0));
        let b2 = u32::from(*chunk.get(2).unwrap_or(&0));
        let triple = (b0 << 16) | (b1 << 8) | b2;
        out.push(BASE64_ALPHABET[(triple >> 18) as usize & 63] as char);
        out.push(BASE64_ALPHABET[(triple >> 12) as usize & 63] as char);
        out.push(if chunk.len() > 1 {
            BASE64_ALPHABET[(triple >> 6) as usize & 63] as char
        } else {
            '='
        });
        out.push(if chunk.len() > 2 {
            BASE64_ALPHABET[triple as usize & 63] as char
        } else {
            '='
        });
    }
    out
}

/// Strict decode: length a multiple of 4, alphabet only,
/// padding only as the final one or two characters.
pub fn base64_decode(text: &str) -> Result<Vec<u8>, SyncError> {
    let invalid = || SyncError::new("invalid_entry", "content_base64 is not valid base64");
    let bytes = text.as_bytes();
    if !bytes.len().is_multiple_of(4) {
        return Err(invalid());
    }
    let value_of = |byte: u8| -> Option<u32> {
        match byte {
            b'A'..=b'Z' => Some(u32::from(byte - b'A')),
            b'a'..=b'z' => Some(u32::from(byte - b'a') + 26),
            b'0'..=b'9' => Some(u32::from(byte - b'0') + 52),
            b'+' => Some(62),
            b'/' => Some(63),
            _ => None,
        }
    };
    let mut out = Vec::with_capacity(bytes.len() / 4 * 3);
    for (index, chunk) in bytes.chunks(4).enumerate() {
        let last = index == bytes.len() / 4 - 1;
        let padding = chunk.iter().filter(|&&b| b == b'=').count();
        if padding > 0 && (!last || padding > 2 || chunk[4 - padding..].iter().any(|&b| b != b'='))
        {
            return Err(invalid());
        }
        let mut triple = 0u32;
        for &byte in chunk {
            triple = (triple << 6)
                | if byte == b'=' {
                    0
                } else {
                    value_of(byte).ok_or_else(invalid)?
                };
        }
        out.push((triple >> 16) as u8);
        if padding < 2 {
            out.push((triple >> 8) as u8);
        }
        if padding < 1 {
            out.push(triple as u8);
        }
    }
    Ok(out)
}

/// Canonical JSON: object keys sorted recursively, compact.
/// Entry checksums cover this form, so they never depend on
/// a writer's key order or whitespace.
pub fn canonical_json(value: &Value) -> String {
    match value {
        Value::Object(map) => {
            let mut keys: Vec<&String> = map.keys().collect();
            keys.sort();
            let mut out = String::from("{");
            for (index, key) in keys.iter().enumerate() {
                if index > 0 {
                    out.push(',');
                }
                out.push_str(&Value::String((*key).clone()).to_string());
                out.push(':');
                out.push_str(&canonical_json(&map[*key]));
            }
            out.push('}');
            out
        }
        Value::Array(items) => {
            let mut out = String::from("[");
            for (index, item) in items.iter().enumerate() {
                if index > 0 {
                    out.push(',');
                }
                out.push_str(&canonical_json(item));
            }
            out.push(']');
            out
        }
        other => other.to_string(),
    }
}

fn entry_checksum(payload: &Value) -> String {
    format!("sha256:{}", sha256_hex(canonical_json(payload).as_bytes()))
}

// ---------------------------------------------------------------------------
// Reports (serialized verbatim by the CLI `--json` surface).
// ---------------------------------------------------------------------------

/// What one export put in the bundle and what it held back.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExportReport {
    pub schema_version: u64,
    pub exported_at_ms: u64,
    pub origin: String,
    pub chats: usize,
    pub runs: usize,
    pub manifest_files: usize,
    pub manifest_bytes: u64,
    pub includes_contents: bool,
    pub content_files: usize,
    pub content_bytes: u64,
    /// Files whose contents were requested but omitted by a
    /// cap, each with its reason (`path: reason`).
    pub content_omitted: Vec<String>,
    /// ADR-042-denied paths, named here (local report only)
    /// and never inside the bundle. Directories are pruned
    /// whole and listed once with a trailing `/`.
    pub denied_paths: Vec<String>,
    /// Directories excluded by rule (`.ai/`, `target/`,
    /// `node_modules/`), listed once each, pruned whole.
    pub excluded_dirs: Vec<String>,
    /// The bundle destination itself, when a previous bundle
    /// at that path was kept out of its own manifest
    /// (ADR-400); `None` when the destination held no
    /// workspace file to exclude.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub excluded_destination: Option<String>,
    pub skipped_symlinks: usize,
    pub skipped_non_utf8_paths: usize,
    pub bundle_bytes: usize,
    pub bundle_checksum: String,
    /// ADR-611: always `none` in schema v1; stated so no
    /// consumer can read a stronger claim into the report.
    #[serde(default = "default_encryption")]
    pub encryption: String,
    #[serde(default = "default_plaintext_warning")]
    pub plaintext_warning: String,
    /// Chat/run payloads carrying a high-confidence secret
    /// shape, named by section and id, never by value.
    #[serde(default)]
    pub secret_shaped_warnings: Vec<String>,
}

/// What `inspect` verified about a bundle without importing.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct InspectReport {
    pub schema_version: u64,
    pub exported_at_ms: u64,
    pub origin: String,
    pub includes_contents: bool,
    pub chats: usize,
    pub runs: usize,
    pub manifest_files: usize,
    pub manifest_bytes: u64,
    pub content_files: usize,
    pub content_bytes: u64,
    pub entry_count: usize,
    pub bundle_checksum: String,
    /// Every entry checksum and the trailer checksum matched.
    /// Unkeyed checksums detect corruption, not an editor
    /// who reseals them; see `plaintext_warning`.
    pub checksums_verified: bool,
    #[serde(default = "default_encryption")]
    pub encryption: String,
    #[serde(default = "default_plaintext_warning")]
    pub plaintext_warning: String,
    #[serde(default)]
    pub secret_shaped_warnings: Vec<String>,
}

/// One stated merge conflict: the local side won, nothing
/// was overwritten, and the user can resolve it by hand.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SyncConflict {
    /// `chat`, `run`, or `workspace_file`.
    pub section: String,
    pub id: String,
    pub detail: String,
}

/// What one import changed, kept, and refused to overwrite.
/// `changed == false` is the idempotent re-import statement:
/// importing the same bundle again changed nothing.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ImportReport {
    pub schema_version: u64,
    pub origin: String,
    pub chats_added: usize,
    pub chats_merged: usize,
    pub messages_appended: usize,
    pub chats_unchanged: usize,
    pub runs_added: usize,
    pub runs_unchanged: usize,
    pub manifest_files: usize,
    pub manifest_matching: usize,
    pub manifest_missing: usize,
    pub manifest_differing: usize,
    pub contents_written: usize,
    pub contents_unchanged: usize,
    pub conflicts: Vec<SyncConflict>,
    pub notes: Vec<String>,
    pub changed: bool,
    #[serde(default = "default_encryption")]
    pub encryption: String,
    #[serde(default = "default_plaintext_warning")]
    pub plaintext_warning: String,
    #[serde(default)]
    pub secret_shaped_warnings: Vec<String>,
}

/// Export switches. Contents are opt-in; the timestamp is
/// injectable so round-trip tests can demand byte stability.
#[derive(Debug, Clone, Default)]
pub struct ExportOptions {
    pub include_contents: bool,
    pub exported_at_ms: Option<u64>,
    /// Where the caller will write the bundle. A previous
    /// bundle at that path inside the workspace is kept out
    /// of the manifest (ADR-400): the destination is the
    /// one file the export itself is about to replace, so
    /// listing or embedding it states a file the bundle
    /// never carries as stated.
    pub exclude_path: Option<PathBuf>,
}

/// Import switches. Writing workspace files needs this
/// explicit flag on top of a contents-carrying bundle.
#[derive(Debug, Clone, Default)]
pub struct ImportOptions {
    pub apply_contents: bool,
}

// ---------------------------------------------------------------------------
// Export
// ---------------------------------------------------------------------------

struct ManifestWalk {
    files: Vec<(String, PathBuf)>,
    denied_paths: Vec<String>,
    excluded_dirs: Vec<String>,
    skipped_symlinks: usize,
    skipped_non_utf8_paths: usize,
    visited: usize,
}

/// Recursive manifest walk. Deterministic (entries sorted by
/// name at every level), symlink-free (links are counted,
/// never followed), denylist-pruned before any denied path
/// is read. `.ai/` is excluded at the root only — chats and
/// runs travel as their own sections, and the rest of `.ai/`
/// is workspace-local state in v1; `target/` and
/// `node_modules/` are excluded at any depth as build output.
fn walk_manifest(root: &Path, rel_dir: &Path, walk: &mut ManifestWalk) -> Result<(), SyncError> {
    let dir = root.join(rel_dir);
    let mut entries: Vec<std::fs::DirEntry> = std::fs::read_dir(&dir)
        .map_err(|e| io_error(&format!("cannot list {}", dir.display()), &e))?
        .collect::<Result<_, _>>()
        .map_err(|e| io_error(&format!("cannot list {}", dir.display()), &e))?;
    entries.sort_by_key(|entry| entry.file_name());
    for entry in entries {
        walk.visited += 1;
        if walk.visited > MAX_WALK_ENTRIES {
            return Err(SyncError::new(
                "workspace_too_large",
                format!(
                    "workspace walk exceeded {MAX_WALK_ENTRIES} entries; \
                     refusing a silently truncated manifest"
                ),
            ));
        }
        let name = entry.file_name();
        let Some(name_text) = name.to_str() else {
            walk.skipped_non_utf8_paths += 1;
            continue;
        };
        let rel = rel_dir.join(name_text);
        let rel_text = crate::display_rel_path(&rel);
        let file_type = entry
            .file_type()
            .map_err(|e| io_error(&format!("cannot stat {}", rel_text), &e))?;
        if file_type.is_symlink() {
            walk.skipped_symlinks += 1;
            continue;
        }
        if file_type.is_dir() {
            let excluded = name_text == "target"
                || name_text == "node_modules"
                || (rel_dir.as_os_str().is_empty() && name_text == ".ai");
            if excluded {
                walk.excluded_dirs.push(format!("{rel_text}/"));
                continue;
            }
            if crate::is_secret_path(&rel) {
                walk.denied_paths.push(format!("{rel_text}/"));
                continue;
            }
            walk_manifest(root, &rel, walk)?;
        } else if file_type.is_file() {
            if crate::is_secret_path(&rel) {
                walk.denied_paths.push(rel_text);
                continue;
            }
            if walk.files.len() >= MAX_MANIFEST_FILES {
                return Err(SyncError::new(
                    "workspace_too_large",
                    format!(
                        "workspace manifest exceeded {MAX_MANIFEST_FILES} files; \
                         refusing a silently truncated manifest"
                    ),
                ));
            }
            walk.files.push((rel_text, entry.path()));
        }
        // Sockets/FIFOs/devices are not workspace files; they
        // are neither listed nor counted as skipped content.
    }
    Ok(())
}

fn chat_payload(conversation: &Conversation) -> Result<Value, SyncError> {
    let messages = serde_json::to_value(&conversation.messages)
        .map_err(|e| SyncError::new("io", format!("cannot serialize chat messages: {e}")))?;
    let mut payload = Map::new();
    payload.insert("id".into(), Value::String(conversation.id.clone()));
    payload.insert("title".into(), Value::String(conversation.title.clone()));
    payload.insert("created_ms".into(), Value::from(conversation.created_ms));
    if let Some(workspace_id) = &conversation.workspace_id {
        payload.insert("workspace_id".into(), Value::String(workspace_id.clone()));
    }
    payload.insert("messages".into(), messages);
    Ok(Value::Object(payload))
}

fn run_payload(record: &RunRecord) -> Result<Value, SyncError> {
    let mut payload = serde_json::to_value(record)
        .map_err(|e| SyncError::new("io", format!("cannot serialize run record: {e}")))?;
    if let Value::Object(map) = &mut payload {
        // The owner process belongs to the exporting device;
        // an imported record must never be judged against it.
        map.remove("owner_pid");
        map.remove("owner_started_at_ms");
    }
    Ok(payload)
}

/// Build one bundle for the workspace at `root`. Returns the
/// bundle text and the export report; writing the file (and
/// refusing to overwrite one) is the caller's surface call.
/// A corrupt chat or run record aborts the export naming the
/// file — an incomplete bundle is never produced silently.
pub fn export_bundle(
    root: &Path,
    options: &ExportOptions,
) -> Result<(String, ExportReport), SyncError> {
    let exported_at_ms = options.exported_at_ms.unwrap_or_else(now_ms);
    let origin = root
        .file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .filter(|name| !name.is_empty())
        .unwrap_or_else(|| "workspace".to_string());

    // Chats, sorted by id for a deterministic bundle.
    let chat_list = list_conversations(root);
    if let Some(first) = chat_list.errors.first() {
        return Err(SyncError::new(
            "corrupt_workspace",
            format!(
                "{} unreadable or misplaced conversation file(s) under {}; first: {first}. \
                 Fix or remove it before exporting — an incomplete bundle \
                 is never produced silently",
                chat_list.errors.len(),
                chats_dir(root).display()
            ),
        ));
    }
    let mut conversations = chat_list.conversations;
    conversations.sort_by(|a, b| a.id.cmp(&b.id));

    // ADR-395: a registry that cannot be listed exports
    // zero runs only by hiding them; refuse like a corrupt
    // record, naming the shape, before any bundle exists.
    if let Some(error) = run_registry_error(root) {
        return Err(SyncError::new(
            "corrupt_workspace",
            format!(
                "run registry cannot be exported: {error}. \
                 Fix or remove it before exporting"
            ),
        ));
    }
    // ADR-411/413: a stated record or sidecar file that
    // cannot bind where it sits exports zero of itself only
    // by hiding it;
    // refuse like a misplaced conversation, naming the
    // stated path, before any bundle exists.
    let misplaced = misplaced_run_registry_files(root);
    if let Some(first) = misplaced.first() {
        return Err(SyncError::new(
            "corrupt_workspace",
            format!(
                "{} misplaced run registry file(s) under {}; first: `{first}` \
                 cannot bind: run state lives directly in .ai/agent_runs/ as \
                 `<id>.json`, `<id>.events.jsonl`, `<id>.session.jsonl`, and \
                 `<id>.cancel`. Fix or remove it before exporting - an \
                 incomplete \
                 bundle is never produced silently",
                misplaced.len(),
                runs_dir(root).display()
            ),
        ));
    }
    // Run records (metadata only), sorted by id.
    let mut records: Vec<RunRecord> = Vec::new();
    for run_id in list_run_ids(root) {
        let record = load_record(root, &run_id).map_err(|e| {
            SyncError::new(
                "corrupt_workspace",
                format!(
                    "run record {run_id} cannot be exported: {}. \
                     Fix or remove it before exporting",
                    e.message
                ),
            )
        })?;
        if record.run_id != run_id {
            return Err(SyncError::new(
                "corrupt_workspace",
                format!(
                    "run record file {run_id}.json carries run_id {}; \
                     refusing to export a mismatched record",
                    record.run_id
                ),
            ));
        }
        records.push(record);
    }

    // Workspace manifest (+ opt-in contents).
    let mut walk = ManifestWalk {
        files: Vec::new(),
        denied_paths: Vec::new(),
        excluded_dirs: Vec::new(),
        skipped_symlinks: 0,
        skipped_non_utf8_paths: 0,
        visited: 0,
    };
    walk_manifest(root, Path::new(""), &mut walk)?;
    // ADR-400: the destination never carries itself. A
    // re-export over a previous bundle inside the workspace
    // listed that bundle in its own manifest and, with
    // contents, embedded it whole, growing every round and
    // stating a size and hash the write then replaced. The
    // comparison is canonical, so a symlink destination
    // excludes the workspace file it resolves to.
    let mut excluded_destination: Option<String> = None;
    if let Some(destination) = &options.exclude_path {
        if let Ok(canonical_destination) = destination.canonicalize() {
            walk.files.retain(|(rel_text, path)| {
                let is_destination = path
                    .canonicalize()
                    .is_ok_and(|canonical| canonical == canonical_destination);
                if is_destination {
                    excluded_destination = Some(rel_text.clone());
                }
                !is_destination
            });
        }
    }
    walk.files.sort_by(|a, b| a.0.cmp(&b.0));
    walk.denied_paths.sort();
    walk.excluded_dirs.sort();

    let mut manifest_entries: Vec<Value> = Vec::new();
    let mut manifest_bytes = 0u64;
    let mut content_files = 0usize;
    let mut content_bytes = 0u64;
    let mut content_omitted: Vec<String> = Vec::new();
    for (rel_text, path) in &walk.files {
        let (size, digest) = sha256_file(path)?;
        manifest_bytes += size;
        let mut payload = Map::new();
        payload.insert("path".into(), Value::String(rel_text.clone()));
        payload.insert("size".into(), Value::from(size));
        payload.insert("sha256".into(), Value::String(digest));
        if options.include_contents {
            if size > MAX_CONTENT_FILE_BYTES {
                let reason = format!(
                    "file is {size} bytes, over the {MAX_CONTENT_FILE_BYTES}-byte \
                     per-file contents cap"
                );
                content_omitted.push(format!("{rel_text}: {reason}"));
                payload.insert("content_omitted".into(), Value::String(reason));
            } else {
                let bytes = va_core::router::read_bounded_bytes(path, MAX_CONTENT_FILE_BYTES)
                    .map_err(|e| SyncError::new("io", format!("cannot read {rel_text}: {e}")))?;
                if bytes.len() as u64 != size || sha256_hex(&bytes) != payload["sha256"] {
                    return Err(SyncError::new(
                        "corrupt_workspace",
                        format!(
                            "{rel_text} changed while exporting; \
                             re-run the export on a quiet workspace"
                        ),
                    ));
                }
                // ADR-611: the denylist judges names; a
                // secret inside an innocently named file
                // (or a hardlink alias of a denied file)
                // used to travel base64-encoded in a
                // plaintext bundle. Secret-shaped contents
                // are omitted, stated, and never embedded;
                // the manifest entry (path/size/hash) stays.
                let kinds = secret_shaped_kinds(&bytes);
                if !kinds.is_empty() {
                    let reason = format!(
                        "contents carry secret-shaped material ({}); omitted so the secret does not travel in a plaintext bundle - remove it, or rename the file to a secret-denied path",
                        kinds.join(", ")
                    );
                    content_omitted.push(format!("{rel_text}: {reason}"));
                    payload.insert("content_omitted".into(), Value::String(reason));
                } else if content_bytes + size > MAX_CONTENT_TOTAL_BYTES {
                    let reason = format!(
                        "contents total would exceed the {MAX_CONTENT_TOTAL_BYTES}-byte cap"
                    );
                    content_omitted.push(format!("{rel_text}: {reason}"));
                    payload.insert("content_omitted".into(), Value::String(reason));
                } else {
                    content_files += 1;
                    content_bytes += size;
                    payload.insert(
                        "content_base64".into(),
                        Value::String(base64_encode(&bytes)),
                    );
                }
            }
        }
        manifest_entries.push(Value::Object(payload));
    }

    // Assemble lines: header, chats, runs, manifest, trailer.
    let header = serde_json::json!({
        "type": "sync_bundle_header",
        "format": SYNC_BUNDLE_FORMAT,
        "schema_version": SYNC_SCHEMA_VERSION,
        "exported_at_ms": exported_at_ms,
        "origin": origin,
        "includes_contents": options.include_contents,
        "counts": {
            "chats": conversations.len(),
            "runs": records.len(),
            "manifest_files": manifest_entries.len(),
        },
    });
    let mut secret_shaped_warnings: Vec<String> = Vec::new();
    let mut lines: Vec<String> = vec![canonical_json(&header)];
    for conversation in &conversations {
        let payload = chat_payload(conversation)?;
        let kinds = secret_shaped_kinds(canonical_json(&payload).as_bytes());
        if !kinds.is_empty() {
            secret_shaped_warnings.push(secret_shaped_warning("chat", &conversation.id, &kinds));
        }
        lines.push(canonical_json(&serde_json::json!({
            "type": "chat",
            "id": conversation.id,
            "checksum": entry_checksum(&payload),
            "payload": payload,
        })));
    }
    for record in &records {
        let payload = run_payload(record)?;
        let kinds = secret_shaped_kinds(canonical_json(&payload).as_bytes());
        if !kinds.is_empty() {
            secret_shaped_warnings.push(secret_shaped_warning("run", &record.run_id, &kinds));
        }
        lines.push(canonical_json(&serde_json::json!({
            "type": "run",
            "id": record.run_id,
            "checksum": entry_checksum(&payload),
            "payload": payload,
        })));
    }
    for payload in &manifest_entries {
        lines.push(canonical_json(&serde_json::json!({
            "type": "manifest_file",
            "id": payload["path"],
            "checksum": entry_checksum(payload),
            "payload": payload,
        })));
    }
    let entry_count = lines.len() - 1;
    let mut body = String::new();
    for line in &lines {
        body.push_str(line);
        body.push('\n');
    }
    let bundle_checksum = format!("sha256:{}", sha256_hex(body.as_bytes()));
    let trailer = serde_json::json!({
        "type": "sync_bundle_trailer",
        "entry_count": entry_count,
        "bundle_checksum": bundle_checksum,
    });
    body.push_str(&canonical_json(&trailer));
    body.push('\n');

    let report = ExportReport {
        schema_version: SYNC_SCHEMA_VERSION,
        exported_at_ms,
        origin,
        chats: conversations.len(),
        runs: records.len(),
        manifest_files: manifest_entries.len(),
        manifest_bytes,
        includes_contents: options.include_contents,
        content_files,
        content_bytes,
        content_omitted,
        denied_paths: walk.denied_paths,
        excluded_dirs: walk.excluded_dirs,
        excluded_destination,
        skipped_symlinks: walk.skipped_symlinks,
        skipped_non_utf8_paths: walk.skipped_non_utf8_paths,
        bundle_bytes: body.len(),
        bundle_checksum,
        encryption: default_encryption(),
        plaintext_warning: default_plaintext_warning(),
        secret_shaped_warnings,
    };
    Ok((body, report))
}

// ---------------------------------------------------------------------------
// Parse + verify (shared by inspect and import; nothing is
// written until the whole bundle verifies, fail-closed).
// ---------------------------------------------------------------------------

/// One verified manifest entry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BundleManifestFile {
    pub path: String,
    pub size: u64,
    pub sha256: String,
    pub content: Option<Vec<u8>>,
    pub content_omitted: Option<String>,
}

/// A bundle that passed every structural, checksum, and
/// semantic check. Import applies exactly this, nothing else.
#[derive(Debug, Clone)]
pub struct ParsedBundle {
    pub schema_version: u64,
    pub exported_at_ms: u64,
    pub origin: String,
    pub includes_contents: bool,
    pub chats: Vec<Conversation>,
    pub runs: Vec<RunRecord>,
    pub manifest: Vec<BundleManifestFile>,
    pub entry_count: usize,
    pub bundle_checksum: String,
    /// ADR-611: secret-shaped material the bundle carries,
    /// named by section and id, never by value.
    pub secret_shaped_warnings: Vec<String>,
}

fn corrupt(message: impl Into<String>) -> SyncError {
    SyncError::new("corrupt_bundle", message)
}

fn invalid(message: impl Into<String>) -> SyncError {
    SyncError::new("invalid_entry", message)
}

fn parse_line(line: &str, line_number: usize) -> Result<Value, SyncError> {
    if line.trim().is_empty() {
        return Err(corrupt(format!(
            "line {line_number} is empty; a sync bundle is one JSON object per line"
        )));
    }
    let value: Value = serde_json::from_str(line).map_err(|e| {
        corrupt(format!(
            "line {line_number} is not valid JSON ({e}); the bundle is corrupt or truncated"
        ))
    })?;
    // ADR-254: a repeated key last-wins parsed, so the first
    // copy of a header flag, entry id, chat/run field, or
    // manifest path/content was invisible to import while a
    // reader of the raw bundle saw it, and both checksums
    // still verified. An ambiguous line is corrupt, whole
    // bundle refused before any write.
    if crate::envelope::has_duplicate_keys(line) {
        return Err(corrupt(format!(
            "line {line_number} repeats a field (duplicate JSON key); \
             send each field once"
        )));
    }
    Ok(value)
}

fn field<'a>(value: &'a Value, key: &str, context: &str) -> Result<&'a Value, SyncError> {
    value
        .get(key)
        .ok_or_else(|| corrupt(format!("{context} is missing `{key}`")))
}

fn field_str<'a>(value: &'a Value, key: &str, context: &str) -> Result<&'a str, SyncError> {
    field(value, key, context)?
        .as_str()
        .ok_or_else(|| corrupt(format!("{context} field `{key}` is not a string")))
}

fn field_u64(value: &Value, key: &str, context: &str) -> Result<u64, SyncError> {
    field(value, key, context)?.as_u64().ok_or_else(|| {
        corrupt(format!(
            "{context} field `{key}` is not a non-negative integer"
        ))
    })
}

/// A bundle count as `usize`, checked: on a 32-bit build a
/// crafted count of 4294967297 truncated to 1 and could match a
/// one-entry bundle it never described. Out of range is corrupt,
/// exactly like a count that disagrees with the entries.
fn field_usize(value: &Value, key: &str, context: &str) -> Result<usize, SyncError> {
    let n = field_u64(value, key, context)?;
    usize::try_from(n).map_err(|_| {
        corrupt(format!(
            "{context} field `{key}` count {n} exceeds this build's addressable entries"
        ))
    })
}

/// The exact field sets a bundle line may state (ADR-399).
/// The header, counts, entry envelope, trailer, and manifest
/// payload are read field by field, so their key sets are
/// judged explicitly at the parse boundary, the way ADR-398
/// closed the chat payload. The run payload closes the same
/// way here and only here: a recorded run file stays lenient
/// toward fields from another build (ADR-085), but a schema
/// v1 bundle is versioned, so a field outside the v1 shape
/// is stated data no reader binds, not future history.
const BUNDLE_HEADER_FIELDS: [&str; 7] = [
    "type",
    "format",
    "schema_version",
    "exported_at_ms",
    "origin",
    "includes_contents",
    "counts",
];
const BUNDLE_COUNTS_FIELDS: [&str; 3] = ["chats", "runs", "manifest_files"];
const BUNDLE_ENTRY_FIELDS: [&str; 4] = ["type", "id", "checksum", "payload"];
const BUNDLE_TRAILER_FIELDS: [&str; 3] = ["type", "entry_count", "bundle_checksum"];
const MANIFEST_PAYLOAD_FIELDS: [&str; 5] = [
    "path",
    "size",
    "sha256",
    "content_base64",
    "content_omitted",
];
/// Every RunRecord field except the owner process pair,
/// which parse_run_payload already refuses by name.
const RUN_PAYLOAD_FIELDS: [&str; 39] = [
    "run_id",
    "task",
    "mode",
    "status",
    "created_at_ms",
    "started_at_ms",
    "finished_at_ms",
    "last_heartbeat_ms",
    "steps",
    "patches",
    "verifications",
    "judge_rejections",
    "cost_micros",
    "cost_state",
    "measured_cost_micros",
    "unknown_cost_calls",
    "cost_by_role",
    "duration_ms",
    "models_used",
    "fallback_models",
    "files_touched",
    "current_step",
    "current_action",
    "error",
    "error_kind",
    "stop_reason",
    "budget_kind",
    "failure_category",
    "estimated_cost_micros",
    "cost_estimate_basis",
    "checkpoints",
    "max_steps",
    "max_cost_micros",
    "run_timeout_ms",
    "max_depth",
    "offline_mock",
    "resumes",
    "usage_by_role",
    "gate_baseline",
];
const RUN_CHECKPOINT_FIELDS: [&str; 3] = ["step", "session_head", "at_ms"];
const RUN_USAGE_FIELDS: [&str; 6] = [
    "calls",
    "system_bytes",
    "user_bytes",
    "completion_bytes",
    "latency_ms_total",
    "latency_ms_max",
];

/// Refuse any stated field outside `allowed`, naming the
/// first unknown field in sorted order. A non-object value
/// is left to the field reads beside this check, which
/// refuse it with their own shape error.
fn refuse_unknown_bundle_fields(
    value: &Value,
    allowed: &[&str],
    context: &str,
) -> Result<(), SyncError> {
    let Some(object) = value.as_object() else {
        return Ok(());
    };
    let mut unknown: Vec<&str> = object
        .keys()
        .map(String::as_str)
        .filter(|key| !allowed.contains(key))
        .collect();
    unknown.sort_unstable();
    match unknown.first() {
        Some(field) => Err(corrupt(format!(
            "{context} carries unknown field `{field}`; refusing to drop stated sync data"
        ))),
        None => Ok(()),
    }
}

/// A manifest path is safe to state and (with contents +
/// explicit flag) to write: relative, forward-slash, no
/// empty/`.`/`..` component, never inside an excluded or
/// ADR-042-denied location. Anything else rejects the whole
/// bundle — a crafted bundle must not aim writes outside the
/// workspace or at secret files.
pub fn validate_manifest_path(path: &str) -> Result<(), SyncError> {
    let reject = |why: &str| invalid(format!("manifest path `{path}` is not importable: {why}"));
    if path.is_empty() {
        return Err(reject("empty path"));
    }
    if path.contains('\\') || path.contains('\0') {
        return Err(reject("backslashes and NUL are not allowed; paths use `/`"));
    }
    if path.starts_with('/') || path.chars().nth(1) == Some(':') {
        return Err(reject("absolute paths are not allowed"));
    }
    let components: Vec<&str> = path.split('/').collect();
    for component in &components {
        if component.is_empty() || *component == "." || *component == ".." {
            return Err(reject("empty, `.`, and `..` components are not allowed"));
        }
        // ADR-237: match the name the filesystem will resolve,
        // not the literal spelling. Windows strips a trailing
        // dot/space per component (`.netrc.` and `key.pem `
        // write the secret names the denylist just cleared),
        // treats `:` as an alternate-data-stream separator,
        // reserves device stems (`CON`, `aux.txt`, `com1.log`)
        // at any depth, and forbids `<>"|?*` plus controls;
        // each shape either aimed a contents write at a
        // protected name or failed mid-import, after chats and
        // runs were already written. Refused on every platform
        // so a bundle means the same thing everywhere (the
        // ADR-182 case-collision rule). A component past 255
        // bytes is unwritable on ext4/NTFS/APFS alike.
        if component.len() > 255 {
            return Err(reject(
                "a path component is over the 255-byte filesystem limit",
            ));
        }
        if component.ends_with(['.', ' ']) {
            return Err(reject(
                "components ending in a dot or space alias another name on Windows",
            ));
        }
        if component
            .chars()
            .any(|c| c.is_control() || matches!(c, '<' | '>' | ':' | '"' | '|' | '?' | '*'))
        {
            return Err(reject(
                "components may not carry `:` (alternate data streams), \
                 `< \" | ? *`, or control characters",
            ));
        }
        let stem = component.split('.').next().unwrap_or("");
        if ["con", "prn", "aux", "nul"]
            .iter()
            .any(|reserved| stem.eq_ignore_ascii_case(reserved))
            || (stem.len() == 4
                && stem.is_ascii()
                && (stem[..3].eq_ignore_ascii_case("com") || stem[..3].eq_ignore_ascii_case("lpt"))
                && matches!(stem.as_bytes()[3], b'1'..=b'9'))
        {
            return Err(reject(
                "reserved Windows device names (`CON`, `AUX`, `COM1`, ...) \
                 are never synced as workspace files",
            ));
        }
    }
    // Case-insensitive filesystems (Windows, macOS default)
    // resolve `.AI/` into the workspace state directory the
    // literal-spelling check was meant to exclude.
    if [".ai", "target", "node_modules"]
        .iter()
        .any(|excluded| components[0].eq_ignore_ascii_case(excluded))
    {
        return Err(reject(
            "the top-level `.ai/`, `target/`, and `node_modules/` \
             directories are never synced as workspace files",
        ));
    }
    if components.iter().any(|component| {
        component.eq_ignore_ascii_case("target") || component.eq_ignore_ascii_case("node_modules")
    }) {
        return Err(reject(
            "`target/` and `node_modules/` are build output and never synced",
        ));
    }
    if crate::is_secret_path(Path::new(path)) {
        return Err(reject(
            "the path matches the ADR-042 secret denylist and is never synced",
        ));
    }
    Ok(())
}

fn parse_chat_payload(id: &str, payload: &Value) -> Result<Conversation, SyncError> {
    if !valid_conversation_id(id) {
        return Err(invalid(format!(
            "chat id `{id}` is not a valid conversation id"
        )));
    }
    let context = format!("chat {id}");
    // ADR-398: the payload shape is closed like the store
    // lines it lands in; a stated field no reader binds
    // refuses at parse instead of being dropped on import.
    refuse_unknown_chat_fields(payload, &CHAT_PAYLOAD_FIELDS, &format!("{context} payload"))
        .map_err(invalid)?;
    if field_str(payload, "id", &context)? != id {
        return Err(invalid(format!(
            "{context} payload id does not match its entry id"
        )));
    }
    let title = field_str(payload, "title", &context)?.to_string();
    let created_ms = field_u64(payload, "created_ms", &context)?;
    let workspace_id = match payload.get("workspace_id") {
        None | Some(Value::Null) => None,
        Some(Value::String(text)) => Some(text.clone()),
        Some(_) => {
            return Err(invalid(format!(
                "{context} field `workspace_id` is not a string"
            )))
        }
    };
    let messages_value = field(payload, "messages", &context)?;
    if let Some(items) = messages_value.as_array() {
        for (index, item) in items.iter().enumerate() {
            refuse_unknown_chat_message_fields(
                item,
                false,
                &format!("{context} message {}", index + 1),
            )
            .map_err(invalid)?;
        }
    }
    let messages: Vec<ChatMessage> = serde_json::from_value(messages_value.clone())
        .map_err(|e| invalid(format!("{context} messages do not parse: {e}")))?;
    let conversation = Conversation {
        id: id.to_string(),
        title,
        created_ms,
        workspace_id,
        messages,
    };
    // Same shape bounds as the on-disk store (ADR-210), checked
    // at parse time so a crafted bundle fails before any write
    // instead of mid-import at create/append.
    validate_conversation_shape(&conversation).map_err(|e| invalid(format!("{context}: {e}")))?;
    // ADR-364: the whole thread must fit the conversation
    // cap as serialized, not only message by message, or
    // import created the header and failed at the append
    // after earlier chats had landed.
    validate_conversation_fits_cap(&conversation)
        .map_err(|e| invalid(format!("{context}: {e}")))?;
    Ok(conversation)
}

fn parse_run_payload(id: &str, payload: &Value) -> Result<RunRecord, SyncError> {
    let context = format!("run {id}");
    if payload.get("owner_pid").is_some() || payload.get("owner_started_at_ms").is_some() {
        return Err(invalid(format!(
            "{context} carries owner process fields; schema v1 strips them on export"
        )));
    }
    refuse_unknown_bundle_fields(payload, &RUN_PAYLOAD_FIELDS, &format!("{context} payload"))
        .map_err(|e| invalid(e.message))?;
    if let Some(checkpoints) = payload.get("checkpoints").and_then(Value::as_array) {
        for (index, checkpoint) in checkpoints.iter().enumerate() {
            refuse_unknown_bundle_fields(
                checkpoint,
                &RUN_CHECKPOINT_FIELDS,
                &format!("{context} checkpoint {}", index + 1),
            )
            .map_err(|e| invalid(e.message))?;
        }
    }
    if let Some(usage) = payload.get("usage_by_role").and_then(Value::as_object) {
        for (role, entry) in usage {
            refuse_unknown_bundle_fields(
                entry,
                &RUN_USAGE_FIELDS,
                &format!("{context} usage for role {role}"),
            )
            .map_err(|e| invalid(e.message))?;
        }
    }
    let record: RunRecord = serde_json::from_value(payload.clone())
        .map_err(|e| invalid(format!("{context} record does not parse: {e}")))?;
    if record.run_id != id {
        return Err(invalid(format!(
            "{context} payload run_id {} does not match its entry id",
            record.run_id
        )));
    }
    // A run id becomes a file name on import; hold it to the
    // same allowlist shape as conversation ids.
    if !valid_conversation_id(&record.run_id) {
        return Err(invalid(format!(
            "run id `{}` is not a safe file name",
            record.run_id
        )));
    }
    // Same shape bounds as the on-disk store (ADR-211), at
    // parse time so a crafted bundle fails before any write.
    validate_record_shape(&record).map_err(|e| invalid(format!("{context}: {e}")))?;
    Ok(record)
}

fn parse_manifest_payload(
    id: &str,
    payload: &Value,
    includes_contents: bool,
    content_total: &mut u64,
) -> Result<BundleManifestFile, SyncError> {
    let context = format!("manifest file {id}");
    refuse_unknown_bundle_fields(
        payload,
        &MANIFEST_PAYLOAD_FIELDS,
        &format!("{context} payload"),
    )
    .map_err(|e| invalid(e.message))?;
    let path = field_str(payload, "path", &context)?.to_string();
    if path != id {
        return Err(invalid(format!(
            "{context} payload path does not match its entry id"
        )));
    }
    validate_manifest_path(&path)?;
    let size = field_u64(payload, "size", &context)?;
    let digest = field_str(payload, "sha256", &context)?.to_string();
    if digest.len() != 64
        || !digest
            .chars()
            .all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase())
    {
        return Err(invalid(format!(
            "{context} sha256 is not 64 lowercase hex characters"
        )));
    }
    let content = match payload.get("content_base64") {
        None => None,
        Some(Value::String(text)) => {
            if !includes_contents {
                return Err(invalid(format!(
                    "{context} carries contents but the header says \
                     includes_contents is false"
                )));
            }
            // Mirror the export caps on the way in (ADR-182):
            // a crafted bundle must not make import decode or
            // write more than an honest export could carry.
            // Checked before decoding so the allocation itself
            // is bounded, not just the verdict after it.
            if size > MAX_CONTENT_FILE_BYTES {
                return Err(invalid(format!(
                    "{context} content is {size} bytes, over the \
                     {MAX_CONTENT_FILE_BYTES}-byte per-file contents cap"
                )));
            }
            if text.len() as u64 > MAX_CONTENT_FILE_BYTES.div_ceil(3) * 4 {
                return Err(invalid(format!(
                    "{context} content_base64 is longer than the \
                     {MAX_CONTENT_FILE_BYTES}-byte per-file contents cap allows"
                )));
            }
            *content_total = content_total
                .checked_add(size)
                .ok_or_else(|| invalid(format!("{context} contents total overflows")))?;
            if *content_total > MAX_CONTENT_TOTAL_BYTES {
                return Err(invalid(format!(
                    "bundle contents exceed the {MAX_CONTENT_TOTAL_BYTES}-byte \
                     total contents cap at {context}"
                )));
            }
            let bytes =
                base64_decode(text).map_err(|e| invalid(format!("{context}: {}", e.message)))?;
            if bytes.len() as u64 != size {
                return Err(invalid(format!(
                    "{context} content is {} bytes, manifest size is {size}",
                    bytes.len()
                )));
            }
            if sha256_hex(&bytes) != digest {
                return Err(SyncError::new(
                    "checksum_mismatch",
                    format!("{context} content does not match its manifest sha256"),
                ));
            }
            Some(bytes)
        }
        Some(_) => {
            return Err(invalid(format!(
                "{context} field `content_base64` is not a string"
            )))
        }
    };
    let content_omitted = match payload.get("content_omitted") {
        None => None,
        Some(Value::String(text)) => Some(text.clone()),
        Some(_) => {
            return Err(invalid(format!(
                "{context} field `content_omitted` is not a string"
            )))
        }
    };
    if content.is_some() && content_omitted.is_some() {
        return Err(invalid(format!(
            "{context} carries both content and a content-omitted reason"
        )));
    }
    // ADR-297: the content state must match the header the
    // way an honest export writes it. Contents claimed with
    // neither content nor an omission reason imported
    // nothing for the file while inspect still claimed
    // contents; an omission reason under a manifest-only
    // header, or an empty reason, stated an omission that
    // never happened.
    if let Some(reason) = &content_omitted {
        if !includes_contents {
            return Err(invalid(format!(
                "{context} carries a content-omitted reason but the header says \
                 includes_contents is false"
            )));
        }
        if reason.trim().is_empty() {
            return Err(invalid(format!(
                "{context} content-omitted reason is empty; state why the \
                 content was omitted"
            )));
        }
    }
    if includes_contents && content.is_none() && content_omitted.is_none() {
        return Err(invalid(format!(
            "{context} carries neither content nor a content-omitted reason \
             but the header says includes_contents is true"
        )));
    }
    Ok(BundleManifestFile {
        path,
        size,
        sha256: digest,
        content,
        content_omitted,
    })
}

/// Parse and fully verify one bundle: header, schema
/// version, every entry checksum, the trailer count and
/// bundle checksum, header counts, and every payload's
/// semantics. Any failure is a structured error and nothing
/// has been written anywhere.
pub fn parse_bundle(text: &str) -> Result<ParsedBundle, SyncError> {
    if text.len() as u64 > MAX_BUNDLE_BYTES {
        return Err(corrupt(format!(
            "bundle is {} bytes, over the {MAX_BUNDLE_BYTES}-byte bundle cap; refusing to parse it",
            text.len()
        )));
    }
    let lines: Vec<&str> = text.lines().collect();
    if lines.len() < 2 {
        return Err(corrupt(
            "bundle has fewer than 2 lines; expected a header, entries, and a trailer \
             (the file is empty or truncated)",
        ));
    }
    let header = parse_line(lines[0], 1)?;
    refuse_unknown_bundle_fields(&header, &BUNDLE_HEADER_FIELDS, "bundle header")?;
    if field_str(&header, "type", "bundle header")? != "sync_bundle_header" {
        return Err(corrupt(
            "line 1 is not a sync_bundle_header; this is not a sync bundle",
        ));
    }
    if field_str(&header, "format", "bundle header")? != SYNC_BUNDLE_FORMAT {
        return Err(corrupt(format!(
            "bundle format is not `{SYNC_BUNDLE_FORMAT}`"
        )));
    }
    let schema_version = field_u64(&header, "schema_version", "bundle header")?;
    if schema_version != SYNC_SCHEMA_VERSION {
        return Err(SyncError::new(
            "unsupported_schema",
            format!(
                "bundle schema_version is {schema_version}; this build reads \
                 version {SYNC_SCHEMA_VERSION} only — upgrade Vibe Assembly \
                 or re-export from a compatible version"
            ),
        ));
    }
    let exported_at_ms = field_u64(&header, "exported_at_ms", "bundle header")?;
    let origin = field_str(&header, "origin", "bundle header")?.to_string();
    let includes_contents = field(&header, "includes_contents", "bundle header")?
        .as_bool()
        .ok_or_else(|| corrupt("bundle header field `includes_contents` is not a boolean"))?;
    let counts = field(&header, "counts", "bundle header")?.clone();
    refuse_unknown_bundle_fields(&counts, &BUNDLE_COUNTS_FIELDS, "bundle header counts")?;
    let expected_chats = field_usize(&counts, "chats", "bundle header counts")?;
    if expected_chats > CONVERSATION_MAX_FILES {
        return Err(invalid(format!(
            "bundle header counts {expected_chats} chats, over the {CONVERSATION_MAX_FILES}-conversation cap an honest export enforces"
        )));
    }
    let expected_runs = field_usize(&counts, "runs", "bundle header counts")?;
    if expected_runs > RUN_REGISTRY_MAX_ENTRIES_SCANNED {
        return Err(invalid(format!(
            "bundle header counts {expected_runs} runs, over the {RUN_REGISTRY_MAX_ENTRIES_SCANNED}-run cap an honest export enforces"
        )));
    }
    let expected_manifest_raw = field_u64(&counts, "manifest_files", "bundle header counts")?;
    if expected_manifest_raw > MAX_MANIFEST_FILES as u64 {
        return Err(invalid(format!(
            "bundle header counts {expected_manifest_raw} manifest files, over the \
             {MAX_MANIFEST_FILES}-file manifest cap an honest export enforces"
        )));
    }
    let expected_manifest = usize::try_from(expected_manifest_raw).map_err(|_| {
        corrupt(format!(
            "bundle header counts {expected_manifest_raw} manifest files, beyond this build's addressable entries"
        ))
    })?;

    // Trailer last; everything before it is checksummed.
    let trailer = parse_line(lines[lines.len() - 1], lines.len())?;
    refuse_unknown_bundle_fields(&trailer, &BUNDLE_TRAILER_FIELDS, "bundle trailer")?;
    if trailer.get("type").and_then(Value::as_str) != Some("sync_bundle_trailer") {
        return Err(corrupt(
            "last line is not a sync_bundle_trailer; the bundle is truncated",
        ));
    }
    let entry_count = field_usize(&trailer, "entry_count", "bundle trailer")?;
    let bundle_checksum = field_str(&trailer, "bundle_checksum", "bundle trailer")?.to_string();
    let entry_lines = &lines[1..lines.len() - 1];
    if entry_count != entry_lines.len() {
        return Err(corrupt(format!(
            "trailer entry_count is {entry_count} but the bundle carries {} entry lines",
            entry_lines.len()
        )));
    }
    let mut body = String::new();
    for line in &lines[..lines.len() - 1] {
        body.push_str(line);
        body.push('\n');
    }
    let actual_checksum = format!("sha256:{}", sha256_hex(body.as_bytes()));
    if actual_checksum != bundle_checksum {
        return Err(SyncError::new(
            "checksum_mismatch",
            "bundle checksum mismatch: the bundle was edited or corrupted \
             after export; refusing to import any of it",
        ));
    }

    let mut chats: Vec<Conversation> = Vec::new();
    let mut runs: Vec<RunRecord> = Vec::new();
    let mut manifest: Vec<BundleManifestFile> = Vec::new();
    let mut content_total: u64 = 0;
    let mut secret_shaped_warnings: Vec<String> = Vec::new();
    let mut seen: BTreeMap<(String, String), usize> = BTreeMap::new();
    for (index, line) in entry_lines.iter().enumerate() {
        let line_number = index + 2;
        let entry = parse_line(line, line_number)?;
        let context = format!("bundle line {line_number}");
        refuse_unknown_bundle_fields(&entry, &BUNDLE_ENTRY_FIELDS, &context)?;
        let kind = field_str(&entry, "type", &context)?.to_string();
        let id = field_str(&entry, "id", &context)?.to_string();
        let checksum = field_str(&entry, "checksum", &context)?.to_string();
        let payload = field(&entry, "payload", &context)?.clone();
        if !payload.is_object() {
            return Err(corrupt(format!("{context} payload is not an object")));
        }
        if entry_checksum(&payload) != checksum {
            return Err(SyncError::new(
                "checksum_mismatch",
                format!(
                    "{context} ({kind} {id}) checksum mismatch; \
                     refusing to import any of the bundle"
                ),
            ));
        }
        if seen
            .insert((kind.clone(), id.clone()), line_number)
            .is_some()
        {
            return Err(corrupt(format!(
                "{context} duplicates {kind} {id}; a bundle carries each id once"
            )));
        }
        // ADR-611: name secret-shaped material the bundle
        // carries on the receiving side too. Chat/run
        // payloads are scanned as stated; manifest contents
        // are scanned after decoding below via the parsed
        // entry, so base64 cannot hide the shape.
        if kind == "chat" || kind == "run" {
            let kinds = secret_shaped_kinds(canonical_json(&payload).as_bytes());
            if !kinds.is_empty() {
                secret_shaped_warnings.push(secret_shaped_warning(&kind, &id, &kinds));
            }
        }
        match kind.as_str() {
            "chat" => chats.push(parse_chat_payload(&id, &payload)?),
            "run" => runs.push(parse_run_payload(&id, &payload)?),
            "manifest_file" => {
                let file =
                    parse_manifest_payload(&id, &payload, includes_contents, &mut content_total)?;
                if let Some(content) = &file.content {
                    let kinds = secret_shaped_kinds(content);
                    if !kinds.is_empty() {
                        secret_shaped_warnings.push(secret_shaped_warning(
                            "manifest file",
                            &file.path,
                            &kinds,
                        ));
                    }
                }
                manifest.push(file);
            }
            other => {
                return Err(corrupt(format!(
                    "{context} has unknown entry type `{other}`"
                )))
            }
        }
    }
    if chats.len() != expected_chats
        || runs.len() != expected_runs
        || manifest.len() != expected_manifest
    {
        return Err(corrupt(format!(
            "header counts ({} chats, {} runs, {} manifest files) do not match \
             the entries carried ({} chats, {} runs, {} manifest files)",
            expected_chats,
            expected_runs,
            expected_manifest,
            chats.len(),
            runs.len(),
            manifest.len()
        )));
    }
    // Manifest paths must be jointly writable (ADR-182): an
    // exact-duplicate check cannot see `a` beside `a/b` (the
    // second write needs `a` to be a directory) or paths that
    // differ only by case (one file on Windows/macOS default
    // filesystems). Either shape used to fail mid-import,
    // after chats and runs were already written; reject the
    // whole bundle here, before any write. The size total is
    // checked too: two crafted u64::MAX sizes overflowed the
    // inspect report's sum.
    {
        let mut folded: BTreeMap<String, &str> = BTreeMap::new();
        let mut folded_paths: std::collections::BTreeSet<String> =
            std::collections::BTreeSet::new();
        let mut manifest_total: u64 = 0;
        for file in &manifest {
            manifest_total = manifest_total
                .checked_add(file.size)
                .ok_or_else(|| invalid("manifest file sizes overflow the bundle byte total"))?;
            if let Some(other) = folded.insert(file.path.to_lowercase(), &file.path) {
                return Err(invalid(format!(
                    "manifest paths `{other}` and `{}` differ only by case; \
                     they are one file on a case-insensitive filesystem",
                    file.path
                )));
            }
            folded_paths.insert(file.path.to_lowercase());
        }
        for file in &manifest {
            let mut ancestor = file.path.as_str();
            while let Some((parent, _)) = ancestor.rsplit_once('/') {
                // Case-folded, like the duplicate check above:
                // `Src` beside `src/main.rs` is the same
                // file-and-directory collision on a
                // case-insensitive filesystem (ADR-237).
                if folded_paths.contains(&parent.to_lowercase()) {
                    return Err(invalid(format!(
                        "manifest path `{}` sits under manifest file `{parent}`; \
                         a path cannot be both a file and a directory",
                        file.path
                    )));
                }
                ancestor = parent;
            }
        }
    }
    chats.sort_by(|a, b| a.id.cmp(&b.id));
    runs.sort_by(|a, b| a.run_id.cmp(&b.run_id));
    manifest.sort_by(|a, b| a.path.cmp(&b.path));
    Ok(ParsedBundle {
        schema_version,
        exported_at_ms,
        origin,
        includes_contents,
        chats,
        runs,
        manifest,
        entry_count,
        bundle_checksum,
        secret_shaped_warnings,
    })
}

/// Verify a bundle and summarize it without importing.
pub fn inspect_bundle(text: &str) -> Result<InspectReport, SyncError> {
    let bundle = parse_bundle(text)?;
    Ok(InspectReport {
        schema_version: bundle.schema_version,
        exported_at_ms: bundle.exported_at_ms,
        origin: bundle.origin.clone(),
        includes_contents: bundle.includes_contents,
        chats: bundle.chats.len(),
        runs: bundle.runs.len(),
        manifest_files: bundle.manifest.len(),
        manifest_bytes: bundle
            .manifest
            .iter()
            .fold(0u64, |total, file| total.saturating_add(file.size)),
        content_files: bundle
            .manifest
            .iter()
            .filter(|file| file.content.is_some())
            .count(),
        content_bytes: bundle
            .manifest
            .iter()
            .filter(|file| file.content.is_some())
            .fold(0u64, |total, file| total.saturating_add(file.size)),
        entry_count: bundle.entry_count,
        bundle_checksum: bundle.bundle_checksum.clone(),
        checksums_verified: true,
        encryption: default_encryption(),
        plaintext_warning: default_plaintext_warning(),
        secret_shaped_warnings: bundle.secret_shaped_warnings.clone(),
    })
}

// ---------------------------------------------------------------------------
// Import (append-only merge; see module docs for semantics).
// ---------------------------------------------------------------------------

fn local_manifest_state(root: &Path, file: &BundleManifestFile) -> &'static str {
    let path = root.join(&file.path);
    let Ok(metadata) = std::fs::symlink_metadata(&path) else {
        return "missing";
    };
    if !metadata.is_file() {
        // A directory, symlink, or special file where the
        // manifest expects a regular file: differing, and
        // contents are never written through it.
        return "differing";
    }
    match sha256_file(&path) {
        Ok((size, digest)) if size == file.size && digest == file.sha256 => "matching",
        _ => "differing",
    }
}

/// True when any existing ancestor of `root/rel` (below the
/// root itself) is a symlink — writing through it could
/// escape the workspace, so contents refuse that path.
fn ancestor_is_symlink(root: &Path, rel: &str) -> bool {
    let mut current = root.to_path_buf();
    let components: Vec<&str> = rel.split('/').collect();
    for component in &components[..components.len().saturating_sub(1)] {
        current.push(component);
        match std::fs::symlink_metadata(&current) {
            Ok(metadata) if metadata.file_type().is_symlink() => return true,
            Ok(_) => {}
            Err(_) => return false,
        }
    }
    false
}

/// The turns a bundle chat would append to its local copy,
/// and how many missing turns cannot append coherently.
/// Count-aware exact match: each local message can absorb
/// one identical incoming message. ADR-340: two diverged
/// copies merge at the end of the local thread, so a missing
/// turn stamped before the local last turn (or legacy-zero
/// after one, or before the local header) cannot append
/// without making the whole conversation unloadable. Those
/// turns are a stated conflict, never silently appended
/// into corruption and never silently dropped; the coherent
/// rest still merges. Planned once, before any write, so
/// the cap preflight judges exactly what the merge appends
/// (ADR-364).
fn plan_chat_merge(local: &Conversation, chat: &Conversation) -> (Vec<ChatMessage>, usize) {
    let mut unmatched: Vec<&ChatMessage> = local.messages.iter().collect();
    let mut missing: Vec<ChatMessage> = Vec::new();
    for message in &chat.messages {
        if let Some(position) = unmatched.iter().position(|candidate| *candidate == message) {
            unmatched.remove(position);
        } else {
            missing.push(message.clone());
        }
    }
    let mut last_stamped = local
        .messages
        .iter()
        .map(|message| message.at_ms)
        .rfind(|at_ms| *at_ms > 0);
    let mut appendable: Vec<ChatMessage> = Vec::new();
    let mut incoherent = 0usize;
    for message in missing {
        let coherent = if message.at_ms == 0 {
            last_stamped.is_none()
        } else {
            (local.created_ms == 0 || message.at_ms >= local.created_ms)
                && last_stamped.is_none_or(|last| message.at_ms >= last)
        };
        if coherent {
            if message.at_ms > 0 {
                last_stamped = Some(message.at_ms);
            }
            appendable.push(message);
        } else {
            incoherent += 1;
        }
    }
    (appendable, incoherent)
}

/// Import one bundle into the workspace at `root`. The whole
/// bundle verifies first (`parse_bundle`), and every local
/// chat/run the bundle touches is loaded before the first
/// write, so a corrupt local file also fails closed with
/// nothing applied. Append-only throughout: the only writes
/// are new chat files, appended chat messages, new run
/// records, and — only with `apply_contents` on a
/// contents-carrying bundle — workspace files that do not
/// exist yet. Re-importing the same bundle is a stated
/// no-change (`changed: false`).
pub fn import_bundle(
    root: &Path,
    text: &str,
    options: &ImportOptions,
) -> Result<ImportReport, SyncError> {
    let bundle = parse_bundle(text)?;

    // Pre-load local state the merge will touch.
    let mut local_chats: BTreeMap<String, Option<Conversation>> = BTreeMap::new();
    for chat in &bundle.chats {
        let path = crate::chat_store::conversation_path(root, &chat.id).map_err(invalid)?;
        let local = if path.exists() {
            Some(load_conversation(root, &chat.id).map_err(|e| {
                SyncError::new(
                    "corrupt_workspace",
                    format!(
                        "local conversation {} cannot be merged into: {e}. \
                         Nothing was imported",
                        chat.id
                    ),
                )
            })?)
        } else {
            None
        };
        local_chats.insert(chat.id.clone(), local);
    }
    // ADR-364: every merge append is cap-judged before the
    // first write. A local thread and a bundle chat can each
    // fit the conversation cap alone while the merged thread
    // cannot land; that used to fail at the append, after
    // every chat sorted before it had already landed and
    // with no report to state the partial import.
    for chat in &bundle.chats {
        if let Some(local) = &local_chats[&chat.id] {
            let (appendable, _) = plan_chat_merge(local, chat);
            validate_append_fits_cap(root, &chat.id, &appendable).map_err(|e| {
                invalid(format!(
                    "local conversation {} cannot merge the bundle turns: {e}. \
                     Nothing was imported",
                    chat.id
                ))
            })?;
        }
    }
    // ADR-365: the new chats are file-count cap-judged
    // against the target before the first write, the count
    // twin of the ADR-364 size preflight above. The bundle
    // header cap bounds the bundle alone; a target already
    // near the cap landed past it at success and listing
    // then hid a thread the report called added.
    let new_chats = local_chats.values().filter(|local| local.is_none()).count();
    validate_new_conversations_fit_file_cap(root, new_chats).map_err(|e| {
        invalid(format!(
            "the bundle's new chats cannot land in this workspace: {e}. \
             Nothing was imported"
        ))
    })?;
    let mut local_runs: BTreeMap<String, Option<String>> = BTreeMap::new();
    for run in &bundle.runs {
        let local = if record_path(root, &run.run_id).exists() {
            let record = load_record(root, &run.run_id).map_err(|e| {
                SyncError::new(
                    "corrupt_workspace",
                    format!(
                        "local run record {} cannot be merged with: {}. \
                         Nothing was imported",
                        run.run_id, e.message
                    ),
                )
            })?;
            Some(canonical_json(&run_payload(&record)?))
        } else {
            None
        };
        local_runs.insert(run.run_id.clone(), local);
    }
    // ADR-367: the new run records are registry-scan
    // cap-judged against the target before the first write,
    // the run twin of the ADR-365 chat file-count
    // preflight. The header cap bounds the bundle alone; a
    // target registry already near the scan bound landed
    // past it at success and listing then scanned past a
    // record the report called added.
    let new_runs = local_runs.values().filter(|local| local.is_none()).count();
    validate_new_run_records_fit_registry_cap(root, new_runs).map_err(|e| {
        invalid(format!(
            "the bundle's new run records cannot land in this workspace: {e}. \
             Nothing was imported"
        ))
    })?;

    let mut report = ImportReport {
        schema_version: bundle.schema_version,
        origin: bundle.origin.clone(),
        chats_added: 0,
        chats_merged: 0,
        messages_appended: 0,
        chats_unchanged: 0,
        runs_added: 0,
        runs_unchanged: 0,
        manifest_files: bundle.manifest.len(),
        manifest_matching: 0,
        manifest_missing: 0,
        manifest_differing: 0,
        contents_written: 0,
        contents_unchanged: 0,
        conflicts: Vec::new(),
        notes: Vec::new(),
        changed: false,
        encryption: default_encryption(),
        plaintext_warning: default_plaintext_warning(),
        secret_shaped_warnings: bundle.secret_shaped_warnings.clone(),
    };

    // Chats: create new, append missing messages to existing.
    for chat in &bundle.chats {
        match &local_chats[&chat.id] {
            None => {
                let header = Conversation {
                    messages: Vec::new(),
                    ..chat.clone()
                };
                create_conversation(root, &header).map_err(|e| SyncError::new("io", e))?;
                append_messages(root, &chat.id, &chat.messages)
                    .map_err(|e| SyncError::new("io", e))?;
                report.chats_added += 1;
                report.messages_appended += chat.messages.len();
            }
            Some(local) => {
                if local.title != chat.title
                    || local.created_ms != chat.created_ms
                    || local.workspace_id != chat.workspace_id
                {
                    report.conflicts.push(SyncConflict {
                        section: "chat".to_string(),
                        id: chat.id.clone(),
                        detail: format!(
                            "header differs (local title {:?} created {} workspace {:?}; \
                             bundle title {:?} created {} workspace {:?}); \
                             local header kept, messages still merged",
                            local.title,
                            local.created_ms,
                            local.workspace_id,
                            chat.title,
                            chat.created_ms,
                            chat.workspace_id
                        ),
                    });
                }
                let (appendable, incoherent) = plan_chat_merge(local, chat);
                if incoherent > 0 {
                    report.conflicts.push(SyncConflict {
                        section: "chat".to_string(),
                        id: chat.id.clone(),
                        detail: format!(
                            "{incoherent} bundle message(s) are stamped before the local thread's recorded chronology; appending them would make the conversation unloadable, so they were not merged and the local thread is unchanged by them"
                        ),
                    });
                }
                let appended = appendable.len();
                append_messages(root, &chat.id, &appendable)
                    .map_err(|e| SyncError::new("io", e))?;
                if appended > 0 {
                    report.chats_merged += 1;
                    report.messages_appended += appended;
                } else {
                    report.chats_unchanged += 1;
                }
            }
        }
    }

    // Runs: write new, keep local on any difference.
    for run in &bundle.runs {
        match &local_runs[&run.run_id] {
            None => {
                save_record(root, run).map_err(|e| SyncError::new("io", e))?;
                report.runs_added += 1;
            }
            Some(local_canonical) => {
                if *local_canonical == canonical_json(&run_payload(run)?) {
                    report.runs_unchanged += 1;
                } else {
                    report.conflicts.push(SyncConflict {
                        section: "run".to_string(),
                        id: run.run_id.clone(),
                        detail: "run record differs from the local record; local record kept, \
                             bundle record not applied"
                            .to_string(),
                    });
                }
            }
        }
    }

    // Manifest: informational comparison always; contents
    // written only under the explicit flag, only to missing
    // paths, never over an existing file.
    let bundle_has_contents = bundle.manifest.iter().any(|file| file.content.is_some());
    for file in &bundle.manifest {
        match local_manifest_state(root, file) {
            "matching" => {
                report.manifest_matching += 1;
                if file.content.is_some() {
                    report.contents_unchanged += 1;
                }
            }
            "missing" => {
                report.manifest_missing += 1;
                if options.apply_contents {
                    if let Some(content) = &file.content {
                        if ancestor_is_symlink(root, &file.path) {
                            report.conflicts.push(SyncConflict {
                                section: "workspace_file".to_string(),
                                id: file.path.clone(),
                                detail: "a parent directory is a symlink; contents not \
                                     written through it"
                                    .to_string(),
                            });
                        } else {
                            let target = root.join(&file.path);
                            if let Some(parent) = target.parent() {
                                std::fs::create_dir_all(parent).map_err(|e| {
                                    io_error(&format!("cannot create {}", parent.display()), &e)
                                })?;
                            }
                            // create_new: a file that appeared
                            // since the state check is never
                            // overwritten either.
                            let mut options = std::fs::OpenOptions::new();
                            options.write(true).create_new(true);
                            // ADR-611: imported contents land
                            // owner-only on Unix; the bundle
                            // was plaintext, the landed file
                            // need not stay umask-readable.
                            #[cfg(unix)]
                            {
                                use std::os::unix::fs::OpenOptionsExt;
                                options.mode(0o600);
                            }
                            let mut handle = options.open(&target).map_err(|e| {
                                io_error(&format!("cannot create {}", target.display()), &e)
                            })?;
                            use std::io::Write as _;
                            handle.write_all(content).map_err(|e| {
                                io_error(&format!("cannot write {}", target.display()), &e)
                            })?;
                            report.contents_written += 1;
                        }
                    }
                }
            }
            _ => {
                report.manifest_differing += 1;
                if options.apply_contents && file.content.is_some() {
                    report.conflicts.push(SyncConflict {
                        section: "workspace_file".to_string(),
                        id: file.path.clone(),
                        detail: "local file differs from the bundle content; local file \
                             kept, bundle content not applied"
                            .to_string(),
                    });
                }
            }
        }
    }
    if bundle_has_contents && !options.apply_contents {
        report.notes.push(
            "bundle carries file contents; none were written (import with \
             --apply-contents to write missing files; existing files are \
             never overwritten)"
                .to_string(),
        );
    }
    if options.apply_contents && !bundle_has_contents {
        report.notes.push(
            "--apply-contents was given but the bundle carries no file \
             contents (export with --include-contents to include them); \
             no workspace files were written"
                .to_string(),
        );
    }
    let omitted = bundle
        .manifest
        .iter()
        .filter(|file| file.content_omitted.is_some())
        .count();
    if omitted > 0 {
        report.notes.push(format!(
            "{omitted} manifest file(s) had contents omitted at export by a cap; \
             see the bundle entries for the per-file reasons"
        ));
    }

    report.changed = report.chats_added > 0
        || report.messages_appended > 0
        || report.runs_added > 0
        || report.contents_written > 0;
    if !report.changed && report.conflicts.is_empty() {
        report.notes.push(
            "no changes: everything in the bundle was already present \
             (idempotent re-import)"
                .to_string(),
        );
    }
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::agent_runs::{save_record, RunStatus};
    use crate::chat_store::{append_message, ChatRole};

    fn temp_root(name: &str) -> PathBuf {
        // Both roots in a round-trip test share the leaf name
        // `ws` (under different parents) so `origin` matches
        // and byte stability can be demanded exactly.
        let dir = std::env::temp_dir()
            .join(format!("va_sync_{name}_{}", std::process::id()))
            .join("ws");
        let _ = std::fs::remove_dir_all(dir.parent().unwrap());
        std::fs::create_dir_all(dir.join(".ai")).unwrap();
        dir
    }

    fn cleanup(root: &Path) {
        let _ = std::fs::remove_dir_all(root.parent().unwrap());
    }

    fn message(role: ChatRole, text: &str, at_ms: u64) -> ChatMessage {
        ChatMessage {
            role,
            text: text.to_string(),
            at_ms,
            call: None,
        }
    }

    fn seed_workspace(root: &Path) {
        let mut conversation =
            Conversation::new("chat-alpha".to_string(), "Alpha".to_string(), None);
        conversation.created_ms = 1_000;
        create_conversation(root, &conversation).unwrap();
        append_message(root, "chat-alpha", &message(ChatRole::User, "hi", 1_100)).unwrap();
        append_message(
            root,
            "chat-alpha",
            &message(ChatRole::Assistant, "hello", 1_200),
        )
        .unwrap();
        // A legitimately repeated message: count-aware merge
        // must keep both copies.
        append_message(root, "chat-alpha", &message(ChatRole::User, "hi", 1_300)).unwrap();

        let mut record = RunRecord::new("run-alpha", "build the thing", "code");
        record.status = RunStatus::Ok;
        record.created_at_ms = 2_000;
        record.started_at_ms = 2_000;
        record.finished_at_ms = Some(3_000);
        record.last_heartbeat_ms = 3_000;
        record.steps = 4;
        save_record(root, &record).unwrap();

        std::fs::create_dir_all(root.join("src")).unwrap();
        std::fs::write(root.join("src/main.rs"), "fn main() {}\n").unwrap();
        std::fs::write(root.join("README.md"), "# ws\n").unwrap();
    }

    fn export_at(root: &Path, include_contents: bool) -> (String, ExportReport) {
        export_bundle(
            root,
            &ExportOptions {
                include_contents,
                exported_at_ms: Some(42_000),
                exclude_path: None,
            },
        )
        .unwrap()
    }

    #[test]
    fn export_refuses_a_run_registry_that_is_not_a_directory() {
        // ADR-395: a corrupt chat or run record aborts the
        // export, but .ai/agent_runs as a plain file listed
        // no run ids, so the bundle carried zero runs at
        // success: the incomplete bundle the export contract
        // says is never produced silently.
        let root = temp_root("registry-shape-export");
        std::fs::write(root.join(".ai/agent_runs"), "not a directory\n").unwrap();
        let error = export_bundle(
            &root,
            &ExportOptions {
                include_contents: false,
                exported_at_ms: Some(42_000),
                exclude_path: None,
            },
        )
        .unwrap_err();
        assert_eq!(error.kind, "corrupt_workspace");
        assert!(error.message.contains("agent_runs"), "{}", error.message);
        assert!(
            error.message.contains("not a directory"),
            "{}",
            error.message
        );
        cleanup(&root);
    }

    #[test]
    fn sha256_matches_fips_test_vectors() {
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            sha256_hex(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
        // Streaming in odd-sized chunks equals one shot, and
        // the million-'a' vector pins multi-block padding.
        let mut hasher = Sha256::new();
        for chunk in vec![b'a'; 1_000_000].chunks(9_999) {
            hasher.update(chunk);
        }
        assert_eq!(
            hasher.finalize_hex(),
            "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0"
        );
    }

    #[test]
    fn base64_round_trips_and_rejects_junk() {
        for data in [&b""[..], b"f", b"fo", b"foo", b"foob", b"fooba", b"foobar"] {
            assert_eq!(base64_decode(&base64_encode(data)).unwrap(), data);
        }
        assert_eq!(base64_encode(b"foobar"), "Zm9vYmFy");
        assert!(base64_decode("Zm9v YmFy").is_err());
        assert!(base64_decode("Zm9").is_err());
        assert!(base64_decode("Z===").is_err());
        assert!(base64_decode("Zm=v").is_err());
    }

    #[test]
    fn export_import_export_is_byte_stable() {
        let source = temp_root("stable_src");
        let target = temp_root("stable_dst");
        seed_workspace(&source);

        let (bundle, report) = export_at(&source, false);
        assert_eq!(report.chats, 1);
        assert_eq!(report.runs, 1);
        assert_eq!(report.manifest_files, 2);
        assert!(!report.includes_contents);
        // No file contents by default.
        assert!(!bundle.contains("fn main"));
        assert!(!bundle.contains("content_base64"));

        let imported = import_bundle(&target, &bundle, &ImportOptions::default()).unwrap();
        assert!(imported.changed);
        assert_eq!(imported.chats_added, 1);
        assert_eq!(imported.messages_appended, 3);
        assert_eq!(imported.runs_added, 1);
        assert_eq!(imported.manifest_missing, 2);
        assert!(imported.conflicts.is_empty());
        // Default import writes no workspace files.
        assert!(!target.join("src/main.rs").exists());
        assert!(!target.join("README.md").exists());

        // Give the target the same workspace files, then
        // re-export: identical origin, identical timestamp,
        // deterministic ordering — byte-identical bundle.
        std::fs::create_dir_all(target.join("src")).unwrap();
        std::fs::write(target.join("src/main.rs"), "fn main() {}\n").unwrap();
        std::fs::write(target.join("README.md"), "# ws\n").unwrap();
        let (rebundle, _) = export_at(&target, false);
        assert_eq!(bundle, rebundle);
        cleanup(&source);
        cleanup(&target);
    }

    #[test]
    fn reimport_is_idempotent_and_stated() {
        let source = temp_root("idem_src");
        let target = temp_root("idem_dst");
        seed_workspace(&source);
        let (bundle, _) = export_at(&source, true);

        let first = import_bundle(
            &target,
            &bundle,
            &ImportOptions {
                apply_contents: true,
            },
        )
        .unwrap();
        assert!(first.changed);
        assert_eq!(first.contents_written, 2);

        let second = import_bundle(
            &target,
            &bundle,
            &ImportOptions {
                apply_contents: true,
            },
        )
        .unwrap();
        assert!(
            !second.changed,
            "second import must change nothing: {second:?}"
        );
        assert_eq!(second.chats_added, 0);
        assert_eq!(second.messages_appended, 0);
        assert_eq!(second.chats_unchanged, 1);
        assert_eq!(second.runs_added, 0);
        assert_eq!(second.runs_unchanged, 1);
        assert_eq!(second.contents_written, 0);
        assert_eq!(second.contents_unchanged, 2);
        assert!(second.conflicts.is_empty());
        assert!(second.notes.iter().any(|note| note.contains("no changes")));
        // The repeated "hi" survived exactly twice.
        let chat = load_conversation(&target, "chat-alpha").unwrap();
        assert_eq!(chat.messages.len(), 3);
        cleanup(&source);
        cleanup(&target);
    }

    #[test]
    fn secret_denied_files_are_excluded_and_stated() {
        let source = temp_root("secret_src");
        seed_workspace(&source);
        std::fs::write(source.join(".env"), "TOKEN=never-export-me\n").unwrap();
        std::fs::create_dir_all(source.join(".ssh")).unwrap();
        std::fs::write(source.join(".ssh/id_rsa"), "never-export-me\n").unwrap();
        std::fs::write(source.join("cert.pem"), "never-export-me\n").unwrap();

        let (bundle, report) = export_at(&source, true);
        assert!(!bundle.contains("never-export-me"));
        assert!(!bundle.contains(".env"));
        assert!(!bundle.contains("id_rsa"));
        assert!(!bundle.contains("cert.pem"));
        assert_eq!(report.manifest_files, 2);
        assert!(report.denied_paths.contains(&".env".to_string()));
        assert!(report.denied_paths.contains(&".ssh/".to_string()));
        assert!(report.denied_paths.contains(&"cert.pem".to_string()));
        cleanup(&source);
    }

    #[test]
    fn corrupt_bundles_fail_closed_with_structured_errors() {
        let source = temp_root("corrupt_src");
        let target = temp_root("corrupt_dst");
        seed_workspace(&source);
        let (bundle, _) = export_at(&source, false);

        // Edited payload: bundle checksum catches it.
        let edited = bundle.replacen("hello", "hallo", 1);
        let error = import_bundle(&target, &edited, &ImportOptions::default()).unwrap_err();
        assert_eq!(error.kind, "checksum_mismatch");

        // Truncated: trailer gone.
        let truncated: String = bundle.lines().take(2).collect::<Vec<_>>().join("\n");
        let error = import_bundle(&target, &truncated, &ImportOptions::default()).unwrap_err();
        assert_eq!(error.kind, "corrupt_bundle");

        // Truncated mid-line.
        let error = import_bundle(
            &target,
            &bundle[..bundle.len() / 2],
            &ImportOptions::default(),
        )
        .unwrap_err();
        assert_eq!(error.kind, "corrupt_bundle");

        // Wrong schema version (checksums recomputed so the
        // schema check itself is what fires).
        let mut lines: Vec<String> = bundle.lines().map(str::to_string).collect();
        lines[0] = lines[0].replace("\"schema_version\":1", "\"schema_version\":99");
        let body: String = lines[..lines.len() - 1]
            .iter()
            .map(|line| format!("{line}\n"))
            .collect();
        let trailer = serde_json::json!({
            "type": "sync_bundle_trailer",
            "entry_count": lines.len() - 2,
            "bundle_checksum": format!("sha256:{}", sha256_hex(body.as_bytes())),
        });
        let future = format!("{body}{}\n", canonical_json(&trailer));
        let error = import_bundle(&target, &future, &ImportOptions::default()).unwrap_err();
        assert_eq!(error.kind, "unsupported_schema");
        assert!(error.message.contains("99"));

        // Nothing was imported by any of the failures.
        assert!(list_conversations(&target).conversations.is_empty());
        assert!(list_run_ids(&target).is_empty());
        cleanup(&source);
        cleanup(&target);
    }

    #[test]
    fn entry_checksum_is_checked_independently_of_bundle_checksum() {
        // A bundle whose trailer checksum was recomputed over
        // an edited entry still fails the per-entry checksum.
        let source = temp_root("entry_src");
        seed_workspace(&source);
        let (bundle, _) = export_at(&source, false);
        let mut lines: Vec<String> = bundle.lines().map(str::to_string).collect();
        lines[1] = lines[1].replacen("hello", "hallo", 1);
        let body: String = lines[..lines.len() - 1]
            .iter()
            .map(|line| format!("{line}\n"))
            .collect();
        let trailer = serde_json::json!({
            "type": "sync_bundle_trailer",
            "entry_count": lines.len() - 2,
            "bundle_checksum": format!("sha256:{}", sha256_hex(body.as_bytes())),
        });
        let forged = format!("{body}{}\n", canonical_json(&trailer));
        let error = parse_bundle(&forged).unwrap_err();
        assert_eq!(error.kind, "checksum_mismatch");
        assert!(error.message.contains("chat-alpha"));
        cleanup(&source);
    }

    #[test]
    fn unknown_fields_in_sync_chat_payload_fail_closed() {
        // ADR-398: the bundle twin of the chat-store shape. A
        // checksummed bundle whose chat payload or message
        // states a field no reader binds used to import with
        // the field silently dropped, so the receiving store
        // erased stated history. Parse refuses before any
        // write, naming the field.
        let source = temp_root("unknown_chat_src");
        seed_workspace(&source);
        let (bundle, _) = export_at(&source, false);
        // Survivor: the honest bundle parses.
        parse_bundle(&bundle).unwrap();
        for mutate in [
            // Unknown payload field.
            "payload", // Unknown message field.
            "message", // Unknown call-record field.
            "call",
        ] {
            let mut lines: Vec<String> = bundle.lines().map(str::to_string).collect();
            let mut entry: Value = serde_json::from_str(&lines[1]).unwrap();
            assert_eq!(entry["type"], "chat", "{entry}");
            match mutate {
                "payload" => entry["payload"]["bogus"] = serde_json::json!(1),
                "message" => {
                    entry["payload"]["messages"][0]["bogus_field"] = serde_json::json!(123)
                }
                _ => {
                    entry["payload"]["messages"][1]["call"] = serde_json::json!({
                        "role": "chat",
                        "model": "m1",
                        "system_bytes": 1,
                        "user_bytes": 1,
                        "completion_bytes": 1,
                        "latency_ms": 1,
                        "succeeded": true,
                        "cost": 5,
                    });
                }
            }
            entry["checksum"] = Value::String(entry_checksum(&entry["payload"]));
            lines[1] = canonical_json(&entry);
            let body: String = lines[..lines.len() - 1]
                .iter()
                .map(|line| format!("{line}\n"))
                .collect();
            let trailer = serde_json::json!({
                "type": "sync_bundle_trailer",
                "entry_count": lines.len() - 2,
                "bundle_checksum": format!("sha256:{}", sha256_hex(body.as_bytes())),
            });
            let forged = format!("{body}{}\n", canonical_json(&trailer));
            let error = parse_bundle(&forged).unwrap_err();
            assert!(
                error.message.contains("unknown field"),
                "{mutate}: {}",
                error.message
            );
        }
        cleanup(&source);
    }

    #[test]
    fn unknown_fields_in_sync_bundle_shapes_fail_closed() {
        // ADR-399: ADR-398 closed the chat payload and left
        // every other bundle shape dropping stated fields. A
        // checksummed bundle whose header, counts, entry
        // envelope, trailer, manifest payload, or run payload
        // (nested checkpoint and usage records included)
        // states a field no reader binds used to import with
        // the field silently dropped, so the receiving
        // workspace erased stated sync data while inspect
        // claimed the bundle verified whole. Parse refuses
        // before any write, naming the field.
        let source = temp_root("unknown_bundle_src");
        seed_workspace(&source);
        let (bundle, _) = export_at(&source, false);
        // Survivor: the honest bundle parses.
        parse_bundle(&bundle).unwrap();
        for mutate in [
            "header",
            "counts",
            "entry",
            "trailer",
            "manifest",
            "run",
            "checkpoint",
            "usage",
            "gate_baseline",
        ] {
            let mut lines: Vec<Value> = bundle
                .lines()
                .map(|line| serde_json::from_str(line).unwrap())
                .collect();
            let last = lines.len() - 1;
            match mutate {
                "header" => lines[0]["bogus"] = serde_json::json!(1),
                "counts" => lines[0]["counts"]["bogus_sessions"] = serde_json::json!(1),
                "entry" => lines[1]["bogus"] = serde_json::json!(1),
                "trailer" => lines[last]["bogus"] = serde_json::json!(1),
                "manifest" => {
                    let entry = lines
                        .iter_mut()
                        .find(|entry| entry["type"] == "manifest_file")
                        .unwrap();
                    entry["payload"]["bogus_mode"] = serde_json::json!("executable");
                    entry["checksum"] = Value::String(entry_checksum(&entry["payload"]));
                }
                "run" | "checkpoint" | "usage" | "gate_baseline" => {
                    let entry = lines
                        .iter_mut()
                        .find(|entry| entry["type"] == "run")
                        .unwrap();
                    match mutate {
                        "run" => entry["payload"]["bogus"] = serde_json::json!(1),
                        "checkpoint" => {
                            entry["payload"]["checkpoints"] = serde_json::json!([{
                                "step": 1,
                                "session_head": null,
                                "at_ms": 2_500,
                                "bogus": 1,
                            }])
                        }
                        "usage" => {
                            entry["payload"]["usage_by_role"] = serde_json::json!({
                                "coder": {
                                    "calls": 1,
                                    "system_bytes": 1,
                                    "user_bytes": 1,
                                    "completion_bytes": 1,
                                    "bogus": 1,
                                }
                            })
                        }
                        _ => {
                            entry["payload"]["gate_baseline"] = serde_json::json!({
                                "source": "skipped",
                                "commands": [],
                                "failing_tests": [],
                                "duration_ms": 0,
                                "detail": "skipped for test",
                                "bogus": 1,
                            })
                        }
                    }
                    entry["checksum"] = Value::String(entry_checksum(&entry["payload"]));
                }
                _ => unreachable!(),
            }
            if mutate != "trailer" {
                let body: String = lines[..last]
                    .iter()
                    .map(|line| format!("{}\n", canonical_json(line)))
                    .collect();
                lines[last]["bundle_checksum"] =
                    Value::String(format!("sha256:{}", sha256_hex(body.as_bytes())));
            }
            let forged: String = lines
                .iter()
                .map(|line| format!("{}\n", canonical_json(line)))
                .collect();
            let error = parse_bundle(&forged).unwrap_err();
            assert!(
                error.message.contains("unknown field"),
                "{mutate}: {}",
                error.message
            );
        }
        cleanup(&source);
    }

    #[test]
    fn conflicts_are_stated_and_local_wins() {
        let source = temp_root("conflict_src");
        let target = temp_root("conflict_dst");
        seed_workspace(&source);
        let (bundle, _) = export_at(&source, true);

        // Target already has a divergent chat header, a
        // divergent run record, and a differing workspace file.
        let mut local_chat =
            Conversation::new("chat-alpha".to_string(), "Local title".to_string(), None);
        local_chat.created_ms = 500;
        create_conversation(&target, &local_chat).unwrap();
        append_message(&target, "chat-alpha", &message(ChatRole::User, "mine", 600)).unwrap();
        let mut local_run = RunRecord::new("run-alpha", "different task", "code");
        local_run.status = RunStatus::Error;
        local_run.error = Some("boom".to_string());
        local_run.finished_at_ms = Some(local_run.started_at_ms);
        save_record(&target, &local_run).unwrap();
        std::fs::create_dir_all(target.join("src")).unwrap();
        std::fs::write(target.join("src/main.rs"), "fn other() {}\n").unwrap();

        let report = import_bundle(
            &target,
            &bundle,
            &ImportOptions {
                apply_contents: true,
            },
        )
        .unwrap();
        let sections: Vec<&str> = report
            .conflicts
            .iter()
            .map(|conflict| conflict.section.as_str())
            .collect();
        assert!(sections.contains(&"chat"), "conflicts: {sections:?}");
        assert!(sections.contains(&"run"), "conflicts: {sections:?}");
        assert!(
            sections.contains(&"workspace_file"),
            "conflicts: {sections:?}"
        );
        // Local header, run record, and file all kept.
        let chat = load_conversation(&target, "chat-alpha").unwrap();
        assert_eq!(chat.title, "Local title");
        // Messages still merged append-only (mine + 3 incoming).
        assert_eq!(chat.messages.len(), 4);
        assert_eq!(
            load_record(&target, "run-alpha").unwrap().task,
            "different task"
        );
        assert_eq!(
            std::fs::read_to_string(target.join("src/main.rs")).unwrap(),
            "fn other() {}\n"
        );
        // The missing README content was written.
        assert_eq!(report.contents_written, 1);
        assert_eq!(
            std::fs::read_to_string(target.join("README.md")).unwrap(),
            "# ws\n"
        );
        cleanup(&source);
        cleanup(&target);
    }

    #[test]
    fn contents_need_both_opt_ins() {
        let source = temp_root("optin_src");
        let target = temp_root("optin_dst");
        seed_workspace(&source);

        // Contents in bundle, no apply flag: nothing written.
        let (bundle, _) = export_at(&source, true);
        let report = import_bundle(&target, &bundle, &ImportOptions::default()).unwrap();
        assert_eq!(report.contents_written, 0);
        assert!(!target.join("README.md").exists());
        assert!(report
            .notes
            .iter()
            .any(|note| note.contains("--apply-contents")));

        // Apply flag, no contents in bundle: stated, no writes.
        let (plain, _) = export_at(&source, false);
        let report = import_bundle(
            &target,
            &plain,
            &ImportOptions {
                apply_contents: true,
            },
        )
        .unwrap();
        assert_eq!(report.contents_written, 0);
        assert!(!target.join("README.md").exists());
        assert!(report.notes.iter().any(|note| note.contains("no file")));
        cleanup(&source);
        cleanup(&target);
    }

    #[test]
    fn crafted_bundle_cannot_aim_writes_at_secrets_or_outside() {
        for path in [
            ".env",
            "src/../../escape.txt",
            "/etc/passwd",
            ".ai/chats/chat-x.jsonl",
            "credentials/prod.json",
            "src\\windows.txt",
        ] {
            assert!(
                validate_manifest_path(path).is_err(),
                "path {path} must reject"
            );
        }
        assert!(validate_manifest_path("src/main.rs").is_ok());
        assert!(validate_manifest_path("docs/deep/note.md").is_ok());
    }

    #[test]
    fn inspect_verifies_without_importing() {
        let source = temp_root("inspect_src");
        seed_workspace(&source);
        let (bundle, export_report) = export_at(&source, true);
        let report = inspect_bundle(&bundle).unwrap();
        assert_eq!(report.chats, 1);
        assert_eq!(report.runs, 1);
        assert_eq!(report.manifest_files, 2);
        assert_eq!(report.content_files, 2);
        assert!(report.checksums_verified);
        assert_eq!(report.bundle_checksum, export_report.bundle_checksum);
        cleanup(&source);
    }

    #[test]
    fn corrupt_local_chat_aborts_import_before_any_write() {
        let source = temp_root("local_src");
        let target = temp_root("local_dst");
        seed_workspace(&source);
        let (bundle, _) = export_at(&source, false);
        // Corrupt the target's copy of the same conversation.
        let mut local = Conversation::new("chat-alpha".to_string(), "A".to_string(), None);
        local.created_ms = 1;
        create_conversation(&target, &local).unwrap();
        let path = crate::chat_store::conversation_path(&target, "chat-alpha").unwrap();
        std::fs::write(&path, "{not json\n").unwrap();

        let error = import_bundle(&target, &bundle, &ImportOptions::default()).unwrap_err();
        assert_eq!(error.kind, "corrupt_workspace");
        // The run was not imported either: fail before writes.
        assert!(list_run_ids(&target).is_empty());
        cleanup(&source);
        cleanup(&target);
    }

    #[test]
    fn diverged_chat_merge_never_makes_the_local_thread_unloadable() {
        // ADR-340: the local copy diverged past two bundle
        // turns, so appending those missing turns at the end
        // would stamp the thread backwards and every later
        // load would refuse the whole conversation. The
        // incoherent turns are a stated conflict; the
        // coherent later turn still merges.
        let source = temp_root("diverged_src");
        let target = temp_root("diverged_dst");
        seed_workspace(&source);
        append_message(
            &source,
            "chat-alpha",
            &message(ChatRole::Assistant, "later", 1_500),
        )
        .unwrap();
        let (bundle, _) = export_at(&source, false);

        let mut local = Conversation::new("chat-alpha".to_string(), "Alpha".to_string(), None);
        local.created_ms = 1_000;
        create_conversation(&target, &local).unwrap();
        append_message(&target, "chat-alpha", &message(ChatRole::User, "hi", 1_100)).unwrap();
        append_message(
            &target,
            "chat-alpha",
            &message(ChatRole::User, "mine", 1_400),
        )
        .unwrap();

        let report = import_bundle(&target, &bundle, &ImportOptions::default()).unwrap();
        assert_eq!(report.messages_appended, 1, "{report:?}");
        assert_eq!(report.conflicts.len(), 1, "{report:?}");
        assert!(
            report.conflicts[0].detail.contains("2 bundle message(s)"),
            "{report:?}"
        );
        let loaded = load_conversation(&target, "chat-alpha").unwrap();
        let texts: Vec<&str> = loaded.messages.iter().map(|m| m.text.as_str()).collect();
        assert_eq!(texts, ["hi", "mine", "later"]);

        // Re-import states the same conflict and changes
        // nothing; the thread stays loadable.
        let again = import_bundle(&target, &bundle, &ImportOptions::default()).unwrap();
        assert!(!again.changed, "{again:?}");
        assert_eq!(again.messages_appended, 0);
        assert_eq!(again.conflicts.len(), 1, "{again:?}");
        assert_eq!(
            load_conversation(&target, "chat-alpha")
                .unwrap()
                .messages
                .len(),
            3
        );
        cleanup(&source);
        cleanup(&target);
    }

    /// A checksummed bundle built by hand, the way a crafted
    /// one arrives: every checksum valid, semantics hostile.
    fn crafted_bundle(manifest: Vec<Value>, includes_contents: bool) -> String {
        let header = serde_json::json!({
            "type": "sync_bundle_header",
            "format": SYNC_BUNDLE_FORMAT,
            "schema_version": SYNC_SCHEMA_VERSION,
            "exported_at_ms": 42_000,
            "origin": "crafted",
            "includes_contents": includes_contents,
            "counts": {"chats": 0, "runs": 0, "manifest_files": manifest.len()},
        });
        let mut lines = vec![canonical_json(&header)];
        for payload in &manifest {
            lines.push(canonical_json(&serde_json::json!({
                "type": "manifest_file",
                "id": payload["path"],
                "checksum": entry_checksum(payload),
                "payload": payload,
            })));
        }
        let body: String = lines.iter().map(|line| format!("{line}\n")).collect();
        let trailer = serde_json::json!({
            "type": "sync_bundle_trailer",
            "entry_count": manifest.len(),
            "bundle_checksum": format!("sha256:{}", sha256_hex(body.as_bytes())),
        });
        format!("{body}{}\n", canonical_json(&trailer))
    }

    fn manifest_entry(path: &str, size: u64) -> Value {
        serde_json::json!({
            "path": path,
            "size": size,
            "sha256": sha256_hex(b"x"),
        })
    }

    #[test]
    fn manifest_content_state_must_match_the_header() {
        // ADR-297: an honest contents export puts exactly one
        // of content / content-omitted on every manifest entry,
        // and a manifest-only export puts neither. A crafted
        // bundle stating includes_contents with neither silently
        // imported nothing for that file while inspect still
        // claimed contents; an omitted reason under a
        // manifest-only header (or an empty reason) stated an
        // omission that never happened.
        let with = |extra: Value| {
            let mut entry = manifest_entry("a.txt", 1);
            entry
                .as_object_mut()
                .unwrap()
                .extend(extra.as_object().unwrap().clone());
            entry
        };
        let cases: Vec<(Vec<Value>, bool, &str)> = vec![
            // Contents claimed, neither content nor reason.
            (vec![manifest_entry("a.txt", 1)], true, "neither"),
            // One honest entry beside one silent gap.
            (
                vec![
                    with(serde_json::json!({"content_base64": base64_encode(b"x")})),
                    manifest_entry("b.txt", 1),
                ],
                true,
                "neither",
            ),
            // Omission reason but contents never claimed.
            (
                vec![with(serde_json::json!({"content_omitted": "over the cap"}))],
                false,
                "includes_contents is false",
            ),
            // Empty and blank omission reasons state nothing.
            (
                vec![with(serde_json::json!({"content_omitted": ""}))],
                true,
                "empty",
            ),
            (
                vec![with(serde_json::json!({"content_omitted": "  "}))],
                true,
                "empty",
            ),
        ];
        for (manifest, contents, needle) in cases {
            let bundle = crafted_bundle(manifest, contents);
            let error = parse_bundle(&bundle).unwrap_err();
            assert!(
                error.message.contains(needle),
                "error `{}` must name {needle}",
                error.message
            );
            assert!(inspect_bundle(&bundle).is_err());
        }
        // Survivors: manifest-only neither, contents carried,
        // and contents omitted with a stated reason.
        for (manifest, contents) in [
            (vec![manifest_entry("a.txt", 1)], false),
            (
                vec![with(
                    serde_json::json!({"content_base64": base64_encode(b"x")}),
                )],
                true,
            ),
            (
                vec![with(
                    serde_json::json!({"content_omitted": "file is over the cap"}),
                )],
                true,
            ),
        ] {
            let bundle = crafted_bundle(manifest, contents);
            assert!(parse_bundle(&bundle).is_ok(), "contents={contents}");
        }
    }

    #[test]
    fn oversize_or_non_regular_bundle_refuses_before_parse() {
        let root = temp_root("bundle_cap");
        let big = root.join("big.va-sync.jsonl");
        let file = std::fs::File::create(&big).unwrap();
        file.set_len(MAX_BUNDLE_BYTES + 1).unwrap();
        drop(file);
        let error = read_bundle_text(&big).unwrap_err();
        assert!(error.message.contains("cap"), "{}", error.message);
        let error = read_bundle_text(&root).unwrap_err();
        assert!(
            error.message.contains("not a regular file"),
            "{}",
            error.message
        );
        // parse_bundle holds the same cap for in-memory callers.
        let huge = "x".repeat((MAX_BUNDLE_BYTES + 1) as usize);
        assert!(parse_bundle(&huge).is_err());
        cleanup(&root);
    }

    #[test]
    fn crafted_manifest_collisions_and_caps_fail_before_any_write() {
        // ADR-182: each shape below used to parse cleanly and
        // fail (or overflow) only during import/inspect.
        let cases: Vec<(Vec<Value>, bool, &str)> = vec![
            // A file that is also a directory prefix.
            (
                vec![manifest_entry("a", 1), manifest_entry("a/b.txt", 1)],
                false,
                "both a file and a directory",
            ),
            // One file on a case-insensitive filesystem.
            (
                vec![
                    manifest_entry("Src/Main.rs", 1),
                    manifest_entry("src/main.rs", 1),
                ],
                false,
                "differ only by case",
            ),
            // Sizes whose total overflows u64.
            (
                vec![
                    manifest_entry("a.bin", u64::MAX),
                    manifest_entry("b.bin", u64::MAX),
                ],
                false,
                "overflow",
            ),
            // Contents past the per-file export cap.
            (
                vec![serde_json::json!({
                    "path": "big.bin",
                    "size": MAX_CONTENT_FILE_BYTES + 1,
                    "sha256": sha256_hex(b"x"),
                    "content_base64": base64_encode(b"x"),
                })],
                true,
                "per-file contents cap",
            ),
        ];
        for (manifest, contents, needle) in cases {
            let bundle = crafted_bundle(manifest, contents);
            let error = parse_bundle(&bundle).unwrap_err();
            assert_eq!(error.kind, "invalid_entry", "error: {error}");
            assert!(
                error.message.contains(needle),
                "error `{}` must name {needle}",
                error.message
            );
            assert!(inspect_bundle(&bundle).is_err());
        }
        // Header count past the manifest cap rejects before
        // the entries are even read.
        let mut bundle = crafted_bundle(Vec::new(), false);
        bundle = bundle.replacen(
            "\"manifest_files\":0",
            &format!("\"manifest_files\":{}", MAX_MANIFEST_FILES + 1),
            1,
        );
        let error = parse_bundle(&bundle).unwrap_err();
        assert!(error.message.contains("manifest cap"), "error: {error}");
    }

    #[test]
    fn manifest_paths_refuse_filesystem_alias_shapes() {
        // ADR-237: exclusions were matched on the literal
        // spelling, but Windows/macOS resolve aliases: case
        // variants of the excluded dirs, trailing dot/space
        // components (`.netrc.`, `key.pem `), `:` alternate
        // data streams, reserved device names, and characters
        // Windows forbids all either aimed a contents write at
        // a protected name or failed mid-import, after chats
        // and runs were already written.
        for path in [
            ".AI/chats/chat-x.jsonl",
            "TARGET/debug/app",
            "src/Node_Modules/pkg/index.js",
            ".netrc.",
            "key.pem ",
            "src/main.rs:hidden",
            "CON",
            "src/aux.txt",
            "src/com1.log",
            "src/bad<name>.txt",
            "src/trailing./file.txt",
            "src/trailing /file.txt",
        ] {
            assert!(
                validate_manifest_path(path).is_err(),
                "path {path:?} must reject"
            );
        }
        // Ordinary names that merely resemble the aliases stay.
        for path in [
            "src/console.rs",
            "docs/auxiliary.md",
            "src/com10.log",
            ".ai-notes/x.md",
            // 4-byte non-ASCII stem: the COM/LPT slice must
            // not panic on a non-char-boundary.
            "src/\u{e9}\u{e9}.txt",
        ] {
            assert!(
                validate_manifest_path(path).is_ok(),
                "path {path:?} must pass"
            );
        }
        // Jointly: a case-folded ancestor is still a file that
        // would have to be a directory on a case-insensitive
        // filesystem.
        let bundle = crafted_bundle(
            vec![manifest_entry("Src", 1), manifest_entry("src/main.rs", 1)],
            false,
        );
        let error = parse_bundle(&bundle).unwrap_err();
        assert!(
            error.message.contains("both a file and a directory"),
            "error: {error}"
        );
    }

    #[test]
    fn empty_workspace_exports_and_imports_cleanly() {
        let source = temp_root("empty_src");
        let target = temp_root("empty_dst");
        let (bundle, report) = export_at(&source, false);
        assert_eq!(report.chats, 0);
        assert_eq!(report.runs, 0);
        assert_eq!(report.manifest_files, 0);
        let imported = import_bundle(&target, &bundle, &ImportOptions::default()).unwrap();
        assert!(!imported.changed);
        cleanup(&source);
        cleanup(&target);
    }

    #[test]
    fn bundle_counts_are_checked_conversions() {
        // ADR-192: a crafted count past usize truncated on
        // 32-bit builds and could match a small bundle.
        let counts = serde_json::json!({ "chats": 4294967297u64, "runs": 2 });
        assert_eq!(
            field_usize(&counts, "chats", "test counts").unwrap(),
            usize::try_from(4294967297u64).unwrap_or(usize::MAX)
        );
        assert_eq!(field_usize(&counts, "runs", "test counts").unwrap(), 2);
        let huge = serde_json::json!({ "chats": u64::MAX });
        match field_usize(&huge, "chats", "test counts") {
            Ok(n) => assert_eq!(n, usize::MAX, "64-bit usize holds u64::MAX exactly"),
            Err(e) => assert_eq!(e.kind, "corrupt_bundle"),
        }
    }

    #[test]
    fn duplicate_keys_in_bundle_lines_fail_closed() {
        // ADR-254: every bundle line parsed into a free-form
        // value, so serde last-wins applied at every level:
        // the first copy of a repeated field was invisible to
        // import while a reader of the raw bundle saw it, and
        // both checksums still verified (the entry checksum
        // covers the collapsed payload, the trailer checksum
        // the raw lines a crafter recomputes).
        let source = temp_root("dup_src");
        seed_workspace(&source);
        // Key-shaped text inside a message stays content.
        append_message(
            &source,
            "chat-alpha",
            &message(ChatRole::User, "{\"path\":\"a\",\"path\":\"b\"}", 1_400),
        )
        .unwrap();
        let (bundle, _) = export_at(&source, true);
        assert!(parse_bundle(&bundle).is_ok(), "clean bundle refused");

        fn rebuild(lines: &[String]) -> String {
            let body: String = lines[..lines.len() - 1]
                .iter()
                .map(|line| format!("{line}\n"))
                .collect();
            let trailer = serde_json::json!({
                "type": "sync_bundle_trailer",
                "entry_count": lines.len() - 2,
                "bundle_checksum": format!("sha256:{}", sha256_hex(body.as_bytes())),
            });
            format!("{body}{}\n", canonical_json(&trailer))
        }
        fn reseal_entry(line: &str) -> String {
            let value: Value = serde_json::from_str(line).unwrap();
            let old = value["checksum"].as_str().unwrap();
            line.replace(old, &entry_checksum(&value["payload"]))
        }
        let base: Vec<String> = bundle.lines().map(str::to_string).collect();
        let find = |needle: &str| {
            base.iter()
                .position(|line| line.contains(needle))
                .unwrap_or_else(|| panic!("no bundle line contains {needle}"))
        };
        let chat = find("\"type\":\"chat\"");
        let run = find("\"type\":\"run\"");
        let manifest = find("\"path\":\"src/main.rs\"");
        // (line index, needle, replacement, reseal entry checksum)
        let cases: Vec<(usize, &str, &str, bool)> = vec![
            // Header: contents off, then on.
            (
                0,
                "\"includes_contents\":true",
                "\"includes_contents\":false,\"includes_contents\":true",
                false,
            ),
            // Header counts: zero chats, then one.
            (0, "\"chats\":1", "\"chats\":0,\"chats\":1", false),
            // Entry envelope: another chat id, then the real one.
            (
                chat,
                "\"id\":\"chat-alpha\"",
                "\"id\":\"chat-evil\",\"id\":\"chat-alpha\"",
                false,
            ),
            // Chat payload: an escaped-spelling title first.
            (
                chat,
                "\"title\":\"Alpha\"",
                "\"tit\\u006ce\":\"Fake\",\"title\":\"Alpha\"",
                false,
            ),
            // Chat message: a safe text, then the real one.
            (
                chat,
                "\"text\":\"hello\"",
                "\"text\":\"safe\",\"text\":\"hello\"",
                false,
            ),
            // Run payload map: recorded spend reset 900 to 0,
            // the ADR-251 shape arriving through import.
            (
                run,
                "\"cost_by_role\":{}",
                "\"cost_by_role\":{\"code\":900,\"code\":0}",
                true,
            ),
            // Manifest payload: another path, then the real one.
            (
                manifest,
                "\"path\":\"src/main.rs\"",
                "\"path\":\"src/evil.rs\",\"path\":\"src/main.rs\"",
                false,
            ),
            // Manifest contents: benign bytes, then the real ones.
            (
                manifest,
                "\"content_base64\":\"",
                "\"content_base64\":\"c2FmZQ==\",\"content_base64\":\"",
                false,
            ),
        ];
        for (index, needle, replacement, reseal) in cases {
            let mut lines = base.clone();
            assert!(lines[index].contains(needle), "case needle {needle}");
            lines[index] = lines[index].replacen(needle, replacement, 1);
            if reseal {
                lines[index] = reseal_entry(&lines[index]);
            }
            let error = parse_bundle(&rebuild(&lines)).unwrap_err();
            assert_eq!(error.kind, "corrupt_bundle", "case {needle}: {error}");
            assert!(
                error.message.contains("duplicate"),
                "case {needle}: {error}"
            );
        }
        // Trailer: a false entry count, then the real one.
        let forged = rebuild(&base).replacen(
            "\"entry_count\":4",
            "\"entry_count\":999,\"entry_count\":4",
            1,
        );
        let error = parse_bundle(&forged).unwrap_err();
        assert_eq!(error.kind, "corrupt_bundle", "{error}");
        assert!(error.message.contains("duplicate"), "{error}");
        cleanup(&source);
    }

    #[test]
    fn over_cap_chat_import_refuses_before_any_write() {
        // ADR-364: a bundle chat whose messages each fit the
        // per-message cap but together pass the conversation
        // cap parsed and inspected clean, then import created
        // its header, append refused at the cap, and every
        // chat sorted before it had already landed: a partial
        // import with no report. A merge whose missing turns
        // push a local thread over the cap did the same to
        // the chats before it. Both shapes now refuse whole
        // before the first write.
        let bundle_with = |chats: &[Conversation]| -> String {
            let header = serde_json::json!({
                "type": "sync_bundle_header",
                "format": SYNC_BUNDLE_FORMAT,
                "schema_version": SYNC_SCHEMA_VERSION,
                "exported_at_ms": 42_000,
                "origin": "crafted",
                "includes_contents": false,
                "counts": {"chats": chats.len(), "runs": 0, "manifest_files": 0},
            });
            let mut lines = vec![canonical_json(&header)];
            for chat in chats {
                let payload = chat_payload(chat).unwrap();
                lines.push(canonical_json(&serde_json::json!({
                    "type": "chat",
                    "id": chat.id,
                    "checksum": entry_checksum(&payload),
                    "payload": payload,
                })));
            }
            let body: String = lines.iter().map(|line| format!("{line}\n")).collect();
            let trailer = serde_json::json!({
                "type": "sync_bundle_trailer",
                "entry_count": chats.len(),
                "bundle_checksum": format!("sha256:{}", sha256_hex(body.as_bytes())),
            });
            format!("{body}{}\n", canonical_json(&trailer))
        };
        let big_chat = |id: &str, fill: char, turns: usize, start_ms: u64| -> Conversation {
            let mut chat = Conversation::new(id.to_string(), "Big".to_string(), None);
            chat.created_ms = 1_000;
            chat.messages = (0..turns)
                .map(|index| {
                    message(
                        ChatRole::User,
                        &fill.to_string().repeat(1_000_000),
                        start_ms + index as u64,
                    )
                })
                .collect();
            chat
        };
        let mut good = Conversation::new("chat-a-good".to_string(), "Good".to_string(), None);
        good.created_ms = 1_000;
        good.messages = vec![message(ChatRole::User, "hi", 1_100)];

        // New chat over the cap beside a good chat sorted
        // before it: parse, inspect, and import all refuse,
        // and the good chat never lands.
        let target = temp_root("over_cap_dst");
        let bundle = bundle_with(&[good.clone(), big_chat("chat-z-huge", 'a', 17, 1_100)]);
        // Inspect shares the parse boundary, so it refuses
        // the same bundle instead of verifying a chat that
        // could never land.
        assert!(inspect_bundle(&bundle).is_err());
        let error = import_bundle(&target, &bundle, &ImportOptions::default()).unwrap_err();
        assert!(error.message.contains("cap"), "{}", error.message);
        assert!(
            list_conversations(&target).conversations.is_empty(),
            "partial import landed"
        );
        assert!(!chats_dir(&target).join("chat-z-huge.jsonl").exists());

        // Merge over the cap: each side fits alone, together
        // they do not. The local thread stays byte-identical
        // and the good chat in the same bundle never lands.
        let local = big_chat("chat-merged", 'b', 9, 1_100);
        let header = Conversation {
            messages: Vec::new(),
            ..local.clone()
        };
        create_conversation(&target, &header).unwrap();
        append_messages(&target, "chat-merged", &local.messages).unwrap();
        let local_path = chats_dir(&target).join("chat-merged.jsonl");
        let before = std::fs::read(&local_path).unwrap();
        let bundle = bundle_with(&[good.clone(), big_chat("chat-merged", 'c', 9, 2_100)]);
        // Each side fits alone; the refusal below is the
        // merge preflight, named by its nothing-imported
        // statement, not the parse boundary.
        let error = import_bundle(&target, &bundle, &ImportOptions::default()).unwrap_err();
        assert!(error.message.contains("cap"), "{}", error.message);
        assert!(
            error.message.contains("Nothing was imported"),
            "{}",
            error.message
        );
        assert_eq!(std::fs::read(&local_path).unwrap(), before);
        assert!(!chats_dir(&target).join("chat-a-good.jsonl").exists());

        // Survivor: the good chat alone imports as before.
        let bundle = bundle_with(&[good]);
        let report = import_bundle(&target, &bundle, &ImportOptions::default()).unwrap();
        assert_eq!(report.chats_added, 1);
        cleanup(&target);
    }

    #[test]
    fn import_past_conversation_file_cap_refuses_before_any_write() {
        // The conversation file-count cap bounded listing and
        // the bundle header, but nothing judged the target:
        // importing two new chats into a workspace holding
        // 999 conversation files landed both at success, and
        // listing then truncated to the first 1,000 by name,
        // hiding a thread the import had just reported added.
        // A direct create past the cap did the same. Both now
        // refuse before any write, and an import that lands
        // exactly at the cap still binds.
        let target = temp_root("file_cap_dst");
        let dir = chats_dir(&target);
        std::fs::create_dir_all(&dir).unwrap();
        for index in 0..CONVERSATION_MAX_FILES - 1 {
            std::fs::write(dir.join(format!("chat-seed-{index:04}.jsonl")), "").unwrap();
        }
        let chat = |id: &str| {
            let mut chat = Conversation::new(id.to_string(), "Cap".to_string(), None);
            chat.created_ms = 1_000;
            chat.messages = vec![message(ChatRole::User, "hi", 1_100)];
            chat
        };
        let chats = vec![chat("chat-new-a"), chat("chat-new-b")];
        let record = RunRecord::new("run-file-cap", "build the thing", "code");
        let header = serde_json::json!({
            "type": "sync_bundle_header",
            "format": SYNC_BUNDLE_FORMAT,
            "schema_version": SYNC_SCHEMA_VERSION,
            "exported_at_ms": 42_000,
            "origin": "crafted",
            "includes_contents": false,
            "counts": {"chats": chats.len(), "runs": 1, "manifest_files": 0},
        });
        let mut lines = vec![canonical_json(&header)];
        for chat in &chats {
            let payload = chat_payload(chat).unwrap();
            lines.push(canonical_json(&serde_json::json!({
                "type": "chat",
                "id": chat.id,
                "checksum": entry_checksum(&payload),
                "payload": payload,
            })));
        }
        let payload = run_payload(&record).unwrap();
        lines.push(canonical_json(&serde_json::json!({
            "type": "run",
            "id": record.run_id,
            "checksum": entry_checksum(&payload),
            "payload": payload,
        })));
        let body: String = lines.iter().map(|line| format!("{line}\n")).collect();
        let trailer = serde_json::json!({
            "type": "sync_bundle_trailer",
            "entry_count": lines.len() - 1,
            "bundle_checksum": format!("sha256:{}", sha256_hex(body.as_bytes())),
        });
        let bundle = format!("{body}{}\n", canonical_json(&trailer));

        let error = import_bundle(&target, &bundle, &ImportOptions::default()).unwrap_err();
        assert!(error.message.contains("cap"), "{}", error.message);
        assert!(
            error.message.contains("Nothing was imported"),
            "{}",
            error.message
        );
        assert!(!dir.join("chat-new-a.jsonl").exists());
        assert!(!dir.join("chat-new-b.jsonl").exists());
        assert!(!record_path(&target, "run-file-cap").exists());

        // Survivor: one seed fewer and the same bundle lands
        // exactly at the cap, run included.
        std::fs::remove_file(dir.join("chat-seed-0000.jsonl")).unwrap();
        let report = import_bundle(&target, &bundle, &ImportOptions::default()).unwrap();
        assert_eq!(report.chats_added, 2);
        assert_eq!(report.runs_added, 1);
        assert_eq!(
            std::fs::read_dir(&dir).unwrap().count(),
            CONVERSATION_MAX_FILES
        );

        // A direct create at the cap refuses by name instead
        // of landing a thread listing would hide.
        let extra = Conversation::new("chat-one-too-many".to_string(), "Cap".to_string(), None);
        let error = create_conversation(&target, &extra).unwrap_err();
        assert!(error.contains("cap"), "{error}");
        assert!(!dir.join("chat-one-too-many.jsonl").exists());
        cleanup(&target);
    }

    #[test]
    fn bundle_run_count_past_registry_scan_cap_refuses_at_parse() {
        // The bundle header capped chats and manifest files
        // but not runs: a crafted header counting 100,001
        // runs, one past the registry scan bound an honest
        // export enforces, fell through to the checksum
        // instead of refusing by name, and a checksum-valid
        // bundle that size would import records the registry
        // listing then scans past in readdir order, hiding
        // runs the report called added. Parse and inspect
        // now refuse the count before any entry is read.
        let mut bundle = crafted_bundle(Vec::new(), false);
        bundle = bundle.replacen("\"runs\":0", "\"runs\":100001", 1);
        let error = parse_bundle(&bundle).unwrap_err();
        assert!(error.message.contains("run cap"), "error: {error}");
        assert!(inspect_bundle(&bundle).is_err());
    }

    #[test]
    fn secret_shaped_contents_omitted_and_payloads_warned_without_stating_values() {
        // ADR-611: the denylist judges names, so a secret
        // inside an innocently named file, chat, or run used
        // to travel silently in a plaintext bundle. Embedded
        // contents carrying a high-confidence secret shape
        // are now omitted (manifest-only, stated); chat/run
        // payloads are named in the report warnings. The
        // secret value itself is never stated anywhere.
        let source = temp_root("secret_shape_src");
        seed_workspace(&source);
        let pem =
            "-----BEGIN PRIVATE KEY-----\nZmFrZS1rZXktbWF0ZXJpYWw=\n-----END PRIVATE KEY-----\n";
        std::fs::write(source.join("config.txt"), pem).unwrap();
        let gh = format!("ghp_{}", "A1".repeat(18));
        std::fs::write(source.join("notes.txt"), format!("token {gh}\n")).unwrap();
        let placeholder = format!("sk-example{}", "x".repeat(28));
        std::fs::write(
            source.join("placeholder.txt"),
            format!("key = {placeholder}\n"),
        )
        .unwrap();
        let aws = format!("AKIA{}", "1234567890ABCDEF");
        append_message(
            &source,
            "chat-alpha",
            &message(ChatRole::User, &format!("my key is {aws}"), 1_400),
        )
        .unwrap();

        let (bundle, report) = export_at(&source, true);
        // Neither the plain secret nor its base64 travels.
        assert!(!bundle.contains("PRIVATE KEY"), "PEM header travelled");
        assert!(!bundle.contains(&base64_encode(pem.as_bytes())));
        assert!(!bundle.contains(&gh), "github-shaped token travelled");
        assert!(
            !bundle.contains(&base64_encode(format!("token {gh}\n").as_bytes())),
            "github-shaped token travelled base64-encoded"
        );
        // The placeholder shape is not a secret: it travels.
        assert!(bundle.contains(&base64_encode(format!("key = {placeholder}\n").as_bytes())));
        assert!(
            report
                .content_omitted
                .iter()
                .any(|line| line.starts_with("config.txt:") && line.contains("secret-shaped")),
            "omissions: {:?}",
            report.content_omitted
        );
        assert!(
            report
                .content_omitted
                .iter()
                .any(|line| line.starts_with("notes.txt:") && line.contains("secret-shaped")),
            "omissions: {:?}",
            report.content_omitted
        );
        let doc = serde_json::to_value(&report).unwrap();
        let warnings = doc["secret_shaped_warnings"].to_string();
        assert!(warnings.contains("chat-alpha"), "warnings: {warnings}");
        assert!(!warnings.contains(&aws), "warning stated the secret value");
        assert_eq!(doc["encryption"], "none");
        assert!(
            doc["plaintext_warning"]
                .as_str()
                .unwrap()
                .contains("not encrypted and not authenticated"),
            "warning: {doc}"
        );
        cleanup(&source);
    }

    #[test]
    fn inspect_and_import_reports_state_plaintext_and_secret_shapes() {
        // ADR-611: inspect/import inherit the same exact
        // warning, and a bundle carrying secret-shaped chat
        // material is named on the receiving side too. An
        // old plaintext bundle (the pre-ADR-611 shape, no
        // warning fields inside the file) still imports.
        let source = temp_root("warn_src");
        let target = temp_root("warn_dst");
        seed_workspace(&source);
        let aws = format!("AKIA{}", "1234567890ABCDEF");
        append_message(
            &source,
            "chat-alpha",
            &message(ChatRole::User, &format!("key {aws}"), 1_400),
        )
        .unwrap();
        let (bundle, _) = export_at(&source, false);

        let inspect = serde_json::to_value(inspect_bundle(&bundle).unwrap()).unwrap();
        assert_eq!(inspect["encryption"], "none");
        assert!(inspect["plaintext_warning"]
            .as_str()
            .unwrap()
            .contains("not encrypted and not authenticated"));
        assert!(inspect["secret_shaped_warnings"]
            .to_string()
            .contains("chat-alpha"));
        assert!(!inspect.to_string().contains(&aws.replace("AKIA", "AKIA ")));

        let import = serde_json::to_value(
            import_bundle(&target, &bundle, &ImportOptions::default()).unwrap(),
        )
        .unwrap();
        assert_eq!(import["encryption"], "none");
        assert!(import["plaintext_warning"]
            .as_str()
            .unwrap()
            .contains("reseal the checksums"));
        assert!(import["secret_shaped_warnings"]
            .to_string()
            .contains("chat-alpha"));
        cleanup(&source);
        cleanup(&target);
    }

    #[test]
    fn hostile_secret_shapes_never_enter_the_bundle() {
        // ADR-611 proof: seeded secrets under hostile name
        // shapes (nested, case-folded, compound, denied
        // directory, symlink alias, hardlink alias) never
        // enter the bundle plain or base64-encoded, with
        // contents opted in.
        let source = temp_root("hostile_secret_src");
        seed_workspace(&source);
        let marker = "seeded-secret-marker-526";
        for rel in [
            ".env",
            // Case-folded shape in its own directory: a
            // sibling `.ENV` beside `.env` is the same file
            // on a case-insensitive filesystem (Windows CI,
            // ADR-613), so the fold proof seeds it where it
            // stays a distinct file on every platform.
            "folded/.ENV",
            "sub/.env.local",
            "prod-credentials.json",
            "my-secrets.yaml",
            ".ssh/id_ed25519",
            "certs/server.pem",
            "keys/api-key.txt",
        ] {
            let path = source.join(rel);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(&path, format!("{marker}\n")).unwrap();
        }
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(source.join(".env"), source.join("innocent-link.txt"))
                .unwrap();
            // A hardlink alias has an innocent name and the
            // secret's bytes; only the content scan stops it.
            std::fs::write(
                source.join(".env"),
                "-----BEGIN PRIVATE KEY-----\nZmFrZQ==\n-----END PRIVATE KEY-----\n",
            )
            .unwrap();
            std::fs::hard_link(source.join(".env"), source.join("innocent-hardlink.txt")).unwrap();
        }
        let (bundle, report) = export_at(&source, true);
        assert!(!bundle.contains(marker), "seeded secret travelled");
        assert!(
            !bundle.contains(&base64_encode(format!("{marker}\n").as_bytes())),
            "seeded secret travelled base64-encoded"
        );
        assert!(!bundle.contains("PRIVATE KEY"), "hardlinked PEM travelled");
        for denied in [
            ".env",
            "folded/.ENV",
            "prod-credentials.json",
            "my-secrets.yaml",
        ] {
            assert!(
                report.denied_paths.iter().any(|path| path == denied),
                "{denied} not stated denied: {:?}",
                report.denied_paths
            );
        }
        cleanup(&source);
    }

    #[test]
    fn resealed_tamper_and_old_replay_are_stated_not_authenticated() {
        // ADR-611 honesty pin: checksums are unkeyed, so an
        // editor who reseals entry + trailer checksums
        // produces a bundle that imports; the report must
        // state that instead of implying authentication.
        // Replaying an older bundle after a newer one never
        // regresses the merged thread.
        let source = temp_root("replay_src");
        let target = temp_root("replay_dst");
        seed_workspace(&source);
        let (old_bundle, _) = export_at(&source, false);
        append_message(
            &source,
            "chat-alpha",
            &message(ChatRole::User, "newer turn", 1_400),
        )
        .unwrap();
        let (new_bundle, _) = export_at(&source, false);
        import_bundle(&target, &new_bundle, &ImportOptions::default()).unwrap();
        let replay = import_bundle(&target, &old_bundle, &ImportOptions::default()).unwrap();
        assert!(!replay.changed, "old replay changed state: {replay:?}");
        let chat = load_conversation(&target, "chat-alpha").unwrap();
        assert_eq!(chat.messages.len(), 4);

        // Resealed tamper: edited chat text with both
        // checksums recomputed imports into a fresh target,
        // and the import report states the reseal fact.
        let fresh = temp_root("reseal_dst");
        let mut lines: Vec<Value> = old_bundle
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();
        let entry = lines
            .iter_mut()
            .find(|entry| entry["type"] == "chat")
            .unwrap();
        entry["payload"]["messages"][1]["text"] = Value::String("tampered".to_string());
        entry["checksum"] = Value::String(entry_checksum(&entry["payload"]));
        let body: String = lines[..lines.len() - 1]
            .iter()
            .map(|line| format!("{}\n", canonical_json(line)))
            .collect();
        let last = lines.len() - 1;
        lines[last]["bundle_checksum"] =
            Value::String(format!("sha256:{}", sha256_hex(body.as_bytes())));
        let forged = format!("{body}{}\n", canonical_json(&lines[last]));
        let report = import_bundle(&fresh, &forged, &ImportOptions::default()).unwrap();
        let doc = serde_json::to_value(&report).unwrap();
        assert!(
            doc["plaintext_warning"]
                .as_str()
                .unwrap()
                .contains("reseal the checksums"),
            "warning: {doc}"
        );
        cleanup(&source);
        cleanup(&target);
        cleanup(&fresh);
    }
}
