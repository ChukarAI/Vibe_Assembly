//! Deterministic hash-anchored source patching.
//!
//! # Design note - relationship to the upstream reference
//!
//! In the upstream (`oh-my-pi`, Rust, crate `pi-edit` "hashline" mode) the
//! 4-hex tag is a **whole-file staleness assertion** produced by XXH32, and
//! individual blocks are addressed by **line number plus a tree-sitter AST**.
//! Block lowering parses against the tagged snapshot, never the live file.
//!
//! This module implements the anchoring behaviour the Vibe Assembly wave
//! requires - patches target **per-block hashes**, never raw line numbers -
//! using two deliberate substitutions, both forced by the local environment:
//!
//! * **FNV-1a instead of XXH32.** `xxhash-rust` is not in the local cargo
//!   cache and the network is heavily throttled; the spec explicitly permits
//!   FNV-1a. It is a 64-bit digest rather than a 16-bit tag, so it carries far
//!   more collision headroom than upstream's 4-hex tag.
//! * **Indentation-scoped blocks instead of tree-sitter.** ~55 grammar crates
//!   are unavailable offline. Blocks are derived from brace/indent structure,
//!   which handles Rust well and degrades predictably elsewhere.
//!
//! The two properties that matter most are preserved from upstream and are
//! enforced strictly:
//!
//! 1. **Drift is detected, never assumed.** If the file changed since hashing,
//!    a patch fails unless a *single-hop structural rebase* applies.
//! 2. **Ambiguity is a hard rejection.** A target hash matching more than one
//!    block is an error, never a guess. Upstream has a test asserting exactly
//!    this: *"even the correctly shifted anchor on repeated content rejects."*

use serde::{Deserialize, Serialize};

use crate::session::fnv1a64;

/// A contiguous slice of a source file.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Block {
    /// 1-based inclusive line range.
    pub start_line: usize,
    pub end_line: usize,
    /// Deterministic hash of the block's normalized text.
    pub hash: u64,
    /// First line's trimmed text - used to re-identify a block after drift.
    pub signature: String,
}

impl Block {
    pub fn line_count(&self) -> usize {
        self.end_line.saturating_sub(self.start_line) + 1
    }
}

/// Normalize a line for hashing: strip trailing whitespace and a BOM/CR.
fn normalize_line(line: &str) -> &str {
    line.trim_end_matches([' ', '\t', '\r'])
}

/// Normalized whole-file text, used by the repeated-anchor guard.
fn normalized_source(source: &str) -> String {
    source
        .lines()
        .map(|l| l.trim())
        .collect::<Vec<_>>()
        .join("\n")
}

/// Normalized body of one block.
fn normalized_block_body(source: &str, block: &Block) -> String {
    let lines: Vec<&str> = source.lines().collect();
    if block.start_line == 0 || block.end_line > lines.len() || block.start_line > block.end_line {
        return String::new();
    }
    lines[block.start_line - 1..block.end_line]
        .iter()
        .map(|l| l.trim())
        .collect::<Vec<_>>()
        .join("\n")
}

/// Count non-overlapping occurrences of `needle` in `haystack`.
fn occurrences(haystack: &str, needle: &str) -> usize {
    if needle.is_empty() || needle.len() > haystack.len() {
        return 0;
    }
    haystack.match_indices(needle).count()
}

/// Hash a block's normalized content. Leading indentation is *preserved*
/// because it is semantic in Rust; trailing whitespace is not.
pub fn hash_block(lines: &[&str]) -> u64 {
    let mut buf = String::with_capacity(lines.len() * 32);
    for line in lines {
        buf.push_str(normalize_line(line));
        buf.push('\n');
    }
    fnv1a64(buf.as_bytes())
}

/// Hash an entire file's normalized content.
/// Ported from oh-my-pi's whole-file staleness assertion (XXH32 -> 64-bit FNV-1a).
pub fn hash_file(source: &str) -> u64 {
    let mut buf = String::with_capacity(source.len());
    for line in source.lines() {
        buf.push_str(normalize_line(line));
        buf.push('\n');
    }
    fnv1a64(buf.as_bytes())
}

/// Check if a line opens a multi-line raw string literal, returning the expected closer.
fn detect_raw_string_open(line: &str) -> Option<&'static str> {
    if let Some(pos) = line.find("r##\"") {
        if !line[pos + 4..].contains("\"##") {
            return Some("\"##");
        }
    } else if let Some(pos) = line.find("r#\"") {
        if !line[pos + 3..].contains("\"#") {
            return Some("\"#");
        }
    } else if let Some(pos) = line.find("r\"") {
        if !line[pos + 2..].contains('"') {
            return Some("\"");
        }
    }
    None
}

/// Split `source` into semantic blocks.
///
/// A block starts at a line with lower indentation than its predecessor (a
/// scope boundary) and runs to the line before the next such boundary. This
/// approximates the AST segmentation the upstream obtains from tree-sitter
/// without the grammar dependency.
pub fn segment_blocks(source: &str) -> Vec<Block> {
    let lines: Vec<&str> = source.lines().collect();
    if lines.is_empty() {
        return Vec::new();
    }

    let mut in_block_comment = false;
    let mut raw_string_closer: Option<&'static str> = None;

    let mut indents: Vec<usize> = Vec::with_capacity(lines.len());
    for line in &lines {
        let trimmed = line.trim_start();
        if trimmed.is_empty() {
            indents.push(usize::MAX);
            continue;
        }

        // Multi-line block comment tracking
        if in_block_comment {
            if line.contains("*/") {
                in_block_comment = false;
            }
            indents.push(usize::MAX);
            continue;
        } else if trimmed.starts_with("/*") && !line.contains("*/") {
            in_block_comment = true;
            indents.push(usize::MAX);
            continue;
        }

        // Multi-line raw string tracking (e.g. r#"..."# or r"...")
        if let Some(closer) = raw_string_closer {
            if line.contains(closer) {
                raw_string_closer = None;
            }
            indents.push(usize::MAX);
            continue;
        } else if let Some(closer) = detect_raw_string_open(line) {
            raw_string_closer = Some(closer);
        }

        // Single-line comments, doc comments, block comment continuations
        if trimmed.starts_with("//") || trimmed.starts_with("/*") || trimmed.starts_with('*') {
            indents.push(usize::MAX);
            continue;
        }

        // A closing brace/bracket/paren dedents to column 0, which would otherwise open a
        // new block and orphan it from the body it terminates. Braces are part
        // of the scope they close, so give them the body's depth.
        if trimmed.starts_with('}') || trimmed.starts_with(')') || trimmed.starts_with(']') {
            indents.push(usize::MAX);
            continue;
        }

        indents.push(line.len() - trimmed.len());
    }

    let mut starts: Vec<usize> = vec![0];
    for i in 1..lines.len() {
        let cur = indents[i];
        let prev = indents[i - 1];
        if cur != usize::MAX && cur < prev {
            starts.push(i);
        }
    }

    let mut blocks = Vec::new();
    for (n, &start) in starts.iter().enumerate() {
        let end = starts.get(n + 1).map_or(lines.len(), |&next| next) - 1;
        let slice = &lines[start..=end.min(lines.len() - 1)];
        blocks.push(Block {
            start_line: start + 1,
            end_line: end + 1,
            hash: hash_block(slice),
            signature: slice
                .first()
                .map(|l| l.trim().to_string())
                .unwrap_or_default(),
        });
    }
    blocks
}

/// Find every block in `source` whose hash equals `hash`.
pub fn find_blocks_by_hash(source: &str, hash: u64) -> Vec<Block> {
    segment_blocks(source)
        .into_iter()
        .filter(|b| b.hash == hash)
        .collect()
}

/// Compute the hashes of a file once, for a batch of patch targets.
pub fn hash_all_blocks(source: &str) -> Vec<Block> {
    segment_blocks(source)
}

/// Render a block hash the way a UI or prompt would display it.
pub fn short_hash(hash: u64) -> String {
    format!("{:04X}", (hash >> 48) as u16)
}

/// Default byte budget for a blocks document (ADR-640), the
/// same 8192 every other default agent-facing document
/// carries since ADR-630.
pub const BLOCKS_DOCUMENT_MAX_BYTES: usize = 8192;

/// Bound one blocks document to BLOCKS_DOCUMENT_MAX_BYTES
/// pretty-printed bytes by default (ADR-640). Listing every
/// block of a large file was the largest remaining default
/// agent-facing document in the tree (1,024,984 MCP text
/// bytes on this repo's largest source file, census wave
/// 555): the discovery step before patching taxed an outer
/// agent's context with thousands of hashes it mostly never
/// patches. The document is either the bare row array (MCP)
/// or an object carrying the rows under `blocks` (CLI); a
/// document already inside the budget is returned unchanged,
/// byte-identical. A larger one keeps the longest prefix of
/// rows in file order that fits (a first row too large whole
/// keeps its identity plus the longest signature prefix),
/// states the file identity passed in `identity` (merged
/// only into the bounded shape), the block total, and how
/// many rows are shown, and counts every shed row (and shed
/// signature bytes) in `document_omitted`, with the
/// unbounded size in `document_full_bytes` and the exact
/// full retrieval named in `document_full`, so a cold agent
/// never reads a bounded list as the whole file or guesses
/// how to get the rest. An explicit full read never calls
/// this; it is the caller's own budget decision and stays
/// exact.
pub fn bounded_blocks_document(
    document: serde_json::Value,
    identity: serde_json::Value,
    full_retrieval: &str,
) -> serde_json::Value {
    let pretty_len = |value: &serde_json::Value| {
        serde_json::to_string_pretty(value).map_or(usize::MAX, |text| text.len())
    };
    let full_bytes = pretty_len(&document);
    if full_bytes <= BLOCKS_DOCUMENT_MAX_BYTES {
        return document;
    }
    let rows: Vec<serde_json::Value> = match &document {
        serde_json::Value::Array(rows) => rows.clone(),
        serde_json::Value::Object(object) => object
            .get("blocks")
            .and_then(|blocks| blocks.as_array())
            .cloned()
            .unwrap_or_default(),
        _ => return document,
    };
    let total = rows.len();
    // Placeholder accounting at its widest (the totals), so
    // the exact counts written after selection can only
    // shrink the document, never push it back over.
    let candidate = |shown_rows: Vec<serde_json::Value>, signature_dropped: usize| {
        let mut doc = match &document {
            serde_json::Value::Object(object) => {
                let mut object = object.clone();
                object.insert("blocks".to_string(), serde_json::Value::Array(shown_rows));
                serde_json::Value::Object(object)
            }
            _ => serde_json::json!({ "blocks": shown_rows }),
        };
        if let (Some(object), Some(identity)) = (doc.as_object_mut(), identity.as_object()) {
            for (key, value) in identity {
                object.entry(key.clone()).or_insert_with(|| value.clone());
            }
        }
        let mut omitted = serde_json::json!({
            "blocks": { "dropped": total, "unit": "items" },
        });
        if signature_dropped > 0 {
            omitted["signature"] =
                serde_json::json!({ "dropped": signature_dropped, "unit": "bytes" });
        }
        doc["blocks_total"] = serde_json::json!(total);
        doc["blocks_shown"] = serde_json::json!(total);
        doc["document_budget_bytes"] = serde_json::json!(BLOCKS_DOCUMENT_MAX_BYTES);
        doc["document_full_bytes"] = serde_json::json!(full_bytes);
        doc["document_full"] = serde_json::json!(full_retrieval);
        doc["document_omitted"] = omitted;
        doc
    };
    // Longest row prefix in file order that fits.
    let (mut lo, mut hi) = (0usize, total);
    while lo < hi {
        let mid = (lo + hi).div_ceil(2);
        if pretty_len(&candidate(rows[..mid].to_vec(), 0)) <= BLOCKS_DOCUMENT_MAX_BYTES {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    let mut shown = lo;
    let mut signature_dropped = 0usize;
    let mut shown_rows: Vec<serde_json::Value> = rows[..shown].to_vec();
    if shown == 0 && total > 0 {
        // One row alone passes the budget (a very long first
        // line): keep the first block's identity beside the
        // longest signature prefix that fits, shed signature
        // bytes counted, never silent.
        if let Some(signature) = rows[0]
            .get("signature")
            .and_then(|value| value.as_str())
            .map(str::to_string)
        {
            let with_prefix = |keep: usize| {
                let mut row = rows[0].clone();
                row["signature"] = serde_json::json!(&signature[..keep]);
                candidate(vec![row], signature.len() - keep)
            };
            let (mut keep_lo, mut keep_hi) = (0usize, signature.len());
            while keep_lo < keep_hi {
                let mid = (keep_lo + keep_hi).div_ceil(2);
                let mut end = mid;
                while end > 0 && !signature.is_char_boundary(end) {
                    end -= 1;
                }
                if pretty_len(&with_prefix(end)) <= BLOCKS_DOCUMENT_MAX_BYTES {
                    keep_lo = mid;
                } else {
                    keep_hi = mid - 1;
                }
            }
            let mut end = keep_lo;
            while end > 0 && !signature.is_char_boundary(end) {
                end -= 1;
            }
            let mut row = rows[0].clone();
            row["signature"] = serde_json::json!(&signature[..end]);
            signature_dropped = signature.len() - end;
            shown_rows = vec![row];
            shown = 1;
        }
    }
    let mut doc = candidate(shown_rows, signature_dropped);
    doc["blocks_shown"] = serde_json::json!(shown);
    doc["document_omitted"]["blocks"]["dropped"] = serde_json::json!(total - shown);
    doc
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PatchError {
    /// No block in the file carries this hash.
    NotFound { hash: u64 },
    /// More than one block carries this hash - refuse rather than guess.
    Ambiguous { hash: u64, count: usize },
    /// The file drifted since hashing and no single-hop rebase applies.
    Stale {
        expected_line: usize,
        actual_line: usize,
    },
    /// The replacement is empty and the caller demanded an insertion.
    EmptyReplacement,
    /// The block bounds are inconsistent with the file.
    MalformedRange {
        start: usize,
        end: usize,
        lines: usize,
    },
    /// A 1-hop rebase was attempted but the enclosing context changed.
    ContextMismatch { expected: String, actual: String },
    /// Whole file drifted since discovery - external modification detected (oh-my-pi).
    FileDrifted { expected: u64, actual: u64 },
    /// Structural recovery found more than one block with the same normalized
    /// body. Even a correctly shifted anchor is rejected on repeated content.
    AmbiguousRepeatedAnchor { signature: String, count: usize },
    /// A fallback edit tier (ADR-088) matched more than once:
    /// uniqueness is required at every tier, so the occurrence
    /// count is the error, never a guess.
    AmbiguousFallback { tier: &'static str, count: usize },
    /// The patch would leave the file with unbalanced delimiters
    /// (ADR-109): the coder opened a block it never closed.
    UnbalancedDelimiters { detail: String },
    /// The edit-time compile check rejected the patch and the
    /// file was rolled back (ADR-130); detail carries the
    /// compiler evidence.
    EditRejected { detail: String },
    /// A hashline anchor (ADR-145) does not match the live
    /// file: the claimed `line#HASH` is stale, drifted, or
    /// invented. `nearest` carries the remediation — the
    /// current anchored lines around the claimed line (and
    /// where the claimed hash actually lives now, when it
    /// lives anywhere) — so the coder can re-anchor from
    /// evidence instead of guessing again. The file was not
    /// changed.
    AnchorMismatch { anchor: String, nearest: String },
}

impl std::fmt::Display for PatchError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            PatchError::NotFound { hash } => write!(
                f,
                "no block with hash {} ({}) in the file - it may have been edited; fix: re-target a block hash from the current slice, the file was not changed",
                short_hash(*hash),
                hash
            ),
            PatchError::Ambiguous { hash, count } => write!(
                f,
                "hash {} matches {count} blocks - refusing to guess; add context to disambiguate",
                short_hash(*hash)
            ),
            PatchError::Stale {
                expected_line,
                actual_line,
            } => write!(
                f,
                "anchor drifted: expected line {expected_line}, found at {actual_line}; fix: use the block hash from the current slice"
            ),
            PatchError::EmptyReplacement => write!(f, "replacement text is empty; fix: send the complete replacement block text"),
            PatchError::MalformedRange { start, end, lines } => write!(
                f,
                "block range {start}-{end} is outside the file ({lines} lines); fix: target a block inside the shown slice"
            ),
            PatchError::ContextMismatch { expected, actual } => write!(
                f,
                "enclosing context changed: expected `{expected}`, found `{actual}` - refusing to rebase; fix: re-read the shown block and patch its current text"
            ),
            PatchError::FileDrifted { expected, actual } => write!(
                f,
                "whole file drifted since discovery: expected hash {expected:#018x}, found {actual:#018x}; fix: patch against the current slice hashes, the file was not changed"
            ),
            PatchError::AmbiguousRepeatedAnchor { signature, count } => write!(
                f,
                "repeated anchor `{signature}` appears {count} times - structurally shifted anchor rejected; fix: include surrounding lines so the anchor is unique"
            ),
            PatchError::AmbiguousFallback { tier, count } => write!(
                f,
                "edit anchor matches {count} times at the {tier} tier - refusing to guess; add context to disambiguate"
            ),
            PatchError::EditRejected { detail } => write!(f, "{detail}"),
            PatchError::AnchorMismatch { anchor, nearest } => write!(
                f,
                "hashline anchor {anchor} does not match the current file - it is stale, drifted, or invented; the file was not changed. Nearest current anchored lines:\n{nearest}\nfix: re-send the edit using the exact line#HASH anchors shown above"
            ),
            PatchError::UnbalancedDelimiters { detail } => write!(
                f,
                "patch leaves the file with unbalanced delimiters ({detail}) - close every block you open; the patch was not applied"
            ),
        }
    }
}

impl std::error::Error for PatchError {}

/// A patch instruction targeting a block by hash.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PatchOp {
    pub target_hash: u64,
    pub replacement: String,
    /// Whole-file hash at discovery time. If set, catches external file drift
    /// before block resolution (ported from oh-my-pi).
    pub expected_file_hash: Option<u64>,
    /// Optional exact old-text anchor (ADR-088): the text the
    /// model believes it is replacing. Only consulted when the
    /// hash does not resolve — exact anchor, then
    /// typographic-normalized, then trailing-whitespace-
    /// insensitive line match, uniqueness required at each tier.
    #[serde(default)]
    pub anchor: Option<String>,
}

/// Which edit tier resolved a patch (ADR-088), recorded in the
/// event log so a fallback application is never silent.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EditTier {
    /// Exact hash match: the hash contract, unchanged.
    ExactHash,
    /// Exact old-text anchor, unique in the file.
    ExactAnchor,
    /// Block re-identified by its recorded opening signature.
    ExactSignature,
    /// Anchor matched after typographic normalization (curly
    /// quotes to straight, en/em dashes to hyphen, non-breaking
    /// space to space), unique.
    Typographic,
    /// Anchor matched line-by-line ignoring trailing
    /// whitespace, unique.
    TrailingWhitespace,
}

impl EditTier {
    pub fn as_str(&self) -> &'static str {
        match self {
            EditTier::ExactHash => "exact_hash",
            EditTier::ExactAnchor => "exact_anchor",
            EditTier::ExactSignature => "exact_signature",
            EditTier::Typographic => "typographic",
            EditTier::TrailingWhitespace => "trailing_whitespace",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ApplyOutcome {
    /// Applied directly; the block was where the hash said.
    Direct {
        block: Block,
        recovery: Option<RecoveryKind>,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RecoveryKind {
    /// The block moved; a single uniform line offset was applied.
    LineShift { offset: isize },
    /// The block was re-identified by its opening signature after drift.
    SignatureMatch,
}

/// Net delimiter counts ({}, (), []) outside strings and
/// comments. Approximate by design: char literals and raw
/// strings are handled, lifetimes are not mistaken for chars.
fn delimiter_balance(source: &str) -> [i64; 3] {
    let chars: Vec<char> = source.chars().collect();
    let mut balance = [0i64; 3];
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        let next = chars.get(i + 1).copied().unwrap_or('\0');
        if c == '/' && next == '/' {
            while i < chars.len() && chars[i] != '\n' {
                i += 1;
            }
            continue;
        }
        if c == '/' && next == '*' {
            i += 2;
            while i + 1 < chars.len() && !(chars[i] == '*' && chars[i + 1] == '/') {
                i += 1;
            }
            i += 2;
            continue;
        }
        if c == '"' {
            i += 1;
            while i < chars.len() {
                if chars[i] == '\\' {
                    i += 2;
                    continue;
                }
                if chars[i] == '"' {
                    break;
                }
                i += 1;
            }
            i += 1;
            continue;
        }
        if c == '\'' {
            // Char literal ('x', '\n', '\u{..}') vs lifetime ('a).
            let is_char = next == '\\' || (i + 2 < chars.len() && chars[i + 2] == '\'');
            if is_char {
                i += 1;
                while i < chars.len() && chars[i] != '\'' {
                    if chars[i] == '\\' {
                        i += 1;
                    }
                    i += 1;
                }
                i += 1;
                continue;
            }
        }
        match c {
            '{' => balance[0] += 1,
            '}' => balance[0] -= 1,
            '(' => balance[1] += 1,
            ')' => balance[1] -= 1,
            '[' => balance[2] += 1,
            ']' => balance[2] -= 1,
            _ => {}
        }
        i += 1;
    }
    balance
}

/// ADR-109: reject a patch that unbalances a previously
/// balanced file, before it reaches disk. Live dogfood: the
/// coder turned a match arm into `{ if list { return ...; }
/// run_eval_command(...),` and never closed the arm brace —
/// verification caught it minutes later, the debug model then
/// timed out, and the run died. The same check at patch time
/// costs microseconds and re-prompts with the exact problem.
/// Files that were already unbalanced (mid-edit, non-code)
/// are left alone: only a balanced-to-unbalanced transition
/// is rejected.
fn check_delimiter_balance(
    before: &str,
    after: String,
    target: Option<&Block>,
) -> Result<String, PatchError> {
    let before_balance = delimiter_balance(before);
    let balance = delimiter_balance(&after);
    // Reject when the patch introduces imbalance, or moves an
    // existing imbalance without reducing it (live: a debug
    // patch traded a missing `}` in one place for an extra
    // `}` in another). A patch that strictly reduces total
    // imbalance is progress and passes.
    let before_total: i64 = before_balance.iter().map(|n| n.abs()).sum();
    let after_total: i64 = balance.iter().map(|n| n.abs()).sum();
    if balance != [0, 0, 0] && after_total >= before_total {
        {
            let names = ["{}", "()", "[]"];
            let mut detail = balance
                .iter()
                .zip(names)
                .filter(|(n, _)| **n != 0)
                .map(|(n, name)| format!("{name} net {n:+}"))
                .collect::<Vec<_>>()
                .join(", ");
            // Wave 24: the coder replaced a 7-line sub-block
            // (lines 63-69 of a function) with the whole function
            // plus new code, twice; the leftover tail unbalanced
            // the file and the net counts alone never told it
            // why. Name the exact extent it is replacing.
            if let Some(block) = target {
                detail.push_str(&format!(
                    "; target block {} is lines {}-{} only (`{}`) - the replacement replaces exactly those lines and the rest of the file remains, so do not include code from outside that range",
                    short_hash(block.hash),
                    block.start_line,
                    block.end_line,
                    block.signature.chars().take(48).collect::<String>()
                ));
            }
            return Err(PatchError::UnbalancedDelimiters { detail });
        }
    }
    Ok(after)
}

/// Apply `op` to `source`, addressing the target by hash.
///
/// Resolution order:
/// 1. Whole-file staleness check (if `expected_file_hash` supplied).
/// 2. Exact hash match - unambiguous, applied directly.
/// 3. Single-hop recovery when the hash is gone but the block's opening
///    signature appears exactly once at a different position.
/// 4. Hard failure. Ambiguity at any step is an error, never a guess.
pub fn apply_patch(source: &str, op: &PatchOp) -> Result<String, PatchError> {
    apply_patch_with_tier(source, op).map(|(updated, _tier)| updated)
}

/// Apply `op`, reporting which edit tier resolved it (ADR-088).
///
/// Resolution order, uniqueness required at every tier:
/// 1. Whole-file staleness check (if `expected_file_hash` supplied).
/// 2. Exact hash match — the hash contract, byte-identical to
///    before the fallback tiers existed.
/// 3. Exact old-text anchor (when the op carries one), unique.
/// 4. Signature recovery: the block's opening signature appears
///    exactly once (repeated-body guard included).
/// 5. Typographic-normalized anchor (curly quotes to straight,
///    en/em dashes to hyphen, non-breaking space to space), unique.
/// 6. Trailing-whitespace-insensitive anchor line match, unique.
/// 7. Hard failure. Ambiguity at any tier is an occurrence-count
///    error naming the count, never a guess and never a fall
///    through to a looser tier.
pub fn apply_patch_with_tier(source: &str, op: &PatchOp) -> Result<(String, EditTier), PatchError> {
    if let Some(expected) = op.expected_file_hash {
        let actual = hash_file(source);
        if actual != expected {
            return Err(PatchError::FileDrifted { expected, actual });
        }
    }

    if op.replacement.trim().is_empty() {
        return Err(PatchError::EmptyReplacement);
    }

    let matches = find_blocks_by_hash(source, op.target_hash);
    match matches.len() {
        1 => {
            let block = matches[0].clone();
            let updated = replace_lines(source, &block, &op.replacement)?;
            return Ok((
                check_delimiter_balance(source, updated, Some(&block))?,
                EditTier::ExactHash,
            ));
        }
        0 => {}
        n => {
            return Err(PatchError::Ambiguous {
                hash: op.target_hash,
                count: n,
            })
        }
    }

    let anchor = op
        .anchor
        .as_deref()
        .map(str::trim_end)
        .filter(|a| !a.trim().is_empty());
    if let Some(anchor) = anchor {
        if let Some(updated) = anchor_exact(source, anchor, &op.replacement)? {
            return Ok((
                check_delimiter_balance(source, updated, None)?,
                EditTier::ExactAnchor,
            ));
        }
    }

    match recover_or_fail(source, op) {
        Ok(updated) => {
            return Ok((
                check_delimiter_balance(source, updated, None)?,
                EditTier::ExactSignature,
            ))
        }
        Err(e) => {
            // Ambiguity is a hard rejection at its tier; only a
            // plain miss may fall through to the looser anchor
            // tiers.
            let miss = matches!(
                e,
                PatchError::NotFound { .. } | PatchError::ContextMismatch { .. }
            );
            if !miss || anchor.is_none() {
                return Err(e);
            }
        }
    }

    let anchor = anchor.expect("anchor checked above");
    if let Some(updated) = anchor_typographic(source, anchor, &op.replacement)? {
        return Ok((
            check_delimiter_balance(source, updated, None)?,
            EditTier::Typographic,
        ));
    }
    if let Some(updated) = anchor_trailing_whitespace(source, anchor, &op.replacement)? {
        return Ok((
            check_delimiter_balance(source, updated, None)?,
            EditTier::TrailingWhitespace,
        ));
    }
    Err(PatchError::NotFound {
        hash: op.target_hash,
    })
}

/// The line ending a replacement should carry: the ending of
/// the source's first terminated line (CRLF files stay CRLF,
/// LF files stay LF; a file with no terminated line is LF).
fn source_line_ending(source: &str) -> &'static str {
    match source.find('\n') {
        Some(i) if i > 0 && source.as_bytes()[i - 1] == b'\r' => "\r\n",
        _ => "\n",
    }
}

/// Adapt a model-supplied replacement to the source file's
/// line endings for the substring anchor tiers: every line
/// terminator becomes the source's ending, and the span's
/// trailing-terminator presence is preserved (an anchor that
/// ended with a newline is replaced by text ending with one,
/// so the following line is never glued on or split off).
fn adapt_replacement_endings(source: &str, anchor: &str, replacement: &str) -> String {
    let ending = source_line_ending(source);
    let mut adapted = replacement.replace("\r\n", "\n");
    if ending == "\r\n" {
        adapted = adapted.replace('\n', "\r\n");
    }
    if anchor.ends_with('\n') && !adapted.ends_with('\n') {
        adapted.push_str(ending);
    } else if !anchor.ends_with('\n') && adapted.ends_with('\n') {
        let keep = adapted.len() - ending.len().min(adapted.len());
        adapted.truncate(keep);
    }
    adapted
}

/// Adapt a whole-file rewrite to the file it replaces
/// (ADR-264): the patch/hashline tiers preserve line endings
/// and final-newline presence (ADR-239), but a rewrite wrote
/// model content verbatim, so rewriting a CRLF file flipped
/// every line to LF, the final newline was stripped or
/// invented, and a BOM was dropped (or invented). The file's
/// own conventions win: every terminator becomes the
/// source's ending (its first terminated line decides, as in
/// the patch tiers), final-newline presence matches the
/// source exactly, and a BOM is present exactly when the
/// source carries one. An empty source states no convention,
/// so its content stands verbatim; lone CRs inside a line
/// are content and stay.
pub fn adapt_rewrite_to_source(source: &str, content: &str) -> String {
    if source.is_empty() {
        return content.to_string();
    }
    let ending = source_line_ending(source);
    let body = content.trim_start_matches('\u{feff}');
    let mut adapted = body.replace("\r\n", "\n");
    if ending == "\r\n" {
        adapted = adapted.replace('\n', "\r\n");
    }
    if source.ends_with('\n') {
        if !adapted.ends_with('\n') {
            adapted.push_str(ending);
        }
    } else {
        while adapted.ends_with('\n') {
            let keep = adapted.len() - ending.len().min(adapted.len());
            adapted.truncate(keep);
        }
    }
    if source.starts_with('\u{feff}') {
        adapted.insert(0, '\u{feff}');
    }
    adapted
}

/// Splice replacement lines over the 0-based line range
/// `start..end`, preserving every untouched line byte-exact
/// (content and terminator), giving replaced lines the
/// ending of the range they replace, and preserving the
/// file's final-newline presence exactly: a patch never
/// strips the trailing newline, invents one, or rewrites a
/// CRLF file to LF (or the reverse) outside its own lines.
fn splice_lines(source: &str, start: usize, end: usize, replacement: &str) -> String {
    let mut lines: Vec<(&str, &str)> = Vec::new();
    let mut rest = source;
    while !rest.is_empty() {
        match rest.find('\n') {
            Some(i) => {
                let (line, tail) = rest.split_at(i + 1);
                let term = if line.ends_with("\r\n") { "\r\n" } else { "\n" };
                lines.push((&line[..line.len() - term.len()], term));
                rest = tail;
            }
            None => {
                lines.push((rest, ""));
                break;
            }
        }
    }
    let start = start.min(lines.len());
    let end = end.clamp(start, lines.len());
    let ending = lines
        .get(start)
        .map(|(_, term)| *term)
        .filter(|term| !term.is_empty())
        .or_else(|| {
            lines[..start]
                .iter()
                .rev()
                .find_map(|(_, term)| (!term.is_empty()).then_some(*term))
        })
        .unwrap_or_else(|| source_line_ending(source));
    let at_eof = end == lines.len();
    let final_term = if at_eof {
        lines.last().map(|(_, term)| *term).unwrap_or("")
    } else {
        ending
    };
    let replacement_lines: Vec<&str> = replacement.lines().collect();
    let mut out = String::with_capacity(source.len() + replacement.len());
    for (content, term) in &lines[..start] {
        out.push_str(content);
        out.push_str(term);
    }
    if replacement_lines.is_empty() {
        // Deleting the final unterminated line(s) takes the
        // separator before them too; deleting terminated
        // lines leaves the preceding terminator as the
        // file's final newline, exactly as it was.
        if at_eof && final_term.is_empty() && out.ends_with('\n') {
            let strip = if out.ends_with("\r\n") { 2 } else { 1 };
            out.truncate(out.len() - strip);
        }
    } else {
        if start == end && start > 0 && lines[start - 1].1.is_empty() {
            out.push_str(ending);
        }
        for (i, line) in replacement_lines.iter().enumerate() {
            out.push_str(line.strip_suffix('\r').unwrap_or(line));
            out.push_str(if i + 1 == replacement_lines.len() {
                final_term
            } else {
                ending
            });
        }
    }
    for (content, term) in &lines[end..] {
        out.push_str(content);
        out.push_str(term);
    }
    out
}

/// Tier: exact anchor substring, unique. `Ok(None)` = no match,
/// fall through; ambiguity is the occurrence-count error.
fn anchor_exact(
    source: &str,
    anchor: &str,
    replacement: &str,
) -> Result<Option<String>, PatchError> {
    let starts: Vec<usize> = source.match_indices(anchor).map(|(i, _)| i).collect();
    match starts.len() {
        0 => Ok(None),
        1 => {
            let start = starts[0];
            let replacement = adapt_replacement_endings(source, anchor, replacement);
            let mut updated = String::with_capacity(source.len() + replacement.len());
            updated.push_str(&source[..start]);
            updated.push_str(&replacement);
            updated.push_str(&source[start + anchor.len()..]);
            Ok(Some(updated))
        }
        count => Err(PatchError::AmbiguousFallback {
            tier: EditTier::ExactAnchor.as_str(),
            count,
        }),
    }
}

/// Typographic normalization (ADR-088): curly quotes to
/// straight, en/em dashes to hyphen, non-breaking space to
/// space. Nothing else — no case folding, no whitespace
/// collapsing, no content semantics.
fn normalize_typographic(text: &str) -> String {
    text.chars()
        .map(|c| match c {
            '\u{2018}' | '\u{2019}' => '\'',
            '\u{201c}' | '\u{201d}' => '"',
            '\u{2013}' | '\u{2014}' => '-',
            '\u{00a0}' => ' ',
            other => other,
        })
        .collect()
}

/// Tier: anchor matched after typographic normalization of both
/// sides, unique. The matched span in the ORIGINAL source is
/// replaced, so untouched text keeps its original characters.
fn anchor_typographic(
    source: &str,
    anchor: &str,
    replacement: &str,
) -> Result<Option<String>, PatchError> {
    let normalized_source = normalize_typographic(source);
    let normalized_anchor = normalize_typographic(anchor);
    if normalized_anchor.is_empty() {
        return Ok(None);
    }
    let starts: Vec<usize> = normalized_source
        .match_indices(&normalized_anchor)
        .map(|(i, _)| i)
        .collect();
    match starts.len() {
        0 => Ok(None),
        1 => {
            // Map the normalized byte span back to the original:
            // normalization is one char to one char, so character
            // indices line up even though byte widths differ.
            let start_char = normalized_source[..starts[0]].chars().count();
            let end_char = start_char + normalized_anchor.chars().count();
            let mut char_bytes: Vec<usize> = source.char_indices().map(|(i, _)| i).collect();
            char_bytes.push(source.len());
            let (start, end) = (char_bytes[start_char], char_bytes[end_char]);
            let replacement = adapt_replacement_endings(source, &source[start..end], replacement);
            let mut updated = String::with_capacity(source.len() + replacement.len());
            updated.push_str(&source[..start]);
            updated.push_str(&replacement);
            updated.push_str(&source[end..]);
            Ok(Some(updated))
        }
        count => Err(PatchError::AmbiguousFallback {
            tier: EditTier::Typographic.as_str(),
            count,
        }),
    }
}

/// Tier: anchor matched as a line sequence ignoring trailing
/// whitespace on every line, unique.
fn anchor_trailing_whitespace(
    source: &str,
    anchor: &str,
    replacement: &str,
) -> Result<Option<String>, PatchError> {
    let anchor_lines: Vec<&str> = anchor.lines().map(str::trim_end).collect();
    if anchor_lines.is_empty() || anchor_lines.iter().all(|l| l.is_empty()) {
        return Ok(None);
    }
    let source_lines: Vec<&str> = source.lines().collect();
    let mut starts: Vec<usize> = Vec::new();
    if anchor_lines.len() <= source_lines.len() {
        for start in 0..=source_lines.len() - anchor_lines.len() {
            let matches = anchor_lines
                .iter()
                .enumerate()
                .all(|(i, line)| source_lines[start + i].trim_end() == *line);
            if matches {
                starts.push(start);
            }
        }
    }
    match starts.len() {
        0 => Ok(None),
        1 => {
            let start = starts[0];
            Ok(Some(splice_lines(
                source,
                start,
                start + anchor_lines.len(),
                replacement,
            )))
        }
        count => Err(PatchError::AmbiguousFallback {
            tier: EditTier::TrailingWhitespace.as_str(),
            count,
        }),
    }
}

fn recover_or_fail(source: &str, op: &PatchOp) -> Result<String, PatchError> {
    // 1-hop recovery: the block's opening signature may still exist at a
    // shifted position. We need the original signature - recover it by
    // looking for a block whose *content* is a prefix-match of the
    // replacement's neighbourhood is unreliable, so instead require the
    // caller to have supplied a signature-bearing op.
    //
    // Without the original signature we cannot re-identify the block, so the
    // honest answer is: not found. Callers that want drift tolerance supply
    // `op.expected_signature`.
    let expected = op_signature(op)?;
    let blocks = segment_blocks(source);
    let candidates: Vec<&Block> = blocks.iter().filter(|b| b.signature == expected).collect();

    match candidates.len() {
        1 => {
            let block = candidates[0].clone();
            // Strict repeated-content guard: even a correctly shifted anchor
            // is rejected when the same normalized body appears more than once
            // in the file. A hash that no longer exists plus repeated content
            // is exactly the case where guessing corrupts code.
            let body = normalized_block_body(source, &block);
            let repeats = occurrences(&normalized_source(source), &body);
            if repeats > 1 {
                return Err(PatchError::AmbiguousRepeatedAnchor {
                    signature: expected,
                    count: repeats,
                });
            }
            // Single-hop structural rebase: confirm the drift is a pure line
            // shift by checking the block still opens with the same text.
            let lines: Vec<&str> = source.lines().collect();
            let actual = lines
                .get(block.start_line - 1)
                .map(|l| l.trim().to_string())
                .unwrap_or_default();
            if actual != expected {
                return Err(PatchError::ContextMismatch { expected, actual });
            }
            let updated = replace_lines(source, &block, &op.replacement)?;
            Ok(updated)
        }
        0 => Err(PatchError::NotFound {
            hash: op.target_hash,
        }),
        n => Err(PatchError::Ambiguous {
            hash: op.target_hash,
            count: n,
        }),
    }
}

/// Signature carrier so `PatchOp` stays a plain data type. Stored alongside by
/// `PatchOp::with_signature`.
fn op_signature(op: &PatchOp) -> Result<String, PatchError> {
    SIGNATURES.with(|s| {
        s.borrow()
            .get(&op.target_hash)
            .cloned()
            .ok_or(PatchError::NotFound {
                hash: op.target_hash,
            })
    })
}

thread_local! {
    /// Signatures recorded at hash time, enabling 1-hop recovery.
    static SIGNATURES: std::cell::RefCell<HashMapT> = std::cell::RefCell::new(HashMapT::new());
}

type HashMapT = std::collections::HashMap<u64, String>;

impl PatchOp {
    pub fn new(target_hash: u64, replacement: impl Into<String>) -> Self {
        Self {
            target_hash,
            replacement: replacement.into(),
            expected_file_hash: None,
            anchor: None,
        }
    }

    /// Attach the exact old-text anchor for the fallback edit
    /// tiers (ADR-088). Consulted only when the hash does not
    /// resolve.
    pub fn with_anchor(mut self, anchor: impl Into<String>) -> Self {
        self.anchor = Some(anchor.into());
        self
    }

    pub fn with_expected_file_hash(mut self, hash: u64) -> Self {
        self.expected_file_hash = Some(hash);
        self
    }

    /// Record the block's opening signature at hash time, enabling drift
    /// recovery later.
    pub fn with_signature(self, signature: &str) -> Self {
        SIGNATURES.with(|s| {
            s.borrow_mut()
                .insert(self.target_hash, signature.to_string());
        });
        self
    }

    pub fn target_hash(&self) -> u64 {
        self.target_hash
    }
}

/// Record signatures for every block in `source`, so a later patch can
/// recover from a uniform line shift.
pub fn record_signatures(source: &str) {
    for block in segment_blocks(source) {
        SIGNATURES.with(|s| {
            s.borrow_mut().insert(block.hash, block.signature.clone());
        });
    }
}

fn replace_lines(source: &str, block: &Block, replacement: &str) -> Result<String, PatchError> {
    let lines: Vec<&str> = source.lines().collect();
    if block.start_line == 0 || block.end_line > lines.len() || block.start_line > block.end_line {
        return Err(PatchError::MalformedRange {
            start: block.start_line,
            end: block.end_line,
            lines: lines.len(),
        });
    }
    Ok(splice_lines(
        source,
        block.start_line - 1,
        block.end_line,
        replacement,
    ))
}

/// Apply several patches in sequence, stopping at the first failure.
///
/// Sequential application matters: each patch re-segments the file, so an
/// earlier edit changes the block boundaries the next patch addresses.
pub fn apply_patches(source: &str, ops: &[PatchOp]) -> Result<(String, Vec<u64>), PatchError> {
    let mut current = source.to_string();
    let mut applied = Vec::with_capacity(ops.len());
    for op in ops {
        current = apply_patch(&current, op)?;
        applied.push(op.target_hash);
    }
    Ok((current, applied))
}

/// Hash a single line-range as a standalone block - the discovery helper an
/// agent uses to learn what to patch.
pub fn probe_hash(source: &str, start_line: usize, end_line: usize) -> Result<u64, PatchError> {
    let lines: Vec<&str> = source.lines().collect();
    if start_line == 0 || end_line > lines.len() || start_line > end_line {
        return Err(PatchError::MalformedRange {
            start: start_line,
            end: end_line,
            lines: lines.len(),
        });
    }
    Ok(hash_block(&lines[start_line - 1..end_line]))
}

/// One hashline anchor (ADR-145): a 1-based line number plus
/// the 4-hex content hash of that line as shown to the
/// coder (`12#AB34`). The line number says where, the hash
/// proves the line is still what the coder saw — drift in
/// either is a refusal, never a silent shift.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct LineAnchor {
    pub line: usize,
    pub hash: u16,
}

impl LineAnchor {
    pub fn render(self) -> String {
        format!("{}#{:04X}", self.line, self.hash)
    }
}

/// Content hash of one line for hashline anchors: FNV-1a
/// over the trailing-whitespace-normalized line, top 16
/// bits — the same rendering as block short hashes, so one
/// hash vocabulary covers both formats.
pub fn line_hash(line: &str) -> u16 {
    (fnv1a64(normalize_line(line).as_bytes()) >> 48) as u16
}

/// The anchor for `line` (1-based) in `source`, when it
/// exists.
pub fn line_anchor(source: &str, line: usize) -> Option<LineAnchor> {
    if line == 0 {
        return None;
    }
    source.lines().nth(line - 1).map(|text| LineAnchor {
        line,
        hash: line_hash(text),
    })
}

/// Parse a coder-supplied anchor (`12#AB34`). Strict:
/// digits, `#`, exactly 4 hex digits, line >= 1. Anything
/// else is `None` — the caller refuses, never guesses.
pub fn parse_line_anchor(text: &str) -> Option<LineAnchor> {
    let (line, hash) = text.trim().split_once('#')?;
    if line.is_empty() || !line.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    if hash.len() != 4 || !hash.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    let line: usize = line.parse().ok()?;
    if line == 0 {
        return None;
    }
    Some(LineAnchor {
        line,
        hash: u16::from_str_radix(hash, 16).ok()?,
    })
}

/// Render lines `start..=end` (1-based, clamped to the
/// file) in hashline form: `12#AB34:content`, one per line.
/// This is the exact text the coder copies anchors from.
pub fn render_hashline_lines(source: &str, start: usize, end: usize) -> String {
    let lines: Vec<&str> = source.lines().collect();
    if lines.is_empty() || start == 0 || start > lines.len() {
        return String::new();
    }
    let end = end.min(lines.len());
    let mut out = String::new();
    for n in start..=end {
        let text = lines[n - 1];
        out.push_str(&format!("{}#{:04X}:{}\n", n, line_hash(text), text));
    }
    out
}

/// A hashline edit (ADR-145): replace lines
/// `start.line..=end.line` with `replacement` (empty
/// deletes the range). Both anchors must verify against
/// the live file before anything changes.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HashlineOp {
    pub start: LineAnchor,
    pub end: LineAnchor,
    pub replacement: String,
}

/// The remediation text for a failed anchor: the current
/// anchored lines around the claimed line, plus where the
/// claimed hash actually lives now when it lives anywhere
/// (drifted) or how many lines carry it (repeated content
/// — re-anchoring must pick by line, the hash alone cannot
/// disambiguate). Bounded: at most 5 context lines and 3
/// hash locations.
fn anchor_remediation(source: &str, anchor: LineAnchor) -> String {
    let lines: Vec<&str> = source.lines().collect();
    let mut out = String::new();
    if lines.is_empty() {
        out.push_str("(the file is empty)\n");
        return out;
    }
    let claimed = anchor.line.min(lines.len());
    let from = claimed.saturating_sub(2).max(1);
    let to = (claimed + 2).min(lines.len());
    out.push_str(&render_hashline_lines(source, from, to));
    let locations: Vec<usize> = lines
        .iter()
        .enumerate()
        .filter(|(_, text)| line_hash(text) == anchor.hash)
        .map(|(i, _)| i + 1)
        .collect();
    match locations.len() {
        0 => out.push_str(&format!(
            "(no current line carries hash {:04X})\n",
            anchor.hash
        )),
        1 if locations[0] != anchor.line => out.push_str(&format!(
            "(hash {:04X} now lives at {})\n",
            anchor.hash,
            render_hashline_lines(source, locations[0], locations[0]).trim_end()
        )),
        1 => {}
        count => {
            let shown: Vec<String> = locations
                .iter()
                .take(3)
                .map(|n| format!("{n}#{:04X}", anchor.hash))
                .collect();
            out.push_str(&format!(
                "(hash {:04X} appears on {count} lines: {}{} - anchor by the exact line you mean)\n",
                anchor.hash,
                shown.join(", "),
                if count > 3 { ", ..." } else { "" }
            ));
        }
    }
    out.trim_end().to_string()
}

/// Apply a hashline edit. Fail-closed at every step: the
/// range must be ordered and inside the file, and both
/// anchor hashes must match the live lines they name. A
/// mismatch refuses with [`PatchError::AnchorMismatch`]
/// carrying the nearest current anchors (the Oppi lesson:
/// an anchor error that does not show the current anchors
/// just buys another guess). The delimiter-balance guard
/// (ADR-109) applies exactly as for block patches.
pub fn apply_hashline(source: &str, op: &HashlineOp) -> Result<String, PatchError> {
    let lines: Vec<&str> = source.lines().collect();
    if op.start.line > op.end.line || op.end.line > lines.len() {
        // Out-of-range still earns remediation: show the
        // nearest lines that do exist.
        let anchor = if op.end.line > lines.len() {
            op.end
        } else {
            op.start
        };
        return Err(PatchError::AnchorMismatch {
            anchor: anchor.render(),
            nearest: anchor_remediation(source, anchor),
        });
    }
    for anchor in [op.start, op.end] {
        if line_hash(lines[anchor.line - 1]) != anchor.hash {
            return Err(PatchError::AnchorMismatch {
                anchor: anchor.render(),
                nearest: anchor_remediation(source, anchor),
            });
        }
    }
    let updated = splice_lines(source, op.start.line - 1, op.end.line, &op.replacement);
    let target = Block {
        start_line: op.start.line,
        end_line: op.end.line,
        hash: 0,
        signature: lines[op.start.line - 1].trim().to_string(),
    };
    check_delimiter_balance(source, updated, Some(&target))
}

#[cfg(test)]
mod tests {
    use super::*;

    const SAMPLE: &str =
        "fn alpha() {\n    let x = 1;\n    x\n}\n\nfn beta() {\n    let y = 2;\n    y\n}\n";

    #[test]
    fn patch_that_unbalances_delimiters_is_rejected() {
        // ADR-109 dogfood shape: match arm opened, never closed.
        let blocks = segment_blocks(SAMPLE);
        let target = blocks
            .iter()
            .find(|b| b.signature == "fn alpha() {")
            .unwrap()
            .hash;
        let op = PatchOp {
            target_hash: target,
            replacement: "fn alpha() {\n    if true {\n        return;\n    }".to_string(),
            expected_file_hash: None,
            anchor: None,
        };
        assert!(matches!(
            apply_patch(SAMPLE, &op),
            Err(PatchError::UnbalancedDelimiters { .. })
        ));
        // Balanced replacement with braces in strings/comments passes.
        let op = PatchOp {
            replacement: "fn alpha() {\n    let s = \"}\"; // }\n}".to_string(),
            ..op
        };
        assert!(apply_patch(SAMPLE, &op).is_ok());
    }

    #[test]
    fn unbalanced_patch_error_names_the_target_block_extent() {
        // Wave 24 shape: a sub-block inside a function replaced
        // with the whole function; the leftover tail unbalances
        // the file. The error must name the block's line range.
        let source = "fn f() {\n    let a = if true {\n        1\n    } else {\n        2\n    };\n    a\n}\n";
        let blocks = segment_blocks(source);
        let target = blocks
            .iter()
            .find(|b| b.signature == "fn f() {")
            .unwrap()
            .clone();
        assert!(
            target.end_line < source.lines().count(),
            "fixture block must be a sub-block: {target:?}"
        );
        let op = PatchOp::new(target.hash, "fn f() {\n    3\n}\n\nfn g() {\n    4\n}");
        match apply_patch(source, &op) {
            Err(PatchError::UnbalancedDelimiters { detail }) => {
                assert!(
                    detail.contains(&format!("lines {}-{}", target.start_line, target.end_line)),
                    "detail names the extent: {detail}"
                );
                assert!(detail.contains("rest of the file remains"), "{detail}");
            }
            other => panic!("expected UnbalancedDelimiters, got {other:?}"),
        }
    }

    #[test]
    fn segments_scopes_into_blocks() {
        let blocks = segment_blocks(SAMPLE);
        assert!(blocks.len() >= 2, "expected at least two scopes");
        assert!(blocks.iter().any(|b| b.signature == "fn alpha() {"));
        assert!(blocks.iter().any(|b| b.signature == "fn beta() {"));
    }

    #[test]
    fn hash_is_deterministic_and_whitespace_insensitive_at_eol() {
        // Trailing spaces/tabs/CR are stripped; indentation is preserved.
        let a = hash_block(&["fn a() {", "    let x = 1;", "}"]);
        let b = hash_block(&["fn a() {", "    let x = 1;   ", "}\r"]);
        assert_eq!(a, b);
    }

    #[test]
    fn leading_indentation_changes_the_hash() {
        let a = hash_block(&["fn a() {", "    let x = 1;", "}"]);
        let b = hash_block(&["fn a() {", "let x = 1;", "}"]);
        assert_ne!(a, b);
    }

    #[test]
    fn applies_patch_to_unique_block() {
        let block = segment_blocks(SAMPLE)
            .into_iter()
            .find(|b| b.signature == "fn beta() {")
            .unwrap();
        let op = PatchOp::new(block.hash, "fn beta() {\n    let y = 99;\n    y\n}");
        let out = apply_patch(SAMPLE, &op).unwrap();
        assert!(out.contains("let y = 99;"));
        assert!(!out.contains("let y = 2;"));
        // The untouched function must survive verbatim.
        assert!(out.contains("fn alpha() {"));
    }

    #[test]
    fn rejects_unknown_hash() {
        let op = PatchOp::new(0xdead_beef, "x");
        assert!(matches!(
            apply_patch(SAMPLE, &op),
            Err(PatchError::NotFound { .. })
        ));
    }

    #[test]
    fn rejects_empty_replacement() {
        let block = segment_blocks(SAMPLE)[0].clone();
        let op = PatchOp::new(block.hash, "   ");
        assert_eq!(apply_patch(SAMPLE, &op), Err(PatchError::EmptyReplacement));
    }

    #[test]
    fn ambiguous_hash_is_a_hard_rejection() {
        // Two byte-identical scopes with nothing between them, so both blocks
        // hash the same and the rejection path is genuinely exercised.
        let dup = "fn a() {\n    1\n}\nfn a() {\n    1\n}\n";
        let blocks = segment_blocks(dup);
        let hashes: Vec<u64> = blocks.iter().map(|b| b.hash).collect();
        assert_eq!(blocks.len(), 2, "two scopes must be two blocks");
        let shared = hashes[0];
        assert_eq!(
            hashes.iter().filter(|h| **h == shared).count(),
            2,
            "duplicate scopes must collide so the rejection path is exercised"
        );
        let op = PatchOp::new(shared, "fn a() {\n    2\n}");
        assert!(matches!(
            apply_patch(dup, &op),
            Err(PatchError::Ambiguous { count: 2, .. })
        ));
    }

    #[test]
    fn recovers_from_uniform_line_shift() {
        // Hash the file, then prepend a line (simulating drift).
        record_signatures(SAMPLE);
        let block = segment_blocks(SAMPLE)
            .into_iter()
            .find(|b| b.signature == "fn beta() {")
            .unwrap();
        let drifted = format!("// new header comment\n\n{}", SAMPLE);
        let op = PatchOp::new(block.hash, "fn beta() {\n    let y = 42;\n    y\n}")
            .with_signature("fn beta() {");
        let out = apply_patch(&drifted, &op).unwrap();
        assert!(out.contains("let y = 42;"));
        assert!(out.contains("fn alpha() {"));
    }

    #[test]
    fn rejects_when_whole_file_drifted() {
        let block = segment_blocks(SAMPLE)[0].clone();
        let file_hash = hash_file(SAMPLE);
        let op = PatchOp::new(block.hash, "fn alpha() { 42 }").with_expected_file_hash(file_hash);

        let drifted = format!("// header\n{}", SAMPLE);
        assert!(matches!(
            apply_patch(&drifted, &op),
            Err(PatchError::FileDrifted { .. })
        ));
    }

    #[test]
    fn repeated_body_rejects_even_a_correctly_shifted_anchor() {
        // The body of `fn alpha` appears twice (once as a block, once nested in
        // a comment-bearing block), but only one block has its signature. The
        // strict guard must still refuse rather than guess which copy to edit.
        let repeated = "fn alpha() {\n    let x = 1;\n    let y = 2;\n    x\n}\n\nfn beta() {\n    let marker = 0;\n    fn alpha() {\n        let x = 1;\n        let y = 2;\n        x\n    }\n}\n";
        let block = segment_blocks(SAMPLE)
            .into_iter()
            .find(|b| b.signature == "fn alpha() {")
            .unwrap();
        let op = PatchOp::new(block.hash, "fn alpha() {\n    2\n}").with_signature("fn alpha() {");
        match apply_patch(repeated, &op) {
            Err(PatchError::AmbiguousRepeatedAnchor { count, .. }) => {
                assert_eq!(count, 2, "both copies must be counted")
            }
            other => panic!("expected AmbiguousRepeatedAnchor, got {other:?}"),
        }
    }

    #[test]
    fn exact_hash_path_is_byte_identical_and_reports_its_tier() {
        // ADR-088: the exact path is the hash contract unchanged;
        // the tier is reported, the bytes are what apply_patch
        // always produced.
        let block = segment_blocks(SAMPLE)
            .into_iter()
            .find(|b| b.signature == "fn beta() {")
            .unwrap();
        let op = PatchOp::new(block.hash, "fn beta() {\n    let y = 99;\n    y\n}")
            .with_anchor("fn beta() {\n    let y = 2;\n    y\n}");
        let (out, tier) = apply_patch_with_tier(SAMPLE, &op).unwrap();
        assert_eq!(tier, EditTier::ExactHash);
        assert_eq!(out, apply_patch(SAMPLE, &op).unwrap());
    }

    #[test]
    fn exact_anchor_resolves_when_hash_is_unknown() {
        let op = PatchOp::new(u64::MAX, "let y = 99;").with_anchor("let y = 2;");
        let (out, tier) = apply_patch_with_tier(SAMPLE, &op).unwrap();
        assert_eq!(tier, EditTier::ExactAnchor);
        assert!(out.contains("let y = 99;"));
        assert!(out.contains("fn alpha() {"));
    }

    #[test]
    fn typographic_anchor_matches_curly_quotes_dashes_and_nbsp() {
        // File carries curly quotes, an em dash, and a
        // non-breaking space; the model's anchor uses straight
        // quotes, a hyphen, and a plain space.
        let source =
            "fn label() {\n    let s = \u{201c}well\u{2014}known\u{00a0}fact\u{201d};\n    s\n}\n";
        let op = PatchOp::new(u64::MAX, "let s = \"updated\";")
            .with_anchor("let s = \"well-known fact\";");
        let (out, tier) = apply_patch_with_tier(source, &op).unwrap();
        assert_eq!(tier, EditTier::Typographic);
        assert!(out.contains("let s = \"updated\";"), "out: {out}");
        assert!(out.starts_with("fn label() {"), "out: {out}");
    }

    #[test]
    fn trailing_whitespace_anchor_matches_line_sequence() {
        let source = "fn a() {\n    let x = 1;   \n    x\t\n}\n";
        let op = PatchOp::new(u64::MAX, "fn a() {\n    let x = 2;\n    x\n}")
            .with_anchor("fn a() {\n    let x = 1;\n    x\n}");
        let (out, tier) = apply_patch_with_tier(source, &op).unwrap();
        assert_eq!(tier, EditTier::TrailingWhitespace);
        assert!(out.contains("let x = 2;"), "out: {out}");
        assert!(out.ends_with("}\n"), "trailing newline kept: {out:?}");
    }

    #[test]
    fn ambiguous_fallback_anchor_names_the_occurrence_count() {
        // Two typographic matches: uniqueness required, count named.
        let source = "let a = \u{201c}x\u{201d};\nlet a = \u{201c}x\u{201d};\n";
        let op = PatchOp::new(u64::MAX, "let a = \"y\";").with_anchor("let a = \"x\";");
        match apply_patch_with_tier(source, &op) {
            Err(e @ PatchError::AmbiguousFallback { count, .. }) => {
                assert_eq!(count, 2);
                assert!(e.to_string().contains("matches 2 times"), "error: {e}");
                assert!(e.to_string().contains("typographic"), "error: {e}");
            }
            other => panic!("expected AmbiguousFallback, got {other:?}"),
        }
    }

    #[test]
    fn raw_string_literal_does_not_split_scope() {
        let code = "fn make_query() -> &'static str {\n    r#\"\nSELECT *\nFROM users\n\"#\n}\n";
        let blocks = segment_blocks(code);
        assert_eq!(
            blocks.len(),
            1,
            "raw string literal must not split the function into orphaned blocks"
        );
    }

    #[test]
    fn hashline_round_trip_replace_and_delete() {
        // ADR-145: anchors rendered from the file apply
        // against the same file; empty replacement deletes.
        let rendered = render_hashline_lines(SAMPLE, 2, 3);
        let mut anchors = rendered.lines().map(|l| {
            let (anchor, _content) = l.split_once(':').unwrap();
            parse_line_anchor(anchor).unwrap()
        });
        let start = anchors.next().unwrap();
        let end = anchors.next().unwrap();
        assert_eq!(start.line, 2);
        assert_eq!(end.line, 3);
        let out = apply_hashline(
            SAMPLE,
            &HashlineOp {
                start,
                end,
                replacement: "    let x = 2;\n    x + 1".to_string(),
            },
        )
        .unwrap();
        assert!(out.contains("let x = 2;"), "out: {out}");
        assert!(out.contains("x + 1"), "out: {out}");
        assert!(out.ends_with("}\n"), "trailing newline kept: {out:?}");
        let deleted = apply_hashline(
            SAMPLE,
            &HashlineOp {
                start: line_anchor(SAMPLE, 5).unwrap(),
                end: line_anchor(SAMPLE, 5).unwrap(),
                replacement: String::new(),
            },
        )
        .unwrap();
        assert!(
            !deleted.contains("\n\nfn beta"),
            "blank line deleted: {deleted:?}"
        );
    }

    #[test]
    fn hashline_anchor_mismatch_shows_nearest_current_anchors() {
        // ADR-145 remediation: a stale/invented hash refuses
        // and shows the current anchored lines around the
        // claimed line, so the coder re-anchors from
        // evidence. The file is untouched (Err, no output).
        let real = line_anchor(SAMPLE, 2).unwrap();
        let stale = LineAnchor {
            line: 2,
            hash: real.hash ^ 0xFFFF,
        };
        let err = apply_hashline(
            SAMPLE,
            &HashlineOp {
                start: stale,
                end: stale,
                replacement: "    let x = 9;".to_string(),
            },
        )
        .unwrap_err();
        let text = err.to_string();
        assert!(text.contains(&stale.render()), "names anchor: {text}");
        assert!(
            text.contains(&format!("2#{:04X}:    let x = 1;", real.hash)),
            "shows nearest current anchor: {text}"
        );
        assert!(text.contains("re-send the edit"), "fix named: {text}");
    }

    #[test]
    fn hashline_drifted_anchor_names_where_the_hash_lives_now() {
        // The line moved (a line was inserted above): the
        // claimed line now holds different content, and the
        // remediation names the hash's current home instead
        // of silently shifting the edit.
        let anchor = line_anchor(SAMPLE, 2).unwrap();
        let drifted = format!("// header\n{SAMPLE}");
        let err = apply_hashline(
            &drifted,
            &HashlineOp {
                start: anchor,
                end: anchor,
                replacement: "    let x = 9;".to_string(),
            },
        )
        .unwrap_err();
        let text = err.to_string();
        assert!(
            text.contains(&format!("now lives at 3#{:04X}", anchor.hash)),
            "drift home named: {text}"
        );
    }

    #[test]
    fn patch_preserves_line_endings_and_final_newline_across_tiers() {
        // Exact-hash path: LF file keeps its final newline, a
        // file without one does not gain one, and a CRLF file
        // stays CRLF on every line (untouched and replaced)
        // instead of being rewritten whole-file to LF.
        let block = segment_blocks(SAMPLE)
            .into_iter()
            .find(|b| b.signature == "fn beta() {")
            .unwrap();
        let op = PatchOp::new(block.hash, "fn beta() {\n    let y = 99;\n    y\n}");
        let out = apply_patch(SAMPLE, &op).unwrap();
        assert!(out.ends_with("}\n"), "final newline kept: {out:?}");
        let no_final = SAMPLE.trim_end_matches('\n');
        let out = apply_patch(no_final, &op).unwrap();
        assert!(!out.ends_with('\n'), "no final newline invented: {out:?}");

        let crlf = SAMPLE.replace('\n', "\r\n");
        let block = segment_blocks(&crlf)
            .into_iter()
            .find(|b| b.signature == "fn beta() {")
            .unwrap();
        let op = PatchOp::new(block.hash, "fn beta() {\n    let y = 99;\n    y\n}");
        let out = apply_patch(&crlf, &op).unwrap();
        assert_eq!(
            out,
            crlf.replace("let y = 2;", "let y = 99;"),
            "CRLF preserved byte-exact outside the change"
        );

        // Hashline and the anchor fallback tiers keep CRLF too.
        let anchor = line_anchor(&crlf, 7).unwrap();
        let out = apply_hashline(
            &crlf,
            &HashlineOp {
                start: anchor,
                end: anchor,
                replacement: "    let y = 7;".to_string(),
            },
        )
        .unwrap();
        assert_eq!(out, crlf.replace("let y = 2;", "let y = 7;"));

        let op = PatchOp::new(u64::MAX, "    let y = 8;").with_anchor("    let y = 2;\r\n");
        let (out, tier) = apply_patch_with_tier(&crlf, &op).unwrap();
        assert_eq!(tier, EditTier::ExactAnchor);
        assert_eq!(out, crlf.replace("let y = 2;", "let y = 8;"));

        let spaced = crlf.replace("let y = 2;", "let y = 2;   ");
        let op = PatchOp::new(u64::MAX, "fn beta() {\n    let y = 9;\n    y\n}")
            .with_anchor("fn beta() {\n    let y = 2;\n    y\n}");
        let (out, tier) = apply_patch_with_tier(&spaced, &op).unwrap();
        assert_eq!(tier, EditTier::TrailingWhitespace);
        assert_eq!(out, crlf.replace("let y = 2;", "let y = 9;"));
    }

    #[test]
    fn hashline_rejects_malformed_anchors_and_ranges() {
        for bad in [
            "", "2", "2#", "2#XYZ", "2#12345", "0#AB34", "x#AB34", "-1#AB34",
        ] {
            assert_eq!(parse_line_anchor(bad), None, "bad anchor {bad:?}");
        }
        assert!(parse_line_anchor("12#ab34").is_some(), "lowercase hex ok");
        // Reversed and out-of-range ranges refuse with
        // remediation, never a panic or a guess.
        let a2 = line_anchor(SAMPLE, 2).unwrap();
        let a3 = line_anchor(SAMPLE, 3).unwrap();
        assert!(matches!(
            apply_hashline(
                SAMPLE,
                &HashlineOp {
                    start: a3,
                    end: a2,
                    replacement: "x".into()
                }
            ),
            Err(PatchError::AnchorMismatch { .. })
        ));
        let far = LineAnchor { line: 999, hash: 0 };
        let err = apply_hashline(
            SAMPLE,
            &HashlineOp {
                start: far,
                end: far,
                replacement: "x".into(),
            },
        )
        .unwrap_err();
        assert!(err.to_string().contains("999#0000"), "err: {err}");
    }

    #[test]
    fn bounded_blocks_document_fits_budget_counts_omitted_keeps_prefix() {
        // ADR-640: listing every block of a large file was
        // the largest remaining default document (1,024,984
        // MCP text bytes on this repo's largest file). The
        // bounded default fits 8192 pretty-printed bytes,
        // keeps the longest row prefix in file order with
        // identity and totals, and counts every shed row
        // beside the exact full retrieval; a small list is
        // byte-identical on both document shapes.
        let rows: Vec<serde_json::Value> = (0..201)
            .map(|i| {
                serde_json::json!({
                    "start_line": i * 3 + 1,
                    "end_line": i * 3 + 3,
                    "short_hash": format!("{i:04X}"),
                    "full_hash": i,
                    "signature": format!("pub fn func_{i}(x: i32) -> i32 {{"),
                })
            })
            .collect();
        let bounded = bounded_blocks_document(
            serde_json::Value::Array(rows.clone()),
            serde_json::json!({ "file": "src/big.rs" }),
            "vibe_assembly_list_blocks with full:true",
        );
        let text = serde_json::to_string_pretty(&bounded).unwrap();
        assert!(
            text.len() <= BLOCKS_DOCUMENT_MAX_BYTES,
            "bounded document is {} bytes",
            text.len()
        );
        assert_eq!(bounded["file"], "src/big.rs");
        assert_eq!(bounded["blocks_total"], 201);
        assert_eq!(bounded["document_budget_bytes"], 8192);
        assert_eq!(
            bounded["document_full"],
            "vibe_assembly_list_blocks with full:true"
        );
        assert!(
            bounded["document_full_bytes"].as_u64().unwrap() as usize > BLOCKS_DOCUMENT_MAX_BYTES
        );
        let shown = bounded["blocks_shown"].as_u64().unwrap() as usize;
        assert_eq!(shown, bounded["blocks"].as_array().unwrap().len());
        assert!((1..201).contains(&shown), "shown {shown}");
        assert_eq!(
            bounded["document_omitted"]["blocks"]["dropped"],
            201 - shown
        );
        // Prefix in file order: first and last shown rows are
        // the file's first rows, never a re-ranked subset.
        assert_eq!(bounded["blocks"][0], rows[0]);
        assert_eq!(bounded["blocks"][shown - 1], rows[shown - 1]);

        // One row alone past the budget keeps its identity
        // beside a signature prefix, shed bytes counted.
        let huge = vec![serde_json::json!({
            "start_line": 1,
            "end_line": 1,
            "short_hash": "ABCD",
            "full_hash": 7,
            "signature": "x".repeat(20_000),
        })];
        let bounded_huge = bounded_blocks_document(
            serde_json::Value::Array(huge),
            serde_json::json!({ "file": "src/min.rs" }),
            "exact retrieval",
        );
        let text = serde_json::to_string_pretty(&bounded_huge).unwrap();
        assert!(
            text.len() <= BLOCKS_DOCUMENT_MAX_BYTES,
            "bounded huge-row document is {} bytes",
            text.len()
        );
        assert_eq!(bounded_huge["blocks_shown"], 1);
        assert_eq!(bounded_huge["blocks"][0]["short_hash"], "ABCD");
        let kept = bounded_huge["blocks"][0]["signature"]
            .as_str()
            .unwrap()
            .len();
        assert!((1..20_000).contains(&kept), "kept {kept}");
        assert_eq!(
            bounded_huge["document_omitted"]["signature"]["dropped"],
            20_000 - kept
        );
        assert_eq!(bounded_huge["document_omitted"]["blocks"]["dropped"], 0);

        // Small lists: byte-identical, no omission accounting,
        // on the bare-array and the object shape alike.
        let small = serde_json::Value::Array(rows[..2].to_vec());
        let bounded_small = bounded_blocks_document(
            small.clone(),
            serde_json::json!({ "file": "src/big.rs" }),
            "exact retrieval",
        );
        assert_eq!(
            serde_json::to_string_pretty(&bounded_small).unwrap(),
            serde_json::to_string_pretty(&small).unwrap()
        );
        let small_object = serde_json::json!({
            "status": "ok",
            "file": "src/big.rs",
            "blocks": rows[..2].to_vec(),
        });
        let bounded_object = bounded_blocks_document(
            small_object.clone(),
            serde_json::json!({}),
            "exact retrieval",
        );
        assert_eq!(
            serde_json::to_string_pretty(&bounded_object).unwrap(),
            serde_json::to_string_pretty(&small_object).unwrap()
        );
        assert!(bounded_small.get("document_omitted").is_none());
    }
}
