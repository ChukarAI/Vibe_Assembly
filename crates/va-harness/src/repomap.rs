//! Hash-Anchored Repository Map (`va-harness::repomap`).
//!
//! Provides a compact, token-budgeted structural symbol map of workspace files,
//! binding every function, struct, trait, and class directly to its deterministic
//! 64-bit FNV-1a block hash from `va-harness::patcher`.
//!
//! Allows coding agents to discover exact target block hashes for edits without
//! wasting context reading whole source trees.

use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::path::{Path, PathBuf};

use crate::patcher::{hash_file, segment_blocks, short_hash, Block};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SymbolKind {
    Function,
    Method,
    Struct,
    Enum,
    Trait,
    Impl,
    Type,
    Module,
    Constant,
    Class,
    Interface,
    Other,
}

impl SymbolKind {
    pub fn as_str(&self) -> &'static str {
        match self {
            SymbolKind::Function => "fn",
            SymbolKind::Method => "method",
            SymbolKind::Struct => "struct",
            SymbolKind::Enum => "enum",
            SymbolKind::Trait => "trait",
            SymbolKind::Impl => "impl",
            SymbolKind::Type => "type",
            SymbolKind::Module => "mod",
            SymbolKind::Constant => "const",
            SymbolKind::Class => "class",
            SymbolKind::Interface => "interface",
            SymbolKind::Other => "symbol",
        }
    }
}

/// A structural symbol bound to a deterministic block hash.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SymbolEntry {
    pub name: String,
    pub signature: String,
    pub kind: SymbolKind,
    pub file_path: PathBuf,
    pub line: usize,
    pub block_hash: u64,
    pub block_short_hash: String,
    pub block_range: (usize, usize),
}

/// One `use` import observed in a file (ADR-082). Raw observation;
/// resolution against the workspace happens in `RepoMap::edges`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ImportRef {
    /// Normalized path, e.g. `crate::patcher::segment_blocks`.
    pub path: String,
    pub line: usize,
}

/// One call-shaped reference observed in a file (ADR-082).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CallRef {
    pub name: String,
    pub line: usize,
    /// Enclosing symbol by block range, when one contains the line.
    pub caller: Option<String>,
}

/// File-level structural metadata in the repository map.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FileMapEntry {
    pub file_path: PathBuf,
    pub file_hash: u64,
    pub file_short_hash: String,
    pub blocks: Vec<Block>,
    pub symbols: Vec<SymbolEntry>,
    /// Raw import/call observations for edge extraction. Not
    /// serialized: `repomap --json` stays the symbol map it was;
    /// the graph surface is `RepoMap::graph` / CLI `graph`.
    #[serde(skip)]
    pub imports: Vec<ImportRef>,
    #[serde(skip)]
    pub calls: Vec<CallRef>,
    /// `#[test]` function names observed in this file
    /// (ADR-099 test selection). Not serialized, like the
    /// other raw observations.
    #[serde(skip)]
    pub test_names: Vec<String>,
    /// Live-graph file stamp (ADR-096): byte length + mtime at
    /// scan time. A refresh stats every indexable file and only
    /// reads/rescans files whose stamp moved (then hash-checks
    /// before rescanning symbols). Zero means "not stamped"
    /// (manually added / deserialized), which forces one
    /// hash-check on the next refresh, never a blind rescan.
    #[serde(skip)]
    pub file_len: u64,
    #[serde(skip)]
    pub modified_nanos: u128,
}

/// The hash-anchored repository map.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct RepoMap {
    pub root: PathBuf,
    pub files: BTreeMap<PathBuf, FileMapEntry>,
    /// Live-graph generation (ADR-096): starts at 1 on scan and
    /// increments only when a refresh observes added, removed,
    /// or content-changed files. Consumers compare generations
    /// to know whether the graph they hold is current.
    #[serde(default)]
    pub generation: u64,
    /// Wall-clock ms when the current generation was built.
    #[serde(default)]
    pub updated_at_ms: u64,
    /// Wall-clock ms of the last check-on-use stat sweep.
    #[serde(default)]
    pub checked_at_ms: u64,
    /// Why the graph may be stale (sweep cap, unreadable file),
    /// stated rather than silent. `None` = last sweep complete.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stale_reason: Option<String>,
}

/// Outcome of one incremental live-graph refresh (ADR-096).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct GraphRefresh {
    pub generation: u64,
    pub checked_files: usize,
    pub unchanged_files: usize,
    /// Files whose symbols/edges were actually re-extracted.
    pub rescanned_files: usize,
    pub changed_files: usize,
    pub added_files: usize,
    pub removed_files: usize,
    pub stale_reason: Option<String>,
}

impl GraphRefresh {
    /// Whether the graph content moved (generation bumped).
    pub fn changed(&self) -> bool {
        self.changed_files + self.added_files + self.removed_files > 0
    }
}

/// Bound on one check-on-use stat sweep. Past this the graph
/// states itself stale instead of sweeping without bound.
pub const MAX_GRAPH_FILES: usize = 10_000;

/// Default byte budget for the structured map document
/// (ADR-639), the same 8192 every other default agent-facing
/// document carries since ADR-630.
pub const REPOMAP_DOCUMENT_MAX_BYTES: usize = 8192;

/// Default byte budget for a graph document (ADR-641), the
/// same 8192 every other default agent-facing document
/// carries since ADR-630.
pub const GRAPH_DOCUMENT_MAX_BYTES: usize = 8192;

/// Hostile-repo bounds (ADR-184). The scan used to follow
/// symlinks (a link cycle exploded into thousands of duplicate
/// entries; a link out of the workspace indexed outside files
/// into the map and prompts), recurse without a depth bound,
/// and read every indexable file whole with no size cap, so
/// one huge or binary `.rs` could OOM or hang first touch.
/// Symlinks are never followed, depth and per-file/total bytes
/// are capped, and every skip is stated in `stale_reason`
/// instead of the graph claiming freshness over a partial map.
/// 4 MiB per file stays above this repo's largest source file
/// (1.4 MiB); 64 MiB total is ~9x this repo's indexed bytes.
pub const MAX_GRAPH_FILE_BYTES: u64 = 4 * 1024 * 1024;
pub const MAX_GRAPH_TOTAL_BYTES: u64 = 64 * 1024 * 1024;
pub const MAX_GRAPH_DEPTH: usize = 64;

/// Read one indexable file under the hostile-repo bounds:
/// regular file only (a symlink swapped in after the walk is
/// refused), size-capped before the read, UTF-8 or refused.
fn read_indexable(full: &Path) -> Result<(String, (u64, u128)), String> {
    let metadata = std::fs::symlink_metadata(full).map_err(|e| format!("unreadable: {e}"))?;
    if metadata.file_type().is_symlink() || !metadata.is_file() {
        return Err("not a regular file (symlinks are not followed)".to_string());
    }
    if metadata.len() > MAX_GRAPH_FILE_BYTES {
        return Err(format!(
            "{} bytes, over the {}-byte graph file cap",
            metadata.len(),
            MAX_GRAPH_FILE_BYTES
        ));
    }
    let stamp = file_stamp(&metadata);
    let content = va_core::router::read_bounded_text(full, MAX_GRAPH_FILE_BYTES)
        .map_err(|e| format!("unreadable or non-UTF-8: {e}"))?;
    Ok((content, stamp))
}

fn join_stale(parts: Vec<Option<String>>) -> Option<String> {
    let kept: Vec<String> = parts.into_iter().flatten().collect();
    if kept.is_empty() {
        None
    } else {
        Some(kept.join("; "))
    }
}

pub(crate) fn graph_now_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

fn file_stamp(metadata: &std::fs::Metadata) -> (u64, u128) {
    let modified = metadata
        .modified()
        .ok()
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    (metadata.len(), modified)
}

impl RepoMap {
    pub fn new(root: &Path) -> Self {
        Self {
            root: root.to_path_buf(),
            files: BTreeMap::new(),
            generation: 0,
            updated_at_ms: 0,
            checked_at_ms: 0,
            stale_reason: None,
        }
    }

    /// Scan a workspace root honoring standard exclusions.
    /// Generation 1 of the live graph (ADR-096); later movement
    /// is `refresh_incremental`, never a blind full rescan.
    pub fn scan(root: &Path) -> Self {
        let mut map = Self::new(root);
        let exclusions = scan_exclusions(root);
        let collected = collect_indexable_files(root, &exclusions);
        let mut notes: Vec<String> = Vec::new();
        let mut total_bytes: u64 = 0;
        for rel in &collected.paths {
            let full = root.join(rel);
            match read_indexable(&full) {
                Ok((content, stamp)) => {
                    if total_bytes.saturating_add(content.len() as u64) > MAX_GRAPH_TOTAL_BYTES {
                        notes.push(format!(
                            "graph total cap of {MAX_GRAPH_TOTAL_BYTES} indexed bytes reached; remaining files not indexed"
                        ));
                        break;
                    }
                    total_bytes += content.len() as u64;
                    map.add_file_with_stamp(rel, &content, stamp);
                }
                Err(reason) => {
                    notes.push(format!(
                        "{} skipped: {reason}",
                        crate::display_rel_path(rel)
                    ));
                }
            }
        }
        // Bounded stated incompleteness: name the first few
        // skips, count the rest, never claim a fresh full map.
        let skip_note = if notes.is_empty() {
            None
        } else if notes.len() <= 3 {
            Some(notes.join("; "))
        } else {
            Some(format!(
                "{}; and {} more skipped file(s)",
                notes[..3].join("; "),
                notes.len() - 3
            ))
        };
        let now = graph_now_ms();
        map.generation = 1;
        map.updated_at_ms = now;
        map.checked_at_ms = now;
        map.stale_reason = join_stale(vec![collected.cap_stale, collected.skipped, skip_note]);
        map
    }

    /// Live-graph refresh (ADR-096): check-on-use, no watcher
    /// thread. One bounded stat sweep over indexable files;
    /// unchanged stamps are not read, moved stamps are
    /// hash-checked, and only content-changed/added files are
    /// rescanned for symbols/edges. Removed files drop out.
    /// External edits (user editing while a run or the desktop
    /// is open) are picked up here. Generation increments only
    /// on real content movement; an incomplete sweep states
    /// itself in `stale_reason` instead of claiming freshness.
    pub fn refresh_incremental(&mut self) -> GraphRefresh {
        let now = graph_now_ms();
        let exclusions = scan_exclusions(&self.root);
        let collected = collect_indexable_files(&self.root, &exclusions);
        let paths = collected.paths;
        let cap_stale = collected.cap_stale;
        let mut report = GraphRefresh {
            generation: self.generation,
            checked_files: paths.len(),
            ..GraphRefresh::default()
        };
        if let Some(reason) = cap_stale {
            // Partial data must not masquerade as a refresh:
            // keep the previous graph whole and say why.
            self.checked_at_ms = now;
            self.stale_reason = Some(reason.clone());
            report.stale_reason = Some(reason);
            return report;
        }
        let seen: BTreeSet<PathBuf> = paths.iter().cloned().collect();
        let mut stale: Option<String> = collected.skipped;
        let mut total_bytes: u64 = 0;
        for rel in &paths {
            let full = self.root.join(rel);
            let metadata = match std::fs::symlink_metadata(&full) {
                Ok(m) if m.is_file() && !m.file_type().is_symlink() => m,
                // Raced deletion or a symlink swapped in: the
                // removal pass drops any stale entry.
                _ => continue,
            };
            let stamp = file_stamp(&metadata);
            if let Some(entry) = self.files.get(rel) {
                if entry.modified_nanos != 0
                    && entry.file_len == stamp.0
                    && entry.modified_nanos == stamp.1
                {
                    total_bytes = total_bytes.saturating_add(entry.file_len);
                    report.unchanged_files += 1;
                    continue;
                }
            }
            let (content, stamp) = match read_indexable(&full) {
                Ok(pair) => pair,
                Err(reason) => {
                    stale = join_stale(vec![
                        stale,
                        Some(format!(
                            "{} skipped during graph refresh: {reason}",
                            crate::display_rel_path(rel)
                        )),
                    ]);
                    if self.files.remove(rel).is_some() {
                        report.removed_files += 1;
                    }
                    continue;
                }
            };
            if total_bytes.saturating_add(content.len() as u64) > MAX_GRAPH_TOTAL_BYTES {
                stale = join_stale(vec![
                    stale,
                    Some(format!(
                        "graph total cap of {MAX_GRAPH_TOTAL_BYTES} indexed bytes reached; {} not indexed",
                        crate::display_rel_path(rel)
                    )),
                ]);
                if self.files.remove(rel).is_some() {
                    report.removed_files += 1;
                }
                continue;
            }
            total_bytes += content.len() as u64;
            let hash = hash_file(&content);
            match self.files.get_mut(rel) {
                Some(entry) if entry.file_hash == hash => {
                    // Touched, not changed: restamp, no rescan.
                    entry.file_len = stamp.0;
                    entry.modified_nanos = stamp.1;
                    report.unchanged_files += 1;
                }
                Some(_) => {
                    self.add_file_with_stamp(rel, &content, stamp);
                    report.changed_files += 1;
                    report.rescanned_files += 1;
                }
                None => {
                    self.add_file_with_stamp(rel, &content, stamp);
                    report.added_files += 1;
                    report.rescanned_files += 1;
                }
            }
        }
        let removed: Vec<PathBuf> = self
            .files
            .keys()
            .filter(|path| !seen.contains(*path))
            .cloned()
            .collect();
        for path in removed {
            self.files.remove(&path);
            report.removed_files += 1;
        }
        self.checked_at_ms = now;
        self.stale_reason = stale.clone();
        report.stale_reason = stale;
        if report.changed() {
            self.generation = self.generation.saturating_add(1).max(1);
            self.updated_at_ms = now;
        } else if self.generation == 0 {
            self.generation = 1;
            self.updated_at_ms = now;
        }
        report.generation = self.generation;
        report
    }

    /// Age of the current generation in ms (0 when unknown).
    pub fn age_ms(&self) -> u64 {
        if self.updated_at_ms == 0 {
            0
        } else {
            graph_now_ms().saturating_sub(self.updated_at_ms)
        }
    }

    /// Add a single source file to the map.
    pub fn add_file(&mut self, rel_path: &Path, content: &str) {
        self.add_file_with_stamp(rel_path, content, (content.len() as u64, 0));
    }

    fn add_file_with_stamp(&mut self, rel_path: &Path, content: &str, stamp: (u64, u128)) {
        let file_hash = hash_file(content);
        let file_short_hash = short_hash(file_hash);
        let blocks = segment_blocks(content);
        let symbols = extract_symbols(rel_path, content, &blocks);
        let (imports, calls) = extract_references(rel_path, content, &symbols);
        let test_names = extract_test_names(content);
        if self.generation == 0 {
            self.generation = 1;
            self.updated_at_ms = graph_now_ms();
            self.checked_at_ms = self.updated_at_ms;
        }
        self.files.insert(
            rel_path.to_path_buf(),
            FileMapEntry {
                file_path: rel_path.to_path_buf(),
                file_hash,
                file_short_hash,
                blocks,
                symbols,
                imports,
                calls,
                test_names,
                file_len: stamp.0,
                modified_nanos: stamp.1,
            },
        );
    }

    /// Total count of indexed symbols.
    pub fn total_symbols(&self) -> usize {
        self.files.values().map(|f| f.symbols.len()).sum()
    }

    /// Total count of indexed blocks.
    pub fn total_blocks(&self) -> usize {
        self.files.values().map(|f| f.blocks.len()).sum()
    }

    /// Total files indexed.
    pub fn total_files(&self) -> usize {
        self.files.len()
    }

    /// The structured map as one JSON document, bounded to
    /// REPOMAP_DOCUMENT_MAX_BYTES pretty-printed bytes by
    /// default (ADR-639). The unbounded document was the
    /// largest default agent-facing surface in the tree
    /// (10,741,444 bytes over MCP on this repo, census wave
    /// 554): every block and symbol of every file, while the
    /// text rendering beside it was already token-budgeted.
    /// A map already inside the budget is returned unchanged,
    /// byte-identical. A larger one keeps the map identity
    /// (root, generation, stamps, stale reason) and the
    /// file/block/symbol totals, sheds block/symbol detail
    /// first (priority files keep their full entry while it
    /// fits, then a symbol prefix beside their identity),
    /// then whole file
    /// identities, keeping priority files first and the
    /// most-symbol files after them (ties by blocks, then
    /// path), so the bytes kept are the files an outer agent
    /// most likely orients on. Nothing is shed silently:
    /// `document_omitted` counts every shed file entry and
    /// block/symbol item, `document_full_bytes` states the
    /// unbounded size, and `document_full` names the exact
    /// full retrieval the caller states. An explicit full
    /// read never calls this; it is the caller's own budget
    /// decision and stays exact.
    pub fn bounded_json_document(
        &self,
        priority_files: &[PathBuf],
        full_retrieval: &str,
    ) -> serde_json::Value {
        let full = serde_json::to_value(self).unwrap_or(serde_json::Value::Null);
        let full_bytes = serde_json::to_string_pretty(&full).map_or(usize::MAX, |t| t.len());
        if full_bytes <= REPOMAP_DOCUMENT_MAX_BYTES {
            return full;
        }
        let total_files = self.total_files();
        let total_blocks = self.total_blocks();
        let total_symbols = self.total_symbols();
        // Ranked candidates: stated priority files first, in
        // stated order, then the rest by symbols, blocks,
        // path. Only bound priority paths reach here.
        let mut ranked: Vec<&PathBuf> = Vec::with_capacity(total_files);
        for path in priority_files {
            if self.files.contains_key(path) && !ranked.contains(&path) {
                ranked.push(path);
            }
        }
        let priority_count = ranked.len();
        let mut rest: Vec<&PathBuf> = self
            .files
            .keys()
            .filter(|path| !ranked.contains(path))
            .collect();
        rest.sort_by(|a, b| {
            let (fa, fb) = (&self.files[*a], &self.files[*b]);
            fb.symbols
                .len()
                .cmp(&fa.symbols.len())
                .then_with(|| fb.blocks.len().cmp(&fa.blocks.len()))
                .then_with(|| a.cmp(b))
        });
        ranked.extend(rest);

        let identity = |entry: &FileMapEntry| {
            serde_json::json!({
                "file_path": entry.file_path,
                "file_hash": entry.file_hash,
                "file_short_hash": entry.file_short_hash,
                "blocks_total": entry.blocks.len(),
                "symbols_total": entry.symbols.len(),
            })
        };
        // Placeholder accounting at its widest (the totals),
        // so the exact counts written after selection can
        // only shrink the document, never push it back over.
        let mut doc = serde_json::json!({
            "root": self.root,
            "generation": self.generation,
            "updated_at_ms": self.updated_at_ms,
            "checked_at_ms": self.checked_at_ms,
            "totals": {
                "files": total_files,
                "blocks": total_blocks,
                "symbols": total_symbols,
            },
            "files_shown": total_files,
            "files": {},
            "document_budget_bytes": REPOMAP_DOCUMENT_MAX_BYTES,
            "document_full_bytes": full_bytes,
            "document_full": full_retrieval,
            "document_omitted": {
                "files": {"dropped": total_files, "unit": "entries"},
                "blocks": {"dropped": total_blocks, "unit": "items"},
                "symbols": {"dropped": total_symbols, "unit": "items"},
            },
        });
        if let Some(reason) = &self.stale_reason {
            doc["stale_reason"] = serde_json::json!(reason);
            doc["document_omitted"]["stale_reason"] =
                serde_json::json!({"dropped": reason.len(), "unit": "bytes"});
        }
        let pretty_len = |value: &serde_json::Value| {
            serde_json::to_string_pretty(value).map_or(usize::MAX, |t| t.len())
        };
        // A stale reason alone past the budget keeps its
        // prefix; the shed bytes join the omission count.
        let mut stale_dropped = 0usize;
        while pretty_len(&doc) > REPOMAP_DOCUMENT_MAX_BYTES {
            let Some(reason) = doc
                .get("stale_reason")
                .and_then(|v| v.as_str())
                .map(str::to_string)
            else {
                break;
            };
            if reason.is_empty() {
                break;
            }
            let keep = reason.len() / 2;
            let mut end = keep;
            while end > 0 && !reason.is_char_boundary(end) {
                end -= 1;
            }
            stale_dropped += reason.len() - end;
            doc["stale_reason"] = serde_json::json!(&reason[..end]);
        }
        if stale_dropped > 0 {
            doc["document_omitted"]["stale_reason"] =
                serde_json::json!({"dropped": stale_dropped, "unit": "bytes"});
        } else if let Some(omitted) = doc["document_omitted"].as_object_mut() {
            omitted.remove("stale_reason");
        }

        let mut shown = 0usize;
        let mut shown_blocks = 0usize;
        let mut shown_symbols = 0usize;
        for (index, path) in ranked.iter().enumerate() {
            let entry = &self.files[*path];
            let key = path.display().to_string();
            // Priority files keep their full entry while it
            // fits; every other shown file keeps its identity
            // and counts, its detail counted as omitted.
            // Candidates carry the block/symbol detail they
            // actually state, so the omission counts reconcile
            // whatever survives.
            let mut candidates: Vec<(serde_json::Value, usize, usize)> =
                vec![(identity(entry), 0, 0)];
            if index < priority_count {
                candidates.insert(
                    0,
                    (
                        serde_json::to_value(entry).unwrap_or(serde_json::Value::Null),
                        entry.blocks.len(),
                        entry.symbols.len(),
                    ),
                );
                // A priority entry too large whole keeps its
                // identity plus the longest symbol prefix that
                // fits beside the document as it stands; the
                // shed symbols stay counted, never silent.
                let symbols = serde_json::to_value(&entry.symbols)
                    .unwrap_or(serde_json::Value::Array(Vec::new()));
                let prefix = |keep: usize| {
                    let mut value = identity(entry);
                    value["symbols"] = serde_json::Value::Array(
                        symbols
                            .as_array()
                            .map(|items| items[..keep.min(items.len())].to_vec())
                            .unwrap_or_default(),
                    );
                    value
                };
                let (mut lo, mut hi) = (0usize, entry.symbols.len());
                while lo < hi {
                    let mid = (lo + hi).div_ceil(2);
                    doc["files"][&key] = prefix(mid);
                    let fits = pretty_len(&doc) <= REPOMAP_DOCUMENT_MAX_BYTES;
                    if let Some(files) = doc["files"].as_object_mut() {
                        files.remove(&key);
                    }
                    if fits {
                        lo = mid;
                    } else {
                        hi = mid - 1;
                    }
                }
                if lo > 0 {
                    candidates.insert(1, (prefix(lo), 0, lo));
                }
            }
            for (value, blocks_shown, symbols_shown) in candidates {
                doc["files"][&key] = value;
                if pretty_len(&doc) <= REPOMAP_DOCUMENT_MAX_BYTES {
                    shown += 1;
                    shown_blocks += blocks_shown;
                    shown_symbols += symbols_shown;
                    break;
                }
                if let Some(files) = doc["files"].as_object_mut() {
                    files.remove(&key);
                }
            }
        }
        doc["files_shown"] = serde_json::json!(shown);
        doc["document_omitted"]["files"]["dropped"] = serde_json::json!(total_files - shown);
        doc["document_omitted"]["blocks"]["dropped"] =
            serde_json::json!(total_blocks - shown_blocks);
        doc["document_omitted"]["symbols"]["dropped"] =
            serde_json::json!(total_symbols - shown_symbols);
        doc
    }

    /// Find symbols matching a query name (substring or exact).
    pub fn find_symbols(&self, query: &str) -> Vec<&SymbolEntry> {
        let q = query.to_lowercase();
        let mut results = Vec::new();
        for file in self.files.values() {
            for sym in &file.symbols {
                if sym.name.to_lowercase().contains(&q) || sym.signature.to_lowercase().contains(&q)
                {
                    results.push(sym);
                }
            }
        }
        results
    }

    /// Find the block containing a line number in a file.
    pub fn find_block_for_line(&self, rel_path: &Path, line: usize) -> Option<&Block> {
        self.files.get(rel_path).and_then(|f| {
            f.blocks
                .iter()
                .find(|b| b.start_line <= line && line <= b.end_line)
        })
    }

    /// Render a compact, deterministic structural map within a token budget.
    ///
    /// Priority files are rendered first, followed by alphabetical workspace files.
    /// Token budget estimation uses standard ~4 characters per token heuristic.
    /// When the whole map does not fit, symbols are ranked by graph
    /// degree instead of alphabet (ADR-100, see `render_ranked`).
    pub fn render_within_budget(&self, max_tokens: usize, priority_files: &[PathBuf]) -> String {
        self.render_ranked(max_tokens, priority_files, None, &[])
    }

    /// Bind stated priority files to scanned files, or refuse
    /// by name. A priority that matched no scanned file used
    /// to drop silently in the render filter, so a typo, a
    /// directory, an escaping path, and an absolute path under
    /// the root all rendered the unprioritised map at success
    /// while the caller believed the file was emphasized.
    /// Root-relative spellings as listed by the map bind, as
    /// do `./` prefixes, lexically normalisable spellings, and
    /// absolute paths under the root; anything else refuses
    /// naming the stated value, and a partial list refuses
    /// whole rather than honouring the good half. `label` is
    /// how the calling surface names the argument (`--priority`
    /// on the CLI, `priority` over MCP), so the refusal names
    /// the fix in the caller's own vocabulary.
    pub fn bind_priority_files(
        &self,
        stated: &[PathBuf],
        label: &str,
    ) -> Result<Vec<PathBuf>, String> {
        let mut bound: Vec<PathBuf> = Vec::new();
        for path in stated {
            let shown = path.display().to_string();
            if shown.trim().is_empty() {
                return Err(format!(
                    "{label} is empty; state a root-relative path as listed by repomap, or drop {label}"
                ));
            }
            if self.files.contains_key(path) {
                if !bound.contains(path) {
                    bound.push(path.clone());
                }
                continue;
            }
            let rel = if path.is_absolute() {
                let absolute = lexical_normalize(path);
                let root = if self.root.is_absolute() {
                    lexical_normalize(&self.root)
                } else {
                    match std::env::current_dir() {
                        Ok(cwd) => lexical_normalize(&cwd.join(&self.root)),
                        Err(_) => lexical_normalize(&self.root),
                    }
                }
                .unwrap_or_else(|| self.root.clone());
                absolute
                    .as_ref()
                    .and_then(|a| a.strip_prefix(&root).ok())
                    .map(|r| r.to_path_buf())
            } else {
                Some(path.clone())
            };
            let normalized = rel.and_then(|r| lexical_normalize(&r));
            match normalized {
                Some(candidate) if self.files.contains_key(&candidate) => {
                    if !bound.contains(&candidate) {
                        bound.push(candidate);
                    }
                }
                _ => {
                    return Err(format!(
                        "{label} {shown} matches no scanned file under {}; state a root-relative path as listed by repomap, or drop {label}",
                        self.root.display()
                    ));
                }
            }
        }
        Ok(bound)
    }

    /// Ranked repomap render (ADR-100, graph decision engine II;
    /// ADR-149 personalized PageRank).
    ///
    /// When everything fits the budget the render is the old
    /// priority-then-alphabetical map, byte for byte. When it does
    /// not fit, the graph decides what survives. With a task or
    /// priority signal, symbols rank by personalized PageRank over
    /// exact/resolved edges (task-mentioned x50, priority-file x10,
    /// edge weight sqrt(refs), undirected — the Boss needs callers
    /// and callees alike), task-mentioned pinned first; measured on
    /// this repo that shows 180/219 one-hop task neighbours vs
    /// degree ranking's 75/219 at the same budget (ADR-149). With
    /// no signal the ADR-100 degree ranking stands unchanged —
    /// plain PageRank measured as churn without gain there.
    /// Ambiguous edges never rank anything — their target is not
    /// claimed. The rendered map states how many symbols were
    /// omitted and why, so a truncated map never masquerades as
    /// the whole repo.
    pub fn render_ranked(
        &self,
        max_tokens: usize,
        priority_files: &[PathBuf],
        task: Option<&str>,
        resolved: &[RepoEdge],
    ) -> String {
        // ADR-342: external boundaries refuse a stated zero
        // budget; the internal zero keeps the 2048 default.
        // A huge stated budget saturates the char limit instead
        // of overflowing (panic in debug, wrap in release).
        let token_budget = if max_tokens == 0 { 2048 } else { max_tokens };
        let char_limit = token_budget.saturating_mul(4);
        // ADR-394: the text map states the stale reason the
        // JSON map carries in stale_reason and the graph
        // surfaces state in their freshness line. A skipped
        // unreadable file used to vanish from this render, so
        // the CLI and MCP text maps and the planner prompt
        // map read as the whole repo. The statement rides
        // first and counts against the budget; a clean map
        // renders byte for byte as before.
        let stale_line = self
            .stale_reason
            .as_ref()
            .map(|reason| format!("[... repomap incomplete, STALE: {reason} ...]\n"));
        let stale_cost = stale_line.as_ref().map_or(0, |line| line.len());

        struct Item {
            file: PathBuf,
            line: String,
            name: String,
            degree: usize,
            score: f64,
            mentioned: bool,
            priority: bool,
            is_symbol: bool,
        }

        let priority: HashSet<PathBuf> = priority_files
            .iter()
            .map(|p| normalize_rel_path(p))
            .filter(|p| self.files.contains_key(p))
            .collect();
        let edges = self.edges_with_resolved(resolved);
        let degrees = symbol_degrees(&edges);

        let mut headers: BTreeMap<PathBuf, String> = BTreeMap::new();
        let mut per_file: BTreeMap<PathBuf, Vec<Item>> = BTreeMap::new();
        for (path, entry) in &self.files {
            if entry.symbols.is_empty() && entry.blocks.is_empty() {
                continue;
            }
            headers.insert(
                path.clone(),
                format!(
                    "{} file={} blocks={}:\n",
                    crate::display_rel_path(path),
                    entry.file_short_hash,
                    entry.blocks.len()
                ),
            );
            let mut items = Vec::new();
            if entry.symbols.is_empty() {
                for b in &entry.blocks {
                    items.push(Item {
                        file: path.clone(),
                        line: format!(
                            "  block {:04X} {}..{}: {}\n",
                            (b.hash >> 48) as u16,
                            b.start_line,
                            b.end_line,
                            truncate_chars(&b.signature, 60)
                        ),
                        name: String::new(),
                        degree: 0,
                        score: 0.0,
                        mentioned: false,
                        priority: priority.contains(path),
                        is_symbol: false,
                    });
                }
            } else {
                for sym in &entry.symbols {
                    items.push(Item {
                        file: path.clone(),
                        line: format!(
                            "  {} {} {} {}..{}\n",
                            sym.kind.as_str(),
                            sym.name,
                            sym.block_short_hash,
                            sym.block_range.0,
                            sym.block_range.1
                        ),
                        degree: degrees
                            .get(&(path.clone(), sym.name.clone()))
                            .copied()
                            .unwrap_or(0),
                        score: 0.0,
                        mentioned: task.is_some_and(|t| task_mentions_symbol(t, &sym.name)),
                        priority: priority.contains(path),
                        name: sym.name.clone(),
                        is_symbol: true,
                    });
                }
            }
            per_file.insert(path.clone(), items);
        }

        let total_cost: usize = per_file
            .iter()
            .map(|(path, items)| {
                headers[path].len() + 1 + items.iter().map(|i| i.line.len()).sum::<usize>()
            })
            .sum();
        if total_cost + stale_cost <= char_limit {
            // Everything fits: priority files first, then
            // alphabetical, symbols in source order (pre-ADR-100).
            let mut ordered: Vec<&PathBuf> = Vec::new();
            let mut seen = HashSet::new();
            for p in priority_files {
                let norm = normalize_rel_path(p);
                if per_file.contains_key(&norm) && seen.insert(norm.clone()) {
                    if let Some((k, _)) = per_file.get_key_value(&norm) {
                        ordered.push(k);
                    }
                }
            }
            for k in per_file.keys() {
                if seen.insert(k.clone()) {
                    ordered.push(k);
                }
            }
            let mut out = String::with_capacity(total_cost + stale_cost);
            if let Some(line) = &stale_line {
                out.push_str(line);
            }
            for path in ordered {
                out.push_str(&headers[path]);
                for item in &per_file[path] {
                    out.push_str(&item.line);
                }
                out.push('\n');
            }
            return out;
        }

        // Over budget: rank every item; hubs survive, leaves go.
        let total_symbols: usize = per_file
            .values()
            .flat_map(|items| items.iter())
            .filter(|i| i.is_symbol)
            .count();
        let total_blocks: usize = per_file
            .values()
            .flat_map(|items| items.iter())
            .filter(|i| !i.is_symbol)
            .count();
        // ADR-149: personalized PageRank only when a signal
        // exists; no signal keeps ADR-100 degree order exactly
        // (priority is empty then, so the old sort is preserved).
        let has_signal = per_file
            .values()
            .flat_map(|items| items.iter())
            .any(|i| i.mentioned || i.priority);
        if has_signal {
            let rank_items: Vec<((PathBuf, String), bool, bool)> = per_file
                .iter()
                .flat_map(|(file, items)| {
                    items
                        .iter()
                        .filter(|i| i.is_symbol)
                        .map(move |i| ((file.clone(), i.name.clone()), i.mentioned, i.priority))
                })
                .collect();
            let scores = personalized_pagerank(&rank_items, &edges);
            for items in per_file.values_mut() {
                for item in items.iter_mut() {
                    if item.is_symbol {
                        item.score = scores
                            .get(&(item.file.clone(), item.name.clone()))
                            .copied()
                            .unwrap_or(0.0);
                    }
                }
            }
        }
        let mut ranked: Vec<&Item> = per_file.values().flat_map(|items| items.iter()).collect();
        ranked.sort_by(|a, b| {
            b.mentioned
                .cmp(&a.mentioned)
                .then(b.score.total_cmp(&a.score))
                .then(b.degree.cmp(&a.degree))
                .then(a.file.cmp(&b.file))
                .then(a.name.cmp(&b.name))
                .then(a.line.cmp(&b.line))
        });
        // Reserve room for the omitted statement itself and
        // the stale statement, so neither pushes the render
        // past the stated budget uncounted.
        let fill_limit = char_limit
            .saturating_sub(280.min(char_limit / 2))
            .saturating_sub(stale_cost);
        let mut used = 0usize;
        let mut selected: Vec<&Item> = Vec::new();
        let mut selected_files: HashSet<&PathBuf> = HashSet::new();
        for item in ranked {
            let header_cost = if selected_files.contains(&item.file) {
                0
            } else {
                headers[&item.file].len() + 1
            };
            if used + header_cost + item.line.len() > fill_limit {
                continue; // a shorter later item may still fit
            }
            used += header_cost + item.line.len();
            selected_files.insert(&item.file);
            selected.push(item);
        }
        let shown_symbols = selected.iter().filter(|i| i.is_symbol).count();
        let shown_blocks = selected.iter().filter(|i| !i.is_symbol).count();

        // Group by file; files ordered by their best-ranked item,
        // items inside a file in rank order (hubs first).
        let mut file_order: Vec<&PathBuf> = Vec::new();
        let mut by_file: BTreeMap<&PathBuf, Vec<&Item>> = BTreeMap::new();
        for item in &selected {
            if !by_file.contains_key(&item.file) {
                file_order.push(&item.file);
            }
            by_file.entry(&item.file).or_default().push(item);
        }
        let mut out = String::with_capacity(char_limit.min(64 * 1024));
        if let Some(line) = &stale_line {
            out.push_str(line);
        }
        for path in file_order {
            out.push_str(&headers[path]);
            for item in &by_file[path] {
                out.push_str(&item.line);
            }
            out.push('\n');
        }
        let ranking = if has_signal {
            "ranked by personalized PageRank over exact/resolved edges (task-mentioned x50, priority x10, sqrt refs; task-mentioned first)"
        } else {
            "ranked by graph degree (exact/resolved edges only, task-mentioned first)"
        };
        let omitted_order = if has_signal {
            "lowest rank first"
        } else {
            "lowest degree first"
        };
        out.push_str(&format!(
            "[... repomap truncated to fit token budget of {token_budget} tokens: {ranking}; {shown_symbols} of {total_symbols} symbols shown, {} omitted ({omitted_order}){} ...]\n",
            total_symbols - shown_symbols,
            if total_blocks > shown_blocks {
                format!("; {} block outline(s) omitted", total_blocks - shown_blocks)
            } else {
                String::new()
            }
        ));
        out
    }
}

/// Boss orientation bounds (ADR-422, wave 337). The total
/// budget is explicit and caller-stated on every surface: a
/// zero, undersized, or oversized budget refuses instead of
/// defaulting or clamping, so the measured understanding cost
/// is always the cost the Boss agreed to pay.
pub const ORIENT_MIN_BUDGET_BYTES: usize = 256;
pub const ORIENT_MAX_BUDGET_BYTES: usize = 1_048_576;
pub const ORIENT_MIN_STEP_BYTES: usize = 256;
pub const ORIENT_MAX_STEP_BYTES: usize = 65_536;
/// Default per-step chunk when the caller states only the
/// total budget: the smaller of the budget and this cap, so a
/// large budget still expands stepwise instead of dumping the
/// whole map in step 0.
pub const ORIENT_DEFAULT_STEP_CAP_BYTES: usize = 8_192;
pub const ORIENT_MAX_QUERY_BYTES: usize = 4_096;
pub const ORIENT_MAX_SEEN_IDS: usize = 10_000;
pub const ORIENT_MAX_STEP: usize = 1_000;
/// Incident edges shown per revealed entry, exact/resolved
/// first. Past the cap the omission is counted in the
/// document, never silent. ADR-489 (wave 404) lowered the
/// cap from 12 to 3 after the real-repo corpus measured
/// shown edges eating about half the step budget (11 edges
/// beside 5 entries on one 4000-byte step), starving the
/// file/symbol map the budget was stated for; omitted
/// incident edges stay counted in the document. ADR-543
/// (wave 458) lowered it to 2: at cap 3 shown edges still
/// spent the chunk ahead of a correct file inside the
/// strength band (pairing.rs), and cap 1 measured worse
/// precision than cap 2 on the same corpus.
pub const ORIENT_MAX_EDGES_PER_ENTRY: usize = 2;
/// Entries per file admitted in the first selection pass
/// (ADR-489, wave 404): the real-repo corpus measured whole
/// chunks spent on many symbols of a few wrong files while
/// the named file never revealed, so selection first admits
/// at most this many entries per file in rank order, then a
/// second pass fills the remaining chunk in rank order.
pub const ORIENT_FIRST_PASS_PER_FILE: usize = 2;
/// Fraction of the strongest unseen match strength an entry
/// must reach to reveal in the same orientation step
/// (ADR-543, wave 458): the real-repo corpus measured the
/// correct file at match_strength 10-25 while the chunk
/// filled with single-common-token files at strength 3-8, so
/// file precision was 21/106 at recall 21/24. A step now
/// reveals the strong band; weaker matches stay ranked for
/// the next expansion step, whose floor is recomputed over
/// the then-unseen entries, so expansion still reaches
/// every entry and graph-rank padding (strength 0) reveals
/// only once no matched entry remains unseen. Only a
/// strong task mention is exempt (ADR-608, wave 523): the
/// 72-task corpus measured any-mention exemption admitting
/// 45 false-positive files below the floor beside no true
/// positive, because a generic word (`probe`, `model`)
/// mentioned a symbol in files the task was not about.
/// Test files (unless the query states a test token) and
/// module re-export files also defer past the step even
/// inside the band; expansion reaches every deferred
/// entry once no strong-band source entry remains unseen,
/// and the no-floor retry still reveals them when they
/// are the only matches.
pub const ORIENT_STEP_STRENGTH_FLOOR_RATIO: f64 = 0.4;
/// Entries per file admitted in one orientation step
/// (ADR-543, wave 458): the second selection pass filled
/// the chunk with more symbols of the strongest files
/// (auth.rs, offers.py), so a weaker correct file inside
/// the strength band never revealed at step 0; capping
/// one step at this many entries per file spends the
/// chunk on the next files instead, and expansion
/// reveals the capped file's remaining symbols.
pub const ORIENT_MAX_ENTRIES_PER_FILE_STEP: usize = 3;
/// Query words that state the question, not the code
/// (ADR-423, wave 338): filtered before matching so `how
/// does routing work` seeds on `routing`, not on every
/// `work*` symbol in the repo. A query of only stopwords
/// matches nothing and answers low confidence honestly.
pub const ORIENT_STOPWORDS: &[&str] = &[
    "about", "add", "after", "all", "also", "and", "any", "are", "because", "been", "before",
    "being", "between", "both", "but", "can", "could", "did", "does", "doing", "done", "each",
    "for", "from", "get", "gets", "has", "have", "how", "into", "its", "just", "like", "make",
    "makes", "more", "most", "not", "now", "only", "other", "our", "out", "over", "should", "some",
    "such", "than", "that", "the", "their", "them", "then", "there", "these", "they", "this",
    "through", "under", "use", "used", "uses", "using", "was", "were", "what", "when", "where",
    "which", "while", "who", "why", "will", "with", "work", "worked", "working", "works", "would",
    "you", "your",
];
/// Low-confidence widening factor (ADR-423): the effective
/// step chunk doubles, capped by the remaining total budget
/// and `ORIENT_MAX_STEP_BYTES`, and the receipt states the
/// chunk it widened from.
pub const ORIENT_WIDEN_FACTOR: usize = 2;

/// One Boss orientation request (ADR-422). Stateless by
/// design: the caller carries `seen_ids` and `spent_bytes`
/// from the previous receipt back in, so no ledger is written
/// and the receipt in the response is the whole record. The
/// stated spend is validated for coherence (never past the
/// budget, step 0 spends nothing) but cannot be server-verified
/// without a persisted ledger; that limit is stated in the
/// document basis.
#[derive(Debug, Clone, Default)]
pub struct OrientRequest {
    pub query: String,
    pub budget_bytes: usize,
    pub step_bytes: Option<usize>,
    pub step: usize,
    pub spent_bytes: usize,
    pub seen_ids: Vec<String>,
    pub seen_files: Vec<PathBuf>,
}

/// One ranked file/symbol entry revealed by an orientation
/// step. `id` is the exact value to carry back in `seen_ids`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OrientEntry {
    pub id: String,
    pub rank: usize,
    pub file: String,
    pub symbol: String,
    pub kind: String,
    pub line: usize,
    pub block_range: (usize, usize),
    pub block_short_hash: String,
    /// `task_mentioned` (the query names the symbol),
    /// `query_match` (a query word matches a symbol/path
    /// segment), or `graph_rank` (revealed by graph rank
    /// alone). The reason is stated, never inferred silently.
    pub reason: String,
    pub score: f64,
    /// Matcher strength (ADR-423, wave 338): sum of inverse
    /// document frequency over the query tokens this entry
    /// matched, so a rare token (`endpoint`) outweighs a
    /// common one (`model`); 0 for graph-rank entries. Stated
    /// per entry, never a hidden sort key alone.
    pub match_strength: f64,
    pub degree: usize,
}

/// One dependency edge incident to a revealed entry. Exact and
/// resolved edges ride in `exact_edges`; ambiguous edges ride
/// separately in `ambiguous_edges` with `to_file: null` and
/// their candidate count, and never decide ranking inclusion.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OrientEdge {
    pub from_file: String,
    pub from_symbol: Option<String>,
    pub to_file: Option<String>,
    pub to_symbol: String,
    pub kind: String,
    pub confidence: String,
    pub candidates: usize,
}

/// The receipt for one orientation step: what this step cost,
/// what understanding has cost so far, and what budget is
/// left. `cumulative_bytes` never exceeds `budget_bytes`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OrientReceipt {
    pub step: usize,
    pub budget_bytes: usize,
    pub step_bytes: usize,
    /// Set when low match confidence widened this step's chunk
    /// past the stated/default `step_bytes` (ADR-423): the
    /// chunk the caller asked for, so the widening is stated
    /// in the receipt, never silent. `step_bytes` above is
    /// the effective chunk actually used.
    pub widened_from_step_bytes: Option<usize>,
    pub bytes_spent_this_step: usize,
    pub cumulative_bytes: usize,
    pub remaining_bytes: usize,
    pub entries_revealed: usize,
    pub files_revealed: usize,
    pub symbols_revealed: usize,
    pub exact_edges_shown: usize,
    pub ambiguous_edges_shown: usize,
    pub incident_edges_omitted: usize,
    /// What the byte counts measure, stated in every document
    /// so the receipt is never read as a whole-response size.
    pub basis: String,
}

/// The orientation document every surface returns (ADR-422):
/// the ranked chunk for this step, exact and ambiguous edges
/// separated, the receipt, and one exact `next_action`
/// (`expand` | `cut_slice` | `budget_exhausted`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OrientDoc {
    pub status: String,
    pub query: String,
    pub repo_fingerprint: String,
    pub generation: u64,
    pub stale_reason: Option<String>,
    pub total_files: usize,
    pub total_symbols: usize,
    pub total_entries: usize,
    pub query_matched_entries: usize,
    /// Matcher confidence (ADR-423): `high` when the query
    /// matched a narrow set through at least one rare token,
    /// `low` when matches are broad or only common tokens
    /// matched, `none` when nothing matched. Low/none widens
    /// the step chunk automatically (receipt states it) and
    /// admits graph-rank entries; high confidence reveals
    /// matched entries without graph-rank padding.
    pub match_confidence: String,
    /// The measured numbers behind `match_confidence`:
    /// matched entries, matched tokens, rarest token share.
    pub match_confidence_basis: String,
    pub entries: Vec<OrientEntry>,
    pub files_revealed: Vec<String>,
    pub exact_edges: Vec<OrientEdge>,
    pub ambiguous_edges: Vec<OrientEdge>,
    pub revealed_ids: Vec<String>,
    /// Cumulative seen ids (stated plus revealed), ready to
    /// pass back verbatim on the next expansion.
    pub seen_ids: Vec<String>,
    pub remaining_entries: usize,
    pub receipt: OrientReceipt,
    pub next_action: String,
    pub next_action_detail: String,
}

/// Round to 6 decimals for the orient document, normalising
/// negative zero: a cold agent switching on the JSON must
/// never read `-0.0` as a distinct strength or score.
fn rounded6(value: f64) -> f64 {
    let rounded = (value * 1_000_000.0).round() / 1_000_000.0;
    if rounded == 0.0 {
        0.0
    } else {
        rounded
    }
}

/// Word segments of a symbol name or path for query matching:
/// split on non-alphanumerics and camelCase transitions,
/// lowercased. Segment equality (never substring) keeps a
/// query word like `the` from matching inside `other`;
/// equality is judged on `orient_stem` forms, so a stranger's
/// morphological variant (`routing`, `taxes`, `verifying`)
/// binds the segment it names (`router`, `tax`, `verify`).
pub(crate) fn orient_segments(text: &str) -> BTreeSet<String> {
    let mut segments = BTreeSet::new();
    let mut current = String::new();
    let mut prev_lower = false;
    for ch in text.chars() {
        if !ch.is_alphanumeric() {
            if !current.is_empty() {
                segments.insert(current.to_lowercase());
                current = String::new();
            }
            prev_lower = false;
        } else if ch.is_uppercase() && prev_lower && !current.is_empty() {
            segments.insert(current.to_lowercase());
            current = String::new();
            current.push(ch);
            prev_lower = false;
        } else {
            prev_lower = ch.is_lowercase() || ch.is_numeric();
            current.push(ch);
        }
    }
    if !current.is_empty() {
        segments.insert(current.to_lowercase());
    }
    segments
}

/// Deterministic light stem for orient/prior-art matching
/// (ADR-439): the same suffix rules on query tokens and on
/// path/symbol/archive segments, so equality survives the
/// morphological variants a cold agent actually writes.
/// Measured on the expanded corpus before this stem:
/// precision 22/52, recall 22/26, with four tasks at
/// confidence `none` revealing graph-rank padding instead
/// of the named files. Rules are suffix-only and bounded;
/// a stem is a match key, never shown as a symbol name.
pub(crate) fn orient_stem(word: &str) -> String {
    let mut stem = word.to_string();
    if stem.len() <= 3 {
        return stem;
    }
    if stem.len() > 4 && (stem.ends_with("ies") || stem.ends_with("ied")) {
        stem.truncate(stem.len() - 3);
        stem.push('y');
        return stem;
    }
    if stem.len() > 6 && stem.ends_with("ing") {
        stem.truncate(stem.len() - 3);
        undouble(&mut stem);
    } else if stem.len() > 5 && stem.ends_with("ed") {
        stem.truncate(stem.len() - 2);
        undouble(&mut stem);
    } else if stem.len() > 6 && stem.ends_with("ion") {
        stem.truncate(stem.len() - 3);
    }
    if stem.len() >= 6 && stem.ends_with("er") {
        stem.truncate(stem.len() - 2);
        // ADR-543: `verifier` stems to `verifi` while
        // `verifying` stems to `verify`; restore the `y`
        // the agent noun turned into `i` (carrier/carry,
        // supplier/supply) so the two bind.
        if stem.len() > 4 && stem.ends_with('i') {
            stem.truncate(stem.len() - 1);
            stem.push('y');
        }
    }
    if stem.len() > 4 && stem.ends_with("es") {
        stem.truncate(stem.len() - 2);
    } else if stem.len() >= 4 && stem.ends_with('s') && !stem.ends_with("ss") {
        stem.truncate(stem.len() - 1);
    }
    if stem.len() > 4 && stem.ends_with('e') {
        stem.truncate(stem.len() - 1);
    }
    stem
}

/// Whether a display path is a test file (ADR-489, wave
/// 403): a `tests`/`test`/`__tests__` path segment, or a
/// file name starting `test_`/`test-` or ending
/// `_test`/`-test`/`.test`/`.spec` before its extension.
/// The real-repo corpus measured test files crowding the
/// source file a task named out of the step chunk, so test
/// entries rank after source entries of the same match
/// class unless the query itself states a test token.
pub(crate) fn orient_is_test_file(display: &str) -> bool {
    let mut segments = display.split('/').peekable();
    while let Some(segment) = segments.next() {
        if segments.peek().is_some() {
            if matches!(segment, "tests" | "test" | "__tests__") {
                return true;
            }
        } else {
            let stem = segment.rsplit_once('.').map_or(segment, |(stem, _)| stem);
            if stem == "tests"
                || stem == "test"
                || stem.starts_with("test_")
                || stem.starts_with("test-")
                || stem.ends_with("_test")
                || stem.ends_with("-test")
                || stem.ends_with(".test")
                || stem.ends_with("_tests")
                || stem.ends_with("-tests")
                || stem.ends_with(".tests")
                || stem.ends_with(".spec")
            {
                return true;
            }
        }
    }
    false
}

/// Whether a display path is a module re-export file
/// (`lib.*`, `mod.*`, `index.*`, `__init__.*`): it restates
/// names defined elsewhere, so a step defers it behind the
/// definition files (wave 523 corpus: module files were
/// false-positive files in the first chunk, never the named
/// file). `main.*` is not a re-export file: an entry point
/// is a definition file a task can name.
pub(crate) fn orient_is_module_file(display: &str) -> bool {
    let stem = display
        .rsplit('/')
        .next()
        .unwrap_or_default()
        .split('.')
        .next()
        .unwrap_or_default();
    matches!(stem, "lib" | "mod" | "index" | "__init__")
}

/// Whether a task-mentioned symbol name is distinctive
/// enough to rank above every query match (ADR-489, wave
/// 403): a name with a separator, a camelCase transition,
/// or at least six characters. The real-repo corpus
/// measured generic short names (`run`, `parse`) mentioned
/// by ordinary task words filling the whole chunk ahead of
/// the rare-token file the task named; a weak mention still
/// counts as a query match and states reason
/// `task_mentioned`, it just does not dominate ranking.
pub(crate) fn orient_mentioned_strong(name: &str) -> bool {
    name.len() >= 6 || name.contains('_') || name.chars().any(|ch| ch.is_uppercase())
}

/// Whether a query token and a path/symbol segment (both
/// already `orient_stem` forms) match as abbreviation and
/// expansion (ADR-543, wave 458): one is a prefix of the
/// other, the shorter is at least four characters, and the
/// longer extends it by at least three, so `authentication`
/// binds `auth`, `protocol` binds `proto`, `configuration`
/// binds `config`, and a stated `auth` binds an
/// `authentication` segment, while short prefixes (`cat`
/// for `category`, `dir` for `directory`) and near-length
/// neighbours sharing a prefix (`portal`/`port`,
/// `format`/`form`, `signal`/`sign`) never match. The
/// real-repo corpus measured abbreviation synonyms as its
/// only two recall misses (21/24). An abbreviation symbol
/// segment weighs half an exact symbol hit; an
/// abbreviation filename segment keeps the filename
/// weight, since the filename is the evidence either way
/// and half weight left proto.rs below the step floor.
pub(crate) fn orient_abbrev_match(query_token: &str, segment: &str) -> bool {
    let (shorter, longer) = if query_token.len() <= segment.len() {
        (query_token, segment)
    } else {
        (segment, query_token)
    };
    shorter.len() >= 4 && longer.len() >= shorter.len() + 3 && longer.starts_with(shorter)
}

fn undouble(stem: &mut String) {
    let bytes = stem.as_bytes();
    if bytes.len() >= 2
        && bytes[bytes.len() - 1] == bytes[bytes.len() - 2]
        && !b"aeiou".contains(&bytes[bytes.len() - 1])
    {
        stem.truncate(stem.len() - 1);
    }
}

impl RepoMap {
    /// Boss orientation (ADR-422, wave 337): understand first,
    /// then cut, then execute. Step 0 reveals the top ranked
    /// file/symbol chunk for `query` within the explicit total
    /// byte budget; each expansion (the caller passes the
    /// receipt's `seen_ids` and `cumulative_bytes` back as
    /// `seen_ids`/`spent_bytes` with `step + 1`) reveals the
    /// next ranked chunk not already seen, so exploratory
    /// whole-codebase work pays a measured, receipted cost
    /// instead of an unbounded dump. Ranking reuses the
    /// repomap personalized PageRank over exact/resolved edges
    /// only (task-mentioned and query-matched symbols seed it);
    /// ambiguous edges are labelled and shown separately and
    /// never rank or include anything. Read-only: nothing is
    /// written; the receipt rides in the document.
    ///
    /// Byte accounting: an entry or shown edge costs its
    /// compact-JSON byte length plus one newline byte. The
    /// cumulative spend never exceeds the stated budget; a
    /// single entry may exceed the per-step chunk only when it
    /// is the step's first entry and still fits the remaining
    /// total, so expansion always makes progress or states
    /// `budget_exhausted`. Every stated argument binds or
    /// refuses by name (both the MCP and CLI spellings).
    pub fn orient(&self, request: &OrientRequest) -> Result<OrientDoc, String> {
        let query = request.query.trim();
        if query.is_empty() {
            return Err(
                "`query` (--query) is empty; state the task or question to orient on".to_string(),
            );
        }
        if request.query.len() > ORIENT_MAX_QUERY_BYTES {
            return Err(format!(
                "`query` (--query) is {} bytes, over the {ORIENT_MAX_QUERY_BYTES}-byte cap; state a shorter task or question",
                request.query.len()
            ));
        }
        if request.query.contains('\0') {
            return Err("`query` (--query) contains a NUL byte; state plain task text".to_string());
        }
        if !(ORIENT_MIN_BUDGET_BYTES..=ORIENT_MAX_BUDGET_BYTES).contains(&request.budget_bytes) {
            return Err(format!(
                "`budget_bytes` (--budget-bytes) must be in {ORIENT_MIN_BUDGET_BYTES}..={ORIENT_MAX_BUDGET_BYTES}, got {}; the budget is refused, not defaulted or clamped",
                request.budget_bytes
            ));
        }
        let step_bytes = match request.step_bytes {
            Some(step) => {
                if !(ORIENT_MIN_STEP_BYTES..=ORIENT_MAX_STEP_BYTES).contains(&step) {
                    return Err(format!(
                        "`step_bytes` (--step-bytes) must be in {ORIENT_MIN_STEP_BYTES}..={ORIENT_MAX_STEP_BYTES}, got {step}; the chunk size is refused, not clamped"
                    ));
                }
                if step > request.budget_bytes {
                    return Err(format!(
                        "`step_bytes` (--step-bytes) {step} exceeds `budget_bytes` (--budget-bytes) {}; state a step no larger than the total budget, or drop `step_bytes` for the default chunk",
                        request.budget_bytes
                    ));
                }
                step
            }
            None => request.budget_bytes.min(ORIENT_DEFAULT_STEP_CAP_BYTES),
        };
        if request.step > ORIENT_MAX_STEP {
            return Err(format!(
                "`step` (--step) must be in 0..={ORIENT_MAX_STEP}, got {}; restart orientation at step 0 with a fresh budget instead of expanding without bound",
                request.step
            ));
        }
        if request.spent_bytes > request.budget_bytes {
            return Err(format!(
                "`spent_bytes` (--spent-bytes) {} exceeds `budget_bytes` (--budget-bytes) {}; pass the previous receipt's cumulative_bytes, or raise the budget",
                request.spent_bytes, request.budget_bytes
            ));
        }
        if request.seen_ids.len() > ORIENT_MAX_SEEN_IDS {
            return Err(format!(
                "`seen_ids` (--seen-id) states {} ids, over the {ORIENT_MAX_SEEN_IDS} cap; cut the slice from what is already revealed instead of expanding further",
                request.seen_ids.len()
            ));
        }
        let mut seen_id_set: BTreeSet<&str> = BTreeSet::new();
        for id in &request.seen_ids {
            if id.trim().is_empty() || id.len() > 1024 || id.contains('\0') {
                return Err(format!(
                    "`seen_ids` (--seen-id) entry {id:?} is not a revealed entry id; pass the previous document's seen_ids verbatim"
                ));
            }
            if !seen_id_set.insert(id.as_str()) {
                return Err(format!(
                    "`seen_ids` (--seen-id) lists {id} twice; pass each revealed id once, exactly as the previous document stated it"
                ));
            }
        }
        if request.step == 0 && (request.spent_bytes > 0 || !request.seen_ids.is_empty()) {
            return Err(
                "`step` (--step) 0 is the first chunk and spends nothing; drop `seen_ids`/`spent_bytes` (--seen-id/--spent-bytes) for step 0, or state the step the previous receipt reported plus one"
                    .to_string(),
            );
        }
        if request.step > 0 && (request.spent_bytes == 0 || request.seen_ids.is_empty()) {
            return Err(
                "an expansion step states what earlier steps revealed and spent; pass the previous document's seen_ids and receipt cumulative_bytes as `seen_ids`/`spent_bytes` (--seen-id/--spent-bytes), or restart at step 0"
                    .to_string(),
            );
        }
        let seen_files =
            self.bind_priority_files(&request.seen_files, "`seen_files` (--seen-file)")?;
        let seen_file_set: BTreeSet<PathBuf> = seen_files.into_iter().collect();

        // Ranked entries: every symbol, plus a block outline
        // entry for files with no symbols (the render_ranked
        // shape), so a symbol-less file is still orientable.
        let edges = self.edges();
        let degrees = symbol_degrees(&edges);
        let query_tokens: BTreeSet<String> = orient_segments(query)
            .into_iter()
            .filter(|token| token.len() >= 3 && !ORIENT_STOPWORDS.contains(&token.as_str()))
            .map(|token| orient_stem(&token))
            .collect();
        struct Ranked {
            entry: OrientEntry,
            file_path: PathBuf,
            mentioned: bool,
            query_match: bool,
            test_file: bool,
            /// Matched query token to evidence weight
            /// (ADR-543): exact filename segment 2, exact
            /// directory or symbol segment 1, abbreviation
            /// filename segment 2, abbreviation symbol
            /// segment 0.5; a token keeps its strongest
            /// evidence.
            matched_weights: BTreeMap<String, f64>,
        }
        let mut ranked: Vec<Ranked> = Vec::new();
        for (path, file) in &self.files {
            if file.symbols.is_empty() && file.blocks.is_empty() {
                continue;
            }
            let display = crate::display_rel_path(path);
            let (dir_part, file_part) = match display.rsplit_once('/') {
                Some((dir, file)) => (dir, file),
                None => ("", display.as_str()),
            };
            let filename_segments: BTreeSet<String> = orient_segments(file_part)
                .into_iter()
                .map(|segment| orient_stem(&segment))
                .collect();
            let dir_segments: BTreeSet<String> = orient_segments(dir_part)
                .into_iter()
                .map(|segment| orient_stem(&segment))
                .collect();
            let path_match = query_tokens
                .iter()
                .any(|token| filename_segments.contains(token) || dir_segments.contains(token));
            // File-level evidence every entry of this file
            // carries: the filename names the file, a
            // directory segment only places it, so an exact
            // directory token weighs a symbol hit, not double
            // (ADR-543; ADR-489 weighed the whole path
            // double, and same-directory siblings filled the
            // corpus chunk on the shared directory token).
            let mut file_weights: BTreeMap<String, f64> = BTreeMap::new();
            for token in &query_tokens {
                let weight = if filename_segments.contains(token) {
                    2.0
                } else if dir_segments.contains(token) {
                    1.0
                } else if filename_segments
                    .iter()
                    .any(|segment| orient_abbrev_match(token, segment))
                {
                    2.0
                } else {
                    continue;
                };
                file_weights.insert(token.clone(), weight);
            }
            // ADR-438: the `.ai/` contract is owned by the
            // archive surfaces (prior-art, incidents,
            // baseline); orientation reveals the file/symbol
            // map for cutting a slice, so contract blocks
            // enter only when the query names their path,
            // never as graph-rank padding spending the budget
            // a cold agent stated for source.
            if display.starts_with(".ai/") && !path_match {
                continue;
            }
            if file.symbols.is_empty() {
                for block in &file.blocks {
                    let symbol = format!("block_{:04X}", (block.hash >> 48) as u16);
                    ranked.push(Ranked {
                        entry: OrientEntry {
                            id: format!(
                                "{display}#{symbol}@{}:{}",
                                block.start_line,
                                short_hash(block.hash)
                            ),
                            rank: 0,
                            file: display.clone(),
                            symbol,
                            kind: "block".to_string(),
                            line: block.start_line,
                            block_range: (block.start_line, block.end_line),
                            block_short_hash: short_hash(block.hash),
                            reason: if file_weights.is_empty() {
                                "graph_rank".to_string()
                            } else {
                                "query_match".to_string()
                            },
                            score: 0.0,
                            match_strength: 0.0,
                            degree: 0,
                        },
                        file_path: path.clone(),
                        mentioned: false,
                        query_match: !file_weights.is_empty(),
                        test_file: orient_is_test_file(&display),
                        matched_weights: file_weights.clone(),
                    });
                }
            } else {
                for sym in &file.symbols {
                    let mentioned = task_mentions_symbol(query, &sym.name);
                    let symbol_segments: BTreeSet<String> = orient_segments(&sym.name)
                        .into_iter()
                        .map(|segment| orient_stem(&segment))
                        .collect();
                    let mut matched_weights = file_weights.clone();
                    for token in &query_tokens {
                        let weight = if symbol_segments.contains(token) {
                            1.0
                        } else if symbol_segments
                            .iter()
                            .any(|segment| orient_abbrev_match(token, segment))
                        {
                            0.5
                        } else {
                            continue;
                        };
                        let slot = matched_weights.entry(token.clone()).or_insert(0.0);
                        *slot = slot.max(weight);
                    }
                    let query_match = !matched_weights.is_empty();
                    ranked.push(Ranked {
                        entry: OrientEntry {
                            id: format!(
                                "{display}#{}@{}:{}",
                                sym.name, sym.line, sym.block_short_hash
                            ),
                            rank: 0,
                            file: display.clone(),
                            symbol: sym.name.clone(),
                            kind: sym.kind.as_str().to_string(),
                            line: sym.line,
                            block_range: sym.block_range,
                            block_short_hash: sym.block_short_hash.clone(),
                            reason: if mentioned {
                                "task_mentioned".to_string()
                            } else if query_match {
                                "query_match".to_string()
                            } else {
                                "graph_rank".to_string()
                            },
                            score: 0.0,
                            match_strength: 0.0,
                            degree: degrees
                                .get(&(path.clone(), sym.name.clone()))
                                .copied()
                                .unwrap_or(0),
                        },
                        file_path: path.clone(),
                        mentioned,
                        query_match,
                        test_file: orient_is_test_file(&display),
                        matched_weights,
                    });
                }
            }
        }
        let known_ids: BTreeSet<&str> = ranked.iter().map(|item| item.entry.id.as_str()).collect();
        for id in &request.seen_ids {
            if !known_ids.contains(id.as_str()) {
                return Err(format!(
                    "`seen_ids` (--seen-id) entry {id} matches no entry in the current map; the repo changed since it was revealed or the id was mistyped, so restart orientation at step 0"
                ));
            }
        }
        let query_matched_entries = ranked
            .iter()
            .filter(|item| item.mentioned || item.query_match)
            .count();
        // Matcher strength (ADR-423): inverse document
        // frequency per matched token, so a rare token
        // outweighs a common one and exact-token breadth
        // beats one common-token hit. Confidence is measured
        // from the same numbers and stated in the document.
        let total_entries = ranked.len();
        let mut token_df: BTreeMap<String, usize> = BTreeMap::new();
        for item in &ranked {
            for token in item.matched_weights.keys() {
                *token_df.entry(token.clone()).or_default() += 1;
            }
        }
        // ADR-543: a file whose symbols collectively match
        // many query tokens is likelier the named file than
        // one entry matching two rare tokens in a long test
        // name; strength scales with the file's distinct
        // matched-token coverage.
        let mut file_coverage: BTreeMap<PathBuf, BTreeSet<String>> = BTreeMap::new();
        for item in &ranked {
            file_coverage
                .entry(item.file_path.clone())
                .or_default()
                .extend(item.matched_weights.keys().cloned());
        }
        for item in ranked.iter_mut() {
            // ADR-489: a token matching the filename itself
            // (pairing.rs, receipt.rs) weighs double a
            // symbol-segment hit: the corpus measured two
            // common symbol tokens outranking the one rare
            // path token that names the file the task is
            // about. ADR-543 narrows the double weight to
            // the filename (see matched_weights), and raises
            // inverse document frequency to the 1.5 power so
            // one rare token (protocol) is not outweighed by
            // several common ones (hub, node, message).
            let strength: f64 = item
                .matched_weights
                .iter()
                .map(|(token, weight)| {
                    let df = token_df.get(token.as_str()).copied().unwrap_or(1) as f64;
                    (1.0 + total_entries as f64 / df).ln().powf(1.5) * weight
                })
                .sum();
            let coverage = file_coverage
                .get(&item.file_path)
                .map_or(1, |tokens| tokens.len());
            item.entry.match_strength =
                rounded6(strength * (1.0 + 0.12 * coverage.saturating_sub(1) as f64));
        }
        let rarest_df = token_df.values().copied().min().unwrap_or(0);
        let narrow_cap = (total_entries / 20).max(10);
        let (match_confidence, match_confidence_basis) = if query_matched_entries == 0 {
            (
                "none".to_string(),
                format!(
                    "0 of {total_entries} entries matched {} query tokens; no token bound, so the chunk widened and graph rank decides",
                    query_tokens.len()
                ),
            )
        } else if query_matched_entries <= narrow_cap && rarest_df <= narrow_cap {
            (
                "high".to_string(),
                format!(
                    "{query_matched_entries} of {total_entries} entries matched {} query tokens, rarest token in {rarest_df} entries (narrow cap {narrow_cap}); matched entries reveal without graph-rank padding",
                    token_df.len()
                ),
            )
        } else {
            (
                "low".to_string(),
                format!(
                    "{query_matched_entries} of {total_entries} entries matched {} query tokens, rarest token in {rarest_df} entries (narrow cap {narrow_cap}); the match is broad, so the chunk widened and graph-rank entries are admitted",
                    token_df.len()
                ),
            )
        };
        let confident = match_confidence == "high";
        if query_matched_entries > 0 {
            let rank_items: Vec<((PathBuf, String), bool, bool)> = ranked
                .iter()
                .map(|item| {
                    (
                        (item.file_path.clone(), item.entry.symbol.clone()),
                        item.mentioned,
                        item.query_match,
                    )
                })
                .collect();
            let scores = personalized_pagerank(&rank_items, &edges);
            for item in ranked.iter_mut() {
                let score = scores
                    .get(&(item.file_path.clone(), item.entry.symbol.clone()))
                    .copied()
                    .unwrap_or(0.0);
                item.entry.score = rounded6(score);
            }
        }
        // ADR-489: test files rank after source of the same
        // match class unless the query states a test token.
        let query_wants_tests = query_tokens.contains("test");
        // ADR-543: a task-mentioned generic noun (`provider`
        // in six files) ranked ahead of every query match
        // however weak its own match strength, filling the
        // chunk before the named file; a strong mention now
        // also states at least a quarter of the strongest
        // match strength, and a weaker mention ranks by its
        // strength like any query match while still stating
        // reason `task_mentioned`.
        let best_strength = ranked
            .iter()
            .map(|item| item.entry.match_strength)
            .fold(0.0f64, f64::max);
        let mentioned_strong = |item: &Ranked| {
            // A module file (`lib.rs`, `mod.rs`, `index.*`)
            // re-exports the mentioned name; the definition
            // file is the one the task is about.
            let stem = item
                .entry
                .file
                .rsplit('/')
                .next()
                .unwrap_or_default()
                .split('.')
                .next()
                .unwrap_or_default();
            item.mentioned
                && orient_mentioned_strong(&item.entry.symbol)
                && item.entry.match_strength >= best_strength * 0.25
                && !matches!(stem, "lib" | "mod" | "index")
        };
        ranked.sort_by(|a, b| {
            mentioned_strong(b)
                .cmp(&mentioned_strong(a))
                .then(b.query_match.cmp(&a.query_match))
                .then((a.test_file && !query_wants_tests).cmp(&(b.test_file && !query_wants_tests)))
                .then(b.entry.match_strength.total_cmp(&a.entry.match_strength))
                .then(b.entry.score.total_cmp(&a.entry.score))
                .then(b.entry.degree.cmp(&a.entry.degree))
                .then(a.entry.file.cmp(&b.entry.file))
                .then(a.entry.symbol.cmp(&b.entry.symbol))
                .then(a.entry.line.cmp(&b.entry.line))
                .then(a.entry.id.cmp(&b.entry.id))
        });
        for (index, item) in ranked.iter_mut().enumerate() {
            item.entry.rank = index + 1;
        }

        // Incident edges per entry. An ambiguous edge is
        // incident to every same-name definition (its target
        // is not claimed, so each candidate is labelled with
        // it) and to its stated source; exact/resolved edges
        // bind both stated ends.
        let orient_edges: Vec<OrientEdge> = edges
            .iter()
            .map(|edge| OrientEdge {
                from_file: crate::display_rel_path(&edge.from_file),
                from_symbol: edge.from_symbol.clone(),
                to_file: edge
                    .to_file
                    .as_ref()
                    .map(|path| crate::display_rel_path(path)),
                to_symbol: edge.to_symbol.clone(),
                kind: edge.kind.as_str().to_string(),
                confidence: edge.confidence.as_str().to_string(),
                candidates: edge.candidates,
            })
            .collect();
        let mut by_key: BTreeMap<(PathBuf, String), Vec<usize>> = BTreeMap::new();
        let mut by_name: BTreeMap<String, Vec<usize>> = BTreeMap::new();
        for (index, item) in ranked.iter().enumerate() {
            by_key
                .entry((item.file_path.clone(), item.entry.symbol.clone()))
                .or_default()
                .push(index);
            by_name
                .entry(item.entry.symbol.clone())
                .or_default()
                .push(index);
        }
        let mut incident: Vec<Vec<usize>> = vec![Vec::new(); ranked.len()];
        for (edge_index, edge) in edges.iter().enumerate() {
            let mut targets: BTreeSet<usize> = BTreeSet::new();
            if let Some(from) = &edge.from_symbol {
                if let Some(indices) = by_key.get(&(edge.from_file.clone(), from.clone())) {
                    targets.extend(indices.iter().copied());
                }
            }
            if edge.confidence == EdgeConfidence::Ambiguous {
                if let Some(indices) = by_name.get(&edge.to_symbol) {
                    targets.extend(indices.iter().copied());
                }
            } else if let Some(to_file) = &edge.to_file {
                if let Some(indices) = by_key.get(&(to_file.clone(), edge.to_symbol.clone())) {
                    targets.extend(indices.iter().copied());
                }
            }
            for target in targets {
                incident[target].push(edge_index);
            }
        }
        for list in incident.iter_mut() {
            list.sort_by(|a, b| {
                let (ea, eb) = (&edges[*a], &edges[*b]);
                confidence_rank(ea.confidence)
                    .cmp(&confidence_rank(eb.confidence))
                    .then(ea.from_file.cmp(&eb.from_file))
                    .then(ea.from_symbol.cmp(&eb.from_symbol))
                    .then(ea.to_file.cmp(&eb.to_file))
                    .then(ea.to_symbol.cmp(&eb.to_symbol))
                    .then(ea.kind.as_str().cmp(eb.kind.as_str()))
            });
            list.dedup();
        }
        let entry_cost: Vec<usize> = ranked
            .iter()
            .map(|item| {
                serde_json::to_string(&item.entry)
                    .map(|text| text.len() + 1)
                    .unwrap_or(usize::MAX / 2)
            })
            .collect();
        let edge_cost: Vec<usize> = orient_edges
            .iter()
            .map(|edge| {
                serde_json::to_string(edge)
                    .map(|text| text.len() + 1)
                    .unwrap_or(usize::MAX / 2)
            })
            .collect();

        // ADR-435: the stated spend must cover the seen
        // entries it claims to have revealed. Each seen
        // entry cost at least its own compact-JSON bytes
        // plus one newline when it was revealed, so a
        // spent_bytes below that floor is an incoherent
        // receipt (a dropped digit, a stale receipt beside
        // fresh seen_ids), and expanding on it would reveal
        // past the stated total budget while the receipt
        // certifies cumulative spend inside it. The verbatim
        // receipt always clears the floor: its cumulative
        // bytes are the seen entries plus the shown edges.
        if !request.seen_ids.is_empty() {
            let seen_entry_floor: usize = ranked
                .iter()
                .enumerate()
                .filter(|(_, item)| seen_id_set.contains(item.entry.id.as_str()))
                .map(|(index, _)| entry_cost[index])
                .sum();
            if request.spent_bytes < seen_entry_floor {
                return Err(format!(
                    "`spent_bytes` (--spent-bytes) {} cannot cover the {} seen entries, which cost at least {seen_entry_floor} bytes to reveal; pass the previous receipt's cumulative_bytes verbatim beside its seen_ids, or restart orientation at step 0",
                    request.spent_bytes,
                    request.seen_ids.len()
                ));
            }
        }

        let remaining_total = request.budget_bytes - request.spent_bytes;
        // Low/none confidence widens the chunk automatically
        // (ADR-423), capped by the remaining total budget and
        // the step cap; the receipt states the widening.
        let (step_bytes, widened_from_step_bytes) = if confident {
            (step_bytes, None)
        } else {
            let widened = step_bytes
                .saturating_mul(ORIENT_WIDEN_FACTOR)
                .min(remaining_total)
                .min(ORIENT_MAX_STEP_BYTES);
            if widened > step_bytes {
                (widened, Some(step_bytes))
            } else {
                (step_bytes, None)
            }
        };
        // High confidence reveals matched entries without
        // graph-rank padding (ADR-423) while unseen matched
        // entries remain; once every matched entry is seen,
        // expansion admits graph rank again so exploration
        // never stalls on an empty chunk.
        let unseen_matched = ranked.iter().any(|item| {
            (item.mentioned || item.query_match)
                && !seen_id_set.contains(item.entry.id.as_str())
                && !seen_file_set.contains(&item.file_path)
        });
        let admit_graph_rank = !confident || !unseen_matched;
        let mut used = 0usize;
        let mut selected: Vec<usize> = Vec::new();
        let mut selected_set: BTreeSet<usize> = BTreeSet::new();
        let mut per_file_selected: BTreeMap<PathBuf, usize> = BTreeMap::new();
        let mut shown_edges: BTreeSet<usize> = BTreeSet::new();
        // ADR-543: a step reveals the strong band of the
        // unseen matches (at least
        // ORIENT_STEP_STRENGTH_FLOOR_RATIO of the strongest
        // unseen strength); weaker entries stay for the next
        // expansion, whose floor drops to their band. If no
        // strong-band entry fits the remaining budget at
        // all, selection retries without the floor so a
        // tiny budget still reveals the best entry it can
        // hold instead of nothing. ADR-608: only a strong
        // mention exempts an entry from the floor, and
        // test/module files defer past the step (see
        // ORIENT_STEP_STRENGTH_FLOOR_RATIO).
        let best_unseen_strength = ranked
            .iter()
            .filter(|item| {
                !seen_id_set.contains(item.entry.id.as_str())
                    && !seen_file_set.contains(&item.file_path)
                    && (item.mentioned || item.query_match)
            })
            .map(|item| item.entry.match_strength)
            .fold(0.0f64, f64::max);
        let strength_floor = best_unseen_strength * ORIENT_STEP_STRENGTH_FLOOR_RATIO;
        // ADR-489: two selection passes. Pass 0 admits at
        // most ORIENT_FIRST_PASS_PER_FILE entries per file so
        // one wrong file cannot spend the whole chunk on its
        // symbols; pass 1 fills what remains in rank order.
        for apply_floor in [true, false] {
            for pass in 0..2 {
                for (index, item) in ranked.iter().enumerate() {
                    if selected_set.contains(&index)
                        || seen_id_set.contains(item.entry.id.as_str())
                        || seen_file_set.contains(&item.file_path)
                    {
                        continue;
                    }
                    let per_file_cap = if pass == 0 {
                        ORIENT_FIRST_PASS_PER_FILE
                    } else {
                        ORIENT_MAX_ENTRIES_PER_FILE_STEP
                    };
                    if per_file_selected.get(&item.file_path).copied().unwrap_or(0) >= per_file_cap
                    {
                        continue;
                    }
                    if !admit_graph_rank && !item.mentioned && !item.query_match {
                        continue;
                    }
                    if apply_floor
                        && !mentioned_strong(item)
                        && (item.entry.match_strength < strength_floor
                            || (item.test_file && !query_wants_tests)
                            || orient_is_module_file(&item.entry.file))
                    {
                        continue;
                    }
                    let new_edges: Vec<usize> = incident[index]
                        .iter()
                        .copied()
                        .filter(|edge| !shown_edges.contains(edge))
                        .take(ORIENT_MAX_EDGES_PER_ENTRY)
                        .collect();
                    let cost = entry_cost[index]
                        + new_edges.iter().map(|edge| edge_cost[*edge]).sum::<usize>();
                    let limit = if selected.is_empty() {
                        remaining_total
                    } else {
                        step_bytes.min(remaining_total)
                    };
                    if used + cost > limit {
                        continue; // a shorter later entry may still fit
                    }
                    used += cost;
                    shown_edges.extend(new_edges);
                    selected.push(index);
                    selected_set.insert(index);
                    *per_file_selected.entry(item.file_path.clone()).or_default() += 1;
                }
            }
            if !selected.is_empty() {
                break;
            }
        }
        // Entries reveal in rank order regardless of the
        // pass that admitted them.
        selected.sort_unstable();
        let unseen_total = ranked
            .iter()
            .filter(|item| {
                !seen_id_set.contains(item.entry.id.as_str())
                    && !seen_file_set.contains(&item.file_path)
            })
            .count();
        let remaining_entries = unseen_total - selected.len();
        let cumulative_bytes = request.spent_bytes + used;
        let remaining_bytes = request.budget_bytes - cumulative_bytes;
        let cheapest_unseen = ranked
            .iter()
            .enumerate()
            .filter(|(index, item)| {
                !selected.contains(index)
                    && !seen_id_set.contains(item.entry.id.as_str())
                    && !seen_file_set.contains(&item.file_path)
                    && (admit_graph_rank || item.mentioned || item.query_match)
            })
            .map(|(index, _)| {
                entry_cost[index]
                    + incident[index]
                        .iter()
                        .filter(|edge| !shown_edges.contains(edge))
                        .take(ORIENT_MAX_EDGES_PER_ENTRY)
                        .map(|edge| edge_cost[*edge])
                        .sum::<usize>()
            })
            .min();

        let entries: Vec<OrientEntry> = selected
            .iter()
            .map(|index| ranked[*index].entry.clone())
            .collect();
        let mut files_revealed: Vec<String> = Vec::new();
        for entry in &entries {
            if !files_revealed.contains(&entry.file) {
                files_revealed.push(entry.file.clone());
            }
        }
        let symbols_revealed = entries.iter().filter(|entry| entry.kind != "block").count();
        let mut exact_edges: Vec<OrientEdge> = Vec::new();
        let mut ambiguous_edges: Vec<OrientEdge> = Vec::new();
        for edge_index in &shown_edges {
            if edges[*edge_index].confidence == EdgeConfidence::Ambiguous {
                ambiguous_edges.push(orient_edges[*edge_index].clone());
            } else {
                exact_edges.push(orient_edges[*edge_index].clone());
            }
        }
        let incident_edges_omitted = {
            let mut omitted: BTreeSet<usize> = BTreeSet::new();
            for index in &selected {
                for edge in &incident[*index] {
                    if !shown_edges.contains(edge) {
                        omitted.insert(*edge);
                    }
                }
            }
            omitted.len()
        };
        let revealed_ids: Vec<String> = entries.iter().map(|entry| entry.id.clone()).collect();
        let mut seen_ids = request.seen_ids.clone();
        seen_ids.extend(revealed_ids.iter().cloned());

        let (next_action, next_action_detail) = if ranked.is_empty() {
            (
                "cut_slice".to_string(),
                "no indexed file or symbol entries exist in this workspace, so there is nothing to orient on and no slice to cut; verify the workspace root and that indexable source files are present, then orient again"
                    .to_string(),
            )
        } else if remaining_entries == 0 {
            (
                "cut_slice".to_string(),
                format!(
                    "every ranked entry not already seen is revealed ({cumulative_bytes} of {} budget bytes spent); cut the bounded execution slice from the revealed files and symbols now instead of expanding further",
                    request.budget_bytes
                ),
            )
        } else if remaining_bytes == 0
            || cheapest_unseen.is_some_and(|cheapest| cheapest > remaining_bytes)
        {
            (
                "budget_exhausted".to_string(),
                format!(
                    "{remaining_entries} ranked entries remain but {remaining_bytes} budget bytes are left, too few for the next entry; either cut the bounded slice from what is revealed, or re-call with the same seen_ids/spent_bytes/step and a larger budget_bytes to keep expanding"
                ),
            )
        } else {
            (
                "expand".to_string(),
                format!(
                    "{remaining_entries} ranked entries remain and {remaining_bytes} budget bytes are left; to expand, re-call with the same query and budget_bytes, step {}, spent_bytes {cumulative_bytes}, and this document's seen_ids verbatim, or cut the bounded slice now if the revealed map already decides it",
                    request.step + 1
                ),
            )
        };

        Ok(OrientDoc {
            status: if ranked.is_empty() {
                "empty".to_string()
            } else {
                "ok".to_string()
            },
            query: query.to_string(),
            repo_fingerprint: format!("{:016x}", self.fingerprint()),
            generation: self.generation,
            stale_reason: self.stale_reason.clone(),
            total_files: self.total_files(),
            total_symbols: self.total_symbols(),
            total_entries: ranked.len(),
            query_matched_entries,
            match_confidence,
            match_confidence_basis,
            entries,
            files_revealed: files_revealed.clone(),
            exact_edges: exact_edges.clone(),
            ambiguous_edges: ambiguous_edges.clone(),
            revealed_ids,
            seen_ids,
            remaining_entries,
            receipt: OrientReceipt {
                step: request.step,
                budget_bytes: request.budget_bytes,
                step_bytes,
                widened_from_step_bytes,
                bytes_spent_this_step: used,
                cumulative_bytes,
                remaining_bytes,
                entries_revealed: selected.len(),
                files_revealed: files_revealed.len(),
                symbols_revealed,
                exact_edges_shown: exact_edges.len(),
                ambiguous_edges_shown: ambiguous_edges.len(),
                incident_edges_omitted,
                basis: "compact-JSON bytes of the revealed entries plus the shown exact/ambiguous edges, one newline byte each; the document envelope, seen_ids list, and receipt are not counted, and stated spent_bytes is validated for coherence, not server-verified (no ledger is written)"
                    .to_string(),
            },
            next_action,
            next_action_detail,
        })
    }
}

/// Cheap exploration bounds (ADR-490, wave 405): the budget
/// is explicit and caller-stated on every surface, refused
/// outside the range instead of defaulted or clamped.
pub const EXPLORE_MIN_BUDGET_BYTES: usize = 256;
pub const EXPLORE_MAX_BUDGET_BYTES: usize = 65_536;
/// Small-workspace light entry bounds (ADR-491, wave 406):
/// at or below both, the whole source fits a light read and
/// the fixed explore/orient overhead is not imposed. The
/// token A/B behind the bounds measured a tiny 3-file
/// workspace losing 4038 vs 3084 tokens through the full
/// entry path; the bounds are deterministic policy from
/// that measurement, not a claimed optimum.
pub const SMALL_WORKSPACE_MAX_FILES: usize = 12;
pub const SMALL_WORKSPACE_MAX_SYMBOLS: usize = 120;

/// Deterministic workspace scale (ADR-491): `small` at or
/// below both light-entry bounds, `standard` above either.
pub fn workspace_scale(total_files: usize, total_symbols: usize) -> &'static str {
    if total_files <= SMALL_WORKSPACE_MAX_FILES && total_symbols <= SMALL_WORKSPACE_MAX_SYMBOLS {
        "small"
    } else {
        "standard"
    }
}

/// One module row of a cheap exploration summary: a
/// directory of indexed source with its file and symbol
/// counts. No file content, no signatures.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExploreModule {
    pub path: String,
    pub files: usize,
    pub symbols: usize,
}

/// One hub row: a high-degree symbol over exact/resolved
/// edges only. Ambiguous edges never rank a hub.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExploreHub {
    pub file: String,
    pub symbol: String,
    pub degree: usize,
}

/// The cheap exploration document (ADR-490): a
/// byte-budgeted module map plus hub symbols, so a cold
/// agent learns the shape of a repo for a stated price
/// before paying for orientation or reading any file.
/// `bytes_used` counts the compact-JSON bytes of the shown
/// module and hub rows plus one newline byte each and never
/// exceeds `budget_bytes`; omissions are counted.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExploreDoc {
    pub status: String,
    pub budget_bytes: usize,
    pub bytes_used: usize,
    pub total_files: usize,
    pub total_symbols: usize,
    pub total_modules: usize,
    pub modules: Vec<ExploreModule>,
    pub omitted_modules: usize,
    pub hubs: Vec<ExploreHub>,
    pub omitted_hubs: usize,
    pub exact_edges: usize,
    pub ambiguous_edges: usize,
    /// `small` | `standard` (ADR-491): deterministic from
    /// the indexed file and symbol counts.
    pub workspace_scale: String,
    /// `light` for a small workspace (skip explore/orient
    /// overhead, read the few files or run the task
    /// directly), `full` otherwise.
    pub recommended_entry: String,
    pub basis: String,
    pub next_action: String,
    pub next_action_detail: String,
}

impl RepoMap {
    /// Cheap exploration (ADR-490, wave 405): module map and
    /// hub symbols inside an explicit byte budget, without
    /// reading file contents into any prompt. Modules rank
    /// by symbol count, hubs by exact/resolved degree;
    /// ambiguous edges are counted and never rank anything.
    /// The `.ai/` contract is excluded, as in orient
    /// (ADR-438). Read-only.
    pub fn explore(&self, budget_bytes: usize) -> Result<ExploreDoc, String> {
        if !(EXPLORE_MIN_BUDGET_BYTES..=EXPLORE_MAX_BUDGET_BYTES).contains(&budget_bytes) {
            return Err(format!(
                "`budget_bytes` (--budget-bytes) must be in {EXPLORE_MIN_BUDGET_BYTES}..={EXPLORE_MAX_BUDGET_BYTES}, got {budget_bytes}; the budget is refused, not defaulted or clamped"
            ));
        }
        let mut modules_map: BTreeMap<String, (usize, usize)> = BTreeMap::new();
        let mut total_files = 0usize;
        let mut total_symbols = 0usize;
        for (path, file) in &self.files {
            let display = crate::display_rel_path(path);
            if display.starts_with(".ai/") {
                continue;
            }
            total_files += 1;
            total_symbols += file.symbols.len();
            let module = match display.rfind('/') {
                Some(index) => display[..index].to_string(),
                None => ".".to_string(),
            };
            let entry = modules_map.entry(module).or_default();
            entry.0 += 1;
            entry.1 += file.symbols.len();
        }
        let mut modules: Vec<ExploreModule> = modules_map
            .into_iter()
            .map(|(path, (files, symbols))| ExploreModule {
                path,
                files,
                symbols,
            })
            .collect();
        modules.sort_by(|a, b| {
            b.symbols
                .cmp(&a.symbols)
                .then(b.files.cmp(&a.files))
                .then(a.path.cmp(&b.path))
        });
        let edges = self.edges();
        let exact_edges = edges
            .iter()
            .filter(|edge| edge.confidence != EdgeConfidence::Ambiguous)
            .count();
        let ambiguous_edges = edges.len() - exact_edges;
        let degrees = symbol_degrees(&edges);
        let mut hubs: Vec<ExploreHub> = degrees
            .into_iter()
            .filter(|(_, degree)| *degree > 0)
            .map(|((path, symbol), degree)| ExploreHub {
                file: crate::display_rel_path(&path),
                symbol,
                degree,
            })
            .filter(|hub| !hub.file.starts_with(".ai/"))
            .collect();
        hubs.sort_by(|a, b| {
            b.degree
                .cmp(&a.degree)
                .then(a.file.cmp(&b.file))
                .then(a.symbol.cmp(&b.symbol))
        });
        // Spend the budget on module rows first (the map),
        // then hub rows with what remains; a row that does
        // not fit is omitted and counted, never truncated.
        let mut used = 0usize;
        let mut shown_modules: Vec<ExploreModule> = Vec::new();
        for module in &modules {
            let cost = serde_json::to_string(module).map_or(usize::MAX / 2, |t| t.len() + 1);
            if used + cost > budget_bytes {
                continue;
            }
            used += cost;
            shown_modules.push(module.clone());
        }
        let mut shown_hubs: Vec<ExploreHub> = Vec::new();
        for hub in &hubs {
            let cost = serde_json::to_string(hub).map_or(usize::MAX / 2, |t| t.len() + 1);
            if used + cost > budget_bytes {
                continue;
            }
            used += cost;
            shown_hubs.push(hub.clone());
        }
        let omitted_modules = modules.len() - shown_modules.len();
        let omitted_hubs = hubs.len() - shown_hubs.len();
        let scale = workspace_scale(total_files, total_symbols);
        let (status, next_action, next_action_detail) = if total_files == 0 {
            (
                "empty",
                "inspect",
                "no indexed source files exist in this tree, so there is no module map to explore; verify the root and that indexable source files are present, then explore again"
                    .to_string(),
            )
        } else if shown_modules.is_empty() {
            (
                "ok",
                "raise_budget",
                format!(
                    "the stated budget of {budget_bytes} bytes cannot hold even the smallest module row; re-call explore with a larger --budget-bytes (at most {EXPLORE_MAX_BUDGET_BYTES}) instead of guessing the layout"
                ),
            )
        } else if scale == "small" {
            (
                "ok",
                "light_entry",
                format!(
                    "this is a small workspace ({total_files} files, {total_symbols} symbols, at or below the light-entry bounds of {SMALL_WORKSPACE_MAX_FILES} files and {SMALL_WORKSPACE_MAX_SYMBOLS} symbols): skip explore/orient overhead, read the few source files directly or run the task now (vibe-assembly-agent run --task \"<task>\" --json); orient only if a task names a symbol you cannot place"
                ),
            )
        } else {
            (
                "ok",
                "orient",
                "the module map is revealed; to find the files for a task, orient with an explicit budget (vibe-assembly-agent orient --query \"<task>\" --budget-bytes 4000 --json, or the vibe_assembly_orient MCP tool) instead of reading whole files"
                    .to_string(),
            )
        };
        Ok(ExploreDoc {
            status: status.to_string(),
            budget_bytes,
            bytes_used: used,
            total_files,
            total_symbols,
            total_modules: modules.len(),
            modules: shown_modules,
            omitted_modules,
            hubs: shown_hubs,
            omitted_hubs,
            exact_edges,
            ambiguous_edges,
            workspace_scale: scale.to_string(),
            recommended_entry: if scale == "small" {
                "light".to_string()
            } else {
                "full".to_string()
            },
            basis: "compact-JSON bytes of the shown module and hub rows, one newline byte each; the document envelope is not counted, and no file content is read into the summary"
                .to_string(),
            next_action: next_action.to_string(),
            next_action_detail,
        })
    }
}

/// Human rendering of one exploration document: the same
/// facts as the JSON document, for a terminal.
pub fn render_explore_text(doc: &ExploreDoc) -> String {
    let mut out = String::new();
    out.push_str(&format!(
        "explore: {} files, {} symbols, {} modules ({} shown, {} omitted), {} of {} budget bytes used\n",
        doc.total_files,
        doc.total_symbols,
        doc.total_modules,
        doc.modules.len(),
        doc.omitted_modules,
        doc.bytes_used,
        doc.budget_bytes
    ));
    for module in &doc.modules {
        out.push_str(&format!(
            "  {}: {} files, {} symbols\n",
            module.path, module.files, module.symbols
        ));
    }
    if !doc.hubs.is_empty() {
        out.push_str(&format!(
            "hubs (exact/resolved degree, {} shown, {} omitted; {} exact edges, {} ambiguous counted, never ranked):\n",
            doc.hubs.len(),
            doc.omitted_hubs,
            doc.exact_edges,
            doc.ambiguous_edges
        ));
        for hub in &doc.hubs {
            out.push_str(&format!(
                "  {}#{} degree {}\n",
                hub.file, hub.symbol, hub.degree
            ));
        }
    }
    out.push_str(&format!(
        "workspace_scale: {} (recommended_entry: {})\n",
        doc.workspace_scale, doc.recommended_entry
    ));
    out.push_str(&format!(
        "next_action: {}: {}\n",
        doc.next_action, doc.next_action_detail
    ));
    out
}

/// Human rendering of one orientation document: the ranked
/// chunk, the separated edge counts, the receipt, and the
/// exact next action. The JSON document is the machine shape;
/// this is the same facts for a terminal.
pub fn render_orient_text(doc: &OrientDoc) -> String {
    let mut out = String::new();
    out.push_str(&format!(
        "orient step {} for {:?}: {} of {} entries revealed ({} files, {} symbols), {} remaining\n",
        doc.receipt.step,
        doc.query,
        doc.receipt.entries_revealed,
        doc.total_entries,
        doc.receipt.files_revealed,
        doc.receipt.symbols_revealed,
        doc.remaining_entries
    ));
    if let Some(reason) = &doc.stale_reason {
        out.push_str(&format!("[... repomap incomplete, STALE: {reason} ...]\n"));
    }
    for entry in &doc.entries {
        out.push_str(&format!(
            "  #{:<4} {} {} {} {}..{} [{}]\n",
            entry.rank,
            entry.file,
            entry.kind,
            entry.symbol,
            entry.block_range.0,
            entry.block_range.1,
            entry.reason
        ));
    }
    for edge in &doc.exact_edges {
        out.push_str(&format!(
            "  edge {} {}:{} -> {}:{} ({})\n",
            edge.confidence,
            edge.from_file,
            edge.from_symbol.as_deref().unwrap_or("-"),
            edge.to_file.as_deref().unwrap_or("-"),
            edge.to_symbol,
            edge.kind
        ));
    }
    for edge in &doc.ambiguous_edges {
        out.push_str(&format!(
            "  edge ambiguous {}:{} -> {} ({} candidates, target not claimed; {})\n",
            edge.from_file,
            edge.from_symbol.as_deref().unwrap_or("-"),
            edge.to_symbol,
            edge.candidates,
            edge.kind
        ));
    }
    out.push_str(&format!(
        "receipt: {} bytes this step, {} cumulative of {} budget, {} remaining (step chunk {})\n",
        doc.receipt.bytes_spent_this_step,
        doc.receipt.cumulative_bytes,
        doc.receipt.budget_bytes,
        doc.receipt.remaining_bytes,
        doc.receipt.step_bytes
    ));
    out.push_str(&format!(
        "next_action: {} — {}\n",
        doc.next_action, doc.next_action_detail
    ));
    out
}

/// Personalized PageRank over symbol nodes (ADR-149, Aider-style
/// weights): personalization 1 per symbol, x10 in a priority
/// file, x50 when task-mentioned (both multiply); undirected
/// edges weighted sqrt(ref count) over exact/resolved edges
/// only — ambiguous targets are never claimed, so they never
/// rank. Damping 0.85, dangling mass redistributed by the
/// personalization vector, fixed iteration cap with an early
/// stop; node order is BTreeMap order, so scores are
/// deterministic for a given map.
fn personalized_pagerank(
    items: &[((PathBuf, String), bool, bool)],
    edges: &[RepoEdge],
) -> BTreeMap<(PathBuf, String), f64> {
    let mut personal: BTreeMap<(PathBuf, String), f64> = BTreeMap::new();
    for (key, mentioned, priority) in items {
        let mut weight = 1.0;
        if *priority {
            weight *= 10.0;
        }
        if *mentioned {
            weight *= 50.0;
        }
        // Same-name symbols in one file share a key (as in
        // symbol_degrees); keep the strongest signal.
        let entry = personal.entry(key.clone()).or_insert(0.0);
        *entry = entry.max(weight);
    }
    if personal.is_empty() {
        return personal;
    }
    let nodes: Vec<(PathBuf, String)> = personal.keys().cloned().collect();
    let index: BTreeMap<&(PathBuf, String), usize> =
        nodes.iter().enumerate().map(|(i, k)| (k, i)).collect();
    let mut refs: BTreeMap<(usize, usize), usize> = BTreeMap::new();
    for edge in edges {
        if edge.confidence == EdgeConfidence::Ambiguous {
            continue;
        }
        let (Some(from), Some(to_file)) = (&edge.from_symbol, &edge.to_file) else {
            continue;
        };
        let from_key = (edge.from_file.clone(), from.clone());
        let to_key = (to_file.clone(), edge.to_symbol.clone());
        if from_key == to_key {
            continue;
        }
        if let (Some(&a), Some(&b)) = (index.get(&from_key), index.get(&to_key)) {
            *refs.entry((a.min(b), a.max(b))).or_default() += 1;
        }
    }
    let n = nodes.len();
    let mut adjacency: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n];
    let mut out_sum = vec![0.0f64; n];
    for (&(a, b), &count) in &refs {
        let weight = (count as f64).sqrt();
        adjacency[a].push((b, weight));
        adjacency[b].push((a, weight));
        out_sum[a] += weight;
        out_sum[b] += weight;
    }
    let personal_sum: f64 = personal.values().sum();
    let teleport: Vec<f64> = nodes.iter().map(|k| personal[k] / personal_sum).collect();
    const DAMPING: f64 = 0.85;
    let mut rank = teleport.clone();
    for _ in 0..200 {
        let mut next: Vec<f64> = teleport.iter().map(|t| (1.0 - DAMPING) * t).collect();
        let mut dangling = 0.0;
        for i in 0..n {
            if out_sum[i] == 0.0 {
                dangling += rank[i];
                continue;
            }
            for &(j, weight) in &adjacency[i] {
                next[j] += DAMPING * rank[i] * weight / out_sum[i];
            }
        }
        let mut delta = 0.0;
        for i in 0..n {
            next[i] += DAMPING * dangling * teleport[i];
            delta += (next[i] - rank[i]).abs();
        }
        rank = next;
        if delta < 1e-12 {
            break;
        }
    }
    nodes.into_iter().zip(rank).collect()
}

/// Lexically normalise a path without touching the
/// filesystem: `.` components drop, `..` pops the previous
/// normal component, and a `..` that would escape the start
/// (or any root/prefix component in a relative path) makes
/// the whole path unbindable. Backslashes read as separators
/// so a Windows-spelled priority binds on every platform;
/// an exact scanned-file key is checked before this runs,
/// so a real backslash in a Unix file name still binds.
fn lexical_normalize(p: &Path) -> Option<PathBuf> {
    use std::path::Component;
    let spelled = p.to_string_lossy().replace('\\', "/");
    let path = Path::new(&spelled);
    let mut parts: Vec<std::ffi::OsString> = Vec::new();
    let mut absolute = false;
    let mut prefix = PathBuf::new();
    for component in path.components() {
        match component {
            Component::RootDir => absolute = true,
            Component::CurDir => {}
            Component::ParentDir => {
                parts.pop()?;
            }
            Component::Normal(part) => parts.push(part.to_os_string()),
            Component::Prefix(part) => {
                prefix = PathBuf::from(part.as_os_str());
                absolute = true;
            }
        }
    }
    let mut out = if absolute && prefix.as_os_str().is_empty() {
        PathBuf::from("/")
    } else {
        prefix
    };
    for part in parts {
        out.push(part);
    }
    Some(out)
}

fn normalize_rel_path(p: &Path) -> PathBuf {
    let s = crate::display_rel_path(p);
    let trimmed = s.trim_start_matches("./");
    PathBuf::from(trimmed)
}

fn scan_exclusions(root: &Path) -> HashSet<String> {
    let mut exclusions = HashSet::new();
    for name in [
        "target",
        ".git",
        "references",
        "portable_data",
        "node_modules",
        ".cargo",
    ] {
        exclusions.insert(name.to_string());
    }
    // Parse root .gitignore if available (same rule as the
    // original scan: plain names only, no glob semantics).
    // ADR-184: a symlinked or huge .gitignore is not read —
    // exclusions must come from the workspace itself, bounded.
    let gitignore = root.join(".gitignore");
    let bounded = std::fs::symlink_metadata(&gitignore)
        .map(|m| m.is_file() && !m.file_type().is_symlink() && m.len() <= 1024 * 1024)
        .unwrap_or(false);
    if bounded {
        if let Ok(content) = va_core::router::read_bounded_text(&gitignore, 1024 * 1024) {
            for line in content.lines() {
                let l = line.trim();
                if l.is_empty() || l.starts_with('#') {
                    continue;
                }
                let clean = l.trim_matches('/').trim_matches('\\');
                if !clean.is_empty() && !clean.contains('*') {
                    exclusions.insert(clean.to_string());
                }
            }
        }
    }
    exclusions
}

/// Outcome of one indexable-file walk. `cap_stale` means the
/// file-count cap tripped and the path list is partial (a
/// refresh must keep the previous graph whole); `skipped`
/// means named classes were deliberately not walked
/// (symlinks, non-UTF-8 names, past-depth directories) while
/// the rest of the list is complete, so a refresh proceeds
/// and states the incompleteness.
struct CollectedFiles {
    paths: Vec<PathBuf>,
    cap_stale: Option<String>,
    skipped: Option<String>,
}

#[derive(Default)]
struct SkipCounts {
    symlinks: usize,
    non_utf8: usize,
    past_depth: usize,
    secret: usize,
}

impl SkipCounts {
    fn note(&self) -> Option<String> {
        let mut parts = Vec::new();
        if self.symlinks > 0 {
            parts.push(format!("{} symlink(s) not followed", self.symlinks));
        }
        if self.non_utf8 > 0 {
            parts.push(format!("{} non-UTF-8 path(s) skipped", self.non_utf8));
        }
        if self.past_depth > 0 {
            parts.push(format!(
                "{} directorie(s) past depth {MAX_GRAPH_DEPTH} not walked",
                self.past_depth
            ));
        }
        if self.secret > 0 {
            parts.push(format!(
                "{} secret-denylisted path(s) not indexed (ADR-042)",
                self.secret
            ));
        }
        if parts.is_empty() {
            None
        } else {
            Some(format!("graph incomplete: {}", parts.join(", ")))
        }
    }
}

/// Every indexable file under root, workspace-relative and
/// sorted, with the sweep bounds stated when they trip. The
/// walk itself is the cheap part; contents are read only for
/// files whose stamp moved. Symlinks are never followed
/// (ADR-184): a cloned repo's link cycle or link out of the
/// workspace must not explode or escape the map.
fn collect_indexable_files(root: &Path, exclusions: &HashSet<String>) -> CollectedFiles {
    let mut paths = Vec::new();
    let mut cap_stale = None;
    let mut skips = SkipCounts::default();
    collect_indexable_into(
        root,
        root,
        exclusions,
        0,
        &mut paths,
        &mut cap_stale,
        &mut skips,
    );
    paths.sort();
    CollectedFiles {
        paths,
        cap_stale,
        skipped: skips.note(),
    }
}

fn collect_indexable_into(
    current: &Path,
    root: &Path,
    exclusions: &HashSet<String>,
    depth: usize,
    paths: &mut Vec<PathBuf>,
    cap_stale: &mut Option<String>,
    skips: &mut SkipCounts,
) {
    if cap_stale.is_some() {
        return;
    }
    let entries = match std::fs::read_dir(current) {
        Ok(e) => e,
        Err(_) => return,
    };
    for entry in entries.flatten() {
        if cap_stale.is_some() {
            return;
        }
        let Ok(file_type) = entry.file_type() else {
            continue;
        };
        if file_type.is_symlink() {
            skips.symlinks += 1;
            continue;
        }
        // A non-UTF-8 name renders lossy and can collide with
        // another file's display path; the map must never
        // present an ambiguous path as patchable evidence.
        let Some(file_name) = entry.file_name().to_str().map(str::to_string) else {
            skips.non_utf8 += 1;
            continue;
        };
        if exclusions.contains(&file_name) {
            continue;
        }
        let path = entry.path();
        // ADR-485: the scan is a listing surface like blocks
        // and patch, which refuse a secret-denylisted file as
        // never listed; indexing one printed its signature
        // lines (a stated const literal among them) through
        // repomap, graph, and orient, and into model context.
        // A denylisted directory is not walked at all. The
        // skip is counted and stated, never named, so the map
        // claims no completeness it does not have.
        if let Ok(rel) = path.strip_prefix(root) {
            if crate::is_secret_path(rel) {
                // Only a path the scan could have indexed (a
                // directory it would walk, an indexable source
                // file) counts against completeness; a `.env`
                // was never indexable, and counting it would
                // mark every ordinary map incomplete.
                if file_type.is_dir() || is_indexable_source(&path) {
                    skips.secret += 1;
                }
                continue;
            }
        }
        if file_type.is_dir() {
            if file_name.starts_with('.') && file_name != ".ai" {
                continue;
            }
            if depth >= MAX_GRAPH_DEPTH {
                skips.past_depth += 1;
                continue;
            }
            collect_indexable_into(&path, root, exclusions, depth + 1, paths, cap_stale, skips);
        } else if file_type.is_file() && is_indexable_source(&path) {
            if paths.len() >= MAX_GRAPH_FILES {
                *cap_stale = Some(format!(
                    "graph sweep capped at {MAX_GRAPH_FILES} indexable files; graph may be stale"
                ));
                return;
            }
            if let Ok(rel) = path.strip_prefix(root) {
                paths.push(rel.to_path_buf());
            }
        }
    }
}

fn is_indexable_source(path: &Path) -> bool {
    let ext = path.extension().and_then(|s| s.to_str()).unwrap_or("");
    matches!(
        ext,
        "rs" | "ts" | "tsx" | "js" | "jsx" | "py" | "go" | "toml" | "md"
    )
}

/// Extract structural symbols from source code and bind them to code blocks.
/// `#[test]` / `#[tokio::test]` function names, in source
/// order (ADR-099). Attribute on one line, `fn name` within
/// the next three lines (other attributes may intervene).
fn extract_test_names(content: &str) -> Vec<String> {
    let lines: Vec<&str> = content.lines().collect();
    let mut names = Vec::new();
    for (i, line) in lines.iter().enumerate() {
        let t = line.trim();
        if !(t.contains("#[test") || t.contains("::test]") || t.contains("::test(")) {
            continue;
        }
        // Same-line `#[test] fn name()` counts too.
        if let Some(pos) = t.find("fn ") {
            let rest = &t[pos + 3..];
            let name: String = rest
                .chars()
                .take_while(|c| c.is_alphanumeric() || *c == '_')
                .collect();
            if !name.is_empty() && !names.contains(&name) {
                names.push(name);
            }
            continue;
        }
        for next in lines.iter().skip(i + 1).take(4) {
            let n = next.trim();
            if n.starts_with("#[") {
                continue;
            }
            if let Some(pos) = n.find("fn ") {
                let rest = &n[pos + 3..];
                let name: String = rest
                    .chars()
                    .take_while(|c| c.is_alphanumeric() || *c == '_')
                    .collect();
                if !name.is_empty() && !names.contains(&name) {
                    names.push(name);
                }
            }
            break;
        }
    }
    names
}

pub fn extract_symbols(file_path: &Path, content: &str, blocks: &[Block]) -> Vec<SymbolEntry> {
    let ext = file_path.extension().and_then(|s| s.to_str()).unwrap_or("");
    let lines: Vec<&str> = content.lines().collect();
    let mut symbols = Vec::new();

    for (idx, line) in lines.iter().enumerate() {
        let line_num = idx + 1;
        let trimmed = line.trim();

        if trimmed.is_empty()
            || trimmed.starts_with("//")
            || trimmed.starts_with('#')
            || trimmed.starts_with("/*")
        {
            continue;
        }

        let symbol_opt = match ext {
            "rs" => extract_rust_symbol(trimmed, line_num),
            "ts" | "tsx" | "js" | "jsx" => extract_js_ts_symbol(trimmed, line_num),
            "py" => extract_python_symbol(trimmed, line_num),
            "go" => extract_go_symbol(trimmed, line_num),
            _ => None,
        };

        if let Some((name, sig, kind)) = symbol_opt {
            // Find containing block
            let containing_block = blocks
                .iter()
                .find(|b| b.start_line <= line_num && line_num <= b.end_line)
                .or_else(|| blocks.first());

            if let Some(b) = containing_block {
                symbols.push(SymbolEntry {
                    name,
                    signature: sig,
                    kind,
                    file_path: file_path.to_path_buf(),
                    line: line_num,
                    block_hash: b.hash,
                    block_short_hash: short_hash(b.hash),
                    block_range: (b.start_line, b.end_line),
                });
            }
        }
    }

    symbols
}

fn extract_rust_symbol(line: &str, _line_num: usize) -> Option<(String, String, SymbolKind)> {
    // Strip common modifiers
    let mut s = line;
    for modifier in [
        "pub(crate)",
        "pub(super)",
        "pub",
        "async",
        "unsafe",
        "extern \"C\"",
        "const",
    ] {
        if let Some(rest) = s.strip_prefix(modifier) {
            s = rest.trim_start();
        }
    }

    if let Some(rest) = s.strip_prefix("fn ") {
        let name = extract_ident(rest)?;
        return Some((name, clean_sig(line), SymbolKind::Function));
    }
    if let Some(rest) = s.strip_prefix("struct ") {
        let name = extract_ident(rest)?;
        return Some((name, clean_sig(line), SymbolKind::Struct));
    }
    if let Some(rest) = s.strip_prefix("enum ") {
        let name = extract_ident(rest)?;
        return Some((name, clean_sig(line), SymbolKind::Enum));
    }
    if let Some(rest) = s.strip_prefix("trait ") {
        let name = extract_ident(rest)?;
        return Some((name, clean_sig(line), SymbolKind::Trait));
    }
    if let Some(rest) = s.strip_prefix("impl") {
        let sig = clean_sig(line);
        let name = rest
            .trim_start()
            .split('{')
            .next()
            .unwrap_or(rest)
            .trim()
            .to_string();
        return Some((name, sig, SymbolKind::Impl));
    }
    if let Some(rest) = s.strip_prefix("type ") {
        let name = extract_ident(rest)?;
        return Some((name, clean_sig(line), SymbolKind::Type));
    }
    if let Some(rest) = s.strip_prefix("mod ") {
        let name = extract_ident(rest)?;
        return Some((name, clean_sig(line), SymbolKind::Module));
    }

    None
}

fn extract_js_ts_symbol(line: &str, _line_num: usize) -> Option<(String, String, SymbolKind)> {
    let mut s = line;
    if let Some(rest) = s.strip_prefix("export ") {
        s = rest.trim_start();
    }
    if let Some(rest) = s.strip_prefix("default ") {
        s = rest.trim_start();
    }
    if let Some(rest) = s.strip_prefix("async ") {
        s = rest.trim_start();
    }

    if let Some(rest) = s.strip_prefix("function ") {
        let name = extract_ident(rest)?;
        return Some((name, clean_sig(line), SymbolKind::Function));
    }
    if let Some(rest) = s.strip_prefix("class ") {
        let name = extract_ident(rest)?;
        return Some((name, clean_sig(line), SymbolKind::Class));
    }
    if let Some(rest) = s.strip_prefix("interface ") {
        let name = extract_ident(rest)?;
        return Some((name, clean_sig(line), SymbolKind::Interface));
    }
    if let Some(rest) = s.strip_prefix("type ") {
        let name = extract_ident(rest)?;
        return Some((name, clean_sig(line), SymbolKind::Type));
    }

    None
}

fn extract_python_symbol(line: &str, _line_num: usize) -> Option<(String, String, SymbolKind)> {
    let mut s = line;
    if let Some(rest) = s.strip_prefix("async ") {
        s = rest.trim_start();
    }

    if let Some(rest) = s.strip_prefix("def ") {
        let name = extract_ident(rest)?;
        return Some((name, clean_sig(line), SymbolKind::Function));
    }
    if let Some(rest) = s.strip_prefix("class ") {
        let name = extract_ident(rest)?;
        return Some((name, clean_sig(line), SymbolKind::Class));
    }

    None
}

fn extract_go_symbol(line: &str, _line_num: usize) -> Option<(String, String, SymbolKind)> {
    if let Some(rest) = line.strip_prefix("func ") {
        let clean = rest.trim_start();
        if clean.starts_with('(') {
            // Method receiver: func (r *Type) MethodName(...)
            if let Some((_, after)) = clean.split_once(')') {
                let name = extract_ident(after.trim_start())?;
                return Some((name, clean_sig(line), SymbolKind::Method));
            }
        }
        let name = extract_ident(clean)?;
        return Some((name, clean_sig(line), SymbolKind::Function));
    }
    if let Some(rest) = line.strip_prefix("type ") {
        let clean = rest.trim_start();
        let name = extract_ident(clean)?;
        if clean.contains("struct") {
            return Some((name, clean_sig(line), SymbolKind::Struct));
        } else if clean.contains("interface") {
            return Some((name, clean_sig(line), SymbolKind::Interface));
        }
    }
    None
}

fn extract_ident(s: &str) -> Option<String> {
    let s = s.trim_start();
    let end = s
        .find(|c: char| !c.is_alphanumeric() && c != '_')
        .unwrap_or(s.len());
    let ident = &s[..end];
    if ident.is_empty() {
        None
    } else {
        Some(ident.to_string())
    }
}

fn clean_sig(line: &str) -> String {
    let trimmed = line.trim();
    trimmed
        .strip_suffix('{')
        .unwrap_or(trimmed)
        .trim()
        .to_string()
}

// ----------------------------------------------------------------------
// Dependency edges (ADR-082)
//
// The symbol map said what exists; edges say what connects to what, so
// the Boss can slice related code into one step and the desktop can
// draw the project. Extraction is deterministic text analysis
// (zero-dependency): Rust `use` paths and call-shaped references
// matched against workspace symbols. Confidence is honest: a name
// with exactly one workspace definition is `Exact`; a name with
// several is `Ambiguous` and carries no target file — name matching
// never claims resolution (the graphify failure mode: two `parse()`
// methods, edges to the wrong one). `Resolved` is reserved for
// rust-analyzer, which type-resolves; see `rust_analyzer_edges`.

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EdgeKind {
    Import,
    Call,
}

impl EdgeKind {
    pub fn as_str(&self) -> &'static str {
        match self {
            EdgeKind::Import => "import",
            EdgeKind::Call => "call",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EdgeConfidence {
    /// Unique workspace definition (or a module path that lands on
    /// exactly one file).
    Exact,
    /// Several same-name definitions; `to_file` is `None` on purpose.
    Ambiguous,
    /// Type-resolved by rust-analyzer (SCIP).
    Resolved,
}

impl EdgeConfidence {
    pub fn as_str(&self) -> &'static str {
        match self {
            EdgeConfidence::Exact => "exact",
            EdgeConfidence::Ambiguous => "ambiguous",
            EdgeConfidence::Resolved => "resolved",
        }
    }
}

/// One dependency edge between symbols/files.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RepoEdge {
    pub from_file: PathBuf,
    pub from_symbol: Option<String>,
    /// `None` exactly when confidence is `Ambiguous`.
    pub to_file: Option<PathBuf>,
    pub to_symbol: String,
    pub kind: EdgeKind,
    pub confidence: EdgeConfidence,
    /// Same-name definitions seen; 1 for Exact/Resolved.
    pub candidates: usize,
}

/// File-level graph for the desktop view and CLI `graph` (ADR-082).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GraphData {
    pub nodes: Vec<GraphNode>,
    pub edges: Vec<GraphEdge>,
    /// Ambiguous symbol edges have no target file and cannot be
    /// drawn; they are counted, not hidden.
    pub ambiguous_edges: usize,
    pub fingerprint: u64,
    /// Live-graph generation this data was derived from
    /// (ADR-096); a consumer holding an older generation knows
    /// it is behind instead of guessing.
    #[serde(default)]
    pub generation: u64,
    /// Wall-clock ms when that generation was built.
    #[serde(default)]
    pub updated_at_ms: u64,
    /// Wall-clock ms of the last completeness sweep.
    #[serde(default)]
    pub checked_at_ms: u64,
    /// Stated staleness (sweep cap / unreadable file), if any.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stale_reason: Option<String>,
    /// Dead-code candidates (ADR-100): zero exact/resolved
    /// inbound edges and not an entry point. Candidates only —
    /// never claimed dead; ambiguous inbound is counted per
    /// candidate with its target not claimed.
    #[serde(default)]
    pub dead_candidates: Vec<DeadCandidate>,
    /// Dependency cycles (ADR-100): strongly connected file
    /// sets over exact/resolved import edges, members sorted.
    #[serde(default)]
    pub cycles: Vec<Vec<String>>,
}

/// One dead-code candidate (ADR-100). A candidate is a symbol
/// the graph cannot see being used; reflection, macros, FFI,
/// trait dispatch and external callers are invisible to text
/// edges, so this is never a claim that the symbol is dead.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeadCandidate {
    pub name: String,
    /// Workspace-relative path, forward slashes.
    pub file: String,
    pub kind: SymbolKind,
    /// Ambiguous edges naming this symbol: one of them might
    /// target it, but the target is not claimed (ADR-082).
    pub ambiguous_inbound: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GraphNode {
    /// Workspace-relative path, forward slashes.
    pub id: String,
    /// Community-ish grouping: crate (`crates/<name>`) or the first
    /// two path components.
    pub group: String,
    pub symbols: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GraphEdge {
    pub from: String,
    pub to: String,
    pub kind: EdgeKind,
    pub confidence: EdgeConfidence,
    pub count: usize,
}

impl RepoMap {
    /// Workspace fingerprint: FNV-1a over sorted path + file hash.
    /// Keys the rust-analyzer cache; any patch changes it.
    pub fn fingerprint(&self) -> u64 {
        let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
        let mut mix = |bytes: &[u8]| {
            for b in bytes {
                hash ^= u64::from(*b);
                hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
            }
        };
        for (path, entry) in &self.files {
            mix(crate::display_rel_path(path).as_bytes());
            mix(&entry.file_hash.to_le_bytes());
        }
        hash
    }

    /// All dependency edges, deterministically ordered, deduplicated.
    pub fn edges(&self) -> Vec<RepoEdge> {
        // Symbol index: name -> defining (file, kind) pairs.
        let mut index: BTreeMap<&str, Vec<(&PathBuf, SymbolKind)>> = BTreeMap::new();
        for (path, entry) in &self.files {
            for sym in &entry.symbols {
                index
                    .entry(sym.name.as_str())
                    .or_default()
                    .push((path, sym.kind));
            }
        }

        let mut edges: Vec<RepoEdge> = Vec::new();
        let mut seen: HashSet<(String, Option<String>, String, &'static str)> = HashSet::new();
        let mut push = |edge: RepoEdge, edges: &mut Vec<RepoEdge>| {
            let key = (
                crate::display_rel_path(&edge.from_file),
                edge.from_symbol.clone(),
                edge.to_symbol.clone(),
                edge.kind.as_str(),
            );
            if seen.insert(key) {
                edges.push(edge);
            }
        };

        for (path, entry) in &self.files {
            for import in &entry.imports {
                if let Some(edge) = self.resolve_import(path, &import.path, &index) {
                    push(edge, &mut edges);
                }
            }
            for call in &entry.calls {
                let defs: Vec<&PathBuf> = index
                    .get(call.name.as_str())
                    .map(|v| {
                        v.iter()
                            .filter(|(_, kind)| {
                                matches!(
                                    kind,
                                    SymbolKind::Function | SymbolKind::Method | SymbolKind::Struct
                                )
                            })
                            .map(|(f, _)| *f)
                            .collect()
                    })
                    .unwrap_or_default();
                if defs.is_empty() {
                    continue; // external / stdlib: no workspace edge
                }
                // A lone recursive call is not a dependency signal.
                if defs.len() == 1
                    && defs[0] == path
                    && call.caller.as_deref() == Some(call.name.as_str())
                {
                    continue;
                }
                let edge = if defs.len() == 1 {
                    RepoEdge {
                        from_file: path.clone(),
                        from_symbol: call.caller.clone(),
                        to_file: Some(defs[0].clone()),
                        to_symbol: call.name.clone(),
                        kind: EdgeKind::Call,
                        confidence: EdgeConfidence::Exact,
                        candidates: 1,
                    }
                } else {
                    RepoEdge {
                        from_file: path.clone(),
                        from_symbol: call.caller.clone(),
                        to_file: None,
                        to_symbol: call.name.clone(),
                        kind: EdgeKind::Call,
                        confidence: EdgeConfidence::Ambiguous,
                        candidates: defs.len(),
                    }
                };
                push(edge, &mut edges);
            }
        }

        edges.sort_by(|a, b| {
            crate::display_rel_path(&a.from_file)
                .cmp(&crate::display_rel_path(&b.from_file))
                .then(a.from_symbol.cmp(&b.from_symbol))
                .then(a.to_symbol.cmp(&b.to_symbol))
                .then(a.kind.as_str().cmp(b.kind.as_str()))
        });
        edges
    }

    fn resolve_import(
        &self,
        from_file: &Path,
        import_path: &str,
        index: &BTreeMap<&str, Vec<(&PathBuf, SymbolKind)>>,
    ) -> Option<RepoEdge> {
        let segments: Vec<&str> = import_path.split("::").filter(|s| !s.is_empty()).collect();
        if segments.is_empty() {
            return None;
        }
        let last = *segments.last()?;
        if last == "*" {
            // Glob import: edge to the module file when it resolves.
            let module = &segments[..segments.len() - 1];
            let file = self.module_file(from_file, module)?;
            return Some(RepoEdge {
                from_file: from_file.to_path_buf(),
                from_symbol: None,
                to_file: Some(file),
                to_symbol: "*".to_string(),
                kind: EdgeKind::Import,
                confidence: EdgeConfidence::Exact,
                candidates: 1,
            });
        }
        // `use a::b::Thing` where a::b is a module file: exact.
        if segments.len() > 1 {
            if let Some(file) = self.module_file(from_file, &segments[..segments.len() - 1]) {
                if file != from_file {
                    return Some(RepoEdge {
                        from_file: from_file.to_path_buf(),
                        from_symbol: None,
                        to_file: Some(file),
                        to_symbol: last.to_string(),
                        kind: EdgeKind::Import,
                        confidence: EdgeConfidence::Exact,
                        candidates: 1,
                    });
                }
            }
            // Whole path is a module (`use crate::patcher;`).
            if let Some(file) = self.module_file(from_file, &segments) {
                if file != from_file {
                    return Some(RepoEdge {
                        from_file: from_file.to_path_buf(),
                        from_symbol: None,
                        to_file: Some(file),
                        to_symbol: last.to_string(),
                        kind: EdgeKind::Import,
                        confidence: EdgeConfidence::Exact,
                        candidates: 1,
                    });
                }
            }
        }
        // Fall back to symbol-name resolution with honest confidence.
        let defs = index.get(last)?;
        if defs.len() == 1 {
            if defs[0].0 == from_file {
                return None;
            }
            Some(RepoEdge {
                from_file: from_file.to_path_buf(),
                from_symbol: None,
                to_file: Some(defs[0].0.clone()),
                to_symbol: last.to_string(),
                kind: EdgeKind::Import,
                confidence: EdgeConfidence::Exact,
                candidates: 1,
            })
        } else {
            Some(RepoEdge {
                from_file: from_file.to_path_buf(),
                from_symbol: None,
                to_file: None,
                to_symbol: last.to_string(),
                kind: EdgeKind::Import,
                confidence: EdgeConfidence::Ambiguous,
                candidates: defs.len(),
            })
        }
    }

    /// Resolve module path segments to a workspace file:
    /// `a::b` -> `.../a/b.rs` or `.../a/b/mod.rs`, suffix-matched so
    /// `crate::patcher` finds `crates/x/src/patcher.rs`. `super::` /
    /// `self::` resolve against the importing file's directory.
    fn module_file(&self, from_file: &Path, segments: &[&str]) -> Option<PathBuf> {
        let mut segs: Vec<&str> = segments.to_vec();
        let mut base: Vec<String> = Vec::new();
        match segs.first().copied() {
            Some("crate") => {
                segs.remove(0);
            }
            Some("self") => {
                segs.remove(0);
                base = parent_components(from_file);
            }
            Some("super") => {
                while segs.first().copied() == Some("super") {
                    segs.remove(0);
                    base = parent_components(from_file);
                    base.pop();
                }
            }
            _ => {}
        }
        if segs.is_empty() {
            return None;
        }
        let mut wanted = base;
        wanted.extend(segs.iter().map(|s| s.to_string()));
        let mut matches: Vec<PathBuf> = Vec::new();
        for path in self.files.keys() {
            let comps: Vec<String> = path
                .components()
                .map(|c| c.as_os_str().to_string_lossy().to_string())
                .collect();
            if comps.is_empty() {
                continue;
            }
            let stem = comps[comps.len() - 1]
                .rsplit_once('.')
                .map(|(s, _)| s.to_string())
                .unwrap_or_else(|| comps[comps.len() - 1].clone());
            let mut module_comps = comps[..comps.len() - 1].to_vec();
            if stem != "mod" && stem != "lib" && stem != "main" {
                module_comps.push(stem);
            }
            if module_comps.len() >= wanted.len()
                && module_comps[module_comps.len() - wanted.len()..] == wanted[..]
            {
                matches.push(path.clone());
            }
        }
        if matches.len() == 1 {
            matches.into_iter().next()
        } else {
            None // zero or several: never guess a module file
        }
    }

    /// Text edges with rust-analyzer resolved edges replacing
    /// the same (from_file, to_symbol) pairs (ADR-082).
    pub fn edges_with_resolved(&self, resolved: &[RepoEdge]) -> Vec<RepoEdge> {
        let mut edges = self.edges();
        if !resolved.is_empty() {
            let resolved_keys: HashSet<(String, String)> = resolved
                .iter()
                .map(|e| (crate::display_rel_path(&e.from_file), e.to_symbol.clone()))
                .collect();
            edges.retain(|e| {
                !resolved_keys
                    .contains(&(crate::display_rel_path(&e.from_file), e.to_symbol.clone()))
            });
            edges.extend(resolved.iter().cloned());
        }
        edges
    }

    /// Compact edge lines near the task, byte-budgeted (ADR-082).
    /// Seeds: symbol names mentioned in `task`, plus `priority_files`.
    /// Only edges touching a seed are rendered — the Boss gets the
    /// local dependency shape, not the whole graph. Empty when
    /// nothing is near; the caller omits the section entirely.
    pub fn render_edges_near(
        &self,
        task: &str,
        priority_files: &[PathBuf],
        max_bytes: usize,
        resolved: &[RepoEdge],
    ) -> String {
        let mut seed_symbols: HashSet<String> = HashSet::new();
        for entry in self.files.values() {
            for sym in &entry.symbols {
                if task_mentions_symbol(task, &sym.name) {
                    seed_symbols.insert(sym.name.clone());
                }
            }
        }
        let mut seed_files: HashSet<PathBuf> = priority_files
            .iter()
            .map(|p| normalize_rel_path(p))
            .collect();
        for (path, entry) in &self.files {
            if entry.symbols.iter().any(|s| seed_symbols.contains(&s.name)) {
                seed_files.insert(path.clone());
            }
        }
        if seed_files.is_empty() && seed_symbols.is_empty() {
            return String::new();
        }

        let edges = self.edges_with_resolved(resolved);

        let mut near: Vec<&RepoEdge> = edges
            .iter()
            .filter(|e| {
                seed_files.contains(&e.from_file)
                    || e.to_file.as_ref().is_some_and(|f| seed_files.contains(f))
                    || seed_symbols.contains(&e.to_symbol)
                    || e.from_symbol
                        .as_ref()
                        .is_some_and(|s| seed_symbols.contains(s))
            })
            .collect();
        // Exact/resolved first: they are the slicing signal.
        near.sort_by_key(|e| match e.confidence {
            EdgeConfidence::Resolved => 0,
            EdgeConfidence::Exact => 1,
            EdgeConfidence::Ambiguous => 2,
        });

        let mut out = String::new();
        let mut shown = 0usize;
        for edge in &near {
            let from = match &edge.from_symbol {
                Some(sym) => format!("{}:{sym}", crate::display_rel_path(&edge.from_file)),
                None => crate::display_rel_path(&edge.from_file),
            };
            let line = match (&edge.to_file, edge.confidence) {
                (Some(to), _) => format!(
                    "{from} -> {}:{} ({}, {})\n",
                    crate::display_rel_path(to),
                    edge.to_symbol,
                    edge.kind.as_str(),
                    edge.confidence.as_str()
                ),
                (None, _) => format!(
                    "{from} -> {}? ({}, ambiguous x{})\n",
                    edge.to_symbol,
                    edge.kind.as_str(),
                    edge.candidates
                ),
            };
            if out.len() + line.len() > max_bytes {
                break;
            }
            out.push_str(&line);
            shown += 1;
        }
        if shown < near.len() && !out.is_empty() {
            out.push_str(&format!(
                "[... {} more edges near the task omitted ...]\n",
                near.len() - shown
            ));
        }
        out
    }

    /// File-level graph data for desktop/CLI (ADR-082).
    pub fn graph(&self, resolved: &[RepoEdge]) -> GraphData {
        let nodes: Vec<GraphNode> = self
            .files
            .iter()
            .map(|(path, entry)| GraphNode {
                id: crate::display_rel_path(path),
                group: graph_group(path),
                symbols: entry.symbols.len(),
            })
            .collect();

        let edges = self.edges_with_resolved(resolved);

        let mut ambiguous_edges = 0usize;
        let mut aggregated: BTreeMap<(String, String, &'static str, &'static str), GraphEdge> =
            BTreeMap::new();
        for edge in &edges {
            let Some(to) = &edge.to_file else {
                ambiguous_edges += 1;
                continue;
            };
            if to == &edge.from_file {
                continue;
            }
            let key = (
                crate::display_rel_path(&edge.from_file),
                crate::display_rel_path(to),
                edge.kind.as_str(),
                edge.confidence.as_str(),
            );
            aggregated
                .entry(key.clone())
                .or_insert(GraphEdge {
                    from: key.0.clone(),
                    to: key.1.clone(),
                    kind: edge.kind,
                    confidence: edge.confidence,
                    count: 0,
                })
                .count += 1;
        }

        GraphData {
            nodes,
            edges: aggregated.into_values().collect(),
            ambiguous_edges,
            dead_candidates: self.dead_candidates(resolved),
            cycles: self
                .dependency_cycles(resolved)
                .iter()
                .map(|cycle| {
                    cycle
                        .iter()
                        .map(|member| crate::display_rel_path(member))
                        .collect()
                })
                .collect(),
            fingerprint: self.fingerprint(),
            generation: self.generation,
            updated_at_ms: self.updated_at_ms,
            checked_at_ms: self.checked_at_ms,
            stale_reason: self.stale_reason.clone(),
        }
    }
}

// ----------------------------------------------------------------------
// Graph decision engine I (ADR-099): blast radius + test selection
//
// The graph makes deterministic decisions, the model makes
// content decisions. Blast radius decides scope (which files
// a change reaches), test selection decides which tests run
// first. Only Exact/Resolved edges decide; ambiguous edges
// are counted and reported, never traversed and never given
// a target — the ADR-082 honesty rule. The check+test gate
// still has the final word: selection only orders the gate,
// the full suite always runs before completion review.

/// One file inside a blast radius.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BlastFile {
    pub path: PathBuf,
    /// 0 = seed definition file, 1 = direct dependent,
    /// 2 = dependent of a dependent.
    pub depth: usize,
    /// Strongest confidence that reached this file.
    pub confidence: EdgeConfidence,
    /// Symbols through which the radius reached this file.
    pub via: Vec<String>,
}

/// Deterministic change scope from the graph (ADR-099).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BlastRadius {
    /// Unique-definition symbols the radius was seeded from.
    pub seed_symbols: Vec<String>,
    pub files: Vec<BlastFile>,
    /// Ambiguous edges touching the seeds: reported, never
    /// traversed, never deciding.
    pub ambiguous_edges: usize,
    /// Seed names with several definitions: identity not
    /// claimed, so they seeded nothing.
    pub ambiguous_seeds: Vec<String>,
}

impl BlastRadius {
    pub fn file_paths(&self) -> Vec<PathBuf> {
        self.files.iter().map(|f| f.path.clone()).collect()
    }
}

/// Graph-selected tests for one gate pass (ADR-099).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TestSelection {
    /// Selected test names, sorted, deduplicated.
    pub selected: Vec<String>,
    /// Every `#[test]` name the graph knows.
    pub total: usize,
    /// Why selection cannot decide and the full suite must
    /// carry the gate alone. `None` = selection is certain
    /// enough to run first (full suite still runs after).
    pub uncertain_reason: Option<String>,
    /// Ambiguous links from test files toward changed
    /// symbols: counted, never deciding.
    pub ambiguous_links: usize,
}

fn confidence_rank(c: EdgeConfidence) -> u8 {
    match c {
        EdgeConfidence::Resolved => 0,
        EdgeConfidence::Exact => 1,
        EdgeConfidence::Ambiguous => 2,
    }
}

/// In+out degree per (file, symbol) over exact/resolved edges
/// only (ADR-100). Ambiguous edges contribute nothing: their
/// target is not claimed, so they must not rank, keep alive, or
/// connect anything.
fn symbol_degrees(edges: &[RepoEdge]) -> BTreeMap<(PathBuf, String), usize> {
    let mut degrees: BTreeMap<(PathBuf, String), usize> = BTreeMap::new();
    for edge in edges {
        if edge.confidence == EdgeConfidence::Ambiguous {
            continue;
        }
        if let Some(to) = &edge.to_file {
            *degrees
                .entry((to.clone(), edge.to_symbol.clone()))
                .or_default() += 1;
        }
        if let Some(from) = &edge.from_symbol {
            *degrees
                .entry((edge.from_file.clone(), from.clone()))
                .or_default() += 1;
        }
    }
    degrees
}

impl RepoMap {
    /// In+out degree per file over exact/resolved edges only
    /// (ADR-104): hub files for ranked inventory. Ambiguous
    /// edges contribute nothing — their target is not claimed,
    /// so they must not rank anything (ADR-082 honesty rule).
    pub fn file_degrees(&self, resolved: &[RepoEdge]) -> BTreeMap<PathBuf, usize> {
        let mut degrees: BTreeMap<PathBuf, usize> = BTreeMap::new();
        for edge in self.edges_with_resolved(resolved) {
            if edge.confidence == EdgeConfidence::Ambiguous {
                continue;
            }
            *degrees.entry(edge.from_file.clone()).or_default() += 1;
            if let Some(to) = &edge.to_file {
                if *to != edge.from_file {
                    *degrees.entry(to.clone()).or_default() += 1;
                }
            }
        }
        degrees
    }

    /// Blast radius for task-mentioned symbols plus priority
    /// files, reverse-traversing Exact/Resolved dependents
    /// to `max_depth` (clamped 1..=2). Ambiguous seeds and
    /// edges are counted, never traversed.
    pub fn blast_radius(
        &self,
        task: &str,
        priority_files: &[PathBuf],
        resolved: &[RepoEdge],
        max_depth: usize,
    ) -> BlastRadius {
        let max_depth = max_depth.clamp(1, 2);
        // Seed symbols: mentioned in the task, unique def only.
        let mut mentioned: BTreeSet<String> = BTreeSet::new();
        for entry in self.files.values() {
            for sym in &entry.symbols {
                if task_mentions_symbol(task, &sym.name) {
                    mentioned.insert(sym.name.clone());
                }
            }
        }
        let mut seed_symbols: Vec<String> = Vec::new();
        let mut ambiguous_seeds: Vec<String> = Vec::new();
        let mut seed_files: BTreeSet<PathBuf> = priority_files
            .iter()
            .map(|p| normalize_rel_path(p))
            .filter(|p| self.files.contains_key(p))
            .collect();
        for name in mentioned {
            let defs: Vec<&PathBuf> = self
                .files
                .iter()
                .filter(|(_, e)| e.symbols.iter().any(|s| s.name == name))
                .map(|(p, _)| p)
                .collect();
            if defs.len() == 1 {
                seed_symbols.push(name);
                seed_files.insert(defs[0].clone());
            } else if defs.len() > 1 {
                ambiguous_seeds.push(name);
            }
        }

        let edges = self.edges_with_resolved(resolved);
        let ambiguous_edges = edges
            .iter()
            .filter(|e| {
                e.confidence == EdgeConfidence::Ambiguous
                    && (seed_symbols.contains(&e.to_symbol)
                        || ambiguous_seeds.contains(&e.to_symbol))
            })
            .count();

        // Reverse BFS over files+symbols. Frontier symbols are
        // the seeds, then caller symbols of dependents.
        let mut reached: BTreeMap<PathBuf, BlastFile> = BTreeMap::new();
        for file in &seed_files {
            reached.insert(
                file.clone(),
                BlastFile {
                    path: file.clone(),
                    depth: 0,
                    confidence: EdgeConfidence::Exact,
                    via: seed_symbols.clone(),
                },
            );
        }
        let mut frontier_symbols: BTreeSet<String> = seed_symbols.iter().cloned().collect();
        let mut frontier_files: BTreeSet<PathBuf> = seed_files.clone();
        for depth in 1..=max_depth {
            let mut next_symbols: BTreeSet<String> = BTreeSet::new();
            let mut next_files: BTreeSet<PathBuf> = BTreeSet::new();
            for edge in &edges {
                if edge.confidence == EdgeConfidence::Ambiguous {
                    continue; // never decides, never traversed
                }
                let touches = frontier_symbols.contains(&edge.to_symbol)
                    || edge
                        .to_file
                        .as_ref()
                        .is_some_and(|f| frontier_files.contains(f));
                if !touches || reached.contains_key(&edge.from_file) {
                    continue;
                }
                let entry = reached
                    .entry(edge.from_file.clone())
                    .or_insert_with(|| BlastFile {
                        path: edge.from_file.clone(),
                        depth,
                        confidence: edge.confidence,
                        via: Vec::new(),
                    });
                if confidence_rank(edge.confidence) < confidence_rank(entry.confidence) {
                    entry.confidence = edge.confidence;
                }
                if !entry.via.contains(&edge.to_symbol) {
                    entry.via.push(edge.to_symbol.clone());
                }
                next_files.insert(edge.from_file.clone());
                if let Some(caller) = &edge.from_symbol {
                    next_symbols.insert(caller.clone());
                }
            }
            frontier_symbols = next_symbols;
            frontier_files = next_files;
            if frontier_files.is_empty() {
                break;
            }
        }
        let mut files: Vec<BlastFile> = reached.into_values().collect();
        files.sort_by(|a, b| a.depth.cmp(&b.depth).then(a.path.cmp(&b.path)));
        BlastRadius {
            seed_symbols,
            files,
            ambiguous_edges,
            ambiguous_seeds,
        }
    }

    /// Verify Boss-marked parallel independence (ADR-119).
    /// The graph, not the model, decides: at least two distinct
    /// target files, every file known to the map, no
    /// exact/resolved edge between target files (a depth-2
    /// blast-radius overlap through a non-target file does not
    /// block: it cannot create a patch conflict, and the gate
    /// judges the shared dependent on the final state — live
    /// dogfood showed depth-2 disjointness refuses nearly
    /// every real pair in a connected repo), and no
    /// ambiguous edge from one target naming a symbol defined
    /// in another (ambiguous between targets = serial, never
    /// guessed; an ambiguous caller outside the target set
    /// cannot create a patch conflict and the gate judges it).
    /// A shared non-target dependent does not block: patches
    /// stay in disjoint files and the gate runs once after the
    /// batch, so the shared dependent is judged on the final
    /// state. `Err` names why the step stays serial.
    pub fn verify_parallel_files(
        &self,
        files: &[PathBuf],
        resolved: &[RepoEdge],
    ) -> Result<(), String> {
        let mut targets: Vec<PathBuf> = Vec::new();
        for file in files {
            let file = normalize_rel_path(file);
            if !targets.contains(&file) {
                targets.push(file);
            }
        }
        if targets.len() < 2 {
            return Err("parallel needs at least two distinct target files".to_string());
        }
        for file in &targets {
            if !self.files.contains_key(file) {
                return Err(format!(
                    "{} is not in the repository map; independence cannot be proven",
                    crate::display_rel_path(file)
                ));
            }
        }
        let target_set: BTreeSet<&PathBuf> = targets.iter().collect();
        let defined_in: BTreeMap<&PathBuf, BTreeSet<&str>> = targets
            .iter()
            .map(|f| {
                (
                    f,
                    self.files
                        .get(f)
                        .map(|e| e.symbols.iter().map(|s| s.name.as_str()).collect())
                        .unwrap_or_default(),
                )
            })
            .collect();
        for edge in self.edges_with_resolved(resolved) {
            let from_target = target_set.contains(&edge.from_file);
            let to_target = edge
                .to_file
                .as_ref()
                .is_some_and(|f| target_set.contains(f));
            if edge.confidence == EdgeConfidence::Ambiguous {
                let defined_in_other = defined_in.iter().any(|(file, names)| {
                    *file != &edge.from_file && names.contains(edge.to_symbol.as_str())
                });
                if from_target && defined_in_other {
                    return Err(format!(
                        "ambiguous edge {} -> {} may link target files; ambiguous means serial",
                        crate::display_rel_path(&edge.from_file),
                        edge.to_symbol
                    ));
                }
                continue;
            }
            if from_target && to_target && edge.to_file.as_ref() != Some(&edge.from_file) {
                return Err(format!(
                    "exact/resolved edge {} -> {} links target files",
                    crate::display_rel_path(&edge.from_file),
                    edge.to_symbol
                ));
            }
        }
        Ok(())
    }

    /// Boss-prompt blast-radius section (ADR-099), byte
    /// bounded. Empty when no unique seed is near the task.
    /// When the radius spans more files than the ordinary
    /// tier cap but fits the atomic cap — or the task is a
    /// conservatively parsed rename of the single seed
    /// spanning at least two files at depth <= 1, even inside
    /// the tier cap (ADR-122) — the section carries a
    /// deterministic atomic suggestion with the file set
    /// pre-filled; the Boss still declares, validation is
    /// unchanged.
    pub fn render_blast_radius(
        &self,
        task: &str,
        resolved: &[RepoEdge],
        max_bytes: usize,
        tier_file_cap: usize,
        atomic_file_cap: usize,
    ) -> String {
        let radius = self.blast_radius(task, &[], resolved, 2);
        if radius.seed_symbols.is_empty() {
            return String::new();
        }
        let mut out = format!(
            "BLAST RADIUS for {} (graph-decided scope; exact/resolved dependents only, ambiguous counted not claimed):\n",
            radius.seed_symbols.join(", ")
        );
        let mut shown = 0usize;
        for file in &radius.files {
            let line = format!(
                "- {} depth {} via {} ({}) must-consider\n",
                crate::display_rel_path(&file.path),
                file.depth,
                file.via.join(","),
                file.confidence.as_str()
            );
            if out.len() + line.len() > max_bytes {
                break;
            }
            out.push_str(&line);
            shown += 1;
        }
        if shown < radius.files.len() {
            out.push_str(&format!(
                "[... {} more radius files omitted ...]\n",
                radius.files.len() - shown
            ));
        }
        if radius.ambiguous_edges > 0 || !radius.ambiguous_seeds.is_empty() {
            out.push_str(&format!(
                "ambiguous: {} edge(s) not claimed{}; do not guess their targets\n",
                radius.ambiguous_edges,
                if radius.ambiguous_seeds.is_empty() {
                    String::new()
                } else {
                    format!("; ambiguous seed(s): {}", radius.ambiguous_seeds.join(", "))
                }
            ));
        }
        // Atomic set = definition + direct dependents only
        // (depth <= 1): ADR-098 validation requires every
        // atomic file linked to the symbol, so a depth-2
        // radius file in the suggestion would be rejected —
        // the suggestion must never pre-fill a set its own
        // validator refuses (live wave-17 finding).
        let atomic_files: Vec<&BlastFile> = radius.files.iter().filter(|f| f.depth <= 1).collect();
        let n = atomic_files.len();
        // ADR-122: a rename whose old symbol is the single seed
        // earns the suggestion even inside the tier cap. Split
        // across steps, the definition renames first and every
        // import/call site left behind fails verification
        // (E0432) in a file the debug slice does not target —
        // wave 35's refactor-rename-calc burned identical debug
        // rounds on exactly that. The cap was never the point;
        // landing together is.
        let rename = parse_rename_task(task)
            .filter(|(old, _)| radius.seed_symbols.len() == 1 && &radius.seed_symbols[0] == old);
        let rename_atomic = rename.is_some() && n >= 2;
        if n <= atomic_file_cap
            && radius.seed_symbols.len() == 1
            && (n > tier_file_cap || rename_atomic)
        {
            let files: Vec<String> = atomic_files
                .iter()
                .map(|f| format!("\"{}\"", crate::display_rel_path(&f.path)))
                .collect();
            match &rename {
                Some((old, new)) => out.push_str(&format!(
                    "ATOMIC SUGGESTION (graph): rename `{old}` to `{new}` spans {n} files (definition + direct dependents); split across steps it leaves stale imports/call sites that fail verification — declare \"atomic\":{{\"symbol\":\"{}\",\"files\":[{}]}} with \"recipe\":\"rename-symbol\" and target every file in this plan\n",
                    radius.seed_symbols[0],
                    files.join(",")
                )),
                None => out.push_str(&format!(
                    "ATOMIC SUGGESTION (graph): radius spans {n} files, over the {tier_file_cap}-file step cap; declare \"atomic\":{{\"symbol\":\"{}\",\"files\":[{}]}} and target every file in this plan\n",
                    radius.seed_symbols[0],
                    files.join(",")
                )),
            }
        }
        out
    }

    /// Tests connected to changed files via Exact/Resolved
    /// edges (ADR-099): tests in changed files, tests whose
    /// caller edge targets a changed symbol, and every test
    /// in a file importing a changed file/symbol. Uncertain
    /// (full suite alone) when: config/build files changed,
    /// no tests known/found, or only ambiguous links exist.
    pub fn select_tests(&self, changed_files: &[PathBuf], resolved: &[RepoEdge]) -> TestSelection {
        let total: usize = self.files.values().map(|f| f.test_names.len()).sum();
        let changed: BTreeSet<PathBuf> = changed_files
            .iter()
            .map(|p| normalize_rel_path(p))
            .collect();
        let uncertain = |reason: &str, ambiguous_links: usize| TestSelection {
            selected: Vec::new(),
            total,
            uncertain_reason: Some(reason.to_string()),
            ambiguous_links,
        };
        if changed.iter().any(|p| {
            let s = crate::display_rel_path(p);
            s.ends_with("Cargo.toml")
                || s.ends_with("Cargo.lock")
                || s.ends_with("build.rs")
                || s.ends_with(".toml")
                || s.ends_with(".json")
                || s.ends_with(".yaml")
                || s.ends_with(".yml")
        }) {
            return uncertain("config/build file changed", 0);
        }
        if total == 0 {
            return uncertain("no tests known to the graph", 0);
        }
        let changed_symbols: BTreeSet<String> = changed
            .iter()
            .filter_map(|p| self.files.get(p))
            .flat_map(|e| e.symbols.iter().map(|s| s.name.clone()))
            .collect();
        let edges = self.edges_with_resolved(resolved);
        let mut selected: BTreeSet<String> = BTreeSet::new();
        // Tests living in changed files always run first.
        for path in &changed {
            if let Some(entry) = self.files.get(path) {
                selected.extend(entry.test_names.iter().cloned());
            }
        }
        let mut ambiguous_links = 0usize;
        for edge in &edges {
            let from_tests = self.files.get(&edge.from_file).map(|e| &e.test_names);
            let Some(test_names) = from_tests.filter(|t| !t.is_empty()) else {
                continue;
            };
            let touches = changed_symbols.contains(&edge.to_symbol)
                || edge.to_file.as_ref().is_some_and(|f| changed.contains(f));
            if !touches {
                continue;
            }
            match edge.confidence {
                EdgeConfidence::Ambiguous => ambiguous_links += 1,
                _ => {
                    // Caller is a test itself: that test. Import
                    // (no caller): every test in the file.
                    match &edge.from_symbol {
                        Some(caller) if test_names.contains(caller) => {
                            selected.insert(caller.clone());
                        }
                        Some(_) => {}
                        None => selected.extend(test_names.iter().cloned()),
                    }
                }
            }
        }
        if selected.is_empty() {
            return uncertain(
                if ambiguous_links > 0 {
                    "only ambiguous links from tests to changed symbols"
                } else {
                    "no graph-connected tests found"
                },
                ambiguous_links,
            );
        }
        TestSelection {
            selected: selected.into_iter().collect(),
            total,
            uncertain_reason: None,
            ambiguous_links,
        }
    }
}

// ----------------------------------------------------------------------
// Graph decision engine II (ADR-100): dead-code candidates + cycles
//
// Same boundary as ADR-099: the graph reports deterministic
// facts, the model/owner decides content. A dead-code candidate
// is never claimed dead (macros, trait dispatch, FFI and
// external callers are invisible to text edges); a cycle is a
// strongly connected file set over exact/resolved edges only.
// Ambiguous edges decide nothing in either report.

impl RepoMap {
    /// Symbols with zero exact/resolved inbound edges that are
    /// not entry points (`main`, `pub`/`export`, `#[test]`,
    /// module/impl declarations, integration-test/bench/example
    /// files). Candidates only, sorted by file then name;
    /// ambiguous inbound edges are counted per candidate with
    /// their target not claimed.
    pub fn dead_candidates(&self, resolved: &[RepoEdge]) -> Vec<DeadCandidate> {
        let edges = self.edges_with_resolved(resolved);
        let mut inbound: BTreeSet<(PathBuf, String)> = BTreeSet::new();
        let mut ambiguous_inbound: BTreeMap<String, usize> = BTreeMap::new();
        for edge in &edges {
            match edge.confidence {
                EdgeConfidence::Ambiguous => {
                    *ambiguous_inbound.entry(edge.to_symbol.clone()).or_default() += 1;
                }
                _ => {
                    if let Some(to) = &edge.to_file {
                        // A symbol referencing only itself is not
                        // kept alive by that reference.
                        let self_only = to == &edge.from_file
                            && edge.from_symbol.as_deref() == Some(edge.to_symbol.as_str());
                        if !self_only {
                            inbound.insert((to.clone(), edge.to_symbol.clone()));
                        }
                    }
                }
            }
        }
        let mut candidates = Vec::new();
        for (path, entry) in &self.files {
            let in_entry_dir = path.components().any(|c| {
                matches!(
                    c.as_os_str().to_str(),
                    Some("tests" | "benches" | "examples")
                )
            });
            if in_entry_dir {
                continue;
            }
            for sym in &entry.symbols {
                if matches!(sym.kind, SymbolKind::Module | SymbolKind::Impl) {
                    continue;
                }
                let sig = sym.signature.trim_start();
                // Trait impl methods are entry points via
                // dispatch (`fmt`, `default`, `drop`, …): the
                // graph sees no call edge for them, ever.
                let is_entry = sym.name == "main"
                    || TRAIT_METHOD_NAMES.contains(&sym.name.as_str())
                    || entry.test_names.contains(&sym.name)
                    || sig.starts_with("pub ")
                    || sig.starts_with("pub(")
                    || sig.starts_with("export ");
                if is_entry {
                    continue;
                }
                if inbound.contains(&(path.clone(), sym.name.clone())) {
                    continue;
                }
                candidates.push(DeadCandidate {
                    name: sym.name.clone(),
                    file: crate::display_rel_path(path),
                    kind: sym.kind,
                    ambiguous_inbound: ambiguous_inbound.get(&sym.name).copied().unwrap_or(0),
                });
            }
        }
        candidates.sort_by(|a, b| a.file.cmp(&b.file).then(a.name.cmp(&b.name)));
        candidates.dedup_by(|a, b| a.file == b.file && a.name == b.name);
        candidates
    }

    /// Dependency cycles among files/modules: strongly
    /// connected sets (size > 1) over exact/resolved *import*
    /// edges, self-edges excluded. Import edges are the module
    /// dependency graph; call edges are excluded because
    /// unique-name method calls (`div`, `contains`) connect
    /// unrelated files and merge the whole workspace into one
    /// false SCC (measured on this repo, ADR-100: import-only
    /// gives believable 7/4/2-file cycles, call edges a
    /// 53-file blob). Members sorted; cycles sorted by first
    /// member. Kosaraju with iterative DFS — no recursion
    /// depth risk on large workspaces, no new dependencies.
    pub fn dependency_cycles(&self, resolved: &[RepoEdge]) -> Vec<Vec<PathBuf>> {
        let edges = self.edges_with_resolved(resolved);
        let mut forward: BTreeMap<PathBuf, BTreeSet<PathBuf>> = BTreeMap::new();
        let mut reverse: BTreeMap<PathBuf, BTreeSet<PathBuf>> = BTreeMap::new();
        for edge in &edges {
            if edge.confidence == EdgeConfidence::Ambiguous || edge.kind != EdgeKind::Import {
                continue; // never decides, never connects
            }
            let Some(to) = &edge.to_file else { continue };
            if to == &edge.from_file {
                continue;
            }
            forward
                .entry(edge.from_file.clone())
                .or_default()
                .insert(to.clone());
            forward.entry(to.clone()).or_default();
            reverse
                .entry(to.clone())
                .or_default()
                .insert(edge.from_file.clone());
            reverse.entry(edge.from_file.clone()).or_default();
        }
        // Pass 1: finishing order on the forward graph.
        let mut visited: BTreeSet<PathBuf> = BTreeSet::new();
        let mut finish_order: Vec<PathBuf> = Vec::new();
        for start in forward.keys() {
            if visited.contains(start) {
                continue;
            }
            let mut stack: Vec<(PathBuf, bool)> = vec![(start.clone(), false)];
            while let Some((node, expanded)) = stack.pop() {
                if expanded {
                    finish_order.push(node);
                    continue;
                }
                if !visited.insert(node.clone()) {
                    continue;
                }
                stack.push((node.clone(), true));
                if let Some(next) = forward.get(&node) {
                    for neighbour in next {
                        if !visited.contains(neighbour) {
                            stack.push((neighbour.clone(), false));
                        }
                    }
                }
            }
        }
        // Pass 2: components on the reverse graph.
        let mut assigned: BTreeSet<PathBuf> = BTreeSet::new();
        let mut cycles: Vec<Vec<PathBuf>> = Vec::new();
        for start in finish_order.iter().rev() {
            if assigned.contains(start) {
                continue;
            }
            let mut component: Vec<PathBuf> = Vec::new();
            let mut stack = vec![start.clone()];
            assigned.insert(start.clone());
            while let Some(node) = stack.pop() {
                component.push(node.clone());
                if let Some(prev) = reverse.get(&node) {
                    for neighbour in prev {
                        if assigned.insert(neighbour.clone()) {
                            stack.push(neighbour.clone());
                        }
                    }
                }
            }
            if component.len() > 1 {
                component.sort();
                cycles.push(component);
            }
        }
        cycles.sort();
        cycles
    }

    /// Boss-prompt cycle section (ADR-100), byte bounded and
    /// present only when the task touches a cycle member (a
    /// member path named in the task, or a task-mentioned
    /// symbol defined in a member file). Empty otherwise, so
    /// cycle-free tasks pay no prompt bytes.
    pub fn render_cycles_near(
        &self,
        task: &str,
        resolved: &[RepoEdge],
        max_bytes: usize,
    ) -> String {
        let cycles = self.dependency_cycles(resolved);
        if cycles.is_empty() {
            return String::new();
        }
        let mentioned_files: BTreeSet<PathBuf> = self
            .files
            .iter()
            .filter(|(_, entry)| {
                entry
                    .symbols
                    .iter()
                    .any(|s| s.name.len() >= 3 && contains_word(task, &s.name))
            })
            .map(|(path, _)| path.clone())
            .collect();
        let touching: Vec<&Vec<PathBuf>> = cycles
            .iter()
            .filter(|cycle| {
                cycle.iter().any(|member| {
                    mentioned_files.contains(member)
                        || task.contains(&crate::display_rel_path(member))
                })
            })
            .collect();
        if touching.is_empty() {
            return String::new();
        }
        let mut out = String::from(
            "DEPENDENCY CYCLES touching this task (exact/resolved import edges; members are mutually dependent — a change in one reaches the others, plan them together or break the cycle deliberately):\n",
        );
        let mut omitted = 0usize;
        for cycle in &touching {
            let members: Vec<String> = cycle.iter().map(|p| crate::display_rel_path(p)).collect();
            push_bounded(
                &mut out,
                &format!("- cycle: {{{}}}\n", members.join(", ")),
                max_bytes,
                &mut omitted,
            );
        }
        if omitted > 0 {
            out.push_str(&format!("[... {omitted} more cycle(s) omitted ...]\n"));
        }
        out
    }
}

// ----------------------------------------------------------------------
// Graph query (ADR-096)
//
// Models ask the graph instead of reading files to orient:
// callers / callees / depends-on / used-by / neighbors for a
// symbol or file, depth at most 2, byte-bounded, confidence
// labelled. Ambiguous edges are shown as counted uncertainty
// and are never traversed or given a target — the ADR-082
// honesty rule holds in every answer.

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GraphQueryKind {
    Callers,
    Callees,
    DependsOn,
    UsedBy,
    Neighbors,
    /// Shortest exact/resolved path from `target` to `to`
    /// (ADR-100); `depth` is the hop bound.
    Path,
}

impl GraphQueryKind {
    pub fn parse(text: &str) -> Option<Self> {
        match text.trim().to_ascii_lowercase().replace('-', "_").as_str() {
            "callers" => Some(Self::Callers),
            "callees" => Some(Self::Callees),
            "depends_on" | "dependson" | "dependencies" => Some(Self::DependsOn),
            "used_by" | "usedby" | "dependents" => Some(Self::UsedBy),
            "neighbors" | "neighbours" => Some(Self::Neighbors),
            "path" => Some(Self::Path),
            _ => None,
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Callers => "callers",
            Self::Callees => "callees",
            Self::DependsOn => "depends_on",
            Self::UsedBy => "used_by",
            Self::Neighbors => "neighbors",
            Self::Path => "path",
        }
    }

    fn outgoing(&self) -> bool {
        matches!(self, Self::Callees | Self::DependsOn | Self::Neighbors)
    }

    fn incoming(&self) -> bool {
        matches!(self, Self::Callers | Self::UsedBy | Self::Neighbors)
    }

    fn call_only(&self) -> bool {
        matches!(self, Self::Callers | Self::Callees)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GraphQuery {
    pub kind: GraphQueryKind,
    /// Exact symbol name or workspace-relative file path.
    /// For `path`, the source symbol/file.
    pub target: String,
    /// 1 or 2 (path: hop bound 1..=6); clamped, never
    /// unbounded traversal.
    pub depth: usize,
    /// Destination symbol/file for `path`; `None` otherwise.
    pub to: Option<String>,
}

/// One hop of a symbol path (ADR-100), confidence labelled.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PathHop {
    pub from_file: PathBuf,
    pub from_symbol: Option<String>,
    pub to_file: PathBuf,
    pub to_symbol: String,
    pub kind: EdgeKind,
    pub confidence: EdgeConfidence,
}

/// Shortest-path answer between two symbols/files (ADR-100).
/// Exact/resolved edges only; ambiguous edges are counted,
/// never traversed and never given a target.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SymbolPath {
    pub from: String,
    pub to: String,
    pub found: bool,
    pub hops: Vec<PathHop>,
    pub max_hops: usize,
    /// Ambiguous edges naming the destination: not traversed.
    pub ambiguous_not_traversed: usize,
    /// Honest caveat (unknown endpoint, ambiguous identity,
    /// same symbol), when one applies.
    pub note: Option<String>,
}

fn truncate_chars(text: &str, max_chars: usize) -> String {
    if text.chars().count() <= max_chars {
        return text.to_string();
    }
    let mut out: String = text.chars().take(max_chars.saturating_sub(1)).collect();
    out.push('…');
    out
}

fn push_bounded(out: &mut String, line: &str, max_bytes: usize, omitted: &mut usize) {
    if out.len() + line.len() <= max_bytes {
        out.push_str(line);
    } else {
        *omitted += 1;
    }
}

impl RepoMap {
    fn graph_freshness_line(&self) -> String {
        format!(
            "generation {}, age {}s{}",
            self.generation,
            self.age_ms() / 1000,
            match &self.stale_reason {
                Some(reason) => format!(", STALE: {reason}"),
                None => String::new(),
            }
        )
    }

    fn symbol_signature(&self, file: &Path, name: &str) -> Option<String> {
        self.files.get(file).and_then(|entry| {
            entry
                .symbols
                .iter()
                .find(|s| s.name == name)
                .map(|s| truncate_chars(&s.signature, 120))
        })
    }

    /// Answer one graph query as bounded prompt text. The
    /// answer always states generation/freshness and the
    /// confidence rule, so a model cannot mistake an ambiguous
    /// name match for a resolved target.
    pub fn query_graph(
        &self,
        query: &GraphQuery,
        max_bytes: usize,
        resolved: &[RepoEdge],
    ) -> String {
        if query.kind == GraphQueryKind::Path {
            let to = query.to.as_deref().unwrap_or("").trim();
            if to.is_empty() {
                return "GRAPH QUERY path rejected: `to` must name the destination symbol or file\n"
                    .to_string();
            }
            let path = self.symbol_path(query.target.trim(), to, query.depth.clamp(1, 6), resolved);
            return self.render_symbol_path(&path, max_bytes);
        }
        let depth = query.depth.clamp(1, 2);
        let target = query.target.trim();
        let mut out = format!(
            "GRAPH QUERY {} {} depth={} ({})\nconfidence: resolved/exact = known target; ambiguous = same-name definitions, target not claimed\n",
            query.kind.as_str(),
            target,
            depth,
            self.graph_freshness_line()
        );
        let mut omitted = 0usize;
        let target_file = {
            let normalized = normalize_rel_path(Path::new(target));
            self.files.contains_key(&normalized).then_some(normalized)
        };
        let definitions: Vec<&SymbolEntry> = self
            .files
            .values()
            .flat_map(|entry| entry.symbols.iter())
            .filter(|s| s.name == target)
            .collect();
        if target_file.is_none() && definitions.is_empty() {
            push_bounded(
                &mut out,
                "no exact symbol or file with that name in the graph\n",
                max_bytes,
                &mut omitted,
            );
            for sym in self.find_symbols(target).into_iter().take(8) {
                push_bounded(
                    &mut out,
                    &format!(
                        "similar: {}:{} {}\n",
                        crate::display_rel_path(&sym.file_path),
                        sym.name,
                        truncate_chars(&sym.signature, 100)
                    ),
                    max_bytes,
                    &mut omitted,
                );
            }
            if omitted > 0 {
                out.push_str(&format!("[... {omitted} line(s) omitted by budget ...]\n"));
            }
            return out;
        }
        if target_file.is_none() && definitions.len() > 1 {
            push_bounded(
                &mut out,
                &format!(
                    "ambiguous identity: {} definitions named {}; edges below are by name, no single definition claimed\n",
                    definitions.len(),
                    target
                ),
                max_bytes,
                &mut omitted,
            );
            for sym in &definitions {
                push_bounded(
                    &mut out,
                    &format!(
                        "defined: {}:{} {}\n",
                        crate::display_rel_path(&sym.file_path),
                        sym.name,
                        truncate_chars(&sym.signature, 100)
                    ),
                    max_bytes,
                    &mut omitted,
                );
            }
        } else if let Some(sym) = definitions.first() {
            if target_file.is_none() {
                push_bounded(
                    &mut out,
                    &format!(
                        "defined: {}:{} {}\n",
                        crate::display_rel_path(&sym.file_path),
                        sym.name,
                        truncate_chars(&sym.signature, 100)
                    ),
                    max_bytes,
                    &mut omitted,
                );
            }
        }

        let edges = self.edges_with_resolved(resolved);
        // Frontier states: (file, symbol). Symbol `None` is a
        // whole-file state. Ambiguous edges never enter it.
        let mut frontier: Vec<(PathBuf, Option<String>)> = Vec::new();
        if let Some(file) = &target_file {
            frontier.push((file.clone(), None));
        } else {
            for sym in &definitions {
                frontier.push((sym.file_path.clone(), Some(sym.name.clone())));
            }
            if frontier.is_empty() {
                frontier.push((PathBuf::new(), Some(target.to_string())));
            }
        }
        let mut found: Vec<(usize, RepoEdge)> = Vec::new();
        let mut seen_edges: HashSet<String> = HashSet::new();
        for level in 1..=depth {
            let mut next: Vec<(PathBuf, Option<String>)> = Vec::new();
            for edge in &edges {
                if query.kind.call_only() && edge.kind != EdgeKind::Call {
                    continue;
                }
                let mut touches = false;
                if query.kind.outgoing() {
                    touches |= frontier.iter().any(|(file, symbol)| {
                        if target_file.is_some() && level == 1 {
                            &edge.from_file == file
                        } else if file.as_os_str().is_empty() {
                            edge.from_symbol.as_deref() == symbol.as_deref()
                        } else {
                            &edge.from_file == file
                                && (edge.from_symbol.is_none()
                                    || edge.from_symbol.as_deref() == symbol.as_deref())
                        }
                    });
                }
                if query.kind.incoming() {
                    touches |= frontier.iter().any(|(file, symbol)| {
                        if target_file.is_some() && level == 1 {
                            edge.to_file.as_ref() == Some(file)
                        } else if symbol.is_some() {
                            edge.to_symbol == symbol.as_deref().unwrap_or_default()
                                && (edge.to_file.is_none()
                                    || edge.to_file.as_ref() == Some(file)
                                    || definitions.len() > 1)
                        } else {
                            edge.to_file.as_ref() == Some(file)
                        }
                    });
                }
                if !touches {
                    continue;
                }
                let key = format!(
                    "{}|{:?}|{:?}|{}|{}|{}",
                    crate::display_rel_path(&edge.from_file),
                    edge.from_symbol,
                    edge.to_file.as_ref().map(|f| crate::display_rel_path(f)),
                    edge.to_symbol,
                    edge.kind.as_str(),
                    edge.confidence.as_str()
                );
                if seen_edges.insert(key) {
                    found.push((level, edge.clone()));
                }
                if edge.confidence != EdgeConfidence::Ambiguous {
                    if query.kind.outgoing() {
                        if let Some(to) = &edge.to_file {
                            let state = (to.clone(), Some(edge.to_symbol.clone()));
                            if !next.contains(&state) {
                                next.push(state);
                            }
                        }
                    }
                    if query.kind.incoming() {
                        let state = (edge.from_file.clone(), edge.from_symbol.clone());
                        if !next.contains(&state) {
                            next.push(state);
                        }
                    }
                }
            }
            frontier = next;
            if frontier.is_empty() {
                break;
            }
        }
        found.sort_by(|(da, a), (db, b)| {
            let rank = |e: &RepoEdge| match e.confidence {
                EdgeConfidence::Resolved => 0,
                EdgeConfidence::Exact => 1,
                EdgeConfidence::Ambiguous => 2,
            };
            rank(a)
                .cmp(&rank(b))
                .then(da.cmp(db))
                .then(
                    crate::display_rel_path(&a.from_file)
                        .cmp(&crate::display_rel_path(&b.from_file)),
                )
                .then(a.to_symbol.cmp(&b.to_symbol))
        });
        if found.is_empty() {
            push_bounded(
                &mut out,
                "no graph edges for this query\n",
                max_bytes,
                &mut omitted,
            );
        }
        for (level, edge) in &found {
            let from = match &edge.from_symbol {
                Some(sym) => format!("{}:{sym}", crate::display_rel_path(&edge.from_file)),
                None => crate::display_rel_path(&edge.from_file),
            };
            let line = match &edge.to_file {
                Some(to) => {
                    let sig = self
                        .symbol_signature(to, &edge.to_symbol)
                        .map(|s| format!(" — {s}"))
                        .unwrap_or_default();
                    format!(
                        "d{level} {from} -> {}:{} ({}, {}){sig}\n",
                        crate::display_rel_path(to),
                        edge.to_symbol,
                        edge.kind.as_str(),
                        edge.confidence.as_str()
                    )
                }
                None => format!(
                    "d{level} {from} -> {}? ({}, ambiguous x{}, target not claimed)\n",
                    edge.to_symbol,
                    edge.kind.as_str(),
                    edge.candidates
                ),
            };
            push_bounded(&mut out, &line, max_bytes, &mut omitted);
        }
        if omitted > 0 {
            out.push_str(&format!("[... {omitted} line(s) omitted by budget ...]\n"));
        }
        out
    }

    /// Shortest path from one symbol/file to another over
    /// exact/resolved edges only (ADR-100), BFS bounded at
    /// `max_hops` (clamped 1..=8), deterministic tie-breaking.
    /// File-level import edges are traversable from any symbol
    /// in the importing file (the import is available to all of
    /// them); ambiguous edges are counted, never traversed.
    pub fn symbol_path(
        &self,
        from: &str,
        to: &str,
        max_hops: usize,
        resolved: &[RepoEdge],
    ) -> SymbolPath {
        let max_hops = max_hops.clamp(1, 8);
        let edges = self.edges_with_resolved(resolved);
        let ambiguous_not_traversed = edges
            .iter()
            .filter(|e| e.confidence == EdgeConfidence::Ambiguous && e.to_symbol == to)
            .count();
        let base = |found: bool, hops: Vec<PathHop>, note: Option<String>| SymbolPath {
            from: from.to_string(),
            to: to.to_string(),
            found,
            hops,
            max_hops,
            ambiguous_not_traversed,
            note,
        };
        let defs_of = |name: &str| -> Vec<PathBuf> {
            self.files
                .iter()
                .filter(|(_, e)| e.symbols.iter().any(|s| s.name == name))
                .map(|(p, _)| p.clone())
                .collect()
        };
        let file_of = |name: &str| -> Option<PathBuf> {
            let normalized = normalize_rel_path(Path::new(name));
            self.files.contains_key(&normalized).then_some(normalized)
        };
        if from == to && (!defs_of(from).is_empty() || file_of(from).is_some()) {
            return base(true, Vec::new(), Some("same symbol/file".to_string()));
        }
        let from_defs = defs_of(from);
        let mut frontier: Vec<(PathBuf, Option<String>)> = Vec::new();
        if let Some(file) = file_of(from) {
            frontier.push((file, None));
        } else {
            for file in &from_defs {
                frontier.push((file.clone(), Some(from.to_string())));
            }
        }
        if frontier.is_empty() {
            return base(
                false,
                Vec::new(),
                Some(format!(
                    "no exact symbol or file named `{from}` in the graph"
                )),
            );
        }
        let to_defs = defs_of(to);
        let to_file = file_of(to);
        if to_defs.is_empty() && to_file.is_none() {
            return base(
                false,
                Vec::new(),
                Some(format!("no exact symbol or file named `{to}` in the graph")),
            );
        }
        let identity_note = if from_defs.len() > 1 || to_defs.len() > 1 {
            Some(format!(
                "ambiguous identity: `{from}` has {} definition(s), `{to}` has {}; path is by name, no single definition claimed",
                from_defs.len().max(1),
                to_defs.len().max(1)
            ))
        } else {
            None
        };
        // BFS with parent pointers; state = (file, symbol).
        type State = (PathBuf, Option<String>);
        let mut parent: BTreeMap<State, (State, PathHop)> = BTreeMap::new();
        let mut visited: BTreeSet<State> = frontier.iter().cloned().collect();
        let mut goal: Option<State> = None;
        'levels: for _level in 1..=max_hops {
            let mut next: Vec<State> = Vec::new();
            // Deterministic expansion: states in sorted order,
            // edges in sorted order.
            let mut states = frontier.clone();
            states.sort();
            for state in &states {
                let mut outgoing: Vec<&RepoEdge> = edges
                    .iter()
                    .filter(|e| {
                        e.confidence != EdgeConfidence::Ambiguous
                            && e.from_file == state.0
                            && (state.1.is_none()
                                || e.from_symbol.is_none()
                                || e.from_symbol == state.1)
                    })
                    .collect();
                outgoing.sort_by(|a, b| {
                    a.to_file
                        .cmp(&b.to_file)
                        .then(a.to_symbol.cmp(&b.to_symbol))
                        .then(a.kind.as_str().cmp(b.kind.as_str()))
                        .then(confidence_rank(a.confidence).cmp(&confidence_rank(b.confidence)))
                        .then(a.from_symbol.cmp(&b.from_symbol))
                });
                for edge in outgoing {
                    let Some(to_path) = &edge.to_file else {
                        continue;
                    };
                    let next_state: State = (to_path.clone(), Some(edge.to_symbol.clone()));
                    if !visited.insert(next_state.clone()) {
                        continue;
                    }
                    parent.insert(
                        next_state.clone(),
                        (
                            state.clone(),
                            PathHop {
                                from_file: edge.from_file.clone(),
                                from_symbol: edge.from_symbol.clone(),
                                to_file: to_path.clone(),
                                to_symbol: edge.to_symbol.clone(),
                                kind: edge.kind,
                                confidence: edge.confidence,
                            },
                        ),
                    );
                    let reached = match &to_file {
                        Some(file) => &next_state.0 == file,
                        None => next_state.1.as_deref() == Some(to),
                    };
                    if reached {
                        goal = Some(next_state);
                        break 'levels;
                    }
                    next.push(next_state);
                }
            }
            frontier = next;
            if frontier.is_empty() {
                break;
            }
        }
        match goal {
            Some(mut state) => {
                let mut hops = Vec::new();
                while let Some((prev, hop)) = parent.get(&state) {
                    hops.push(hop.clone());
                    state = prev.clone();
                }
                hops.reverse();
                base(true, hops, identity_note)
            }
            None => base(false, Vec::new(), identity_note),
        }
    }

    /// Bounded prompt/CLI text for a symbol path, confidence
    /// per hop and weakest-link confidence stated.
    pub fn render_symbol_path(&self, path: &SymbolPath, max_bytes: usize) -> String {
        let mut out = format!(
            "GRAPH PATH {} -> {} (max {} hops, exact/resolved edges only; ambiguous never traversed, target not claimed; {})\n",
            path.from,
            path.to,
            path.max_hops,
            self.graph_freshness_line()
        );
        let mut omitted = 0usize;
        if let Some(note) = &path.note {
            push_bounded(
                &mut out,
                &format!("note: {note}\n"),
                max_bytes,
                &mut omitted,
            );
        }
        if path.found {
            for (i, hop) in path.hops.iter().enumerate() {
                let from = match &hop.from_symbol {
                    Some(sym) => format!("{}:{sym}", crate::display_rel_path(&hop.from_file)),
                    None => crate::display_rel_path(&hop.from_file),
                };
                push_bounded(
                    &mut out,
                    &format!(
                        "hop {}: {from} -> {}:{} ({}, {})\n",
                        i + 1,
                        crate::display_rel_path(&hop.to_file),
                        hop.to_symbol,
                        hop.kind.as_str(),
                        hop.confidence.as_str()
                    ),
                    max_bytes,
                    &mut omitted,
                );
            }
            let weakest = path
                .hops
                .iter()
                .map(|h| h.confidence)
                .max_by_key(|c| confidence_rank(*c));
            push_bounded(
                &mut out,
                &format!(
                    "path found: {} hop(s){}\n",
                    path.hops.len(),
                    weakest
                        .map(|c| format!("; weakest hop confidence: {}", c.as_str()))
                        .unwrap_or_default()
                ),
                max_bytes,
                &mut omitted,
            );
        } else {
            push_bounded(
                &mut out,
                &format!(
                    "no path within {} hops over exact/resolved edges; {} ambiguous edge(s) toward `{}` not traversed (target not claimed)\n",
                    path.max_hops, path.ambiguous_not_traversed, path.to
                ),
                max_bytes,
                &mut omitted,
            );
        }
        if omitted > 0 {
            out.push_str(&format!("[... {omitted} line(s) omitted by budget ...]\n"));
        }
        out
    }

    /// Signatures (never bodies) of graph neighbours of the
    /// Boss-chosen targets, so the coder orients from the
    /// slice instead of reading whole neighbouring files.
    /// Empty when no neighbour is known. Ambiguous neighbours
    /// are counted, never named as targets.
    pub fn render_neighbor_signatures(
        &self,
        targets: &[(PathBuf, Option<u64>)],
        max_bytes: usize,
        resolved: &[RepoEdge],
    ) -> String {
        if targets.is_empty() || max_bytes == 0 {
            return String::new();
        }
        let seed_files: BTreeSet<PathBuf> = targets
            .iter()
            .map(|(file, _)| normalize_rel_path(file))
            .collect();
        let mut seed_symbols: BTreeSet<(PathBuf, String)> = BTreeSet::new();
        for (file, hash) in targets {
            let file = normalize_rel_path(file);
            if let Some(entry) = self.files.get(&file) {
                for sym in &entry.symbols {
                    if hash.is_none() || *hash == Some(sym.block_hash) {
                        seed_symbols.insert((file.clone(), sym.name.clone()));
                    }
                }
            }
        }
        let edges = self.edges_with_resolved(resolved);
        #[derive(PartialEq, Eq, PartialOrd, Ord)]
        struct NeighborKey {
            rank: u8,
            file: String,
            name: String,
        }
        let mut neighbors: BTreeMap<NeighborKey, String> = BTreeMap::new();
        let mut ambiguous = 0usize;
        let add_neighbor =
            |file: &Path,
             name: &str,
             edge: &RepoEdge,
             neighbors: &mut BTreeMap<NeighborKey, String>| {
                if seed_symbols.contains(&(file.to_path_buf(), name.to_string())) {
                    return;
                }
                let rank = match edge.confidence {
                    EdgeConfidence::Resolved => 0,
                    EdgeConfidence::Exact => 1,
                    EdgeConfidence::Ambiguous => 2,
                };
                let signature = self
                    .symbol_signature(file, name)
                    .unwrap_or_else(|| name.to_string());
                neighbors
                    .entry(NeighborKey {
                        rank,
                        file: crate::display_rel_path(file),
                        name: name.to_string(),
                    })
                    .or_insert_with(|| {
                        format!(
                            "- {}:{} {} ({}, {})\n",
                            crate::display_rel_path(file),
                            name,
                            signature,
                            edge.kind.as_str(),
                            edge.confidence.as_str()
                        )
                    });
            };
        for edge in &edges {
            let from_seed = seed_files.contains(&edge.from_file)
                && (edge.from_symbol.is_none()
                    || seed_symbols.is_empty()
                    || edge.from_symbol.as_ref().is_some_and(|s| {
                        seed_symbols.contains(&(edge.from_file.clone(), s.clone()))
                    }));
            let to_seed = edge
                .to_file
                .as_ref()
                .is_some_and(|f| seed_files.contains(f))
                && (seed_symbols.is_empty()
                    || edge.to_file.as_ref().is_some_and(|f| {
                        seed_symbols.contains(&(f.clone(), edge.to_symbol.clone()))
                    }));
            if !from_seed && !to_seed {
                continue;
            }
            if edge.confidence == EdgeConfidence::Ambiguous {
                ambiguous += 1;
                continue;
            }
            if from_seed {
                if let Some(to) = &edge.to_file {
                    add_neighbor(to, &edge.to_symbol, edge, &mut neighbors);
                }
            }
            if to_seed {
                if let Some(from_symbol) = &edge.from_symbol {
                    add_neighbor(&edge.from_file, from_symbol, edge, &mut neighbors);
                }
            }
        }
        if neighbors.is_empty() && ambiguous == 0 {
            return String::new();
        }
        let mut out = format!(
            "GRAPH NEIGHBORS (signatures only, {}; ambiguous neighbours counted, target not claimed)\n",
            self.graph_freshness_line()
        );
        let mut omitted = 0usize;
        for line in neighbors.values() {
            push_bounded(&mut out, line, max_bytes, &mut omitted);
        }
        if ambiguous > 0 {
            push_bounded(
                &mut out,
                &format!("- {ambiguous} ambiguous neighbour edge(s), target not claimed\n"),
                max_bytes,
                &mut omitted,
            );
        }
        if omitted > 0 {
            out.push_str(&format!(
                "[... {omitted} neighbour(s) omitted by budget ...]\n"
            ));
        }
        out
    }
}

fn parent_components(path: &Path) -> Vec<String> {
    let comps: Vec<String> = path
        .components()
        .map(|c| c.as_os_str().to_string_lossy().to_string())
        .collect();
    comps[..comps.len().saturating_sub(1)].to_vec()
}

fn graph_group(path: &Path) -> String {
    let comps: Vec<String> = path
        .components()
        .map(|c| c.as_os_str().to_string_lossy().to_string())
        .collect();
    if comps.len() >= 3 && comps[0] == "crates" {
        format!("crates/{}", comps[1])
    } else if comps.len() >= 3 && !comps[1].contains('.') {
        format!("{}/{}", comps[0], comps[1])
    } else if comps.len() >= 2 {
        comps[0].clone()
    } else {
        ".".to_string()
    }
}

/// Whether the task mentions a symbol (ADR-129): verbatim, or
/// flag-adjacently — the task asks for a `--flag` on a command
/// it names in prose ("`runs --limit <N>`") and the symbol is
/// that command's definition type (`RunsCommand`, `RunsArgs`).
/// Wave 43's dogfood never got `RunsCommand` into the Boss map
/// or the coder slice (ranked 68th): nothing in the task spells
/// the type name, so verbatim mention could not fire, and
/// token overlap alone drowned in incidental matches. A
/// command-suffixed type whose stem token the task names as a
/// word is mentioned for ranking/seed purposes; ambiguous
/// identity still claims nothing downstream.
/// The stem of a command-definition type name (`RunsCommand`
/// -> `Runs`, `run_eval_command` -> `run_eval`), or `None`
/// when the name carries no command suffix (ADR-129).
pub(crate) fn command_type_stem(name: &str) -> Option<&str> {
    const SUFFIXES: [&str; 8] = [
        "Command", "Args", "Options", "Cli", "_command", "_args", "_options", "_cli",
    ];
    SUFFIXES
        .iter()
        .find_map(|suffix| name.strip_suffix(suffix))
        .filter(|stem| stem.len() >= 3)
}

pub(crate) fn task_mentions_symbol(task: &str, name: &str) -> bool {
    if name.len() >= 3 && contains_word(task, name) {
        return true;
    }
    // A flag task: `--` followed by a letter.
    let bytes = task.as_bytes();
    let has_flag = bytes
        .windows(3)
        .any(|w| w[0] == b'-' && w[1] == b'-' && w[2].is_ascii_alphabetic());
    if !has_flag {
        return false;
    }
    let Some(stem) = command_type_stem(name) else {
        return false;
    };
    // Stem tokens, camelCase and snake_case split, lowercased:
    // `Runs` -> ["runs"], `run_eval` -> ["run", "eval"].
    let mut tokens: Vec<String> = Vec::new();
    let mut current = String::new();
    let mut prev_lower = false;
    for ch in stem.chars() {
        if ch == '_' {
            if current.len() >= 3 {
                tokens.push(current.to_lowercase());
            }
            current = String::new();
            prev_lower = false;
        } else if ch.is_uppercase() && prev_lower && !current.is_empty() {
            if current.len() >= 3 {
                tokens.push(current.to_lowercase());
            }
            current = String::new();
            current.push(ch);
            prev_lower = false;
        } else {
            prev_lower = ch.is_lowercase() || ch.is_numeric();
            current.push(ch);
        }
    }
    if current.len() >= 3 {
        tokens.push(current.to_lowercase());
    }
    tokens.iter().any(|token| {
        contains_word(task, token)
            || contains_word(
                task,
                &format!(
                    "{}{}",
                    token
                        .chars()
                        .next()
                        .unwrap_or_default()
                        .to_ascii_uppercase(),
                    &token[1..]
                ),
            )
    })
}

pub(crate) fn contains_word(haystack: &str, word: &str) -> bool {
    let bytes = haystack.as_bytes();
    let w = word.as_bytes();
    if w.is_empty() || bytes.len() < w.len() {
        return false;
    }
    bytes.windows(w.len()).enumerate().any(|(i, win)| {
        win == w
            && (i == 0 || !(bytes[i - 1].is_ascii_alphanumeric() || bytes[i - 1] == b'_'))
            && (i + w.len() == bytes.len()
                || !(bytes[i + w.len()].is_ascii_alphanumeric() || bytes[i + w.len()] == b'_'))
    })
}

/// Conservative rename-task parse (ADR-122): `(old, new)` only
/// when the task says rename/renaming as a whole word AND names
/// both symbols in one of the unambiguous shapes —
/// `` `old` to `new` `` / `` `old` -> `new` `` (backticked,
/// joined by `to` or an arrow), or `rename [the function|fn|…]
/// old to new` unbackticked. Identifiers are plain
/// `[A-Za-z_][A-Za-z0-9_]*`, at least two characters, and
/// distinct. Anything looser returns `None`: a guessed rename
/// would aim the atomic suggestion and the stale-reference scan
/// at the wrong symbol, which is worse than no suggestion.
pub(crate) fn parse_rename_task(task: &str) -> Option<(String, String)> {
    let lower = task.to_lowercase();
    if !contains_word(&lower, "rename") && !contains_word(&lower, "renaming") {
        return None;
    }
    let is_ident = |s: &str| {
        s.len() >= 2
            && s.chars()
                .next()
                .is_some_and(|c| c.is_ascii_alphabetic() || c == '_')
            && s.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
    };
    // Backticked pair joined by `to` or an arrow. The gap check
    // is what makes this conservative: two backticked names that
    // merely co-occur in a rename task are not claimed as the
    // old/new pair.
    let ticks: Vec<(usize, usize, &str)> = {
        let mut spans = Vec::new();
        let mut rest = task;
        let mut offset = 0usize;
        while let Some((open, close)) = rest
            .find('`')
            .and_then(|open| rest[open + 1..].find('`').map(|close| (open, close)))
        {
            let inner = &rest[open + 1..open + 1 + close];
            spans.push((offset + open, offset + open + 1 + close, inner));
            let advance = open + 1 + close + 1;
            offset += advance;
            rest = &rest[advance..];
        }
        spans
    };
    for pair in ticks.windows(2) {
        let (_, old_end, old) = pair[0];
        let (new_start, _, new) = pair[1];
        if !is_ident(old) || !is_ident(new) || old == new {
            continue;
        }
        let gap = task[old_end + 1..new_start].trim().to_lowercase();
        if matches!(gap.as_str(), "to" | "->" | "=>" | "\u{2192}") {
            return Some((old.to_string(), new.to_string()));
        }
    }
    // Unbackticked: `rename [filler] old to|-> new`, or an
    // `old -> new` arrow pair after the rename word.
    let tokens: Vec<&str> = task
        .split_whitespace()
        .map(|t| t.trim_matches(|c| matches!(c, '`' | '"' | '\'' | '(' | ')' | ',' | ';' | ':')))
        .collect();
    let rename_at = tokens
        .iter()
        .position(|t| t.eq_ignore_ascii_case("rename") || t.eq_ignore_ascii_case("renaming"))?;
    const FILLER: &[&str] = &[
        "the",
        "a",
        "an",
        "function",
        "fn",
        "method",
        "symbol",
        "type",
        "variable",
        "identifier",
        "field",
        "const",
        "struct",
        "enum",
        "trait",
        "class",
    ];
    let mut i = rename_at + 1;
    while i < tokens.len() && FILLER.iter().any(|f| tokens[i].eq_ignore_ascii_case(f)) {
        i += 1;
    }
    if i + 2 < tokens.len()
        && is_ident(tokens[i])
        && (tokens[i + 1].eq_ignore_ascii_case("to")
            || matches!(tokens[i + 1], "->" | "=>" | "\u{2192}"))
        && is_ident(tokens[i + 2])
        && tokens[i] != tokens[i + 2]
    {
        return Some((tokens[i].to_string(), tokens[i + 2].to_string()));
    }
    for pair in tokens[rename_at..].windows(3) {
        if is_ident(pair[0])
            && matches!(pair[1], "->" | "=>" | "\u{2192}")
            && is_ident(pair[2])
            && pair[0] != pair[2]
        {
            return Some((pair[0].to_string(), pair[2].to_string()));
        }
    }
    None
}

/// Render graph data as compact text (CLI `graph`).
pub fn render_graph_text(graph: &GraphData) -> String {
    let age_s = if graph.updated_at_ms == 0 {
        0
    } else {
        graph_now_ms().saturating_sub(graph.updated_at_ms) / 1000
    };
    let mut out = format!(
        "graph: {} files, {} file edges, {} ambiguous symbol edges (no target claimed), generation {}, age {}s{}\n",
        graph.nodes.len(),
        graph.edges.len(),
        graph.ambiguous_edges,
        graph.generation,
        age_s,
        match &graph.stale_reason {
            Some(reason) => format!(", STALE: {reason}"),
            None => String::new(),
        }
    );
    let mut groups: BTreeMap<&str, usize> = BTreeMap::new();
    for node in &graph.nodes {
        *groups.entry(node.group.as_str()).or_default() += 1;
    }
    for (group, count) in groups {
        out.push_str(&format!("  {group}: {count} files\n"));
    }
    for edge in &graph.edges {
        out.push_str(&format!(
            "{} -> {} ({}, {}, x{})\n",
            edge.from,
            edge.to,
            edge.kind.as_str(),
            edge.confidence.as_str(),
            edge.count
        ));
    }
    // ADR-100 health report: cycles + dead-code candidates.
    // Counts always stated (including zero); lists bounded.
    out.push_str(&format!(
        "dependency cycles: {} (strongly connected file sets, exact/resolved import edges only)\n",
        graph.cycles.len()
    ));
    for cycle in graph.cycles.iter().take(20) {
        out.push_str(&format!("  cycle: {{{}}}\n", cycle.join(", ")));
    }
    if graph.cycles.len() > 20 {
        out.push_str(&format!(
            "  [... {} more cycle(s) omitted ...]\n",
            graph.cycles.len() - 20
        ));
    }
    out.push_str(&format!(
        "dead-code candidates: {} (zero exact/resolved inbound, not main/pub/test; candidates only, never proven dead)\n",
        graph.dead_candidates.len()
    ));
    for candidate in graph.dead_candidates.iter().take(50) {
        out.push_str(&format!(
            "  candidate: {}:{} ({}){}\n",
            candidate.file,
            candidate.name,
            candidate.kind.as_str(),
            if candidate.ambiguous_inbound > 0 {
                format!(
                    " [ambiguous inbound x{}, target not claimed]",
                    candidate.ambiguous_inbound
                )
            } else {
                String::new()
            }
        ));
    }
    if graph.dead_candidates.len() > 50 {
        out.push_str(&format!(
            "  [... {} more candidate(s) omitted ...]\n",
            graph.dead_candidates.len() - 50
        ));
    }
    out
}

/// Bound one graph document to GRAPH_DOCUMENT_MAX_BYTES
/// pretty-printed bytes by default (ADR-641). The whole
/// dependency graph printed unbounded on the CLI (348,088
/// JSON stdout bytes on this repo, census wave 556): every
/// node, edge, cycle, and dead-code candidate, while every
/// other default agent-facing document already fits 8192.
/// A document already inside the budget is returned
/// unchanged, byte-identical. A larger one keeps the graph
/// identity (fingerprint, generation, stamps, ambiguous
/// count, stale reason, resolved outcome) and every section
/// total, and keeps section detail as deterministic prefixes
/// in stored order, allocated edges first, then nodes, then
/// cycles, then dead-code candidates, so health detail is
/// shed first and the edges that are the graph itself last.
/// Nothing is shed silently: `document_omitted` counts every
/// shed row per section (and shed stale/resolved-reason
/// bytes when a reason prefix is kept), `document_full_bytes`
/// states the unbounded size, `document_full` names the
/// exact full retrieval, and shown/omitted counts reconcile
/// to the totals. An explicit full read never calls this; it
/// is the caller's own budget decision and stays exact.
pub fn bounded_graph_document(
    document: serde_json::Value,
    full_retrieval: &str,
) -> serde_json::Value {
    let pretty_len = |value: &serde_json::Value| {
        serde_json::to_string_pretty(value).map_or(usize::MAX, |text| text.len())
    };
    let full_bytes = pretty_len(&document);
    if full_bytes <= GRAPH_DOCUMENT_MAX_BYTES {
        return document;
    }
    // Keep order: edges, nodes, cycles, dead candidates.
    const SECTIONS: [&str; 4] = ["edges", "nodes", "cycles", "dead_candidates"];
    let rows: Vec<Vec<serde_json::Value>> = SECTIONS
        .iter()
        .map(|section| {
            document
                .get(section)
                .and_then(|value| value.as_array())
                .cloned()
                .unwrap_or_default()
        })
        .collect();
    let totals: Vec<usize> = rows.iter().map(Vec::len).collect();
    // Placeholder accounting at its widest (the totals), so
    // the exact counts written after selection can only
    // shrink the document, never push it back over.
    let candidate =
        |shown: &[usize; 4], stale_reason: Option<&str>, resolved_reason: Option<&str>| {
            let mut doc = document.clone();
            for (index, section) in SECTIONS.iter().enumerate() {
                doc[section] = serde_json::Value::Array(rows[index][..shown[index]].to_vec());
                doc[format!("{section}_total")] = serde_json::json!(totals[index]);
                doc[format!("{section}_shown")] = serde_json::json!(totals[index]);
            }
            if let Some(reason) = stale_reason {
                doc["stale_reason"] = serde_json::json!(reason);
            }
            if let Some(reason) = resolved_reason {
                doc["resolved"]["reason"] = serde_json::json!(reason);
            }
            let mut omitted = serde_json::json!({});
            for (index, section) in SECTIONS.iter().enumerate() {
                omitted[section] = serde_json::json!({ "dropped": totals[index], "unit": "items" });
            }
            doc["document_budget_bytes"] = serde_json::json!(GRAPH_DOCUMENT_MAX_BYTES);
            doc["document_full_bytes"] = serde_json::json!(full_bytes);
            doc["document_full"] = serde_json::json!(full_retrieval);
            doc["document_omitted"] = omitted;
            doc
        };
    // A stale or resolved reason alone past the budget keeps
    // its prefix; the shed bytes join the omission count.
    let stale_full = document
        .get("stale_reason")
        .and_then(|value| value.as_str())
        .map(str::to_string);
    let resolved_full = document
        .get("resolved")
        .and_then(|value| value.get("reason"))
        .and_then(|value| value.as_str())
        .map(str::to_string);
    let mut stale_keep = stale_full.as_ref().map_or(0, String::len);
    let mut resolved_keep = resolved_full.as_ref().map_or(0, String::len);
    fn trim_to(text: &str, keep: usize) -> &str {
        let mut end = keep.min(text.len());
        while end > 0 && !text.is_char_boundary(end) {
            end -= 1;
        }
        &text[..end]
    }
    while pretty_len(&candidate(
        &[0; 4],
        stale_full.as_deref().map(|text| trim_to(text, stale_keep)),
        resolved_full
            .as_deref()
            .map(|text| trim_to(text, resolved_keep)),
    )) > GRAPH_DOCUMENT_MAX_BYTES
    {
        if stale_keep > 0 {
            stale_keep /= 2;
        } else if resolved_keep > 0 {
            resolved_keep /= 2;
        } else {
            break;
        }
    }
    let stale_shown = stale_full.as_deref().map(|text| trim_to(text, stale_keep));
    let resolved_shown = resolved_full
        .as_deref()
        .map(|text| trim_to(text, resolved_keep));
    let stale_dropped = stale_full
        .as_ref()
        .map_or(0, |text| text.len() - stale_shown.map_or(0, str::len));
    let resolved_dropped = resolved_full
        .as_ref()
        .map_or(0, |text| text.len() - resolved_shown.map_or(0, str::len));

    let mut shown = [0usize; 4];
    for index in 0..SECTIONS.len() {
        let (mut lo, mut hi) = (0usize, totals[index]);
        while lo < hi {
            let mid = (lo + hi).div_ceil(2);
            let mut trial = shown;
            trial[index] = mid;
            if pretty_len(&candidate(&trial, stale_shown, resolved_shown))
                <= GRAPH_DOCUMENT_MAX_BYTES
            {
                lo = mid;
            } else {
                hi = mid - 1;
            }
        }
        shown[index] = lo;
    }
    let mut doc = candidate(&shown, stale_shown, resolved_shown);
    for (index, section) in SECTIONS.iter().enumerate() {
        doc[format!("{section}_shown")] = serde_json::json!(shown[index]);
        doc["document_omitted"][section]["dropped"] =
            serde_json::json!(totals[index] - shown[index]);
    }
    if stale_dropped > 0 {
        doc["document_omitted"]["stale_reason"] =
            serde_json::json!({ "dropped": stale_dropped, "unit": "bytes" });
    }
    if resolved_dropped > 0 {
        doc["document_omitted"]["resolved_reason"] =
            serde_json::json!({ "dropped": resolved_dropped, "unit": "bytes" });
    }
    doc
}

/// Render graph data as compact text bounded to
/// GRAPH_DOCUMENT_MAX_BYTES by default (ADR-641), the human
/// twin of `bounded_graph_document`: the unbounded render
/// was 98,827 stdout bytes on this repo. A render already
/// inside the budget is returned unchanged, byte-identical.
/// A larger one keeps the header identity and the cycle /
/// dead-candidate total lines, keeps detail lines as
/// deterministic prefixes allocated group summary first,
/// then edges, then cycles, then dead-code candidates (the
/// existing 20-cycle / 50-candidate detail ceilings still
/// apply), and ends with one omission line counting every
/// shed group, edge, cycle, and candidate beside the exact
/// full retrieval, so shown plus omitted reconciles to each
/// total. An explicit full read never calls this.
pub fn render_graph_text_bounded(graph: &GraphData, full_retrieval: &str) -> String {
    let full = render_graph_text(graph);
    if full.len() <= GRAPH_DOCUMENT_MAX_BYTES {
        return full;
    }
    let age_s = if graph.updated_at_ms == 0 {
        0
    } else {
        graph_now_ms().saturating_sub(graph.updated_at_ms) / 1000
    };
    let header = |stale_reason: Option<&str>| {
        format!(
            "graph: {} files, {} file edges, {} ambiguous symbol edges (no target claimed), generation {}, age {}s{}\n",
            graph.nodes.len(),
            graph.edges.len(),
            graph.ambiguous_edges,
            graph.generation,
            age_s,
            match stale_reason {
                Some(reason) => format!(", STALE: {reason}"),
                None => String::new(),
            }
        )
    };
    let mut groups: BTreeMap<&str, usize> = BTreeMap::new();
    for node in &graph.nodes {
        *groups.entry(node.group.as_str()).or_default() += 1;
    }
    let group_lines: Vec<String> = groups
        .iter()
        .map(|(group, count)| format!("  {group}: {count} files\n"))
        .collect();
    let edge_lines: Vec<String> = graph
        .edges
        .iter()
        .map(|edge| {
            format!(
                "{} -> {} ({}, {}, x{})\n",
                edge.from,
                edge.to,
                edge.kind.as_str(),
                edge.confidence.as_str(),
                edge.count
            )
        })
        .collect();
    let cycle_lines: Vec<String> = graph
        .cycles
        .iter()
        .take(20)
        .map(|cycle| format!("  cycle: {{{}}}\n", cycle.join(", ")))
        .collect();
    let candidate_lines: Vec<String> = graph
        .dead_candidates
        .iter()
        .take(50)
        .map(|candidate| {
            format!(
                "  candidate: {}:{} ({}){}\n",
                candidate.file,
                candidate.name,
                candidate.kind.as_str(),
                if candidate.ambiguous_inbound > 0 {
                    format!(
                        " [ambiguous inbound x{}, target not claimed]",
                        candidate.ambiguous_inbound
                    )
                } else {
                    String::new()
                }
            )
        })
        .collect();
    let cycles_header = format!(
        "dependency cycles: {} (strongly connected file sets, exact/resolved import edges only)\n",
        graph.cycles.len()
    );
    let candidates_header = format!(
        "dead-code candidates: {} (zero exact/resolved inbound, not main/pub/test; candidates only, never proven dead)\n",
        graph.dead_candidates.len()
    );
    // Totals at their widest in the omission placeholder, so
    // the exact counts written after selection can only
    // shrink the render, never push it back over.
    let omission = |shown: &[usize; 4], stale_dropped: usize| {
        format!(
            "(graph document bounded to {GRAPH_DOCUMENT_MAX_BYTES} bytes: {} of {} groups omitted, {} of {} edges omitted, {} of {} cycles omitted, {} of {} dead-code candidates omitted{}; exact graph: {full_retrieval})\n",
            group_lines.len() - shown[0],
            group_lines.len(),
            edge_lines.len() - shown[1],
            edge_lines.len(),
            graph.cycles.len() - shown[2],
            graph.cycles.len(),
            graph.dead_candidates.len() - shown[3],
            graph.dead_candidates.len(),
            if stale_dropped > 0 {
                format!(", {stale_dropped} stale-reason bytes omitted")
            } else {
                String::new()
            }
        )
    };
    let sections: [&Vec<String>; 4] = [&group_lines, &edge_lines, &cycle_lines, &candidate_lines];
    let render = |shown: &[usize; 4], stale_reason: Option<&str>, stale_dropped: usize| {
        let mut out = header(stale_reason);
        for line in &group_lines[..shown[0]] {
            out.push_str(line);
        }
        for line in &edge_lines[..shown[1]] {
            out.push_str(line);
        }
        out.push_str(&cycles_header);
        for line in &cycle_lines[..shown[2]] {
            out.push_str(line);
        }
        out.push_str(&candidates_header);
        for line in &candidate_lines[..shown[3]] {
            out.push_str(line);
        }
        out.push_str(&omission(shown, stale_dropped));
        out
    };
    // A stale reason alone past the budget keeps its prefix;
    // the shed bytes are counted in the omission line.
    let stale_full = graph.stale_reason.as_deref();
    let mut stale_keep = stale_full.map_or(0, str::len);
    let stale_prefix = |keep: usize| {
        stale_full.map(|text| {
            let mut end = keep.min(text.len());
            while end > 0 && !text.is_char_boundary(end) {
                end -= 1;
            }
            &text[..end]
        })
    };
    while stale_keep > 0
        && render(
            &[0; 4],
            stale_prefix(stale_keep),
            stale_full.map_or(0, |text| {
                text.len() - stale_prefix(stale_keep).map_or(0, str::len)
            }),
        )
        .len()
            > GRAPH_DOCUMENT_MAX_BYTES
    {
        stale_keep /= 2;
    }
    let stale_shown = stale_prefix(stale_keep);
    let stale_dropped = stale_full.map_or(0, |text| text.len() - stale_shown.map_or(0, str::len));
    let mut shown = [0usize; 4];
    for index in 0..sections.len() {
        let (mut lo, mut hi) = (0usize, sections[index].len());
        while lo < hi {
            let mid = (lo + hi).div_ceil(2);
            let mut trial = shown;
            trial[index] = mid;
            if render(&trial, stale_shown, stale_dropped).len() <= GRAPH_DOCUMENT_MAX_BYTES {
                lo = mid;
            } else {
                hi = mid - 1;
            }
        }
        shown[index] = lo;
    }
    render(&shown, stale_shown, stale_dropped)
}

/// Trait method names that are entry points via dispatch;
/// dead-code candidacy never applies (ADR-100).
const TRAIT_METHOD_NAMES: &[&str] = &[
    "fmt",
    "default",
    "drop",
    "clone",
    "eq",
    "ne",
    "partial_cmp",
    "cmp",
    "hash",
    "deref",
    "deref_mut",
    "index",
    "index_mut",
    "next",
    "poll",
    "from_str",
    "write_str",
    "borrow",
    "borrow_mut",
    "as_ref",
    "as_mut",
    "add",
    "sub",
    "mul",
    "div",
    "rem",
    "neg",
    "not",
];

/// Std/core method names whose `.name(` form is almost never
/// the workspace symbol of the same name (ADR-100): a unique
/// workspace `contains`/`collect`/`clamp` otherwise collects
/// an exact edge from every iterator/string call in the repo,
/// poisoning degree ranking, blast radius and dead-code
/// reports. Free/path calls (`contains(...)`,
/// `Type::contains(...)`) still count.
const GENERIC_METHOD_NAMES: &[&str] = &[
    "contains",
    "collect",
    "clone",
    "to_string",
    "to_owned",
    "as_str",
    "as_ref",
    "as_mut",
    "borrow",
    "len",
    "is_empty",
    "push",
    "pop",
    "insert",
    "remove",
    "clear",
    "get",
    "iter",
    "into_iter",
    "next",
    "map",
    "filter",
    "fold",
    "sum",
    "count",
    "first",
    "last",
    "sort",
    "sort_by",
    "dedup",
    "extend",
    "append",
    "truncate",
    "replace",
    "split",
    "join",
    "trim",
    "parse",
    "read",
    "write",
    "flush",
    "seek",
    "lines",
    "chars",
    "bytes",
    "keys",
    "values",
    "entry",
    "unwrap",
    "expect",
    "ok",
    "err",
    "is_some",
    "is_none",
    "is_ok",
    "is_err",
    "min",
    "max",
    "clamp",
    "add",
    "sub",
    "mul",
    "div",
    "rem",
    "starts_with",
    "ends_with",
    "find",
    "position",
    "any",
    "all",
    "enumerate",
    "zip",
    "chain",
    "take",
    "skip",
    "rev",
    "copied",
    "cloned",
    "flatten",
    "flat_map",
    "filter_map",
    "retain",
    "swap",
    "split_off",
    "drain",
];

/// Extract import/call observations from one file. Rust only for now:
/// the harness's own workspaces are Rust-first, and a wrong edge is
/// worse than a missing one. Other languages keep the symbol map.
fn extract_references(
    file_path: &Path,
    content: &str,
    symbols: &[SymbolEntry],
) -> (Vec<ImportRef>, Vec<CallRef>) {
    if file_path.extension().and_then(|s| s.to_str()) != Some("rs") {
        return (Vec::new(), Vec::new());
    }
    let mut imports = Vec::new();
    let mut calls = Vec::new();
    for (idx, raw_line) in content.lines().enumerate() {
        let line_num = idx + 1;
        let line = strip_line_noise(raw_line);
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if let Some(rest) = trimmed
            .strip_prefix("pub use ")
            .or_else(|| trimmed.strip_prefix("use "))
            .or_else(|| trimmed.strip_prefix("pub(crate) use "))
        {
            for path in expand_use_paths(rest.trim_end_matches(';').trim()) {
                let head = path.split("::").next().unwrap_or("");
                if matches!(head, "std" | "core" | "alloc" | "proc_macro") {
                    continue;
                }
                imports.push(ImportRef {
                    path,
                    line: line_num,
                });
            }
            continue;
        }
        for name in call_names_in_line(trimmed) {
            let caller = symbols
                .iter()
                .filter(|s| {
                    matches!(s.kind, SymbolKind::Function | SymbolKind::Method)
                        && s.block_range.0 <= line_num
                        && line_num <= s.block_range.1
                        && s.line != line_num
                })
                .min_by_key(|s| s.block_range.1 - s.block_range.0)
                .map(|s| s.name.clone());
            calls.push(CallRef {
                name,
                line: line_num,
                caller,
            });
        }
    }
    (imports, calls)
}

/// Remove `//` comments and string/char literal contents so call
/// scanning does not match prose. Crude by design: it only needs to
/// not invent edges.
fn strip_line_noise(line: &str) -> String {
    let mut out = String::with_capacity(line.len());
    let mut chars = line.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '/' if chars.peek() == Some(&'/') => break,
            '"' => {
                out.push('"');
                while let Some(inner) = chars.next() {
                    if inner == '\\' {
                        chars.next();
                    } else if inner == '"' {
                        break;
                    }
                }
                out.push('"');
            }
            _ => out.push(c),
        }
    }
    out
}

/// Expand `a::{b, c::{d, e}}` into full paths; `x as y` keeps `x`.
fn expand_use_paths(s: &str) -> Vec<String> {
    let s = s.trim();
    if let Some(open) = s.find("::{") {
        if s.ends_with('}') {
            let prefix = &s[..open];
            let inner = &s[open + 3..s.len() - 1];
            let mut out = Vec::new();
            for part in split_top_level_commas(inner) {
                for expanded in expand_use_paths(part.trim()) {
                    out.push(format!("{prefix}::{expanded}"));
                }
            }
            return out;
        }
    }
    let path = s.split(" as ").next().unwrap_or(s).trim();
    if path.is_empty() {
        Vec::new()
    } else {
        vec![path.to_string()]
    }
}

fn split_top_level_commas(s: &str) -> Vec<String> {
    let mut parts = Vec::new();
    let mut depth = 0i32;
    let mut current = String::new();
    for c in s.chars() {
        match c {
            '{' => depth += 1,
            '}' => depth -= 1,
            ',' if depth == 0 => {
                parts.push(std::mem::take(&mut current));
                continue;
            }
            _ => {}
        }
        current.push(c);
    }
    if !current.trim().is_empty() {
        parts.push(current);
    }
    parts
}

const CALL_KEYWORDS: &[&str] = &[
    "if", "for", "while", "match", "return", "sizeof", "fn", "let", "in", "move", "unsafe",
    "async", "await", "loop", "else", "where", "impl", "trait", "struct", "enum", "mod", "pub",
    "const", "static", "ref", "mut", "dyn", "type", "use", "crate", "self", "super", "Self",
    "true", "false", "break", "continue",
];

/// Call-shaped names in one line: `name(`, `.name(`, `path::name(`.
/// Definitions (`fn name(`), macros (`name!(`) and keywords excluded.
fn call_names_in_line(line: &str) -> Vec<String> {
    let bytes = line.as_bytes();
    let mut names = Vec::new();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i].is_ascii_alphabetic() || bytes[i] == b'_' {
            let start = i;
            while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            let name = &line[start..i];
            // Skip whitespace and turbofish before `(`.
            let mut j = i;
            while j < bytes.len() && bytes[j] == b' ' {
                j += 1;
            }
            if j < bytes.len() && bytes[j] == b'(' && !CALL_KEYWORDS.contains(&name) {
                // `fn name(` is a definition, not a call.
                let before = line[..start].trim_end();
                // `.name(` with a std-generic name is a std
                // method call, not the workspace symbol
                // (ADR-100); never invent that exact edge.
                let generic_method = before.ends_with('.') && GENERIC_METHOD_NAMES.contains(&name);
                if !before.ends_with("fn") && !generic_method {
                    names.push(name.to_string());
                }
            }
        } else {
            i += 1;
        }
    }
    names
}

// ----------------------------------------------------------------------
// rust-analyzer resolved edges (ADR-082)
//
// rust-analyzer is an official Rust component and type-resolves
// references; text matching cannot. When the binary is present and
// actually works (a rustup shim without the component errors — probe,
// never assume), `rust-analyzer scip` exports a SCIP index whose
// occurrences pair every reference with its exact definition. We parse
// the protobuf wire format minimally (zero dependencies) and keep
// only workspace-internal edges. Any failure — absent, shim, timeout,
// malformed index — falls back to text edges; the caller logs why.

/// Resolve the rust-analyzer binary the way a gate child
/// would, refusing a relative PATH hit (ADR-220): a bare
/// name spawn resolves a relative PATH entry (`.`, an empty
/// entry, `bin`) against the process working directory, so
/// a checkout planting `./rust-analyzer` executed it on a
/// graph probe whenever the operator's PATH carried such an
/// entry. Only an absolute resolved path is ever spawned.
fn rust_analyzer_binary() -> Option<PathBuf> {
    va_core::trusted_tool_on_child_path("rust-analyzer")
}

/// Probe one resolved binary: it exists AND runs (rustup
/// shims fail this), inside a deadline with bounded capture
/// (ADR-220: the old bare `.output()` let a wedged or
/// spewing namesake hang the caller forever or print the
/// host out of memory, before any SCIP timeout applied).
fn probe_rust_analyzer_at(binary: &Path, timeout: std::time::Duration) -> bool {
    let mut command = std::process::Command::new(binary);
    // ADR-087: tool probes inherit the allowlist env only.
    va_core::scrub_env(&mut command);
    command.arg("--version");
    va_core::run_bounded(&mut command, timeout, 64 * 1024)
        .map(|out| {
            !out.timed_out
                && out.status.map(|status| status.success()).unwrap_or(false)
                && String::from_utf8_lossy(&out.stdout).contains("rust-analyzer")
        })
        .unwrap_or(false)
}

/// Probe: binary exists AND runs (rustup shims fail this).
pub fn probe_rust_analyzer() -> bool {
    rust_analyzer_binary()
        .map(|binary| probe_rust_analyzer_at(&binary, std::time::Duration::from_secs(10)))
        .unwrap_or(false)
}

/// Create the SCIP scratch directory exclusively (ADR-220).
/// The old predictable `temp_dir()/va-graph-scip-<pid>-<fp>`
/// path was `create_dir_all`ed, so a pre-seeded symlink at
/// that name redirected the index write into the directory
/// it named and the cleanup `remove_dir_all` then emptied
/// that directory. `create_dir` fails on any existing path
/// (symlink included), so a seeded name is skipped for the
/// next suffix and only a directory this call created is
/// ever written to or removed.
fn create_scip_scratch(base: &Path, fingerprint: u64) -> Option<PathBuf> {
    for attempt in 0..100u32 {
        let name = if attempt == 0 {
            format!("va-graph-scip-{}-{fingerprint}", std::process::id())
        } else {
            format!(
                "va-graph-scip-{}-{fingerprint}-{attempt}",
                std::process::id()
            )
        };
        let candidate = base.join(name);
        match std::fs::create_dir(&candidate) {
            Ok(()) => return Some(candidate),
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(_) => return None,
        }
    }
    None
}

/// Environment variable bounding the rust-analyzer SCIP
/// attempt (ADR-207): `0` disables it.
pub const RUST_ANALYZER_TIMEOUT_ENV: &str = "VIBE_RUST_ANALYZER_TIMEOUT_MS";

/// Largest accepted rust-analyzer timeout. A larger value
/// would let one graph attempt eat a whole run deadline.
pub const RUST_ANALYZER_TIMEOUT_MAX_MS: u64 = 600_000;

/// Resolve the rust-analyzer timeout (ADR-207): absent or
/// blank means `default_ms`; `0` disables; a malformed,
/// signed, non-UTF8, or over-cap value is an error naming
/// the variable. Callers fail closed on the error (no
/// rust-analyzer spawn, text edges, reason stated) instead
/// of silently using the default, which ran the tool an
/// operator who typed a malformed disable meant to stop.
pub fn resolve_rust_analyzer_timeout_ms(
    value: Option<&std::ffi::OsStr>,
    default_ms: u64,
) -> Result<u64, String> {
    let Some(value) = value else {
        return Ok(default_ms);
    };
    let Some(text) = value.to_str() else {
        return Err(format!(
            "{RUST_ANALYZER_TIMEOUT_ENV} is set to a non-UTF8 value; unset it or set 0..={RUST_ANALYZER_TIMEOUT_MAX_MS}"
        ));
    };
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Ok(default_ms);
    }
    let parsed: u64 = if trimmed.bytes().all(|b| b.is_ascii_digit()) {
        trimmed.parse().map_err(|_| {
            format!(
                "{RUST_ANALYZER_TIMEOUT_ENV} value `{}` is too large; set 0..={RUST_ANALYZER_TIMEOUT_MAX_MS}",
                va_core::runtime::bounded_value_echo(trimmed)
            )
        })?
    } else {
        return Err(format!(
            "{RUST_ANALYZER_TIMEOUT_ENV} value `{}` is not a millisecond count; set 0..={RUST_ANALYZER_TIMEOUT_MAX_MS} (0 disables)",
            va_core::runtime::bounded_value_echo(trimmed)
        ));
    };
    if parsed > RUST_ANALYZER_TIMEOUT_MAX_MS {
        return Err(format!(
            "{RUST_ANALYZER_TIMEOUT_ENV} value {parsed} exceeds the {RUST_ANALYZER_TIMEOUT_MAX_MS} ms cap; set 0..={RUST_ANALYZER_TIMEOUT_MAX_MS}"
        ));
    }
    Ok(parsed)
}

/// Time-boxed SCIP export + parse. `Err(reason)` is the fallback note.
pub fn rust_analyzer_edges(
    root: &Path,
    map: &RepoMap,
    timeout: std::time::Duration,
) -> Result<Vec<RepoEdge>, String> {
    let Some(binary) = rust_analyzer_binary() else {
        return Err("rust-analyzer not available".to_string());
    };
    if !probe_rust_analyzer_at(&binary, std::time::Duration::from_secs(10)) {
        return Err("rust-analyzer not available".to_string());
    }
    // ADR-220: exclusively created scratch (a seeded symlink
    // at the predictable name is skipped, never followed or
    // emptied), and the child runs with the scratch as cwd
    // so an older build that ignores --output writes
    // ./index.scip there, not into the workspace (where a
    // seeded index.scip symlink would redirect the write)
    // or the operator's launch directory.
    let Some(scratch) = create_scip_scratch(&std::env::temp_dir(), map.fingerprint()) else {
        return Err("rust-analyzer scip scratch directory unavailable".to_string());
    };
    let index_path = scratch.join("index.scip");
    let mut command = std::process::Command::new(&binary);
    va_core::scrub_env(&mut command);
    command
        .arg("scip")
        .arg(root)
        .arg("--output")
        .arg(&index_path)
        .current_dir(&scratch);
    // ADR-220: run_bounded kills the whole process group at
    // the deadline (cargo/build-script grandchildren of a
    // wedged export kept running under the old direct-child
    // kill) and caps capture (the old null stdio hid why an
    // export failed; a bounded stderr tail now rides the
    // no-index error).
    let output = va_core::run_bounded(&mut command, timeout, 64 * 1024)
        .map_err(|e| format!("rust-analyzer spawn failed: {e}"));
    let output = match output {
        Ok(output) => output,
        Err(error) => {
            let _ = std::fs::remove_dir_all(&scratch);
            return Err(error);
        }
    };
    if output.timed_out {
        let _ = std::fs::remove_dir_all(&scratch);
        return Err(format!(
            "rust-analyzer scip timed out after {}s",
            timeout.as_secs()
        ));
    }
    let status = output
        .status
        .map(|status| status.to_string())
        .unwrap_or_else(|| "unknown".to_string());
    // ADR-214: a seeded index.scip symlink/FIFO/huge file is
    // not an index; bounded regular-file reads only. The
    // scratch cwd makes the --output path and the older
    // ./index.scip fallback the same file.
    let bytes = va_core::router::read_bounded_bytes(&index_path, 64 * 1024 * 1024).map_err(|e| {
        let stderr = String::from_utf8_lossy(&output.stderr);
        let tail: String = stderr
            .trim()
            .chars()
            .rev()
            .take(300)
            .collect::<String>()
            .chars()
            .rev()
            .collect();
        if tail.is_empty() {
            format!("rust-analyzer scip produced no index (status {status}): {e}")
        } else {
            format!("rust-analyzer scip produced no index (status {status}): {e}; stderr: {tail}")
        }
    });
    let _ = std::fs::remove_dir_all(&scratch);
    parse_scip_edges(&bytes?, map)
}

/// Minimal SCIP (protobuf) reader. Index: documents=2.
/// Document: relative_path=1, occurrences=2.
/// Occurrence: range=1 (packed int32), symbol=2, symbol_roles=3
/// (bit 0x1 = definition). Symbol strings end in a descriptor like
/// `name().` (function) or `Name#` (type); the display name is the
/// last descriptor without its suffix punctuation.
fn parse_scip_edges(bytes: &[u8], map: &RepoMap) -> Result<Vec<RepoEdge>, String> {
    #[derive(Default)]
    struct Occurrence {
        line: u32,
        symbol: String,
        is_definition: bool,
    }
    let mut documents: Vec<(String, Vec<Occurrence>)> = Vec::new();
    for (field, value) in proto_fields(bytes)? {
        if field != 2 {
            continue;
        }
        let doc_bytes = value.ok_or("scip document not length-delimited")?;
        let mut path = String::new();
        let mut occurrences = Vec::new();
        for (dfield, dvalue) in proto_fields(doc_bytes)? {
            match dfield {
                1 => {
                    path = String::from_utf8_lossy(dvalue.ok_or("scip path not length-delimited")?)
                        .to_string()
                }
                2 => {
                    let occ_bytes = dvalue.ok_or("scip occurrence not length-delimited")?;
                    let mut occ = Occurrence::default();
                    for (ofield, ovalue) in proto_fields(occ_bytes)? {
                        match ofield {
                            1 => {
                                if let Some(packed) = ovalue {
                                    let mut pos = 0;
                                    if let Some(first) = proto_varint(packed, &mut pos) {
                                        // Saturating: a wrapped line
                                        // could land on a real block;
                                        // u32::MAX matches nothing.
                                        occ.line = u32::try_from(first).unwrap_or(u32::MAX);
                                    }
                                }
                            }
                            2 => {
                                occ.symbol = String::from_utf8_lossy(
                                    ovalue.ok_or("scip symbol not length-delimited")?,
                                )
                                .to_string()
                            }
                            3 => {
                                // varint field: value rides in the
                                // length slot as raw bytes by our
                                // reader's convention below.
                                if let Some(raw) = ovalue {
                                    let mut pos = 0;
                                    let roles = proto_varint(raw, &mut pos).unwrap_or(0);
                                    occ.is_definition = roles & 0x1 != 0;
                                }
                            }
                            _ => {}
                        }
                    }
                    if !occ.symbol.is_empty() {
                        occurrences.push(occ);
                    }
                }
                _ => {}
            }
        }
        if !path.is_empty() {
            documents.push((path, occurrences));
        }
    }
    if documents.is_empty() {
        return Err("scip index held no documents".to_string());
    }

    // Definition site per symbol string.
    let mut definitions: BTreeMap<&str, &str> = BTreeMap::new();
    for (path, occurrences) in &documents {
        for occ in occurrences {
            if occ.is_definition {
                definitions.insert(occ.symbol.as_str(), path.as_str());
            }
        }
    }

    let mut edges = Vec::new();
    let mut seen: HashSet<(String, String, String)> = HashSet::new();
    for (path, occurrences) in &documents {
        let from_file = PathBuf::from(path);
        if !map.files.contains_key(&from_file) {
            continue;
        }
        for occ in occurrences {
            if occ.is_definition {
                continue;
            }
            let Some(def_path) = definitions.get(occ.symbol.as_str()) else {
                continue; // external symbol: no workspace edge
            };
            let to_file = PathBuf::from(def_path);
            if to_file == from_file || !map.files.contains_key(&to_file) {
                continue;
            }
            let Some(name) = scip_symbol_name(&occ.symbol) else {
                continue;
            };
            let caller = map.files.get(&from_file).and_then(|entry| {
                entry
                    .symbols
                    .iter()
                    .filter(|s| {
                        matches!(s.kind, SymbolKind::Function | SymbolKind::Method)
                            && s.block_range.0 <= (occ.line as usize + 1)
                            && (occ.line as usize + 1) <= s.block_range.1
                    })
                    .min_by_key(|s| s.block_range.1 - s.block_range.0)
                    .map(|s| s.name.clone())
            });
            let key = (
                path.clone(),
                caller.clone().unwrap_or_default(),
                name.clone(),
            );
            if seen.insert(key) {
                edges.push(RepoEdge {
                    from_file: from_file.clone(),
                    from_symbol: caller,
                    to_file: Some(to_file),
                    to_symbol: name,
                    kind: EdgeKind::Call,
                    confidence: EdgeConfidence::Resolved,
                    candidates: 1,
                });
            }
        }
    }
    Ok(edges)
}

fn scip_symbol_name(symbol: &str) -> Option<String> {
    // `rust-analyzer cargo crate 0.1.0 module/name().` — descriptors
    // are slash-separated; locals look like `local 12`.
    if symbol.starts_with("local ") {
        return None;
    }
    let last = symbol.rsplit('/').next()?.trim();
    let name: String = last
        .chars()
        .take_while(|c| c.is_alphanumeric() || *c == '_')
        .collect();
    if name.is_empty() {
        None
    } else {
        Some(name)
    }
}

/// Protobuf wire reader: yields (field_number, value) where value is
/// `Some(bytes)` for length-delimited fields and for varint fields
/// the raw varint bytes (callers decode with `proto_varint`).
/// Fixed32/64 fields yield `None`. Malformed input is an error,
/// never a panic — the index is external data.
type ProtoField<'a> = (u32, Option<&'a [u8]>);

fn proto_fields(bytes: &[u8]) -> Result<Vec<ProtoField<'_>>, String> {
    let mut fields = Vec::new();
    let mut pos = 0usize;
    while pos < bytes.len() {
        let tag = proto_varint(bytes, &mut pos).ok_or("scip: truncated tag")?;
        // Checked: a crafted tag whose field number wraps u32
        // could masquerade as a known field (1/2/3) and inject a
        // document or occurrence the index never declared.
        let field = u32::try_from(tag >> 3).map_err(|_| "scip: field number overflow")?;
        match tag & 0x7 {
            0 => {
                let start = pos;
                proto_varint(bytes, &mut pos).ok_or("scip: truncated varint")?;
                fields.push((field, Some(&bytes[start..pos])));
            }
            2 => {
                // Checked: on a 32-bit build a wrapped length
                // passed the past-end check with a short slice.
                let len =
                    usize::try_from(proto_varint(bytes, &mut pos).ok_or("scip: truncated length")?)
                        .map_err(|_| "scip: length overflow")?;
                let end = pos.checked_add(len).ok_or("scip: length overflow")?;
                if end > bytes.len() {
                    return Err("scip: length past end".to_string());
                }
                fields.push((field, Some(&bytes[pos..end])));
                pos = end;
            }
            5 => {
                pos = pos.checked_add(4).ok_or("scip: truncated fixed32")?;
                if pos > bytes.len() {
                    return Err("scip: fixed32 past end".to_string());
                }
                fields.push((field, None));
            }
            1 => {
                pos = pos.checked_add(8).ok_or("scip: truncated fixed64")?;
                if pos > bytes.len() {
                    return Err("scip: fixed64 past end".to_string());
                }
                fields.push((field, None));
            }
            other => return Err(format!("scip: unknown wire type {other}")),
        }
    }
    Ok(fields)
}

fn proto_varint(bytes: &[u8], pos: &mut usize) -> Option<u64> {
    let mut value: u64 = 0;
    let mut shift = 0;
    loop {
        let byte = *bytes.get(*pos)?;
        *pos += 1;
        value |= u64::from(byte & 0x7f) << shift;
        if byte & 0x80 == 0 {
            return Some(value);
        }
        shift += 7;
        if shift >= 64 {
            return None;
        }
    }
}

/// Cache file for resolved edges, keyed by workspace fingerprint.
/// A patch changes the fingerprint, so stale resolved edges are
/// never served (ADR-079 refresh + fingerprint = invalidation).
pub fn graph_cache_path(root: &Path) -> PathBuf {
    root.join(".ai").join("agent_runs").join("graph-cache.json")
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GraphCache {
    pub fingerprint: u64,
    pub edges: Vec<RepoEdge>,
}

/// ADR-389: whether one cached edge is a shape the SCIP
/// producer (`parse_scip_edges`) could have written against
/// this scan. The fingerprint is not a signature: `graph
/// --json` prints it, so a stranger checkout can plant a
/// cache that matches it. Coherence is the boundary a
/// planted cache cannot cross without also matching the
/// scan it claims to resolve.
fn cached_edge_is_coherent(edge: &RepoEdge, map: &RepoMap) -> bool {
    if edge.kind != EdgeKind::Call
        || edge.confidence != EdgeConfidence::Resolved
        || edge.candidates != 1
    {
        return false;
    }
    let Some(to_file) = &edge.to_file else {
        return false;
    };
    if to_file == &edge.from_file {
        return false;
    }
    let Some(from_entry) = map.files.get(&edge.from_file) else {
        return false;
    };
    let Some(to_entry) = map.files.get(to_file) else {
        return false;
    };
    if let Some(caller) = &edge.from_symbol {
        let caller_is_function = from_entry.symbols.iter().any(|symbol| {
            symbol.name == *caller
                && matches!(symbol.kind, SymbolKind::Function | SymbolKind::Method)
        });
        if !caller_is_function {
            return false;
        }
    }
    to_entry
        .symbols
        .iter()
        .any(|symbol| symbol.name == edge.to_symbol)
}

pub fn load_graph_cache(root: &Path, fingerprint: u64, map: &RepoMap) -> Option<Vec<RepoEdge>> {
    // ADR-184/211: the cache lives in the workspace, so a
    // hostile repo can plant a huge or symlinked one (or a
    // symlinked registry holding it); the shared bounded
    // registry reader refuses all three, and the edge count
    // it may hand back is capped below.
    let path = graph_cache_path(root);
    let text =
        crate::agent_runs::read_registry_file(root, &path, 16 * 1024 * 1024, "graph cache").ok()?;
    let cache: GraphCache = serde_json::from_str(&text).ok()?;
    // ADR-256: an ambiguous cache is a miss, never served edges.
    if crate::envelope::has_duplicate_keys(&text) {
        return None;
    }
    if cache.fingerprint != fingerprint || cache.edges.len() > 200_000 {
        return None;
    }
    // ADR-389: every edge must cohere with the scan, and
    // the producer deduplication key (source file, caller,
    // target name) must be unique. One incoherent edge
    // poisons the whole cache: the caller falls back to a
    // fresh rust-analyzer attempt or text edges, never a
    // partial serve.
    let mut seen: HashSet<(&PathBuf, &Option<String>, &str)> = HashSet::new();
    for edge in &cache.edges {
        if !cached_edge_is_coherent(edge, map) {
            return None;
        }
        let key = (&edge.from_file, &edge.from_symbol, edge.to_symbol.as_str());
        if !seen.insert(key) {
            return None;
        }
    }
    Some(cache.edges)
}

pub fn store_graph_cache(root: &Path, fingerprint: u64, edges: &[RepoEdge]) {
    // ADR-211: never write through a symlinked registry or
    // cache file (the old plain write truncated the symlink
    // target outside the workspace). Best-effort as before.
    if crate::agent_runs::refuse_symlinked_registry_dirs(root, None).is_err() {
        return;
    }
    let path = graph_cache_path(root);
    if let Some(parent) = path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    if crate::agent_runs::refuse_symlinked_registry_dirs(root, None).is_err() {
        return;
    }
    match std::fs::symlink_metadata(&path) {
        Ok(meta) if meta.file_type().is_symlink() || !meta.is_file() => return,
        _ => {}
    }
    let cache = GraphCache {
        fingerprint,
        edges: edges.to_vec(),
    };
    if let Ok(text) = serde_json::to_string(&cache) {
        if text.len() as u64 <= 16 * 1024 * 1024 {
            let _ = va_core::runtime::AtomicStateSync::write_atomic(&path, text.as_bytes());
        }
    }
}

#[cfg(test)]
mod edge_tests {
    use super::*;

    /// ADR-220: a seeded symlink (or file) at the predictable
    /// scratch name is skipped, never followed: the created
    /// directory is a fresh real directory and the symlink
    /// target keeps its contents.
    #[cfg(unix)]
    #[test]
    fn scip_scratch_skips_seeded_symlink_and_file() {
        let base = std::env::temp_dir().join(format!("va-scip-scratch-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(&base).unwrap();
        let victim = base.join("victim");
        std::fs::create_dir_all(&victim).unwrap();
        std::fs::write(victim.join("keep.txt"), "keep\n").unwrap();
        let fingerprint = 4242u64;
        let seeded = base.join(format!(
            "va-graph-scip-{}-{fingerprint}",
            std::process::id()
        ));
        std::os::unix::fs::symlink(&victim, &seeded).unwrap();
        let scratch = create_scip_scratch(&base, fingerprint).expect("scratch created");
        assert_ne!(scratch, seeded);
        assert!(scratch.is_dir());
        assert!(!scratch.is_symlink());
        // Cleanup of the created scratch must not empty the victim.
        std::fs::remove_dir_all(&scratch).unwrap();
        assert_eq!(
            std::fs::read_to_string(victim.join("keep.txt")).unwrap(),
            "keep\n"
        );
        let _ = std::fs::remove_dir_all(&base);
    }

    /// ADR-220: the probe is deadline- and capture-bounded: a
    /// namesake that hangs fails fast instead of hanging the
    /// caller, and one that spews past the cap before naming
    /// itself is not accepted on truncated output.
    #[cfg(unix)]
    #[test]
    fn rust_analyzer_probe_is_bounded() {
        use std::os::unix::fs::PermissionsExt;
        let base = std::env::temp_dir().join(format!("va-ra-probe-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(&base).unwrap();
        let write_tool = |name: &str, body: &str| {
            let path = base.join(name);
            std::fs::write(&path, body).unwrap();
            std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).unwrap();
            path
        };
        let good = write_tool("good", "#!/bin/sh\necho 'rust-analyzer 0.0.0'\n");
        // Generous deadline: the bound under test is the hang
        // case below; a 5 s good-probe deadline flaked on the
        // loaded linux-arm64 CI runner.
        assert!(probe_rust_analyzer_at(
            &good,
            std::time::Duration::from_secs(30)
        ));
        let hang = write_tool("hang", "#!/bin/sh\nsleep 30\n");
        let started = std::time::Instant::now();
        assert!(!probe_rust_analyzer_at(
            &hang,
            std::time::Duration::from_millis(300)
        ));
        assert!(
            started.elapsed() < std::time::Duration::from_secs(10),
            "probe returned inside its deadline"
        );
        let spew = write_tool(
            "spew",
            "#!/bin/sh\ndd if=/dev/zero bs=1024 count=256 2>/dev/null | tr '\\0' 'x'\necho rust-analyzer\n",
        );
        assert!(!probe_rust_analyzer_at(
            &spew,
            std::time::Duration::from_secs(30)
        ));
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn rust_analyzer_timeout_malformed_refuses_never_defaults() {
        use std::ffi::OsStr;
        assert_eq!(
            resolve_rust_analyzer_timeout_ms(None, 15_000).unwrap(),
            15_000
        );
        assert_eq!(
            resolve_rust_analyzer_timeout_ms(Some(OsStr::new(" ")), 15_000).unwrap(),
            15_000
        );
        assert_eq!(
            resolve_rust_analyzer_timeout_ms(Some(OsStr::new("0")), 15_000).unwrap(),
            0
        );
        assert_eq!(
            resolve_rust_analyzer_timeout_ms(Some(OsStr::new(" 2000 ")), 15_000).unwrap(),
            2_000
        );
        for bad in [
            "0ms",
            "-1",
            "+5",
            "1.5",
            "600001",
            "99999999999999999999999",
        ] {
            let err = resolve_rust_analyzer_timeout_ms(Some(OsStr::new(bad)), 15_000).unwrap_err();
            assert!(
                err.contains("VIBE_RUST_ANALYZER_TIMEOUT_MS"),
                "{bad}: {err}"
            );
        }
        #[cfg(unix)]
        {
            use std::os::unix::ffi::OsStrExt;
            let err = resolve_rust_analyzer_timeout_ms(Some(OsStr::from_bytes(&[0xff])), 15_000)
                .unwrap_err();
            assert!(err.contains("non-UTF8"), "{err}");
        }
    }

    fn fixture_map() -> RepoMap {
        let mut map = RepoMap::new(Path::new("/ws"));
        map.add_file(
            Path::new("src/lib.rs"),
            "pub mod alpha;\npub mod beta;\npub fn run() {\n    alpha::parse();\n    unique_helper();\n}\npub fn unique_helper() {}\n",
        );
        map.add_file(
            Path::new("src/alpha.rs"),
            "use crate::beta::Widget;\npub fn parse() {\n    let w = Widget::new();\n    shared();\n}\npub fn shared() {}\n",
        );
        map.add_file(
            Path::new("src/beta.rs"),
            "pub struct Widget;\nimpl Widget {\n    pub fn new() -> Self { Widget }\n}\npub fn shared() {}\n",
        );
        map
    }

    fn orient_request(query: &str, budget_bytes: usize) -> OrientRequest {
        OrientRequest {
            query: query.to_string(),
            budget_bytes,
            ..OrientRequest::default()
        }
    }

    #[test]
    fn orient_expansion_is_budgeted_receipted_and_monotonic() {
        // ADR-422: step 0 plus expansions reveal the ranked
        // map in chunks; cumulative spend never passes the
        // stated total budget, each receipt adds up, no entry
        // repeats, and the walk ends at cut_slice with every
        // entry revealed exactly once.
        let map = fixture_map();
        let mut request = orient_request("parse shared Widget run", 20_000);
        request.step_bytes = Some(700);
        let first = map.orient(&request).unwrap();
        let again = map.orient(&request).unwrap();
        assert_eq!(first, again, "same input must give the same document");
        assert_eq!(first.receipt.step, 0);
        assert!(first.receipt.cumulative_bytes <= 20_000);
        assert_eq!(
            first.receipt.cumulative_bytes,
            first.receipt.bytes_spent_this_step
        );
        assert_eq!(
            first.receipt.remaining_bytes,
            20_000 - first.receipt.cumulative_bytes
        );
        assert!(
            first.receipt.bytes_spent_this_step <= 700 || first.entries.len() == 1,
            "chunk bound holds except a single first entry: {:?}",
            first.receipt
        );
        assert_eq!(first.next_action, "expand", "{first:?}");

        let mut seen: Vec<String> = Vec::new();
        let mut spent = 0usize;
        let mut doc = first;
        for step in 0..20 {
            assert_eq!(doc.receipt.step, step);
            assert_eq!(
                doc.receipt.cumulative_bytes,
                spent + doc.receipt.bytes_spent_this_step,
                "receipt cumulative must add up at step {step}"
            );
            assert!(doc.receipt.cumulative_bytes <= 20_000);
            for id in &doc.revealed_ids {
                assert!(!seen.contains(id), "entry revealed twice: {id}");
                seen.push(id.clone());
            }
            assert_eq!(doc.seen_ids, seen, "seen_ids is cumulative verbatim");
            spent = doc.receipt.cumulative_bytes;
            if doc.next_action != "expand" {
                break;
            }
            let mut next = orient_request("parse shared Widget run", 20_000);
            next.step_bytes = Some(700);
            next.step = step + 1;
            next.spent_bytes = spent;
            next.seen_ids = seen.clone();
            doc = map.orient(&next).unwrap();
        }
        assert_eq!(doc.next_action, "cut_slice", "{doc:?}");
        assert_eq!(doc.remaining_entries, 0);
        assert_eq!(seen.len(), doc.total_entries);
    }

    #[test]
    fn orient_ambiguous_edges_labelled_and_never_rank() {
        // ADR-422: `shared` has two definitions, so the call
        // to it is ambiguous: labelled separately with no
        // claimed target, absent from exact_edges, and
        // contributing no degree to either definition.
        let map = fixture_map();
        let doc = map.orient(&orient_request("shared", 20_000)).unwrap();
        let ambiguous: Vec<&OrientEdge> = doc
            .ambiguous_edges
            .iter()
            .filter(|edge| edge.to_symbol == "shared")
            .collect();
        assert!(!ambiguous.is_empty(), "{doc:?}");
        for edge in ambiguous {
            assert_eq!(edge.confidence, "ambiguous");
            assert_eq!(edge.to_file, None);
            assert_eq!(edge.candidates, 2);
        }
        assert!(
            doc.exact_edges
                .iter()
                .all(|edge| edge.confidence != "ambiguous"),
            "ambiguous edges never ride as exact: {:?}",
            doc.exact_edges
        );
        for entry in doc.entries.iter().filter(|entry| entry.symbol == "shared") {
            assert_eq!(
                entry.degree, 0,
                "ambiguous inbound must not rank {} in {}",
                entry.symbol, entry.file
            );
        }
    }

    #[test]
    fn orient_invalid_budget_and_arguments_refuse_by_name() {
        let map = fixture_map();
        let cases: Vec<(OrientRequest, &str)> = vec![
            (orient_request("parse", 0), "budget_bytes"),
            (orient_request("parse", 255), "budget_bytes"),
            (orient_request("parse", 1_048_577), "budget_bytes"),
            (orient_request("  ", 4_000), "query"),
            (
                OrientRequest {
                    step_bytes: Some(255),
                    ..orient_request("parse", 4_000)
                },
                "step_bytes",
            ),
            (
                OrientRequest {
                    step_bytes: Some(8_000),
                    ..orient_request("parse", 4_000)
                },
                "step_bytes",
            ),
            (
                OrientRequest {
                    spent_bytes: 10,
                    ..orient_request("parse", 4_000)
                },
                "step",
            ),
            (
                OrientRequest {
                    step: 1,
                    ..orient_request("parse", 4_000)
                },
                "seen_ids",
            ),
            (
                OrientRequest {
                    step: 1,
                    spent_bytes: 4_001,
                    seen_ids: vec!["x".to_string()],
                    ..orient_request("parse", 4_000)
                },
                "spent_bytes",
            ),
            (
                OrientRequest {
                    step: 1,
                    spent_bytes: 10,
                    seen_ids: vec!["no/such.rs#nope@1:ABCD".to_string()],
                    ..orient_request("parse", 4_000)
                },
                "seen_ids",
            ),
            (
                OrientRequest {
                    seen_files: vec![PathBuf::from("src/nope.rs")],
                    ..orient_request("parse", 4_000)
                },
                "seen_files",
            ),
        ];
        for (request, named) in cases {
            let err = map.orient(&request).unwrap_err();
            assert!(err.contains(named), "refusal must name {named}: {err}");
        }
        // A duplicated seen id refuses instead of double-counting.
        let first = map.orient(&orient_request("parse", 20_000)).unwrap();
        let id = first.revealed_ids[0].clone();
        let err = map
            .orient(&OrientRequest {
                step: 1,
                spent_bytes: first.receipt.cumulative_bytes,
                seen_ids: vec![id.clone(), id],
                ..orient_request("parse", 20_000)
            })
            .unwrap_err();
        assert!(err.contains("twice"), "{err}");
    }

    #[test]
    fn orient_incoherent_spent_bytes_refuses_instead_of_revealing_past_budget() {
        // ADR-435: a stated spend below the seen entries'
        // own reveal cost is an incoherent receipt and
        // refuses by name, instead of expanding past the
        // stated total budget while the receipt certifies
        // cumulative spend inside it. The verbatim receipt
        // beside its seen_ids still expands.
        let map = fixture_map();
        let mut first_request = orient_request("parse shared Widget run", 20_000);
        first_request.step_bytes = Some(700);
        let first = map.orient(&first_request).unwrap();
        assert!(!first.seen_ids.is_empty(), "{first:?}");
        let seen_entry_floor: usize = first
            .entries
            .iter()
            .map(|entry| serde_json::to_string(entry).unwrap().len() + 1)
            .sum();
        assert!(first.receipt.cumulative_bytes >= seen_entry_floor);

        for spent_bytes in [1, seen_entry_floor - 1] {
            let err = map
                .orient(&OrientRequest {
                    step: 1,
                    spent_bytes,
                    seen_ids: first.seen_ids.clone(),
                    ..orient_request("parse shared Widget run", 20_000)
                })
                .unwrap_err();
            assert!(err.contains("spent_bytes"), "{err}");
            assert!(err.contains(&seen_entry_floor.to_string()), "{err}");
        }

        // The verbatim receipt survives the refusal and
        // expands inside the stated budget.
        let next = map
            .orient(&OrientRequest {
                step: 1,
                spent_bytes: first.receipt.cumulative_bytes,
                seen_ids: first.seen_ids.clone(),
                ..orient_request("parse shared Widget run", 20_000)
            })
            .unwrap();
        assert!(next.receipt.cumulative_bytes <= 20_000, "{next:?}");
        assert_eq!(
            next.receipt.cumulative_bytes,
            first.receipt.cumulative_bytes + next.receipt.bytes_spent_this_step
        );
    }

    #[test]
    fn orient_empty_repo_and_tiny_budget_are_honest() {
        let empty = RepoMap::new(Path::new("/ws"));
        let doc = empty.orient(&orient_request("anything", 4_000)).unwrap();
        assert_eq!(doc.status, "empty");
        assert!(doc.entries.is_empty());
        assert_eq!(doc.receipt.cumulative_bytes, 0);
        assert_eq!(doc.receipt.remaining_bytes, 4_000);
        assert_eq!(doc.next_action, "cut_slice");
        assert!(
            doc.next_action_detail.contains("nothing to orient"),
            "{}",
            doc.next_action_detail
        );

        // The minimum budget cannot hold the first ranked
        // entry plus its incident edges: nothing is revealed,
        // the budget is not exceeded, and the next action
        // states exhaustion instead of a silent empty map.
        let map = fixture_map();
        let doc = map.orient(&orient_request("parse", 256)).unwrap();
        assert!(doc.receipt.cumulative_bytes <= 256, "{doc:?}");
        assert_eq!(doc.next_action, "budget_exhausted", "{doc:?}");
        assert!(doc.remaining_entries > 0);
    }

    #[test]
    fn orient_matcher_fixture_corpus_precision_recall() {
        // ADR-423, wave 338, expanded ADR-439 wave 354:
        // fixture corpus of real-shaped tasks with known
        // correct files across Rust, TypeScript, Python, and
        // Go shapes, including the morphological variants
        // and short tokens (tax, api, jwt, sql, css) a cold
        // agent writes. Precision/recall are measured over
        // files revealed at step 0 inside a 4000-byte budget.
        // The original six tasks measured precision 9/36
        // before the ADR-423 matcher and 9/10 after; the
        // expanded twenty measured 22/52 and recall 22/26
        // before the ADR-439 stem. Assertions pin the after
        // numbers exactly, so a matcher regression fails
        // here instead of drifting silently.
        let files: &[(&str, &str)] = &[
            ("src/router.rs", "pub fn route_request() { dispatch_model(); }\npub fn dispatch_model() { pick_endpoint(); }\npub fn pick_endpoint() {}\npub fn router_health() {}\n"),
            ("src/endpoint_pool.rs", "pub fn pick_endpoint() {}\npub fn pool_capacity() {}\npub fn endpoint_latency() {}\n"),
            ("src/parser.rs", "pub fn parse_tokens() { lex_input(); }\npub fn lex_input() {}\npub fn parser_errors() {}\n"),
            ("src/billing.rs", "pub fn charge_invoice() { apply_tax(); }\npub fn apply_tax() {}\npub fn invoice_total() {}\npub fn billing_cycle() {}\n"),
            ("src/auth.rs", "pub fn verify_token() { check_session(); }\npub fn check_session() {}\npub fn auth_login() {}\n"),
            ("src/cache.rs", "pub fn cache_lookup() { evict_stale(); }\npub fn evict_stale() {}\npub fn cache_store() {}\n"),
            ("src/queue.rs", "pub fn enqueue_job() { schedule_worker(); }\npub fn schedule_worker() {}\npub fn queue_depth() {}\n"),
            ("src/render.rs", "pub fn render_page() { paint_layout(); }\npub fn paint_layout() {}\npub fn render_widget() {}\n"),
            ("src/storage.rs", "pub fn store_record() { flush_disk(); }\npub fn flush_disk() {}\npub fn storage_quota() {}\n"),
            ("src/metrics.rs", "pub fn record_metric() { export_prometheus(); }\npub fn export_prometheus() {}\npub fn metrics_snapshot() {}\n"),
            ("src/search.rs", "pub fn search_index() { rank_results(); }\npub fn rank_results() {}\npub fn search_query() {}\n"),
            ("src/notify.rs", "pub fn send_notification() { deliver_email(); }\npub fn deliver_email() {}\npub fn notify_user() {}\n"),
            ("src/config.rs", "pub fn load_config() { parse_settings(); }\npub fn parse_settings() {}\npub fn config_path() {}\n"),
            ("src/worker.rs", "pub fn worker_loop() { process_job(); }\npub fn process_job() {}\npub fn worker_status() {}\n"),
            ("src/model.rs", "pub fn model_weights() {}\npub fn load_model() {}\npub fn model_config() {}\n"),
            ("src/session.rs", "pub fn session_create() {}\npub fn session_expire() {}\npub fn session_token() {}\n"),
            ("web/src/components/UserProfile.tsx", "export function UserProfileCard() { formatDisplayName(); }\nexport function formatDisplayName() {}\nexport class ProfileStore {}\n"),
            ("web/src/api/client.ts", "export async function fetchUsers() { retryRequest(); }\nexport function retryRequest() {}\nexport interface ApiError {}\n"),
            ("services/payments.py", "def process_payment():\n    refund_charge()\ndef refund_charge():\n    pass\nclass PaymentGateway:\n    pass\n"),
            ("services/tax_engine.py", "def calculate_tax():\n    tax_rate_for_region()\ndef tax_rate_for_region():\n    pass\n"),
            ("cmd/server/main.go", "func StartServer() { handleHealthCheck() }\nfunc handleHealthCheck() {}\n"),
            ("internal/auth/jwt.go", "func VerifyJWT() { issueToken() }\nfunc issueToken() {}\n"),
            ("src/sql_queries.rs", "pub fn build_sql_query() { escape_sql_literal(); }\npub fn escape_sql_literal() {}\n"),
            ("src/css_theme.rs", "pub fn css_variables() { theme_tokens(); }\npub fn theme_tokens() {}\n"),
        ];
        let mut map = RepoMap::new(Path::new("/ws"));
        for (path, content) in files {
            map.add_file(Path::new(path), content);
        }
        let tasks: &[(&str, &[&str])] = &[
            (
                "how does routing dispatch to a model endpoint",
                &["src/router.rs", "src/endpoint_pool.rs"],
            ),
            ("fix invoice tax total in billing", &["src/billing.rs"]),
            (
                "where is the session token verified for auth login",
                &["src/auth.rs", "src/session.rs"],
            ),
            ("cache eviction of stale entries", &["src/cache.rs"]),
            (
                "queue worker scheduling depth",
                &["src/queue.rs", "src/worker.rs"],
            ),
            ("how does search ranking work", &["src/search.rs"]),
            (
                "routing requests to endpoints",
                &["src/router.rs", "src/endpoint_pool.rs"],
            ),
            ("invoices and taxes", &["src/billing.rs"]),
            (
                "verifying session tokens",
                &["src/auth.rs", "src/session.rs"],
            ),
            ("evicting stale cache entries", &["src/cache.rs"]),
            ("scheduling queued jobs", &["src/queue.rs", "src/worker.rs"]),
            ("ranking search results", &["src/search.rs"]),
            (
                "user profile display name formatting",
                &["web/src/components/UserProfile.tsx"],
            ),
            (
                "fetching users from the api with retries",
                &["web/src/api/client.ts"],
            ),
            (
                "processing payments and refunding charges",
                &["services/payments.py"],
            ),
            ("tax rates by region", &["services/tax_engine.py"]),
            ("jwt verification", &["internal/auth/jwt.go"]),
            ("sql query escaping", &["src/sql_queries.rs"]),
            ("css theme variables", &["src/css_theme.rs"]),
            ("health check handler", &["cmd/server/main.go"]),
        ];
        let (mut tp, mut fp, mut fn_) = (0usize, 0usize, 0usize);
        for (query, correct) in tasks {
            let doc = map.orient(&orient_request(query, 4_000)).unwrap();
            assert_eq!(doc.match_confidence, "high", "{query}: {doc:?}");
            assert_eq!(doc.receipt.widened_from_step_bytes, None, "{query}");
            let hits = doc
                .files_revealed
                .iter()
                .filter(|file| correct.contains(&file.as_str()))
                .count();
            tp += hits;
            fp += doc.files_revealed.len() - hits;
            fn_ += correct.len() - hits;
        }
        // Measured after numbers, pinned exactly: precision
        // 26/45, recall 26/26 after the stem; the same
        // expanded corpus before the stem measured precision
        // 22/52 and recall 22/26, four tasks at confidence
        // `none`. ADR-543 (abbreviation match, filename-only
        // double weight, rare-token emphasis, strong-band
        // step floor, per-file step cap, file token
        // coverage) measures precision 23/26 and recall
        // 23/26 on this fixture: three correct files state
        // one common token and fall below the step floor,
        // revealing on expansion instead, while the
        // real-repo corpus precision rises 21/106 to 23/88
        // and recall 21/24 to 23/24 (see ADR-543). ADR-608
        // (strong-mention floor exemption, test/module
        // deferral) leaves this fixture unchanged at
        // precision 23/26 and recall 23/26.
        assert_eq!((tp, fp, fn_), (23, 3, 3));
    }

    #[test]
    fn orient_real_repo_corpus_losses_stay_fixed() {
        // ADR-489, wave 404: the losses the real-repo corpus
        // measured (19 tasks over Assembly, Router, Local,
        // and Radar snapshots at a 4000-byte step: precision
        // 11/83, recall 11/24 before). Generic short symbol
        // names mentioned by task words (`run`) filled the
        // chunk, test files crowded out source, shown edges
        // ate about half the budget, and many symbols of a
        // few wrong files spent it all. This fixture pins
        // each fix deterministically; the corpus numbers
        // themselves live in the ADR, not in this test.
        let mut map = RepoMap::new(Path::new("/ws"));
        map.add_file(
            Path::new("src/receipt.rs"),
            "pub fn render_receipt() {}\npub fn receipt_cost_label() {}\npub fn unknown_cost() {}\n",
        );
        for name in ["engine", "tournament", "desktop", "planner"] {
            map.add_file(
                Path::new(&format!("src/{name}.rs")),
                "pub fn run() {}\npub fn run_step() {}\npub fn run_loop() {}\n",
            );
        }
        map.add_file(
            Path::new("tests/receipt_test.rs"),
            "pub fn receipt_rendered_cost_unknown() {}\npub fn run() {}\n",
        );
        let doc = map
            .orient(&orient_request(
                "where are run receipts rendered with cost unknown",
                4_000,
            ))
            .unwrap();
        assert_eq!(
            doc.files_revealed.first().map(String::as_str),
            Some("src/receipt.rs"),
            "rare path token must lead: {:?}",
            doc.files_revealed
        );
        assert!(
            doc.exact_edges.len() + doc.ambiguous_edges.len()
                <= ORIENT_MAX_EDGES_PER_ENTRY * doc.entries.len(),
            "edge cap binds: {doc:?}"
        );
        // A query stating tests admits test files first-class.
        let doc = map
            .orient(&orient_request("receipt test rendered", 4_000))
            .unwrap();
        assert!(
            doc.files_revealed
                .contains(&"tests/receipt_test.rs".to_string()),
            "{:?}",
            doc.files_revealed
        );
        assert!(orient_is_test_file("crates/x/src/driver/tests.rs"));
        assert!(orient_is_test_file("tests/test_pipeline.py"));
        assert!(!orient_is_test_file("src/contest.rs"));
        assert!(!orient_mentioned_strong("run"));
        assert!(orient_mentioned_strong("receipt"));
        assert!(orient_mentioned_strong("run_step"));
    }

    #[test]
    fn orient_abbreviation_prefix_binds_and_near_prefixes_do_not() {
        // ADR-543, wave 458: abbreviation synonyms were the
        // real-repo corpus's only recall misses
        // (authentication for auth.rs, protocol for
        // proto.rs at recall 21/24). A guarded prefix match
        // binds them; short prefixes and near-length
        // neighbours sharing a prefix never match.
        for (query, segment) in [
            ("authenticat", "auth"),
            ("protocol", "proto"),
            ("configurat", "config"),
            ("quantizat", "quant"),
            ("authorizat", "auth"),
            ("auth", "authenticat"),
            ("sync", "synchronizat"),
        ] {
            assert!(orient_abbrev_match(query, segment), "{query} {segment}");
        }
        for (query, segment) in [
            ("portal", "port"),
            ("format", "form"),
            ("signal", "sign"),
            ("category", "cat"),
            ("directory", "dir"),
            ("environment", "env"),
            ("auth", "auth"),
            ("test", "test"),
            ("node", "nodes"),
        ] {
            assert!(!orient_abbrev_match(query, segment), "{query} {segment}");
        }
        let mut map = RepoMap::new(Path::new("/ws"));
        map.add_file(
            Path::new("src/auth.rs"),
            "pub fn verify_token() {}\npub fn check_session() {}\n",
        );
        map.add_file(
            Path::new("src/proto.rs"),
            "pub struct Node {}\npub struct ResultMsg {}\npub struct JoinRequest {}\n",
        );
        map.add_file(
            Path::new("src/transport.rs"),
            "pub fn send_message() {}\npub fn hub_link() {}\n",
        );
        map.add_file(Path::new("src/hub.rs"), "pub fn node_count() {}\n");
        map.add_file(Path::new("src/node.rs"), "pub fn hub_count() {}\n");
        map.add_file(
            Path::new("src/port.rs"),
            "pub fn port_open() {}\npub fn port_close() {}\n",
        );
        let doc = map
            .orient(&orient_request(
                "transport protocol messages between hub and node",
                4_000,
            ))
            .unwrap();
        assert!(
            doc.files_revealed.contains(&"src/proto.rs".to_string()),
            "protocol must bind proto.rs: {:?}",
            doc.files_revealed
        );
        let doc = map
            .orient(&orient_request("authentication token verification", 4_000))
            .unwrap();
        assert_eq!(
            doc.files_revealed.first().map(String::as_str),
            Some("src/auth.rs"),
            "authentication must bind auth.rs first: {:?}",
            doc.files_revealed
        );
        // A near-length prefix neighbour is not a match: no
        // entry of port.rs may state a query match for
        // `portal`.
        let doc = map.orient(&orient_request("portal", 4_000)).unwrap();
        assert!(
            doc.entries
                .iter()
                .filter(|entry| entry.file == "src/port.rs")
                .all(|entry| entry.match_strength == 0.0),
            "portal must not prefix-match port: {doc:?}"
        );
    }

    #[test]
    fn orient_step_reveals_strong_band_then_expands_to_weaker() {
        // ADR-543, wave 458: file precision on the real-repo
        // corpus was 21/106 because the step chunk filled
        // with single-common-token files far weaker than the
        // named file. A step reveals the strong band;
        // expansion recomputes the floor over the unseen
        // entries and reaches the weaker band.
        let mut map = RepoMap::new(Path::new("/ws"));
        map.add_file(
            Path::new("src/receipt.rs"),
            "pub fn render_receipt() {}\npub fn receipt_cost_unknown() {}\n",
        );
        for index in 0..12 {
            map.add_file(
                Path::new(&format!("src/other_{index}.rs")),
                "pub fn cost_label() {}\npub fn cost_value() {}\n",
            );
        }
        let first = map
            .orient(&orient_request("receipt rendered cost unknown", 20_000))
            .unwrap();
        assert_eq!(
            first.files_revealed,
            vec!["src/receipt.rs".to_string()],
            "step 0 reveals the strong band only: {:?}",
            first.files_revealed
        );
        assert_eq!(first.next_action, "expand", "{first:?}");
        let second = map
            .orient(&OrientRequest {
                step: 1,
                spent_bytes: first.receipt.cumulative_bytes,
                seen_ids: first.seen_ids.clone(),
                ..orient_request("receipt rendered cost unknown", 20_000)
            })
            .unwrap();
        assert!(
            second.files_revealed.len() > 1
                && second
                    .files_revealed
                    .iter()
                    .all(|file| file.starts_with("src/other_")),
            "expansion reaches the weaker band: {:?}",
            second.files_revealed
        );
    }

    #[test]
    fn orient_step_defers_weak_mentions_tests_and_module_files() {
        // ADR-608, wave 523: on the committed 72-task
        // real-repo corpus (eval/orient-corpus.json) any
        // task mention exempted an entry from the
        // strong-band floor, admitting 45 false-positive
        // files below the floor beside no true positive,
        // and test/module files filled the first chunk
        // ahead of definition files. Only a strong mention
        // exempts now, and test/module entries defer to
        // expansion; every deferred entry stays reachable.
        assert!(orient_is_test_file("src/transport_tests.rs"));
        assert!(orient_is_test_file("src/catalog-tests.ts"));
        assert!(!orient_is_test_file("src/latest.rs"));
        assert!(orient_is_module_file("crates/x/src/lib.rs"));
        assert!(orient_is_module_file("src/adapters/__init__.py"));
        assert!(!orient_is_module_file("src/main.py"));
        let mut map = RepoMap::new(Path::new("/ws"));
        map.add_file(
            Path::new("src/receipt.rs"),
            "pub fn render_receipt() {}\npub fn receipt_cost_unknown() {}\n",
        );
        map.add_file(
            Path::new("src/lib.rs"),
            "pub fn receipt_rendered_cost_unknown() {}\n",
        );
        map.add_file(
            Path::new("src/receipt_tests.rs"),
            "pub fn receipt_rendered_cost_unknown() {}\n",
        );
        for index in 0..8 {
            map.add_file(
                Path::new(&format!("src/other_{index}.rs")),
                "pub fn probe() {}\npub fn probe_step() {}\n",
            );
        }
        let query = "receipt rendered cost unknown probe";
        let first = map.orient(&orient_request(query, 20_000)).unwrap();
        assert_eq!(
            first.files_revealed,
            vec!["src/receipt.rs".to_string()],
            "step 0 reveals the named source file only: {:?}",
            first.files_revealed
        );
        // Expansion reaches the deferred test/module files
        // and the weak mentions; nothing is excluded.
        let mut seen_ids = first.seen_ids.clone();
        let mut spent = first.receipt.cumulative_bytes;
        let mut revealed: Vec<String> = first.files_revealed.clone();
        for step in 1..=6 {
            let doc = map
                .orient(&OrientRequest {
                    step,
                    spent_bytes: spent,
                    seen_ids: seen_ids.clone(),
                    ..orient_request(query, 20_000)
                })
                .unwrap();
            revealed.extend(doc.files_revealed.iter().cloned());
            seen_ids = doc.seen_ids.clone();
            spent = doc.receipt.cumulative_bytes;
            if doc.next_action != "expand" {
                break;
            }
        }
        for file in ["src/lib.rs", "src/receipt_tests.rs", "src/other_0.rs"] {
            assert!(
                revealed.contains(&file.to_string()),
                "expansion reaches deferred {file}: {revealed:?}"
            );
        }
        // A query stating tests admits the test file in
        // the first step again.
        let doc = map
            .orient(&orient_request(
                "receipt test rendered cost unknown",
                20_000,
            ))
            .unwrap();
        assert!(
            doc.files_revealed
                .contains(&"src/receipt_tests.rs".to_string()),
            "test-stating query admits tests: {:?}",
            doc.files_revealed
        );
    }

    #[test]
    fn explore_is_budgeted_counted_and_honest() {
        // ADR-490, wave 405: the module map spends only the
        // stated budget, omissions are counted, an
        // out-of-range budget refuses instead of clamping,
        // and an empty tree states inspect.
        let map = fixture_map();
        let doc = map.explore(2_000).unwrap();
        assert_eq!(doc.status, "ok");
        // fixture_map is 3 files: small scale, light entry.
        assert_eq!(doc.workspace_scale, "small");
        assert_eq!(doc.recommended_entry, "light");
        assert_eq!(doc.next_action, "light_entry");
        assert!(doc.bytes_used <= 2_000, "{doc:?}");
        assert_eq!(
            doc.modules.len() + doc.omitted_modules,
            doc.total_modules,
            "{doc:?}"
        );
        assert!(doc.modules.iter().all(|m| !m.path.starts_with(".ai")));
        let tiny = map.explore(256).unwrap();
        assert!(tiny.bytes_used <= 256, "{tiny:?}");
        assert!(map.explore(255).unwrap_err().contains("budget_bytes"));
        assert!(map.explore(65_537).unwrap_err().contains("budget_bytes"));
        let empty = RepoMap::new(Path::new("/ws")).explore(2_000).unwrap();
        assert_eq!(empty.status, "empty");
        assert_eq!(empty.next_action, "inspect");
        let text = render_explore_text(&doc);
        assert!(text.contains("next_action: light_entry"), "{text}");
    }

    #[test]
    fn small_workspace_scale_boundary_is_exact() {
        // ADR-491, wave 406: at or below both bounds is
        // small/light; one past either bound is standard.
        assert_eq!(workspace_scale(3, 10), "small");
        assert_eq!(
            workspace_scale(SMALL_WORKSPACE_MAX_FILES, SMALL_WORKSPACE_MAX_SYMBOLS),
            "small"
        );
        assert_eq!(
            workspace_scale(SMALL_WORKSPACE_MAX_FILES + 1, SMALL_WORKSPACE_MAX_SYMBOLS),
            "standard"
        );
        assert_eq!(
            workspace_scale(SMALL_WORKSPACE_MAX_FILES, SMALL_WORKSPACE_MAX_SYMBOLS + 1),
            "standard"
        );
        // A standard tree explores to orient, not light_entry.
        let mut map = RepoMap::new(Path::new("/ws"));
        for index in 0..=SMALL_WORKSPACE_MAX_FILES {
            map.add_file(
                Path::new(&format!("src/module_{index}.rs")),
                "pub fn work() {}\n",
            );
        }
        let doc = map.explore(4_000).unwrap();
        assert_eq!(doc.workspace_scale, "standard");
        assert_eq!(doc.recommended_entry, "full");
        assert_eq!(doc.next_action, "orient");
    }

    #[test]
    fn orient_never_spends_budget_on_ai_contract_blocks() {
        // ADR-438 cold-agent rehearsal: in a fresh workspace
        // the first orient call spent 3,893 of a 4,000-byte
        // budget revealing 16 `.ai/*.md` contract blocks and
        // no source, ending budget_exhausted. The archive
        // surfaces own `.ai/`; orientation is the file/symbol
        // map for cutting a slice, so contract blocks enter
        // only when the query names their path.
        let mut map = RepoMap::new(Path::new("/ws"));
        map.add_file(
            Path::new(".ai/active_task.md"),
            "# Active task\n\nShip the thing.\n\n## Notes\n\nMore contract text here.\n",
        );
        map.add_file(
            Path::new(".ai/current_state.md"),
            "# Current state\n\nWave notes and decisions live here.\n",
        );
        map.add_file(
            Path::new("src/router.rs"),
            "pub fn route_request() { dispatch_model(); }\npub fn dispatch_model() {}\n",
        );
        // Vague query: graph-rank padding must reveal source,
        // never contract blocks.
        let doc = map.orient(&orient_request("hello", 4_000)).unwrap();
        assert!(
            doc.files_revealed.iter().all(|f| !f.starts_with(".ai/")),
            "contract blocks spent the budget: {:?}",
            doc.files_revealed
        );
        assert!(
            doc.files_revealed.contains(&"src/router.rs".to_string()),
            "{doc:?}"
        );
        assert!(
            !serde_json::to_string(&doc).unwrap().contains("-0.0"),
            "negative zero in orient document: {doc:?}"
        );
        // A query naming the contract path still finds it.
        let doc = map
            .orient(&orient_request("active task contract", 4_000))
            .unwrap();
        assert!(
            doc.files_revealed
                .contains(&".ai/active_task.md".to_string()),
            "named contract file must bind: {:?}",
            doc.files_revealed
        );
    }

    #[test]
    fn orient_low_confidence_widens_and_states_it() {
        // ADR-423: a broad/common-token query and a
        // stopword-only query both answer low/none
        // confidence, widen the step chunk automatically,
        // and state the widening in the receipt; a narrow
        // rare-token query stays high and unwidened.
        let map = fixture_map();
        let doc = map
            .orient(&OrientRequest {
                step_bytes: Some(700),
                ..orient_request("how does it work", 20_000)
            })
            .unwrap();
        assert_eq!(doc.match_confidence, "none", "{doc:?}");
        assert_eq!(doc.receipt.widened_from_step_bytes, Some(700));
        assert_eq!(doc.receipt.step_bytes, 1_400);
        assert!(doc.match_confidence_basis.contains("0 of"), "{doc:?}");

        let doc = map.orient(&orient_request("parse", 20_000)).unwrap();
        assert_eq!(doc.match_confidence, "high", "{doc:?}");
        assert_eq!(doc.receipt.widened_from_step_bytes, None);
        assert!(doc.entries[0].match_strength > 0.0, "{doc:?}");
        assert!(
            doc.entries.iter().all(|entry| entry.reason != "graph_rank"),
            "high confidence reveals no graph-rank padding: {doc:?}"
        );
    }

    #[test]
    fn orient_query_reasons_and_seen_files_bind() {
        let map = fixture_map();
        let doc = map.orient(&orient_request("fix parse", 20_000)).unwrap();
        assert_eq!(doc.entries[0].symbol, "parse", "{doc:?}");
        assert_eq!(doc.entries[0].reason, "task_mentioned");
        assert!(doc.query_matched_entries >= 1);

        let mut request = orient_request("alpha", 20_000);
        request.seen_files = vec![PathBuf::from("src/alpha.rs")];
        let doc = map.orient(&request).unwrap();
        assert!(
            doc.entries.iter().all(|entry| entry.file != "src/alpha.rs"),
            "seen file excluded whole: {:?}",
            doc.entries
        );
        assert!(doc
            .entries
            .iter()
            .all(|entry| entry.reason != "query_match" || entry.file != "src/alpha.rs"));
    }

    #[test]
    fn unique_call_is_exact_ambiguous_call_claims_no_target() {
        let map = fixture_map();
        let edges = map.edges();
        let unique = edges
            .iter()
            .find(|e| e.to_symbol == "unique_helper")
            .expect("unique call edge");
        assert_eq!(unique.confidence, EdgeConfidence::Exact);
        assert_eq!(unique.to_file.as_deref(), Some(Path::new("src/lib.rs")));
        // `shared` is defined in alpha and beta: ambiguous, no file.
        let shared = edges
            .iter()
            .find(|e| e.to_symbol == "shared")
            .expect("shared call edge");
        assert_eq!(shared.confidence, EdgeConfidence::Ambiguous);
        assert_eq!(shared.to_file, None);
        assert_eq!(shared.candidates, 2);
    }

    #[test]
    fn import_resolves_module_file_and_brace_expansion() {
        let mut map = fixture_map();
        map.add_file(
            Path::new("src/gamma.rs"),
            "use crate::alpha::{parse, shared};\nuse std::collections::HashMap;\npub fn go() { parse(); }\n",
        );
        let edges = map.edges();
        let import = edges
            .iter()
            .find(|e| {
                e.kind == EdgeKind::Import
                    && e.from_file == Path::new("src/gamma.rs")
                    && e.to_symbol == "parse"
            })
            .expect("brace import edge");
        assert_eq!(import.confidence, EdgeConfidence::Exact);
        assert_eq!(import.to_file.as_deref(), Some(Path::new("src/alpha.rs")));
        // std imports never become edges.
        assert!(!edges.iter().any(|e| e.to_symbol == "HashMap"));
        // alpha's `use crate::beta::Widget` lands on beta.rs.
        let widget = edges
            .iter()
            .find(|e| e.kind == EdgeKind::Import && e.to_symbol == "Widget")
            .expect("widget import");
        assert_eq!(widget.to_file.as_deref(), Some(Path::new("src/beta.rs")));
    }

    #[test]
    fn render_edges_near_is_seeded_and_budgeted() {
        let map = fixture_map();
        let rendered = map.render_edges_near("fix parse in alpha", &[], 1024, &[]);
        assert!(rendered.contains("parse"), "{rendered}");
        assert!(rendered.len() <= 1024 + 64);
        // Nothing near an unrelated task: empty, section omitted.
        assert!(map
            .render_edges_near("write documentation prose", &[], 1024, &[])
            .is_empty());
        // Tight budget truncates with the omission stated.
        let tight = map.render_edges_near("parse shared Widget run", &[], 40, &[]);
        assert!(tight.len() < 200, "{tight}");
    }

    #[test]
    fn graph_aggregates_files_and_counts_ambiguous() {
        let map = fixture_map();
        let graph = map.graph(&[]);
        assert_eq!(graph.nodes.len(), 3);
        assert!(graph.ambiguous_edges >= 1);
        assert!(graph
            .edges
            .iter()
            .all(|e| e.from != e.to && !e.to.is_empty()));
        assert!(graph.nodes.iter().all(|n| n.group == "src"));
        let text = render_graph_text(&graph);
        assert!(text.contains("ambiguous"), "{text}");
    }

    #[test]
    fn bounded_graph_document_fits_budget_counts_omitted_keeps_identity() {
        // ADR-641: the whole graph printed unbounded (348,088
        // JSON / 98,827 human stdout bytes on this repo). The
        // bounded default fits 8192 bytes on both shapes,
        // keeps identity and every section total, allocates
        // detail edges first and health detail last with each
        // omission counted beside the exact retrieval, and a
        // small graph is byte-identical on both shapes.
        let nodes: Vec<serde_json::Value> = (0..201)
            .map(|i| {
                serde_json::json!({
                    "id": format!("src/mod_{i}.rs"),
                    "group": "src",
                    "symbols": 3,
                })
            })
            .collect();
        let edges: Vec<serde_json::Value> = (0..201)
            .map(|i| {
                serde_json::json!({
                    "from": format!("src/mod_{i}.rs"),
                    "to": format!("src/mod_{}.rs", (i + 1) % 201),
                    "kind": "call",
                    "confidence": "exact",
                    "count": 1,
                })
            })
            .collect();
        let candidates: Vec<serde_json::Value> = (0..201)
            .map(|i| {
                serde_json::json!({
                    "name": format!("unused_{i}"),
                    "file": format!("src/mod_{i}.rs"),
                    "kind": "function",
                    "ambiguous_inbound": 0,
                })
            })
            .collect();
        let document = serde_json::json!({
            "nodes": nodes,
            "edges": edges,
            "ambiguous_edges": 7,
            "fingerprint": 42,
            "generation": 1,
            "updated_at_ms": 1000,
            "checked_at_ms": 1000,
            "dead_candidates": candidates,
            "cycles": [["src/mod_0.rs", "src/mod_1.rs"]],
        });
        let bounded = bounded_graph_document(document.clone(), "vibe-assembly graph --json --full");
        let text = serde_json::to_string_pretty(&bounded).unwrap();
        assert!(
            text.len() <= GRAPH_DOCUMENT_MAX_BYTES,
            "bounded document is {} bytes",
            text.len()
        );
        assert_eq!(bounded["fingerprint"], 42);
        assert_eq!(bounded["ambiguous_edges"], 7);
        assert_eq!(bounded["document_budget_bytes"], 8192);
        assert_eq!(
            bounded["document_full"],
            "vibe-assembly graph --json --full"
        );
        assert_eq!(
            bounded["document_full_bytes"].as_u64().unwrap() as usize,
            serde_json::to_string_pretty(&document).unwrap().len()
        );
        for section in ["nodes", "edges", "cycles", "dead_candidates"] {
            let total = bounded[format!("{section}_total")].as_u64().unwrap() as usize;
            let shown = bounded[format!("{section}_shown")].as_u64().unwrap() as usize;
            assert_eq!(
                shown,
                bounded[section].as_array().unwrap().len(),
                "{section}"
            );
            assert_eq!(
                bounded["document_omitted"][section]["dropped"]
                    .as_u64()
                    .unwrap() as usize,
                total - shown,
                "{section} counts do not reconcile"
            );
        }
        // Edges are allocated first: some survive, and the
        // prefix is the stored order, never a re-ranked subset.
        let edges_shown = bounded["edges_shown"].as_u64().unwrap() as usize;
        assert!((1..201).contains(&edges_shown), "edges shown {edges_shown}");
        assert_eq!(bounded["edges"][0], document["edges"][0]);
        assert_eq!(
            bounded["edges"][edges_shown - 1],
            document["edges"][edges_shown - 1]
        );

        // Human twin: same bound, header identity and totals
        // kept, omission counted with the retrieval named.
        let graph: GraphData = serde_json::from_value(document.clone()).unwrap();
        let human = render_graph_text_bounded(&graph, "vibe-assembly graph --full");
        assert!(
            human.len() <= GRAPH_DOCUMENT_MAX_BYTES,
            "bounded human is {} bytes",
            human.len()
        );
        assert!(
            human.starts_with("graph: 201 files, 201 file edges, 7 ambiguous"),
            "{human}"
        );
        assert!(human.contains("edges omitted"), "{human}");
        assert!(
            human.contains("exact graph: vibe-assembly graph --full)"),
            "{human}"
        );
        assert!(human.contains("dead-code candidates: 201"), "{human}");

        // Small graph: byte-identical on both shapes, no
        // omission accounting.
        let small = serde_json::json!({
            "nodes": [{"id": "a.rs", "group": ".", "symbols": 1}],
            "edges": [],
            "ambiguous_edges": 0,
            "fingerprint": 1,
            "generation": 1,
            "updated_at_ms": 0,
            "checked_at_ms": 0,
            "dead_candidates": [],
            "cycles": [],
        });
        let bounded_small = bounded_graph_document(small.clone(), "exact retrieval");
        assert_eq!(
            serde_json::to_string_pretty(&bounded_small).unwrap(),
            serde_json::to_string_pretty(&small).unwrap()
        );
        assert!(bounded_small.get("document_omitted").is_none());
        let small_graph: GraphData = serde_json::from_value(small).unwrap();
        assert_eq!(
            render_graph_text_bounded(&small_graph, "exact retrieval"),
            render_graph_text(&small_graph)
        );
    }

    #[test]
    fn fingerprint_changes_when_a_file_changes() {
        let mut map = fixture_map();
        let before = map.fingerprint();
        map.add_file(Path::new("src/alpha.rs"), "pub fn parse() {}\n");
        assert_ne!(before, map.fingerprint());
    }

    #[test]
    fn incremental_refresh_rescans_only_changed_files() {
        let root = std::env::temp_dir().join(format!("va-live-graph-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(root.join("src")).unwrap();
        std::fs::write(root.join("src/lib.rs"), "pub fn run() { helper(); }\n").unwrap();
        std::fs::write(root.join("src/util.rs"), "pub fn helper() {}\n").unwrap();
        let mut map = RepoMap::scan(&root);
        assert_eq!(map.generation, 1);
        assert_eq!(map.total_files(), 2);

        // No movement: stat sweep only, generation stable.
        let report = map.refresh_incremental();
        assert_eq!(report.rescanned_files, 0, "{report:?}");
        assert_eq!(report.unchanged_files, 2);
        assert_eq!(map.generation, 1);

        // External edit: exactly that file rescans, edges move.
        std::fs::write(
            root.join("src/util.rs"),
            "pub fn helper() {}\npub fn added_later() { helper(); }\n",
        )
        .unwrap();
        let report = map.refresh_incremental();
        assert_eq!(report.changed_files, 1, "{report:?}");
        assert_eq!(report.rescanned_files, 1);
        assert_eq!(map.generation, 2);
        assert!(map
            .find_symbols("added_later")
            .iter()
            .any(|s| s.file_path == Path::new("src/util.rs")));

        // Added + removed files move the generation once.
        std::fs::write(root.join("src/new.rs"), "pub fn fresh() {}\n").unwrap();
        std::fs::remove_file(root.join("src/lib.rs")).unwrap();
        let report = map.refresh_incremental();
        assert_eq!(report.added_files, 1, "{report:?}");
        assert_eq!(report.removed_files, 1);
        assert_eq!(map.generation, 3);
        assert!(map.files.contains_key(Path::new("src/new.rs")));
        assert!(!map.files.contains_key(Path::new("src/lib.rs")));
        let graph = map.graph(&[]);
        assert_eq!(graph.generation, 3);
        assert!(graph.updated_at_ms > 0);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn scan_never_indexes_secret_denylisted_files() {
        let root = std::env::temp_dir().join(format!(
            "va-secret-graph-{}-{}",
            std::process::id(),
            graph_now_ms()
        ));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(root.join("src")).unwrap();
        std::fs::create_dir_all(root.join("secrets")).unwrap();
        std::fs::write(root.join("src/lib.rs"), "pub fn inside() {}\n").unwrap();
        // The ADR-042 survivor shape: code that manages secrets
        // is ordinary source and stays indexed.
        std::fs::write(root.join("src/secrets_manager.rs"), "pub fn manage() {}\n").unwrap();
        std::fs::write(
            root.join("secret.rs"),
            "pub const API_KEY: &str = \"supersecretvalue123\";\n",
        )
        .unwrap();
        std::fs::write(
            root.join("credentials.py"),
            "TOKEN = \"supersecretvalue123\"\n",
        )
        .unwrap();
        std::fs::write(root.join("secrets/inner.rs"), "pub fn buried() {}\n").unwrap();
        std::fs::write(root.join(".env"), "TOKEN=supersecretvalue123\n").unwrap();
        let mut map = RepoMap::scan(&root);
        // Display form, not the OS path spelling: Windows
        // keys carry backslashes (ADR-497 CI fix).
        let keys: Vec<String> = map
            .files
            .keys()
            .map(|p| crate::display_rel_path(p))
            .collect();
        assert_eq!(keys, ["src/lib.rs", "src/secrets_manager.rs"], "{keys:?}");
        assert!(map.find_symbols("API_KEY").is_empty());
        assert!(map.find_symbols("buried").is_empty());
        let rendered = format!("{:?}", map.files);
        assert!(!rendered.contains("supersecretvalue123"), "{rendered}");
        let stale = map.stale_reason.clone().unwrap_or_default();
        assert!(stale.contains("3 secret-denylisted path(s)"), "{stale}");
        // A secret file appearing later never enters on refresh.
        std::fs::write(root.join("src/token.rs"), "pub fn ordinary() {}\n").unwrap();
        std::fs::write(
            root.join("api_secret.rs"),
            "pub const K: &str = \"supersecretvalue123\";\n",
        )
        .unwrap();
        map.refresh_incremental();
        assert!(map.files.contains_key(Path::new("src/token.rs")));
        assert!(!map.files.contains_key(Path::new("api_secret.rs")));
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn hostile_repo_scan_bounds_symlinks_binary_and_huge_files() {
        let root = std::env::temp_dir().join(format!(
            "va-hostile-graph-{}-{}",
            std::process::id(),
            graph_now_ms()
        ));
        let outside = root.with_extension("outside");
        let _ = std::fs::remove_dir_all(&root);
        let _ = std::fs::remove_dir_all(&outside);
        std::fs::create_dir_all(root.join("src")).unwrap();
        std::fs::create_dir_all(&outside).unwrap();
        std::fs::write(root.join("src/lib.rs"), "pub fn inside() {}\n").unwrap();
        std::fs::write(outside.join("secret.rs"), "pub fn outside_secret() {}\n").unwrap();
        // Binary content wearing a source extension, and a
        // file past the per-file cap.
        std::fs::write(root.join("src/blob.rs"), [0xff, 0xfe, 0x00, 0x01]).unwrap();
        std::fs::write(
            root.join("src/huge.rs"),
            "x".repeat((MAX_GRAPH_FILE_BYTES + 1) as usize),
        )
        .unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::ffi::OsStrExt;
            std::os::unix::fs::symlink(&outside, root.join("linked")).unwrap();
            std::os::unix::fs::symlink(outside.join("secret.rs"), root.join("src/alias.rs"))
                .unwrap();
            // A link cycle: the old walk exploded into
            // thousands of duplicate entries.
            std::os::unix::fs::symlink("..", root.join("src/up")).unwrap();
            std::os::unix::fs::symlink(".", root.join("loop")).unwrap();
            let bad_name = std::ffi::OsStr::from_bytes(b"bad-\xff.rs");
            std::fs::write(root.join("src").join(bad_name), "pub fn bad() {}\n").unwrap();
        }
        let mut map = RepoMap::scan(&root);
        assert_eq!(
            map.total_files(),
            1,
            "{:?}",
            map.files.keys().collect::<Vec<_>>()
        );
        assert!(map.find_symbols("outside_secret").is_empty());
        let stale = map.stale_reason.clone().unwrap_or_default();
        assert!(stale.contains("blob.rs"), "{stale}");
        assert!(stale.contains("huge.rs"), "{stale}");
        #[cfg(unix)]
        {
            assert!(stale.contains("symlink"), "{stale}");
            assert!(stale.contains("non-UTF-8"), "{stale}");
        }
        // Refresh still proceeds (skips are not the file-count
        // cap) and picks up a real edit beside the hostile bits.
        std::fs::write(
            root.join("src/lib.rs"),
            "pub fn inside() {}\npub fn edited() {}\n",
        )
        .unwrap();
        let report = map.refresh_incremental();
        assert_eq!(report.changed_files, 1, "{report:?}");
        assert!(!map.find_symbols("edited").is_empty());
        assert!(map.stale_reason.is_some(), "incompleteness stays stated");
        let _ = std::fs::remove_dir_all(&root);
        let _ = std::fs::remove_dir_all(&outside);
    }

    #[test]
    fn graph_query_answers_with_confidence_and_bounds() {
        let map = fixture_map();
        let callers = map.query_graph(
            &GraphQuery {
                kind: GraphQueryKind::Callers,
                target: "parse".to_string(),
                depth: 1,
                to: None,
            },
            2048,
            &[],
        );
        assert!(callers.contains("GRAPH QUERY callers parse"), "{callers}");
        assert!(callers.contains("generation 1"), "{callers}");
        assert!(
            callers.contains("src/lib.rs:run -> src/alpha.rs:parse"),
            "{callers}"
        );
        assert!(callers.contains("exact"), "{callers}");

        // Ambiguous name: identity and target both unclaimed.
        let shared = map.query_graph(
            &GraphQuery {
                kind: GraphQueryKind::UsedBy,
                target: "shared".to_string(),
                depth: 2,
                to: None,
            },
            2048,
            &[],
        );
        assert!(
            shared.contains("ambiguous identity: 2 definitions"),
            "{shared}"
        );
        assert!(shared.contains("target not claimed"), "{shared}");
        assert!(!shared.contains("-> src/alpha.rs:shared"), "{shared}");
        assert!(!shared.contains("-> src/beta.rs:shared"), "{shared}");

        // File target + depth traversal + byte bound.
        let deps = map.query_graph(
            &GraphQuery {
                kind: GraphQueryKind::DependsOn,
                target: "src/lib.rs".to_string(),
                depth: 2,
                to: None,
            },
            512,
            &[],
        );
        assert!(deps.len() <= 512 + 64, "{}", deps.len());
        assert!(deps.contains("d1"), "{deps}");

        let missing = map.query_graph(
            &GraphQuery {
                kind: GraphQueryKind::Neighbors,
                target: "nope_missing".to_string(),
                depth: 1,
                to: None,
            },
            1024,
            &[],
        );
        assert!(missing.contains("no exact symbol or file"), "{missing}");
    }

    #[test]
    fn neighbor_signatures_are_signatures_only_and_honest() {
        let map = fixture_map();
        let lib = PathBuf::from("src/lib.rs");
        let run_hash = map.files[&lib]
            .symbols
            .iter()
            .find(|s| s.name == "run")
            .unwrap()
            .block_hash;
        let rendered = map.render_neighbor_signatures(&[(lib, Some(run_hash))], 2048, &[]);
        assert!(rendered.contains("GRAPH NEIGHBORS"), "{rendered}");
        assert!(rendered.contains("src/alpha.rs:parse"), "{rendered}");
        assert!(rendered.contains("pub fn parse()"), "{rendered}");
        // Signature only: no neighbour body text rides along.
        assert!(!rendered.contains("Widget::new"), "{rendered}");
        assert!(rendered.len() <= 2048 + 64);
        // Unknown target: no section at all.
        assert!(map
            .render_neighbor_signatures(&[(PathBuf::from("src/nope.rs"), None)], 2048, &[])
            .is_empty());
    }

    #[test]
    fn graph_cache_round_trips_and_rejects_stale_fingerprint() {
        let root = std::env::temp_dir().join(format!("va-graph-cache-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        let map = fixture_map();
        let edges = vec![RepoEdge {
            from_file: PathBuf::from("src/lib.rs"),
            from_symbol: Some("run".to_string()),
            to_file: Some(PathBuf::from("src/alpha.rs")),
            to_symbol: "parse".to_string(),
            kind: EdgeKind::Call,
            confidence: EdgeConfidence::Resolved,
            candidates: 1,
        }];
        store_graph_cache(&root, 42, &edges);
        assert_eq!(load_graph_cache(&root, 42, &map), Some(edges));
        assert_eq!(load_graph_cache(&root, 43, &map), None);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn graph_cache_incoherent_edges_are_a_miss_not_resolved_edges() {
        // ADR-389: the cache lives in the workspace, so a
        // stranger checkout can plant one whose fingerprint
        // matches (the fingerprint is printed by `graph
        // --json`). Only edges the SCIP producer could have
        // written against this scan may ride back as
        // Resolved; anything else is a whole-cache miss.
        let root = std::env::temp_dir().join(format!(
            "va-graph-cache-coherence-{}-{}",
            std::process::id(),
            crate::agent_runs::now_ms()
        ));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(root.join(".ai").join("agent_runs")).unwrap();
        let map = fixture_map();
        let path = graph_cache_path(&root);
        let edge = |from_file: &str,
                    from_symbol: &str,
                    to_file: &str,
                    to_symbol: &str,
                    kind: &str,
                    confidence: &str,
                    candidates: usize| {
            format!(
                r#"{{"from_file":"{from_file}","from_symbol":{from_symbol},"to_file":{to_file},"to_symbol":"{to_symbol}","kind":"{kind}","confidence":"{confidence}","candidates":{candidates}}}"#
            )
        };
        let coherent = edge(
            "src/lib.rs",
            r#""run""#,
            r#""src/alpha.rs""#,
            "parse",
            "call",
            "resolved",
            1,
        );
        let write = |edges: &str| {
            std::fs::write(&path, format!(r#"{{"fingerprint":42,"edges":[{edges}]}}"#)).unwrap();
        };
        // Survivors: a coherent edge, a caller-less coherent
        // edge, and the empty cache.
        write(&coherent);
        assert_eq!(load_graph_cache(&root, 42, &map).map(|e| e.len()), Some(1));
        write(&edge(
            "src/lib.rs",
            "null",
            r#""src/alpha.rs""#,
            "parse",
            "call",
            "resolved",
            1,
        ));
        assert_eq!(load_graph_cache(&root, 42, &map).map(|e| e.len()), Some(1));
        write("");
        assert_eq!(load_graph_cache(&root, 42, &map).map(|e| e.len()), Some(0));
        let incoherent = [
            // No target file, yet Resolved.
            edge(
                "src/lib.rs",
                r#""run""#,
                "null",
                "parse",
                "call",
                "resolved",
                1,
            ),
            // Confidence the SCIP producer never writes.
            edge(
                "src/lib.rs",
                r#""run""#,
                r#""src/alpha.rs""#,
                "parse",
                "call",
                "exact",
                1,
            ),
            edge(
                "src/lib.rs",
                r#""run""#,
                r#""src/alpha.rs""#,
                "parse",
                "call",
                "ambiguous",
                1,
            ),
            // Kind the SCIP producer never writes.
            edge(
                "src/lib.rs",
                r#""run""#,
                r#""src/alpha.rs""#,
                "parse",
                "import",
                "resolved",
                1,
            ),
            // Candidate count the producer never writes.
            edge(
                "src/lib.rs",
                r#""run""#,
                r#""src/alpha.rs""#,
                "parse",
                "call",
                "resolved",
                0,
            ),
            edge(
                "src/lib.rs",
                r#""run""#,
                r#""src/alpha.rs""#,
                "parse",
                "call",
                "resolved",
                2,
            ),
            // Files outside the scan, absolute, or escaping.
            edge(
                "src/nope.rs",
                r#""run""#,
                r#""src/alpha.rs""#,
                "parse",
                "call",
                "resolved",
                1,
            ),
            edge(
                "src/lib.rs",
                r#""run""#,
                r#""src/nope.rs""#,
                "parse",
                "call",
                "resolved",
                1,
            ),
            edge(
                "/etc/passwd",
                r#""run""#,
                r#""src/alpha.rs""#,
                "parse",
                "call",
                "resolved",
                1,
            ),
            edge(
                "src/lib.rs",
                r#""run""#,
                r#""../alpha.rs""#,
                "parse",
                "call",
                "resolved",
                1,
            ),
            // Self edge: the producer drops same-file edges.
            edge(
                "src/lib.rs",
                r#""run""#,
                r#""src/lib.rs""#,
                "unique_helper",
                "call",
                "resolved",
                1,
            ),
            // Target symbol not defined in the target file.
            edge(
                "src/lib.rs",
                r#""run""#,
                r#""src/alpha.rs""#,
                "nope",
                "call",
                "resolved",
                1,
            ),
            edge(
                "src/lib.rs",
                r#""run""#,
                r#""src/beta.rs""#,
                "parse",
                "call",
                "resolved",
                1,
            ),
            // Caller not a function or method in the source file.
            edge(
                "src/lib.rs",
                r#""nope""#,
                r#""src/alpha.rs""#,
                "parse",
                "call",
                "resolved",
                1,
            ),
            edge(
                "src/beta.rs",
                r#""Widget""#,
                r#""src/alpha.rs""#,
                "parse",
                "call",
                "resolved",
                1,
            ),
        ];
        for bad in &incoherent {
            write(bad);
            assert_eq!(load_graph_cache(&root, 42, &map), None, "incoherent: {bad}");
            // One incoherent edge poisons the whole cache,
            // never a partial serve beside a coherent edge.
            write(&format!("{coherent},{bad}"));
            assert_eq!(load_graph_cache(&root, 42, &map), None, "mixed: {bad}");
        }
        // Duplicates the producer deduplicates away, including
        // one caller and name claimed for two target files.
        write(&format!("{coherent},{coherent}"));
        assert_eq!(load_graph_cache(&root, 42, &map), None);
        let shared_alpha = edge(
            "src/lib.rs",
            r#""run""#,
            r#""src/alpha.rs""#,
            "shared",
            "call",
            "resolved",
            1,
        );
        let shared_beta = edge(
            "src/lib.rs",
            r#""run""#,
            r#""src/beta.rs""#,
            "shared",
            "call",
            "resolved",
            1,
        );
        write(&format!("{shared_alpha},{shared_beta}"));
        assert_eq!(load_graph_cache(&root, 42, &map), None);
        // Unknown fields at either level are not the shape
        // the writer writes.
        std::fs::write(
            &path,
            format!(r#"{{"fingerprint":42,"edges":[{coherent}],"note":1}}"#),
        )
        .unwrap();
        assert_eq!(load_graph_cache(&root, 42, &map), None);
        let noted = coherent.replace(r#""candidates":1}"#, r#""candidates":1,"note":1}"#);
        write(&noted);
        assert_eq!(load_graph_cache(&root, 42, &map), None);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn rust_analyzer_absence_is_an_honest_error_not_a_panic() {
        // Whatever this machine has, the call must return (probe
        // first, time-boxed) and never panic. With no working
        // rust-analyzer it is Err; with one, Ok edges are Resolved.
        let map = fixture_map();
        let root = std::env::temp_dir().join(format!("va-graph-ra-{}", std::process::id()));
        let _ = std::fs::create_dir_all(root.join("src"));
        std::fs::write(
            root.join("Cargo.toml"),
            "[package]\nname=\"x\"\nversion=\"0.1.0\"\nedition=\"2021\"\n",
        )
        .unwrap();
        std::fs::write(root.join("src/lib.rs"), "pub fn run() {}\n").unwrap();
        match rust_analyzer_edges(&root, &map, std::time::Duration::from_secs(20)) {
            Ok(edges) => assert!(edges
                .iter()
                .all(|e| e.confidence == EdgeConfidence::Resolved)),
            Err(reason) => assert!(!reason.is_empty()),
        }
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn scip_parser_reads_definitions_and_references() {
        // Hand-built SCIP index: doc src/a.rs references symbol
        // defined in src/b.rs.
        fn len_field(field: u32, payload: &[u8]) -> Vec<u8> {
            let mut out = vec![((field << 3) | 2) as u8];
            out.push(payload.len() as u8);
            out.extend_from_slice(payload);
            out
        }
        fn occurrence(symbol: &str, roles: u8, line: u8) -> Vec<u8> {
            let mut occ = len_field(1, &[line, 0, 4]); // packed range
            occ.extend(len_field(2, symbol.as_bytes()));
            occ.push((3 << 3) as u8);
            occ.push(roles);
            occ
        }
        let symbol = "rust-analyzer cargo x 0.1.0 beta/parse().";
        let mut doc_b = len_field(1, b"src/b.rs");
        doc_b.extend(len_field(2, &occurrence(symbol, 1, 0)));
        let mut doc_a = len_field(1, b"src/a.rs");
        doc_a.extend(len_field(2, &occurrence(symbol, 0, 2)));
        let mut index = len_field(2, &doc_b);
        index.extend(len_field(2, &doc_a));

        let mut map = RepoMap::new(Path::new("/ws"));
        map.add_file(Path::new("src/a.rs"), "pub fn run() { parse(); }\n");
        map.add_file(Path::new("src/b.rs"), "pub fn parse() {}\n");
        let edges = parse_scip_edges(&index, &map).expect("parse scip");
        assert_eq!(edges.len(), 1);
        assert_eq!(edges[0].confidence, EdgeConfidence::Resolved);
        assert_eq!(edges[0].to_symbol, "parse");
        assert_eq!(edges[0].to_file.as_deref(), Some(Path::new("src/b.rs")));
        // Malformed bytes error, never panic.
        assert!(parse_scip_edges(&[0xff, 0xff, 0xff], &map).is_err());
    }

    fn radius_map() -> RepoMap {
        let mut map = RepoMap::new(Path::new("/ws"));
        map.add_file(Path::new("src/price.rs"), "pub fn format_price(c: i64) -> String { c.to_string() }\n#[cfg(test)]\nmod tests {\n    #[test]\n    fn price_formats() { super::format_price(1); }\n}\n");
        map.add_file(
            Path::new("src/cart.rs"),
            "use crate::price::format_price;\npub fn cart_total() -> String { format_price(2) }\n",
        );
        map.add_file(
            Path::new("src/report.rs"),
            "pub fn report() -> String { crate::cart::cart_total() }\n",
        );
        map.add_file(
            Path::new("src/other.rs"),
            "pub fn shared() {}\n#[test]\nfn other_test() { shared(); }\n",
        );
        map.add_file(Path::new("src/dup.rs"), "pub fn shared() {}\n");
        map
    }

    #[test]
    fn blast_radius_traverses_exact_dependents_and_counts_ambiguous() {
        let map = radius_map();
        let radius = map.blast_radius("change format_price signature", &[], &[], 2);
        let paths: Vec<String> = radius
            .files
            .iter()
            .map(|f| crate::display_rel_path(&f.path))
            .collect();
        assert!(paths.contains(&"src/price.rs".to_string()), "{paths:?}");
        assert!(paths.contains(&"src/cart.rs".to_string()), "{paths:?}");
        assert!(paths.contains(&"src/report.rs".to_string()), "{paths:?}");
        assert_eq!(
            radius
                .files
                .iter()
                .find(|f| f.path == Path::new("src/report.rs"))
                .unwrap()
                .depth,
            2
        );
        // Ambiguous seed seeds nothing and is reported.
        let amb = map.blast_radius("change shared", &[], &[], 2);
        assert!(amb.seed_symbols.is_empty());
        assert_eq!(amb.ambiguous_seeds, vec!["shared".to_string()]);
        // Render: bounded, suggestion when over tier cap.
        let rendered = map.render_blast_radius("change format_price", &[], 1024, 1, 6);
        assert!(rendered.contains("BLAST RADIUS"), "{rendered}");
        assert!(rendered.contains("ATOMIC SUGGESTION"), "{rendered}");
        assert!(rendered.contains("\"src/cart.rs\""), "{rendered}");
        // Depth-2 report.rs is must-consider, never in the
        // atomic suggestion (validator would reject it).
        let suggestion = rendered.split("ATOMIC SUGGESTION").nth(1).unwrap();
        assert!(!suggestion.contains("report.rs"), "{rendered}");
        assert!(rendered.len() <= 1024 + 256);
        assert!(map
            .render_blast_radius("write prose", &[], 1024, 2, 6)
            .is_empty());
    }

    #[test]
    fn rename_blast_radius_suggests_atomic_within_tier_cap() {
        // ADR-122: format_price spans price.rs + cart.rs at
        // depth <= 1 — inside a 2-file tier cap, so the old
        // over-cap-only rule suggested nothing and the Boss
        // split the rename, leaving cart.rs's import stale.
        let map = radius_map();
        let rendered = map.render_blast_radius(
            "Rename the function `format_price` to `render_price` everywhere.",
            &[],
            1024,
            2,
            6,
        );
        assert!(rendered.contains("ATOMIC SUGGESTION"), "{rendered}");
        assert!(
            rendered.contains("rename `format_price` to `render_price`"),
            "{rendered}"
        );
        assert!(
            rendered.contains("\"recipe\":\"rename-symbol\""),
            "{rendered}"
        );
        let suggestion = rendered.split("ATOMIC SUGGESTION").nth(1).unwrap();
        assert!(suggestion.contains("\"src/price.rs\""), "{rendered}");
        assert!(suggestion.contains("\"src/cart.rs\""), "{rendered}");
        // Depth-2 report.rs stays out of the atomic set.
        assert!(!suggestion.contains("report.rs"), "{rendered}");
        // Same radius, non-rename task, inside the cap: no
        // suggestion (the over-cap rule is unchanged).
        let plain = map.render_blast_radius("change format_price", &[], 1024, 2, 6);
        assert!(!plain.contains("ATOMIC SUGGESTION"), "{plain}");
        // Rename of a symbol that is not the seed: no claim.
        let other = map.render_blast_radius(
            "Rename `shared` to `common` and change format_price",
            &[],
            1024,
            2,
            6,
        );
        assert!(!other.contains("ATOMIC SUGGESTION"), "{other}");
    }

    #[test]
    fn rename_task_parse_is_conservative() {
        assert_eq!(
            parse_rename_task("Rename the function `calc` to `compute_total` everywhere"),
            Some(("calc".to_string(), "compute_total".to_string()))
        );
        assert_eq!(
            parse_rename_task("rename calc to compute_total in src/"),
            Some(("calc".to_string(), "compute_total".to_string()))
        );
        assert_eq!(
            parse_rename_task("Renaming `calc` -> `compute_total`"),
            Some(("calc".to_string(), "compute_total".to_string()))
        );
        // No rename word, no pair joined by to/arrow, identical
        // names, and co-occurring backticks: all refused.
        assert_eq!(parse_rename_task("change `calc` to `compute_total`"), None);
        assert_eq!(parse_rename_task("rename `calc` everywhere"), None);
        assert_eq!(parse_rename_task("rename `calc` to `calc`"), None);
        assert_eq!(
            parse_rename_task("rename the helper; `calc` and `compute_total` are involved"),
            None
        );
    }

    #[test]
    fn flag_task_mentions_command_definition_type() {
        // ADR-129: `runs --limit <N>` mentions RunsCommand
        // for Boss-map ranking and blast seeds even though
        // the task never spells the type name.
        let task = "Add a `--limit <N>` flag: `runs --limit <N>` prints the newest N runs";
        assert!(task_mentions_symbol(task, "RunsCommand"));
        assert!(task_mentions_symbol(task, "RunsArgs"));
        assert!(!task_mentions_symbol(task, "PlanCommand"));
        assert!(!task_mentions_symbol(task, "list_runs"));
        // No flag: stem alone is not a mention.
        assert!(!task_mentions_symbol(
            "Tidy the runs listing output",
            "RunsCommand"
        ));
        // Verbatim still mentions without any flag.
        assert!(task_mentions_symbol(
            "Add a RunsCommand variant",
            "RunsCommand"
        ));
    }

    #[test]
    fn parallel_verification_requires_graph_proven_independence() {
        let mut map = RepoMap::default();
        map.add_file(Path::new("src/alpha.rs"), "pub fn alpha() -> i32 { 1 }\n");
        map.add_file(Path::new("src/beta.rs"), "pub fn beta() -> i32 { 2 }\n");
        map.add_file(
            Path::new("src/lib.rs"),
            "pub mod alpha;\npub mod beta;\npub fn both() -> i32 { alpha::alpha() + beta::beta() }\n",
        );
        // Shared non-target dependent (lib.rs) does not block.
        assert!(map
            .verify_parallel_files(
                &[PathBuf::from("src/alpha.rs"), PathBuf::from("src/beta.rs")],
                &[]
            )
            .is_ok());
        // Direct edge between targets blocks.
        let linked = radius_map();
        let err = linked
            .verify_parallel_files(
                &[PathBuf::from("src/price.rs"), PathBuf::from("src/cart.rs")],
                &[],
            )
            .unwrap_err();
        assert!(
            err.contains("links target files") || err.contains("blast radius"),
            "{err}"
        );
        // Unknown file cannot be proven independent.
        assert!(map
            .verify_parallel_files(
                &[PathBuf::from("src/alpha.rs"), PathBuf::from("src/new.rs")],
                &[]
            )
            .is_err());
        // One file is not parallel.
        assert!(map
            .verify_parallel_files(&[PathBuf::from("src/alpha.rs")], &[])
            .is_err());
    }

    #[test]
    fn test_selection_connected_first_and_fallbacks() {
        let map = radius_map();
        let sel = map.select_tests(&[PathBuf::from("src/price.rs")], &[]);
        assert_eq!(sel.uncertain_reason, None, "{sel:?}");
        assert!(
            sel.selected.contains(&"price_formats".to_string()),
            "{sel:?}"
        );
        assert!(!sel.selected.contains(&"other_test".to_string()), "{sel:?}");
        assert_eq!(sel.total, 2);
        // Config change: uncertain, full suite alone.
        let cfg = map.select_tests(&[PathBuf::from("Cargo.toml")], &[]);
        assert!(cfg.uncertain_reason.is_some());
        assert!(cfg.selected.is_empty());
        // No connected tests: uncertain.
        let none = map.select_tests(&[PathBuf::from("src/report.rs")], &[]);
        assert!(none.uncertain_reason.is_some(), "{none:?}");
    }

    #[test]
    fn ranked_repomap_hubs_and_task_mentions_survive_budget() {
        // ADR-100: over budget, degree decides — the hub every
        // caller uses survives, alphabetically-early leaves do
        // not, and the omission is stated with counts.
        let mut map = RepoMap::new(Path::new("/ws"));
        map.add_file(Path::new("src/zzz_hub.rs"), "pub fn hub_function() {}\n");
        for i in 0..6 {
            map.add_file(
                Path::new(&format!("src/caller{i}.rs")),
                &format!("pub fn caller{i}() {{ hub_function(); }}\n"),
            );
        }
        for i in 0..20 {
            map.add_file(
                Path::new(&format!("src/aaa_leaf{i:02}.rs")),
                &format!("fn lonely_leaf_{i}() {{}}\n"),
            );
        }
        let rendered = map.render_ranked(120, &[], None, &[]);
        assert!(rendered.contains("hub_function"), "{rendered}");
        assert!(rendered.contains("ranked by graph degree"), "{rendered}");
        assert!(
            rendered.contains("omitted (lowest degree first)"),
            "{rendered}"
        );
        // Shown + omitted accounts for every symbol.
        let note = rendered.lines().last().unwrap();
        assert!(note.contains("of 27 symbols shown"), "{note}");
        // Task-mentioned leaf outranks unmentioned hubs' callers.
        let tasked = map.render_ranked(120, &[], Some("fix lonely_leaf_7 please"), &[]);
        assert!(tasked.contains("lonely_leaf_7"), "{tasked}");
        let leaf_pos = tasked.find("lonely_leaf_7").unwrap();
        let hub_pos = tasked.find("hub_function").unwrap();
        assert!(leaf_pos < hub_pos, "task-mentioned first: {tasked}");
        // Under budget: old alphabetical render, no ranking note.
        let full = map.render_ranked(100_000, &[], None, &[]);
        assert!(!full.contains("ranked by graph degree"), "{full}");
        assert!(full.contains("lonely_leaf_19"), "{full}");
        assert!(
            full.find("aaa_leaf00").unwrap() < full.find("zzz_hub").unwrap(),
            "alphabetical when it fits: {full}"
        );
    }

    #[test]
    fn text_render_states_the_stale_reason_it_skipped_files_for() {
        // ADR-394: the text map dropped the skip statement
        // the JSON map and the graph surfaces carry. A source
        // file the scan skipped as unreadable left the CLI
        // and MCP text renders, and the planner prompt map,
        // reading as the whole repo at success, while
        // repomap --json stated the same skip in
        // stale_reason.
        let mut map = RepoMap::new(Path::new("/ws"));
        map.add_file(Path::new("src/lib.rs"), "pub fn inside() {}\n");
        // Clean map: no stale statement, shape unchanged.
        let clean = map.render_within_budget(2048, &[]);
        assert!(clean.contains("inside"), "{clean}");
        assert!(!clean.contains("STALE"), "{clean}");
        map.stale_reason =
            Some("src/broken.rs skipped: unreadable or non-UTF-8: broken".to_string());
        // Under budget: the statement rides with the map.
        let rendered = map.render_within_budget(2048, &[]);
        assert!(rendered.contains("inside"), "{rendered}");
        assert!(rendered.contains("STALE"), "{rendered}");
        assert!(rendered.contains("src/broken.rs skipped"), "{rendered}");
        // Over budget: truncation and the skip both state,
        // neither masquerades as the whole repo.
        for i in 0..20 {
            map.add_file(
                Path::new(&format!("src/leaf{i:02}.rs")),
                &format!("fn lonely_leaf_{i}() {{}}\n"),
            );
        }
        let tight = map.render_ranked(60, &[], None, &[]);
        assert!(tight.contains("STALE"), "{tight}");
        assert!(tight.contains("src/broken.rs skipped"), "{tight}");
        assert!(tight.contains("omitted"), "{tight}");
    }

    #[test]
    fn personalized_pagerank_surfaces_task_neighbours_over_unrelated_hubs() {
        // ADR-149: with a task signal, the mentioned symbol's
        // caller (degree 1) outranks an unrelated hub's callers
        // under a tight budget; without a signal the ADR-100
        // degree ranking and its wording stand unchanged.
        let mut map = RepoMap::new(Path::new("/ws"));
        map.add_file(Path::new("src/target.rs"), "pub fn target_fn() {}\n");
        map.add_file(
            Path::new("src/caller.rs"),
            "pub fn caller_fn() {\n    target_fn();\n}\n",
        );
        map.add_file(Path::new("src/zzz_hub.rs"), "pub fn hub_function() {}\n");
        for i in 0..6 {
            map.add_file(
                Path::new(&format!("src/hub_caller{i}.rs")),
                &format!("pub fn hub_caller{i}() {{\n    hub_function();\n}}\n"),
            );
        }
        for i in 0..20 {
            map.add_file(
                Path::new(&format!("src/aaa_leaf{i:02}.rs")),
                &format!("fn lonely_leaf_{i}() {{}}\n"),
            );
        }
        let tasked = map.render_ranked(200, &[], Some("fix target_fn please"), &[]);
        assert!(tasked.contains("target_fn"), "{tasked}");
        assert!(tasked.contains("caller_fn"), "neighbour shown: {tasked}");
        assert!(
            tasked.find("caller_fn").unwrap() < tasked.find("hub_caller0").unwrap_or(usize::MAX),
            "neighbour before unrelated hub callers: {tasked}"
        );
        assert!(
            tasked.contains("ranked by personalized PageRank"),
            "{tasked}"
        );
        // Deterministic: same map + task, byte-identical render.
        assert_eq!(
            tasked,
            map.render_ranked(200, &[], Some("fix target_fn please"), &[])
        );
        // No signal: degree ranking, old wording, hub survives.
        let plain = map.render_ranked(120, &[], None, &[]);
        assert!(plain.contains("ranked by graph degree"), "{plain}");
        assert!(plain.contains("hub_function"), "{plain}");
        // Priority signal alone also personalizes (x10): the
        // priority file's leaf survives a tight budget.
        let prioritized = map.render_ranked(120, &[PathBuf::from("src/aaa_leaf03.rs")], None, &[]);
        assert!(prioritized.contains("lonely_leaf_3"), "{prioritized}");
        assert!(
            prioritized.contains("ranked by personalized PageRank"),
            "{prioritized}"
        );
    }

    #[test]
    fn dead_candidates_exclude_entry_points_and_state_ambiguous() {
        let mut map = RepoMap::new(Path::new("/ws"));
        map.add_file(
            Path::new("src/lib.rs"),
            "pub fn public_api() {\n    used_helper();\n}\nfn used_helper() {}\nfn orphan_helper() {}\nfn main() {}\n#[test]\nfn checks_things() {}\nfn dup() {}\n",
        );
        map.add_file(
            Path::new("src/other.rs"),
            "fn dup() {}\npub fn call_dup() {\n    dup();\n}\n",
        );
        map.add_file(
            Path::new("tests/integration.rs"),
            "fn test_only_helper() {}\n",
        );
        let candidates = map.dead_candidates(&[]);
        let names: Vec<&str> = candidates.iter().map(|c| c.name.as_str()).collect();
        assert!(names.contains(&"orphan_helper"), "{names:?}");
        // Entry points and used symbols are never candidates.
        for alive in [
            "public_api",
            "used_helper",
            "main",
            "checks_things",
            "test_only_helper",
            "call_dup",
        ] {
            assert!(!names.contains(&alive), "{alive} in {names:?}");
        }
        // `dup` has two definitions; the call is ambiguous, so
        // both are candidates with ambiguous inbound stated and
        // no target claimed.
        let dups: Vec<&DeadCandidate> = candidates.iter().filter(|c| c.name == "dup").collect();
        assert_eq!(dups.len(), 2, "{candidates:?}");
        assert!(dups.iter().all(|c| c.ambiguous_inbound >= 1), "{dups:?}");
        let orphan = candidates
            .iter()
            .find(|c| c.name == "orphan_helper")
            .unwrap();
        assert_eq!(orphan.ambiguous_inbound, 0);
        // Trait dispatch methods are entry points, never
        // candidates; std-generic method calls invent no edge.
        let mut map2 = RepoMap::new(Path::new("/ws"));
        map2.add_file(
            Path::new("src/a.rs"),
            "struct Thing;\nimpl std::fmt::Display for Thing {\n    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {\n        write!(f, \"x\")\n    }\n}\nfn contains() {}\npub fn check(items: &[i32]) -> bool {\n    items.contains(&1)\n}\n",
        );
        let names2: Vec<String> = map2
            .dead_candidates(&[])
            .iter()
            .map(|c| c.name.clone())
            .collect();
        assert!(!names2.contains(&"fmt".to_string()), "{names2:?}");
        // `items.contains(..)` is the slice method, not the
        // workspace `contains`: no exact edge is invented, so
        // the workspace fn stays a candidate.
        assert!(names2.contains(&"contains".to_string()), "{names2:?}");
        assert!(!map2
            .edges()
            .iter()
            .any(|e| e.to_symbol == "contains" && e.confidence == EdgeConfidence::Exact));
    }

    #[test]
    fn dependency_cycles_scc_exact_only() {
        let mut map = RepoMap::new(Path::new("/ws"));
        // a -> b -> c -> a cycle; d -> a acyclic; e self-only.
        map.add_file(
            Path::new("src/a.rs"),
            "use crate::b::bee;\npub fn aye() { bee(); }\n",
        );
        map.add_file(
            Path::new("src/b.rs"),
            "use crate::c::cee;\npub fn bee() { cee(); }\n",
        );
        map.add_file(
            Path::new("src/c.rs"),
            "use crate::a::aye;\npub fn cee() { aye(); }\n",
        );
        map.add_file(
            Path::new("src/d.rs"),
            "use crate::a::aye;\npub fn dee() { aye(); }\n",
        );
        map.add_file(
            Path::new("src/e.rs"),
            "pub fn ee() { ee_helper(); }\nfn ee_helper() {}\n",
        );
        let cycles = map.dependency_cycles(&[]);
        assert_eq!(cycles.len(), 1, "{cycles:?}");
        let members: Vec<String> = cycles[0]
            .iter()
            .map(|p| crate::display_rel_path(p))
            .collect();
        assert_eq!(members, vec!["src/a.rs", "src/b.rs", "src/c.rs"]);
        // Boss section only when the task touches a member.
        let near = map.render_cycles_near("change aye behaviour", &[], 512);
        assert!(near.contains("DEPENDENCY CYCLES"), "{near}");
        assert!(near.len() <= 512 + 64, "{near}");
        assert!(map.render_cycles_near("write prose", &[], 512).is_empty());
        // GraphData + CLI text carry cycles and candidates.
        let graph = map.graph(&[]);
        assert_eq!(graph.cycles.len(), 1);
        let text = render_graph_text(&graph);
        assert!(text.contains("dependency cycles: 1"), "{text}");
        assert!(text.contains("dead-code candidates:"), "{text}");
        assert!(text.contains("never proven dead"), "{text}");
    }

    #[test]
    fn symbol_path_found_bounded_and_confidence_labelled() {
        let mut map = RepoMap::new(Path::new("/ws"));
        map.add_file(
            Path::new("src/a.rs"),
            "pub fn start_here() { middle_step(); }\n",
        );
        map.add_file(
            Path::new("src/b.rs"),
            "pub fn middle_step() { final_step(); }\n",
        );
        map.add_file(Path::new("src/c.rs"), "pub fn final_step() {}\n");
        map.add_file(Path::new("src/d.rs"), "pub fn isolated() {}\nfn dup() {}\n");
        map.add_file(
            Path::new("src/e.rs"),
            "fn dup() {}\npub fn call_dup() { dup(); }\n",
        );

        let path = map.symbol_path("start_here", "final_step", 4, &[]);
        assert!(path.found, "{path:?}");
        assert_eq!(path.hops.len(), 2);
        assert_eq!(path.hops[0].to_symbol, "middle_step");
        assert_eq!(path.hops[1].to_symbol, "final_step");
        assert!(path
            .hops
            .iter()
            .all(|h| h.confidence == EdgeConfidence::Exact));
        let rendered = map.render_symbol_path(&path, 2048);
        assert!(rendered.contains("hop 1:"), "{rendered}");
        assert!(
            rendered.contains("weakest hop confidence: exact"),
            "{rendered}"
        );

        // Hop bound is honoured: 1 hop cannot reach final_step.
        let bounded = map.symbol_path("start_here", "final_step", 1, &[]);
        assert!(!bounded.found, "{bounded:?}");
        // No path to an isolated symbol; ambiguous edges toward
        // `dup` are counted, never traversed.
        let none = map.symbol_path("start_here", "isolated", 4, &[]);
        assert!(!none.found);
        let amb = map.symbol_path("call_dup", "dup", 4, &[]);
        assert!(!amb.found, "{amb:?}");
        assert!(amb.ambiguous_not_traversed >= 1, "{amb:?}");
        let amb_text = map.render_symbol_path(&amb, 2048);
        assert!(amb_text.contains("not traversed"), "{amb_text}");
        // Unknown endpoint and same-symbol are stated honestly.
        let unknown = map.symbol_path("start_here", "nope_missing", 4, &[]);
        assert!(!unknown.found);
        assert!(unknown.note.unwrap().contains("nope_missing"));
        let same = map.symbol_path("start_here", "start_here", 4, &[]);
        assert!(same.found && same.hops.is_empty());
        // graph_query kind path goes through the same answer.
        let answer = map.query_graph(
            &GraphQuery {
                kind: GraphQueryKind::Path,
                target: "start_here".to_string(),
                depth: 4,
                to: Some("final_step".to_string()),
            },
            2048,
            &[],
        );
        assert!(answer.contains("GRAPH PATH"), "{answer}");
        assert!(answer.contains("path found: 2 hop(s)"), "{answer}");
        let rejected = map.query_graph(
            &GraphQuery {
                kind: GraphQueryKind::Path,
                target: "start_here".to_string(),
                depth: 4,
                to: None,
            },
            2048,
            &[],
        );
        assert!(rejected.contains("rejected"), "{rejected}");
    }

    #[test]
    fn scip_proto_field_and_length_overflow_fail_closed() {
        // ADR-192: a tag whose field number wraps u32 must not
        // masquerade as field 2; a length past usize must not
        // wrap into a short slice that passes the end check.
        fn varint(mut n: u64) -> Vec<u8> {
            let mut out = Vec::new();
            loop {
                let byte = (n & 0x7f) as u8;
                n >>= 7;
                if n == 0 {
                    out.push(byte);
                    return out;
                }
                out.push(byte | 0x80);
            }
        }
        // Field number 2 + 2^32, wire type 2, empty payload.
        let mut wrapped_field = varint(((2u64 + (1u64 << 32)) << 3) | 2);
        wrapped_field.push(0);
        assert_eq!(
            proto_fields(&wrapped_field).unwrap_err(),
            "scip: field number overflow"
        );
        // Field 2 with a length of u64::MAX.
        let mut wrapped_len = varint((2u64 << 3) | 2);
        wrapped_len.extend(varint(u64::MAX));
        assert!(proto_fields(&wrapped_len).is_err());
    }

    #[test]
    fn bounded_json_document_fits_budget_counts_omitted_and_keeps_priority() {
        // ADR-639: the structured map was the largest default
        // agent-facing document in the tree. The bounded
        // default fits 8192 pretty-printed bytes, keeps the
        // map identity and totals, keeps a priority file's
        // full entry, and counts every shed file/block/symbol
        // beside the exact full retrieval; a small map is
        // byte-identical to the unbounded document.
        let mut map = RepoMap {
            root: PathBuf::from("/fixture"),
            generation: 7,
            ..RepoMap::default()
        };
        for i in 0..201 {
            let mut content = String::new();
            for j in 0..40 {
                content.push_str(&format!(
                    "pub fn func_{i}_{j}(x: i32) -> i32 {{ x + {j} }}\n"
                ));
            }
            map.add_file(Path::new(&format!("src/mod{i:03}.rs")), &content);
        }
        let priority = vec![PathBuf::from("src/mod200.rs")];
        let bounded = map.bounded_json_document(&priority, "repomap --json --full");
        let text = serde_json::to_string_pretty(&bounded).unwrap();
        assert!(
            text.len() <= REPOMAP_DOCUMENT_MAX_BYTES,
            "bounded document is {} bytes",
            text.len()
        );
        assert_eq!(bounded["root"], "/fixture");
        assert_eq!(bounded["generation"], 7);
        assert_eq!(bounded["totals"]["files"], 201);
        assert_eq!(bounded["totals"]["symbols"], map.total_symbols());
        assert_eq!(bounded["totals"]["blocks"], map.total_blocks());
        assert_eq!(bounded["document_budget_bytes"], 8192);
        assert_eq!(bounded["document_full"], "repomap --json --full");
        assert!(
            bounded["document_full_bytes"].as_u64().unwrap() as usize > REPOMAP_DOCUMENT_MAX_BYTES
        );
        let shown = bounded["files_shown"].as_u64().unwrap() as usize;
        assert_eq!(shown, bounded["files"].as_object().unwrap().len());
        assert!(shown < 201, "shown {shown}");
        assert_eq!(bounded["document_omitted"]["files"]["dropped"], 201 - shown);
        // The priority file keeps a symbol prefix (its full
        // entry alone passes the budget); every other shown
        // file keeps identity and counts only, so the omitted
        // block/symbol counts reconcile exactly.
        let priority_entry = &bounded["files"]["src/mod200.rs"];
        let priority_symbols = priority_entry["symbols"].as_array().unwrap().len();
        assert!(
            (1..40).contains(&priority_symbols),
            "priority symbols {priority_symbols}"
        );
        assert_eq!(priority_entry["symbols_total"], 40);
        let mut detailed_blocks = 0usize;
        let mut detailed_symbols = 0usize;
        for (path, entry) in bounded["files"].as_object().unwrap() {
            if let Some(blocks) = entry.get("blocks").and_then(|v| v.as_array()) {
                detailed_blocks += blocks.len();
            }
            if let Some(symbols) = entry.get("symbols").and_then(|v| v.as_array()) {
                detailed_symbols += symbols.len();
            }
            if entry.get("blocks").is_none() {
                assert!(entry["blocks_total"].as_u64().unwrap() > 0, "{path}");
                assert_eq!(entry["symbols_total"], 40, "{path}");
            }
        }
        assert_eq!(
            bounded["document_omitted"]["blocks"]["dropped"]
                .as_u64()
                .unwrap() as usize,
            map.total_blocks() - detailed_blocks
        );
        assert_eq!(
            bounded["document_omitted"]["symbols"]["dropped"]
                .as_u64()
                .unwrap() as usize,
            map.total_symbols() - detailed_symbols
        );

        // Small map: byte-identical, no omission accounting.
        let mut small = RepoMap::default();
        small.add_file(Path::new("lib.rs"), "pub fn a() {}\n");
        let bounded_small = small.bounded_json_document(&[], "repomap --json --full");
        assert_eq!(
            serde_json::to_string_pretty(&bounded_small).unwrap(),
            serde_json::to_string_pretty(&serde_json::to_value(&small).unwrap()).unwrap()
        );
        assert!(bounded_small.get("document_omitted").is_none());
    }
}
