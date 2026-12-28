//! Append-only transactional session trajectory (DAG).
//!
//! # Design note - relationship to the upstream reference
//!
//! The reference implementation (`deepseek-harness`, TypeScript) is a **flat,
//! seq-addressed append-only event log**: it has no DAG, no state hashing, no
//! rollback, and no re-execution replay. Its fork is a slice of the event array
//! plus synthetic closers.
//!
//! This module implements the *behaviors* the Vibe Assembly wave requires -
//! branching trajectories, verifiable state, rollback and replay - rather than
//! claiming to port code that does not exist upstream. Concretely it adds:
//!
//! * a real DAG: nodes carry `parents: Vec<NodeId>`, so a node may join several
//!   branches (a true merge, not just a range replace);
//! * per-node state hashing, so drift is detectable rather than assumed;
//! * `rollback_to`, which is distinct from `fork` (no new branch is created);
//! * `replay`, which folds stored events forward without re-executing tools,
//!   mirroring the upstream's "reuse stored results" property.
//!
//! Every mutation is transactional: nodes are only visible once `commit` runs,
//! mirroring the upstream's flush-before-side-effect checkpoint policy.

use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashSet};

/// FNV-1a 64-bit. Deterministic, dependency-free, and adequate for integrity
/// checks over content we control. Not a cryptographic hash - collision
/// resistance against a *hostile* editor is out of scope; this detects
/// accidental drift.
pub fn fnv1a64(bytes: &[u8]) -> u64 {
    const OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
    const PRIME: u64 = 0x0000_0100_0000_01b3;
    let mut hash = OFFSET;
    for b in bytes {
        hash ^= u64::from(*b);
        hash = hash.wrapping_mul(PRIME);
    }
    hash
}

pub fn hash_str(s: &str) -> u64 {
    fnv1a64(s.as_bytes())
}

pub type NodeId = u64;

/// Bounds for a parsed session (ADR-211): a checkpoint file is
/// byte-capped by its reader, but millions of tiny nodes — or
/// one node listing millions of parents, whose duplicate check
/// is quadratic — still hang resume. Real trajectories carry
/// far fewer nodes and merge parents than these caps.
pub const SESSION_MAX_NODES: usize = 100_000;
pub const SESSION_MAX_PARENTS: usize = 64;

/// What kind of trajectory entry a node represents.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
pub enum NodeKind {
    /// A user or system instruction.
    Prompt { role: String, text: String },
    /// A model response.
    Thought { text: String },
    /// An attempted tool or patch invocation.
    ToolCall { name: String, arguments: String },
    /// The result of a tool invocation.
    Observation { text: String },
    /// A patch applied through the patcher.
    Patch { path: String, summary: String },
    /// A verification outcome (compile, test, judge).
    Verification { passed: bool, detail: String },
    /// An explicit branch point marker.
    Fork { reason: String },
    /// A compacted summary replacing a range of intermediate nodes on the surface.
    Compacted {
        start: NodeId,
        end: NodeId,
        summary: String,
    },
}

impl NodeKind {
    pub fn label(&self) -> &'static str {
        match self {
            NodeKind::Prompt { .. } => "prompt",
            NodeKind::Thought { .. } => "thought",
            NodeKind::ToolCall { .. } => "tool_call",
            NodeKind::Observation { .. } => "observation",
            NodeKind::Patch { .. } => "patch",
            NodeKind::Verification { .. } => "verification",
            NodeKind::Fork { .. } => "fork",
            NodeKind::Compacted { .. } => "compacted",
        }
    }
}

/// An immutable trajectory node.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Node {
    pub id: NodeId,
    /// Zero or more parents. More than one makes this a merge point.
    pub parents: Vec<NodeId>,
    pub kind: NodeKind,
    /// Hash over this node's own content - detects tampering with a stored log.
    pub content_hash: u64,
    /// Hash over the full ancestry state, so a reordered or dropped ancestor
    /// changes every descendant's hash.
    pub state_hash: u64,
    /// Micro-dollar cost telemetry ingested from Vibe Router (`X-VR-Cost-Micros`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cost_micros: Option<u64>,
    /// Latency telemetry ingested from Vibe Router (`X-VR-Latency-Ms`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub latency_ms: Option<u64>,
    /// Deterministic anti-slop verification hash recorded on verified checkpoints.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub judge_verified_hash: Option<u64>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SessionError {
    UnknownNode(NodeId),
    DuplicateNode(NodeId),
    /// A node references a parent that does not exist.
    MissingParent(NodeId),
    /// `rollback`/`replay` to a node that is not on the current branch.
    NotOnCurrentPath(NodeId),
    /// The recorded ancestry hash does not match a recomputation - the log was
    /// modified out of band.
    IntegrityViolation {
        node: NodeId,
        expected: u64,
        actual: u64,
    },
    /// A node was committed with no parents and no prior head (empty session).
    EmptySession,
    /// ADR-350: a fork stated an empty reason; the branch
    /// would record no cause instead of the default.
    EmptyForkReason,
    /// ADR-350: a compaction stated an empty summary; the
    /// range would be replaced with nothing.
    EmptyCompactionSummary,
    /// Compaction range does not correspond to a valid forward slice.
    InvalidCompactionRange {
        start: NodeId,
        end: NodeId,
    },
    /// ADR-372: a staged node past the first states no
    /// parents; one trajectory has one root, and the loader
    /// refuses a second root as corrupt.
    SecondRoot(NodeId),
    /// ADR-372: a staged node lists one parent twice; the
    /// loader refuses a repeated parent as corrupt.
    DuplicateParent {
        node: NodeId,
        parent: NodeId,
    },
    /// ADR-372: a staged node lists more parents than the
    /// loader cap allows.
    TooManyParents {
        node: NodeId,
        parents: usize,
    },
    /// ADR-372: committing the staged batch would pass the
    /// loader node cap, so the checkpoint would refuse to
    /// load the session commit just built.
    NodeCapExceeded {
        committed: usize,
        staged: usize,
    },
    /// ADR-372: fork was asked to branch while nodes are
    /// staged; committing them under the fork's name would
    /// move work the caller never committed.
    PendingNodesStaged(usize),
    /// ADR-373: a staged node states a kind shape the
    /// checkpoint loader refuses as corrupt (ADR-307), or
    /// a judge hash was recorded on a failed verification;
    /// committing or recording it would build a session
    /// its own checkpoint refuses to load.
    InvalidNodeKind {
        node: NodeId,
        reason: &'static str,
    },
    /// JSONL parse error.
    JsonlParseError(String),
}

impl std::fmt::Display for SessionError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            SessionError::UnknownNode(id) => write!(f, "unknown node {id}"),
            SessionError::DuplicateNode(id) => write!(f, "duplicate node {id}"),
            SessionError::MissingParent(id) => write!(f, "missing parent {id}"),
            SessionError::NotOnCurrentPath(id) => {
                write!(f, "node {id} is not on the current branch")
            }
            SessionError::IntegrityViolation {
                node,
                expected,
                actual,
            } => write!(
                f,
                "integrity violation at node {node}: expected state hash {expected:#018x}, got {actual:#018x}"
            ),
            SessionError::EmptySession => write!(f, "session has no committed nodes"),
            SessionError::EmptyForkReason => {
                write!(f, "fork reason is empty; state why the branch forks")
            }
            SessionError::EmptyCompactionSummary => write!(
                f,
                "compaction summary is empty; the summary replaces the range, state what it held"
            ),
            SessionError::InvalidCompactionRange { start, end } => {
                write!(f, "invalid compaction range from node {start} to {end}")
            }
            SessionError::SecondRoot(id) => {
                write!(f, "node {id} is a second root; one trajectory has one root")
            }
            SessionError::DuplicateParent { node, parent } => {
                write!(f, "node {node} lists parent {parent} twice")
            }
            SessionError::TooManyParents { node, parents } => {
                write!(
                    f,
                    "node {node} lists {parents} parents, over the {SESSION_MAX_PARENTS} cap"
                )
            }
            SessionError::NodeCapExceeded { committed, staged } => {
                write!(
                    f,
                    "committing {staged} staged node(s) onto {committed} committed \
                     would pass the {SESSION_MAX_NODES}-node session cap; refusing \
                     the whole batch"
                )
            }
            SessionError::PendingNodesStaged(count) => {
                write!(
                    f,
                    "{count} node(s) are staged but not committed; commit or \
                     discard them before forking"
                )
            }
            SessionError::InvalidNodeKind { node, reason } => {
                write!(f, "node {node} states an invalid kind shape: {reason}")
            }
            SessionError::JsonlParseError(err) => write!(f, "JSONL parse error: {err}"),
        }
    }
}

impl std::error::Error for SessionError {}

/// An append-only transactional session trajectory.
#[derive(Debug, Clone)]
pub struct Session {
    nodes: BTreeMap<NodeId, Node>,
    /// Nodes staged but not yet visible. Mirrors the upstream's flush-before-
    /// side-effect policy: work is not durable until committed.
    pending: Vec<Node>,
    next_id: NodeId,
    head: Option<NodeId>,
    /// Set when a `fork` or `rollback` moves the head backwards, so the next
    /// committed node starts a branch rather than extending the old one.
    detached: bool,
    /// ADR-508: the label each legacy label-only node was
    /// loaded with, so `to_jsonl` writes that node back in
    /// the exact legacy shape it read. Writing it as a
    /// modern Thought node instead minted a checkpoint
    /// whose stored hashes the loader then refused, so any
    /// persist beside a legacy trajectory corrupted it.
    legacy_labels: BTreeMap<NodeId, String>,
}

impl Default for Session {
    fn default() -> Self {
        // Not the derived default: that left next_id at 0, so a
        // desktop session started from the load fallback minted
        // an id-0 root the writer's id space never stated.
        Self::new()
    }
}

impl Session {
    pub fn new() -> Self {
        Self {
            nodes: BTreeMap::new(),
            pending: Vec::new(),
            next_id: 1,
            head: None,
            detached: false,
            legacy_labels: BTreeMap::new(),
        }
    }

    pub fn head(&self) -> Option<NodeId> {
        self.head
    }

    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    pub fn get(&self, id: NodeId) -> Option<&Node> {
        self.nodes.get(&id)
    }

    pub fn contains(&self, id: NodeId) -> bool {
        self.nodes.contains_key(&id)
    }

    /// Every committed node, in id order.
    pub fn nodes(&self) -> impl Iterator<Item = &Node> {
        self.nodes.values()
    }

    /// The ancestry of `id`, root first and `id` last,
    /// inclusive. A merge node states every ancestor, not
    /// only its first-parent chain.
    pub fn path_to(&self, id: NodeId) -> Result<Vec<NodeId>, SessionError> {
        if !self.nodes.contains_key(&id) {
            return Err(SessionError::UnknownNode(id));
        }
        // ADR-510: the walk used to collect parents
        // depth-first and reverse the collection, so a
        // merge node's ancestry came back scrambled (the
        // root second, one branch interleaved into the
        // other) and current_path, replay, the context
        // surface, and rollback-to-verified all read that
        // order. Parents always carry smaller ids than
        // their children (commit binds a parent already
        // committed or staged earlier, and the loader binds
        // ascending ids over parents already in the DAG),
        // so id order is the topological order the record
        // states: root first, head last.
        let mut ancestry = vec![id];
        let mut cursor = self.nodes[&id].parents.clone();
        let mut seen = HashSet::new();
        seen.insert(id);
        while let Some(parent) = cursor.pop() {
            if !seen.insert(parent) {
                continue; // shared ancestor, or a malformed cycle
            }
            let node = self
                .nodes
                .get(&parent)
                .ok_or(SessionError::MissingParent(parent))?;
            ancestry.push(parent);
            cursor.extend(node.parents.iter().copied());
        }
        ancestry.sort_unstable();
        Ok(ancestry)
    }

    /// The current branch: root → head, every ancestor of
    /// the head in id order.
    pub fn current_path(&self) -> Result<Vec<NodeId>, SessionError> {
        match self.head {
            Some(head) => self.path_to(head),
            None => Ok(Vec::new()),
        }
    }

    /// Stage a node as a child of `head`. Nothing is visible until `commit`.
    pub fn push(&mut self, kind: NodeKind) -> NodeId {
        let id = self.next_id;
        self.next_id += 1;

        let parents: Vec<NodeId> = match self.head {
            Some(h) => vec![h],
            None => Vec::new(),
        };
        self.pending.push(Node {
            id,
            parents,
            kind,
            content_hash: 0,
            state_hash: 0,
            cost_micros: None,
            latency_ms: None,
            judge_verified_hash: None,
        });
        self.detached = false;
        id
    }

    /// Stage a node with explicit parents, creating a merge point.
    pub fn push_merging(&mut self, parents: Vec<NodeId>, kind: NodeKind) -> NodeId {
        let id = self.next_id;
        self.next_id += 1;
        self.pending.push(Node {
            id,
            parents,
            kind,
            content_hash: 0,
            state_hash: 0,
            cost_micros: None,
            latency_ms: None,
            judge_verified_hash: None,
        });
        self.detached = false;
        id
    }

    /// Discard staged nodes without committing.
    pub fn discard_pending(&mut self) {
        // Roll the id counter back so a discarded attempt
        // leaves no gap. ADR-372: the counter was read after
        // clearing, so it never rolled back and every
        // discarded attempt left a permanent id gap.
        if let Some(first) = self.pending.iter().map(|n| n.id).min() {
            self.next_id = first;
        }
        self.pending.clear();
    }

    fn compute_content_hash(node: &Node) -> u64 {
        let mut buf = String::new();
        buf.push_str(node.kind.label());
        buf.push('\u{1f}');
        buf.push_str(&format!("{:?}", node.parents));
        match &node.kind {
            NodeKind::Prompt { role, text } => {
                buf.push_str(role);
                buf.push('\u{1e}');
                buf.push_str(text);
            }
            NodeKind::Thought { text } | NodeKind::Observation { text } => buf.push_str(text),
            NodeKind::Patch { path, summary } => {
                buf.push_str(path);
                buf.push('\u{1e}');
                buf.push_str(summary);
            }
            NodeKind::ToolCall { name, arguments } => {
                buf.push_str(name);
                buf.push('\u{1e}');
                buf.push_str(arguments);
            }
            NodeKind::Verification { passed, detail } => {
                buf.push_str(if *passed { "pass" } else { "fail" });
                buf.push('\u{1e}');
                buf.push_str(detail);
            }
            NodeKind::Fork { reason } => buf.push_str(reason),
            NodeKind::Compacted {
                start,
                end,
                summary,
            } => {
                buf.push_str(&format!("{start}..{end}"));
                buf.push('\u{1e}');
                buf.push_str(summary);
            }
        }
        hash_str(&buf)
    }

    /// Make every staged node visible and advance the head.
    pub fn commit(&mut self) -> Result<Vec<NodeId>, SessionError> {
        if self.pending.is_empty() {
            return Ok(Vec::new());
        }
        // ADR-372: judge the whole staged batch before any
        // node lands. Inserting one by one and returning on
        // the first bad node left the earlier nodes committed
        // and the head moved while the caller read an error,
        // and the node and parent caps bound only the loader,
        // so commit could build a session its own checkpoint
        // refused to load. A refused batch stays staged, so
        // the caller can discard it and retry; the committed
        // trajectory and the head do not move.
        if self.nodes.len() + self.pending.len() > SESSION_MAX_NODES {
            return Err(SessionError::NodeCapExceeded {
                committed: self.nodes.len(),
                staged: self.pending.len(),
            });
        }
        // Only staged ids need a set: committed parents and
        // duplicates answer from the node map directly, so a
        // one-node commit stays O(parents), not O(session).
        let mut staged_ids: std::collections::HashSet<NodeId> =
            std::collections::HashSet::with_capacity(self.pending.len());
        for (index, node) in self.pending.iter().enumerate() {
            if self.nodes.contains_key(&node.id) || staged_ids.contains(&node.id) {
                return Err(SessionError::DuplicateNode(node.id));
            }
            // Only the very first node may state no parents.
            // A root stating a parent falls to the
            // missing-parent refusal below, which names it.
            let is_root = self.nodes.is_empty() && index == 0;
            if !is_root && node.parents.is_empty() {
                return Err(SessionError::SecondRoot(node.id));
            }
            if node.parents.len() > SESSION_MAX_PARENTS {
                return Err(SessionError::TooManyParents {
                    node: node.id,
                    parents: node.parents.len(),
                });
            }
            for (parent_index, parent) in node.parents.iter().enumerate() {
                if node.parents[..parent_index].contains(parent) {
                    return Err(SessionError::DuplicateParent {
                        node: node.id,
                        parent: *parent,
                    });
                }
                if !self.nodes.contains_key(parent) && !staged_ids.contains(parent) {
                    return Err(SessionError::MissingParent(*parent));
                }
            }
            // ADR-373: judge the ADR-307 kind shapes here,
            // where the batch can still refuse whole. The
            // loader judges them at load, so a fork root or
            // merge, a multi-token prompt role or tool
            // name, a blank patch path, or a compaction
            // range over nodes not already in the DAG used
            // to commit into a checkpoint that then refused
            // to load. An empty fork reason or compaction
            // summary refuses here as at the named writers
            // (ADR-350). A compaction range may name
            // earlier staged nodes: they land before it in
            // file order, exactly as the loader reads them.
            let invalid = |reason: &'static str| SessionError::InvalidNodeKind {
                node: node.id,
                reason,
            };
            match &node.kind {
                NodeKind::Fork { reason } => {
                    if reason.trim().is_empty() {
                        return Err(SessionError::EmptyForkReason);
                    }
                    if node.parents.len() != 1 {
                        return Err(invalid("a fork marker branches from exactly one node"));
                    }
                }
                NodeKind::Prompt { role, .. }
                    if role.trim().is_empty() || role.chars().any(char::is_whitespace) =>
                {
                    return Err(invalid("a prompt role is one token"));
                }
                NodeKind::ToolCall { name, .. }
                    if name.trim().is_empty() || name.chars().any(char::is_whitespace) =>
                {
                    return Err(invalid("a tool-call name is one token"));
                }
                // ADR-591: a patch node states the confined
                // workspace-relative path its writer wrote
                // (ADR-590 residual), never an escape.
                NodeKind::Patch { path, .. } if !crate::stated_write_path_binds(path) => {
                    return Err(invalid("a patch node states its workspace-relative path"));
                }
                NodeKind::Compacted {
                    start,
                    end,
                    summary,
                } => {
                    if summary.trim().is_empty() {
                        return Err(SessionError::EmptyCompactionSummary);
                    }
                    let in_dag =
                        |id: &NodeId| self.nodes.contains_key(id) || staged_ids.contains(id);
                    if start > end || !in_dag(start) || !in_dag(end) {
                        return Err(invalid(
                            "a compaction range covers nodes already in the DAG",
                        ));
                    }
                }
                _ => {}
            }
            staged_ids.insert(node.id);
        }
        let staged = std::mem::take(&mut self.pending);
        let mut committed = Vec::with_capacity(staged.len());

        for mut node in staged {
            node.content_hash = Self::compute_content_hash(&node);

            // State hash folds in the parents' state hashes, so any change to
            // ancestry invalidates every descendant.
            let mut acc = node.content_hash;
            for parent in &node.parents {
                acc = fnv1a64(&acc.to_le_bytes());
                acc ^= self.nodes[parent].state_hash;
                acc = acc.wrapping_mul(0x100_0000_01b3);
            }
            node.state_hash = acc;

            let id = node.id;
            self.nodes.insert(id, node);
            self.head = Some(id);
            committed.push(id);
        }
        Ok(committed)
    }

    /// Create a new branch from `at`, leaving this session's head on the new
    /// branch. History up to `at` is shared, not copied.
    pub fn fork(&mut self, at: NodeId, reason: &str) -> Result<NodeId, SessionError> {
        // ADR-350: an empty stated reason records a branch
        // with no cause; refuse instead of writing it.
        if reason.trim().is_empty() {
            return Err(SessionError::EmptyForkReason);
        }
        if !self.nodes.contains_key(&at) {
            return Err(SessionError::UnknownNode(at));
        }
        // ADR-372: fork commits its marker through the staged
        // batch, so forking beside staged nodes committed
        // them too and returned the first staged id as the
        // marker. Refuse until the caller commits or discards
        // them; nothing moves.
        if !self.pending.is_empty() {
            return Err(SessionError::PendingNodesStaged(self.pending.len()));
        }
        let marker = NodeKind::Fork {
            reason: reason.to_string(),
        };
        let previous_head = self.head;
        self.head = Some(at);
        let id = self.push(marker);
        if let Err(error) = self.commit() {
            // The marker stays staged for discard; the head
            // returns to where the caller left it.
            self.head = previous_head;
            return Err(error);
        }
        self.detached = true;
        Ok(id)
    }

    /// Move the head back to `at` **without** creating a branch marker. The
    /// nodes after `at` remain in the log; the next `push` starts a new branch
    /// that still references `at`.
    pub fn rollback(&mut self, at: NodeId) -> Result<(), SessionError> {
        if !self.nodes.contains_key(&at) {
            return Err(SessionError::UnknownNode(at));
        }
        self.head = Some(at);
        self.detached = true;
        Ok(())
    }

    /// The last node on the current path whose verification passed - the
    /// safe place to resume from after a dead end.
    pub fn last_verified(&self) -> Result<Option<NodeId>, SessionError> {
        let path = self.current_path()?;
        Ok(path.iter().rev().copied().find(|id| {
            matches!(
                self.nodes[id].kind,
                NodeKind::Verification { passed: true, .. }
            )
        }))
    }

    /// Roll back to the last verified node, or to the root if none exists.
    pub fn rollback_to_last_verified(&mut self) -> Result<Option<NodeId>, SessionError> {
        match self.last_verified()? {
            Some(id) => {
                self.rollback(id)?;
                Ok(Some(id))
            }
            None => {
                // No verification on this path - rewind to the first node.
                let path = self.current_path()?;
                if let Some(root) = path.first().copied() {
                    self.rollback(root)?;
                    Ok(Some(root))
                } else {
                    Ok(None)
                }
            }
        }
    }

    /// Fold the stored trajectory forward from `from` to the head, returning
    /// the ordered labels. No tool is re-executed - results are reused, which
    /// is the upstream's defining property.
    pub fn replay(&self, from: Option<NodeId>) -> Result<Vec<String>, SessionError> {
        let path = self.current_path()?;
        let start = match from {
            Some(id) => {
                if !self.nodes.contains_key(&id) {
                    return Err(SessionError::UnknownNode(id));
                }
                let pos = path
                    .iter()
                    .position(|p| *p == id)
                    .ok_or(SessionError::NotOnCurrentPath(id))?;
                pos
            }
            None => 0,
        };
        Ok(path[start..]
            .iter()
            .map(|id| self.nodes[id].kind.label().to_string())
            .collect())
    }

    /// Recompute every state hash and compare against what was recorded.
    /// Detects out-of-band edits to the log.
    pub fn verify_integrity(&self) -> Result<(), SessionError> {
        for node in self.nodes.values() {
            // ADR-508: a legacy label-only node's hashes are
            // unverified by design (ADR-238), exactly as the
            // loader states; recomputing them here failed
            // every legacy trajectory the loader accepted.
            // A modern descendant still verifies against the
            // legacy node's stored state hash below.
            if self.legacy_labels.contains_key(&node.id) {
                continue;
            }
            let content = Self::compute_content_hash(node);
            if content != node.content_hash {
                return Err(SessionError::IntegrityViolation {
                    node: node.id,
                    expected: content,
                    actual: node.content_hash,
                });
            }
            let mut acc = content;
            for parent in &node.parents {
                acc = fnv1a64(&acc.to_le_bytes());
                acc ^= self
                    .nodes
                    .get(parent)
                    .ok_or(SessionError::MissingParent(*parent))?
                    .state_hash;
                acc = acc.wrapping_mul(0x100_0000_01b3);
            }
            if acc != node.state_hash {
                return Err(SessionError::IntegrityViolation {
                    node: node.id,
                    expected: acc,
                    actual: node.state_hash,
                });
            }
        }
        Ok(())
    }

    /// Children of `id`, in id order.
    pub fn children_of(&self, id: NodeId) -> Vec<NodeId> {
        self.nodes
            .values()
            .filter(|n| n.parents.contains(&id))
            .map(|n| n.id)
            .collect()
    }

    /// Return the active branch as a `ContextSurface`.
    pub fn context_surface(&self) -> Result<ContextSurface, SessionError> {
        let path = self.current_path()?;
        let mut surface = ContextSurface::default();
        for id in path {
            let node = self
                .nodes
                .get(&id)
                .ok_or(SessionError::UnknownNode(id))?
                .clone();
            // ADR-509: a recorded Compacted node collapses
            // its range on the surface it is read back
            // into. Building the surface from every path
            // node, Compacted node included, re-expanded
            // the history the compaction claimed to
            // collapse, so a persisted compaction silently
            // never happened and prompt context kept paying
            // for the full range beside its summary. A
            // range that states no boundary on the surface
            // built so far (inside an earlier summary, or
            // off this branch) refuses through
            // compact_range instead of certifying a surface
            // the record does not bind.
            match &node.kind {
                NodeKind::Compacted {
                    start,
                    end,
                    summary,
                } => surface.compact_range(*start, *end, summary)?,
                _ => surface.items.push(SurfaceItem::Node(node)),
            }
        }
        Ok(surface)
    }

    /// Return the active branch already compacted to the configured budget.
    /// The DAG itself is never mutated - only the returned view is collapsed.
    pub fn context_surface_with_budget(
        &self,
        config: &ContextWindowConfig,
    ) -> Result<(ContextSurface, usize), SessionError> {
        let mut surface = self.context_surface()?;
        let compacted = surface.auto_compact_to_budget(config.budget_tokens());
        Ok((surface, compacted))
    }

    /// Record cost and latency telemetry on an existing node.
    pub fn record_telemetry(
        &mut self,
        id: NodeId,
        cost_micros: Option<u64>,
        latency_ms: Option<u64>,
    ) -> Result<(), SessionError> {
        // ADR-508: the legacy label-only shape carries no
        // telemetry fields; recording them built a
        // checkpoint that either dropped them or refused
        // to load. Refuse before recording.
        if self.legacy_labels.contains_key(&id) {
            return Err(SessionError::InvalidNodeKind {
                node: id,
                reason: "a legacy label-only node carries no telemetry",
            });
        }
        let node = self
            .nodes
            .get_mut(&id)
            .ok_or(SessionError::UnknownNode(id))?;
        if cost_micros.is_some() {
            node.cost_micros = cost_micros;
        }
        if latency_ms.is_some() {
            node.latency_ms = latency_ms;
        }
        Ok(())
    }

    /// Record a deterministic judge_verified_hash on an existing node.
    pub fn record_judge_verified(
        &mut self,
        id: NodeId,
        verified_hash: u64,
    ) -> Result<(), SessionError> {
        // ADR-373: the loader refuses a failed
        // verification carrying a judge-verified hash
        // (ADR-307: it read as verified in the desktop
        // DAG), so recording one built a checkpoint that
        // refused to load. Refuse before recording; a
        // passed verification and other kinds keep the
        // hash the loader allows them.
        if self.legacy_labels.contains_key(&id) {
            return Err(SessionError::InvalidNodeKind {
                node: id,
                reason: "a legacy label-only node carries no judge-verified hash",
            });
        }
        let node = self.nodes.get(&id).ok_or(SessionError::UnknownNode(id))?;
        if matches!(node.kind, NodeKind::Verification { passed: false, .. }) {
            return Err(SessionError::InvalidNodeKind {
                node: id,
                reason: "a failed verification carries no judge-verified hash",
            });
        }
        let node = self
            .nodes
            .get_mut(&id)
            .ok_or(SessionError::UnknownNode(id))?;
        node.judge_verified_hash = Some(verified_hash);
        Ok(())
    }

    /// Sum of all recorded cost_micros in this session.
    pub fn total_cost_micros(&self) -> u64 {
        self.nodes
            .values()
            .filter_map(|n| n.cost_micros)
            .fold(0u64, u64::saturating_add)
    }

    /// Sum of all recorded latency_ms in this session.
    pub fn total_latency_ms(&self) -> u64 {
        self.nodes
            .values()
            .filter_map(|n| n.latency_ms)
            .fold(0u64, u64::saturating_add)
    }

    /// Serialize to a JSONL-compatible string: one node per line.
    /// Uses strict RFC-8259 escaping via serde_json to ensure arbitrary payloads
    /// with nested braces, quotes, Windows CRLF, and Unicode round-trip cleanly.
    pub fn to_jsonl(&self) -> String {
        let mut out = String::new();
        for node in self.nodes.values() {
            // ADR-508: a legacy node writes back in the
            // label-only shape it was read in, with its
            // stored hashes; the modern shape would state
            // a Thought whose hashes never verify.
            let line = match self.legacy_labels.get(&node.id) {
                Some(label) => serde_json::to_string(&serde_json::json!({
                    "id": node.id,
                    "parents": node.parents,
                    "label": label,
                    "content_hash": node.content_hash,
                    "state_hash": node.state_hash,
                })),
                None => serde_json::to_string(node),
            };
            if let Ok(line) = line {
                out.push_str(&line);
                out.push('\n');
            }
        }
        // ADR-508: a head behind the last node (a rollback)
        // states itself as one trailing head line. Without
        // it the loader headed the trajectory at its last
        // node, so a persisted rollback silently never
        // happened. A head at the last node is the shape
        // every checkpoint already states and stays
        // unstated, so ordinary checkpoints are unchanged.
        if let (Some(head), Some(last)) = (self.head, self.nodes.keys().next_back()) {
            if head != *last {
                out.push_str(&format!("{{\"head\":{head}}}\n"));
            }
        }
        out
    }

    /// Parse the `to_jsonl` form back.
    ///
    /// Two line shapes, chosen by structure, never by parse
    /// failure (ADR-238): a line carrying `kind` is a modern
    /// node and must deserialize and verify exactly, and a
    /// line without it must be the exact legacy label-only
    /// shape the initial writer emitted. The old fallback ran
    /// substring field extraction on any line the strict
    /// parser rejected, so a modern node with a broken `kind`
    /// plus an injected `label` (or even non-JSON text
    /// carrying the field spellings) loaded with its hashes
    /// unverified, and a non-integer parent was silently
    /// dropped, rewriting the ancestry.
    pub fn from_jsonl(raw: &str) -> Result<Session, SessionError> {
        let mut session = Session::new();
        // ADR-508: the trailing head line binds only as the
        // last stated line, so the stated lines are judged
        // with their position known.
        let stated: Vec<&str> = raw
            .lines()
            .map(str::trim)
            .filter(|line| !line.is_empty())
            .collect();

        for (index, line) in stated.iter().enumerate() {
            let line = *line;
            let value: serde_json::Value = serde_json::from_str(line).map_err(|e| {
                SessionError::JsonlParseError(format!("session line is not JSON: {e}"))
            })?;
            // ADR-251: this line parses through a free-form
            // value first, so every repeated key last-wins
            // before the typed node and its integrity hashes
            // are checked: a first `id`/`kind`/content copy
            // was invisible to the loader while a reader of
            // the raw checkpoint saw it. A repeated key
            // refuses the line, modern and legacy alike.
            if crate::envelope::has_duplicate_keys(line) {
                return Err(SessionError::JsonlParseError(
                    "session line repeats a JSON object key (duplicate keys); refusing to load it"
                        .to_string(),
                ));
            }
            let Some(object) = value.as_object() else {
                return Err(SessionError::JsonlParseError(
                    "session line is not a JSON object; refusing to load it".to_string(),
                ));
            };
            // ADR-508: one trailing `{"head":<id>}` line
            // states a rolled-back head. It binds only as
            // the last stated line, over nodes already in
            // the DAG, and never restates the last node
            // (the writer leaves that head unstated); any
            // other stated head is a shape no writer left
            // and refuses instead of heading the trajectory
            // somewhere the record does not bind.
            if object.len() == 1 && object.contains_key("head") {
                let refuse = |why: &str| {
                    SessionError::JsonlParseError(format!(
                        "session head line {why}; refusing to load it"
                    ))
                };
                if index + 1 != stated.len() {
                    return Err(refuse("is not the last stated line"));
                }
                let Some(head) = object["head"].as_u64() else {
                    return Err(refuse("states no node id"));
                };
                if !session.nodes.contains_key(&head) {
                    return Err(refuse(&format!("states head {head}, no such node")));
                }
                if session.nodes.keys().next_back() == Some(&head) {
                    return Err(refuse(&format!(
                        "restates head {head}, the last node the writer leaves unstated"
                    )));
                }
                session.head = Some(head);
                session.detached = true;
                continue;
            }
            // The node cap binds node lines; the trailing
            // head line above is not a node (ADR-508).
            if session.nodes.len() >= SESSION_MAX_NODES {
                return Err(SessionError::JsonlParseError(format!(
                    "session carries over {SESSION_MAX_NODES} nodes; refusing to load it"
                )));
            }
            // ADR-508: remember the legacy label so the
            // node writes back in its stated shape.
            let legacy_label = if object.contains_key("kind") {
                None
            } else {
                object
                    .get("label")
                    .and_then(|label| label.as_str())
                    .map(str::to_string)
            };
            let (node, verify) = if object.contains_key("kind") {
                let node: Node = serde_json::from_value(value).map_err(|e| {
                    SessionError::JsonlParseError(format!(
                        "modern session node does not parse: {e}"
                    ))
                })?;
                (node, true)
            } else {
                (parse_legacy_node(object)?, false)
            };
            // ADR-307: hashes bind content, not shape. The
            // writer mints ids from 1 in ascending file order
            // (to_jsonl walks the id map), exactly one root,
            // fork markers as a single-parent child, compaction
            // ranges over nodes already in the DAG, single-token
            // prompt roles and tool names, a named patch path,
            // and a judge hash only beside a verdict it does not
            // contradict. A checkpoint stating otherwise is
            // corrupt or hand-edited, however coherent its
            // hashes: a second root silently orphaned the first
            // trajectory on resume, and a judge hash on a failed
            // verification read as verified in the desktop DAG.
            let shape_refuse = |why: String| SessionError::JsonlParseError(why);
            if node.id == 0 && !session.nodes.is_empty() {
                // An id-0 root is the legacy desktop shape (the
                // derived Default minted it before ADR-307) and
                // stays loadable; id 0 anywhere else is outside
                // the writer's id space.
                return Err(shape_refuse(
                    "session node id 0 outside the root is outside the writer's id space; refusing"
                        .to_string(),
                ));
            }
            if session.nodes.is_empty() {
                if !node.parents.is_empty() {
                    return Err(shape_refuse(format!(
                        "first session node {} states parents {:?}; the trajectory root has none; refusing",
                        node.id, node.parents
                    )));
                }
            } else {
                if node.parents.is_empty() {
                    return Err(shape_refuse(format!(
                        "session node {} is a second root; one trajectory has one root; refusing",
                        node.id
                    )));
                }
                if let Some(previous) = session.head {
                    if node.id <= previous {
                        return Err(shape_refuse(format!(
                            "session node {} follows node {previous}; ids ascend in file order; refusing",
                            node.id
                        )));
                    }
                }
            }
            match &node.kind {
                // ADR-512: commit refuses an empty fork
                // reason or compaction summary (ADR-350);
                // the loader judged every other commit
                // shape but never these two, so a
                // hand-edited checkpoint with coherent
                // hashes stating a branch with no cause,
                // or a compaction replacing its range with
                // nothing, loaded clean.
                NodeKind::Fork { reason } if reason.trim().is_empty() => {
                    return Err(shape_refuse(format!(
                        "fork node {} states an empty reason; a fork marker states why the branch forks; refusing",
                        node.id
                    )));
                }
                NodeKind::Fork { .. } if node.parents.len() != 1 => {
                    return Err(shape_refuse(format!(
                        "fork node {} states {} parents; a fork marker branches from one node; refusing",
                        node.id,
                        node.parents.len()
                    )));
                }
                NodeKind::Prompt { role, .. }
                    if role.trim().is_empty() || role.chars().any(char::is_whitespace) =>
                {
                    return Err(shape_refuse(format!(
                        "prompt node {} states role `{role}`, not one token; refusing",
                        node.id
                    )));
                }
                NodeKind::ToolCall { name, .. }
                    if name.trim().is_empty() || name.chars().any(char::is_whitespace) =>
                {
                    return Err(shape_refuse(format!(
                        "tool-call node {} states name `{name}`, not one token; refusing",
                        node.id
                    )));
                }
                NodeKind::Patch { path, .. } if !crate::stated_write_path_binds(path) => {
                    return Err(shape_refuse(format!(
                        "patch node {} states path `{path}`, not a \
                         workspace-relative path; refusing",
                        node.id
                    )));
                }
                NodeKind::Compacted { summary, .. } if summary.trim().is_empty() => {
                    return Err(shape_refuse(format!(
                        "compacted node {} states an empty summary; the summary replaces its range, state what it held; refusing",
                        node.id
                    )));
                }
                NodeKind::Compacted { start, end, .. }
                    if start > end
                        || !session.nodes.contains_key(start)
                        || !session.nodes.contains_key(end) =>
                {
                    return Err(shape_refuse(format!(
                        "compacted node {} states range {start}..{end} over nodes not already in the DAG; refusing",
                        node.id
                    )));
                }
                NodeKind::Verification { passed: false, .. }
                    if node.judge_verified_hash.is_some() =>
                {
                    return Err(shape_refuse(format!(
                        "verification node {} failed yet carries a judge-verified hash; refusing",
                        node.id
                    )));
                }
                _ => {}
            }
            if node.parents.len() > SESSION_MAX_PARENTS {
                return Err(SessionError::JsonlParseError(format!(
                    "node {} lists {} parents, over the {SESSION_MAX_PARENTS} cap; refusing",
                    node.id,
                    node.parents.len()
                )));
            }
            if session.nodes.contains_key(&node.id) {
                return Err(SessionError::DuplicateNode(node.id));
            }
            for (index, parent) in node.parents.iter().enumerate() {
                if node.parents[..index].contains(parent) {
                    return Err(SessionError::JsonlParseError(format!(
                        "node {} lists parent {parent} twice",
                        node.id
                    )));
                }
                if !session.nodes.contains_key(parent) {
                    return Err(SessionError::MissingParent(*parent));
                }
            }
            if verify {
                // Integrity is verified on load (ADR-182), not
                // only when a caller remembers to ask: a
                // checkpoint edited out of band used to resume
                // with the edited trajectory and stale hashes.
                // Legacy lines keep their stored hashes
                // unverified (their hash input is not the
                // modern node shape); a modern descendant still
                // verifies against the stored parent state.
                let content = Self::compute_content_hash(&node);
                if content != node.content_hash {
                    return Err(SessionError::IntegrityViolation {
                        node: node.id,
                        expected: content,
                        actual: node.content_hash,
                    });
                }
                let mut acc = content;
                for parent in &node.parents {
                    acc = fnv1a64(&acc.to_le_bytes());
                    acc ^= session.nodes[parent].state_hash;
                    acc = acc.wrapping_mul(0x100_0000_01b3);
                }
                if acc != node.state_hash {
                    return Err(SessionError::IntegrityViolation {
                        node: node.id,
                        expected: acc,
                        actual: node.state_hash,
                    });
                }
            }
            let id = node.id;
            // u64::MAX used to overflow `id + 1` here: a
            // crafted checkpoint panicked the loader.
            let next = id.checked_add(1).ok_or_else(|| {
                SessionError::JsonlParseError(format!("node id {id} has no successor"))
            })?;
            session.next_id = session.next_id.max(next);
            session.head = Some(id);
            if let Some(label) = legacy_label {
                session.legacy_labels.insert(id, label);
            }
            session.nodes.insert(id, node);
        }
        Ok(session)
    }

    /// Labels of every node, in id order - the human-readable trajectory.
    pub fn kind_labels(&self) -> Vec<String> {
        self.nodes
            .values()
            .map(|n| n.kind.label().to_string())
            .collect()
    }

    /// Whether the head was moved backwards by fork/rollback.
    pub fn is_detached(&self) -> bool {
        self.detached
    }
}

/// The exact legacy line shape (ADR-238): the initial writer
/// emitted `id`, `parents`, `label`, `content_hash`, and
/// `state_hash`, with `label` one of the node-kind labels.
/// Anything else without a `kind` is not a legacy line and
/// refuses, instead of being substring-mined into a node.
fn parse_legacy_node(
    object: &serde_json::Map<String, serde_json::Value>,
) -> Result<Node, SessionError> {
    let refuse = |why: &str| {
        SessionError::JsonlParseError(format!(
            "session line is neither a modern node nor a legacy label line: {why}"
        ))
    };
    let mut keys: Vec<&str> = object.keys().map(String::as_str).collect();
    keys.sort_unstable();
    if keys != ["content_hash", "id", "label", "parents", "state_hash"] {
        return Err(refuse(
            "legacy lines carry exactly id, parents, label, content_hash, state_hash",
        ));
    }
    let u64_field = |key: &str| {
        object[key]
            .as_u64()
            .ok_or_else(|| refuse("legacy id and hashes are non-negative integers"))
    };
    let label = object["label"]
        .as_str()
        .ok_or_else(|| refuse("legacy label is a string"))?;
    if !matches!(
        label,
        "prompt"
            | "thought"
            | "tool_call"
            | "observation"
            | "patch"
            | "verification"
            | "fork"
            | "compacted"
    ) {
        return Err(refuse("legacy label is a node-kind label"));
    }
    let parents = object["parents"]
        .as_array()
        .ok_or_else(|| refuse("legacy parents is an array"))?
        .iter()
        .map(|parent| {
            parent
                .as_u64()
                .ok_or_else(|| refuse("legacy parents are non-negative integers"))
        })
        .collect::<Result<Vec<u64>, SessionError>>()?;
    Ok(Node {
        id: u64_field("id")?,
        parents,
        kind: NodeKind::Thought {
            text: label.to_string(),
        },
        content_hash: u64_field("content_hash")?,
        state_hash: u64_field("state_hash")?,
        cost_micros: None,
        latency_ms: None,
        judge_verified_hash: None,
    })
}

// ---- ContextSurface view layer ----------------------------------------------

/// Upstream durable constant for compacted prompt formatting (pi/packages/durable/src/harness/compaction.ts).
pub const SUMMARY_PREFIX: &str =
    "The conversation history before this point was compacted into the following summary:\n\n<summary>\n";
pub const SUMMARY_SUFFIX: &str = "\n</summary>";

/// An item on the context surface view.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "surface_type", rename_all = "snake_case")]
pub enum SurfaceItem {
    /// An uncompacted DAG node on the active branch.
    Node(Node),
    /// A compacted range of nodes represented as a summary.
    Summary {
        start: NodeId,
        end: NodeId,
        summary: String,
    },
}

impl SurfaceItem {
    pub fn id_range(&self) -> (NodeId, NodeId) {
        match self {
            SurfaceItem::Node(n) => (n.id, n.id),
            SurfaceItem::Summary { start, end, .. } => (*start, *end),
        }
    }
}

/// A compaction-aware view layer over the active DAG branch.
///
/// Keeps the underlying multi-parent DAG with 64-bit FNV-1a ancestry hashes
/// intact for full auditability, rollback, and replay, while providing a
/// collapsed context view for LLM prompt construction without mutating or
/// losing DAG nodes.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ContextSurface {
    pub items: Vec<SurfaceItem>,
}

/// Automatic context-window management policy.
///
/// Vibe Assembly compacts on its own: the user never has to click `/compact`.
/// The default watermark is 75% of the active model's window.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ContextWindowConfig {
    /// Model context window in tokens.
    pub window_tokens: usize,
    /// Fraction of the window at which compaction triggers (default 0.75).
    pub watermark: f64,
    /// Recent items that are never compacted away.
    pub keep_recent: usize,
}

impl Default for ContextWindowConfig {
    fn default() -> Self {
        Self {
            window_tokens: 128_000,
            watermark: 0.75,
            keep_recent: 8,
        }
    }
}

impl ContextWindowConfig {
    pub fn new(window_tokens: usize) -> Self {
        Self {
            window_tokens,
            ..Default::default()
        }
    }

    /// Token budget at the watermark (never below 1).
    pub fn budget_tokens(&self) -> usize {
        ((self.window_tokens as f64) * self.watermark).max(1.0) as usize
    }
}

/// A block of a modified file, pinned to the tail of the context surface so a
/// model can never edit a stale hash.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorkingSetBlock {
    pub hash: u64,
    pub start_line: usize,
    pub end_line: usize,
}

/// One file in the pinned working set.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorkingSetEntry {
    pub path: String,
    pub blocks: Vec<WorkingSetBlock>,
}

impl WorkingSetEntry {
    pub fn new(path: impl Into<String>) -> Self {
        Self {
            path: path.into(),
            blocks: Vec::new(),
        }
    }

    pub fn with_block(mut self, hash: u64, start_line: usize, end_line: usize) -> Self {
        self.blocks.push(WorkingSetBlock {
            hash,
            start_line,
            end_line,
        });
        self
    }
}

/// Render a large observation as a deterministic head/tail slice.
///
/// The full text is still stored in the immutable DAG node; this is only the
/// prompt-facing rendering. Thresholds: >80 lines or >4,000 bytes.
pub fn slice_observation(text: &str) -> String {
    const MAX_LINES: usize = 80;
    const MAX_BYTES: usize = 4_000;
    const EDGE_LINES: usize = 30;

    let lines: Vec<&str> = text.lines().collect();
    if lines.len() <= MAX_LINES && text.len() <= MAX_BYTES {
        return text.to_string();
    }
    if lines.len() <= EDGE_LINES * 2 {
        return text.to_string();
    }
    let head = lines[..EDGE_LINES].join("\n");
    let tail = lines[lines.len() - EDGE_LINES..].join("\n");
    let elided = lines.len() - EDGE_LINES * 2;
    format!("{head}\n[... elided {elided} lines ...]\n{tail}")
}

/// Classify a surface item for the compaction summary.
fn summarize_items(items: &[SurfaceItem]) -> String {
    use std::fmt::Write as _;
    let mut patches = 0usize;
    let mut verifications = 0usize;
    let mut failures = 0usize;
    let mut thoughts = 0usize;
    let mut summaries = 0usize;
    let mut paths: Vec<String> = Vec::new();
    let mut last_verified: Option<NodeId> = None;
    let (start, end) = items
        .first()
        .map(|i| i.id_range().0)
        .zip(items.last().map(|i| i.id_range().1))
        .unwrap_or((0, 0));

    for item in items {
        match item {
            SurfaceItem::Summary { .. } => summaries += 1,
            SurfaceItem::Node(node) => match &node.kind {
                NodeKind::Patch { path, .. } => {
                    patches += 1;
                    if !paths.contains(path) {
                        paths.push(path.clone());
                    }
                }
                NodeKind::Verification { passed, .. } => {
                    verifications += 1;
                    if *passed {
                        last_verified = Some(node.id);
                    } else {
                        failures += 1;
                    }
                }
                NodeKind::Thought { .. } => thoughts += 1,
                _ => {}
            },
        }
    }

    let mut out = String::new();
    let _ = write!(
        out,
        "Compacted {} earlier step(s) (nodes {start}–{end}): {patches} patch(es), \
         {verifications} verification(s) ({failures} failed), {thoughts} reasoning step(s)",
        items.len()
    );
    if summaries > 0 {
        let _ = write!(out, ", {summaries} previously compacted block(s)");
    }
    if !paths.is_empty() {
        let _ = write!(out, ". Files touched: {}", paths.join(", "));
    }
    match last_verified {
        Some(id) => {
            let _ = write!(out, ". Last verified node: {id}");
        }
        None => {
            let _ = write!(out, ". No verified node in this range");
        }
    }
    out.push('.');
    out
}

impl ContextSurface {
    /// Create a surface view directly from an ordered sequence of nodes on the active branch.
    pub fn from_nodes(nodes: Vec<Node>) -> Self {
        Self {
            items: nodes.into_iter().map(SurfaceItem::Node).collect(),
        }
    }

    /// Rough token estimate for the rendered surface: ~4 characters/token plus
    /// a small per-item overhead.
    pub fn estimate_tokens(&self) -> usize {
        let mut chars = 0usize;
        for item in &self.items {
            chars += match item {
                SurfaceItem::Summary { summary, .. } => summary.len(),
                SurfaceItem::Node(node) => match &node.kind {
                    NodeKind::Prompt { role, text } => role.len() + text.len(),
                    NodeKind::Thought { text } | NodeKind::Observation { text } => text.len(),
                    NodeKind::ToolCall { name, arguments } => name.len() + arguments.len(),
                    NodeKind::Patch { path, summary } => path.len() + summary.len(),
                    NodeKind::Verification { detail, .. } => detail.len(),
                    NodeKind::Fork { reason } => reason.len(),
                    NodeKind::Compacted { summary, .. } => summary.len(),
                },
            };
        }
        chars.div_ceil(4) + self.items.len() * 4
    }

    /// Whether the current surface has crossed the configured watermark.
    pub fn should_compact(&self, config: &ContextWindowConfig) -> bool {
        self.estimate_tokens() > config.budget_tokens()
    }

    /// Automatically collapse older verified steps and failed retry loops into
    /// structured summaries until the surface fits the budget.
    ///
    /// The underlying DAG is untouched: this only mutates the *view*. Returns
    /// the number of surface items removed (summaries replace ranges).
    pub fn auto_compact_to_budget(&mut self, budget_tokens: usize) -> usize {
        let before = self.items.len();
        if budget_tokens == 0 || self.items.len() < 3 {
            return 0;
        }

        // Pass 1 keeps the first item (the task prompt) and the most recent
        // steps. Pass 2 keeps progressively less so a single huge block can
        // still be brought under budget.
        for keep_recent in [8usize, 4, 1] {
            while self.estimate_tokens() > budget_tokens && self.items.len() > keep_recent + 1 {
                let end_idx = self.items.len().saturating_sub(keep_recent + 1);
                let start_idx = 1usize.min(end_idx);
                if end_idx <= start_idx {
                    break;
                }
                let summary = summarize_items(&self.items[start_idx..=end_idx]);
                let (start_node, _) = self.items[start_idx].id_range();
                let (_, end_node) = self.items[end_idx].id_range();
                if self.compact_range(start_node, end_node, &summary).is_err() {
                    break;
                }
            }
            if self.estimate_tokens() <= budget_tokens {
                break;
            }
        }
        before.saturating_sub(self.items.len())
    }

    /// Render observations with a head/tail slice while keeping reasoning
    /// traces out of subsequent prompts (`<think>` eviction).
    fn render_node_text(text: &str, slice: bool) -> String {
        let cleaned = va_core::router_client::strip_think_blocks(text);
        if slice {
            slice_observation(&cleaned)
        } else {
            cleaned
        }
    }

    /// Number of surface items (compacted summaries count as 1 item).
    pub fn len(&self) -> usize {
        self.items.len()
    }

    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }

    /// Render the surface into prompt context for an LLM.
    pub fn to_prompt_context(&self) -> String {
        self.render_with_working_set(&[])
    }

    /// Whether a thought is the engine's abort record
    /// (`abort: {reason}`, written when a planner action aborts).
    /// Marker-based by design (ADR-053): no refusal-text classifier.
    fn is_abort_thought(text: &str) -> bool {
        text.trim_start().starts_with("abort:")
    }

    /// Render the surface plus a pinned working-set tail.
    ///
    /// The tail is always last and contains fresh hashes + line ranges, so a
    /// model that compacts history still knows exactly which blocks are live.
    pub fn render_with_working_set(&self, working_set: &[WorkingSetEntry]) -> String {
        self.render_tail(working_set, false)
    }

    /// Render for a write-mode prompt (Boss plan, Code, Debug),
    /// excluding abort thoughts (ADR-053).
    ///
    /// The engine records every abort as a thought
    /// (`abort: {reason}`), and rendering those back into the next
    /// write prompt primes the model with its own previous
    /// refusals — live, the SESSION CONTEXT carried two
    /// `[thought]: abort: No TASK specification was included...`
    /// lines and the model refused again in the same words. The
    /// recorded DAG is untouched: abort thoughts stay in history
    /// for logs, digest, and resume; only this render omits them.
    /// Chat renders keep them — a conversation is not a write step.
    pub fn render_for_write_prompt(&self, working_set: &[WorkingSetEntry]) -> String {
        self.render_tail(working_set, true)
    }

    fn render_tail(&self, working_set: &[WorkingSetEntry], exclude_abort_thoughts: bool) -> String {
        let mut out = self.render_items(exclude_abort_thoughts);
        if !working_set.is_empty() {
            out.push_str("<working_set>\n");
            out.push_str("Fresh snapshot of modified files. Address patches by block hash only.\n");
            for entry in working_set {
                // ADR-056: forward slashes on every platform, even
                // for entries recorded before the normalization.
                out.push_str(&format!(
                    "{}\n",
                    crate::normalize_path_separators(&entry.path)
                ));
                for block in &entry.blocks {
                    out.push_str(&format!(
                        "  {} lines {}-{}\n",
                        crate::patcher::short_hash(block.hash),
                        block.start_line,
                        block.end_line
                    ));
                }
            }
            out.push_str("</working_set>\n\n");
        }
        out
    }

    fn render_items(&self, exclude_abort_thoughts: bool) -> String {
        // Deterministic observation masking (ADR-132,
        // JetBrains shape): items older than the recent
        // window render as a one-line placeholder naming
        // their size and node id instead of their full text.
        // No LLM summarisation — the DAG keeps every byte for
        // logs/resume, current state rides the blocks and
        // gate evidence sections, and stale verification
        // output stops taxing every later prompt (and stops
        // priming the coder with superseded failures). The
        // first item (the task prompt) and patch records
        // always render verbatim; short items are cheaper
        // verbatim than masked.
        const RECENT_VERBATIM_ITEMS: usize = 8;
        const MASK_MIN_BYTES: usize = 240;
        let mask_before = self.items.len().saturating_sub(RECENT_VERBATIM_ITEMS);
        let mut out = String::new();
        for (index, item) in self.items.iter().enumerate() {
            if index > 0 && index < mask_before {
                if let SurfaceItem::Node(node) = item {
                    let (label, text): (&str, &str) = match &node.kind {
                        NodeKind::Observation { text } => ("observation", text),
                        NodeKind::Verification { detail, .. } => ("verification", detail),
                        NodeKind::ToolCall { arguments, .. } => ("tool_call", arguments),
                        NodeKind::Thought { text } => ("thought", text),
                        NodeKind::Prompt { text, .. } => ("prompt", text),
                        NodeKind::Patch { .. }
                        | NodeKind::Fork { .. }
                        | NodeKind::Compacted { .. } => ("", ""),
                    };
                    if text.len() > MASK_MIN_BYTES {
                        out.push_str(&format!(
                            "[{label} masked: {} bytes at node #{} — superseded, current state is in the blocks and gate evidence]\n\n",
                            text.len(),
                            node.id
                        ));
                        continue;
                    }
                }
            }
            match item {
                SurfaceItem::Summary { summary, .. } => {
                    out.push_str(SUMMARY_PREFIX);
                    out.push_str(summary);
                    out.push_str(SUMMARY_SUFFIX);
                    out.push_str("\n\n");
                }
                SurfaceItem::Node(node) => match &node.kind {
                    NodeKind::Prompt { role, text } => {
                        out.push_str(&format!(
                            "[{role}]: {}\n\n",
                            Self::render_node_text(text, false)
                        ));
                    }
                    NodeKind::Thought { text } => {
                        // ADR-053: write prompts never re-show the
                        // model its own recorded aborts (see
                        // `render_for_write_prompt`).
                        if !(exclude_abort_thoughts && Self::is_abort_thought(text)) {
                            out.push_str(&format!(
                                "[thought]: {}\n\n",
                                Self::render_node_text(text, false)
                            ));
                        }
                    }
                    NodeKind::ToolCall { name, arguments } => {
                        out.push_str(&format!("[tool_call:{name}]: {arguments}\n\n"));
                    }
                    NodeKind::Observation { text } => {
                        out.push_str(&format!(
                            "[observation]: {}\n\n",
                            Self::render_node_text(text, true)
                        ));
                    }
                    NodeKind::Patch { path, summary } => {
                        // ADR-056: forward slashes on every
                        // platform, even for nodes recorded before
                        // the normalization.
                        out.push_str(&format!(
                            "[patch:{}]: {summary}\n\n",
                            crate::normalize_path_separators(path)
                        ));
                    }
                    NodeKind::Verification { passed, detail } => {
                        out.push_str(&format!(
                            "[verification:{}]: {detail}\n\n",
                            if *passed { "pass" } else { "fail" }
                        ));
                    }
                    NodeKind::Fork { reason } => {
                        out.push_str(&format!("[fork]: {reason}\n\n"));
                    }
                    NodeKind::Compacted { summary, .. } => {
                        out.push_str(SUMMARY_PREFIX);
                        out.push_str(summary);
                        out.push_str(SUMMARY_SUFFIX);
                        out.push_str("\n\n");
                    }
                },
            }
        }
        out
    }

    /// Collapse a range of nodes [start_node, end_node] into a single summary item.
    pub fn compact_range(
        &mut self,
        start_node: NodeId,
        end_node: NodeId,
        summary_payload: &str,
    ) -> Result<(), SessionError> {
        // ADR-350: an empty summary replaces the range with
        // nothing; refuse instead of compacting the record
        // away. The auto-compact caller treats any error as
        // stop, so a generated empty summary is safe here.
        if summary_payload.trim().is_empty() {
            return Err(SessionError::EmptyCompactionSummary);
        }
        let start_pos = self.items.iter().position(|item| match item {
            SurfaceItem::Node(n) => n.id == start_node,
            SurfaceItem::Summary { start, .. } => *start == start_node,
        });
        let end_pos = self.items.iter().position(|item| match item {
            SurfaceItem::Node(n) => n.id == end_node,
            SurfaceItem::Summary { end, .. } => *end == end_node,
        });

        let (s_idx, e_idx) = match (start_pos, end_pos) {
            (Some(s), Some(e)) if s <= e => (s, e),
            _ => {
                return Err(SessionError::InvalidCompactionRange {
                    start: start_node,
                    end: end_node,
                })
            }
        };

        let summary_item = SurfaceItem::Summary {
            start: start_node,
            end: end_node,
            summary: summary_payload.to_string(),
        };

        // Replace the slice with the single summary item
        self.items
            .splice(s_idx..=e_idx, std::iter::once(summary_item));
        Ok(())
    }
}

#[cfg(test)]
mod auto_context_tests {
    use super::*;

    fn session_with_steps(count: usize) -> Session {
        let mut s = Session::new();
        s.push(NodeKind::Prompt {
            role: "user".into(),
            text: "build the feature".into(),
        });
        s.commit().unwrap();
        for i in 0..count {
            let text = format!("step {i}: {}", "detail ".repeat(200));
            if i % 3 == 0 {
                s.push(NodeKind::Patch {
                    path: format!("src/file{i}.rs"),
                    summary: text,
                });
            } else if i % 3 == 1 {
                s.push(NodeKind::Verification {
                    passed: i % 2 == 0,
                    detail: text,
                });
            } else {
                s.push(NodeKind::Thought { text });
            }
            s.commit().unwrap();
        }
        s
    }

    #[test]
    fn old_observations_mask_recent_stay_verbatim() {
        // ADR-132: deterministic masking, no summarisation —
        // old long observations render as placeholders, the
        // task prompt and recent items stay verbatim, and the
        // DAG keeps every byte.
        let session = session_with_steps(20);
        let rendered = session.context_surface().unwrap().to_prompt_context();
        assert!(rendered.contains("build the feature"), "{rendered}");
        assert!(rendered.contains("masked:"), "{rendered}");
        assert!(rendered.contains("step 19"), "recent verbatim: {rendered}");
        assert!(
            !rendered.contains("step 1: detail detail"),
            "old observation body masked: {rendered}"
        );
        assert_eq!(session.len(), 21, "DAG untouched by masking");
    }

    #[test]
    fn compaction_triggers_at_the_watermark_and_preserves_the_dag() {
        let session = session_with_steps(30);
        let dag_before = session.len();
        let config = ContextWindowConfig {
            window_tokens: 2_000,
            watermark: 0.75,
            keep_recent: 4,
        };
        let (surface, compacted) = session.context_surface_with_budget(&config).unwrap();
        assert!(surface.estimate_tokens() <= config.budget_tokens());
        assert!(compacted > 0, "long histories must compact automatically");
        assert_eq!(session.len(), dag_before, "DAG nodes must stay intact");
        let rendered = surface.to_prompt_context();
        assert!(rendered.contains("Compacted"), "summary must be structured");
        assert!(
            rendered.contains("failed"),
            "failed retries must be summarized"
        );
        assert!(session.replay(None).is_ok(), "replay must still work");
    }

    #[test]
    fn below_the_watermark_nothing_is_compacted() {
        let session = session_with_steps(2);
        let mut surface = session.context_surface().unwrap();
        let before = surface.len();
        assert_eq!(surface.auto_compact_to_budget(1_000_000), 0);
        assert_eq!(surface.len(), before);
    }

    #[test]
    fn think_blocks_are_evicted_from_rendered_prompts() {
        let mut session = Session::new();
        session.push(NodeKind::Thought {
            text: "<think>hidden chain of thought</think>Visible answer".into(),
        });
        session.commit().unwrap();
        let rendered = session.context_surface().unwrap().to_prompt_context();
        assert!(!rendered.contains("hidden chain of thought"));
        assert!(rendered.contains("Visible answer"));
    }

    #[test]
    fn large_observations_render_head_and_tail_only() {
        let mut session = Session::new();
        let log: Vec<String> = (0..200).map(|i| format!("log line {i}")).collect();
        session.push(NodeKind::Observation {
            text: log.join("\n"),
        });
        session.commit().unwrap();
        let rendered = session.context_surface().unwrap().to_prompt_context();
        assert!(rendered.contains("log line 0"));
        assert!(rendered.contains("log line 199"));
        assert!(rendered.contains("[... elided 140 lines ...]"));
        assert!(!rendered.contains("log line 100"));
    }

    #[test]
    fn write_render_excludes_abort_thoughts_but_keeps_progress() {
        // ADR-053: the engine records aborts as thoughts; rendering
        // them into the next write prompt primes the model with its
        // own refusals. The write render omits them, progress and
        // ordinary thoughts still render, and the plain (chat)
        // render keeps the full history.
        let mut session = Session::new();
        session.push(NodeKind::Patch {
            path: "src/model.rs".into(),
            summary: "28 bytes → 2098".into(),
        });
        session.commit().unwrap();
        session.push(NodeKind::Verification {
            passed: true,
            detail: "cargo test → exit Some(0)".into(),
        });
        session.commit().unwrap();
        session.push(NodeKind::Thought {
            text: "abort: No TASK specification was included in the prompt; \
                   only the contents of src/model.rs were supplied"
                .into(),
        });
        session.commit().unwrap();
        session.push(NodeKind::Thought {
            text: "store.rs round-trips through a plain-text file".into(),
        });
        session.commit().unwrap();
        let surface = session.context_surface().unwrap();

        let write = surface.render_for_write_prompt(&[]);
        assert!(
            !write.contains("[thought]: abort:"),
            "write render must omit the abort thought: {write}"
        );
        assert!(
            !write.contains("No TASK specification was included"),
            "write render must carry no refusal phrasing: {write}"
        );
        assert!(
            write.contains("[patch:src/model.rs]: 28 bytes → 2098"),
            "patch progress still renders: {write}"
        );
        assert!(
            write.contains("[verification:pass]: cargo test"),
            "verification progress still renders: {write}"
        );
        assert!(
            write.contains("[thought]: store.rs round-trips"),
            "non-abort thoughts still render: {write}"
        );

        let plain = surface.to_prompt_context();
        assert!(
            plain.contains("[thought]: abort: No TASK specification"),
            "plain/chat render keeps the recorded history: {plain}"
        );
    }

    #[test]
    fn patch_node_must_state_a_path_inside_the_workspace() {
        // ADR-591: the session twin of the stated
        // write path ADR-590 judges, its named
        // residual. Commit and the checkpoint loader
        // judged a patch node for a blank path only,
        // so a hand-edited checkpoint with coherent
        // hashes stating a patch to ../outside.rs or
        // /etc/passwd loaded clean and the working
        // set and context surface certified a write
        // outside the workspace. The writers stamp
        // the confined display path they wrote, so
        // an escaped patch path is a shape no writer
        // leaves; a stated workspace-relative path
        // binds at commit and on load.
        for path in ["../outside.rs", "/etc/passwd", "C:\\outside.rs", "."] {
            let mut session = Session::new();
            session.push(NodeKind::Patch {
                path: path.to_string(),
                summary: "edited".to_string(),
            });
            assert!(
                session.commit().is_err(),
                "escaped patch path committed clean: {path}"
            );
            let mut node = Node {
                id: 1,
                parents: Vec::new(),
                kind: NodeKind::Patch {
                    path: path.to_string(),
                    summary: "edited".to_string(),
                },
                content_hash: 0,
                state_hash: 0,
                cost_micros: None,
                latency_ms: None,
                judge_verified_hash: None,
            };
            node.content_hash = Session::compute_content_hash(&node);
            node.state_hash = node.content_hash;
            let line = serde_json::to_string(&node).unwrap();
            assert!(
                Session::from_jsonl(&(line + "\n")).is_err(),
                "escaped patch path loaded clean: {path}"
            );
        }
        let mut session = Session::new();
        session.push(NodeKind::Patch {
            path: "src/model.rs".to_string(),
            summary: "edited".to_string(),
        });
        session.commit().unwrap();
        Session::from_jsonl(&session.to_jsonl()).unwrap();
    }

    #[test]
    fn incoherent_session_dag_shapes_refuse_on_load() {
        // Measured first: hashes verify, so a hand-edited
        // checkpoint stating a second root, out-of-order ids, a
        // compaction over nodes that never existed, or a judge
        // hash on a failed verification loaded clean and resume
        // read it as the trajectory.
        fn line(
            id: u64,
            parents: &[u64],
            kind: NodeKind,
            parent_states: &[u64],
            judge: Option<u64>,
        ) -> (String, u64) {
            let mut node = Node {
                id,
                parents: parents.to_vec(),
                kind,
                content_hash: 0,
                state_hash: 0,
                cost_micros: None,
                latency_ms: None,
                judge_verified_hash: judge,
            };
            node.content_hash = Session::compute_content_hash(&node);
            let mut acc = node.content_hash;
            for state in parent_states {
                acc = fnv1a64(&acc.to_le_bytes());
                acc ^= state;
                acc = acc.wrapping_mul(0x100_0000_01b3);
            }
            node.state_hash = acc;
            (serde_json::to_string(&node).unwrap(), acc)
        }
        let thought = |text: &str| NodeKind::Thought { text: text.into() };
        let (root, root_state) = line(1, &[], thought("root"), &[], None);
        let (child, child_state) = line(2, &[1], thought("child"), &[root_state], None);
        let join = |lines: &[String]| lines.join("\n") + "\n";

        let (zero, _) = line(0, &[1], thought("zero"), &[root_state], None);
        let (second_root, _) = line(2, &[], thought("other root"), &[], None);
        let (fork_root, _) = line(
            1,
            &[],
            NodeKind::Fork {
                reason: "branch".into(),
            },
            &[],
            None,
        );
        let (third, _) = line(3, &[1], thought("third"), &[root_state], None);
        let compacted = |start: u64, end: u64| {
            line(
                3,
                &[2],
                NodeKind::Compacted {
                    start,
                    end,
                    summary: "summary".into(),
                },
                &[child_state],
                None,
            )
            .0
        };
        let (failed_judged, _) = line(
            2,
            &[1],
            NodeKind::Verification {
                passed: false,
                detail: "gate failed".into(),
            },
            &[root_state],
            Some(42),
        );
        let prompt = |role: &str| {
            line(
                1,
                &[],
                NodeKind::Prompt {
                    role: role.into(),
                    text: "task".into(),
                },
                &[],
                None,
            )
            .0
        };
        let (blank_tool, _) = line(
            1,
            &[],
            NodeKind::ToolCall {
                name: " ".into(),
                arguments: "{}".into(),
            },
            &[],
            None,
        );
        let (blank_patch, _) = line(
            1,
            &[],
            NodeKind::Patch {
                path: " ".into(),
                summary: "edited".into(),
            },
            &[],
            None,
        );
        let mut unknown_node: serde_json::Value = serde_json::from_str(&root).unwrap();
        unknown_node["verified"] = serde_json::json!(true);
        let mut unknown_kind: serde_json::Value = serde_json::from_str(&root).unwrap();
        unknown_kind["kind"]["passed"] = serde_json::json!(true);

        let forgeries = [
            join(&[root.clone(), zero]),
            join(&[root.clone(), second_root]),
            join(&[fork_root]),
            join(&[root.clone(), third, child.clone()]),
            join(&[root.clone(), child.clone(), compacted(90, 99)]),
            join(&[root.clone(), child.clone(), compacted(2, 1)]),
            join(&[root.clone(), child.clone(), compacted(1, 3)]),
            join(&[root.clone(), failed_judged]),
            join(&[prompt(" ")]),
            join(&[prompt("user admin")]),
            join(&[blank_tool]),
            join(&[blank_patch]),
            unknown_node.to_string() + "\n",
            unknown_kind.to_string() + "\n",
            "{\"id\":1,\"parents\":[],\"label\":\"thought\",\"content_hash\":11,\"state_hash\":22}\n{\"id\":0,\"parents\":[1],\"label\":\"thought\",\"content_hash\":33,\"state_hash\":44}\n"
                .to_string(),
            "{\"id\":1,\"parents\":[],\"label\":\"thought\",\"content_hash\":11,\"state_hash\":22}\n{\"id\":2,\"parents\":[],\"label\":\"thought\",\"content_hash\":33,\"state_hash\":44}\n"
                .to_string(),
        ];
        let loaded: Vec<usize> = forgeries
            .iter()
            .enumerate()
            .filter(|(_, forgery)| Session::from_jsonl(forgery).is_ok())
            .map(|(index, _)| index)
            .collect();
        assert!(loaded.is_empty(), "forgeries loaded clean: {loaded:?}");

        // Honest survivors: a merge, a fork marker, a real
        // compaction range, a passed verification carrying its
        // judge hash, a tool call carrying one (the recorded
        // checkpoint shape), and a legacy root plus child.
        let (merge, _) = line(
            3,
            &[1, 2],
            thought("merge"),
            &[root_state, child_state],
            None,
        );
        assert!(Session::from_jsonl(&join(&[root.clone(), child.clone(), merge])).is_ok());
        let (fork, _) = line(
            2,
            &[1],
            NodeKind::Fork {
                reason: "branch".into(),
            },
            &[root_state],
            None,
        );
        assert!(Session::from_jsonl(&join(&[root.clone(), fork])).is_ok());
        assert!(
            Session::from_jsonl(&join(&[root.clone(), child.clone(), compacted(1, 2)])).is_ok()
        );
        let (passed_judged, _) = line(
            2,
            &[1],
            NodeKind::Verification {
                passed: true,
                detail: "gate passed".into(),
            },
            &[root_state],
            Some(42),
        );
        assert!(Session::from_jsonl(&join(&[root.clone(), passed_judged])).is_ok());
        let (tool_judged, _) = line(
            1,
            &[],
            NodeKind::ToolCall {
                name: "vibe_router".into(),
                arguments: "{}".into(),
            },
            &[],
            Some(42),
        );
        assert!(Session::from_jsonl(&join(&[tool_judged])).is_ok());
        assert!(Session::from_jsonl(
            "{\"id\":1,\"parents\":[],\"label\":\"thought\",\"content_hash\":11,\"state_hash\":22}\n{\"id\":2,\"parents\":[1],\"label\":\"thought\",\"content_hash\":33,\"state_hash\":44}\n"
        )
        .is_ok());
        // The legacy desktop id-0 root (derived Default before
        // ADR-307) and its child still load.
        let (zero_root, zero_state) = line(0, &[], thought("zero root"), &[], None);
        let (zero_child, _) = line(1, &[0], thought("child"), &[zero_state], None);
        assert!(Session::from_jsonl(&join(&[zero_root, zero_child])).is_ok());
        assert_eq!(Session::default().push(thought("first")), 1);
    }

    #[test]
    fn commit_is_atomic_and_binds_the_loader_caps() {
        // ADR-372: commit inserted staged nodes one by one and
        // returned on the first bad one, so a batch whose
        // second node named a missing parent left the first
        // node committed and the head moved, while the caller
        // read an error. The node and parent caps bound only
        // the loader, so commit could build a session its own
        // checkpoint then refused to load, and a second root
        // or a repeated parent committed into a trajectory
        // the loader calls corrupt. Fork beside staged nodes
        // committed them too and returned the first staged id
        // as the fork marker.
        let thought = |text: &str| NodeKind::Thought { text: text.into() };
        let mut session = Session::new();
        let root = session.push(thought("root"));
        session.commit().unwrap();

        // A bad second node refuses the whole batch: nothing
        // commits, the head stays, and discarding the staged
        // batch rolls the id counter back with no gap.
        let staged = session.push(thought("staged"));
        session.push_merging(vec![999], thought("orphan"));
        let error = session.commit().unwrap_err();
        assert_eq!(error, SessionError::MissingParent(999));
        assert_eq!(session.len(), 1);
        assert_eq!(session.head(), Some(root));
        session.discard_pending();
        assert_eq!(session.push(thought("retry")), staged);
        session.commit().unwrap();
        assert_eq!(session.len(), 2);

        // A second root and a repeated parent refuse whole.
        session.push_merging(vec![], thought("second root"));
        assert!(session.commit().is_err());
        assert_eq!(session.len(), 2);
        session.discard_pending();
        session.push_merging(vec![root, root], thought("repeated parent"));
        assert!(session.commit().is_err());
        assert_eq!(session.len(), 2);
        session.discard_pending();

        // Fork beside staged nodes refuses instead of
        // committing them under the fork's name.
        session.push(thought("staged beside fork"));
        assert!(session.fork(root, "branch").is_err());
        assert_eq!(session.len(), 2);
        assert_eq!(session.head(), Some(2));
        session.commit().unwrap();
        assert_eq!(session.len(), 3);

        // The parent cap binds commit: 65 distinct parents
        // refuse, exactly 64 bind.
        let mut wide = Session::new();
        let wide_root = wide.push(thought("root"));
        wide.commit().unwrap();
        let mut ids = vec![wide_root];
        for _ in 0..SESSION_MAX_PARENTS {
            ids.push(wide.push(thought("child")));
        }
        wide.commit().unwrap();
        assert_eq!(wide.len(), SESSION_MAX_PARENTS + 1);
        wide.push_merging(ids.clone(), thought("too many parents"));
        let error = wide.commit().unwrap_err().to_string();
        assert!(error.contains("64"), "{error}");
        assert_eq!(wide.len(), SESSION_MAX_PARENTS + 1);
        wide.discard_pending();
        wide.push_merging(
            ids[..SESSION_MAX_PARENTS].to_vec(),
            thought("merge at the cap"),
        );
        wide.commit().unwrap();
        assert_eq!(wide.len(), SESSION_MAX_PARENTS + 2);

        // The node cap binds commit: a session at exactly the
        // cap loads back whole, and one node past it refuses
        // with the session unchanged.
        let mut full = Session::new();
        let mut previous = full.push(thought("root"));
        full.commit().unwrap();
        for _ in 1..SESSION_MAX_NODES {
            previous = full.push_merging(vec![previous], thought("node"));
            full.commit().unwrap();
        }
        assert_eq!(full.len(), SESSION_MAX_NODES);
        full.push(thought("one past the cap"));
        let error = full.commit().unwrap_err().to_string();
        assert!(error.contains("100000"), "{error}");
        assert_eq!(full.len(), SESSION_MAX_NODES);
        assert_eq!(full.head(), Some(previous));
        full.discard_pending();
        let loaded = Session::from_jsonl(&full.to_jsonl()).unwrap();
        assert_eq!(loaded.len(), SESSION_MAX_NODES);
    }

    #[test]
    fn commit_binds_the_loader_kind_shapes() {
        // ADR-373: ADR-372 bound the loader caps at commit
        // and left the ADR-307 kind shapes judged only at
        // load, so a hand-staged fork root, a two-word
        // prompt role, a blank tool name or patch path, or
        // a compaction range over nodes not in the DAG
        // committed whole and the checkpoint then refused
        // to load the session commit just built. A judge
        // hash recorded on a failed verification did the
        // same through the telemetry writer. Commit and
        // the judge writer now judge the shapes the loader
        // judges, before anything moves.
        let thought = |text: &str| NodeKind::Thought { text: text.into() };

        // A fork marker as the root, and a fork marker
        // merging two parents, both refuse whole.
        let mut empty = Session::new();
        empty.push(NodeKind::Fork {
            reason: "branch".into(),
        });
        assert!(empty.commit().is_err());
        assert_eq!(empty.len(), 0);
        assert_eq!(empty.head(), None);
        empty.discard_pending();

        let mut session = Session::new();
        let root = session.push(thought("root"));
        session.commit().unwrap();
        let child = session.push(thought("child"));
        session.commit().unwrap();
        session.push_merging(
            vec![root, child],
            NodeKind::Fork {
                reason: "merge fork".into(),
            },
        );
        assert!(session.commit().is_err());
        assert_eq!(session.len(), 2);
        session.discard_pending();

        // The one-token and named-path shapes refuse, and
        // an empty fork reason or compaction summary
        // refuses at commit as it does at the named
        // writers (ADR-350).
        let bad_kinds = [
            NodeKind::Prompt {
                role: "user admin".into(),
                text: "task".into(),
            },
            NodeKind::Prompt {
                role: " ".into(),
                text: "task".into(),
            },
            NodeKind::ToolCall {
                name: "two words".into(),
                arguments: "{}".into(),
            },
            NodeKind::ToolCall {
                name: " ".into(),
                arguments: "{}".into(),
            },
            NodeKind::Patch {
                path: " ".into(),
                summary: "edited".into(),
            },
            NodeKind::Fork { reason: " ".into() },
            NodeKind::Compacted {
                start: 90,
                end: 99,
                summary: "summary".into(),
            },
            NodeKind::Compacted {
                start: child,
                end: root,
                summary: "summary".into(),
            },
            NodeKind::Compacted {
                start: root,
                end: root,
                summary: " ".into(),
            },
        ];
        for kind in bad_kinds {
            let label = kind.label();
            session.push(kind);
            assert!(session.commit().is_err(), "{label} shape committed");
            assert_eq!(session.len(), 2, "{label} shape moved the session");
            assert_eq!(session.head(), Some(child));
            session.discard_pending();
        }

        // A compaction range naming the staged node itself
        // refuses: the range must already be in the DAG.
        let staged_id = session.push(NodeKind::Compacted {
            start: root,
            end: child + 1,
            summary: "summary".into(),
        });
        assert_eq!(staged_id, child + 1);
        assert!(session.commit().is_err());
        assert_eq!(session.len(), 2);
        session.discard_pending();

        // A bad kind in the second staged node refuses the
        // whole batch: the good first node does not land.
        session.push(thought("good"));
        session.push(NodeKind::Patch {
            path: String::new(),
            summary: "edited".into(),
        });
        assert!(session.commit().is_err());
        assert_eq!(session.len(), 2);
        assert_eq!(session.head(), Some(child));
        session.discard_pending();

        // A judge hash on a failed verification refuses
        // and records nothing; on a passed verification
        // and on a tool call it binds, as the loader
        // allows both.
        let failed = session.push(NodeKind::Verification {
            passed: false,
            detail: "gate failed".into(),
        });
        session.commit().unwrap();
        assert!(session.record_judge_verified(failed, 42).is_err());
        assert_eq!(session.get(failed).unwrap().judge_verified_hash, None);
        let passed = session.push(NodeKind::Verification {
            passed: true,
            detail: "gate passed".into(),
        });
        session.commit().unwrap();
        session.record_judge_verified(passed, 42).unwrap();
        assert_eq!(session.get(passed).unwrap().judge_verified_hash, Some(42));
        let loaded = Session::from_jsonl(&session.to_jsonl()).unwrap();
        assert_eq!(loaded.len(), session.len());

        // Honest survivors in one batch: a prompt root, a
        // thought, and a compaction over the two earlier
        // staged nodes commit whole and round-trip, and a
        // single-parent fork marker still binds.
        let mut honest = Session::new();
        let prompt = honest.push(NodeKind::Prompt {
            role: "user".into(),
            text: "task".into(),
        });
        let step = honest.push_merging(vec![prompt], thought("step"));
        honest.push_merging(
            vec![step],
            NodeKind::Compacted {
                start: prompt,
                end: step,
                summary: "summary".into(),
            },
        );
        honest.commit().unwrap();
        honest.fork(step, "branch").unwrap();
        let loaded = Session::from_jsonl(&honest.to_jsonl()).unwrap();
        assert_eq!(loaded.len(), honest.len());
        assert_eq!(loaded.head(), honest.head());
    }

    #[test]
    fn pinned_working_set_is_the_last_thing_in_the_prompt() {
        let mut session = Session::new();
        session.push(NodeKind::Thought {
            text: "working".into(),
        });
        session.commit().unwrap();
        let ws = vec![WorkingSetEntry::new("src/main.rs").with_block(0xABCD_1234_5678_9ABC, 1, 9)];
        let rendered = session
            .context_surface()
            .unwrap()
            .render_with_working_set(&ws);
        assert!(rendered.trim_end().ends_with("</working_set>"));
        assert!(rendered.contains("src/main.rs"));
        assert!(rendered.contains("lines 1-9"));
        assert!(rendered.contains("ABCD"));
    }
}
