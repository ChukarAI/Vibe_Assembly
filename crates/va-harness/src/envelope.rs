//! Live model envelope decoding (`va-harness::envelope`).
//!
//! The three envelopes a model reply can carry — Boss plan, code
//! patch/action, completion review — decoded deterministically
//! before the planner interprets them. Three stages live here, in
//! this order (ADR-092):
//!
//! * **Tolerant extraction (ADR-092):** a strict whole-reply parse
//!   first; only when that fails (extra data after a complete
//!   envelope, leading prose, markdown fences) are balanced
//!   top-level objects scanned as candidates. A candidate must
//!   parse, survive input repair on a clone, and pass strict
//!   decoding to count; extraction is accepted only when exactly
//!   one action-bearing candidate exists (bare `done` markers
//!   never compete with it) or a single candidate exists at all.
//!   Two action-bearing envelopes are ambiguous and reject exactly
//!   as before — the JSON-repair re-prompt decides, not a guess.
//!   The retained value is the candidate as sent, so repair below
//!   still logs every coercion it applies. One bounded extension
//!   (ADR-217): an envelope whose content is complete but whose
//!   final closing brace(s) are missing (the wave-121 eval loss)
//!   has at most four closers appended in stack order and is then
//!   judged by the same repair + strict-decoding candidacy;
//!   truncation inside a string, a trailing comma/colon, a
//!   mismatched closer, or a second competing envelope still
//!   rejects exactly as before.
//!
//! * **Input repair (ADR-084, empty shapes ADR-089):** safe,
//!   semantics-preserving coercions weak models commonly need —
//!   a stringified JSON object/array where the schema expects
//!   the object/array, a numeric string where it expects a
//!   number, a boolean string (`"true"`/`"false"`) where it
//!   expects a bool, an empty object/array/string where an
//!   optional field expects null-or-omitted, and (ADR-172) a
//!   single item where a one-element array is expected
//!   (`"patches":{…}`, `"files":"src/a.rs"`). Every repair
//!   is returned as an [`InputRepair`] note so the caller can log
//!   exactly what field was coerced and how. Nothing else is
//!   repaired: missing fields are never invented, wrong types
//!   beyond these coercions are left for interpretation to
//!   reject, and content semantics are never touched (a
//!   replacement string is never rewritten, a hash never
//!   "fixed").
//! * **Strict exact-key decoding (ADR-085):** after repair, every
//!   key in the envelope (nested objects included) must be a
//!   field the schema carries, legacy aliases included. An
//!   unknown field is a structured rejection naming the field,
//!   with a denial hint stating the sanctioned next move
//!   (re-emit with only known fields); the planner spends one
//!   denial re-prompt on it, then stops as `envelope_rejected`.
//!
//! Conflicting legacy-alias copies refuse (ADR-304): file/path/
//! filename, target_hash/block_hash/hash, and replacement/content/
//! text state one fact, so copies present and disagreeing are a
//! structured rejection naming the group instead of the planner's
//! silent first-copy precedence (a null or malformed first copy
//! even shadowed a readable alias). Agreeing copies and each alias
//! alone parse as before, and an extracted conflicting envelope
//! poisons the reply like a duplicate key, never discarded past a
//! trailing bare `done` marker.
//!
//! Duplicate object keys anywhere in a live envelope refuse
//! (ADR-242): `serde_json` keeps the last copy, so a repeated
//! `patches`/`done`/patch-item field silently discarded the
//! first value the model sent. An envelope-shaped duplicate
//! poisons the whole reply (it is never discarded as prose so a
//! trailing bare marker can win); a duplicate-key non-envelope
//! example in prose is discarded exactly as before, and
//! stringified-JSON repair never coerces a duplicate-key string.
//!
//! Recorded/legacy run JSON never passes through here: strictness
//! and repair apply to live model envelopes only, so `runs show`
//! / `runs diff` on old run files stay lenient.

use serde_json::Value;

/// Which live envelope a reply claims to be. The label is the
/// word error messages have always used for the role's reply.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EnvelopeKind {
    BossPlan,
    CodePatch,
    CompletionReview,
}

impl EnvelopeKind {
    pub fn label(&self) -> &'static str {
        match self {
            EnvelopeKind::BossPlan => "boss",
            EnvelopeKind::CodePatch => "code",
            EnvelopeKind::CompletionReview => "completion review",
        }
    }

    fn fields(&self) -> &'static [FieldSpec] {
        match self {
            EnvelopeKind::BossPlan => BOSS_PLAN_FIELDS,
            EnvelopeKind::CodePatch => CODE_PATCH_FIELDS,
            EnvelopeKind::CompletionReview => COMPLETION_REVIEW_FIELDS,
        }
    }
}

/// One deterministic coercion applied to one field (ADR-084).
/// `field` is a path (`done`, `patches`, `patches[0]`, `read`,
/// `$` for a stringified root); `coercion` names the rule that
/// fired (`stringified_json`, `numeric_string`,
/// `boolean_string`, `empty_object_omitted`,
/// `empty_array_omitted`, `empty_string_omitted`,
/// `empty_object_as_empty_array`,
/// `empty_string_as_empty_array`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InputRepair {
    pub field: String,
    pub coercion: &'static str,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FieldKind {
    Bool,
    /// No current envelope field is numeric (ADR-084): the
    /// numeric-string coercion is implemented and tested on the
    /// field machinery, dormant until a schema gains a number.
    #[allow(dead_code)]
    Number,
    Text,
    Object,
    Array,
    /// Null-or-string (`abort`) and other shapes repair must not
    /// touch.
    Any,
}

struct FieldSpec {
    name: &'static str,
    kind: FieldKind,
    /// Fields of an object value, or of each object item of an
    /// array value. Empty for scalars and scalar arrays.
    children: &'static [FieldSpec],
    /// The field is optional and an empty object/array/string
    /// carries no information beyond null-or-omitted (ADR-089),
    /// so repair removes it instead of letting interpretation
    /// mistake the placeholder for an attempted action. Only
    /// fields whose absence is already a sanctioned meaning are
    /// marked; required/action-bearing fields never are.
    empty_omitted: bool,
}

const fn field(name: &'static str, kind: FieldKind) -> FieldSpec {
    FieldSpec {
        name,
        kind,
        children: &[],
        empty_omitted: false,
    }
}

const fn optional_field(name: &'static str, kind: FieldKind) -> FieldSpec {
    FieldSpec {
        name,
        kind,
        children: &[],
        empty_omitted: true,
    }
}

const fn nested(name: &'static str, kind: FieldKind, children: &'static [FieldSpec]) -> FieldSpec {
    FieldSpec {
        name,
        kind,
        children,
        empty_omitted: false,
    }
}

const fn optional_nested(
    name: &'static str,
    kind: FieldKind,
    children: &'static [FieldSpec],
) -> FieldSpec {
    FieldSpec {
        name,
        kind,
        children,
        empty_omitted: true,
    }
}

/// Boss plan fields, including the legacy target aliases
/// (`path`, `hash`) the planner has always accepted.
const TARGET_FIELDS: &[FieldSpec] = &[
    field("file", FieldKind::Text),
    field("path", FieldKind::Text),
    optional_field("block_hash", FieldKind::Text),
    optional_field("hash", FieldKind::Text),
];

/// Graph query request (ADR-096): kind/target/depth, shared by
/// the Boss plan and code envelopes. Depth is the first numeric
/// envelope field; the ADR-084 numeric-string coercion now has
/// a live field to serve.
const GRAPH_QUERY_FIELDS: &[FieldSpec] = &[
    field("kind", FieldKind::Text),
    field("target", FieldKind::Text),
    field("depth", FieldKind::Number),
    // Destination for kind `path` (ADR-100); absent/null for
    // every other kind. Unknown keys still reject by name.
    optional_field("to", FieldKind::Text),
];

/// Atomic-step declaration (ADR-098): the defined symbol and
/// the full definition+sites file set that must change
/// together. Shape/justification are validated in the planner
/// against the graph; strict decoding here only bounds keys.
const ATOMIC_FIELDS: &[FieldSpec] = &[
    field("symbol", FieldKind::Text),
    field("files", FieldKind::Array),
];

const BOSS_PLAN_FIELDS: &[FieldSpec] = &[
    field("files", FieldKind::Array),
    nested("targets", FieldKind::Array, TARGET_FIELDS),
    optional_field("verify", FieldKind::Text),
    field("done", FieldKind::Bool),
    // The Boss names at most one recipe per step (ADR-086);
    // null or absent means none chosen. The name itself is
    // validated against the catalog in the planner.
    optional_field("recipe", FieldKind::Any),
    // Orientation instead of reading (ADR-096): a plan reply
    // carrying only `graph_query` asks the live graph and is
    // re-prompted with the bounded answer.
    optional_nested("graph_query", FieldKind::Object, GRAPH_QUERY_FIELDS),
    // Atomic multi-file step (ADR-098): null or absent means an
    // ordinary step under the tier caps.
    optional_nested("atomic", FieldKind::Object, ATOMIC_FIELDS),
    // Parallel independent step (ADR-119): Boss marks targets
    // independent; the graph verifies or the step stays serial.
    optional_field("parallel", FieldKind::Bool),
    // Finder dispatch (ADR-146): a search-only location question
    // instead of a plan, when the graph cannot answer. Shape is
    // strict-decoded here; bounds are validated in the planner.
    optional_nested("finder", FieldKind::Object, FINDER_FIELDS),
    // Slice spec (ADR-147): declared success check + retry
    // policy; wire/termination refs are harness-stamped and
    // only echoable. Values are validated in the planner
    // (`slice_spec::resolve_slice_spec`); strict decoding
    // here bounds the keys.
    optional_nested("spec", FieldKind::Object, SPEC_FIELDS),
];

/// Slice-spec declaration (ADR-147): every key optional, null
/// means standing terms. Unknown keys reject by name here and
/// again in the planner's resolver (defence in depth: the
/// resolver also judges plans that bypass the envelope).
const SPEC_FIELDS: &[FieldSpec] = &[
    optional_field("success", FieldKind::Text),
    optional_field("retry", FieldKind::Text),
    optional_field("wire", FieldKind::Text),
    optional_field("termination", FieldKind::Text),
];

/// Finder request (ADR-146): one narrow location question plus
/// the search terms the deterministic sweep runs first.
const FINDER_FIELDS: &[FieldSpec] = &[
    field("question", FieldKind::Text),
    field("terms", FieldKind::Array),
];

/// Code patch fields, including the legacy aliases (`path`,
/// `filename`, `block_hash`, `hash`, `content`, `text`) the
/// planner has always accepted.
const PATCH_FIELDS: &[FieldSpec] = &[
    field("file", FieldKind::Text),
    field("path", FieldKind::Text),
    field("filename", FieldKind::Text),
    field("target_hash", FieldKind::Text),
    field("block_hash", FieldKind::Text),
    field("hash", FieldKind::Text),
    // Optional exact old-text anchor for the fallback edit
    // tiers (ADR-088).
    optional_field("anchor", FieldKind::Text),
    field("replacement", FieldKind::Text),
    field("content", FieldKind::Text),
    field("text", FieldKind::Text),
];

/// Hashline edit fields (ADR-145): anchored line range.
const HASHLINE_FIELDS: &[FieldSpec] = &[
    field("file", FieldKind::Text),
    field("path", FieldKind::Text),
    field("filename", FieldKind::Text),
    field("start", FieldKind::Text),
    optional_field("end", FieldKind::Text),
    field("replacement", FieldKind::Text),
    field("content", FieldKind::Text),
    field("text", FieldKind::Text),
];

const REWRITE_FIELDS: &[FieldSpec] = &[
    field("file", FieldKind::Text),
    field("path", FieldKind::Text),
    field("filename", FieldKind::Text),
    field("content", FieldKind::Text),
    field("replacement", FieldKind::Text),
    field("text", FieldKind::Text),
];

const READ_FIELDS: &[FieldSpec] = &[
    field("file", FieldKind::Text),
    field("path", FieldKind::Text),
    field("filename", FieldKind::Text),
    optional_field("block_hash", FieldKind::Text),
    optional_field("hash", FieldKind::Text),
];

/// Code envelope fields. The top-level single-patch form
/// (`{"target_hash": …, "replacement": …}` with no `patches`
/// array) is a shape the planner has always accepted, so its
/// fields are sanctioned at the top level too.
const CODE_PATCH_FIELDS: &[FieldSpec] = &[
    nested("patches", FieldKind::Array, PATCH_FIELDS),
    optional_nested("hashline", FieldKind::Array, HASHLINE_FIELDS),
    optional_nested("rewrite", FieldKind::Object, REWRITE_FIELDS),
    optional_nested("read", FieldKind::Object, READ_FIELDS),
    optional_nested("graph_query", FieldKind::Object, GRAPH_QUERY_FIELDS),
    field("done", FieldKind::Bool),
    optional_field("abort", FieldKind::Any),
    field("file", FieldKind::Text),
    field("path", FieldKind::Text),
    field("filename", FieldKind::Text),
    field("target_hash", FieldKind::Text),
    field("block_hash", FieldKind::Text),
    field("hash", FieldKind::Text),
    optional_field("anchor", FieldKind::Text),
    field("replacement", FieldKind::Text),
    field("content", FieldKind::Text),
    field("text", FieldKind::Text),
];

const COMPLETION_REVIEW_FIELDS: &[FieldSpec] = &[
    field("complete", FieldKind::Bool),
    field("missing", FieldKind::Array),
];

/// How a live reply yielded its envelope value (ADR-092).
#[derive(Debug, Clone, PartialEq)]
pub enum ReplyParse {
    /// The whole reply (trimmed) was one strict JSON value.
    Strict(Value),
    /// Strict parsing failed on surrounding data; one candidate
    /// envelope was extracted under the safety bound below.
    Extracted(TolerantExtraction),
    /// No usable envelope: nothing parsed, or extraction was
    /// ambiguous. The caller keeps today's behaviour (format
    /// failure, JSON-repair re-prompt, truncation recovery).
    Unparseable,
}

impl ReplyParse {
    pub fn into_value(self) -> Option<Value> {
        match self {
            ReplyParse::Strict(value) => Some(value),
            ReplyParse::Extracted(extraction) => Some(extraction.value),
            ReplyParse::Unparseable => None,
        }
    }
}

/// One accepted tolerant extraction (ADR-092): the retained
/// envelope as sent (repair has not touched it yet), how many
/// bytes outside it were discarded, and a short honest detail
/// for the event log.
#[derive(Debug, Clone, PartialEq)]
pub struct TolerantExtraction {
    pub value: Value,
    pub discarded_bytes: usize,
    pub detail: String,
}

/// Most balanced top-level objects extraction will consider.
/// Past this the reply is noise, not an envelope with prose
/// around it, and extraction refuses (fail-closed) instead of
/// scanning without bound.
const MAX_CANDIDATE_OBJECTS: usize = 32;

/// Parse a live reply into its envelope value (ADR-092).
/// `text` is the reply with think blocks already stripped.
///
/// Order: (1) strict whole-reply parse — a clean reply is
/// returned untouched and no extraction is logged; (2) only on
/// strict failure, scan balanced top-level objects (string- and
/// escape-aware, so braces inside a replacement string never
/// split a candidate, and an unclosed outer object stops the
/// scan — an inner patch item of a truncated reply is never
/// promoted to an envelope). Each balanced object that parses
/// is a candidate only if a repaired clone (ADR-084/089) passes
/// strict exact-key decoding (ADR-085); objects that fail
/// either are discarded as prose/examples. Extraction accepts
/// exactly one action-bearing candidate — a candidate carrying
/// a meaningful field beyond `done` — with any other candidates
/// limited to bare `done` markers / empty objects, which carry
/// no action and never compete (the live wordfreq shape: a real
/// patch envelope followed by a trailing `{"done":true}`; the
/// patches win, `done` is never falsely claimed). A sole
/// candidate is retained as-is for interpretation (a lone
/// `{"done":true}` with prose around it, an empty action).
/// Anything else — two action-bearing envelopes, an empty
/// action plus a `done` marker — is `Unparseable`, exactly
/// today's rejection path. When no candidate exists, one
/// bounded closing repair is tried (ADR-217): the first
/// unclosed object after any discarded balanced objects may
/// have at most [`MAX_MISSING_CLOSERS`] missing closers
/// appended, only when the scan ends outside any string on a
/// complete value boundary (never after `,`, `:`, `{`, or `[`,
/// so no member or empty container is invented), no closer is
/// mismatched, and the repaired value passes the same repair +
/// strict-decoding candidacy. A retained balanced candidate
/// followed by a repair-parseable action-bearing envelope is
/// ambiguous and rejects instead of silently keeping the
/// first; a trailing bare `done` marker still never competes.
pub fn parse_envelope_reply(kind: EnvelopeKind, text: &str) -> ReplyParse {
    let trimmed = text.trim();
    if let Ok(value) = serde_json::from_str::<Value>(trimmed) {
        // ADR-242: a duplicate key already lost its first value
        // to last-wins parsing; which copy the model meant is
        // unknowable, so the reply is unparseable and the
        // JSON-repair re-prompt decides, never a guess.
        if has_duplicate_keys(trimmed) {
            return ReplyParse::Unparseable;
        }
        return ReplyParse::Strict(value);
    }
    let spans = balanced_object_spans(trimmed);
    if spans.len() > MAX_CANDIDATE_OBJECTS {
        return ReplyParse::Unparseable;
    }
    let last_span_end = spans.last().map(|(_, end)| *end).unwrap_or(0);
    struct Candidate {
        value: Value,
        start: usize,
        end: usize,
        action_bearing: bool,
        bare_marker: bool,
    }
    let mut candidates: Vec<Candidate> = Vec::new();
    let mut discarded_objects = 0usize;
    for (start, end) in spans {
        let Ok(value) = serde_json::from_str::<Value>(&trimmed[start..end]) else {
            discarded_objects += 1;
            continue;
        };
        if has_duplicate_keys(&trimmed[start..end]) {
            // ADR-242: an envelope-shaped duplicate poisons the
            // reply. Discarding it as prose would let a trailing
            // bare `done` marker win over the action envelope
            // the model actually sent; a non-envelope example
            // (unknown fields) is discarded exactly as before.
            let mut judged = value.clone();
            repair_envelope(kind, &mut judged);
            if check_envelope(kind, &judged).is_ok() {
                return ReplyParse::Unparseable;
            }
            discarded_objects += 1;
            continue;
        }
        // Candidacy is judged on a repaired clone so the
        // retained value reaches repair (and its event log)
        // exactly as sent.
        let mut judged = value.clone();
        repair_envelope(kind, &mut judged);
        if let Err(rejection) = check_envelope(kind, &judged) {
            // ADR-304: an alias-conflicting envelope is the
            // action the model sent, not a prose example;
            // discarding it would let a trailing bare `done`
            // marker win. Poison exactly like a duplicate key.
            if rejection.alias_conflict.is_some() {
                return ReplyParse::Unparseable;
            }
            discarded_objects += 1;
            continue;
        }
        candidates.push(Candidate {
            action_bearing: is_action_bearing(&judged),
            bare_marker: is_bare_marker(&judged),
            value,
            start,
            end,
        });
    }
    let candidate_count = candidates.len();
    let retained = if candidates.len() == 1 {
        candidates.into_iter().next()
    } else {
        let action: Vec<usize> = candidates
            .iter()
            .enumerate()
            .filter(|(_, c)| c.action_bearing)
            .map(|(index, _)| index)
            .collect();
        match action.as_slice() {
            [only]
                if candidates
                    .iter()
                    .enumerate()
                    .all(|(index, c)| index == *only || c.bare_marker) =>
            {
                Some(candidates.into_iter().nth(*only).expect("index in range"))
            }
            _ => None,
        }
    };
    let Some(retained) = retained else {
        // No retained balanced candidate. Ambiguous balanced
        // candidates (two action-bearing, empty action plus a
        // marker) reject as before; only a reply with no
        // candidate at all may use the bounded closing repair,
        // searched after any discarded balanced objects so a
        // discarded example is never merged into the envelope.
        if candidate_count > 0 {
            return ReplyParse::Unparseable;
        }
        let ClosingRepairOutcome::Repaired(repaired) =
            closing_repair_candidate(kind, trimmed, last_span_end)
        else {
            return ReplyParse::Unparseable;
        };
        let mut detail = format!(
            "missing closing brace(s) appended ({} closer(s): {})",
            repaired.closers.len(),
            repaired.closers
        );
        if repaired.start > 0 {
            detail.push_str("; leading data discarded");
        }
        if repaired.discarded_bytes > repaired.start {
            detail.push_str("; trailing fence discarded");
        }
        if discarded_objects > 0 {
            detail.push_str(&format!(
                "; {discarded_objects} non-envelope object(s) discarded"
            ));
        }
        return ReplyParse::Extracted(TolerantExtraction {
            value: repaired.value,
            discarded_bytes: repaired.discarded_bytes,
            detail,
        });
    };
    // A repair-parseable action-bearing envelope trailing the
    // retained candidate is a second competing envelope whose
    // only defect is the missing closer(s): ambiguous, never a
    // silent keep-the-first guess (ADR-217). Bare markers and
    // unjudgeable tails keep ADR-092 behaviour.
    match closing_repair_candidate(kind, trimmed, retained.end) {
        ClosingRepairOutcome::Repaired(competitor) => {
            let mut judged = competitor.value.clone();
            repair_envelope(kind, &mut judged);
            if is_action_bearing(&judged) {
                return ReplyParse::Unparseable;
            }
        }
        // ADR-242/304: a duplicate-key or alias-conflicting
        // envelope trailing the retained candidate is a
        // competing envelope; never keep the first.
        ClosingRepairOutcome::Ambiguous => {
            return ReplyParse::Unparseable;
        }
        ClosingRepairOutcome::None => {}
    }
    let discarded_bytes = trimmed.len() - (retained.end - retained.start);
    let mut detail = match (retained.start > 0, retained.end < trimmed.len()) {
        (true, true) => "leading and trailing data discarded".to_string(),
        (true, false) => "leading data discarded".to_string(),
        (false, true) => "trailing data discarded".to_string(),
        (false, false) => "surrounding data discarded".to_string(),
    };
    if discarded_objects > 0 {
        detail.push_str(&format!(
            "; {discarded_objects} non-envelope object(s) discarded"
        ));
    }
    ReplyParse::Extracted(TolerantExtraction {
        value: retained.value,
        discarded_bytes,
        detail,
    })
}

/// Most missing closers the bounded closing repair appends
/// (ADR-217). Envelope nesting is shallow (root, array, item);
/// four covers a patch item missing `}]}` plus one level, and
/// anything deeper is truncation, not a dropped brace.
const MAX_MISSING_CLOSERS: usize = 4;

/// Deepest container nesting the closing-repair scan tracks.
/// Past this the reply is not an envelope shape and repair
/// refuses instead of scanning without bound.
const MAX_REPAIR_DEPTH: usize = 16;

struct ClosingRepair {
    value: Value,
    start: usize,
    closers: String,
    discarded_bytes: usize,
}

enum ClosingRepairOutcome {
    Repaired(ClosingRepair),
    /// The repair-parseable envelope carries duplicate keys
    /// (ADR-242) or conflicting alias copies (ADR-304):
    /// ambiguous, never a silent keep-the-first or
    /// discard-as-prose guess.
    Ambiguous,
    None,
}

/// One bounded missing-closer repair (ADR-217): find the first
/// `{` at or after `from`, scan its container stack (string-
/// and escape-aware), and append the missing closers in stack
/// order only when the text ends outside any string, on a
/// complete value boundary, with at most
/// [`MAX_MISSING_CLOSERS`] closers missing and no mismatched
/// or extra closer anywhere in the object. A single trailing
/// markdown fence line is discarded first. The repaired value
/// must pass the same repair + strict-decoding candidacy as a
/// balanced candidate, so an unknown field is never laundered
/// by the appended braces. `None` is fail-closed: the caller
/// keeps the existing rejection / re-prompt path.
fn closing_repair_candidate(
    kind: EnvelopeKind,
    trimmed: &str,
    from: usize,
) -> ClosingRepairOutcome {
    // Discard one trailing fence line (``` on its own line).
    let body = match trimmed.strip_suffix("```") {
        Some(head) if head.ends_with('\n') => head.trim_end(),
        _ => trimmed,
    };
    let from = from.min(body.len());
    let Some(found) = body[from..].find('{') else {
        return ClosingRepairOutcome::None;
    };
    let start = found + from;
    let text = &body[start..];
    let bytes = text.as_bytes();
    let mut stack: Vec<u8> = Vec::new();
    let mut in_string = false;
    let mut escaped = false;
    for &byte in bytes {
        if escaped {
            escaped = false;
        } else if in_string {
            match byte {
                b'\\' => escaped = true,
                b'"' => in_string = false,
                _ => {}
            }
        } else {
            match byte {
                b'"' => in_string = true,
                b'{' => {
                    stack.push(b'}');
                    if stack.len() > MAX_REPAIR_DEPTH {
                        return ClosingRepairOutcome::None;
                    }
                }
                b'[' => {
                    stack.push(b']');
                    if stack.len() > MAX_REPAIR_DEPTH {
                        return ClosingRepairOutcome::None;
                    }
                }
                b'}' | b']' if stack.pop() != Some(byte) => return ClosingRepairOutcome::None,
                _ => {}
            }
        }
    }
    if in_string || stack.is_empty() || stack.len() > MAX_MISSING_CLOSERS {
        return ClosingRepairOutcome::None;
    }
    // Complete value boundary only: after `,` or `:` a member
    // is unfinished, after `{` or `[` appending closers would
    // invent an empty container the model never sent.
    let Some(last) = bytes.iter().rev().find(|b| !b.is_ascii_whitespace()) else {
        return ClosingRepairOutcome::None;
    };
    if matches!(last, b',' | b':' | b'{' | b'[') {
        return ClosingRepairOutcome::None;
    }
    let closers: String = stack.iter().rev().map(|b| *b as char).collect();
    let repaired_text = format!("{text}{closers}");
    let Ok(value) = serde_json::from_str::<Value>(&repaired_text) else {
        return ClosingRepairOutcome::None;
    };
    let mut judged = value.clone();
    repair_envelope(kind, &mut judged);
    if let Err(rejection) = check_envelope(kind, &judged) {
        // ADR-304: a conflicting trailing envelope competes;
        // it is never discarded past the retained candidate.
        if rejection.alias_conflict.is_some() {
            return ClosingRepairOutcome::Ambiguous;
        }
        return ClosingRepairOutcome::None;
    }
    if has_duplicate_keys(&repaired_text) {
        return ClosingRepairOutcome::Ambiguous;
    }
    ClosingRepairOutcome::Repaired(ClosingRepair {
        value,
        start,
        closers,
        discarded_bytes: trimmed.len() - text.len(),
    })
}

/// Parse a stringified-JSON field (ADR-084) only when it carries
/// no duplicate object keys (ADR-242): last-wins parsing would
/// silently drop the first copy of a repeated field, so a
/// duplicate-key string stays uncoerced for rejection downstream
/// instead of being repaired into a guessed value.
fn parse_stringified_json(text: &str) -> Option<Value> {
    let trimmed = text.trim();
    let value: Value = serde_json::from_str(trimmed).ok()?;
    if has_duplicate_keys(trimmed) {
        return None;
    }
    Some(value)
}

pub use va_core::router_client::has_duplicate_keys;

/// Balanced top-level `{…}` spans, in order. String- and
/// escape-aware inside each object. An object that never closes
/// ends the scan: everything after its `{` is inside it, so no
/// inner object may be promoted (truncated-reply guard). A
/// balanced span is skipped whole even when it does not parse,
/// for the same reason.
fn balanced_object_spans(text: &str) -> Vec<(usize, usize)> {
    let bytes = text.as_bytes();
    let mut spans = Vec::new();
    let mut index = 0usize;
    while index < bytes.len() {
        if bytes[index] != b'{' {
            index += 1;
            continue;
        }
        let mut depth = 0usize;
        let mut in_string = false;
        let mut escaped = false;
        let mut cursor = index;
        let mut close = None;
        while cursor < bytes.len() {
            let byte = bytes[cursor];
            if escaped {
                escaped = false;
            } else if in_string {
                match byte {
                    b'\\' => escaped = true,
                    b'"' => in_string = false,
                    _ => {}
                }
            } else {
                match byte {
                    b'"' => in_string = true,
                    b'{' => depth += 1,
                    b'}' => {
                        depth -= 1;
                        if depth == 0 {
                            close = Some(cursor + 1);
                            break;
                        }
                    }
                    _ => {}
                }
            }
            cursor += 1;
        }
        let Some(end) = close else {
            break;
        };
        spans.push((index, end));
        index = end;
    }
    spans
}

/// A candidate carries an action when some field beyond `done`
/// holds meaningful content after repair: non-empty patches /
/// targets / files, a rewrite, a read, an abort reason, a
/// review judgment (`complete`, false included), a verify
/// command, single-patch fields. Empty placeholders were
/// already omitted by repair, so what remains is attempted
/// content.
fn is_action_bearing(value: &Value) -> bool {
    let Value::Object(map) = value else {
        return false;
    };
    map.iter().any(|(key, slot)| {
        key != "done"
            && match slot {
                Value::Null => false,
                Value::Array(items) => !items.is_empty(),
                Value::Object(child) => !child.is_empty(),
                Value::String(text) => !text.trim().is_empty(),
                Value::Bool(_) | Value::Number(_) => true,
            }
    })
}

/// A bare terminal marker: `{}` or `{"done":…}` and nothing
/// else. It states no action, so it never competes with an
/// action-bearing candidate (ADR-092).
fn is_bare_marker(value: &Value) -> bool {
    match value {
        Value::Object(map) => map.keys().all(|key| key == "done"),
        _ => false,
    }
}

/// Apply the deterministic input repairs for `kind` to a parsed
/// reply, in place, returning one note per coercion in field
/// order. A reply that needs no repair is returned byte-for-byte
/// the value it was; a reply whose shapes fall outside the
/// coercions is left exactly as sent for interpretation (or
/// rejection) downstream.
pub fn repair_envelope(kind: EnvelopeKind, value: &mut Value) -> Vec<InputRepair> {
    let mut repairs = Vec::new();
    // A stringified root: the whole envelope arrived as a JSON
    // string containing the object. Only an object/array result
    // is a repair; a string containing a scalar stays a string.
    if let Value::String(text) = value {
        if let Some(parsed) = parse_stringified_json(text) {
            if parsed.is_object() || parsed.is_array() {
                *value = parsed;
                repairs.push(InputRepair {
                    field: "$".to_string(),
                    coercion: "stringified_json",
                });
            }
        }
    }
    if let Value::Object(map) = value {
        repair_fields(map, kind.fields(), "", &mut repairs);
    }
    repairs
}

fn repair_fields(
    map: &mut serde_json::Map<String, Value>,
    specs: &[FieldSpec],
    prefix: &str,
    repairs: &mut Vec<InputRepair>,
) {
    for spec in specs {
        let path = if prefix.is_empty() {
            spec.name.to_string()
        } else {
            format!("{prefix}.{}", spec.name)
        };
        // ADR-089: an optional field carrying only an empty
        // placeholder (`"read":{}`, `"abort":""`,
        // `"recipe":[]`) means null-or-omitted. Remove it before
        // interpretation so the placeholder cannot be mistaken
        // for an attempted read/abort/recipe; the repair note
        // names the field and the exact empty shape.
        if spec.empty_omitted {
            if let Some(coercion) = map.get(spec.name).and_then(empty_shape_coercion) {
                map.remove(spec.name);
                repairs.push(InputRepair {
                    field: path,
                    coercion,
                });
                continue;
            }
        }
        let Some(slot) = map.get_mut(spec.name) else {
            // Never invent a missing field.
            continue;
        };
        repair_value(slot, spec, &path, repairs);
    }
}

fn repair_value(slot: &mut Value, spec: &FieldSpec, path: &str, repairs: &mut Vec<InputRepair>) {
    match spec.kind {
        FieldKind::Bool => {
            if let Value::String(text) = slot {
                let parsed = match text.trim().to_ascii_lowercase().as_str() {
                    "true" => Some(true),
                    "false" => Some(false),
                    _ => None,
                };
                if let Some(parsed) = parsed {
                    *slot = Value::Bool(parsed);
                    repairs.push(InputRepair {
                        field: path.to_string(),
                        coercion: "boolean_string",
                    });
                }
            }
        }
        FieldKind::Number => {
            if let Value::String(text) = slot {
                if let Some(number) = parse_numeric_string(text) {
                    *slot = Value::Number(number);
                    repairs.push(InputRepair {
                        field: path.to_string(),
                        coercion: "numeric_string",
                    });
                }
            }
        }
        FieldKind::Object => {
            if let Value::String(text) = slot {
                if let Some(parsed) = parse_stringified_json(text) {
                    if parsed.is_object() {
                        *slot = parsed;
                        repairs.push(InputRepair {
                            field: path.to_string(),
                            coercion: "stringified_json",
                        });
                    }
                }
            }
            if let Value::Object(map) = slot {
                repair_fields(map, spec.children, path, repairs);
            }
        }
        FieldKind::Array => {
            // ADR-089: an empty object/string where the schema
            // expects an array is the same no-items statement as
            // `[]` (`"patches":{}`, `"missing":""`). Non-empty
            // wrong shapes stay untouched for rejection.
            let empty_coercion = match slot {
                Value::Object(map) if map.is_empty() => Some("empty_object_as_empty_array"),
                Value::String(text) if text.trim().is_empty() => {
                    Some("empty_string_as_empty_array")
                }
                _ => None,
            };
            if let Some(coercion) = empty_coercion {
                *slot = Value::Array(Vec::new());
                repairs.push(InputRepair {
                    field: path.to_string(),
                    coercion,
                });
            }
            if let Value::String(text) = slot {
                if let Some(parsed) = parse_stringified_json(text) {
                    if parsed.is_array() {
                        *slot = parsed;
                        repairs.push(InputRepair {
                            field: path.to_string(),
                            coercion: "stringified_json",
                        });
                    } else if parsed.is_object() && !spec.children.is_empty() {
                        // ADR-172: a stringified single item
                        // where an array of items is expected.
                        *slot = Value::Array(vec![parsed]);
                        repairs.push(InputRepair {
                            field: path.to_string(),
                            coercion: "stringified_single_object_as_array",
                        });
                    }
                }
            }
            // ADR-172: the single-item shapes weak models emit
            // instead of a one-element array — `"patches":{…}`
            // / `"targets":{…}` for object arrays, and
            // `"files":"src/a.rs"` / `"missing":"…"` for string
            // arrays. Wrapping is semantics-preserving and
            // unambiguous (the item is fully present; nothing
            // is invented), and strict decoding still judges
            // the wrapped item's keys. A non-empty object for a
            // string array, or a plain string for an object
            // array, carries no such reading and stays for
            // rejection.
            let single_coercion = match &*slot {
                Value::Object(map) if !map.is_empty() && !spec.children.is_empty() => {
                    Some("single_object_as_array")
                }
                Value::String(text) if !text.trim().is_empty() && spec.children.is_empty() => {
                    Some("single_string_as_array")
                }
                _ => None,
            };
            if let Some(coercion) = single_coercion {
                let item = std::mem::replace(slot, Value::Null);
                *slot = Value::Array(vec![item]);
                repairs.push(InputRepair {
                    field: path.to_string(),
                    coercion,
                });
            }
            if let Value::Array(items) = slot {
                for (index, item) in items.iter_mut().enumerate() {
                    let item_path = format!("{path}[{index}]");
                    // A stringified object item (`patches` /
                    // `targets` entries sent as strings).
                    if !spec.children.is_empty() {
                        if let Value::String(text) = item {
                            if let Some(parsed) = parse_stringified_json(text) {
                                if parsed.is_object() {
                                    *item = parsed;
                                    repairs.push(InputRepair {
                                        field: item_path.clone(),
                                        coercion: "stringified_json",
                                    });
                                }
                            }
                        }
                    }
                    if let Value::Object(map) = item {
                        repair_fields(map, spec.children, &item_path, repairs);
                    }
                }
            }
        }
        // Text and Any are never coerced: a number where text is
        // expected stays a number for interpretation to judge.
        FieldKind::Text | FieldKind::Any => {}
    }
}

/// One strict-decoding rejection (ADR-085): the offending field
/// path and the known fields at that level, so the denial hint
/// can name both the fault and the sanctioned next move.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EnvelopeRejection {
    pub field: String,
    pub known: Vec<&'static str>,
    /// ADR-304: the alias group whose copies disagree, when
    /// the rejection is a conflict rather than an unknown
    /// field. Extraction poisons on it (below): a conflicting
    /// envelope is the action the model sent, never prose to
    /// discard past a trailing bare `done` marker.
    pub alias_conflict: Option<Vec<&'static str>>,
}

impl EnvelopeRejection {
    /// The denial-with-hint detail: what was rejected and the
    /// one sanctioned next move.
    pub fn detail(&self) -> String {
        if let Some(group) = &self.alias_conflict {
            return format!(
                "conflicting alias copies at `{}` ({} state one fact and disagree); \
                 re-emit and state only one of them",
                self.field,
                group
                    .iter()
                    .map(|name| format!("`{name}`"))
                    .collect::<Vec<_>>()
                    .join(" / ")
            );
        }
        format!(
            "unknown field `{}`; re-emit with only known fields: {}",
            self.field,
            self.known.join(", ")
        )
    }
}

/// Strict exact-key decoding for a live envelope (ADR-085):
/// every key, at the top level and inside nested objects
/// (`patches[0]`, `targets[0]`, `read`, `rewrite`), must be a
/// field the schema carries — legacy aliases included, since
/// the planner has always accepted them. The first unknown key
/// (in the reply's own key order) is the rejection. A
/// non-object reply is not judged here: null/empty shapes keep
/// their existing interpretation (empty-action re-prompt,
/// review rejection), because their fault is absence, not an
/// unknown field. Wrong types are likewise left to
/// interpretation; this check is exact-key only.
pub fn check_envelope(kind: EnvelopeKind, value: &Value) -> Result<(), EnvelopeRejection> {
    if let Value::Object(map) = value {
        check_fields(map, kind.fields(), "")?;
    }
    Ok(())
}

/// Legacy alias groups (ADR-304): names stating one fact,
/// in the planner's precedence order. A group applies at a
/// level only through the names that level's schema carries
/// (a Boss target states file/path and block_hash/hash; a
/// patch states the full trios).
const ALIAS_GROUPS: &[&[&str]] = &[
    &["file", "path", "filename"],
    &["target_hash", "block_hash", "hash"],
    &["replacement", "content", "text"],
];

fn check_fields(
    map: &serde_json::Map<String, Value>,
    specs: &[FieldSpec],
    prefix: &str,
) -> Result<(), EnvelopeRejection> {
    // ADR-304: alias copies present and disagreeing refuse
    // whole instead of the planner's silent precedence
    // picking the first copy (a null or malformed first copy
    // even shadowed a readable alias). Exact agreement and
    // a single alias parse as before; repair has already
    // removed empty optional placeholders, so an empty
    // optional alias beside a stated one never reaches here.
    for group in ALIAS_GROUPS {
        let present: Vec<&&str> = group
            .iter()
            .filter(|name| specs.iter().any(|s| s.name == **name) && map.contains_key(**name))
            .collect();
        if present.len() < 2 {
            continue;
        }
        let first = &map[*present[0]];
        if let Some(conflicting) = present[1..].iter().find(|name| &map[***name] != first) {
            let field = if prefix.is_empty() {
                (*conflicting).to_string()
            } else {
                format!("{prefix}.{conflicting}")
            };
            return Err(EnvelopeRejection {
                field,
                known: specs.iter().map(|s| s.name).collect(),
                alias_conflict: Some(
                    group
                        .iter()
                        .filter(|name| specs.iter().any(|s| s.name == **name))
                        .copied()
                        .collect(),
                ),
            });
        }
    }
    for (key, slot) in map {
        let path = if prefix.is_empty() {
            key.clone()
        } else {
            format!("{prefix}.{key}")
        };
        let Some(spec) = specs.iter().find(|s| s.name == key) else {
            return Err(EnvelopeRejection {
                field: path,
                known: specs.iter().map(|s| s.name).collect(),
                alias_conflict: None,
            });
        };
        match slot {
            Value::Object(child) if !spec.children.is_empty() => {
                check_fields(child, spec.children, &path)?;
            }
            Value::Array(items) if !spec.children.is_empty() => {
                for (index, item) in items.iter().enumerate() {
                    if let Value::Object(child) = item {
                        check_fields(child, spec.children, &format!("{path}[{index}]"))?;
                    }
                }
            }
            _ => {}
        }
    }
    Ok(())
}

/// The repair rule for an empty placeholder shape (ADR-089),
/// or `None` when the value carries information. Whitespace-only
/// text is empty; `null` is already the sanctioned omitted
/// spelling and needs no repair.
fn empty_shape_coercion(value: &Value) -> Option<&'static str> {
    match value {
        Value::Object(map) if map.is_empty() => Some("empty_object_omitted"),
        Value::Array(items) if items.is_empty() => Some("empty_array_omitted"),
        Value::String(text) if text.trim().is_empty() => Some("empty_string_omitted"),
        _ => None,
    }
}

/// A numeric string as a JSON number: integer first (exact),
/// then a finite float. Anything else (`"12x"`, `""`, `"NaN"`,
/// `"inf"`) is not a number and stays a string.
fn parse_numeric_string(text: &str) -> Option<serde_json::Number> {
    let text = text.trim();
    if text.is_empty() {
        return None;
    }
    if let Ok(int) = text.parse::<i64>() {
        return Some(serde_json::Number::from(int));
    }
    if let Ok(uint) = text.parse::<u64>() {
        return Some(serde_json::Number::from(uint));
    }
    let float = text.parse::<f64>().ok()?;
    if float.is_finite() {
        serde_json::Number::from_f64(float)
    } else {
        None
    }
}

#[cfg(test)]
mod tests {

    #[test]
    fn atomic_envelope_strict_nested_keys() {
        // ADR-098: `atomic` is a known nested Boss-plan field;
        // unknown nested keys reject by name, and an empty
        // object placeholder is omitted like other optional
        // fields (ADR-089).
        let value: Value = serde_json::from_str(
            r#"{"targets":[],"done":false,"atomic":{"symbol":"format_price","files":["src/pricing.rs","src/cart.rs"]}}"#,
        )
        .unwrap();
        assert!(check_envelope(EnvelopeKind::BossPlan, &value).is_ok());
        let bad: Value = serde_json::from_str(
            r#"{"targets":[],"done":false,"atomic":{"symbol":"format_price","files":[],"force":true}}"#,
        )
        .unwrap();
        let rejection = check_envelope(EnvelopeKind::BossPlan, &bad).unwrap_err();
        assert_eq!(rejection.field, "atomic.force");
        let mut empty: Value =
            serde_json::from_str(r#"{"targets":[],"done":false,"atomic":{}}"#).unwrap();
        let repairs = repair_envelope(EnvelopeKind::BossPlan, &mut empty);
        assert!(empty.get("atomic").is_none(), "empty placeholder omitted");
        assert!(repairs
            .iter()
            .any(|r| r.field == "atomic" && r.coercion == "empty_object_omitted"));
    }

    #[test]
    fn hashline_envelope_strict() {
        // ADR-145: hashline is a known nested array on the
        // code envelope; unknown nested keys reject by name.
        let value: Value = serde_json::from_str(
            r#"{"hashline":[{"file":"src/lib.rs","start":"2#AB34","end":"3#CD56","replacement":"    2"}],"done":false}"#,
        )
        .unwrap();
        assert!(check_envelope(EnvelopeKind::CodePatch, &value).is_ok());
        let bad: Value = serde_json::from_str(
            r#"{"hashline":[{"file":"src/lib.rs","start":"2#AB34","radius":3,"replacement":"x"}],"done":false}"#,
        )
        .unwrap();
        let rejection = check_envelope(EnvelopeKind::CodePatch, &bad).unwrap_err();
        assert_eq!(rejection.field, "hashline[0].radius");
    }

    #[test]
    fn graph_query_envelope_strict_and_numeric_string_depth() {
        // ADR-096: graph_query is a known nested field on boss
        // and code envelopes; unknown nested keys reject by
        // name; depth as a numeric string coerces (ADR-084's
        // first live numeric field).
        let mut value: Value = serde_json::from_str(
            r#"{"graph_query":{"kind":"callers","target":"add","depth":"2"},"done":false}"#,
        )
        .unwrap();
        let repairs = repair_envelope(EnvelopeKind::BossPlan, &mut value);
        assert_eq!(value["graph_query"]["depth"], Value::from(2));
        assert!(repairs
            .iter()
            .any(|r| r.field == "graph_query.depth" && r.coercion == "numeric_string"));
        assert!(check_envelope(EnvelopeKind::BossPlan, &value).is_ok());
        assert!(check_envelope(EnvelopeKind::CodePatch, &value).is_ok());

        let bad: Value = serde_json::from_str(
            r#"{"graph_query":{"kind":"callers","target":"add","radius":3},"done":false}"#,
        )
        .unwrap();
        let rejection = check_envelope(EnvelopeKind::CodePatch, &bad).unwrap_err();
        assert_eq!(rejection.field, "graph_query.radius");

        // Empty placeholder graph_query is omitted (ADR-089).
        let mut empty: Value = serde_json::from_str(r#"{"graph_query":{},"done":false}"#).unwrap();
        repair_envelope(EnvelopeKind::CodePatch, &mut empty);
        assert!(empty.get("graph_query").is_none());
    }

    #[test]
    fn finder_envelope_strict_on_boss_only() {
        // ADR-146: finder is a known nested field on the boss
        // envelope only; unknown nested keys reject by name, and
        // the code envelope does not sanction it (the coder
        // orients via graph_query/read, never dispatches search).
        let value: Value = serde_json::from_str(
            r#"{"finder":{"question":"where?","terms":["retry_budget"]},"done":false}"#,
        )
        .unwrap();
        assert!(check_envelope(EnvelopeKind::BossPlan, &value).is_ok());
        let rejection = check_envelope(EnvelopeKind::CodePatch, &value).unwrap_err();
        assert_eq!(rejection.field, "finder");
        let bad: Value = serde_json::from_str(
            r#"{"finder":{"question":"where?","terms":["ab"],"radius":3},"done":false}"#,
        )
        .unwrap();
        let rejection = check_envelope(EnvelopeKind::BossPlan, &bad).unwrap_err();
        assert_eq!(rejection.field, "finder.radius");
    }

    #[test]
    fn slice_spec_envelope_strict_on_boss_only() {
        // ADR-147: spec is a known nested field on the boss
        // envelope only; unknown nested keys reject by name,
        // and the code envelope does not sanction it (the
        // coder receives declared terms, never declares them).
        let value: Value = serde_json::from_str(
            r#"{"spec":{"success":"cargo test","retry":"persist"},"done":false}"#,
        )
        .unwrap();
        assert!(check_envelope(EnvelopeKind::BossPlan, &value).is_ok());
        let rejection = check_envelope(EnvelopeKind::CodePatch, &value).unwrap_err();
        assert_eq!(rejection.field, "spec");
        let bad: Value =
            serde_json::from_str(r#"{"spec":{"retry":"persist","budget":3},"done":false}"#)
                .unwrap();
        let rejection = check_envelope(EnvelopeKind::BossPlan, &bad).unwrap_err();
        assert_eq!(rejection.field, "spec.budget");
    }

    #[test]
    fn graph_query_path_to_field_strict() {
        // ADR-100: kind `path` carries `to`; the field is
        // sanctioned on both envelopes, unknown keys still
        // reject by name.
        let value: Value = serde_json::from_str(
            r#"{"graph_query":{"kind":"path","target":"a","to":"b","depth":4},"done":false}"#,
        )
        .unwrap();
        assert!(check_envelope(EnvelopeKind::BossPlan, &value).is_ok());
        assert!(check_envelope(EnvelopeKind::CodePatch, &value).is_ok());
        let bad: Value = serde_json::from_str(
            r#"{"graph_query":{"kind":"path","target":"a","to":"b","via":"c"},"done":false}"#,
        )
        .unwrap();
        let rejection = check_envelope(EnvelopeKind::BossPlan, &bad).unwrap_err();
        assert_eq!(rejection.field, "graph_query.via");
    }
    use super::*;
    use serde_json::json;

    #[test]
    fn trailing_done_marker_after_patch_envelope_extracts() {
        // Live regression (create-wordfreq-cli): a valid patch
        // envelope followed by a trailing `{"done":true}` object
        // killed the step twice-class — strict parsing failed on
        // the extra data and first-`{`-to-last-`}` spanned both
        // objects. The patch envelope is the one action-bearing
        // candidate; the bare marker is discarded and counted,
        // never merged (merging would let `done` swallow the
        // patches in interpretation).
        let envelope = r#"{"patches":[{"file":"src/main.rs","target_hash":"1A2B","replacement":"fn main() { println!(\"{}\", 1); }"}],"read":{},"done":false}"#;
        let reply = format!("{envelope}\n{{\"done\":true}}");
        let ReplyParse::Extracted(extraction) =
            parse_envelope_reply(EnvelopeKind::CodePatch, &reply)
        else {
            panic!("the wordfreq shape must extract");
        };
        assert_eq!(extraction.discarded_bytes, "\n{\"done\":true}".len());
        assert!(
            extraction.detail.contains("trailing"),
            "detail: {}",
            extraction.detail
        );
        // Retained as sent: repair still owns the `read:{}`
        // omission (ADR-089) and its event.
        assert_eq!(extraction.value["read"], json!({}));
        let mut value = extraction.value;
        let repairs = repair_envelope(EnvelopeKind::CodePatch, &mut value);
        assert_eq!(repairs.len(), 1);
        assert_eq!(repairs[0].coercion, "empty_object_omitted");
        assert!(check_envelope(EnvelopeKind::CodePatch, &value).is_ok());
        assert_eq!(value["done"], json!(false), "done is not claimed");
    }

    #[test]
    fn leading_prose_and_fences_extract_single_envelope() {
        let reply = "Here is the patch:\n```json\n{\"complete\":true,\"missing\":[]}\n```\nDone.";
        let ReplyParse::Extracted(extraction) =
            parse_envelope_reply(EnvelopeKind::CompletionReview, reply)
        else {
            panic!("fenced review must extract");
        };
        assert_eq!(extraction.value["complete"], json!(true));
        assert!(extraction.discarded_bytes > 0);
        assert!(extraction.detail.contains("leading and trailing"));

        // A clean reply is strict: no extraction, nothing logged.
        assert!(matches!(
            parse_envelope_reply(EnvelopeKind::CodePatch, " {\"done\":true}\n"),
            ReplyParse::Strict(_)
        ));
        // A lone bare marker with prose is the sole candidate and
        // is retained for interpretation.
        let ReplyParse::Extracted(extraction) =
            parse_envelope_reply(EnvelopeKind::CodePatch, "No change needed. {\"done\":true}")
        else {
            panic!("sole done marker must extract");
        };
        assert_eq!(extraction.value, json!({"done": true}));
    }

    #[test]
    fn ambiguous_or_unjudgeable_extraction_rejects_as_today() {
        // Two action-bearing envelopes: ambiguous, never a guess.
        let two_patches = concat!(
            r#"{"patches":[{"file":"a.rs","target_hash":"1A2B","replacement":"x"}],"done":false}"#,
            "\n",
            r#"{"patches":[{"file":"b.rs","target_hash":"3C4D","replacement":"y"}],"done":false}"#
        );
        assert_eq!(
            parse_envelope_reply(EnvelopeKind::CodePatch, two_patches),
            ReplyParse::Unparseable
        );
        // An empty action plus a done marker contradict each
        // other; neither is action-bearing, so no extraction.
        assert_eq!(
            parse_envelope_reply(
                EnvelopeKind::CodePatch,
                "{\"patches\":[],\"done\":false}\n{\"done\":true}"
            ),
            ReplyParse::Unparseable
        );
        // An unknown field fails strict candidacy (ADR-085):
        // prose around it does not launder it into acceptance.
        assert_eq!(
            parse_envelope_reply(
                EnvelopeKind::CodePatch,
                "patch: {\"thought\":\"hmm\",\"patches\":[],\"done\":false}"
            ),
            ReplyParse::Unparseable
        );
        // ADR-217 supersedes the old expectation here: this
        // exact shape (complete content, one missing closing
        // brace) is the wave-121 eval loss and now extracts via
        // the bounded closing repair — the outer envelope, never
        // its inner patch item promoted alone. Deeper truncation
        // still rejects; see the closing-repair test below.
        let ReplyParse::Extracted(extraction) = parse_envelope_reply(
            EnvelopeKind::CodePatch,
            r#"{"patches":[{"file":"a.rs","target_hash":"1A2B","replacement":"x"}],"done":false"#,
        ) else {
            panic!("missing closing brace must extract");
        };
        assert_eq!(extraction.value["patches"][0]["file"], json!("a.rs"));
        assert_eq!(extraction.value["done"], json!(false));
        assert!(
            extraction.detail.contains("missing closing brace"),
            "detail: {}",
            extraction.detail
        );
        // No object at all stays unparseable.
        assert_eq!(
            parse_envelope_reply(EnvelopeKind::BossPlan, "I cannot do that."),
            ReplyParse::Unparseable
        );
    }

    #[test]
    fn missing_closing_braces_repair_bounded_and_fail_closed() {
        // ADR-217 accept matrix: complete content, only final
        // closers missing (1, 2, and 3), across all three kinds,
        // with prose/fence around it. Braces inside a string
        // never count toward the stack.
        let cases: &[(EnvelopeKind, &str)] = &[
            (
                EnvelopeKind::CodePatch,
                r#"{"patches":[{"file":"a.rs","target_hash":"1A2B","replacement":"fn f() { }"}],"done":false"#,
            ),
            (
                EnvelopeKind::CodePatch,
                r#"{"patches":[{"file":"a.rs","target_hash":"1A2B","replacement":"x"}"#,
            ),
            (
                EnvelopeKind::CodePatch,
                r#"{"patches":[{"file":"a.rs","target_hash":"1A2B","replacement":"x""#,
            ),
            (
                EnvelopeKind::BossPlan,
                r#"{"targets":[{"file":"a.rs"}],"done":false"#,
            ),
            (
                EnvelopeKind::CompletionReview,
                r#"{"complete":true,"missing":[]"#,
            ),
            (
                EnvelopeKind::CodePatch,
                "patch:\n```json\n{\"done\":true,\"patches\":[]\n```",
            ),
        ];
        for (kind, reply) in cases {
            let ReplyParse::Extracted(extraction) = parse_envelope_reply(*kind, reply) else {
                panic!("must repair: {reply}");
            };
            assert!(
                extraction.detail.contains("missing closing brace"),
                "detail: {}",
                extraction.detail
            );
            let mut judged = extraction.value.clone();
            repair_envelope(*kind, &mut judged);
            assert!(check_envelope(*kind, &judged).is_ok(), "reply: {reply}");
        }

        // Reject matrix: truncation or ambiguity is never
        // guessed into an envelope.
        let rejects: &[(EnvelopeKind, &str)] = &[
            // Cut inside a string.
            (
                EnvelopeKind::CodePatch,
                r#"{"patches":[{"file":"a.rs","target_hash":"1A2B","replacement":"x"#,
            ),
            // Unfinished member: trailing comma / colon / literal.
            (EnvelopeKind::CodePatch, r#"{"done":false,"#),
            (EnvelopeKind::CodePatch, r#"{"done":"#),
            (EnvelopeKind::CodePatch, r#"{"done":tru"#),
            // Appending closers would invent an empty container.
            (EnvelopeKind::CodePatch, r#"{"patches":[{"#),
            (EnvelopeKind::CodePatch, r#"{"read":{"#),
            // Unknown field is not laundered by appended braces.
            (
                EnvelopeKind::CodePatch,
                r#"{"thought":"hmm","patches":[],"done":false"#,
            ),
            // Mismatched closer is rewritten never.
            (
                EnvelopeKind::CodePatch,
                r#"{"patches":[{"file":"a.rs","target_hash":"1A2B","replacement":"x"}}"#,
            ),
            // More than four missing closers is truncation.
            (
                EnvelopeKind::CompletionReview,
                r#"{"complete":false,"missing":[[[[["x""#,
            ),
            // Two envelopes, the second missing its brace:
            // ambiguous, the first is not silently kept.
            (
                EnvelopeKind::CodePatch,
                concat!(
                    r#"{"patches":[{"file":"a.rs","target_hash":"1A2B","replacement":"x"}],"done":false}"#,
                    "\n",
                    r#"{"patches":[{"file":"b.rs","target_hash":"3C4D","replacement":"y"}],"done":false"#
                ),
            ),
            // A bare marker plus a repair-parseable action
            // envelope contradicts itself the same way.
            (
                EnvelopeKind::CodePatch,
                "{\"done\":true}\n{\"patches\":[{\"file\":\"b.rs\",\"target_hash\":\"3C4D\",\"replacement\":\"y\"}],\"done\":false",
            ),
            // Missing brace plus trailing prose is not repaired
            // by discarding the prose.
            (
                EnvelopeKind::CodePatch,
                "{\"patches\":[],\"done\":false and more",
            ),
        ];
        for (kind, reply) in rejects {
            assert_eq!(
                parse_envelope_reply(*kind, reply),
                ReplyParse::Unparseable,
                "must reject: {reply}"
            );
        }

        // A trailing bare marker missing its brace still never
        // competes with a retained action envelope (ADR-092).
        let reply = concat!(
            r#"{"patches":[{"file":"a.rs","target_hash":"1A2B","replacement":"x"}],"done":false}"#,
            "\n{\"done\":true"
        );
        let ReplyParse::Extracted(extraction) =
            parse_envelope_reply(EnvelopeKind::CodePatch, reply)
        else {
            panic!("bare trailing marker must not compete");
        };
        assert_eq!(extraction.value["done"], json!(false));
    }

    #[test]
    fn duplicate_envelope_keys_fail_closed_never_last_wins() {
        // ADR-242: serde_json keeps the last duplicate key, so a
        // weak model repeating a field silently discarded the
        // first value: patches replaced by a later empty list,
        // `done` flipped, a patch item's replacement swapped.
        // Every envelope path refuses instead of guessing which
        // copy the model meant; the JSON-repair re-prompt decides.
        for reply in [
            // Strict whole reply, top-level and nested, escaped
            // spelling of the same key, identical values included.
            r#"{"patches":[{"file":"a.rs","target_hash":"1A2B","replacement":"x"}],"patches":[],"done":false}"#,
            r#"{"done":true,"done":true}"#,
            r#"{"patches":[{"file":"a.rs","file":"b.rs","target_hash":"1A2B","replacement":"x"}],"done":false}"#,
            "{\"done\":false,\"\\u0064one\":true}",
            // Extraction: a duplicate-key action envelope must not
            // be discarded as prose so a trailing bare marker wins.
            concat!(
                r#"{"patches":[{"file":"a.rs","target_hash":"1A2B","replacement":"x"}],"patches":[],"done":false}"#,
                "\n{\"done\":true}"
            ),
            // Closing repair must not launder duplicates either,
            // alone or trailing a retained valid envelope.
            r#"{"done":false,"done":true"#,
            concat!(
                r#"{"patches":[{"file":"a.rs","target_hash":"1A2B","replacement":"x"}],"done":false}"#,
                "\n",
                r#"{"patches":[{"file":"b.rs","target_hash":"3C4D","replacement":"y"}],"patches":[],"done":false"#
            ),
        ] {
            assert_eq!(
                parse_envelope_reply(EnvelopeKind::CodePatch, reply),
                ReplyParse::Unparseable,
                "must reject: {reply}"
            );
        }
        // A duplicate-key non-envelope example in prose is still
        // discarded as before; only envelope-shaped ambiguity
        // poisons the reply.
        let reply = concat!(
            r#"example {"thought":"a","thought":"b"} "#,
            r#"{"patches":[{"file":"a.rs","target_hash":"1A2B","replacement":"x"}],"done":false}"#
        );
        let ReplyParse::Extracted(extraction) =
            parse_envelope_reply(EnvelopeKind::CodePatch, reply)
        else {
            panic!("non-envelope duplicate example must not poison");
        };
        assert_eq!(extraction.value["patches"][0]["file"], json!("a.rs"));
        // Braces and repeated key shapes inside a replacement
        // string are content, never keys.
        assert!(matches!(
            parse_envelope_reply(
                EnvelopeKind::CodePatch,
                r#"{"patches":[{"file":"a.rs","target_hash":"1A2B","replacement":"{\"done\":true,\"done\":false}"}],"done":false}"#
            ),
            ReplyParse::Strict(_)
        ));
        // Stringified JSON repair refuses duplicates the same
        // way: the string stays uncoerced for rejection instead
        // of last-wins parsing.
        let mut value = json!({
            "patches": "[{\"file\":\"a.rs\",\"file\":\"b.rs\",\"target_hash\":\"1A2B\",\"replacement\":\"x\"}]",
            "done": false
        });
        let repairs = repair_envelope(EnvelopeKind::CodePatch, &mut value);
        assert!(value["patches"].is_string(), "value: {value}");
        assert!(repairs.is_empty(), "repairs: {repairs:?}");
    }

    #[test]
    fn boolean_strings_coerce_where_bool_expected() {
        let mut value = json!({"done": "true", "patches": []});
        let repairs = repair_envelope(EnvelopeKind::CodePatch, &mut value);
        assert_eq!(value["done"], json!(true));
        assert_eq!(
            repairs,
            vec![InputRepair {
                field: "done".to_string(),
                coercion: "boolean_string"
            }]
        );
        let mut value = json!({"complete": " False ", "missing": []});
        repair_envelope(EnvelopeKind::CompletionReview, &mut value);
        assert_eq!(value["complete"], json!(false));
    }

    #[test]
    fn stringified_objects_and_arrays_parse_where_expected() {
        let mut value = json!({
            "patches": "[{\"file\":\"src/lib.rs\",\"target_hash\":\"1A2B\",\"replacement\":\"x\"}]",
            "read": "{\"file\":\"src/lib.rs\"}",
            "done": false
        });
        let repairs = repair_envelope(EnvelopeKind::CodePatch, &mut value);
        assert!(value["patches"].is_array(), "value: {value}");
        assert_eq!(value["patches"][0]["file"], json!("src/lib.rs"));
        assert_eq!(value["read"]["file"], json!("src/lib.rs"));
        let fields: Vec<&str> = repairs.iter().map(|r| r.field.as_str()).collect();
        assert_eq!(fields, vec!["patches", "read"]);
        assert!(repairs.iter().all(|r| r.coercion == "stringified_json"));
    }

    #[test]
    fn single_item_shapes_wrap_where_array_expected() {
        // ADR-172: `"patches":{…}` (and its stringified twin),
        // `"targets":{…}`, `"files":"src/a.rs"`, and a review's
        // `"missing":"…"` are one fully-present item missing
        // only its brackets. Wrapping repairs them; strict
        // decoding still judges the wrapped item, and shapes
        // with no such reading stay untouched for rejection.
        let mut value = json!({
            "patches": {"file": "src/lib.rs", "target_hash": "1A2B", "replacement": "x"},
            "done": false
        });
        let repairs = repair_envelope(EnvelopeKind::CodePatch, &mut value);
        assert_eq!(value["patches"][0]["file"], json!("src/lib.rs"));
        assert_eq!(repairs[0].coercion, "single_object_as_array");
        assert!(check_envelope(EnvelopeKind::CodePatch, &value).is_ok());

        let mut value = json!({
            "patches": "{\"file\":\"src/lib.rs\",\"target_hash\":\"1A2B\",\"replacement\":\"x\"}",
            "done": false
        });
        let repairs = repair_envelope(EnvelopeKind::CodePatch, &mut value);
        assert_eq!(value["patches"][0]["file"], json!("src/lib.rs"));
        assert_eq!(repairs[0].coercion, "stringified_single_object_as_array");

        let mut value = json!({
            "files": "src/a.rs",
            "targets": {"file": "src/a.rs", "block_hash": "1A2B"},
            "done": false
        });
        let repairs = repair_envelope(EnvelopeKind::BossPlan, &mut value);
        assert_eq!(value["files"], json!(["src/a.rs"]));
        assert_eq!(value["targets"][0]["file"], json!("src/a.rs"));
        assert!(repairs
            .iter()
            .any(|r| r.field == "files" && r.coercion == "single_string_as_array"));
        assert!(check_envelope(EnvelopeKind::BossPlan, &value).is_ok());

        let mut value = json!({"complete": false, "missing": "the total line"});
        repair_envelope(EnvelopeKind::CompletionReview, &mut value);
        assert_eq!(value["missing"], json!(["the total line"]));

        // An unknown key inside a wrapped item still rejects by
        // name: wrapping never launders strict decoding.
        let mut value = json!({
            "patches": {"file": "a.rs", "target_hash": "1A2B", "replacement": "x", "force": true},
            "done": false
        });
        repair_envelope(EnvelopeKind::CodePatch, &mut value);
        let rejection = check_envelope(EnvelopeKind::CodePatch, &value).unwrap_err();
        assert_eq!(rejection.field, "patches[0].force");

        // No-reading shapes stay exactly as sent: a plain string
        // for an object array, an object for a string array.
        let mut value = json!({"patches": "src/lib.rs", "done": false});
        assert!(repair_envelope(EnvelopeKind::CodePatch, &mut value).is_empty());
        assert_eq!(value["patches"], json!("src/lib.rs"));
        let mut value = json!({"files": {"src/a.rs": true}, "done": false});
        assert!(repair_envelope(EnvelopeKind::BossPlan, &mut value).is_empty());
        assert!(value["files"].is_object());
    }

    #[test]
    fn stringified_root_and_items_parse() {
        let inner =
            json!({"targets": ["{\"file\":\"a.rs\",\"block_hash\":\"1A2B\"}"], "done": false});
        let mut value = Value::String(inner.to_string());
        let repairs = repair_envelope(EnvelopeKind::BossPlan, &mut value);
        assert_eq!(value["targets"][0]["file"], json!("a.rs"));
        let fields: Vec<&str> = repairs.iter().map(|r| r.field.as_str()).collect();
        assert_eq!(fields, vec!["$", "targets[0]"]);
    }

    #[test]
    fn numeric_strings_coerce_where_number_expected() {
        // No current envelope field is numeric, so the rule is
        // exercised directly on the field machinery: it must be
        // ready and exact before a schema gains a number, and it
        // must never fire on a text field meanwhile.
        let spec = field("count", FieldKind::Number);
        let mut slot = json!("42");
        let mut repairs = Vec::new();
        repair_value(&mut slot, &spec, "count", &mut repairs);
        assert_eq!(slot, json!(42));
        assert_eq!(repairs[0].coercion, "numeric_string");
        let mut slot = json!("-2.5");
        repair_value(&mut slot, &spec, "count", &mut Vec::new());
        assert_eq!(slot, json!(-2.5));
    }

    #[test]
    fn empty_optional_shapes_are_omitted_with_field_notes() {
        // Live-eval regression (create-wordfreq-cli, wave 10):
        // the code reply carried real patches plus `"read":{}`
        // where null/omitted was expected, and the placeholder
        // survived repair into a step-1 death. The empty object
        // is now omitted deterministically and logged by field.
        let mut value = json!({
            "patches": [{
                "file": "src/main.rs",
                "target_hash": "1A2B",
                "anchor": "",
                "replacement": "fn main() {}"
            }],
            "read": {},
            "rewrite": [],
            "done": false,
            "abort": ""
        });
        let repairs = repair_envelope(EnvelopeKind::CodePatch, &mut value);
        assert!(value.get("read").is_none(), "value: {value}");
        assert!(value.get("rewrite").is_none(), "value: {value}");
        assert!(value.get("abort").is_none(), "value: {value}");
        assert!(
            value["patches"][0].get("anchor").is_none(),
            "value: {value}"
        );
        assert_eq!(
            repairs,
            vec![
                InputRepair {
                    field: "patches[0].anchor".to_string(),
                    coercion: "empty_string_omitted",
                },
                InputRepair {
                    field: "rewrite".to_string(),
                    coercion: "empty_array_omitted",
                },
                InputRepair {
                    field: "read".to_string(),
                    coercion: "empty_object_omitted",
                },
                InputRepair {
                    field: "abort".to_string(),
                    coercion: "empty_string_omitted",
                },
            ]
        );
        assert!(check_envelope(EnvelopeKind::CodePatch, &value).is_ok());

        // The same placeholder spellings on the Boss envelope:
        // empty verify/recipe mean omitted, and an empty object
        // where an array is expected means no items.
        let mut value = json!({
            "files": {},
            "targets": [{"file": "src/lib.rs", "block_hash": ""}],
            "verify": "  ",
            "done": false,
            "recipe": []
        });
        let repairs = repair_envelope(EnvelopeKind::BossPlan, &mut value);
        assert_eq!(value["files"], json!([]));
        assert!(value["targets"][0].get("block_hash").is_none());
        assert!(value.get("verify").is_none());
        assert!(value.get("recipe").is_none());
        let fields: Vec<(&str, &str)> = repairs
            .iter()
            .map(|r| (r.field.as_str(), r.coercion))
            .collect();
        assert_eq!(
            fields,
            vec![
                ("files", "empty_object_as_empty_array"),
                ("targets[0].block_hash", "empty_string_omitted"),
                ("verify", "empty_string_omitted"),
                ("recipe", "empty_array_omitted"),
            ]
        );

        // Review `missing` accepts the empty-string spelling of
        // no missing items; a non-empty wrong shape is untouched.
        let mut value = json!({"complete": true, "missing": ""});
        let repairs = repair_envelope(EnvelopeKind::CompletionReview, &mut value);
        assert_eq!(value["missing"], json!([]));
        assert_eq!(repairs[0].coercion, "empty_string_as_empty_array");
    }

    #[test]
    fn empty_shape_repair_never_swallows_unknown_or_attempted_fields() {
        // Strict decoding still rejects a genuinely unknown
        // field even when its value is an empty placeholder, and
        // an attempted read naming no file (`block_hash` only)
        // is not an empty shape — it keeps its malformed-read
        // interpretation downstream.
        let mut value = json!({"patches": [], "thought": {}, "done": false});
        let repairs = repair_envelope(EnvelopeKind::CodePatch, &mut value);
        assert!(repairs.is_empty(), "repairs: {repairs:?}");
        assert_eq!(
            check_envelope(EnvelopeKind::CodePatch, &value)
                .unwrap_err()
                .field,
            "thought"
        );

        let mut value = json!({"read": {"block_hash": "1A2B"}, "done": false});
        let repairs = repair_envelope(EnvelopeKind::CodePatch, &mut value);
        assert!(repairs.is_empty(), "repairs: {repairs:?}");
        assert_eq!(value["read"]["block_hash"], json!("1A2B"));
    }

    #[test]
    fn strict_decoding_names_the_unknown_field() {
        // Top level and nested: the first unknown key is named
        // with its path, and the hint lists the known fields.
        let value = json!({"patches": [], "done": false, "thought": "hmm"});
        let rejection = check_envelope(EnvelopeKind::CodePatch, &value).unwrap_err();
        assert_eq!(rejection.field, "thought");
        assert!(rejection.detail().contains("unknown field `thought`"));
        assert!(rejection
            .detail()
            .contains("re-emit with only known fields"));
        assert!(rejection.known.contains(&"patches"));

        let value = json!({"targets": [{"file": "a.rs", "line": 3}], "done": false});
        let rejection = check_envelope(EnvelopeKind::BossPlan, &value).unwrap_err();
        assert_eq!(rejection.field, "targets[0].line");

        // Legacy aliases and the top-level single-patch form are
        // sanctioned shapes, not unknown fields.
        let value = json!({"path": "a.rs", "hash": "1A2B", "content": "x"});
        assert!(check_envelope(EnvelopeKind::CodePatch, &value).is_ok());
        // Non-objects keep their existing interpretation.
        assert!(check_envelope(EnvelopeKind::CodePatch, &Value::Null).is_ok());
    }

    #[test]
    fn shapes_outside_the_coercions_are_left_for_rejection() {
        // "yes" is not a boolean string; 1 is not a bool; a
        // missing field is never invented; a number is never
        // coerced to text. (A stringified single object where
        // an array is expected wraps since ADR-172.)
        let mut value = json!({"done": "yes", "patches": "{\"file\":\"a.rs\"}"});
        let repairs = repair_envelope(EnvelopeKind::CodePatch, &mut value);
        assert_eq!(value["done"], json!("yes"));
        assert_eq!(value["patches"][0]["file"], json!("a.rs"));
        assert_eq!(repairs.len(), 1, "repairs: {repairs:?}");
        assert_eq!(repairs[0].coercion, "stringified_single_object_as_array");

        let mut value = json!({"done": 1});
        assert!(repair_envelope(EnvelopeKind::CodePatch, &mut value).is_empty());
        assert_eq!(value["done"], json!(1));
        assert!(value.get("patches").is_none(), "nothing invented: {value}");

        let spec = field("count", FieldKind::Number);
        for bad in ["12x", "", "NaN", "inf"] {
            let mut slot = json!(bad);
            let mut repairs = Vec::new();
            repair_value(&mut slot, &spec, "count", &mut repairs);
            assert!(repairs.is_empty(), "{bad:?} must not coerce");
            assert_eq!(slot, json!(bad));
        }
    }

    #[test]
    fn conflicting_alias_copies_fail_closed() {
        // ADR-304: legacy aliases state one fact two ways.
        // The planner's silent precedence (file over path over
        // filename, target_hash over block_hash over hash,
        // replacement over content over text) patched, read,
        // or targeted the first copy while the reply also
        // stated another; a null or malformed first copy
        // shadowed a readable alias entirely. Copies present
        // and disagreeing refuse whole, naming the group;
        // copies agreeing and each alias alone parse as before.
        let conflicts: &[(EnvelopeKind, Value, &str)] = &[
            (
                EnvelopeKind::BossPlan,
                json!({"targets":[{"file":"src/a.rs","path":"src/b.rs"}],"done":false}),
                "targets[0].path",
            ),
            (
                EnvelopeKind::BossPlan,
                json!({"targets":[{"file":"src/a.rs","block_hash":null,"hash":"1A2B"}],"done":false}),
                "targets[0].hash",
            ),
            (
                EnvelopeKind::CodePatch,
                json!({"patches":[{"file":"src/a.rs","filename":"src/b.rs","target_hash":"1A2B","replacement":"x"}],"done":false}),
                "patches[0].filename",
            ),
            (
                EnvelopeKind::CodePatch,
                json!({"patches":[{"file":"src/a.rs","target_hash":"1A2B","hash":"3C4D","replacement":"x"}],"done":false}),
                "patches[0].hash",
            ),
            (
                EnvelopeKind::CodePatch,
                json!({"patches":[{"file":"src/a.rs","target_hash":"1A2B","replacement":"x","text":"y"}],"done":false}),
                "patches[0].text",
            ),
            (
                EnvelopeKind::CodePatch,
                json!({"read":{"file":7,"path":"src/a.rs"},"done":false}),
                "read.path",
            ),
            (
                EnvelopeKind::CodePatch,
                json!({"rewrite":{"file":"src/a.rs","content":"x","replacement":"y"},"done":false}),
                "rewrite.content",
            ),
            (
                EnvelopeKind::CodePatch,
                json!({"hashline":[{"file":"src/a.rs","start":"2#AB34","replacement":"x","content":"y"}],"done":false}),
                "hashline[0].content",
            ),
            (
                EnvelopeKind::CodePatch,
                json!({"file":"src/a.rs","path":"src/b.rs","hash":"1A2B","content":"x","done":false}),
                "path",
            ),
        ];
        for (kind, value, field) in conflicts {
            let rejection = check_envelope(*kind, value).unwrap_err();
            assert_eq!(&rejection.field, field, "{value}");
            assert!(
                rejection.detail().contains("state only one"),
                "{}",
                rejection.detail()
            );
        }
        // An extracted conflicting envelope poisons the reply:
        // discarding it as prose would let a trailing bare
        // done marker win over the action the model sent.
        let reply = "here: {\"patches\":[{\"file\":\"src/a.rs\",\"path\":\"src/b.rs\",\"target_hash\":\"1A2B\",\"replacement\":\"x\"}],\"done\":false} {\"done\":true}";
        assert_eq!(
            parse_envelope_reply(EnvelopeKind::CodePatch, reply),
            ReplyParse::Unparseable
        );
        // Agreeing copies and single aliases survive.
        for (kind, value) in [
            (
                EnvelopeKind::BossPlan,
                json!({"targets":[{"file":"src/a.rs","path":"src/a.rs","block_hash":"1A2B","hash":"1A2B"}],"done":false}),
            ),
            (
                EnvelopeKind::CodePatch,
                json!({"patches":[{"path":"src/a.rs","hash":"1A2B","text":"x"}],"done":false}),
            ),
            (
                EnvelopeKind::CodePatch,
                json!({"rewrite":{"filename":"src/a.rs","content":"x","text":"x"},"done":false}),
            ),
        ] {
            assert!(check_envelope(kind, &value).is_ok(), "{value}");
        }
    }
}
