//! Live model envelope decoding (`va-harness::envelope`).
//!
//! The three envelopes a model reply can carry — Boss plan, code
//! patch/action, completion review — decoded deterministically
//! before the planner interprets them. Two stages live here:
//!
//! * **Input repair (ADR-084, empty shapes ADR-089):** safe,
//!   semantics-preserving coercions weak models commonly need —
//!   a stringified JSON object/array where the schema expects
//!   the object/array, a numeric string where it expects a
//!   number, a boolean string (`"true"`/`"false"`) where it
//!   expects a bool, and an empty object/array/string where an
//!   optional field expects null-or-omitted. Every repair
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

const BOSS_PLAN_FIELDS: &[FieldSpec] = &[
    field("files", FieldKind::Array),
    nested("targets", FieldKind::Array, TARGET_FIELDS),
    optional_field("verify", FieldKind::Text),
    field("done", FieldKind::Bool),
    // The Boss names at most one recipe per step (ADR-086);
    // null or absent means none chosen. The name itself is
    // validated against the catalog in the planner.
    optional_field("recipe", FieldKind::Any),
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
    optional_nested("rewrite", FieldKind::Object, REWRITE_FIELDS),
    optional_nested("read", FieldKind::Object, READ_FIELDS),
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
        if let Ok(parsed) = serde_json::from_str::<Value>(text.trim()) {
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
                if let Ok(parsed) = serde_json::from_str::<Value>(text.trim()) {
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
                if let Ok(parsed) = serde_json::from_str::<Value>(text.trim()) {
                    if parsed.is_array() {
                        *slot = parsed;
                        repairs.push(InputRepair {
                            field: path.to_string(),
                            coercion: "stringified_json",
                        });
                    }
                }
            }
            if let Value::Array(items) = slot {
                for (index, item) in items.iter_mut().enumerate() {
                    let item_path = format!("{path}[{index}]");
                    // A stringified object item (`patches` /
                    // `targets` entries sent as strings).
                    if !spec.children.is_empty() {
                        if let Value::String(text) = item {
                            if let Ok(parsed) = serde_json::from_str::<Value>(text.trim()) {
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
}

impl EnvelopeRejection {
    /// The denial-with-hint detail: what was rejected and the
    /// one sanctioned next move.
    pub fn detail(&self) -> String {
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

fn check_fields(
    map: &serde_json::Map<String, Value>,
    specs: &[FieldSpec],
    prefix: &str,
) -> Result<(), EnvelopeRejection> {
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
    use super::*;
    use serde_json::json;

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
        // stringified object is not an array; a missing field is
        // never invented; a number is never coerced to text.
        let mut value = json!({"done": "yes", "patches": "{\"file\":\"a.rs\"}"});
        let repairs = repair_envelope(EnvelopeKind::CodePatch, &mut value);
        assert!(repairs.is_empty(), "repairs: {repairs:?}");
        assert_eq!(value["done"], json!("yes"));
        assert!(value["patches"].is_string());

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
}
