---
name: add-json-field
description: Add a field to a JSON struct/record: definition, default for old data, serialization, and a round-trip test.
---
Adding a JSON field without breaking old data:
1. Add the field to the struct with the exact wire name the task states; match the naming style (snake_case/camelCase) of neighbouring fields.
2. Old JSON without the field must still parse: give the field a default (serde default or the parser's equivalent) that means "absent", not a guessed real value.
3. Decide omission: if the default value should not be written back, skip serializing it when it equals the default, matching how neighbouring optional fields behave.
4. Thread the field through constructors and literal constructions in the slice; do not invent values at call sites that do not know it — use the absent default there.
5. Add a round-trip test: serialize with the field set, parse back, assert equality; and parse an old-shape JSON string without the field, asserting the default.
Never rename or remove existing fields in the same step.
