---
name: rename-symbol
description: Rename a function/type/variable everywhere: definition, imports, re-exports, call sites, tests, and docs strings.
---
Renaming a symbol safely:
1. Graph callers first: if the slice does not already show every site, ask the graph (callers / used_by on the old name) before editing, and treat the BLAST RADIUS must-consider files as the rename's scope. A rename split across steps leaves stale imports that fail verification in files nobody targeted.
2. Rename the definition first, keeping its signature, visibility, and body byte-identical apart from the name.
3. Update every import and re-export line naming the old symbol — these are the sites most often missed: `use crate::mod::old;` becomes `use crate::mod::new;`, `pub use crate::mod::old;` likewise, inside braces `use crate::mod::{old, other};` renames only `old`, and an alias keeps its alias (`use crate::mod::old as x;` becomes `use crate::mod::new as x;`). Qualified paths count too: `crate::mod::old(...)` and `Self::old(...)`.
4. Update every call site in the slice to the new name. Search the shown blocks for the old name as a whole word; do not rename unrelated symbols that merely contain it as a substring.
5. Update tests that name the symbol, and any doc comment or error string that mentions it by name.
6. Do not change behaviour, argument order, or types during a rename; if a call site needs more than the name change, stop and report it instead of improvising.
7. The old name must not remain anywhere in the edited files when you are done, except in a changelog/history note that records the rename.
