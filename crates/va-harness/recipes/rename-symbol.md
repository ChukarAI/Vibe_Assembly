---
name: rename-symbol
description: Rename a function/type/variable everywhere: definition, call sites, tests, and docs strings.
---
Renaming a symbol safely:
1. Rename the definition first, keeping its signature, visibility, and body byte-identical apart from the name.
2. Update every call site in the slice to the new name. Search the shown blocks for the old name as a whole word; do not rename unrelated symbols that merely contain it as a substring.
3. Update tests that name the symbol, and any doc comment or error string that mentions it by name.
4. Do not change behaviour, argument order, or types during a rename; if a call site needs more than the name change, stop and report it instead of improvising.
5. The old name must not remain anywhere in the edited files when you are done, except in a changelog/history note that records the rename.
