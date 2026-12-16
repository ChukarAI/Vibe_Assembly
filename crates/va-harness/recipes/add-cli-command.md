---
name: add-cli-command
description: Add a new CLI command/subcommand: parse args, dispatch, handler, help text, and a test.
---
Adding a CLI command, in slice order:
1. Find the existing command dispatch (match/enum) and copy its shape exactly: same argument parsing style, same error type, same help/usage listing.
2. Add the new command arm and a small handler function. Keep the handler pure where possible: inputs in, output string/result out; printing stays in the dispatch layer.
3. Unknown or missing arguments must fail with the existing usage error, never panic and never silently succeed.
4. Update the help/usage text in the same step as the dispatch, listing the new command with its arguments.
5. Add one test that runs the handler (or the binary path the existing tests use) with a representative argument and asserts the exact output.
Do not refactor neighbouring commands; only add the new arm, handler, help line, and test.
