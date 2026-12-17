The harness release: Vibe Assembly learns to spend weak, free, rate-limited models well. Since v2.8.0 the harness was measured (fixed-fixture eval), put on a diet, made model-aware, given a live dependency graph that makes deterministic decisions, and hardened against every failure shape live runs exposed — still pure Rust, still zero new dependencies, still one shared version for the human desktop GUI + CLI and the MCP-first agent binary. 870 tests in the workspace (868 passing locally; the 2 failures are the pre-existing sandbox UDP-discovery tests in va-core `local_node_test`, where UDP loopback is unavailable).

## Highlights

- **Model-aware task sizing + harness weight (ADR-081, ADR-094)** — the Boss splits work by coder-model strength: a strength tier (weak/standard/strong) is derived from Router-advertised signals (assignment class/context/ticket, effort ladder, model-id parameter count, stated tier/coding-strength when Router/Radar publish it) or pinned per role. Step caps scale 3/1, 6/2, 12/4 targets/files, slice budgets 16/28/48 KiB, and strong coders get a lighter system prompt (code 1741→1105 B). Unknown models fail closed to the heavy harness; gate, anchoring, and recovery never lighten.
- **Live graph, decision engine (ADR-082, ADR-093, ADR-096, ADR-099, ADR-100)** — RepoMap gained dependency edges (import/call) with honest confidence: unique definition `exact`, same-name definitions `ambiguous` with no target claimed, `resolved` when rust-analyzer SCIP is present. The graph refreshes incrementally check-on-use, the desktop draws it (deterministic node-link, no physics, no animation), and it now decides: blast radius scopes the Boss plan, graph-connected tests run first in the gate, the repomap ranks hubs under its token budget, dead-code candidates and import cycles are reported (never claimed), and `graph_query` answers callers/callees/neighbors/path bounded. Graph decides scope and selection; the model decides content; the gate has the final word.
- **Atomic multi-file steps (ADR-098)** — a definition-plus-sites change (signature, enum variant) is declared atomic, justified against the graph, and gets raised caps for that step only; partial edits proceed to the declared remainder without gate/debug, and a gate failure after the full set rolls every file back together. Live graph fixtures went from 0/4 to 5/8.
- **Harness eval (ADR-075, ADR-097, ADR-101)** — `agent eval` runs 15 fixed fixtures with deterministic checks and per-role prompt-byte accounting, offline-scripted or live. Live baseline on free models: 10/12, then 2/2 on the 53-file large-workspace fixture. Graph-query token saving was measured and honestly disproved at fixture scale; orientation is already paid in prompt.
- **Prompt diet (ADR-076…080, ADR-104, ADR-105, ADR-107)** — block/full-file duplication killed (worst-case slice >64 KB → ≤28 KiB), dead prompt text and filler layers deleted, code system prompt −49%, Boss inventory ranked and byte-capped (this repo 13,748→3,942 B), large-file coder slice is targeted/task-relevant blocks plus a bounded block index, and the coder prompt now leads with a stable cache-prefix head with index/neighbour overhead cut by a third.
- **Recovery hardening (ADR-083…092, ADR-102, ADR-103, ADR-106, ADR-108)** — consecutive format-failure budget, deterministic input repair, strict envelope decoding with denial-with-hint, Boss recipe catalog, allowlist env scrubbing for subprocesses, edit fallback tiers, empty-shape repair, completion-review symbol index, per-step transport-retry budget, tolerant JSON extraction, duplicate orientation cache-served uncharged, stale-run recovery by dead owner (Windows included: exit-code liveness plus GetProcessTimes start time, so an exited owner with open handles no longer reads as alive), patch-or-abort forcing in large files, and timeout-adaptive retry: an observed-slow model gets a longer single attempt (600 s cap) instead of retry burn.
- **Sandbox-probed gate execution (ADR-095)** — check/test subprocesses run confined via functionally probed bwrap (Linux) / sandbox-exec (macOS) under `limits.sandbox_mode`; probe failure or Windows runs unconfined with the reason stated in every result — confinement is never silently claimed.
- **Machine digest (ADR-072, ADR-073)** — typed `next_action` on run summary/terminal event/`runs show` so an outer agent decides resume-vs-fix-vs-inspect without parsing prose, and a configurable models-fetch timeout so a slow Router is not read as a dead one.

## Known limits

- **Dogfood on a real large workspace is not yet complete** — repeated live attempts on a scratch copy of this repo exposed and fixed real failure shapes (duplicate orientation, invented hashes, orientation loops), and patch-or-abort forcing fired live, but the final wall was 60–180 s upstream calls timing out. No success is claimed there yet.
- **Linux https fails closed by design** — direct https providers work on Windows through the OS WinHTTP TLS stack only; the Router path is plain http to a local endpoint.
- **Router/Radar intelligence fields are consumed but not yet advertised** — tier derivation falls back to heuristics until the sibling projects publish stated quality/coding-strength data.
- **Graph edges are text-extracted unless rust-analyzer is present** — ambiguous edges never claim a target and never decide; desktop graph health/layout is unit-tested, on-device visual verdict is the owner's.
- **Computer Use remains dry-run only** — no OS input injection (`SendInput`) exists yet.

## Asset naming

Same scheme as v2.8.0 — five binaries plus one checksum file:

- `vibe-assembly-windows-x64.exe` — Vibe Assembly (desktop, Windows)
- `vibe-assembly-cli-windows-x64.exe` — Vibe Assembly CLI (Windows)
- `vibe-assembly-agent-windows-x64.exe` — Vibe Assembly agent (Windows)
- `vibe-assembly-cli-linux-x64` — Vibe Assembly CLI (Linux)
- `vibe-assembly-agent-linux-x64` — Vibe Assembly agent (Linux)
- `vibe-assembly-v2.9.0-SHA256SUMS.txt` — SHA-256 checksums for all of the above
