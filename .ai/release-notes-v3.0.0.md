# Vibe Assembly 3.0.0 — DRAFT (not released; owner tags near 1 Jan 2027)

The surface release: Vibe Assembly becomes one product on the desktop —
Agent and Chat side by side — with an optional local model and a
local-first way to move your conversations between devices. Since v2.9.0
the harness also proved itself on real work: dogfood on a scratch copy of
this repository completed end to end, and completion repeated across
crates and task shapes on free models. Still pure Rust, still zero new
dependencies, still one shared version for the human desktop GUI + CLI
and the MCP-first agent binary.

## Highlights

- **Chat mode (beta, ADR-112)** — an Agent|Chat switch in the desktop
  conversation header. Agent mode is the proven surface: sends run tasks,
  edit, and verify. Chat mode is read-only — ask, explore, plan; nothing
  is changed. Conversations persist locally as append-only JSONL under
  `.ai/chats/`, survive relaunch and workspace switches, and each reply
  states its measured model, latency, and prompt bytes (honest unknown
  when no wire call ran). **Turn into task** hands a bounded summary of
  the conversation to Agent mode prefilled for review — nothing runs
  until you send it. The CLI mirrors the store (`chat list|show|handoff`,
  `chat --continue`), so chat works headless on Linux too. Beta until the
  on-device Windows visual verdict lands.
- **Optional Vibe Local (ADR-113)** — Assembly works fully without a
  local model (free APIs first); a detected Vibe Local node is *offered*,
  never silently added. One persisted answer (`.ai/local_node.json`)
  shared by the desktop offer row, doctor (`--accept-local` /
  `--decline-local` / `--reset-local-offer`), and MCP; decline is
  remembered, absence is informational, no offer spam. After accept,
  local/LAN models join the pool and the role map can target
  `local:<model-id>` — validated against the node's live catalogue,
  priced $0, tier stated honestly (`weak · 1.7B in model id`; unknown
  size is Weak, fail-closed). All-local runs need no Router at all. A
  health badge (reachable · latency · model · tier · backend) shows in
  the desktop status bar and doctor.
- **Sync bundle (beta, ADR-114)** — local-first conversation/workspace
  sync as one portable file. `sync export` writes a checksummed JSONL
  bundle (`.va-sync.jsonl`): conversations, run metadata (owner process
  fields stripped), and a workspace manifest (paths, sizes, SHA-256 —
  contents only with `--include-contents`; secret-denied paths like
  `.env` are never included and are named in the export report). Move
  the file by any channel; `sync import` merges append-only, states
  conflicts with the local copy winning, and re-importing the same
  bundle changes nothing. `sync inspect` verifies schema and checksums
  without importing. Workspace files are written only with contents
  *and* `--apply-contents`, only to paths that do not exist yet.
  Truncated, edited, or wrong-schema bundles fail closed before anything
  is written. Live transport (Vibe Grid) and the phone counterpart
  (Vibe Chat) are pending — the bundle format is the contract both sides
  will speak, which is why this is labelled beta.
- **Dogfood-proven harness (ADR-109, ADR-110)** — the v2.9.0 known limit
  is closed. Diagnosis found the wall was unbounded reasoning (a 12 KB
  coder prompt answered with 60 KB of reasoning and empty content), not
  prompt size. Fixes: role-sized effort/output caps, task-relevant
  large-file slice ranking, judge artifact exclusion, delimiter guard,
  gate baseline for known-failing environment tests. The `eval --list`
  task on a scratch copy of this repo completed `ok` (9 patches,
  independently verified), then a va-core bugfix and a va-cli feature
  each completed clean in one segment under four minutes on free models.
- **Run observability (ADR-111)** — every wire attempt emits a
  `ModelCall` event; run summary, result JSON, and `runs show` state
  calls, prompt bytes, and per-role average/max latency. Older runs read
  unknown, never a fabricated zero. Router `latency_p50_ms` is consumed
  to seed deadline-aware call sizing when advertised.
- **Eval baseline** — repeat-3 live baseline on the current free-model
  pair: 41/45 fixtures pass (91%) at 29,085 prompt bytes per pass. (The
  v2.9.0-era baseline was 10/12 at 31,454 B/pass on the previous pair
  with fewer fixtures — a new baseline, not a harness-only claim.)

## Known limits (honest labels)

- **Desktop GUI is Windows-only in 3.0.0.** Linux ships the CLI and the
  agent binary (chat included, headless); the Linux GUI is *coming
  soon*. macOS has no signed/notarized assets yet — *coming soon*, build
  from source in the meantime.
- **Chat mode and sync are beta.** Chat awaits its on-device visual
  verdict; sync ships the bundle format without live transport or the
  phone app.
- **Computer Use remains dry-run only** — protocol, safety policy, and
  visual overlay exist; no OS input injection (`SendInput`) yet.
- **Linux https fails closed by design** — direct https providers work
  on Windows through the OS WinHTTP TLS stack only; the Router path is
  plain http to a local endpoint.
- **Router/Radar stated intelligence is consumed when present** — tier
  derivation still falls back to heuristics where the sibling projects
  publish no stated quality/coding-strength data.
- **Upstream latency is the remaining wall** — free-model calls can take
  60–180 s; the harness bounds, adapts, and resumes, but cannot make a
  slow provider fast. Cold gate compiles on large repos take minutes
  (warm gates are seconds).

## Install

Download the asset for your platform from the release, or build from
source (`cargo build --release`, Rust stable, edition 2021):

- Windows: `vibe-assembly-windows-x64.exe` (desktop GUI + chat),
  `vibe-assembly-cli-windows-x64.exe`, `vibe-assembly-agent-windows-x64.exe`
- Linux x86_64: `vibe-assembly-cli-linux-x64`,
  `vibe-assembly-agent-linux-x64` (GUI coming soon)
- macOS: coming soon (no signed assets yet; source build only)
- `vibe-assembly-v3.0.0-SHA256SUMS.txt` — SHA-256 checksums for all assets

First run: `vibe-assembly-agent up --json`, `init <name>`, then
`doctor --json` — doctor states the next step for every check that is
not green, including when no Router and no local node exist yet.
