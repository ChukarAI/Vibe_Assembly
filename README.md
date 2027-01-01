<p align="center">
  <img src="assets/vibe-assembly.svg" alt="Vibe Assembly" width="720">
</p>

# Vibe Assembly

[![XERJ Corpus Hub](https://img.shields.io/badge/XERJ_Corpus_Hub-Featured_Reference-10B981?style=flat-square)](https://hub.xerj.org/contributors/WYSTAF)
[![Rust](https://img.shields.io/badge/Rust-2021_Edition-F74C00?style=flat-square&logo=rust)](https://www.rust-lang.org/)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-3B82F6?style=flat-square)](LICENSE)


**v2.9.0 is the current release.** `main` is ahead of it: the 3.0.0
surface work (desktop Chat mode beta, sync bundle beta, ARM64 assets)
is unreleased, so a downloaded v2.9.0 binary will not have everything
this README describes on `main`; where that matters below, it is said
plainly. Draft notes: [`.ai/release-notes-v3.0.0.md`](.ai/release-notes-v3.0.0.md).

Vibe Assembly lets a strong agent (the Boss) direct cheap or free coder
models through a deterministic, hash-anchored harness, so large projects
do not exhaust one chat context. Roles communicate through a regulated
`.ai/` contract in your repository. Pure Rust, no Node/browser runtime,
no telemetry. Measured honestly: it loses on small tasks, is about
break-even to losing on single-crate medium tasks, and wins on large
whole-repo tasks (table under "The solution").

**Which binary.** Agents drive `vibe-assembly-agent` (MCP server + agent
commands, `--json` everywhere); humans drive `vibe-assembly` (CLI, plus
the desktop GUI on Windows x64). The human CLI also exposes the agent
surface as `vibe-assembly agent ...`. Same-named commands differ:
agent `doctor` is the structured pre-flight, human `doctor` is the
workspace health check; agent `status <run-id>` reports one run, human
`status` reports the ticket queue.

## Agent quickstart

Copy-paste prompt for your agent:

```text
Install Vibe Assembly v2.9.0 (github.com/ChukarAI/Vibe_Assembly) on
this machine following the Agent quickstart in its README exactly:
exact asset for this OS/arch, verify SHA256SUMS, put it on PATH, then
up/init/doctor/offline-mock in order, following each next_action.
Do not guess asset names, config fields, or commands.
```

**1. Download the exact asset (v2.9.0, shipped).** Agents need only the
agent binary; add the CLI if a human will also drive it (rename it to
`vibe-assembly`; desktop to `vibe-assembly-desktop`), desktop only on
Windows x64. Unsure of arch: Linux `uname -m` (`x86_64` vs `aarch64`);
Windows Settings > System > About > System type.

| Your machine | Agent (MCP) | Human CLI | Desktop GUI |
|---|---|---|---|
| Windows x64 | `vibe-assembly-agent-windows-x64.exe` | `vibe-assembly-cli-windows-x64.exe` | `vibe-assembly-windows-x64.exe` |
| Linux x86_64 | `vibe-assembly-agent-linux-x64` | `vibe-assembly-cli-linux-x64` | not shipped |
| Windows ARM64, Linux aarch64, macOS | not in v2.9.0 | not in v2.9.0 | not in v2.9.0 |

ARM64 CLI/agent assets first ship in the next release (3.0.0, not
released yet); macOS has no signed/notarized assets. On those machines
today, build from source (Install, below). Download from
<https://github.com/ChukarAI/Vibe_Assembly/releases/tag/v2.9.0> — asset
URLs are `https://github.com/ChukarAI/Vibe_Assembly/releases/download/v2.9.0/<asset-name>`,
plus the checksum file `vibe-assembly-v2.9.0-SHA256SUMS.txt` from the
same release, e.g. `curl -LO <asset-url>` and `curl -LO
https://github.com/ChukarAI/Vibe_Assembly/releases/download/v2.9.0/vibe-assembly-v2.9.0-SHA256SUMS.txt`.
Verify before running anything. The examples name the agent asset;
repeat the same check, `chmod +x` (Linux), and rename for every
asset you downloaded, substituting its exact name (the CLI renames
to `vibe-assembly`, the desktop to `vibe-assembly-desktop`):

```bash
# Linux: check only the asset you downloaded, in its directory
grep ' vibe-assembly-agent-linux-x64$' vibe-assembly-v2.9.0-SHA256SUMS.txt | sha256sum -c -
# expect: vibe-assembly-agent-linux-x64: OK
chmod +x vibe-assembly-agent-linux-x64
mv vibe-assembly-agent-linux-x64 vibe-assembly-agent   # rename to the command name
```

```powershell
# Windows PowerShell: compare the two hashes; they must be identical
Get-FileHash .\vibe-assembly-agent-windows-x64.exe -Algorithm SHA256
Select-String 'vibe-assembly-agent-windows-x64.exe' .\vibe-assembly-v2.9.0-SHA256SUMS.txt
Rename-Item .\vibe-assembly-agent-windows-x64.exe vibe-assembly-agent.exe
```

Put the renamed binary in a directory already on `PATH` (Linux:
`~/.local/bin` if it is on yours: `echo "$PATH"` lists yours, and
`command -v vibe-assembly-agent` must then print its path; Windows:
any folder on your user `Path`), or substitute its full path in
every command below. Check: `vibe-assembly-agent --version` prints
`vibe-assembly-agent 2.9.0` (the CLI prints `vibe-assembly 2.9.0`).

**2. MCP config.** A bare `vibe-assembly-agent` on piped stdio is the MCP
server; typed in a terminal it refuses by name instead of
waiting silently. For an MCP client using the common `mcpServers` shape,
replace both absolute paths with yours:

```json
{
  "mcpServers": {
    "vibe-assembly": {
      "command": "/absolute/path/to/vibe-assembly-agent",
      "args": ["--root", "/absolute/path/to/your/project"],
      "env": { "VIBE_ROUTER_URL": "http://127.0.0.1:20128" }
    }
  }
}
```

Where that JSON lives is your MCP client's own setting (Assembly
cannot name it for every client); the shape above is the part Assembly
owns. `--root` binds exactly that project tree and must name an
existing directory (a nonexistent root refuses at startup, exit 1,
on stderr, before any JSON-RPC); it need not be a workspace yet:
the doctor tool then states the init fix. Without `--root` the
workspace is discovered upward from the client's working directory.
The `env` entry is optional (that address is already the default;
see step 4). On Windows the command path ends in
`vibe-assembly-agent.exe`. A working config answers `initialize`
with `protocolVersion` `2024-11-05` and `tools/list` with 31 tools
(including `vibe_assembly_agent_doctor`); the minimal wire example
is under "Assembly as an agent's tool" below.

**3. First success, offline, in this order.** Every answer carries
`next_action` + `next_action_detail` naming the exact next command;
follow it instead of guessing.

```bash
cd /path/to/your/project        # or an empty directory for a new one
vibe-assembly-agent up --json
# exit 0 even when not ready: switch on next_action, not the exit
# code. No workspace yet: workspace_present:false, ready:false,
# next_action:"init_workspace" with the exact init command. Then:
vibe-assembly-agent init . --json   # in place; or: init <name> && cd <name>
# exit 0; expect status:"ok", next_action:"doctor". If .ai/ already
# exists it refuses (exit 1, next_action:"inspect"): run doctor in
# that workspace instead of re-initialising.
vibe-assembly-agent doctor --json
# with no Router running this exits 1: router_reachable fails with its
# exact fix, models/assignment warn, the rest pass. Expected offline,
# not a broken install. The first success needs no Router at all:
vibe-assembly-agent run --task "hello" --mode chat --offline-mock --json
# exit 0; expect status:"ok", next_action:"none_complete",
# cost_micros:0, and an answer stating no router call was made and
# no file written (in a fresh empty workspace its language=rust:
# auto detection with no manifest or source signal resolves to
# Rust, never a guessed language).
```

Human surface, same order in a fresh directory (in the workspace
above, skip `init .`: it refuses where `.ai/` exists): `vibe-assembly
init .`, `vibe-assembly doctor`, `vibe-assembly status`,
`vibe-assembly run --offline-mock`. Two differences to expect, not
guess: human `doctor` with no Router exits 0 with a warning and a
next step (the agent `doctor --json` above exits 1), and the human
dry-run is a plain `vibe-assembly run`, the plan preview, which
executes nothing; there is no `--dry-run` flag on human `run` or
`prompt` (the preview with a stated task is the agent shape in
step 4, also reachable as `vibe-assembly agent run ...`).

**4. Optional: a live Router.** Live runs need an OpenAI-compatible
Router (Vibe Router or any gateway) — Assembly does not bundle one and
`up` only probes (it spawns a `vibe-router` binary installed beside it,
nothing else). Default address `127.0.0.1:20128`; point elsewhere with
`VIBE_ROUTER_URL=http://127.0.0.1:<port>` (`http` only, no TLS; use a
local router or a TLS-terminating proxy). Obtaining and starting a
Router is outside this repo; any gateway answering at that address is
enough to probe. Then prove it, in order:
`vibe-assembly-agent up --json` (`live_ready:true` only when the
assignment endpoint answers), `vibe-assembly-agent doctor --probe --json`
(one tiny completion per assigned model), then one real task:

```bash
vibe-assembly-agent run --task "Add a health endpoint and its test." --mode code --dry-run --json
vibe-assembly-agent run --task "Add a health endpoint and its test." --mode code --json
```

The dry-run is a preview only (`would_call_models:false`): exit 0
with `would_run:true` when the run would proceed, exit 3 with
`would_run:false` and a `refusal` (`code:"router_unreachable"` when
the Router is down) when it would not. The live result states
`status`, `run_id`, `files_touched`, `cost_micros` (`null` when
unknown, never invented), and the next action; with the Router down
it refuses before any patch (`status:"router_unreachable"`, exit 1,
`next_action:"inspect"`). The human live shapes refuse the same way
instead of waiting silently: `vibe-assembly prompt "<task>"`,
`vibe-assembly run --live`, and a `vibe-assembly chat` question with
no Router answering each state `router_unreachable` with the fix at
once (prompt/run exit 1; chat keeps the loop open, the question
unsent and unsaved). A local model node (Vibe Local) is optional,
offered, never silently added.

**5. What it writes.** `init` seeds only `.ai/`, exactly these
files: `active_task.md`, `changelog.md`, `current_state.md`,
`known_bugs.md`, `progress.md`, `project_config.md`,
`project_overview.md`, `session_context.md`, `ticket_contract.md`,
`verification.md`, `model_knowledge.json`, and `model_combo.txt`.
It edits neither your files nor any `.gitignore`, and refuses if
`.ai/` exists. Runs add `.ai/agent_runs/` records and
`.ai/session.jsonl`. Commit the `.ai/*.md` contract; ignore
machine-local runtime files (list below).

**6. Network and security boundaries.** No telemetry, no phone-home, no
account. Network calls go only to the Router endpoint you configured
(and probes of the optional local node); `--offline-mock` makes no
network call at all. Errors fail closed with a named reason and next
action. Secret-looking files (`.env`, keys) are refused as task input
and never included in a sync bundle; the sync bundle itself is beta,
plaintext JSONL with `encryption: "none"` and no transport — move it
only by a channel you trust. Computer Use is dry-run by default; live
OS input needs an explicit per-session enable plus an app allowlist
(Windows driver compile-checked and unverified live; Linux X11
trial-verified on Xvfb; macOS/Wayland fail closed).

**7. Update / uninstall.** There is no self-updater and no daemon or
service is installed. Update: download the newer release asset, verify
its checksum the same way, replace the binary. Uninstall: delete the
binary (and the project's `.ai/` if you want the state gone; the
Windows desktop also keeps `%APPDATA%\Vibe Assembly\preferences.conf`).

**Current status:** 1849 tests in the workspace (1847 passing locally; the 2
failures are the pre-existing sandbox UDP-discovery tests, where UDP loopback
is unavailable), clippy clean with `-D warnings`, all release binaries
build. GitHub Actions runs the full workspace on Windows and the
core/harness/CLI/agent crates on headless Linux. The quickstart
sequence above was rehearsed internally from a fresh checkout
(ADR-614); that is an internal rehearsal, not external-user proof,
and the Windows GUI and live Computer Use remain owner-trial items
not rehearsed there. The exact stranger demo (offline path
guaranteed, Router path optional and labelled) is
[`docs/launch-demo.md`](docs/launch-demo.md).

## The problem

Keeping an entire project history in one chat exhausts token limits, loses
architectural detail, and invites stale edits. The failure is contextual, not a
model-quality problem.

## The solution

Use focused roles that communicate through regulated markdown state in `.ai/`,
and execute every edit through a verifiable harness. Because each task starts
fresh and tickets are small, the limit moves from "chat length" to "ticket
size" - and tickets are small by design.

**Subscription-token saving, honestly.** The expensive seat is the Boss
(plan/review); bulk coding goes to cheap/free Router coders, so savings
come from fewer, smaller Boss turns — not zero. Every run summary and
slice receipt reports the measured Boss vs coder prompt/completion
bytes separately. `vibe-assembly-agent runs savings --period 30`
aggregates local run records (7/30/all days, no telemetry) into a
savings meter whose saved figure is an *estimate* under a named
baseline method (context-transfer proxy: direct-Boss baseline estimated
as measured Boss bytes + measured coder bytes; tokens at bytes/4),
never presented as measured usage; runs without recorded usage are
excluded and counted. The meter is bounded by default to 8192 bytes
keeping the newest per-run entries with the period totals always
stated and any omission counted; `--full` returns the exact meter
(ADR-634). If a coder seat runs the exact Boss model,
doctor and the summary warn that saving is minimal for that seat. The refusal-by-refusal history behind this paragraph is in [`docs/changelog/readme-history.md`](docs/changelog/readme-history.md).
Measured token A/B (ADR-610, replacing the ADR-437 synthetic
shapes; task set `eval/token-ab-tasks.json`, runner
`python3 eval/token_ab.py`). Surface-measured, not run-measured:
no model is called, so completion bytes and pass/fail outcomes
are not measured here and stay unknown. Assembly side: the exact
first Boss planning round (Boss system prompt + assembled user
prompt with plan head, lean inventory, rendered repomap,
text-edge blast radius, session context, and catalog); one
planning round only, not a whole run, and coder-seat bytes are
excluded, which favours Assembly. Direct side: the expensive
seat doing the task itself in one turn (same system prompt, the
task, a listing of every source file under the task root, and
the needed files in full framed by path); needed-file selection
is oracle, with no search rounds charged, which favours the
direct arm, while reading needed files in full rather than
excerpts favours Assembly on large files. Prompt bytes only:

| Task class | Tasks | Boss prompt | Direct prompt | Assembly loses |
|---|---:|---:|---:|---:|
| small: committed eval fixtures, tiny seeds | 23 | 108,730 B | 46,495 B | 23 of 23 |
| medium: 54-file fixture seed | 1 | 14,166 B | 35,219 B | 0 of 1 |
| medium: single-crate tasks on this repo | 6 | 86,715 B | 85,594 B | 3 of 6 |
| large: whole-repo tasks on this repo | 6 | 101,505 B | 553,910 B | 0 of 6 |

Honestly: Assembly loses on small tasks. On every small fixture
the Boss planning round alone (about 4.2-6.1 KB) costs more
expensive-seat prompt bytes than the direct seat reading the
whole tiny seed, 108,730 B against 46,495 B in aggregate. On
single-crate tasks on this repo it is roughly break-even and
loses in aggregate (86,715 B against 85,594 B, losing 3 of 6),
because the real Boss round on a real crate is about 13-15 KB,
not the synthetic shape's 4-6 KB. It wins where the needed
context is large: the 54-file seed (14,166 B against 35,219 B)
and whole-repo tasks whose needed files are large (101,505 B
against 553,910 B). Fixture rows are pinned by test so they
cannot go stale silently; repo rows are the wave-525 measurement
(2026-12-29) and move with the repo, so rerun the runner before
quoting them. This is a prompt-surface measurement under the
stated generosities, not a claim about any real subscription
bill, a whole run, or completion outcomes. The one live Assembly
attempt behind this wording (fix-off-by-one through the local
Router, 2026-12-29) failed on an upstream timeout after a
measured 4,248 B Boss prompt and 0 completion bytes; no live
direct arm was run, so live outcomes stay unknown.

### Execution modes

| Mode | Accent | Writes | Purpose |
|---|---|---|---|
| Code | `#F5B800` amber | yes | Implement the active ticket with verification and judge gates |
| Web | `#06B6D4` cyan | yes | HTML5, CSS, Tailwind, TypeScript, React, and `templates/` |
| Chat | `#3B82F6` blue | **no** | Read-only architecture, explanation, and planning |
| Debug | `#EF4444` red | yes | Compiler diagnostics, root-cause analysis, security audit |

The default desktop surface is Liquid Glass: a near-black night canvas or a
warm paper day canvas, a chat rail, a centered model pill, a glass ask bar, and
a right-edge nav whose hover opens the Session, Changes, Editor, and History
drawer. A bare `vibe-assembly-desktop` launch opens it; `--workbench` (or a
repository path) opens the six-zone Paper & Ink editor workbench. The TUI and
both desktop surfaces also expose a live context meter.

### Planner roles

| Role | Responsibility |
|---|---|
| Boss | Chooses files, exact block hashes, and a verification command |
| Code | Authors complete block replacements |
| Debug | Repairs a failed verification from pinned diagnostics |
| Judge | Deterministic anti-slop gate, independent of the coding model |
| Chat | Answers questions without writing files |
| Agent | Documentation and release notes, written from disk evidence |
| Finder | Search-only location ranking when the graph cannot answer; verified `file:line` only (agent surface) |

The live loop is:

```text
Observe -> Think (Boss) -> Patch (Code) -> Verify
        -> Debug on failure -> Judge -> Commit
```

## Install

Release assets first: no Rust toolchain needed. The Agent quickstart
above is the shortest path; this section is the full platform picture.

**Shipped in v2.9.0** (current release; one shared version, download
from the [releases page](https://github.com/ChukarAI/Vibe_Assembly/releases),
verify against `vibe-assembly-v2.9.0-SHA256SUMS.txt` as in the
quickstart, rename to `vibe-assembly-agent` / `vibe-assembly` /
`vibe-assembly-desktop`, put on `PATH`):

| Platform | Desktop GUI | CLI | Agent (MCP) |
|---|---|---|---|
| Windows x64 | `vibe-assembly-windows-x64.exe` | `vibe-assembly-cli-windows-x64.exe` | `vibe-assembly-agent-windows-x64.exe` |
| Linux x86_64 | not shipped | `vibe-assembly-cli-linux-x64` | `vibe-assembly-agent-linux-x64` |

**Coming soon, not in v2.9.0** (built by the release workflow on native
ARM runners, first shipping in the next release, 3.0.0, which is not
released yet; no owner ARM hardware test yet):

| Platform | Desktop GUI | CLI | Agent (MCP) |
|---|---|---|---|
| Windows ARM64 | coming soon | `vibe-assembly-cli-windows-arm64.exe` | `vibe-assembly-agent-windows-arm64.exe` |
| Linux aarch64 | coming soon | `vibe-assembly-cli-linux-arm64` | `vibe-assembly-agent-linux-arm64` |
| macOS | coming soon | coming soon | coming soon |

Honest labels: the GPUI desktop (including Chat mode, beta) and the
Win32 computer-use overlay are Windows x64-only today; Linux ships the
headless CLI and agent binary (chat included via
`chat list|show|handoff`), and the Linux GUI is coming soon;
macOS has no signed/notarized assets yet, so
source build only. Every release carries a
`vibe-assembly-v<version>-SHA256SUMS.txt` checksum file covering every
asset. First run on any platform: `vibe-assembly-agent up --json`,
`init <name>` (or `init .` inside an existing project), `doctor --json`
— doctor states the next step for every check that is not green,
including when no Router and no local node exist yet; a local model is
optional and is offered, never silently added.

**Build from source** (needed on ARM64/macOS today, or to run `main`
ahead of v2.9.0). Requirements: Rust via rustup: the repo's
`rust-toolchain.toml` pins the exact toolchain (1.101.0), which
rustup fetches on the first cargo command in the clone, so an older
stable alone is not the stated requirement; on Windows the MSVC
toolchain and Visual Studio Build Tools with the C++ workload. A
local OpenAI-compatible router is needed only for live runs; offline
mock runs need no router. No Node.js, npm, Electron, or browser runtime.
The built binaries land at `target/release/vibe-assembly` and
`target/release/vibe-assembly-agent` (`.exe` on Windows; the desktop
is `vibe-assembly-desktop`), already named as the commands, no
rename step. A source build of `main` still prints version `2.9.0`
(the workspace version until the 3.0.0 bump), so `--version` does
not distinguish it from the release asset.

```bash
git clone https://github.com/ChukarAI/Vibe_Assembly.git
cd Vibe_Assembly

# Linux (headless CLI + agent; the GPUI desktop is Windows-only today)
cargo build --release -p va-cli -p va-agent

# Windows (desktop GUI + CLI + agent)
cargo build --release -p va-desktop -p va-cli -p va-agent

# Put the built CLIs on PATH for this shell only (every command
# below assumes this step; a new shell or a fresh agent command
# loses it, so re-export or use the full target/release/ path)
export PATH="$PWD/target/release:$PATH"          # Linux / macOS
# $env:Path = "$PWD\target\release;$env:Path"    # Windows PowerShell

# Or install both CLIs permanently: cargo installs into
# ~/.cargo/bin (check it is on your PATH: command -v vibe-assembly)
cargo install --path crates/va-cli
cargo install --path crates/va-agent
```

Bare cargo commands follow the workspace `default-members`
(`va-core`, `va-cli`, `va-agent`, `va-harness`) and skip the GPUI
desktop crate and its dependency graph — name it explicitly with
`-p va-desktop` when you want it (ADR-154). CI still checks, tests,
and builds every package by name.

A bare `vibe-assembly-agent` (or either binary's `mcp` subcommand) starts
the MCP server on piped stdio, the way MCP clients launch it; typed in a
terminal it refuses by name instead of waiting silently for JSON-RPC
frames a human cannot type, and names `up --json` and `--help` as the
first-touch probes (ADR-453).

Both CLIs support `--version` and `--help` without starting an interactive
runtime; beside a stated `--json` they answer a JSON document instead.
Malformed first-touch shapes (a stated argument after `--help`, a leaf
`--json` on a command with no JSON shape, a `--root` stated twice) refuse
by name stating the shape that binds, never silently. The ADR-by-ADR
history of those refusals is in
[`docs/changelog/readme-history.md`](docs/changelog/readme-history.md).

## Quick start

```bash
# With target/release on PATH (Install above), so the bare
# commands below resolve after `cd`.
vibe-assembly init my-project
cd my-project
# Already standing in your project? `vibe-assembly init .` seeds .ai/ in place
# (refuses if .ai/ already exists; your files are untouched).

# Inspect the workspace
vibe-assembly status          # ticket queue + resume point
vibe-assembly models          # model allocation for the five model roles
vibe-assembly doctor          # workspace health check (says plainly when no Router answered)
vibe-assembly profile         # hardware specs and adaptive storage mode
vibe-assembly tui             # terminal dashboard with selectors (alias: top)

# Execute one task in a chosen mode and language lens (live:
# needs a running Router, see Router integration; with none
# answering it refuses at once by name, router_unreachable,
# instead of waiting silently; start from
# `run --offline-mock` below)
vibe-assembly prompt "Add a health endpoint and its test" \
  --mode code --lang rust

# One-shot read-only answer
vibe-assembly prompt "How is the session DAG persisted?" \
  --mode chat --lang rust --json

# Interactive read-only architect session
vibe-assembly chat --lang rust

# Full live loop with router auto-combo (needs a running Router:
# start yours, or point VIBE_ROUTER_URL at one — `vibe-assembly up`
# only probes, it cannot start a Router you do not have)
vibe-assembly run --live --auto-combo --tournament

# Deterministic offline smoke run (never calls the router) —
# the first success that needs no Router at all
vibe-assembly run --offline-mock
# The mock and a plain `run` preview without --auto-combo make no
# Router call at all; --auto-combo beside --offline-mock refuses by
# name, because resolving its pool is a Router call (ADR-462).

# Default Liquid Glass desktop (Windows only today; on Linux use
# the CLI/agent above — there is no Linux desktop build yet)
cargo run -p va-desktop

# Paper & Ink editor workbench for a workspace (Windows only)
cargo run -p va-desktop -- --workbench --root . --mode web --lang ts

# Visual-only Computer Use overlay demo (Windows; Esc aborts)
cargo run -p va-desktop -- --overlay-demo
```

`init` and `run --auto-combo` auto-seed `.ai/model_combo.txt` when it is absent.
The file is gitignored because it is machine-local configuration. A stated
combo or `.ai/model_knowledge.json` table that cannot bind where it sits
(at the workspace root, or under a hyphen, case-variant, or backup name
inside `.ai/`) refuses or fails its doctor check naming the stated file,
instead of reading as absent beside stated models; the seeded
`model_combo.example.txt` states an example and stays the absent-combo
fallback.

### Liquid Glass surface (default)

A bare `vibe-assembly-desktop` launch opens the Liquid Glass surface. It is a
conversation-first canvas: a chat rail, a centered model pill, a glass ask bar
with Explorer-style attachment cards, and a floating right-edge nav that opens
the Session, Changes, Editor, and History drawer on hover. Opening a section
never pins it; only the drawer header's Pin chip (or its keyboard handler)
keeps it open. The drawer runs to the bottom of the window and card text stops
clear of the nav capsule, so counts, chevrons, and inline links stay readable
and clickable. The model pill opens a small model menu, and the context arc at the foot of
the nav blade — which expands into a full ring with a percentage label on
hover — shows the used window at a glance. Router `daily-free` and
`free` combos appear first as Daily Free with honest `$0` chain labels.

The conversation header carries an **Agent | Chat** switch. Agent mode is
the proven surface: sends run tasks, edit, and verify. **Chat mode (beta)**
is a read-only conversation surface — ask, explore, plan; nothing is
changed. Conversations persist locally as JSONL under `.ai/chats/` (next
to the agent runs), so the rail list survives a relaunch and selecting a
conversation continues it. Each reply states its measured model, latency,
and prompt bytes when a model call produced it. **Turn into task** hands
the conversation to Agent mode as a bounded summary prefilled in the
composer for review — nothing runs until you send it. The CLI mirrors the
store: `chat list`, `chat show <id>` (both bounded by default to 8192
printed bytes with any omission counted; `--full` exact, `chat show
--tail <n>` exactly that many newest messages, ADR-638), `chat handoff <id>`, and
`chat --continue <id>`; a CLI chat that asks nothing persists no
conversation and never overwrites the recorded session trajectory
(ADR-468). Chat mode stays labelled beta until its Windows
visual verdict lands.

**Sync bundle (beta).** `sync export <file>` writes one portable plaintext
JSONL bundle (`.va-sync.jsonl`, no transport and no encryption: move it
only by a channel you trust) carrying your conversations, run metadata, and a
workspace manifest (paths, sizes, SHA-256 hashes — no file contents unless
you pass `--include-contents`; secret-denied paths like `.env` are never
included and are named in the export report). The bundle is not encrypted
and not authenticated: anyone who can read it can read everything in it,
and anyone who can edit it can reseal the unkeyed checksums, which detect
corruption only. Every export/inspect/import report states that in exact
words (`encryption: "none"` plus the plaintext warning), embedded file
contents carrying a secret shape (a private-key block or a known token
prefix) are omitted with the omission stated, chats/runs carrying one are
named in `secret_shaped_warnings` (never by value), and the bundle file,
imported contents, and imported chat files land owner-only on Unix. That
scan is a narrow shape check, not a proof no secret travels. The export destination
refuses inside `.ai/` or at a secret path, import and inspect refuse a
secret-looking bundle path (a symlink alias included), and a previous
bundle at the destination is kept out of its own manifest. Move the file to another
device by any channel and `sync import <file>` merges it append-only:
new conversations and runs are added, existing ones gain only what they
lack, conflicts are stated and the local copy always wins, and importing
the same bundle twice changes nothing. `sync inspect <file>` verifies a
bundle's schema and checksums without importing. Workspace files are
written only when the bundle carries contents *and* you pass
`--apply-contents`, and only to paths that do not exist yet. Live
transport (Vibe Grid) and the phone counterpart (Vibe Chat) are pending,
so sync is labelled beta; the bundle format is the contract both sides
will speak.

The rail also carries **Workspaces**: named project containers, each bound to
one or more source folders with a colour from an eight-colour palette, created
from the New Workspace sheet (name, folders, colour, optional file index).
Activating a workspace retargets the repository snapshot to its first folder,
scopes the chat list to that workspace's chats, and shows the workspace name
in the status bar; chats with no workspace live under **Quick Tasks**, for
no-setup work. Deleting a workspace never deletes its chats — they become
quick tasks. Switching workspaces plays a pixel dot-dissolve over the
conversation region, tinted with the destination workspace's colour: a single
canvas element, timer-stepped at ~30 steps per second for 700 ms with the
content swapping at peak coverage, and skipped entirely when reduced motion
is on. The optional index is a bounded scan (skips `.git` / `target` /
`node_modules`, capped at 2,000 files) whose count shows in the rail footer.

The model menu's **+** opens **Add Provider**. Thirteen presets with real
brand icons (OpenAI, Anthropic, DeepSeek, OpenRouter, Google Gemini, xAI,
Mistral, Groq, Ollama, LM Studio, plus the Vibe Router, 9Router, and
OmniRoute routers) prefill the provider name and base URL; one form takes
name, base URL, API key (always masked), and model ID, plus the thinking
levels the model supports. A segmented protocol toggle selects the OpenAI or
Anthropic wire format, with smart detection from the URL or key prefix
(`anthropic.com` or an `sk-ant-` key means Anthropic) that never overrides a
manual choice. Custom providers persist in `preferences.conf` and run live:
`http` endpoints directly, and `https` endpoints on Windows through the
operating system's WinHTTP TLS stack (other platforms fail closed to the
offline mock). The Anthropic format speaks the native Messages API
(`x-api-key` + `anthropic-version`), not a compatibility shim.

The titlebar sun/moon toggle rewrites the palette across the canvas, panes,
drawer, composer, nav, and shadows. The choice is stored in
`%APPDATA%\Vibe Assembly\preferences.conf` and restored on the next launch.
`Ctrl+K` or the titlebar field opens instant search across chats, files,
panels, and commands: arrow keys navigate, Enter opens, Esc clears then closes,
and clicking outside dismisses the sheet.

The ask bar proofreads the prompt like a spellchecker. A bundled dictionary and
commonness bands catch ordinary typos the curated list has never seen, and each
one gets a wavy underline plus a quiet footer chip offering the nearest fix
(`teh → the` plus a `Tab` keycap); `Tab` or a click applies it, then the chip
moves to the next typo. Known contractions and stock misspellings are also
corrected on send with a transient "N typos fixed" note, while dictionary-only
suggestions stay opt-in so names and project jargon are never rewritten
silently. Code spans, paths, URLs, handles, identifiers, and non-ASCII text are
left alone.

### Computer Use visual overlay (Phases 1–2)

`vibe-assembly-desktop --overlay-demo` runs a deterministic ~2.5-second Windows
overlay demo without opening GPUI. A separate native Win32 layered window is
topmost, click-through, non-activating, and hidden from Alt-Tab. It draws the
brand-yellow agent cursor with a dark outline, eased movement, a pre-click ring,
click squash, and a fading ribbon trail while leaving the native OS cursor
visible and untouched.

Coordinates are treated as untrusted screenshot-space values, scaled with the
capture/monitor DPI factor, offset to physical monitor pixels, and clamped to
monitor bounds. The supplied rounded cursor assets are yellow with a soft cursor
halo, click rays, and a subtle yellow screen-edge glow. Rendering uses a pure Rust
premultiplied BGRA buffer presented through `UpdateLayeredWindow`; active redraws
are capped at 60 fps and idle state burns zero frames. Windows reduced-motion preferences disable the trail, and
`Esc` or the shared atomic kill-switch aborts immediately.

This phase is **visual-only**. It contains no `SendInput`, mouse synthesis, or
keyboard synthesis. The Phase 3–4 protocol and safety foundation ships in
the next section; live input injection (ADR-200) is described there. The
Phase 5 screenshot transcript stream is not implemented yet.

### Computer Use action protocol, safety core & live input (Phases 3–4 + ADR-200)

`va-harness::computer_use` implements the Computer Use action protocol and
fail-closed safety policy from `DEEP_RESEARCH_COMPUTER_USE.md` as pure,
cross-platform Rust — no OS calls, no new dependencies:

- **Protocol:** an ordered `ComputerAction` batch (`screenshot`, `move`,
  `click`, `double_click`, `drag`, `scroll`, `keypress`, `type`, `wait`,
  `takeover`) with screenshot-space coordinates treated as untrusted and
  converted by `to_physical` (`round((point - origin) * scale)`, fail-closed
  on non-finite, negative, or out-of-bounds values). Read-only actions
  (`screenshot`/`move`/`wait`) are tiered separately from mutating ones.
- **Safety policy:** per-app approval modes (`ask_every_time` default,
  `auto_run`, `disabled`), app/domain allowlists that deny unknown targets,
  a hard takeover block for credential/payment fields (never auto-run, never
  screenshotted during takeover), whole-batch pre-flight gating, step /
  duration / cost budgets, and a shared kill-switch checked before every
  action. Screen content can never widen the policy: runners take
  `&SafetyPolicy`, never `&mut`.
- **Verification & audit:** mutating actions are bracketed by screenshots and
  only count as verified when the after-capture succeeds; every attempt is
  recorded as a structured `AuditEntry` (JSONL, `.ai/computer_use_audit.jsonl`).

Try it without touching the OS:

```bash
# Print the default safety policy
vibe-assembly computer-use policy --json

# Validate + simulate a plan through the policy and the DryRunDriver
vibe-assembly computer-use dry-run plan.json --json
```

**Live input (ADR-200)** is real mouse/keyboard injection plus real
screenshot capture, and it is off unless explicitly enabled for the
session. The driver proves the actually-focused app/window first:
unknown focus, a focused app that does not match the plan target, or
an app outside the allowlist denies with zero execution; a
password/payment target returns takeover with zero execution and zero
screenshots. Focus is re-proven before every capture and every
injected action (ADR-209): a mid-batch focus change to another app,
an unknown window, or a sensitive surface stops further input, and a
failed before-screenshot stops the mutating action instead of
executing it without its receipt. While live,
`.ai/computer_use_live.json` states `live` (then `stopped`) and the
batch refuses to start if that indicator cannot be written, or if a
stated indicator or audit copy at the workspace root or under a
hyphen, case-variant, or backup name cannot bind where it sits,
instead of leaving that copy claiming `live` or missing the
actions just receipted;
creating `.ai/computer_use_stop` halts between
actions, and a stated stop at the workspace root or under a
hyphen, case-variant, suffixed, or backup name refuses by name
with zero execution instead of reading as no stop; every
mutating action is receipted with before/after screenshot hashes in `.ai/computer_use_audit.jsonl` (typed text
redacted). Coordinates are physical pixels validated against the real
screen; scroll deltas are wheel notches.

```bash
# Real OS input, this session only, one allowlisted app
vibe-assembly computer-use live plan.json --enable-live --allow-app Notepad --json
```

Platform honesty: the Windows driver (`SendInput` + GDI capture,
primary monitor) is compile-checked for `x86_64-pc-windows-msvc`; its
live trial on a Windows host is still pending and is not claimed
verified. The Linux driver speaks X11/XTEST directly (zero new
dependencies) and is trial-verified against a harmless Xvfb target
(screenshot/click/type/keypress/scroll/move received by the target
window). macOS and Wayland have no live driver and fail closed;
dry-run remains available everywhere. The MCP surface mirrors this as
`vibe_assembly_computer_use_live` (`enable_live: true` plus
`allowed_apps` required).

A stated plan file that is secret-looking or inside `.ai/` refuses with
`fix_arguments` before any read on dry-run and live alike, symlink alias
included (ADR-475). A plan is either a bare array of actions, or an object
with `target`,
`actions`, `approved`, `scale`, `bounds`, and optional `policy` overrides
(`allowed_apps`, `allowed_domains`, `app_modes`):

```json
{
  "target": { "app_name": "TestApp", "window_title": "Doc", "domain": null,
              "field_hint": null, "is_password_or_payment": false },
  "policy": { "allowed_apps": ["TestApp"] },
  "approved": false,
  "actions": [{ "type": "screenshot" }, { "type": "wait", "ms": 250 }]
}
```

Verdicts are `allowed`, `needs_approval`, `takeover_required`, or `denied`.
The same dry-run is exposed to other agents as the read-only MCP tool
`vibe_assembly_computer_use_dry_run`. The owner-run checklist for the
pending live Windows trial (harmless Notepad target, exact expected
output per step, receipt and emergency-stop checks) is
[`docs/windows-computer-use-live-test.md`](docs/windows-computer-use-live-test.md);
until it has been run and reported, Windows stays compile-checked
only and unverified live.

### Paper & Ink editor workbench

Pass `--workbench` (or a repository path) for the six-zone editor workbench,
built on the same native GPUI stack. Its six zones are:

- a 32px titlebar with workspace breadcrumbs, symbol, block hash, router state,
  dock toggles, command-palette button, and native window controls;
- a 36px activity strip plus a 260px project / outline / session dock;
- a flexible editor with tabs, an 8-character block-hash gutter, Code and Diff
  views, and an inline patch preview;
- a 180px bottom drawer for pinned compiler Problems, Verify Output, and the
  Harness² six-surface overlays;
- a 390px assistant panel with collapsible Observe / Think / Patch / Verify /
  Judge rows and an interactive composer;
- a 24px status bar for mode, language lens, `.ai` lock, branch, DAG spend and
  latency, and the context watermark.

The composer accepts typed text, Space, Backspace, Enter to submit, and
Shift+Enter for a newline. Mode, language, and model pills cycle real state;
the judge badge toggles independently. Chat / Architect is enforced read-only:
it produces an answer but never stages a patch. Keybindings: `Ctrl+P` command
palette, `Ctrl+B` left dock, `Ctrl+J` bottom drawer, `Ctrl+Shift+A` assistant,
`Ctrl+W` close tab, `Ctrl+Q` quit.

The workbench is backed by real workspace data: the file tree, RepoMap symbols,
64-bit FNV-1a `segment_blocks` hashes, the immutable session DAG,
`ExperienceStore` lessons, pinned diagnostics, and the eight harness surfaces.
Shared presentation primitives live in `crates/va-desktop/src/ui_kit`; the
supplied rounded yellow brand mark is embedded as a GPUI asset, and the Windows
executable carries the matching multi-size application icon.
Inline diffs come from `git diff` or `git show HEAD` and fall back to a session
patch summary. The desktop never fabricates a diff. The composer runs the real
`va-harness` live planner/engine (with a deterministic local fallback when the
router is offline), and `Accept changes` writes a hash-verified patch atomically
and advances the session DAG; `Revert` rolls back to the last verified node.
Chat / Architect remains a hard read-only boundary.

## Command reference

| Command | Purpose |
|---|---|
| `status` | Show the ticket queue and resume point (default command) |
| `models` | Resolve model allocations for the five model roles (judge is deterministic; finder is agent-surface only) |
| `doctor [--json]` | Run a workspace health check (`--json`: checks, failures, router_live, next_action) |
| `init <name>` / `init .` | Create a workspace, or initialise the current directory in place; optionally with `--template <name>` (shipped starters planner, todo, and website are embedded in the binary; `--templates-dir` binds alone when stated) |
| `reset [--force]` | Reset volatile `.ai/` state to pristine template defaults, stating every file reset; stated state that differs from the template (the ticket queue and archive among it) refuses by name unless `--force` overwrites it (ADR-445) |
| `up` | Ensure Vibe Router + Vibe Local readiness, report authentication status, and discover LAN workers |
| `repomap` | Print the token-budgeted, hash-anchored repository symbol map; a secret-denylisted file is never indexed or listed (the skip is counted in the stale reason, ADR-485), so `graph` and `orient` over the same scan never reveal it either; the `--json` document is bounded by default to 8192 bytes with any omission counted and `--priority` files kept first, `--full` exact on either shape (ADR-639) |
| `explore` | Cheap exploration (ADR-490): byte-budgeted module map plus hub symbols, no file contents, before orienting; switch on next_action orient \| light_entry \| raise_budget \| inspect |
| `orient` | Boss orientation (ADR-422): ranked file/symbol map in receipted chunks inside an explicit total byte budget, before cutting a slice |
| `prior-art` | Prior-art gate (ADR-425): search experience/decisions/changelog/known-bugs/incidents for what was already tried, before implementing an idea; workspace-bound, outside a workspace it refuses with next_action init_workspace and creates nothing (ADR-486) |
| `incident-record` / `incident-list` | Incident knowledge base (ADR-427): record symptom/root cause/verified fix/regression guard once, searchable through prior-art; workspace-bound, outside a workspace they refuse and create no partial `.ai/` (ADR-486) |
| `archive-baseline` | Archive-as-baseline (ADR-429): fingerprint archive + environment; a canary is owed only on drift (`--record` writes the baseline); workspace-bound, outside a workspace it refuses and creates nothing (ADR-486) |
| `graph` | Dependency graph, bounded by default to 8192 bytes on either shape with any omission counted, `--full` exact (refused beside `path`/`export-diagram`, ADR-641): import/call edges, cycles, dead-code candidates, symbol path (`graph --json path` names `next_action`: `fix_arguments` for an unknown endpoint, `inspect` for no path within the hop bound, `none` when found, ADR-479), `export-diagram` architecture spec from the workspace manifests (ADR-201, drift-guarded; a secret-looking or `.ai/` state `--check` file refuses with `fix_arguments`, symlink included, ADR-476); `--resolved` serves cached rust-analyzer edges only when every cached edge coheres with the current scan, else it recomputes or falls back to text edges (ADR-389) |
| `sync export\|import\|inspect` | Local-first sync bundle (beta): conversations, run metadata, workspace manifest in one checksummed plaintext file; no transport, no encryption, not authenticated (checksums detect corruption, not an editor who reseals them); secret-shaped contents omitted and stated |
| `diagnose` | Run compiler checks and pinpoint errors to block hashes; a failure that pins nothing, or pins only some of its errors, states the bounded command output and the unpinned error count instead of a bare verdict (ADR-444) |
| `run` | Run the harness execution loop |
| `prompt <text>` | Run one task in a chosen mode and print the result |
| `chat` | Interactive read-only architect chat (beta); `chat list\|show\|handoff` inspect persisted conversations (list/show bounded by default to 8192 bytes, `--full` exact, ADR-638); a conversation file that cannot bind where it sits is stated, never dropped |
| `tui` / `top` | Launch the terminal dashboard with mode, language, and model selectors |
| `profile` | Display detected hardware capabilities and storage strategy |
| `session` | Inspect or mutate the transactional session DAG (a stated trajectory that cannot bind where it sits refuses by name instead of reading as empty) |
| `mcp` | Start the Model Context Protocol server over stdio |
| `agent` | Agent-facing surface: per-role model map, Router model discovery, structured runs (all with `--json`) |
| `patch` | Apply a hash-anchored patch by block hash (a secret-looking or `.ai/` state file refuses with `fix_arguments`, symlink included, ADR-472; a non-hex `--target` refuses with `fix_arguments` at its established exit 1, ADR-480) |
| `blocks` | List block hashes in a file, bounded by default to 8192 bytes on either shape with any omission counted, `--full` exact (also beside `patch --list`; a secret-looking or `.ai/` state file refuses with `fix_arguments`, symlink included, so no first line ever prints; ADR-472, ADR-640) |
| `harness inspect` | Show the six harness surfaces, per-task overlays, and EXPERIENCE.md lessons; an overlay or experience file that cannot bind (wrong name, suffix, or folder) refuses instead of reporting pristine or zero lessons, as does a lesson stated as orphan fields with no heading or an entry carrying a stray line no reader binds (ADR-487) |
| `computer-use policy` | Print the default Computer Use safety policy (dry-run core) |
| `computer-use dry-run <plan.json>` | Validate and simulate a Computer Use action batch against the safety policy without touching the OS (a secret-looking or `.ai/` state plan file refuses with `fix_arguments`, symlink included, on dry-run and live alike, ADR-475; a malformed stated plan, dry-run-only live fields, and the live enable/allowlist/approver shapes refuse with `fix_arguments`, ADR-480) |

`--root <path>` is a global option. Commands that support machine-readable
output list `--json` in their `--help` (for example `up`, `repomap`, `diagnose`,
`prompt`, `profile`, and the `session` subcommands).

## Thinking effort

`run` and `prompt` accept `--effort auto|minimal|low|medium|high|xhigh`
(default `auto`). In Liquid Glass, the model menu's thinking control is a
stepped slider with an Auto orb, and the ladder it offers is per model:
`va-core`'s supported ladder for that model family (Minimal through Max), so
a model with no thinking support shows no slider at all. Capability data
wins over the built-in table, in this order: the levels declared for a
custom provider, then the Router's per-model `effort_levels` from
`/v1/models`, then — for Router combos — the intersection of the member
models' ladders. The choice persists per model in
`%APPDATA%\Vibe Assembly\preferences.conf`. Unsupported levels coerce down
honestly: fast-tier models (mini/nano/flash/...) omit `reasoning_effort`
entirely, Minimal rises to Fast outside the newest OpenAI families, and Max
falls back to Deep unless the model class supports it. The model pill shows
the coerced effective level.

## Language lens

`--lang auto|rust|c|python|ts|go` selects a language lens. `auto` resolves from
manifests (`Cargo.toml`, `go.mod`, `pyproject.toml`, `package.json`,
`CMakeLists.txt`) and a bounded extension census; with no manifest
and no counted source file (a fresh empty workspace) it resolves to
Rust, and a census tie keeps that same precedence order. Each lens supplies a
verification command and judge guardrails:

| Lens | Verification example |
|---|---|
| Rust | `cargo check --all-targets` + `cargo test` |
| C / C++ | `cmake --build build`, `make`, or `cc -fsyntax-only *.c` |
| Python | `python -m compileall -q .` |
| TS / JS | `npx tsc --noEmit` or `node --check .` |
| Go | `go build ./...` |

For a cargo workspace, the gate is scoped to the members the
workspace itself selects (`default-members`) plus any
`limits.gate_exclude_packages` in `.ai/agent_roles.json` — a heavy
GUI member need not cold-compile for an unrelated patch. Touching
an excluded package (or any Cargo manifest) expands the terminal
gate back to `--workspace`, and baseline signature exclusions do
not carry to the expanded commands (ADR-154).

## The `.ai/` contract

`.ai/active_task.md` holds the queue and exactly one Active Ticket pointer, the
sole execution authority ([ADR-007](.ai/decisions.md)). Each ticket carries an
allowlist, verification-gated steps, and append-only `relay_notes`. The Status
Snapshot is judged against that queue and pointer (ADR-501): a current or
remaining ticket no Queue row states, an unfinished current ticket the pointer
does not state, a completed ticket whose row is unfinished, or a remaining
ticket whose row is done is a contract violation naming the snapshot field,
never a healthy resume point beside the queue that contradicts it; prose and
historical completed ids state no ticket and stay unjudged. A ticket
section stating a ticket no Queue row states is a contract violation
the same way (ADR-504): the Queue is the complete ordered work list,
so stated work outside it never certifies beside a queue that omits
it, while a section for a non-active Queue row is scoped work stated
ahead and a heading stating no ticket id states no ticket. The same
contract binds on the agent pre-flight surfaces (ADR-503): a violated or
missing `.ai/active_task.md` beside a stated `.ai/` fails the agent doctor
(`ticket_contract_consistent`) and `up` (`fix_ticket_contract`) naming the
violation, instead of certifying a workspace status refuses.

A step counts as verified only when a single note references that step and
carries success evidence. The resume point is the first unverified step, so an
interrupted session resumes exactly where it stopped. Durable recovery lessons
live in `.ai/EXPERIENCE.md`; the trajectory DAG lives in `.ai/session.jsonl`.
A trajectory stated at the workspace root, or inside `.ai/` under a
case-variant, hyphen, backup, or `.json` name, cannot bind where it
sits: the checked session surfaces refuse naming the stated file
instead of reading an empty session beside it (ADR-482), both
doctors fail it naming the stated file instead of certifying the
workspace healthy beside it, `up` fails it the same way
(`fix_session_trajectory`, ADR-505), and no persist plants a
canonical file next to it. A persisted rollback states its head
as one trailing head line in `.ai/session.jsonl`, so the next
process resumes at the rolled-back node instead of snapping to
the last node, and a legacy label-only trajectory writes back
in its stated shape instead of corrupting on persist (ADR-508).
A recorded compaction likewise collapses its range on every
surface read back from the DAG, instead of re-expanding beside
its summary (ADR-509). A merge node states its whole ancestry
root first in id order, so the current path, replay, and the
context surface read the trajectory in the order it was
recorded instead of a scrambled depth-first walk (ADR-510).
A checkpoint stating a fork with an empty reason or a
compaction with an empty summary refuses on load naming the
node, as commit refuses writing either (ADR-512).
A current-state singleton (Blockers,
Active Milestone) stated more than once in `.ai/current_state.md`
fails `up` the same way (`fix_current_state_singletons`, ADR-505)
instead of certifying readiness over stated state status and both
doctors refuse.
Stated Blockers ride `status --json` as `blockers` and
answer `inspect` naming them (ADR-506), never `run_task` or
`resume` over a blocker only the human rendering printed.
A core contract file stated at the workspace root, or under a hyphen,
case-variant, or backup name inside `.ai/`, cannot bind where it sits:
status states it as a violation and both doctors and `up` fail naming
the stated file, never a healthy verdict beside the canonical files
alone. A workspace marker stated under a case-variant name (`.AI`)
with no `.ai/` beside it cannot bind either (ADR-500): discovery
stops at it instead of ascending to an ancestor workspace, every
refusal names it with the rename to `.ai` that binds the stated
state, and `init .` refuses beside it instead of seeding a second
workspace next to the stated one.

## The execution harness

`va-harness` makes agent edits safe to trust.

| Module | Role |
|---|---|
| `session` | Append-only transactional trajectory DAG with per-node hashes, fork, rollback, replay, JSONL persistence, auto-compaction at 75%, think-trace eviction, observation slicing, and a pinned working-set tail |
| `patcher` | Edits address per-block hashes, never line numbers. Whole-file drift assertion, 1-hop recovery, and hard rejection of ambiguous or repeated anchors |
| `repomap` | Token-budgeted workspace symbol scanner binding functions, structs, traits, and classes to deterministic block hashes |
| `diagnostics` | Dual-format compiler pinpointer (`cargo --message-format=json` and text) mapping error spans to block hashes and snippets |
| `review` | Git checkpoints via temporary indexes and dangling commits (no branch/index pollution), tree-vs-tree deltas including unborn branches and deletions, and hunk-aware unified-diff parsing |
| `judge` | Deterministic gate: slop comments, placeholders, unsafe primitives in production, import-only churn, excessive churn, trailing whitespace, plus language and mode guardrails. One targeted retry, then abort |
| `sandbox` | Confined command execution with wall-clock timeouts, directory confinement, and bounded output |
| `tournament` | Multi-branch speculative runner scoring candidates by warnings and line churn, merging the winner into the DAG |
| `experience` | Harness^2 six surfaces with strict reset-to-base, contrastive recovery, and durable `.ai/EXPERIENCE.md` lessons |
| `components` | The six modular harness surfaces (`c1`..`c5`, `c7`) loaded from `va-core::prompts`, with per-task overlays in `.ai/harness_overlays/<task_id>/` and strict reset-to-base isolation |
| `recursive` | `Propose -> Probe -> Compose` contrastive loop: zero-overhead fast path, failure/opt-in probing, two-branch DAG fork, and evidence-scored merge |
| `live_planner` | Real `POST /v1/chat/completions` Boss -> Code -> Verify -> Debug -> Judge loop with Vibe-Link headers and telemetry |
| `computer_use` | Computer Use action protocol + fail-closed safety policy core: coordinate validation, per-app approval, allowlists, credential/payment takeover, budgets + kill-switch, `DesktopDriver`/`DryRunDriver`, post-action screenshot verification, JSONL audit log (dry-run only, no OS input injection) |
| `engine` | Orchestration with auto-compaction, read-only enforcement, stagnation detection, and judge-verified hashes |

Useful harness commands:

```bash
# Router readiness and authentication status
vibe-assembly up

# Discover symbols and block hashes
vibe-assembly repomap --max-tokens 2048

# Orient before cutting a slice: ranked map, receipted chunks,
# explicit total byte budget (expand with --step/--spent-bytes/--seen-id)
vibe-assembly orient --query "how does routing work" --budget-bytes 20000 --json

# Pinpoint compiler diagnostics to block hashes
vibe-assembly diagnose

# Discover block hashes in one file
vibe-assembly blocks src/main.rs

# Patch by hash (4-hex short form or full 64-bit value)
vibe-assembly patch src/main.rs --target 159A "pub fn beta(y: i32) -> i32 { y * 42 }"

# Or pipe a multi-line replacement on stdin
vibe-assembly patch src/main.rs --target 159A < replacement.txt

# Session DAG operations
vibe-assembly session status --json
vibe-assembly session rollback --to-verified
vibe-assembly session compact --from 2 --to 4 --summary "Collapsed failed attempts"

# MCP server over stdio
vibe-assembly mcp
```

## Router integration

`va-core::router_client` performs a real OpenAI-compatible
`POST /v1/chat/completions` over raw HTTP/1.1. It does not implement TLS; point
it at a local router or a TLS-terminating proxy.

Requests carry `X-Vibe-Role`, `X-Vibe-Node-Id`, `X-Vibe-Profile`, and
`X-Vibe-Retry`, plus optional `Authorization: Bearer` or `X-API-Key`. Cost and
latency are read from `X-Vibe-Router-Cost-Micros` / `X-VR-Cost-Micros` and the
matching latency headers, then recorded in the session DAG. Vibe Local turns
also report `X-Vibe-Local-Tok-Per-Sec` and `X-Vibe-Local-Backend`
(`vulkan|cuda|cpu`) with zero cost.

The Router's capability annotations are consumed, not just its model ids:
the per-model `effort_levels` and combo member lists advertised on
`/v1/models` feed the desktop's thinking ladders (see Thinking effort).

Credential discovery is environment-first. If no environment credential is
configured, Assembly still checks legacy local token-file locations for
compatibility. Vibe Router does not generate or synchronize those files; an
unauthenticated local router needs no token, while an auth-enabled router
requires the operator to configure credentials.

Common environment variables:

| Variable | Purpose |
|---|---|
| `VIBE_ROUTER_URL` | Router base URL, e.g. `http://127.0.0.1:20130` (optional `/v1` base prefix; `http` only). Moves every Router call — assignment, models, and chat completions |
| `VIBE_ROUTER_HOST` / `VIBE_ROUTER_PORT` | Router address (default `127.0.0.1:20128`); each overrides the matching part of `VIBE_ROUTER_URL` |
| `VIBE_ROUTER_PATH` | Assignment endpoint path (default `/v1/assignment`, public; falls back to the admin-guarded `/api/assignment` and `/v1/models`) |
| `VIBE_ROUTER_CHAT_PATH` | Chat completions path (default `/v1/chat/completions`) |
| `VIBE_ROUTER_MODELS_TIMEOUT_MS` | Timeout for the `GET /v1/models` catalogue fetch, whole milliseconds `100..=30000` (default `900`); raise it for a slow or non-local Router. `--models-timeout-ms` on `agent doctor` / `agent models` (and MCP `models_timeout_ms`) wins over it |
| `VIBE_ROUTER_TOKEN` / `VIBE_ROUTER_BEARER` / `NINEROUTER_API_KEY` | Router bearer credentials (environment-first) |
| `VIBE_ROUTER_API_KEY` / `VIBE_ROUTER_KEY` | Router API-key credentials (environment-first) |
| `VIBE_MODE` / `VIBE_LANG` / `VIBE_MODEL` | Initial desktop selectors (CLI and TUI use flags); malformed or non-UTF8 values refuse at launch naming the variable |
| `VIBE_WORKSPACE` | Desktop checkout root; when set it is the only checkout considered, never a silent fallthrough to the launch directory |
| `VIBE_ASSEMBLY_PROFILE` | Force `auto`, `vps`, `portable`, or `workstation`; a malformed value is named in `profile` output (`profile_env_error`, exit 2), never silently auto |
| `VIBE_ASSEMBLY_EDIT_FORMAT` | Edit-format opt-in `block`, `whole_file`, or `hashline`; a malformed value refuses the run/eval before any spend |
| `VIBE_ASSEMBLY_MCP_TOOLS` | Restrict which MCP tools the server exposes: `read_only` (exactly the tools stating `readOnlyHint`) or a comma-separated allowlist of exact tool names; hidden tools are unlisted, undescribed, and uncallable, and a malformed value refuses server startup by name instead of exposing everything (unset/blank exposes all 31) |
| `VIBE_RUST_ANALYZER_TIMEOUT_MS` | rust-analyzer graph timeout `0..=600000` ms (`0` disables); a malformed value disables the attempt with the reason stated |

Router endpoint variables resolve as one endpoint (ADR-057):
`VIBE_ROUTER_URL` is the base, the component variables override
individual parts, and anything unset keeps the `127.0.0.1:20128`
default. A set-but-malformed value (bad port, `https://` URL, a
`host:port` in `VIBE_ROUTER_HOST`, …) refuses the run with
`invalid_router_endpoint` before any call — it never silently falls
back to the default Router. An empty value counts as unset.

Model resolution order: pinned `--model`, the role map, per-mode override
(`.ai/models/<mode>.txt` or `.ai/model_<mode>.txt` for code, web, chat, or
debug), live router assignment, `.ai/model_combo.txt`, then a conservative
default. A stated per-mode pin that cannot bind where it sits, does not
parse, states no model, names more than one model or a combo lock (a pin
names exactly one model id; locks live in `.ai/model_combo.txt`), or
disagrees with the other canonical pin for its
mode fails both doctors and `up` (`fix_per_mode_model_files`) and refuses a
completion that would consult it, naming the stated file; it never falls
through to another model silently. A stated `.ai/model_combo.txt`,
`.ai/model_knowledge.json`, or `.ai/agent_roles.json` that cannot bind
fails `up` the same way (`fix_model_files`, the stated files named in
the `model_files` detail) instead of certifying readiness over model
state both doctors fail and `models` refuses (ADR-502, ADR-507);
`status` refuses a stated role map, combo, knowledge table, or
per-mode pin that cannot bind the same way (ADR-507, ADR-511),
naming the stated file instead of certifying a run verdict over
defaults beside it; an absent file stays the default. The judge is always
deterministic and independent; `--judge-model` is reported for audit and display.

**One readiness verdict on every surface (ADR-544).** `up`, both
doctors, human `status`/`models`, and the agent surfaces judge the
same resolved endpoint with the same credentials and probe budget
and state the same verdict: `live_assignment` only when
`GET /v1/assignment` returns a usable role map; `catalogue_only`
when `GET /v1/models` answers but the assignment endpoint does
not (a universal OpenAI-compatible gateway: the roles shown are a
local auto-combo from the catalogue, labelled as such, never a
Router assignment, and `live_ready` stays false with
`next_action: pin_roles_or_start_router`); `offline` when neither
answers (roles shown are the seeded offline defaults, labelled
offline defaults, never a live allocation). `up` outside a
workspace answers `next_action: init_workspace` with the exact
init command and `ready: false` / `live_ready: false`, whatever
the endpoint verdict. Human `doctor --json` reports a missing or
catalogue-only Router as a `warn` check (`status: "warn"`,
`warnings` counted, that check's `ok: false`) while keeping its
exit contract: warnings alone exit 0, failed checks exit 2.

**Proving the Router path end to end.** Assignment answering is not
completion proof: a role can read `status: ready` while its
`readiness` says `never_observed` with a last upstream error (bad
key, exhausted free quota). `up --json` therefore claims
`live_ready` only when `GET /v1/assignment` returns a usable role
map (a bare TCP listener on the port is `fix_router_endpoint`,
never live, and a catalogue-only gateway is
`pin_roles_or_start_router`, never live), doctor's
`router_assignment` check warns on unproven readiness and on a
catalogue-only verdict, and `doctor --probe` sends one tiny
completion per distinct assigned (or catalogue auto-combo) model
even with no role map.
The exact sequence, against your Router's real address (the
zero-config default is `127.0.0.1:20128`; set the URL when yours
listens elsewhere):

```bash
export VIBE_ROUTER_URL=http://127.0.0.1:20140   # your Router's address
vibe-assembly-agent up --json        # live_ready + router_assignment roles
vibe-assembly-agent init proof && cd proof
vibe-assembly-agent doctor --json    # router_assignment: ready vs never_observed
vibe-assembly-agent doctor --probe --json   # completion proof per assigned model
vibe-assembly-agent run --task "Reply with OK" --mode chat --json
vibe-assembly-agent run --task "Add a health endpoint." --mode code --dry-run --json
# then the same code task without --dry-run in a real repository
```

Proof is: probe passes for every assigned model, the chat run
returns `status: ok`, and the code run completes with its gate
green. Anything less (probe 403/404/429, chat error) is an
upstream key/quota problem to fix at the Router, stated as such
by doctor — not a live-ready claim.

## Vibe Local integration

`va-core::local_node` closes the ChukarAI ecosystem triangle (Vibe Assembly
+ Vibe Router + Vibe Local) with zero new dependencies:

- `probe_vibe_local` queries `GET /v1/models` on the local inference node
  (default `127.0.0.1:20129`) over raw HTTP/1.1 and reports models, backend,
  and device. Unreachable or malformed nodes fail closed to offline.
- `discover_lan_workers` broadcasts `VIBE_DISCOVER_V1` over UDP to
  `255.255.255.255:20131` plus loopback and parses JSON or key-value Pocket
  Worker announcements (including Vibe Local's real `http_port` + hostname
  shape; the sender IP wins over unresolvable hostnames). Announced workers
  are then enriched through their own `GET /v1/models`; no replies is a
  normal empty result.
- Detection never adds a provider silently (ADR-113): a detected node is
  *offered* — desktop model menu, `doctor --accept-local` /
  `--decline-local` / `--reset-local-offer` (human + agent CLI, MCP
  `local_offer`) — and the answer persists in `.ai/local_node.json`
  (decline remembered across restarts; only an explicit reset re-offers;
  no node at all is informational, never an error). A stated answer that
  cannot bind where it sits (at the workspace root, or under a hyphen,
  case-variant, or backup name in `.ai/`) refuses by name instead of
  reading as no answer: no offer is made, no local routing starts, and a
  save or reset beside it refuses instead of claiming success. A corrupt
  recorded answer fails both doctors the same way instead of passing
  with the unreadable record buried in the detail (ADR-481), and fails
  `up` too (`fix_local_offer_record`, the stated file named in the
  `local_offer_record` detail) instead of certifying readiness over
  stated consent no loader can bind; absence of the node and a
  coherent declined answer stay passes. Only after accept do
  local/LAN models join the pool, `models`, `run --auto-combo`, and the
  desktop catalogue. `up` still probes both nodes and spawns
  `vibe-local serve` (likewise `vibe-router`) only from the install
  directory beside the Assembly executable when offline — never from
  the workspace, so a stranger checkout cannot plant a companion
  binary for a probe command to execute.
- The role map can target the accepted node: `"model": "local:<model-id>"`
  (fallbacks may mix Router and local candidates), validated against the
  node's live catalogue, priced $0, with the tier stated honestly from
  model identity (`weak · 1.7B in model id`; unknown size is Weak,
  fail-closed). All-local runs need no Router at all.
- Liquid Glass merges router, local, and LAN catalogues without duplicates
  (after accept), badges local models (`Vulkan` / `CUDA` / `CPU` / `LAN`,
  `$0 / local · <stated tier>`), shows a health badge in the status bar
  (`Vibe Local · 3 ms · <model>`; doctor prints the same health line),
  and routes composer turns directly to the node's
  `/v1/chat/completions` when the router is offline. After a local turn
  the Session drawer and status strip show live tok/s, the backend, and
  `$0.00` spend.

| Variable | Purpose |
|---|---|
| `VIBE_LOCAL_HOST` / `VIBE_LOCAL_PORT` | Local node address (default `127.0.0.1:20129`); a malformed value refuses naming the variable, never silently defaults (ADR-205) |
| `VIBE_LOCAL_DISCOVERY_PORT` | LAN UDP discovery port (default `20131`); malformed refuses as above |
| `VIBE_LOCAL_TOKEN` | Sent as `X-Vibe-Local-Token` and `Authorization: Bearer` |

## Assembly as an agent's tool

An external agent (Muse, a Hermes agent, any other agent) can install Assembly
on its own server and drive it as its harness instead of calling model APIs
directly. Assembly owns the routing; the outer agent owns the search for the
right model per role and delegates tasks to Assembly's planner roles. The
agent version is a distinct binary, `vibe-assembly-agent` — the MCP server +
agent commands as its whole surface, no `agent` prefix (the binary IS the
agent surface) — reusing the same va-core/va-harness as the human desktop/CLI,
so the two cannot drift. The human CLI still exposes the same surface as the
`agent` group (`vibe-assembly agent ...`) and `vibe-assembly mcp`, thin
delegations into the agent crate. One shared version: v2.9.0 ships the human
desktop and the agent binary as separate release assets under the same tag
(`vibe-assembly-agent-windows-x64.exe` / `vibe-assembly-agent-linux-x64`).
(ADR-023, ADR-024, ADR-025, ADR-026; the dogfooding critique is
`vibe-assembly-agent-tool-critique-2026-12-09.md`.)

**Install.** Download `vibe-assembly-agent-<platform>-<arch>` from a release,
put it on `PATH`, and check it answers:

```bash
vibe-assembly-agent --version   # vibe-assembly-agent 2.9.0 (or later)
```

**Bootstrap a workspace.** The readiness probe is `up --json`; a fresh
workspace is `init` (which seeds `.ai/model_knowledge.json`, so `models`
works offline) followed by `doctor`:

```bash
vibe-assembly-agent up --json        # live_ready + next_action say what is missing
vibe-assembly-agent init demo
cd demo                              # doctor discovers the workspace upward
vibe-assembly-agent doctor --json
vibe-assembly-agent run --task "hello" --mode chat --offline-mock --json
```

In an empty directory `up --json` reports `workspace_present:
false`, `ready: false`, `live_ready: false`, and
`next_action: init_workspace` naming the exact init command; no
task can run there until a workspace exists. Inside a workspace
with no Router and no local node, `up --json` reports
`live_ready: false` and `next_action: start_router_or_offline_mock`
(`ready: true` only means standalone/offline operation); with a
catalogue-only gateway it reports `router_verdict:
"catalogue_only"`, `live_ready: false`, and
`next_action: pin_roles_or_start_router`. Doctor's
`router_reachable` check fails with the exact fix, and the
offline-mock run above is the first success that needs no endpoint.
Live runs need a running Router (or an accepted Vibe Local node):
start yours or point `VIBE_ROUTER_URL` / `VIBE_ROUTER_HOST`+`VIBE_ROUTER_PORT`
at one.

**Committing `.ai/`.** `init` seeds `.ai/` and does not create or
edit any `.gitignore`, so in a git repository the whole tree starts
untracked. Commit the contract state (`.ai/*.md`,
`.ai/model_knowledge.json`, `.ai/model_combo.example.txt` when one
is present (`init` does not seed it) and
`.ai/agent_roles.json` when you pin roles): that is the shared
workspace state a clone needs. Ignore the machine-local runtime
files instead of committing them:

```gitignore
.ai/model_combo.txt
.ai/.task.lock
.ai/session.jsonl
.ai/session.jsonl.*
.ai/agent_runs/
.ai/gate_output/
```

**Configure the roles.** The per-role model map is `.ai/agent_roles.json`
(version 3; v1/v2 files still load, the writer writes v3): each of the seven
roles — `boss`, `code`, `debug`, `judge`, `agent`, `chat`, `finder` — maps to a model
id and a reasoning effort, plus run limits. Each role may also declare its
own cost cap (`max_cost_micros`) and the tools it may use
(`tools: {patch, verify}`); a missing key means the role default.
Put the strongest model on Boss, a coder on Code, a cheap model on Chat:

```json
{
  "version": 3,
  "roles": {
    "boss": { "model": "gpt-5", "effort": "high" },
    "code": {
      "model": "qwen3-coder",
      "effort": "medium",
      "max_cost_micros": 500000,
      "tools": { "patch": true, "verify": false },
      "fallbacks": ["qwen3-coder-free", "deepseek-chat"]
    },
    "chat": { "model": "gemini-2.0-flash", "effort": "low" }
  },
  "limits": {
    "max_steps": 50,
    "max_cost_micros": 1000000,
    "run_timeout_ms": 900000,
    "max_depth": 1
  }
}
```

Set it from the CLI (`roles-set` round-trips through the strict parser, so
the file on disk is valid by construction) or write the file by hand —
an invalid file refuses every run, fail-closed, and so does a stated map
that cannot bind where it sits (at the workspace root, or under a hyphen,
case-variant, or backup name inside `.ai/`), instead of doctor certifying
defaults beside stated models:

```bash
vibe-assembly-agent roles-set --role boss --model gpt-5 --effort high
vibe-assembly-agent roles-set --role code --model qwen3-coder --max-steps 30
vibe-assembly-agent roles-set --role code --model qwen3-coder --role-cap-micros 500000 --tools patch
vibe-assembly-agent roles-set --role code --model qwen3-coder --fallbacks qwen3-coder-free,deepseek-chat
vibe-assembly-agent roles --json
vibe-assembly-agent roles-validate --json   # ok / unknown / unvalidated per role
```

A stated comma list (`--fallbacks`, `--tools`,
`--gate-exclude-packages`, `eval --only`, `plan-step
--files-touched`) refuses an empty entry by name instead of dropping
it: only an empty value clears a stored list, a separator-only `,,`
never does (ADR-469).

**External roles.** A role may be `external` instead of a model — the
caller does that role, Assembly never calls a model for it. That is the
deployment where a strong outer agent IS the Boss (planning happens
outside), and the mirror of a weak outer agent driving Assembly with a
strong user-bought Boss model. Set it with `roles-set --role boss
--external` (clears any fallback chain); a run step that would need an
external role's model fails closed with `error_kind: "role_external"`.
`recommend` skips external roles, and validation never asks the Router
about them. The default is unchanged: boss stays a model unless you set
it external.

**Fallback chains.** Each role may list ordered `fallbacks` (up to 5).
When the primary fails with a rate-limit / unreachable / 429-class error —
or a per-model 4xx shape a live Router returns (model-not-found 404, a
413 size/tokens-per-minute cap, a 403 relayed from one upstream provider) —
the run tries the next model in the chain immediately and emits a
`fallback_used` event (role, failed model, reason, next model); only when
the chain is exhausted does it fail closed. Router auth failures, scope
denials, and cost caps never fall back. A fallback that succeeds is sticky
for the rest of the run, and cost is tracked per model actually used. At
pre-flight a candidate this Router does not advertise is dropped from the
effective chain (stated as a `fallback_used` event, never silently) when a
later candidate is advertised, so one role map can prioritise a model that
exists on one Router and not another; a role with no advertised candidate
is still refused before spend, naming every unknown model. Fallback never applies to `scope_denied`, `cost_exceeded`, or
validation errors. Transport retries and fallbacks together wait at most
`limits.transport_retry_budget_ms` per step (default 180000, settable via
`roles-set --transport-retry-budget-ms <10000..=600000>` or the MCP roles
tool); each attempt with untried candidates behind it, the first
included, is capped at a fair share of the budget over the candidates
still untried (180000 / 4 candidates = 45000 ms at defaults; a failed
first attempt is charged, a slow first success is not, and a
single-candidate first attempt keeps its full call timeout), so one
hung model cannot eat the whole budget and starve the rest of the
chain (ADR-151, ADR-167). A refused connect to a local
endpoint (a restarting gateway) waits inside the same budget for the
endpoint to accept connections again, one fair share per candidate,
instead of aborting in milliseconds with the budget unspent; remote
endpoints, timeouts and 5xx never wait, and a gateway still refusing
after the wait ends `upstream_unavailable` with the wait stated
(ADR-174). A run that
still dies on transport stops as `transport_retry_budget_exhausted` with
`next_action: resume_with_different_model` — patched work stays patched,
and the detail names the exact model/budget command before `resume`.

Tool scopes (enforced in the engine on every surface, agent/MCP, human
CLI `run`/`prompt`, and desktop alike, ADR-620; an invalid role map
refuses before any model spend instead of running unrestricted):
`patch` = writes, `verify` = shell. Defaults: boss read-only, code write /
no shell, debug write + shell, judge read-only, agent write / no shell,
chat read-only, finder read-only (search-only: the Boss may dispatch it —
at most once per planning round, three dispatches per run — when the graph
cannot answer where something lives; a deterministic sweep finds candidates,
the finder model ranks them, and only workspace-verified `file:line`
locations reach the Boss; a sweep that could not judge a stated
file whole, past its size bound, non-UTF-8, unreadable, or behind
a symlink it never follows, states partial coverage instead of
certifying absence, ADR-443). A role that tries to exceed its scope fails closed with a
`scope_denied` event. One scope shape refuses before anything runs:
`debug` with `verify: false` in a write mode, because the terminal
gate verification runs as debug, so the run could never finish ok —
it refuses up front naming the fix instead of dying at the gate
after the whole run (ADR-627); chat mode is unaffected. Both
doctors and `up` flag the same stated shape before any run
(ADR-628), so pre-flight never certifies it ready. A coder
restricted with `patch: false` is never planned an edit step:
the Boss prompt states the restriction, offers only
orientation (graph query / finder) or done, and a targets plan
is denied deterministically instead of spending a coder call
on a step that cannot edit (ADR-629).

**Discover models.** The outer agent searches the internet and checks the
Router's live list; Assembly exposes the list and recommends from it, it
does not search:

```bash
vibe-assembly-agent models --json            # effort_levels, members, free flags, context tokens, price (always unknown — the Router publishes none)
vibe-assembly-agent models --json --free-only
vibe-assembly-agent recommend code --json    # ranked per-role recommendations, with reasons
```

**Drive it.** One task, one mode, one structured result. `chat` is a single
read-only ask; `code` / `web` / `debug` run the full Boss → Code → Verify →
Debug → Judge loop with the role map applied. Every run gets a stable id and
streams JSONL events as it works (`--stream-jsonl`); the record, event log,
checkpoint, cancel marker, and steering inbox live directly in `.ai/agent_runs/` as
`<id>.json`, `<id>.events.jsonl`, `<id>.session.jsonl`, `<id>.cancel`, and `<id>.steer.jsonl`
(a stated run file in any other shape is named as misplaced, never dropped),
so a run that died mid-flight resumes from its last checkpoint instead of restarting.
A stated input file (`run --file`, `plan-create`/`plan-preview --file`,
eval `--roles`/`--offline-script`/`--fixtures`) that is secret-looking or
inside `.ai/` refuses before any read, symlink alias included:

```bash
vibe-assembly-agent run --task "Add a health endpoint." --mode code --stream-jsonl --json
vibe-assembly-agent run --file task.md --mode chat --offline-mock --json
vibe-assembly-agent runs                       # list known runs, bounded by default to 8192 bytes keeping the newest runs with any omission counted (--full exact, ADR-632; + locked_by: the run holding the workspace lock, if any)
vibe-assembly-agent status run-9f2c41ab77     # state, step, cost, elapsed, models (bounded by default to 8192 bytes on both surfaces with any omission counted; --full returns the exact status, ADR-631/636)
vibe-assembly-agent logs run-9f2c41ab77        # the run's event log, bounded by default to the newest 8192 pretty-printed bytes with the omission counted (--tail <n> returns exactly that many; --json states malformed_lines_skipped when the log held malformed lines)
vibe-assembly-agent resume run-9f2c41ab77      # continue an interrupted/cancelled/failed run (result bounded by default to 8192 bytes on both surfaces with any omission counted, answer never shed; --full exact, ADR-633/635; same for run)
vibe-assembly-agent cancel run-9f2c41ab77      # stop a running run
vibe-assembly-agent steer run-9f2c41ab77 --kind clarification --message "Use the smaller patch." --message-id msg-1 --json  # applies once at the next step boundary
vibe-assembly-agent runs summary run-9f2c41ab77  # compact digest: what happened, what failed, what is left open (--json bounded by default like status; --json --full exact, ADR-631)
vibe-assembly-agent runs summary run-9f2c41ab77 --boss  # Boss backfill: at most 2048 bytes, dropped detail counted, full receipt named (ADR-622)
vibe-assembly-agent runs diff run-9f2c41ab77     # bounded unified diff of what the run changed
vibe-assembly-agent runs savings --period 30     # Boss/coder split + labelled savings estimate (7/30/all; bounded by default to 8192 bytes keeping the newest entries, totals always stated, omission counted; --full exact, ADR-634)
vibe-assembly-agent doctor --probe               # prove each mapped (or, unmapped, assignment-resolved) model answers
```

The result carries `status` (`ok` | `stagnation` | `error` |
`router_unreachable` | `refused` | `cancelled`), `mode`, `run_id`, `models_used`, `steps`, `patches`,
`error_kind` (`role_external` when a step needed an external role's model, `router_unreachable`, `cost_exceeded`, `scope_denied`, …),
`verifications`, `judge_rejections`, `cost_micros`, `duration_ms`,
`files_touched`, a typed `stop_reason` (resume-vs-stop without parsing error
text), `resumable`, and `next_action` + `next_action_detail` — the structured
next move with its exact command (`resume`, `resume_with_different_model`,
`fix_task_then_resume`, `raise_budget_then_resume`, `inspect`,
`none_complete`); the same fields ride `runs` list rows, `status`, and the
run summary, so no surface makes a caller guess where the next move lives, `estimated_cost_micros` + `cost_estimate_basis` (0 only when
every model is free or the run is offline-mock; otherwise `null` — unknown,
never invented), and `answer` / `error`. Exit codes: 0 ok, 3 stagnation,
1 anything else. The session is persisted to `.ai/session.jsonl`, so the
run is a durable artifact, not just stdout.

**Recovery, not death.** A run cannot finish `ok` unless the language's
canonical check and test commands pass on the final file state, and the Boss
then reviews completeness against the TASK before `Done`. Along the way the
harness gives a failing model bounded second chances — one JSON repair,
truncation recovery for cut-off giant patches, empty-action / false-abort /
malformed-read re-prompts, and a refusal fallback that walks the role's
fallback chain — while per-role `max_tokens`, a per-call timeout knob, and a
budget downgrade at 80% of the cost cap bound the run. Past runs teach the
next plan through a run-experience section in the Boss prompt.

The same surface exists as 31 MCP tools over stdio (`vibe-assembly-agent` with
no args, or `vibe-assembly mcp`); `tools/list` is a slim catalog (schema shape with machine-readable
`minimum`/`maximum`/`default` kept, prose descriptions stripped) and
every tool states its risk class (`readOnlyHint` / `destructiveHint` /
`idempotentHint` / `openWorldHint`, worst-case for action-dependent tools,
ADR-621) so a client's approval UI never parses prose;
`vibe_assembly_tool_detail` loads any tool's full description on demand
(ADR-166) instead of guessing argument semantics. A top-level argument
given as `null` counts as omitted; a nested `null` (inside an object, map,
or array argument) refuses with its exact path unless the schema states
`nullable` (only the computer-use target's `domain`/`field_hint`), and an
unknown argument refuses even when its value is `null`:
`vibe_assembly_agent_roles` (get / validate / set), `vibe_assembly_router_models`,
`vibe_assembly_recommend_models`, `vibe_assembly_run_task` (with
`stream_events: true` it emits `notifications/message` lines as the run
works; otherwise it returns the event log inside the result document, bounded by default to 8192 pretty-printed bytes in total with any omission counted in `document_omitted` and the exact retrieval named in `document_full`, `full: true` returns the exact result and whole event log (ADR-630/633; `agent_runs` logs with an explicit tail returns exactly that many events); `dry_run: true`
returns a side-effect-free preview instead of running),
`vibe_assembly_agent_runs` (list / status / logs / summary / steer / cancel / resume; list, status, summary and resume-result documents are bounded by default to 8192 pretty-printed bytes with any omission counted in `document_omitted` and the exact retrieval named in `document_full`, `full: true` returns the exact document, ADR-631/632/633),
`vibe_assembly_plan` (create / run / step / status / cancel / preview),
`vibe_assembly_agent_doctor`,
`vibe_assembly_chat_list` / `vibe_assembly_chat_show` /
`vibe_assembly_chat_ask` (read-only chat over the persisted
conversations; list/show documents are bounded by default to 8192
pretty-printed bytes with any omission counted in `document_omitted`
and the exact retrieval named in `document_full`, `full: true` exact
and an explicit limit/tail exactly that many, ADR-638; ask appends to
a new or continued thread and returns the model/latency/prompt-bytes
call record),
`vibe_assembly_sync_export` / `vibe_assembly_sync_inspect` /
`vibe_assembly_sync_import` (the sync bundle; import requires an
explicit `confirm: true` and never overwrites),
`vibe_assembly_graph_health` (dependency cycles and dead-code
candidates — candidates only, never claimed dead; bounded by
default to 8192 bytes with any omission counted, `full: true`
exact and a stated max count exactly that many, ADR-641),
`vibe_assembly_explore` (cheap exploration: byte-budgeted module map plus hub symbols, no file contents),
`vibe_assembly_orient` (Boss orientation: ranked map in receipted
chunks inside an explicit byte budget),
`vibe_assembly_prior_art` (prior-art gate: archive precedent search
before implementing),
`vibe_assembly_record_incident` (record one incident for prior-art
search),
`vibe_assembly_list_blocks` (bounded by default to 8192 bytes with
any omission counted, `full: true` exact, ADR-640) /
`vibe_assembly_patch_block` /
`vibe_assembly_diagnose_blocks` (hash-anchored block inspection and
patching), `vibe_assembly_judge_diff` (deterministic diff gate),
`vibe_assembly_session_dag` (status / fork / rollback / compact),
`vibe_assembly_tournament_step` (judged candidate patches),
`vibe_assembly_propose_probe_compose` (propose-probe-compose step),
`vibe_assembly_query_experience` (past-run experience lookup), and
`vibe_assembly_computer_use_dry_run` (dry-run only, no OS input
injection), `vibe_assembly_computer_use_live` (real OS input, only
with `enable_live: true` plus an app allowlist), plus the fixed
`vibe_assembly_auto_combo` (now allocates from the real pool — live Router
models, else `.ai/model_combo.txt`, plus Vibe Local when the Router is
offline — and reports `source` + `models_available`, counting only usable distinct model ids, never duplicates, blanks, or unusable ids, ADR-488) and
`vibe_assembly_repomap` with `format: "json"` (bounded by default to
8192 bytes with any omission counted, `full: true` exact, ADR-639).

**Minimal MCP wire example.** One JSON-RPC frame per line on stdio.
Send `initialize`, read the reply (the server answers with the
protocol version it speaks, `2024-11-05`), send the
`notifications/initialized` notification (no `id`, no reply), then
`tools/list`:

```json
{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2024-11-05","capabilities":{},"clientInfo":{"name":"my-client","version":"1.0"}}}
{"jsonrpc":"2.0","method":"notifications/initialized"}
{"jsonrpc":"2.0","id":2,"method":"tools/list"}
```

The `initialize` reply carries `result.protocolVersion`,
`result.capabilities`, `result.serverInfo`, and
`result.instructions`; `tools/list` returns the slim catalog in
`result.tools`. Call a tool with
`{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"vibe_assembly_agent_doctor","arguments":{}}}`.

**Plan/step protocol (for an external Boss).** When the caller IS the Boss
— planning happens outside, no Boss model — it supplies a plan (ordered
steps, each a role + a task) and Assembly executes them one by one, so the
caller can adapt between steps. A plan is validated fail-closed (unknown
role, empty task, unknown mode, duplicate step id, empty or >50-step plan,
unknown JSON fields — all rejected with structured errors) and persisted in
the run registry (`.ai/agent_runs/<plan-id>.plan.json`), so it survives
across calls. A persisted plan whose steps state files the plan's own `files_touched` does not state, or carrying a blank file entry, refuses on load and save naming the step and file (ADR-517). A persisted plan whose steps state one run twice, a run id no run record can carry, or the plan's own id as a step's run refuses the same way (ADR-518). A persisted plan stated at the workspace root, directly
in `.ai/`, or under a backup or case-variant name in the registry
cannot bind where it sits: plan commands refuse naming the stated
file and the runs list states it, never a bare no-plan verdict:

```bash
vibe-assembly-agent plan-create --file plan.json --json   # {"steps": [{"role": "code", "task": "..."}]}
vibe-assembly-agent plan-run plan-3dab042cc369e9b4 --offline-mock --role-model boss=external
vibe-assembly-agent plan-step plan-3dab042cc369e9b4 --status ok --summary "approach: minimal patch" --files-touched plan.md
vibe-assembly-agent plan-run plan-3dab042cc369e9b4 --offline-mock --role-model boss=external
vibe-assembly-agent plan-status plan-3dab042cc369e9b4   # plan documents bounded by default to 8192 bytes on both surfaces with any omission counted (--full exact, ADR-637; same for plan-create/preview/run/step/cancel and MCP vibe_assembly_plan full:true)
vibe-assembly-agent plan-cancel plan-3dab042cc369e9b4 --reason "no longer needed"
```

A step whose role is external pauses the plan as `needs_caller` instead of
failing it — the caller performs the step and submits the outcome with
`plan-step`, then `plan-run` continues. A failed model step fails the plan;
a failed plan retries from the first step that is not done. `plan-run
--only-next` executes exactly one step per call. Each model step is its own
run with its own run id; plan events (`plan_started`, `plan_step_started`,
`plan_step_finished`, `plan_step_needs_caller`, `plan_step_outcome`,
`plan_finished`, `plan_cancelled`) ride the plan's event log and the stream
sink.

**Dry-run preview.** `run --dry-run` shows what a run WOULD do — roles,
models incl. fallback chains, limits, honest cost estimate + basis,
per-role validation, files — without executing anything, writing anything,
or calling any model (exit 0 would-run, 3 preview-refuses, 1 hard error).
Files are reported `known: false` with an explicit note for engine modes:
the engine discovers its targets adaptively, so the file list cannot be
known in advance and is never invented; only chat mode is `known: true`
(read-only, touches nothing). A would-be pre-flight refusal comes back as
a preview with `would_run: false` and a `refusal` (code/message/fix).
`plan-preview` previews a plan's steps the same way, external steps
previewing as needs-caller.

**Run summaries.** Every finished run's `run_finished` event carries a
compact digest (what happened, what failed, what is left open, models,
cost, files — ~20 lines, derived from the record + event log, never
invented). `runs summary <id>` returns it for the next run to read.
`runs show <id>` renders the same record as a one-page human
receipt (ADR-493): at most 40 lines and 4096 bytes, lines past
the cap omitted and counted with the full-record command named,
the next-action line always kept, and unknown cost stated as
unknown, never $0.

**Doctor.** `vibe-assembly-agent doctor --json` pre-flights the workspace
with these checks, by exact `name`: `workspace_initialised`,
`role_map_valid`, `model_combo_valid`, `model_knowledge_valid`
(the stated offline model files judged by their strict loaders;
absent passes, a stated file that cannot bind fails),
`stated_run_environment` (only when a stated VIBE_ASSEMBLY_PROFILE or
VIBE_ASSEMBLY_EDIT_FORMAT cannot bind, which fails),
`stated_prompt_registries` (only when a stated `.ai/rules/*.md` rule or
`.ai/recipes/*.md` recipe cannot bind where it sits or does not parse,
which fails naming the stated file; both doctors and up judge it),
`stated_core_contract_files` (only when a stated core contract file
cannot bind where it sits, which fails naming the stated file; both
doctors and up judge it),
`stated_per_mode_model_files` (only when a stated per-mode model pin
cannot bind, which fails naming the stated file; both doctors and up
judge it),
`stated_session_trajectory` (only when a stated session trajectory
cannot bind where it sits, which fails naming the stated file; both
doctors and up judge it),
`current_state_singletons` (only when .ai/current_state.md states
Blockers or Active Milestone more than once, which fails naming
the field; both doctors and up judge it and status reports it as a
contract violation),
`ticket_contract_consistent` (only when .ai/active_task.md is
missing beside a stated .ai/ or its ticket contract is violated,
which fails naming the violation; the agent doctor and up
judge it as status and the human doctor already did),
`stated_role_scopes` (only when the stated debug tool scope has
verify=false, which fails naming the restriction because the
terminal gate verification runs as debug and every write-mode
run refuses before planning; both doctors and up judge it),
`caps_set`,
`depth_sane`, `gate_scope` (which
workspace members the canonical gate covers), `gate_toolchain` (the
gate tools resolve on the gate child's PATH and answer their version
probe), `router_reachable`, `router_assignment` (assigned
roles/classes, warning when a `ready` role has never been observed
completing), `models_resolvable`, `vibe_local_reachable` (absence
passes, a stated malformed local endpoint or a recorded offer answer
that cannot bind fails), `lan_discovery`
(only when a stated VIBE_LOCAL_DISCOVERY_PORT cannot bind, which
fails), and `local_models_resolvable` (when a local node is in play) — each check
`{name, status pass|warn|fail, detail, fix}`. Exit 0 unless any check fails or a `--probe` completion proof fails.

**Cheap exploration (ADR-490).** Before orienting on a task, a cold
agent can learn the shape of a repo for a stated price:
`vibe_assembly_explore` (MCP, workspace-bound),
`vibe-assembly-agent explore`, and `vibe-assembly explore` (the
human CLI form works in any source tree, like `repomap`/`graph`;
on those any-tree surfaces a stated `--root` binds exactly that
tree, even nested inside a workspace, and only an unstated root
discovers upward from the cwd, ADR-609)
return a module map (directory, file and symbol counts) plus hub
symbols ranked by exact/resolved edge degree, inside an explicit
byte budget the caller states (`budget_bytes` / `--budget-bytes`,
256..=65536, required, refused outside the range instead of
defaulted or clamped). No file content is read into the summary;
rows that do not fit are omitted and counted, ambiguous edges are
counted and never rank anything, and the `.ai/` contract is
excluded. One exact `next_action`: `orient` (map revealed; orient
on the task next), `light_entry` (small workspace, below),
`raise_budget` (the budget cannot hold even the smallest module
row), or `inspect` (no indexed source).

Measured cold-agent cost (ADR-609, `eval/cold_agent.py`, following
the shipped guidance exactly: one explore round, then light-entry
reads or orient expansions): small fixture seeds 51,402 prompt
bytes over 24 tasks (24/24 reached, 0 forced guesses), medium
303,531 over 34 tasks (31/34, 3 forced guesses), large 451,694
over 38 tasks (32/38, 7 forced guesses). The remaining forced
guesses are stated, not hidden; the corpora are local snapshots,
not a public benchmark.

**Small-workspace light entry (ADR-491).** The fixed entry
overhead is not imposed on a tiny tree: a workspace at or below
12 indexed files and 120 symbols is `workspace_scale: small` with
`recommended_entry: light`, and explore answers
`next_action: light_entry` naming the direct path (read the few
source files, or run the task now) instead of orient. The bounds
are deterministic policy from a token A/B that measured a tiny
3-file workspace losing 4038 vs 3084 tokens through the full
entry path; they are not a claimed optimum. Above either bound
the scale is `standard`, the entry `full`, and explore answers
`orient` as above. On a small project you may skip explore and
orient entirely and start from the quick start below.

```bash
vibe-assembly-agent explore --budget-bytes 2000 --json
```

**Boss orientation (ADR-422).** A bounded slice is for execution, not
understanding: exploratory whole-codebase work first orients, then cuts,
then executes. `vibe_assembly_orient` (MCP, workspace-bound),
`vibe-assembly-agent orient`, and `vibe-assembly orient` (the human CLI
form works in any source tree, like `repomap`/`graph`) reveal the ranked
file/symbol map for a task in chunks inside an explicit total byte
budget the caller states (`budget_bytes` / `--budget-bytes`,
256..=1048576, required — never defaulted or clamped). Ranking reuses
the repomap personalized PageRank over exact/resolved edges only, seeded
by task-mentioned and query-matched symbols; ambiguous edges ride in a
separate labelled list (`to_file: null`, candidates stated) and never
decide ranking or inclusion. Step 0 states only the query and budget;
each document carries a receipt (`bytes_spent_this_step`,
`cumulative_bytes` never past the budget, `remaining_bytes`, files and
symbols revealed, byte basis stated) and one exact `next_action`
(`expand` | `cut_slice` | `budget_exhausted`). To expand, pass the
previous document's `seen_ids` verbatim, its receipt `cumulative_bytes`
as `spent_bytes`, and `step + 1`; the next chunk reveals only entries
not already seen, and `seen_files` excludes whole files already read
elsewhere. `step_bytes` bounds one chunk (default: the smaller of the
budget and 8192). Orientation is read-only and stateless — no ledger is
written, the receipt in the document is the record, and stated spend is
validated for coherence, not server-verified: a stated spend below
the seen entries' own reveal cost refuses by name as an incoherent
receipt instead of revealing past the stated budget while the
receipt certifies cumulative spend inside it (ADR-435). The `.ai/`
contract blocks never spend the orientation budget (the archive
surfaces own them); they enter only when the query names their path
(ADR-438). An empty repo answers `status: empty` with a detail
saying no slice exists.

**Matcher (ADR-423, stem ADR-439).** Question stopwords (`how`,
`does`, `work`, ...) never seed matching; query tokens and
path/symbol segments are compared on a deterministic light stem, so
`routing` binds `router`, `taxes` binds `tax`, and short tokens
(`tax`, `api`, `jwt`, `sql`, `css`) seed matching instead of being
dropped. A guarded abbreviation prefix match binds
`authentication` to `auth.rs` and `protocol` to `proto.rs`
(shorter side at least four characters, longer side extending it
by at least three, so `portal` never binds `port` and `cat` never
binds `category`). Each entry states `match_strength`, the
inverse document frequency to the 1.5 power summed over its
matched query tokens with evidence weights (exact filename
segment double, exact directory or symbol segment single,
abbreviation filename segment double, abbreviation symbol segment
half), so one rare token outweighs several common ones. A step
reveals the strong band of the unseen matches (at least 40% of
the strongest unseen strength; only a strong task mention is
exempt, ADR-608); weaker matches, test files (unless the query
states a test token), and module re-export files
(`lib`/`mod`/`index`/`__init__`) stay ranked for the next
expansion step, whose floor drops to their band, so expansion
still reaches every entry. Every document states
`match_confidence` (`high` | `low` | `none`) with its measured basis:
high confidence (a narrow matched set through at least one rare token)
reveals matched entries without graph-rank padding, while low/none
confidence widens the step chunk x2 automatically — capped by the
remaining budget, stated as `widened_from_step_bytes` in the receipt —
and admits graph-rank entries, so a vague query gets a wider slice
instead of a confidently wrong narrow one. On the fixture corpus of
twenty tasks with known correct files across Rust, TypeScript,
Python, and Go shapes (4000-byte budget, step 0), file precision
measured 22/52 and recall 22/26 before the stem (four tasks at
confidence `none`), precision 26/45 with recall 26/26 after the
stem, and precision 23/26 with recall 23/26 after ADR-543
(three correct files fall below the step floor and reveal on
expansion); the corpus test pins those counts exactly. The original six tasks
measured precision 9/36 before the ADR-423 matcher and 9/10 after.
On a real-repo corpus (ADR-489: 19 tasks with known correct files
over snapshots of this repo and three sibling repos in Rust and
Python, 4000-byte step 0), file precision measured 11/83 and recall
11/24 before, and precision 21/106 with recall 21/24 after: shown
incident edges are capped at 2 per entry since ADR-543, 3 under
ADR-489 (omissions counted, never
silent) so edges stop eating half the chunk, selection admits at
most 2 entries per file before filling in rank order, test files
rank after source of the same match class unless the query states
a test token, a token matching the file path itself weighs double
a symbol-segment hit, and a generic short symbol name mentioned by
task words (`run`) no longer dominates ranking. Re-measured on
the same corpus (ADR-543) after the abbreviation match, the
filename-only double weight, the rare-token emphasis, the
strong-band step floor, the per-file step cap, the edge cap
of 2, and file token coverage: precision 23/88 with recall
23/24 (the one remaining miss, transport.rs, ranks below
hub.rs and proto.rs entries matching more query tokens). An
expanded corpus of 12 further tasks over the same snapshots
measured precision 9/71 and recall 9/12 before, and precision
12/62 with recall 12/12 after. Those task lists were never
committed, so ADR-608 supersedes them with a committed corpus
(`eval/orient-corpus.json`, runner `eval/orient_corpus.py`):
72 tasks over the same four repos (44 tuning, 28 held out,
authored and frozen before tuning; held-out read aggregate-only
until the change froze), 4000-byte step 0. Before ADR-608:
tuning precision 44/224 with recall 44/52, held-out precision
23/142 with recall 23/28. The measured losses were weak task
mentions exempted from the step floor (45 false-positive files
below the floor beside no true positive on tuning), test files
filling the first chunk (the `_tests` suffix also escaped the
test classifier), and module re-export files. After: tuning
precision 45/145 with recall 45/52, held-out precision 24/94
with recall 24/28; the fixture corpus is unchanged at
precision 23/26 with recall 23/26, and the old transport.rs
query now reveals both transport.rs and proto.rs (precision
2/4 on that task). The corpora are local snapshots, not a
public benchmark, and precision is file-level at step 0 only;
that limit is stated, not papered over.

```bash
vibe-assembly-agent orient --query "how does routing work" --budget-bytes 20000 --json
# expand: --step 1 --spent-bytes <receipt.cumulative_bytes> --seen-id <id> [--seen-id <id> ...]
```

**Prior-art gate (ADR-425).** Before implementing an idea or wave,
`vibe_assembly_prior_art` (MCP, workspace-bound),
`vibe-assembly-agent prior-art`, and `vibe-assembly prior-art` search
the workspace archive — experience lessons, decisions, changelog,
known bugs, and incidents — for what was already tried. The document
states `status` (`precedent_found` | `no_precedent` |
`empty_archive` | `truncated_archive`), ranked matches with
source, matched tokens, strength, and a bounded excerpt, the
documents and sources searched (absent sources stated, never
silently skipped), and one exact `next_action`
(`read_precedent` | `proceed` | `seed_archive` |
`search_truncated_sources`). A source stating more documents
than the per-source cap judged states itself in
`sources_truncated`, and a no-match searched prefix answers
`truncated_archive` instead of certifying `proceed` over
documents never judged (ADR-441). Each match excerpt anchors on a
matched segment in the original text, so an archive carrying
length-changing Unicode lowercase states its precedent instead of
panicking, and a stem never anchors inside a longer word that
merely contains it (ADR-442).
Question stopwords never seed; an empty or stopword-only query
refuses naming `query`. An archive file that exists but cannot be
read refuses naming the file instead of answering as an empty
archive, so a broken record never reads as "never tried". Read-only.

```bash
vibe-assembly-agent prior-art --query "receipted orientation chunks" --json
```

**Incident knowledge base (ADR-427).** Each error or bug is recorded
once in `.ai/INCIDENTS.md` with symptom, root cause, verified fix,
and regression guard under a unique signature
(`vibe_assembly_record_incident`, `vibe-assembly-agent
incident-record`, `vibe-assembly incident-record`; list with
`incident-list`). A duplicate signature refuses naming the recorded
entry, blank/padded/multi-line fields refuse naming the field, and
the store is bounded (1000 incidents, 2000 bytes per field) beside
the experience lessons it complements: experience teaches recovery,
incidents name the exact failure. The prior-art gate searches
incidents with the rest of the archive, so the same bug is never
debugged twice. A stated incident store at the workspace root, or
under a case-variant, long, or backup markdown name inside `.ai/`,
refuses by name on load, list, record, and prior-art instead of
reading as zero incidents or an empty archive (ADR-430). A recorded
store that cannot state itself coherently (a duplicate signature or
field, a stated line inside an entry that no reader binds, an
impossible date) refuses by name on load, list, record, and prior-art
instead of dropping stated lines or letting a repeated field win
(ADR-437).

**Archive-as-baseline (ADR-429).** The archive is the eval baseline:
`archive-baseline` fingerprints the five archive sources plus the
environment (os/arch/family) and judges them against
`.ai/archive-baseline.json`. No drift owes no canary
(`next_action: none`); drift names the moved sources and owes one
(`run_canary`); no recorded baseline states `record_baseline`
instead of claiming either way, and an unreadable baseline refuses
by name. `--record` writes the baseline; without it the check is
read-only. Agent and human CLI only, no MCP tool, keeping the
surface lean. A stated baseline at the workspace root, or under an
underscore, case-variant, or backup json name inside `.ai/`,
refuses by name on check and on record instead of reading as no
baseline (ADR-431). A stated decisions, changelog, or known-bugs
record inside `.ai/` under a case-variant, hyphen, or backup name,
or a known-bugs record at the workspace root, refuses by name on
prior-art and on the baseline check and record instead of reading
as an absent source or an absent fingerprint (ADR-432); a generic
root `decisions.md` or `CHANGELOG.md` document states no archive
source and stays unjudged. A recorded baseline that cannot state
itself coherently (an archive fingerprint that does not match its
own stated sources, a field or source no reader binds, a missing
or non-string source hash, a repeated key) refuses by name
instead of certifying no drift (ADR-433). An incident store or
lesson file that cannot state itself coherently refuses by name
on the baseline check and record instead of recording as the
eval baseline or certifying no drift beside the prior-art gate
refusing the same store (ADR-440).

**`next_action` vocabulary.** Every agent surface names its next move
the same way: a `next_action` value to switch on plus a
`next_action_detail` naming the exact command, so no caller parses
prose or guesses. The values per surface, derived from the code that
produces them:

| Surface | `next_action` values |
| --- | --- |
| run result, `runs` rows, `status`, run summary | `resume`, `resume_with_different_model`, `fix_task_then_resume`, `raise_budget_then_resume`, `inspect`, `none_complete` |
| `doctor` | `init_workspace`, `inspect`, `fix_doctor_check`, `fix_doctor_probe`, `doctor_probe`, `run_task` |
| human `doctor --json` | `fix_doctor_checks`, `pin_roles_or_start_router`, `start_router`, `run_task` |
| `up` | `init_workspace`, `inspect`, `none_live`, `pin_roles_or_start_router`, `fix_router_endpoint`, `fix_core_contract_files`, `fix_ticket_contract`, `fix_current_state_singletons`, `fix_session_trajectory`, `fix_model_files`, `fix_role_scopes`, `fix_per_mode_model_files`, `fix_prompt_registries`, `fix_run_configuration`, `fix_local_offer_record`, `fix_local_configuration`, `accept_local_or_start_router`, `start_router_or_offline_mock` |
| human `models --json` | `run_task`, `pin_roles_or_start_router`, `start_router`, `inspect` |
| `incident-record` / `incident-list` | `search_prior_art` |
| `archive-baseline` | `record_baseline`, `run_canary`, `none` |
| `diagnose --json` failure | `fix_diagnostics` |
| `run` plan preview (stream) | `run_live_or_offline_mock` |
| `runs` list | `run_task`, `list_runs`, `inspect_run` |
| plan create/run/step/status/cancel | `run_plan`, `wait`, `submit_step`, `inspect`, `none` |
| MCP error `data` | `fix_request`, `fix_arguments`, `inspect`, `list_tools`, `call_known_method`, `init_workspace` |
| CLI/agent `--json` error document | `fix_arguments` (a stated argument or flag shape the caller can correct, including a stated `--root` that is not an existing directory, ADR-452/ADR-454), `inspect` (runtime state), `start_router_or_offline_mock`, `submit_step` |
| `init --json` | `doctor`, `fix_arguments` (invalid name, unknown template, or missing `--templates-dir`), `inspect` |
| `status --json` | `run_task`, `resume`, `inspect` (contract violation or stated Blockers, ADR-506) |
| `explore` | `orient`, `light_entry`, `raise_budget`, `inspect` |
| `orient` | `expand`, `cut_slice`, `budget_exhausted` |
| `prior-art` | `read_precedent`, `proceed`, `seed_archive`, `search_truncated_sources` |
| `graph --json path` | `fix_arguments` (unknown endpoint), `inspect` (no path within `--max-hops`), `none` (found) |

Every failure on the agent surface reports a structured error
`{"error": {"code", "message", "fix", "suggestions", "alternatives"}}`
beside a top-level `next_action` and `next_action_detail` (the fix
itself), with did-you-mean suggestions for close model/role/run
names; a plain CLI or agent `--json` refusal carries the same
top-level pair, so no JSON error document is bare prose a caller
must parse to decide its next move (ADR-450), and a stated argument the caller can correct names `fix_arguments` rather than `inspect` on the plain agent and init surfaces too (ADR-452).

**Limits an agent must know.**

- Every run is pre-flighted unless `--offline-mock`: the Router must answer
  `GET /v1/models` and every mapped model must be advertised, or the run is
  refused before any work starts. A Router that is down returns
  `router_unreachable`; a role map with an unvalidated model is not a
  reason to fail — validation degrades to `unvalidated` when the Router
  cannot be reached.
- Runs are bounded by step cap, wall-clock deadline, run-wide cost cap
  (`max_cost_micros`, default **1,000,000 µ$ = $1.00** — the owner's to tune;
  an explicit 0 still means no cap), and per-role cost caps in the role map.
  A cap trip stops the run with a `cost_exceeded` event naming the scope.
  Per-call output is capped too: `max_tokens` 1..=131072 (default 16384;
  a per-call value wins over the per-role value, which wins over the
  default) and `call_timeout_ms`
  10000..=600000 (default 180000) bound every model call; `max_steps`
  1..=1000 (default 50) and `run_timeout_ms` 1000..=3600000 (default
  900000) bound the run itself. Out-of-range values refuse fail-closed,
  never clamp.
- The depth guard (`VIBE_ASSEMBLY_DEPTH`, default max 1) refuses an
  Assembly run nested inside another Assembly run. It is a recursion
  tripwire, not a sandbox: run Assembly in its own container or VM if you
  want isolation. The Computer Use policy is dry-run only — no live OS
  input injection.
- One agent run per workspace: a second run refuses at once with a
  structured `workspace_busy` naming the run that holds the lock, unless
  `--wait-ms` bounds a wait for it (0..=3,600,000). A lock whose heartbeat
  is older than 10 minutes or whose holder pid is dead is stolen, so a
  crashed run never wedges the workspace. A plan awaiting its caller does
  not hold the workspace lock. There is deliberately no durable queue —
  there is no background drainer in a stdio MCP server or a one-shot CLI,
  so a queue that never drains would be worse than an honest busy error.
- Router credentials are environment-first (`VIBE_ROUTER_TOKEN` /
  `VIBE_ROUTER_API_KEY`); a run can also take credentials for that call
  only — `--router-token` / `--router-api-key` on the CLI,
  `router_token` / `router_api_key` over MCP — used for the run's model
  calls, never written to disk, logs, or the registry, never echoed back,
  dropped at run end. A credential carrying whitespace or control
  characters is refused whole, never sent mangled (ADR-204). Prefer env vars on shared machines: a CLI flag is
  visible in the process list. A keyless local Router needs no token.
- A run streams events live (`--stream-jsonl` on the CLI,
  `stream_events: true` over MCP) and can be cancelled by id at the next
  step boundary; a SIGINT-killed run reads as `interrupted` and is
  resumable from its last checkpoint.

## Context safety

- Auto-compaction triggers at 75% of the active model's context window.
- Older verified steps and failed retries collapse into surface summaries while
  the DAG remains intact for `replay()` and `rollback_to_last_verified()`.
- Reasoning traces are evicted from prompts but retained in DAG nodes.
- Large observations render head 30 + `[... elided N lines ...]` + tail 30.
- In the live loop, the prompt ends with fresh block hashes and line ranges for
  modified files.
- Two identical failures trigger `StagnationDetected`; policy can pivot or
  escalate to `SpeculativeTournament`.

## Safety model

- Chat mode is a hard read-only boundary enforced by the engine, not a prompt hint.
- The active ticket, including its `files_allowed` list, is injected into the
  planner context; the sandbox confines command execution to the workspace root.
- Ambiguous or repeated block anchors are rejected rather than guessed.
- A normal live run never fabricates edits. Deterministic synthesis is available
  only through tests or the explicit `--offline-mock` flag.
- Live-run cost and latency telemetry is recorded in the local session DAG.

## Hardware-aware runtime

- **Disk-first VPS mode** (`--profile vps`, or available RAM < 1 GB): bounded
  workers and disk-streamed state to keep resident memory low.
- **RAM-first portable mode** (`--profile portable`, host RAM >= 4 GB): hydrate
  state into RAM, perform intermediate edits in memory, and flush on verified
  checkpoints with crash-safe atomic writes to reduce flash wear.
- **Drive-letter independence:** workspace-relative paths normalize through the
  `{{PORTABLE_ROOT}}` token.
- **Universal gateway fallback:** if the assignment endpoint returns 404, the
  client queries `GET /v1/models` and computes a six-role allocation heuristically.

## Development

```bash
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
cargo build --release -p va-cli -p va-agent   # Linux / macOS (headless)
cargo build --release -p va-desktop -p va-cli -p va-agent   # Windows x64 (adds the GPUI desktop)
```

GitHub Actions runs the full workspace on Windows (with unlimited Bash stack)
and excludes Windows-targeted GPUI on Linux, where `va-core`, `va-harness`,
`va-cli`, and `va-agent` are checked and tested headlessly. On Windows with limited resources,
append `-j 2` to Cargo commands.

Current workspace: **1849 tests (1847 passing locally; 2 pre-existing sandbox
UDP-discovery failures)**, clippy clean, all release binaries built. GitHub
Actions verifies the Windows workspace and the headless Linux
core/harness/CLI/agent crates. The live HTTP planner is tested against a local mock
OpenAI-compatible TCP server; unit tests cover compaction, think-trace eviction,
observation slicing, repeated anchors, read-only enforcement, stagnation
escalation, language detection, `EXPERIENCE.md` round-tripping, desktop CLI
parsing/early exits, the Computer Use overlay (DPI conversion, eased motion,
pre-click/click timing, trail cap/decay/reduced motion/idle, kill-switch,
premultiplied BGRA invariant, cursor/ring/trail emission), and the desktop
workbench (real block hashes, mode/language/model cycling, read-only Chat, dock
toggles, composer submission, curated and dictionary-backed prompt typo
detection, persisted theme preferences, search filtering/ranking, drawer
reveal math, workspace switching with per-context chat filtering,
workspace-index search and editor wiring, console-free subprocess
spawning, custom-provider presets with protocol detection, Anthropic/OpenAI
direct-endpoint wire formats, and the pixel-dissolve wave math).

## Troubleshooting

- **Router offline:** run `vibe-assembly up`, then check the `VIBE_ROUTER_*`
  variables. Offline work is available with `--offline-mock`.
- **Workspace not found:** run from a directory containing `.ai/`, pass
  `--root <path>`, or create a workspace with `vibe-assembly init .`
  (in place) or `vibe-assembly init <name>` (bare `init` refuses:
  the name is a required argument).
- **GPUI stack overflow on Windows:** build from Git Bash or WSL with
  `ulimit -s unlimited`; `RUST_MIN_STACK` is not sufficient.
- **Unexpected patch rejection:** the block hash or whole-file hash changed.
  Re-run `vibe-assembly blocks <file>` and retry with the fresh hash.

## License

Apache License 2.0 — see [LICENSE](LICENSE).
