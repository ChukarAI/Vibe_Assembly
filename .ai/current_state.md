# Current Operational State

- **Active Milestone:** Assembly as an agent's tool (ADR-023, unreleased): MCP-first agent surface with a per-role model map, dogfooded on this repo
- **Release:** Unreleased (main) - Assembly as an agent's tool: new `.ai/agent_roles.json` v1 (`va-core::agent_roles`, strict fail-closed parsing, Router membership validation, `VIBE_ASSEMBLY_DEPTH` recursion guard), one shared run path `va-harness::agent_run::run_agent_task` behind MCP `vibe_assembly_run_task` and CLI `agent run` (role-map load, depth check, Router pre-flight, chat ask / full engine loop, structured result persisted to `.ai/session.jsonl`), engine wall-clock deadline, live-planner role maps + cost cap, Router model discovery (`agent models`, MCP `vibe_assembly_router_models`, `available_model_pool`), fixed `auto_combo` (no more hardcoded model list), `models --json`, and `init` seeding `.ai/model_knowledge.json`. Also on main, unreleased: live WorkbenchState retargeting on workspace switch, workspace-rail polish, README banner with the new mark. No new dependencies. No version bump, no tag, no push — the release version (v2.8.0 vs v2.7.2) is the owner's call.
- **Previous release:** v2.7.1 - one shared `va_core::quiet_command` (new `va-core::process` module) applies CREATE_NO_WINDOW to every non-interactive spawn in the desktop and harness (workbench cargo/git, review plumbing, sandbox verification), so the GUI-subsystem desktop never flashes a console; the Liquid Glass workspace index now feeds the command sheet's file results and the Editor drawer, which opens real files from disk with harness-segmented FNV-1a block outlines; the post-v2.7.0 brand artwork (new square icon + regenerated Windows ICO) and the `init`/`doctor` seeding fix ship in the binaries.
- **Previous release:** v2.7.0 - cross-platform `va-harness::computer_use`: ordered action protocol with fail-closed screenshot-to-physical coordinate conversion, deterministic ReadOnly/Mutating tiering, fail-closed `SafetyPolicy` (per-app AskEveryTime default, app/domain allowlists denying unknowns, credential/payment hard takeover with zero screenshots during takeover, batch pre-flight, step/duration/cost budgets, shared kill-switch, `&SafetyPolicy` prompt-injection boundary), `DesktopDriver` + deterministic `DryRunDriver`, mandatory post-action screenshot verification, and append-only JSONL audit log. CLI `computer-use policy|dry-run` and MCP `vibe_assembly_computer_use_dry_run` surfaces added. Duplicate `Cursor/*(1).svg` files removed. No OS input injection, no new dependencies; live Win32 `SendInput`/capture driver and the Phase 5 screenshot transcript stream remain pending for v2.8.0.
- **Current Assignment:** Complete - agent-tool wave (ADR-023) implemented, dogfooded, and gated; commits on main, unpushed, untagged.
- **Planning Status:** Complete.
- **Implementation Status:**
  - `va-core`: parser, single-writer task lock, allocator, model knowledge,
    `process` (shared CREATE_NO_WINDOW helper for non-interactive spawns),
    real OpenAI-compatible chat-completions client with Vibe-Link headers,
    telemetry (cost, latency, cache, tok/s, backend), per-model
    `reasoning_effort` coercion, `local_node` (Vibe Local probe, LAN UDP
    discovery, token auth headers), hardware-aware runtime, bootstrap, and
    `modes.rs` (four modes, six language lenses, `ReasoningEffort` ladder,
    accents, contracts, guardrails, verification commands, manifest/extension
    detection), `agent_roles` (`.ai/agent_roles.json` v1: per-role model +
    effort map with limits, strict fail-closed parsing, Router membership
    validation, free-model detection, `VIBE_ASSEMBLY_DEPTH` recursion guard),
    `router_client::available_model_pool` (live Router models, else combo
    file, plus Vibe Local when the Router is offline — never invents ids),
    `router::resolve_assignment` (offline fallback lists only roles with a
    real model source), and bootstrap seeding `.ai/model_knowledge.json` on
    `init`.
  - `va-harness`: immutable session DAG with JSONL persistence, automatic
    compaction at 75% of the model window, think-trace eviction, head/tail
    observation slicing, pinned working-set tail, hash-anchored patcher with
    repeated-anchor rejection, RepoMap, diagnostic pinpointer, review, judge
    with language/mode guardrails, sandbox, tournament, Harness^2 surfaces,
    contrastive recovery, `.ai/EXPERIENCE.md`, the execution engine with
    read-only/stagnation enforcement and a wall-clock deadline
    (`EngineError::DeadlineExceeded`, `with_deadline`), the production live
    planner (Boss -> Code -> Verify -> Debug -> Judge) with per-role model /
    effort maps, a `max_cost_micros` cap checked before every completion, and
    `models_used()` / `total_cost_micros()` accessors, `agent_run`
    (one shared `run_agent_task` behind MCP and CLI: role-map load, depth
    check with RAII restore, Router pre-flight, chat ask / full engine loop,
    structured result persisted to `.ai/session.jsonl`), and `computer_use`
    (Computer Use action protocol, fail-closed safety policy, dry-run driver,
    post-action screenshot verification, JSONL audit log).
  - `va-cli`: `vibe-assembly` with `status`, `models`, `doctor`, `init`,
    `reset`, `up`, `repomap`, `diagnose`, `run`, `prompt`, `chat`, `tui`/`top`,
    `profile`, `session`, `mcp`, `patch`, `blocks`, `fork`, `rollback`, and
    `compact`. `init` and `run --auto-combo` auto-seed `.ai/model_combo.txt`.
    `run` and `prompt` accept `--effort auto|low|medium|high|xhigh` and
    `harness inspect` shows the c1..c8 surfaces and lessons. `up` probes and
    spawns Vibe Router and Vibe Local and reports LAN Pocket Workers (human
    and `--json`); `doctor` checks the local inference node; `models` and
    auto-combo merge zero-cost local models when the router is offline.
    `computer-use policy [--json]` prints the default Computer Use safety
    policy and `computer-use dry-run <plan.json> [--json]` validates and
    simulates an action batch via `DryRunDriver` (never touches the OS);
    the MCP server adds the read-only `vibe_assembly_computer_use_dry_run`
    tool. The `agent` group (`roles`, `roles-set`, `roles-validate`,
    `models`, `run`, all with `--json` and JSON errors) and `models --json`
    are the CLI agent surface; the MCP server adds
    `vibe_assembly_agent_roles`, `vibe_assembly_router_models`, and
    `vibe_assembly_run_task` (14 tools total), fixes `vibe_assembly_auto_combo`
    to allocate from the real available pool, and adds `format: "json"` to
    `vibe_assembly_repomap`.
  - `va-desktop`: native GPUI 0.2.2 Liquid Glass default surface (persisted
    night/day palettes, hover nav with pinned Session/Changes/Editor/History
    drawer, fit-to-height sections, nav-clear card text, real command search
    (workspace-index file results while a workspace is active, and an Editor
    drawer that opens real files from disk with block-hash outlines),
    circular context ring, attachment cards, merged router/Vibe Local/LAN
    model catalogue with backend badges and $0/local blurbs, direct local
    chat routing when the router is offline, and tok/s + backend + $0.00
    telemetry in the Session drawer and status strip) plus the retokenized
    Paper & Ink
    workbench (ADR-019 layout) with real
    RepoMap/session-DAG/diagnostics/harness data, an 8-character block-hash
    editor and git diff view, an interactive assistant composer, a floating
    command palette, a real context-window meter, a shared native `ui_kit`,
    embedded brand/Windows icon assets, preview-only design samples, and the
    Computer Use Phases 1–2 visual overlay (`overlay/model.rs`, `raster.rs`,
    `win32.rs`) with `--overlay-demo`, DPI mapping, eased yellow cursor/trail,
    supplied rounded cursor assets, cursor halo/click rays, screen-edge glow,
    reduced motion, zero-idle frames, and `Esc` abort.
- **Verification Status:** 450 tests in the workspace (415 at the overnight
  wave + 35 new: va-core 12, va-harness 12, va-cli 11). Verified locally on
  Linux: formatting clean; strict clippy clean with `-D warnings` for
  va-core/va-harness/va-cli (va-desktop untouched by this wave — its 49
  pre-existing overlay dead-code errors stand); 448 tests passing (va-core
  lib 93, va-harness lib 76, va-cli bin 16 + integration 11, va-desktop 122,
  plus integration suites) with only the 2 pre-existing sandbox
  UDP-discovery failures in va-core `local_node_test` (identical on pristine
  HEAD — UDP loopback is unavailable in the sandbox; they pass in CI);
  va-core, va-harness, and va-cli type-check clean against
  `x86_64-pc-windows-msvc`; the release CLI was built and dogfooded live on a
  fresh workspace (`init` → `models --json` → `agent roles-set` →
  `agent run --offline-mock --json`) and the MCP server was driven with a
  stdio Python driver. The full-suite run caught one real bug mid-wave: a
  run leaked the raised `VIBE_ASSEMBLY_DEPTH` into the calling process, which
  would have made a long-lived MCP server refuse every run after the first
  as "nested" — fixed with an RAII restore guard plus a consecutive-runs
  regression test. Full-workspace Windows gates run in GitHub Actions CI.
- **Resume Anchor:** n/a - wave verified and complete.
- **Blockers:** None. Open owner questions (ADR-023): live model search stays
  the outer agent's job; Router auth for free models (keyless local Router by
  default); release packaging for agent installs; default cost cap (0 =
  unlimited today); depth default (1 today).
