# Current Operational State

- **Active Milestone:** External Boss + per-role fallback chains (ADR-025, unreleased): role-map schema v3 — `model: "external"` roles and ordered fallback chains
- **Release:** Unreleased (main) - External Boss + per-role fallback chains (ADR-025): role-map schema v3 (v1/v2 still parse, writer writes v3) — a role may set `model: "external"` (the caller does that role; the run never calls a model for it and fails closed with `role_external` if a step would need it; validation skips model resolution for external roles; the Router pre-flight is skipped when every used role is external) and each role gains an ordered `fallbacks: [model, ...]` list (max 5) tried on rate-limit / unreachable / 429-class failures with a `fallback_used` JSONL event, sticky on success, validated against the Router pool like primaries; `roles-set` gains `--external` and `--fallbacks`; `recommend` skips external roles. Also on main, unreleased: agent wishlist wave (ADR-024) — new `crates/va-agent` (lib `va_agent` + bin `vibe-assembly-agent`, MCP server on stdio with no args, top-level agent commands; va-cli's `agent` group and `mcp` are thin delegations) with live JSONL event streaming + cancel by run id, default run-wide cost cap $1.00 (1,000,000 µ$) plus per-role caps, per-role tool scopes, durable run registry under `.ai/agent_runs/` (`agent runs`/`status`/`logs`/`resume`/`cancel`), model metadata + per-role recommendations (price always unknown — the Router publishes none), structured `AgentError` with did-you-mean suggestions, and `agent doctor --json` (7 pre-flight checks). Release + CI now build, smoke-test, and ship the agent binary as a fourth asset (`vibe-assembly-agent-windows-x64.exe` / `vibe-assembly-agent-linux-x64`) under the same v2.8.0 tag. Also on main, unreleased: Assembly as an agent's tool (ADR-023), live WorkbenchState retargeting on workspace switch, workspace-rail polish, README banner with the new mark. No new dependencies. No version bump, no tag, no push — v2.8.0 is the owner's shared version for both binaries; tagging waits for his tap.
- **Previous release:** v2.7.1 - one shared `va_core::quiet_command` (new `va-core::process` module) applies CREATE_NO_WINDOW to every non-interactive spawn in the desktop and harness (workbench cargo/git, review plumbing, sandbox verification), so the GUI-subsystem desktop never flashes a console; the Liquid Glass workspace index now feeds the command sheet's file results and the Editor drawer, which opens real files from disk with harness-segmented FNV-1a block outlines; the post-v2.7.0 brand artwork (new square icon + regenerated Windows ICO) and the `init`/`doctor` seeding fix ship in the binaries.
- **Previous release:** v2.7.0 - cross-platform `va-harness::computer_use`: ordered action protocol with fail-closed screenshot-to-physical coordinate conversion, deterministic ReadOnly/Mutating tiering, fail-closed `SafetyPolicy` (per-app AskEveryTime default, app/domain allowlists denying unknowns, credential/payment hard takeover with zero screenshots during takeover, batch pre-flight, step/duration/cost budgets, shared kill-switch, `&SafetyPolicy` prompt-injection boundary), `DesktopDriver` + deterministic `DryRunDriver`, mandatory post-action screenshot verification, and append-only JSONL audit log. CLI `computer-use policy|dry-run` and MCP `vibe_assembly_computer_use_dry_run` surfaces added. Duplicate `Cursor/*(1).svg` files removed. No OS input injection, no new dependencies; live Win32 `SendInput`/capture driver and the Phase 5 screenshot transcript stream remain pending for v2.8.0.
- **Current Assignment:** Complete - external Boss + per-role fallback chains (ADR-025) implemented, dogfooded, and gated; commits on main, unpushed, untagged.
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
    detection), `agent_roles` (`.ai/agent_roles.json` v3: per-role model +
    effort map with limits, per-role `max_cost_micros` caps and `tools`
    scopes ({patch, verify} with role defaults), `model: "external"` roles
    (caller-supplied, never called) and ordered per-role `fallbacks` lists
    (max 5), strict fail-closed parsing (v1/v2 still accepted),
    Router membership validation (including fallbacks), free-model
    detection, `VIBE_ASSEMBLY_DEPTH` recursion guard),
    `router_client::available_model_pool` (live Router models, else combo
    file, plus Vibe Local when the Router is offline — never invents ids),
    `router::resolve_assignment` (offline fallback lists only roles with a
    real model source), `agent_errors` (structured `AgentError`
    {code, message, fix, suggestions, alternatives} + Levenshtein
    did-you-mean), `model_recommend` (evidence-gated curated context
    tokens, `ModelMeta` with price always unknown, per-role ordinal
    `recommend`), `DEFAULT_MAX_COST_MICROS` = 1,000,000 µ$ ($1.00), and
    bootstrap seeding `.ai/model_knowledge.json` on `init`.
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
    structured result persisted to `.ai/session.jsonl`), `agent_events`
    (incremental JSONL run events with an `EventSink`), `agent_runs`
    (durable run registry under `.ai/agent_runs/`: record, event log,
    checkpoint, cancel marker; stale-Running reads as `interrupted` after
    10 min; resume continues the same id), per-role cost caps in the live
    planner, scope checks in the engine (`ScopeDenied`), and `computer_use`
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
    `models`, `recommend`, `run`, `runs`, `status`, `logs`, `resume`,
    `cancel`, `doctor`, all with `--json` and JSON errors) and `models --json`
    are the CLI agent surface — thin delegations into the `va-agent` crate;
    the MCP server adds
    `vibe_assembly_agent_roles`, `vibe_assembly_router_models`,
    `vibe_assembly_recommend_models`, `vibe_assembly_agent_runs`,
    `vibe_assembly_agent_doctor`, and `vibe_assembly_run_task` (17 tools
    total), fixes `vibe_assembly_auto_combo`
    to allocate from the real available pool, and adds `format: "json"` to
    `vibe_assembly_repomap`.
  - `va-agent`: the agent binary `vibe-assembly-agent` — no args runs the
    MCP server on stdio; top-level commands `mcp`, `init`, `up`, `roles`,
    `roles-set`, `roles-validate`, `models`, `recommend`, `run`, `runs`,
    `status`, `logs`, `resume`, `cancel`, `doctor`; live JSONL event
    streaming (`run --stream-jsonl`, MCP `stream_events`), run registry
    inspection, resume, cancel, and `doctor --json` (7 pre-flight checks).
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
- **Verification Status:** 488 tests in the workspace (450 at the agent-tool
  wave + 38 new: va-core 13, va-harness 21, va-agent 20, va-cli integration 11
  unchanged). Verified locally on Linux: formatting clean; strict clippy clean
  with `-D warnings` for
  va-core/va-harness/va-cli/va-agent (va-desktop untouched by this wave — its 49
  pre-existing overlay dead-code errors stand); 486 tests passing (va-core
  lib 106, va-harness lib 97, va-agent lib 20, va-cli bin 0 + integration 11,
  va-desktop 122,
  plus integration suites) with only the 2 pre-existing sandbox
  UDP-discovery failures in va-core `local_node_test` (identical on pristine
  HEAD — UDP loopback is unavailable in the sandbox; they pass in CI);
  va-core, va-harness, va-cli, and va-agent type-check clean against
  `x86_64-pc-windows-msvc`; release.yml and ci.yml parse as valid YAML; the
  release binaries were built and dogfooded live on a fresh workspace
  (`init` → `doctor --json` → `roles-set` with cap+tools → `recommend`
  (honest router_unreachable) → `run --stream-jsonl` → `status`/`logs` →
  step-capped run resumed to ok → cancel refusals → `runs`) and the MCP
  server was driven with a stdio Python driver (17 tools, agent_runs list,
  doctor, recommend -32000, run_task with streaming notifications). Dogfooding
  caught and fixed 3 bugs: the parallel-test depth-guard flake (RUN_GUARD
  mutex), a doubled error prefix in `recommend`, and the `unknown_run` fix
  text promising a list command that did not exist (`agent runs` added).
  Full-workspace Windows gates run in GitHub Actions CI.
- **Resume Anchor:** n/a - wave verified and complete.
- **Blockers:** None. Open owner questions (ADR-024): the default cost cap
  ($1.00 today — tune it); Router auth for free models (keyless local Router
  by default); release packaging for agent installs (the agent binary asset
  now exists; an install script/bundle is still open); depth default (1 today).
