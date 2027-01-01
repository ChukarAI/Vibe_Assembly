# Plan: Vibe Assembly 3.0.0 — launch 1 Jan 2027

Owner decision 2026-12-17 (Mentor chat): Assembly becomes **3.0.0** at the
1 Jan 2027 introduction, with real change, not an empty bump. Versioning rule:
apps stay 0.x.x until 1.0.0 in 2027; Assembly is the exception (2.9.0 shipped
2026-12-17) and goes to 3.0.0 — never downgraded.

Surface map (agreed direction): PC/Linux/Mac **Vibe Assembly** = agent/code-first
with chat as a visible mode; phone = Vibe Chat; server = Assembly CLI/Agent
headless; PC Vibe Local = engine CLI / light control panel, no chat. Assembly
is free-API-first and must work fully without local models; Vibe Local is its
optional local endpoint. Conversations/workspace sync between phone Chat and
PC Assembly, local-first (Grid/user server, no forced cloud account).

## Pillar status (honest, inspected 2026-12-17 at ef5b3a7; labels re-audited waves 100-101, ADR-185/186 — still beta where stated, owner Windows visual verdict still pending)

### 1. Desktop chat mode — IMPLEMENTED (Wave 26, ADR-112; streaming Wave 30, ADR-116; beta, visual verdict pending)
Exists: GPUI 0.2.2 desktop (Liquid Glass + Paper & Ink), assistant composer,
command palette, graph view (ADR-093), Editor/Changes/History drawers, merged
Router/Vibe Local/LAN model catalogue, telemetry. CLI has `chat` too.
Wave 26 landed chat as a first-class observable mode: Agent|Chat switch
(persisted, chat read-only), conversation list persisted as JSONL next to
runs, per-reply model/latency/prompt-bytes captions, bounded chat→task
handoff prefilled for review; wave 30 added SSE streaming with stated
synchronous fallback. Still missing: owner Windows visual verdict (visual
language will come from Vibe Chat when complete — owner, 2026-12-17).
Desktop ships Windows-only; Linux is headless CLI/agent only, no macOS asset.

### 2. Optional Vibe Local connection — IMPLEMENTED (Wave 27, ADR-113; desktop visual verdict pending)
Exists: `va-core::local_node` — probe `GET /v1/models` on 127.0.0.1:20129,
LAN UDP discovery with token auth, `available_model_pool` includes Vibe Local
when Router offline, desktop catalogue merges it, direct local chat works.
Assembly already runs fully without it (free APIs via Router/gateways).
Wave 27 landed the missing pieces: auto-discovery *offer* flow (detect →
offer connect, decline remembered, doctor reset re-offers; never silent),
`local:<model-id>` role-map target with stated tier (unknown = Weak
fail-closed), health badge in desktop + doctor. No install bundling.

### 3. Conversation/workspace sync with Vibe Chat phone — BUNDLE IMPLEMENTED (Wave 28, ADR-114; transport + phone pending, beta)
Exists: durable run registry (record + JSONL events + checkpoint + resume),
session DAG with JSONL persistence and compaction, snapshots + `runs diff`.
Wave 28 landed the sync bundle format v1: one checksummed JSONL file
(conversations + run metadata + workspace manifest, contents opt-in,
ADR-042 denylist enforced), CLI `sync export|import|inspect`, append-only
merge with stated conflicts and idempotent re-import. Still missing: live
transport (Grid node mode is the candidate; `crates/vibe-local-cluster`
lives in Vibe Local, not here) and the Vibe Chat phone counterpart
implementing the format — until a real two-device round trip is proven,
sync stays labelled beta and the bundle moves as a file.

## Wave sequence to 1 Jan 2027 (14 days)

- **Wave 25 — DONE (ADR-111):** observability / Router consumption / eval.
- **Wave 26 — Chat mode I: DONE (ADR-112, beta).** Desktop Agent|Chat switch,
  JSONL conversations, captions, chat→task handoff, CLI parity.
- **Wave 27 — Local endpoint polish: DONE (ADR-113).** Offer flow, role-map
  local target + stated tier, health badge. No install bundling.
- **Wave 28 — Sync format + export/import: DONE (ADR-114, beta).** Versioned
  conversation/workspace bundle (JSONL + manifest, schema v1, per-entry +
  whole-bundle SHA-256), CLI `sync export|import|inspect`, conflict rule
  (append-only merge, conflicts stated, never silent overwrite, idempotent
  re-import). Transport deferred to Grid; bundle works over any file
  channel day one.
- **Wave 29 — Launch hardening: DONE (ADR-115).** README, draft release
  notes, doctor first-run, dogfood slice fix. Bump/tag deliberately NOT
  done — owner tags near 1 Jan.
- **Waves 30–40 — DONE (ADR-116…126):** chat streaming, stagnation
  breakers, gate baseline, parallel steps, MCP chat/sync/graph-health,
  rename/stale-reference recovery, Router assignment preview; eval
  repeat-3 wave 37: 46/48 (95.8%), 30,831 B/pass.
- **Wave 41 — Launch readiness audit: DONE.** Eval repeat-3 confirm, checklist
  vs this plan, release-notes draft brought current to ADR-126.
- **Waves 42–44 — DONE (ADR-127…129):** declared scope survives the
  patch (parallel fixture 3/3 at repeat 3), slice-coverage aborts
  convert to bounded Boss replans, flag-task slice tier + atomic
  import coverage + example-literal exemption + deadline-bounded
  baseline capture; `runs --limit` dogfood completed on a scratch
  copy (independent diff verification caught and corrected an
  unapplied-limit acceptance). Release notes and this plan brought
  current to ADR-129; eval repeat-3 confirmation recorded in the
  changelog.
- **Waves 45–48 — DONE (ADR-130…133):** harness-research adopt queue —
  edit-time compile rejection, edit-format registry + well-formedness
  measurement, deterministic observation masking (repro-first
  evaluated and deferred on local evidence), gate errors phrased as
  fixes. Each wave target fixtures 9/9 repeat 3, full repeat 1
  15/16–16/16. Release notes and this plan current to ADR-133.
- **Waves 49–56 — DONE (ADR-134…141):** applied-flag completion,
  gate-failure escalation cap, slice allowlist, recency re-injection,
  context-budget assertion, per-slice checkpoint, termination
  contract, wire/sampling registry + probe.
- **Waves 57–64 — DONE (ADR-142…149):** anti-test-weakening gate with
  tree-bound evidence, per-slice receipt + honest unknown cost,
  failure-shape fixtures (24), hashline opt-in, finder role, slice
  spec, run meter, PageRank repomap.
- **Waves 65–70 — DONE (ADR-150…155):** reversible output compression,
  fair-share transport retry + next_action, fresh-checkout first run,
  envelope denial teaches the exact corrected shape (legacy `verify`
  deprecated in presentation, ADR-155), gate package scope.
- **Wave 71 — DONE (ADR-156):** lexical error recall into the debug
  prompt (exact normalized-core match, redacted, provenance, hard cap).
- **Wave 72 — DONE (ADR-157):** deterministic failure taxonomy (one
  category per failed run/attempt, eval histogram, runs-list filter).
- **Wave 73, DONE (ADR-158):** full eval repeat 3 measured 71/72
  (37,330 B/pass); identical-failure baseline exclusion, eval
  per-attempt checkpoints, plan `next_action` on CLI+MCP.
- **Wave 74, DONE (ADR-159):** prompt-byte diet: Boss rules
  4,240 -> 2,778 B deterministic, stable head first; expensive-fixture
  A/B 70,903 -> 69,814 B/pass (14/15 vs 15/15, noisy, stated);
  doctor `next_action`.
- **Wave 75, DONE (ADR-160):** exact-output format criterion
  (trailing-zero decimals need format machinery; false-ABSENT
  `{:0>2}` caught live and fixed); empty-runs `next_action`.
- **Wave 76, DONE (ADR-161):** deterministic rejection feedback
  reaches the coder verbatim (exact suspect line + worked fix
  shape, bounded); expense repeat 3 2/3 (transport, check green).
- **Wave 77, DONE (ADR-162):** exact-output integer part stays
  unpadded (`{:02}` on dollars/whole rejects with exact line +
  fix shape; demanded `05.00` disables); `init .` next_action.
- **Wave 78, DONE (ADR-163):** stranger first-run set: `init .`
  in place (never clobbers `.ai/`), human `doctor --json`,
  workspace-bound agent commands refuse outside a workspace
  creating nothing.
- **Wave 79, DONE (ADR-164):** unasked `pub fn` removal rejected
  by name in the judge (per write + segment at Done), task-licensed
  renames/moves pass.
- **Wave 80, DONE (ADR-165):** MCP workspace parity: bound tools
  refuse outside a workspace with `next_action: init_workspace`
  creating nothing, discovery tools work anywhere, workspace
  discovered per call.
- **Wave 81, DONE (ADR-166):** progressive disclosure: slim MCP
  `tools/list` (29,276 B -> 9,309 B), full detail on demand via
  `vibe_assembly_tool_detail`, fail-closed unknown names.
- **Wave 82, DONE (ADR-167):** first attempt joins the transport
  fair share: hung primary capped at ceil(budget/candidates) and
  charged only on failure, so the fallback chain actually runs.
- **Wave 83, DONE (ADR-168):** gate toolchain resolution:
  deterministic child PATH (toolchain bin dirs appended),
  doctor `gate_toolchain` check, command-not-found gate
  never baseline-excludes or passes by identity.
  Release notes and this plan current to ADR-168.
- **Wave 84, DONE (ADR-169):** gate did-not-run shapes beyond
  not-found (permission, interpreter, loader, toolchain absent,
  sandbox spawn, build-dir unwritable) never baseline-exclude or
  pass by identity; doctor names the permission fix.
- **Wave 85, DONE (ADR-170):** upstream death earns doctor
  preflight + exact resume/verify detail, never a bare abort.
- **Wave 86, DONE (ADR-171):** doctor executes the gate tool
  version probe (bounded, gate-child environment); a broken
  rustup shim fails pre-flight with its remediation.
  Release notes and this plan current to ADR-171.
- **Wave 87, DONE (ADR-172):** bare decimal pair never hides
  behind format machinery elsewhere; single-item envelope
  shapes wrap. Release notes and this plan current to ADR-172.
- **Wave 88, DONE (ADR-173):** plain float print and precomputed
  whole/fraction pair never hide behind format machinery
  elsewhere. Release notes and this plan current to ADR-173.
- **Wave 89, DONE (ADR-174):** launch rehearsal — release workflow
  dispatch dry run (publishes nothing, publish gated on a tag ref),
  idempotent re-publish over a partial release, write permission only
  on the release job, asset-name parity guard across workflow /
  README / release notes, README doctor list current.
- **Wave 90, DONE (ADR-175):** connection-refused local endpoint
  waits inside the per-step transport budget (fair share per
  candidate, probe reserve, still-refusing keeps
  `upstream_unavailable`). Release notes and this plan current
  to ADR-175.
- **Wave 91, DONE (ADR-176):** repeated deterministic rejection
  escalates once (different coder model, Boss replan narrowed to the
  named file, hardened coder section, one extra round only when the
  model actually switched). Release notes and this plan current
  to ADR-176.
- **Wave 92, DONE (ADR-177):** full eval repeat 3 (24 fixtures,
  59/72, transport 8 / unclassified 4 / criterion 1); refused
  rewrite earns one corrective re-prompt instead of aborting the
  run, malformed HTTP response falls back. Release notes and this
  plan current to ADR-177.
- **Wave 93, DONE (ADR-178):** eval report surfaces deterministic
  rejections/escalations per attempt plus Boss plans and
  completion reviews/rejections (logical vs wire Boss calls);
  expense call inflation diagnosed as wire excess over bounded
  replans, not replan churn; observability only, no behaviour
  change. Release notes and this plan current to ADR-178.
- **Wave 94, DONE (ADR-179):** hostile first-touch bug hunt
  (CLI init/doctor/run/runs/resume, MCP tools/list/doctor/run_task,
  README first run): traversal run ids wrote outside the registry,
  `--root <file|missing>` silently doctored the cwd workspace,
  `run --stream-jsonl` reported done without executing, unknown
  `--profile`/MCP arguments were silently ignored, `--json`
  refusals printed prose, bogus template left a partial workspace.
  All fixed fail-closed with regression tests. Release notes and
  this plan current to ADR-179.
- **Wave 95, DONE (ADR-180):** malformed hashline anchor earns
  one corrective re-prompt instead of aborting the run at parse
  time (ADR-177 limitation); repeat aborts, stale anchors keep
  the engine write-failure round. Release notes and this plan
  current to ADR-180.
- **Wave 96, DONE (ADR-181):** stranger-checkout rehearsal +
  Router-path proof readiness. README first run verbatim failed
  at bare `vibe-assembly` after `cd` (PATH step was optional);
  `up` claimed live_ready for any TCP listener; doctor passed
  all checks while assignment readiness was never_observed with
  upstream 403/404, and `--probe` with no role map proved
  nothing. Fixed: PATH step explicit, desktop/prompt labelled,
  up assignment-verified, doctor `router_assignment` check,
  probe covers assignment models, upstream 403 body quoted.
  Live Router 20140: assignment 200, probe honestly failed
  (403 blocked / 404), no completion proof claimed. Exact
  owner-keys proof sequence in README. Release notes and this
  plan current to ADR-181.
- **Wave 97, DONE (ADR-182):** hostile hunt round 2 (sync
  bundle hostile inputs, chat error paths, resume/checkpoint
  corruption, malformed config) + release rehearsal
  deepening: identity/integrity are load-time invariants for
  chats, runs, plans and checkpoints; crafted bundles reject
  before any write; config shapes that applied silently
  refuse; release verify refuses DRAFT notes, staging
  compares binary --version to the workspace version,
  re-publish ends published, parity guard covers the v3.0.0
  draft. Release notes and this plan current to ADR-182.
- **Wave 98, DONE (ADR-183):** malformed patch shapes (unknown
  block hash, unreadable patch file) earn one corrective
  re-prompt instead of aborting the run at parse time (ADR-180
  limitation); repeat aborts, anchored unknown hashes still
  resolve by anchor. Release notes and this plan current to
  ADR-183.
- **Wave 99, DONE (ADR-184):** hostile hunt round 3 (eval
  inputs, tournament/parallel edges, graph on hostile repos,
  doctor/up vs hostile endpoints): fixture shapes that loaded
  silently refuse, check output/tree-kill bounded; tournament
  candidates validate and precompute before any write, judged
  bytes are landed bytes, duplicate/empty/traversal candidates
  disqualify; parallel child panic is one group's failure;
  repomap never follows symlinks and caps depth/file/total
  bytes with skips stated; HTTP timeouts are total budgets,
  responses capped, chunked/content-length framing strict,
  duplicate assignment roles refuse, proxy credentials
  redacted. Release notes and this plan current to ADR-184.
- **Wave 100, DONE (ADR-185):** launch-readiness sweep — README
  demo rehearsal verbatim, scope-freeze/beta-label audit against
  this plan, release-notes accuracy pass, hostile hunt on the
  surfaces not yet covered (desktop CLI parsing, computer-use
  dry-run, local-node discovery): invalid desktop selectors and
  conflicting surfaces refuse, computer-use plans refuse unknown
  fields and over-budget waits, audit log redacts typed text, the
  local token no longer travels to unauthenticated LAN
  announcements, IPv6 endpoints bracket, chunked local catalogues
  decode. Release notes and this plan current to ADR-185.
- **Wave 101, DONE (ADR-186):** launch checklist audit, second
  pass: README MCP list now names all 26 tools (10 were missing),
  doctor paragraph names every check id, planner-role table gains
  Finder, eval-baseline currency stated in the release notes; a
  guard test derives tool/check names from code so the lists
  cannot drift silently again. Release notes and this plan
  current to ADR-186.
- **Wave 102, DONE (ADR-187):** eval/dogfood measurement
  refresh + hostile hunt (installer/update, snapshot restore,
  finder, budget/cost): probe 4/7 roles answer, live eval
  0/2 both transport (Boss read timeout ~182 s; n=2, no
  pass-rate claim), offline runner 1/1; atomic writes preserve
  mode and land new files owner-only, template/reset/init
  preflight whole and refuse symlinks/clobber/traversal,
  snapshot store load bounded and validated, checkpoint
  restore preflights, finder control characters refuse and
  sweep storage bounds, cost totals saturate. Release notes
  and this plan current to ADR-187.
- **Wave 103, DONE (ADR-188):** hostile hunt on the least-covered
  .ai text surfaces (ticket-contract parser, harness overlays,
  recipe/rule frontmatter): prose before a field no longer hides
  the section, `## Ticket T-1` never reads the T-10 section,
  missing ticket section/Meta status, unknown queue status, and
  duplicate steps fail closed, negated/expected relay evidence
  never verifies a step, relay_notes cannot absorb an appendix,
  resume uses real step numbers, BOM/inline files_allowed parse;
  overlay task ids cannot escape the workspace, symlinked or
  unreadable overlays refuse named instead of reporting pristine,
  overlays cap at 32 KiB and save atomically; CRLF/BOM recipes
  and rules parse with exact bodies, discovery reads bounded
  regular files only and refuses symlinks, malformed globs name
  the fix, and the glob matcher is memoised (repeated `**` was
  exponential). Release notes and this plan current to ADR-188.
- **Wave 104, DONE (ADR-189):** semantics guard: next_action
  vocabularies for run/doctor/up/runs-list/plan/init derived
  from their producer functions and asserted exact against the
  README table and MCP descriptions in both directions; doctor
  description names all 11 checks (gate checks were missing),
  [workspace] marker agrees with the workspace guard, README
  doctor exit rule covers a failed --probe, and cold-drive
  found init was the one subcommand without --json, now
  structured with next_action on both binaries. Release notes
  and this plan current to ADR-189.
- **Wave 105, DONE (ADR-190):** hostile hunt on model identity,
  gate-output spill, and terminal rendering: `gpt-5-mini` no
  longer claims the `gpt-5` flagship benchmark, glued/fragment
  names claim no curated data, tags are whole segments,
  baselines clamp, decimal parameter counts claim no context
  window, blank/duplicate ids never fill a role; the knowledge
  table loads bounded and validated (unknown mode/class,
  duplicate alias, symlinks refuse named) and the seeded table
  no longer calls claude-opus a coder or gemini-2.5-pro fast;
  gate-output spill refuses symlinks and never overwrites a
  recovery file, ordinary `errors found:` lines are not
  diagnostics; queue/TUI text is stripped of terminal and bidi
  forgeries and NO_COLOR/TERM=dumb are honored. Release notes
  and this plan current to ADR-190.
- **Wave 106, DONE (ADR-191):** argument ranges/defaults
  semantics guard closing the ADR-189 limit: machine-readable
  minimum/maximum/default in every MCP inputSchema, kept in the
  slim tools/list; guard derives values from producer constants,
  range literals, bounded-count call sites, and handler defaults
  and asserts schema/prose/README agreement. Drift fixed:
  unstated run/plan/resume ranges, propose language-lens/rounds
  claims, session_dag silent status default, tail omitted
  semantics, README no-token-cap claim; fail-closed: max_steps
  u32 truncation (run/plan/resume/roles-set), top_n bounded
  1..=500 before any fetch, repomap zero budget refuses.
  Release notes and this plan current to ADR-191.
- **Wave 107, DONE (ADR-192):** nested roles/limits argument
  schema closing the ADR-191 limit: inner ranges, effort enum
  with producer aliases, tools defaults, fallbacks/gate caps,
  and closed key sets machine-readable in the slim tools/list;
  validation recurses and refuses nested mistakes with the exact
  dotted path, while top-level structured refusals stay
  handler-owned. Checked-conversion audit: lock pid truncation
  (pid 1 / kill(-1, 0)), sync-bundle counts, SCIP field/length,
  WinHTTP body/status fail closed; diagnostic/SCIP lines
  saturate. Release notes and this plan current to ADR-192.
- **Wave 108, DONE (ADR-193):** free-form map/array argument
  schema closing the ADR-192 limit: `role_models`/`role_effort`
  (run_task and plan) and the roles map close their key set
  with a `propertyNames` role enum and state value types (the
  effort enum with producer aliases); plan `steps` states its
  item shape (required role/task, six-role and mode enums,
  closed key set, minItems 1 / maxItems 50 from
  MAX_PLAN_STEPS) and `files_touched` its string items.
  Validation refuses an unknown role key or step field with
  the exact path (`role_models.cod`, `steps[0].bogus`).
  Handler parity: an empty/whitespace model id and a canonical
  duplicate (`agent` beside `hermes`) refuse instead of
  silently keeping/winning, and a finder plan step refuses on
  every surface (it used to run a full code-mode run). Slim
  tools/list 13,676 B, budget 14,000. Release notes and this
  plan current to ADR-193.
- **Wave 109, DONE (ADR-194):** legacy fail-open hunt: locks
  publish atomically with owner tokens (malformed never
  unlocked/stolen, pid reuse stale, EPERM alive, replacement
  locks never deleted or heartbeated), the legacy assignment
  client delegates to the hardened transport and validates
  payloads/combo/knowledge fail-closed, tier class words are
  whole unnegated segments with distinct effort levels, role
  parsing is exact. Release notes and this plan current to
  ADR-193.
  ADR-192.
- **Wave 110, DONE (ADR-195):** subscription-token saving:
  Boss/coder measured byte split in receipts + summaries,
  savings meter (`runs savings --period 7|30|all`, local
  records only, estimate labelled with baseline method),
  deterministic A/B Boss prompt 2,550 B vs direct baseline
  18,498 B on an 8-file fixture, Boss head trimmed to
  2,199 B (budget 2,400), same-model-as-Boss warning in
  doctor + summary. Release notes and this plan current to
  ADR-195.
- **Wave 111, DONE (ADR-196):** agent/CLI ARM arch gap closed:
  Windows ARM64 + Linux aarch64 CLI/agent assets build and
  `--version`-smoke on native ARM runners (`windows-11-arm`,
  `ubuntu-24.04-arm`) in both CI (headless clippy + tests +
  release build per push) and the release pipeline (nine assets +
  SHA256SUMS, release job gated on all four platform/arch builds).
  Local proof: headless crates `cargo check --all-targets` clean
  for `aarch64-unknown-linux-gnu` and `aarch64-pc-windows-msvc`,
  release CLI/agent linked for `aarch64-unknown-linux-musl`
  (ELF aarch64 verified; no qemu/owner ARM hardware, so native CI
  is the run proof, first exercised on push + dry-run dispatch).
  Desktop GUI stays Windows x64; GUI ARM follows GUI timing.
  Release notes and this plan current to ADR-196.
- **Next proof wave (owner 2026-12-21):** external Router server
  live with 4 keyed providers (groq/openrouter/gemini/nararouter),
  completions verified, assignment roles ready; local loopback
  gateways also up. Use it for real eval/dogfood through the
  Router path: B/pass and Boss-vs-coder bytes with the savings
  meter on real runs, model-aware sizing from real tier/latency,
  failure-shape fixtures from real upstream errors (429 cooldown,
  404 model, reasoning-empty). Rotate mixed boss/coder
  combinations (mistral-5-0-nano promo first while it lasts,
  glm-5.3-flash-free, mistral-medium-free, gpt-oss-120b/20b,
  gemini flash-lite), fail over immediately on 429/cap, respect
  byNara free limits (30 RPM / 3M tok/day unless promo raises
  them; observe, do not hammer), log which combination exposed
  which failure. No public exposure, no raw keys in repo/logs.
- **Wave 112, DONE (ADR-197):** tournament candidate/patch key
  closure + computer-use actions/target item schema, last of
  the argument-schema family: ten closed action variants in
  the slim catalog, exact-path -32602 refusals, guard pins to
  producer constants. Slim tools/list 15,509 B, budget 16,000
  (raised, measured). Release notes and this plan current to
  ADR-197.
- **Wave 113, DONE (ADR-198):** null-as-omitted semantics
  explicit and consistent, closing the ADR-197 honest limit:
  top-level null = omitted on every tool (stripped at the
  boundary), nested null refuses with its exact path unless
  schema-nullable (only target domain/field_hint), unknown
  key refuses even carrying null. Slim tools/list 15,542 B,
  budget 16,000. Release notes and this plan current to
  ADR-198.
- **Wave 114, DONE (ADR-199):** real eval/dogfood through the
  local Router (20140): per-model 4xx fallback shapes (model 404,
  413 TPM cap, upstream-relayed 403) walk the chain immediately,
  pre-flight drops unadvertised candidates with a stated event
  when a later candidate is advertised (promo-first role map runs
  on both Routers). Matrix A-D on 2 fixtures: 2/2, 2/2, 1/2, 2/2;
  best B/pass 39,386 (boss gemini-flash-lite, code gpt-oss-120b).
  External nararouter promo not reachable from this host; proven
  as chain head + drop/failover only.
- **Wave 115, DONE (ADR-200):** live computer-use (see scope
  cuts). Slim tools/list 18,091 B, budget 19,000 measured.
- **Wave 116, DONE (ADR-201):** Archify ideas adopted scoped:
  diagram spec export from the workspace manifests + CI drift
  guard; conceptual ecosystem diagram not generated (not in this
  repo's graph), Archify dependency/runtime stays rejected.
- **Wave 117, DONE (ADR-202):** hostile hunt on the rebase
  seam (wave 113 null semantics x wave 115 live tool) and the
  diagram parser: nullable audit per-tool, live nested-null
  parity, blank allowlist refuses before any driver, diagram
  edges are path-only with renamed/table deps read, escaping
  or colliding members fail closed. Rebase of waves 114-116
  onto wave 113 verified; stale rebase notes corrected.
- **Wave 118, DONE (ADR-203):** full eval repeat 3 measured
  70/72, only failure category criterion_unmet=2; fix landed:
  gate exclusions reported to the planner, verification
  summary states excluded tests still FAIL, TASK-stated
  tests-must-pass makes a still-failing excluded test a
  deterministic rejection, and exact-output `label: ` prefixes
  require the separator constructed in non-test code.
  Targeted rerun 4/6, both failures transport, zero
  criterion_unmet. Release notes and this plan current to
  ADR-203.
- **Wave 119, DONE (ADR-204):** hostile hunt on outbound HTTP
  framing (request-head injection via credential/host/path,
  bare IPv6 authority), provider base-URL parsers (desktop
  duplicate delegated to va-core; userinfo/query/CRLF refuse),
  and Router credential producers (whitespace tokens refused
  whole, empty primary no longer masks an alias).
- **Wave 120, DONE (ADR-205):** hostile hunt on environment
  resolution: malformed VIBE_LOCAL_* refuses naming the
  variable on doctor/up/offer surfaces instead of probing or
  spawning against the default; malformed VIBE_ASSEMBLY_DEPTH
  refuses instead of reading as not nested.
- **Wave 121, DONE (ADR-206):** prompt byte diet round 2 from
  captured-prompt decomposition on the five most expensive
  fixtures: exact-base c3/c4 dropped, contract/c1 duplication,
  schema/rule re-shows, full/file hashes, map/inventory labels
  cut; system prompts boss 768/code 1,336 B, expensive-fixture
  eval repeat 3 at 14/15 and 7,325 B/call (-11.8% per call vs
  the before sample).
- **Launch day (owner):** version bump 2.9.0 → 3.0.0, remove
  the DRAFT marker from `.ai/release-notes-v3.0.0.md` (the release
  verify job refuses it), dispatch the Release workflow once as a
  dry run and inspect the
  `release-dry-run` bundle (9 assets + SHA256SUMS), then tag v3.0.0
  (release workflow verify job requires tag == workspace version ==
  notes file), CI + release workflow green, 10 files verified.

## Scope cuts / labels

Platform decisions (owner, 2026-12-21): launch is **Windows GUI +
Windows/Linux agent+CLI**. **macOS: not for now** (no MacBook to
test/sign); label "macOS — coming soon" (builds from source).
**Linux GUI: post-launch**, after the whole app is built and the
visual language handed over with a real visual check; packaging
AppImage + deb + rpm minimum across distros, Flatpak evaluated.
Architectures ARM and x86 both: Windows GUI x64 + ARM64,
agent/CLI Windows x64 + ARM64 and Linux x86_64 + aarch64, Linux
GUI later x86_64 + aarch64. Wave 111 (ADR-196) closed the
agent/CLI arch gap: `release.yml` builds Windows x64 (GUI + CLI +
agent), Windows ARM64 (CLI + agent), Linux x64 and Linux ARM64
(CLI + agent), the ARM builds on native ARM runners with
`--version` smoke, and CI proves the headless crates on ARM per
push. Honest label: no owner ARM hardware test yet; native CI +
the launch dry run are the run proof. GUI arch (Windows ARM64,
Linux x86_64 + aarch64) follows GUI timing and stays open.
- **Sync transport: beta.** Bundle export/import ships; live Grid sync
  labelled beta until phone Vibe Chat proves it end-to-end.
- **Chat mode: beta label** if wave 26 lands without owner visual verdict on
  Windows; agent mode stays the proven surface.
- Computer Use live injection: DONE wave 115 (ADR-200), owner
  priority 2026-12-21, superseding the earlier dry-run-only cut.
  Explicit per-session enable + allowlist, focused-window proof,
  sensitive-target takeover, indicator + stop file, receipted
  before/after. Windows compile-checked, live Windows trial
  pending; Linux X11 Xvfb-trial-verified; macOS/Wayland fail
  closed.

## Risks

1. **Owner visual verdict bottleneck:** desktop work can't be judged on the
   VM (GPUI); chat mode needs Windows checks before launch claims.
2. **Phone dependency:** pillar 3's other half (Vibe Chat) is another repo's
   schedule; bundle-first design keeps 3.0.0 shippable without it.
3. **Upstream latency:** free-model calls 60–180 s; chat mode must stream and
   state waiting honestly, or it feels broken next to datacenter apps.
4. **Scope creep vs 14 days:** three pillars, one must be allowed to ship
   beta. Cut order if time slips: sync transport → chat polish → never the
   agent core or eval gate.
5. **Version claim honesty:** 3.0.0 must not claim Linux/macOS desktop or
   live sync that isn't proven; labels above are the contract.

## Final launch rehearsal (wave 530, ADR-615, 2026-12-29)

Everything short of the owner's bump/tag/release approval is
prepared; nothing below is published, bumped, or tagged.

- Release dry run: `release.yml` is `workflow_dispatch`-rehearsable
  (ADR-174); publishing is gated on a tag ref, the release job
  needs all four platform/arch builds, and a dispatch uploads the
  `release-dry-run` bundle (9 assets + SHA256SUMS) and publishes
  nothing. Locally exercised: asset parity across workflow
  staging/checksum/publish lists, README, and the 3.0.0 draft
  notes; checksum file shape generated and verified with
  `sha256sum -c`; staged Linux binaries answer `--version` with
  the workspace version. The verify job still refuses the 3.0.0
  notes while they carry the DRAFT marker, as designed.
- Asset parity (9 + sums): Windows x64 desktop GUI + CLI + agent;
  Windows ARM64 CLI + agent; Linux x86_64 CLI + agent; Linux
  aarch64 CLI + agent; `vibe-assembly-v3.0.0-SHA256SUMS.txt`.
  ARM64 is CI-built and `--version`-smoked on native ARM runners,
  no owner ARM hardware test yet. GUI ARM64, Linux GUI, and macOS
  are coming soon. Chat and sync are beta. Computer Use live
  input sits behind an explicit per-session enable plus an app
  allowlist, with the Windows live trial pending.
- Numbers, one set across README, release notes, this plan,
  current_state, and eval/README: suite 1843 tests (1841 passing locally,
  2 sandbox UDP failures); matcher tuning precision
  45/145 recall 45/52, held-out precision 24/94 recall 24/28
  (ADR-608); cold-agent prompt bytes small 51,402 / medium
  303,531 / large 451,694 (ADR-609); token A/B losing small
  (108,730 B vs 46,495 B, 23 of 23) and medium single-crate
  (86,715 B vs 85,594 B, 3 of 6), winning large (101,505 B vs
  553,910 B) (ADR-610); sync bundle plaintext,
  `encryption: "none"`, no transport (ADR-611); agent quickstart
  first, naming only shipped v2.9.0 assets as shipped (ADR-612).
- Demo: `docs/launch-demo.md`, exact commands with expected
  output, offline path guaranteed, Router path optional and
  labelled; run verbatim in the rehearsal.

### Owner-only gates (waiting on owner, none done)

1. Visual handover + Windows visual verdict (desktop GUI and
   Chat mode beta label depend on it).
2. Windows computer-use live trial on a real Windows host.
3. Installer build approval (no installer files exist; none
   were created in the rehearsal).
4. Bump to 3.0.0 + remove the DRAFT marker + tag v3.0.0 +
   release approval (3.0.0 is locked for 1 Jan 2027, not
   approved to publish).
5. External-user proof (rehearsals so far are internal only).
6. Freestyle key rotation confirmation: not mentioned in this
   repo's launch docs (searched README, plan, release notes,
   current_state, eval/README); if it is still open it lives
   outside this repo and remains the owner's to confirm.
