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
  is written. The bundle is plaintext and unauthenticated (ADR-611):
  checksums are unkeyed and detect corruption, not an editor who reseals
  them; every report states `encryption: "none"` with the exact plaintext
  warning, secret-shaped embedded contents are omitted and stated,
  secret-shaped chats/runs are named in `secret_shaped_warnings`, and the
  bundle/imported files land owner-only on Unix. Live transport (Vibe
  Grid) and the phone counterpart (Vibe Chat) are pending — the bundle format is the contract both sides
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
- **Chat streaming (ADR-116)** — desktop and CLI chat stream SSE deltas
  where the provider supports them (hand-rolled decoders, zero new
  dependencies; reduced-motion gets a static receiving note). Providers
  that cannot stream are a stated synchronous fallback in the reply
  caption — never drip-fed — and a stream dying after partial deltas is
  never retried.
- **Stagnation breakers (ADR-117, ADR-124, ADR-125, ADR-126)** — an
  identical verification failure, an identical write/patch shape, or a
  planning-scope abort no longer loops: bounded recovery rounds
  (strategy change with the exact span and the previous shape forbidden,
  one debug-model escalation, a bounded Boss replan), then a structured
  abort with a diagnosis. Completion review also checks concrete task
  literals deterministically — an accepting review cannot override a
  demanded literal that is absent from the source.
- **Gate baseline (ADR-118)** — a fresh run captures pre-existing
  check/test failures once, states them with their capture cost, and
  excludes exactly those from gate verdicts; any new failure still
  fails. Declared `known_failing_tests` still wins;
  `limits.baseline: "off"` opts out.
- **Parallel independent steps (ADR-119)** — Boss-marked steps run
  concurrently only when the graph verifies disjoint target files
  (ambiguous edges stay serial, with the reason stated); patches are
  conflict-checked and queued serially, the gate runs once after the
  batch, and partial failure keeps the successful patches.
- **MCP surface completed (ADR-120)** — 25 tools then (26 now, with
  `vibe_assembly_tool_detail` from ADR-166): chat list/show/ask,
  sync export/inspect/import (import requires explicit `confirm: true`
  before the bundle is read), and graph health (import cycles +
  dead-code candidates, labelled candidates, never claimed dead) join
  the agent run/plan/doctor tools, all under the same fail-closed and
  secret-denylist rules.
- **Rename and stale-reference recovery (ADR-122)** — a graph-justified
  rename earns the pre-filled atomic suggestion even inside the tier
  cap, and debug slices widen to files still carrying the old symbol or
  named by the verification output, within atomic caps and stated.
- **Router assignment preview (ADR-123)** — with no role map, dry-run
  preview resolves unmapped roles from the live Router assignment
  instead of reporting empty models; stated Router tier/quality/latency
  fields are consumed when published.
- **Declared scope and slice coverage (ADR-127, ADR-128)** — a sliced
  plan's deferred remainder survives the first patch until the gate
  judges it (the parallel-fixture stagnation root cause), and a coder
  abort proving the slice omitted needed blocks converts to a bounded
  Boss replan with the named identifiers riding relevance ranking,
  instead of resume replanning the identical slice into the identical
  abort.
- **Flag tasks, atomic coverage, bounded baseline (ADR-129)** — a task
  asking for a `--flag` on a command it names in prose now tiers that
  command's definition, variant, and dispatch blocks into the slice
  deterministically (the `runs --limit` dogfood shape); atomic steps
  show import/definition/call-site blocks for the atomic symbol;
  illustrative example literals in a task no longer count as required
  workspace literals in completion review; and gate-baseline capture
  is bounded by the run deadline with a checkpoint first — sandbox
  timeouts kill the whole process group, so a grandchild holding the
  output pipes cannot unbound execution.
- **Edit-time compile check (ADR-130)** — a patch that breaks
  compilation is rejected and rolled back immediately with the pinned
  compiler evidence, instead of cascading into later steps; deferred
  for multi-file intermediate states, armed only on a passing gate
  baseline.
- **Edit-format registry (ADR-131)** — weak coders are offered
  whole-file rewrites first-pass for in-cap target files (their
  measured well-formedness is far higher whole-file than block/diff);
  every eval run now reports edit well-formedness (patch attempts
  landed, envelope repairs/extractions).
- **Observation masking (ADR-132)** — old session observations render
  as one-line placeholders instead of verbatim stale output; no LLM
  summarisation anywhere in the loop. Repro-test-first was evaluated
  and deferred: local failures are transport/gate-shape, not
  candidate-selection.
- **Gate errors as fixes (ADR-133)** — every pinned diagnostic carries
  a deterministic `fix:` remediation line for its error shape; patch
  errors state the corrective action.
- **Completion and gate honesty (ADR-134, ADR-135, ADR-142)** — an
  applied-flag completion criterion, consecutive gate-failure
  escalation with a repair-round cap, and an anti-test-weakening gate
  whose evidence is bound to the exact tree it certified.
- **Slice discipline (ADR-136, ADR-137, ADR-139, ADR-147)** — a slice
  file allowlist with capped summary return and glob-scoped rules,
  recency re-injection on repair rounds, per-slice checkpoints that
  restore files and transcript together, and a recipe-style slice spec:
  the Boss declares one success check (`spec.success`) and a retry
  policy, the harness stamps the wire/termination contract refs.
- **Context and termination contracts (ADR-138, ADR-140, ADR-141)** — a
  hard per-call context-budget assertion with served-window
  verification, empty/reasoning-only replies treated as protocol
  errors with bounded re-prompts (never as results), and a per-model
  wire/sampling registry verified by a shape-checking pre-run probe.
- **Receipts and eval breadth (ADR-143, ADR-144)** — a structured
  per-slice receipt, unknown cost reported as unknown (never $0),
  quota signals surfaced, and eight failure-shape eval fixtures
  (16 → 24, old fixtures byte-identical).
- **Edit formats, finder, ranking, compression (ADR-145, ADR-146,
  ADR-148, ADR-149, ADR-150)** — hashline edits opt-in via the
  measured registry (not defaulted), a bounded search-only finder role
  returning verified locations only, a run meter for Boss/escalation
  decisions, personalized-PageRank repomap ranking measured before
  shipping, and deterministic reversible tool-output compression.
- **Transport and first run (ADR-151, ADR-152)** — a fair-share retry
  budget so one hung fallback cannot starve the chain, `next_action`
  on every surface, and a fresh-checkout rehearsal with no guesses and
  no dead ends (per-platform install, exact next commands, honest
  doctor/up).
- **Envelope denials teach the correction (ADR-153, ADR-155)** — the
  Boss schema defaults every optional declaration to null (including
  the legacy `verify`, deprecated in presentation; `spec.success` is
  the only success-check field), every denial shows the exact
  corrected reply derived from the model's own envelope (a
  spec/verify disagreement drops `verify` and keeps `spec.success`),
  and denial is per distinct field. Shown, never executed: the model
  must re-emit it.
- **Gate package scope (ADR-154)** — cold baseline/gate skips untouched
  heavy workspace members (workspace `default-members` plus operator
  `gate_exclude_packages`); touching an excluded member, any manifest,
  or build config expands the terminal gate to the full workspace, and
  a scoped pass cannot certify an excluded touch.
- **Lexical error recall (ADR-156)** — a Debug round whose normalized
  error core matches a prior run in the same workspace carries a
  bounded, secret-redacted prior-fix hint (files patched before
  verification passed, run/date/source provenance); exact lexical
  match only, no embeddings, empty when nothing matches.
- **Deterministic failure taxonomy (ADR-157)** — every failed run and
  eval attempt carries one coarse category (`transport`, `envelope`,
  `protocol`, `stagnation_identical`, `gate_pressure`, `gate_failure`,
  `scope`, `slice_coverage`, `budget`, `review_reject`,
  `criterion_unmet`, `cancelled`, `unclassified`) derived from typed
  state only, never error text or a model guess; eval reports a
  failed-only category histogram and `agent runs --failure-category`
  (CLI and MCP) filters past runs by class.
- **Identical-failure baseline exclusion + eval checkpoints (ADR-158)** —
  full repeat-3 eval over all 24 fixtures: 71/72 pass, 37,330 prompt
  bytes per pass; the one failure exposed name-only gate-baseline
  exclusion certifying a still-failing target test Done, so exclusion
  now requires the identical captured failure fingerprint. Eval
  `--out` checkpoints the partial report after every attempt, and plan
  results (CLI and MCP) carry a derived `next_action`.
- **Prompt-byte diet (ADR-159)** — Boss planning rules were 71% of
  every Boss prompt and sat behind volatile evidence where prefix
  caching cannot hit; the stable head (TASK + schema + compressed
  rules) now leads at 2,778 B vs 4,240 B deterministic, conditional
  rules ride only with their section, and doctor carries a derived
  `next_action`. Expensive-fixture A/B repeat 3: 69,814 vs 70,903
  prompt bytes per pass (14/15 vs 15/15; sample noise stated).
- **Exact-output format criterion (ADR-160)** — a `prints exactly:`
  block whose decimals carry trailing zeros (`travel: 30.00`) now
  requires fixed-precision/zero-pad formatting machinery in source;
  absent deterministically rejects completion with the fix named,
  instead of the review accepting `30.0` it never saw printed.
  Empty `runs` lists carry a derived `next_action`.
- **Deterministic rejection feedback (ADR-161)** — deterministic
  missing items (task literals, unapplied flags, exact-output
  format) now reach the coder verbatim, bounded, with the exact
  suspect line and a worked fix shape, instead of only the Boss
  planner whose replan consumed them; wave 75's coder was
  rejected three times on a criterion it never saw.
- **Unpadded integer part (ADR-162)** — when the TASK's exact-output
  examples show a plain integer part (`30.00`), zero-padding the
  whole part (`{:02}` on dollars, printing `00.05` for 0.05)
  deterministically rejects completion with the exact line and the
  drop-the-pad fix shape; a demanded leading-zero integer (`05.00`)
  disables the check, and times/dates/fraction pads never count.
  `init` errors carry a `next_action`.
- **Stranger first run (ADR-163)** — `init .` initialises the
  current directory in place (existing files untouched, refuses if
  `.ai/` already exists), the human `doctor` gains `--json` with
  `next_action`, and workspace-bound agent commands outside a
  workspace refuse with the exact `init .` fix instead of silently
  creating `.ai/` wherever the caller stood.
- **Unasked symbol removal (ADR-164)** — deleting a pre-existing
  `pub fn` the task never asked to remove deterministically rejects
  by name (per write and at Done), even when the asked-for function
  is added in the same write; renaming/moving is licensed by the
  task naming the old symbol.
- **MCP workspace parity (ADR-165)** — workspace-bound MCP tools
  launched outside a workspace refuse with `next_action:
  init_workspace` and the exact `init .` fix, creating nothing
  (no silent `./.ai/`); discovery tools (judge, models, recommend,
  doctor, roles get/validate) work anywhere, and the server picks
  up a workspace initialised while it runs, no restart.
- **Progressive disclosure (ADR-166)** — MCP `tools/list` is a slim
  catalog (name, one-line summary, schema shape; 29,276 B -> 9,309 B)
  and `vibe_assembly_tool_detail` serves full tool descriptions
  verbatim on demand, fail-closed on unknown names.
- **First-attempt fair share (ADR-167)** — a model call with untried
  fallbacks behind it, the first attempt included, is capped at its
  fair share of the per-step transport budget (45 s at defaults with
  4 candidates) and charged only on failure, so one hung primary
  cannot burn the whole budget before the fallback chain runs; a
  single-candidate first attempt keeps its full call timeout.
- **Gate toolchain resolution (ADR-168)** — gate children run with a
  deterministic child PATH (inherited entries verbatim, existing
  `$CARGO_HOME/bin` and `$HOME/.cargo/bin` appended), so an MCP host,
  systemd unit, or cron job with a minimal PATH cannot strand
  `cargo test`; `doctor` gains a `gate_toolchain` check stating the
  exact resolved path or the launching-process fix, and a gate tool
  that cannot resolve is did-not-run: it never becomes a baseline
  exclusion and never passes by signature identity.
- **Gate did-not-run shapes (ADR-169)** — permission denied, exec
  format error, missing script interpreter, dynamic-loader failure,
  absent rustup/go toolchain, sandbox spawn failure, and an
  unwritable cargo build directory now classify as did-not-run like
  command-not-found (ADR-168): no baseline signature, no exclusion,
  never a pass by identity, remediation naming the fix outside the
  workspace; doctor distinguishes a non-executable namesake (the
  permission fix) from a missing tool.
- **Upstream preflight/resume detail (ADR-170)** — a run that dies
  because the Router/gateway is unavailable no longer reads as a bare
  abort: its next-action detail names the exact sequence
  (`doctor --json` preflight until the Router check passes, then the
  exact resume command, with patched work staying patched; or verify
  patched work before any fresh run when no checkpoint loads).
- **Doctor gate-tool version probe (ADR-171)** — pre-flight no
  longer stops at resolving the canonical gate's tools on the gate
  PATH: it runs each one's version command in the gate child's
  environment (workspace cwd, scrubbed env, 10 s bound), so a
  broken rustup shim, a loader-broken install, or a dead
  interpreter fails `doctor` with the exact remediation instead
  of killing the first gate command mid-run. The probe never
  installs anything (`RUSTUP_AUTO_INSTALL=0` for the probe only).
- **Bare decimal pair + single-item envelopes (ADR-172)** — a bare
  `{}.{} ` print fed by `cents / 100` + `cents % 100` no longer hides
  behind correct fixed-precision formatting elsewhere in the
  workspace: it is the deterministic missing item, named by exact
  file:line with the fix shape. Model envelopes carrying one item
  without its array brackets (`"patches":{…}`, `"files":"src/a.rs"`)
  are repaired by wrapping; strict key decoding still applies.
- **Plain float + precomputed pair (ADR-173)** — a plain float
  print (`{}` on `cents as f64 / 100.0`, a precomputed dollars
  variable, Python `f"{c / 100}"`) and a bare decimal pair fed by
  precomputed whole/fraction variables no longer hide behind
  correct fixed-precision formatting elsewhere: each is the
  deterministic missing item, named by exact file:line with the
  fix shape. Formatted-string variables and integer whole-part
  helpers never match.
- **Launch rehearsal (ADR-174)** — the release workflow can be
  rehearsed before tagging: a manual dispatch runs verify (against
  the workspace version as the would-be tag), both platform builds,
  staging, and checksums, uploads a `release-dry-run` bundle, and
  publishes nothing (publishing is gated on a tag ref); a re-run over
  a partial publish uploads over the existing release instead of
  stranding assets behind an "already exists" failure; only the
  release job holds write permission. A parity test pins the five
  asset names across the workflow, README, and these notes, and the
  README doctor list now names the `gate_scope`/`gate_toolchain`
  checks doctor actually runs.
- **Refused local endpoint waits (ADR-175):** when a local gateway
  dies mid-run and refuses connects, the run no longer aborts in
  milliseconds with its transport budget unspent: each candidate waits
  one fair share of the remaining per-step budget for the endpoint to
  accept connections again (bare TCP probes, stated by
  `connection_refused_wait` events), then retries the completion. A
  gateway still refusing after the wait ends `upstream_unavailable`
  with the wait stated and the doctor-preflight/resume next action.
  Remote endpoints, timeouts, resets and 5xx never wait.
- **Repeated rejection escalates (ADR-176):** when the same
  deterministic completion-review item (exact-output format, task
  literal, parsed-but-unread flag) rejects the work a second time,
  the next round is deliberately not a repeat of the last: the coder
  role advances to the next model in its fallback chain, the Boss
  replans exactly one step on the file the item names, and the coder
  prompt states the streak and orders the first patch onto the named
  line itself. The escalated model gets one extra rejection round;
  a pinned model gets none. First rejections are unchanged.
- **Refused rewrite re-prompts (ADR-177):** a whole-file rewrite
  that was not offered (or is over the cap, empty, or names an
  unreadable file) no longer aborts the whole run at step 1 with
  zero patches: nothing from the reply is applied, the coder gets
  one corrective re-prompt naming the bound and the block-patch
  fix, and only a repeat aborts. The rewrite itself still never
  lands unoffered. A malformed HTTP response from the endpoint now
  walks the fallback chain instead of ending the run unclassified
  on the first candidate.
- **Eval shows deterministic rejections (ADR-178):** every eval
  attempt now reports Boss plans, completion reviews/rejections,
  and deterministic-rejection counts (reviews, items, repeats,
  ADR-176 escalations, repeats without a fallback candidate),
  with totals and an always-printed summary line, zeros included.
  Wave 91 could not show whether an escalation happened live;
  now a zero is a measurement, not an absence. No harness
  behaviour change.
- **First-touch surfaces fail closed (ADR-179):** a hostile pass
  over the stranger/agent entry points found silent-success bugs,
  now fixed: caller run ids are validated as file stems (a
  `../` id can no longer write run files outside `.ai/agent_runs/`),
  `--root` naming a file or missing directory refuses instead of
  silently using the current workspace, `run --stream-jsonl` with
  `--live`/`--offline-mock` actually executes and reports the real
  outcome (plan previews state they executed nothing), unknown
  `--profile` values and unknown/mistyped MCP arguments refuse
  instead of being ignored, `--json` refusals outside a workspace
  are JSON with `next_action: init_workspace`, and a bogus
  `init --template` writes nothing.
- **Malformed hashline anchor re-prompts (ADR-180):** a hashline
  start/end anchor that is not `line#4-hex-hash` no longer aborts
  the whole run at parse time: nothing from the reply is applied,
  the coder gets one corrective re-prompt naming the anchor and
  the sanctioned shape, and only a repeat aborts. A malformed
  anchor is still never guessed into a line, and stale anchors
  keep the nearest-current-anchors write-failure round.
- **Stranger rehearsal + Router proof readiness (ADR-181):**
  the README first run now puts the built CLIs on PATH before
  any bare command (verbatim, it died at `command not found`
  after `cd`), desktop and live-prompt steps are labelled
  Windows/Router-only, and the exact Router proof sequence is
  documented. `up --json` claims `live_ready` only when
  assignment answers with a usable role map (any TCP listener
  used to pass), doctor gains a `router_assignment` check that
  warns when a `ready` role has never been observed completing,
  `doctor --probe` probes assignment-resolved models when no
  role map exists (it used to prove nothing in a fresh
  workspace), and an upstream-relayed 403 quotes the Router's
  reason instead of prescribing a token.
- **Hostile hunt round 2 (ADR-182):** sync bundles whose
  manifest paths collide (`a` beside `a/b`, case-only
  duplicates), exceed the export caps, or overflow the byte
  total now reject whole before any write instead of failing
  mid-import; chat/run/plan files naming a different id than
  their file name fail closed instead of loading as that
  other conversation/run/plan; empty or tampered session
  checkpoints are corrupt, not resumable, and checkpoint
  integrity is verified on load; think-only chat replies
  error instead of persisting as empty answers, and chat
  surfaces state only the persistence that actually happened;
  role-map shapes that applied silently (duplicate role
  spellings, `external` as a fallback, v2 keys in a v1 file,
  padded known-failing names) refuse or normalize. The
  release workflow refuses DRAFT-marked notes, compares each
  staged binary's `--version` to the workspace version, and
  a re-publish over an existing release ends published.
- **Malformed patch shapes re-prompt (ADR-183):** a block patch
  naming an unknown block hash (with no anchor) or a file that
  cannot be read no longer aborts the whole run at parse time:
  nothing from the reply is applied, the coder gets one
  corrective re-prompt naming the hash/file and the fix, and
  only a repeat aborts. An unknown hash is still never guessed
  into a block, and an anchored patch still resolves by anchor.
- **Hostile hunt round 3 (ADR-184):** eval fixtures with
  typo'd fields or out-of-range timeouts refuse instead of
  loading with silent defaults, seed copies are bounded and
  symlink-free, and a check command that spews output or
  leaves a grandchild holding its pipes fails closed instead
  of hanging or growing memory. Tournament candidates are
  validated and precomputed before any write: traversal,
  secret, binary, duplicate-id, and empty candidates
  disqualify, same-file patches judge cumulatively, and the
  winner lands exactly the bytes verification judged. A
  panicking parallel coder group fails that group, not the
  run. The repository map never follows symlinks (a link
  cycle or a link out of the workspace cannot explode or
  escape it) and caps depth and file/total bytes with every
  skip stated. Doctor/up HTTP is bounded end to end: total
  exchange deadlines against slow-drip endpoints, a 16 MiB
  response cap, strict chunked/content-length framing,
  duplicate assignment roles refused, and proxy credentials
  redacted from diagnostics.
- **Launch-readiness sweep (ADR-185):** the README demo sequence
  rehearsed verbatim in a fresh workspace (init, status, models,
  doctor, profile, offline-mock run, chat list, sync
  export/inspect, computer-use policy — all exit 0 with no Router),
  beta/coming-soon labels audited against the scope freeze, and
  the last unhunted surfaces hardened: desktop CLI parsing
  (invalid `--mode`/`--lang` refuse instead of silently
  defaulting, duplicate/conflicting surface flags refuse,
  `--option=value` and `--` forms, non-UTF-8 root paths launch
  instead of panicking), computer-use dry-run (unknown plan,
  policy, target, and action fields refuse; empty batches deny;
  an over-budget wait is gated before execution and fails the
  exit code; typed text and key sequences are redacted in the
  audit log; case-variant app modes resolve most-restrictive;
  passcode/banking-app/checkout-domain targets require takeover
  while "Pinterest"/"shipping" no longer false-positive), and
  local-node discovery (the local token is never sent to an
  unauthenticated LAN announcement, enrichment probing is
  budget-bounded as a whole, IPv6 endpoints bracket correctly,
  chunked model catalogues decode, truncated bodies refuse).
- **Launch checklist audit, second pass (ADR-186):** the README
  now names all 26 MCP tools (10 were missing from the list) and
  every doctor check by its exact name, and the planner-role
  table gains Finder. A guard test derives the tool and check
  names from the code, so either list drifting again fails CI
  instead of reaching a stranger. No behaviour change.
- **Measurement refresh + last-surface hunt (ADR-187):** under
  current upstream reality the doctor probe answers 4/7
  assignment roles and a two-fixture live eval died twice on
  Boss transport (read timeout ~182 s, no completion bytes) —
  reported as transport, with no pass-rate claim on n=2; the
  offline scripted runner passes 1/1. Hardening: atomic writes
  preserve permission bits (a patched executable keeps +x, a
  private file stays private, new state files land owner-only),
  template apply and template reset preflight whole and refuse
  traversal, symlinks, and clobbering existing app files, init
  fails named instead of reporting success with unwritten
  seeds, the snapshot store loads bounded and validated
  (unreadable stores are never diffed from or overwritten),
  slice-checkpoint restore preflights before writing, finder
  replies cannot forge Boss-prompt lines with control
  characters and its sweep storage is bounded, and plan/session
  cost totals saturate instead of overflow-panicking.
- **Ticket-contract parser + overlay + recipe/rule hunt
  (ADR-188):** the state files a stranger repo hands the harness
  fail closed instead of misreading. In `active_task.md`, prose
  before a field no longer hides the section, ticket `T-1` never
  reads the `T-10` section, a missing ticket section or Meta
  status, an unknown queue status, and duplicate step numbers
  are named contract violations, negated or merely expected
  relay evidence ("did not pass", "expected exit 0") never
  verifies a step, an appendix after relay_notes cannot forge
  evidence, and resume uses the ticket's real step numbers.
  Harness overlays: a task id cannot escape the workspace
  (`--task ../escape` exits 1 naming the rule), symlinked or
  unreadable overlays refuse instead of silently reporting the
  pristine base, and overlays are size-capped and saved
  atomically. Recipes and rules authored on Windows (CRLF, BOM)
  parse with exact bodies; discovery reads bounded regular
  files only, refuses symlinks and control-character forgeries,
  malformed globs name the fix instead of silently never
  matching, and repeated `**` globs match in bounded time
  instead of hanging slice rendering.
- **Semantics guard (ADR-189):** the values an agent switches on
  are derived from the code that produces them, not paraphrased.
  The README carries a `next_action` vocabulary table for every
  surface (run, doctor, up, runs list, plan, init) and a guard
  test asserts exact agreement with the producer functions and
  the MCP tool descriptions in both directions; the doctor tool
  names all 11 checks by exact name, the `[workspace]` summary
  marker matches the workspace guard that enforces it, and
  `init --json` joins the structured flow with a `next_action`
  naming the exact doctor command.
- **Model-identity + gate-spill + terminal hunt (ADR-190):**
  model names a Router or a stranger repo hands the harness no
  longer misclaim capability. `gpt-5-mini` scores as the mini
  model it is, not the `gpt-5` flagship; glued or fragment names
  (`notgpt-5`, `claude-sonnetish`) claim no curated benchmark;
  `product`, `maximum`, and `model-r10` earn no tag boosts;
  a `model-0.5m` parameter count claims no context window; and
  blank or duplicate catalogue ids never fill a role. The
  offline knowledge table is validated on load: an unknown
  mode or class, an alias claimed by two entries, or a
  symlinked table refuses with the fix named, and the seeded
  table no longer classifies claude-opus as a coder or
  gemini-2.5-pro as fast. Gate-output recovery files are never
  written through a symlink or over another output's spill,
  ordinary `errors found:` lines survive compression, and
  queue/TUI text from a stranger repo or Router is stripped of
  terminal-escape and bidi forgeries (NO_COLOR and TERM=dumb
  honored).
- **Argument ranges/defaults semantics guard (ADR-191):** every
  MCP argument states its range and default machine-readably in
  the slim `tools/list` schema (`minimum`/`maximum`/`default`
  kept, prose still on demand via `tool_detail`), and a guard
  derives each value from the code that enforces or defaults it
  and checks schema, prose, and README agree. `max_steps`,
  `run_timeout_ms`, and `max_cost_micros` now state their ranges;
  `propose_probe_compose` no longer claims a language-lens
  default or probing rounds it never had; `session_dag` requires
  its `action` instead of silently defaulting to status;
  `max_steps` above u32::MAX no longer truncates to a valid 1;
  `top_n` is bounded 1..=500 and a zero repomap budget refuses,
  each with the range named instead of a silent empty result.
- **Nested roles/limits schema + checked conversions
  (ADR-192):** the role map's inner arguments state their ranges
  machine-readably in the slim `tools/list` (limits bounds, role
  `max_tokens`/`call_timeout_ms`, effort values including the
  accepted aliases, fallback and gate-exclusion caps, closed key
  sets), and a nested mistake refuses with its exact path
  (`limits.max_steps`, `roles.code.max_tokens`) instead of a
  guess inside the parent object. Omitted effort resetting to
  `auto` and a given `tools` object replacing the scope whole
  are now stated where the call is formed. A crafted lock pid,
  sync-bundle count, SCIP field/length, or WinHTTP status can no
  longer wrap into a plausible small value.
- **Free-form argument schema (ADR-193):** `role_models` and
  `role_effort` (on `run_task` and the plan tool) and the role
  map itself now state their exact role keys and value shapes
  in the slim `tools/list`, and plan `steps` states its item
  shape (required `role`/`task`, the six step roles, the four
  modes, 1..=50 steps, no other keys). A typo'd role key
  (`role_models.cod`) or step field (`steps[0].bogus`) refuses
  with its exact path instead of being silently dropped while
  the run proceeds on the mapped model. An empty model id and
  a role written twice under two spellings refuse, a `finder`
  plan step refuses (it is a role-map role, not a step), and
  the hidden semantics are stated where the call is formed: a
  `role_models` override without `role_effort` resets that
  role's effort to `auto` for the run, and an effort-only
  override keeps the mapped model.
- **Legacy fail-open hunt (ADR-194):** the older paths behind
  the hardened ones no longer fail open. A malformed or
  symlinked lock file is named as malformed (never reported
  unlocked, never stolen), locks publish atomically with an
  owner token so a finishing run cannot delete or heartbeat a
  replacement holder's lock, and a reused pid reads stale. The
  legacy assignment view uses the same bounded, strict-framing
  transport as the main Router client and refuses duplicate
  modes, blank model ids, and invalid combo/knowledge files
  by name instead of applying them partially. Strength tiers
  no longer read `elite` as fast or `non-flagship` as flagship.
- **Subscription-token saving (ADR-195):** the Boss seat
  plans and reviews; cheap/free Router coders do the bulk
  coding. Receipts and run summaries split measured
  prompt/completion bytes into Boss vs coder seats, and
  `runs savings --period 7|30|all` aggregates local records
  into a meter whose saved figure is labelled an estimate
  with its baseline method named (never measured usage;
  unknown-usage runs are excluded and counted). A coder seat
  running the exact Boss model warns in doctor and the
  summary. Measured token A/B (ADR-610, surface-measured over
  36 real tasks, completion outcomes not measured): Assembly
  loses on all 23 small fixture tasks (Boss prompt 108,730 B
  vs direct 46,495 B in aggregate) and roughly breaks even on
  single-crate tasks on this repo (86,715 B vs 85,594 B, losing
  3 of 6); it wins on the 54-file seed (14,166 B vs 35,219 B)
  and whole-repo tasks with large needed files (101,505 B vs
  553,910 B). Repo rows are the 2026-12-29 measurement and move
  with the repo; rerun `python3 eval/token_ab.py`.
- **ARM64 CLI + agent (ADR-196):** the CLI and agent binary now ship
  for Windows ARM64 and Linux aarch64 beside the x64 builds, built
  and `--version`-smoked on native ARM runners in CI and in the
  release pipeline (nine assets + SHA256SUMS). The desktop GUI stays
  Windows x64 for now; its ARM64 build follows the GUI's own timing.
- **Argument schema closure complete (ADR-197):** tournament
  candidate/patch objects close their key sets and the
  computer-use dry-run states its full item schema (ten action
  variants, target fields) in the slim MCP catalog; a typo'd
  key refuses with its exact path instead of being silently
  dropped. No catalog object argument is free-form anymore.
- **Null semantics explicit (ADR-198):** a top-level MCP
  argument given as `null` counts as omitted on every tool; a
  nested `null` refuses with its exact path unless the schema
  states `nullable` (only the computer-use target's
  `domain`/`field_hint`), and an unknown argument refuses even
  when its value is `null`.
- **Per-model failure-shape fallback (ADR-199):** a model-not-found
  404, a 413 size/tokens-per-minute cap, or a 403 relayed from one
  upstream provider now walks the role's fallback chain immediately
  (Router auth failures still never fall back), and pre-flight drops
  a candidate the connected Router does not advertise, stated as an
  event, when a later candidate is advertised, so one role map can
  prioritise a model that exists on one Router and not another.
  Measured on the local Router over two fixtures, four mixed
  boss/coder combinations passed 7/8 attempts; best measured
  39,386 prompt bytes per pass (small-n window measurement).
- **Live computer-use (ADR-200):** real screenshot/click/type/
  keypress/scroll/move behind an explicit per-session enable and
  app allowlist (CLI `computer-use live --enable-live --allow-app`,
  MCP `vibe_assembly_computer_use_live`), focused-window proof,
  password/payment takeover with zero execution, visible live
  indicator, emergency stop file, and before/after screenshot
  receipts in the audit log. Windows `SendInput`/GDI driver
  compile-checked (live Windows trial pending); Linux X11/XTEST
  driver trial-verified on a harmless Xvfb target.
- **Architecture diagram spec (ADR-201):**
  `vibe-assembly graph export-diagram` generates
  `docs/architecture.candidate.json` from the workspace manifests;
  a drift guard fails CI when the committed spec and the code
  disagree.
- **Hostile-hunt hardening (ADR-202):** blank live-computer-use
  allowlist entries refuse before any driver is constructed,
  the live MCP tool obeys the same null-argument rules as
  dry-run, and the architecture diagram export only draws
  path dependencies (renamed and table-form included) and
  fails closed on escaping, repeated, or colliding workspace
  members instead of publishing a false diagram.
- **Completion honesty (ADR-203):** a gate pass by baseline
  exclusion no longer reads as tests passing to the completion
  reviewer; still-failing excluded tests are named, and when
  the task states its tests must pass they deterministically
  block completion. Exact-output lines demanding `label: `
  prefixes require the separator built in non-test code.
- **Hostile-hunt hardening (ADR-204):** outbound HTTP request
  heads validate every interpolated component before any socket
  opens, so a credential, host, or path carrying CRLF refuses
  instead of injecting header lines; custom-provider base URLs
  refuse userinfo/query/fragment shapes on every surface (one
  parser), and whitespace-bearing Router tokens are refused
  whole instead of being sent mangled.
- **Hostile-hunt hardening (ADR-205):** malformed
  `VIBE_LOCAL_HOST`/`VIBE_LOCAL_PORT`/`VIBE_LOCAL_DISCOVERY_PORT`
  values refuse naming the variable instead of silently probing
  the default local endpoint, and a malformed
  `VIBE_ASSEMBLY_DEPTH` refuses instead of reading as not nested.
- **Prompt byte diet round 2 (ADR-206):** repetition cut from
  measured prompt decomposition, semantics kept: restated
  harness surfaces, contract/role-line duplication, schema
  shapes re-shown in rules, never-returned full/file hashes,
  and per-line map/inventory labels are gone. System prompts
  measured boss 768, code 1,336, debug 1,594 B; the five most
  expensive eval fixtures repeat 3 at 14/15, 42,381 B/pass,
  7,325 B/call.
- **Eval baseline** — repeat-3 live baseline, wave 37: 46/48 fixtures
  pass (95.8%) at 30,831 prompt bytes per pass; wave-41 launch audit
  re-ran repeat 3: again **46/48 (96%)**, 34,421 prompt bytes per pass
  (243 calls; both failures the parallel fixture stagnating on an
  identical assertion, stopped with a diagnosis). Wave 43 repeat 3:
  43/48 (90%), 36,415 B/pass — four step-1 transport exhaustions
  upstream plus one import-line coverage abort, since fixed. Wave 44:
  the two fixed fixtures repeat 3 at **3/3 each** (graph-signature
  21,080 B/attempt, was 0/3 complete at 76,928) and a full repeat 1
  at **16/16, 31,255 B/pass**, and the wave-44 repeat-3 confirmation
  at **47/48 (98%), 32,197 B/pass** (234 calls; sole failure a debug
  abort misreading the fixture's word-boundary grep — the rename
  itself was complete). Earlier baselines (41/45 at 29,085
  B/pass, 15 fixtures; v2.9.0-era 10/12 at 31,454 B/pass) used
  different fixture sets/pairs — new baselines, not harness-only
  claims. Waves 45–48 each held target fixtures 9/9 at repeat 3;
  full repeat-1 ranged 15/16–16/16. Waves 65–70 target fixtures
  (add-greet-feature, fix-off-by-one, refactor-rename-calc) at
  repeat 3 ranged 6/9–9/9 as envelope/gate losses were closed;
  wave 70: 9/9 at 25,754 B/pass. Small-n variance applies
  throughout.
  Wave 73 full repeat 3 over all 24 fixtures: **71/72**,
  37,330 B/pass (ADR-158). Wave 92 full repeat 3 over the same
  24 fixtures: **59/72 (81.9%)**, 52,284 B/pass, 418 calls —
  the drop is upstream transport health between the two runs,
  not a harness regression claim either way;
  failures transport 8, unclassified 4 (three unoffered-rewrite
  step-1 aborts and one malformed HTTP response, both fixed in
  ADR-177), criterion_unmet 1. Gateway health dominates the
  transport count; not comparable to the 16-fixture baselines
  above. That wave-92 run is the latest full-suite (24-fixture)
  repeat-3 measurement; the ADR-177/180/183 re-prompt fixes after
  it are proven by tests and target-fixture repeat-3 runs, not by
  a new full-suite number, and none is claimed here.

## Launch proof (measured, losing cases stated)

- **Orient matcher (ADR-608):** on a committed 72-task real-repo
  corpus (44 tuning, 28 held out, frozen before tuning), 4000-byte
  step 0: tuning precision 45/145 with recall 45/52, held-out
  precision 24/94 with recall 24/28; the fixture corpus is
  unchanged at precision 23/26 with recall 23/26. Local snapshots,
  not a public benchmark; precision is file-level at step 0 only.
- **Cold-agent cost (ADR-609):** following the shipped guidance
  exactly (`eval/cold_agent.py`): small fixture seeds 51,402
  prompt bytes over 24 tasks (24/24 reached, 0 forced guesses),
  medium 303,531 over 34 tasks (31/34, 3 forced guesses), large
  451,694 over 38 tasks (32/38, 7 forced guesses).
- **Token A/B (ADR-610):** stated in full above with its losing
  cases: Assembly loses all 23 small fixture tasks and 3 of 6
  single-crate tasks; it wins the 54-file seed and the large
  whole-repo tasks. Surface-measured; completion outcomes unknown.
- **Sync safety (ADR-611):** secret-shaped contents are omitted
  from the bundle, and every surface states the bundle is
  plaintext, `encryption: "none"`, no transport, not
  authenticated.
- **First touch (ADR-612, ADR-614):** the README opens with an
  agent quickstart naming only shipped v2.9.0 assets as shipped
  (ARM64 first ships in 3.0.0), rehearsed internally from a fresh
  checkout; that is an internal rehearsal, not external-user
  proof. The exact stranger demo is `docs/launch-demo.md`
  (offline path guaranteed, Router path optional and labelled).
- **Suite:** 1809 tests in the workspace (1807 passing locally;
  the 2 failures are the pre-existing sandbox UDP-discovery
  tests), clippy clean with `-D warnings`.

## Known limits (honest labels)

- **Desktop GUI is Windows x64-only in 3.0.0.** Linux ships the CLI and
  the agent binary (chat included, headless) for x86_64 and aarch64,
  and Windows ARM64 ships the CLI and agent binary; the Linux and
  Windows ARM64 GUIs are *coming soon*. The ARM64 binaries are CI-built and `--version`-smoked on
  native ARM runners; no owner ARM hardware test yet.
  macOS has no signed/notarized assets yet — *coming soon*, build
  from source in the meantime.
- **Chat mode and sync are beta.** Chat awaits its on-device visual
  verdict; sync ships the bundle format without live transport or the
  phone app.
- **Computer Use live input is opt-in per session** (ADR-200) —
  dry-run is the default; live requires an explicit enable plus an
  app allowlist, proves the focused window, and takes over on
  password/payment targets. The Windows driver is compile-checked;
  its live trial on a Windows host is still pending. Linux live is
  X11-only (trial-verified on Xvfb); macOS/Wayland fail closed.
- **Linux https fails closed by design** — direct https providers work
  on Windows through the OS WinHTTP TLS stack only; the Router path is
  plain http to a local endpoint.
- **Router/Radar stated intelligence is consumed when present** — as of
  the wave-37 probe the live Router publishes tier/quality on 19/45
  models and latency on 15/45; tier derivation still falls back to
  heuristics where no stated data exists, and free-upstream health
  (not Assembly) is what currently blocks a task run through Router.
- **Completion review is evidence-based, not proof** — it can accept
  a flag that parses but is not yet applied in the handler (wave-44
  dogfood, caught by independent diff verification and fixed in a
  corrective segment). The gate proves the code compiles and tests
  pass; it does not prove every demanded behaviour is wired.
- **Upstream latency is the remaining wall** — free-model calls can take
  60–180 s; the harness bounds, adapts, and resumes, but cannot make a
  slow provider fast. Cold gate compiles on large repos take minutes
  (warm gates are seconds).

## Install

Download the asset for your platform from the release, or build from
source (Rust stable, edition 2021; name the packages explicitly —
bare cargo commands skip the desktop crate, ADR-154:
`cargo build --release -p va-cli -p va-agent` on Linux, plus
`-p va-desktop` on Windows):

- Windows x64: `vibe-assembly-windows-x64.exe` (desktop GUI + chat),
  `vibe-assembly-cli-windows-x64.exe`, `vibe-assembly-agent-windows-x64.exe`
- Windows ARM64: `vibe-assembly-cli-windows-arm64.exe`,
  `vibe-assembly-agent-windows-arm64.exe` (desktop GUI coming soon)
- Linux x86_64: `vibe-assembly-cli-linux-x64`,
  `vibe-assembly-agent-linux-x64` (GUI coming soon)
- Linux aarch64: `vibe-assembly-cli-linux-arm64`,
  `vibe-assembly-agent-linux-arm64` (GUI coming soon)
- macOS: coming soon (no signed assets yet; source build only)
- `vibe-assembly-v3.0.0-SHA256SUMS.txt` — SHA-256 checksums for all assets

First run: `vibe-assembly-agent up --json`, `init <name>` (or `init .` in an existing project), then
`doctor --json` — doctor states the next step for every check that is
not green, including when no Router and no local node exist yet.
