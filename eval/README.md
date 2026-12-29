# Harness eval (ADR-075)

Fixed tasks with deterministic checks, run through the real engine,
so harness changes (prompt diet, dedup, model-aware step sizing)
are measured instead of argued about.

## Fixtures

`fixtures/<name>/fixture.json` + `fixtures/<name>/seed/`:

- `kind`: `create` | `fix-bug` | `add-feature` | `refactor` | `multi-file`
- `task`: the exact task text handed to the Boss
- `check.command`: deterministic pass check run in the attempt
  workspace after the engine stops; exit 0 required, plus optional
  `stdout_contains` / `stdout_exact`. No model judging.
- `max_steps`, `run_timeout_ms`: per-attempt bounds (defaults from
  the role map when absent). Note the ADR-036 deadline reserve:
  `run_timeout_ms` must exceed one per-call completion timeout
  (180 s default) or the planner refuses to start.

A fixture stated as a json file at the fixtures root, or as a second
json file inside a fixture directory, refuses the whole load naming
the file that cannot bind: the suite never silently measures fewer
fixtures than stated.

Every seed must FAIL its check before the task and pass after a
correct solution — a seed that already passes measures nothing.

## Run

Live, against the configured Router and role map:

```sh
vibe-assembly-agent eval --repeat 3 --out eval-baseline.json
vibe-assembly-agent eval --only fix-off-by-one,create-stack
vibe-assembly-agent eval --roles path/to/agent_roles.json --json
```

Offline, scripted replies from a local fake Router (verifies the
runner itself; no network, no model):

```sh
vibe-assembly-agent eval --only add-greet-feature \
  --offline-script eval/offline/add-greet-feature.script.json
```

Exit code is nonzero when any attempt fails its check.

## Report

Per fixture and aggregate: pass rate, steps, patches, model calls
(wire attempts, retries/fallbacks included), prompt bytes sent
(system/user split, per role), completion bytes, wall time, and
the stop-reason distribution. Per attempt also: Boss plans,
completion reviews/rejections, and deterministic-rejection
counts (ADR-178: reviews carrying a deterministic item, items,
repeats at streak >= 2, ADR-176 model escalations, repeats
without a fallback candidate) — logical Boss calls beside wire
calls, so replan churn separates from retries/fallbacks/repairs.
Headline efficiency number:
**prompt bytes per pass** — a prompt diet must move it down
without dropping pass rate.

## Baseline procedure

1. Before a harness change: `eval --repeat 3 --out before.json`
   with the role map the change targets; note the models.
2. Make the change; rerun identically into `after.json`.
3. Compare pass rate first, then prompt bytes per pass, calls,
   and stop reasons. A byte saving that costs passes is a
   regression; a pass gain that costs bytes is a trade to name.
4. Keep the JSON reports with the change's ADR. Fixtures are
   append-mostly: changing a fixture invalidates old baselines,
   so add new fixtures instead of editing existing ones where
   possible, and say so when you must.

## Fixture change log

- 2026-12-16 (ADR-094): `create-wordfreq-cli` example/check aligned
  to the task's stated tie-break (count desc, then word asc):
  `cat 2` before `the 2`. Baselines for this fixture from before
  this date are not comparable.

- 2026-12-17 (ADR-097): `graph-signature-callers` and
  `graph-variant-match-sites` added (14 fixtures); eval attempts
  now report `graph_queries` and `code_reads`.

- 2026-12-17 (ADR-101): `graph-large-workspace` added (15 fixtures):
  53-file seed, hub behaviour change, repomap truncates.

- 2026-12-18 (ADR-119): `parallel-independent-files` added (16 fixtures);
  eval attempts now report `parallel_steps`.

- 2026-12-19 (ADR-144): eight failure-shape fixtures added
  (24 fixtures): `flag-parsed-not-applied` (parsed-but-unapplied
  flag), `fix-clamp-no-test-weakening` (test-weakening temptation;
  check greps the exact assertions), `fix-blocked-comment-stub`
  (early-surrender red herring), `refactor-rename-ledger` (rename
  across files with a `LedgerEntry` decoy), `fix-median-large-file`
  (one fix inside a 60-helper file; check counts the helpers),
  `atomic-variant-payload` (variant payload change across match
  sites), `config-typed-defaults` (typed config, last-wins,
  fallbacks), `fix-stale-verified-note` (stale verified claim;
  code and note both corrected). Existing 16 fixtures unchanged,
  so old baselines stay comparable; report new-fixture results
  separately until a full-suite baseline exists. Every new seed
  was verified to fail its check and pass with a reference
  solution before landing.

## Orient matcher corpus (ADR-608)

`orient-corpus.json` holds 72 real-repo orientation tasks with known
correct files over this repo and three sibling repos (Router, Local,
Radar), split 44 tuning / 28 held out. The held-out tasks were
authored and frozen before any tuning run; read them aggregate-only
until a matcher change is frozen, and never tune on held-out
per-task failures and then report the same set as held out. The
runner measures file precision/recall at step 0 inside a 4000-byte
budget through the shipped orient surface:

```sh
python3 eval/orient_corpus.py --binary target/debug/vibe-assembly --details
```

`--details` prints per-task tuning rows only; `--heldout-details`
exists for after a change is frozen. Sibling repos are read-only
inputs beside this repo (`--repos-root` overrides their parent).

Wave 523 measured (ADR-608), 4000-byte step 0: before, tuning
precision 44/224 with recall 44/52 and held-out precision 23/142
with recall 23/28; after, tuning precision 45/145 with recall
45/52 and held-out precision 24/94 with recall 24/28. The
fixture corpus is unchanged at precision 23/26 with recall
23/26. Local snapshots, not a public benchmark; precision is
file-level at step 0 only.

## Cold-agent cost (ADR-609)

`cold_agent.py` measures what a cold agent pays to reach the
needed files, following the shipped guidance exactly: one
`explore --budget-bytes 2000` round, then `light_entry` direct
reads or `orient --budget-bytes 4000` expansion rounds carrying
`seen_ids`/`spent_bytes` verbatim until every correct file is
revealed or the surface stops. Prompt bytes are the actual JSON
document bytes received, not the receipt basis inside them; a
forced guess is a correct file still unrevealed when the surface
stops. Tasks are the 72 corpus tasks (Assembly/Local large,
Router/Radar medium; held-out aggregate-only) plus the 24 fixture
seeds (small, stated by `--root` inside this repo):

```sh
python3 eval/cold_agent.py --binary target/debug/vibe-assembly --details
```

Wave 524 measured, before -> after the stated-root fix (ADR-609):

| class | tasks | success | rounds | prompt bytes | forced guesses |
|---|---|---|---|---|---|
| small | 24 | 0/24 -> 24/24 | 59 -> 48 | 334171 -> 51402 | 53 -> 0 |
| medium | 34 | 31/34 -> 31/34 | 68 -> 68 | 303531 -> 303531 | 3 -> 3 |
| large | 38 | 32/38 -> 32/38 | 81 -> 81 | 451694 -> 451694 | 7 -> 7 |

Before the fix a stated `--root` at a small tree nested inside a
workspace silently ascended to the ancestor workspace, so every
small task answered as this 290-file repo and never reached its
files; 23 of the 24 seeds are light-entry once measured as
themselves, and the one standard seed (54 files) orients to its
hub file. The light-entry bounds (12 files / 120 symbols) stay:
the measured seeds leave the 13..53-file band unmeasured, so no
threshold move is supported. Residuals, measured: 10 forced
guesses remain on medium/large (Kotlin files the repomap does not
index are 5 of the tuning misses), and the explore round is
270508 of 806627 prompt bytes after the fix.

## Token A/B (ADR-610)

`token-ab-tasks.json` holds 36 real tasks: the 24 committed
fixtures above, six authored single-crate tasks on this repo
(medium), and six authored whole-repo tasks (large).
`token_ab.py` runs the harness measurement test and prints
per-class aggregates. Surface-measured, not run-measured: no
model is called, so completion bytes and pass/fail outcomes are
not measured and stay unknown (each task's `outcome` field states
that). The Assembly arm is the exact first Boss planning round;
the direct arm is the expensive seat in one turn with a source
listing plus the needed files in full (oracle selection, no
search rounds charged). Fixture aggregates are pinned in the
test; repo aggregates move with the repo and are stated dated in
the README. Wave 525 measured: small fixtures Boss 108730 B vs
direct 46495 B (Assembly loses 23 of 23), 54-file seed 14166 B vs
35219 B, single-crate repo tasks 86715 B vs 85594 B (loses 3 of
6), whole-repo tasks 101505 B vs 553910 B.

```sh
python3 eval/token_ab.py --details
```
