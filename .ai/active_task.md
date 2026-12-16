# 🎯 Active Task Assignment Blueprint

## Wave
- **Name:** Wave 6 — Post-v2.8.0 hardening
- **Objective:** v2.8.0 was released on 2026-12-16 (ADR-071 prep at `1c0e71c`, CI green there), shipping ADR-023…070. Wave 6 is the unreleased work on top of it: a machine-readable `next_action` so an outer agent need not parse prose to decide resume-vs-fix-vs-inspect (ADR-072), a configurable models-fetch timeout so a slow Router is not read as a dead one (ADR-073), and this stale-docs cleanup (ADR-074). No version bump; the workspace version stays 2.8.0 until the next release is cut.
- **Status:** in_progress
- **User paste:** `Execute active task`

## Status Snapshot
- **current_ticket:** none
- **completed_tickets:** ADR-072, ADR-073, ADR-074, ADR-075, ADR-076, ADR-077, ADR-078, ADR-079, ADR-080, ADR-081, ADR-082, ADR-083, ADR-084, ADR-085, ADR-086, ADR-087, ADR-088
- **remaining_tickets:** none scoped yet — the next ticket is the owner's call
- **resume_rule:** Read `.ai/current_state.md` and the latest entries in `.ai/decisions.md` / `.ai/changelog.md`, then continue at the first scoped ticket without successful verification evidence. If no ticket is scoped, ask the owner rather than inventing work.

## Active Ticket
- **id:** none

## Queue
| order | id | title | status | effort | depends_on |
|------:|----|-------|--------|--------|------------|
| 1 | ADR-072 | Machine next action (`next_action` on summary, terminal event, `runs show`) | done | S | none |
| 2 | ADR-073 | Configurable models-fetch timeout (`--models-timeout-ms` / `VIBE_ROUTER_MODELS_TIMEOUT_MS`) | done | S | none |
| 3 | ADR-074 | Stale docs cleanup (five-crate rule, current state, ADR release statuses) | done | S | ADR-072, ADR-073 |
| 4 | ADR-075 | Harness eval (fixtures, deterministic checks, prompt-byte accounting, `agent eval`) | done | M | none |
| 5 | ADR-076…080 | Harness diet waves (slice dedup, dead text, prompt diet, experience cap + repomap refresh, observation shape) | done | M | ADR-075 |
| 6 | ADR-081 | Model-aware task sizing + harness weight by strength tier | done | M | ADR-075 |
| 7 | ADR-083…088 | Harness upgrade wave 10: format-failure budget, input repair, strict envelopes, recipe catalog, env scrubbing, edit fallback tiers | done | L | ADR-082 |

## Historical note
The previous contents of this file were the Nov-era Wave 1 ticket (VA-RUST-001, scaffolding `va-harness` with hash-anchored editing), long since done and superseded by ADR-015 onward. It was replaced on 2026-12-16 by ADR-074; the full Wave 1 ticket and its relay notes remain in git history and are summarised in `.ai/decisions.md` / `.ai/changelog.md`. Do not resume Wave 1 work from this file.
