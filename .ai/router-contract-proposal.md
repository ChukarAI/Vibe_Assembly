# Router Contract Proposal — what Assembly wants advertised

Status: proposal only (ADR-081). No sibling-repo code was changed for
this. Assembly derives a coder strength tier (weak / standard /
strong) for step sizing and harness weight from what the Router
already advertises; this document names the smallest additions that
would make that derivation evidence instead of inference. Assembly is
older and further developed than Router/Radar; they will change, so
this is a contract to grow into, not a dependency — every field below
is optional on the Assembly side and absence keeps today's behaviour.

## What Assembly reads today

- `GET /v1/assignment`: `roles{boss,code,debug,chat}` each
  `{model, class, context_window?, status}`, `code` adds
  `recommended_ticket_size: "S"|"M"` (context-size heuristic).
- `GET /v1/models`: `{id, object, created, owned_by}` plus additive
  `effort_levels` (config-declared only) and `models[]` (combo
  members). Assembly also reads a stated `price_micros` annotation
  when present (ADR-064); the Router does not state one today.
- Per-request `x-vibe-router-cost-micros` / `-latency-ms` /
  `-provider` headers.

There is no strength/quality signal anywhere in the ecosystem today.
Assembly's tier derivation therefore scores class, context window,
ticket size, effort-ladder depth, and a parameter count parsed from
the model id — in that order of trust, id last.

## Smallest unlock: advertise what already exists

Add to each `GET /v1/models` entry, all optional, `null` when unknown
(never a guessed value):

```json
{
  "id": "provider/model",
  "context_length": 131072,
  "max_output": 16384,
  "supports_tools": true,
  "free": false,
  "price_micros": { "prompt": 0, "completion": 0 }
}
```

- `context_length`, `max_output`, `capabilities`/`supports_tools`
  exist internally (`ModelSpec`) and in the Radar feed; they are
  simply not in the payload Assembly reads.
- `free` is inferable today only from a `:free` suffix or combo
  membership; a stated boolean ends the guessing.
- `price_micros` as an object (prompt/completion per million tokens)
  from the persisted rate table; Assembly's budget downgrade and
  cost estimate already consume a stated price and treat unpriced as
  unknown, never as free.
- Carry `effort_levels` through storage `RuntimeModel` so
  Radar-fed/catalog models advertise their ladder, not only
  config-declared ones. Today a catalog model's effort silently
  vanishes, and with it a tier signal.

This is a payload change (`routes.rs` models handler + `ModelInfo`),
no new data collection.

## Next: measured signals (the first real strength proxy)

- Radar already measures probe `latency_ms` per model and throws it
  away; publish it in the catalog/feed.
- Router already records per-request latency and cost; expose
  per-model aggregates on a client surface (not only admin):
  `latency_p50_ms`, `success_rate` over a stated window, sample
  count. A model that times out half its calls is weak for
  delegation whatever its parameter count says.
- Observed rate limits (`rpm_used`/`rpm_limit`, reset) on the client
  surface, so Assembly can budget calls against free-tier quotas
  before spending them, not learn from a 429.

## Later: a stated quality tier

- `tier: "weak"|"standard"|"strong"` (or a numeric quality score
  with a stated source) per model, owned by Radar/Router: parsed
  parameter class, benchmark where available, measured success where
  not. Assembly would consume it as the strongest derivation signal
  and keep its own scoring as the fallback for unstated models.
- Combo ordering ranked by that tier (today: feed order +
  tools-first, so a 1.7b can precede a 550b in `daily-free`).
- Radar `limits{}` / `billing{}` populated in practice (schema
  exists; values are almost all null today), so free-tier quotas
  are budgetable.

## Assembly-side guarantees

- Every field optional; absence = today's behaviour, byte-identical
  prompts at Standard tier.
- Stated values are never coerced: a malformed annotation is
  "unknown", not a number.
- An operator pin in `.ai/agent_roles.json` (`"tier": ...`) beats
  any advertised or derived tier.
