# Launch demo (offline first, Router optional)

Exact script for a stranger with the two headless binaries on `PATH`
(`vibe-assembly-agent` and `vibe-assembly`; install per the README
Agent quickstart / Install section). The offline path is guaranteed:
it needs no Router, no account, and no network. The Router path at
the end is optional and labelled as such. Chat mode and the sync
bundle shown here are beta; the sync bundle is plaintext
(`encryption: "none"`, no transport, not authenticated).

## Offline path (guaranteed)

Run in a fresh empty directory. `VIBE_ROUTER_URL` points at a dead
port so the offline branch is what you see even on a machine where a
Router happens to be running; remove that line if you want to probe
your real Router instead (doctor then differs, as stated below).

```bash
mkdir va-demo && cd va-demo
export VIBE_ROUTER_URL=http://127.0.0.1:9   # dead port: forces the offline branch

vibe-assembly-agent --version
# expect: vibe-assembly-agent <version>  (2.9.0 today; 3.0.0 after the bump)

vibe-assembly-agent up --json
# exit 0 even when not ready. Expect "workspace_present": false,
# "ready": false, "next_action": "init_workspace".

vibe-assembly-agent init . --json
# exit 0. Expect "status": "ok", "next_action": "doctor".
# Only .ai/ is seeded; no other file is touched.

vibe-assembly-agent doctor --json
# exit 1 offline, expected, not a broken install: the
# router_reachable check fails with its exact fix, models warn,
# the workspace checks pass. With a Router answering, this exits 0.

vibe-assembly-agent run --task "hello" --mode chat --offline-mock --json
# exit 0. Expect "status": "ok", "next_action": "none_complete",
# "cost_micros": 0, "model_calls": 0, and an answer stating no
# router call was made and no file was written (language=rust in
# this fresh empty workspace).

vibe-assembly sync export demo.va-sync.jsonl --json
# exit 0. Expect "encryption": "none" and the exact
# plaintext_warning: not encrypted, not authenticated, move it
# only by a channel you trust. Beta: bundle file only, no transport.

vibe-assembly sync inspect demo.va-sync.jsonl --json
# exit 0. Expect "checksums_verified": true and the same
# plaintext_warning. Checksums detect corruption; they do not
# authenticate the sender.

vibe-assembly computer-use policy --json
# exit 0. Expect "default_mode": "ask_every_time" and a note that
# live OS input requires an explicit per-session enable plus an
# app allowlist. This demo never enables live input.
```

That is the whole guaranteed demo: install proof, structured
next actions, an offline run at zero cost, the beta sync bundle
with its plaintext label, and the computer-use safety default.

## Optional Router path (labelled, not guaranteed)

Only with an OpenAI-compatible Router you run yourself (Assembly
does not bundle one; default address `127.0.0.1:20128`, override
with `VIBE_ROUTER_URL`). Free-upstream health decides whether this
completes; a refusal is a stated result, not a demo failure.

```bash
unset VIBE_ROUTER_URL
vibe-assembly-agent up --json          # "live_ready": true only when assignment answers
vibe-assembly-agent doctor --probe --json
vibe-assembly-agent run --task "Add a health endpoint and its test." --mode code --dry-run --json
# preview only: exit 0 "would_run": true, or exit 3 with a named refusal
vibe-assembly-agent run --task "Add a health endpoint and its test." --mode code --json
# states status, run_id, files_touched, cost_micros (null when unknown)
```
