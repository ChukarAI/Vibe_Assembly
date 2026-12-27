# Windows Computer Use live test — owner checklist

**Status: NOT YET RUN ON WINDOWS. Owner-run.** The Windows live driver
(`SendInput` + GDI capture, primary monitor) is compile-checked only
and unverified on a live Windows host; the Linux X11 driver is
trial-verified on Xvfb only. This checklist is the one-pass trial that
changes that label. Nothing here has been executed on Windows by the
author; every command, flag, plan shape, output field, and file path
below was verified against the CLI `--help` and the code in this tree
(`crates/va-cli/src/main.rs`, `crates/va-harness/src/computer_use.rs`,
`crates/va-harness/src/computer_use_live.rs`), and the dry-run
expected outputs were reproduced with the built binary. The live
expected outputs are read from the code paths, not observed.

What Windows CI already proves, so this trial does not re-prove it:
the `windows-workspace` job (`.github/workflows/ci.yml`) runs
`cargo fmt --check`, strict clippy `--workspace --all-targets`, the
full `cargo test --workspace`, a release build of desktop + CLI +
agent, and `--version` smokes on `windows-latest`. That executes the
pure-logic safety suite on Windows: the 31 tests in
`crates/va-harness/tests/computer_use_test.rs` (allowlist denial,
sensitive takeover, kill-switch before/mid batch, budgets, audit
redaction), the 11 binary tests in
`crates/va-cli/tests/computer_use_cli_test.rs` (dry-run verdicts,
live refusal without `--enable-live`/`--allow-app`), the 9
platform-independent live-gate unit tests in `computer_use_live.rs`
(enable/allowlist refusal, unknown/mismatched/unlisted focus,
sensitive takeover with zero screenshots, emergency-stop file,
focus-drift refusal, receipted happy path against a mock driver),
and the 3 pure unit tests in the Win32 overlay. The
`windows-arm64-headless` job repeats clippy + tests for the headless
crates (no desktop/overlay). The release workflow builds and
`--version`-smokes only; it runs no tests.

What CI does **not** prove, and only this trial can: the real
`WindowsDriver` injecting input and capturing the screen, the
focused-window proof reading a real foreground window, the overlay
window actually appearing, and coordinate behaviour at your display
scaling. Note one known gap before you start: the CLI/agent process
never sets DPI awareness (the desktop overlay does), so at display
scaling above 100% the reported `bounds` may be scaled logical
pixels rather than physical ones. Record your scaling percentage in
the report either way; coordinates in this checklist are always in
the reported `bounds` space.

## Prerequisites

- Windows x64, one primary monitor for the trial (the driver captures
  and injects on the primary monitor only). Save and close anything
  you cannot afford a stray click in; the only intended target is a
  throwaway Notepad file.
- Rust with the MSVC toolchain plus Visual Studio Build Tools with
  the C++ workload (README Requirements). The desktop build also
  needs the Windows SDK resource compiler `rc.exe` on PATH (or `RC`
  set); without it the desktop build stops naming that.
- Note your display scaling (Settings → System → Display → Scale)
  and Windows version (`winver`) for the report.

Build from the repository root in PowerShell, and stay in that
directory for every step (the workspace root is discovered upward
from the current directory; receipts land in `.ai\` under it):

```powershell
cargo build --release -p va-desktop -p va-cli -p va-agent
$env:Path = "$PWD\target\release;$env:Path"
vibe-assembly --version
vibe-assembly-desktop --version
git rev-parse --short HEAD
```

Expected: `vibe-assembly <version>` and
`vibe-assembly-desktop <version>` with the same version (the
workspace version in `Cargo.toml`; 2.9.0 when this was written).
Paste the commit hash back with your report.

Prepare the harmless target and a clean slate:

```powershell
1..100 | ForEach-Object { "throwaway line $_" } | Set-Content cu-throwaway.txt
Remove-Item .ai\computer_use_stop -ErrorAction SilentlyContinue
(Get-Content .ai\computer_use_audit.jsonl -ErrorAction SilentlyContinue | Measure-Object -Line).Lines
notepad cu-throwaway.txt
```

Maximize Notepad on the primary monitor. Note the audit line count
(the baseline; later steps state how many lines each adds). The
audit log is append-only and typed text is recorded redacted
(`<redacted N chars>`), never verbatim. Screenshots are hashed for
the receipts; no screenshot image file is written to disk.

**The focus trick, used by every live step:** the driver proves the
actually-focused window before injecting anything, so Notepad must
be focused when the live command starts, not the terminal. Each live
command below begins with `Start-Sleep -Seconds 5;` — press Enter,
then click inside the Notepad text area within those 5 seconds and
touch nothing until the command finishes. If a step ever injects
into the wrong window, create `.ai\computer_use_stop`, close
Notepad, stop the checklist, and report that step first.

After each command, check the exit code with `$LASTEXITCODE`.

## Step 1 — policy defaults (no OS contact)

```powershell
vibe-assembly computer-use policy --json
```

Expected, exit 0: `"default_mode": "ask_every_time"`,
`"allowed_apps": []`, `"max_steps": 50`, `"max_duration_ms": 60000`,
and the note that live input requires `--enable-live --allow-app`.

## Step 2 — dry-run verdicts (no OS contact)

Write the two dry-run plans at the repository root (never inside
`.ai\`; a plan there refuses by design):

```powershell
@'
{"target":{"app_name":"Notepad","window_title":"cu-throwaway","domain":null,"field_hint":null,"is_password_or_payment":false},"policy":{"allowed_apps":["Notepad"]},"approved":false,"actions":[{"type":"click","button":"left","x":400,"y":300},{"type":"type","text":"vibe assembly windows live test"}]}
'@ | Set-Content cu-dry.json
@'
{"target":{"app_name":"Notepad","window_title":"cu-throwaway","domain":null,"field_hint":"Password","is_password_or_payment":true},"policy":{"allowed_apps":["Notepad"]},"actions":[{"type":"type","text":"never typed"}]}
'@ | Set-Content cu-sensitive-dry.json
vibe-assembly computer-use dry-run cu-dry.json --json
vibe-assembly computer-use dry-run cu-sensitive-dry.json --json
```

Expected, both exit 0, nothing typed anywhere:

- `cu-dry.json`: `"verdict": "needs_approval"`, `"executed": 0`,
  `"stopped_reason": "needs_approval"`, `"dry_run": true` — mutating
  actions under `ask_every_time` without approval execute nothing.
- `cu-sensitive-dry.json`: `"verdict": "takeover_required"`,
  `"executed": 0`, `"in_takeover": true` — a password/payment target
  is a hard takeover block. This is the safe way to check the
  credential refusal: a stated flag in a plan, never real
  credentials in a real field.

## Step 3 — live refusal without the per-session enable

```powershell
vibe-assembly computer-use live cu-dry.json --json
```

Expected, exit 1, a JSON error document whose `error` begins
"Live computer-use is off by default. Re-run with --enable-live
--allow-app <app> for this session only". No driver is constructed,
no indicator or audit entry is written.

## Step 4 — live screenshot only (first real capture)

```powershell
@'
{"target":{"app_name":"Notepad","window_title":"cu-throwaway","domain":null,"field_hint":null,"is_password_or_payment":false},"actions":[{"type":"screenshot"}]}
'@ | Set-Content cu-shot.json
Start-Sleep -Seconds 5; vibe-assembly computer-use live cu-shot.json --enable-live --allow-app Notepad --approver owner-live-test --json
```

(Click into Notepad during the sleep.) Live plans state `target` +
`actions` only; `policy`/`scale`/`bounds` in a live plan refuse,
because the `--allow-app` flags and the real screen govern. The
`--enable-live` plus allowlist is the per-session activation; it
applies to this one command only and is also the approval for its
mutating actions. `--approver` names who enabled it in the audit
log (default `cli`).

Expected, exit 0: `"verdict": "allowed"`, `"executed": 1`,
`"verified": 1`, `"audit_entries": 1`, `"stopped_reason": null`,
`"dry_run": false`, `"actual_target"` naming the focused app and
window title, and `"bounds"` with the primary display size as the
process sees it.

- `actual_target.app_name` is the focused process image basename
  without `.exe` (expected `Notepad`), matched case-insensitively
  against both the plan target and `--allow-app`. If this step
  instead returns `"verdict": "denied"`, `executed: 0`, exit 1, with
  a reason naming the focused app, that name is the finding: use
  exactly it for `app_name` and `--allow-app` in every later plan
  and rerun this step, and report both names.
- Record `bounds.width`/`bounds.height`; Step 5 coordinates come
  from them. If they are smaller than your panel's native resolution,
  that is the DPI-scaling gap noted above — report the scaling %.

Receipt check:

```powershell
Get-Content .ai\computer_use_live.json
Get-Content .ai\computer_use_audit.jsonl -Tail 1
```

Expected: the indicator states `"state": "stopped"` after the batch
(it states `"live"` only while a batch runs), with `session_id` and
`app_name`. The new audit line (baseline + 1) has
`"decision": "allowed"`, `"verified": true`, `"before_hash": null`,
a non-null `"after_hash"`, `"target_app"` and `"window_title"` from
the proven window, and `"approver": "owner-live-test"`.

## Step 5 — live click, type, keypress, scroll

Edit the two coordinate pairs to the centre of your reported bounds
(`x` = half of `bounds.width`, `y` = half of `bounds.height`,
rounded), which is inside maximized Notepad:

```powershell
@'
{"target":{"app_name":"Notepad","window_title":"cu-throwaway","domain":null,"field_hint":null,"is_password_or_payment":false},"actions":[{"type":"click","button":"left","x":960,"y":540},{"type":"keypress","keys":["ctrl","end"]},{"type":"type","text":"vibe assembly windows live test 123"},{"type":"keypress","keys":["enter"]},{"type":"scroll","x":960,"y":540,"dx":0,"dy":-3},{"type":"screenshot"}]}
'@ | Set-Content cu-act.json
Start-Sleep -Seconds 5; vibe-assembly computer-use live cu-act.json --enable-live --allow-app Notepad --approver owner-live-test --json
```

Expected, exit 0: `"verdict": "allowed"`, `"executed": 6`,
`"verified": 6`, `"audit_entries": 6`, `"stopped_reason": null`.
Visibly in Notepad: the caret jumps to the end of the file, the line
`vibe assembly windows live test 123` appears after
`throwaway line 100`, then the view scrolls up three wheel notches
(positive `dy` scrolls down; `-3` is up).

Receipt check: `Get-Content .ai\computer_use_audit.jsonl -Tail 6`
shows six new lines (baseline + 7 total). Every mutating entry
(click, both keypresses, type, scroll) has `"decision": "allowed"`,
`"verified": true`, and non-null `before_hash` and `after_hash`;
the type entry's action reads `<redacted 35 chars>`, never the text
itself. The screenshot entry has `before_hash: null` and a non-null
`after_hash`. Indicator again `"state": "stopped"`.

If the text lands somewhere other than the end of the throwaway
file, or the click misses Notepad, stop and report the coordinates
used, the reported bounds, and your scaling % — that is exactly the
coordinate-space question this trial exists to answer.

## Step 6 — live allowlist refusal

Same screenshot plan, an allowlist that does not contain the
focused app:

```powershell
Start-Sleep -Seconds 5; vibe-assembly computer-use live cu-shot.json --enable-live --allow-app Calculator --approver owner-live-test --json
```

Expected, exit 1: `"verdict": "denied"`, `"executed": 0`,
`"audit_entries": 0`, and a reason of the form "focused app
`Notepad` is not in the live allowlist". No new audit line is
appended for this refusal, and the indicator still states
`"stopped"` from Step 5.

## Step 7 — live sensitive-target takeover (safe shape)

The plan claims a password/payment target while harmless Notepad is
focused. Never run this against a real credential or payment field;
the claimed flag is what is being tested.

```powershell
@'
{"target":{"app_name":"Notepad","window_title":"cu-throwaway","domain":null,"field_hint":"Password","is_password_or_payment":true},"actions":[{"type":"type","text":"never typed"}]}
'@ | Set-Content cu-sensitive-live.json
Start-Sleep -Seconds 5; vibe-assembly computer-use live cu-sensitive-live.json --enable-live --allow-app Notepad --approver owner-live-test --json
```

Expected, exit 0: `"verdict": "takeover_required"`,
`"executed": 0`, `"in_takeover": true`,
`"stopped_reason": "takeover_required"`, and the reason "sensitive
credential/payment target requires human takeover". `never typed`
does not appear in Notepad, and no screenshot is captured. One new
audit line: `"decision": "takeover_required"`, `"verified": false`,
both hashes null, action redacted.

## Step 8 — emergency stop mid-batch

Open a second PowerShell window in the repository root and type
(but do not yet run) `New-Item .ai\computer_use_stop`. Then, in the
first window:

```powershell
@'
{"target":{"app_name":"Notepad","window_title":"cu-throwaway","domain":null,"field_hint":null,"is_password_or_payment":false},"actions":[{"type":"wait","ms":10000},{"type":"type","text":"stop file failed"}]}
'@ | Set-Content cu-stop.json
Start-Sleep -Seconds 5; vibe-assembly computer-use live cu-stop.json --enable-live --allow-app Notepad --approver owner-live-test --json
```

Click into Notepad during the sleep. During the 10-second wait,
switch to the second window, first check the indicator is live
(`Get-Content .ai\computer_use_live.json` — expected
`"state": "live"`), then run the prepared `New-Item` command.

Expected, exit 1: `"executed": 1` (the wait only),
`"stopped_reason": "aborted"`, and — a known reporting quirk to
confirm, not a failure — `"verdict": "allowed"` beside the abort,
because the verdict only distinguishes takeover/needs-approval.
`stop file failed` never appears in Notepad. One new audit line for
the wait (`"decision": "allowed"`, `"verified": false`, hashes
null); indicator back to `"stopped"`. If instead the batch ends
`driver_failed` naming a focus change, the type was still refused
before injection — report which of the two you got.

Clean up the brake so later runs are not silently halted:

```powershell
Remove-Item .ai\computer_use_stop
```

## Step 9 — overlay demo (visual only, no input)

```powershell
vibe-assembly-desktop --overlay-demo
```

Expected: a roughly 2.5-second demo of the yellow agent cursor
(eased movement, pre-click ring, click squash, fading trail) in a
topmost click-through window; your real cursor stays visible and
untouched, nothing is clicked or typed, and the process exits on
its own. Pressing `Esc` during it aborts immediately — either
ending is a pass; report which, and whether the cursor landed where
it looked like it should at your scaling. This is a visual check
only; it changes no design and judges none.

## Reporting back

For each step: pass, or the exact failure. For a failure paste:

- the step number and the command exactly as run;
- the full stdout and stderr, and `$LASTEXITCODE`;
- `actual_target` and `bounds` from the output, if present;
- display scaling %, monitor count, `winver` output, and the
  `git rev-parse --short HEAD` hash from Prerequisites;
- the relevant audit tail (`Get-Content
  .ai\computer_use_audit.jsonl -Tail 6`) and
  `.ai\computer_use_live.json` contents — typed text is already
  redacted in the audit log, but check `window_title` before
  pasting;
- what visibly happened on screen (where the click landed, whether
  text appeared and where, whether the view scrolled).

Never paste real credentials, and do not screenshot private windows
for this report; the throwaway Notepad is the only surface that
needs describing. Until this checklist has been run and reported,
the honest label stays: Windows compile-checked, live trial
pending.

## Visual handover intake (separate, later)

No visual change is part of this trial. When the Vibe Chat visual
language is handed over, the intake is: extract the design tokens
(colour, type, spacing, radii, motion) from the Kotlin UI into a
token table, implement those tokens in the GPUI desktop, build one
sample surface for the owner's verdict, and only apply broadly
after that verdict. Until then the desktop design is untouched.
