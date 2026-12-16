# Active Session Context Handoff

**Last session status:** v2.8.0 release prepared locally (ADR-071,
2026-12-16). Workspace version bumped 2.7.1 → 2.8.0 (all five crates
inherit it; Cargo.lock follows), `.ai/release-notes-v2.8.0.md` written
covering ADR-023…070, changelog `Unreleased:` entries retitled `v2.8.0:`,
README version/test-count claims refreshed to measured numbers, and the
.ai state files brought current. No code changes, no new dependencies.

**Active blockers:** None. The `v2.8.0` tag is on hold until the owner
says so again — do not tag, do not push, without his word.

**Next immediate action step:** owner's call: push `main` (15 ahead of
origin `c6ae93a` after the prep commit, which sits on `ee797bf`), confirm
Windows + Linux CI green, then tag `v2.8.0` so `release.yml` publishes
the five binaries + `vibe-assembly-v2.8.0-SHA256SUMS.txt`.
`verify-version` is already satisfied by the prep commit (tag must equal
`v<workspace version>`, notes file committed).

**Verification anchor:** 740 workspace tests, 738 passing locally with
only the 2 pre-existing sandbox UDP-discovery failures in va-core
`local_node_test` (nothing on 127.0.0.1:20128); `cargo fmt --all --
--check` clean; `cargo clippy --workspace --all-targets -- -D warnings`
clean; `vibe-assembly-agent --version` and `vibe-assembly --version`
report 2.8.0. Windows full-workspace gates run in CI once pushed.
