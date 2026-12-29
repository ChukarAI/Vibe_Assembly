#!/usr/bin/env python3
"""Token A/B measurement runner (ADR-610, wave 525).

Surface-measured, not run-measured: no model is called. For each
task in eval/token-ab-tasks.json (24 committed eval fixtures, six
authored single-crate tasks, six authored whole-repo tasks) the
harness test constructs both prompt surfaces exactly:

- Assembly arm: the exact first Boss planning round (Boss system
  prompt + assembled user prompt), text-edge blast radius only.
  One planning round, not a whole run; review rounds and
  coder-seat bytes are excluded, which favours Assembly.
- Direct arm: the expensive seat doing the task itself in one
  turn (same system prompt, task, a listing of every source file
  under the task root, and the needed files in full framed by
  path). Needed-file selection is oracle (no search rounds are
  charged), which favours the direct arm; reading needed files
  in full rather than excerpts favours Assembly on large files.

Completion bytes and pass/fail outcomes are not measured by this
runner and stay unknown; each task's outcome field states that.
Fixture-class aggregates are pinned in the test and stated in the
README; repo-class aggregates move with the repo and are printed
here for a dated restatement.

Usage: python3 eval/token_ab.py [--details]
"""

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--details", action="store_true", help="print every per-task row"
    )
    args = parser.parse_args()
    proc = subprocess.run(
        [
            "cargo",
            "test",
            "-p",
            "va-harness",
            "--lib",
            "boss_prompt_vs_direct_baseline_ab_measured",
            "--",
            "--nocapture",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    rows = []
    aggregates = []
    for line in (proc.stdout + proc.stderr).splitlines():
        if line.startswith("TOKEN_AB_AGG "):
            aggregates.append(line)
        elif line.startswith("TOKEN_AB "):
            rows.append(line)
    if args.details:
        for row in rows:
            print(row)
    for aggregate in aggregates:
        print(aggregate)
    losses = [row for row in rows if "assembly_loses=true" in row]
    print(f"tasks={len(rows)} assembly_losses={len(losses)}")
    if proc.returncode != 0:
        print("measurement test failed; full output follows", file=sys.stderr)
        print(proc.stdout[-4000:], file=sys.stderr)
        print(proc.stderr[-4000:], file=sys.stderr)
    return proc.returncode


if __name__ == "__main__":
    raise SystemExit(main())
