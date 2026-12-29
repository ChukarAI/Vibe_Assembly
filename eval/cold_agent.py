#!/usr/bin/env python3
"""Measure what a cold agent pays to reach the needed files (wave 524).

Protocol, exactly the shipped guidance, per task:

1. `explore --budget-bytes 2000 --json` (the README example).
2. On `light_entry`, one direct-read round: the agent reads every
   indexable source file in the tree (the surface says to read the
   few source files directly), charged at their on-disk bytes.
3. On `orient`, `orient --budget-bytes 4000 --json` (the corpus
   budget and the explore document's own stated next step), then
   expansion rounds carrying `seen_ids`/`spent_bytes`/`step`
   verbatim while `next_action` is `expand` and a correct file is
   still unrevealed.

A round's prompt bytes are the actual JSON document bytes the agent
receives (stdout), not the receipt basis inside it; the receipt
cumulative is recorded beside it so the envelope gap is visible.
A forced guess is a correct file still unrevealed when the surface
stops (`cut_slice`/`budget_exhausted`/light read), or a round whose
`next_action` is missing or outside the stated vocabulary: at that
point the agent must invent a path or grep outside the surface.

Tasks: the committed orient corpus (eval/orient-corpus.json) over
Assembly and Local (large) and Router and Radar (medium), plus the
24 eval fixture seeds (small), whose correct files are the seed
paths the fixture task text states, falling back to the seed's
Rust sources when the task states none. Held-out corpus tasks are
reported aggregate-only, as in eval/orient_corpus.py; `--details`
prints tuning and small rows only.
"""
import argparse, concurrent.futures, json, os, re, subprocess, sys
from collections import defaultdict

EXPLORE_BUDGET = 2000
ORIENT_BUDGET = 4000
MAX_ORIENT_STEPS = 20
SIZE_CLASS = {"assembly": "large", "local": "large",
              "router": "medium", "radar": "medium"}
INDEXABLE = {".rs", ".ts", ".tsx", ".js", ".jsx", ".py", ".go",
             ".toml", ".md", ".kt", ".kts"}
EXPLORE_ACTIONS = {"orient", "light_entry", "raise_budget", "inspect"}
ORIENT_ACTIONS = {"expand", "cut_slice", "budget_exhausted"}


def run_json(binary, argv):
    proc = subprocess.run([binary] + argv, capture_output=True,
                          timeout=600)
    if proc.returncode != 0:
        raise RuntimeError(f"{argv}: {proc.stderr.decode(errors='replace')[:400]}")
    return json.loads(proc.stdout), len(proc.stdout)


def direct_read_bytes(root):
    """Bytes of every indexable source file under root, the light
    read the explore document directs a small workspace to."""
    total = 0
    files = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames
                       if d not in (".git", "target", "node_modules")
                       and not d.startswith(".")]
        for name in filenames:
            if os.path.splitext(name)[1] in INDEXABLE:
                path = os.path.join(dirpath, name)
                total += os.path.getsize(path)
                files.append(os.path.relpath(path, root))
    return total, sorted(files)


def measure(binary, root, query, correct):
    correct = list(correct)
    rounds = []
    forced = 0
    doc, nbytes = run_json(binary, ["explore", "--root", root,
                                    "--budget-bytes", str(EXPLORE_BUDGET),
                                    "--json"])
    rounds.append({"surface": "explore", "bytes": nbytes,
                   "next_action": doc.get("next_action")})
    if doc.get("next_action") not in EXPLORE_ACTIONS:
        forced += 1
    revealed = set()
    receipt_cumulative = 0
    if doc.get("next_action") == "light_entry":
        read_bytes, files = direct_read_bytes(root)
        rounds.append({"surface": "direct_read", "bytes": read_bytes,
                       "next_action": None})
        revealed = set(files)
    elif doc.get("next_action") == "orient":
        seen_ids, spent, step = [], 0, 0
        while step <= MAX_ORIENT_STEPS:
            argv = ["orient", "--root", root, "--query", query,
                    "--budget-bytes", str(ORIENT_BUDGET),
                    "--step", str(step), "--json"]
            if step > 0:
                argv += ["--spent-bytes", str(spent)]
                for seen in seen_ids:
                    argv += ["--seen-id", seen]
            odoc, obytes = run_json(binary, argv)
            rounds.append({"surface": f"orient_step{step}",
                           "bytes": obytes,
                           "next_action": odoc.get("next_action")})
            if odoc.get("next_action") not in ORIENT_ACTIONS:
                forced += 1
            revealed.update(odoc["files_revealed"])
            receipt_cumulative = odoc["receipt"]["cumulative_bytes"]
            if all(f in revealed for f in correct):
                break
            if odoc.get("next_action") != "expand":
                break
            seen_ids = odoc["seen_ids"]
            spent = odoc["receipt"]["cumulative_bytes"]
            step += 1
    missing = [f for f in correct if f not in revealed]
    forced += len(missing)
    return {
        "rounds": len(rounds),
        "round_detail": rounds,
        "prompt_bytes": sum(r["bytes"] for r in rounds),
        "explore_bytes": rounds[0]["bytes"],
        "orient_bytes": sum(r["bytes"] for r in rounds
                            if r["surface"].startswith("orient")),
        "receipt_cumulative": receipt_cumulative,
        "forced_guesses": forced,
        "missing": missing,
        "success": not missing,
        "explore_total_files": doc["total_files"],
        "explore_total_symbols": doc["total_symbols"],
        "workspace_scale": doc["workspace_scale"],
    }


def fixture_tasks(eval_dir):
    tasks = []
    fixtures = os.path.join(eval_dir, "fixtures")
    for name in sorted(os.listdir(fixtures)):
        fixture = os.path.join(fixtures, name, "fixture.json")
        seed = os.path.join(fixtures, name, "seed")
        if not (os.path.isfile(fixture) and os.path.isdir(seed)):
            continue
        doc = json.load(open(fixture))
        seed_files = []
        for dirpath, _dirnames, filenames in os.walk(seed):
            for filename in filenames:
                seed_files.append(os.path.relpath(
                    os.path.join(dirpath, filename), seed))
        stated = [f for f in seed_files
                  if f in doc["task"] and not f.endswith("Cargo.toml")]
        correct = stated or sorted(f for f in seed_files
                                   if f.endswith(".rs"))
        tasks.append({"split": "small", "repo": f"fixture:{name}",
                      "size_class": "small", "query": doc["task"],
                      "correct": correct, "root": seed})
    return tasks


def aggregate(label, rows):
    if not rows:
        return
    n = len(rows)
    print(f"{label}: tasks={n} success={sum(r['success'] for r in rows)}/{n} "
          f"rounds={sum(r['rounds'] for r in rows)} "
          f"(mean {sum(r['rounds'] for r in rows)/n:.2f}) "
          f"prompt_bytes={sum(r['prompt_bytes'] for r in rows)} "
          f"(mean {sum(r['prompt_bytes'] for r in rows)/n:.0f}) "
          f"explore_bytes={sum(r['explore_bytes'] for r in rows)} "
          f"orient_bytes={sum(r['orient_bytes'] for r in rows)} "
          f"receipt_cumulative={sum(r['receipt_cumulative'] for r in rows)} "
          f"forced_guesses={sum(r['forced_guesses'] for r in rows)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--binary", required=True)
    ap.add_argument("--corpus", default=os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "orient-corpus.json"))
    ap.add_argument("--repos-root", default=None,
                    help="parent directory holding the sibling repos")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--details", action="store_true",
                    help="per-task tuning and small rows only")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    eval_dir = os.path.dirname(os.path.abspath(__file__))
    if args.repos_root is None:
        args.repos_root = os.path.dirname(os.path.dirname(eval_dir))
    corpus = json.load(open(args.corpus))
    tasks = []
    for task in corpus["tasks"]:
        root = os.path.join(args.repos_root,
                            corpus["repos"][task["repo"]]["path"])
        tasks.append({**task, "size_class": SIZE_CLASS[task["repo"]],
                      "root": root})
    tasks += fixture_tasks(eval_dir)

    def one(task):
        return {**task, **measure(args.binary, task["root"],
                                  task["query"], task["correct"])}

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(one, tasks))
    for size in ("small", "medium", "large"):
        aggregate(size, [r for r in rows if r["size_class"] == size])
    for split in ("tuning", "heldout"):
        aggregate(split, [r for r in rows if r["split"] == split])
    aggregate("all", rows)
    by_repo = defaultdict(list)
    for row in rows:
        if not row["repo"].startswith("fixture:"):
            by_repo[row["repo"]].append(row)
    for repo in sorted(by_repo):
        aggregate(f"  repo:{repo}", by_repo[repo])
        first = by_repo[repo][0]
        print(f"    indexed_files={first['explore_total_files']} "
              f"indexed_symbols={first['explore_total_symbols']} "
              f"scale={first['workspace_scale']}")
    small = [r for r in rows if r["size_class"] == "small"]
    if small:
        print(f"  small scales: "
              f"{ {s: sum(1 for r in small if r['workspace_scale'] == s) for s in ('small', 'standard')} }")
    if args.details:
        for row in rows:
            if row["split"] == "heldout":
                continue
            print(f"[{row['size_class']}/{row['repo']}] "
                  f"rounds={row['rounds']} bytes={row['prompt_bytes']} "
                  f"forced={row['forced_guesses']} "
                  f"missing={row['missing']} query={row['query'][:80]!r}")
    if args.out:
        json.dump(rows, open(args.out, "w"), indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
