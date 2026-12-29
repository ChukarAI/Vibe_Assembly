#!/usr/bin/env python3
"""Measure orient file precision/recall on the committed corpus.

Tuning tasks may be inspected per task. Held-out tasks print aggregate
numbers only unless --heldout-details is passed after a matcher change
is frozen; never tune on held-out per-task failures and then report
the same set as held out.
"""
import argparse, concurrent.futures, json, os, subprocess, sys
from collections import defaultdict

def run_task(args, corpus, task):
    root = os.path.join(args.repos_root, corpus["repos"][task["repo"]]["path"])
    proc = subprocess.run(
        [args.binary, "orient", "--root", root, "--query", task["query"],
         "--budget-bytes", str(corpus["budget_bytes"]), "--json"],
        capture_output=True, text=True, timeout=300)
    if proc.returncode != 0:
        raise RuntimeError(f"{task['repo']} {task['query']!r}: {proc.stderr[:400]}")
    doc = json.loads(proc.stdout)
    revealed = doc["files_revealed"]
    hits = [f for f in revealed if f in task["correct"]]
    return {**task, "revealed": revealed, "tp": len(hits),
            "fp": len(revealed) - len(hits), "fn": len(task["correct"]) - len(hits),
            "confidence": doc["match_confidence"],
            "entries": [(e["file"], e["symbol"], e["reason"], e["match_strength"]) for e in doc["entries"]]}

def agg(rows):
    tp = sum(r["tp"] for r in rows); fp = sum(r["fp"] for r in rows); fn = sum(r["fn"] for r in rows)
    return tp, fp, fn

def line(label, rows):
    tp, fp, fn = agg(rows)
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    print(f"{label}: tasks={len(rows)} precision {tp}/{tp+fp} ({p:.3f}) recall {tp}/{tp+fn} ({r:.3f}) fp={fp} fn={fn}")
    return tp, fp, fn

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--binary", required=True)
    ap.add_argument("--corpus", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "orient-corpus.json"))
    ap.add_argument("--repos-root", default=None, help="parent directory holding the sibling repos")
    ap.add_argument("--split", choices=["tuning", "heldout", "all"], default="all")
    ap.add_argument("--details", action="store_true", help="per-task tuning details")
    ap.add_argument("--heldout-details", action="store_true",
                    help="per-task held-out details; only after the matcher change is frozen")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    corpus = json.load(open(args.corpus))
    if args.repos_root is None:
        # eval/ lives in the Assembly repo; siblings sit beside it.
        args.repos_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    tasks = [t for t in corpus["tasks"] if args.split in ("all", t["split"])]
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(lambda t: run_task(args, corpus, t), tasks))
    for split in ("tuning", "heldout"):
        part = [r for r in rows if r["split"] == split]
        if part:
            line(split, part)
            by = defaultdict(list)
            for r in part: by[r["repo"]].append(r)
            for repo in sorted(by): line(f"  {split}/{repo}", by[repo])
            by = defaultdict(list)
            for r in part: by[r["class"]].append(r)
            for cls in sorted(by): line(f"  {split}/class:{cls}", by[cls])
    if len(rows) > len([r for r in rows if r['split']=='tuning']):
        line("all", rows)
    for r in rows:
        if (r["split"] == "tuning" and args.details) or (r["split"] == "heldout" and args.heldout_details):
            print(f"[{r['split']}/{r['repo']}/{r['class']}] {r['query']} conf={r['confidence']} tp={r['tp']} fp={r['fp']} fn={r['fn']}")
            print(f"  correct={r['correct']}")
            print(f"  revealed={r['revealed']}")
    if args.out:
        json.dump(rows, open(args.out, "w"), indent=1)
    return 0

if __name__ == "__main__":
    sys.exit(main())
