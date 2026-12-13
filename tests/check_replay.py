"""Every replayed episode must fail first and succeed last (run after hook/replay_episodes.py)."""
import json, sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "hook"))
from parse_log import load_commands

rows = [r for r in load_commands() if r["cwd"] and "feb3_runs" in r["cwd"]]
truth = [json.loads(l) for l in open(ROOT / "data" / "raw" / "replay_truth.jsonl")]
by_dir = defaultdict(list)
for r in rows:
    by_dir[r["cwd"]].append(r)
bad = [t["root_cause"] for t in truth
       if not (by_dir[t["cwd"]] and any(r["exit_code"] != 0 for r in by_dir[t["cwd"]]) and by_dir[t["cwd"]][-1]["exit_code"] == 0)]
empty = sum(1 for r in rows if r["exit_code"] != 0 and not r["output"])
print(f"{len(truth)} episodes, {len(truth) - len(bad)} fail-then-succeed, {empty} failures with empty output")
print("problems:", bad or "none")
