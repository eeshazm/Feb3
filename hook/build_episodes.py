import argparse, datetime, json, platform, sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "hook"))
sys.path.insert(0, str(ROOT / "scraper"))
from parse_log import load_commands
from scrape_stackoverflow import get_error_type, CATEGORY

HOME = str(Path.home())


def scrub(t):
    return (t or "").replace(HOME, "~")


def build(rows, truth, developer):
    rows = sorted(rows, key=lambda r: r["start"])
    pos = {id(r): i for i, r in enumerate(rows)}
    by_dir = defaultdict(list)
    for r in rows:
        by_dir[r["cwd"]].append(r)
    episodes, skipped = [], defaultdict(int)
    for t in truth:
        rs = by_dir.get(t["cwd"], [])
        fails = [r for r in rs if r["exit_code"] != 0]
        if not fails:
            skipped["never_failed"] += 1; continue
        if rs[-1]["exit_code"] != 0:
            skipped["never_fixed"] += 1; continue
        first = fails[0]
        if not first["output"]:
            skipped["no_output"] += 1; continue
        i = pos[id(first)]
        recent = [r["cmd"] for r in rows[max(0, i - 3):i]]
        etype = get_error_type(first["output"])
        episodes.append(dict(
            id=t["id"], source="replay", developer=developer, machine=platform.system().lower(),
            lang=t["lang"], cmd=first["cmd"], exit_code=first["exit_code"],
            error_output=scrub(first["output"]), code=t["code"],
            recent_cmds=[scrub(c) for c in recent], repo=Path(t["cwd"]).parent.name, branch=first["branch"],
            fix_desc=t["fix_desc"], fix_diff=t["fix_diff"], fix_cmd=t["fix_cmd"], fixed_code=t["fixed_code"],
            root_cause=t["root_cause"], error_type=etype, category=CATEGORY.get(etype, "other"),
            attempts=len(fails),
            timestamp=datetime.datetime.fromtimestamp(first["start"]).isoformat(timespec="seconds")))
    return episodes, dict(skipped)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--truth", default=str(ROOT / "data" / "raw" / "replay_truth.jsonl"))
    ap.add_argument("--out", default=str(ROOT / "data" / "processed" / "episodes_real.jsonl"))
    ap.add_argument("--developer", default="parnavi")
    a = ap.parse_args()
    truth = [json.loads(l) for l in open(a.truth)]
    episodes, skipped = build(load_commands(), truth, a.developer)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w") as f:
        for e in episodes:
            f.write(json.dumps(e) + "\n")
    print(f"{len(episodes)} episodes -> {a.out}  (skipped: {skipped or 'none'})")


if __name__ == "__main__":
    main()