"""Category counts per processed dataset, and any records the error taxonomy cannot classify."""
import json
from collections import Counter
from pathlib import Path

PROC = Path(__file__).resolve().parent.parent / "data" / "processed"
for name in ["so_episodes", "episodes_train_dev", "episodes_test_user", "episodes_real"]:
    path = PROC / f"{name}.jsonl"
    if not path.exists():
        continue
    eps = [json.loads(l) for l in open(path)]
    other = [e for e in eps if e["category"] == "other"]
    print(f"{name}: {len(eps)} records, {dict(Counter(e['category'] for e in eps))}")
    for e in other[:5]:
        first = next((x for x in e["error_output"].splitlines() if x.strip()), "")
        print(f"   other | {e.get('root_cause') or e['lang']} | {first[:90]}")
