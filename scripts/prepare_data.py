import datetime, hashlib, json, re, sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scraper"))
from scrape_stackoverflow import get_error_type, CATEGORY

RAW, OUT = ROOT / "data" / "raw", ROOT / "data" / "processed"
LANGS = ("c", "cpp", "cuda", "python")


def scrub(t):
    return re.sub(r"/(Users|home)/[^/\s]+", "~", t or "")


def split_of(key, val_frac=0.1):
    h = int(hashlib.md5(str(key).encode()).hexdigest(), 16) % 1000
    return "val" if h < val_frac * 1000 else "train"


def norm_key(t):
    t = re.sub(r"0x[0-9a-fA-F]+|\d+", "N", t)
    t = re.sub(r"\S+/", "", t)
    return re.sub(r"\s+", " ", t).strip()[:300]


def read(p):
    return [json.loads(l) for l in open(p) if l.strip()]


def write(p, rows):
    with open(p, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def tag(e):
    e["error_type"] = get_error_type(e["error_output"])
    e["category"] = CATEGORY.get(e["error_type"], "other")
    return e


def process_so():
    eps, seen_ids, seen_err = [], set(), set()
    dropped = Counter()
    for r in read(RAW / "so_questions.jsonl"):
        k = norm_key(r["error_text"])
        if r["id"] in seen_ids: dropped["duplicate_id"] += 1; continue
        if r["lang"] not in LANGS: dropped["out_of_scope_lang"] += 1; continue
        if len(r["error_text"].strip()) < 15: dropped["error_too_short"] += 1; continue
        if k in seen_err: dropped["near_duplicate_error"] += 1; continue
        seen_ids.add(r["id"]); seen_err.add(k)
        eps.append(tag(dict(
            id=f"so{r['id']}", source="stackoverflow", developer=None, lang=r["lang"],
            cmd="", exit_code=None, error_output=scrub(r["error_text"]), code=scrub(r["code"]),
            recent_cmds=[], repo=None, branch=None,
            fix_desc=r["verified_fix"], fix_diff="", other_fixes=r["other_fixes"], root_cause=None,
            timestamp=datetime.datetime.fromtimestamp(r["creation_date"], datetime.timezone.utc).isoformat(timespec="minutes"),
            title=r["title"], url=r["url"], score=r["score"], license=r["license"], split=split_of(r["id"]))))
    write(OUT / "so_episodes.jsonl", eps)

    pairs, pdrop = [], Counter()
    for p in read(RAW / "so_duplicate_pairs.jsonl"):
        query = "\n".join(x for x in [p["dup_title"], p["dup_error_text"], p["dup_text"]] if x).strip()
        if len(query) < 20: pdrop["query_too_short"] += 1; continue
        pairs.append(dict(dup_id=p["dup_id"], orig_id=p["orig_id"], query=scrub(query)[:3000],
                          orig_title=p["orig_title"], tag=p["tag"], url=p["url"], split=split_of(p["orig_id"])))
    write(OUT / "so_pairs.jsonl", pairs)
    return eps, dict(dropped), pairs, dict(pdrop)


def process_episodes(name, source, val_frac=0.0):
    path = OUT / name
    eps = sorted(read(path), key=lambda e: e["timestamp"])
    cut = int(len(eps) * (1 - val_frac))
    for i, e in enumerate(eps):
        e["source"] = source
        e["error_output"] = scrub(e["error_output"])
        tag(e)
        e["split"] = "test" if source != "generated_train" else ("train" if i < cut else "val")
    write(path, eps)
    return eps


def main():
    so, so_drop, pairs, p_drop = process_so()
    train = process_episodes("episodes_train_dev.jsonl", "generated_train", val_frac=0.2)
    test = process_episodes("episodes_test_user.jsonl", "generated_test")
    real = process_episodes("episodes_real.jsonl", "replay")
    print(f"so_episodes: {len(so)} kept, dropped {so_drop}")
    print(f"  split {dict(Counter(e['split'] for e in so))}")
    print(f"so_pairs: {len(pairs)} kept, dropped {p_drop}, split {dict(Counter(p['split'] for p in pairs))}")
    for n, eps in [("train_dev", train), ("test_user", test), ("real", real)]:
        print(f"{n}: {len(eps)}, split {dict(Counter(e['split'] for e in eps))}, other={sum(e['category'] == 'other' for e in eps)}")


if __name__ == "__main__":
    main()