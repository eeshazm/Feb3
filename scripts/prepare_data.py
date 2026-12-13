import datetime, hashlib, json, re, sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scraper"))
from scrape_stackoverflow import get_error_type, get_lang, CATEGORY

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

def so_as_episode(eid, cause, lang, title, error, code, text, fix_desc="", fix_code="", role="query"):
    err = error if len((error or "").strip()) >= 15 else f"{title}\n{text}"
    ext = ".py" if lang == "python" else ".c"
    return tag(dict(id=eid, source="so_duplicates", role=role, developer=None, lang=lang, cmd="", exit_code=None,
                    error_output=scrub(err)[:3000], code={f"snippet{ext}": scrub(code)[:3000]}, recent_cmds=[],
                    repo=None, branch=None, fix_desc=fix_desc, fix_code=fix_code, root_cause=cause,
                    has_error_block=len((error or "").strip()) >= 15, timestamp="", split="test"))


def process_so_dup(split, require_error_block, exclude=()):
    origs = {o["id"]: o for o in read(RAW / "so_originals.jsonl")}
    pairs = [p for p in read(RAW / "so_duplicate_pairs.jsonl") if split_of(p["orig_id"]) == split and p["orig_id"] in origs]
    drop = Counter()
    queries, seen = [], set()
    for p in pairs:
        o = origs[p["orig_id"]]
        if o["lang"] not in LANGS: drop["out_of_scope_lang"] += 1; continue
        if require_error_block and len((p["dup_error_text"] or "").strip()) < 15:
            drop["query_without_error_block"] += 1; continue
        if p["dup_id"] in seen: drop["duplicate_query"] += 1; continue
        if f"sodup{p['dup_id']}" in exclude: drop["also_in_test"] += 1; continue
        seen.add(p["dup_id"])
        queries.append(so_as_episode(f"sodup{p['dup_id']}", f"so{p['orig_id']}", get_lang([p["tag"]], ""), p["dup_title"],
                                     p["dup_error_text"], p["dup_code"], p["dup_text"]))
    used = {q["root_cause"] for q in queries}
    history = [so_as_episode(f"so{o['id']}", f"so{o['id']}", o["lang"], o["title"], o["error_text"], o["code"],
                             o["question_text"], o["fix_text"], o["fix_code"], role="history")
               for o in origs.values() if split_of(o["id"]) == split and o["lang"] in LANGS]
    name = "so_dup_test.jsonl" if split == "val" else "so_dup_train.jsonl"
    write(OUT / name, history + queries)
    return history, queries, dict(drop), len(used)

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
    frozen = OUT / "so_dup_test_frozen.jsonl"
    if frozen.exists():
        rows = read(frozen)
        so_hist = [r for r in rows if r["role"] == "history"]
        so_q = [r for r in rows if r["role"] == "query"]
        so_drop2, n_used = {"frozen": len(so_q)}, len({q["root_cause"] for q in so_q})
        write(OUT / "so_dup_test.jsonl", rows)
    else:
        so_hist, so_q, so_drop2, n_used = process_so_dup("val", require_error_block=True)
    tr_hist, tr_q, tr_drop, _ = process_so_dup("train", require_error_block=True, exclude={q["id"] for q in so_q})
    print(f"so_dup_train: {len(tr_q)} duplicate questions, {len(tr_hist)} originals, dropped {tr_drop}")
    print(f"so_episodes: {len(so)} kept, dropped {so_drop}")
    print(f"  split {dict(Counter(e['split'] for e in so))}")
    print(f"so_pairs: {len(pairs)} kept, dropped {p_drop}, split {dict(Counter(p['split'] for p in pairs))}")
    print(f"so_dup_test: {len(so_q)} queries against {len(so_hist)} originals "
          f"({n_used} originals are correct answers), dropped {so_drop2}, "
          f"{sum(h['has_error_block'] for h in so_hist)} originals with an error block")
    for n, eps in [("train_dev", train), ("test_user", test), ("real", real)]:
        print(f"{n}: {len(eps)}, split {dict(Counter(e['split'] for e in eps))}, other={sum(e['category'] == 'other' for e in eps)}")


if __name__ == "__main__":
    main()