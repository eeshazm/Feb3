#!/usr/bin/env python3
"""
Split data by date (70/10/20 train/val/test) and build training pairs.

usage: python data_prep/make_pairs.py --input scraper/so_records.jsonl
outputs go to data/
"""

import argparse
import csv
import json
import os
import random

from sklearn.feature_extraction.text import TfidfVectorizer

random.seed(42)


def load(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="scraper/so_records.jsonl")
    ap.add_argument("--out", default="data")
    ap.add_argument("--test-frac", type=float, default=0.2)
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--extra-easy", type=int, default=2)
    ap.add_argument("--hard-negs", type=int, default=2)
    ap.add_argument("--easy-negs", type=int, default=1)
    ap.add_argument("--handcheck", type=int, default=60)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    # 1. keep questions with error text
    recs = {r["id"]: r for r in load(args.input) if r.get("error_text")}
    print(f"questions with error text: {len(recs)}")

    # 2. group by cause: group id = the original's id
    group = {}
    for r in recs.values():
        if r["role"] == "original":
            group.setdefault(r["id"], r["id"])
    dups = []
    for r in recs.values():
        if r["role"] != "duplicate":
            continue
        origs = [o for o in r["duplicate_of"] if o in recs]
        if not origs:
            continue                      # original has no error text -> unusable
        r["_origs"] = origs
        group[r["id"]] = origs[0]
        for o in origs:
            group.setdefault(o, origs[0])
        dups.append(r)
    for rid in recs:                      # anything left is its own group
        group.setdefault(rid, rid)
    print(f"usable duplicates: {len(dups)}")

    # 3. split duplicates by date: oldest -> train, then val, newest -> test
    dups.sort(key=lambda r: (r["date"] or "", r["id"]))
    n_test = int(len(dups) * args.test_frac)
    n_val = int(len(dups) * args.val_frac)
    train_dups = dups[:-(n_test + n_val)]
    val_dups = dups[-(n_test + n_val):-n_test]
    test_dups = dups[-n_test:]
    held_out = {r["id"] for r in val_dups + test_dups}
    print(f"train duplicates: {len(train_dups)}  val queries: {len(val_dups)}  "
          f"test queries: {len(test_dups)}")
    print(f"val period starts: {val_dups[0]['date']}   test period starts: {test_dups[0]['date']}")

    # 4. val/test queries and their correct answers
    members = {}
    for rid, g in group.items():
        members.setdefault(g, []).append(rid)

    def query_rows(qs):
        rows = []
        for q in qs:
            correct = {o for o in q["_origs"]}
            correct |= {m for m in members[group[q["id"]]]
                        if m != q["id"] and (recs[m]["date"] or "") <= (q["date"] or "")}
            rows.append({"query_id": q["id"], "date": q["date"],
                         "query_text": q["error_text"], "correct_ids": sorted(correct)})
        return rows

    val_rows, test_rows = query_rows(val_dups), query_rows(test_dups)

    # records pool (everything with error text)
    write_jsonl(os.path.join(args.out, "records.jsonl"),
                [{"id": r["id"], "date": r["date"], "title": r["title"], "tags": r["tags"],
                  "error_text": r["error_text"], "fix": r["fix"], "link": r["link"],
                  "group": group[r["id"]]}
                 for r in recs.values()])
    write_jsonl(os.path.join(args.out, "val_queries.jsonl"), val_rows)
    write_jsonl(os.path.join(args.out, "test_queries.jsonl"), test_rows)

    # 5. training pairs (val and test queries are never used)
    pool_ids = [rid for rid in recs if rid not in held_out]
    texts = [recs[rid]["error_text"] for rid in pool_ids]
    vec = TfidfVectorizer(token_pattern=r"[A-Za-z_][A-Za-z0-9_]+|<\w+>", sublinear_tf=True)
    X = vec.fit_transform(texts)
    row_of = {rid: i for i, rid in enumerate(pool_ids)}

    pairs = []
    for d in train_dups:
        a = d["error_text"]
        for o in d["_origs"]:
            pairs.append({"a": a, "b": recs[o]["error_text"], "label": 1, "kind": "positive"})
        g = group[d["id"]]
        sims = (X[row_of[d["id"]]] @ X.T).toarray().ravel()
        hard = []
        for i in sims.argsort()[::-1]:
            cid = pool_ids[i]
            if group[cid] != g:
                hard.append(cid)
            if len(hard) == args.hard_negs:
                break
        for cid in hard:
            pairs.append({"a": a, "b": recs[cid]["error_text"], "label": 0, "kind": "hard_negative"})
        for kind, count in (("easy_negative", args.easy_negs), ("easy_extra", args.extra_easy)):
            added = 0
            while added < count:
                cid = random.choice(pool_ids)
                if group[cid] != g:
                    pairs.append({"a": a, "b": recs[cid]["error_text"], "label": 0, "kind": kind})
                    added += 1
    random.shuffle(pairs)
    write_jsonl(os.path.join(args.out, "train_pairs.jsonl"), pairs)
    kinds = {k: sum(p["kind"] == k for p in pairs)
             for k in ("positive", "hard_negative", "easy_negative", "easy_extra")}
    print(f"training pairs: {len(pairs)}  {kinds}")

    # 6. hand-check sheet: one row per sampled test query + one of its correct answers
    sample = random.sample(test_rows, min(args.handcheck, len(test_rows)))
    with open(os.path.join(args.out, "handcheck.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["query_id", "match_id", "query_link", "match_link",
                    "query_error", "match_error", "same_cause_A", "same_cause_B", "notes"])
        for t in sample:
            m = t["correct_ids"][0]
            w.writerow([t["query_id"], m, recs[t["query_id"]]["link"], recs[m]["link"],
                        t["query_text"][:600], recs[m]["error_text"][:600], "", "", ""])
    print(f"hand-check sheet: {len(sample)} rows -> {os.path.join(args.out, 'handcheck.csv')}")


if __name__ == "__main__":
    main()