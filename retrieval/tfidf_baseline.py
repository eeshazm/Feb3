#!/usr/bin/env python3
"""
TF-IDF baseline. Ranks older questions for each query and saves the top 20
for the cross-encoder to rerank.

usage: python retrieval/tfidf_baseline.py --split val   (or --split test)
"""

import argparse
import json
import os
import sys

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from evaluation.metrics import first_correct_rank, summarize  # noqa: E402


def load(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="results")
    ap.add_argument("--topk", type=int, default=20)
    ap.add_argument("--split", choices=["val", "test"], default="test")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    recs = load(os.path.join(args.data, "records.jsonl"))
    queries = load(os.path.join(args.data, f"{args.split}_queries.jsonl"))

    ids = np.array([r["id"] for r in recs])
    dates = np.array([r["date"] or "" for r in recs])
    vec = TfidfVectorizer(token_pattern=r"[A-Za-z_][A-Za-z0-9_]+|<\w+>", sublinear_tf=True)
    X = vec.fit_transform([r["error_text"] for r in recs])

    rows, ranks = [], []
    for q in queries:
        sims = (vec.transform([q["query_text"]]) @ X.T).toarray().ravel()
        allowed = (dates <= q["date"]) & (ids != q["query_id"])   # only the past
        sims[~allowed] = -1
        order = np.argsort(-sims)
        n_allowed = int(allowed.sum())
        ranked = [int(i) for i in ids[order[:n_allowed]]]
        rank = first_correct_rank(ranked, q["correct_ids"])
        ranks.append(rank)
        rows.append({"query_id": q["query_id"], "rank": rank,
                     "top_ids": ranked[:args.topk],
                     "top_scores": [round(float(s), 4) for s in sims[order[:args.topk]]]})

    with open(os.path.join(args.out, f"tfidf_{args.split}_ranks.jsonl"), "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    m = summarize(ranks)
    m["correct_in_top_k"] = sum(1 for r in ranks if r is not None and r <= args.topk) / len(ranks)
    with open(os.path.join(args.out, f"tfidf_{args.split}_metrics.json"), "w") as f:
        json.dump(m, f, indent=2)

    print(f"TF-IDF baseline on {m['n']} {args.split} queries")
    for k, v in m.items():
        if k != "n":
            print(f"  {k:18s} {v:.3f}")


if __name__ == "__main__":
    main()