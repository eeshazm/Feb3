#!/usr/bin/env python3
"""
Score fusion: combine TF-IDF and cross-encoder scores on the same top-20 candidates.
fused = w * ce + (1 - w) * tfidf  (both min-max scaled per query). w is picked on val only.

usage: python evaluation/fusion.py --ce random_ep3
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from evaluation.metrics import first_correct_rank, summarize  # noqa: E402

RESULTS = "results"


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return {r["query_id"]: r for r in map(json.loads, f)}


def scaled(ids, scores):
    lo, hi = min(scores), max(scores)
    return {i: (s - lo) / (hi - lo) if hi > lo else 0.0 for i, s in zip(ids, scores)}


def fuse(tfidf, ce, correct, w):
    ranks, rows = [], []
    for qid, t in tfidf.items():
        ts = scaled(t["top_ids"], t["top_scores"])
        cs = scaled(ce[qid]["top_ids"], ce[qid]["top_scores"])
        fused = {i: w * cs[i] + (1 - w) * ts[i] for i in t["top_ids"]}
        ranked = sorted(fused, key=lambda i: -fused[i])
        rank = first_correct_rank(ranked, correct[qid])
        ranks.append(rank)
        rows.append({"query_id": qid, "rank": rank, "top_ids": ranked})
    return ranks, rows


def run(split, ce_tag):
    tfidf = load_jsonl(os.path.join(RESULTS, f"tfidf_{split}_ranks.jsonl"))
    ce = load_jsonl(os.path.join(RESULTS, f"ce_{split}_{ce_tag}_ranks.jsonl"))
    with open(os.path.join("data", f"{split}_queries.jsonl"), encoding="utf-8") as f:
        correct = {q["query_id"]: q["correct_ids"] for q in map(json.loads, f)}
    return tfidf, ce, correct


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ce", default="random_ep3", help="which fine-tuned run, e.g. random_ep3")
    args = ap.parse_args()

    # 1. pick w on val
    tfidf, ce, correct = run("val", args.ce)
    print("w (0 = TF-IDF only, 1 = cross-encoder only) on val:")
    best_w, best_mrr = None, -1
    for w in [x / 10 for x in range(11)]:
        m = summarize(fuse(tfidf, ce, correct, w)[0])
        print(f"  w={w:.1f}  top1 {m['top1']:.3f}  recall@5 {m['recall@5']:.3f}  mrr {m['mrr']:.3f}")
        if m["mrr"] > best_mrr:
            best_w, best_mrr = w, m["mrr"]
    print(f"best on val: w={best_w:.1f} (mrr {best_mrr:.3f})")

    # 2. apply that w to val and test, save ranks for compare.py
    for split in ("val", "test"):
        tfidf, ce, correct = run(split, args.ce)
        ranks, rows = fuse(tfidf, ce, correct, best_w)
        with open(os.path.join(RESULTS, f"fusion_{split}_ranks.jsonl"), "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
    print("saved results/fusion_val_ranks.jsonl and fusion_test_ranks.jsonl")
    print("now run: python evaluation/compare.py --split test")


if __name__ == "__main__":
    main()