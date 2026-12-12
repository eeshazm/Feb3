#!/usr/bin/env python3
"""
Cross-encoder reranker. Reranks TF-IDF's top 20, before and after fine-tuning.

quick check: python retrieval/cross_encoder.py --split val --limit-queries 5 --limit-pairs 64 --epochs 1
val:         python retrieval/cross_encoder.py --split val --negatives hard --epochs 3
test:        python retrieval/cross_encoder.py --split test --negatives hard --epochs 2
"""

import argparse
import json
import os
import random
import sys
import time

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from evaluation.metrics import first_correct_rank, summarize  # noqa: E402

random.seed(42)
torch.manual_seed(42)


def load(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


# ------------------------------------------------------------------ scoring
@torch.no_grad()
def score_pairs(model, tok, pairs, max_len, batch_size=32):
    """Return one score per (text_a, text_b) pair. Higher = more likely same cause."""
    model.eval()
    scores = []
    for i in range(0, len(pairs), batch_size):
        batch = pairs[i:i + batch_size]
        enc = tok([a for a, _ in batch], [b for _, b in batch],
                  truncation=True, max_length=max_len, padding=True, return_tensors="pt")
        logits = model(**enc).logits.squeeze(-1)
        scores.extend(logits.tolist())
    return scores


def rerank(model, tok, queries, text_of, tfidf_top, max_len, tag, out_dir):
    """Re-rank TF-IDF's top candidates for every query and save ranks + metrics."""
    start = time.time()
    rows, ranks = [], []
    for n, q in enumerate(queries, 1):
        cands = tfidf_top[q["query_id"]]
        scores = score_pairs(model, tok, [(q["query_text"], text_of[c]) for c in cands], max_len)
        order = sorted(range(len(cands)), key=lambda i: -scores[i])
        ranked = [cands[i] for i in order]
        rank = first_correct_rank(ranked, q["correct_ids"])
        ranks.append(rank)
        rows.append({"query_id": q["query_id"], "rank": rank, "top_ids": ranked,
                     "top_scores": [round(scores[i], 4) for i in order]})
        if n % 20 == 0:
            print(f"  [{tag}] {n}/{len(queries)} queries scored ({time.time() - start:.0f}s)")

    with open(os.path.join(out_dir, f"ce_{tag}_ranks.jsonl"), "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    m = summarize(ranks)
    with open(os.path.join(out_dir, f"ce_{tag}_metrics.json"), "w") as f:
        json.dump(m, f, indent=2)
    print(f"\nCross-encoder ({tag}) on {m['n']} queries, {time.time() - start:.0f}s")
    for k, v in m.items():
        if k != "n":
            print(f"  {k:10s} {v:.3f}")
    return m


# ------------------------------------------------------------------ training
def train(model, tok, pairs, epochs, batch_size, optimizer, max_len):
    """Teach the model: label 1 pairs should score high, label 0 pairs low."""
    model.train()
    loss_fn = torch.nn.BCEWithLogitsLoss()
    steps_per_epoch = (len(pairs) + batch_size - 1) // batch_size
    start = time.time()
    for epoch in range(1, epochs + 1):
        random.shuffle(pairs)
        total = 0.0
        for step in range(steps_per_epoch):
            batch = pairs[step * batch_size:(step + 1) * batch_size]
            enc = tok([p["a"] for p in batch], [p["b"] for p in batch],
                      truncation=True, max_length=max_len, padding=True, return_tensors="pt")
            labels = torch.tensor([float(p["label"]) for p in batch])
            logits = model(**enc).logits.squeeze(-1)
            loss = loss_fn(logits, labels)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            total += loss.item()
            if (step + 1) % 20 == 0 or step + 1 == steps_per_epoch:
                print(f"  epoch {epoch}/{epochs}  step {step + 1}/{steps_per_epoch}  "
                      f"avg loss {total / (step + 1):.4f}  ({time.time() - start:.0f}s)")


# ------------------------------------------------------------------ main
KINDS = {"hard": {"positive", "hard_negative", "easy_negative"},
         "random": {"positive", "easy_negative", "easy_extra"}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--results", default="results")
    ap.add_argument("--model", default="cross-encoder/ms-marco-MiniLM-L6-v2")
    ap.add_argument("--split", choices=["val", "test"], required=True)
    ap.add_argument("--negatives", choices=["hard", "random"], default="hard")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--max-len", type=int, default=256)
    ap.add_argument("--limit-queries", type=int, default=0, help="quick test: only this many queries")
    ap.add_argument("--limit-pairs", type=int, default=0, help="quick test: only this many training pairs")
    ap.add_argument("--skip-pretrained", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.results, exist_ok=True)

    text_of = {r["id"]: r["error_text"] for r in load(os.path.join(args.data, "records.jsonl"))}
    queries = load(os.path.join(args.data, f"{args.split}_queries.jsonl"))
    tfidf_top = {r["query_id"]: r["top_ids"]
                 for r in load(os.path.join(args.results, f"tfidf_{args.split}_ranks.jsonl"))}
    pairs = [p for p in load(os.path.join(args.data, "train_pairs.jsonl"))
             if p["kind"] in KINDS[args.negatives]]
    if args.limit_queries:
        queries = queries[:args.limit_queries]
    if args.limit_pairs:
        pairs = pairs[:args.limit_pairs]
    print(f"{len(queries)} {args.split} queries, {len(pairs)} training pairs "
          f"({args.negatives} negatives), {len(next(iter(tfidf_top.values())))} candidates per query")

    print(f"Loading {args.model} (downloads ~90 MB the first time)")
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(args.model)

    def evaluate(tag):
        rerank(model, tok, queries, text_of, tfidf_top, args.max_len,
               f"{args.split}_{tag}", args.results)

    if not args.skip_pretrained:
        print("\n== Pretrained model, no training ==")
        evaluate("pretrained")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    for epoch in range(1, args.epochs + 1):
        print(f"\n== Training epoch {epoch}/{args.epochs} ==")
        train(model, tok, pairs, 1, args.batch_size, optimizer, args.max_len)
        # val: score every epoch to pick #epochs. test: only score the final model
        if args.split == "val" or epoch == args.epochs:
            evaluate(f"{args.negatives}_ep{epoch}")

    save_to = os.path.join("models", f"ce_{args.negatives}")
    os.makedirs(save_to, exist_ok=True)
    model.save_pretrained(save_to)
    tok.save_pretrained(save_to)
    print(f"\nSaved model to {save_to}")


if __name__ == "__main__":
    main()