#!/usr/bin/env python3
"""
Results table + McNemar's test for all methods on one split (chart for test).

usage: python evaluation/compare.py --split val   (or --split test)
"""

import argparse
import glob
import json
import os
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from evaluation.metrics import mcnemar, summarize  # noqa: E402

RESULTS = "results"
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]  # validated order
KS = [1, 5, 10, 20]


def load_ranks(path):
    with open(path, encoding="utf-8") as f:
        return {r["query_id"]: r["rank"] for r in map(json.loads, f) if r}


def find_methods(split):
    """Return [(label, ranks)] in a fixed order: TF-IDF, pretrained, then fine-tuned runs."""
    found = []
    tfidf = os.path.join(RESULTS, f"tfidf_{split}_ranks.jsonl")
    if os.path.exists(tfidf):
        found.append(("TF-IDF", load_ranks(tfidf)))
    pre = os.path.join(RESULTS, f"ce_{split}_pretrained_ranks.jsonl")
    if os.path.exists(pre):
        found.append(("CE pretrained", load_ranks(pre)))
    for path in sorted(glob.glob(os.path.join(RESULTS, f"ce_{split}_*_ep*_ranks.jsonl"))):
        m = re.search(rf"ce_{split}_(\w+)_ep(\d+)_ranks", os.path.basename(path))
        found.append((f"CE fine-tuned ({m.group(1)} negs, {m.group(2)} ep)", load_ranks(path)))
    fusion = os.path.join(RESULTS, f"fusion_{split}_ranks.jsonl")
    if os.path.exists(fusion):
        found.append(("Fusion (TF-IDF + CE)", load_ranks(fusion)))
    return found


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["val", "test"], default="test")
    args = ap.parse_args()

    methods = find_methods(args.split)
    if not methods:
        sys.exit(f"No results/*_{args.split}_ranks.jsonl files found. Run the models first.")
    common = sorted(set.intersection(*(set(r) for _, r in methods)))
    table = [(label, summarize([r[q] for q in common], ks=KS)) for label, r in methods]

    lines = [f"Results on {len(common)} {args.split} queries", "",
             "| Method | Top-1 | Recall@5 | Recall@10 | Recall@20 | MRR |",
             "| --- | --- | --- | --- | --- | --- |"]
    for label, m in table:
        lines.append(f"| {label} | {m['top1']:.3f} | {m['recall@5']:.3f} | "
                     f"{m['recall@10']:.3f} | {m['recall@20']:.3f} | {m['mrr']:.3f} |")

    ranks = dict(methods)
    pairs = [("TF-IDF", other) for other, _ in methods if other != "TF-IDF"]
    pairs += [("CE pretrained", other) for other, _ in methods if other.startswith("CE fine-tuned")]
    pairs += [(ft, "Fusion (TF-IDF + CE)") for ft, _ in methods if ft.startswith("CE fine-tuned")]
    pairs = [(a, b) for a, b in pairs if a in ranks and b in ranks]
    if args.split == "val":
        tuned = [(label, m) for label, m in table if label.startswith("CE fine-tuned")]
        # (fusion's own weight is chosen inside fusion.py)
        if tuned:
            best = max(tuned, key=lambda x: x[1]["mrr"])
            lines += ["", f"Best fine-tuned setting on val (by MRR): {best[0]}  (MRR {best[1]['mrr']:.3f})",
                      "Use these settings for the final test run."]
    elif pairs:
        lines += ["", "McNemar's test on top-1 (b = only first right, c = only second right)", "",
                  "| Comparison | b | c | p-value | Significant (p < 0.05) |",
                  "| --- | --- | --- | --- | --- |"]
        for a, b in pairs:
            nb, nc, p = mcnemar([ranks[a][q] == 1 for q in common],
                                [ranks[b][q] == 1 for q in common])
            lines.append(f"| {a} vs {b} | {nb} | {nc} | {p:.4f} | {'yes' if p < 0.05 else 'no'} |")

    text = "\n".join(lines)
    print(text)
    summary = os.path.join(RESULTS, f"summary_{args.split}.md")
    with open(summary, "w", encoding="utf-8") as f:
        f.write(text + "\n")
    print(f"\nTable saved to {summary}")

    if args.split != "test":
        return

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 4), dpi=150)
    n = len(table)
    width = 0.8 / n
    for i, (label, m) in enumerate(table):
        vals = [m["top1" if k == 1 else f"recall@{k}"] for k in KS]
        xs = [j + (i - (n - 1) / 2) * width for j in range(len(KS))]
        ax.bar(xs, vals, width * 0.92, label=label, color=COLORS[i % len(COLORS)], zorder=2)
    ax.set_xticks(range(len(KS)), [f"Recall@{k}" if k > 1 else "Top-1" for k in KS])
    ax.set_ylim(0, 1)
    ax.set_ylabel("Share of test queries (correct answer found)")
    ax.set_title(f"Retrieval quality on {len(common)} test queries", loc="left", fontsize=11)
    ax.grid(axis="y", color="#e5e5e5", linewidth=0.8, zorder=0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#9c9c9c")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    fig.tight_layout()
    out = os.path.join(RESULTS, "recall_at_k.png")
    fig.savefig(out)
    print(f"Chart saved to {out}")


if __name__ == "__main__":
    main()