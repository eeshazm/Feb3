"""
Ranking metrics (top-1, recall@k, MRR) and McNemar's test.
"""

from math import comb


def summarize(ranks, ks=(1, 5, 10, 20)):
    """Top-1 accuracy, Recall@k and MRR from a list of ranks."""
    n = len(ranks)
    out = {}
    for k in ks:
        name = "top1" if k == 1 else f"recall@{k}"
        out[name] = sum(1 for r in ranks if r is not None and r <= k) / n
    out["mrr"] = sum(1 / r for r in ranks if r is not None) / n
    out["n"] = n
    return out


def first_correct_rank(ranked_ids, correct_ids):
    """Position (1-based) of the first correct id in a ranked list, or None."""
    correct = set(correct_ids)
    for i, cid in enumerate(ranked_ids, start=1):
        if cid in correct:
            return i
    return None


def mcnemar(correct_a, correct_b):
    """
    McNemar's exact test on top-1 correctness for two models on the same queries.
    correct_a / correct_b: lists of True/False, one per query.
    Returns (b, c, p_value): b = only A right, c = only B right.
    """
    b = sum(1 for x, y in zip(correct_a, correct_b) if x and not y)
    c = sum(1 for x, y in zip(correct_a, correct_b) if y and not x)
    n = b + c
    if n == 0:
        return b, c, 1.0
    k = min(b, c)
    p = 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n
    return b, c, min(1.0, p)