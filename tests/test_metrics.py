import numpy as np
from feb3_eval import rank_metrics, mcnemar

HIST = [{"root_cause": c} for c in ["a", "b", "c", "a"]]
QUERIES = [{"root_cause": "a"}, {"root_cause": "c"}]


def test_perfect_scores():
    S = np.array([[float(h["root_cause"] == q["root_cause"]) for h in HIST] for q in QUERIES])
    m, correct = rank_metrics(S, QUERIES, HIST)
    assert m["top1"] == 1.0 and m["mrr"] == 1.0 and correct.all()


def test_rank_two_gives_half_reciprocal_rank():
    S = np.array([[0.1, 0.9, 0.0, 0.0], [0.9, 0.0, 0.5, 0.0]])
    m, _ = rank_metrics(S, QUERIES, HIST)
    assert m["top1"] == 0.0 and m["mrr"] == 0.5 and m["recall@3"] == 1.0


def test_mcnemar_counts_disagreements_only():
    r = mcnemar([True, True, False, False], [True, False, True, True])
    assert (r["only_a"], r["only_b"]) == (1, 2) and 0 < r["p"] <= 1
