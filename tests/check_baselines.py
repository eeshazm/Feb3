"""TF-IDF baseline on each text view, full history (step 3)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "models"))
from feb3_eval import load, temporal_split, rank_metrics, mcnemar
from baselines import tfidf_scores

for name in ["episodes_test_user.jsonl", "episodes_real.jsonl"]:
    hist, qs = temporal_split(load(name))
    print(f"== {name}: {len(hist)} history, {len(qs)} queries")
    correct = {}
    for kind in ["error", "error+code", "full"]:
        m, correct[kind] = rank_metrics(tfidf_scores(hist, qs, kind), qs, hist)
        print(f"  TF-IDF {kind:11s} top1={m['top1']:.3f}  R@3={m['recall@3']:.3f}  MRR={m['mrr']:.3f}")
    print("  McNemar error vs error+code:", mcnemar(correct["error"], correct["error+code"]))
