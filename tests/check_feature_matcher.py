"""Feature matcher with each classifier, full history (step 4)."""
import sys, warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "models"))
warnings.filterwarnings("ignore", message=".*encountered in matmul")
from feb3_eval import load, temporal_split, rank_metrics
from feature_matcher import FeatureMatcher

train = [e for e in load("episodes_train_dev.jsonl") if e["split"] == "train"]
for model in ["logreg", "forest", "gbm"]:
    m = FeatureMatcher(model=model).fit(train)
    for name in ["episodes_test_user.jsonl", "episodes_real.jsonl"]:
        hist, qs = temporal_split(load(name))
        r, _ = rank_metrics(m.scores(hist, qs), qs, hist)
        print(f"{model:7s} {name:26s} top1={r['top1']:.3f}  MRR={r['mrr']:.3f}")
    print("   ", m.weights())
