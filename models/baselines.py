import sys
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

sys.path.insert(0, str(Path(__file__).resolve().parent))
from feb3_eval import view


def tfidf_scores(history, queries, kind):
    vec = TfidfVectorizer(token_pattern=r"[A-Za-z_][A-Za-z_0-9]+", sublinear_tf=True)
    vec.fit([view(h, kind) for h in history])
    H = vec.transform([view(h, kind) for h in history])
    Q = vec.transform([view(q, kind) for q in queries])
    return cosine_similarity(Q, H)