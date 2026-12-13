import random, re, sys
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from feb3_eval import view, clean, code_text

FEATURES = ["sim_error_words", "sim_error_chars", "sim_error_code", "sim_full",
            "same_error_type", "same_last_line", "code_ident_overlap", "same_lang"]
IDENT = re.compile(r"[A-Za-z_][A-Za-z_0-9]{2,}")


def last_line(e):
    lines = [l for l in clean(e["error_output"]).split("\n") if l.strip()]
    return lines[-1][-80:] if lines else ""


def idents(e):
    return set(IDENT.findall(code_text(e)))


def pair_features(A, B, fit_on):
    sims = []
    for kind, analyzer in [("error", "word"), ("error", "char"), ("error+code", "word"), ("full", "word")]:
        kw = dict(analyzer="char_wb", ngram_range=(3, 5)) if analyzer == "char" else dict(token_pattern=r"[A-Za-z_][A-Za-z_0-9]+")
        vec = TfidfVectorizer(sublinear_tf=True, **kw).fit([view(e, kind) for e in fit_on])
        sims.append(cosine_similarity(vec.transform([view(e, kind) for e in A]), vec.transform([view(e, kind) for e in B])))
    et_a, et_b = np.array([e["error_type"] for e in A]), np.array([e["error_type"] for e in B])
    ll_a, ll_b = np.array([last_line(e) for e in A]), np.array([last_line(e) for e in B])
    lg_a, lg_b = np.array([e["lang"] for e in A]), np.array([e["lang"] for e in B])
    id_a, id_b = [idents(e) for e in A], [idents(e) for e in B]
    jac = np.array([[len(x & y) / max(len(x | y), 1) for y in id_b] for x in id_a])
    same = lambda a, b: (a[:, None] == b[None, :]).astype(float)
    return np.stack(sims + [same(et_a, et_b), same(ll_a, ll_b), jac, same(lg_a, lg_b)], axis=-1)


def training_pairs(F, eps, neg_per_pos=3, hard=True, seed=0):
    rng = random.Random(seed)
    causes = [e["root_cause"] for e in eps]
    X, y = [], []
    for i in range(len(eps)):
        pos = [j for j in range(len(eps)) if j != i and causes[j] == causes[i]]
        neg = [j for j in range(len(eps)) if causes[j] != causes[i]]
        if not pos:
            continue
        n_neg = min(len(neg), neg_per_pos * len(pos))
        if hard:
            hardest = sorted(neg, key=lambda j: -F[i, j, 0])[: n_neg // 2]
            rest = [j for j in neg if j not in set(hardest)]
            chosen = hardest + rng.sample(rest, n_neg - len(hardest))
        else:
            chosen = rng.sample(neg, n_neg)
        X += [F[i, j] for j in pos] + [F[i, j] for j in chosen]
        y += [1] * len(pos) + [0] * len(chosen)
    return np.array(X), np.array(y)

def query_candidate_pairs(queries, cands, neg_per_pos=3, hard=True, seed=0):
    rng = random.Random(seed)
    F = pair_features(queries, cands, fit_on=queries + cands)
    cand_cause = [c["root_cause"] for c in cands]
    X, y = [], []
    for i, q in enumerate(queries):
        pos = [j for j, c in enumerate(cand_cause) if c == q["root_cause"]]
        neg = [j for j, c in enumerate(cand_cause) if c != q["root_cause"]]
        if not pos:
            continue
        n_neg = min(len(neg), neg_per_pos * len(pos))
        if hard:
            hardest = sorted(neg, key=lambda j: -F[i, j, 0])[: n_neg // 2]
            rest = list(set(neg) - set(hardest))
            chosen = hardest + rng.sample(rest, n_neg - len(hardest))
        else:
            chosen = rng.sample(neg, n_neg)
        X += [F[i, j] for j in pos] + [F[i, j] for j in chosen]
        y += [1] * len(pos) + [0] * len(chosen)
    return np.array(X), np.array(y)

class FeatureMatcher:
    def __init__(self, model="logreg", hard=True, C=1.0):
        self.model, self.hard, self.C = model, hard, C

    def fit(self, train_eps, so_queries=None, so_cands=None):
        F = pair_features(train_eps, train_eps, fit_on=train_eps)
        X, y = training_pairs(F, train_eps, hard=self.hard)
        if so_queries:
            Xs, ys = query_candidate_pairs(so_queries, so_cands, hard=self.hard)
            X, y = np.vstack([X, Xs]), np.concatenate([y, ys])
        self.n_pairs = len(y)
        self.scaler = StandardScaler().fit(X)
        if self.model == "logreg":
            clf = LogisticRegression(C=self.C, max_iter=2000)
        elif self.model == "forest":
            clf = RandomForestClassifier(n_estimators=300, min_samples_leaf=5, random_state=0, n_jobs=-1)
        else:
            clf = GradientBoostingClassifier(n_estimators=200, max_depth=3, learning_rate=0.05, random_state=0)
        self.clf = clf.fit(self.scaler.transform(X), y)
        return self

    def scores(self, history, queries):
        F = pair_features(queries, history, fit_on=history)
        X = self.scaler.transform(F.reshape(-1, F.shape[-1]))
        return self.clf.predict_proba(X)[:, 1].reshape(F.shape[:2])

    def weights(self):
        if hasattr(self.clf, "coef_"):
            return dict(zip(FEATURES, np.round(self.clf.coef_[0], 2)))
        return dict(zip(FEATURES, np.round(self.clf.feature_importances_, 2)))