import argparse, json, random, sys
from pathlib import Path

import numpy as np
from scipy.stats import rankdata
from sentence_transformers import CrossEncoder, InputExample
from torch.utils.data import DataLoader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

sys.path.insert(0, str(Path(__file__).resolve().parent))
from feb3_eval import load, temporal_split, view, rank_metrics, mcnemar, ROOT
from baselines import tfidf_scores
from run_experiments import lookalike_mask, TEST_SETS, KS, DRAWS

OUT = ROOT / "results"


def text(e):
    return view(e, "full")


def error_similarity(A, B):
    vec = TfidfVectorizer(token_pattern=r"[A-Za-z_][A-Za-z_0-9]+", sublinear_tf=True)
    vec.fit([view(e, "error") for e in A + B])
    return cosine_similarity(vec.transform([view(e, "error") for e in A]), vec.transform([view(e, "error") for e in B]))


def sample_pairs(queries, cands, same_list, rng, neg_per_pos=3):
    S = error_similarity(queries, cands)
    examples = []
    for i, q in enumerate(queries):
        pos = [j for j, c in enumerate(cands) if c["root_cause"] == q["root_cause"] and not (same_list and j == i)]
        neg = [j for j, c in enumerate(cands) if c["root_cause"] != q["root_cause"]]
        if not pos:
            continue
        n_neg = min(len(neg), neg_per_pos * len(pos))
        hard = sorted(neg, key=lambda j: -S[i, j])[: n_neg // 2]
        rest = list(set(neg) - set(hard))
        chosen = hard + rng.sample(rest, n_neg - len(hard))
        examples += [InputExample(texts=[text(q), text(cands[j])], label=1.0) for j in pos]
        examples += [InputExample(texts=[text(q), text(cands[j])], label=0.0) for j in chosen]
    return examples


def score_matrix(model, queries, hist, batch_size=128):
    pairs = [[text(q), text(h)] for q in queries for h in hist]
    return np.asarray(model.predict(pairs, batch_size=batch_size, show_progress_bar=False)).reshape(len(queries), len(hist))


def hybrid(n_scores, b2_scores):
    return rankdata(n_scores, axis=1) + rankdata(b2_scores, axis=1)


class ValTop1:
    """Early stopping: top-1 of held-out training-developer episodes against the training episodes."""
    def __init__(self, val, train):
        self.val, self.train = val, train

    def __call__(self, model, output_path=None, epoch=-1, steps=-1):
        top1 = rank_metrics(score_matrix(model, self.val, self.train), self.val, self.train)[0]["top1"]
        print(f"  validation top-1 after epoch {epoch}: {top1:.3f}")
        return top1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="microsoft/unixcoder-base")
    ap.add_argument("--name", default="N cross-encoder")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--max-length", type=int, default=512)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--popularity", action="store_true")
    a = ap.parse_args()
    rng = random.Random(0)

    held_out = set(sorted({e["root_cause"] for e in load("episodes_test_user.jsonl")})[::4])
    print("held-out causes (never trained on):", sorted(held_out))
    dev = [e for e in load("episodes_train_dev.jsonl") if e["root_cause"] not in held_out]
    train = [e for e in dev if e["split"] == "train"]
    val = [e for e in dev if e["split"] == "val"]
    so = load("so_dup_train.jsonl")
    so_q = [e for e in so if e["role"] == "query"]
    so_c = [e for e in so if e["role"] == "history"]
    examples = sample_pairs(train, train, True, rng) + sample_pairs(so_q, so_c, False, rng)
    print(f"training pairs: {len(examples)} ({sum(e.label for e in examples):.0f} positive)")

    tag = a.model.split("/")[-1] + ("" if a.max_length == 512 else f"-{a.max_length}")
    save_dir = str(ROOT / "checkpoints" / tag)
    model = CrossEncoder(a.model, num_labels=1, max_length=a.max_length)
    model.fit(train_dataloader=DataLoader(examples, shuffle=True, batch_size=a.batch), epochs=a.epochs,
              warmup_steps=int(0.1 * len(examples) / a.batch * a.epochs), evaluator=ValTop1(val, train),
              output_path=save_dir, save_best_model=True, use_amp=True, show_progress_bar=True)
    model = CrossEncoder(save_dir, num_labels=1, max_length=a.max_length)
    model.model.half()

    names = [a.name, f"{a.name} + B2 hybrid"] + ([f"{a.name}, popularity-corrected"] if a.popularity else [])
    draws = json.load(open(OUT / "draws.json"))
    results, pooled_ids = [], []
    pooled = {n: [] for n in names}
    for set_name, fname in TEST_SETS.items():
        eps = load(fname)
        pool, queries = temporal_split(eps)
        causes = {e["root_cause"] for e in pool}
        queries = [q for q in queries if q["root_cause"] in causes]
        if not queries:
            continue
        look = lookalike_mask(eps, queries)
        unseen = np.array([q["root_cause"] in held_out for q in queries])
        col = {e["id"]: j for j, e in enumerate(pool)}
        full = score_matrix(model, queries, pool)
        if a.popularity:
            full_pc = full - score_matrix(model, train, pool).mean(0, keepdims=True)
            print(f"{set_name}: popularity reference = {len(train)} training episodes")
        for k in KS:
            runs, first = {n: [] for n in names}, {}
            for d in range(DRAWS):
                idx = [col[i] for i in draws[f"{set_name}/k{k}/d{d}"]]
                hist = [pool[j] for j in idx]
                b2_scores = tfidf_scores(hist, queries, "error+code")
                scores = {names[0]: full[:, idx], names[1]: hybrid(full[:, idx], b2_scores)}
                if a.popularity:
                    scores[names[2]] = full_pc[:, idx]
                for n, S in scores.items():
                    m, correct = rank_metrics(S, queries, hist)
                    m["lookalike_top1"] = float(correct[look].mean()) if look.any() else None
                    m["seen_top1"] = float(correct[~unseen].mean()) if (~unseen).any() else None
                    m["unseen_top1"] = float(correct[unseen].mean()) if unseen.any() else None
                    runs[n].append(m)
                    if d == 0:
                        first[n] = correct
                if d == 0:
                    b1 = rank_metrics(tfidf_scores(hist, queries, "error"), queries, hist)[1]
                    b2 = rank_metrics(b2_scores, queries, hist)[1]
            for n in names:
                row = dict(test_set=set_name, k=k, model=n, n_queries=len(queries), n_unseen=int(unseen.sum()))
                for key in ["top1", "recall@3", "mrr", "lookalike_top1", "seen_top1", "unseen_top1"]:
                    vals = [r[key] for r in runs[n] if r[key] is not None]
                    row[key], row[key + "_sd"] = (float(np.mean(vals)), float(np.std(vals))) if vals else (float("nan"), float("nan"))
                row["mcnemar_vs_B1"], row["mcnemar_vs_B2"] = mcnemar(b1, first[n]), mcnemar(b2, first[n])
                results.append(row)
                print(f"{set_name:9s} k={k} {n:34s} top1={row['top1']:.3f}±{row['top1_sd']:.3f} R@3={row['recall@3']:.3f} "
                      f"lookalike={row['lookalike_top1']:.3f} seen={row['seen_top1']:.3f} unseen={row['unseen_top1']:.3f} "
                      f"| vs B1 p={row['mcnemar_vs_B1']['p']:.2g} | vs B2 p={row['mcnemar_vs_B2']['p']:.2g}")
                if k == 1:
                    pooled[n] += [bool(x) for x in first[n]]
            if k == 1:
                pooled_ids += [f"{set_name}/{q['id']}" for q in queries]

    so_test = load("so_dup_test.jsonl")
    hist = [e for e in so_test if e["role"] == "history"]
    qs = [e for e in so_test if e["role"] == "query"]
    n_scores, b2_scores = score_matrix(model, qs, hist), tfidf_scores(hist, qs, "error+code")
    b1 = rank_metrics(tfidf_scores(hist, qs, "error"), qs, hist)[1]
    b2 = rank_metrics(b2_scores, qs, hist)[1]
    so_scores = {names[0]: n_scores, names[1]: hybrid(n_scores, b2_scores)}
    if a.popularity:
        so_scores[names[2]] = n_scores - score_matrix(model, so_q, hist).mean(0, keepdims=True)
        print(f"so_duplicates: popularity reference = {len(so_q)} training queries")
    for n, S in so_scores.items():
        m, correct = rank_metrics(S, qs, hist)
        row = dict(test_set="so_duplicates", k=None, model=n, n_queries=len(qs), **m,
                   mcnemar_vs_B1=mcnemar(b1, correct), mcnemar_vs_B2=mcnemar(b2, correct))
        results.append(row)
        print(f"so_duplicates {n:34s} top1={m['top1']:.3f} R@3={m['recall@3']:.3f} | vs B1 p={row['mcnemar_vs_B1']['p']:.2g} "
              f"| vs B2 p={row['mcnemar_vs_B2']['p']:.2g} | distinct top-1={len(set(np.argmax(S, axis=1)))}")
        pooled[n] += [bool(x) for x in correct]
    pooled_ids += [f"so_duplicates/{q['id']}" for q in qs]

    prev = json.load(open(OUT / "per_query_k1.json"))
    assert prev["query_ids"] == pooled_ids, "query order differs from run_experiments.py"
    for n in names:
        print(f"\npooled ({len(pooled[n])} queries): {n} top1={np.mean(pooled[n]):.3f}")
        for other, c in prev["correct"].items():
            print(f"  vs {other:24s} top1={np.mean(c):.3f} | McNemar p={mcnemar(c, pooled[n])['p']:.2g}")
        results.append(dict(test_set="pooled", k=1, model=n, n_queries=len(pooled[n]), top1=float(np.mean(pooled[n])),
                            mcnemar_vs=dict((o, mcnemar(c, pooled[n])) for o, c in prev["correct"].items())))

    json.dump(results, open(OUT / f"neural_results_{tag}.json", "w"), indent=1, default=float)
    json.dump(dict(query_ids=pooled_ids, correct=pooled), open(OUT / f"per_query_k1_{tag}.json", "w"))
    print(f"saved results/neural_results_{tag}.json")


if __name__ == "__main__":
    main()