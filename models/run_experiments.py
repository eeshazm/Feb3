import json, pickle, random, re, sys, warnings
from collections import defaultdict
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from feb3_eval import load, temporal_split, rank_metrics, mcnemar, ROOT
from baselines import tfidf_scores
from feature_matcher import FeatureMatcher

warnings.filterwarnings("ignore", message=".*encountered in matmul")
OUT = ROOT / "results"
TEST_SETS = {"generated": "episodes_test_user.jsonl", "real": "episodes_real.jsonl"}
KS, DRAWS = [1, 2, 3], 20


def norm_last_line(e):
    lines = [l.strip() for l in e["error_output"].splitlines() if l.strip() not in ("", "#", "%", "$")]
    if not lines:
        return ""
    line = re.sub(r"^bash: line \d+:\s+\d+\s+", "", lines[-1])
    line = re.sub(r"\s{2,}\./\S+$", "", line)
    line = re.sub(r"\S+\.(c|cpp|cu|py|h)\b(:\d+)*", "FILE", line)
    return re.sub(r"0x[0-9a-fA-F]+|\b\d+\b", "N", line)


def lookalike_mask(eps, queries):
    causes = defaultdict(set)
    for e in eps:
        causes[norm_last_line(e)].add(e["root_cause"])
    return np.array([len(causes[norm_last_line(q)]) > 1 for q in queries])


def draw_history(pool, k, seed):
    rng = random.Random(seed)
    by_cause = defaultdict(list)
    for e in pool:
        by_cause[e["root_cause"]].append(e)
    return [e for c in sorted(by_cause) for e in rng.sample(by_cause[c], min(k, len(by_cause[c])))]


def main():
    held_out = set(sorted({e["root_cause"] for e in load("episodes_test_user.jsonl")})[::4])
    print("held-out causes (never trained on):", sorted(held_out))
    train = [e for e in load("episodes_train_dev.jsonl") if e["split"] == "train" and e["root_cause"] not in held_out]
    so_train = load("so_dup_train.jsonl")
    so_q = [e for e in so_train if e["role"] == "query"]
    so_c = [e for e in so_train if e["role"] == "history"]
    models = {
        "B1 TF-IDF (error)": lambda h, q: tfidf_scores(h, q, "error"),
        "B2 TF-IDF (error+code)": lambda h, q: tfidf_scores(h, q, "error+code"),
    }
    for name, kw in [("F logreg", dict(model="logreg")), ("F logreg, random negs", dict(model="logreg", hard=False)),
                     ("F random forest", dict(model="forest")), ("F gradient boosting", dict(model="gbm"))]:
        fm = FeatureMatcher(**kw).fit(train, so_q, so_c)
        models[name] = fm.scores
        print(f"trained {name} on {fm.n_pairs} pairs: {fm.weights()}")
        ckpt = ROOT / "checkpoints"; ckpt.mkdir(exist_ok=True)
        slug = name.lower().replace("f ", "", 1).replace(",", "").replace(" ", "_")
        with open(ckpt / f"feature_matcher_{slug}.pkl", "wb") as f:
            pickle.dump(fm, f)

    results, draws_log = [], {}
    pooled, pooled_ids = defaultdict(list), []
    for set_name, fname in TEST_SETS.items():
        eps = load(fname)
        pool, queries = temporal_split(eps)
        pool_causes = {e["root_cause"] for e in pool}
        dropped = sum(q["root_cause"] not in pool_causes for q in queries)
        queries = [q for q in queries if q["root_cause"] in pool_causes]
        if not queries:
            print(f"{set_name}: no answerable queries, skipped")
            continue
        look = lookalike_mask(eps, queries)
        unseen = np.array([q["root_cause"] in held_out for q in queries])
        print(f"{set_name}: {len(pool)} in history pool, {len(queries)} queries "
              f"({dropped} dropped: bug never seen before), {int(look.sum())} look-alike, {int(unseen.sum())} from held-out causes")
        for k in KS:
            per_model = defaultdict(list)
            first_draw = {}
            for d in range(DRAWS):
                hist = draw_history(pool, k, seed=1000 * k + d)
                draws_log[f"{set_name}/k{k}/d{d}"] = [h["id"] for h in hist]
                for mname, score_fn in models.items():
                    S = score_fn(hist, queries)
                    assert not np.isnan(S).any(), f"NaN scores from {mname}"
                    m, correct = rank_metrics(S, queries, hist)
                    m["lookalike_top1"] = float(correct[look].mean()) if look.any() else None
                    m["seen_top1"] = float(correct[~unseen].mean()) if (~unseen).any() else None
                    m["unseen_top1"] = float(correct[unseen].mean()) if unseen.any() else None
                    per_model[mname].append(m)
                    if d == 0:
                        first_draw[mname] = correct
            if k == 1:
                pooled_ids.extend(f"{set_name}/{q['id']}" for q in queries)
                for mname, c in first_draw.items():
                    pooled[mname].extend(bool(x) for x in c)
            for mname, runs in per_model.items():
                row = dict(test_set=set_name, k=k, model=mname, n_queries=len(queries), n_lookalike=int(look.sum()),
                           n_unseen=int(unseen.sum()))
                for key in ["top1", "recall@3", "mrr", "lookalike_top1", "seen_top1", "unseen_top1"]:
                    vals = [r[key] for r in runs if r[key] is not None]
                    row[key], row[key + "_sd"] = (float(np.mean(vals)), float(np.std(vals))) if vals else (float("nan"), float("nan"))
                row["mcnemar_vs_B1"] = mcnemar(first_draw["B1 TF-IDF (error)"], first_draw[mname])
                row["mcnemar_vs_B2"] = mcnemar(first_draw["B2 TF-IDF (error+code)"], first_draw[mname])
                results.append(row)
                print(f"{set_name:9s} k={k} {mname:24s} top1={row['top1']:.3f}±{row['top1_sd']:.3f} "
                      f"R@3={row['recall@3']:.3f} lookalike={row['lookalike_top1']:.3f} "
                      f"seen={row['seen_top1']:.3f} unseen={row['unseen_top1']:.3f} "
                      f"| vs B1 p={row['mcnemar_vs_B1']['p']:.2g}")

    so = load("so_dup_test.jsonl")
    hist = [e for e in so if e["role"] == "history"]
    qs = [e for e in so if e["role"] == "query"]
    print(f"so_duplicates: {len(qs)} queries against {len(hist)} originals")
    correct = {}
    for mname, score_fn in models.items():
        m, correct[mname] = rank_metrics(score_fn(hist, qs), qs, hist)
        row = dict(test_set="so_duplicates", k=None, model=mname, n_queries=len(qs), **m,
                   mcnemar_vs_B1=mcnemar(correct["B1 TF-IDF (error)"], correct[mname]))
        results.append(row)
        pooled[mname].extend(bool(x) for x in correct[mname])
        print(f"so_duplicates {mname:24s} top1={m['top1']:.3f} R@3={m['recall@3']:.3f} "
              f"MRR={m['mrr']:.3f} | vs B1 p={row['mcnemar_vs_B1']['p']:.2g}")
    pooled_ids.extend(f"so_duplicates/{q['id']}" for q in qs)

    print(f"\nall test sets pooled (k=1 first draw + SO): {len(pooled_ids)} queries")
    for mname, c in pooled.items():
        row = dict(test_set="pooled", k=1, model=mname, n_queries=len(c), top1=float(np.mean(c)),
                   mcnemar_vs_B1=mcnemar(pooled["B1 TF-IDF (error)"], c),
                   mcnemar_vs_B2=mcnemar(pooled["B2 TF-IDF (error+code)"], c))
        results.append(row)
        print(f"pooled {mname:24s} top1={row['top1']:.3f} | vs B1 p={row['mcnemar_vs_B1']['p']:.2g} "
              f"| vs B2 p={row['mcnemar_vs_B2']['p']:.2g}")

    OUT.mkdir(exist_ok=True)
    json.dump(dict(query_ids=pooled_ids, correct=pooled), open(OUT / "per_query_k1.json", "w"))
    json.dump(results, open(OUT / "matching_results.json", "w"), indent=1, default=float)
    json.dump(draws_log, open(OUT / "draws.json", "w"))
    plot(results)


def plot(results):
    fig_dir = OUT / "figures"; fig_dir.mkdir(parents=True, exist_ok=True)
    show = ["B1 TF-IDF (error)", "B2 TF-IDF (error+code)", "F logreg", "F gradient boosting"]
    colors = {"B1 TF-IDF (error)": "#b8b8b8", "B2 TF-IDF (error+code)": "#7a7a7a",
              "F logreg": "#257de0", "F gradient boosting": "#f47230"}
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    for ax, set_name in zip(axes, TEST_SETS):
        for mname in show:
            rows = [r for r in results if r["test_set"] == set_name and r["model"] == mname]
            ks = [r["k"] for r in rows]
            ax.errorbar(ks, [100 * r["top1"] for r in rows], yerr=[100 * r["top1_sd"] for r in rows],
                        marker="o", ms=6, lw=2, capsize=3, color=colors[mname], label=mname)
        ax.axhline(70, color="#999999", ls="--", lw=1)
        ax.text(KS[-1], 71, "target 70%", ha="right", va="bottom", fontsize=8, color="#666666")
        ax.set_ylim(50, 101); ax.set_xticks(KS); ax.set_xlabel("Past episodes per root cause in history (k)")
        ax.set_title(f"{set_name} test set", loc="left", fontsize=10)
        ax.grid(axis="y", color="#e6e6e6"); ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Top-1 accuracy (%)")
    axes[1].legend(frameon=False, fontsize=8, loc="lower right")
    fig.suptitle("Top-1 accuracy vs. history size (mean ± sd over 20 draws)", x=0.01, y=1.04, ha="left", fontsize=11)
    fig.savefig(fig_dir / "top1_vs_k.png", dpi=150, bbox_inches="tight"); plt.close(fig)


if __name__ == "__main__":
    main()