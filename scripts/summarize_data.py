import json, re
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / "data" / "processed"
OUT = ROOT / "results"
FIG = OUT / "figures"

DATASETS = [("Stack Overflow (train)", "so_episodes.jsonl"),
            ("Generated: training dev", "episodes_train_dev.jsonl"),
            ("Generated: test user", "episodes_test_user.jsonl"),
            ("Real replay, macOS (test)", "episodes_real.jsonl"),
            ("SO duplicates (test)", "so_dup_test.jsonl")]
CATS = [("c_memory", "C memory"), ("c_build_arith", "C build / arithmetic"),
        ("py_runtime", "Python runtime"), ("py_env", "Python environment"), ("other", "Other")]
COLORS = {"c_memory": "#257de0", "c_build_arith": "#f47230", "py_runtime": "#00b894",
          "py_env": "#6a4ce2", "other": "#c8c8c8"}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.edgecolor": GRID,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 150, "savefig.bbox": "tight"})


def read(name):
    p = PROC / name
    return [json.loads(l) for l in open(p)] if p.exists() else []


def last_line(e):
    lines = [l.strip() for l in e["error_output"].splitlines() if l.strip() not in ("", "#", "%", "$")]
    if not lines:
        return ""
    line = re.sub(r"^bash: line \d+:\s+\d+\s+", "", lines[-1])
    line = re.sub(r"\s{2,}\./\S+$", "", line)
    line = re.sub(r"\S+\.(c|cpp|cu|py|h)\b(:\d+)*", "FILE", line)
    line = re.sub(r"0x[0-9a-fA-F]+|\b\d+\b", "N", line)
    return re.sub(r"\s+", " ", line).strip()[:70]


def fig_category_mix(data):
    fig, ax = plt.subplots(figsize=(8, 2.8))
    names = [n for n, _ in DATASETS if data[n]]
    labeled = set()
    for row, name in enumerate(names):
        c = Counter(e["category"] for e in data[name]); total = sum(c.values()); left = 0
        for key, label in CATS:
            share = 100 * c.get(key, 0) / total
            if share == 0:
                continue
            ax.barh(row, share, left=left, color=COLORS[key], edgecolor="white", linewidth=2, height=0.62,
                    label=None if key in labeled else label)
            labeled.add(key)
            if share >= 7:
                ax.text(left + share / 2, row, f"{share:.0f}%", ha="center", va="center", fontsize=8.5,
                        color="white" if key in ("c_memory", "py_env") else INK)
            left += share
    ax.set_yticks(range(len(names)), [f"{n}  (n={len(data[n])})" for n in names])
    ax.invert_yaxis(); ax.set_xlim(0, 100); ax.set_xlabel("Share of records (%)")
    ax.xaxis.grid(True, color=GRID); ax.set_axisbelow(True)
    ax.legend(ncol=5, loc="lower center", bbox_to_anchor=(0.45, 1.02), frameon=False, fontsize=8.5)
    ax.set_title("Every dataset covers all four error categories", loc="left", pad=28, fontsize=11, color=INK)
    fig.savefig(FIG / "category_mix.png"); plt.close(fig)


def lookalikes(eps):
    causes = defaultdict(set)
    for e in eps:
        causes[last_line(e)].add(e["root_cause"])
    return sorted(((line, sorted(c)) for line, c in causes.items() if len(c) > 1), key=lambda x: -len(x[1]))


def fig_lookalikes(eps, title, fname):
    rows = lookalikes(eps)[:8]
    if not rows:
        return rows
    fig, ax = plt.subplots(figsize=(8, 0.42 * len(rows) + 1.0))
    ax.barh(range(len(rows)), [len(c) for _, c in rows], color="#257de0", height=0.55)
    for i, (_, c) in enumerate(rows):
        ax.text(len(c) + 0.05, i, str(len(c)), va="center", fontsize=9, color=INK)
    ax.set_yticks(range(len(rows)), [l for l, _ in rows], fontsize=8.5, family="monospace")
    ax.invert_yaxis(); ax.set_xticks([]); ax.spines["bottom"].set_visible(False)
    ax.set_xlabel("Distinct root causes printing this final line")
    ax.set_title(title, loc="left", fontsize=11, color=INK)
    fig.savefig(FIG / fname); plt.close(fig)
    return rows


def fig_so_error_types(so):
    n_other = sum(e["error_type"] == "other" for e in so)
    c = Counter(e["error_type"] for e in so if e["error_type"] != "other").most_common(15)
    fig, ax = plt.subplots(figsize=(7, 0.32 * len(c) + 1.0))
    ax.barh(range(len(c)), [v for _, v in c], color="#257de0", height=0.6)
    for i, (_, v) in enumerate(c):
        ax.text(v + max(1, c[0][1] * 0.01), i, str(v), va="center", fontsize=8.5, color=INK)
    ax.set_yticks(range(len(c)), [k for k, _ in c], fontsize=8.5)
    ax.invert_yaxis(); ax.set_xticks([]); ax.spines["bottom"].set_visible(False)
    ax.set_title(f"Stack Overflow training data: top error types (n={len(so)}, {n_other} unclassified)", loc="left", fontsize=11, color=INK)
    fig.savefig(FIG / "so_error_types.png"); plt.close(fig)


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    data = {n: read(f) for n, f in DATASETS}
    pairs = read("so_pairs.jsonl")
    summary = {"datasets": {}, "so_pairs": {"total": len(pairs), "split": dict(Counter(p["split"] for p in pairs))}}
    for name, eps in data.items():
        if not eps:
            continue
        lengths = sorted(len(e["error_output"]) for e in eps)
        summary["datasets"][name] = dict(
            records=len(eps), split=dict(Counter(e["split"] for e in eps)),
            lang=dict(Counter(e["lang"] for e in eps)), category=dict(Counter(e["category"] for e in eps)),
            root_causes=len({e["root_cause"] for e in eps if e.get("root_cause")}),
            median_error_chars=lengths[len(lengths) // 2],
            with_context=sum(bool(e.get("recent_cmds")) for e in eps))
    fig_category_mix(data)
    test, real = data["Generated: test user"], data["Real replay, macOS (test)"]
    summary["lookalikes_test_user"] = fig_lookalikes(test, "Generated test set: one error line, several different fixes", "lookalikes_test_user.png")
    summary["lookalikes_real"] = fig_lookalikes(real, "Real macOS replay: one error line, several different fixes", "lookalikes_real.png")
    for name, eps in [("test user", test), ("real replay", real)]:
        look = {l for l, _ in lookalikes(eps)}
        summary[f"lookalike_share_{name.replace(' ', '_')}"] = round(sum(last_line(e) in look for e in eps) / max(len(eps), 1), 3)
    if data["Stack Overflow (train)"]:
        fig_so_error_types(data["Stack Overflow (train)"])
    json.dump(summary, open(OUT / "data_summary.json", "w"), indent=1)

    print("| Dataset | Records | Split | Languages | Root causes | Median error chars | With shell context |")
    print("| --- | --- | --- | --- | --- | --- | --- |")
    for name, s in summary["datasets"].items():
        print(f"| {name} | {s['records']} | {s['split']} | {s['lang']} | {s['root_causes'] or '-'} | "
              f"{s['median_error_chars']} | {s['with_context']} |")
    print(f"\nSO duplicate pairs: {summary['so_pairs']}")
    for k in ("lookalike_share_test_user", "lookalike_share_real_replay"):
        print(f"{k}: {summary[k]:.0%} of episodes end in an error line shared by >1 root cause")
    print(f"\nfigures -> {FIG}\nsummary -> {OUT / 'data_summary.json'}")


if __name__ == "__main__":
    main()