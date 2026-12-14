import json, sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
SERIES = [
    ("B1 TF-IDF (error)", "B1 TF-IDF, error text", "#b5b5b5", "--", 1.8),
    ("B2 TF-IDF (error+code)", "B2 TF-IDF, error + code", "#7f7f7f", "-", 1.8),
    ("F gradient boosting", "F gradient boosting", "#8fb4e3", "--", 2.0),
    ("N UniXcoder", "N UniXcoder cross-encoder", "#1f5fbf", "-", 2.8),
]
PANELS = [("generated", "Generated test set (106 queries)"), ("real", "Real macOS replay (53 queries)")]


def load_rows():
    rows = json.load(open(RES / "matching_results.json")) + json.load(open(RES / "neural_results_unixcoder-base.json"))
    return [r for r in rows if r.get("k") in (1, 2, 3)]


def plot(rows, out):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    for ax, (set_name, title) in zip(axes, PANELS):
        for key, label, color, style, width in SERIES:
            pts = sorted((r["k"], 100 * r["top1"], 100 * r["top1_sd"]) for r in rows if r["test_set"] == set_name and r["model"] == key)
            ks, acc, sd = zip(*pts)
            ax.errorbar(ks, acc, yerr=sd, color=color, ls=style, lw=width, marker="o", ms=6 if key.startswith("N") else 4.5,
                        capsize=3, elinewidth=1, label=label, zorder=3 if key.startswith("N") else 2)
            if key.startswith(("N", "B1")):
                ax.annotate(f"{acc[0]:.1f}%", (ks[0], acc[0]), xytext=(-8, 0) if key.startswith("N") else (8, -12),
                            textcoords="offset points", ha="right" if key.startswith("N") else "left", va="center",
                            fontsize=9, color=color if key.startswith("N") else "#555555", fontweight="bold" if key.startswith("N") else "normal")
        ax.set_title(title, loc="left", fontsize=10.5, fontweight="bold")
        ax.set_xticks([1, 2, 3])
        ax.set_xlim(0.6, 3.25)
        ax.set_ylim(75, 101)
        ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")
        ax.grid(axis="y", color="#e6e6e6")
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(colors="#444444")
    axes[0].set_ylabel("Top-1 accuracy")
    fig.supxlabel("Past episodes per bug type in the developer's history (k)", fontsize=10, color="#444444")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False, fontsize=9, bbox_to_anchor=(0.5, 0.975))
    fig.suptitle("The fine-tuned cross-encoder beats TF-IDF at every history size on both episode sets",
                 x=0.01, ha="left", fontsize=12, fontweight="bold", y=1.03)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else RES / "figures" / "top1_vs_k_with_cross_encoder.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    plot(load_rows(), out)
    print("saved", out)