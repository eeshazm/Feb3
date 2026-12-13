import json, re
import numpy as np
from scipy.stats import binomtest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / "data" / "processed"


def load(name):
    eps = [json.loads(l) for l in open(PROC / name)]
    return sorted(eps, key=lambda e: e["timestamp"])


def temporal_split(eps, hist_frac=0.6):
    k = int(len(eps) * hist_frac)
    return eps[:k], eps[k:]


def clean(text):
    text = re.sub(r"0x[0-9a-fA-F]+", " ADDR ", text)
    text = re.sub(r"(/[\w.\-]+)+", lambda m: " " + m.group(0).rsplit("/", 1)[-1] + " ", text)
    text = re.sub(r"\b\d+\b", " N ", text)
    return re.sub(r"\s+", " ", text).strip()


def code_text(e):
    return "\n".join(src for name, src in e["code"].items() if name.endswith((".c", ".py")))


def view(e, kind):
    err = clean(e["error_output"])
    if kind == "error":
        return err
    with_code = err + " CMD " + clean(e["cmd"]) + " CODE " + code_text(e)
    if kind == "error+code":
        return with_code
    if kind == "full":
        return with_code + " RECENT " + " ; ".join(e.get("recent_cmds") or [])
    raise ValueError(kind)

def rank_metrics(scores, queries, history, ks=(1, 3)):
    """scores[i, j] = how likely query i and history episode j need the same fix."""
    hist_causes = np.array([h["root_cause"] for h in history])
    top1, rr, recall = [], [], {k: [] for k in ks}
    for i, q in enumerate(queries):
        order = np.argsort(-scores[i], kind="stable")
        hits = hist_causes[order] == q["root_cause"]
        first = int(np.argmax(hits)) if hits.any() else None
        top1.append(first == 0)
        rr.append(0.0 if first is None else 1.0 / (first + 1))
        for k in ks:
            recall[k].append(first is not None and first < k)
    summary = dict(top1=float(np.mean(top1)), mrr=float(np.mean(rr)),
                   **{f"recall@{k}": float(np.mean(v)) for k, v in recall.items()})
    return summary, np.array(top1)


def mcnemar(a_correct, b_correct):
    a, b = np.asarray(a_correct, bool), np.asarray(b_correct, bool)
    only_b = int((~a & b).sum())
    only_a = int((a & ~b).sum())
    p = 1.0 if only_a + only_b == 0 else binomtest(only_b, only_a + only_b, 0.5).pvalue
    return dict(only_a=only_a, only_b=only_b, p=p)