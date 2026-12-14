import argparse, os, pickle, re, shlex, signal, subprocess, sys, time, warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "models"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scraper"))
from feb3_eval import load, temporal_split, view, ROOT
from baselines import tfidf_scores
from scrape_stackoverflow import get_error_type, CATEGORY

warnings.filterwarnings("ignore")
CKPT = ROOT / "checkpoints"
ZSH_SIGNALS = {signal.SIGSEGV: "segmentation fault", signal.SIGABRT: "abort", signal.SIGBUS: "bus error",
               signal.SIGTRAP: "trace trap", signal.SIGFPE: "floating point exception",
               signal.SIGILL: "illegal hardware instruction", signal.SIGKILL: "killed"}
B, DIM, RED, GRN, YEL, CYN, END = "\033[1m", "\033[2m", "\033[31m", "\033[32m", "\033[33m", "\033[36m", "\033[0m"


def command_for(args):
    cmd = shlex.join(args)
    files = []
    tokens = [w for t in args for w in (shlex.split(t) if " " in t else [t])]
    for t in tokens:
        p = Path(t)
        if p.suffix in (".c", ".py") and p.exists() and p not in files:
            files.append(p)
        elif t.startswith("./") and p.with_suffix(".c").exists() and p.with_suffix(".c") not in files:
            files.append(p.with_suffix(".c"))
    return cmd, files


def run(cmd):
    r = subprocess.run(["/bin/zsh", "-c", cmd], capture_output=True, text=True)
    out = (r.stdout + r.stderr).rstrip()
    code = r.returncode
    sig = -code if code < 0 else (code - 128 if code > 128 else 0)
    if sig and "zsh:" not in out:
        name = ZSH_SIGNALS.get(sig, f"signal {sig}")
        out += f"\nzsh: {name}  {cmd.split('&&')[-1].strip()}"
    return code, re.sub(r"/(Users|home)/[^/\s]+", "~", out)


def query_episode(cmd, files, code, output):
    lang = "c" if any(f.suffix == ".c" for f in files) else "python"
    etype = get_error_type(output)
    return dict(id="live", lang=lang, cmd=cmd, exit_code=code, error_output=output[-4000:],
                code={f.name: f.read_text() for f in files}, recent_cmds=[], root_cause=None,
                error_type=etype, category=CATEGORY.get(etype, "other"))


def last_line(text):
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    return lines[-1][:110] if lines else ""


def fix_of(e):
    parts = [e.get("fix_desc") or "", e.get("fix_diff") or e.get("fix_code") or ""]
    return "\n".join(p.strip() for p in parts if p and p.strip())


def show(name, scores, history, top, seconds):
    order = np.argsort(-scores)[:top]
    print(f"\n{B}{CYN}{name}{END} {DIM}({seconds:.1f}s){END}")
    for rank, j in enumerate(order, 1):
        h = history[j]
        print(f"  {B}#{rank}{END} {YEL}{h['root_cause']}{END} {DIM}score {scores[j]:.3f} · {h['id']}{END}")
        print(f"     {DIM}past error:{END} {last_line(h['error_output'])}")
        if rank == 1:
            fix = fix_of(h)
            if fix:
                print(f"     {GRN}past fix:{END}")
                for l in fix.splitlines()[:12]:
                    print(f"       {l}")


def main():
    ap = argparse.ArgumentParser(prog="feb3", description="run a command; if it fails, find the past episode with the same fix")
    ap.add_argument("command", nargs=argparse.REMAINDER, help="the command to run, exactly as you would type it")
    ap.add_argument("--history", default="episodes_real.jsonl")
    ap.add_argument("--matcher", default="gradient_boosting", help="feature matcher checkpoint name")
    ap.add_argument("--no-neural", action="store_true")
    ap.add_argument("--top", type=int, default=3)
    ap.add_argument("--all-history", action="store_true", help="search all episodes, not only the earliest 60%%")
    ap.add_argument("--per-cause", type=int, default=1, help="past episodes kept per bug type, drawn as in the evaluation (0 = all)")
    a = ap.parse_args()

    if not a.command:
        ap.error("give a command to run, e.g. feb3 python script.py")
    cmd, files = command_for(a.command)
    print(f"{DIM}$ {cmd}{END}")
    code, output = run(cmd)
    print(output)
    if code == 0:
        print(f"\n{GRN}command succeeded, nothing to look up{END}")
        return
    q = query_episode(cmd, files, code, output)
    history = load(a.history)
    if not a.all_history:
        history = temporal_split(history)[0]
    if a.per_cause:
        from run_experiments import draw_history
        history = draw_history(history, a.per_cause, seed=1000 * a.per_cause)
    print(f"\n{RED}{B}failed (exit {code}){END} · error type {q['error_type']} · searching {len(history)} past episodes")

    t = time.time()
    show("TF-IDF on error text (baseline)", tfidf_scores(history, [q], "error")[0], history, a.top, time.time() - t)

    t = time.time()
    with open(CKPT / f"feature_matcher_{a.matcher}.pkl", "rb") as f:
        fm = pickle.load(f)
    show(f"Feature matcher ({a.matcher.replace('_', ' ')})", fm.scores(history, [q])[0], history, a.top, time.time() - t)

    if not a.no_neural:
        ce_dir = CKPT / "unixcoder-base"
        if not (ce_dir / "config.json").exists():
            print(f"\n{DIM}cross-encoder checkpoint not found at {ce_dir}, skipping{END}")
            return
        t = time.time()
        from sentence_transformers import CrossEncoder
        model = CrossEncoder(str(ce_dir), num_labels=1, max_length=512)
        qt = view(q, "full")
        s = np.asarray(model.predict([[qt, view(h, "full")] for h in history], batch_size=32, show_progress_bar=False))
        show("Cross-encoder (UniXcoder)", s, history, a.top, time.time() - t)


if __name__ == "__main__":
    main()