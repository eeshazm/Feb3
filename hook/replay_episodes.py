import argparse, json, os, platform, random, subprocess, sys, tempfile, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "generator"))
from generate_episodes import CAUSES, REPOS, names

FILLER = ["ls", "pwd", "git status --short 2>/dev/null | head -3", "cat {main} | head -5", "wc -l {main}"]


def build_episode(cause, rng, run_root, idx):
    n = names(rng)
    ep = CAUSES[cause](n, rng)
    ep_id = f"replay{idx:04d}"
    work = run_root / rng.choice(REPOS) / ep_id
    for name, src in ep["files"].items():
        p = work / name; p.parent.mkdir(parents=True, exist_ok=True); p.write_text(src)
    for name, src in ep["fix_files"].items():
        p = work / ".feb3_fix" / name; p.parent.mkdir(parents=True, exist_ok=True); p.write_text(src)
    main = next(iter(ep["files"]))
    cmds = [f"cd {work}"] + [c.format(main=main) for c in rng.sample(FILLER, 2)]
    cmds.append(ep["cmd"])
    if rng.random() < 0.4:
        cmds.append(ep["cmd"])
    cmds.append("cp -R .feb3_fix/. .")
    cmds.append(ep.get("fix_cmd") or ep["cmd"])
    truth = dict(id=ep_id, cwd=str(work), root_cause=cause, lang=ep["lang"], cmd=ep["cmd"],
                 fix_cmd=ep.get("fix_cmd"), fix_desc=ep["fix_desc"], fix_diff=ep["fix_diff"],
                 code=ep["files"], fixed_code=ep["fix_files"])
    return cmds, truth


def run_session(cmd_lines, feb3_dir):
    sessions = feb3_dir / "sessions"; sessions.mkdir(parents=True, exist_ok=True)
    rec = sessions / f"replay-{time.strftime('%Y%m%d-%H%M%S')}.typescript"
    zdot = Path(tempfile.mkdtemp(prefix="feb3_zdot_"))
    queue = zdot / "queue.txt"
    pre = [f"source {os.environ['VIRTUAL_ENV']}/bin/activate"] if os.environ.get("VIRTUAL_ENV") else []
    queue.write_text("\n".join(pre + cmd_lines) + "\n")
    (zdot / ".zshrc").write_text(f"""source {ROOT / 'hook' / 'feb3.zsh'}
setopt ignore_eof
FEB3_LINES=("${{(@f)$(<{queue})}}")
typeset -i FEB3_I=0
feb3_feed() {{
  (( FEB3_I++ ))
  if (( FEB3_I > ${{#FEB3_LINES}} )); then BUFFER="exit"; else BUFFER="${{FEB3_LINES[FEB3_I]}}"; fi
  zle accept-line
}}
zle -N zle-line-init feb3_feed
""")
    env = dict(os.environ, ZDOTDIR=str(zdot), FEB3_REC=str(rec), ASAN_OPTIONS="detect_leaks=0")
    if platform.system() == "Darwin":
        argv, stdin = ["script", "-q", "-F", str(rec), "zsh", "-i"], None
    else:
        argv, stdin = ["script", "-q", "-f", "-c", "zsh -i", str(rec)], subprocess.DEVNULL
    subprocess.run(argv, env=env, stdin=stdin, stdout=subprocess.DEVNULL,
                   stderr=subprocess.DEVNULL, timeout=1800)
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", type=int, default=3)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--run-root", default=str(Path.home() / "feb3_runs"))
    ap.add_argument("--truth", default=str(ROOT / "data" / "raw" / "replay_truth.jsonl"))
    a = ap.parse_args()
    rng = random.Random(a.seed)
    jobs = [c for c in CAUSES for _ in range(a.variants)]
    rng.shuffle(jobs)
    run_root = Path(a.run_root); run_root.mkdir(parents=True, exist_ok=True)
    lines, truths = [], []
    for i, cause in enumerate(jobs):
        cmds, truth = build_episode(cause, rng, run_root, i)
        lines += cmds; truths.append(truth)
    feb3_dir = Path(os.environ.get("FEB3_DIR", Path.home() / ".feb3"))
    rec = run_session(lines, feb3_dir)
    Path(a.truth).parent.mkdir(parents=True, exist_ok=True)
    with open(a.truth, "a") as f:
        for t in truths:
            t["session"] = str(rec); f.write(json.dumps(t) + "\n")
    print(f"ran {len(truths)} episodes ({len(lines)} commands) -> {rec}")
    print(f"ground truth -> {a.truth}")


if __name__ == "__main__":
    main()