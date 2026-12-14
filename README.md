# Feb3: A personalized daemon for recalling and adapting to past fixes

When a command fails, Feb3 finds the developer's past failure with the **same root cause** and shows the fix that worked last time using retrieval plus a cross-encoder re-ranker.



Dataset details are in [DATA_CARD.md](https://github.com/eeshazm/Feb3/blob/main/data/DATA_CARD.md).

## Repository layout

```
scraper/      Stack Overflow scraper (Stack Exchange API)
generator/    bug-injection generator (22 bug types, compiled and run)
hook/         zsh shell hook, log parser, real-machine replay runner
scripts/      data preparation, data summary, feb3 demo tool
models/       baselines, feature matcher, cross-encoder, experiment runner
tests/        unit tests and data checks
data/raw/     raw Stack Overflow downloads and replay ground truth
data/processed/  datasets used for training and evaluation
results/      metrics (JSON), per-query results, figures
```

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

The cross-encoder needs a GPU to train (we used an NVIDIA L4 on Google Colab); everything else runs on a laptop.

## Reproduce

All processed data is already in `data/processed/`, so steps 1–3 are optional.

1. **Stack Overflow data** (needs a Stack Exchange API key in `SE_KEY`):
   ```bash
   python scraper/scrape_stackoverflow.py --pages 3
   python scraper/scrape_stackoverflow.py --start-page 4 --pages 6
   python scraper/scrape_stackoverflow.py --start-page 10 --pages 10
   python scraper/scrape_stackoverflow.py --fetch-originals
   ```
2. **Generated episodes:** `python generator/generate_episodes.py` (seed 7 for the training developer, seed 441 for the test developer; see `--help`).
3. **Real-machine episodes** (macOS, zsh):
   ```bash
   python hook/replay_episodes.py --variants 6 --seed 441
   python hook/build_episodes.py
   ```
4. **Prepare and summarize data:**
   ```bash
   python scripts/prepare_data.py
   python scripts/summarize_data.py
   ```
5. **Baselines and feature matchers** (writes `results/matching_results.json`, `results/per_query_k1.json`, `results/figures/top1_vs_k.png`, and the trained models to `checkpoints/`):
   ```bash
   python models/run_experiments.py
   ```
6. **Cross-encoder** (GPU; run after step 5, it reuses the same history draws):
   ```bash
   python models/cross_encoder.py --name "N UniXcoder"
   ```

Tests: `pytest tests/`.

## The `feb3` command

Put `feb3` in front of any command. If it fails, Feb3 ranks your past episodes with TF-IDF, the feature matcher and the cross-encoder, and shows each method's top matches with the past fix.

```bash
alias feb3="python $PWD/scripts/feb3_cli.py"
feb3 python demo/score_diffs.py
feb3 zsh -c 'gcc -g -fsanitize=address -fno-omit-frame-pointer -o demo/vocab_lookup demo/vocab_lookup.c -lm && ./demo/vocab_lookup'
```

By default the history is one earlier real episode per bug type, as in the evaluation (`--per-cause 0` uses all earlier episodes). It needs `checkpoints/feature_matcher_gradient_boosting.pkl` (from step 5) and `checkpoints/unixcoder-base/` (from step 6); without the cross-encoder checkpoint, that ranking is skipped.

## Shell hook: recording your own terminal sessions

`hook/feb3.zsh` (zsh only) records every command you run and its output, so failures become episodes Feb3 can learn from and match against.

**Turn it on (per terminal):**
```bash
source ~/path/to/Feb3/hook/feb3.zsh
```
This starts a recorded session in the same terminal. Use it normally; type `exit` to stop recording and return to your original shell.

**What it records** (all stored locally in `~/.feb3/`, never uploaded):
- `~/.feb3/commands.log`: one line per command with start time, exit code, working directory, git branch and the command text (base64-encoded).
- `~/.feb3/sessions/*.typescript`: the terminal recording made with `script`. The hook writes invisible markers before and after each command, so each command's output can be cut out exactly.

**Turn it on for every terminal (optional):** add the `source` line above to the end of your `~/.zshrc`. To skip recording in a particular terminal, start it with `FEB3_OFF=1 zsh`. To turn it off permanently, remove the line.

**Turn the recordings into episodes:**
```bash
python hook/build_episodes.py    # builds episodes (first failing command, retries, the command that succeeded)
```
It uses `hook/parse_log.py` (`load_commands()`), which pairs each logged command with its recorded output.
`build_episodes.py` joins the log with the ground-truth file written by `hook/replay_episodes.py`; for your own sessions there is no ground-truth root cause, so the episodes are unlabeled until you tag them.

**Privacy:** recordings contain everything shown in your terminal. Home paths are replaced by `~` when episodes are built, but review the raw files before sharing them. `.gitignore` excludes the raw logs.

## Data and licensing

Stack Overflow content is CC BY-SA 4.0, with a URL kept for every record. Home paths are scrubbed from all text. Raw terminal recordings are never committed.
## Authors
* **Parnavi Kulkarni** - [@ParnaviKulkarni](https://github.com/ParnaviKulkarni)
* **Eesha Mustafeez** - [@eeshazm](https://github.com/eeshazm)
