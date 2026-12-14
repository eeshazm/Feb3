# Data Card: Feb3 debugging-episode datasets

Feb3 matches a new failing command to a past failing command with the same root cause. This card describes the datasets we built for training and evaluating it (CS 441, Fall 2026).

## Summary

| Dataset | File (`data/processed/`) | Records | Split | Labels | Used for |
|---|---|---|---|---|---|
| Generated: training developer (seed 7) | `episodes_train_dev.jsonl` | 264 episodes | 211 train / 53 val (by time) | exact root cause + verified fix | training, validation |
| Generated: test developer (seed 441) | `episodes_test_user.jsonl` | 264 episodes | test | exact root cause + verified fix | test |
| Real replay on macOS (seed 441) | `episodes_real.jsonl` | 132 episodes | test | exact root cause + verified fix | test |
| Stack Overflow questions | `so_episodes.jsonl` | 3,737 questions | 3,367 train / 370 val | regex error type only | error taxonomy and analysis |
| Stack Overflow duplicate pairs (train) | `so_dup_train.jsonl` | 828 duplicate queries, 4,609 originals | train | moderator "duplicate of" links | training |
| Stack Overflow duplicate test | `so_dup_test.jsonl` (= `so_dup_test_frozen.jsonl`) | 80 queries, 346 originals | test | moderator "duplicate of" links | test |

Raw Stack Overflow downloads (`data/raw/so_questions.jsonl`, `so_duplicate_pairs.jsonl`, `so_originals.jsonl`) and the replay ground truth (`data/raw/replay_truth.jsonl`) are also in the repo. Raw terminal recordings from the shell hook stay on the recording machine and are not published.

## Sources and collection

**Bug-injection generator** (`generator/generate_episodes.py`). 22 bug templates (10 C, 12 Python), e.g. off-by-one write, double free, use-after-free, null dereference, missing link flag, missing include, missing Python package, unset environment variable, missing return. Each template is filled with randomized names, sizes and build flags, compiled and run with the real toolchain, then the known fix is applied and the program is run again. Every generated episode failed with the bug and succeeded with the fix. Two independent "developers" are generated with different seeds.

**Shell hook and real-machine replay** (`hook/feb3.zsh`, `hook/replay_episodes.py`, `hook/build_episodes.py`). The hook records each command's text, exit code, directory, git branch and time, and records the terminal with `script`, using invisible markers to cut out each command's output. The replay runner fed 132 generated bugs into a real interactive zsh on a MacBook (Apple Silicon, clang), one command at a time, with filler commands, failed retries in 40% of episodes, and the fix applied as an edit. All 132 episodes failed and then succeeded. macOS output often differs from Linux (e.g. a double free ends in `Trace/BPT trap: 5`; a wild write ends in `bus error`).

**Stack Overflow** (`scraper/scrape_stackoverflow.py`, Stack Exchange API v2.3). Questions from 18 tags (e.g. `segmentation-fault`, `undefined-reference`, `cuda`, `importerror`), sorted by votes. A question is kept only if it has an accepted answer, a non-negative score, a C, C++, CUDA or Python tag, and a code block that looks like error output. Duplicate pairs come from questions closed as duplicates, linked by moderators to an original question.

## Labels

- Generated and replayed episodes: the root cause is known by construction (one of 22 bug types), and the fix is verified by re-running.
- Stack Overflow pairs: a duplicate and its linked original are a same-cause pair (moderator label).
- All records are also tagged with a heuristic 34-pattern error type in 4 categories (C memory, C build/arithmetic, Python runtime, Python environment). This tag is used for analysis and as a model feature, never as an evaluation label.

## Splits and leakage controls

- Episode test sets are ordered by time: the earliest 60% form the history pool, the latest 40% are queries (106 generated, 53 real). Queries whose bug type never appears in the pool are excluded (none occurred).
- 6 of the 22 bug types (every fourth alphabetically: `c_big_stack_array`, `c_missing_link_flag`, `c_use_after_free`, `py_filename_typo`, `py_missing_return`, `py_shape_mismatch`) are excluded from all training.
- Stack Overflow pairs are split 90/10 by the original question, so no original is in both train and test. Duplicate questions that also appear in the test split are removed from training. Only duplicates whose question contains a real error block (at least 15 characters) are used as queries. The test set was frozen before the final round of scraping.
- A Stack Overflow query's language comes from its own tag, never from its original.

## Record format (episodes)

One JSON object per line. Main fields:

| Field | Meaning |
|---|---|
| `id` | episode id (e.g. `replay0107`) |
| `source` | `generated_train`, `generated_test`, `replay`, `so_duplicates`, ... |
| `lang` | `c` or `python` (`cpp`/`cuda` for some Stack Overflow records) |
| `cmd` | the failing command |
| `exit_code` | its exit code |
| `error_output` | terminal output of the failing command (home paths replaced by `~`) |
| `code` | `{file name: source}` at the time of the failure |
| `recent_cmds` | the previous commands |
| `root_cause` | bug type (episodes) or linked original id (Stack Overflow) |
| `fix_desc`, `fix_diff` / `fix_code` | the fix that worked |
| `error_type`, `category` | heuristic error tags |
| `timestamp`, `split` | ordering and split |
| `role`, `has_error_block` | Stack Overflow duplicate sets only: query or history, and whether the text contains error output |

## Statistics

- Median error length: about 200 characters for episodes, 335 for Stack Overflow questions, 377 for the Stack Overflow duplicate test.
- Look-alikes (final error line shared by more than one bug type, after removing names and numbers): 38% of generated test episodes, 39% of real replay episodes.
- Only 33 of the 346 Stack Overflow test originals contain error output; the rest are prose questions.

## Intended use and limitations

- Intended for research on matching debugging episodes by root cause. Not intended to rank or evaluate developers.
- Programs are small, single-file and built from 22 templates; real projects are larger and messier, so absolute accuracy on real-world bugs will be lower.
- The real replay episodes ran on one machine (macOS, Apple Silicon) and replay template bugs rather than everyday development work.
- Stack Overflow text is user-generated and may contain errors.

## Privacy and licensing

- Home-directory paths and user names are replaced by `~`. Stack Overflow author display names are kept with each record for attribution, as the license requires.
- Stack Overflow content is licensed CC BY-SA 4.0; every record keeps its URL. Generated and replayed episodes are released with the project code.
