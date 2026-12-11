# Feb3
Finds past errors with the same root cause and adapts their fixes, using retrieval plus a cross-encoder re-ranker.
## 1. Collect data (Stack Overflow scraper)

Collects C, C++ and CUDA questions closed as duplicates, extracts and cleans
their error messages, and saves them to `scraper/so_records.jsonl`.

**API key (recommended):** register an app at https://stackapps.com/apps/oauth/register
and copy the Key. Without one you get 300 requests/day; with one, 10,000.

```cmd
cd scraper
set SE_KEY=your_key_here          # Mac/Linux: export SE_KEY=your_key_here
python test_cleaning.py           # check the cleaning functions
python stack_overflow_scraper.py
```

- Downloads are cached in `scraper/raw/`. Delete it to download fresh data.
- Set `MAX_PAGES_PER_TAG = 2` in the script for a quick test run.
- Output fields: `id`, `role` (duplicate/original), `title`, `tags`, `date`,
  `error_text` (cleaned error), `fix` (accepted answer), `duplicate_of`, `link`.