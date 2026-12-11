#!/usr/bin/env python3
"""
Feb3 - Stack Overflow scraper

Collects C, C++ and CUDA questions closed as duplicates, extracts and cleans
their error messages, and saves one record per question to so_records.jsonl.

Run:  set SE_KEY=your_key   then   python stack_overflow_scraper.py
See the README for setup, caching and output fields.
"""

"""
OUTPUT (so_records.jsonl, one JSON object per line)
  id            question id
  role          "duplicate" or "original"
  title         question title
  tags          list of tags
  date          creation date, YYYY-MM-DD
  error_raw     the error block pulled from the question (None if not found)
  error_text    error_raw after cleaning (None if not found)
  fix           accepted answer as plain text (None if no accepted answer)
  duplicate_of  ids of the original question(s), for duplicates
  duplicates    ids of questions marked as duplicates of this one, for originals
  link          URL of the question
"""

import html
import json
import os
import re
import sys
import time
from datetime import datetime, timezone

import requests
from bs4 import BeautifulSoup

# ---------------------------------------------------------------- settings
API = "https://api.stackexchange.com/2.3"
SITE = "stackoverflow"
KEY = os.environ.get("SE_KEY")

TAGS = [
    "cuda",
    "segmentation-fault",
    "stack-overflow",
    "memory-leaks",
    "malloc",
    "linker-errors",
    "undefined-reference",
    "pthreads",
    "valgrind",
    "gcc",
]
MAX_PAGES_PER_TAG = 20         
RAW_DIR = "raw"
OUT_FILE = "so_records.jsonl"

session = requests.Session()


# - API helper
def call(path, params, use_site=True):
    # One API request, with throttling and simple retries.
    params = dict(params)
    if use_site:
        params["site"] = SITE
    if KEY:
        params["key"] = KEY
    for attempt in range(5):
        try:
            r = session.get(API + path, params=params, timeout=60)
            data = r.json()
        except (requests.RequestException, ValueError) as e:
            print(f"  network problem ({e}); retrying in 10s")
            time.sleep(10)
            continue
        if "error_id" in data:
            if data["error_id"] == 502:  # throttled
                print("  throttled by API; waiting 60s")
                time.sleep(60)
                continue
            sys.exit(f"API error on {path}: {data.get('error_name')} - {data.get('error_message')}")
        if data.get("backoff"):
            time.sleep(data["backoff"])
        if "quota_remaining" in data and data["quota_remaining"] < 50:
            print(f"  WARNING: only {data['quota_remaining']} requests left today")
        return data
    sys.exit(f"Gave up on {path} after 5 tries")


def make_filter():
    # Ask the API to include question bodies, close details and answer bodies.
    include = ";".join([
        "question.body",
        "question.closed_details",
        "question.closed_reason",
        "question.accepted_answer_id",
        "question.tags",
        "closed_details.original_questions",
        "answer.body",
    ])
    data = call("/filters/create",
                {"include": include, "base": "default", "unsafe": "false"},
                use_site=False)
    return data["items"][0]["filter"]


def cached(name, fetch_fn):
    # Load raw/<name>.json if it exists, otherwise fetch and save it.
    os.makedirs(RAW_DIR, exist_ok=True)
    path = os.path.join(RAW_DIR, name + ".json")
    if os.path.exists(path):
        print(f"Using cached {path}")
        with open(path) as f:
            return json.load(f)
    data = fetch_fn()
    with open(path, "w") as f:
        json.dump(data, f)
    return data


def chunks(items, n=100):
    items = list(items)
    for i in range(0, len(items), n):
        yield items[i:i + n]


# - Downloading
def fetch_duplicates(filt):
    # Questions in TAGS that were closed as duplicates.
    found = {}
    for tag in TAGS:
        for page in range(1, MAX_PAGES_PER_TAG + 1):
            data = call("/search/advanced", {
                "tagged": tag, "closed": "True",
                "sort": "creation", "order": "desc",
                "page": page, "pagesize": 100, "filter": filt,
            })
            kept = 0
            for q in data.get("items", []):
                reason = (q.get("closed_reason") or "").lower()
                origs = (q.get("closed_details") or {}).get("original_questions") or []
                if reason.startswith("duplicate") and origs:
                    found[str(q["question_id"])] = q
                    kept += 1
            print(f"[{tag}] page {page}: {kept} duplicates kept, total {len(found)}")
            if not data.get("has_more"):
                break
    if not found:
        print("WARNING: no duplicates found. If closed questions were returned but none "
              "had original_questions, the filter may need adjusting.")
    return found


def fetch_by_ids(path_template, ids, filt):
    out = {}
    for group in chunks(sorted(set(ids))):
        data = call(path_template.format(";".join(map(str, group))),
                    {"pagesize": 100, "filter": filt})
        for item in data.get("items", []):
            key = item.get("question_id") if "answer_id" not in item else item["answer_id"]
            out[str(key)] = item
        print(f"  fetched {len(out)} so far")
    return out


# - Cleaning
ERROR_HINT = re.compile(
    r"(error|segmentation fault|core dumped|exception|traceback|abort|"
    r"undefined reference|illegal memory|stack overflow|sigsegv|sigabrt|sigbus|"
    r"double free|corrupted|fatal|failed|invalid|leak|cudaError|terminate called)",
    re.I,
)

# Questions in these languages come in through shared tags (e.g. "stack-overflow")
# but are outside Feb3's scope (C, C++, CUDA), so they are dropped.
SKIP_TAGS = {"java", "python", "javascript", "c#", "android", "kotlin", "php", "swift"}

# Header lines Valgrind prints on every run. They make all Valgrind output look
# alike, so they are removed.
BOILERPLATE = re.compile(
    r"(Memcheck, a memory error detector|Copyright \(C\)|Using Valgrind|"
    r"rerun with -h|^==\d+==\s*Command:|^==\d+==\s*$)"
)


def html_to_text(body):
    return BeautifulSoup(body or "", "html.parser").get_text("\n").strip()


def extract_error(body_html):
    # Pick the code block that looks most like error output, not source code.
    soup = BeautifulSoup(body_html or "", "html.parser")
    blocks = [b.get_text() for b in soup.find_all("pre")]
    candidates = [b for b in blocks if ERROR_HINT.search(b)]
    if not candidates:
        return None

    def score(block):
        hints = len(ERROR_HINT.findall(block))
        code_like = block.count(";") + block.count("{") + block.count("#include")
        return hints - 0.3 * code_like

    best = max(candidates, key=score)
    if score(best) <= 0:          # looks more like source code than an error
        return None
    lines = [ln for ln in best.strip().splitlines()
             if ln.strip() and not BOILERPLATE.search(ln.strip())]
    return "\n".join(lines[-40:])  # the real error is usually at the end


# Stricter pattern for text outside code boxes: the line must contain something
# that looks like an actual error message, not just a word like "segfault".
REAL_ERROR = re.compile(
    r"(\b(fatal )?error\s*:\s*\w|\berror C\d{4}|\bLNK\d{4}|undefined reference to|"
    r"invalid (read|write) of size|core dumped|abort trap|double free|"
    r"(free|malloc|realloc)\(\): |munmap_chunk|corrupted (size|double)|"
    r"terminate called|cudaError\w+|illegal memory access|stack smashing detected|"
    r"bus error|floating point exception|\bSIG(SEGV|ABRT|BUS|FPE)\b|"
    r"definitely lost|ld returned \d+ exit status|multiple definition of)",
    re.I,
)


def extract_error_inline(body_html):
    # Fallback when there is no error code box: collect error lines quoted in the
    # question text itself, e.g. "I get `undefined reference to foo`".
    soup = BeautifulSoup(body_html or "", "html.parser")
    for pre in soup.find_all("pre"):          # code boxes were already checked
        pre.decompose()
    pieces = [c.get_text() for c in soup.find_all("code")]          # inline `code`
    pieces += soup.get_text("\n").splitlines()                       # plain sentences
    lines, seen = [], set()
    for p in pieces:
        p = p.strip()
        if 8 <= len(p) <= 300 and REAL_ERROR.search(p) and p not in seen:
            seen.add(p)
            lines.append(p)
    text = "\n".join(lines[:10])
    return text if len(text) >= 15 else None


def normalize(text):
    # Remove details that change every run but don't matter.
    if not text:
        return None
    t = text
    t = re.sub(r"^==\d+==\s?", "", t, flags=re.M)                  # valgrind ==1234== prefixes
    t = re.sub(r"<source>:\d+(?::\d+)?", "<source>:<LINE>", t)     # <source>:4:12
    t = re.sub(r"^\s*\d+\s*\|", " |", t, flags=re.M)               # gcc " 4 |" line gutters
    t = re.sub(r"0x[0-9a-fA-F]+", "<ADDR>", t)                                  # memory addresses
    t = re.sub(r"(?:[A-Za-z]:)?(?:[\\/][\w.\-~]+)+[\\/]([\w.\-]+)", r"\1", t)  # paths -> file name
    t = re.sub(r"(\.\w{1,5}):\d+(?::\d+)?", r"\1:<LINE>", t)                   # file.c:42:7
    t = re.sub(r"\bline \d+", "line <LINE>", t, flags=re.I)
    t = re.sub(r"\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}:\d{2}(?:\.\d+)?", "<TIME>", t)
    t = re.sub(r"\b(pid|PID|thread|Thread|tid)\s*[:#]?\s*\d+", r"\1 <NUM>", t)
    t = re.sub(r"[ \t]+", " ", t)
    return t.strip()


def to_date(ts):
    return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%d") if ts else None


# - main
def main():
    if not KEY:
        print("No SE_KEY set: you get only 300 requests/day. See the setup notes at the top.\n")

    filt = cached("filter", make_filter)

    print("Step 1/3: duplicate questions")
    dups = cached("duplicates", lambda: fetch_duplicates(filt))
    before = len(dups)
    dups = {k: q for k, q in dups.items() if not set(q.get("tags", [])) & SKIP_TAGS}
    print(f"  dropped {before - len(dups)} questions in other languages")

    original_ids = {str(o["question_id"])
                    for q in dups.values()
                    for o in q["closed_details"]["original_questions"]}
    print(f"Step 2/3: {len(original_ids)} original questions")
    originals = cached("originals", lambda: fetch_by_ids("/questions/{}", original_ids, filt))

    answer_ids = {q["accepted_answer_id"]
                  for q in list(dups.values()) + list(originals.values())
                  if q.get("accepted_answer_id")}
    print(f"Step 3/3: {len(answer_ids)} accepted answers")
    answers = cached("answers", lambda: fetch_by_ids("/answers/{}", answer_ids, filt))

    # reverse links: original -> its duplicates
    dup_children = {}
    for qid, q in dups.items():
        for o in q["closed_details"]["original_questions"]:
            dup_children.setdefault(str(o["question_id"]), []).append(int(qid))

    def record(q, role):
        qid = str(q["question_id"])
        raw = extract_error(q.get("body"))
        source = "code_block" if raw else None
        if not raw:
            raw = extract_error_inline(q.get("body"))
            source = "inline" if raw else None
        ans = answers.get(str(q.get("accepted_answer_id")))
        return {
            "id": int(qid),
            "role": role,
            "title": html.unescape(q.get("title", "")),
            "tags": q.get("tags", []),
            "date": to_date(q.get("creation_date")),
            "error_raw": raw,
            "error_text": normalize(raw),
            "text_source": source,          # "code_block", "inline", or None
            "fix": html_to_text(ans["body"])[:3000] if ans else None,
            "duplicate_of": [o["question_id"] for o in q["closed_details"]["original_questions"]]
                            if role == "duplicate" else [],
            "duplicates": dup_children.get(qid, []),
            "link": q.get("link"),
        }

    records = [record(q, "duplicate") for q in dups.values()]
    records += [record(q, "original") for qid, q in originals.items() if qid not in dups]

    with open(OUT_FILE, "w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")

    # quick health report
    with_error = {r["id"] for r in records if r["error_text"]}
    usable = sum(1 for r in records
                 if r["role"] == "duplicate" and r["id"] in with_error
                 and any(o in with_error for o in r["duplicate_of"]))
    print("\nDone.")
    print(f"  records written:          {len(records)}  -> {OUT_FILE}")
    print(f"  records with error text:  {len(with_error)}"
          f"  (code box: {sum(1 for r in records if r['text_source'] == 'code_block')},"
          f" inline: {sum(1 for r in records if r['text_source'] == 'inline')})")
    print(f"  usable duplicate pairs:   {usable}  (both sides have error text)")
    print(f"  records with a fix:       {sum(1 for r in records if r['fix'])}")


if __name__ == "__main__":
    main()
