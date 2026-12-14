import argparse, html, json, os, re, time
from collections import Counter

import requests
from bs4 import BeautifulSoup

API = "https://api.stackexchange.com/2.3"
KEY = os.environ.get("SE_KEY")
OUT_DIR = "data/raw"
Q_PATH = f"{OUT_DIR}/so_questions.jsonl"
D_PATH = f"{OUT_DIR}/so_duplicate_pairs.jsonl"
O_PATH = f"{OUT_DIR}/so_originals.jsonl"

DEFAULT_TAGS = ["segmentation-fault", "c", "c++", "cuda", "malloc", "valgrind",
                "address-sanitizer", "linker-errors", "undefined-reference",
                "python", "numpy", "pytorch", "importerror", "keyerror",
                "typeerror", "indexerror", "recursion", "filenotfounderror"]

LANG_TAGS = [("cuda", "cuda"), ("c++", "cpp"), ("c", "c"),
             ("pytorch", "python"), ("numpy", "python"), ("python-3.x", "python"), ("python", "python")]

ERROR_TYPES = [
    ("asan_heap_overflow",   r"heap-buffer-overflow"),
    ("asan_stack_overflow",  r"stack-buffer-overflow"),
    ("asan_use_after_free",  r"heap-use-after-free"),
    ("double_free",          r"double free|double-free|pointer being freed was not allocated"),
    ("stack_exhaustion",     r"stack-overflow on address|stack overflow"),
    ("segfault",             r"Segmentation fault|SIGSEGV|segfault"),
    ("fpe",                  r"Floating point exception|SIGFPE|division by zero"),
    ("abort",                r"Aborted|\babort\b|IOT instruction|SIGABRT"),
    ("bus_error",            r"bus error|SIGBUS"),
    ("trace_trap",           r"trace trap|Trace/BPT trap|SIGTRAP"),
    ("gdb_bad_access",       r"Cannot access memory at address"),
    ("memcheck",             r"UNADDRESSABLE ACCESS|access violations?|Invalid (read|write) of size"),
    ("cuda_error",           r"CUDA error|illegal memory access|cudaError"),
    ("linker_undefined_ref", r"undefined reference|unresolved external|Undefined symbols|first referenced"),
    ("linker_other",         r"LNK\d{4}|multiple definition of"),
    ("implicit_decl",        r"implicit declaration|was not declared in this scope|call to undeclared function"),
    ("missing_header",       r"fatal error: \S+\.(h|hpp|cuh): No such file"),
    ("c_type_mismatch",      r"incompatible pointer type|incompatible types?"),
    ("py_ModuleNotFound",    r"ModuleNotFoundError|No module named"),
    ("py_ImportName",        r"ImportError: cannot import name"),
    ("py_ImportError",       r"ImportError"),
    ("py_KeyError",          r"KeyError"),
    ("py_IndexError",        r"IndexError"),
    ("py_TypeError",         r"TypeError"),
    ("py_ValueError_shape",  r"ValueError.*(shape|dimension|broadcast)"),
    ("py_RecursionError",    r"RecursionError|maximum recursion depth"),
    ("py_FileNotFound",      r"FileNotFoundError|No such file or directory"),
    ("heap_corruption",      r"malloc\(\): |free\(\): |corrupted (size|double-linked|top)"),
    ("asan_other",           r"AddressSanitizer"),
    ("gdb_backtrace",        r"(?m)^#\d+\s+0x[0-9a-f]+ in "),
    ("cuda_oom",             r"CUDA out of memory"),
    ("c_compile_error",      r"(?m)(^|: )(fatal )?error\s*:"),
    ("c_compile_warning",    r"(?m)(^|: )warning: "),
    ("py_other_exception",   r"(?m)^\s*[\w.]+(Error|Exception): "),
]
CATEGORY = {
    "asan_heap_overflow": "c_memory", "asan_stack_overflow": "c_memory", "asan_use_after_free": "c_memory",
    "double_free": "c_memory", "stack_exhaustion": "c_memory", "segfault": "c_memory", "cuda_error": "c_memory",
    "fpe": "c_build_arith", "linker_undefined_ref": "c_build_arith", "implicit_decl": "c_build_arith",
    "missing_header": "c_build_arith", "py_ImportName": "py_env",
    "c_type_mismatch": "c_build_arith", "abort": "c_memory", "gdb_bad_access": "c_memory",
    "py_KeyError": "py_runtime", "py_IndexError": "py_runtime", "py_TypeError": "py_runtime",
    "py_ValueError_shape": "py_runtime", "py_RecursionError": "py_runtime",
    "py_ModuleNotFound": "py_env", "py_FileNotFound": "py_env",
    "heap_corruption": "c_memory", "asan_other": "c_memory", "gdb_backtrace": "c_memory",
    "cuda_oom": "py_runtime", "c_compile_error": "c_build_arith",
    "c_compile_warning": "c_build_arith", "py_other_exception": "py_runtime",
    "bus_error": "c_memory", "trace_trap": "c_memory",
    "linker_other": "c_build_arith", "memcheck": "c_memory", "py_ImportError": "py_env",
}
TARGET_LANGS = ("c", "cpp", "cuda", "python")
ERROR_RE = re.compile(r"^\s*(Traceback \(most recent call last\)|[\w.]*(Error|Exception)\b|(\S+:\d+(:\d+)?: )?(fatal )?(error|warning)\b|"
                      r".*Segmentation fault|.*core dumped|.*SIGSEGV|==\d+==\s*ERROR: AddressSanitizer|.*undefined reference|collect2|"
                      r"Aborted|.*double free|.*illegal memory access|.*Cannot access memory|zsh: |bash: )", re.M)

CODE_LINE_RE = re.compile(r"[;{}]\s*$|^\s*(#include|def |import |from \w+ import|class |return\b)")

def looks_like_error(block):
    if not ERROR_RE.search(block):
        return False
    lines = [l for l in block.splitlines() if l.strip()]
    code_lines = sum(bool(CODE_LINE_RE.search(l)) for l in lines)
    return code_lines < 0.5 * max(len(lines), 1)


def get_lang(tags, code):
    for tag, lang in LANG_TAGS:
        if tag in tags:
            return lang
    return "unknown"


def get_error_type(error_text):
    for name, pattern in ERROR_TYPES:
        if re.search(pattern, error_text, re.I):
            return name
    return "other"

def call(path, site=True, **params):
    if site:
        params["site"] = "stackoverflow"
    if KEY:
        params["key"] = KEY
    for attempt in range(5):
        r = requests.get(f"{API}{path}", params=params, timeout=30)
        data = r.json()
        if "error_id" in data:
            if data.get("error_name") == "throttle_violation":
                print("  throttled, sleeping 30s"); time.sleep(30); continue
            raise RuntimeError(data)
        if data.get("backoff"):
            time.sleep(data["backoff"])
        return data
    raise RuntimeError("too many retries")


def make_filter():
    include = ("question.body;question.closed_details;question.closed_reason;"
               "question.accepted_answer_id;answer.body")
    return call("/filters/create", site=False, include=include, unsafe="false", base="default")["items"][0]["filter"]

def split_blocks(body_html):
    soup = BeautifulSoup(body_html or "", "html.parser")
    blocks = [html.unescape(pre.get_text()) for pre in soup.find_all("pre")]
    errors = [b for b in blocks if looks_like_error(b)]
    code = [b for b in blocks if not looks_like_error(b)]
    for pre in soup.find_all("pre"):
        pre.decompose()
    return code, errors, soup.get_text(" ", strip=True)


def html_to_text(body_html):
    return BeautifulSoup(body_html or "", "html.parser").get_text("\n").strip()

def fetch_answers(question_ids, flt):
    answers, page = {}, 1
    ids = ";".join(map(str, question_ids))
    while ids:
        d = call(f"/questions/{ids}/answers", filter=flt, pagesize=100, page=page, sort="votes", order="desc")
        for a in d["items"]:
            answers.setdefault(a["question_id"], []).append(a)
        if not d.get("has_more"):
            break
        page += 1
    return answers

def scrape_questions(tag, page, flt, seen, body=None):
    extra = {"body": body} if body else {}
    d = call("/search/advanced", tagged=tag, accepted="True", sort="votes", order="desc",
             page=page, pagesize=100, filter=flt, **extra)
    qs = [q for q in d["items"] if q["question_id"] not in seen and q.get("score", 0) >= 0]
    answers = fetch_answers([q["question_id"] for q in qs], flt) if qs else {}
    records = []
    for q in qs:
        code, errors, prose = split_blocks(q.get("body"))
        if not errors:
            continue
        ans = answers.get(q["question_id"], [])
        accepted = next((a for a in ans if a.get("is_accepted")), None)
        if accepted is None:
            continue
        code_s, err_s = "\n\n".join(code)[:4000], "\n\n".join(errors)[:4000]
        lang = get_lang(q["tags"], code_s)
        if lang not in TARGET_LANGS:
            continue
        etype = get_error_type(err_s)
        records.append(dict(
            source="stackoverflow", id=q["question_id"], url=q["link"],
            title=html.unescape(q["title"]), tags=q["tags"], score=q["score"],
            creation_date=q["creation_date"],
            lang=lang,
            error_type=etype, category=CATEGORY.get(etype, "other"),
            code=code_s, error_text=err_s, question_text=prose[:3000],
            verified_fix=html_to_text(accepted["body"])[:4000],
            other_fixes=[html_to_text(a["body"])[:2000] for a in ans
                         if not a.get("is_accepted") and a.get("score", 0) > 0][:3],
            license="CC BY-SA 4.0", author=q.get("owner", {}).get("display_name")))
    return records, d

def scrape_duplicates(tag, page, flt):
    d = call("/search/advanced", tagged=tag, closed="True", sort="votes", order="desc",
             page=page, pagesize=100, filter=flt)
    pairs = []
    for q in d["items"]:
        det = q.get("closed_details") or {}
        if (q.get("closed_reason") or "").lower() != "duplicate" or det.get("on_hold"):
            continue
        if get_lang(q["tags"], "") not in TARGET_LANGS:
            continue
        code, errors, prose = split_blocks(q.get("body"))
        for orig in det.get("original_questions", []):
            pairs.append(dict(dup_id=q["question_id"], dup_title=html.unescape(q["title"]),
                              dup_error_text="\n\n".join(errors)[:3000], dup_code="\n\n".join(code)[:3000],
                              dup_text=prose[:2000], orig_id=orig["question_id"],
                              orig_title=html.unescape(orig["title"]), tag=tag,
                              url=q["link"], license="CC BY-SA 4.0"))
    return pairs, d

def fetch_originals(flt):
    ids = sorted({json.loads(l)["orig_id"] for l in open(D_PATH)})
    done = load_seen(O_PATH, "id")
    todo = [i for i in ids if i not in done]
    with open(O_PATH, "a") as f:
        for b in range(0, len(todo), 100):
            batch = todo[b:b + 100]
            d = call(f"/questions/{';'.join(map(str, batch))}", filter=flt, pagesize=100)
            answers = fetch_answers(batch, flt)
            for q in d["items"]:
                code, errors, prose = split_blocks(q.get("body"))
                ans = answers.get(q["question_id"], [])
                fix = next((a for a in ans if a.get("is_accepted")), None) or (ans[0] if ans else None)
                fix_code = split_blocks(fix["body"])[0] if fix else []
                f.write(json.dumps(dict(
                    id=q["question_id"], url=q["link"], title=html.unescape(q["title"]), tags=q["tags"],
                    lang=get_lang(q["tags"], ""), code="\n\n".join(code)[:4000],
                    error_text="\n\n".join(errors)[:4000], question_text=prose[:3000],
                    fix_text=html_to_text(fix["body"])[:4000] if fix else "",
                    fix_code="\n\n".join(fix_code)[:4000], license="CC BY-SA 4.0")) + "\n")
            print(f"originals {min(b + 100, len(todo))}/{len(todo)} | quota left {d.get('quota_remaining')}")

def load_seen(path, key):
    if not os.path.exists(path):
        return set()
    return {json.loads(l)[key] for l in open(path) if l.strip()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", nargs="+", default=DEFAULT_TAGS)
    ap.add_argument("--pages", type=int, default=3, help="pages of 100 per tag")
    ap.add_argument("--start-page", type=int, default=1)
    ap.add_argument("--no-dups", action="store_true")
    ap.add_argument("--body")
    ap.add_argument("--fetch-originals", action="store_true")

    args = ap.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)
    if not KEY:
        print("warning: SE_KEY not set -> ~300 requests/day")
    flt = make_filter()
    if args.fetch_originals:
        fetch_originals(flt)
        return
    seen_q = load_seen(Q_PATH, "id")
    seen_pairs = {(p["dup_id"], p["orig_id"]) for p in map(json.loads, open(D_PATH))} if os.path.exists(D_PATH) else set()
    stats = Counter()
    with open(Q_PATH, "a") as fq, open(D_PATH, "a") as fd:
        for tag in args.tags:
            for page in range(args.start_page, args.start_page + args.pages):
                recs, d = scrape_questions(tag, page, flt, seen_q, args.body)
                for r in recs:
                    fq.write(json.dumps(r) + "\n"); seen_q.add(r["id"])
                    stats[r["category"]] += 1
                n_pairs = 0
                if not args.no_dups:
                    pairs, _ = scrape_duplicates(tag, page, flt)
                    for p in pairs:
                        if (p["dup_id"], p["orig_id"]) not in seen_pairs:
                            fd.write(json.dumps(p) + "\n"); seen_pairs.add((p["dup_id"], p["orig_id"])); n_pairs += 1
                fq.flush(); fd.flush()
                print(f"{tag:22s} p{page}: +{len(recs)} questions, +{n_pairs} pairs | quota left {d.get('quota_remaining')}")
                if not d.get("has_more"):
                    break
    print("\nquestions by category (regex-derived):", dict(stats))
    print(f"total: {len(seen_q)} questions, {len(seen_pairs)} duplicate pairs")


if __name__ == "__main__":
    main()