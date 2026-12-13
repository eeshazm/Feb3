"""
Feb3 debugging-episode generator.

Injects known bugs into small C and Python programs, actually compiles/runs them,
and records the REAL error output together with the ground-truth root cause and fix.
Each fix is also applied and re-run to verify it works (exit code 0), so the same
episodes can later be used to auto-check LLM-adapted fixes.

Usage:
    python generate_episodes.py --variants 12 --seed 441 --out data/episodes.jsonl
"""
import argparse, json, os, random, shutil, subprocess, sys, tempfile, datetime

# ---------------------------------------------------------------- context pools
DOMAINS = [
    ("sensor", "reading", "temperature"), ("grade", "score", "student"),
    ("packet", "byte", "payload"), ("pixel", "intensity", "image"),
    ("order", "price", "invoice"), ("particle", "mass", "sim"),
    ("token", "count", "vocab"), ("sample", "weight", "batch"),
]
REPOS = ["ece408-mp3", "ece408-gpt2", "cs562-lab2", "cs562-aggguard", "cs441-hw4",
         "side-booth-locator", "securefs", "ta-arduino-lab"]
FILLER_CMDS = ["git pull", "git status", "ls", "cd src", "vim {file}", "code {file}",
               "make clean", "git checkout -b fix-{w}", "cat README.md", "git diff",
               "source venv/bin/activate", "nvidia-smi", "htop", "clear"]
TYPES = ["int", "long", "double", "float"]

def names(rng):
    d = rng.choice(DOMAINS)
    return dict(
        arr=rng.choice([f"{d[0]}s", f"{d[1]}_buf", f"{d[2]}_{d[1]}s", "data", "vals", "buf"]),
        i=rng.choice(["i", "k", "idx", "j"]),
        acc=rng.choice(["total", "sum", "acc", f"{d[1]}_sum"]),
        fn=rng.choice([f"process_{d[0]}s", f"compute_{d[1]}", f"load_{d[2]}", "run", "step", f"update_{d[0]}"]),
        obj=rng.choice([f"{d[0]}", f"{d[2]}", "node", "cfg", "ctx", "item"]),
        field=rng.choice([d[1], "value", "len", "id", "count"]),
        label=rng.choice([d[2], d[1], "result", "out"]),
        T=rng.choice(TYPES),
        N=rng.choice([8, 16, 32, 50, 64, 100, 128, 256]),
        K=rng.choice([2, 3, 7, 10]),
        file=rng.choice([f"{d[0]}", f"{d[2]}_util", "main", "lab", "mp", f"{d[1]}s"]),
        mod=rng.choice([f"{d[2]}_utils", f"{d[0]}_io", "helpers", "preproc", "common"]),
        key=rng.choice(["lr", "batch_size", "data_dir", "num_workers", "seed", "epochs"]),
        d=d,
    )

# ---------------------------------------------------------------- bug templates
# Each returns dict(lang, files{name:src}, cmd, fix_files{name:src}, fix_desc, fix_diff)
def c_cmd(n, asan):
    flags = "-g -fsanitize=address -fno-omit-frame-pointer" if asan else "-g -O0"
    return f"gcc {flags} -o {n['file']} {n['file']}.c -lm && ./{n['file']}", flags

def c_episode(n, src_bug, src_fix, asan, fix_desc, fix_diff):
    cmd, _ = c_cmd(n, asan)
    f = f"{n['file']}.c"
    return dict(lang="c", files={f: src_bug}, fix_files={f: src_fix}, cmd=cmd,
                fix_desc=fix_desc, fix_diff=fix_diff)

def off_by_one_c(n, rng):
    style = rng.choice(["heap", "stack"])
    decl = {"heap": f"{n['T']} *{n['arr']} = malloc(n * sizeof({n['T']}));",
            "stack": f"{n['T']} {n['arr']}[{n['N']}];",
            "global": ""}[style]
    glob = f"{n['T']} {n['arr']}[{n['N']}];\n" if style == "global" else ""
    free_ = f"  free({n['arr']});\n" if style == "heap" else ""
    def src(cmp):
        return (f"#include <stdio.h>\n#include <stdlib.h>\n{glob}"
                f"double {n['fn']}(int n) {{\n  {decl}\n"
                f"  for (int {n['i']} = 0; {n['i']} {cmp} n; {n['i']}++) {n['arr']}[{n['i']}] = ({n['T']})({n['i']} * {n['K']});\n"
                f"  double {n['acc']} = 0;\n  for (int {n['i']} = 0; {n['i']} < n; {n['i']}++) {n['acc']} += {n['arr']}[{n['i']}];\n"
                f"{free_}  return {n['acc']};\n}}\n"
                f"int main(void) {{ printf(\"{n['label']}: %f\\n\", {n['fn']}({n['N']})); return 0; }}\n")
    return c_episode(n, src("<="), src("<"), True,
                     "Loop bound off by one: iterate while index < n, not <= n.",
                     f"-  for (int {n['i']} = 0; {n['i']} <= n; ...)\n+  for (int {n['i']} = 0; {n['i']} < n; ...)")

def null_deref_c(n, rng):
    style = rng.choice(["lookup", "uninit"])
    if style == "lookup":
        bug = (f"#include <stdio.h>\n#include <string.h>\ntypedef struct {{ int {n['field']}; char name[16]; }} {n['obj']}_t;\n"
               f"static {n['obj']}_t table[4] = {{{{1,\"a\"}},{{2,\"b\"}},{{3,\"c\"}},{{4,\"d\"}}}};\n"
               f"{n['obj']}_t *find_{n['obj']}(const char *k) {{ for (int i = 0; i < 4; i++) if (!strcmp(table[i].name, k)) return &table[i]; return NULL; }}\n"
               f"int main(void) {{\n  {n['obj']}_t *p = find_{n['obj']}(\"zz\");\n  printf(\"%d\\n\", p->{n['field']});\n  return 0;\n}}\n")
        fix = bug.replace(f"  printf(\"%d\\n\", p->{n['field']});",
                          f"  if (!p) {{ fprintf(stderr, \"not found\\n\"); return 0; }}\n  printf(\"%d\\n\", p->{n['field']});")
        diff = f"+  if (!p) {{ /* handle missing */ return 0; }}\n   printf(\"%d\\n\", p->{n['field']});"
    else:
        bug = (f"#include <stdio.h>\n#include <stdlib.h>\nstruct {n['obj']} {{ {n['T']} {n['field']}; struct {n['obj']} *next; }};\n"
               f"int main(void) {{\n  struct {n['obj']} *head = NULL;\n  struct {n['obj']} *cur = head;\n"
               f"  cur->{n['field']} = {n['K']};\n  printf(\"%d\\n\", (int)cur->{n['field']});\n  return 0;\n}}\n")
        fix = bug.replace(f"  struct {n['obj']} *head = NULL;",
                          f"  struct {n['obj']} *head = calloc(1, sizeof(struct {n['obj']}));")
        diff = f"-  struct {n['obj']} *head = NULL;\n+  struct {n['obj']} *head = calloc(1, sizeof(*head));"
    return c_episode(n, bug, fix, rng.random() < 0.3,
                     "Pointer is NULL when dereferenced: check the return value / allocate before use.", diff)

def use_after_free_c(n, rng):
    bug = (f"#include <stdio.h>\n#include <stdlib.h>\n"
           f"int main(void) {{\n  {n['T']} *{n['arr']} = malloc({n['N']} * sizeof({n['T']}));\n"
           f"  for (int {n['i']} = 0; {n['i']} < {n['N']}; {n['i']}++) {n['arr']}[{n['i']}] = {n['i']};\n"
           f"  free({n['arr']});\n  printf(\"{n['label']} %f\\n\", (double){n['arr']}[{n['N']//2}]);\n  return 0;\n}}\n")
    fix = bug.replace(f"  free({n['arr']});\n  printf(\"{n['label']} %f\\n\", (double){n['arr']}[{n['N']//2}]);",
                      f"  printf(\"{n['label']} %f\\n\", (double){n['arr']}[{n['N']//2}]);\n  free({n['arr']});")
    return c_episode(n, bug, fix, True, "Memory read after free(): move free() after the last use.",
                     f"-  free({n['arr']});\n   printf(...{n['arr']}...);\n+  free({n['arr']});")

def double_free_c(n, rng):
    asan = rng.random() < 0.5
    bug = (f"#include <stdio.h>\n#include <stdlib.h>\n"
           f"void cleanup_{n['obj']}({n['T']} *p) {{ free(p); }}\n"
           f"int main(void) {{\n  {n['T']} *{n['arr']} = malloc({n['N']} * sizeof({n['T']}));\n  {n['arr']}[0] = 1;\n"
           f"  cleanup_{n['obj']}({n['arr']});\n  free({n['arr']});\n  printf(\"done\\n\");\n  return 0;\n}}\n")
    fix = bug.replace(f"  free({n['arr']});\n  printf", "  printf")
    return c_episode(n, bug, fix, asan, "Buffer freed twice (once in helper, once in caller): free in exactly one place.",
                     f"   cleanup_{n['obj']}({n['arr']});\n-  free({n['arr']});")

def stack_overflow_c(n, rng):
    style = rng.choice(["fact", "tree"])
    if style == "fact":
        bug = (f"#include <stdio.h>\nlong {n['fn']}(long n) {{ return n * {n['fn']}(n - 1); }}\n"
               f"int main(void) {{ printf(\"%ld\\n\", {n['fn']}({n['N']})); return 0; }}\n")
        fix = bug.replace("{ return n *", "{ if (n <= 1) return 1; return n *")
    else:
        bug = (f"#include <stdio.h>\nint {n['fn']}(int depth) {{ int pad[64]; pad[0] = depth; return pad[0] + {n['fn']}(depth + 1); }}\n"
               f"int main(void) {{ printf(\"%d\\n\", {n['fn']}(0)); return 0; }}\n")
        fix = bug.replace("{ int pad[64];", "{ if (depth > 1000) return 0; int pad[64];")
    return c_episode(n, bug, fix, rng.random() < 0.3, "Unbounded recursion (missing base case) overflows the stack: add a base case.",
                     f"+  if (<base case>) return ...;\n   return ... {n['fn']}(...);")

def missing_include_c(n, rng):
    hdr, fn_call = rng.choice([("stdlib.h", "malloc(8)"), ("string.h", "strlen(\"abc\")"),
                               ("math.h", "sqrt(2.0)"), ("stdlib.h", "atoi(\"42\")")])
    body = f"  {'void *' if 'malloc' in fn_call else 'double'} {n['label']}_v = {fn_call};\n  printf(\"ok %p\\n\", (void*)&{n['label']}_v);\n"
    bug = f"#include <stdio.h>\nint main(void) {{\n{body}  return 0;\n}}\n"
    fix = f"#include <stdio.h>\n#include <{hdr}>\nint main(void) {{\n{body}  return 0;\n}}\n"
    ep = c_episode(n, bug, fix, False, f"Function used without its header: add #include <{hdr}>.", f"+#include <{hdr}>")
    ep["cmd"] = ep["cmd"].replace("gcc ", "gcc -Werror=implicit-function-declaration ")
    return ep

def missing_link_c(n, rng):
    lib, hdr, call = rng.choice([("z", "zlib.h", "(double)crc32(0L, (const unsigned char *)\"abc\", 3) + x"),
                                 ("z", "zlib.h", "(double)adler32(1L, (const unsigned char *)\"data\", 4) * x"),
                                 ("z", "zlib.h", "(double)compressBound((unsigned long)x * 100)")])
    pre = ""
    src = (f"#include <stdio.h>\n#include <{hdr}>\nint main(int argc, char **argv) {{\n{pre}"
           f"  volatile double x = argc + {n['K']};\n  double {n['label']} = {call};\n  printf(\"%f\\n\", {n['label']});\n  return 0;\n}}\n")
    f = f"{n['file']}.c"
    return dict(lang="c", files={f: src}, fix_files={f: src},
                cmd=f"gcc -g -o {n['file']} {f} && ./{n['file']}",
                fix_cmd=f"gcc -g -o {n['file']} {f} -l{lib} && ./{n['file']}",
                fix_desc=f"Library not linked: add -l{lib} at the end of the gcc command.",
                fix_diff=f"- gcc -g -o {n['file']} {f}\n+ gcc -g -o {n['file']} {f} -l{lib}")

def div_zero_c(n, rng):
    bug = (f"#include <stdio.h>\nint {n['fn']}(int *{n['arr']}, int n) {{ int s = 0; for (int i = 0; i < n; i++) s += {n['arr']}[i]; return s / n; }}\n"
           f"int main(void) {{ int {n['arr']}[1] = {{0}}; int cnt = 0; printf(\"avg %d\\n\", {n['fn']}({n['arr']}, cnt)); return 0; }}\n")
    fix = bug.replace("return s / n;", "return n ? s / n : 0;")
    ep = c_episode(n, bug, fix, False, "Integer division by a zero count: guard n == 0 before dividing.",
                   "-  return s / n;\n+  return n ? s / n : 0;")
    ep["cmd"] = ep["cmd"].replace("gcc ", "gcc -fsanitize=integer-divide-by-zero -fno-sanitize-recover=all ")
    return ep

# ---- Python
def py_episode(n, src_bug, src_fix, fix_desc, fix_diff, extra=None, extra_fix=None, cmd=None):
    f = f"{n['file']}.py"
    files = {f: src_bug, **(extra or {})}
    fix_files = {f: src_fix, **(extra_fix if extra_fix is not None else (extra or {}))}
    return dict(lang="python", files=files, fix_files=fix_files, cmd=cmd or f"python3 {f}",
                fix_desc=fix_desc, fix_diff=fix_diff)

def import_path_py(n, rng):
    # module lives in a subfolder; script imports it as top-level
    extra = {f"lib/{n['mod']}.py": f"def {n['fn']}(x):\n    return [v * {n['K']} for v in x]\n", "lib/__init__.py": ""}
    bug = f"from {n['mod']} import {n['fn']}\nprint({n['fn']}([1, 2, 3]))\n"
    fix = f"from lib.{n['mod']} import {n['fn']}\nprint({n['fn']}([1, 2, 3]))\n"
    return py_episode(n, bug, fix, "Module is inside a package folder: import it with the package prefix (or add the folder to PYTHONPATH).",
                      f"-from {n['mod']} import {n['fn']}\n+from lib.{n['mod']} import {n['fn']}", extra)

def shape_mismatch_py(n, rng):
    style = rng.choice(["matmul", "broadcast", "concat"])
    a, b = rng.choice([(3, 4), (5, 2), (8, 3), (16, 4)])
    if style == "matmul":
        bug = f"import numpy as np\nW = np.ones(({a}, {b}))\nX = np.ones(({a}, {b}))\n{n['label']} = W @ X\nprint({n['label']}.shape)\n"
        fix = bug.replace("W @ X", "W @ X.T")
    elif style == "broadcast":
        bug = f"import numpy as np\n{n['arr']} = np.zeros(({a}, {b}))\nbias = np.ones({a})\nout = {n['arr']} + bias\nprint(out.shape)\n"
        fix = bug.replace("+ bias", "+ bias[:, None]")
    else:
        bug = f"import numpy as np\nx = np.ones(({a}, {b}))\ny = np.ones(({b}, {a}))\nz = np.concatenate([x, y], axis=0)\nprint(z.shape)\n"
        fix = bug.replace("[x, y]", "[x, y.T]")
    return py_episode(n, bug, fix, "Array dimensions don't line up: transpose / reshape the second operand so the shared axis matches.",
                      "- second operand\n+ second operand transposed (.T) or reshaped ([:, None])")

def key_error_py(n, rng):
    bug = (f"import json\ncfg = json.loads('{{\"{n['key']}_\": 1, \"name\": \"{n['label']}\"}}')\n"
           f"def {n['fn']}(cfg):\n    return cfg[\"{n['key']}\"] * {n['K']}\nprint({n['fn']}(cfg))\n")
    fix = bug.replace(f"cfg[\"{n['key']}\"]", f"cfg.get(\"{n['key']}\", 1)")
    return py_episode(n, bug, fix, "Config is missing the expected key (typo in config): use .get() with a default or fix the key name.",
                      f"-    cfg[\"{n['key']}\"]\n+    cfg.get(\"{n['key']}\", <default>)")

def index_error_py(n, rng):
    bug = (f"{n['arr']} = list(range({n['N']}))\ndiffs = []\nfor {n['i']} in range(len({n['arr']})):\n"
           f"    diffs.append({n['arr']}[{n['i']} + 1] - {n['arr']}[{n['i']}])\nprint(sum(diffs))\n")
    fix = bug.replace(f"range(len({n['arr']}))", f"range(len({n['arr']}) - 1)")
    return py_episode(n, bug, fix, "Loop reads element i+1 on the last iteration: stop the loop one element earlier.",
                      f"-for {n['i']} in range(len({n['arr']})):\n+for {n['i']} in range(len({n['arr']}) - 1):")

def none_return_py(n, rng):
    bug = (f"def {n['fn']}(xs):\n    out = sorted(xs)\n    out.reverse()\n\n"
           f"{n['arr']} = {n['fn']}([3, 1, 2])\nprint({n['arr']}[0], len({n['arr']}))\n")
    fix = bug.replace("    out.reverse()\n", "    out.reverse()\n    return out\n")
    return py_episode(n, bug, fix, "Function has no return statement, so it returns None: add `return`.",
                      "     out.reverse()\n+    return out")

def recursion_py(n, rng):
    bug = f"def {n['fn']}(n):\n    return n + {n['fn']}(n - 1)\n\nprint({n['fn']}({n['N']}))\n"
    fix = bug.replace("    return n +", "    if n <= 0:\n        return 0\n    return n +")
    return py_episode(n, bug, fix, "Recursive function has no base case: add one.", "+    if n <= 0:\n+        return 0")

def file_not_found_py(n, rng):
    extra = {f"data/{n['label']}.csv": "a,b\n1,2\n3,4\n"}
    bug = f"import csv\nwith open('{n['label']}.csv') as f:\n    rows = list(csv.reader(f))\nprint(len(rows))\n"
    fix = f"import csv, os\nwith open(os.path.join(os.path.dirname(__file__), 'data', '{n['label']}.csv')) as f:\n    rows = list(csv.reader(f))\nprint(len(rows))\n"
    return py_episode(n, bug, fix, "Relative path resolved against the wrong working directory: build the path from __file__ (data/ subfolder).",
                      f"-open('{n['label']}.csv')\n+open(os.path.join(os.path.dirname(__file__), 'data', '{n['label']}.csv'))", extra)

def str_int_concat_py(n, rng):
    bug = f"{n['acc']} = {n['N']}\nmsg = \"{n['label']} total: \" + {n['acc']}\nprint(msg)\n"
    fix = bug.replace(f"+ {n['acc']}", f"+ str({n['acc']})")
    return py_episode(n, bug, fix, "Concatenating str with a number: convert with str() or use an f-string.",
                      f"-\"...\" + {n['acc']}\n+\"...\" + str({n['acc']})")

CAUSES = {
    "c_off_by_one": off_by_one_c, "c_null_deref": null_deref_c, "c_use_after_free": use_after_free_c,
    "c_double_free": double_free_c, "c_stack_overflow": stack_overflow_c, "c_missing_include": missing_include_c,
    "c_missing_link_flag": missing_link_c, "c_div_zero": div_zero_c,
    "py_import_path": import_path_py, "py_shape_mismatch": shape_mismatch_py, "py_key_error": key_error_py,
    "py_index_off_by_one": index_error_py, "py_missing_return": none_return_py, "py_no_base_case": recursion_py,
    "py_relative_path": file_not_found_py, "py_str_int_concat": str_int_concat_py,
}


# ---- look-alike causes: same error text as an existing cause, different fix
def wrong_bound_c(n, rng):
    other = rng.choice(["m", "rows", "total_len", "cap"])
    bug = (f"#include <stdio.h>\n#include <stdlib.h>\n"
           f"int main(void) {{\n  int n = {n['N']}, {other} = {n['N']} * 400000;\n"
           f"  {n['T']} *{n['arr']} = malloc(n * sizeof({n['T']}));\n"
           f"  for (int {n['i']} = 0; {n['i']} < {other}; {n['i']}++) {n['arr']}[{n['i']}] = {n['i']};\n"
           f"  printf(\"%d\\n\", (int){n['arr']}[0]);\n  free({n['arr']});\n  return 0;\n}}\n")
    fix = bug.replace(f"{n['i']} < {other};", f"{n['i']} < n;")
    return c_episode(n, bug, fix, False, f"Loop uses the wrong bound variable ({other}) instead of the array length n.",
                     f"-  for (... {n['i']} < {other}; ...)\n+  for (... {n['i']} < n; ...)")

def big_stack_array_c(n, rng):
    sz = rng.choice([4000000, 8000000, 16000000])
    bug = (f"#include <stdio.h>\nvoid {n['fn']}(void) {{\n  {n['T']} {n['arr']}[{sz}];\n"
           f"  for (int {n['i']} = 0; {n['i']} < {sz}; {n['i']}++) {n['arr']}[{n['i']}] = {n['i']};\n"
           f"  printf(\"%f\\n\", (double){n['arr']}[{sz}-1]);\n}}\nint main(void) {{ {n['fn']}(); return 0; }}\n")
    fix = bug.replace(f"  {n['T']} {n['arr']}[{sz}];", f"  static {n['T']} {n['arr']}[{sz}];")
    return c_episode(n, bug, fix, rng.random() < 0.3, "Huge local array exceeds the 8 MB stack: make it static or heap-allocate it.",
                     f"-  {n['T']} {n['arr']}[{sz}];\n+  static {n['T']} {n['arr']}[{sz}];")

def not_installed_py(n, rng):
    pkg = rng.choice(["wandb_lite", "tqdm_contrib", "pyyaml_ext", "einops_x", "rich_cli", "hydra_conf"])
    bug = f"import {pkg}\nprint({pkg}.__name__, 'ok')\n"
    f = f"{n['file']}.py"
    return dict(lang="python", files={f: bug}, fix_files={f: bug, f"site/{pkg}/__init__.py": ""},
                cmd=f"python3 {f}", fix_cmd=f"PYTHONPATH=site python3 {f}",
                fix_desc=f"Package is not installed in the active environment: pip install {pkg} (or activate the right venv).",
                fix_diff=f"+ pip install {pkg}")

def env_var_py(n, rng):
    var = rng.choice(["DATA_DIR", "CUDA_HOME", "API_TOKEN", "WANDB_PROJECT", "MODEL_PATH"])
    bug = f"import os\n{n['acc']} = os.environ[\"{var}\"]\nprint('using', {n['acc']})\n"
    f = f"{n['file']}.py"
    return dict(lang="python", files={f: bug}, fix_files={f: bug}, cmd=f"python3 {f}",
                fix_cmd=f"{var}=/tmp/x python3 {f}",
                fix_desc=f"Environment variable {var} is not set in this shell: export it (or source the env file).",
                fix_diff=f"+ export {var}=...")

def empty_list_py(n, rng):
    bug = (f"{n['arr']} = [{n['K']}, {n['K']*2}, {n['K']*3}]\n"
           f"selected = [x for x in {n['arr']} if x > {n['K']*100}]\nbest = selected[0]\nprint(best)\n")
    fix = bug.replace("best = selected[0]", f"best = selected[0] if selected else None")
    return py_episode(n, bug, fix, "Filter returned an empty list, so selected[0] fails: guard the empty case.",
                      "-best = selected[0]\n+best = selected[0] if selected else None")

def filename_typo_py(n, rng):
    real = f"{n['label']}.csv"; typo = rng.choice([f"{n['label']}.cvs", f"{n['label']}s.csv", f"{n['label']}_.csv"])
    extra = {real: "a,b\n1,2\n"}
    bug = f"with open('{typo}') as f:\n    rows = f.read().splitlines()\nprint(len(rows))\n"
    fix = bug.replace(typo, real)
    return py_episode(n, bug, fix, "File name is misspelled: use the actual file name.", f"-open('{typo}')\n+open('{real}')", extra)

CAUSES.update({"c_wrong_loop_bound": wrong_bound_c, "c_big_stack_array": big_stack_array_c,
               "py_pkg_not_installed": not_installed_py, "py_env_var_unset": env_var_py,
               "py_empty_list": empty_list_py, "py_filename_typo": filename_typo_py})

# ---------------------------------------------------------------- runner
SIGMSG = {11: "Segmentation fault (core dumped)", 8: "Floating point exception (core dumped)",
          6: "Aborted (core dumped)", 7: "Bus error (core dumped)"}

def run(files, cmd, workdir_alias="/home/user/project", timeout=20):
    d = tempfile.mkdtemp(prefix="feb3_")
    try:
        for name, src in files.items():
            p = os.path.join(d, name); os.makedirs(os.path.dirname(p), exist_ok=True)
            open(p, "w").write(src)
        env = dict(os.environ, ASAN_OPTIONS="detect_leaks=0")
        try:
            r = subprocess.run(["bash", "-c", cmd], cwd=d, capture_output=True, text=True, timeout=timeout, env=env)
            out, code = (r.stdout + r.stderr), r.returncode
        except subprocess.TimeoutExpired:
            out, code = "TIMEOUT", -999
        sig = -code if (code < 0 and code != -999) else (code - 128 if code > 128 else 0)
        if sig in SIGMSG:  # what an interactive shell prints when the program dies on a signal
            out += "\n" + SIGMSG[sig]
        out = out.replace(d, workdir_alias).strip()
        if len(out) > 3000:  # keep head (error header) and tail (final message), like scrollback
            out = out[:2000] + "\n    ... [output truncated] ...\n" + out[-1000:]
        return out, code
    finally:
        shutil.rmtree(d, ignore_errors=True)

def context(n, rng, start, idx):
    f = n["file"] + (".c" if True else "")
    hist = [c.format(file=n["file"], w=rng.choice(["bug", "seg", "crash", "test"])) for c in rng.sample(FILLER_CMDS, 3)]
    return dict(repo=rng.choice(REPOS), branch=rng.choice(["main", "dev", f"fix-{n['d'][0]}", "feature"]),
                recent_cmds=hist,
                timestamp=(start + datetime.timedelta(hours=idx * rng.uniform(4, 12))).isoformat(timespec="minutes"))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", type=int, default=12)
    ap.add_argument("--seed", type=int, default=441)
    ap.add_argument("--out", default="data/episodes.jsonl")
    a = ap.parse_args()
    rng = random.Random(a.seed)
    jobs = [(c, v) for c in CAUSES for v in range(a.variants)]
    rng.shuffle(jobs)  # interleave causes over simulated time
    start = datetime.datetime(2026, 9, 1, 9, 0)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    kept = dropped = 0
    t = start
    with open(a.out, "w") as fo:
        for k, (cause, v) in enumerate(jobs):
            n = names(rng)
            ep = CAUSES[cause](n, rng)
            alias = f"/home/{rng.choice(['pvk5', 'parnavi', 'eesha'])}/{rng.choice(REPOS)}"
            out, code = run(ep["files"], ep["cmd"], alias)
            if code == 0:
                dropped += 1; print(f"[skip] {cause} v{v}: did not fail", file=sys.stderr); continue
            fout, fcode = run(ep["fix_files"], ep.get("fix_cmd", ep["cmd"]))
            t += datetime.timedelta(hours=rng.uniform(3, 14))
            ctx = context(n, rng, t, 0); ctx["timestamp"] = t.isoformat(timespec="minutes")
            rec = dict(id=f"ep{k:04d}", root_cause=cause, lang=ep["lang"], cmd=ep["cmd"], exit_code=code,
                       error_output=out, code=ep["files"], fix_desc=ep["fix_desc"], fix_diff=ep["fix_diff"],
                       fix_cmd=ep.get("fix_cmd"), fixed_code=ep["fix_files"], fix_verified=(fcode == 0), **ctx)
            fo.write(json.dumps(rec) + "\n"); kept += 1
            if fcode != 0: print(f"[warn] fix failed for {cause} v{v}: {fout[:200]}", file=sys.stderr)
    print(f"wrote {kept} episodes ({dropped} skipped) -> {a.out}")

if __name__ == "__main__":
    main()