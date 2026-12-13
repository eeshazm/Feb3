import pytest
from scrape_stackoverflow import get_error_type, looks_like_error, CATEGORY, ERROR_TYPES

CASES = [
    ("Segmentation fault (core dumped)", "segfault"),
    ("zsh: bus error  ./weights", "bus_error"),
    ("bash: line 1:  9231 Trace/BPT trap: 5       ./sim_util", "trace_trap"),
    ("lab.c:2:101: runtime error: division by zero", "fpe"),
    ("free(): double free detected in tcache 2", "double_free"),
    ("malloc(): corrupted top size", "heap_corruption"),
    ("fatal error: foo.h: No such file or directory", "missing_header"),
    ("lab.c:3:21: error: call to undeclared function 'atoi'", "implicit_decl"),
    ("main.c:(.text+0x1a): undefined reference to `crc32'", "linker_undefined_ref"),
    ("Undefined symbols for architecture x86_64:", "linker_undefined_ref"),
    ("error LNK1104: cannot open file 'x.lib'", "linker_other"),
    ("Error #26: UNADDRESSABLE ACCESS: reading 0x0", "memcheck"),
    ("ImportError: cannot import name 'x' from 'y'", "py_ImportName"),
    ("ImportError: dlopen(~/x.so, 2): image not found", "py_ImportError"),
    ("ModuleNotFoundError: No module named 'einops_x'", "py_ModuleNotFound"),
    ("FileNotFoundError: [Errno 2] No such file or directory: 'a.csv'", "py_FileNotFound"),
    ("numpy.distutils.system_info.NotFoundError: no lapack", "py_other_exception"),
    ("(gdb) p/x *pubKey @ 65", "other"),
]


@pytest.mark.parametrize("text,expected", CASES)
def test_error_type(text, expected):
    assert get_error_type(text) == expected


def test_every_type_has_a_category():
    assert all(name in CATEGORY for name, _ in ERROR_TYPES)


def test_error_block_vs_code_block():
    assert looks_like_error("Traceback (most recent call last):\n  File \"a.py\", line 3\nKeyError: 'k'")
    assert looks_like_error("Segmentation fault (core dumped)")
    assert not looks_like_error('int main() {\n  printf("error: bad");\n  return 1;\n}')
