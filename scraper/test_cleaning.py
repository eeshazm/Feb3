from stack_overflow_scraper import normalize, extract_error

tests = [
    ("addresses still work",
     normalize("at 0x7ffd3a2b: malloc"), "at <ADDR>: malloc"),
    ("valgrind prefix removed",
     normalize("==16952== LEAK SUMMARY:"), "LEAK SUMMARY:"),
    ("<source> line numbers",
     normalize("<source>:4:12: error: expected ')'"), "<source>:<LINE>: error: expected ')'"),
    ("gcc gutter numbers",
     normalize(" 4 | Foo<T>(const Foo& other);"), "| Foo<T>(const Foo& other);"),
    ("Java code rejected",
     extract_error("<pre>class Foo{ void f(){ try{ f(); } catch (StackOverflowError e){ f(); } } }</pre>"), None),
    ("valgrind header lines removed",
     extract_error("<pre>==1== Memcheck, a memory error detector\n==1== Copyright (C) 2002\n"
                   "==1== LEAK SUMMARY:\n==1== definitely lost: 8 bytes</pre>"),
     "==1== LEAK SUMMARY:\n==1== definitely lost: 8 bytes"),
]

for name, got, expected in tests:
    if got == expected:
        print("PASS ", name)
    else:
        print("FAIL ", name)
        print("   got:     ", repr(got))
        print("   expected:", repr(expected))

from stack_overflow_scraper import extract_error_inline
inline_tests = [
    ("inline error found",
     extract_error_inline("<p>When I link I get <code>undefined reference to `foo'</code> and it fails.</p>"
                          "<pre>int main(){ foo(); }</pre>"),
     "undefined reference to `foo'"),
    ("no error, nothing returned",
     extract_error_inline("<p>How do I allocate an array in C?</p>"), None),
]
for name, got, expected in inline_tests:
    print(("PASS " if got == expected else "FAIL ") + name + ("" if got == expected else f"\n   got: {got!r}"))

prose_tests = [
    ("prose segfault dropped",
     extract_error_inline("<p>Why will this code cause segmentation fault with this input?</p>"), None),
    ("prose leak dropped",
     extract_error_inline("<p>They are giving me memory leaks however. Where am i going wrong?</p>"), None),
    ("valgrind message kept",
     extract_error_inline("<p>Valgrind says <code>Invalid read of size 8</code></p>"), "Invalid read of size 8"),
    ("abort trap kept",
     extract_error_inline("<p>which caused \"Abort trap: 6\" on runtime.</p>"),
     'which caused "Abort trap: 6" on runtime.'),
]
prose_tests.append(("'error codes are' dropped",
    extract_error_inline("<p>etc etc). The error codes are</p>"), None))
for name, got, expected in prose_tests:
    print(("PASS " if got == expected else "FAIL ") + name + ("" if got == expected else f"\n   got: {got!r}"))
