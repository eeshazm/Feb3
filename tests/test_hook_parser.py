from parse_log import clean, MARK

START = "\x1b]7700;feb3;start;{id}\x07"
END = "\x1b]7700;feb3;end;{id};{code}\x07"


def test_markers_pair_by_id():
    raw = ("$ gcc nothere.c\r\n" + START.format(id="1.5") + "clang: error: no such file\r\n"
           + END.format(id="1.5", code=1) + "$ ls\r\n" + START.format(id="2.5") + "a.c\r\n" + END.format(id="2.5", code=0))
    found = {m.group(1): (m.group(2), m.group(3)) for m in MARK.finditer(raw)}
    assert set(found) == {"1.5", "2.5"}
    assert found["1.5"][1] == "1" and "clang: error" in found["1.5"][0]


def test_clean_strips_colors_prompt_marker_and_cr():
    raw = "clang: \x1b[0;1;31merror: \x1b[0mno such file\r\n\x1b[1m\x1b[7m%\x1b[27m\x1b[1m\x1b[0m       \r \r"
    assert clean(raw) == "clang: error: no such file"
