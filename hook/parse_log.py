import base64, os, re
from pathlib import Path

FEB3 = Path.home() / ".feb3"
MARK = re.compile(r"\x1b\]7700;feb3;start;([\d.]+)\x07(.*?)\x1b\]7700;feb3;end;\1;(\d+)\x07", re.S)
ANSI = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]|\x1b\][^\x07]*\x07|\x1b[()][A-Za-z0-9]")

def clean(text):
    text = ANSI.sub("", text)
    text = re.sub(r"%[ ]*\r \r", "", text)
    text = text.replace("\r\n", "\n").replace("\r", "")
    text = re.sub(r"[\x00-\x08\x0b-\x1f\x7f]", "", text)
    return text.strip()[-4000:]

def outputs_from(session_path):
    raw = open(session_path, "rb").read().decode("utf-8", "replace")
    return {m.group(1): clean(m.group(2)) for m in MARK.finditer(raw)}

def load_commands():
    cache, rows = {}, []
    for line in open(FEB3 / "commands.log"):
        f = line.rstrip("\n").split("\t")
        if len(f) < 5:
            continue
        start, code, cwd, branch, b64 = f[:5]
        session = f[5] if len(f) > 5 else ""
        output = None
        if session and os.path.exists(session):
            if session not in cache:
                cache[session] = outputs_from(session)
            output = cache[session].get(start)
        rows.append(dict(start=float(start), exit_code=int(code), cwd=cwd, branch=branch or None,
                         cmd=base64.b64decode(b64).decode("utf-8", "replace"),
                         output=output, session=session or None))
    return rows

if __name__ == "__main__":
    for r in load_commands()[-6:]:
        print(r["exit_code"], repr(r["cmd"]), "->", repr((r["output"] or "")[:120]))