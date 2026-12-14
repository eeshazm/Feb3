import os
from pathlib import Path


def output_dir():
    return Path(os.environ["REPORT_OUTPUT_DIR"])


def export(rows):
    out = output_dir() / "summary.csv"
    lines = ["name,score"] + [f"{n},{s}" for n, s in rows]
    out.write_text("\n".join(lines))
    return out


print("wrote", export([("ana", 88), ("ben", 93)]))