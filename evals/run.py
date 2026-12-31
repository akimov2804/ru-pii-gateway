"""Compares the ways to find names: python -m evals.run [-v]

evals/names.txt has 80 sentences, names are in braces. Rules were tuned on the first half only.
"""

import re
import sys
from pathlib import Path

from pii.names import METHODS


def load():
    parts = re.split(r"# (?:dev|test)\n", Path(__file__).with_name("names.txt").read_text("utf-8"))[1:]
    out = {}
    for part, text in zip(("dev", "test"), parts, strict=True):
        rows = []
        for line in text.splitlines():
            clean, spans = "", []
            for piece in re.split(r"(\{.*?\})", line):
                if piece.startswith("{"):
                    spans.append((len(clean), len(clean) + len(piece) - 2))
                clean += piece.strip("{}") if piece.startswith("{") else piece
            rows.append((clean, spans))
        out[part] = rows
    return out


def score(rows, method, verbose=False):
    """A name counts as hidden only if every letter of it is covered."""
    hidden = total = extra = 0
    for text, truth in rows:
        found = method(text)
        ok = [any(s <= a and b <= e for s, e in found) for a, b in truth]
        false = [text[s:e] for s, e in found if not any(s < b and a < e for a, b in truth)]
        hidden, total, extra = hidden + sum(ok), total + len(ok), extra + len(false)
        if verbose and (not all(ok) or false):
            print("   ", text, "| found:", [text[s:e] for s, e in found])
    return hidden, total, extra


if __name__ == "__main__":
    for part, rows in load().items():
        print(part, f"({len(rows)} sentences)")
        for name, method in METHODS.items():
            hidden, total, extra = score(rows, method, "-v" in sys.argv and part == "dev")
            print(f"  {name:10} hidden {hidden} of {total}, false alarms {extra}")
