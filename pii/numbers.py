"""Phones, emails and document numbers. Checksums keep order numbers and prices out."""

import re

DIGIT_WEIGHTS_10 = (2, 4, 10, 3, 5, 9, 4, 6, 8)
DIGIT_WEIGHTS_12 = (3, 7, 2, 4, 10, 3, 5, 9, 4, 6, 8)


def digits(s: str) -> list[int]:
    return [int(c) for c in s if c.isdigit()]


def card(s: str) -> bool:
    d = digits(s)[::-1]
    total = sum(d[::2]) + sum(sum(divmod(2 * x, 10)) for x in d[1::2])
    return 13 <= len(d) <= 19 and len(set(d)) > 1 and total % 10 == 0


def inn(s: str) -> bool:
    d = digits(s)

    def check(weights):
        return sum(a * b for a, b in zip(d, weights, strict=False)) % 11 % 10

    if len(set(d)) == 1:
        return False
    if len(d) == 10:
        return check(DIGIT_WEIGHTS_10) == d[9]
    return len(d) == 12 and check(DIGIT_WEIGHTS_12[1:]) == d[10] and check(DIGIT_WEIGHTS_12) == d[11]


def snils(s: str) -> bool:
    d = digits(s)
    if len(d) != 11 or len(set(d)) == 1:
        return False
    return sum(x * w for x, w in zip(d, range(9, 0, -1), strict=False)) % 101 % 100 == d[9] * 10 + d[10]


# order matters: the first match takes the place
PATTERNS = [
    ("EMAIL", re.compile(r"(?<![\w.+-])[\w.+-]+@[\w-]+(?:\.[\w-]+)+"), None),
    ("CARD", re.compile(r"(?<!\d)\d(?:[ -]?\d){12,18}(?!\d)"), card),
    ("PHONE", re.compile(r"(?<![\d+])(?:\+7|7|8)[ -]?\(?\d{3}\)?[ -]?\d{3}[ -]?\d{2}[ -]?\d{2}(?!\d)"), None),
    ("PHONE", re.compile(r"(?<!\d)\+(?!7)\d{1,3}[ -]?\(?\d{2,4}\)?(?:[ -]?\d{2,4}){2,3}(?!\d)"), None),
    ("SNILS", re.compile(r"(?<!\d)\d{3}-?\d{3}-?\d{3}[ -]?\d{2}(?!\d)"), snils),
    ("INN", re.compile(r"(?<!\d)(?:\d{12}|\d{10})(?!\d)"), inn),
    # a passport has no checksum, so the word itself must be near
    ("PASSPORT", re.compile(r"(?i)(?<=паспорт)[^\d\n]{0,25}(\d{2} ?\d{2}[ №]{0,3}\d{6})(?!\d)"), None),
]


def find(text: str) -> list[tuple[int, int, str]]:
    found = []
    for kind, pattern, valid in PATTERNS:
        for m in pattern.finditer(text):
            start, end = m.span(m.lastindex or 0)
            if any(start < e and s < end for s, e, _ in found) or (valid and not valid(m[0])):
                continue
            found.append((start, end, kind))
    return found
