"""Russian personal names by dictionary (pymorphy3) and by a neural tagger (Natasha)."""

import re
from functools import lru_cache

import pymorphy3

WORD = re.compile(r"[А-ЯЁа-яё]+(?:-[А-ЯЁа-яё]+)*")
INITIALS = re.compile(r"(?:[А-ЯЁ]\.\s?){1,2}")
ROLES = ("Name", "Surn", "Patr")
# after these words a single name is a name even without a capital letter
CUES = re.compile(r"(?i)(?:зовут|имени|фамилия|фамилию|отчество|звать|господин\w*|гражданин\w*|госпож\w+|г-н\w*|г-ж\w*)[\s:,]+$")
# streets and squares are named after people too, but that is an address
PLACE = re.compile(r"(?i)(?:улиц\w*|ул\.|площад\w*|пл\.|проспект\w*|пр-т|переул\w*|бульвар\w*|набережн\w*|город\w*|метро)\s+$")

morph = pymorphy3.MorphAnalyzer()


@lru_cache(maxsize=50_000)
def roles(word: str) -> dict:
    """Role -> best score, plus 'other' for the best ordinary reading."""
    out = {}
    for p in morph.parse(word):
        role = next((r for r in ROLES if r in p.tag), "other")
        out[role] = max(out.get(role, 0), p.score)
    return out


def personal(word: str) -> float:
    """How much more likely the word is a name than anything else, -1 to 1."""
    if word.isupper() and len(word) < 5:
        return -1  # ИНН, ТК, США
    r = roles(word.lower())
    best = max((r.get(x, 0) for x in ROLES), default=0)
    return best - r.get("other", 0) if best else -1


def agree(words: list[str]) -> bool:
    """Is there a case in which every word can be a name, each in its own role?"""
    options = []
    for w in words:
        options.append({(r, p.tag.case) for p in morph.parse(w.lower()) for r in ROLES if r in p.tag})
    for case in {c for o in options for _, c in o}:
        sets = [{r for r, c in o if c == case} for o in options]
        if all(sets) and len(set().union(*sets)) >= len(words):
            return True
    return False


def by_dictionary(text: str) -> list[tuple[int, int]]:
    words = [m for m in WORD.finditer(text) if personal(m[0]) > -1]
    found, i = [], 0
    while i < len(words):
        # the longest run of neighbours that agree in case: first name, patronymic, surname in any order
        size = 1
        for n in (3, 2):
            run = words[i : i + n]
            gaps = [text[a.end() : b.start()] for a, b in zip(run, run[1:], strict=False)]
            if len(run) == n and all(g.isspace() for g in gaps) and agree([w[0] for w in run]):
                size = n
                break
        run = words[i : i + size]
        start, end = run[0].start(), run[-1].end()
        capital = all(w[0][0].isupper() for w in run)
        scores = [personal(w[0]) for w in run]
        before, after = text[:start], INITIALS.match(text, end + 1)
        lead = re.search(r"(?:[А-ЯЁ]\.\s?){1,2}$", before)
        if PLACE.search(before):
            i += size
            continue
        if size > 1:
            good = max(scores) > 0 and (capital or min(scores) > -0.6)
        else:
            first = not before.strip() or before.rstrip()[-1] in ".!?\n"
            good = (
                "Patr" in roles(run[0][0].lower()) or bool(CUES.search(before)) or scores[0] > (0.3 if first else -0.5 if capital else 0.9)
            )
        if capital and (lead or after) and "Surn" in roles(run[0][0].lower()):
            good = True
            start, end = lead.start() if lead else start, after.end() if after else end
        if good:
            found.append((start, len(text[:end].rstrip())))
        i += size
    return found


class Tagger:
    """Natasha, loaded on first use."""

    def __init__(self):
        self.parts = None

    def __call__(self, text: str) -> list[tuple[int, int]]:
        from natasha import Doc, NewsEmbedding, NewsNERTagger, Segmenter

        if not self.parts:
            self.parts = Segmenter(), NewsNERTagger(NewsEmbedding())
        doc = Doc(text)
        doc.segment(self.parts[0])
        doc.tag_ner(self.parts[1])
        return [(s.start, s.stop) for s in doc.spans if s.type == "PER"]


by_tagger = Tagger()


def trim(text: str, start: int, end: int) -> tuple[int, int] | None:
    """The tagger often takes a neighbouring verb: drop edge words that are never names but are known words."""
    words = list(WORD.finditer(text, start, end))
    if len(words) == 1 and words[0][0].isupper() and len(words[0][0]) < 5:
        return None
    while words and personal(words[0][0]) == -1 and morph.word_is_known(words[0][0].lower()):
        words.pop(0)
        start = words[0].start() if words else end
    while words and personal(words[-1][0]) == -1 and morph.word_is_known(words[-1][0].lower()):
        words.pop()
        end = words[-1].end() if words else start
    return (start, end) if words else None


def by_both(text: str) -> list[tuple[int, int]]:
    tagged = [s for s in (trim(text, *x) for x in by_tagger(text)) if s and not PLACE.search(text[: s[0]])]
    spans = sorted(by_dictionary(text) + tagged)
    out = []
    for start, end in spans:
        if out and start < out[-1][1]:
            out[-1] = out[-1][0], max(end, out[-1][1])
        else:
            out.append((start, end))
    return out


METHODS = {"dictionary": by_dictionary, "tagger": by_tagger, "both": by_both}


def nominative(name: str) -> str:
    """«Гульнаре Ахметовой» -> «Гульнара Ахметова». The same person in another case gets the same label."""
    words = WORD.findall(name)
    options = [[p for p in morph.parse(w.lower()) if any(r in p.tag for r in ROLES)] for w in words]
    if not all(options) or INITIALS.search(name):
        return name

    def score(gender, case):
        best = [
            max((p.score for p in o if p.tag.gender in (gender, None) and p.tag.case == case and p.tag.number != "plur"), default=0)
            for o in options
        ]
        return min(best), sum(best)

    gender, case = max(
        ((g, c) for c in ("nomn", "gent", "datv", "accs", "ablt", "loct") for g in ("masc", "femn")), key=lambda x: score(*x)
    )
    if score(gender, case)[0] == 0:
        return name
    out = []
    for o in options:
        p = max((p for p in o if p.tag.gender in (gender, None) and p.tag.case == case), key=lambda p: p.score)
        q = p.inflect({"nomn", "sing"})
        out.append("-".join(x.capitalize() for x in (q.word if q else p.word).split("-")))
    return " ".join(out)
