import re

from pii import names, numbers

LABEL = re.compile(r"\[(PERSON|EMAIL|CARD|PHONE|SNILS|INN|PASSPORT)_(\d+)\]")
LONGEST_LABEL = len("[PASSPORT_9999]")


class Masker:
    """Labels are kept for one request and never written anywhere."""

    def __init__(self, method: str = "both"):
        self.find_names = names.METHODS[method]
        self.labels, self.values, self.counts = {}, {}, {}

    def label(self, kind: str, value: str) -> str:
        if kind == "PERSON":
            shown = names.nominative(value)
            key = shown.lower().replace("ё", "е")
        else:
            shown, key = (
                value,
                value.lower() if kind == "EMAIL" else re.sub(r"\D", "", value)[-10:] if kind == "PHONE" else re.sub(r"\D", "", value),
            )
        if (kind, key) not in self.labels:
            n = self.counts[kind] = self.counts.get(kind, 0) + 1
            self.labels[kind, key] = f"[{kind}_{n}]"
            self.values[f"[{kind}_{n}]"] = shown
        return self.labels[kind, key]

    def mask(self, text: str) -> str:
        spans = numbers.find(text)
        for start, end in self.find_names(text):
            if not any(start < e and s < end for s, e, _ in spans):
                spans.append((start, end, "PERSON"))
        out, at = [], 0
        for start, end, kind in sorted(spans):
            out += [text[at:start], self.label(kind, text[start:end])]
            at = end
        return "".join(out) + text[at:]

    def restore(self, text: str) -> str:
        return LABEL.sub(lambda m: self.values.get(m[0], m[0]), text)


class StreamRestorer:
    """A label may arrive in pieces, so an unfinished one waits for the next chunk."""

    def __init__(self, masker: Masker):
        self.masker, self.tail = masker, ""

    def feed(self, chunk: str) -> str:
        text = self.tail + chunk
        cut = text.rfind("[")
        if cut == -1 or "]" in text[cut:] or len(text) - cut >= LONGEST_LABEL:
            cut = len(text)
        self.tail = text[cut:]
        return self.masker.restore(text[:cut])

    def finish(self) -> str:
        tail, self.tail = self.tail, ""
        return tail
