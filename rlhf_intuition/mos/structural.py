import re

from .types import Violation

_STANDALONE_INT = re.compile(r"(?<![\w.,])(\d+)(?![\w.,]*[\d\w])")
_SENTENCE_START_NUM = re.compile(r"(?:^|(?<=[.!?]\s))(\d+)")


def numeral_violations(text: str) -> list[Violation]:
    out: list[Violation] = []
    seen: set[int] = set()

    for m in _SENTENCE_START_NUM.finditer(text):
        out.append(Violation("MOS:NUMERAL", m.group(1), m.start(1), m.end(1)))
        seen.add(m.start(1))

    for m in _STANDALONE_INT.finditer(text):
        if m.start(1) in seen:
            continue
        if len(m.group(1)) == 1:  # integers 0-9 must be words
            out.append(Violation("MOS:NUMERAL", m.group(1), m.start(1), m.end(1)))

    return sorted(out, key=lambda v: v.start)
