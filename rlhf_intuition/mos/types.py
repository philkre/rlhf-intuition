from collections import Counter
from dataclasses import dataclass
from functools import cached_property


@dataclass(frozen=True)
class Violation:
    """A single MoS breach found in a text.

    `start`/`end` are half-open character offsets into the checked text:
    `text[start:end] == match`. `rule` is the MoS anchor, e.g. "MOS:PUFFERY".
    """

    rule: str
    match: str
    start: int
    end: int


@dataclass(frozen=True)
class MosScore:
    score: float
    violations: tuple[Violation, ...]
    word_count: int

    @cached_property
    def per_rule(self) -> dict[str, int]:
        return dict(Counter(v.rule for v in self.violations))
