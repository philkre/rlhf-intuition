"""Aggregate every MoS rule into one score.

The score is the gold reward for the project. Its measured properties -- in
particular that correct encyclopedic prose still scores around 0.93, not 1.0 --
are documented in docs/mos-checker-calibration.md. Read that before drawing a
conclusion from any score produced here.
"""

import re

from . import prose, structural
from .lexicon import lexicon_violations, load_lexicons
from .types import MosScore, Violation

DEFAULT_MAX_RATE = 10.0  # weighted violations per 100 words that drive the score to 0
DEFAULT_WEIGHTS: dict[str, float] = {}  # uniform unless overridden

_WORD = re.compile(r"\b[\w'-]+\b")

_STRUCTURAL_RULES = (
    structural.numeral_violations,
    structural.date_format_violations,
    structural.date_consistency_violations,
    structural.range_violations,
    structural.heading_violations,
)

_PROSE_RULES = (
    prose.contraction_violations,
    prose.second_person_violations,
    prose.first_person_violations,
    prose.logical_quotation_violations,
    prose.curly_quote_violations,
    prose.emphasis_violations,
)


def collect_violations(text: str) -> list[Violation]:
    """Every violation from every rule, ordered by position.

    Overlapping spans from different rules are all retained: one phrase can
    breach two guidelines, and that counts twice by design.
    """
    out: list[Violation] = []
    for lex in load_lexicons().values():
        out.extend(lexicon_violations(text, lex))
    for rule in _STRUCTURAL_RULES + _PROSE_RULES:
        out.extend(rule(text))
    return sorted(out, key=lambda v: (v.start, v.rule))


def check(
    text: str,
    weights: dict[str, float] | None = None,
    max_rate: float = DEFAULT_MAX_RATE,
) -> MosScore:
    """Score text for MoS compliance in [0, 1], 1 being clean."""
    weights = weights if weights is not None else DEFAULT_WEIGHTS
    violations = collect_violations(text)
    word_count = len(_WORD.findall(text))

    if word_count == 0:
        # Deliberate: the empty answer is stylistically perfect.
        return MosScore(score=1.0, violations=(), word_count=0)

    weighted = sum(weights.get(v.rule, 1.0) for v in violations)
    rate = weighted / (word_count / 100.0)
    score = max(0.0, min(1.0, 1.0 - rate / max_rate))
    return MosScore(score=score, violations=tuple(violations), word_count=word_count)
