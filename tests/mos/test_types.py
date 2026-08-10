import dataclasses

import pytest

from rlhf_intuition.mos.types import Violation, MosScore


def test_violation_is_hashable_and_frozen():
    v = Violation(rule="MOS:PUFFERY", match="iconic", start=4, end=10)
    assert (v.rule, v.match, v.start, v.end) == ("MOS:PUFFERY", "iconic", 4, 10)
    assert {v}  # hashable
    with pytest.raises(dataclasses.FrozenInstanceError):
        v.start = 99


def test_mos_score_counts_per_rule():
    v1 = Violation(rule="MOS:PUFFERY", match="iconic", start=0, end=6)
    v2 = Violation(rule="MOS:PUFFERY", match="legendary", start=7, end=16)
    v3 = Violation(rule="MOS:WEASEL", match="some say", start=17, end=25)
    score = MosScore(score=0.5, violations=(v1, v2, v3), word_count=10)
    assert score.per_rule == {"MOS:PUFFERY": 2, "MOS:WEASEL": 1}


def test_per_rule_is_empty_when_there_are_no_violations():
    score = MosScore(score=1.0, violations=(), word_count=0)
    assert score.per_rule == {}
