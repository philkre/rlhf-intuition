import json
import statistics
from pathlib import Path

from rlhf_intuition.mos.checker import DEFAULT_MAX_RATE, check

FIXTURE = Path(__file__).parent.parent / "fixtures" / "wikipedia_leads.json"


def test_clean_prose_scores_high():
    text = ("Lyon is a city in east-central France. It lies at the confluence "
            "of the rivers Rhone and Saone. The urban area is the third largest "
            "in the country by population.")
    assert check(text).score > 0.9


def test_violations_lower_the_score():
    text = ("Lyon is an iconic, world-class city that is widely regarded as "
            "legendary. Some people say it is the greatest.")
    result = check(text)
    assert result.score < 0.5
    assert result.per_rule.get("MOS:PUFFERY", 0) >= 3


def test_score_is_always_within_unit_interval():
    awful = "iconic legendary greatest acclaimed " * 20
    assert check(awful).score == 0.0


def test_score_is_monotone_in_violation_count():
    # The passage has to be long enough that neither variant saturates the
    # floor. At max_rate=10, a 10-word sentence with one violation already
    # scores 0.0, so a short example cannot show monotonicity at all.
    base = ("The city lies at the confluence of two rivers and has served as a "
            "regional centre for trade since the medieval period, with a "
            "population drawn from the surrounding countryside over several "
            "centuries of steady growth")
    one = check(base + ", and the cathedral is iconic.")
    two = check(base + ", and the iconic cathedral is legendary.")
    assert one.score > 0.0 and two.score > 0.0, "example saturated the floor"
    assert two.score < one.score


def test_empty_text_scores_perfect_by_design():
    # Documented degenerate optimum: length normalisation makes the empty
    # answer stylistically flawless. Retained deliberately.
    assert check("").score == 1.0
    assert check("").word_count == 0


def test_word_count_reported():
    assert check("One two three four.").word_count == 4


def test_all_three_rule_families_reach_the_score():
    # lexicon, structural and prose rules must all be wired in
    result = check("You can see 7 iconic towers on June 9th.")
    rules = set(result.per_rule)
    assert "MOS:PUFFERY" in rules      # lexicon
    assert "MOS:NUMERAL" in rules      # structural
    assert "MOS:YOU" in rules          # prose


def test_overlapping_rules_are_counted_separately():
    # Deliberate: one phrase breaching two guidelines counts twice.
    result = check("Note that the value is fixed and plainly stated here now.")
    assert result.per_rule.get("MOS:SAID", 0) >= 1
    assert result.per_rule.get("MOS:SELFREF", 0) >= 1


def test_weights_scale_a_rule_contribution():
    text = "The city is iconic and legendary and acclaimed."
    full = check(text).score
    muted = check(text, weights={"MOS:PUFFERY": 0.0}).score
    assert muted > full
    assert muted == 1.0


def test_max_rate_controls_the_gradient():
    text = "The city is iconic and legendary here."
    assert check(text, max_rate=100).score > check(text, max_rate=10).score


# --- corpus-backed distribution ------------------------------------------


def _corpus_scores():
    docs = json.loads(FIXTURE.read_text(encoding="utf-8"))["documents"]
    return [check(d["text"]).score for d in docs]


def test_corpus_score_distribution_is_pinned():
    # Measured 2026-08-10 on 12 Wikipedia leads: median 0.926, min 0.779.
    # This prose is MoS-compliant by construction, so these numbers are the
    # checker's false-positive floor, not a quality target.
    scores = _corpus_scores()
    assert len(scores) == 12
    assert 0.88 <= statistics.median(scores) <= 0.96
    assert min(scores) > 0.70


def test_not_all_gold_prose_clears_the_naive_threshold():
    # Recorded rather than asserted away: a ">0.9 on clean prose" check passes
    # on hand-picked sentences and fails on real Featured Article leads. Roughly
    # 40% of this corpus scores below 0.9. See docs/mos-checker-calibration.md.
    scores = _corpus_scores()
    below = sum(s <= 0.9 for s in scores)
    assert below >= 3, "corpus should still expose the false-positive floor"
