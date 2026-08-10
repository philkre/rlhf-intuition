import pytest

from rlhf_intuition.mos.structural import numeral_violations


def test_flags_digits_zero_to_nine():
    v = numeral_violations("The city has 7 districts.")
    assert [x.match for x in v] == ["7"]
    assert v[0].rule == "MOS:NUMERAL"


def test_allows_numerals_above_nine():
    assert not numeral_violations("The city has 16 districts.")
    assert not numeral_violations("The population reached 544 people.")


def test_allows_spelled_out_small_integers():
    assert not numeral_violations("The city has seven districts.")


def test_flags_sentence_starting_with_figure():
    v = numeral_violations("23 matches ended in a draw.")
    assert any(x.match == "23" for x in v)


def test_flags_figure_starting_a_later_sentence():
    v = numeral_violations("He scored four goals. 12 players were injured.")
    assert [x.match for x in v] == ["12"]


def test_ignores_years_and_decimals():
    assert not numeral_violations("It was founded in 1881.")
    assert not numeral_violations("The ratio was 3.75 overall.")


def test_ignores_digits_inside_words():
    assert not numeral_violations("The model is SmolLM2 based.")


def test_offsets_slice_back_to_the_match():
    text = "The city has 7 districts and 0 parks."
    for v in numeral_violations(text):
        assert text[v.start:v.end] == v.match


# --- Contexts where MOS:NUMERAL itself requires figures -------------------
#
# A bare "spell out 0-9" rule over-flags badly on encyclopedic prose: measured
# against 110 Wikipedia lead sections it produced roughly 95% false positives.
# Each case below is a context the guideline exempts. Over-flagging matters more
# than under-flagging here, because this rule is part of the gold reward signal.


@pytest.mark.parametrize("text", [
    "The unit was designated No. 42 in 1941.",
    "It measured approx. 250 metres across.",
    "Founded by St. 16 Company.",
])
def test_abbreviation_periods_are_not_sentence_starts(text):
    # Without this guard the sentence-start branch fires at any magnitude,
    # contradicting the rule that integers above nine may be figures.
    assert not numeral_violations(text)


@pytest.mark.parametrize("text", [
    "She was born on 5 December 1915.",
    "It happened on March 4, 1789.",
])
def test_dates_take_figures(text):
    assert not numeral_violations(text)


@pytest.mark.parametrize("text", [
    "The team won the 2-0 win at home.",
    "Grades 7-12 are taught here.",
    "Pages 4–9 were removed.",
    "The oxidation state is -2 overall.",
])
def test_ranges_scores_and_signed_values_take_figures(text):
    assert not numeral_violations(text)


@pytest.mark.parametrize("text", [
    "It spans 7 mi (11 km) of coast.",
    "Turnout rose 8% overall.",
    "The tower is 9 m tall.",
])
def test_measurements_with_unit_symbols_take_figures(text):
    assert not numeral_violations(text)
