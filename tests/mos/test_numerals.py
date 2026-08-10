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


def test_ignores_years_and_decimals():
    assert not numeral_violations("It was founded in 1881.")
    assert not numeral_violations("The ratio was 3.75 overall.")


def test_ignores_digits_inside_words():
    assert not numeral_violations("The model is SmolLM2 based.")
