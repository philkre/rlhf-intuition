from rlhf_intuition.mos.structural import range_violations

EN = "\u2013"  # escaped so transcription cannot flatten it


def test_accepts_unspaced_en_dash_year_range():
    assert not range_violations(f"He served 1881{EN}1886 in office.")


def test_flags_hyphen_range():
    v = range_violations("He served 1881-1886 in office.")
    assert v and v[0].rule == "MOS:NUMRANGE"


def test_flags_spaced_en_dash_for_simple_range():
    assert range_violations(f"He served 1881 {EN} 1886 in office.")


def test_flags_from_with_dash():
    assert range_violations(f"He served from 1881{EN}1886.")


def test_flags_between_with_dash():
    assert range_violations(f"Between 100{EN}200 people attended.")


def test_iso_dates_are_not_ranges():
    # ISO dates legitimately contain hyphens.
    assert not range_violations("The entry is dated 2001-09-02.")
    assert not range_violations("Entries 2001-09-02 and 2003-01-01 exist.")


def test_ignores_hyphenated_words_and_identifiers():
    assert not range_violations("The COVID-19 outbreak began.")
    assert not range_violations("An award-winning film.")


def test_reports_each_range_once():
    v = range_violations("He served 1881-1886 and 1890-1896.")
    assert len(v) == 2


def test_offsets_slice_back_to_the_match():
    text = "He served 1881-1886 and from 1890-1896."
    for v in range_violations(text):
        assert text[v.start:v.end] == v.match


def test_phone_numbers_are_a_known_false_positive():
    # Accepted limitation, pinned so it is a known property rather than a
    # surprise. "555-1234" is indistinguishable from a numeric range by shape,
    # and a digit-count heuristic would also reject legitimate page ranges.
    # Phone numbers are near-absent from encyclopedic prose, so the cost is low.
    assert range_violations("Call 555-1234 for details.")


def test_scores_and_abbreviated_year_ranges_are_flagged():
    # Both are correct: MOS wants an en dash for scores and year ranges alike.
    assert range_violations("The score was 2-0 at half time.")
    assert range_violations("The 1990-91 season ended.")
