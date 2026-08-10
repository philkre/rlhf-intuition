from rlhf_intuition.mos.structural import date_format_violations


def test_accepts_permitted_formats():
    assert not date_format_violations("She was born on 2 September 2001.")
    assert not date_format_violations("She was born on September 2, 2001.")
    assert not date_format_violations("The entry is dated 2001-09-02.")


def test_flags_ordinal_suffixes():
    assert date_format_violations("The event was on June 9th, 2001.")
    assert date_format_violations("The event was on 9th June 2001.")


def test_flags_zero_padded_day():
    assert date_format_violations("The event was on 09 June 2001.")


def test_flags_period_after_day():
    assert date_format_violations("The event was on 9. June 2001.")


def test_flags_slash_dates():
    assert date_format_violations("The entry is dated 2007/04/15.")


def test_reports_anchor():
    v = date_format_violations("Held on June 9th.")
    assert v[0].rule == "MOS:BADDATE"


def test_offsets_slice_back_to_the_match():
    text = "Held on June 9th and on 09 June."
    for v in date_format_violations(text):
        assert text[v.start:v.end] == v.match
