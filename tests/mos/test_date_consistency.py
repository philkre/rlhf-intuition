from rlhf_intuition.mos.structural import date_consistency_violations


def test_no_violation_for_single_format():
    text = "Born 2 September 2001. Died 4 March 2050."
    assert not date_consistency_violations(text)


def test_no_violation_for_single_date():
    assert not date_consistency_violations("Born 2 September 2001.")


def test_no_violation_for_text_without_dates():
    assert not date_consistency_violations("Lyon is a city in France.")


def test_flags_mixed_dmy_and_mdy():
    text = "Born 2 September 2001. Died March 4, 2050."
    v = date_consistency_violations(text)
    assert len(v) == 1
    assert v[0].rule == "MOS:DATEUNIFY"


def test_flags_mixed_iso_and_prose():
    text = "Born 2001-09-02. Died 4 March 2050."
    assert date_consistency_violations(text)


def test_reports_at_most_one_violation():
    text = "A 1 January 2001. B February 2, 2002. C March 3, 2003. D 2004-04-04."
    assert len(date_consistency_violations(text)) == 1


def test_offsets_slice_back_to_the_match():
    text = "Born 2 September 2001. Died March 4, 2050."
    for v in date_consistency_violations(text):
        assert text[v.start:v.end] == v.match
