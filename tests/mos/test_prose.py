import pytest

from rlhf_intuition.mos import prose
from rlhf_intuition.mos.prose import CONFIRMED_RULES

CURLY_APOS = "’"
CURLY_OPEN = "“"
CURLY_CLOSE = "”"


def test_every_rule_records_its_source_and_quote():
    for name, rule in CONFIRMED_RULES.items():
        assert rule.anchor.startswith("MOS:"), name
        assert rule.source.startswith("https://en.wikipedia.org/"), name
        assert len(rule.quote) > 30, f"{name} has no substantive guideline quote"


def test_serial_comma_rule_is_absent_because_it_is_not_prescriptive():
    # MOS:SERIAL: "Editors may use either convention so long as each article is
    # internally consistent." Flagging either form would penalise valid prose.
    assert "serial_comma" not in CONFIRMED_RULES
    assert not hasattr(prose, "serial_comma_violations")


# --- contractions (MOS:CONTRACTIONS) --------------------------------------


def test_flags_contractions():
    assert [v.match for v in prose.contraction_violations("It isn't large.")] == ["isn't"]
    assert not prose.contraction_violations("It is not large.")


def test_curly_apostrophe_contractions_are_flagged():
    assert prose.contraction_violations(f"It isn{CURLY_APOS}t large.")


def test_oclock_is_exempt():
    # The guideline names this exception explicitly.
    assert not prose.contraction_violations("The service began at nine o'clock.")


def test_possessives_are_not_contractions():
    assert not prose.contraction_violations("Smith's book was published.")


# --- pronouns (MOS:YOU, MOS:WE) -------------------------------------------


def test_flags_second_person():
    assert prose.second_person_violations("You can see the tower.")
    assert not prose.second_person_violations("Visitors can see the tower.")


def test_flags_first_person():
    assert prose.first_person_violations("We consider the tower notable.")
    assert not prose.first_person_violations("The tower is documented.")


def test_united_states_abbreviation_is_not_the_pronoun_us():
    # Matching is case-sensitive precisely to keep "US" out.
    assert not prose.first_person_violations("The US signed the treaty.")


@pytest.mark.parametrize("text", [
    "Constantine I legalised Christianity.",
    "Justinian I reigned from 527.",
    "Theodosius I made it the state religion.",
])
def test_regnal_numerals_are_not_the_pronoun_i(text):
    # Measured on 20 Wikipedia leads, this was 3 of 5 MOS:WE hits.
    assert not prose.first_person_violations(text)


def test_sentence_initial_i_is_still_flagged():
    assert [v.match for v in prose.first_person_violations("I think so.")] == ["I"]


# --- quotation characters (MOS:CURLY) -------------------------------------


def test_flags_curly_quotes():
    assert prose.curly_quote_violations(f"The {CURLY_OPEN}city{CURLY_CLOSE} grew.")
    assert not prose.curly_quote_violations('The "city" grew.')


# --- emphasis (MOS:EMPHASIS) ----------------------------------------------


@pytest.mark.parametrize("text", [
    "It is **not** a cat.",
    "It is <b>not</b> a cat.",
    "It is '''not''' a cat.",
])
def test_flags_boldface_emphasis(text):
    assert prose.emphasis_violations(text)


def test_plain_prose_has_no_emphasis_violation():
    assert not prose.emphasis_violations("It is not a cat.")


# --- logical quotation (MOS:LQ) -------------------------------------------


def test_flags_punctuation_inside_closing_quote():
    assert prose.logical_quotation_violations('Known as the "father of computers," he...')


def test_accepts_punctuation_outside_closing_quote():
    assert not prose.logical_quotation_violations('Known as the "father of computers", he...')


def test_logical_quotation_is_a_known_heuristic():
    # A period ending a fully quoted sentence belongs inside the quotation, but
    # no checker can tell that from a misplaced one without the source text.
    # Measured on 20 Wikipedia leads: 1 true positive, 2 false positives of this
    # shape. Recorded rather than fixed. See docs/mos-rule-sources.md.
    assert prose.logical_quotation_violations('He said, "we are not under Nazi rule."')
