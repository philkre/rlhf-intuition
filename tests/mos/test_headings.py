import pytest

from rlhf_intuition.mos.structural import heading_violations


def test_accepts_sentence_case_heading():
    assert not heading_violations("## Funding of UNESCO projects\n\nText.")


@pytest.mark.parametrize("heading", [
    "## The Rise And Fall Of The Empire\n",
    "## Early Life And Career\n",
    "## Reception And Legacy\n",
])
def test_flags_title_case_via_capitalised_function_word(heading):
    v = heading_violations(heading)
    assert any(x.rule == "MOS:HEAD" for x in v)


def test_known_miss_title_case_with_lowercase_function_words():
    # Documented limitation. Proper title case lowercases short function words,
    # leaving no unambiguous signal short of a proper-noun dictionary. Missing
    # this is preferred over the false positives the naive rule produced on
    # ordinary proper nouns.
    v = heading_violations("## Funding of UNESCO Projects in Developing Countries\n")
    assert not any(x.rule == "MOS:HEAD" for x in v)


@pytest.mark.parametrize("heading", [
    "## History of Lyon\n",
    "## Battle of the Somme\n",
    "## New York City Subway\n",
    "## Relations with the United States\n",
    "## Early life\n",
])
def test_proper_nouns_are_not_title_case(heading):
    assert not heading_violations(heading)


def test_flags_question_heading():
    v = heading_violations("## What is the history?\n")
    assert any(x.rule == "MOS:SECTIONSTYLE" for x in v)


def test_flags_link_in_heading():
    v = heading_violations("## See [the source](https://x)\n")
    assert any(x.rule == "MOS:NOSECTIONLINKS" for x in v)


def test_ignores_body_text():
    assert not heading_violations("The Building Was Large And Tall.")


def test_offsets_slice_back_to_the_match():
    text = "## The Rise And Fall\n\nBody text here.\n## What is this?\n"
    v = heading_violations(text)
    assert v
    for x in v:
        assert text[x.start:x.end] == x.match
