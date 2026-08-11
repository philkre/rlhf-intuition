from rlhf_intuition.data.wiki import QAExample, make_question, to_example


def test_make_question_uses_what_for_generic_titles():
    assert make_question("Lyon") == "What is Lyon?"


def test_make_question_uses_who_for_person_like_titles():
    assert make_question("Ada Lovelace", is_person=True) == "Who was Ada Lovelace?"


def test_to_example_extracts_first_sentence_as_reference():
    text = "Lyon is a city in east-central France near the Alps. It lies on the Rhone."
    ex = to_example(title="Lyon", article_text=text)
    assert isinstance(ex, QAExample)
    assert ex.question == "What is Lyon?"
    assert ex.reference == "Lyon is a city in east-central France near the Alps."


def test_to_example_returns_none_for_too_short_articles():
    assert to_example(title="Lyon", article_text="Stub.") is None


def test_to_example_strips_leading_whitespace():
    ex = to_example(title="Lyon",
                    article_text="   Lyon is a city in east-central France today. More.")
    assert ex.reference == "Lyon is a city in east-central France today."


def test_qa_example_is_frozen():
    import dataclasses
    import pytest

    ex = to_example(title="Lyon",
                    article_text="Lyon is a city in east-central France today. More.")
    with pytest.raises(dataclasses.FrozenInstanceError):
        ex.title = "Other"


def test_short_first_sentences_are_rejected():
    # MIN_REFERENCE_WORDS filters stubs. Pinned because an earlier pass lowered
    # it from 8 to 2 to satisfy a test whose example was shorter than the
    # threshold -- the test was wrong, not the threshold.
    from rlhf_intuition.data.wiki import MIN_REFERENCE_WORDS

    assert MIN_REFERENCE_WORDS == 8
    assert to_example(title="Lyon", article_text="Lyon is a city. More text.") is None
    assert to_example(title="Lyon", article_text="Stub.") is None
