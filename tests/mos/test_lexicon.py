from rlhf_intuition.mos.lexicon import Lexicon, load_lexicons, lexicon_violations


def test_loads_terms_and_anchor():
    lex = load_lexicons()["puffery"]
    assert lex.anchor == "MOS:PUFFERY"
    assert "iconic" in lex.terms
    assert lex.source.startswith("https://")
    assert lex.retrieved == "2026-08-10"


def test_parses_files_with_extra_comment_lines():
    # editorial.txt carries five header lines, not three. Guards against a
    # future "simplification" of _parse into a fixed lines[:3] header slice.
    lex = load_lexicons()["editorial"]
    assert lex.anchor == "MOS:EDITORIAL"
    assert len(lex.terms) == 26


def test_hyphen_final_terms_match_their_prefix_use():
    # "pseudo-" must reach pseudo-science. A trailing (?!\w) guard would make it
    # matchable only as a dangling hyphen, i.e. never, on real text.
    lex = Lexicon(name="t", anchor="MOS:T", source="https://x",
                  retrieved="2026-08-10", terms=("pseudo-",))
    assert lexicon_violations("a pseudo-science claim", lex)
    # Unhyphenated "pseudoscience" is NOT matched. Making it match would mean
    # treating the published term's hyphen as optional, i.e. altering the list.
    assert not lexicon_violations("a pseudoscience claim", lex)


def test_curly_apostrophes_are_matched():
    # Generated text routinely uses U+2019; the lexicon holds U+0027.
    lex = Lexicon(name="t", anchor="MOS:T", source="https://x",
                  retrieved="2026-08-10", terms=("lion's share",))
    assert lexicon_violations("the lion\u2019s share of revenue", lex)
    assert lexicon_violations("the lion's share of revenue", lex)


def test_apostrophe_normalisation_works_against_the_real_lexicon():
    # Regression: the synthetic-lexicon test above can pass vacuously if the
    # lexicon term and the sample text are corrupted to the same character.
    # This one pins the behaviour against the shipped cliche.txt, which holds a
    # straight ASCII apostrophe, so only real normalisation can satisfy it.
    lex = load_lexicons()["cliche"]
    curly = lexicon_violations("it took the lion’s share of revenue", lex)
    straight = lexicon_violations("it took the lion's share of revenue", lex)
    assert [v.rule for v in curly] == ["MOS:CLICHE"]
    assert [v.rule for v in straight] == ["MOS:CLICHE"]
    # The reported match quotes what the author wrote, not the normalised copy.
    assert curly[0].match == "lion’s share"
    assert straight[0].match == "lion's share"


def test_loaded_lexicons_mapping_is_read_only():
    import pytest

    with pytest.raises(TypeError):
        load_lexicons()["puffery"] = None


def test_matches_single_word_case_insensitively():
    lex = Lexicon(name="t", anchor="MOS:T", source="https://x",
                  retrieved="2026-08-10", terms=("iconic",))
    v = lexicon_violations("The Iconic bridge stands here.", lex)
    assert [x.match for x in v] == ["Iconic"]
    assert v[0].rule == "MOS:T"


def test_respects_word_boundaries():
    lex = Lexicon(name="t", anchor="MOS:T", source="https://x",
                  retrieved="2026-08-10", terms=("hit",))
    assert lexicon_violations("The album was a hit.", lex)
    assert not lexicon_violations("Whitehall is a street.", lex)


def test_prefers_longest_match():
    lex = Lexicon(name="t", anchor="MOS:T", source="https://x",
                  retrieved="2026-08-10", terms=("regarded", "is widely regarded as"))
    v = lexicon_violations("It is widely regarded as important.", lex)
    assert [x.match for x in v] == ["is widely regarded as"]


def test_reports_offsets():
    lex = Lexicon(name="t", anchor="MOS:T", source="https://x",
                  retrieved="2026-08-10", terms=("iconic",))
    v = lexicon_violations("An iconic work", lex)
    assert (v[0].start, v[0].end) == (3, 9)
