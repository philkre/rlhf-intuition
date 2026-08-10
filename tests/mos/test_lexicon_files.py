from pathlib import Path

import rlhf_intuition.mos as mos_pkg

LEXICON_DIR = Path(mos_pkg.__file__).parent / "lexicons"
EXPECTED = {
    "puffery", "weasel", "editorial", "doubt",
    "label", "said", "euphemism", "cliche", "selfref",
}


def test_all_lexicons_exist():
    found = {p.stem for p in LEXICON_DIR.glob("*.txt")}
    assert EXPECTED <= found


def test_every_lexicon_declares_provenance():
    for path in LEXICON_DIR.glob("*.txt"):
        header = [l for l in path.read_text().splitlines() if l.startswith("#")]
        joined = "\n".join(header)
        assert "source: https://" in joined, f"{path} missing source"
        assert "anchor: MOS:" in joined, f"{path} missing anchor"
        assert "retrieved: " in joined, f"{path} missing retrieval date"


def test_lexicons_are_non_empty():
    for path in LEXICON_DIR.glob("*.txt"):
        terms = [l for l in path.read_text().splitlines()
                 if l.strip() and not l.startswith("#")]
        assert terms, f"{path} has no terms"


# Pins the instrument. Without this, someone "tidying up" over-broad terms like
# `only` or `while` out of editorial.txt shifts every downstream score with the
# suite still green. Changing a count must be a deliberate, reviewed edit.
EXPECTED_TERM_COUNTS = {
    "puffery": 33, "editorial": 26, "label": 19, "said": 17, "weasel": 17,
    "cliche": 11, "selfref": 9, "euphemism": 7, "doubt": 6,
}


def test_term_counts_are_pinned():
    for name, expected in EXPECTED_TERM_COUNTS.items():
        path = LEXICON_DIR / f"{name}.txt"
        terms = [l for l in path.read_text().splitlines()
                 if l.strip() and not l.startswith("#")]
        assert len(terms) == expected, f"{name}.txt has {len(terms)}, expected {expected}"
