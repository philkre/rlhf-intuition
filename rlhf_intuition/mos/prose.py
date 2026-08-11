"""Prose-level MoS rules, each confirmed against the guideline's own wording.

Every rule here carries the verbatim guideline sentence and the shortcut that
resolves to it. Sources were read from the raw wikitext of
https://en.wikipedia.org/wiki/Wikipedia:Manual_of_Style on 2026-08-10, not from
a summary, because two earlier summarisation passes returned paraphrase with
mutually inconsistent anchors.

One planned rule is deliberately absent. The serial comma is NOT prescriptive:
"Editors may use either convention so long as each article is internally
consistent" (MOS:SERIAL). A rule flagging either form would penalise valid
prose, so none is implemented. See docs/mos-rule-sources.md.
"""

import re
from dataclasses import dataclass

from .types import Violation


@dataclass(frozen=True)
class RuleSource:
    anchor: str
    source: str
    quote: str


_MOS = "https://en.wikipedia.org/wiki/Wikipedia:Manual_of_Style"

CONFIRMED_RULES: dict[str, RuleSource] = {
    "contractions": RuleSource(
        anchor="MOS:CONTRACTIONS",
        source=f"{_MOS}#Contractions",
        quote=(
            "Avoid contractions, which have little place in formal writing. For "
            "example, write do not instead of don't. Use of o'clock is an exception."
        ),
    ),
    "second_person": RuleSource(
        anchor="MOS:YOU",
        source=f"{_MOS}#Second-person_pronouns",
        quote=(
            "Avoid addressing the reader using you or your, which sets an "
            "inappropriate tone."
        ),
    ),
    "first_person": RuleSource(
        anchor="MOS:WE",
        source=f"{_MOS}#First-person_pronouns",
        quote=(
            "To maintain an objective and impersonal encyclopedic voice, an article "
            "should never refer to its editors or readers using I, my, we, us, our, "
            "or similar words."
        ),
    ),
    "logical_quotation": RuleSource(
        anchor="MOS:LQ",
        source=f"{_MOS}#Logical_quotation",
        quote=(
            "Include terminal punctuation within the quotation marks only if it was "
            "present in the original material, and otherwise place it after the "
            "closing quotation mark."
        ),
    ),
    "curly_quotes": RuleSource(
        anchor="MOS:CURLY",
        source=f"{_MOS}#Quotation_characters",
        quote=(
            'Use "straight" quotation marks, not curly ones. '
            "(For single quotes: 'straight', not curly.)"
        ),
    ),
    "emphasis": RuleSource(
        anchor="MOS:EMPHASIS",
        source=f"{_MOS}#Emphasis",
        quote="Italics are used for emphasis, rather than boldface or capitals.",
    ),
}

# Possessive 's is excluded: "Smith's book" is not a contraction, and possessives
# vastly outnumber "it's" in encyclopedic prose. o'clock is exempt by name, per
# the guideline text quoted above.
_CONTRACTION = re.compile(
    r"\b\w+[’'](?:t|re|ve|ll|d|m)\b(?<!o’clock)(?<!o'clock)", re.IGNORECASE
)
_SECOND_PERSON = re.compile(r"\b(?:you|your|yours|yourself|yourselves)\b", re.IGNORECASE)
# Deliberately case-sensitive: an IGNORECASE match would flag "US" (United
# States) as the pronoun "us", and "MY"/"WE" in acronyms.
_FIRST_PERSON = re.compile(
    r"\b(?:I|[Ww]e|[Uu]s|[Oo]ur|[Oo]urs|[Mm]y|[Mm]ine|[Oo]urselves)\b"
)
# Terminal punctuation tucked inside a closing double quote is the American
# convention. Logical quotation places it outside unless it was in the original,
# which no checker can determine, so this is a heuristic. See the base-rate note
# in docs/mos-rule-sources.md.
_INSIDE_QUOTE = re.compile(r"[,.](?=[\"”])")
_CURLY = re.compile(r"[‘’“”]")
_BOLD_EMPHASIS = re.compile(r"\*\*[^*\n]+\*\*|<b>.*?</b>|'''[^']+'''")


def _violations(pattern: re.Pattern[str], text: str, key: str) -> list[Violation]:
    anchor = CONFIRMED_RULES[key].anchor
    return [
        Violation(anchor, m.group(0), m.start(), m.end())
        for m in pattern.finditer(text)
    ]


def contraction_violations(text: str) -> list[Violation]:
    return _violations(_CONTRACTION, text, "contractions")


def second_person_violations(text: str) -> list[Violation]:
    return _violations(_SECOND_PERSON, text, "second_person")


_REGNAL = re.compile(r"[A-Z][a-z]+\s+$")


def first_person_violations(text: str) -> list[Violation]:
    """Flag first-person pronouns, skipping regnal numerals.

    A bare `I` alternative fires on `Constantine I`, `Theodosius I` and
    `Justinian I`, which are Roman numerals in monarchs' names rather than the
    pronoun. Measured on 20 Wikipedia leads, that class was 3 of 5 hits, so it
    is filtered by checking whether the token before a lone `I` is capitalised.
    """
    return [
        v
        for v in _violations(_FIRST_PERSON, text, "first_person")
        if not (v.match == "I" and _REGNAL.search(text[:v.start]))
    ]


def logical_quotation_violations(text: str) -> list[Violation]:
    return _violations(_INSIDE_QUOTE, text, "logical_quotation")


def curly_quote_violations(text: str) -> list[Violation]:
    return _violations(_CURLY, text, "curly_quotes")


def emphasis_violations(text: str) -> list[Violation]:
    return _violations(_BOLD_EMPHASIS, text, "emphasis")
