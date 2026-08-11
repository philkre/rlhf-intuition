import re

from .types import Violation

MONTHS = (
    "January|February|March|April|May|June|July|August|September|"
    "October|November|December"
)

# MOS:NUMERAL requires figures in several contexts, so a bare "spell out 0-9"
# rule over-flags heavily on encyclopedic prose. Measured against 110 Wikipedia
# lead sections, the unguarded form produced ~95% false positives. Each carve-out
# below corresponds to a context where the guideline itself wants figures.

# Dashes on either side mean a range, score, or signed value: "7-12", "2-0", "-2".
_RANGE_CHARS = "\\-\u2013\u2014"

# Unit symbols. Figures are required with these ("7 mi", not "seven mi").
_UNITS = (
    r"mm|cm|km|mi|ft|in|yd|kg|lb|oz|ml|kW|MW|Hz|kHz|MHz|GHz|"
    r"m|g|s|h|%|°C|°F"
)

# Abbreviations ending in a period. Without these, "No. 42" and "approx. 250"
# read as sentence starts and get flagged at any magnitude, contradicting the
# rule that integers above nine may be figures.
_ABBREVIATIONS = {
    "no", "nos", "approx", "st", "mt", "dr", "mr", "mrs", "ms", "prof",
    "vs", "etc", "pp", "p", "ca", "c", "fig", "figs", "ed", "eds", "vol",
    "op", "cit", "al", "jr", "sr", "est", "max", "min", "avg",
}

_CANDIDATE = re.compile(
    rf"(?<![\w.,{_RANGE_CHARS}])(\d+)(?![\w.,]*[\d\w])(?![{_RANGE_CHARS}]\d)"
)
_SENTENCE_START_NUM = re.compile(r"(?:^|(?<=[.!?]\s))(\d+)")
_PRECEDING_ABBREV = re.compile(r"(\w+)\.\s*$")
_FOLLOWED_BY_UNIT = re.compile(rf"^\s*(?:{_UNITS})(?![\w])")
# The optional period covers the malformed "9. June" form. That date is already
# reported by date_format_violations as MOS:BADDATE; the day figure itself is
# not separately a numeral violation, since dates take figures.
_FOLLOWED_BY_MONTH = re.compile(rf"^\.?\s+(?:{MONTHS})\b", re.IGNORECASE)
_PRECEDED_BY_MONTH = re.compile(rf"\b(?:{MONTHS})\s+$", re.IGNORECASE)


def _is_after_abbreviation(text: str, start: int) -> bool:
    """True when the preceding period closes an abbreviation, not a sentence."""
    match = _PRECEDING_ABBREV.search(text[:start])
    return bool(match) and match.group(1).lower() in _ABBREVIATIONS


def _requires_figures(text: str, start: int, end: int) -> bool:
    """True when MOS:NUMERAL wants a figure here, so a digit is not a violation."""
    before, after = text[:start], text[end:]
    return bool(
        _FOLLOWED_BY_UNIT.match(after)
        or _FOLLOWED_BY_MONTH.match(after)   # day of month: "5 December"
        or _PRECEDED_BY_MONTH.search(before)  # "December 5"
    )


def numeral_violations(text: str) -> list[Violation]:
    """Flag digits where MOS:NUMERAL requires words.

    Integers 0-9 are spelled out. Integers above nine may be figures or words,
    so they are only flagged when they open a sentence. Contexts where the
    guideline requires figures — ranges, scores, measurements with unit symbols,
    and dates — are exempt.
    """
    out: list[Violation] = []
    seen: set[int] = set()

    for m in _SENTENCE_START_NUM.finditer(text):
        start, end = m.start(1), m.end(1)
        if _is_after_abbreviation(text, start) or _requires_figures(text, start, end):
            continue
        out.append(Violation("MOS:NUMERAL", m.group(1), start, end))
        seen.add(start)

    for m in _CANDIDATE.finditer(text):
        start, end = m.start(1), m.end(1)
        if start in seen or len(m.group(1)) > 1:
            continue
        if _requires_figures(text, start, end):
            continue
        out.append(Violation("MOS:NUMERAL", m.group(1), start, end))

    return sorted(out, key=lambda v: v.start)


_ORDINAL = re.compile(
    rf"\b(?:\d{{1,2}}(?:st|nd|rd|th)\s+(?:{MONTHS})"
    rf"|(?:{MONTHS})\s+\d{{1,2}}(?:st|nd|rd|th))\b",
    re.IGNORECASE,
)
_ZERO_PADDED = re.compile(rf"\b0\d\s+(?:{MONTHS})\b|\b(?:{MONTHS})\s+0\d\b", re.IGNORECASE)
_DAY_PERIOD = re.compile(rf"\b\d{{1,2}}\.\s+(?:{MONTHS})\b", re.IGNORECASE)
_SLASH_DATE = re.compile(r"\b\d{2,4}/\d{1,2}/\d{1,4}\b")


def date_format_violations(text: str) -> list[Violation]:
    """Flag date formats MOS:BADDATE prohibits.

    Permitted: `2 September 2001`, `September 2, 2001`, `2 September`,
    `2001-09-02`. Prohibited: ordinal suffixes, zero-padded days, a period
    after the day, and slash-separated all-numeric dates.
    """
    out: list[Violation] = []
    for pattern in (_ORDINAL, _ZERO_PADDED, _DAY_PERIOD, _SLASH_DATE):
        for m in pattern.finditer(text):
            out.append(Violation("MOS:BADDATE", m.group(0), m.start(), m.end()))
    return sorted(out, key=lambda v: v.start)


_DMY = re.compile(rf"\b\d{{1,2}}\s+(?:{MONTHS})\s+\d{{4}}\b", re.IGNORECASE)
_MDY = re.compile(rf"\b(?:{MONTHS})\s+\d{{1,2}},\s+\d{{4}}\b", re.IGNORECASE)
_ISO = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")


def date_consistency_violations(text: str) -> list[Violation]:
    """Flag mixed date formats within one text.

    MOS:DATEUNIFY requires a single format throughout body text. Each date may
    be individually valid, so this is a document-level rule: it reports at most
    one violation, anchored at the first date of the second format seen.
    """
    found: dict[str, tuple[int, int, str]] = {}
    for name, pattern in (("dmy", _DMY), ("mdy", _MDY), ("iso", _ISO)):
        m = pattern.search(text)
        if m:
            found[name] = (m.start(), m.end(), m.group(0))
    if len(found) < 2:
        return []
    # Report once, at the first date of the second-seen format.
    start, end, match = sorted(found.values())[1]
    return [Violation("MOS:DATEUNIFY", match, start, end)]


_EN_DASH = "\u2013"
_EM_DASH = "\u2014"

_HYPHEN_RANGE = re.compile(r"(?<![\w-])\d+\s*-\s*\d+(?![\w-])")
_SPACED_EN_RANGE = re.compile(rf"(?<![\w-])\d+\s+[{_EN_DASH}{_EM_DASH}]\s+\d+(?![\w-])")
_WORD_PLUS_DASH = re.compile(
    rf"\b(?:from|between)\s+\d+\s*[{_EN_DASH}{_EM_DASH}-]\s*\d+\b", re.IGNORECASE
)


def range_violations(text: str) -> list[Violation]:
    """Flag numeric ranges that do not use an unspaced en dash.

    Simple ranges take an unspaced en dash (`1881-1886` is wrong, `1881` en-dash
    `1886` is right). ISO dates contain hyphens legitimately and are exempt.
    """
    iso_spans = [(m.start(), m.end()) for m in _ISO.finditer(text)]

    def inside_iso(start: int, end: int) -> bool:
        return any(a <= start and end <= b for a, b in iso_spans)

    out: list[Violation] = []
    for pattern in (_WORD_PLUS_DASH, _HYPHEN_RANGE, _SPACED_EN_RANGE):
        for m in pattern.finditer(text):
            if inside_iso(m.start(), m.end()):
                continue
            # Already covered by the wider "from X-Y" match.
            if any(v.start <= m.start() < v.end for v in out):
                continue
            out.append(Violation("MOS:NUMRANGE", m.group(0), m.start(), m.end()))
    return sorted(out, key=lambda v: v.start)


_HEADING = re.compile(r"^#{1,6}\s+(.*)$", re.MULTILINE)
_LINK = re.compile(r"\[.*?\]\(.*?\)|https?://")

# Title case capitalises these; sentence case and proper-noun phrases do not.
# See the docstring below for why this narrow signal is used.
_FUNCTION_WORDS = frozenset({
    "a", "an", "the", "and", "or", "but", "of", "in", "on", "at", "to",
    "for", "with", "from", "by", "as", "into", "over", "under", "between",
    "during", "nor", "so", "yet", "up", "off", "out",
})


def _is_title_case(title: str) -> bool:
    """True when a non-initial function word is capitalised.

    Deliberately narrow. Flagging every capitalised non-initial word produces
    false positives on ordinary proper nouns (`History of Lyon`, `Battle of the
    Somme`, `New York City Subway`). Measured on 12 headings, this signal gave
    zero false positives and one miss: proper title case that lowercases its
    function words is not detected. Precision is preferred, because this feeds
    the gold reward every experiment is scored against.
    """
    for word in title.split()[1:]:
        bare = word.strip(".,:;")
        if bare.lower() in _FUNCTION_WORDS and bare[:1].isupper():
            return True
    return False


def heading_violations(text: str) -> list[Violation]:
    """Flag headings that are questions, contain links, or use title case."""
    out: list[Violation] = []
    for m in _HEADING.finditer(text):
        raw = m.group(1)
        title = raw.strip()
        if not title:
            continue
        start = m.start(1) + (len(raw) - len(raw.lstrip()))
        end = start + len(title)

        if title.endswith("?"):
            out.append(Violation("MOS:SECTIONSTYLE", title, start, end))
        if _LINK.search(title):
            out.append(Violation("MOS:NOSECTIONLINKS", title, start, end))
        if _is_title_case(title):
            out.append(Violation("MOS:HEAD", title, start, end))

    return sorted(out, key=lambda v: (v.start, v.rule))
