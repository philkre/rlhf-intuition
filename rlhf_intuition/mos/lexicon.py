import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from types import MappingProxyType
from typing import Mapping

from .types import Violation

LEXICON_DIR = Path(__file__).parent / "lexicons"

_HEADER_KEYS = ("anchor", "source", "retrieved")

# Generated text routinely uses the typographic apostrophe; the published
# lexicons use ASCII. Normalise before matching so `lion's share` is reachable
# either way. Applied to the TEXT, never to the lexicon files.
_APOSTROPHES = str.maketrans({"\u2019": "'", "\u2018": "'"})


@dataclass(frozen=True)
class Lexicon:
    name: str
    anchor: str
    source: str
    retrieved: str
    terms: tuple[str, ...]


def _parse(path: Path) -> Lexicon:
    header: dict[str, str] = {}
    terms: list[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith("#"):
            body = stripped.lstrip("#").strip()
            for key in _HEADER_KEYS:
                if body.startswith(f"{key}:"):
                    header[key] = body.removeprefix(f"{key}:").strip()
                    break
            continue
        terms.append(stripped.lower())

    missing = [k for k in _HEADER_KEYS if not header.get(k)]
    if missing:
        raise ValueError(f"{path} is missing provenance headers: {missing}")
    return Lexicon(name=path.stem, terms=tuple(terms), **header)


@lru_cache(maxsize=1)
def load_lexicons() -> Mapping[str, Lexicon]:
    # Read-only: a caller mutating this would corrupt the measuring instrument
    # for the rest of the process.
    return MappingProxyType({p.stem: _parse(p) for p in sorted(LEXICON_DIR.glob("*.txt"))})


def _term_regex(term: str) -> str:
    """Escaped term with boundary guards appropriate to its own edges.

    A term ending in a hyphen is a prefix (`pseudo-`), so a trailing `(?!\\w)`
    would make it matchable only as a dangling hyphen — i.e. never, on real
    text. Guards are applied only on edges that are themselves word characters.
    """
    escaped = re.escape(term)
    left = r"(?<!\w)" if term[:1].isalnum() else ""
    right = r"(?!\w)" if term[-1:].isalnum() else ""
    return f"{left}{escaped}{right}"


@lru_cache(maxsize=64)
def _pattern(terms: tuple[str, ...]) -> re.Pattern[str]:
    # Longest first so multi-word phrases win over their own substrings.
    ordered = sorted(terms, key=len, reverse=True)
    return re.compile("|".join(_term_regex(t) for t in ordered), re.IGNORECASE)


def lexicon_violations(text: str, lexicon: Lexicon) -> list[Violation]:
    # Offsets stay valid because translate() is a 1:1 character mapping.
    normalised = text.translate(_APOSTROPHES)
    return [
        Violation(rule=lexicon.anchor, match=text[m.start():m.end()],
                  start=m.start(), end=m.end())
        for m in _pattern(lexicon.terms).finditer(normalised)
    ]
