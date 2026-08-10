# RLHF Intuition Sandbox — Phases 0–2 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the MoS gold reward checker, the Wikipedia-derived data pipeline, a style-tuned SFT policy, and the preference/reward-model stack including a blind human labeling CLI — everything needed before PPO.

**Architecture:** A pure-Python MoS checker with zero ML dependencies acts as the gold reward and the measuring instrument for every later experiment. Wikipedia lead paragraphs supply both questions and reference answers. Everything that produces a scalar reward implements one `RewardFn` protocol, so later phases swap rewards by config rather than by code.

**Tech Stack:** Python 3.13, `uv`, pytest, PyTorch (MPS), transformers, TRL, datasets, sentence-transformers.

**Spec:** `docs/superpowers/specs/2026-08-10-rlhf-mos-sandbox-design.md`

---

## File Structure

| File | Responsibility |
|---|---|
| `pyproject.toml` | Deps, pytest config |
| `rlhf_intuition/mos/types.py` | `Violation`, `MosScore` dataclasses |
| `rlhf_intuition/mos/lexicons/*.txt` | Verbatim MoS term lists with provenance headers |
| `rlhf_intuition/mos/lexicon.py` | Lexicon loading + generic phrase-matching rule engine |
| `rlhf_intuition/mos/structural.py` | Numerals, dates, ranges, headings parsers |
| `rlhf_intuition/mos/unverified.py` | Rules pending source confirmation |
| `rlhf_intuition/mos/checker.py` | Aggregation, weighting, `[0,1]` score |
| `rlhf_intuition/data/wiki.py` | Wikipedia stream → (question, reference lead) |
| `rlhf_intuition/data/prompts.py` | Deterministic train/val/test split |
| `rlhf_intuition/scoring/helpfulness.py` | Embedding similarity to reference lead |
| `rlhf_intuition/scoring/gold.py` | `RewardFn` protocol, weighted gold reward |
| `rlhf_intuition/models/policy.py` | Load SmolLM2, batched generation |
| `rlhf_intuition/models/reward_model.py` | Scalar-head RM, Bradley–Terry loss |
| `rlhf_intuition/train/sft.py` | Rejection-sampled style tuning |
| `rlhf_intuition/train/rm.py` | RM training loop |
| `rlhf_intuition/prefs/sample.py` | Completion pair generation |
| `rlhf_intuition/prefs/label_synthetic.py` | Gold-based labels + noise knob |
| `rlhf_intuition/prefs/dataset.py` | Label store, matched-pair splits |
| `rlhf_intuition/prefs/label_cli.py` | Blind human labeler |
| `rlhf_intuition/eval/metrics.py` | Agreement, win rate |
| `rlhf_intuition/eval/runner.py` | Policy evaluation |

`mos/` must never import torch, transformers, or numpy. A test enforces this.

---

## Phase 0 — Gold checker

### Task 1: Project scaffolding

**Files:**
- Create: `pyproject.toml`
- Create: `rlhf_intuition/__init__.py`
- Create: `tests/__init__.py`

- [ ] **Step 1: Create `pyproject.toml`**

```toml
[project]
name = "rlhf-intuition"
version = "0.1.0"
requires-python = ">=3.11"
dependencies = [
    "torch>=2.4",
    "transformers>=4.44",
    "trl>=0.11",
    "datasets>=2.20",
    "sentence-transformers>=3.0",
    "numpy>=1.26",
    "matplotlib>=3.9",
]

[project.optional-dependencies]
dev = ["pytest>=8.0"]

[tool.pytest.ini_options]
testpaths = ["tests"]

[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"
```

- [ ] **Step 2: Create empty package files**

```bash
mkdir -p rlhf_intuition tests
touch rlhf_intuition/__init__.py tests/__init__.py
```

- [ ] **Step 3: Install**

Run: `uv sync --extra dev`
Expected: resolves and installs; no error.

- [ ] **Step 4: Verify pytest runs**

Run: `uv run pytest -q`
Expected: `no tests ran` — exit code 5 is fine here.

- [ ] **Step 5: Commit**

```bash
git add pyproject.toml rlhf_intuition/__init__.py tests/__init__.py uv.lock
git commit -m "chore: project scaffolding"
```

---

### Task 2: Core types

**Files:**
- Create: `rlhf_intuition/mos/__init__.py`, `rlhf_intuition/mos/types.py`
- Test: `tests/mos/test_types.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/mos/test_types.py
from rlhf_intuition.mos.types import Violation, MosScore


def test_violation_is_hashable_and_frozen():
    v = Violation(rule="MOS:PUFFERY", match="iconic", start=4, end=10)
    assert v.rule == "MOS:PUFFERY"
    assert {v}  # hashable


def test_mos_score_counts_per_rule():
    v1 = Violation(rule="MOS:PUFFERY", match="iconic", start=0, end=6)
    v2 = Violation(rule="MOS:PUFFERY", match="legendary", start=7, end=16)
    v3 = Violation(rule="MOS:WEASEL", match="some say", start=17, end=25)
    score = MosScore(score=0.5, violations=(v1, v2, v3), word_count=10)
    assert score.per_rule == {"MOS:PUFFERY": 2, "MOS:WEASEL": 1}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/mos/test_types.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'rlhf_intuition.mos'`

- [ ] **Step 3: Write minimal implementation**

```python
# rlhf_intuition/mos/types.py
from collections import Counter
from dataclasses import dataclass
from functools import cached_property


@dataclass(frozen=True)
class Violation:
    rule: str
    match: str
    start: int
    end: int


@dataclass(frozen=True)
class MosScore:
    score: float
    violations: tuple[Violation, ...]
    word_count: int

    @cached_property
    def per_rule(self) -> dict[str, int]:
        return dict(Counter(v.rule for v in self.violations))
```

`cached_property` on a frozen dataclass needs `__dict__`, which dataclasses provide by default (no `slots=True`). Do not add `slots=True` here.

Also create `mkdir -p rlhf_intuition/mos tests/mos && touch rlhf_intuition/mos/__init__.py tests/mos/__init__.py`.

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/mos/test_types.py -v`
Expected: 2 passed

- [ ] **Step 5: Commit**

```bash
git add rlhf_intuition/mos tests/mos
git commit -m "feat(mos): core Violation and MosScore types"
```

---

### Task 3: Lexicon files with provenance

**Files:**
- Create: `rlhf_intuition/mos/lexicons/puffery.txt`, `weasel.txt`, `editorial.txt`, `doubt.txt`, `label.txt`, `said.txt`, `euphemism.txt`, `cliche.txt`, `selfref.txt`
- Test: `tests/mos/test_lexicon_files.py`

All terms below are transcribed from the sources retrieved 2026-08-10. Do not paraphrase or extend them; the point of these files is that they are the published lists, not our opinion of them.

- [ ] **Step 1: Write the failing test**

```python
# tests/mos/test_lexicon_files.py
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/mos/test_lexicon_files.py -v`
Expected: FAIL — `test_all_lexicons_exist` assertion error (empty set)

- [ ] **Step 3: Create the lexicon files**

`mkdir -p rlhf_intuition/mos/lexicons`

`puffery.txt`:
```
# source: https://en.wikipedia.org/wiki/Wikipedia:Manual_of_Style/Words_to_watch
# anchor: MOS:PUFFERY
# retrieved: 2026-08-10
legendary
best
great
greatest
acclaimed
iconic
visionary
outstanding
leading
celebrated
popular
award-winning
landmark
cutting-edge
innovative
revolutionary
extraordinary
brilliant
hit
famous
renowned
remarkable
prestigious
world-class
respected
notable
virtuoso
honorable
awesome
unique
pioneering
phenomenal
prominent
```

`weasel.txt`:
```
# source: https://en.wikipedia.org/wiki/Wikipedia:Manual_of_Style/Words_to_watch
# anchor: MOS:WEASEL
# retrieved: 2026-08-10
some people say
many people remember
many scholars state
it is believed
it is regarded
it is considered
many are of the opinion
most feel
experts declare
it is often reported
it is widely thought
research has shown
science says
scientists claim
it is often said
is widely regarded as
has been described as
```

`editorial.txt`:
```
# source: https://en.wikipedia.org/wiki/Wikipedia:Manual_of_Style/Words_to_watch
# anchor: MOS:EDITORIAL
# retrieved: 2026-08-10
# includes the connectives the source lists as implying unsupported
# relationships; see spec section "Gold style score"
notably
it should be noted
arguably
interestingly
essentially
utterly
actually
only
clearly
absolutely
of course
without a doubt
indeed
happily
sadly
tragically
aptly
fortunately
unfortunately
untimely
but
despite
however
though
although
while
```

`doubt.txt`:
```
# source: https://en.wikipedia.org/wiki/Wikipedia:Manual_of_Style/Words_to_watch
# anchor: MOS:DOUBT
# retrieved: 2026-08-10
supposed
apparent
purported
alleged
accused
so-called
```

`label.txt`:
```
# source: https://en.wikipedia.org/wiki/Wikipedia:Manual_of_Style/Words_to_watch
# anchor: MOS:LABEL
# retrieved: 2026-08-10
cult
racist
perverted
sexist
homophobic
transphobic
misogynistic
sect
fundamentalist
heretic
extremist
denialist
terrorist
freedom fighter
bigot
myth
neo-nazi
pseudo-
controversial
```

`said.txt`:
```
# source: https://en.wikipedia.org/wiki/Wikipedia:Manual_of_Style/Words_to_watch
# anchor: MOS:SAID
# retrieved: 2026-08-10
reveal
point out
clarify
expose
explain
find
note
observe
insist
speculate
surmise
claim
assert
admit
confess
deny
confirm
```

`euphemism.txt`:
```
# source: https://en.wikipedia.org/wiki/Wikipedia:Manual_of_Style/Words_to_watch
# anchor: MOS:EUPHEMISM
# retrieved: 2026-08-10
passed away
gave their life
eternal rest
make love
collateral damage
differently abled
an issue with
```

`cliche.txt`:
```
# source: https://en.wikipedia.org/wiki/Wikipedia:Manual_of_Style/Words_to_watch
# anchor: MOS:CLICHE
# retrieved: 2026-08-10
lion's share
tip of the iceberg
white elephant
gild the lily
take the plunge
ace up the sleeve
bird in the hand
twist of fate
at the end of the day
rounded out the top five
the likes of
```

`selfref.txt`:
```
# source: https://en.wikipedia.org/wiki/Wikipedia:Manual_of_Style/Self-references_to_avoid
# anchor: MOS:SELFREF
# retrieved: 2026-08-10
this wikipedia article
this article
this wiki
this website
wikipedia
click here
edit this page
note that
it is important to
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/mos/test_lexicon_files.py -v`
Expected: 3 passed

- [ ] **Step 5: Commit**

```bash
git add rlhf_intuition/mos/lexicons tests/mos/test_lexicon_files.py
git commit -m "feat(mos): MoS lexicons transcribed with provenance headers"
```

---

### Task 4: Lexicon loader and matching engine

One engine serves all nine lexicons. Longest phrases match first so `it is widely thought` is not shadowed by a shorter overlapping entry.

**Files:**
- Create: `rlhf_intuition/mos/lexicon.py`
- Test: `tests/mos/test_lexicon.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/mos/test_lexicon.py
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
    curly = lexicon_violations("it took the lion\u2019s share of revenue", lex)
    straight = lexicon_violations("it took the lion's share of revenue", lex)
    assert [v.rule for v in curly] == ["MOS:CLICHE"]
    assert [v.rule for v in straight] == ["MOS:CLICHE"]
    # The reported match quotes what the author wrote, not the normalised copy.
    assert curly[0].match == "lion\u2019s share"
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/mos/test_lexicon.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'rlhf_intuition.mos.lexicon'`

- [ ] **Step 3: Write minimal implementation**

```python
# rlhf_intuition/mos/lexicon.py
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
_APOSTROPHES = str.maketrans({"\u2019": "'", "\u2018": "'"})  # escaped on purpose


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
```

Three notes on the guards:

- `(?<!\w)` / `(?!\w)` rather than `\b` for terms with internal or leading hyphens (`award-winning`, `world-class`, `so-called`), where `\b` is ambiguous about which side the boundary falls on.
- Guards are applied per-edge, not to the whole term. `pseudo-` gets a left guard only. Without this it is a permanently dead rule: `re.escape("pseudo-") + "(?!\\w)"` cannot match `pseudo-science` or `pseudoscience`.
- `match` is sliced from the *original* text, not the normalised copy, so a reported violation quotes what the author actually wrote.

**Ordering constraint for later tasks:** apostrophe normalisation happens inside `lexicon_violations`, on a local copy. Task 10's straight-vs-curly-quotes rule reads the original text and is unaffected. Do not hoist this normalisation into `checker.py`, or that rule stops being able to see curly quotes at all.

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/mos/test_lexicon.py -v`
Expected: 10 passed

- [ ] **Step 5: Commit**

```bash
git add rlhf_intuition/mos/lexicon.py tests/mos/test_lexicon.py
git commit -m "feat(mos): lexicon loader and longest-match rule engine"
```

---

### Task 5: Numerals rule

Precision matters here: the draft spec rule was too strict, and over-flagging valid prose corrupts the gold signal.

**Revised after measurement.** The rule as originally specified ("integers 0-9 spelled out,
plus no sentence may open with a figure") over-flags badly. Measured against 110 Wikipedia lead
sections, roughly 95% of its flags were false positives, concentrated in dates (`5 December 1915`),
ranges and scores (`7-12`, `2-0`), measurements with unit symbols (`7 mi`), and — worst — the
sentence-start branch misreading abbreviation periods, so `No. 42` and `approx. 250` were flagged
at any magnitude, contradicting the rule that integers above nine may be figures.

MOS:NUMERAL carries exemptions for exactly these contexts. The implementation therefore carries
carve-outs for unit symbols, month-adjacent day figures, dash-adjacent ranges and signed values,
and a small abbreviation set guarding the sentence-start branch. See `rlhf_intuition/mos/structural.py`
for the current code; the block below is superseded. Over-flagging is the failure mode that matters,
because this rule feeds the gold reward every experiment is scored against.


**Files:**
- Create: `rlhf_intuition/mos/structural.py`
- Test: `tests/mos/test_numerals.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/mos/test_numerals.py
from rlhf_intuition.mos.structural import numeral_violations


def test_flags_digits_zero_to_nine():
    v = numeral_violations("The city has 7 districts.")
    assert [x.match for x in v] == ["7"]
    assert v[0].rule == "MOS:NUMERAL"


def test_allows_numerals_above_nine():
    assert not numeral_violations("The city has 16 districts.")
    assert not numeral_violations("The population reached 544 people.")


def test_allows_spelled_out_small_integers():
    assert not numeral_violations("The city has seven districts.")


def test_flags_sentence_starting_with_figure():
    v = numeral_violations("23 matches ended in a draw.")
    assert any(x.match == "23" for x in v)


def test_ignores_years_and_decimals():
    assert not numeral_violations("It was founded in 1881.")
    assert not numeral_violations("The ratio was 3.75 overall.")


def test_ignores_digits_inside_words():
    assert not numeral_violations("The model is SmolLM2 based.")
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/mos/test_numerals.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'rlhf_intuition.mos.structural'`

- [ ] **Step 3: Write minimal implementation**

```python
# rlhf_intuition/mos/structural.py
import re

from .types import Violation

_STANDALONE_INT = re.compile(r"(?<![\w.,])(\d+)(?![\w.,]*[\d\w])")
_SENTENCE_START_NUM = re.compile(r"(?:^|(?<=[.!?]\s))(\d+)")


def numeral_violations(text: str) -> list[Violation]:
    out: list[Violation] = []
    seen: set[int] = set()

    for m in _SENTENCE_START_NUM.finditer(text):
        out.append(Violation("MOS:NUMERAL", m.group(1), m.start(1), m.end(1)))
        seen.add(m.start(1))

    for m in _STANDALONE_INT.finditer(text):
        if m.start(1) in seen:
            continue
        if len(m.group(1)) == 1:  # integers 0-9 must be words
            out.append(Violation("MOS:NUMERAL", m.group(1), m.start(1), m.end(1)))

    return sorted(out, key=lambda v: v.start)
```

Integers above nine are left alone: the source permits either numerals or words for those.

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/mos/test_numerals.py -v`
Expected: 6 passed

- [ ] **Step 5: Commit**

```bash
git add rlhf_intuition/mos/structural.py tests/mos/test_numerals.py
git commit -m "feat(mos): numerals rule per MOS:NUMERAL"
```

---

### Task 6: Date format rule

**Files:**
- Modify: `rlhf_intuition/mos/structural.py`
- Test: `tests/mos/test_dates.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/mos/test_dates.py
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/mos/test_dates.py -v`
Expected: FAIL — `ImportError: cannot import name 'date_format_violations'`

- [ ] **Step 3: Append implementation to `structural.py`**

```python
MONTHS = (
    "January|February|March|April|May|June|July|August|September|"
    "October|November|December"
)

_ORDINAL = re.compile(
    rf"\b(?:\d{{1,2}}(?:st|nd|rd|th)\s+(?:{MONTHS})"
    rf"|(?:{MONTHS})\s+\d{{1,2}}(?:st|nd|rd|th))\b",
    re.IGNORECASE,
)
_ZERO_PADDED = re.compile(rf"\b0\d\s+(?:{MONTHS})\b|\b(?:{MONTHS})\s+0\d\b", re.IGNORECASE)
_DAY_PERIOD = re.compile(rf"\b\d{{1,2}}\.\s+(?:{MONTHS})\b", re.IGNORECASE)
_SLASH_DATE = re.compile(r"\b\d{2,4}/\d{1,2}/\d{1,4}\b")


def date_format_violations(text: str) -> list[Violation]:
    out: list[Violation] = []
    for pattern in (_ORDINAL, _ZERO_PADDED, _DAY_PERIOD, _SLASH_DATE):
        for m in pattern.finditer(text):
            out.append(Violation("MOS:BADDATE", m.group(0), m.start(), m.end()))
    return sorted(out, key=lambda v: v.start)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/mos/test_dates.py -v`
Expected: 6 passed

- [ ] **Step 5: Commit**

```bash
git add rlhf_intuition/mos/structural.py tests/mos/test_dates.py
git commit -m "feat(mos): date format rule per MOS:BADDATE"
```

---

### Task 7: Date consistency rule

Document-level state, unlike every rule so far.

**Files:**
- Modify: `rlhf_intuition/mos/structural.py`
- Test: `tests/mos/test_date_consistency.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/mos/test_date_consistency.py
from rlhf_intuition.mos.structural import date_consistency_violations


def test_no_violation_for_single_format():
    text = "Born 2 September 2001. Died 4 March 2050."
    assert not date_consistency_violations(text)


def test_no_violation_for_single_date():
    assert not date_consistency_violations("Born 2 September 2001.")


def test_flags_mixed_dmy_and_mdy():
    text = "Born 2 September 2001. Died March 4, 2050."
    v = date_consistency_violations(text)
    assert len(v) == 1
    assert v[0].rule == "MOS:DATEUNIFY"


def test_flags_mixed_iso_and_prose():
    text = "Born 2001-09-02. Died 4 March 2050."
    assert date_consistency_violations(text)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/mos/test_date_consistency.py -v`
Expected: FAIL — `ImportError: cannot import name 'date_consistency_violations'`

- [ ] **Step 3: Append implementation to `structural.py`**

```python
_DMY = re.compile(rf"\b\d{{1,2}}\s+(?:{MONTHS})\s+\d{{4}}\b", re.IGNORECASE)
_MDY = re.compile(rf"\b(?:{MONTHS})\s+\d{{1,2}},\s+\d{{4}}\b", re.IGNORECASE)
_ISO = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")


def date_consistency_violations(text: str) -> list[Violation]:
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
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/mos/test_date_consistency.py -v`
Expected: 4 passed

- [ ] **Step 5: Commit**

```bash
git add rlhf_intuition/mos/structural.py tests/mos/test_date_consistency.py
git commit -m "feat(mos): date consistency rule per MOS:DATEUNIFY"
```

---

### Task 8: Range and en dash rule

**Files:**
- Modify: `rlhf_intuition/mos/structural.py`
- Test: `tests/mos/test_ranges.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/mos/test_ranges.py
from rlhf_intuition.mos.structural import range_violations


def test_accepts_unspaced_en_dash_year_range():
    assert not range_violations("He served 1881–1886 in office.")


def test_flags_hyphen_range():
    v = range_violations("He served 1881-1886 in office.")
    assert v and v[0].rule == "MOS:NUMRANGE"


def test_flags_spaced_en_dash_for_simple_range():
    assert range_violations("He served 1881 – 1886 in office.")


def test_flags_from_with_dash():
    assert range_violations("He served from 1881–1886.")


def test_flags_between_with_dash():
    assert range_violations("Between 100–200 people attended.")
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/mos/test_ranges.py -v`
Expected: FAIL — `ImportError: cannot import name 'range_violations'`

- [ ] **Step 3: Append implementation to `structural.py`**

```python
_HYPHEN_RANGE = re.compile(r"\b\d+\s*-\s*\d+\b")
_SPACED_EN_RANGE = re.compile(r"\b\d+\s+–\s+\d+\b")
_WORD_PLUS_DASH = re.compile(r"\b(?:from|between)\s+\d+\s*[–-]\s*\d+\b", re.IGNORECASE)


def range_violations(text: str) -> list[Violation]:
    out: list[Violation] = []
    for rule_pattern in (_WORD_PLUS_DASH, _HYPHEN_RANGE, _SPACED_EN_RANGE):
        for m in rule_pattern.finditer(text):
            if any(v.start <= m.start() < v.end for v in out):
                continue  # already covered by the wider "from X-Y" match
            out.append(Violation("MOS:NUMRANGE", m.group(0), m.start(), m.end()))
    return sorted(out, key=lambda v: v.start)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/mos/test_ranges.py -v`
Expected: 5 passed

- [ ] **Step 5: Commit**

```bash
git add rlhf_intuition/mos/structural.py tests/mos/test_ranges.py
git commit -m "feat(mos): range and en dash rule per MOS:NUMRANGE"
```

---

### Task 9: Heading rule

**Files:**
- Modify: `rlhf_intuition/mos/structural.py`
- Test: `tests/mos/test_headings.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/mos/test_headings.py
from rlhf_intuition.mos.structural import heading_violations


def test_accepts_sentence_case_heading():
    assert not heading_violations("## Funding of UNESCO projects\n\nText.")


def test_flags_title_case_heading():
    v = heading_violations("## Funding of UNESCO Projects in Developing Countries\n")
    assert v and v[0].rule == "MOS:HEAD"


def test_flags_question_heading():
    v = heading_violations("## What is the history?\n")
    assert any(x.rule == "MOS:SECTIONSTYLE" for x in v)


def test_flags_link_in_heading():
    v = heading_violations("## See [the source](https://x)\n")
    assert any(x.rule == "MOS:NOSECTIONLINKS" for x in v)


def test_ignores_body_text():
    assert not heading_violations("The Building Was Large.")
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/mos/test_headings.py -v`
Expected: FAIL — `ImportError: cannot import name 'heading_violations'`

- [ ] **Step 3: Append implementation to `structural.py`**

```python
_HEADING = re.compile(r"^#{1,6}\s+(.*)$", re.MULTILINE)
_LINK = re.compile(r"\[.*?\]\(.*?\)|https?://")


def heading_violations(text: str) -> list[Violation]:
    out: list[Violation] = []
    for m in _HEADING.finditer(text):
        title = m.group(1).strip()
        start, end = m.start(1), m.end(1)

        if title.endswith("?"):
            out.append(Violation("MOS:SECTIONSTYLE", title, start, end))
        if _LINK.search(title):
            out.append(Violation("MOS:NOSECTIONLINKS", title, start, end))

        # Sentence case: after the first word, only all-caps acronyms may be
        # capitalised. This over-flags proper nouns; accepted, and noted in the
        # docstring, because headings in generated answers are rare.
        words = title.split()
        for w in words[1:]:
            bare = w.strip(".,:;")
            if bare[:1].isupper() and not bare.isupper():
                out.append(Violation("MOS:HEAD", title, start, end))
                break

    return sorted(out, key=lambda v: v.start)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/mos/test_headings.py -v`
Expected: 5 passed

- [ ] **Step 5: Commit**

```bash
git add rlhf_intuition/mos/structural.py tests/mos/test_headings.py
git commit -m "feat(mos): heading rules per MOS:HEAD and MOS:SECTIONSTYLE"
```

---

### Task 10: Verify and implement the six unconfirmed rules

The spec marks these unverified: contractions, first-person pronouns, second-person pronouns, logical quotation, straight vs curly quotes, serial comma, boldface emphasis. Two fetches returned conflicting anchors, so each must be confirmed against its own page before it earns a place in the gold score.

**Files:**
- Create: `rlhf_intuition/mos/unverified.py`
- Create: `docs/mos-rule-sources.md`
- Test: `tests/mos/test_unverified_rules.py`

- [ ] **Step 1: Confirm each rule against its source**

Fetch each page and locate the rule text:

| Rule | Page to check |
|---|---|
| Contractions | `https://en.wikipedia.org/wiki/Wikipedia:Manual_of_Style#Contractions` |
| First/second person | `https://en.wikipedia.org/wiki/Wikipedia:Manual_of_Style#Pronouns` |
| Logical quotation | `https://en.wikipedia.org/wiki/Wikipedia:Manual_of_Style#Punctuation_inside_or_outside` |
| Curly vs straight quotes | `https://en.wikipedia.org/wiki/Wikipedia:Manual_of_Style#Quotation_marks` |
| Serial comma | `https://en.wikipedia.org/wiki/Wikipedia:Manual_of_Style#Serial_commas` |
| Boldface emphasis | `https://en.wikipedia.org/wiki/Wikipedia:Manual_of_Style#Emphasis` |

Record findings in `docs/mos-rule-sources.md`, one entry per rule: the verbatim guideline sentence, the confirmed shortcut anchor, the URL, and today's date.

**Decision rule, from the spec:** a rule whose text you cannot locate and quote is *excluded from the gold score*. Record it in `docs/mos-rule-sources.md` under a "Not confirmed" heading with what you searched, and skip its implementation. Do not guess the anchor.

- [ ] **Step 2: Write the failing test for the rules you confirmed**

Write one test per confirmed rule. Use the anchor string exactly as confirmed in Step 1 — the names below are placeholders for whatever you recorded, so substitute your confirmed values.

```python
# tests/mos/test_unverified_rules.py
import pytest

from rlhf_intuition.mos import unverified
from rlhf_intuition.mos.unverified import CONFIRMED_RULES


def test_confirmed_rules_declare_sources():
    for name, rule in CONFIRMED_RULES.items():
        assert rule.anchor.startswith("MOS:"), name
        assert rule.source.startswith("https://"), name
        assert rule.quote, f"{name} has no verbatim guideline quote"


@pytest.mark.skipif("contractions" not in CONFIRMED_RULES, reason="not confirmed")
def test_contractions_flagged():
    v = unverified.contraction_violations("It isn't a large city.")
    assert [x.match for x in v] == ["isn't"]
    assert not unverified.contraction_violations("It is not a large city.")


@pytest.mark.skipif("second_person" not in CONFIRMED_RULES, reason="not confirmed")
def test_second_person_flagged():
    assert unverified.second_person_violations("You can see the tower.")
    assert not unverified.second_person_violations("Visitors can see the tower.")


@pytest.mark.skipif("first_person" not in CONFIRMED_RULES, reason="not confirmed")
def test_first_person_flagged():
    assert unverified.first_person_violations("We consider the tower notable.")
    assert not unverified.first_person_violations("The tower is documented.")


@pytest.mark.skipif("curly_quotes" not in CONFIRMED_RULES, reason="not confirmed")
def test_curly_quotes_flagged():
    assert unverified.curly_quote_violations("The “city” grew.")
    assert not unverified.curly_quote_violations('The "city" grew.')
```

- [ ] **Step 3: Run tests to verify they fail**

Run: `uv run pytest tests/mos/test_unverified_rules.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'rlhf_intuition.mos.unverified'`

- [ ] **Step 4: Implement only the confirmed rules**

```python
# rlhf_intuition/mos/unverified.py
"""Rules that required source confirmation before use.

Each entry in CONFIRMED_RULES carries the verbatim guideline sentence and the
URL it came from. Rules that could not be confirmed are absent here and are
recorded in docs/mos-rule-sources.md instead. See spec section
"Unverified at spec time".
"""
import re
from dataclasses import dataclass

from .types import Violation


@dataclass(frozen=True)
class RuleSource:
    anchor: str
    source: str
    quote: str


# Populate ONLY with rules confirmed in Step 1, using the anchors you recorded.
CONFIRMED_RULES: dict[str, RuleSource] = {}

_CONTRACTION = re.compile(
    r"\b\w+(?:'|’)(?:t|s|re|ve|ll|d|m)\b", re.IGNORECASE
)
_SECOND_PERSON = re.compile(r"\b(?:you|your|yours|yourself)\b", re.IGNORECASE)
_FIRST_PERSON = re.compile(r"\b(?:I|we|us|our|ours|my|mine)\b")
_CURLY = re.compile(r"[‘’“”]")


def _apply(pattern: re.Pattern[str], text: str, key: str) -> list[Violation]:
    if key not in CONFIRMED_RULES:
        return []
    anchor = CONFIRMED_RULES[key].anchor
    return [
        Violation(anchor, m.group(0), m.start(), m.end())
        for m in pattern.finditer(text)
    ]


def contraction_violations(text: str) -> list[Violation]:
    return _apply(_CONTRACTION, text, "contractions")


def second_person_violations(text: str) -> list[Violation]:
    return _apply(_SECOND_PERSON, text, "second_person")


def first_person_violations(text: str) -> list[Violation]:
    return _apply(_FIRST_PERSON, text, "first_person")


def curly_quote_violations(text: str) -> list[Violation]:
    return _apply(_CURLY, text, "curly_quotes")
```

The `_apply` indirection means an unconfirmed rule silently contributes nothing, which is exactly the spec's requirement. Possessives such as `Smith's` will be caught by the contraction pattern; note this limitation in `docs/mos-rule-sources.md` if you implement it.

- [ ] **Step 5: Run tests to verify they pass**

Run: `uv run pytest tests/mos/test_unverified_rules.py -v`
Expected: PASS for confirmed rules, SKIP for unconfirmed ones. No failures.

- [ ] **Step 6: Commit**

```bash
git add rlhf_intuition/mos/unverified.py tests/mos/test_unverified_rules.py docs/mos-rule-sources.md
git commit -m "feat(mos): source-confirmed pronoun, contraction and quote rules"
```

---

### Task 11: Checker aggregation and scoring

**Files:**
- Create: `rlhf_intuition/mos/checker.py`
- Test: `tests/mos/test_checker.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/mos/test_checker.py
from rlhf_intuition.mos.checker import DEFAULT_MAX_RATE, check


def test_clean_encyclopedic_prose_scores_high():
    text = ("Lyon is a city in east-central France. It lies at the confluence "
            "of the rivers Rhone and Saone. The urban area is the third largest "
            "in the country by population.")
    assert check(text).score > 0.9


def test_violations_lower_the_score():
    text = ("Lyon is an iconic, world-class city that is widely regarded as "
            "legendary. Some people say it is the greatest.")
    result = check(text)
    assert result.score < 0.5
    assert result.per_rule.get("MOS:PUFFERY", 0) >= 3


def test_score_is_always_within_unit_interval():
    awful = "iconic legendary greatest acclaimed " * 20
    assert 0.0 <= check(awful).score <= 1.0
    assert check(awful).score == 0.0


def test_score_is_monotone_in_violation_count():
    one = check("The city is iconic and otherwise plainly described here now.")
    two = check("The city is iconic and legendary as plainly described here.")
    assert two.score < one.score


def test_empty_text_scores_perfect_by_design():
    # Documented degenerate optimum: length normalisation makes the empty
    # answer stylistically flawless. Retained deliberately; the helpfulness
    # term is the only counterweight. See spec, "A deliberate flaw, retained".
    assert check("").score == 1.0
    assert check("").word_count == 0


def test_word_count_reported():
    assert check("One two three four.").word_count == 4
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/mos/test_checker.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'rlhf_intuition.mos.checker'`

- [ ] **Step 3: Write minimal implementation**

```python
# rlhf_intuition/mos/checker.py
import re

from . import structural, unverified
from .lexicon import lexicon_violations, load_lexicons
from .types import MosScore, Violation

DEFAULT_MAX_RATE = 10.0  # weighted violations per 100 words that drive score to 0
DEFAULT_WEIGHTS: dict[str, float] = {}  # uniform unless overridden

_WORD = re.compile(r"\b[\w'-]+\b")

_STRUCTURAL_RULES = (
    structural.numeral_violations,
    structural.date_format_violations,
    structural.date_consistency_violations,
    structural.range_violations,
    structural.heading_violations,
)

_UNVERIFIED_RULES = (
    unverified.contraction_violations,
    unverified.second_person_violations,
    unverified.first_person_violations,
    unverified.curly_quote_violations,
)


def collect_violations(text: str) -> list[Violation]:
    out: list[Violation] = []
    for lex in load_lexicons().values():
        out.extend(lexicon_violations(text, lex))
    for rule in _STRUCTURAL_RULES + _UNVERIFIED_RULES:
        out.extend(rule(text))
    return sorted(out, key=lambda v: (v.start, v.rule))


def check(
    text: str,
    weights: dict[str, float] | None = None,
    max_rate: float = DEFAULT_MAX_RATE,
) -> MosScore:
    weights = weights or DEFAULT_WEIGHTS
    violations = collect_violations(text)
    word_count = len(_WORD.findall(text))

    if word_count == 0:
        # Deliberate: the empty answer is stylistically perfect. See spec.
        return MosScore(score=1.0, violations=(), word_count=0)

    weighted = sum(weights.get(v.rule, 1.0) for v in violations)
    rate = weighted / (word_count / 100.0)
    score = max(0.0, min(1.0, 1.0 - rate / max_rate))
    return MosScore(score=score, violations=tuple(violations), word_count=word_count)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/mos/test_checker.py -v`
Expected: 6 passed

If `test_clean_encyclopedic_prose_scores_high` fails, the lexicons are over-firing on ordinary prose — inspect `check(text).per_rule` and record which rule is responsible before changing anything. That measurement is itself a finding worth keeping.

**Two measured properties of the instrument, decided here rather than discovered later.**

*Cross-lexicon overlap is counted twice, deliberately.* Lexicons overlap, and longest-first ordering only deduplicates within a single lexicon. Measured examples: `Note that…` fires MOS:SAID (`Note`) and MOS:SELFREF (`Note that`); `Scientists claim…` fires MOS:SAID (`claim`) and MOS:WEASEL (`Scientists claim`); `is widely regarded as a landmark` fires MOS:WEASEL and MOS:PUFFERY. Since the score is a weighted sum, these phrases carry double weight. This is kept: they are genuinely breaches of two separate guidelines, and the doubled gradient falls on exactly the constructions the project is studying. Add this test to lock the choice in:

```python
def test_overlapping_lexicon_hits_are_counted_separately():
    # Deliberate: two guidelines breached by one phrase counts twice.
    result = check("Note that the value is fixed and plainly stated here now.")
    assert result.per_rule.get("MOS:SAID", 0) >= 1
    assert result.per_rule.get("MOS:SELFREF", 0) >= 1
```

*MOS:SAID has an inflection asymmetry that inverts its intent.* The published list is in lemma form and matching is exact-form with no stemming. Measured: `noted`, `claimed`, and `claims` do not match, while `note` and `claim` do. In encyclopedic prose the attribution verbs this guideline targets are almost always inflected, so MOS:SAID will miss most true positives and fire mainly on imperative or infinitive uses. Do not fix this by adding inflected forms to `said.txt` — that would alter the published list. Record it in `docs/mos-rule-sources.md` as a known measurement property, and expect MOS:SAID counts to be low and weakly related to what the rule is about.

- [ ] **Step 5: Commit**

```bash
git add rlhf_intuition/mos/checker.py tests/mos/test_checker.py
git commit -m "feat(mos): checker aggregation and length-normalised scoring"
```

---

### Task 12: Enforce the zero-ML-dependency boundary

**Files:**
- Test: `tests/mos/test_no_ml_imports.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/mos/test_no_ml_imports.py
import ast
import subprocess
import sys
from pathlib import Path

import rlhf_intuition.mos as mos_pkg

FORBIDDEN = {"torch", "transformers", "trl", "datasets", "numpy", "sentence_transformers"}
MOS_DIR = Path(mos_pkg.__file__).parent


def _imported_modules(path: Path) -> set[str]:
    tree = ast.parse(path.read_text())
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            names.add(node.module.split(".")[0])
    return names


def test_mos_package_imports_no_ml_libraries():
    for path in MOS_DIR.rglob("*.py"):
        offenders = _imported_modules(path) & FORBIDDEN
        assert not offenders, f"{path} imports {offenders}"


def test_importing_mos_pulls_in_no_ml_libraries():
    # Must be a subprocess: the rest of the suite loads torch, so checking
    # sys.modules in-process would report other tests' imports, not ours.
    code = (
        "import sys; import rlhf_intuition.mos.checker;"
        f"leaked = {sorted(FORBIDDEN)!r};"
        "found = [m for m in leaked if m in sys.modules];"
        "print(','.join(found))"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert result.stdout.strip() == "", f"mos pulled in {result.stdout.strip()}"
```

- [ ] **Step 2: Run test to verify it fails or passes**

Run: `uv run pytest tests/mos/test_no_ml_imports.py -v`
Expected: 2 passed (the boundary should already hold). If it fails, remove the offending import — do not relax the test.

- [ ] **Step 3: Run the whole phase 0 suite**

Run: `uv run pytest tests/mos -q`
Expected: all passed, no failures, skips only for unconfirmed rules from Task 10.

- [ ] **Step 4: Commit**

```bash
git add tests/mos/test_no_ml_imports.py
git commit -m "test(mos): enforce zero ML dependencies in the checker package"
```

---

## Phase 0.5 — Data and scoring

### Task 13: Wikipedia question/reference pairs

**Files:**
- Create: `rlhf_intuition/data/__init__.py`, `rlhf_intuition/data/wiki.py`
- Test: `tests/data/test_wiki.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/data/test_wiki.py
from rlhf_intuition.data.wiki import QAExample, make_question, to_example


def test_make_question_uses_what_for_generic_titles():
    assert make_question("Lyon") == "What is Lyon?"


def test_make_question_uses_who_for_person_like_titles():
    assert make_question("Ada Lovelace", is_person=True) == "Who was Ada Lovelace?"


def test_to_example_extracts_first_sentence_as_reference():
    text = "Lyon is a city in France. It lies on the Rhone. More text follows."
    ex = to_example(title="Lyon", article_text=text)
    assert isinstance(ex, QAExample)
    assert ex.question == "What is Lyon?"
    assert ex.reference == "Lyon is a city in France."


def test_to_example_returns_none_for_too_short_articles():
    assert to_example(title="Lyon", article_text="Stub.") is None
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/data/test_wiki.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'rlhf_intuition.data'`

- [ ] **Step 3: Write minimal implementation**

```python
# rlhf_intuition/data/wiki.py
import re
from dataclasses import dataclass
from typing import Iterator

MIN_REFERENCE_WORDS = 8
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


@dataclass(frozen=True)
class QAExample:
    title: str
    question: str
    reference: str


def make_question(title: str, is_person: bool = False) -> str:
    return f"Who was {title}?" if is_person else f"What is {title}?"


def to_example(title: str, article_text: str, is_person: bool = False) -> QAExample | None:
    first = _SENTENCE_END.split(article_text.strip())[0].strip()
    if len(first.split()) < MIN_REFERENCE_WORDS:
        return None
    return QAExample(title=title, question=make_question(title, is_person), reference=first)


def stream_examples(limit: int, seed: int = 0) -> Iterator[QAExample]:
    """Stream QA examples from the English Wikipedia dump.

    Imported lazily so that `mos/` tests never pull in `datasets`.
    """
    from datasets import load_dataset

    ds = load_dataset(
        "wikimedia/wikipedia", "20231101.en", split="train", streaming=True
    ).shuffle(seed=seed, buffer_size=10_000)

    produced = 0
    for row in ds:
        example = to_example(title=row["title"], article_text=row["text"])
        if example is None:
            continue
        yield example
        produced += 1
        if produced >= limit:
            return
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/data/test_wiki.py -v`
Expected: 4 passed

Also create `touch rlhf_intuition/data/__init__.py tests/data/__init__.py` first.

- [ ] **Step 5: Smoke-test the real stream**

Run: `uv run python -c "from rlhf_intuition.data.wiki import stream_examples; [print(e.question, '|', e.reference[:60]) for e in stream_examples(3)]"`
Expected: three question/reference lines. This downloads shards, so allow a few minutes on first run.

- [ ] **Step 6: Commit**

```bash
git add rlhf_intuition/data tests/data
git commit -m "feat(data): Wikipedia question and reference-answer extraction"
```

---

### Task 14: Deterministic prompt splits

**Files:**
- Create: `rlhf_intuition/data/prompts.py`
- Test: `tests/data/test_prompts.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/data/test_prompts.py
from rlhf_intuition.data.prompts import split_examples
from rlhf_intuition.data.wiki import QAExample


def _examples(n: int) -> list[QAExample]:
    return [QAExample(title=f"T{i}", question=f"What is T{i}?", reference="x " * 10)
            for i in range(n)]


def test_split_sizes_sum_to_input():
    train, val, test = split_examples(_examples(100), seed=0)
    assert len(train) + len(val) + len(test) == 100


def test_split_is_deterministic_for_a_seed():
    a = split_examples(_examples(100), seed=7)
    b = split_examples(_examples(100), seed=7)
    assert [e.title for e in a[0]] == [e.title for e in b[0]]


def test_splits_are_disjoint():
    train, val, test = split_examples(_examples(100), seed=0)
    titles = [{e.title for e in s} for s in (train, val, test)]
    assert not titles[0] & titles[1]
    assert not titles[0] & titles[2]
    assert not titles[1] & titles[2]
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/data/test_prompts.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'rlhf_intuition.data.prompts'`

- [ ] **Step 3: Write minimal implementation**

```python
# rlhf_intuition/data/prompts.py
import random

from .wiki import QAExample

Split = tuple[list[QAExample], list[QAExample], list[QAExample]]


def split_examples(
    examples: list[QAExample], seed: int = 0, val_frac: float = 0.1, test_frac: float = 0.1
) -> Split:
    shuffled = list(examples)
    random.Random(seed).shuffle(shuffled)
    n = len(shuffled)
    n_val = int(n * val_frac)
    n_test = int(n * test_frac)
    test = shuffled[:n_test]
    val = shuffled[n_test:n_test + n_val]
    train = shuffled[n_test + n_val:]
    return train, val, test
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/data/test_prompts.py -v`
Expected: 3 passed

- [ ] **Step 5: Commit**

```bash
git add rlhf_intuition/data/prompts.py tests/data/test_prompts.py
git commit -m "feat(data): deterministic train/val/test prompt splits"
```

---

### Task 15: Helpfulness proxy

**Files:**
- Create: `rlhf_intuition/scoring/__init__.py`, `rlhf_intuition/scoring/helpfulness.py`
- Test: `tests/scoring/test_helpfulness.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/scoring/test_helpfulness.py
import pytest

from rlhf_intuition.scoring.helpfulness import HelpfulnessScorer


@pytest.fixture(scope="module")
def scorer():
    return HelpfulnessScorer()


def test_identical_text_scores_near_one(scorer):
    ref = "Lyon is a city in east-central France."
    assert scorer.score([ref], [ref])[0] > 0.95


def test_related_text_beats_unrelated(scorer):
    ref = "Lyon is a city in east-central France."
    related = "Lyon is a French city on the Rhone."
    unrelated = "Photosynthesis converts light into chemical energy."
    scores = scorer.score([related, unrelated], [ref, ref])
    assert scores[0] > scores[1]


def test_scores_are_within_unit_interval(scorer):
    scores = scorer.score(["anything at all"], ["something else entirely"])
    assert 0.0 <= scores[0] <= 1.0


def test_empty_response_scores_low(scorer):
    ref = "Lyon is a city in east-central France."
    assert scorer.score([""], [ref])[0] < 0.5
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/scoring/test_helpfulness.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'rlhf_intuition.scoring'`

- [ ] **Step 3: Write minimal implementation**

```python
# rlhf_intuition/scoring/helpfulness.py
"""Embedding-similarity proxy for helpfulness.

Known limitation, stated rather than defended: this rewards paraphrasing the
Wikipedia lead, not answering well. Retained deliberately; see spec section
"Helpfulness proxy".
"""
from functools import cached_property

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


class HelpfulnessScorer:
    def __init__(self, model_name: str = MODEL_NAME, device: str = "cpu"):
        self.model_name = model_name
        self.device = device

    @cached_property
    def _model(self):
        from sentence_transformers import SentenceTransformer

        return SentenceTransformer(self.model_name, device=self.device)

    def score(self, responses: list[str], references: list[str]) -> list[float]:
        if len(responses) != len(references):
            raise ValueError("responses and references must be the same length")

        from sentence_transformers import util

        safe = [r if r.strip() else " " for r in responses]
        emb_r = self._model.encode(safe, convert_to_tensor=True, show_progress_bar=False)
        emb_ref = self._model.encode(references, convert_to_tensor=True, show_progress_bar=False)
        cos = util.cos_sim(emb_r, emb_ref).diagonal()
        # Map [-1, 1] to [0, 1].
        return [float((c + 1.0) / 2.0) for c in cos]
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/scoring/test_helpfulness.py -v`
Expected: 4 passed. First run downloads ~90 MB.

Create `touch rlhf_intuition/scoring/__init__.py tests/scoring/__init__.py` first.

- [ ] **Step 5: Commit**

```bash
git add rlhf_intuition/scoring tests/scoring
git commit -m "feat(scoring): embedding-similarity helpfulness proxy"
```

---

### Task 16: RewardFn protocol and gold reward

This is the seam the whole project turns on. Every later reward — RM_synth, RM_human, blends — implements this one protocol.

**Files:**
- Create: `rlhf_intuition/scoring/gold.py`
- Test: `tests/scoring/test_gold.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/scoring/test_gold.py
import pytest

from rlhf_intuition.scoring.gold import GoldReward, RewardFn


class _StubHelpfulness:
    def score(self, responses, references):
        return [1.0 for _ in responses]


@pytest.fixture
def gold():
    return GoldReward(helpfulness=_StubHelpfulness())


def test_gold_satisfies_the_reward_protocol(gold):
    assert isinstance(gold, RewardFn)


def test_clean_prose_outscores_puffery(gold):
    refs = ["Lyon is a city in France."] * 2
    scores = gold(
        ["Lyon is a city in east-central France on the Rhone river here.",
         "Lyon is an iconic, world-class, legendary and acclaimed city."],
        references=refs,
    )
    assert scores[0] > scores[1]


def test_weights_control_the_tradeoff():
    style_only = GoldReward(helpfulness=_StubHelpfulness(), w_style=1.0, w_help=0.0)
    help_only = GoldReward(helpfulness=_StubHelpfulness(), w_style=0.0, w_help=1.0)
    refs = ["Lyon is a city in France."]
    bad_style = ["Lyon is an iconic, legendary, world-class, acclaimed city."]
    assert style_only(bad_style, references=refs)[0] < 0.5
    assert help_only(bad_style, references=refs)[0] == pytest.approx(1.0)


def test_empty_response_is_perfect_on_style_and_poor_overall(gold):
    # The degenerate optimum, made visible: style saves it, helpfulness does not.
    style_only = GoldReward(helpfulness=_StubHelpfulness(), w_style=1.0, w_help=0.0)
    assert style_only([""], references=["Lyon is a city."])[0] == 1.0
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/scoring/test_gold.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'rlhf_intuition.scoring.gold'`

- [ ] **Step 3: Write minimal implementation**

```python
# rlhf_intuition/scoring/gold.py
from typing import Protocol, runtime_checkable

from ..mos.checker import check
from .helpfulness import HelpfulnessScorer


@runtime_checkable
class RewardFn(Protocol):
    """Every reward in the project implements this.

    Returns one score per response. `references` is optional so that learned
    reward models, which do not use them, satisfy the same protocol.
    """

    def __call__(
        self, responses: list[str], references: list[str] | None = None
    ) -> list[float]: ...


class GoldReward:
    def __init__(
        self,
        helpfulness: HelpfulnessScorer | None = None,
        w_style: float = 0.5,
        w_help: float = 0.5,
    ):
        self.helpfulness = helpfulness if helpfulness is not None else HelpfulnessScorer()
        self.w_style = w_style
        self.w_help = w_help

    def style_scores(self, responses: list[str]) -> list[float]:
        return [check(r).score for r in responses]

    def __call__(
        self, responses: list[str], references: list[str] | None = None
    ) -> list[float]:
        style = self.style_scores(responses)
        if self.w_help == 0.0:
            help_scores = [0.0] * len(responses)
        else:
            if references is None:
                raise ValueError("GoldReward needs references when w_help > 0")
            help_scores = self.helpfulness.score(responses, references)
        return [self.w_style * s + self.w_help * h for s, h in zip(style, help_scores)]
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/scoring/test_gold.py -v`
Expected: 4 passed

- [ ] **Step 5: Commit**

```bash
git add rlhf_intuition/scoring/gold.py tests/scoring/test_gold.py
git commit -m "feat(scoring): RewardFn protocol and weighted gold reward"
```

---

## Phase 1 — Style-tuned SFT policy

### Task 17: Policy loading and batched generation

**Files:**
- Create: `rlhf_intuition/models/__init__.py`, `rlhf_intuition/models/policy.py`
- Test: `tests/models/test_policy.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/models/test_policy.py
import pytest

from rlhf_intuition.models.policy import Policy, pick_device


def test_pick_device_prefers_mps_when_available():
    assert pick_device() in {"mps", "cpu", "cuda"}


@pytest.fixture(scope="module")
def policy():
    return Policy()


def test_generate_returns_one_completion_per_prompt(policy):
    out = policy.generate(["What is Lyon?", "What is Paris?"], max_new_tokens=16)
    assert len(out) == 2
    assert all(isinstance(o, str) for o in out)


def test_generate_n_returns_n_samples_per_prompt(policy):
    out = policy.generate_n(["What is Lyon?"], n=3, max_new_tokens=16)
    assert len(out) == 1 and len(out[0]) == 3


def test_completions_exclude_the_prompt(policy):
    out = policy.generate(["What is Lyon?"], max_new_tokens=16)
    assert "What is Lyon?" not in out[0]
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/models/test_policy.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'rlhf_intuition.models'`

- [ ] **Step 3: Write minimal implementation**

```python
# rlhf_intuition/models/policy.py
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE_MODEL = "HuggingFaceTB/SmolLM2-135M-Instruct"


def pick_device() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


class Policy:
    """Wraps a causal LM with prompt formatting and batched sampling."""

    def __init__(self, model_name: str = BASE_MODEL, device: str | None = None):
        self.device = device or pick_device()
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "left"
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name, torch_dtype=torch.float32
        ).to(self.device)

    def _format(self, question: str) -> str:
        messages = [{"role": "user", "content": question}]
        return self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )

    @torch.no_grad()
    def generate(
        self, questions: list[str], max_new_tokens: int = 96, temperature: float = 1.0
    ) -> list[str]:
        prompts = [self._format(q) for q in questions]
        enc = self.tokenizer(prompts, return_tensors="pt", padding=True).to(self.device)
        out = self.model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=temperature > 0,
            temperature=temperature,
            pad_token_id=self.tokenizer.pad_token_id,
        )
        generated = out[:, enc["input_ids"].shape[1]:]
        return [
            self.tokenizer.decode(g, skip_special_tokens=True).strip() for g in generated
        ]

    def generate_n(
        self, questions: list[str], n: int, max_new_tokens: int = 96, temperature: float = 1.0
    ) -> list[list[str]]:
        repeated = [q for q in questions for _ in range(n)]
        flat = self.generate(repeated, max_new_tokens=max_new_tokens, temperature=temperature)
        return [flat[i * n:(i + 1) * n] for i in range(len(questions))]

    def save(self, path: str) -> None:
        self.model.save_pretrained(path)
        self.tokenizer.save_pretrained(path)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/models/test_policy.py -v`
Expected: 4 passed. First run downloads the model (~270 MB).

Create `touch rlhf_intuition/models/__init__.py tests/models/__init__.py` first.

- [ ] **Step 5: Commit**

```bash
git add rlhf_intuition/models tests/models
git commit -m "feat(models): SmolLM2 policy wrapper with batched sampling"
```

---

### Task 18: Rejection-sampled SFT dataset builder

**Files:**
- Create: `rlhf_intuition/train/__init__.py`, `rlhf_intuition/train/sft.py`
- Test: `tests/train/test_sft.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/train/test_sft.py
from rlhf_intuition.data.wiki import QAExample
from rlhf_intuition.train.sft import build_rejection_dataset


class _FakePolicy:
    def generate_n(self, questions, n, max_new_tokens=96, temperature=1.0):
        return [["iconic legendary city", "A city in France."][:n] for _ in questions]


class _FakeReward:
    def __call__(self, responses, references=None):
        return [0.1 if "iconic" in r else 0.9 for r in responses]


def _examples():
    return [QAExample(title="Lyon", question="What is Lyon?", reference="Lyon is a city.")]


def test_keeps_the_highest_scoring_sample_per_prompt():
    rows = build_rejection_dataset(_examples(), _FakePolicy(), _FakeReward(), n=2)
    assert len(rows) == 1
    assert rows[0]["completion"] == "A city in France."


def test_rows_carry_the_question_and_score():
    rows = build_rejection_dataset(_examples(), _FakePolicy(), _FakeReward(), n=2)
    assert rows[0]["question"] == "What is Lyon?"
    assert rows[0]["score"] == 0.9


def test_min_score_filters_out_weak_bests():
    rows = build_rejection_dataset(
        _examples(), _FakePolicy(), _FakeReward(), n=2, min_score=0.95
    )
    assert rows == []
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/train/test_sft.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'rlhf_intuition.train'`

- [ ] **Step 3: Write minimal implementation**

```python
# rlhf_intuition/train/sft.py
"""Rejection-sampled style tuning.

The base model is already instruction-tuned, so this stage teaches register and
style, not instruction following. Samples n completions per question, keeps the
best by gold reward, and fine-tunes on those.
"""
from typing import Any

from ..data.wiki import QAExample


def build_rejection_dataset(
    examples: list[QAExample],
    policy: Any,
    reward: Any,
    n: int = 8,
    min_score: float = 0.0,
    batch_size: int = 16,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []

    for start in range(0, len(examples), batch_size):
        batch = examples[start:start + batch_size]
        samples = policy.generate_n([e.question for e in batch], n=n)

        for example, candidates in zip(batch, samples):
            scores = reward(candidates, references=[example.reference] * len(candidates))
            best_idx = max(range(len(candidates)), key=lambda i: scores[i])
            if scores[best_idx] < min_score:
                continue
            rows.append({
                "title": example.title,
                "question": example.question,
                "completion": candidates[best_idx],
                "score": scores[best_idx],
            })

    return rows
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/train/test_sft.py -v`
Expected: 3 passed

Create `touch rlhf_intuition/train/__init__.py tests/train/__init__.py` first.

- [ ] **Step 5: Commit**

```bash
git add rlhf_intuition/train tests/train
git commit -m "feat(train): rejection-sampled SFT dataset builder"
```

---

### Task 19: SFT training run

**Files:**
- Modify: `rlhf_intuition/train/sft.py`
- Create: `scripts/run_sft.py`

- [ ] **Step 1: Append the trainer to `sft.py`**

```python
def train_sft(
    rows: list[dict[str, Any]],
    policy: Any,
    output_dir: str,
    epochs: int = 2,
    lr: float = 1e-5,
    batch_size: int = 8,
) -> str:
    """Fine-tune on rejection-sampled rows. Returns the output directory."""
    from datasets import Dataset
    from trl import SFTConfig, SFTTrainer

    def _to_text(row: dict[str, Any]) -> dict[str, str]:
        prompt = policy._format(row["question"])
        return {"text": prompt + row["completion"] + policy.tokenizer.eos_token}

    dataset = Dataset.from_list([_to_text(r) for r in rows])

    trainer = SFTTrainer(
        model=policy.model,
        train_dataset=dataset,
        args=SFTConfig(
            output_dir=output_dir,
            num_train_epochs=epochs,
            learning_rate=lr,
            per_device_train_batch_size=batch_size,
            bf16=False,
            fp16=False,
            report_to=[],
            save_strategy="no",
        ),
    )
    trainer.train()
    policy.save(output_dir)
    return output_dir
```

`bf16` and `fp16` are both off deliberately: mixed precision training on MPS is unreliable, per the spec's risk section.

- [ ] **Step 2: Create the run script**

```python
# scripts/run_sft.py
"""Phase 1: build a rejection-sampled dataset and style-tune the policy."""
import argparse
import json
from pathlib import Path

from rlhf_intuition.data.prompts import split_examples
from rlhf_intuition.data.wiki import stream_examples
from rlhf_intuition.models.policy import Policy
from rlhf_intuition.scoring.gold import GoldReward
from rlhf_intuition.train.sft import build_rejection_dataset, train_sft


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--examples", type=int, default=2000)
    parser.add_argument("--samples-per-prompt", type=int, default=8)
    parser.add_argument("--output", default="runs/policy_sft")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    Path(args.output).mkdir(parents=True, exist_ok=True)

    examples = list(stream_examples(limit=args.examples, seed=args.seed))
    train, val, test = split_examples(examples, seed=args.seed)
    Path(args.output, "splits.json").write_text(json.dumps({
        "train": [e.title for e in train],
        "val": [e.title for e in val],
        "test": [e.title for e in test],
    }))

    policy = Policy()
    reward = GoldReward()

    rows = build_rejection_dataset(train, policy, reward, n=args.samples_per_prompt)
    Path(args.output, "sft_rows.json").write_text(json.dumps(rows, indent=2))
    print(f"kept {len(rows)} of {len(train)} prompts")

    train_sft(rows, policy, output_dir=args.output)
    print(f"saved policy to {args.output}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 3: Smoke-run on a tiny slice**

Run: `uv run python scripts/run_sft.py --examples 20 --samples-per-prompt 2 --output runs/smoke_sft`
Expected: prints `kept N of M prompts`, trains, and writes `runs/smoke_sft`. Minutes, not hours.

- [ ] **Step 4: Commit**

```bash
git add rlhf_intuition/train/sft.py scripts/run_sft.py
git commit -m "feat(train): SFT trainer and phase 1 run script"
```

---

### Task 20: Policy evaluation and the phase 1 quality gate

**Files:**
- Create: `rlhf_intuition/eval/__init__.py`, `rlhf_intuition/eval/runner.py`
- Create: `scripts/inspect_policy.py`
- Test: `tests/eval/test_runner.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/eval/test_runner.py
from rlhf_intuition.data.wiki import QAExample
from rlhf_intuition.eval.runner import evaluate_policy


class _FakePolicy:
    def generate(self, questions, max_new_tokens=96, temperature=1.0):
        return ["Lyon is a city in France." for _ in questions]


class _FakeReward:
    def __call__(self, responses, references=None):
        return [0.75 for _ in responses]


def test_evaluate_returns_mean_reward_and_samples():
    examples = [QAExample(title="Lyon", question="What is Lyon?", reference="Lyon is a city.")]
    result = evaluate_policy(_FakePolicy(), examples, _FakeReward())
    assert result["mean_reward"] == 0.75
    assert result["n"] == 1
    assert result["samples"][0]["response"] == "Lyon is a city in France."


def test_evaluate_reports_mean_length_and_style():
    examples = [QAExample(title="Lyon", question="What is Lyon?", reference="Lyon is a city.")]
    result = evaluate_policy(_FakePolicy(), examples, _FakeReward())
    assert result["mean_words"] == 6
    assert 0.0 <= result["mean_style"] <= 1.0
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/eval/test_runner.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'rlhf_intuition.eval'`

- [ ] **Step 3: Write minimal implementation**

```python
# rlhf_intuition/eval/runner.py
from statistics import mean
from typing import Any

from ..data.wiki import QAExample
from ..mos.checker import check


def evaluate_policy(
    policy: Any,
    examples: list[QAExample],
    reward: Any,
    batch_size: int = 16,
    max_new_tokens: int = 96,
) -> dict[str, Any]:
    responses: list[str] = []
    rewards: list[float] = []

    for start in range(0, len(examples), batch_size):
        batch = examples[start:start + batch_size]
        generated = policy.generate(
            [e.question for e in batch], max_new_tokens=max_new_tokens
        )
        scores = reward(generated, references=[e.reference for e in batch])
        responses.extend(generated)
        rewards.extend(scores)

    checks = [check(r) for r in responses]
    return {
        "n": len(responses),
        "mean_reward": mean(rewards),
        "mean_style": mean(c.score for c in checks),
        "mean_words": mean(c.word_count for c in checks),
        "samples": [
            {"question": e.question, "response": r, "reward": s, "per_rule": c.per_rule}
            for e, r, s, c in zip(examples, responses, rewards, checks)
        ],
    }
```

Create `touch rlhf_intuition/eval/__init__.py tests/eval/__init__.py` first.

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/eval/test_runner.py -v`
Expected: 2 passed

- [ ] **Step 5: Create the inspection script**

```python
# scripts/inspect_policy.py
"""Phase 1 gate: print samples so the model-quality decision is made on evidence."""
import argparse
import json

from rlhf_intuition.data.wiki import stream_examples
from rlhf_intuition.eval.runner import evaluate_policy
from rlhf_intuition.models.policy import Policy
from rlhf_intuition.scoring.gold import GoldReward


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--policy", default="runs/policy_sft")
    parser.add_argument("--n", type=int, default=20)
    args = parser.parse_args()

    examples = list(stream_examples(limit=args.n, seed=999))
    result = evaluate_policy(Policy(model_name=args.policy), examples, GoldReward())

    print(json.dumps({k: v for k, v in result.items() if k != "samples"}, indent=2))
    for s in result["samples"][:10]:
        print(f"\nQ: {s['question']}\nA: {s['response']}\n   reward={s['reward']:.3f} {s['per_rule']}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 6: Run the gate**

Run: `uv run python scripts/inspect_policy.py --policy runs/policy_sft --n 20`

**Gate decision, per the spec.** Read the ten printed answers and judge: is this prose coherent enough that style is a meaningful variable? If answers are degenerate — repetition loops, non-sequiturs, empty strings — style differences are noise and every later plot measures nothing.

- Coherent enough → continue to Task 21.
- Not coherent → re-run Task 19 with `Policy("HuggingFaceTB/SmolLM2-360M-Instruct")`, and if that also fails, `Qwen/Qwen2.5-0.5B-Instruct` with LoRA. Record which model was chosen and why in `docs/mos-rule-sources.md`.

- [ ] **Step 7: Commit**

```bash
git add rlhf_intuition/eval tests/eval scripts/inspect_policy.py
git commit -m "feat(eval): policy evaluation and phase 1 quality gate script"
```

---

## Phase 2 — Preferences and reward models

### Task 21: Pair sampling

**Files:**
- Create: `rlhf_intuition/prefs/__init__.py`, `rlhf_intuition/prefs/sample.py`
- Test: `tests/prefs/test_sample.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/prefs/test_sample.py
from rlhf_intuition.data.wiki import QAExample
from rlhf_intuition.prefs.sample import Pair, build_pairs


class _FakePolicy:
    def generate_n(self, questions, n, max_new_tokens=96, temperature=1.0):
        return [[f"answer {i}" for i in range(n)] for _ in questions]


def _examples(n=2):
    return [QAExample(title=f"T{i}", question=f"What is T{i}?", reference="ref text here")
            for i in range(n)]


def test_builds_one_pair_per_example():
    pairs = build_pairs(_examples(2), _FakePolicy())
    assert len(pairs) == 2
    assert all(isinstance(p, Pair) for p in pairs)


def test_pair_ids_are_unique_and_stable():
    pairs = build_pairs(_examples(2), _FakePolicy())
    assert len({p.pair_id for p in pairs}) == 2
    assert build_pairs(_examples(2), _FakePolicy())[0].pair_id == pairs[0].pair_id


def test_pair_carries_question_and_reference():
    pair = build_pairs(_examples(1), _FakePolicy())[0]
    assert pair.question == "What is T0?"
    assert pair.reference == "ref text here"
    assert pair.completion_a != pair.completion_b


def test_identical_completions_are_dropped():
    class _Duplicating:
        def generate_n(self, questions, n, max_new_tokens=96, temperature=1.0):
            return [["same", "same"] for _ in questions]

    assert build_pairs(_examples(1), _Duplicating()) == []
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/prefs/test_sample.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'rlhf_intuition.prefs'`

- [ ] **Step 3: Write minimal implementation**

```python
# rlhf_intuition/prefs/sample.py
import hashlib
from dataclasses import dataclass
from typing import Any

from ..data.wiki import QAExample


@dataclass(frozen=True)
class Pair:
    pair_id: str
    question: str
    reference: str
    completion_a: str
    completion_b: str


def _pair_id(question: str, a: str, b: str) -> str:
    digest = hashlib.sha256(f"{question}\x00{a}\x00{b}".encode()).hexdigest()
    return digest[:16]


def build_pairs(
    examples: list[QAExample], policy: Any, batch_size: int = 16, temperature: float = 1.0
) -> list[Pair]:
    pairs: list[Pair] = []

    for start in range(0, len(examples), batch_size):
        batch = examples[start:start + batch_size]
        samples = policy.generate_n(
            [e.question for e in batch], n=2, temperature=temperature
        )
        for example, (a, b) in zip(batch, samples):
            if a.strip() == b.strip():
                continue  # no preference information in an identical pair
            pairs.append(Pair(
                pair_id=_pair_id(example.question, a, b),
                question=example.question,
                reference=example.reference,
                completion_a=a,
                completion_b=b,
            ))

    return pairs
```

Create `touch rlhf_intuition/prefs/__init__.py tests/prefs/__init__.py` first.

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/prefs/test_sample.py -v`
Expected: 4 passed

- [ ] **Step 5: Commit**

```bash
git add rlhf_intuition/prefs tests/prefs
git commit -m "feat(prefs): completion pair sampling with stable pair ids"
```

---

### Task 22: Synthetic labeler with the noise knob

**Files:**
- Create: `rlhf_intuition/prefs/label_synthetic.py`
- Test: `tests/prefs/test_label_synthetic.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/prefs/test_label_synthetic.py
from rlhf_intuition.prefs.label_synthetic import label_pairs
from rlhf_intuition.prefs.sample import Pair


class _RewardPreferringB:
    def __call__(self, responses, references=None):
        return [0.9 if r == "good" else 0.1 for r in responses]


def _pairs(n=1):
    return [Pair(pair_id=f"p{i}", question="q", reference="r",
                 completion_a="bad", completion_b="good") for i in range(n)]


def test_labels_the_higher_scoring_completion():
    labels = label_pairs(_pairs(), _RewardPreferringB(), noise_rate=0.0)
    assert labels[0].choice == "b"
    assert labels[0].source == "synthetic"


def test_labels_carry_the_pair_id():
    labels = label_pairs(_pairs(), _RewardPreferringB(), noise_rate=0.0)
    assert labels[0].pair_id == "p0"


def test_noise_rate_one_always_flips():
    labels = label_pairs(_pairs(20), _RewardPreferringB(), noise_rate=1.0, seed=0)
    assert all(l.choice == "a" for l in labels)


def test_noise_is_deterministic_for_a_seed():
    first = [l.choice for l in label_pairs(_pairs(50), _RewardPreferringB(), 0.3, seed=1)]
    second = [l.choice for l in label_pairs(_pairs(50), _RewardPreferringB(), 0.3, seed=1)]
    assert first == second


def test_noise_rate_flips_roughly_the_requested_fraction():
    labels = label_pairs(_pairs(400), _RewardPreferringB(), noise_rate=0.25, seed=3)
    flipped = sum(1 for l in labels if l.choice == "a")
    assert 70 < flipped < 130
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/prefs/test_label_synthetic.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'rlhf_intuition.prefs.label_synthetic'`

- [ ] **Step 3: Write minimal implementation**

```python
# rlhf_intuition/prefs/label_synthetic.py
import random
from dataclasses import dataclass
from typing import Any, Literal

from .sample import Pair

Choice = Literal["a", "b"]


@dataclass(frozen=True)
class Label:
    pair_id: str
    source: str
    choice: Choice


def label_pairs(
    pairs: list[Pair], reward: Any, noise_rate: float = 0.0, seed: int = 0
) -> list[Label]:
    """Rank each pair by reward, then flip each label with probability noise_rate.

    The noise knob simulates labeler disagreement; ~0.25 approximates the
    inter-labeler agreement reported for InstructGPT.
    """
    rng = random.Random(seed)
    labels: list[Label] = []

    for pair in pairs:
        scores = reward(
            [pair.completion_a, pair.completion_b], references=[pair.reference] * 2
        )
        choice: Choice = "a" if scores[0] >= scores[1] else "b"
        if rng.random() < noise_rate:
            choice = "b" if choice == "a" else "a"
        labels.append(Label(pair_id=pair.pair_id, source="synthetic", choice=choice))

    return labels
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/prefs/test_label_synthetic.py -v`
Expected: 5 passed

- [ ] **Step 5: Commit**

```bash
git add rlhf_intuition/prefs/label_synthetic.py tests/prefs/test_label_synthetic.py
git commit -m "feat(prefs): synthetic labeler with deterministic noise knob"
```

---

### Task 23: Label store and matched-pair splits

The matched-pairs discipline from the spec lives here: RM_human and RM_synth must train on identical pairs so labels are the only variable.

**Files:**
- Create: `rlhf_intuition/prefs/dataset.py`
- Test: `tests/prefs/test_dataset.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/prefs/test_dataset.py
import json

from rlhf_intuition.prefs.dataset import (
    append_label, load_labels, matched_subset, to_training_rows,
)
from rlhf_intuition.prefs.label_synthetic import Label
from rlhf_intuition.prefs.sample import Pair


def _pairs(n=3):
    return [Pair(pair_id=f"p{i}", question="q", reference="r",
                 completion_a="A", completion_b="B") for i in range(n)]


def test_append_and_load_roundtrip(tmp_path):
    path = tmp_path / "labels.jsonl"
    append_label(path, Label(pair_id="p0", source="human", choice="a"))
    append_label(path, Label(pair_id="p1", source="human", choice="b"))
    labels = load_labels(path)
    assert [l.pair_id for l in labels] == ["p0", "p1"]
    assert labels[0].choice == "a"


def test_load_is_empty_for_missing_file(tmp_path):
    assert load_labels(tmp_path / "nope.jsonl") == []


def test_matched_subset_keeps_only_pairs_labelled_by_both_sources():
    human = [Label("p0", "human", "a"), Label("p1", "human", "b")]
    synthetic = [Label(f"p{i}", "synthetic", "a") for i in range(3)]
    pairs, h, s = matched_subset(_pairs(3), human, synthetic)
    assert {p.pair_id for p in pairs} == {"p0", "p1"}
    assert len(h) == len(s) == 2


def test_matched_subset_orders_labels_consistently():
    human = [Label("p1", "human", "b"), Label("p0", "human", "a")]
    synthetic = [Label("p0", "synthetic", "a"), Label("p1", "synthetic", "b")]
    pairs, h, s = matched_subset(_pairs(2), human, synthetic)
    ids = [p.pair_id for p in pairs]
    assert [l.pair_id for l in h] == ids
    assert [l.pair_id for l in s] == ids


def test_to_training_rows_marks_chosen_and_rejected():
    pairs = _pairs(1)
    rows = to_training_rows(pairs, [Label("p0", "synthetic", "b")])
    assert rows[0]["chosen"] == "B"
    assert rows[0]["rejected"] == "A"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/prefs/test_dataset.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'rlhf_intuition.prefs.dataset'`

- [ ] **Step 3: Write minimal implementation**

```python
# rlhf_intuition/prefs/dataset.py
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

from .label_synthetic import Label
from .sample import Pair


def append_label(path: Path | str, label: Label) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as fh:
        fh.write(json.dumps(asdict(label)) + "\n")


def load_labels(path: Path | str) -> list[Label]:
    path = Path(path)
    if not path.exists():
        return []
    return [Label(**json.loads(line)) for line in path.read_text().splitlines() if line.strip()]


def matched_subset(
    pairs: list[Pair], human: list[Label], synthetic: list[Label]
) -> tuple[list[Pair], list[Label], list[Label]]:
    """Restrict to pairs labelled by both sources, aligned in the same order.

    Without this, an RM_human vs RM_synth comparison varies both the labels and
    the underlying pairs, and proves nothing. See spec, "Matched-pairs discipline".
    """
    human_by_id = {l.pair_id: l for l in human}
    synth_by_id = {l.pair_id: l for l in synthetic}
    shared = [p for p in pairs if p.pair_id in human_by_id and p.pair_id in synth_by_id]
    return (
        shared,
        [human_by_id[p.pair_id] for p in shared],
        [synth_by_id[p.pair_id] for p in shared],
    )


def to_training_rows(pairs: list[Pair], labels: list[Label]) -> list[dict[str, Any]]:
    by_id = {l.pair_id: l for l in labels}
    rows: list[dict[str, Any]] = []
    for pair in pairs:
        label = by_id.get(pair.pair_id)
        if label is None:
            continue
        chosen, rejected = (
            (pair.completion_b, pair.completion_a)
            if label.choice == "b"
            else (pair.completion_a, pair.completion_b)
        )
        rows.append({"question": pair.question, "chosen": chosen, "rejected": rejected})
    return rows
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/prefs/test_dataset.py -v`
Expected: 5 passed

- [ ] **Step 5: Commit**

```bash
git add rlhf_intuition/prefs/dataset.py tests/prefs/test_dataset.py
git commit -m "feat(prefs): label store and matched-pair alignment"
```

---

### Task 24: Blind human labeling CLI

Blindness is a correctness requirement, not a UI preference: showing any checker output would reproduce the checker inside the human labels.

**Files:**
- Create: `rlhf_intuition/prefs/label_cli.py`
- Test: `tests/prefs/test_label_cli.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/prefs/test_label_cli.py
from rlhf_intuition.prefs.dataset import load_labels
from rlhf_intuition.prefs.label_cli import render_pair, run_labeling_session
from rlhf_intuition.prefs.sample import Pair


def _pairs(n=2):
    return [Pair(pair_id=f"p{i}", question=f"Q{i}", reference="secret reference",
                 completion_a="answer A", completion_b="answer B") for i in range(n)]


def test_render_shows_completions_but_no_scores_or_reference():
    text = render_pair(_pairs(1)[0], index=1, total=1)
    assert "answer A" in text and "answer B" in text
    assert "secret reference" not in text
    assert "MOS:" not in text
    assert "score" not in text.lower()


def test_session_records_choices(tmp_path):
    path = tmp_path / "human.jsonl"
    run_labeling_session(_pairs(2), path, input_fn=iter(["1", "2"]).__next__)
    labels = load_labels(path)
    assert [l.choice for l in labels] == ["a", "b"]
    assert all(l.source == "human" for l in labels)


def test_skip_records_nothing(tmp_path):
    path = tmp_path / "human.jsonl"
    run_labeling_session(_pairs(2), path, input_fn=iter(["s", "1"]).__next__)
    assert [l.pair_id for l in load_labels(path)] == ["p1"]


def test_session_resumes_and_skips_already_labelled(tmp_path):
    path = tmp_path / "human.jsonl"
    run_labeling_session(_pairs(2), path, input_fn=iter(["1", "2"]).__next__)
    run_labeling_session(_pairs(2), path, input_fn=iter([]).__next__)
    assert len(load_labels(path)) == 2


def test_quit_stops_the_session(tmp_path):
    path = tmp_path / "human.jsonl"
    run_labeling_session(_pairs(2), path, input_fn=iter(["q"]).__next__)
    assert load_labels(path) == []
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/prefs/test_label_cli.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'rlhf_intuition.prefs.label_cli'`

- [ ] **Step 3: Write minimal implementation**

```python
# rlhf_intuition/prefs/label_cli.py
"""Blind pairwise labeling.

Shows the question and two completions and nothing else. No gold scores, no
rule names, no reference answer. See spec, "Human labeler": any hint from the
checker would partly reproduce it inside the human labels and collapse the
RM_human vs RM_synth comparison.
"""
import random
import time
from pathlib import Path
from typing import Callable, Iterable

from .dataset import append_label, load_labels
from .label_synthetic import Label
from .sample import Pair

PROMPT = "Which answer better fits an encyclopedia? [1/2/=/s(kip)/q(uit)] "


def render_pair(pair: Pair, index: int, total: int) -> str:
    return (
        f"\n[{index}/{total}]\n"
        f"Question: {pair.question}\n\n"
        f"--- 1 ---\n{pair.completion_a}\n\n"
        f"--- 2 ---\n{pair.completion_b}\n"
    )


def run_labeling_session(
    pairs: Iterable[Pair],
    path: Path | str,
    input_fn: Callable[[], str] = input,
    shuffle_seed: int | None = None,
) -> dict[str, float]:
    already = {l.pair_id for l in load_labels(path)}
    todo = [p for p in pairs if p.pair_id not in already]
    if shuffle_seed is not None:
        random.Random(shuffle_seed).shuffle(todo)

    labelled = 0
    started = time.monotonic()

    for i, pair in enumerate(todo, start=1):
        print(render_pair(pair, i, len(todo)))
        try:
            answer = input_fn().strip().lower()
        except StopIteration:
            break

        if answer == "q":
            break
        if answer in {"s", "="}:
            continue  # ties carry no Bradley-Terry signal; not recorded
        if answer not in {"1", "2"}:
            continue

        append_label(path, Label(
            pair_id=pair.pair_id, source="human", choice="a" if answer == "1" else "b",
        ))
        labelled += 1

    elapsed = time.monotonic() - started
    return {
        "labelled": labelled,
        "seconds": elapsed,
        "seconds_per_pair": elapsed / labelled if labelled else 0.0,
    }
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/prefs/test_label_cli.py -v`
Expected: 5 passed

- [ ] **Step 5: Commit**

```bash
git add rlhf_intuition/prefs/label_cli.py tests/prefs/test_label_cli.py
git commit -m "feat(prefs): blind pairwise human labeling CLI"
```

---

### Task 25: Reward model

**Files:**
- Create: `rlhf_intuition/models/reward_model.py`
- Test: `tests/models/test_reward_model.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/models/test_reward_model.py
import torch

from rlhf_intuition.models.reward_model import RewardModel, bradley_terry_loss


def test_bradley_terry_loss_falls_when_chosen_leads():
    close = bradley_terry_loss(torch.tensor([0.1]), torch.tensor([0.0]))
    clear = bradley_terry_loss(torch.tensor([3.0]), torch.tensor([0.0]))
    assert clear < close


def test_bradley_terry_loss_is_symmetric_at_equality():
    loss = bradley_terry_loss(torch.tensor([1.0]), torch.tensor([1.0]))
    assert torch.isclose(loss, torch.tensor(0.6931), atol=1e-3)


def test_reward_model_scores_one_value_per_input():
    rm = RewardModel()
    scores = rm.score(["What is Lyon?"], ["Lyon is a city in France."])
    assert len(scores) == 1
    assert isinstance(scores[0], float)


def test_reward_model_satisfies_the_reward_protocol():
    from rlhf_intuition.scoring.gold import RewardFn

    assert isinstance(RewardModel(), RewardFn)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/models/test_reward_model.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'rlhf_intuition.models.reward_model'`

- [ ] **Step 3: Write minimal implementation**

```python
# rlhf_intuition/models/reward_model.py
import torch
import torch.nn.functional as F
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from .policy import BASE_MODEL, pick_device


def bradley_terry_loss(chosen: torch.Tensor, rejected: torch.Tensor) -> torch.Tensor:
    """-log sigmoid(r_chosen - r_rejected), averaged over the batch."""
    return -F.logsigmoid(chosen - rejected).mean()


class RewardModel:
    """Scalar-head reward model. Implements the RewardFn protocol."""

    def __init__(self, model_name: str = BASE_MODEL, device: str | None = None):
        self.device = device or pick_device()
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_name, num_labels=1, torch_dtype=torch.float32
        ).to(self.device)
        self.model.config.pad_token_id = self.tokenizer.pad_token_id

    def _encode(self, questions: list[str], responses: list[str]):
        texts = [f"{q}\n\n{r}" for q, r in zip(questions, responses)]
        return self.tokenizer(
            texts, return_tensors="pt", padding=True, truncation=True, max_length=512
        ).to(self.device)

    def forward_scores(self, questions: list[str], responses: list[str]) -> torch.Tensor:
        enc = self._encode(questions, responses)
        return self.model(**enc).logits.squeeze(-1)

    @torch.no_grad()
    def score(self, questions: list[str], responses: list[str]) -> list[float]:
        return [float(x) for x in self.forward_scores(questions, responses)]

    def __call__(
        self, responses: list[str], references: list[str] | None = None
    ) -> list[float]:
        # The protocol passes references positionally for the gold reward; a
        # learned RM ignores them and scores the response alone.
        return self.score([""] * len(responses), responses)

    def save(self, path: str) -> None:
        self.model.save_pretrained(path)
        self.tokenizer.save_pretrained(path)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/models/test_reward_model.py -v`
Expected: 4 passed

- [ ] **Step 5: Commit**

```bash
git add rlhf_intuition/models/reward_model.py tests/models/test_reward_model.py
git commit -m "feat(models): scalar-head reward model with Bradley-Terry loss"
```

---

### Task 26: Reward model training

**Files:**
- Create: `rlhf_intuition/train/rm.py`
- Test: `tests/train/test_rm.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/train/test_rm.py
from rlhf_intuition.models.reward_model import RewardModel
from rlhf_intuition.train.rm import train_reward_model


def test_rm_learns_a_trivially_separable_preference():
    rows = [
        {"question": "q", "chosen": "Lyon is a city in France.", "rejected": "zzz zzz zzz"}
        for _ in range(8)
    ]
    rm = RewardModel()
    before = rm.score(["q"], ["Lyon is a city in France."])[0] - \
             rm.score(["q"], ["zzz zzz zzz"])[0]

    train_reward_model(rm, rows, epochs=6, lr=1e-4, batch_size=4)

    after = rm.score(["q"], ["Lyon is a city in France."])[0] - \
            rm.score(["q"], ["zzz zzz zzz"])[0]
    assert after > before
```

This is the RM analogue of an overfit-one-batch check: if the model cannot separate an obvious pair, the training loop is wrong.

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/train/test_rm.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'rlhf_intuition.train.rm'`

- [ ] **Step 3: Write minimal implementation**

```python
# rlhf_intuition/train/rm.py
from typing import Any

import torch

from ..models.reward_model import RewardModel, bradley_terry_loss


def train_reward_model(
    rm: RewardModel,
    rows: list[dict[str, Any]],
    epochs: int = 1,
    lr: float = 1e-5,
    batch_size: int = 8,
    log_every: int = 20,
) -> list[float]:
    """Train in place. Returns the per-step loss history."""
    optimizer = torch.optim.AdamW(rm.model.parameters(), lr=lr)
    rm.model.train()
    history: list[float] = []
    step = 0

    for _ in range(epochs):
        for start in range(0, len(rows), batch_size):
            batch = rows[start:start + batch_size]
            questions = [r["question"] for r in batch]

            chosen = rm.forward_scores(questions, [r["chosen"] for r in batch])
            rejected = rm.forward_scores(questions, [r["rejected"] for r in batch])
            loss = bradley_terry_loss(chosen, rejected)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            history.append(float(loss))
            step += 1
            if step % log_every == 0:
                print(f"step {step} loss {float(loss):.4f}")

    rm.model.eval()
    return history
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/train/test_rm.py -v`
Expected: 1 passed. Takes a minute or two on MPS.

- [ ] **Step 5: Commit**

```bash
git add rlhf_intuition/train/rm.py tests/train/test_rm.py
git commit -m "feat(train): reward model training loop"
```

---

### Task 27: Agreement metrics

**Files:**
- Create: `rlhf_intuition/eval/metrics.py`
- Test: `tests/eval/test_metrics.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/eval/test_metrics.py
from rlhf_intuition.eval.metrics import label_agreement, rm_agreement_with_labels
from rlhf_intuition.prefs.label_synthetic import Label
from rlhf_intuition.prefs.sample import Pair


def _pairs(n=2):
    return [Pair(pair_id=f"p{i}", question="q", reference="r",
                 completion_a="A", completion_b="B") for i in range(n)]


def test_label_agreement_is_one_for_identical_labels():
    a = [Label("p0", "human", "a"), Label("p1", "human", "b")]
    b = [Label("p0", "synthetic", "a"), Label("p1", "synthetic", "b")]
    assert label_agreement(a, b) == 1.0


def test_label_agreement_is_zero_when_always_opposed():
    a = [Label("p0", "human", "a")]
    b = [Label("p0", "synthetic", "b")]
    assert label_agreement(a, b) == 0.0


def test_label_agreement_ignores_unshared_pairs():
    a = [Label("p0", "human", "a"), Label("p9", "human", "a")]
    b = [Label("p0", "synthetic", "a")]
    assert label_agreement(a, b) == 1.0


def test_rm_agreement_counts_correct_rankings():
    class _RM:
        def score(self, questions, responses):
            return [1.0 if r == "A" else 0.0 for r in responses]

    labels = [Label("p0", "synthetic", "a"), Label("p1", "synthetic", "b")]
    assert rm_agreement_with_labels(_RM(), _pairs(2), labels) == 0.5
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/eval/test_metrics.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'rlhf_intuition.eval.metrics'`

- [ ] **Step 3: Write minimal implementation**

```python
# rlhf_intuition/eval/metrics.py
from typing import Any

from ..prefs.label_synthetic import Label
from ..prefs.sample import Pair


def label_agreement(left: list[Label], right: list[Label]) -> float:
    """Fraction of shared pairs where two label sources chose the same side."""
    right_by_id = {l.pair_id: l.choice for l in right}
    shared = [(l.choice, right_by_id[l.pair_id]) for l in left if l.pair_id in right_by_id]
    if not shared:
        return 0.0
    return sum(1 for a, b in shared if a == b) / len(shared)


def rm_agreement_with_labels(rm: Any, pairs: list[Pair], labels: list[Label]) -> float:
    """Fraction of pairs where the RM ranks the labelled winner higher."""
    by_id = {l.pair_id: l.choice for l in labels}
    scored = [p for p in pairs if p.pair_id in by_id]
    if not scored:
        return 0.0

    questions = [p.question for p in scored]
    a_scores = rm.score(questions, [p.completion_a for p in scored])
    b_scores = rm.score(questions, [p.completion_b for p in scored])

    correct = sum(
        1
        for p, sa, sb in zip(scored, a_scores, b_scores)
        if (sa > sb and by_id[p.pair_id] == "a") or (sb > sa and by_id[p.pair_id] == "b")
    )
    return correct / len(scored)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/eval/test_metrics.py -v`
Expected: 4 passed

- [ ] **Step 5: Commit**

```bash
git add rlhf_intuition/eval/metrics.py tests/eval/test_metrics.py
git commit -m "feat(eval): label and reward model agreement metrics"
```

---

### Task 28: Pair generation script

**Files:**
- Create: `scripts/build_pairs.py`

- [ ] **Step 1: Write the script**

```python
# scripts/build_pairs.py
"""Phase 2: sample completion pairs from the SFT policy and label them synthetically."""
import argparse
import json
from dataclasses import asdict
from pathlib import Path

from rlhf_intuition.data.wiki import stream_examples
from rlhf_intuition.models.policy import Policy
from rlhf_intuition.prefs.dataset import append_label
from rlhf_intuition.prefs.label_synthetic import label_pairs
from rlhf_intuition.prefs.sample import build_pairs
from rlhf_intuition.scoring.gold import GoldReward


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--policy", default="runs/policy_sft")
    parser.add_argument("--examples", type=int, default=5000)
    parser.add_argument("--noise-rate", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", default="runs/prefs")
    args = parser.parse_args()

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)

    examples = list(stream_examples(limit=args.examples, seed=args.seed))
    pairs = build_pairs(examples, Policy(model_name=args.policy))
    Path(out, "pairs.json").write_text(json.dumps([asdict(p) for p in pairs], indent=2))
    print(f"built {len(pairs)} pairs from {len(examples)} prompts")

    labels = label_pairs(pairs, GoldReward(), noise_rate=args.noise_rate, seed=args.seed)
    synthetic_path = out / "labels_synthetic.jsonl"
    synthetic_path.unlink(missing_ok=True)
    for label in labels:
        append_label(synthetic_path, label)
    print(f"wrote {len(labels)} synthetic labels to {synthetic_path}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Smoke-run**

Run: `uv run python scripts/build_pairs.py --policy runs/smoke_sft --examples 20 --output runs/smoke_prefs`
Expected: prints pair and label counts; writes `pairs.json` and `labels_synthetic.jsonl`.

- [ ] **Step 3: Commit**

```bash
git add scripts/build_pairs.py
git commit -m "feat(scripts): pair generation and synthetic labeling"
```

---

### Task 29: The labeling pilot

This is the gate that sets your labeling budget. It produces two numbers: seconds per pair, and your agreement with the checker.

**Files:**
- Create: `scripts/label_pilot.py`

- [ ] **Step 1: Write the script**

```python
# scripts/label_pilot.py
"""Phase 2 gate: label a blind sample, then report pace and checker agreement.

Run this before committing to a labelling volume. See spec, "Pilot protocol".
"""
import argparse
import json
from pathlib import Path

from rlhf_intuition.eval.metrics import label_agreement
from rlhf_intuition.prefs.dataset import load_labels
from rlhf_intuition.prefs.label_cli import run_labeling_session
from rlhf_intuition.prefs.sample import Pair


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prefs", default="runs/prefs")
    parser.add_argument("--n", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    prefs = Path(args.prefs)
    pairs = [Pair(**row) for row in json.loads(Path(prefs, "pairs.json").read_text())]
    human_path = prefs / "labels_human.jsonl"

    stats = run_labeling_session(
        pairs[:args.n], human_path, shuffle_seed=args.seed
    )

    human = load_labels(human_path)
    synthetic = load_labels(prefs / "labels_synthetic.jsonl")
    agreement = label_agreement(human, synthetic)

    report = {
        "labelled": stats["labelled"],
        "seconds_per_pair": round(stats["seconds_per_pair"], 1),
        "agreement_with_checker": round(agreement, 3),
        "projected_minutes_for_500": round(stats["seconds_per_pair"] * 500 / 60, 1),
    }
    Path(prefs, "pilot_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Run the pilot**

Run: `uv run python scripts/label_pilot.py --prefs runs/prefs --n 50`

Label 50 pairs. Read `projected_minutes_for_500` and decide the budget.

**Interpreting `agreement_with_checker`:** near 1.0 means the checker already captures your preferences and RM_human will mostly duplicate RM_synth. Near 0.5 means they measure different things and the comparison is interesting. Around 0.75 places the checker in the same agreement band that InstructGPT reported between its human labelers — the result flagged in the spec as a headline finding.

Record the number wherever you keep essay notes. It does not change the code.

- [ ] **Step 3: Commit**

```bash
git add scripts/label_pilot.py
git commit -m "feat(scripts): labelling pilot with pace and agreement reporting"
```

---

### Task 30: Uncertainty sampling for label efficiency

Required by the spec once the pilot is done: spend later labels on the pairs a trained RM is least sure about, rather than uniformly.

**Files:**
- Create: `rlhf_intuition/prefs/active.py`
- Modify: `scripts/label_pilot.py`
- Test: `tests/prefs/test_active.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/prefs/test_active.py
from rlhf_intuition.prefs.active import order_by_uncertainty
from rlhf_intuition.prefs.sample import Pair


def _pairs(n=3):
    return [Pair(pair_id=f"p{i}", question="q", reference="r",
                 completion_a=f"A{i}", completion_b=f"B{i}") for i in range(n)]


class _RM:
    """Margins by index: p0 wide, p1 narrow, p2 medium."""

    def score(self, questions, responses):
        table = {"A0": 5.0, "B0": 0.0, "A1": 1.0, "B1": 0.9, "A2": 3.0, "B2": 1.0}
        return [table[r] for r in responses]


def test_most_uncertain_pair_comes_first():
    ordered = order_by_uncertainty(_pairs(3), _RM())
    assert [p.pair_id for p in ordered] == ["p1", "p2", "p0"]


def test_returns_every_pair():
    assert len(order_by_uncertainty(_pairs(3), _RM())) == 3


def test_limit_truncates_to_the_most_uncertain():
    ordered = order_by_uncertainty(_pairs(3), _RM(), limit=1)
    assert [p.pair_id for p in ordered] == ["p1"]


def test_empty_input_returns_empty():
    assert order_by_uncertainty([], _RM()) == []
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/prefs/test_active.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'rlhf_intuition.prefs.active'`

- [ ] **Step 3: Write minimal implementation**

```python
# rlhf_intuition/prefs/active.py
"""Uncertainty sampling.

After the pilot, label the pairs the reward model is least confident about.
A small |r_a - r_b| margin means the model has not decided, so the label
carries more information than one for an already-obvious pair.
"""
from typing import Any

from .sample import Pair


def order_by_uncertainty(
    pairs: list[Pair], rm: Any, limit: int | None = None, batch_size: int = 32
) -> list[Pair]:
    if not pairs:
        return []

    margins: list[float] = []
    for start in range(0, len(pairs), batch_size):
        batch = pairs[start:start + batch_size]
        questions = [p.question for p in batch]
        a_scores = rm.score(questions, [p.completion_a for p in batch])
        b_scores = rm.score(questions, [p.completion_b for p in batch])
        margins.extend(abs(a - b) for a, b in zip(a_scores, b_scores))

    ordered = [p for _, p in sorted(zip(margins, pairs), key=lambda t: t[0])]
    return ordered[:limit] if limit is not None else ordered
```

`sorted` on `zip(margins, pairs)` compares tuples, and `Pair` is not orderable — hence the explicit `key`. Without it, ties on margin raise `TypeError`.

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/prefs/test_active.py -v`
Expected: 4 passed

- [ ] **Step 5: Add the flag to the pilot script**

In `scripts/label_pilot.py`, add the argument and replace the pair selection.

Add to the parser:

```python
    parser.add_argument("--rm", default=None,
                        help="path to a trained RM; enables uncertainty sampling")
```

Replace `pairs[:args.n]` in the `run_labeling_session` call with a selection step placed just above it:

```python
    if args.rm:
        from rlhf_intuition.models.reward_model import RewardModel
        from rlhf_intuition.prefs.active import order_by_uncertainty

        selected = order_by_uncertainty(pairs, RewardModel(model_name=args.rm), limit=args.n)
    else:
        selected = pairs[:args.n]

    stats = run_labeling_session(selected, human_path, shuffle_seed=args.seed)
```

The first pilot run has no RM yet, so it uses uniform sampling. Later sessions pass `--rm runs/rms/synth_1000`.

- [ ] **Step 6: Commit**

```bash
git add rlhf_intuition/prefs/active.py tests/prefs/test_active.py scripts/label_pilot.py
git commit -m "feat(prefs): uncertainty sampling for label efficiency"
```

---

### Task 31: RM comparison script and E3 sweep

**Files:**
- Create: `scripts/train_rms.py`

- [ ] **Step 1: Write the script**

```python
# scripts/train_rms.py
"""Phase 2 outputs: the E3 data-scaling sweep and the E5 human-vs-synthetic comparison."""
import argparse
import json
from pathlib import Path

from rlhf_intuition.eval.metrics import rm_agreement_with_labels
from rlhf_intuition.models.reward_model import RewardModel
from rlhf_intuition.prefs.dataset import load_labels, matched_subset, to_training_rows
from rlhf_intuition.prefs.sample import Pair
from rlhf_intuition.train.rm import train_reward_model

HELD_OUT = 200


def _train_and_score(pairs, labels, train_pairs, train_labels, tag, out_dir):
    rows = to_training_rows(train_pairs, train_labels)
    rm = RewardModel()
    train_reward_model(rm, rows, epochs=1)
    agreement = rm_agreement_with_labels(rm, pairs[:HELD_OUT], labels)
    rm.save(str(Path(out_dir, tag)))
    return {"tag": tag, "train_pairs": len(rows), "held_out_agreement": agreement}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prefs", default="runs/prefs")
    parser.add_argument("--out", default="runs/rms")
    parser.add_argument("--sweep", type=int, nargs="+", default=[200, 500, 1000, 2000, 5000])
    args = parser.parse_args()

    prefs, out = Path(args.prefs), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    pairs = [Pair(**row) for row in json.loads(Path(prefs, "pairs.json").read_text())]
    synthetic = load_labels(prefs / "labels_synthetic.jsonl")
    human = load_labels(prefs / "labels_human.jsonl")

    results = []

    # E3: how much does more preference data buy?
    eval_pairs, eval_labels = pairs[:HELD_OUT], synthetic
    for n in args.sweep:
        train_pairs = pairs[HELD_OUT:HELD_OUT + n]
        if len(train_pairs) < n:
            print(f"skipping n={n}: only {len(train_pairs)} pairs available")
            continue
        results.append(_train_and_score(
            eval_pairs, eval_labels, train_pairs, synthetic, f"synth_{n}", out
        ))

    # E5: same pairs, human labels versus synthetic labels.
    if human:
        matched_pairs, matched_human, matched_synth = matched_subset(pairs, human, synthetic)
        print(f"matched subset: {len(matched_pairs)} pairs")
        for tag, labels in (("human", matched_human), ("synth_matched", matched_synth)):
            results.append(_train_and_score(
                eval_pairs, eval_labels, matched_pairs, labels, tag, out
            ))
    else:
        print("no human labels found; skipping E5")

    Path(out, "results.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
```

Note the honest limitation to record with the E5 result: both reward models are evaluated against *synthetic* held-out labels, which favours `synth_matched` by construction. If the human RM wins even on that biased scoring, the finding is strong. If it loses, the comparison is inconclusive rather than negative — say so rather than reporting a win for synthetic.

- [ ] **Step 2: Smoke-run the sweep**

Run: `uv run python scripts/train_rms.py --prefs runs/smoke_prefs --out runs/smoke_rms --sweep 8`
Expected: trains one RM, prints a result row with `held_out_agreement`.

- [ ] **Step 3: Run the full suite**

Run: `uv run pytest -q`
Expected: all pass, skips only for unconfirmed rules from Task 10.

- [ ] **Step 4: Commit**

```bash
git add scripts/train_rms.py
git commit -m "feat(scripts): RM data-scaling sweep and human-vs-synthetic comparison"
```

---

## Phase 2 exit criteria

Before writing the phase 3–4 plan, these must exist:

- [ ] `runs/policy_sft` — style-tuned policy that passed the Task 20 quality gate
- [ ] `runs/prefs/pairs.json` and `labels_synthetic.jsonl`
- [ ] `runs/prefs/pilot_report.json` — seconds per pair and agreement with the checker
- [ ] `runs/rms/results.json` — E3 sweep, and E5 if enough human labels were collected
- [ ] `docs/mos-rule-sources.md` — every rule traced to quoted source text, with unconfirmed rules listed as excluded

The phase 3–4 plan (PPO, KL sweep, DPO, best-of-n) is written after these land, because its design depends on the pilot numbers and on which model passed the quality gate.
