"""Wikipedia lead sections as question/reference pairs.

Lead paragraphs are MoS-compliant by construction and informative, so they
supply both the prompt and a reference answer with no human authoring.

Fetching goes through the MediaWiki API rather than the `wikimedia/wikipedia`
HuggingFace dataset. The dataset route was tried first and does not fit this
project's hardware: the English dump is roughly 20 GB against ~32 GB free, and
`shuffle(buffer_size=10_000)` has to pull enough shards to fill the buffer
before yielding a single example. A smoke run for three examples had not
produced output after two minutes. The API returns 20 article leads per
request, so a few thousand prompts cost a few hundred KB and a handful of
round trips.

Reproducibility: the API's random generator is not seedable, so fetched
examples are cached to JSONL at data/wiki_cache.jsonl, which is tracked in
git. The first fetch is non-deterministic; every run afterwards reads the
cache, and `seed` only controls ordering within it. The cache file IS the
dataset -- delete it and later results stop being comparable to earlier ones.
"""

import json
import random
import re
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterator

MIN_REFERENCE_WORDS = 8
API = "https://en.wikipedia.org/w/api.php"
USER_AGENT = "rlhf-intuition-research/0.1 (educational; https://github.com/philkre/rlhf-intuition)"
# Tracked in git, NOT under runs/. The API is not seedable, so this file is
# the dataset: losing it means later runs see different articles and stop
# being comparable. runs/ is gitignored, which would have made the one
# artifact that pins reproducibility the one artifact not version-controlled.
DEFAULT_CACHE = Path(__file__).resolve().parents[2] / "data" / "wiki_cache.jsonl"
_BATCH = 20  # API caps prop=extracts at 20 titles per request

_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")
# Leads often open with a parenthetical of pronunciations and native spellings.
_PARENTHETICAL = re.compile(r"\s*\([^)]*\)")


@dataclass(frozen=True)
class QAExample:
    title: str
    question: str
    reference: str


def make_question(title: str, is_person: bool = False) -> str:
    return f"Who was {title}?" if is_person else f"What is {title}?"


def to_example(title: str, article_text: str, is_person: bool = False) -> QAExample | None:
    """First sentence of the lead as a reference answer, or None if too short."""
    first = _SENTENCE_END.split(article_text.strip())[0].strip()
    if len(first.split()) < MIN_REFERENCE_WORDS:
        return None
    return QAExample(title=title, question=make_question(title, is_person), reference=first)


def _api_get(params: dict[str, str]) -> dict:
    url = f"{API}?{urllib.parse.urlencode({**params, 'format': 'json'})}"
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.load(response)


def fetch_examples(limit: int) -> list[QAExample]:
    """Fetch article leads from the MediaWiki API. Not seedable; cache the result."""
    out: list[QAExample] = []
    seen: set[str] = set()

    while len(out) < limit:
        payload = _api_get({
            "action": "query",
            "generator": "random",
            "grnnamespace": "0",
            "grnlimit": str(_BATCH),
            "prop": "extracts",
            "exintro": "1",
            "explaintext": "1",
            "redirects": "1",
        })
        pages = payload.get("query", {}).get("pages", {})
        if not pages:
            break
        for page in pages.values():
            title, extract = page.get("title"), page.get("extract")
            if not title or not extract or title in seen:
                continue
            seen.add(title)
            example = to_example(title=title, article_text=extract)
            if example is not None:
                out.append(example)

    return out[:limit]


def load_cache(path: Path | str = DEFAULT_CACHE) -> list[QAExample]:
    path = Path(path)
    if not path.exists():
        return []
    return [
        QAExample(**json.loads(line))
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def save_cache(examples: list[QAExample], path: Path | str = DEFAULT_CACHE) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "\n".join(json.dumps(asdict(e), ensure_ascii=False) for e in examples) + "\n",
        encoding="utf-8",
    )


def stream_examples(
    limit: int, seed: int = 0, cache_path: Path | str = DEFAULT_CACHE
) -> Iterator[QAExample]:
    """Yield `limit` examples, fetching and extending the cache only if short."""
    cached = load_cache(cache_path)
    if len(cached) < limit:
        fresh = fetch_examples(limit - len(cached))
        known = {e.title for e in cached}
        cached = cached + [e for e in fresh if e.title not in known]
        save_cache(cached, cache_path)

    ordered = list(cached)
    random.Random(seed).shuffle(ordered)
    yield from ordered[:limit]
