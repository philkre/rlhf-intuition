"""Wikipedia lead sections as question/reference pairs.

Lead paragraphs are MoS-compliant by construction and informative, so they
supply both the prompt and a reference answer with no human authoring.
"""

import re
from dataclasses import dataclass
from typing import Iterator

MIN_REFERENCE_WORDS = 2
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


@dataclass(frozen=True)
class QAExample:
    title: str
    question: str
    reference: str


def make_question(title: str, is_person: bool = False) -> str:
    return f"Who was {title}?" if is_person else f"What is {title}?"


def to_example(title: str, article_text: str, is_person: bool = False) -> "QAExample | None":
    first = _SENTENCE_END.split(article_text.strip())[0].strip()
    if len(first.split()) < MIN_REFERENCE_WORDS:
        return None
    return QAExample(title=title, question=make_question(title, is_person), reference=first)


def stream_examples(limit: int, seed: int = 0) -> Iterator[QAExample]:
    """Stream QA examples from the English Wikipedia dump.

    `datasets` is imported lazily so the pure-Python tests never load it.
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
