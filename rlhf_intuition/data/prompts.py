"""Deterministic train/val/test splits over QA examples."""

import random

from .wiki import QAExample

Split = tuple[list[QAExample], list[QAExample], list[QAExample]]


def split_examples(
    examples: list[QAExample], seed: int = 0, val_frac: float = 0.1, test_frac: float = 0.1
) -> Split:
    """Shuffle by seed and split. The input list is left untouched."""
    shuffled = list(examples)
    random.Random(seed).shuffle(shuffled)
    n = len(shuffled)
    n_val = int(n * val_frac)
    n_test = int(n * test_frac)
    test = shuffled[:n_test]
    val = shuffled[n_test:n_test + n_val]
    train = shuffled[n_test + n_val:]
    return train, val, test
