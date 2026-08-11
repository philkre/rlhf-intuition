from rlhf_intuition.data.prompts import split_examples
from rlhf_intuition.data.wiki import QAExample


def _examples(n: int) -> list[QAExample]:
    return [QAExample(title=f"T{i}", question=f"What is T{i}?", reference="x " * 10)
            for i in range(n)]


def test_split_sizes_sum_to_input():
    train, val, test = split_examples(_examples(100), seed=0)
    assert len(train) + len(val) + len(test) == 100


def test_default_split_proportions():
    train, val, test = split_examples(_examples(100), seed=0)
    assert (len(train), len(val), len(test)) == (80, 10, 10)


def test_split_is_deterministic_for_a_seed():
    a = split_examples(_examples(100), seed=7)
    b = split_examples(_examples(100), seed=7)
    assert [e.title for e in a[0]] == [e.title for e in b[0]]


def test_different_seeds_give_different_splits():
    a = split_examples(_examples(100), seed=1)
    b = split_examples(_examples(100), seed=2)
    assert [e.title for e in a[0]] != [e.title for e in b[0]]


def test_splits_are_disjoint():
    train, val, test = split_examples(_examples(100), seed=0)
    titles = [{e.title for e in s} for s in (train, val, test)]
    assert not titles[0] & titles[1]
    assert not titles[0] & titles[2]
    assert not titles[1] & titles[2]


def test_input_list_is_not_mutated():
    examples = _examples(20)
    before = [e.title for e in examples]
    split_examples(examples, seed=3)
    assert [e.title for e in examples] == before


def test_empty_input_returns_three_empty_splits():
    assert split_examples([], seed=0) == ([], [], [])
