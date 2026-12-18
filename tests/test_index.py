import numpy as np
import pytest

from personsearch.search.index import rank

records = [
    dict(camera="A", track=1, spans=[[0, 2, "Left"], [4, 6, "Right"]]),
    dict(camera="B", track=1, spans=[[0, 4, "Left"]]),
]
scores = np.array([.3, .8])


def test_rank_and_exclude_reference():
    assert [r["id"] for r in rank(records, scores)] == [1, 0]
    assert [r["id"] for r in rank(records, scores, exclude=1)] == [0]


def test_same_interval_and_inclusive_bounds():
    assert not rank(records, scores, "A", "Left", 4)
    assert not rank(records, scores, "A", "", 3, 3)
    assert rank(records, scores, "A", "Right", 5, 6)[0]["time"] == 5
    assert rank(records, scores, "A", "Left", 2, 2)[0]["time"] == 2


@pytest.mark.parametrize("start,end", [(-1, 5), (3, 2), (0, np.nan), (np.inf, None)])
def test_invalid_range(start, end):
    with pytest.raises(ValueError):
        rank(records, scores, start=start, end=end)
