import pytest
from inference_labs.lab05_proposer import HistoryProposer

pytestmark = pytest.mark.student


def test_growth_and_short_candidate():
    proposer = HistoryProposer(max_match=2)
    history = [1, 2, 6, 7]
    assert list(proposer(history, 4)) == []
    history += [1, 2]
    assert list(proposer(history, 2)) == [6, 7]
    assert list(proposer(history, 0)) == []
    for n in (3, 6):
        candidate = list(proposer(history, n))
        assert 0 < len(candidate) <= n
        assert candidate == [6, 7, 1, 2][:len(candidate)]


def test_multiple_matches_only_propose_from_history():
    proposer = HistoryProposer(min_match=2, max_match=5)
    history = [1, 2, 6, 7, 1, 2, 8, 9, 1, 2]
    assert list(proposer(history, 2)) in ([6, 7], [8, 9])
    assert list(HistoryProposer(min_match=2, max_match=5)([1, 9, 6, 7, 1], 2)) == []


def test_longer_match_beats_more_recent_bigram():
    history = [1, 2, 3, 4, 8, 2, 3, 9, 1, 2, 3]
    assert list(HistoryProposer()(history, 1)) == [4]
