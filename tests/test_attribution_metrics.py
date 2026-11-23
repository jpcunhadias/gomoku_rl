"""Scores for attribution maps, on cases worked out by hand."""

import numpy as np
import pytest

from explain.attribution import problem
from explain.metrics import (
    faithfulness,
    gini,
    localisation,
    rank_correlation,
    ranking,
    removal_curves,
    transform,
    transform_board,
    transform_move,
    untransform,
)
from game.gomoku import GomokuBoard
from tests.test_attribution import TARGET, THREAT, ToyPolicy, toy_board

STONES = [(0, 0), (0, 1), (0, 2), (0, 3), (0, 4)]
KEY = [(0, 0), (0, 1)]


def grid(values):
    g = np.zeros((8, 8))
    for (r, c), v in zip(STONES, values, strict=True):
        g[r, c] = v
    return g


def test_localisation_of_a_perfect_a_reversed_and_a_flat_map():
    perfect = localisation(grid([5, 4, 1, 0, -1]), STONES, KEY)
    assert perfect == {
        "auroc": 1.0,
        "top_k": 1.0,
        "pointing": 1.0,
        "mass": 0.9,
        "chance_top_k": 0.4,
    }
    reversed_ = localisation(grid([-1, 0, 1, 4, 5]), STONES, KEY)
    assert reversed_["auroc"] == 0.0 and reversed_["top_k"] == 0.0 and reversed_["mass"] == 0.0
    flat = localisation(grid([1, 1, 1, 1, 1]), STONES, KEY)
    assert flat["auroc"] == 0.5 and flat["mass"] == pytest.approx(0.4)
    # Ties are broken at random, so over many seeds a flat map hits the key by chance.
    hits = [localisation(grid([1] * 5), STONES, KEY, seed=s)["top_k"] for s in range(400)]
    assert np.mean(hits) == pytest.approx(0.4, abs=0.05)


def test_localisation_edge_cases():
    everything = localisation(grid([3, 2, 1, 0, 0]), STONES, STONES)
    assert everything["auroc"] is None and everything["top_k"] == 1.0
    with pytest.raises(ValueError):
        localisation(grid([1, 2, 3, 4, 5]), STONES, [(7, 7)])


def test_ranking_puts_the_highest_first_and_breaks_ties_at_random():
    rng = np.random.default_rng(0)
    assert list(ranking(np.array([0.1, 0.9, 0.5]), rng)) == [1, 2, 0]
    firsts = {
        int(ranking(np.array([1.0, 1.0, 0.0]), np.random.default_rng(s))[0]) for s in range(20)
    }
    assert firsts == {0, 1}


def test_faithfulness_rewards_the_ranking_that_finds_what_the_network_uses():
    p = problem(ToyPolicy(THREAT, weight=1.0), toy_board(), [TARGET])
    key_first = [p.stones.index(s) for s in THREAT] + [
        k for k, s in enumerate(p.stones) if s not in THREAT
    ]
    key_last = key_first[::-1]
    good, bad = faithfulness(p, key_first, steps=4), faithfulness(p, key_last, steps=4)
    assert good["deletion"] > 0 and bad["deletion"] == pytest.approx(0.0, abs=1e-6)
    assert good["insertion"] > 0 and bad["insertion"] == pytest.approx(0.0, abs=1e-6)
    curves = removal_curves(p, key_first, steps=4)
    full, empty = p.value(p.x.unsqueeze(0))[0], p.value(p.empty().unsqueeze(0))[0]
    assert curves["deletion"][0] == pytest.approx(float(full))
    assert curves["insertion"][0] == pytest.approx(float(empty))
    assert np.all(np.diff(curves["deletion"]) < 0)  # every key stone removed lowers f


def test_gini_runs_from_even_to_concentrated():
    assert gini(grid([1, 1, 1, 1, 1]), STONES) == pytest.approx(0.0)
    assert gini(grid([0, 0, 0, 0, 7]), STONES) == pytest.approx(0.8)
    assert gini(grid([0, 0, 0, 0, -7]), STONES) == pytest.approx(0.8)  # sign does not matter
    assert gini(np.zeros((8, 8)), STONES) == 0.0


def test_rank_correlation():
    a = np.array([1.0, 2.0, 3.0, 4.0])
    assert rank_correlation(a, a * 10) == pytest.approx(1.0)
    assert rank_correlation(a, -a) == pytest.approx(-1.0)
    assert rank_correlation(a, np.array([1.0, 1.0, 2.0, 2.0])) == pytest.approx(0.894, abs=1e-3)
    assert rank_correlation(a, np.ones(4)) is None


@pytest.mark.parametrize("index", range(8))
def test_symmetries_round_trip_and_move_stones_with_the_board(index):
    g = np.arange(64.0).reshape(8, 8)
    assert np.array_equal(untransform(transform(g, index), index), g)
    board = GomokuBoard()
    for r, c in [(0, 1), (2, 5), (7, 3)]:
        board.board[r, c] = 1
    board.last_move = (2, 5)
    turned = transform_board(board, index)
    assert turned.board.sum() == board.board.sum()
    for r, c in [(0, 1), (2, 5), (7, 3)]:
        assert turned.board[transform_move((r, c), 8, index)] == 1
    assert turned.last_move == transform_move((2, 5), 8, index)
    assert len({transform_move((0, 1), 8, i) for i in range(8)}) == 8  # all eight differ
