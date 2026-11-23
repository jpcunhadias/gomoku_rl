"""Attribution methods, tested where the right answer is known.

The toy networks below decide a move from a handful of chosen stones and ignore the rest, so
every method must give the ignored stones exactly nothing. Their completeness guarantees
(Integrated Gradients, Shapley values) are checked numerically, and Shapley values against
the full enumeration of orders.
"""

import numpy as np
import pytest
import torch
from torch import nn

from explain.attribution import (
    BASELINES,
    METHODS,
    expected_gradients,
    integrated_gradients,
    nearest,
    occlusion,
    problem,
    random_scores,
    shapley,
)
from game.gomoku import GomokuBoard
from mcts.evaluators import NeuralEvaluator
from model.policy_value_net import PolicyValueNet

BLACK, WHITE = 1, 2
TARGET = (3, 5)
THREAT = [(3, 1), (3, 2), (3, 3), (3, 4)]  # White's four; Black (to move) must block at F5
OTHERS = [((0, 0), BLACK), ((7, 7), BLACK), ((5, 5), BLACK), ((6, 1), WHITE)]


class ToyPolicy(nn.Module):
    """Prefers ``target`` by ``weight`` per opponent stone on ``squares`` (or only when all
    of them are there, with ``all_needed``). Nothing else on the board matters to it."""

    def __init__(self, squares, target=TARGET, weight=1.5, all_needed=False):
        super().__init__()
        self.squares, self.target, self.weight = list(squares), target, weight
        self.all_needed = all_needed
        self.onehot = nn.functional.one_hot(torch.tensor(target[0] * 8 + target[1]), 64).float()

    def forward(self, x):
        stones = torch.stack([x[:, 1, r, c] for r, c in self.squares], dim=1)
        signal = stones.prod(dim=1) if self.all_needed else stones.sum(dim=1)
        logits = self.weight * signal.unsqueeze(1) * self.onehot
        return logits, torch.zeros(x.shape[0], 1)


def toy_board(extra=OTHERS):
    board = GomokuBoard()
    for r, c in THREAT:
        board.board[r, c] = WHITE
    for (r, c), colour in extra:
        board.board[r, c] = colour
    board.current_player = BLACK
    return board


def background(seed=0, count=16):
    """A few random positions to compare against, as SHAP's method needs."""
    rng = np.random.default_rng(seed)
    boards = []
    for _ in range(count):
        x = torch.zeros(3, 8, 8)
        x[2] = 1.0
        for _ in range(rng.integers(0, 12)):
            plane, r, c = rng.integers(0, 2), rng.integers(0, 8), rng.integers(0, 8)
            x[plane, r, c] = 1.0
        boards.append(x)
    return torch.stack(boards)


def run(name, p, **kwargs):
    return (METHODS | BASELINES)[name](p, background=background(), seed=0, **kwargs)


def f_of(p, x):
    return float(p.value(x.unsqueeze(0))[0])


@pytest.mark.parametrize("name", list(METHODS))
@pytest.mark.parametrize("all_needed", [False, True], ids=["additive", "all-needed"])
def test_stones_the_network_ignores_get_nothing(name, all_needed):
    p = problem(ToyPolicy(THREAT, all_needed=all_needed), toy_board(), [TARGET])
    scores = run(name, p)
    for (r, c), _ in OTHERS:
        assert abs(scores[r, c]) < 1e-6, (name, (r, c))
    for r, c in THREAT:
        assert scores[r, c] > 0, (name, (r, c))


def test_integrated_gradients_adds_up_to_the_change_from_the_empty_board():
    for model in (ToyPolicy(THREAT), ToyPolicy(THREAT, all_needed=True)):
        p = problem(model, toy_board(), [TARGET])
        total = integrated_gradients(p, steps=128).sum()
        expected = f_of(p, p.x) - f_of(p, p.empty())
        assert total == pytest.approx(expected, rel=1e-3)


def test_shapley_values_add_up_exactly_however_they_are_sampled():
    p = problem(ToyPolicy(THREAT, all_needed=True), toy_board(), [TARGET])
    expected = f_of(p, p.x) - f_of(p, p.empty())
    for permutations_ in (2, 10, 64):
        assert shapley(p, permutations_=permutations_).sum() == pytest.approx(expected, abs=1e-5)


def test_exact_shapley_values_share_an_all_or_nothing_effect_equally():
    extra = [((0, 0), BLACK), ((7, 7), BLACK)]
    p = problem(ToyPolicy(THREAT, all_needed=True), toy_board(extra), [TARGET])
    exact = shapley(p, exact=True)
    share = (f_of(p, p.x) - f_of(p, p.empty())) / len(THREAT)
    for r, c in THREAT:
        assert exact[r, c] == pytest.approx(share, abs=1e-6)
    # Removing any one stone of an all-or-nothing threat costs the whole effect.
    drop = occlusion(p)
    for r, c in THREAT:
        assert drop[r, c] == pytest.approx(len(THREAT) * share, abs=1e-6)


def test_sampled_shapley_values_approach_the_exact_ones():
    extra = [((0, 0), BLACK), ((7, 7), BLACK), ((6, 1), WHITE)]
    p = problem(ToyPolicy(THREAT[:3] + [(0, 0)], weight=0.8), toy_board(extra), [TARGET])
    exact = shapley(p, exact=True)
    sampled = shapley(p, permutations_=2000, seed=1)
    assert np.abs(sampled - exact).max() < 0.02 * np.abs(exact).max()


def test_occlusion_is_the_drop_when_one_stone_is_removed():
    p = problem(ToyPolicy(THREAT, weight=0.7), toy_board(), [TARGET])
    drop = occlusion(p)
    for k, (r, c) in enumerate(p.stones):
        present = torch.ones(1, len(p.stones), dtype=torch.bool)
        present[0, k] = False
        without = f_of(p, p.with_stones(present)[0])
        assert drop[r, c] == pytest.approx(f_of(p, p.x) - without, abs=1e-6)


def test_the_objective_is_the_probability_the_search_starts_from():
    torch.manual_seed(0)
    model = PolicyValueNet(board_size=8)
    model.eval()
    board = toy_board()
    priors = dict(NeuralEvaluator(model)(board)[0])
    for targets in ([TARGET], [TARGET, (0, 1), (4, 4)]):
        p = problem(model, board, targets)
        expected = sum(priors[t] for t in targets)
        assert float(np.exp(f_of(p, p.x))) == pytest.approx(expected, rel=1e-5)
    with pytest.raises(ValueError):
        problem(model, board, [(3, 1)])  # occupied: not a move


def test_every_method_runs_on_the_real_network_and_is_repeatable():
    torch.manual_seed(0)
    model = PolicyValueNet(board_size=8)
    p = problem(model, toy_board(), [TARGET])
    empty = p.board.board == 0
    for name in list(METHODS) + list(BASELINES):
        first, again = run(name, p), run(name, p)
        assert first.shape == (8, 8) and np.isfinite(first).all(), name
        assert np.array_equal(first, again), name
        if name != "expected_gradients":  # it compares with other positions' stones
            assert not first[empty].any(), name
    total = integrated_gradients(p, steps=256).sum()
    assert total == pytest.approx(f_of(p, p.x) - f_of(p, p.empty()), rel=0.05)


def test_baselines_know_nothing_about_the_network():
    p = problem(ToyPolicy(THREAT), toy_board(), [TARGET])
    near = nearest(p)
    assert near[3, 4] > near[3, 1] > near[0, 0]  # E5 is next to F5; A8 is far away
    assert np.array_equal(random_scores(p, seed=3), random_scores(p, seed=3))
    assert not np.array_equal(random_scores(p, seed=3), random_scores(p, seed=4))


def test_expected_gradients_needs_real_positions_to_compare_with():
    p = problem(ToyPolicy(THREAT), toy_board(), [TARGET])
    with pytest.raises(ValueError):
        expected_gradients(p)
