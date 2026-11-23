"""
Attribution methods for the policy network, behind one interface, so they can be scored
against each other and against the rules (docs/attribution.md).

**What is explained.** For a position and a set of target moves (usually the moves the
rules call right, from :func:`game.threats.position_facts`), the quantity is

    f(x) = log P(the network chooses one of the targets)

with the choice restricted to the squares that are empty in the position, as the search sees
it (``mcts/evaluators.py``). Using the probability of the whole set means a position with
several right moves has one number to explain, whichever of them the network prefers.

**What gets credit.** Stones. Every method returns an 8x8 map; the score of an occupied
square is how much that stone contributes to f. A stone that is "absent" is simply removed
from the board, which in Gomoku leaves a legal-looking position the network can be asked
about. Gradient times input and Integrated Gradients only ever give credit to stones; the
SHAP method, which compares against other real positions, can also put values on empty
squares (where those positions have stones). The scoring uses stones only.

Methods:

- ``gradient_x_input``: the gradient of f times the input. One backward pass.
- ``integrated_gradients``: Captum's, from the board with every stone removed.
- ``expected_gradients``: SHAP's GradientExplainer, against a background of real positions;
  the method used in the project's first attribution pass (removed; at the git tag pre-audit-docs).
- ``occlusion``: f(x) minus f with that one stone removed.
- ``shapley``: Shapley values with each stone as a player, by sampling permutations (or
  exactly, for very few stones).

Baselines that know nothing about the network:

- ``random``: a random score per stone.
- ``nearest``: stones closer to the target squares score higher.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from itertools import permutations

import numpy as np
import torch
from torch import nn

from game.encoder import board_to_tensor
from game.gomoku import GomokuBoard

Move = tuple[int, int]
BATCH = 512


class PolicyObjective(nn.Module):
    """f(x) = log of the probability of any of ``targets``, over the squares in ``legal``.

    ``legal`` and ``targets`` are flat square indices. The set of legal squares is fixed to
    the original position's, so removing a stone does not add a choice.
    """

    def __init__(
        self, model: nn.Module, legal: Sequence[int], targets: Sequence[int], squares: int = 64
    ) -> None:
        super().__init__()
        if not targets or not set(targets) <= set(legal):
            raise ValueError("targets must be a non-empty set of legal squares")
        self.model = model
        mask = torch.zeros(1, squares, dtype=torch.bool)
        mask[0, list(legal)] = True
        self.legal = mask
        self.targets = list(targets)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits, _ = self.model(x)
        logits = logits.reshape(x.shape[0], -1).masked_fill(~self.legal, float("-inf"))
        log_probs = torch.log_softmax(logits, dim=1)
        return torch.logsumexp(log_probs[:, self.targets], dim=1)


@dataclass
class Problem:
    """One thing to explain: a position, its input tensor, its stones and the objective."""

    board: GomokuBoard
    x: torch.Tensor  # [3, size, size]
    stones: list[Move]
    targets: list[Move]
    objective: PolicyObjective

    @property
    def size(self) -> int:
        return self.board.board_size

    def value(self, x: torch.Tensor) -> torch.Tensor:
        """f on a batch [B, 3, size, size], without gradients, in chunks."""
        with torch.no_grad():
            return torch.cat([self.objective(chunk) for chunk in x.split(BATCH)])

    def with_stones(self, present: torch.Tensor) -> torch.Tensor:
        """Inputs keeping only the stones marked in ``present`` [B, n_stones] (bool)."""
        batch = self.x.unsqueeze(0).repeat(present.shape[0], 1, 1, 1)
        for k, (r, c) in enumerate(self.stones):
            gone = ~present[:, k]
            batch[gone, 0, r, c] = 0.0
            batch[gone, 1, r, c] = 0.0
        return batch

    def empty(self) -> torch.Tensor:
        """The input with every stone removed (the turn plane is kept)."""
        return self.with_stones(torch.zeros(1, len(self.stones), dtype=torch.bool))[0]

    def to_map(self, per_stone: Sequence[float]) -> np.ndarray:
        grid = np.zeros((self.size, self.size))
        for (r, c), value in zip(self.stones, per_stone, strict=True):
            grid[r, c] = value
        return grid


def problem(model: nn.Module, board: GomokuBoard, targets: Sequence[Move]) -> Problem:
    """Set up the explanation of ``P(targets)`` in ``board`` for ``model`` (in eval mode)."""
    model.eval()
    size = board.board_size
    legal = [r * size + c for r, c in board.get_legal_moves()]
    flat_targets = [r * size + c for r, c in targets]
    stones = [(r, c) for r in range(size) for c in range(size) if board.board[r, c]]
    return Problem(
        board=board,
        x=board_to_tensor(board, board.current_player).float(),
        stones=stones,
        targets=list(targets),
        objective=PolicyObjective(model, legal, flat_targets, squares=size * size),
    )


def _stone_planes(attribution: torch.Tensor) -> np.ndarray:
    """Sum an attribution [3, size, size] over the two stone planes."""
    return attribution[:2].sum(dim=0).detach().cpu().numpy().astype(float)


# --------------------------------------------------------------------------- methods


def gradient_x_input(p: Problem, **_) -> np.ndarray:
    x = p.x.clone().unsqueeze(0).requires_grad_(True)
    p.objective(x).sum().backward()
    assert x.grad is not None
    return _stone_planes((x.grad * x)[0])


def integrated_gradients(p: Problem, steps: int = 64, **_) -> np.ndarray:
    from captum.attr import IntegratedGradients

    method = IntegratedGradients(p.objective)
    attribution = method.attribute(
        p.x.unsqueeze(0), baselines=p.empty().unsqueeze(0), n_steps=steps
    )
    return _stone_planes(attribution[0])


def expected_gradients(
    p: Problem, background: torch.Tensor | None = None, samples: int = 200, seed: int = 0, **_
) -> np.ndarray:
    """SHAP's GradientExplainer. ``background``: real positions [N, 3, size, size]."""
    import shap

    if background is None:
        raise ValueError("expected_gradients needs a background of real positions")

    class _Wrapped(nn.Module):
        def __init__(self, objective):
            super().__init__()
            self.objective = objective

        def forward(self, x):
            return self.objective(x).unsqueeze(1)

    explainer = shap.GradientExplainer(_Wrapped(p.objective), background.float())
    values = explainer.shap_values(p.x.unsqueeze(0), nsamples=samples, rseed=seed)
    values = np.asarray(values).reshape(1, 3, p.size, p.size)
    return values[0, :2].sum(axis=0).astype(float)


def occlusion(p: Problem, **_) -> np.ndarray:
    n = len(p.stones)
    if n == 0:
        return p.to_map([])
    present = ~torch.eye(n, dtype=torch.bool)
    full = p.value(p.x.unsqueeze(0))[0]
    without = p.value(p.with_stones(present))
    return p.to_map((full - without).tolist())


def shapley(
    p: Problem, permutations_: int = 64, seed: int = 0, exact: bool = False, **_
) -> np.ndarray:
    """Shapley values of the stones, from the empty board to the full one.

    Sampled permutations come in pairs, each with its reverse (antithetic sampling), which
    lowers the variance. ``exact=True`` enumerates every order: only for a handful of stones.
    Either way the values add up to f(position) - f(empty board) exactly.
    """
    n = len(p.stones)
    if n == 0:
        return p.to_map([])
    if exact:
        if n > 8:
            raise ValueError("exact Shapley values are only practical for up to 8 stones")
        orders = [list(order) for order in permutations(range(n))]
    else:
        rng = np.random.default_rng(seed)
        orders = []
        for _pair in range(max(1, permutations_ // 2)):
            order = list(rng.permutation(n))
            orders += [order, order[::-1]]
    totals = np.zeros(n)
    per_chunk = max(1, BATCH // (n + 1))
    for first in range(0, len(orders), per_chunk):
        chunk = orders[first : first + per_chunk]
        # For each order: row 0 has no stones, row j the first j stones of the order.
        rows = []
        for order in chunk:
            present = torch.zeros(n + 1, n, dtype=torch.bool)
            for step, stone in enumerate(order):
                present[step + 1 :, stone] = True
            rows.append(present)
        values = p.value(p.with_stones(torch.cat(rows))).numpy().reshape(len(chunk), n + 1)
        for i, order in enumerate(chunk):
            totals[order] += np.diff(values[i])
    return p.to_map((totals / len(orders)).tolist())


def random_scores(p: Problem, seed: int = 0, **_) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return p.to_map(rng.standard_normal(len(p.stones)).tolist())


def nearest(p: Problem, **_) -> np.ndarray:
    """Minus the distance from each stone to the nearest target square."""
    scores = []
    for r, c in p.stones:
        distance = min(np.hypot(r - tr, c - tc) for tr, tc in p.targets)
        scores.append(-float(distance))
    return p.to_map(scores)


METHODS: dict[str, Callable[..., np.ndarray]] = {
    "gradient_x_input": gradient_x_input,
    "integrated_gradients": integrated_gradients,
    "expected_gradients": expected_gradients,
    "occlusion": occlusion,
    "shapley": shapley,
}
BASELINES: dict[str, Callable[..., np.ndarray]] = {
    "random": random_scores,
    "nearest": nearest,
}
