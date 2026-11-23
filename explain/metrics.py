"""
Scores for an attribution map, in the families the evaluation literature uses (grouped as in
the Quantus library): localisation against an answer key, faithfulness to the model,
robustness, complexity. Randomisation and the axioms are checked by the evaluation script and
the tests, from these pieces.

All of them look at stones only: a map is read as one number per stone on the board.
Higher means "this stone supports the move more"; signs are kept where they matter.
"""

from collections.abc import Sequence

import numpy as np
import torch

from explain.attribution import Problem
from game.gomoku import GomokuBoard

Move = tuple[int, int]


def stone_scores(grid: np.ndarray, stones: Sequence[Move]) -> np.ndarray:
    return np.array([grid[r, c] for r, c in stones], dtype=float)


def ranking(scores: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Stone indices from the highest score to the lowest, ties in random order."""
    return np.lexsort((rng.random(len(scores)), -scores))


# --------------------------------------------------------------------------- localisation


def localisation(
    grid: np.ndarray, stones: Sequence[Move], evidence: Sequence[Move], seed: int = 0
) -> dict:
    """How well the map singles out the answer-key stones among all stones.

    - ``auroc``: the chance that a key stone scores above a non-key one (ties count half);
      0.5 is no better than chance. None when every stone is in the key.
    - ``top_k``: share of the key among the |key| highest-scoring stones (precision at k).
    - ``pointing``: 1 if the single highest-scoring stone is in the key.
    - ``mass``: share of the positive credit that falls on key stones (relevance mass).
    - ``chance_top_k``: what ``top_k`` and ``pointing`` are for a random ranking: |key|/|stones|.
    """
    key = {tuple(m) for m in evidence}
    inside = np.array([tuple(s) in key for s in stones])
    scores = stone_scores(grid, stones)
    rng = np.random.default_rng(seed)
    order = ranking(scores, rng)
    k = int(inside.sum())
    if k == 0 or len(stones) == 0:
        raise ValueError("localisation needs at least one key stone on the board")
    positive = np.clip(scores, 0, None)
    result = {
        "auroc": None,
        "top_k": float(inside[order[:k]].mean()),
        "pointing": float(inside[order[0]]),
        "mass": float(positive[inside].sum() / positive.sum()) if positive.sum() > 0 else 0.0,
        "chance_top_k": k / len(stones),
    }
    if k < len(stones):
        hits, outs = scores[inside], scores[~inside]
        wins = (hits[:, None] > outs[None, :]).sum() + 0.5 * (hits[:, None] == outs[None, :]).sum()
        result["auroc"] = float(wins / (len(hits) * len(outs)))
    return result


# --------------------------------------------------------------------------- faithfulness


def removal_curves(p: Problem, order: Sequence[int] | np.ndarray, steps: int) -> dict:
    """Remove (deletion) or add back (insertion) stones in ``order``; f after each step.

    ``order`` is a ranking of stone indices, most important first. Returns the two curves,
    each ``steps + 1`` long, starting from the full board (deletion) or the empty one
    (insertion).
    """
    n = len(p.stones)
    steps = min(steps, n)
    deletion = torch.ones(steps + 1, n, dtype=torch.bool)
    insertion = torch.zeros(steps + 1, n, dtype=torch.bool)
    for k in range(1, steps + 1):
        deletion[k:, order[k - 1]] = False
        insertion[k:, order[k - 1]] = True
    values = p.value(p.with_stones(torch.cat([deletion, insertion]))).numpy()
    return {"deletion": values[: steps + 1], "insertion": values[steps + 1 :]}


def faithfulness(p: Problem, order: Sequence[int] | np.ndarray, steps: int = 8) -> dict:
    """Area-over-the-curve scores (AOPC, Samek et al. 2017) for one ranking of the stones.

    - ``deletion``: mean fall in f over the first ``steps`` removals. Higher = the ranking
      found stones the network depends on.
    - ``insertion``: mean rise in f over the first ``steps`` additions to the empty board.
      Higher = those stones alone already carry the decision.
    """
    curves = removal_curves(p, order, steps)
    deletion, insertion = curves["deletion"], curves["insertion"]
    return {
        "deletion": float(np.mean(deletion[0] - deletion[1:])),
        "insertion": float(np.mean(insertion[1:] - insertion[0])),
    }


# --------------------------------------------------------------------------- complexity


def gini(grid: np.ndarray, stones: Sequence[Move]) -> float:
    """Gini coefficient of the absolute credit over stones: 0 even, near 1 on one stone."""
    values = np.sort(np.abs(stone_scores(grid, stones)))
    n = len(values)
    if n == 0 or values.sum() == 0:
        return 0.0
    index = np.arange(1, n + 1)
    return float(((2 * index - n - 1) * values).sum() / (n * values.sum()))


def rank_correlation(a: np.ndarray, b: np.ndarray) -> float | None:
    """Spearman correlation (average ranks for ties). None if either side is constant."""

    def ranks(values):
        order = np.argsort(values, kind="stable")
        result = np.empty(len(values))
        sorted_values = values[order]
        start = 0
        while start < len(values):
            end = start
            while end + 1 < len(values) and sorted_values[end + 1] == sorted_values[start]:
                end += 1
            result[order[start : end + 1]] = (start + end) / 2
            start = end + 1
        return result

    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 2 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return None
    return float(np.corrcoef(ranks(a), ranks(b))[0, 1])


# --------------------------------------------------------------------------- symmetries


def transform(grid: np.ndarray, index: int) -> np.ndarray:
    """One of the 8 symmetries of the square: ``index % 4`` quarter turns, then a mirror."""
    out = np.rot90(grid, index % 4)
    return np.fliplr(out) if index >= 4 else out


def untransform(grid: np.ndarray, index: int) -> np.ndarray:
    out = np.fliplr(grid) if index >= 4 else grid
    return np.rot90(out, -(index % 4))


def transform_move(move: Move, size: int, index: int) -> Move:
    marker = np.zeros((size, size))
    marker[move] = 1
    r, c = np.argwhere(transform(marker, index))[0]
    return int(r), int(c)


def transform_board(board: GomokuBoard, index: int) -> GomokuBoard:
    turned = board.clone()
    turned.board = np.ascontiguousarray(transform(board.board, index))
    if board.last_move is not None:
        turned.last_move = transform_move(board.last_move, board.board_size, index)
    return turned
