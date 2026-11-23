"""Evaluation protocol: openings, fixed anchors, scoring, and the baseline evaluator's signs."""

import json
import random
import sys

import numpy as np
import pytest
import torch

from game.gomoku import GomokuBoard
from game.openings import _symmetries, canonical_key, enumerate_openings, sample_openings
from game.player import RandomPlayer, TacticalPlayer
from mcts.evaluators import ThreatRolloutEvaluator, UniformEvaluator
from mcts.mcts import MCTS
from model.policy_value_net import PolicyValueNet
from scripts import arena


@pytest.fixture(autouse=True)
def _seed():
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)


def board_from_rows(rows, n_in_row, to_move):
    board = GomokuBoard(board_size=len(rows), n_in_row=n_in_row)
    symbols = {"X": 1, "O": 2, ".": 0}
    for r, line in enumerate(rows):
        for c, ch in enumerate(line.split()):
            board.board[r, c] = symbols[ch]
    board.current_player = to_move
    return board


def save_checkpoint(tmp_path):
    path = tmp_path / "ckpt.pth"
    torch.save({"model_state_dict": PolicyValueNet(board_size=8).state_dict()}, path)
    return str(path)


# --- openings ---------------------------------------------------------------------------------


def test_openings_are_distinct_up_to_board_symmetry():
    pool = enumerate_openings(board_size=8, plies=2, margin=1)
    assert len(pool) == 165

    keys = {canonical_key(opening, 8) for opening in pool}
    assert len(keys) == len(pool)

    # Every rotation or reflection of a pool opening is the same opening, not a new one.
    opening = pool[17]
    for transform in _symmetries(8):
        image = [transform(r, c) for r, c in opening]
        assert canonical_key(image, 8) in keys
        assert canonical_key(image, 8) == canonical_key(opening, 8)


def test_opening_sample_is_reproducible_and_bounded():
    assert sample_openings(20, seed=7) == sample_openings(20, seed=7)
    assert sample_openings(20, seed=7) != sample_openings(20, seed=8)
    with pytest.raises(ValueError, match="only 165 distinct"):
        sample_openings(166, seed=7)


# --- anchors ----------------------------------------------------------------------------------


def test_tactical_player_takes_a_win_and_blocks_a_loss():
    winning = board_from_rows(
        [
            ". . . . . . . .",
            ". . . . . . . .",
            ". . . . . . . .",
            "O X X X X . . .",
            ". . . . . . . .",
            ". O O O . . . .",
            ". . . . . . . .",
            ". . . . . . . .",
        ],
        n_in_row=5,
        to_move=1,
    )
    assert TacticalPlayer().get_action(winning) == (3, 5)

    must_block = board_from_rows(
        [
            ". . . . . . . .",
            ". . . . . . . .",
            ". . . . . . . .",
            "X O O O O . . .",
            ". . . . . . . .",
            ". X X . . . . .",
            ". . . . . . . .",
            ". . . . . . . .",
        ],
        n_in_row=5,
        to_move=1,
    )
    assert TacticalPlayer().get_action(must_block) == (3, 5)


def test_anchor_ladder_is_ordered_over_paired_openings():
    def score(candidate, baseline, openings):
        pair_scores = []
        for opening in openings:
            w_a = arena.play_one(candidate, baseline, opening=opening)
            w_b = arena.play_one(baseline, candidate, opening=opening)
            pair_scores.append((arena.candidate_score(w_a, 1) + arena.candidate_score(w_b, 2)) / 2)
        return float(np.mean(pair_scores))

    openings = sample_openings(20, seed=1)
    assert score(TacticalPlayer(), RandomPlayer(0), openings) > 0.85
    assert score(arena.build_anchor("search", sims=100), RandomPlayer(0), openings[:6]) > 0.75


# --- arena mechanics --------------------------------------------------------------------------


def test_stochastic_eval_applies_the_requested_root_epsilon(tmp_path, monkeypatch):
    epsilons = []
    original = MCTS.apply_root_dirichlet

    def recording(self, epsilon, alpha):
        epsilons.append(epsilon)
        return original(self, epsilon, alpha)

    monkeypatch.setattr(MCTS, "apply_root_dirichlet", recording)
    ckpt = save_checkpoint(tmp_path)
    kwargs = dict(stochastic=True, root_eps=0.12, tau0=0.08, tau1=0.05)
    black = arena.load_player(ckpt, "cpu", 8, **kwargs)
    white = arena.load_player(ckpt, "cpu", 8, **kwargs)

    arena.play_one(black, white, stochastic=True)

    assert epsilons == [0.12]
    # The player's own settings are put back afterwards.
    assert black.add_dirichlet_noise is False
    assert black.dirichlet_epsilon == 0.0
    assert black.dirichlet_epsilon_root == 0.30


def test_score_counts_draws_as_half_and_intervals_are_over_pairs():
    assert arena.candidate_score(1, candidate_color=1) == 1.0
    assert arena.candidate_score(2, candidate_color=1) == 0.0
    assert arena.candidate_score(0, candidate_color=2) == 0.5

    lo, hi = arena.bootstrap_ci([1.0, 0.5, 0.75, 0.25, 1.0, 0.5, 0.75, 1.0], seed=0)
    assert 0.0 <= lo < 0.71875 < hi <= 1.0

    # All pairs identical: the bootstrap has no spread, the conservative interval still does.
    assert arena.bootstrap_ci([1.0] * 30, seed=0) == (1.0, 1.0)
    cons_lo, cons_hi = arena.wilson_ci(1.0, 30)
    assert cons_lo < 0.9 and cons_hi == pytest.approx(1.0)


def run_arena(tmp_path, monkeypatch, *cli):
    out = tmp_path / "result.json"
    argv = ["arena.py", "--out", str(out), "--csv", str(tmp_path / "log.csv"), *cli]
    monkeypatch.setattr(sys, "argv", argv)
    arena.main()
    with open(out) as f:
        return json.load(f)


def test_arena_run_with_openings_gives_distinct_replayable_games(tmp_path, monkeypatch):
    result = run_arena(
        tmp_path, monkeypatch, "--candidate", "tactical", "--baseline", "random", "--openings", "8"
    )

    assert result["games"] == 16 and result["pairs"] == 8
    assert result["unique_trajectories_cand_black"] == 8
    assert result["unique_trajectories_cand_white"] == 8
    assert result["score"] == (result["wins"] + 0.5 * result["draws"]) / result["games"]
    assert result["score_ci95_lo"] <= result["score"] <= result["score_ci95_hi"]
    assert result["verdict"] == "candidate stronger"

    for record in result["game_records"]:
        board = GomokuBoard()
        for row, col in record["moves"]:
            board.apply_move(row, col)
        assert board.is_terminal()
        assert (board.get_winner() or 0) == record["winner"]
        assert record["moves"][: len(record["opening"])] == record["opening"]


def test_arena_runs_a_checkpoint_against_an_anchor(tmp_path, monkeypatch):
    ckpt = save_checkpoint(tmp_path)
    result = run_arena(
        tmp_path,
        monkeypatch,
        "--candidate",
        ckpt,
        "--baseline",
        "search",
        "--openings",
        "2",
        "--sims",
        "8",
    )
    assert result["games"] == 4
    assert result["wins"] + result["losses"] + result["draws"] == 4


# --- baseline evaluators ----------------------------------------------------------------------

ONE_EMPTY_CELL = [
    "X X X . X",
    "O O O X O",
    "O X O O X",
    "O O X X O",
    "X X O X O",
]


@pytest.mark.parametrize("mover", [1, 2])
def test_rollout_value_is_from_the_side_to_move(mover):
    # One empty cell, and filling it wins for whoever is to move. The value must be positive
    # for the mover either way; it used to be reported from player 1's side regardless.
    rows = ONE_EMPTY_CELL
    if mover == 2:
        rows = [line.translate(str.maketrans("XO", "OX")) for line in rows]
    board = board_from_rows(rows, n_in_row=4, to_move=mover)

    evaluator = ThreatRolloutEvaluator(rollout_depth=5, num_rollouts=2, epsilon=1.0)
    _priors, value = evaluator(board)

    assert value > 0.3


def test_rollout_policy_builds_the_movers_own_threat():
    board = board_from_rows(
        [
            "O . . . . . . O",
            ". . . . . . . .",
            ". . . . . . . .",
            ". . X X X . . .",
            ". . . . . . . .",
            ". . . . . . . .",
            ". . . . . . . .",
            "O . . . . . . .",
        ],
        n_in_row=5,
        to_move=1,
    )
    evaluator = ThreatRolloutEvaluator(epsilon=0.0)
    assert evaluator._rollout_policy(board) in {(3, 1), (3, 5)}


def test_uniform_evaluator_is_flat_and_valueless():
    board = GomokuBoard()
    board.apply_move(3, 3)
    priors, value = UniformEvaluator()(board)

    assert value == 0.0
    assert len(priors) == 63
    assert all(prob == pytest.approx(1 / 63) for _move, prob in priors)


# --- trusting the value head more or less ----------------------------------------------------


def test_value_scale_multiplies_the_networks_value_and_nothing_else():
    from mcts.evaluators import NeuralEvaluator

    torch.manual_seed(0)
    model = PolicyValueNet(board_size=8, num_blocks=1)
    board = GomokuBoard()
    board.apply_move(3, 3)

    priors, value = NeuralEvaluator(model)(board)
    scaled_priors, scaled_value = NeuralEvaluator(model, value_scale=0.5)(board)

    assert scaled_value == pytest.approx(0.5 * value)
    assert scaled_priors == priors


def test_arena_applies_a_value_scale_to_one_side_only(tmp_path, monkeypatch):
    ckpt = save_checkpoint(tmp_path)
    assert arena.load_player(ckpt, "cpu", 4).mcts.evaluator_fn.value_scale == 1.0
    assert arena.load_player(ckpt, "cpu", 4, value_scale=0.75).mcts.evaluator_fn.value_scale == 0.75

    result = run_arena(
        tmp_path, monkeypatch,
        "--candidate", ckpt, "--baseline", ckpt, "--candidate_value_scale", "0.75",
        "--openings", "2", "--sims", "8",
    )  # fmt: skip
    assert (result["candidate_value_scale"], result["baseline_value_scale"]) == (0.75, 1.0)
    assert result["games"] == 4
