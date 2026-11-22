"""Measures of whether the value head reads the position beyond the colour to move."""

import json
import sys

import numpy as np
import pytest
import torch

from model.policy_value_net import PolicyValueNet
from scripts import value_report as value_report_script
from train.replay_buffer import ReplayBuffer
from train.value_metrics import (
    _concordant_pairs,
    black_to_move,
    concordance,
    skill_over_colour,
    value_report,
)


def colour_split_data(n_games=40, plies=10, black_win_share=0.8, draws=4, seed=0):
    """Games where Black wins most of the time: z, colour to move and game index per position."""
    rng = np.random.default_rng(seed)
    z, is_black, game = [], [], []
    for g in range(n_games):
        if g < draws:
            black_result = 0.0
        else:
            black_result = 1.0 if rng.random() < black_win_share else -1.0
        for ply in range(plies):
            black = ply % 2 == 0
            is_black.append(black)
            z.append(black_result if black else -black_result)
            game.append(g)
    return np.array(z), np.array(is_black), np.array(game)


def test_black_to_move_is_read_from_the_stone_counts():
    states = torch.zeros(3, 3, 8, 8)
    states[1, 1, 0, 0] = 1.0  # one opponent stone, none of the mover's: White to move
    states[2, 0, 0, 0] = 1.0
    states[2, 1, 0, 1] = 1.0  # one each: Black to move
    assert black_to_move(states.numpy()).tolist() == [True, False, True]


def test_knowing_only_the_colour_scores_nothing():
    z, is_black, game = colour_split_data()
    # A head that says "Black is winning" everywhere, with the right average confidence.
    colour_only = np.where(is_black, z[is_black].mean(), z[~is_black].mean())

    assert skill_over_colour(colour_only, z, is_black) == pytest.approx(0.0, abs=1e-12)
    assert concordance(colour_only, z, is_black) == pytest.approx(0.5)
    # ... even though it picks the winner of most decisive positions.
    decisive = z != 0
    assert (np.sign(colour_only) == np.sign(z))[decisive].mean() > 0.7


def test_a_head_that_knows_the_result_scores_full_marks_and_its_opposite_none():
    z, is_black, _game = colour_split_data()
    assert skill_over_colour(z, z, is_black) == pytest.approx(1.0)
    assert concordance(z, z, is_black) == pytest.approx(1.0)
    assert concordance(-z, z, is_black) == pytest.approx(0.0)
    assert skill_over_colour(-z, z, is_black) < 0


def test_draws_count_as_the_middle_result():
    is_black = np.array([True, True, True])
    z = np.array([-1.0, 0.0, 1.0])
    assert concordance(np.array([-0.5, 0.0, 0.5]), z, is_black) == pytest.approx(1.0)
    # Valuing the drawn position above the won one gets one of the three pairs wrong.
    assert concordance(np.array([-0.5, 0.9, 0.5]), z, is_black) == pytest.approx(2 / 3)


def test_positions_are_only_compared_within_one_colour():
    # Black positions all won, White positions all lost: no pair differs within a colour.
    is_black = np.array([True, True, False, False])
    z = np.array([1.0, 1.0, -1.0, -1.0])
    assert concordance(np.array([0.9, 0.1, -0.2, -0.8]), z, is_black) is None
    assert skill_over_colour(np.array([0.9, 0.1, -0.2, -0.8]), z, is_black) is None


def test_equal_values_count_as_half_a_pair():
    right, total = _concordant_pairs(np.array([0.0, 0.2]), np.array([0.2, 0.5]))
    # (0.2 vs 0.0) right, (0.2 vs 0.2) half, (0.5 vs 0.0) right, (0.5 vs 0.2) right
    assert (right, total) == (3.5, 4.0)


def test_report_gives_intervals_from_resampling_games():
    z, is_black, game = colour_split_data(n_games=60)
    rng = np.random.default_rng(1)
    noisy = np.clip(0.6 * z + rng.normal(0, 0.5, z.size), -1, 1)  # reads the result, imperfectly

    report = value_report(noisy, z, is_black, game, n_boot=200, seed=0)

    assert report["positions"] == z.size
    assert report["draw_share"] == pytest.approx(4 / 60)
    assert 0 < report["skill"] < 1 and report["concordance"] > 0.7
    assert report["skill_lo"] <= report["skill"] <= report["skill_hi"]
    assert report["concordance_lo"] <= report["concordance"] <= report["concordance_hi"]
    assert report["value_mse"] < report["colour_only_mse"]

    without_games = value_report(noisy, z, is_black)
    assert without_games["skill"] == report["skill"] and without_games["skill_lo"] is None


def test_report_script_scores_the_previous_cycles_model_on_a_cycles_games(tmp_path, monkeypatch):
    models, buffers = tmp_path / "models", tmp_path / "buffers"
    models.mkdir()
    buffers.mkdir()
    torch.manual_seed(0)
    torch.save(
        {"model_state_dict": PolicyValueNet(board_size=8).state_dict()},
        models / "c1_cycle6_last.pth",
    )

    buffer = ReplayBuffer(max_size=1000)
    for game in range(12):
        black_result = (1.0, -1.0, 0.0)[game % 3]
        samples = []
        for ply in range(6):
            state = torch.zeros(3, 8, 8)
            state[2] = 1.0
            flat = state[:2].reshape(2, -1)
            for stone in range(ply):  # alternate colours, so parity gives the side to move
                flat[stone % 2, 8 * game % 40 + stone] = 1.0
            mover_is_black = ply % 2 == 0
            samples.append(
                (
                    state,
                    torch.full((8, 8), 1 / 64),
                    black_result if mover_is_black else -black_result,
                )
            )
        buffer.add(samples, game_id=(7, game))
    buffer.add([(torch.zeros(3, 8, 8), torch.full((8, 8), 1 / 64), 1.0)], game_id=(6, 0))  # seeded
    buffer.save(str(buffers / "replay_c1_cycle7.pkl"))

    out = tmp_path / "report.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "value_report.py", "--cycles", "7-8",
            "--models-dir", str(models), "--buffers-dir", str(buffers),
            "--boot", "20", "--out", str(out),
        ],
    )  # fmt: skip
    value_report_script.main()

    rows = json.loads(out.read_text())
    assert len(rows) == 1  # cycle 8 has neither a buffer nor a cycle-7 model
    row = rows[0]
    assert (row["cycle"], row["model_cycle"], row["games"]) == (7, 6, 12)
    assert row["positions"] == 72  # the position seeded from cycle 6 is left out
    assert (row["black_wins"], row["white_wins"], row["draws"]) == (4, 4, 4)
    assert 0.0 <= row["concordance"] <= 1.0
