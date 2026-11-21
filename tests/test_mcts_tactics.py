"""Tactical correctness of the search itself, independent of any trained network.

Every test uses uniform priors and a leaf value of 0, so the only signal available is the
terminal result found inside the tree. A search with the value sign the wrong way round
fails all of them: it avoids winning moves, ignores forced blocks, and loses to a random
player.
"""

import random

import numpy as np
import pytest

from cli.play.utils import play_game
from game.gomoku import GomokuBoard
from game.player import MCTSPlayer, RandomPlayer
from mcts.mcts import MCTS


def uniform_evaluator(board):
    legal = board.get_legal_moves()
    return [(move, 1.0 / len(legal)) for move in legal], 0.0


def make_search(n_simulations, use_rave=False):
    return MCTS(
        evaluator_fn=uniform_evaluator,
        c_puct=1.5,
        n_simulations=n_simulations,
        use_rave=use_rave,
    )


def winning_moves(board):
    wins = []
    for row, col in board.get_legal_moves():
        nxt = board.clone()
        nxt.apply_move(row, col)
        if nxt.check_win()[0]:
            wins.append((row, col))
    return wins


def board_from_rows(rows, n_in_row, to_move, last_move):
    """Build a position from strings of 'X' (player 1), 'O' (player 2) and '.' (empty)."""
    board = GomokuBoard(board_size=len(rows), n_in_row=n_in_row)
    symbols = {"X": 1, "O": 2, ".": 0}
    for r, line in enumerate(rows):
        for c, ch in enumerate(line.split()):
            board.board[r, c] = symbols[ch]
    board.current_player = to_move
    board.last_move = last_move
    return board


@pytest.fixture(autouse=True)
def _seed():
    random.seed(0)
    np.random.seed(0)


@pytest.mark.parametrize("use_rave", [False, True])
def test_search_prefers_an_immediate_win(use_rave):
    # X has four in a row on row 3; (3, 0) and (3, 5) both complete five.
    board = board_from_rows(
        [
            ". . . . . . . .",
            ". . . . . . . .",
            ". . . . . . . .",
            ". X X X X . . .",
            ". . . . . . . .",
            ". . . . . . . .",
            ". O O O O . . .",
            ". . . . . . . .",
        ],
        n_in_row=5,
        to_move=1,
        last_move=(6, 4),
    )
    wins = winning_moves(board)
    assert sorted(wins) == [(3, 0), (3, 5)]

    search = make_search(n_simulations=300, use_rave=use_rave)
    search.get_action_probs(board, temp=1.0)
    visits = search.last_root_visit_counts

    assert max(visits, key=visits.get) in wins
    assert sum(visits[m] for m in wins) > 0.5 * sum(visits.values())


def test_search_blocks_an_immediate_loss():
    # Four-in-a-row on a nearly full 5x5 board. O threatens (0, 3); X has no win of its own,
    # so (0, 3) is the only move that does not lose on the spot.
    board = board_from_rows(
        [
            "O O O . X",
            "X X O X O",
            "O X X O X",
            "X O O X O",
            ". X O . X",
        ],
        n_in_row=4,
        to_move=1,
        last_move=(0, 2),
    )
    assert not board.is_terminal()
    assert winning_moves(board) == []
    as_opponent = board.clone()
    as_opponent.current_player = 2
    assert winning_moves(as_opponent) == [(0, 3)]

    search = make_search(n_simulations=200)
    search.get_action_probs(board, temp=1.0)
    visits = search.last_root_visit_counts

    assert max(visits, key=visits.get) == (0, 3)


@pytest.mark.parametrize("mcts_plays_black", [True, False])
def test_search_beats_a_random_player(mcts_plays_black):
    for _ in range(2):
        mcts_player = MCTSPlayer(make_search(n_simulations=200), temperature=0.0)
        random_player = RandomPlayer(0)
        if mcts_plays_black:
            winner = play_game(GomokuBoard(), mcts_player, random_player)
            assert winner == 1
        else:
            winner = play_game(GomokuBoard(), random_player, mcts_player)
            assert winner == 2
