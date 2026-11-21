"""Probe of the MCTS value-sign convention (finding 1 of the 2026-11-21 review).

Compares the repo's MCTS against an otherwise identical search whose selection step uses
``-child.Q``, on a win-in-one position and in games against a uniformly random player.
Imports repo code and writes nothing.

Usage (from the project root):
    PYTHONPATH=. uv run python debug/review_probes/mcts_sign_probe.py
"""

import random

import numpy as np

from game.gomoku import GomokuBoard
from game.player import MCTSPlayer, RandomPlayer
from mcts.mcts import MCTS
from mcts.tree_node import TreeNode


def uniform_eval(board):
    legal = board.get_legal_moves()
    return [(m, 1.0 / len(legal)) for m in legal], 0.0


class NegatedQNode(TreeNode):
    """TreeNode whose parent maximises -child.Q.

    A child's Q is stored from the child's side-to-move perspective, so the parent has to
    negate it to get its own value for that move.
    """

    def expand(self, action_priors, legal_moves, debug=False, prior_exponent_beta=1.0):
        legal = set(legal_moves)
        for action, prob in action_priors:
            if action in legal and action not in self.children:
                self.children[action] = NegatedQNode(
                    parent=self, prior=prob, action_taken=action, use_rave=False
                )

    def select_child(self, mcts=None, c_puct=None, k_rave=300.0):
        c = mcts._effective_c_puct(self.depth) if mcts is not None else (c_puct or 1.5)

        def score(child):
            u = c * child.P * np.sqrt(self.n_visits + 1e-8) / (1 + child.n_visits)
            return -child.Q + u

        return max(self.children.items(), key=lambda kv: score(kv[1]))


class NegatedQMCTS(MCTS):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.root = NegatedQNode(use_rave=False)

    def update_with_move(self, move):
        if move in self.root.children:
            self.root = self.root.children[move]
            self.root.parent = None
        else:
            self.root = NegatedQNode(use_rave=False)

    def reset_root(self):
        super().reset_root()
        self.root = NegatedQNode(use_rave=False)


VARIANTS = (("repo MCTS", MCTS), ("negated-Q", NegatedQMCTS))


def make_search(cls, sims):
    return cls(evaluator_fn=uniform_eval, c_puct=1.5, n_simulations=sims, use_rave=False)


def win_in_one_board():
    """Black to move with four in a row on row 3, cols 1-4; (3,0) and (3,5) both win."""
    board = GomokuBoard()
    for col in range(1, 5):
        board.board[3, col] = 1
        board.board[6, col] = 2
    board.current_player = 1
    board.last_move = (6, 4)
    return board


def tactical_probe(sims=800, key_move=(3, 0)):
    print(f"== Win-in-one position (uniform priors, leaf value 0, {sims} sims, no RAVE) ==")
    for label, cls in VARIANTS:
        random.seed(0)
        np.random.seed(0)
        search = make_search(cls, sims)
        search.get_action_probs(win_in_one_board(), temp=1.0)
        visits = search.last_root_visit_counts
        rank = sorted(visits.values(), reverse=True).index(visits[key_move]) + 1
        print(
            f"  {label:10s}: winning move {key_move} visits={visits[key_move]}"
            f"/{sum(visits.values())} rank={rank}/{len(visits)}"
            f" child.Q={search.root.children[key_move].Q:+.2f}"
            f" | most visited={max(visits, key=visits.get)}"
        )


def play(black, white):
    board = GomokuBoard()
    for player in (black, white):
        if hasattr(player, "reset"):
            player.reset()
        if hasattr(player, "mcts"):
            player.mcts.reset_root()
    players = {1: black, 2: white}
    while not board.is_terminal():
        action = players[board.current_player].get_action(board)
        board.apply_move(*action)
        for player in (black, white):
            if hasattr(player, "mcts"):
                player.mcts.update_with_move(action)
    return (board.get_winner() or 0), board.get_num_moves()


def versus_random(games=20, sims=200):
    print(f"\n== MCTS (uniform prior, value 0, {sims} sims) vs random, {games // 2} per colour ==")
    for label, cls in VARIANTS:
        random.seed(1)
        np.random.seed(1)
        wins = losses = draws = 0
        lengths = []
        for g in range(games):
            mcts_player = MCTSPlayer(make_search(cls, sims), temperature=0.0)
            random_player = RandomPlayer(0)
            if g % 2 == 0:
                result, n_moves = play(mcts_player, random_player)
                mine = 1
            else:
                result, n_moves = play(random_player, mcts_player)
                mine = 2
            lengths.append(n_moves)
            if result == 0:
                draws += 1
            elif result == mine:
                wins += 1
            else:
                losses += 1
        print(
            f"  {label:10s}: W-L-D = {wins}-{losses}-{draws}"
            f"   mean game length = {np.mean(lengths):.1f} plies"
        )


if __name__ == "__main__":
    tactical_probe()
    versus_random()
