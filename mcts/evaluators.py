import random
from typing import Any

import torch

from game.encoder import board_to_tensor
from game.gomoku import GomokuBoard
from model.policy_value_net import PolicyValueNet


class NeuralEvaluator:
    """Callable wrapper that evaluates boards using a policy-value network."""

    def __init__(
        self, model: PolicyValueNet, device: str = "cpu", value_scale: float = 1.0
    ) -> None:
        self.model = model.to(device)
        self.device = device
        # Multiplies the network's value before the search uses it. 1.0 leaves it alone.
        # Below 1 makes the search trust the value head less against results it finds
        # itself (a win or loss inside the tree is always exactly +-1) and against the
        # policy prior. For testing whether an overconfident value head costs strength.
        self.value_scale = float(value_scale)
        self.model.eval()

    def __call__(self, board: Any) -> tuple[list[tuple[Any, float]], float]:
        tensor_input = board_to_tensor(board, board.current_player).unsqueeze(0).to(self.device)

        with torch.no_grad():
            policy_logits, value = self.model(tensor_input)
            # flat softmax once
            flat = torch.softmax(policy_logits.view(-1), dim=0).cpu().numpy()
            value = float(value.view(-1).item()) * self.value_scale

        # mask to LEGAL, then renormalize
        legal_moves = board.get_legal_moves()  # [(r,c), ...]
        if not legal_moves:
            return [], value

        legal_probs = [float(flat[r * board.board_size + c]) for (r, c) in legal_moves]
        s = sum(legal_probs)
        if s <= 1e-12:
            # uniform fallback if all tiny/zero
            legal_probs = [1.0 / len(legal_moves)] * len(legal_moves)
        else:
            legal_probs = [p / s for p in legal_probs]

        action_priors = list(zip(legal_moves, legal_probs, strict=True))
        return action_priors, value


class UniformEvaluator:
    """No knowledge at all: uniform priors over legal moves and a value of zero.

    Search with this evaluator only knows what it finds itself - wins and losses that fall
    inside its tree. That makes it the natural yardstick for a trained network: same search,
    same budget, no network.
    """

    def __call__(self, board: Any) -> tuple[list[tuple[Any, float]], float]:
        legal_moves = board.get_legal_moves()
        if not legal_moves:
            return [], 0.0
        prob = 1.0 / len(legal_moves)
        return [(move, prob) for move in legal_moves], 0.0


class ThreatRolloutEvaluator:
    """
    Evaluator for Pure MCTS that combines threat-based heuristics with ε-greedy rollouts.

    - Early game: uses threat heuristic directly.
    - Mid-to-late game: uses ε-greedy rollouts.
    - Always returns uniform priors and scalar value.
    """

    def __init__(self, rollout_depth: int = 20, num_rollouts: int = 2, epsilon: float = 0.1):
        self.rollout_depth = rollout_depth
        self.num_rollouts = num_rollouts
        self.epsilon = epsilon

    def __call__(self, board: GomokuBoard) -> tuple[list[tuple[Any, float]], float]:
        legal_moves = board.get_legal_moves()
        if not legal_moves:
            return [], 0.0

        # Uniform priors over legal moves
        prior = [(move, 1.0 / len(legal_moves)) for move in legal_moves]

        if board.is_terminal():
            return prior, self._terminal_value(board, board.current_player)

        move_count = board.get_num_moves()
        h = self._threat_score(board)
        r = self._rollout_value(board)
        alpha = 0.5 if move_count < 10 else 0.3  # more weight on heuristic early

        return prior, alpha * h + (1 - alpha) * r

    def _terminal_value(self, board: GomokuBoard, perspective: int) -> float:
        """Result of a finished game as seen by ``perspective`` (player 1 or 2).

        MCTS expects every value from the side to move at the evaluated position. This used
        to be reported from player 1's side regardless, which is the wrong sign whenever
        player 2 was the one to move.
        """
        winner = board.get_winner()
        if winner is None:
            return 0.0
        return 1.0 if winner == perspective else -1.0

    def _threat_score(self, board: GomokuBoard) -> float:
        """
        Heuristic based on detecting open three/four threats.
        Score is normalized between [-1, 1].
        """

        def count_patterns(player: int) -> float:
            patterns = {
                "XXXX_": 1.0,  # open four
                "_XXXX": 1.0,
                "_XXX_": 0.6,  # open three
                "XXX__": 0.4,
                "__XXX": 0.4,
                "_XX_": 0.2,  # weak threat
            }
            score = 0.0

            # Translate board cells to 'X' (own), 'O' (opponent) or '_' (empty). The empty
            # symbol has to be the one the patterns above use: it used to be '.', so no
            # pattern ever matched and this score was always zero.
            symbol_map = {0: "_", player: "X", 3 - player: "O"}  # 3 - player swaps 1↔2
            for line in board.iter_lines():
                s = "".join(symbol_map[cell] for cell in line)
                for pat, w in patterns.items():
                    score += w * s.count(pat)
            return score

        player = board.current_player
        own_score = count_patterns(player)
        opp_score = count_patterns(3 - player)
        diff = own_score - opp_score
        return max(min(diff / 10.0, 1.0), -1.0)

    def _rollout_policy(self, board: GomokuBoard) -> tuple[int, int]:
        legal_moves = board.get_legal_moves()
        if not legal_moves:
            return (-1, -1)
        if random.random() > self.epsilon:
            # Choose the move that leaves the mover best off. _threat_score is from the side
            # to move, which after the move is the opponent, hence the negation.
            best_move, best_val = None, -float("inf")
            for move in legal_moves:
                sim = board.clone()
                sim.apply_move(*move)
                val = -self._threat_score(sim)
                if val > best_val:
                    best_move, best_val = move, val
            return best_move if best_move is not None else (-1, -1)
        return random.choice(legal_moves)

    def _rollout_value(self, board: GomokuBoard) -> float:
        """Estimate value via ε-greedy rollout playouts, from the side to move at ``board``."""
        perspective = board.current_player
        results = []
        for _ in range(self.num_rollouts):
            sim = board.clone()
            for _ in range(self.rollout_depth):
                if sim.is_terminal():
                    break
                move = self._rollout_policy(sim)
                if move is None:
                    break
                sim.apply_move(*move)
            results.append(self._terminal_value(sim, perspective) if sim.is_terminal() else 0.0)
        return sum(results) / len(results)
