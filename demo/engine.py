"""What the agent used to pick a move, read straight out of it.

For one position this gives the three things the agent's choice is made of:

- the **prior**: the network's policy over the legal moves, before any search;
- the **search**: how many of the simulations went through each move, and the value the
  search ended up giving it;
- the **expected line**: the most-searched move, then the most-searched reply to it, and so on.

None of this is an attribution computed after the fact. These are the numbers the move is
chosen from (the agent plays the most-searched move), so they cannot disagree with what the
agent does. Whether they are *good* is a different question, which is why ``winning_moves``
is here too: facts about the position that follow from the rules alone, to hold the agent's
view against.

The search runs in steps so a caller can show it while it is still running.
"""

from collections.abc import Iterator, Sequence
from dataclasses import dataclass

import numpy as np

from game.gomoku import GomokuBoard
from game.threats import winning_squares
from mcts.mcts import MCTS

BLACK, WHITE = 1, 2
Move = tuple[int, int]
COLUMNS = "ABCDEFGHJKLMNOPQRST"  # no I, as on a Go board


def move_name(move: Move, board_size: int = 8) -> str:
    """(row, col) as a square name: columns A.. from the left, rows 1.. from the bottom."""
    row, col = move
    return f"{COLUMNS[col]}{board_size - row}"


def parse_move(name: str, board_size: int = 8) -> Move:
    """Inverse of :func:`move_name`. Raises ValueError for anything off the board."""
    name = name.strip().upper()
    if len(name) < 2 or name[0] not in COLUMNS[:board_size] or not name[1:].isdigit():
        raise ValueError(f"not a square on a {board_size}x{board_size} board: {name!r}")
    row = board_size - int(name[1:])
    if not 0 <= row < board_size:
        raise ValueError(f"not a square on a {board_size}x{board_size} board: {name!r}")
    return row, COLUMNS.index(name[0])


def board_from_moves(moves: Sequence[Move], board_size: int = 8) -> GomokuBoard:
    """The position after ``moves``, Black first. Raises ValueError on an illegal sequence."""
    board = GomokuBoard(board_size=board_size)
    for ply, (row, col) in enumerate(moves):
        if board.is_terminal():
            raise ValueError(f"move {ply + 1} comes after the game has ended")
        board.apply_move(int(row), int(col))
    return board


def game_result(board: GomokuBoard) -> str | None:
    """'black', 'white' or 'draw' once the game is over, otherwise None."""
    won, winner = board.check_win()
    if won:
        return "black" if winner == BLACK else "white"
    return "draw" if board.check_draw() else None


def winning_moves(board: GomokuBoard, player: int) -> list[Move]:
    """Empty squares where ``player`` would complete a line by playing there now.

    For the side to move these are wins on the spot; for the other side they are the squares
    that have to be blocked. This comes from the rules only, with no model involved. Deeper
    facts (wins forced by a chain of fours) are in :mod:`game.threats`.
    """
    return winning_squares(board, player)


@dataclass(frozen=True)
class Snapshot:
    """The agent's view of one position after ``simulations`` of ``budget`` simulations.

    Values are from the point of view of the side to move, in [-1, 1]: +1 is a certain win.
    They are the network's own scale, not probabilities.
    """

    to_move: int
    simulations: int
    budget: int
    prior: np.ndarray  # [size, size], sums to 1 over the empty squares
    visits: np.ndarray  # [size, size] simulations that went through each move
    move_value: np.ndarray  # [size, size] the search's value of each move, NaN if unvisited
    net_value: float  # the network's value of the position, no search
    search_value: float | None  # the search's value of the position, None before it starts
    line: tuple[Move, ...]  # most-searched move, most-searched reply, ...
    tree: dict | None = None  # the busiest part of the search tree, see Analysis.tree

    @property
    def done(self) -> bool:
        return self.simulations >= self.budget

    @property
    def visit_share(self) -> np.ndarray:
        total = self.visits.sum()
        return self.visits / total if total else np.zeros_like(self.prior)

    @property
    def first_guess(self) -> Move:
        """The move the network alone would pick."""
        return _argmax_move(self.prior)

    @property
    def choice(self) -> Move | None:
        """The most-searched move so far (what the agent plays when the search ends)."""
        return self.line[0] if self.line else None

    def candidates(self, top: int = 5) -> list[dict]:
        """The ``top`` moves by search visits (by prior where visits tie), as plain dicts."""
        share = self.visit_share
        order = sorted(
            zip(*np.nonzero(self.prior > 0), strict=True),
            key=lambda m: (-self.visits[m], -self.prior[m]),
        )
        return [
            {
                "move": (int(m[0]), int(m[1])),
                "prior": float(self.prior[m]),
                "visits": int(self.visits[m]),
                "visit_share": float(share[m]),
                "value": None if np.isnan(self.move_value[m]) else float(self.move_value[m]),
            }
            for m in order[:top]
        ]


def _argmax_move(grid: np.ndarray) -> Move:
    row, col = np.unravel_index(int(np.argmax(grid)), grid.shape)
    return int(row), int(col)


def value_for_black(value: float | None, to_move: int) -> float | None:
    """Turn a value for the side to move into one for Black (+1 Black wins, -1 White wins)."""
    if value is None:
        return None
    return value if to_move == BLACK else -value


class Analysis:
    """A search of one position that can be advanced a few simulations at a time.

    It is the same search the agent runs in a match (same tree code, exploration constant
    1.5, no noise), started from an empty tree. In a match the agent also keeps the part of
    its previous search that still applies, so there it has usually seen a little more.
    """

    def __init__(
        self,
        evaluator,
        moves: Sequence[Move],
        simulations: int = 400,
        c_puct: float = 1.5,
        min_line_visits: int | None = None,
        max_line_length: int = 6,
    ) -> None:
        self.board = board_from_moves(moves)
        if self.board.is_terminal():
            raise ValueError("the game is over: there is no move to analyse")
        if simulations < 1:
            raise ValueError("simulations must be at least 1")
        self.budget = int(simulations)
        # A reply the search looked at only a handful of times is noise, not an expectation.
        self.min_line_visits = (
            max(3, self.budget // 50) if min_line_visits is None else int(min_line_visits)
        )
        self.max_line_length = max_line_length
        self.mcts = MCTS(evaluator, c_puct=c_puct, n_simulations=self.budget, use_rave=False)

        size = self.board.board_size
        priors, self.net_value = evaluator(self.board)
        self.prior = np.zeros((size, size), dtype=np.float64)
        for (row, col), p in priors:
            self.prior[row, col] = p
        self.simulations = 0

    def step(self, n: int) -> Snapshot:
        """Run up to ``n`` more simulations (never past the budget) and return the view."""
        for _ in range(min(int(n), self.budget - self.simulations)):
            self.mcts.run_simulation(self.mcts.root, self.board)
            self.simulations += 1
        return self.snapshot()

    def snapshot(self) -> Snapshot:
        size = self.board.board_size
        visits = np.zeros((size, size), dtype=np.int64)
        move_value = np.full((size, size), np.nan)
        root = self.mcts.root
        for (row, col), child in root.children.items():
            visits[row, col] = child.n_visits
            if child.n_visits:
                # A child's Q is kept for the player who moves next there (the opponent),
                # so the value of the move to the player choosing it is the negation.
                move_value[row, col] = -child.Q
        return Snapshot(
            to_move=int(self.board.current_player),
            simulations=self.simulations,
            budget=self.budget,
            prior=self.prior.copy(),
            visits=visits,
            move_value=move_value,
            net_value=float(self.net_value),
            search_value=float(root.Q) if root.n_visits else None,
            line=self._line(),
            tree=self.tree(),
        )

    def tree(
        self,
        depth: int = 4,
        widths: tuple[int, ...] = (5, 3, 2, 2),
        min_share: float = 0.02,
        rest_share: float = 0.05,
    ) -> dict:
        """The busiest part of the search tree, as nested dicts, for drawing.

        The root is ``{"visits", "children"}`` with ``visits`` the simulations so far. Every
        other node is ``{"move", "visits", "value", "prior", "children"}``, where ``value`` is
        the search's value of the move for the player who made it (+1 a sure win, the sign
        convention of the candidate table). At depth ``d`` (0 = the root's children) a node
        keeps at most ``widths[d]`` children, most visited first, and only those with at
        least ``min_share`` of the budget (and at least 2 visits). Children left out are
        summed into one last entry ``{"rest": how many, "visits": their visits}``, but only
        when together they got at least ``rest_share`` of the simulations so far: smaller
        remainders would add rows without adding information.
        """
        threshold = max(2, int(min_share * self.budget))
        rest_threshold = max(threshold, rest_share * self.simulations)

        def walk(node, level: int) -> list[dict]:
            if level >= depth or not node.children:
                return []
            ranked = sorted(node.children.items(), key=lambda kv: (-kv[1].n_visits, -kv[1].P))
            width = widths[min(level, len(widths) - 1)]
            kept = [(move, child) for move, child in ranked[:width] if child.n_visits >= threshold]
            rest = [child for _, child in ranked[len(kept) :] if child.n_visits]
            entries: list[dict] = [
                {
                    "move": [int(move[0]), int(move[1])],
                    "visits": int(child.n_visits),
                    "value": round(-float(child.Q), 3),
                    "prior": round(float(child.P), 4),
                    "children": walk(child, level + 1),
                }
                for move, child in kept
            ]
            if rest and sum(c.n_visits for c in rest) >= rest_threshold:
                entries.append({"rest": len(rest), "visits": int(sum(c.n_visits for c in rest))})
            return entries

        return {"visits": self.simulations, "children": walk(self.mcts.root, 0)}

    def _line(self) -> tuple[Move, ...]:
        line: list[Move] = []
        node = self.mcts.root
        while node.children and len(line) < self.max_line_length:
            move, child = max(node.children.items(), key=lambda kv: (kv[1].n_visits, kv[1].P))
            # The first move is always reported once anything has been searched: it is the
            # agent's choice. Further moves need enough visits to mean something.
            if child.n_visits == 0 or (line and child.n_visits < self.min_line_visits):
                break
            line.append((int(move[0]), int(move[1])))
            node = child
        return tuple(line)


def analyse(
    evaluator, moves: Sequence[Move], simulations: int = 400, chunk: int = 25, **options
) -> Iterator[Snapshot]:
    """Yield the view before any search, then after every ``chunk`` simulations."""
    analysis = Analysis(evaluator, moves, simulations, **options)
    yield analysis.snapshot()
    while analysis.simulations < analysis.budget:
        yield analysis.step(chunk)
