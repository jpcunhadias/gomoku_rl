"""
Facts about a Gomoku position that follow from the rules alone: no model involved.

The solver here finds **wins forced by a chain of fours**. A four is a move that leaves its
player one move from five, so the opponent must block that square at once (or win first).
A chain of fours leaves the opponent no choice at any step, which makes it exact and cheap to
search. It ends when a four creates two winning squares at once, or when a five is played.

That is all it knows. Threats built with open threes (where the opponent has several ways to
respond) are outside it, so "no forced win" here means "none made only of fours, within the
move limit", not "no forced win at all". Everything it does report is certain: each line is
a proof, checked move by move in tests/test_threats.py.

Rules are this project's (game/gomoku.py): five or more in a row wins, no other restrictions.

Move counts are the attacker's own moves including the final five: a five on the board now
is a win in 1, a move that makes two fours at once is a win in 2.
"""

from dataclasses import dataclass
from functools import cache

from game.gomoku import GomokuBoard

Move = tuple[int, int]
DEFAULT_MAX_MOVES = 5


@cache
def _lines(size: int, length: int) -> tuple[tuple[int, ...], ...]:
    """Every run of ``length`` squares in a row, column or diagonal, as flat indices."""
    lines = []
    for row in range(size):
        for col in range(size):
            for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
                end_row, end_col = row + dr * (length - 1), col + dc * (length - 1)
                if 0 <= end_row < size and 0 <= end_col < size:
                    lines.append(tuple((row + dr * k) * size + col + dc * k for k in range(length)))
    return tuple(lines)


class _Position:
    """A flat copy of a board that the search places and removes stones on."""

    def __init__(self, board: GomokuBoard) -> None:
        self.size = board.board_size
        self.cells = [int(v) for v in board.board.ravel()]
        self.lines = _lines(self.size, board.n_in_row)
        self.need = board.n_in_row

    def move(self, index: int) -> Move:
        return divmod(index, self.size)

    def winning_squares(self, player: int) -> set[int]:
        """Empty squares where ``player`` would complete a line by playing there."""
        cells, found = self.cells, set()
        for line in self.lines:
            empty, own = -1, 0
            for i in line:
                v = cells[i]
                if v == player:
                    own += 1
                elif v == 0:
                    if empty >= 0:
                        break
                    empty = i
                else:
                    break
            else:
                if own == self.need - 1 and empty >= 0:
                    found.add(empty)
        return found

    def four_candidates(self, player: int) -> set[int]:
        """Empty squares that would give ``player`` a four (a line one move from five)."""
        cells, found = self.cells, set()
        for line in self.lines:
            own, empties = 0, []
            for i in line:
                v = cells[i]
                if v == player:
                    own += 1
                elif v == 0:
                    empties.append(i)
                else:
                    break
            else:
                if own == self.need - 2:
                    found.update(empties)
        return found

    def win_within(self, player: int, moves: int) -> list[int] | None:
        """A forced line for ``player`` (to move) of at most ``moves`` own moves, or None.

        The line alternates attacker and forced reply and ends with the attacker's five.
        """
        wins = self.winning_squares(player)
        if wins:
            return [min(wins)]
        if moves < 2:
            return None
        opponent = 3 - player
        cells = self.cells
        for square in sorted(self.four_candidates(player)):
            cells[square] = player
            line = self._after_four(player, opponent, square, moves)
            cells[square] = 0
            if line is not None:
                return line
        return None

    def _after_four(self, player: int, opponent: int, square: int, moves: int):
        """With ``square`` just played as a four: the rest of a forced line, or None."""
        if self.winning_squares(opponent):
            return None  # the opponent wins first
        threats = self.winning_squares(player)
        if len(threats) >= 2:
            reply = min(threats)  # any reply; another threat is left
            self.cells[reply] = opponent
            finish = min(self.winning_squares(player))
            self.cells[reply] = 0
            return [square, reply, finish]
        (reply,) = threats
        self.cells[reply] = opponent
        rest = self.win_within(player, moves - 1)
        self.cells[reply] = 0
        return None if rest is None else [square, reply, *rest]

    def winning_starts(self, player: int, moves: int) -> list[int]:
        """Every first move of a forced line of at most ``moves`` own moves."""
        wins = self.winning_squares(player)
        if wins:
            return sorted(wins)
        if moves < 2:
            return []
        opponent, cells, starts = 3 - player, self.cells, []
        for square in sorted(self.four_candidates(player)):
            cells[square] = player
            if self._after_four(player, opponent, square, moves) is not None:
                starts.append(square)
            cells[square] = 0
        return starts


@dataclass(frozen=True)
class ForcedWin:
    """A win the player to move can force with fours.

    ``line`` alternates the attacker's moves and the defender's only replies, and ends with
    the attacker's five. ``starts`` are all the first moves that force a win within the limit
    the search was given (the line is one of the shortest). When the player can complete five
    at once, ``starts`` lists only those squares.
    """

    line: tuple[Move, ...]
    starts: tuple[Move, ...]

    @property
    def moves(self) -> int:
        """The attacker's own moves, the final five included."""
        return (len(self.line) + 1) // 2


def winning_squares(board: GomokuBoard, player: int) -> list[Move]:
    """Squares where ``player`` would complete five by playing there now."""
    position = _Position(board)
    return [position.move(i) for i in sorted(position.winning_squares(player))]


def forced_win(
    board: GomokuBoard, player: int | None = None, max_moves: int = DEFAULT_MAX_MOVES
) -> ForcedWin | None:
    """The shortest win by fours for ``player`` moving now, if one exists within ``max_moves``.

    ``player`` defaults to the side to move. Asking about the other side answers "what would
    it have if it were its turn", which is how a threat against the side to move is found.
    """
    player = board.current_player if player is None else player
    position = _Position(board)
    for moves in range(1, max_moves + 1):
        line = position.win_within(player, moves)
        if line is not None:
            starts = position.winning_starts(player, max_moves)
            return ForcedWin(
                line=tuple(position.move(i) for i in line),
                starts=tuple(position.move(i) for i in starts),
            )
    return None


def stopping_moves(board: GomokuBoard, max_moves: int = DEFAULT_MAX_MOVES) -> list[Move]:
    """Moves for the side to move after which the opponent has no win by fours in reach.

    Only meaningful when the opponent has one (see :func:`forced_win`). A move that wins on
    the spot counts as stopping it. An empty list means every move loses to fours.
    """
    me = board.current_player
    opponent = 3 - me
    position = _Position(board)
    cells, stops = position.cells, []
    for square in range(len(cells)):
        if cells[square]:
            continue
        cells[square] = me
        if square in _completed(position, me, square) or (
            position.win_within(opponent, max_moves) is None
        ):
            stops.append(position.move(square))
        cells[square] = 0
    return stops


def _completed(position: _Position, player: int, square: int) -> set[int]:
    """``{square}`` if the stone just placed there completes a line for ``player``."""
    for line in position.lines:
        if square in line and all(position.cells[i] == player for i in line):
            return {square}
    return set()


@dataclass(frozen=True)
class Facts:
    """What the rules settle about a position, for the side to move.

    ``kind`` is one of:

    - ``"win"``: it can complete five now (``squares`` are where);
    - ``"lost"``: the opponent has two or more winning squares; one move cannot block both;
    - ``"block"``: the opponent has exactly one winning square, which must be blocked;
    - ``"forced_win"``: it can force a win with fours (``squares`` start one, ``line`` is a
      shortest one, ``moves`` its length);
    - ``"defend"``: the opponent could force a win with fours if it were its turn
      (``line``), and ``squares`` are the moves that stop it; empty if none does;
    - ``"none"``: nothing forced, as far as fours within the limit go.
    """

    kind: str
    squares: tuple[Move, ...] = ()
    line: tuple[Move, ...] = ()
    moves: int | None = None


def position_facts(board: GomokuBoard, max_moves: int = DEFAULT_MAX_MOVES) -> Facts:
    """Classify a position (see :class:`Facts`). The game must not be over."""
    me = board.current_player
    opponent = 3 - me
    own_wins = winning_squares(board, me)
    if own_wins:
        return Facts("win", squares=tuple(own_wins), moves=1)
    threats = winning_squares(board, opponent)
    if len(threats) >= 2:
        return Facts("lost", squares=tuple(threats))
    if threats:
        return Facts("block", squares=tuple(threats))
    mine = forced_win(board, me, max_moves)
    if mine is not None:
        return Facts("forced_win", squares=mine.starts, line=mine.line, moves=mine.moves)
    theirs = forced_win(board, opponent, max_moves)
    if theirs is not None:
        return Facts(
            "defend",
            squares=tuple(stopping_moves(board, max_moves)),
            line=theirs.line,
            moves=theirs.moves,
        )
    return Facts("none")
