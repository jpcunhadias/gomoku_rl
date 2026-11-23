"""The forced-win solver: every answer checked against the rules by code that does not share it.

Three kinds of check:

- a brute-force search over *all* moves (not only fours) on small boards, which must agree
  with the solver exactly for wins within two moves, where every win is a win by fours;
- a proof checker that replays a reported line and confirms that each defender reply was the
  only one that did not lose at once, and that the line ends in five;
- hand-checkable positions from real games, drawn as diagrams.
"""

import random

import pytest

from game.gomoku import GomokuBoard
from game.threats import (
    _lines,
    forced_win,
    position_facts,
    stopping_moves,
    winning_squares,
)

X, O = 1, 2  # noqa: E741 (the two colours as they appear in the diagrams)
COLUMNS = "ABCDEFGH"


def board_from_diagram(rows: list[str], to_move: int) -> GomokuBoard:
    """Rows from the top of the board (rank 8) down: '.' empty, 'X' black, 'O' white."""
    board = GomokuBoard(board_size=len(rows))
    for r, row in enumerate(rows):
        for c, ch in enumerate(row):
            board.board[r, c] = ".XO".index(ch)
    board.current_player = to_move
    return board


def square(name: str, size: int = 8) -> tuple[int, int]:
    return size - int(name[1:]), COLUMNS.index(name[0])


def names(moves) -> list[str]:
    return [f"{COLUMNS[c]}{8 - r}" for r, c in moves]


def random_position(rng: random.Random, size: int, stones: int) -> GomokuBoard | None:
    """Random legal play up to ``stones`` stones; None if the game ends first."""
    board = GomokuBoard(board_size=size)
    for _ in range(stones):
        board.apply_move(*rng.choice(board.get_legal_moves()))
        if board.is_terminal():
            return None
    return board


def positions(seed: int, count: int, size: int, low: int, high: int) -> list[GomokuBoard]:
    rng, found = random.Random(seed), []
    while len(found) < count:
        board = random_position(rng, size, rng.randint(low, high))
        if board is not None:
            found.append(board)
    return found


# --------------------------------------------------------------------------- independent rules


def wins_now(board: GomokuBoard, player: int) -> list[tuple[int, int]]:
    """Squares where ``player`` completes a line, by trying each one with the board's own rules."""
    found = []
    for move in board.get_legal_moves():
        trial = board.clone()
        trial.current_player = player
        trial.apply_move(*move)
        if trial.check_win()[0]:
            found.append(move)
    return found


def brute_force_win_within_two(board: GomokuBoard) -> set[tuple[int, int]]:
    """First moves that win within two own moves against every reply. All moves considered."""
    me = board.current_player
    starts = set()
    for move in board.get_legal_moves():
        after = board.clone()
        after.apply_move(*move)
        if after.check_win()[0]:
            starts.add(move)
            continue
        replies = after.get_legal_moves()
        if not replies:
            continue
        every_reply_loses = True
        for reply in replies:
            answered = after.clone()
            answered.apply_move(*reply)
            if answered.check_win()[0] or not wins_now(answered, me):
                every_reply_loses = False
                break
        if every_reply_loses:
            starts.add(move)
    return starts


def check_proof(board: GomokuBoard, line) -> None:
    """Replay ``line`` and assert it is a forced win for the side to move."""
    state = board.clone()
    attacker, defender = state.current_player, 3 - state.current_player
    for i, move in enumerate(line):
        assert state.is_legal_move(*move), f"move {i + 1} is not legal"
        if i % 2 == 1:
            # Every other reply loses at once: it does not win, and the attacker then can.
            for other in state.get_legal_moves():
                if other == move:
                    continue
                trial = state.clone()
                trial.apply_move(*other)
                assert not trial.check_win()[0], f"defender wins with {other} instead"
                assert wins_now(trial, attacker), f"defender escapes with {other}"
        state.apply_move(*move)
        won, winner = state.check_win()
        if i == len(line) - 1:
            assert won and winner == attacker, "the line does not end in five"
        else:
            assert not won, f"the game ends early at move {i + 1}"
    assert defender != attacker


# --------------------------------------------------------------------------- tests


def test_lines_are_every_run_of_five():
    # 8x8: 32 horizontal, 32 vertical, 16 + 16 diagonal.
    assert len(_lines(8, 5)) == 96
    assert len(set(_lines(8, 5))) == 96
    assert len(_lines(6, 5)) == 2 * 12 + 2 * 4


def test_winning_squares_match_the_board_rules():
    for board in positions(seed=1, count=150, size=8, low=10, high=40):
        for player in (X, O):
            assert winning_squares(board, player) == wins_now(board, player)


def test_wins_within_two_moves_match_a_search_over_all_moves():
    """Within two moves every win is a win by fours, so here the solver must be complete."""
    boards = positions(seed=2, count=120, size=6, low=12, high=24)
    with_wins = 0
    for board in boards:
        expected = brute_force_win_within_two(board)
        found = forced_win(board, max_moves=2)
        assert (found is not None) == bool(expected)
        if found is None:
            continue
        with_wins += 1
        check_proof(board, found.line)
        immediate = wins_now(board, board.current_player)
        if immediate:
            # With a five available, only those squares are listed (other moves may also win
            # within two, by leaving that five in place and adding a threat).
            assert list(found.starts) == immediate and found.moves == 1
        else:
            assert set(found.starts) == expected
    assert 20 < with_wins < len(boards)  # both answers are exercised


def test_every_reported_line_is_a_proof():
    lengths = set()
    for board in positions(seed=3, count=400, size=8, low=14, high=34):
        found = forced_win(board)
        if found is not None:
            check_proof(board, found.line)
            assert found.line[0] in found.starts
            assert found.moves == (len(found.line) + 1) // 2 <= 5
            lengths.add(found.moves)
    assert {1, 2, 3} <= lengths


def test_the_reported_line_is_a_shortest_one():
    for board in positions(seed=4, count=200, size=8, low=14, high=34):
        found = forced_win(board)
        if found is not None and found.moves > 1:
            assert forced_win(board, max_moves=found.moves - 1) is None


def test_stopping_moves_are_exactly_the_moves_that_leave_no_win_within_two():
    """Checked against the all-moves search after every possible move."""
    checked = 0
    for board in positions(seed=5, count=400, size=6, low=12, high=22):
        me, opponent = board.current_player, 3 - board.current_player
        if wins_now(board, me) or wins_now(board, opponent):
            continue
        if forced_win(board, opponent, max_moves=2) is None:
            continue
        checked += 1
        stops = set(stopping_moves(board, max_moves=2))
        for move in board.get_legal_moves():
            after = board.clone()
            after.apply_move(*move)
            loses = not after.check_win()[0] and bool(brute_force_win_within_two(after))
            assert (move not in stops) == loses, move
    assert checked > 10


def test_facts_follow_a_fixed_order_of_precedence():
    # Black can win now at E5 although White also threatens to win at H1.
    win_beats_block = [
        "........",
        "........",
        "........",
        "XXXX....",
        "........",
        "........",
        "........",
        "OOOO....",
    ]
    facts = position_facts(board_from_diagram(win_beats_block, X))
    assert facts.kind == "win" and names(facts.squares) == ["E5"]
    facts = position_facts(board_from_diagram(win_beats_block, O))
    assert facts.kind == "win" and names(facts.squares) == ["E1"]

    open_four = [
        "........",
        "........",
        "........",
        ".XXXX...",
        "........",
        "........",
        "........",
        "OO......",
    ]
    facts = position_facts(board_from_diagram(open_four, O))
    assert facts.kind == "lost" and names(facts.squares) == ["A5", "F5"]

    one_threat = [
        "........",
        "........",
        "........",
        "OXXXX...",
        "........",
        "........",
        "........",
        "OO......",
    ]
    facts = position_facts(board_from_diagram(one_threat, O))
    assert facts.kind == "block" and names(facts.squares) == ["F5"]

    empty = GomokuBoard()
    assert position_facts(empty).kind == "none"


# Real positions from the rating matches (seed 2 cycle 8 against cycles 2 and 3).

OPEN_THREE = [  # c208_vs_c202 game 0, 11 moves: White to move
    "........",
    "........",
    "........",
    "OXXXXO..",
    "...XO...",
    "...X.OO.",
    "........",
    "........",
]

ONE_ANSWER = [  # c208_vs_c202 game 2, 11 moves: White to move
    "........",
    "..X.....",
    "...XO...",
    "...XO...",
    "...XXO..",
    "..OO.X..",
    "........",
    "........",
]

NO_ANSWER = [  # c208_vs_c202 game 81, 12 moves: Black to move
    "........",
    "..X.....",
    "........",
    "OXXXXO..",
    "....XO..",
    "..O.OO..",
    "........",
    "........",
]

WIN_IN_FOUR = [  # c208_vs_c203 game 1, 20 moves: Black to move
    "..X.....",
    "..O.O...",
    "..O.XO..",
    "..OXX...",
    "..OXX...",
    ".OXXXXO.",
    "...OO...",
    "........",
]

WIN_IN_THREE = [  # c208_vs_c203 game 65, 26 moves: Black to move
    "..X.....",
    "..O.OO..",
    "..OXOO..",
    "..OXX...",
    "..OXXXXO",
    "..XOX.O.",
    ".X..XX..",
    "O...O...",
]


def test_an_open_three_must_be_closed_at_one_end():
    board = board_from_diagram(OPEN_THREE, O)
    facts = position_facts(board)
    # Black's D5-D4-D3 is open at both ends: D6 or D2 makes an open four.
    assert facts.kind == "defend" and facts.moves == 2
    assert sorted(names(facts.squares)) == ["D2", "D6"]
    check_proof(board_from_diagram(OPEN_THREE, X), facts.line)


def test_a_threat_with_one_answer():
    facts = position_facts(board_from_diagram(ONE_ANSWER, O))
    assert facts.kind == "defend" and names(facts.squares) == ["C6"]


def test_a_threat_with_no_answer():
    facts = position_facts(board_from_diagram(NO_ANSWER, X))
    assert facts.kind == "defend" and facts.squares == ()
    check_proof(board_from_diagram(NO_ANSWER, O), facts.line)


@pytest.mark.parametrize(
    "rows, moves, first",
    [(WIN_IN_THREE, 3, ["D2"]), (WIN_IN_FOUR, 4, ["A1", "B2", "D7", "G2", "H1"])],
    ids=["three", "four"],
)
def test_longer_forced_wins(rows, moves, first):
    board = board_from_diagram(rows, X)
    facts = position_facts(board)
    assert facts.kind == "forced_win" and facts.moves == moves
    assert sorted(names(facts.squares)) == first
    check_proof(board, facts.line)
    assert forced_win(board, max_moves=moves - 1) is None


def test_the_board_given_is_left_as_it_was():
    board = board_from_diagram(WIN_IN_FOUR, X)
    before = board.board.copy()
    position_facts(board)
    stopping_moves(board_from_diagram(ONE_ANSWER, O))
    assert (board.board == before).all() and board.current_player == X


# --------------------------------------------------------------------------- answer key


def evidence_names(rows, to_move):
    return sorted(names(position_facts(board_from_diagram(rows, to_move)).evidence))


def test_evidence_is_the_stones_the_threat_is_made_of():
    # Black's open three D5-D4-D3, the stones both of White's answers are about.
    assert evidence_names(OPEN_THREE, O) == ["D3", "D4", "D5"]
    # F2 builds on F5-F4-F3; D2 then makes two threats with E2 and G2 (and F2, played in the
    # line, so not evidence). The "forced win in three moves" example of the demo page.
    rows = [
        "........",
        "........",
        "..O..O..",
        ".OXXXXO.",
        "..OXXXO.",
        "..OOOX..",
        "....X.X.",
        ".......O",
    ]
    facts = position_facts(board_from_diagram(rows, X))
    assert facts.kind == "forced_win" and names(facts.line)[0] == "F2"
    assert sorted(names(facts.evidence)) == ["E2", "F3", "F4", "F5", "G2"]
    # A single threat: the four stones of the run the block square completes.
    one_threat = [
        "........",
        "........",
        "........",
        "OXXXX...",
        "........",
        "........",
        "........",
        "OO......",
    ]
    assert evidence_names(one_threat, O) == ["B5", "C5", "D5", "E5"]
    assert position_facts(GomokuBoard()).evidence == ()


def without(board: GomokuBoard, stones) -> GomokuBoard:
    stripped = board.clone()
    for r, c in stones:
        stripped.board[r, c] = 0
    return stripped


def test_without_its_evidence_a_threat_is_gone():
    """Checked with the board's own rules, not the solver."""
    checked = {"win": 0, "block": 0, "forced_win": 0, "defend": 0}
    for board in positions(seed=6, count=500, size=8, low=14, high=34):
        facts = position_facts(board)
        if facts.kind not in checked:
            continue
        me = board.current_player
        attacker = me if facts.kind in ("win", "forced_win") else 3 - me
        colours = {int(board.board[r, c]) for r, c in facts.evidence}
        assert facts.evidence and colours == {attacker}
        stripped = without(board, facts.evidence)
        if facts.kind in ("win", "block"):
            assert not set(facts.squares) & set(wins_now(stripped, attacker))
        else:
            # The reported line no longer proves anything once its stones are gone.
            if facts.kind == "defend":
                stripped.current_player = attacker
            with pytest.raises(AssertionError):
                check_proof(stripped, facts.line)
        checked[facts.kind] += 1
    assert all(count >= 5 for count in checked.values()), checked
