"""The board panels: what gets sent to the browser, and the component that draws it.

The drawing code is board.js and board.css next to this file. Everything it shows is built
here from :class:`demo.engine.Snapshot` objects, so this module is where the numbers on the
boards can be checked.
"""

import hashlib
import json
from collections.abc import Sequence
from functools import cache
from pathlib import Path

import numpy as np

from demo.engine import Move, Snapshot, board_from_moves
from game.threats import Facts

SIDE = {1: "Black", 2: "White"}

HERE = Path(__file__).resolve().parent
HTML = """
<div class="gd-root">
  <div class="gd-panels"></div>
  <div class="gd-progress" hidden>
    <button type="button">Replay the search</button>
    <input type="range" min="0" max="1" step="1" value="1" aria-label="Search progress">
    <span>Drag to see the search at an earlier point</span>
  </div>
  <div class="gd-tip" hidden></div>
  <div class="gd-live" aria-live="polite"></div>
</div>
"""


def model_payload(snapshots: Sequence[Snapshot]) -> dict:
    """One model's view of a position: its prior and the search at each recorded step."""
    first = snapshots[0]
    return {
        "budget": first.budget,
        "prior": [round(float(p), 4) for p in first.prior.ravel()],
        "first_guess": list(first.first_guess),
        "frames": [
            {
                "sims": s.simulations,
                "visits": [int(v) for v in s.visits.ravel()],
                "value": [
                    None if np.isnan(v) else round(float(v), 3) for v in s.move_value.ravel()
                ],
                "line": [list(m) for m in s.line],
                "tree": s.tree,
            }
            for s in snapshots
        ],
    }


def credit_panel(title: str, subtitle: str, credit, key: Sequence[Move]) -> dict:
    """A board showing how much each stone supports a move (an attribution map).

    ``credit`` is a [size, size] array; ``key`` are the stones the rules say the threat is
    built from, drawn with a dashed ring so the two can be compared at a glance.
    """
    return {
        "show": "credit",
        "model": 0,
        "title": title,
        "subtitle": subtitle,
        "credit": [round(float(v), 4) for v in np.asarray(credit).ravel()],
        "key": [[int(r), int(c)] for r, c in key],
    }


def empty_model(size: int = 8) -> dict:
    """A model entry with nothing in it, for showing a position that has no analysis."""
    cells = size * size
    return {
        "budget": 0,
        "prior": [0.0] * cells,
        "first_guess": None,
        "frames": [{"sims": 0, "visits": [0] * cells, "value": [None] * cells, "line": []}],
    }


# Above this many squares a set of moves that stop a threat is described, not marked: a board
# covered in marks says less than the sentence under it.
MAX_MARKED_STOPS = 8


def fact_marks(facts: Facts, to_move: int) -> list[dict]:
    """The squares :func:`game.threats.position_facts` names, as marks for the boards.

    Each mark has a short word drawn on the square and a line for its tooltip.
    """
    side, other = SIDE[to_move], SIDE[3 - to_move]

    def mark(move, word, tip):
        return {"square": [int(move[0]), int(move[1])], "word": word, "tip": tip}

    if facts.kind == "win":
        return [mark(m, "win", f"{side} wins by playing here") for m in facts.squares]
    if facts.kind == "block":
        return [mark(m, "block", f"{other} wins here unless it is blocked") for m in facts.squares]
    if facts.kind == "lost":
        tip = f"{other} wins here; one move cannot block both"
        return [mark(m, "threat", tip) for m in facts.squares]
    if facts.kind == "forced_win":
        tip = f"{side} can force a win with fours starting here"
        return [mark(m, "forced", tip) for m in facts.squares]
    if facts.kind == "defend" and 0 < len(facts.squares) <= MAX_MARKED_STOPS:
        tip = f"Stops {other}'s forced win with fours"
        return [mark(m, "stops", tip) for m in facts.squares]
    return []


def boards_payload(
    key: str,
    moves: Sequence[Move],
    models: Sequence[dict],
    panels: Sequence[dict],
    *,
    interactive: bool = False,
    animate: bool = False,
    compact: bool = False,
    marks: Sequence[dict] = (),
) -> dict:
    """Everything board.js needs to draw ``panels`` for the position after ``moves``.

    Each panel names a model by index and says whether to show its ``"prior"`` or its
    ``"search"``. ``marks`` are squares marked on every panel (see :func:`fact_marks`):
    facts about the position, not a model's output.
    """
    board = board_from_moves(moves)
    size = board.board_size
    stones = [
        [int(r), int(c), int(board.board[r, c])]
        for r in range(size)
        for c in range(size)
        if board.board[r, c]
    ]
    payload = {
        "key": key,
        "size": size,
        "stones": stones,
        "last": list(moves[-1]) if moves else None,
        "to_move": int(board.current_player),
        "models": list(models),
        "panels": list(panels),
        "interactive": bool(interactive),
        "animate": bool(animate),
        "compact": bool(compact),
        "marks": list(marks),
    }
    # The browser replays the search once per distinct analysis; this is how it tells.
    digest = hashlib.sha1(json.dumps(payload, sort_keys=True).encode()).hexdigest()
    payload["id"] = digest[:16]
    return payload


@cache
def _renderer():
    import streamlit as st

    return st.components.v2.component(
        "gomoku_demo_boards",
        html=HTML,
        css=(HERE / "board.css").read_text(),
        js=(HERE / "board.js").read_text(),
    )


def boards(payload: dict) -> Move | None:
    """Draw the panels. Returns the square a person just played on them, if any."""
    result = _renderer()(data=payload, key=payload["key"], on_played_change=lambda: None)
    played = result.played
    if not played:
        return None
    return int(played["row"]), int(played["col"])
