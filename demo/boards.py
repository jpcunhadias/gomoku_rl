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
            }
            for s in snapshots
        ],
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


def boards_payload(
    key: str,
    moves: Sequence[Move],
    models: Sequence[dict],
    panels: Sequence[dict],
    *,
    interactive: bool = False,
    animate: bool = False,
    compact: bool = False,
    wins: Sequence[Move] = (),
    blocks: Sequence[Move] = (),
) -> dict:
    """Everything board.js needs to draw ``panels`` for the position after ``moves``.

    Each panel names a model by index and says whether to show its ``"prior"`` or its
    ``"search"``. ``wins`` and ``blocks`` are squares marked on every panel: facts about
    the position, not a model's output.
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
        "wins": [list(m) for m in wins],
        "blocks": [list(m) for m in blocks],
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
