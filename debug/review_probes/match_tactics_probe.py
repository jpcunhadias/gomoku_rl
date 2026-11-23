"""
In the games the final models actually played, how often did they miss a one-move win or a
single forced block?

Unlike tactics_by_stage_probe.py this runs no search: it reads the moves recorded in the
rating-match result files and checks each position against the rules. So it describes the
agent as it played (400 simulations, keeping its tree between moves).

Counts are per position, not per game: a win left on the board for three moves counts three
times, and a missed win is often still won later.

Usage (from the project root):
  uv run python debug/review_probes/match_tactics_probe.py RESULTS_DIR [--models 108,208,308]

RESULTS_DIR holds roundrobin/ as copied from the baseline run. The model numbers are the ones
in the checkpoint file names: 208 is seed 2, cycle 8.
"""

import argparse
import glob
import json
import os
import re
import sys
from collections import Counter

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from demo.engine import board_from_moves, winning_moves  # noqa: E402


def cycle_number(spec):
    match = re.search(r"cycle(\d+)_", os.path.basename(spec))
    return int(match.group(1)) if match else None


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("results_dir")
    ap.add_argument("--models", default="108,208,308")
    ap.add_argument("--first-ply", type=int, default=6)
    args = ap.parse_args()
    wanted = [int(m) for m in args.models.split(",")]

    counts = Counter()
    for path in sorted(glob.glob(os.path.join(args.results_dir, "roundrobin", "*.json"))):
        with open(path) as f:
            result = json.load(f)
        candidate, baseline = cycle_number(result["candidate"]), cycle_number(result["baseline"])
        if candidate not in wanted and baseline not in wanted:
            continue
        for game in result.get("game_records") or []:
            board = board_from_moves([])
            for ply, move in enumerate(tuple(m) for m in game["moves"]):
                mover = board.current_player
                who = candidate if mover == game["candidate_color"] else baseline
                if who in wanted and ply >= args.first_ply:
                    wins = winning_moves(board, mover)
                    if wins:
                        counts[(who, "win", move in wins)] += 1
                    else:
                        blocks = winning_moves(board, 3 - mover)
                        if len(blocks) == 1:
                            counts[(who, "block", move in blocks)] += 1
                board.apply_move(*move)

    for who in wanted:
        print(f"seed {who // 100}, cycle {who % 100}:")
        for kind, label in (("win", "one-move win"), ("block", "single forced block")):
            made, missed = counts[(who, kind, True)], counts[(who, kind, False)]
            total = made + missed
            share = 100 * missed / total if total else 0.0
            print(f"  {label}: played in {made} of {total}, missed {missed} ({share:.1f}%)")


if __name__ == "__main__":
    main()
