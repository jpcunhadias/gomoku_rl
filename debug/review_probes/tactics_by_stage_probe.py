"""
How often does each stage of training take a one-move win or make a forced block?

Samples positions from saved rating-match games and searches each with several checkpoints
of one seed, from an empty tree, the way the demo page does (demo/engine.py). It reports,
per checkpoint:

  - positions where the side to move can win at once: how often the search plays a winning
    square, and how often the network's first guess alone is one;
  - positions where the opponent threatens exactly one winning square: the same for blocking;
  - positions with neither: how often the search ends on a different square from the first
    guess.

It is also how the example positions in demo/examples.json were found (--list prints the
positions behind each count).

The positions come from games the last checkpoint itself played, so this is a description
of those games, not a controlled comparison between checkpoints.

Usage (from the project root):
  uv run python debug/review_probes/tactics_by_stage_probe.py RESULTS_DIR \
      [--seed 2] [--cycles 1,4,8] [--sims 400] [--wins 40] [--blocks 70] [--quiet 60] [--list]

RESULTS_DIR holds models/ and roundrobin/ as copied from the baseline run.
"""

import argparse
import glob
import json
import os
import random
import sys
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from demo.engine import Analysis, board_from_moves, move_name, winning_moves  # noqa: E402
from demo.models import load_evaluator  # noqa: E402


def collect(results_dir, seed, last_cycle, first_ply=6):
    """Every position from the last checkpoint's match games, grouped by what is forced."""
    number = seed * 100 + last_cycle
    files = sorted(
        path
        for path in glob.glob(os.path.join(results_dir, "roundrobin", "*.json"))
        if f"c{number}" in os.path.basename(path)
    )
    groups = {"win": [], "block": [], "quiet": []}
    for path in files:
        with open(path) as f:
            records = json.load(f).get("game_records") or []
        for game_index, game in enumerate(records):
            moves = [tuple(m) for m in game["moves"]]
            for ply in range(first_ply, len(moves)):
                board = board_from_moves(moves[:ply])
                mover = board.current_player
                wins = winning_moves(board, mover)
                blocks = winning_moves(board, 3 - mover)
                kind = "win" if wins else "block" if len(blocks) == 1 else None
                if kind is None and not blocks:
                    kind = "quiet"
                if kind:
                    target = wins or (blocks if kind == "block" else [])
                    groups[kind].append((os.path.basename(path), game_index, ply, moves, target))
    return files, groups


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("results_dir")
    ap.add_argument("--seed", type=int, default=2)
    ap.add_argument("--cycles", default="1,4,8")
    ap.add_argument("--sims", type=int, default=400)
    ap.add_argument("--wins", type=int, default=40)
    ap.add_argument("--blocks", type=int, default=70)
    ap.add_argument("--quiet", type=int, default=60)
    ap.add_argument("--sample-seed", type=int, default=0)
    ap.add_argument("--list", action="store_true", help="Print every sampled position")
    args = ap.parse_args()

    cycles = [int(c) for c in args.cycles.split(",")]
    evaluators = {
        c: load_evaluator(
            Path(args.results_dir) / "models" / f"c1_cycle{args.seed * 100 + c}_last.pth"
        )
        for c in cycles
    }
    files, groups = collect(args.results_dir, args.seed, max(cycles))
    found = {kind: len(positions) for kind, positions in groups.items()}
    print(f"{len(files)} match files; positions found: {found}")

    rng = random.Random(args.sample_seed)
    for kind, wanted in (("win", args.wins), ("block", args.blocks), ("quiet", args.quiet)):
        sample = rng.sample(groups[kind], min(wanted, len(groups[kind])))
        played_right = {c: 0 for c in cycles}
        guessed_right = {c: 0 for c in cycles}
        changed = {c: 0 for c in cycles}
        for name, game_index, ply, moves, target in sample:
            row = {}
            for c in cycles:
                final = Analysis(evaluators[c], moves[:ply], args.sims).step(args.sims)
                played_right[c] += final.choice in target
                guessed_right[c] += final.first_guess in target
                changed[c] += final.choice != final.first_guess
                row[c] = f"{move_name(final.first_guess)}>{move_name(final.choice)}"
            if args.list:
                print(f"  {kind} {name} game {game_index} ply {ply} "
                      f"target {[move_name(m) for m in target]} guess>plays {row}")  # fmt: skip
        print(f"\n{kind}: {len(sample)} positions, {args.sims} simulations")
        for c in cycles:
            if kind == "quiet":
                print(f"  cycle {c}: search ends on a different square from the first guess "
                      f"in {changed[c]}")  # fmt: skip
            else:
                print(f"  cycle {c}: search plays it in {played_right[c]}, "
                      f"first guess alone is it in {guessed_right[c]}")  # fmt: skip


if __name__ == "__main__":
    main()
