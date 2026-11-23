"""
How often does each stage of training do what the rules say is right?

Samples positions from saved rating-match games, classifies each with the forced-win solver
(game/threats.py), and searches it with several checkpoints of one seed, from an empty tree,
the way the demo page does (demo/engine.py). Per kind of position it reports how often the
search's move, and the network's first guess alone, is one the rules call right:

  - win:        the side to move completes five now;
  - block:      the opponent has one winning square, which must be blocked;
  - forced_win: the side to move can force a win with a chain of fours (any starting move
                of one counts);
  - defend:     the opponent could force a win with fours, and at least one move stops it;
  - none:       nothing forced by fours; reported as how often the search ends on a
                different square from the first guess.

It is also how the example positions in demo/examples.json were found (--list prints the
positions behind each count).

The positions come from games the last checkpoint itself played, so this describes those
games; it is not a controlled comparison between checkpoints.

Usage (from the project root):
  uv run python debug/review_probes/tactics_by_stage_probe.py RESULTS_DIR \
      [--seed 2] [--cycles 1,4,8] [--sims 400] [--per-kind 60] [--kinds win,block,...] [--list]

To compare models of different seeds on the same positions, name them by their checkpoint
numbers instead (positions are then drawn from the games of all of them):
  ... --models 108,208,308 --kinds defend --per-kind 150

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

from demo.engine import Analysis, board_from_moves, move_name  # noqa: E402
from demo.models import load_evaluator  # noqa: E402
from game.threats import position_facts  # noqa: E402

KINDS = ("win", "block", "forced_win", "defend", "none")


def collect(results_dir, numbers, first_ply=6):
    """Every position from the match games of the given checkpoints, grouped by kind."""
    files = sorted(
        path
        for path in glob.glob(os.path.join(results_dir, "roundrobin", "*.json"))
        if any(f"c{number}" in os.path.basename(path) for number in numbers)
    )
    groups = {kind: [] for kind in KINDS}
    for path in files:
        with open(path) as f:
            records = json.load(f).get("game_records") or []
        for game_index, game in enumerate(records):
            moves = [tuple(m) for m in game["moves"]]
            for ply in range(first_ply, len(moves)):
                facts = position_facts(board_from_moves(moves[:ply]))
                if facts.kind in groups and (facts.kind == "none" or facts.squares):
                    groups[facts.kind].append(
                        (os.path.basename(path), game_index, ply, moves, facts.squares)
                    )
    return files, groups


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("results_dir")
    ap.add_argument("--seed", type=int, default=2)
    ap.add_argument("--cycles", default="1,4,8")
    ap.add_argument("--sims", type=int, default=400)
    ap.add_argument("--per-kind", type=int, default=60)
    ap.add_argument("--sample-seed", type=int, default=0)
    ap.add_argument("--models", default=None, help="Checkpoint numbers, e.g. 108,208,308")
    ap.add_argument("--kinds", default=",".join(KINDS))
    ap.add_argument("--list", action="store_true", help="Print every sampled position")
    args = ap.parse_args()

    if args.models:
        numbers = [int(n) for n in args.models.split(",")]
        sources = numbers
    else:
        numbers = [args.seed * 100 + int(c) for c in args.cycles.split(",")]
        sources = [max(numbers)]
    # Keyed by checkpoint number: 208 is seed 2, cycle 8.
    cycles = numbers
    evaluators = {
        n: load_evaluator(Path(args.results_dir) / "models" / f"c1_cycle{n}_last.pth")
        for n in numbers
    }
    files, groups = collect(args.results_dir, sources)
    found = {kind: len(positions) for kind, positions in groups.items()}
    print(f"{len(files)} match files; positions found: {found}")

    rng = random.Random(args.sample_seed)
    for kind in args.kinds.split(","):
        sample = rng.sample(groups[kind], min(args.per_kind, len(groups[kind])))
        played_right = {c: 0 for c in cycles}
        guessed_right = {c: 0 for c in cycles}
        changed = {c: 0 for c in cycles}
        for name, game_index, ply, moves, right in sample:
            row = {}
            for c in cycles:
                final = Analysis(evaluators[c], moves[:ply], args.sims).step(args.sims)
                played_right[c] += final.choice in right
                guessed_right[c] += final.first_guess in right
                changed[c] += final.choice != final.first_guess
                row[c] = f"{move_name(final.first_guess)}>{move_name(final.choice)}"
            if args.list:
                print(f"  {kind} {name} game {game_index} ply {ply} "
                      f"right {[move_name(m) for m in right]} guess>plays {row}")  # fmt: skip
        print(f"\n{kind}: {len(sample)} positions, {args.sims} simulations")
        for c in cycles:
            name = f"seed {c // 100} cycle {c % 100}"
            if kind == "none":
                print(f"  {name}: search ends on a different square from the first guess "
                      f"in {changed[c]}")  # fmt: skip
            else:
                print(f"  {name}: search plays a right move in {played_right[c]}, "
                      f"first guess alone is one in {guessed_right[c]}")  # fmt: skip


if __name__ == "__main__":
    main()
