"""
Does the value head read the position? Measured where it cannot have memorised anything.

For each cycle N given, takes the model of cycle N-1 and the games of cycle N. That model
generated those games but never trained on them, so every one of them is unseen: no hold-out
split is needed and nothing has to be trained. For each cycle it prints:

  - skill over colour: 0 = no better than knowing which colour is to move, 1 = perfect,
    below 0 = worse than that (confident and often wrong);
  - concordance: of two positions with the same colour to move whose games ended
    differently, how often the head values the better one higher. 0.50 = coin flip;
  - winner picked, next to what always backing the more frequent colour would score, for
    comparison with earlier write-ups;
  - how the games ended, since a measure of the value head means little without it.

See train/value_metrics.py for why the first two are the ones to read.

Usage (from the project root):
  uv run python scripts/value_report.py --cycles 102-108 202-208 302-308
  uv run python scripts/value_report.py --cycles 102-108 --model-cycle same

With --model-cycle same, each cycle's own model is scored on the games it trained on.
"""

import argparse
import json
import os

import numpy as np
import torch

from model.policy_value_net import PolicyValueNet
from train.replay_buffer import ReplayBuffer
from train.value_metrics import black_to_move, value_report


def parse_cycles(specs):
    cycles = []
    for spec in specs:
        if "-" in spec:
            first, last = spec.split("-")
            cycles.extend(range(int(first), int(last) + 1))
        else:
            cycles.append(int(spec))
    return cycles


def cycle_games(buffer, cycle):
    """Samples of games recorded in ``cycle``, with one game index per sample."""
    samples, index, seen = [], [], {}
    for sample, game_id in zip(buffer.buffer, buffer.get_game_ids(), strict=True):
        if isinstance(game_id, tuple) and game_id[0] == cycle:
            samples.append(sample)
            index.append(seen.setdefault(game_id, len(seen)))
    return samples, np.array(index)


def evaluate(model, samples, device, chunk=2048):
    values = []
    with torch.no_grad():
        for i in range(0, len(samples), chunk):
            states = torch.stack([s[0] for s in samples[i : i + chunk]]).to(device)
            values.append(model(states)[1].view(-1).cpu().numpy())
    return np.concatenate(values)


def plain(x):
    return "-" if x is None else f"{x:.2f}"


def cell(report, key):
    point, lo, hi = report[key], report[f"{key}_lo"], report[f"{key}_hi"]
    if point is None:
        return "-"
    return f"{point:.2f}" if lo is None else f"{point:.2f} [{lo:.2f},{hi:.2f}]"


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--cycles", nargs="+", required=True, help="Cycles or ranges, e.g. 102-108")
    ap.add_argument(
        "--model-cycle",
        choices=("previous", "same"),
        default="previous",
        help="previous: the model that generated the games (never trained on them). "
        "same: the model trained on them (shows memorisation, not reading)",
    )
    ap.add_argument("--models-dir", default="checkpoints/models")
    ap.add_argument("--buffers-dir", default="checkpoints/buffers")
    ap.add_argument("--checkpoint", choices=("last", "best"), default="last")
    ap.add_argument("--boot", type=int, default=300)
    ap.add_argument("--out", default=None, help="Also write the rows as JSON")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    header = (
        f"{'games of':>8} {'model':>6} {'games':>6} {'positions':>9} {'B/W/draw':>14} "
        f"{'skill over colour':>19} {'concordance':>18} {'winner picked':>14} {'colour only':>12}"
    )
    print(header)
    print("-" * len(header))
    rows = []
    for cycle in parse_cycles(args.cycles):
        model_cycle = cycle - 1 if args.model_cycle == "previous" else cycle
        model_path = os.path.join(args.models_dir, f"c1_cycle{model_cycle}_{args.checkpoint}.pth")
        buffer_path = os.path.join(args.buffers_dir, f"replay_c1_cycle{cycle}.pkl")
        if not (os.path.exists(model_path) and os.path.exists(buffer_path)):
            print(f"{cycle:>8} {model_cycle:>6}  skipped: missing model or buffer")
            continue
        samples, game_index = cycle_games(ReplayBuffer.load(buffer_path), cycle)
        if not samples:
            print(f"{cycle:>8} {model_cycle:>6}  skipped: no games recorded for this cycle")
            continue

        model = PolicyValueNet(board_size=8).to(device)
        model.load_state_dict(torch.load(model_path, map_location=device)["model_state_dict"])
        model.eval()
        value = evaluate(model, samples, device)
        z = np.array([s[2] for s in samples], dtype=float)
        is_black = black_to_move(np.stack([s[0].numpy() for s in samples]))
        report = value_report(value, z, is_black, game_index, n_boot=args.boot, seed=cycle)

        # One result per game, from Black's side
        first = np.array([np.flatnonzero(game_index == g)[0] for g in range(game_index.max() + 1)])
        black_result = np.where(is_black[first], z[first], -z[first])
        n_games = len(first)
        outcome = (
            int((black_result > 0).sum()),
            int((black_result < 0).sum()),
            int((black_result == 0).sum()),
        )
        decisive = z != 0
        picked = float((np.sign(value) == np.sign(z))[decisive].mean()) if decisive.any() else None
        black_share = (
            float((np.where(is_black, z, -z)[decisive] > 0).mean()) if decisive.any() else None
        )
        colour_only = None if black_share is None else max(black_share, 1 - black_share)

        row = dict(
            cycle=cycle,
            model_cycle=model_cycle,
            games=n_games,
            black_wins=outcome[0],
            white_wins=outcome[1],
            draws=outcome[2],
            winner_picked=picked,
            colour_only=colour_only,
            **report,
        )
        rows.append(row)
        print(
            f"{cycle:>8} {model_cycle:>6} {n_games:>6} {report['positions']:>9} "
            f"{'/'.join(map(str, outcome)):>14} {cell(report, 'skill'):>19} "
            f"{cell(report, 'concordance'):>18} {plain(picked):>14} {plain(colour_only):>12}"
        )

    if args.out:
        with open(args.out, "w") as f:
            json.dump(rows, f, indent=2)
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
