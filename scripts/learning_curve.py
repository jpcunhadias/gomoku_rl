"""
How many games does a cycle need before training learns something that transfers?

Sets aside a fixed group of games, then trains a fresh model on nested subsets of the rest
(say 100, 200 and 400 games) and scores each on the same held-out games:
  - value loss, and how often the value head is on the right side of zero, with an interval
    from resampling held-out games (positions of one game are not independent);
  - policy loss;
  - the score against fixed anchors, for the checkpoint with the lowest held-out loss.

Because the held-out games never change, the rows are directly comparable: the only thing
that differs between them is how many games the model saw. A value head that picks the winner
on about half of the held-out positions (0.50) has learned nothing that transfers, whatever
its training loss says.

Usage (from the project root):
  PYTHONPATH=. uv run python scripts/learning_curve.py \
      --buffer checkpoints/buffers/replay_c1_cycle1.pkl --sizes 100,200,400 --holdout_games 100

The buffer must record game ids (any buffer written by self-play after they were added).
"""

import argparse
import copy
import json
import os
import random
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F

from game.openings import sample_openings
from model.policy_value_net import PolicyValueNet
from scripts.arena import ANCHORS
from scripts.calibrate_training_length import score_against_anchors
from train.config import get_config
from train.replay_buffer import ReplayBuffer
from train.train_loop import POLICY_WEIGHT, VALUE_WEIGHT, AlphaZeroTrainer, build_optimizer
from train.value_metrics import value_report
from utils.seeding import set_global_seed

# (label, first distance, one past the last distance), distance 0 being a game's last position
DISTANCE_BUCKETS = (
    ("last ply", 0, 1),
    ("second-last ply", 1, 2),
    ("3-6 plies from the end", 2, 6),
    ("7-12 plies from the end", 6, 12),
    ("13+ plies from the end", 12, 10**9),
)


def group_by_game(buffer):
    """Game id -> that game's samples, in buffer order."""
    games = defaultdict(list)
    for sample, game_id in zip(buffer.buffer, buffer.get_game_ids(), strict=True):
        games[game_id].append(sample)
    return games


def evaluate_on_games(model, games, device, n_boot=2000, seed=0):
    """Loss and value sign accuracy on a list of games, with a by-game bootstrap interval.

    ``games`` is a list of sample lists, one per game.
    """
    was_training = model.training
    model.eval()
    samples = [s for game in games for s in game]
    states = torch.stack([s[0] for s in samples]).to(device)
    targets = torch.stack([s[1] for s in samples]).to(torch.float32).view(len(samples), -1)
    z = torch.tensor([s[2] for s in samples], dtype=torch.float32, device=device)
    with torch.no_grad():
        logits, value = model(states)
        value = value.view(-1)
        policy_loss = F.kl_div(
            F.log_softmax(logits, dim=1), targets.to(device), reduction="batchmean"
        ).item()
        value_loss = F.smooth_l1_loss(value, z, beta=1.0).item()
        right = ((torch.sign(value) == torch.sign(z)) & (z != 0)).cpu().numpy()
        decisive = (z != 0).cpu().numpy()
        # What a head would score from colour alone. Black is to move when both sides have
        # the same number of stones; "always back the colour that wins more often here" is
        # the bar a value head has to clear before it can be said to read the position.
        black_to_move = states[:, 0].sum(dim=(1, 2)) == states[:, 1].sum(dim=(1, 2))
        black_result = torch.where(black_to_move, z, -z)[z != 0]
        black_share = float((black_result > 0).float().mean()) if black_result.numel() else None
        # Measures that knowing the colour cannot satisfy, and that count draws.
        game_index = np.repeat(np.arange(len(games)), [len(game) for game in games])
        beyond_colour = value_report(
            value.cpu().numpy(), z.cpu().numpy(), black_to_move.cpu().numpy(), game_index, seed=seed
        )
    if was_training:
        model.train()

    # Per-game counts, then resample whole games.
    bounds = np.cumsum([0] + [len(game) for game in games])
    right_per_game = np.array(
        [right[a:b].sum() for a, b in zip(bounds[:-1], bounds[1:], strict=True)]
    )
    n_per_game = np.array(
        [decisive[a:b].sum() for a, b in zip(bounds[:-1], bounds[1:], strict=True)]
    )
    total = n_per_game.sum()
    sign_acc = float(right_per_game.sum() / total) if total else None
    lo = hi = None
    if total:
        rng = np.random.default_rng(seed)
        idx = rng.integers(0, len(games), size=(n_boot, len(games)))
        boot = right_per_game[idx].sum(axis=1) / np.maximum(1, n_per_game[idx].sum(axis=1))
        lo, hi = float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))
    # The same accuracy by how far a position is from the end of its game. Results between
    # weak players are decided late, so this shows where whatever signal there is sits.
    distance = np.concatenate([np.arange(len(game))[::-1] for game in games])
    by_distance = {}
    for label, low, high in DISTANCE_BUCKETS:
        mask = (distance >= low) & (distance < high) & decisive
        n = int(mask.sum())
        by_distance[label] = {"n": n, "sign_acc": float(right[mask].sum() / n) if n else None}

    return {
        "policy": policy_loss,
        "value": value_loss,
        "total": POLICY_WEIGHT * policy_loss + VALUE_WEIGHT * value_loss,
        "value_sign_acc": sign_acc,
        "value_sign_acc_lo": lo,
        "value_sign_acc_hi": hi,
        "colour_baseline": None if black_share is None else max(black_share, 1 - black_share),
        "value_skill": beyond_colour["skill"],
        "value_skill_lo": beyond_colour["skill_lo"],
        "value_skill_hi": beyond_colour["skill_hi"],
        "value_concordance": beyond_colour["concordance"],
        "value_concordance_lo": beyond_colour["concordance_lo"],
        "value_concordance_hi": beyond_colour["concordance_hi"],
        "draw_share": beyond_colour["draw_share"],
        "by_distance": by_distance,
    }


def interval(evaluation, key, digits=2):
    """'0.61 [0.55,0.67]' for a measure and its bounds, or '-' when it is undefined."""
    point = evaluation[key]
    if point is None:
        return "-"
    lo, hi = evaluation[f"{key}_lo"], evaluation[f"{key}_hi"]
    if lo is None or hi is None:
        return f"{point:.{digits}f}"
    return f"{point:.{digits}f} [{lo:.{digits}f},{hi:.{digits}f}]"


def print_by_distance(title, evaluation):
    print(f"\n{title}")
    for label, _low, _high in DISTANCE_BUCKETS:
        cell = evaluation["by_distance"][label]
        acc = "-" if cell["sign_acc"] is None else f"{cell['sign_acc']:.2f}"
        print(f"  {label:24s} n={cell['n']:5d}  winner picked {acc}")


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--buffer", required=True)
    ap.add_argument("--sizes", default="100,200,400", help="Training-set sizes, in games")
    ap.add_argument("--holdout_games", type=int, default=100)
    ap.add_argument(
        "--cycle",
        type=int,
        default=None,
        help="Use only games recorded in this cycle. A buffer seeded from the previous cycle "
        "also holds that cycle's games, which would otherwise be mixed in",
    )
    ap.add_argument(
        "--reference_checkpoint",
        default=None,
        help="Also score this existing model on the held-out games (it is not trained here), "
        "e.g. the model that generated them",
    )
    ap.add_argument("--max_passes", type=float, default=8.0)
    ap.add_argument("--eval_every_passes", type=float, default=1.0)
    ap.add_argument(
        "--anchors",
        default="search,tactical",
        help=f"Comma-separated anchors, from: {', '.join(ANCHORS)}. Empty to skip",
    )
    ap.add_argument("--openings", type=int, default=20)
    ap.add_argument("--sims", type=int, default=400)
    ap.add_argument("--config", default=None)
    ap.add_argument("--batch_size", type=int, default=None)
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--out", default="checkpoints/calibration/learning_curve.json")
    args = ap.parse_args()

    sizes = sorted(int(x) for x in args.sizes.split(",") if x.strip())
    anchors = [a.strip() for a in args.anchors.split(",") if a.strip()]
    for anchor in anchors:
        if anchor not in ANCHORS:
            ap.error(f"unknown anchor {anchor!r}; choose from {', '.join(ANCHORS)}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    workdir = os.path.dirname(args.out) or "."
    os.makedirs(workdir, exist_ok=True)

    buffer = ReplayBuffer.load(args.buffer)
    if not buffer.has_game_ids():
        ap.error("this buffer does not record game ids, so games cannot be held out")
    games = group_by_game(buffer)
    if args.cycle is not None:
        games = {
            gid: g for gid, g in games.items() if isinstance(gid, tuple) and gid[0] == args.cycle
        }
        print(f"[curve] restricted to cycle {args.cycle}: {len(games)} games")
    order = sorted(games, key=repr)
    random.Random(args.seed).shuffle(order)
    if args.holdout_games + sizes[-1] > len(order):
        ap.error(
            f"need {args.holdout_games} held-out + {sizes[-1]} training games, "
            f"but the buffer has {len(order)}"
        )
    holdout_ids, pool = order[: args.holdout_games], order[args.holdout_games :]
    holdout_games = [games[g] for g in holdout_ids]
    print(
        f"[curve] {len(order)} games in the buffer; holding out {len(holdout_ids)} "
        f"({sum(len(g) for g in holdout_games)} positions), training on nested subsets {sizes}"
    )
    openings = sample_openings(args.openings, seed=args.seed) if anchors else []

    reference = None
    if args.reference_checkpoint:
        ref_model = PolicyValueNet(board_size=8).to(device)
        ref_model.load_state_dict(
            torch.load(args.reference_checkpoint, map_location=device)["model_state_dict"]
        )
        reference = evaluate_on_games(ref_model, holdout_games, device, seed=args.seed)
        print(
            f"[curve] reference model {args.reference_checkpoint} on the held-out games: "
            f"value {reference['value']:.4f}, "
            f"winner picked {interval(reference, 'value_sign_acc')}, "
            f"skill over colour {interval(reference, 'value_skill')}, "
            f"concordance {interval(reference, 'value_concordance')}, "
            f"policy {reference['policy']:.4f}"
        )
        print_by_distance("Reference model, value head by distance from the end:", reference)

    results = []
    for size in sizes:
        train_ids = pool[:size]
        train_buffer = ReplayBuffer(max_size=sum(len(games[g]) for g in train_ids))
        for game_id in train_ids:
            train_buffer.add(games[game_id], game_id=game_id)

        set_global_seed(args.seed)  # every size starts from the same initial network
        cfg = get_config(args.config) if args.config else get_config()
        cfg.seed = args.seed
        cfg.train_passes = args.max_passes
        cfg.eval_every_passes = args.eval_every_passes
        cfg.holdout_frac = 0.0  # the held-out games are fixed above, outside the trainer
        cfg.early_stop_patience = None
        cfg.restore_best_at_end = False
        cfg.tensorboard_log_dir = os.path.join(workdir, "tb", f"games{size}")
        if args.batch_size is not None:
            cfg.batch_size = args.batch_size

        model = PolicyValueNet(board_size=8).to(device)
        trainer = AlphaZeroTrainer(
            model,
            build_optimizer(model, cfg),
            train_buffer,
            cfg,
            device=device,
            save_paths={
                "model_best": os.path.join(workdir, "curve_best.pth"),
                "model_last": os.path.join(workdir, "curve_last.pth"),
            },
        )
        probe_n = min(len(train_buffer), sum(len(g) for g in holdout_games))
        train_probe = random.Random(args.seed).sample(train_buffer.buffer, probe_n)

        curve = []
        best = {"total": float("inf")}

        def on_epoch_end(
            record,
            model=model,
            trainer=trainer,
            curve=curve,
            best=best,
            train_probe=train_probe,
        ):
            held = evaluate_on_games(model, holdout_games, device, seed=args.seed)
            train = trainer.evaluate_split(train_probe)
            row = dict(passes=record["passes"], steps=record["steps"], holdout=held, train=train)
            curve.append(row)
            print(
                f"  [{record['passes']:5.2f} passes] held-out: value {held['value']:.4f}, "
                f"skill {interval(held, 'value_skill')}, "
                f"concordance {interval(held, 'value_concordance')}, "
                f"policy {held['policy']:.4f} | training: value {train['value']:.4f}, "
                f"sign {train['value_sign_acc']:.2f}"
            )
            if held["total"] < best["total"]:
                best.update(total=held["total"], row=row, state=copy.deepcopy(model.state_dict()))

        print(f"\n[curve] === {size} games, {len(train_buffer)} positions ===")
        trainer.train(on_epoch_end=on_epoch_end)

        entry = dict(
            games=size, positions=len(train_buffer), curve=curve, best=best["row"], anchors={}
        )
        if anchors:
            model.load_state_dict(best["state"])
            print(f"[curve] playing anchors with the {best['row']['passes']:.2f}-pass checkpoint")
            entry["anchors"] = score_against_anchors(model, device, anchors, openings, args.sims)
        results.append(entry)

    header = (
        f"{'games':>6} {'positions':>9} {'best at':>8} {'h.value':>8} {'sign right [95%]':>20} "
        f"{'skill [95%]':>20} {'concordance [95%]':>20} {'h.policy':>9} {'train sign':>10}"
    )
    for anchor in anchors:
        header += f" {'vs ' + anchor:>18}"
    print("\n" + header)
    print("-" * len(header))
    for entry in results:
        held, train = entry["best"]["holdout"], entry["best"]["train"]
        line = (
            f"{entry['games']:6d} {entry['positions']:9d} {entry['best']['passes']:7.2f}p "
            f"{held['value']:8.4f} {interval(held, 'value_sign_acc'):>20} "
            f"{interval(held, 'value_skill'):>20} {interval(held, 'value_concordance'):>20} "
            f"{held['policy']:9.4f} {train['value_sign_acc']:10.2f}"
        )
        for anchor in anchors:
            res = entry["anchors"][anchor]
            cell = f"{res['score']:.2f} [{res['score_ci95_lo']:.2f},{res['score_ci95_hi']:.2f}]"
            line += f" {cell:>18}"
        print(line)
    print("\n(held-out value loss 0.5 = always predicting zero; sign right 0.50 = coin flip)")
    print(
        "skill: 0 = no better than knowing the colour to move, 1 = perfect, below 0 = worse. "
        "concordance: 0.50 = cannot order two same-colour positions by result, 1.00 = always can."
    )
    if results and results[-1]["best"]["holdout"]["colour_baseline"] is not None:
        print(
            "Always backing the colour that wins more often in the held-out games would score "
            f"{results[-1]['best']['holdout']['colour_baseline']:.2f}; a value head has to beat "
            "that, not just 0.50, to show it is reading the position."
        )
    if results:
        largest = results[-1]
        print_by_distance(
            f"{largest['games']}-game model, value head on held-out games "
            "by distance from the end:",
            largest["best"]["holdout"],
        )

    out = dict(
        buffer=args.buffer,
        holdout_games=len(holdout_ids),
        holdout_positions=sum(len(g) for g in holdout_games),
        sizes=sizes,
        max_passes=args.max_passes,
        anchors=anchors,
        openings=args.openings,
        sims=args.sims,
        seed=args.seed,
        cycle=args.cycle,
        reference_checkpoint=args.reference_checkpoint,
        reference=reference,
        results=results,
    )
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print(f"[curve] wrote {args.out}")


if __name__ == "__main__":
    main()
