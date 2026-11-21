"""
How many passes over a buffer should training make?

Trains one model on one buffer for a long time, with early stopping off, and records after
every interval:
  - policy/value loss on games held out of training, and the same metric on training data
    (their difference is the generalisation gap);
  - at chosen pass counts, the model's score against fixed anchors over paired openings.

Loss alone can mislead - held-out loss can sit flat while playing strength still moves, or
the other way round - so the anchor score is the number that decides. Read the table for the
pass count where the anchor score peaks and the gap is still small, and set ``train_passes``
in the config a little above it (early stopping handles the rest).

Columns: "train" and "held-out" are the combined loss on training and held-out games, "gap"
their difference; "h.policy"/"h.value" the held-out parts; "v.sign t/h" how often the value
head is on the right side of zero on training / held-out positions (0.50 is a coin flip, and a
held-out value loss of 0.5 is what always predicting zero scores). If the held-out sign
accuracy stays near 0.50 at every pass count, no training length will fix it: the buffer
holds too few games for the value head to learn anything that transfers.

Usage (from the project root):
  PYTHONPATH=. uv run python scripts/calibrate_training_length.py \
      --buffer checkpoints/buffers/replay_c1_cycle1.pkl

The buffer needs game ids (any buffer written by self-play after game ids were added). A
buffer without them still runs, but its hold-out split is by position and the held-out
numbers are optimistic; the script says so.
"""

import argparse
import copy
import json
import os
import random

import numpy as np
import torch

from game.openings import sample_openings
from game.player import MCTSPlayer
from mcts.evaluators import NeuralEvaluator
from mcts.mcts import MCTS
from model.policy_value_net import PolicyValueNet
from scripts.arena import ANCHORS, build_anchor, play_match
from train.config import get_config
from train.replay_buffer import ReplayBuffer
from train.train_loop import AlphaZeroTrainer, build_optimizer
from utils.seeding import set_global_seed


def model_player(model, device, sims):
    """The model as an arena player: same search settings scripts/arena.py uses."""
    search = MCTS(
        evaluator_fn=NeuralEvaluator(model, device),
        c_puct=1.5,
        n_simulations=sims,
        use_rave=False,
        c_puct_schedule={"enabled": False},
    )
    return MCTSPlayer(search, temperature=0.0, add_dirichlet_noise=False, name="Model")


def score_against_anchors(model, device, anchors, openings, sims):
    """Play a frozen copy of ``model`` against each anchor. The global RNG state is put
    back afterwards, so evaluating does not change which batches training draws next."""
    py_state, np_state = random.getstate(), np.random.get_state()
    snapshot = copy.deepcopy(model)
    results = {}
    for anchor in anchors:
        result = play_match(
            model_player(snapshot, device, sims), build_anchor(anchor, sims), openings
        )
        result.pop("pair_scores")
        results[anchor] = result
    random.setstate(py_state)
    np.random.set_state(np_state)
    return results


def print_table(history, anchors):
    header = f"{'passes':>7} {'steps':>6} {'train':>8} {'held-out':>9} {'gap':>8}"
    header += f" {'h.policy':>9} {'h.value':>8} {'v.sign t/h':>11}"
    for anchor in anchors:
        header += f" {'vs ' + anchor:>18}"
    print("\n" + header)
    print("-" * len(header))
    for rec in history:
        holdout, train_eval = rec["holdout"], rec["train_eval"]
        if holdout is None:
            line = f"{rec['passes']:7.2f} {rec['steps']:6d} {'-':>8} {'-':>9} {'-':>8}"
            line += f" {'-':>9} {'-':>8} {'-':>11}"
        else:
            gap = holdout["total"] - train_eval["total"]
            line = (
                f"{rec['passes']:7.2f} {rec['steps']:6d} {train_eval['total']:8.4f} "
                f"{holdout['total']:9.4f} {gap:+8.4f} {holdout['policy']:9.4f} "
                f"{holdout['value']:8.4f}"
            )
            t_sign, h_sign = train_eval["value_sign_acc"], holdout["value_sign_acc"]
            sign = "-" if t_sign is None or h_sign is None else f"{t_sign:.2f}/{h_sign:.2f}"
            line += f" {sign:>11}"
        for anchor in anchors:
            res = (rec.get("anchors") or {}).get(anchor)
            if res is None:
                line += f" {'':>18}"
            else:
                cell = f"{res['score']:.2f} [{res['score_ci95_lo']:.2f},{res['score_ci95_hi']:.2f}]"
                line += f" {cell:>18}"
        print(line)


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--buffer", required=True, help="Replay buffer .pkl to train on")
    ap.add_argument(
        "--init_checkpoint",
        default=None,
        help="Weights to start from (e.g. the previous cycle's _last). Default: fresh network",
    )
    ap.add_argument("--config", default=None, help="Config name (default: the reference config)")
    ap.add_argument("--max_passes", type=float, default=16.0)
    ap.add_argument("--eval_every_passes", type=float, default=0.5)
    ap.add_argument(
        "--anchor_passes",
        default="1,2,4,8,16",
        help="Comma-separated pass counts at which to play the anchors",
    )
    ap.add_argument(
        "--anchors",
        default="search,tactical",
        help=f"Comma-separated anchors to play, from: {', '.join(ANCHORS)}",
    )
    ap.add_argument("--openings", type=int, default=20, help="Paired openings per anchor match")
    ap.add_argument("--sims", type=int, default=400)
    ap.add_argument(
        "--holdout_frac",
        type=float,
        default=0.2,
        help="Share of games held out. Higher than in normal training on purpose: this run "
        "is about reading the held-out curve, and more held-out games make it less noisy",
    )
    ap.add_argument("--batch_size", type=int, default=None, help="Override the config's")
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--out", default="checkpoints/calibration/training_length.json")
    args = ap.parse_args()

    anchors = [a.strip() for a in args.anchors.split(",") if a.strip()]
    for anchor in anchors:
        if anchor not in ANCHORS:
            ap.error(f"unknown anchor {anchor!r}; choose from {', '.join(ANCHORS)}")
    anchor_passes = sorted(float(x) for x in args.anchor_passes.split(",") if x.strip())

    set_global_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    workdir = os.path.dirname(args.out) or "."
    os.makedirs(workdir, exist_ok=True)

    cfg = get_config(args.config) if args.config else get_config()
    cfg.seed = args.seed
    cfg.train_passes = args.max_passes
    cfg.eval_every_passes = args.eval_every_passes
    cfg.early_stop_patience = None  # the point is to see the whole curve
    cfg.restore_best_at_end = False
    cfg.holdout_frac = args.holdout_frac
    cfg.tensorboard_log_dir = os.path.join(workdir, "tb")
    if args.batch_size is not None:
        cfg.batch_size = args.batch_size

    buffer = ReplayBuffer.load(args.buffer)
    print(f"[calibrate] buffer: {len(buffer)} positions from {args.buffer}")

    model = PolicyValueNet(board_size=8).to(device)
    if args.init_checkpoint:
        state = torch.load(args.init_checkpoint, map_location=device)["model_state_dict"]
        model.load_state_dict(state)
        print(f"[calibrate] starting from {args.init_checkpoint}")
    else:
        print("[calibrate] starting from a fresh network")

    trainer = AlphaZeroTrainer(
        model,
        build_optimizer(model, cfg),
        buffer,
        cfg,
        device=device,
        save_paths={
            "model_best": os.path.join(workdir, "calibration_best.pth"),
            "model_last": os.path.join(workdir, "calibration_last.pth"),
        },
    )
    if trainer.holdout_kind != "game":
        print(
            f"[calibrate] WARNING: hold-out split is by {trainer.holdout_kind}, not by game. "
            "Held-out losses below are optimistic; trust the anchor scores over them."
        )

    openings = sample_openings(args.openings, seed=args.seed)
    pending = list(anchor_passes)

    def on_epoch_end(record):
        # Play the anchors at the first interval that reaches each requested pass count.
        due = [p for p in pending if record["passes"] >= p - 1e-9]
        if not due:
            return
        for p in due:
            pending.remove(p)
        print(f"  [calibrate] playing anchors at {record['passes']:.2f} passes ...")
        record["anchors"] = score_against_anchors(model, device, anchors, openings, args.sims)
        for anchor, res in record["anchors"].items():
            print(
                f"    vs {anchor}: score {res['score']:.3f} "
                f"[{res['score_ci95_lo']:.3f}, {res['score_ci95_hi']:.3f}] "
                f"(W{res['wins']} L{res['losses']} D{res['draws']})"
            )

    trainer.train(on_epoch_end=on_epoch_end)
    print_table(trainer.history, anchors)

    out = dict(
        buffer=args.buffer,
        init_checkpoint=args.init_checkpoint,
        positions=len(buffer),
        train_positions=len(trainer.replay_buffer),
        holdout_positions=len(trainer.holdout_samples),
        holdout_kind=trainer.holdout_kind,
        batch_size=trainer.batch_size,
        steps_per_interval=trainer.steps_per_epoch,
        anchors=anchors,
        openings=args.openings,
        sims=args.sims,
        seed=args.seed,
        history=trainer.history,
    )
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\n[calibrate] wrote {args.out}")


if __name__ == "__main__":
    main()
