"""Probes for findings 2-6 of the 2026-11-21 review.

1. Which root-noise epsilon arena.play_one actually applies.
2. What self-play stores as the policy target, and how often root noise is applied.
3. Whether the self-play pipeline stores drawn games.
4. Whether the stratified sampler's bucket labels match the samples the trainer holds.

At review time these printed: (1) epsilon 0.30 although 0.12 was requested, (2) noise once
per game and one-hot targets from ply 3, (3) a drawn game contributing 0 samples, (4) labels
matching at chance (24.4%). All four have since been fixed, so the same probes now show the
requested epsilon, noise on every ply, no one-hot targets, draws stored by default, and a
100% label match.

Uses untrained networks and a system temp directory; writes nothing under the project.

Usage (from the project root):
    PYTHONPATH=. uv run python debug/review_probes/pipeline_probe.py
"""

import contextlib
import io
import logging
import os
import random
import tempfile
from types import SimpleNamespace

import numpy as np
import torch

import scripts.arena as arena
from configs.az_reference import get_config as get_reference_config
from configs.phaseC_c2 import get_config
from mcts.evaluators import NeuralEvaluator
from mcts.mcts import MCTS
from model.policy_value_net import PolicyValueNet
from train.bucketer import bucket_key
from train.diversity_manager import DiversityManager
from train.replay_buffer import ReplayBuffer
from train.self_play import SelfPlayRunner, build_diversity_manager, create_players
from train.train_loop import AlphaZeroTrainer

ORIGINAL_DIRICHLET = MCTS.apply_root_dirichlet


def spy_on_root_noise(calls):
    def spy(self, epsilon, alpha):
        calls.append((round(epsilon, 4), round(alpha, 4)))
        return ORIGINAL_DIRICHLET(self, epsilon, alpha)

    MCTS.apply_root_dirichlet = spy


def probe_arena_epsilon(tmp):
    calls = []
    spy_on_root_noise(calls)
    ckpt = os.path.join(tmp, "model.pth")
    torch.save({"model_state_dict": PolicyValueNet(board_size=8).state_dict()}, ckpt)
    kwargs = dict(stochastic=True, root_eps=0.12, tau0=0.08, tau1=0.05)
    with contextlib.redirect_stdout(io.StringIO()):
        black = arena.load_player(ckpt, "cpu", 8, **kwargs)
        white = arena.load_player(ckpt, "cpu", 8, **kwargs)
    history = []
    arena.play_one(black, white, stochastic=True, history=history)
    MCTS.apply_root_dirichlet = ORIGINAL_DIRICHLET
    print("1) arena.play_one with root_eps=0.12:")
    print(f"   root-noise calls (epsilon, alpha) in a {len(history)}-ply game: {calls}")


def probe_self_play_targets(tmp):
    calls = []
    spy_on_root_noise(calls)
    cfg = get_config()
    cfg.sim_budget = {"early": 40, "mid": 30, "late": 20}  # reduced for speed only
    evaluator = NeuralEvaluator(PolicyValueNet(board_size=8), "cpu")
    p1, p2 = create_players(evaluator, 40, cfg)
    buffer = ReplayBuffer(max_size=100000)
    runner = SelfPlayRunner(
        p1,
        p2,
        buffer,
        augment_fn=None,
        diversity_manager=None,
        config=cfg,
        logger_path=os.path.join(tmp, "selfplay.jsonl"),
    )
    logging.disable(logging.CRITICAL)
    with contextlib.redirect_stdout(io.StringIO()):
        n_plies = runner.play_game()
    logging.disable(logging.NOTSET)
    MCTS.apply_root_dirichlet = ORIGINAL_DIRICHLET

    nonzero = [int((pi > 0).sum()) for (_, pi, _) in buffer.buffer]
    peak = [round(float(pi.max()), 3) for (_, pi, _) in buffer.buffer]
    one_hot_late = sum(1 for k in nonzero[3:] if k == 1)
    print(f"\n2) one self-play game with configs/phaseC_c2.py, {n_plies} plies:")
    epsilons = sorted({eps for eps, _alpha in calls})
    print(f"   root-noise applications: {len(calls)} in {n_plies} plies, epsilons {epsilons}")
    print(f"   non-zero entries in the stored policy target, plies 0-7: {nonzero[:8]}")
    print(f"   max prob in the stored policy target,        plies 0-7: {peak[:8]}")
    print(f"   plies >= 3 whose target is exactly one-hot: {one_hot_late}/{len(nonzero[3:])}")


def probe_draw_admission():
    state, pi = torch.zeros(3, 8, 8), torch.zeros(8, 8)
    drawn_game = [(state, pi, 0.0)] * 64
    metas = [(i, i, 0.0) for i in range(64)]

    default_manager = build_diversity_manager(get_reference_config())
    stored = len(drawn_game)
    if default_manager is not None:
        stored = len(default_manager.admit_batch(drawn_game, metas)[0])
    opt_in = DiversityManager(DiversityManager.default_targets(window_size=30000))
    kept = len(opt_in.admit_batch(drawn_game, metas)[0])

    print("\n3) samples stored from a 64-ply drawn game:")
    print(f"   pipeline default (reference config): {stored}")
    print(f"   with use_diversity_manager=True:     {kept}")


def state_with_stones(n_stones):
    state = torch.zeros(3, 8, 8)
    state[2] = 1.0
    flat = state[:2].reshape(2, -1)
    for i in range(n_stones):
        flat[i % 2, i] = 1.0
    return state


def probe_sampler_alignment(tmp, n=600):
    truth = {}
    samples = []
    for i in range(n):
        ply = i % 40
        z = 1.0 if i % 2 == 0 else -1.0
        state = state_with_stones(ply)
        truth[id(state)] = bucket_key(ply, z)  # keyed by object, so shuffles do not matter
        samples.append((state, torch.full((8, 8), 1 / 64), z))
    buffer = ReplayBuffer(max_size=n)
    buffer.buffer = list(samples)
    cfg = SimpleNamespace(
        batch_size=64,
        epochs=1,
        steps_per_epoch=1,
        seed=12345,
        use_stratified_sampler=True,
        tensorboard_log_dir=os.path.join(tmp, "tb"),
    )
    with contextlib.redirect_stdout(io.StringIO()):
        trainer = AlphaZeroTrainer(PolicyValueNet(board_size=8), None, buffer, cfg)
    trainer.sampler.refresh()
    labels = trainer.sampler._idx_to_bucket
    agree = sum(
        int(truth[id(trainer.replay_buffer.buffer[idx][0])] == key) for idx, key in labels.items()
    )
    trainer.writer.close()
    print(f"\n4) trainer with use_stratified_sampler=True, default hold-out, {n} samples:")
    print(
        f"   sampler label matches the sample stored at that index: {agree}/{len(labels)}"
        f" ({agree / len(labels):.1%})"
    )


def main():
    torch.manual_seed(0)
    random.seed(0)
    np.random.seed(0)
    with tempfile.TemporaryDirectory() as tmp:
        probe_arena_epsilon(tmp)
        probe_self_play_targets(tmp)
        probe_draw_admission()
        probe_sampler_alignment(tmp)


if __name__ == "__main__":
    main()
