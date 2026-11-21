"""What self-play stores and how training consumes it.

Covers the defects found in the 2026-11-21 review: policy targets that were a function of
the sampling temperature (one-hot wherever tau was 0), root noise applied only at ply 0,
drawn games discarded, sampler labels that did not belong to the samples they indexed, and
a label remap that could silently shift value targets.
"""

import random
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from cli.utils import get_config_and_override
from game.gomoku import GomokuBoard
from mcts.evaluators import NeuralEvaluator
from mcts.mcts import MCTS
from model.policy_value_net import PolicyValueNet
from train.bucketer import bucket_key
from train.config import get_config
from train.diversity_manager import DiversityManager
from train.replay_buffer import ReplayBuffer
from train.self_play import SelfPlayRunner, build_diversity_manager, create_players
from train.train_loop import AlphaZeroTrainer

SIMS = 30


@pytest.fixture(autouse=True)
def _seed():
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)


def small_config():
    cfg = get_config()
    cfg.sim_budget = {"early": SIMS, "mid": SIMS, "late": SIMS}
    return cfg


def play_one_game(tmp_path, cfg):
    evaluator = NeuralEvaluator(PolicyValueNet(board_size=8, num_blocks=1))
    player1, player2 = create_players(evaluator, SIMS, cfg)
    buffer = ReplayBuffer(max_size=10_000)
    runner = SelfPlayRunner(
        player1,
        player2,
        buffer,
        augment_fn=None,
        diversity_manager=None,
        config=cfg,
        logger_path=str(tmp_path / "selfplay.jsonl"),
    )
    n_plies = runner.play_game()
    return buffer, n_plies


def test_policy_target_is_the_untempered_visit_distribution(tmp_path, monkeypatch):
    visit_counts_per_ply = []
    original = MCTS.get_action_probs

    def recording(self, *args, **kwargs):
        result = original(self, *args, **kwargs)
        visit_counts_per_ply.append(dict(self.last_root_visit_counts))
        return result

    monkeypatch.setattr(MCTS, "get_action_probs", recording)
    cfg = small_config()
    buffer, n_plies = play_one_game(tmp_path, cfg)

    assert len(buffer) == n_plies == len(visit_counts_per_ply)
    for (_state, pi, _z), counts in zip(buffer.buffer, visit_counts_per_ply, strict=True):
        total = sum(counts.values())
        expected = torch.zeros(8, 8)
        for (row, col), n in counts.items():
            expected[row, col] = n / total
        assert torch.allclose(pi, expected, atol=1e-6)

    # Moves are picked greedily from tau_cutoff_plies on; the target must not be greedy too.
    greedy_plies = buffer.buffer[cfg.tau_cutoff_plies :]
    assert greedy_plies
    assert all(int((pi > 0).sum()) > 1 for (_state, pi, _z) in greedy_plies)


def test_root_noise_is_applied_on_every_move(tmp_path, monkeypatch):
    epsilons = []
    original = MCTS.apply_root_dirichlet

    def recording(self, epsilon, alpha):
        epsilons.append(epsilon)
        return original(self, epsilon, alpha)

    monkeypatch.setattr(MCTS, "apply_root_dirichlet", recording)
    cfg = small_config()
    _buffer, n_plies = play_one_game(tmp_path, cfg)

    assert len(epsilons) == n_plies
    assert set(epsilons) == {cfg.dirichlet_epsilon}


def test_root_noise_can_be_applied_again_after_the_root_moves():
    def evaluator(board):
        legal = board.get_legal_moves()
        return [(move, 1.0 / len(legal)) for move in legal], 0.0

    board = GomokuBoard()
    search = MCTS(evaluator_fn=evaluator, c_puct=1.5, n_simulations=20, use_rave=False)

    search.get_action_probs(board, temp=1.0, root_noise=(0.25, 0.3))
    assert search._root_noise_applied

    move = next(iter(search.root.children))
    board.apply_move(*move)
    search.update_with_move(move)
    assert not search._root_noise_applied

    search.get_action_probs(board, temp=1.0, root_noise=(0.25, 0.3))
    priors = [child.P for child in search.root.children.values()]
    assert max(priors) - min(priors) > 1e-6  # uniform priors were perturbed at the new root


def test_draws_are_stored_unless_the_diversity_manager_is_requested():
    cfg = get_config()
    assert build_diversity_manager(cfg) is None

    cfg.use_diversity_manager = True
    assert isinstance(build_diversity_manager(cfg), DiversityManager)


def _state_with_stones(n_stones):
    state = torch.zeros(3, 8, 8)
    state[2] = 1.0
    flat = state[:2].reshape(2, -1)
    for i in range(n_stones):
        flat[i % 2, i] = 1.0
    return state


def _trainer(tmp_path, buffer, **config_overrides):
    model = PolicyValueNet(board_size=8, num_blocks=1)
    settings = dict(
        batch_size=4,
        epochs=1,
        steps_per_epoch=1,
        seed=12345,
        tensorboard_log_dir=str(tmp_path / "tb"),
    )
    settings.update(config_overrides)
    config = SimpleNamespace(**settings)
    return AlphaZeroTrainer(
        model,
        torch.optim.Adam(model.parameters(), lr=1e-3),
        buffer,
        config,
        save_paths={"model_best": tmp_path / "best.pth", "model_last": tmp_path / "last.pth"},
    )


def test_stratified_sampler_labels_survive_the_holdout_shuffle(tmp_path):
    n = 600
    truth = {}
    samples = []
    for i in range(n):
        ply = i % 40
        z = 1.0 if i % 2 == 0 else -1.0
        state = _state_with_stones(ply)
        truth[id(state)] = bucket_key(ply, z)
        samples.append((state, torch.full((8, 8), 1 / 64), z))
    buffer = ReplayBuffer(max_size=n)
    buffer.buffer = list(samples)

    trainer = _trainer(tmp_path, buffer, batch_size=64, use_stratified_sampler=True)
    trainer.writer.close()
    assert trainer.holdout_samples, "the hold-out split (and its shuffle) must be active here"

    trainer.sampler.refresh()
    labels = trainer.sampler._idx_to_bucket
    assert len(labels) == len(trainer.replay_buffer)
    for idx, key in labels.items():
        state, _pi, _z = trainer.replay_buffer.buffer[idx]
        assert key == truth[id(state)]


@pytest.mark.parametrize("use_stratified_sampler", [False, True])
def test_value_targets_reach_the_loss_unchanged(tmp_path, use_stratified_sampler):
    # Every target is 0 or 1 - the case an old remap mistook for {0, 1, 2} labels and
    # shifted down by one.
    buffer = ReplayBuffer(max_size=16)
    buffer.buffer = [
        (_state_with_stones(i), torch.full((8, 8), 1 / 64), float(i % 2)) for i in range(16)
    ]
    trainer = _trainer(tmp_path, buffer, use_stratified_sampler=use_stratified_sampler)

    seen = []
    original = trainer.compute_loss

    def recording(policy_logits, target_policy, value_pred, target_value):
        seen.append(target_value.detach().cpu().clone())
        return original(policy_logits, target_policy, value_pred, target_value)

    trainer.compute_loss = recording
    trainer.train()

    assert seen
    targets = torch.cat([t.view(-1) for t in seen])
    assert set(targets.tolist()) <= {0.0, 1.0}
    assert targets.min().item() >= 0.0


def test_cli_overrides_use_the_selected_config(monkeypatch):
    # tau_early_plies exists in phaseC_c2 but not in the default config, so its override
    # flag only exists if the flags are generated from the selected config.
    monkeypatch.setattr(
        sys,
        "argv",
        ["prog", "--cycle", "7", "--config", "phaseC_c2", "--tau_early_plies.0", "0.9"],
    )
    cfg, overrides, args = get_config_and_override(description="test")

    assert args.cycle == 7 and cfg.cycle == 7
    assert cfg.tau_early_plies[0] == 0.9
    assert "tau_early_plies" in overrides


def test_cli_rejects_an_override_the_config_does_not_have(monkeypatch):
    # Previously swallowed without a word, leaving the run on its defaults.
    monkeypatch.setattr(sys, "argv", ["prog", "--cycle", "7", "--sim_budgte.early", "20"])
    with pytest.raises(SystemExit):
        get_config_and_override(description="test")
