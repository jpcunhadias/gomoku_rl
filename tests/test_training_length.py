"""Keeping training from memorising its buffer: game-level hold-out, training length in
passes, early stopping, sampling-time symmetries, weight decay, and the calibration run."""

import json
import pickle
import random
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from mcts.evaluators import NeuralEvaluator
from model.policy_value_net import PolicyValueNet
from scripts import arena, calibrate_training_length
from train.augmentation import N_SYMMETRIES, apply_symmetry, random_symmetry
from train.config import get_config
from train.replay_buffer import ReplayBuffer, split_by_game
from train.self_play import (
    SelfPlayRunner,
    create_players,
    insertion_augment_fn,
    next_game_index,
)
from train.train_loop import AlphaZeroTrainer, build_optimizer


@pytest.fixture(autouse=True)
def _seed():
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)


def make_buffer(n_games=40, positions_per_game=10, with_ids=True):
    buffer = ReplayBuffer(max_size=n_games * positions_per_game)
    for game in range(n_games):
        z = 1.0 if game % 2 == 0 else -1.0
        samples = []
        for _ in range(positions_per_game):
            state = torch.zeros(3, 8, 8)
            state[:2] = (torch.rand(2, 8, 8) > 0.8).float()
            state[2] = 1.0
            samples.append((state, torch.full((8, 8), 1 / 64), z))
        buffer.add(samples, game_id=(1, game) if with_ids else None)
    return buffer


def make_trainer(tmp_path, buffer, **overrides):
    settings = dict(
        batch_size=16,
        learning_rate=1e-3,
        epochs=1,
        steps_per_epoch=1,
        seed=12345,
        tensorboard_log_dir=str(tmp_path / "tb"),
    )
    settings.update(overrides)
    config = SimpleNamespace(**settings)
    model = PolicyValueNet(board_size=8, num_blocks=1)
    return AlphaZeroTrainer(
        model,
        build_optimizer(model, config),
        buffer,
        config,
        save_paths={"model_best": tmp_path / "best.pth", "model_last": tmp_path / "last.pth"},
    )


# --- game ids in the buffer ---------------------------------------------------------------


def test_buffer_keeps_each_sample_with_its_game_id():
    buffer = ReplayBuffer(max_size=5)
    buffer.add([("a1", None, 1.0), ("a2", None, 1.0)], game_id="A")
    buffer.add([("b1", None, -1.0), ("b2", None, -1.0)], game_id="B")
    buffer.add([("c1", None, 0.0), ("c2", None, 0.0)], game_id="C")  # pushes a1 out

    pairs = dict(zip([s[0] for s in buffer.buffer], buffer.get_game_ids(), strict=True))
    assert pairs == {"a2": "A", "b1": "B", "b2": "B", "c1": "C", "c2": "C"}

    buffer.shuffle()
    shuffled = dict(zip([s[0] for s in buffer.buffer], buffer.get_game_ids(), strict=True))
    assert shuffled == pairs
    assert buffer.has_game_ids()


def test_buffers_without_game_ids_report_them_as_unknown():
    old = ReplayBuffer(max_size=4)
    old.add([("x", None, 1.0), ("y", None, -1.0)])
    del old.__dict__["game_ids"]  # what a buffer pickled before game ids existed looks like
    loaded = pickle.loads(pickle.dumps(old))
    assert loaded.get_game_ids() == [None, None]
    assert not loaded.has_game_ids()

    # Assigning the sample list directly must not leave stale ids attached to new samples.
    direct = ReplayBuffer(max_size=4)
    direct.add([("x", None, 1.0)], game_id="A")
    direct.buffer = [("p", None, 1.0), ("q", None, 1.0), ("r", None, 1.0)]
    assert direct.get_game_ids() == [None, None, None]


def test_split_by_game_never_puts_one_game_on_both_sides():
    buffer = make_buffer(n_games=30, positions_per_game=10)
    game_of = {id(s[0]): gid for s, gid in zip(buffer.buffer, buffer.get_game_ids(), strict=True)}

    train, holdout, kind = split_by_game(buffer, holdout_frac=0.2, seed=1)

    assert kind == "game"
    holdout_games = {game_of[id(s[0])] for s in holdout}
    train_games = {game_of[id(s[0])] for s in train.buffer}
    assert len(holdout_games) == 6
    assert not holdout_games & train_games
    assert len(train) + len(holdout) == len(buffer)
    assert train.has_game_ids()

    _train, holdout, kind = split_by_game(make_buffer(with_ids=False), holdout_frac=0.2, seed=1)
    assert kind == "sample" and len(holdout) == 80


def test_self_play_tags_each_game_and_stores_positions_unaugmented(tmp_path):
    cfg = get_config()
    cfg.cycle = 7
    cfg.sim_budget = {"early": 10, "mid": 10, "late": 10}
    evaluator = NeuralEvaluator(PolicyValueNet(board_size=8, num_blocks=1))
    player1, player2 = create_players(evaluator, 10, cfg)
    buffer = ReplayBuffer(max_size=10_000)
    runner = SelfPlayRunner(
        player1,
        player2,
        buffer,
        augment_fn=insertion_augment_fn(cfg),
        config=cfg,
        logger_path=str(tmp_path / "sp.jsonl"),
        first_game_index=next_game_index(buffer, cfg.cycle),
    )
    first = runner.play_game()
    second = runner.play_game()

    assert insertion_augment_fn(cfg) is None
    assert buffer.get_game_ids() == [(7, 0)] * first + [(7, 1)] * second
    assert next_game_index(buffer, 7) == 2
    assert next_game_index(buffer, 8) == 0
    # Stored as played: the first position of each game is the empty board.
    assert float(buffer.buffer[0][0][:2].sum()) == 0.0


# --- symmetries -----------------------------------------------------------------------------


def test_all_eight_symmetries_are_distinct_and_keep_policy_aligned():
    state = torch.zeros(3, 8, 8)
    state[0, 1, 5] = 1.0  # off every symmetry axis, so all eight images differ
    policy = torch.zeros(8, 8)
    policy[1, 5] = 1.0

    images = set()
    for index in range(N_SYMMETRIES):
        new_state, new_policy = apply_symmetry(state, policy, index)
        stone = tuple(torch.nonzero(new_state[0])[0].tolist())
        target = tuple(torch.nonzero(new_policy)[0].tolist())
        assert stone == target
        images.add(stone)
    assert len(images) == 8

    rng = random.Random(0)
    drawn = {
        tuple(torch.nonzero(random_symmetry(state, policy, rng)[0][0])[0].tolist())
        for _ in range(200)
    }
    assert drawn == images


def test_trainer_draws_positions_in_varying_orientations(tmp_path):
    state = torch.zeros(3, 8, 8)
    state[0, 1, 5] = 1.0
    buffer = ReplayBuffer(max_size=32)
    buffer.add([(state, torch.full((8, 8), 1 / 64), 1.0)] * 32, game_id="A")

    def orientations(augment):
        trainer = make_trainer(tmp_path, buffer, augment_symmetries=augment)
        trainer.writer.close()
        states, _policies, _values = trainer._draw_batch()
        return {tuple(torch.nonzero(s[0])[0].tolist()) for s in states}

    assert orientations(augment=False) == {(1, 5)}
    assert len(orientations(augment=True)) > 1


# --- training length, hold-out, early stopping ---------------------------------------------


def test_training_length_follows_the_buffer_when_given_in_passes(tmp_path):
    buffer = make_buffer(n_games=40, positions_per_game=10)  # 400 positions
    trainer = make_trainer(tmp_path, buffer, train_passes=2.0, eval_every_passes=0.5)
    trainer.writer.close()

    assert trainer.holdout_kind == "game"
    assert len(trainer.holdout_samples) == 40  # 4 of 40 games
    assert len(trainer.replay_buffer) == 360
    assert trainer.steps_per_epoch == 12  # ceil(0.5 * 360 / 16)
    assert trainer.epochs == 4  # 2.0 passes / 0.5 per interval
    assert trainer.passes_per_epoch == pytest.approx(12 * 16 / 360)


def test_each_interval_reports_held_out_policy_and_value_loss(tmp_path):
    trainer = make_trainer(tmp_path, make_buffer(), train_passes=1.0, eval_every_passes=0.5)
    seen = []
    trainer.train(on_epoch_end=seen.append)

    assert len(seen) == len(trainer.history) == 2
    for record in seen:
        assert set(record["holdout"]) == {"policy", "value", "total", "value_sign_acc"}
        assert set(record["train_eval"]) == {"policy", "value", "total", "value_sign_acc"}
        assert 0.0 <= record["holdout"]["value_sign_acc"] <= 1.0
        assert record["holdout_kind"] == "game"
        assert record["selection_loss"] == record["holdout"]["total"]
    assert seen[-1]["passes"] == pytest.approx(2 * trainer.passes_per_epoch)


def test_early_stopping_hands_on_the_best_weights(tmp_path):
    trainer = make_trainer(
        tmp_path,
        make_buffer(),
        train_passes=5.0,
        eval_every_passes=0.5,
        early_stop_patience=2,
        restore_best_at_end=True,
    )
    assert trainer.epochs == 10

    # Scripted held-out curve: improves until interval 2, then gets worse.
    curve = iter([1.0, 0.8, 0.9, 0.95, 0.99, 0.99, 0.99, 0.99, 0.99, 0.99])
    flat = {"policy": 0.5, "value": 0.5, "total": 0.5, "value_sign_acc": None}

    def scripted(samples):
        if samples is trainer.holdout_samples:
            total = next(curve)
            return {"policy": total, "value": 0.0, "total": total, "value_sign_acc": None}
        return flat

    trainer.evaluate_split = scripted
    best_epoch, best_loss = trainer.train()

    assert (best_epoch, best_loss) == (2, 0.8)
    assert len(trainer.history) == 4  # stopped two intervals after the best one

    best = torch.load(tmp_path / "best.pth")
    last = torch.load(tmp_path / "last.pth")
    assert best["epoch"] == last["epoch"] == 2
    for name, tensor in best["model_state_dict"].items():
        assert torch.equal(tensor, last["model_state_dict"][name])
        assert torch.equal(tensor.cpu(), trainer.model.state_dict()[name].cpu())


def test_optimizer_decays_weights_everywhere_and_nothing_else():
    model = PolicyValueNet(board_size=8, num_blocks=1)
    config = SimpleNamespace(learning_rate=1e-3, weight_decay=1e-4)
    optimizer = build_optimizer(model, config)

    assert isinstance(optimizer, torch.optim.AdamW)
    value_ids = {
        id(p) for p in list(model.value_conv.parameters()) + list(model.value_fc.parameters())
    }
    seen = 0
    for group in optimizer.param_groups:
        for param in group["params"]:
            seen += 1
            assert group["weight_decay"] == (1e-4 if param.ndim > 1 else 0.0)
            assert group["lr"] == pytest.approx(3e-4 if id(param) in value_ids else 1e-3)
    assert seen == len(list(model.parameters()))
    # The trunk's convolutions are decayed too, not only the value head.
    trunk_weight = model.conv_input.weight
    assert any(
        group["weight_decay"] > 0 and any(p is trunk_weight for p in group["params"])
        for group in optimizer.param_groups
    )


# --- matches and the calibration run --------------------------------------------------------


def test_play_match_scores_the_candidate_over_paired_openings():
    from game.openings import sample_openings
    from game.player import RandomPlayer, TacticalPlayer

    result = arena.play_match(TacticalPlayer(), RandomPlayer(0), sample_openings(6, seed=3))

    assert result["pairs"] == 6
    assert result["wins"] + result["losses"] + result["draws"] == 12
    assert result["score"] == (result["wins"] + 0.5 * result["draws"]) / 12
    assert result["score_ci95_lo"] <= result["score"] <= result["score_ci95_hi"]
    assert result["score"] > 0.7


def test_calibration_run_records_the_curve_and_anchor_scores(tmp_path, monkeypatch):
    buffer_path = tmp_path / "buffer.pkl"
    make_buffer(n_games=40, positions_per_game=10).save(str(buffer_path))
    out = tmp_path / "calibration" / "result.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "calibrate_training_length.py",
            "--buffer", str(buffer_path),
            "--max_passes", "1",
            "--eval_every_passes", "0.5",
            "--anchor_passes", "0.5,1",
            "--anchors", "random",
            "--openings", "1",
            "--sims", "4",
            "--batch_size", "16",
            "--out", str(out),
        ],
    )  # fmt: skip
    calibrate_training_length.main()

    with open(out) as f:
        result = json.load(f)
    assert result["holdout_kind"] == "game"
    assert len(result["history"]) == 2
    for record in result["history"]:
        assert record["holdout"]["total"] > 0
        assert record["anchors"]["random"]["pairs"] == 1


def test_learning_curve_scores_every_size_on_the_same_held_out_games(tmp_path, monkeypatch):
    from scripts import learning_curve

    buffer_path = tmp_path / "buffer.pkl"
    make_buffer(n_games=60, positions_per_game=8).save(str(buffer_path))
    out = tmp_path / "curve" / "result.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "learning_curve.py",
            "--buffer", str(buffer_path),
            "--sizes", "10,20",
            "--holdout_games", "10",
            "--cycle", "1",
            "--max_passes", "1",
            "--anchors", "random",
            "--openings", "1",
            "--sims", "4",
            "--batch_size", "16",
            "--out", str(out),
        ],
    )  # fmt: skip
    learning_curve.main()

    with open(out) as f:
        result = json.load(f)
    assert result["holdout_games"] == 10 and result["holdout_positions"] == 80
    assert [entry["games"] for entry in result["results"]] == [10, 20]
    assert [entry["positions"] for entry in result["results"]] == [80, 160]
    for entry in result["results"]:
        held = entry["best"]["holdout"]
        assert held["value_sign_acc_lo"] <= held["value_sign_acc"] <= held["value_sign_acc_hi"]
        assert entry["anchors"]["random"]["pairs"] == 1
        # Ten held-out games of eight positions: one last ply each, two positions 7+ from the end.
        assert held["by_distance"]["last ply"]["n"] == 10
        assert held["by_distance"]["7-12 plies from the end"]["n"] == 20
        assert sum(cell["n"] for cell in held["by_distance"].values()) == 80
        assert 0.5 <= held["colour_baseline"] <= 1.0
        assert 0.0 <= held["value_concordance"] <= 1.0
        assert held["value_skill"] <= 1.0 and held["draw_share"] == 0.0
