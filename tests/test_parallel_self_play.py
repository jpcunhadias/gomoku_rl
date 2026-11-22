"""Self-play spread over several processes."""

import json
import random

import numpy as np
import pytest
import torch

from model.policy_value_net import PolicyValueNet
from train.config import get_config
from train.replay_buffer import ReplayBuffer
from train.self_play import plan_chunks, play_games_in_parallel


def small_config():
    cfg = get_config()
    cfg.seed, cfg.cycle = 3, 5
    cfg.sim_budget = {"early": 8, "mid": 8, "late": 8}
    cfg.self_play_chunk_games = 2
    return cfg


def play(tmp_path, name, workers, n_games=5):
    torch.manual_seed(0)
    weights = PolicyValueNet(board_size=8).state_dict()
    buffer = ReplayBuffer(max_size=100_000)
    log = tmp_path / f"{name}.jsonl"
    totals = play_games_in_parallel(
        small_config(), weights, buffer, n_games=n_games, first_game_index=0,
        log_path=str(log), workers=workers,
    )  # fmt: skip
    return buffer, log, totals


def test_chunks_cover_every_game_once_with_their_own_seeds():
    plan = plan_chunks(n_games=25, chunk_games=10, first_game_index=40, seed=1, cycle=2)
    assert [(start, size) for start, size, _seed in plan] == [(40, 10), (50, 10), (60, 5)]
    assert len({seed for _start, _size, seed in plan}) == 3
    # Same place in the cycle, same seed; a later batch of games gets different ones.
    again = plan_chunks(n_games=10, chunk_games=10, first_game_index=40, seed=1, cycle=2)
    assert again[0] == plan[0]
    later = plan_chunks(n_games=10, chunk_games=10, first_game_index=65, seed=1, cycle=2)
    assert later[0][2] not in {seed for _start, _size, seed in plan}


def test_parallel_self_play_gives_the_same_games_whatever_the_worker_count(tmp_path):
    two, log, totals = play(tmp_path, "two", workers=2)
    three, _log, _totals = play(tmp_path, "three", workers=3)

    # Every game is there once, in order, tagged with its cycle and index.
    ids = two.get_game_ids()
    assert sorted(set(ids)) == [(5, i) for i in range(5)]
    assert ids == sorted(ids)
    assert set(totals) == {"uniform_root_used", "opening_restarts", "opening_guard_disabled"}

    # Chunks are seeded by position, not by worker: 2 and 3 workers play identical games.
    assert three.get_game_ids() == ids
    assert len(two) == len(three)
    for (s2, p2, z2), (s3, p3, z3) in zip(two.buffer, three.buffer, strict=True):
        assert torch.equal(s2, s3) and torch.equal(p2, p3) and z2 == z3

    # The per-move log is one file again, in game order, and the chunk files are gone.
    records = [json.loads(line) for line in log.read_text().splitlines()]
    summaries = [r for r in records if r.get("type") == "game_summary"]
    assert len(summaries) == 5
    assert len(records) - len(summaries) == len(two)
    assert list(tmp_path.glob("*.chunk*")) == []


def test_parallel_self_play_refuses_the_diversity_manager(tmp_path):
    cfg = small_config()
    cfg.use_diversity_manager = True
    with pytest.raises(ValueError, match="self_play_workers"):
        play_games_in_parallel(
            cfg, PolicyValueNet(board_size=8).state_dict(), ReplayBuffer(max_size=10),
            n_games=2, first_game_index=0, log_path=str(tmp_path / "x.jsonl"), workers=2,
        )  # fmt: skip


@pytest.fixture(autouse=True)
def _seed():
    random.seed(0)
    np.random.seed(0)
