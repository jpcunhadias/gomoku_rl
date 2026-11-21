import pytest
import torch

from game.player import MCTSPlayer
from mcts.evaluators import NeuralEvaluator
from mcts.mcts import MCTS
from model.policy_value_net import PolicyValueNet
from train.config import get_config
from train.replay_buffer import ReplayBuffer
from train.self_play import SelfPlayRunner

config = get_config()
# The runner takes its per-move simulation count from the config, not from the MCTS objects
# built below. Keep it small: these tests check data shape and termination, not play quality.
config.sim_budget = {"early": 30, "mid": 30, "late": 30}


def test_self_play_game_populates_buffer(tmp_path):
    model = PolicyValueNet(board_size=8)
    model._init_weights()
    evaluator = NeuralEvaluator(model)
    buffer = ReplayBuffer(max_size=100)

    mcts_player1 = MCTSPlayer(
        MCTS(evaluator_fn=evaluator, n_simulations=50),
        temperature=1.0,
    )
    mcts_player2 = MCTSPlayer(MCTS(evaluator_fn=evaluator, n_simulations=50), temperature=1.0)

    runner = SelfPlayRunner(
        player1=mcts_player1,
        player2=mcts_player2,
        buffer=buffer,
        verbose=False,
        config=config,
        logger_path=str(tmp_path / "selfplay_test.jsonl"),
    )

    runner.play_game()
    assert len(buffer) > 0, "Replay buffer is empty after self-play!"

    states, policies, values = buffer.sample(1)
    assert states[0].shape == (3, 8, 8)
    assert policies[0].shape == (8, 8)
    # Policy should represent a probability distribution over the board
    assert abs(policies[0].sum().item() - 1.0) < 1e-5
    assert values[0].item() in [-1, 0, 1]


def test_self_play_generates_valid_data(tmp_path):
    """Test that self-play generates valid training samples."""
    model = PolicyValueNet(board_size=8, num_blocks=3)
    model._init_weights()
    evaluator = NeuralEvaluator(model)
    buffer = ReplayBuffer(max_size=200)

    mcts_player1 = MCTSPlayer(
        MCTS(evaluator_fn=evaluator, n_simulations=30),
        temperature=1.0,
    )
    mcts_player2 = MCTSPlayer(
        MCTS(evaluator_fn=evaluator, n_simulations=30),
        temperature=1.0,
    )

    runner = SelfPlayRunner(
        player1=mcts_player1,
        player2=mcts_player2,
        buffer=buffer,
        verbose=False,
        config=config,
        logger_path=str(tmp_path / "selfplay_test.jsonl"),
    )

    # Play a few games
    for _ in range(2):
        runner.play_game()

    assert len(buffer) > 0

    # Sample all data
    states, policies, values = buffer.sample(min(len(buffer), 10))

    # Validate states
    for state in states:
        assert state.shape == (3, 8, 8)
        # States should be binary (0 or 1)
        assert torch.all((state == 0) | (state == 1))

    # Validate policies
    for policy in policies:
        assert policy.shape == (8, 8)
        # Policy should sum to 1
        assert abs(policy.sum().item() - 1.0) < 1e-4
        # All probabilities should be non-negative
        assert torch.all(policy >= 0)

    # Validate values
    for value in values:
        assert value.item() in [-1.0, 0.0, 1.0]


def test_self_play_temperature_effect(tmp_path):
    """Integration smoke test: self-play runs end-to-end at both a low and a high
    temperature and produces well-formed data either way. This does NOT assert that high
    temperature produces higher-entropy policies - a single game's handful of samples is too
    noisy to check that reliably (the previous version of this test tried to and only ever
    asserted entropy >= 0, which is trivially true and doesn't test the claim at all). The
    actual temperature-to-entropy relationship is checked deterministically, on fixed visit
    counts, in tests/test_mcts_extended.py::test_normalize_counts_temperature_effect."""
    model = PolicyValueNet(board_size=8, num_blocks=3)
    model._init_weights()
    evaluator = NeuralEvaluator(model)

    # Low temperature (more deterministic)
    buffer_low_temp = ReplayBuffer(max_size=100)
    mcts_low1 = MCTSPlayer(
        MCTS(evaluator_fn=evaluator, n_simulations=30),
        temperature=0.1,
    )
    mcts_low2 = MCTSPlayer(
        MCTS(evaluator_fn=evaluator, n_simulations=30),
        temperature=0.1,
    )
    runner_low = SelfPlayRunner(
        player1=mcts_low1,
        player2=mcts_low2,
        buffer=buffer_low_temp,
        verbose=False,
        config=config,
        logger_path=str(tmp_path / "selfplay_test_low.jsonl"),
    )

    # High temperature (more exploration)
    buffer_high_temp = ReplayBuffer(max_size=100)
    mcts_high1 = MCTSPlayer(
        MCTS(evaluator_fn=evaluator, n_simulations=30),
        temperature=2.0,
    )
    mcts_high2 = MCTSPlayer(
        MCTS(evaluator_fn=evaluator, n_simulations=30),
        temperature=2.0,
    )
    runner_high = SelfPlayRunner(
        player1=mcts_high1,
        player2=mcts_high2,
        buffer=buffer_high_temp,
        verbose=False,
        config=config,
        logger_path=str(tmp_path / "selfplay_test_high.jsonl"),
    )

    runner_low.play_game()
    runner_high.play_game()

    # Both should generate data
    assert len(buffer_low_temp) > 0
    assert len(buffer_high_temp) > 0

    # Every stored policy must actually be a valid probability distribution over the board,
    # regardless of temperature - this is a real, checkable invariant (unlike "entropy >= 0",
    # which is true of literally any policy and asserts nothing).
    _, policies_low, _ = buffer_low_temp.sample(min(10, len(buffer_low_temp)))
    _, policies_high, _ = buffer_high_temp.sample(min(10, len(buffer_high_temp)))
    for policy in list(policies_low) + list(policies_high):
        assert torch.all(policy >= 0)
        assert abs(policy.sum().item() - 1.0) < 1e-4


def test_self_play_game_terminates(tmp_path):
    """Test that self-play games terminate properly."""
    model = PolicyValueNet(board_size=8, num_blocks=3)
    model._init_weights()
    evaluator = NeuralEvaluator(model)
    buffer = ReplayBuffer(max_size=100)

    mcts_player1 = MCTSPlayer(
        MCTS(evaluator_fn=evaluator, n_simulations=20),
        temperature=1.0,
    )
    mcts_player2 = MCTSPlayer(
        MCTS(evaluator_fn=evaluator, n_simulations=20),
        temperature=1.0,
    )

    runner = SelfPlayRunner(
        player1=mcts_player1,
        player2=mcts_player2,
        buffer=buffer,
        verbose=False,
        config=config,
        logger_path=str(tmp_path / "selfplay_test.jsonl"),
    )

    # Should complete without hanging
    result = runner.play_game()

    # Result is number of samples added to buffer
    assert isinstance(result, int)
    assert result > 0, "No samples were added to buffer"
    assert len(buffer) > 0, "Buffer is empty after game"


if __name__ == "__main__":
    pytest.main()
