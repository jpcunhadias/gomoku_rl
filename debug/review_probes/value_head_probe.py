"""Can the network learn "who has the immediate win" when the label is exact, and does the
value head's design matter?

Game outcomes are a noisy label: between weak players most positions do not determine the
result. This probe swaps them for a label that is a pure function of the board:
    +1  the side to move can complete five at once
    -1  it cannot, and the opponent threatens to
     0  neither
and trains only the value output on it, for three variants of the value head: the one in
model/policy_value_net.py, the same with ordinary initialisation, and a standard AlphaZero
head (1x1 conv, BatchNorm, ReLU, a 64-unit hidden layer, ReLU, scalar).

If a variant learned this quickly while the others did not, the head would be the limit. If
none does, the limit is how many examples and steps the trunk needs to pick up line patterns.

Usage (from the project root; any buffers that record game ids):
    PYTHONPATH=. uv run python debug/review_probes/value_head_probe.py \
        checkpoints/buffers/replay_c1_cycle1.pkl [more buffers ...] [--passes 15]
"""

import argparse
import random

import torch
import torch.nn as nn
import torch.nn.functional as F

from game.gomoku import GomokuBoard
from model.policy_value_net import PolicyValueNet
from train.augmentation import random_symmetry
from train.replay_buffer import ReplayBuffer

BATCH = 128
MARGIN = 0.33  # a prediction counts for a class if it is on that side of +-MARGIN


class StandardHeadNet(PolicyValueNet):
    """Same trunk and policy head as PolicyValueNet, with an AlphaZero-style value head."""

    def __init__(self, board_size: int = 8, num_blocks: int = 5) -> None:
        super().__init__(board_size, num_blocks)
        self.value_bn = nn.BatchNorm2d(1)
        self.value_hidden = nn.Linear(board_size * board_size, 64)
        self.value_fc = nn.Linear(64, 1)

    def forward(self, x):
        x = F.relu(self.bn_input(self.conv_input(x)))
        x = self.residual_blocks(x)
        policy = self.policy_fc(self.policy_conv(x).view(x.size(0), -1))
        value = F.relu(self.value_bn(self.value_conv(x))).view(x.size(0), -1)
        return policy, torch.tanh(self.value_fc(F.relu(self.value_hidden(value))))


def current_head():
    return PolicyValueNet(board_size=8)


def current_head_default_init():
    model = PolicyValueNet(board_size=8)
    nn.init.xavier_uniform_(model.value_fc.weight)
    return model


VARIANTS = (
    ("current head", current_head),
    ("current head, default init", current_head_default_init),
    ("standard AlphaZero head", StandardHeadNet),
)


def tactical_label(state):
    """Exact label from the board alone. Plane 0 is the side to move, plane 1 the opponent."""
    board = GomokuBoard()
    board.board[state[0].numpy() > 0] = 1
    board.board[state[1].numpy() > 0] = 2

    def can_win(player):
        board.current_player = player
        for row, col in board.get_legal_moves():
            trial = board.clone()
            trial.apply_move(row, col)
            if trial.check_win()[0]:
                return True
        return False

    if can_win(1):
        return 1.0
    return -1.0 if can_win(2) else 0.0


def load_games(paths):
    """Samples grouped by game id, each game taken from the first buffer that has it.

    A buffer seeded from an earlier cycle repeats some of that cycle's positions. Game ids are
    unique across cycles, so keeping only the first copy stops one game from landing on both
    sides of the hold-out split.
    """
    games = {}
    for path in paths:
        buffer = ReplayBuffer.load(path)
        if not buffer.has_game_ids():
            raise SystemExit(f"{path} does not record game ids")
        already_loaded = set(games)
        for sample, game_id in zip(buffer.buffer, buffer.get_game_ids(), strict=True):
            if game_id not in already_loaded:
                games.setdefault(game_id, []).append(sample)
    return list(games.values())


def accuracy_by_class(model, data):
    model.eval()
    with torch.no_grad():
        value = model(torch.stack([s[0] for s in data]))[1].view(-1)
    model.train()
    label = torch.tensor([s[2] for s in data])
    return (
        float((value[label == 1] > MARGIN).float().mean()),
        float((value[label == -1] < -MARGIN).float().mean()),
        float((value[label == 0].abs() <= MARGIN).float().mean()),
    )


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("buffers", nargs="+")
    ap.add_argument("--passes", type=int, default=15)
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()

    games = load_games(args.buffers)
    random.Random(args.seed).shuffle(games)
    n_hold = len(games) // 5

    def labelled(subset):
        return [(s[0], s[1], tactical_label(s[0])) for game in subset for s in game]

    hold, train = labelled(games[:n_hold]), labelled(games[n_hold:])
    counts = {k: sum(1 for s in train if s[2] == k) for k in (1.0, -1.0, 0.0)}
    print(
        f"{len(games)} games; {len(train)} training positions {counts}, "
        f"{len(hold)} held-out (split by game); {args.passes} passes per variant"
    )
    print("Columns: share of each class predicted correctly, held-out | training sample")

    for name, make in VARIANTS:
        torch.manual_seed(0)
        rng = random.Random(0)
        model = make()
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        print(f"\n== {name} ==", flush=True)
        for epoch in range(1, args.passes + 1):
            for _ in range(len(train) // BATCH):
                batch = [(*random_symmetry(s, pi, rng), t) for s, pi, t in rng.sample(train, BATCH)]
                value = model(torch.stack([s[0] for s in batch]))[1].view(-1)
                loss = F.smooth_l1_loss(value, torch.tensor([s[2] for s in batch]))
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            if epoch == 1 or epoch % 3 == 0:
                held = accuracy_by_class(model, hold)
                seen = accuracy_by_class(model, rng.sample(train, len(hold)))
                print(
                    f"  pass {epoch:2d}: mover can win {held[0]:.2f}  opponent threatens "
                    f"{held[1]:.2f}  neither {held[2]:.2f}   | "
                    f"{seen[0]:.2f} {seen[1]:.2f} {seen[2]:.2f}",
                    flush=True,
                )


if __name__ == "__main__":
    main()
