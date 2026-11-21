import random
from collections.abc import Hashable, Sequence

import torch

Sample = tuple[torch.Tensor, torch.Tensor, float]


class ReplayBuffer:
    """In-memory FIFO buffer of self-play examples.

    Each sample is a ``(state, policy, value)`` tuple. Alongside the samples the buffer
    keeps the id of the game each one came from (``game_ids``), so that a hold-out split
    can be made by game: positions of one game share an outcome and differ by a stone or
    two, and a split by position puts near-copies of the training data in the hold-out set.
    """

    def __init__(self, max_size: int) -> None:
        self.max_size = max_size
        self.buffer: list[Sample] = []
        self.game_ids: list[Hashable | None] = []

    def __setstate__(self, state: dict) -> None:
        # Buffers pickled before game ids existed load with every id unknown.
        self.__dict__.update(state)
        if "game_ids" not in state:
            self.game_ids = [None] * len(self.buffer)

    def add(
        self,
        game_data: Sequence[Sample],
        game_id: Hashable | None = None,
        game_ids: Sequence[Hashable | None] | None = None,
    ) -> None:
        """Append samples.

        ``game_id`` labels all of ``game_data`` as one game. ``game_ids`` gives one id per
        sample instead, for copying samples that already carry ids from another buffer.
        """
        game_data = list(game_data)
        if game_ids is None:
            game_ids = [game_id] * len(game_data)
        elif len(game_ids) != len(game_data):
            raise ValueError("game_ids must have one entry per sample")

        self._realign_ids()
        self.buffer.extend(game_data)
        self.game_ids.extend(game_ids)

        # Trim if over capacity (FIFO)
        overflow = len(self.buffer) - self.max_size
        if overflow > 0:
            self.buffer = self.buffer[overflow:]
            self.game_ids = self.game_ids[overflow:]

    def get_game_ids(self) -> list[Hashable | None]:
        """One game id per sample, in buffer order. ``None`` where the game is unknown."""
        self._realign_ids()
        return list(self.game_ids)

    def has_game_ids(self) -> bool:
        ids = self.get_game_ids()
        return bool(ids) and all(gid is not None for gid in ids)

    def _realign_ids(self) -> None:
        # ``buffer`` is sometimes assigned directly. If that left the ids out of step, they
        # no longer describe these samples, so drop them rather than mislabel.
        if len(getattr(self, "game_ids", [])) != len(self.buffer):
            self.game_ids = [None] * len(self.buffer)

    def sample(self, batch_size: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Returns a batch of (state, policy, value) as PyTorch tensors.
        """
        batch = random.sample(self.buffer, batch_size)
        states, policies, values = zip(*batch, strict=True)

        return (
            torch.stack(states),  # Shape: [B, 3, 8, 8]
            torch.stack(policies),  # Shape: [B, 8, 8]
            torch.tensor(values, dtype=torch.float32),  # Shape: [B]
        )

    def get_all_targets(self) -> list[float]:
        return [sample[2] for sample in self.buffer]

    @classmethod
    def load(cls, path: str) -> "ReplayBuffer":
        import pickle

        with open(path, "rb") as f:
            return pickle.load(f)

    def save(self, path: str) -> None:
        import pickle

        with open(path, "wb") as f:
            # noinspection PyTypeChecker
            pickle.dump(self, f)

    def __len__(self) -> int:
        return len(self.buffer)

    def shuffle(self) -> None:
        """Shuffles the buffer in-place, keeping each sample with its game id."""
        self._realign_ids()
        order = list(range(len(self.buffer)))
        random.shuffle(order)
        self.buffer = [self.buffer[i] for i in order]
        self.game_ids = [self.game_ids[i] for i in order]


def split_by_game(
    buffer: ReplayBuffer, holdout_frac: float, seed: int
) -> tuple[ReplayBuffer, list[Sample], str]:
    """Split a buffer into a training buffer and a hold-out list.

    Returns ``(train_buffer, holdout_samples, kind)``. ``kind`` is ``"game"`` when whole
    games were held out, and ``"sample"`` when the buffer has no game ids and the split had
    to fall back to individual positions - in which case hold-out numbers are optimistic,
    because the hold-out set then contains positions from games that are also trained on.
    """
    samples = list(buffer.buffer)
    ids = buffer.get_game_ids()
    rng = random.Random(seed)

    if buffer.has_game_ids():
        games = sorted(set(ids), key=repr)
        rng.shuffle(games)
        n_holdout_games = max(1, round(len(games) * holdout_frac))
        holdout_games = set(games[:n_holdout_games])
        is_holdout = [gid in holdout_games for gid in ids]
        kind = "game"
    else:
        order = list(range(len(samples)))
        rng.shuffle(order)
        chosen = set(order[: int(len(samples) * holdout_frac)])
        is_holdout = [i in chosen for i in range(len(samples))]
        kind = "sample"

    holdout = [s for s, held in zip(samples, is_holdout, strict=True) if held]
    train_buffer = ReplayBuffer(max_size=max(1, len(samples) - len(holdout)))
    train_buffer.add(
        [s for s, held in zip(samples, is_holdout, strict=True) if not held],
        game_ids=[g for g, held in zip(ids, is_holdout, strict=True) if not held],
    )
    return train_buffer, holdout, kind
