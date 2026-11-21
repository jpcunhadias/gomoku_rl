import math
import random
from collections import Counter, defaultdict
from collections.abc import Callable, Sequence

import torch

from train.bucketer import BucketKey, bucket_key

# Draw buckets get no share: with this sampler on, drawn positions are only ever picked as
# a fallback when another bucket runs short, so the value head sees almost no z = 0. The
# reference config trains with uniform sampling instead (use_stratified_sampler=False).
TARGET_MIX = {
    # WIN (sum 0.5)
    BucketKey("win", "early"): 0.125,  # 0.10 / 0.80
    BucketKey("win", "mid"): 0.250,  # 0.20 / 0.80
    BucketKey("win", "late"): 0.125,  # 0.10 / 0.80
    # LOSS (sum 0.5)
    BucketKey("loss", "early"): 0.125,
    BucketKey("loss", "mid"): 0.250,
    BucketKey("loss", "late"): 0.125,
    # DRAW
    BucketKey("draw", "early"): 0.0,
    BucketKey("draw", "mid"): 0.0,
    BucketKey("draw", "late"): 0.0,
}

assert abs(sum(TARGET_MIX.values()) - 1.0) < 1e-9


class StratifiedBatchSampler:
    """
    Builds per-bucket index lists over the current training samples.

    Each sample's bucket is derived from the sample itself: the outcome from its value
    target, the game phase from the number of stones on the board (planes 0 and 1 of the
    state), which is the ply the position was recorded at. Labels therefore stay correct
    however the list is ordered - seeded from another cycle, shuffled for a hold-out
    split, or augmented (board symmetries keep the stone count).

    An earlier version read labels from the self-play JSONL sidecar and matched them to
    the buffer by position. That only held while the buffer was in pure append order,
    which the trainer's hold-out shuffle breaks, leaving the labels at chance.
    """

    def __init__(
        self,
        samples_fn: Callable[[], Sequence[tuple[torch.Tensor, torch.Tensor, float]]],
        target_mix: dict[BucketKey, float],
        rng: random.Random | None = None,
        refresh_every: int = 1000,
    ) -> None:
        self.samples_fn = samples_fn
        self.refresh_every = refresh_every
        self.rng = rng or random.Random(0)

        s = sum(target_mix.values())
        self.target_mix = {k: v / s for k, v in target_mix.items()}  # normalize

        self._bucket_indices: dict[BucketKey, list[int]] = defaultdict(list)
        self._calls = 0
        self._last_buffer_len = -1
        self._idx_to_bucket: dict[int, BucketKey] = {}
        self._epoch_counts: Counter = Counter()

    @staticmethod
    def bucket_of(state: torch.Tensor, z: float) -> BucketKey:
        ply = int(round(float(state[0].sum() + state[1].sum())))
        return bucket_key(ply, float(z))

    def refresh(self) -> None:
        samples = self.samples_fn()
        self._last_buffer_len = len(samples)
        self._bucket_indices.clear()
        self._idx_to_bucket.clear()
        for idx, (state, _pi, z) in enumerate(samples):
            key = self.bucket_of(state, z)
            self._bucket_indices[key].append(idx)
            self._idx_to_bucket[idx] = key

    def begin_epoch(self) -> None:
        self._epoch_counts.clear()

    def end_epoch_report(self) -> dict[BucketKey, int]:
        out = dict(self._epoch_counts)
        self._epoch_counts = Counter()
        return out

    def _ensure_fresh(self) -> None:
        cur_len = len(self.samples_fn())
        if self._calls % self.refresh_every == 0 or cur_len != self._last_buffer_len:
            self.refresh()

    def sample_indices(self, batch_size: int) -> list[int]:
        self._calls += 1
        self._ensure_fresh()

        # desired counts
        desired: dict[BucketKey, int] = {}
        rem = batch_size
        for k, frac in self.target_mix.items():
            n = int(math.floor(frac * batch_size))
            desired[k] = n
            rem -= n
        # distribute remainder by availability
        if rem > 0:
            by_avail = sorted(self._bucket_indices.items(), key=lambda kv: len(kv[1]), reverse=True)
            i = 0
            while rem > 0 and by_avail:
                k = by_avail[i % len(by_avail)][0]
                desired[k] = desired.get(k, 0) + 1
                rem -= 1
                i += 1

        picked: list[int] = []
        used = set()  # avoid dup within batch

        def _record(idx: int) -> None:
            bk = self._idx_to_bucket.get(idx)
            if bk is not None:
                self._epoch_counts[bk] += 1

        def take_from(key: BucketKey, need: int) -> int:
            got = 0
            pool = self._bucket_indices.get(key, [])
            # with replacement across steps, but no dup in a batch
            tries = 0
            while got < need and pool and tries < max(1, need * 5):
                idx = self.rng.choice(pool)
                tries += 1
                if idx not in used:
                    used.add(idx)
                    picked.append(idx)
                    got += 1
                    _record(idx)
            return got

        def fallback_fill(k: BucketKey, need: int) -> None:
            # neighbor phases (same outcome)
            order = {"early": 0, "mid": 1, "late": 2}
            phases = ["early", "mid", "late"]
            p0 = order[k.phase]
            for p in [p0 - 1, p0 + 1]:
                if 0 <= p < 3 and need > 0:
                    got = take_from(BucketKey(k.outcome, phases[p]), need)
                    need -= got
            # same phase, other outcomes
            for o in ["win", "loss", "draw"]:
                if need <= 0:
                    break
                if o != k.outcome:
                    got = take_from(BucketKey(o, k.phase), need)
                    need -= got
            # global pool
            if need > 0:
                flat = [i for _, lst in self._bucket_indices.items() for i in lst]
                tries = 0
                while need > 0 and flat and tries < max(1, need * 10):
                    idx = self.rng.choice(flat)
                    tries += 1
                    if idx not in used:
                        used.add(idx)
                        picked.append(idx)
                        need -= 1
                        _record(idx)

        for k, need in desired.items():
            got = take_from(k, need)
            if got < need:
                fallback_fill(k, need - got)

        return picked
