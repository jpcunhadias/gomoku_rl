"""Opening positions for evaluation matches.

A match between two deterministic players from the empty board is one game per colour, no
matter how many times it is replayed. Starting each pair of games from a different short
opening, and playing every opening once with each colour assignment, gives games that are
distinct by construction, with any opening's built-in advantage cancelling inside its pair.

Openings that are rotations or reflections of one another are treated as the same opening
and appear only once.
"""

import random
from itertools import permutations

Move = tuple[int, int]


def _symmetries(size: int):
    """The eight board symmetries (rotations and reflections) as cell mappings."""
    last = size - 1
    return (
        lambda r, c: (r, c),
        lambda r, c: (c, last - r),
        lambda r, c: (last - r, last - c),
        lambda r, c: (last - c, r),
        lambda r, c: (r, last - c),
        lambda r, c: (last - r, c),
        lambda r, c: (c, r),
        lambda r, c: (last - c, last - r),
    )


def canonical_key(moves: list[Move], size: int = 8):
    """A key shared by every rotation or reflection of the position ``moves`` leads to.

    Only the resulting position matters, not the order stones of one colour were placed
    in: moves at even indices are Black's, odd indices White's.
    """
    keys = []
    for transform in _symmetries(size):
        black = tuple(sorted(transform(r, c) for r, c in moves[0::2]))
        white = tuple(sorted(transform(r, c) for r, c in moves[1::2]))
        keys.append((black, white))
    return min(keys)


def enumerate_openings(board_size: int = 8, plies: int = 2, margin: int = 1) -> list[list[Move]]:
    """Every distinct opening of ``plies`` stones placed inside the central region.

    ``margin`` rows and columns at each edge are left out, so openings stay in the part of
    the board where five-in-a-row is still possible in every direction. The order of the
    returned list is deterministic.
    """
    cells = [
        (r, c)
        for r in range(margin, board_size - margin)
        for c in range(margin, board_size - margin)
    ]
    seen = set()
    openings = []
    for sequence in permutations(cells, plies):
        key = canonical_key(list(sequence), board_size)
        if key not in seen:
            seen.add(key)
            openings.append(list(sequence))
    return openings


def sample_openings(
    n: int, seed: int, board_size: int = 8, plies: int = 2, margin: int = 1
) -> list[list[Move]]:
    """``n`` distinct openings drawn without replacement, reproducible from ``seed``."""
    pool = enumerate_openings(board_size=board_size, plies=plies, margin=margin)
    if n > len(pool):
        raise ValueError(
            f"Asked for {n} openings but only {len(pool)} distinct {plies}-ply openings exist "
            f"on a {board_size}x{board_size} board with margin {margin}. "
            "Use fewer, or more plies."
        )
    return random.Random(seed).sample(pool, n)
