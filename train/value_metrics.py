"""Does the value head read the position, or only know which colour tends to win?

Two measures, both built so that knowing the colour to move is worth nothing and drawn games
count:

- **skill**: 1 - (the head's squared error) / (the squared error of the best colour-only
  predictor: the average result for Black-to-move positions and for White-to-move positions).
  0 means no better than knowing the colour, 1 means perfect, negative means worse than
  knowing the colour (a confident head that is often wrong).
- **concordance**: take two positions with the same colour to move whose games ended
  differently; how often does the head give the higher value to the one that ended better?
  0.5 is a coin flip, 1.0 is always. It ignores how large the values are, only their order.

"Winner picked" (is the value on the right side of zero) fails on both counts: once one colour
wins most games it is matched by always backing that colour, and it has to leave draws out.

Positions of one game share a result, so intervals are from resampling whole games.
"""

import numpy as np

OUTCOME_LEVELS = (-1.0, 0.0, 1.0)


def black_to_move(states) -> np.ndarray:
    """True where Black is to move: both sides have the same number of stones.

    ``states`` is a [N, C, H, W] array or tensor with the mover's stones in plane 0 and the
    opponent's in plane 1.
    """
    states = np.asarray(states)
    return states[:, 0].sum(axis=(1, 2)) == states[:, 1].sum(axis=(1, 2))


def skill_over_colour(value, z, is_black) -> float | None:
    """1 - MSE(value) / MSE(best constant per colour to move). None if that MSE is zero."""
    value, z, is_black = np.asarray(value, float), np.asarray(z, float), np.asarray(is_black, bool)
    baseline_error = 0.0
    for colour in (True, False):
        mask = is_black == colour
        if mask.any():
            baseline_error += float(((z[mask] - z[mask].mean()) ** 2).sum())
    if baseline_error <= 0:
        return None
    return 1.0 - float(((value - z) ** 2).sum()) / baseline_error


def _concordant_pairs(low: np.ndarray, high: np.ndarray) -> tuple[float, float]:
    """(pairs ordered correctly, all pairs) between values whose outcomes are lower/higher.

    A tie in value counts as half.
    """
    if low.size == 0 or high.size == 0:
        return 0.0, 0.0
    ordered = np.sort(low)
    below = np.searchsorted(ordered, high, side="left")
    equal = np.searchsorted(ordered, high, side="right") - below
    return float(below.sum() + 0.5 * equal.sum()), float(low.size * high.size)


def concordance(value, z, is_black) -> float | None:
    """Share of same-colour, different-result position pairs the value orders correctly."""
    value, z, is_black = np.asarray(value, float), np.asarray(z, float), np.asarray(is_black, bool)
    right, total = 0.0, 0.0
    for colour in (True, False):
        mask = is_black == colour
        groups = [value[mask & (z == level)] for level in OUTCOME_LEVELS]
        for lower in range(len(groups)):
            for higher in range(lower + 1, len(groups)):
                r, t = _concordant_pairs(groups[lower], groups[higher])
                right, total = right + r, total + t
    return right / total if total else None


def value_report(value, z, is_black, game_index=None, n_boot=300, seed=0) -> dict:
    """Skill and concordance, with intervals when ``game_index`` (one id per position) is given.

    Also returns the pieces needed to read them: how many positions, the share that ended in
    a draw, and the mean squared error of the head and of the colour-only predictor.
    """
    value, z, is_black = np.asarray(value, float), np.asarray(z, float), np.asarray(is_black, bool)
    colour_mse = 0.0
    for colour in (True, False):
        mask = is_black == colour
        if mask.any():
            colour_mse += float(((z[mask] - z[mask].mean()) ** 2).sum())
    report = {
        "positions": int(z.size),
        "draw_share": float((z == 0).mean()) if z.size else None,
        "value_mse": float(((value - z) ** 2).mean()) if z.size else None,
        "colour_only_mse": colour_mse / z.size if z.size else None,
        "skill": skill_over_colour(value, z, is_black),
        "concordance": concordance(value, z, is_black),
        "skill_lo": None,
        "skill_hi": None,
        "concordance_lo": None,
        "concordance_hi": None,
    }
    if game_index is None or z.size == 0:
        return report

    game_index = np.asarray(game_index)
    games = np.unique(game_index)
    members = [np.flatnonzero(game_index == g) for g in games]
    rng = np.random.default_rng(seed)
    skills, concordances = [], []
    for _ in range(n_boot):
        picked = np.concatenate([members[k] for k in rng.integers(0, len(games), len(games))])
        s = skill_over_colour(value[picked], z[picked], is_black[picked])
        c = concordance(value[picked], z[picked], is_black[picked])
        if s is not None:
            skills.append(s)
        if c is not None:
            concordances.append(c)
    if skills:
        report["skill_lo"], report["skill_hi"] = (
            float(np.quantile(skills, 0.025)),
            float(np.quantile(skills, 0.975)),
        )
    if concordances:
        report["concordance_lo"], report["concordance_hi"] = (
            float(np.quantile(concordances, 0.025)),
            float(np.quantile(concordances, 0.975)),
        )
    return report
