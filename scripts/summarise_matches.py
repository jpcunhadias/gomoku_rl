"""
Turn a pile of arena result files into tables and one rating scale.

Reads every result JSON written by scripts/arena.py in the given folders (a pairing that
appears twice is taken from the first folder that has it) and prints:

  - one score table per seed: every cycle against every other cycle it has played;
  - how consistent each seed's ordering is (does a later cycle ever lose to an earlier one,
    and are there cycles A > B > C with C > A);
  - a single Elo-style rating for every model and anchor, fitted to all results at once, so
    cycles of different seeds sit on one scale. The anchors and the cross-seed matches are
    what tie the seeds together.

Ratings come from a Bradley-Terry fit with draws counted as half a win. Each pairing gets one
imaginary win and one imaginary loss added, which keeps a 100-0 result from pushing a rating
to infinity; it also means ratings far from the rest are lower bounds on the gap, not
measurements of it. The interval is a bootstrap over opening pairs within each match.

Usage (from the project root):
  uv run python scripts/summarise_matches.py RESULTS_DIR [MORE_DIRS ...] [--out summary.json]

Model names are read from the checkpoint paths: c1_cycle{N}_last.pth becomes seed N // 100,
cycle N % 100 (the numbering scripts/run_baseline_seed.sh uses).
"""

import argparse
import glob
import json
import os
import re

import numpy as np

ELO_PER_LOGIT = 400.0 / np.log(10.0)
ANCHOR_ORDER = ("random", "search", "tactical")


def player_name(spec):
    """'s2c5' for a cycle checkpoint, the anchor's name for an anchor, else the file stem."""
    match = re.search(r"cycle(\d+)_(?:last|best)\.pth$", spec)
    if match:
        number = int(match.group(1))
        return f"s{number // 100}c{number % 100}"
    return os.path.splitext(os.path.basename(spec))[0]


def load_matches(folders):
    matches = {}
    for folder in folders:
        for path in sorted(glob.glob(os.path.join(folder, "*.json"))):
            with open(path) as f:
                result = json.load(f)
            if "score" not in result or "candidate" not in result:
                continue
            a, b = player_name(result["candidate"]), player_name(result["baseline"])
            if (a, b) in matches or (b, a) in matches:
                continue
            pair_scores = None
            if result.get("game_records"):
                by_pair = {}
                for game in result["game_records"]:
                    won = game["winner"]
                    score = 0.5 if won == 0 else float(won == game["candidate_color"])
                    by_pair.setdefault(game["pair"], []).append(score)
                pair_scores = [float(np.mean(v)) for _, v in sorted(by_pair.items())]
            matches[(a, b)] = dict(
                a=a,
                b=b,
                score=result["score"],
                lo=result["score_ci95_lo"],
                hi=result["score_ci95_hi"],
                games=result["games"],
                wins=result["wins"],
                losses=result["losses"],
                draws=result["draws"],
                pair_scores=pair_scores,
            )
    return list(matches.values())


def fit_ratings(players, results, prior_games=1.0, iterations=400):
    """Bradley-Terry strengths (logits) from (i, j, score_of_i, n_games) tuples."""
    index = {p: k for k, p in enumerate(players)}
    i = np.array([index[r[0]] for r in results])
    j = np.array([index[r[1]] for r in results])
    n = np.array([r[3] for r in results], dtype=float)
    wins_i = np.array([r[2] * r[3] for r in results]) + prior_games
    n = n + 2 * prior_games
    rating = np.zeros(len(players))
    for _ in range(iterations):
        expected = 1.0 / (1.0 + np.exp(rating[j] - rating[i]))
        grad = np.zeros(len(players))
        hess = np.full(len(players), 1e-9)
        np.add.at(grad, i, wins_i - n * expected)
        np.add.at(grad, j, -(wins_i - n * expected))
        curvature = n * expected * (1.0 - expected)
        np.add.at(hess, i, curvature)
        np.add.at(hess, j, curvature)
        rating = rating + grad / hess  # diagonal Newton step
        rating -= rating.mean()
    return rating


def rate(players, matches, n_boot=200, seed=0):
    """Elo per player with a bootstrap interval, zeroed on the first player in ``players``."""
    results = [(m["a"], m["b"], m["score"], m["games"]) for m in matches]
    base = fit_ratings(players, results)
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        resampled = []
        for m in matches:
            scores = m["pair_scores"]
            if scores:
                draw = rng.choice(scores, size=len(scores), replace=True)
                resampled.append((m["a"], m["b"], float(np.mean(draw)), m["games"]))
            else:
                resampled.append((m["a"], m["b"], m["score"], m["games"]))
        boots.append(fit_ratings(players, resampled))
    boots = np.array(boots)
    zero = players.index(players[0])
    elo = (base - base[zero]) * ELO_PER_LOGIT
    spread = (boots - boots[:, [zero]]) * ELO_PER_LOGIT
    return {
        p: dict(
            elo=float(elo[k]),
            lo=float(np.quantile(spread[:, k], 0.025)),
            hi=float(np.quantile(spread[:, k], 0.975)),
        )
        for k, p in enumerate(players)
    }


def score_of(lookup, row, col):
    """Score of ``row`` against ``col`` and its interval, or None if they have not met."""
    if (row, col) in lookup:
        m = lookup[(row, col)]
        return m["score"], m["lo"], m["hi"]
    if (col, row) in lookup:
        m = lookup[(col, row)]
        return 1 - m["score"], 1 - m["hi"], 1 - m["lo"]
    return None


def seed_cycle(name):
    match = re.fullmatch(r"s(\d+)c(\d+)", name)
    return (int(match.group(1)), int(match.group(2))) if match else None


def print_seed_tables(players, lookup):
    report = {}
    seeds = sorted({seed_cycle(p)[0] for p in players if seed_cycle(p)})
    for seed in seeds:
        cycles = sorted(
            seed_cycle(p)[1] for p in players if seed_cycle(p) and seed_cycle(p)[0] == seed
        )
        names = [f"s{seed}c{c}" for c in cycles]
        print(f"\nSeed {seed}: score of the row cycle against the column cycle")
        print("      " + "".join(f"{'c' + str(c):>7}" for c in cycles))
        for row in names:
            cells = []
            for col in names:
                found = score_of(lookup, row, col) if row != col else None
                cells.append(f"{found[0]:7.2f}" if found else f"{'.':>7}")
            print(f"{row[2:]:>5} " + "".join(cells))

        upsets, unclear, played = [], [], 0
        for later in names:
            for earlier in names:
                if seed_cycle(later)[1] <= seed_cycle(earlier)[1]:
                    continue
                found = score_of(lookup, later, earlier)
                if not found:
                    continue
                played += 1
                score, lo, hi = found
                if hi < 0.5:
                    upsets.append(f"{later[2:]} vs {earlier[2:]} = {score:.2f}")
                elif lo <= 0.5:
                    unclear.append(f"{later[2:]} vs {earlier[2:]} = {score:.2f}")
        cyclic = []
        for x in names:
            for y in names:
                for z in names:
                    if x < y < z or x == y or y == z or x == z:
                        continue
                    sx, sy, sz = (
                        score_of(lookup, x, y),
                        score_of(lookup, y, z),
                        score_of(lookup, z, x),
                    )
                    if sx and sy and sz and sx[1] > 0.5 and sy[1] > 0.5 and sz[1] > 0.5:
                        cyclic.append(tuple(sorted((x, y, z))))
        cyclic = sorted(set(cyclic))
        print(
            f"  {played} pairings played. Later cycle clearly stronger in "
            f"{played - len(upsets) - len(unclear)}, not separated in {len(unclear)}, "
            f"clearly weaker in {len(upsets)}."
        )
        if unclear:
            print("  Not separated: " + "; ".join(unclear))
        if upsets:
            print("  Later cycle clearly weaker: " + "; ".join(upsets))
        print(f"  Circular triples (A beats B beats C beats A, all clearly): {len(cyclic)}")
        report[seed] = dict(played=played, upsets=upsets, not_separated=unclear, cyclic=cyclic)
    return report


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("folders", nargs="+")
    ap.add_argument("--out", default=None, help="Also write the tables as JSON")
    ap.add_argument("--boot", type=int, default=200, help="Bootstrap resamples for the ratings")
    args = ap.parse_args()

    matches = load_matches(args.folders)
    if not matches:
        raise SystemExit("no arena result files found")
    names = {m["a"] for m in matches} | {m["b"] for m in matches}
    anchors = [a for a in ANCHOR_ORDER if a in names]
    models = sorted((n for n in names if seed_cycle(n)), key=seed_cycle)
    others = sorted(names - set(anchors) - set(models))
    players = anchors + others + models
    lookup = {(m["a"], m["b"]): m for m in matches}
    n_games = sum(m["games"] for m in matches)
    print(f"{len(matches)} matches between {len(players)} players, {n_games} games")

    seed_report = print_seed_tables(players, lookup)

    cross = [
        m
        for m in matches
        if seed_cycle(m["a"])
        and seed_cycle(m["b"])
        and seed_cycle(m["a"])[0] != seed_cycle(m["b"])[0]
    ]
    if cross:
        print("\nBetween seeds:")
        for m in cross:
            print(
                f"  {m['a']} vs {m['b']}: {m['score']:.2f} [{m['lo']:.2f}, {m['hi']:.2f}] "
                f"(W{m['wins']} L{m['losses']} D{m['draws']})"
            )

    ratings = rate(players, matches, n_boot=args.boot)
    print(f"\nRatings on one scale ({players[0]} = 0; interval from resampling openings)")
    for name in players:
        r = ratings[name]
        print(f"  {name:>9} {r['elo']:7.0f}  [{r['lo']:6.0f}, {r['hi']:6.0f}]")
    seeds = sorted({seed_cycle(p)[0] for p in models})
    cycles = sorted({seed_cycle(p)[1] for p in models})
    print("\nRating by cycle:")
    print("  cycle " + "".join(f"{'seed ' + str(s):>9}" for s in seeds))
    for c in cycles:
        row = "".join(
            f"{ratings[f's{s}c{c}']['elo']:9.0f}" if f"s{s}c{c}" in ratings else f"{'-':>9}"
            for s in seeds
        )
        print(f"  {c:>5} {row}")

    if args.out:
        slim = [{k: v for k, v in m.items() if k != "pair_scores"} for m in matches]
        with open(args.out, "w") as f:
            json.dump(dict(matches=slim, ratings=ratings, seeds=seed_report), f, indent=2)
        print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
