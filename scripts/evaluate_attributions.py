"""
Score attribution methods against the rules and against the network itself.

Two steps:

  run        For each network, explain the network's probability of the right moves in a
             sample of forced positions with every method and baseline, and score each map.
             One JSON line per (position, method). Networks can run in separate processes.
  summarise  Read every run's lines and print the tables (means with bootstrap intervals,
             paired differences against the baselines), and write them as JSON.

Positions come from the rating-match games of seed 2's cycle-8 model and are classified by
the forced-win solver (game/threats.py): a one-move win, a forced block, a forced win with
fours, or an opponent's forced win to stop. The "right moves" and the answer key (the stones
the threat is built from) come from the same solver. Every network sees the same positions.

Networks: seed 2 at cycles 1, 4 and 8, and the same architecture with random weights (the
model-randomisation check of Adebayo et al. 2018).

Usage (from the project root):
  uv run python scripts/evaluate_attributions.py run RESULTS_DIR --network s2c8 [--per-kind 150]
  uv run python scripts/evaluate_attributions.py summarise [--out-dir DIR]

RESULTS_DIR holds models/ and roundrobin/ as copied from the baseline run.
"""

import argparse
import glob
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from demo.engine import board_from_moves  # noqa: E402
from explain.attribution import BASELINES, METHODS, problem  # noqa: E402
from explain.metrics import (  # noqa: E402
    faithfulness,
    gini,
    localisation,
    rank_correlation,
    ranking,
    stone_scores,
    transform_board,
    transform_move,
    untransform,
)
from game.encoder import board_to_tensor  # noqa: E402
from game.threats import position_facts  # noqa: E402
from model.policy_value_net import PolicyValueNet  # noqa: E402

KINDS = ("win", "block", "forced_win", "defend")
NETWORKS = {"s2c1": 201, "s2c4": 204, "s2c8": 208, "random": None}
DEFAULT_OUT = "checkpoints/attribution_eval"
SOURCE_MODEL = 208  # positions come from this model's games


# --------------------------------------------------------------------------- positions


def collect_positions(results_dir: str, per_kind: int, seed: int) -> tuple[list[dict], list]:
    """Sampled forced positions (with their right moves and answer key), and a background."""
    files = sorted(
        path
        for path in glob.glob(os.path.join(results_dir, "roundrobin", "*.json"))
        if f"c{SOURCE_MODEL}" in os.path.basename(path)
    )
    pools: dict[str, list[dict]] = {kind: [] for kind in KINDS}
    everything, seen = [], set()
    for path in files:
        with open(path) as f:
            records = json.load(f).get("game_records") or []
        for game_index, game in enumerate(records):
            moves = [tuple(m) for m in game["moves"]]
            for ply in range(6, len(moves)):
                board = board_from_moves(moves[:ply])
                key = (board.board.tobytes(), board.current_player)
                if key in seen:
                    continue
                seen.add(key)
                everything.append(moves[:ply])
                facts = position_facts(board)
                if facts.kind in pools and facts.squares and facts.evidence:
                    pools[facts.kind].append(
                        {
                            "source": f"{os.path.basename(path)}#{game_index}@{ply}",
                            "kind": facts.kind,
                            "moves": [list(m) for m in moves[:ply]],
                            "targets": [list(m) for m in facts.squares],
                            "evidence": [list(m) for m in facts.evidence],
                        }
                    )
    rng = np.random.default_rng(seed)
    positions = []
    for kind in KINDS:
        pool = pools[kind]
        chosen = rng.choice(len(pool), size=min(per_kind, len(pool)), replace=False)
        positions += [pool[i] for i in sorted(chosen)]
    background = [everything[i] for i in rng.choice(len(everything), size=32, replace=False)]
    return positions, background


def load_network(results_dir: str, name: str, seed: int) -> PolicyValueNet:
    model = PolicyValueNet(board_size=8)
    number = NETWORKS[name]
    if number is None:
        torch.manual_seed(seed + 1000)
        model = PolicyValueNet(board_size=8)  # fresh initialisation: knows nothing
    else:
        path = Path(results_dir) / "models" / f"c1_cycle{number}_last.pth"
        model.load_state_dict(torch.load(path, map_location="cpu")["model_state_dict"])
    model.eval()
    return model


# --------------------------------------------------------------------------- run


def explain_all(p, background, args, seed):
    maps = {}
    for name, method in (METHODS | BASELINES).items():
        maps[name] = method(
            p,
            background=background,
            seed=seed,
            steps=args.ig_steps,
            samples=args.eg_samples,
            permutations_=args.shapley_permutations,
        )
    return maps


def run(args) -> None:
    torch.set_num_threads(args.threads)
    positions, background_moves = collect_positions(args.results_dir, args.per_kind, args.seed)
    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, "positions.json"), "w") as f:
        json.dump(positions, f)
    background = torch.stack(
        [
            board_to_tensor(b, b.current_player).float()
            for b in (board_from_moves(m) for m in background_moves)
        ]
    )
    model = load_network(args.results_dir, args.network, args.seed)
    robust = args.network in args.robust_networks.split(",")
    out_path = os.path.join(args.out_dir, f"records_{args.network}.jsonl")
    started, written = time.time(), 0
    all_maps = []
    with open(out_path, "w") as out:
        for index, position in enumerate(positions):
            board = board_from_moves([tuple(m) for m in position["moves"]])
            targets = [tuple(m) for m in position["targets"]]
            evidence = [tuple(m) for m in position["evidence"]]
            p = problem(model, board, targets)
            seed = args.seed + index
            maps = explain_all(p, background, args, seed)
            all_maps.append(np.stack([maps[name] for name in maps]))

            f_full = float(p.value(p.x.unsqueeze(0))[0])
            f_empty = float(p.value(p.empty().unsqueeze(0))[0])
            legal = board.get_legal_moves()
            with torch.no_grad():
                logits = model(p.x.unsqueeze(0))[0][0]
            best = max(legal, key=lambda m: float(logits[m[0] * 8 + m[1]]))
            common = {
                "network": args.network,
                "position": index,
                "source": position["source"],
                "kind": position["kind"],
                "stones": len(p.stones),
                "key_stones": len(evidence),
                "targets": len(targets),
                "log_p_right": f_full,
                "log_p_right_empty": f_empty,
                "first_guess_right": best in targets,
            }

            rng = np.random.default_rng(seed)
            key = set(evidence)
            key_order = list(rng.permutation([k for k, s in enumerate(p.stones) if s in key]))
            key_order += list(rng.permutation([k for k, s in enumerate(p.stones) if s not in key]))
            rows: dict[str, dict[str, Any]] = {
                "answer_key": {"faithfulness": faithfulness(p, key_order, args.steps)}
            }
            for name, grid in maps.items():
                order = ranking(stone_scores(grid, p.stones), np.random.default_rng(seed))
                row: dict[str, Any] = {
                    "localisation": localisation(grid, p.stones, evidence, seed=seed),
                    "faithfulness": faithfulness(p, order, args.steps),
                    "gini": gini(grid, p.stones),
                    "total": float(stone_scores(grid, p.stones).sum()),
                }
                rows[name] = row

            if robust:
                symmetry = int(np.random.default_rng(seed).integers(1, 8))
                turned = transform_board(board, symmetry)
                turned_targets = [transform_move(m, 8, symmetry) for m in targets]
                q = problem(model, turned, turned_targets)
                turned_maps = explain_all(q, background, args, seed)
                f_turned = float(q.value(q.x.unsqueeze(0))[0])
                common["symmetry"] = symmetry
                common["log_p_right_turned"] = f_turned
                for name, grid in turned_maps.items():
                    back = untransform(grid, symmetry)
                    rows[name]["symmetry_rank_correlation"] = rank_correlation(
                        stone_scores(maps[name], p.stones), stone_scores(back, p.stones)
                    )

            for name, row in rows.items():
                out.write(json.dumps({**common, "method": name, **row}) + "\n")
                written += 1
            if (index + 1) % 25 == 0:
                elapsed = time.time() - started
                print(f"{args.network}: {index + 1}/{len(positions)} positions, {elapsed:.0f}s")
    np.savez_compressed(
        os.path.join(args.out_dir, f"maps_{args.network}.npz"),
        maps=np.stack(all_maps),
        methods=np.array(list(METHODS | BASELINES)),
    )
    print(f"wrote {written} lines to {out_path} in {time.time() - started:.0f}s")


# --------------------------------------------------------------------------- summarise


def bootstrap(values, n_boot=2000, seed=0):
    values = np.asarray([v for v in values if v is not None], dtype=float)
    if len(values) == 0:
        return None
    rng = np.random.default_rng(seed)
    means = values[rng.integers(0, len(values), (n_boot, len(values)))].mean(axis=1)
    return {
        "mean": float(values.mean()),
        "lo": float(np.quantile(means, 0.025)),
        "hi": float(np.quantile(means, 0.975)),
        "n": int(len(values)),
    }


def fmt(stat, digits=2):
    if stat is None:
        return "-"
    return f"{stat['mean']:.{digits}f} [{stat['lo']:.{digits}f}, {stat['hi']:.{digits}f}]"


def summarise(args) -> None:
    rows = []
    for path in sorted(glob.glob(os.path.join(args.out_dir, "records_*.jsonl"))):
        with open(path) as f:
            rows += [json.loads(line) for line in f]
    if not rows:
        raise SystemExit(f"no records in {args.out_dir}")
    networks = [n for n in NETWORKS if any(r["network"] == n for r in rows)]
    methods = list(METHODS) + list(BASELINES)
    report: dict = {"localisation": {}, "paired": {}, "faithfulness": {}, "other": {}}

    def pick(network, method, kind=None, first_guess=None):
        return [
            r
            for r in rows
            if r["network"] == network
            and r["method"] == method
            and (kind is None or r["kind"] == kind)
            and (first_guess is None or r["first_guess_right"] == first_guess)
        ]

    print("\n== Localisation against the answer key (all kinds; mean [95% interval]) ==")
    for metric in ("auroc", "top_k", "pointing", "mass"):
        print(f"\n{metric}")
        print(f"{'method':22}" + "".join(f"{n:>22}" for n in networks))
        for method in methods:
            cells = []
            for network in networks:
                stat = bootstrap([r["localisation"][metric] for r in pick(network, method)])
                report["localisation"].setdefault(metric, {}).setdefault(method, {})[network] = stat
                cells.append(f"{fmt(stat):>22}")
            print(f"{method:22}" + "".join(cells))
    chance = bootstrap([r["localisation"]["chance_top_k"] for r in pick(networks[0], "random")])
    report["localisation"]["chance_top_k"] = chance
    print(f"\nchance level for top_k and pointing: {fmt(chance)}")

    print("\n== AUROC by kind of position ==")
    for network in networks:
        print(f"\n{network}")
        print(f"{'method':22}" + "".join(f"{k:>22}" for k in KINDS))
        for method in methods:
            cells = []
            for kind in KINDS:
                stat = bootstrap([r["localisation"]["auroc"] for r in pick(network, method, kind)])
                report["localisation"].setdefault("auroc_by_kind", {}).setdefault(
                    network, {}
                ).setdefault(method, {})[kind] = stat
                cells.append(f"{fmt(stat):>22}")
            print(f"{method:22}" + "".join(cells))

    print("\n== AUROC split by whether the network's first guess is right ==")
    for network in networks:
        for method in methods:
            for right in (True, False):
                stat = bootstrap(
                    [r["localisation"]["auroc"] for r in pick(network, method, first_guess=right)]
                )
                report["localisation"].setdefault("auroc_by_first_guess", {}).setdefault(
                    network, {}
                ).setdefault(method, {})[str(right)] = stat
        counts = {right: len(pick(network, "random", first_guess=right)) for right in (True, False)}
        line = ", ".join(
            f"{m}: right {fmt(report['localisation']['auroc_by_first_guess'][network][m]['True'])}"
            f" / wrong {fmt(report['localisation']['auroc_by_first_guess'][network][m]['False'])}"
            for m in methods
        )
        print(f"{network} (first guess right in {counts[True]}, wrong in {counts[False]}): {line}")

    print("\n== Paired differences in AUROC (method minus baseline, same positions) ==")
    for network in networks:
        for method in METHODS:
            for baseline in BASELINES:
                mine = {r["position"]: r["localisation"]["auroc"] for r in pick(network, method)}
                theirs = {
                    r["position"]: r["localisation"]["auroc"] for r in pick(network, baseline)
                }
                diffs = [
                    mine[k] - theirs[k]
                    for k in mine
                    if mine[k] is not None and theirs.get(k) is not None
                ]
                stat = bootstrap(diffs)
                report["paired"].setdefault(network, {}).setdefault(method, {})[baseline] = stat
        print(
            f"{network}: "
            + "; ".join(
                f"{m} vs {b} {fmt(report['paired'][network][m][b])}"
                for m in METHODS
                for b in BASELINES
            )
        )

    print("\n== Faithfulness: AOPC over the first removals / additions ==")
    print(f"{'method':22}" + "".join(f"{n + ' del':>22}{n + ' ins':>22}" for n in networks))
    for method in ["answer_key", *methods]:
        cells = []
        for network in networks:
            for part in ("deletion", "insertion"):
                stat = bootstrap([r["faithfulness"][part] for r in pick(network, method)], seed=1)
                report["faithfulness"].setdefault(part, {}).setdefault(method, {})[network] = stat
                cells.append(f"{fmt(stat, 3):>22}")
        print(f"{method:22}" + "".join(cells))

    print("\n== Randomisation: trained (s2c8) and random-weights maps of the same position ==")
    if "s2c8" in networks and "random" in networks:
        maps8 = np.load(os.path.join(args.out_dir, "maps_s2c8.npz"))
        maps_r = np.load(os.path.join(args.out_dir, "maps_random.npz"))
        names = list(maps8["methods"])
        with open(os.path.join(args.out_dir, "positions.json")) as f:
            positions = json.load(f)
        for method in METHODS:
            k = names.index(method)
            correlations = []
            for i, position in enumerate(positions):
                board = board_from_moves([tuple(m) for m in position["moves"]])
                stones = [(r, c) for r in range(8) for c in range(8) if board.board[r, c]]
                correlations.append(
                    rank_correlation(
                        np.abs(stone_scores(maps8["maps"][i, k], stones)),
                        np.abs(stone_scores(maps_r["maps"][i, k], stones)),
                    )
                )
            stat = bootstrap(correlations)
            report["other"].setdefault("randomisation_rank_correlation", {})[method] = stat
            print(f"  {method:22} rank correlation of |credit|: {fmt(stat)}")

    print("\n== Robustness: rank correlation with the map of the rotated/mirrored board ==")
    for network in networks:
        for method in methods:
            values = [r.get("symmetry_rank_correlation") for r in pick(network, method)]
            if all(v is None for v in values):
                continue
            stat = bootstrap(values)
            report["other"].setdefault("symmetry", {}).setdefault(network, {})[method] = stat
            print(f"  {network} {method:22} {fmt(stat)}")
        turned = [
            abs(r["log_p_right"] - r["log_p_right_turned"])
            for r in pick(network, "random")
            if "log_p_right_turned" in r
        ]
        if turned:
            stat = bootstrap(turned)
            report["other"].setdefault("network_symmetry_gap", {})[network] = stat
            print(f"  {network}: |change in log P(right)| when the board is turned: {fmt(stat, 3)}")

    print("\n== Complexity (Gini of |credit|; 0 even, 1 on one stone) ==")
    for method in methods:
        cells = []
        for network in networks:
            stat = bootstrap([r["gini"] for r in pick(network, method)])
            report["other"].setdefault("gini", {}).setdefault(method, {})[network] = stat
            cells.append(f"{fmt(stat):>22}")
        print(f"{method:22}" + "".join(cells))

    print("\n== Completeness of Integrated Gradients (relative error of the sum) ==")
    for network in networks:
        errors = []
        for r in pick(network, "integrated_gradients"):
            change = r["log_p_right"] - r["log_p_right_empty"]
            if abs(change) > 1e-6:
                errors.append(abs(r["total"] - change) / abs(change))
        if errors:
            report["other"].setdefault("ig_completeness_median_error", {})[network] = float(
                np.median(errors)
            )
            print(
                f"  {network}: median {np.median(errors):.4f}, 90th {np.quantile(errors, 0.9):.4f}"
            )

    report["positions"] = {kind: len(pick(networks[0], "random", kind)) for kind in KINDS}
    with open(os.path.join(args.out_dir, "summary.json"), "w") as f:
        json.dump(report, f, indent=1)
    print(f"\nwrote {os.path.join(args.out_dir, 'summary.json')}")
    if args.demo_out:
        write_demo_scores(report, networks, methods, args.demo_out)


def write_demo_scores(report: dict, networks, methods, path: str) -> None:
    """The few numbers the demo page shows next to a method's map (demo/attribution_scores)."""
    auroc = report["localisation"]["auroc"]
    by_kind = report["localisation"]["auroc_by_kind"]
    scores = {
        "source": {
            "positions": report["positions"],
            "networks": {n: NETWORKS[n] for n in networks},
            "doc": "docs/current/ATTRIBUTION_EVAL.md",
        },
        "networks": {
            # Keyed by the demo's model names: s2c8 is seed 2, cycle 8.
            network: {
                method: {"auroc": auroc[method][network], "by_kind": by_kind[network][method]}
                for method in methods
            }
            for network in networks
        },
    }
    with open(path, "w") as f:
        json.dump(scores, f, indent=1)
        f.write("\n")
    print(f"wrote {path}")


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run")
    r.add_argument("results_dir")
    r.add_argument("--network", required=True, choices=list(NETWORKS))
    r.add_argument("--per-kind", type=int, default=150)
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--steps", type=int, default=8, help="Removals/additions scored")
    r.add_argument("--ig-steps", type=int, default=64)
    r.add_argument("--eg-samples", type=int, default=200)
    r.add_argument("--shapley-permutations", type=int, default=64)
    r.add_argument("--robust-networks", default="s2c8")
    r.add_argument("--threads", type=int, default=2)
    r.add_argument("--out-dir", default=DEFAULT_OUT)
    s = sub.add_parser("summarise")
    s.add_argument("--out-dir", default=DEFAULT_OUT)
    s.add_argument("--demo-out", default=None, help="Also write the demo page's scores here")
    args = ap.parse_args()
    run(args) if args.command == "run" else summarise(args)


if __name__ == "__main__":
    main()
