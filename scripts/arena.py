# scripts/arena.py
import argparse
import csv
import json
import os
import random
import time

import numpy as np
import torch
from tqdm import tqdm

from game.gomoku import GomokuBoard
from game.openings import sample_openings
from game.player import DirichletAlphaMode, MCTSPlayer, RandomPlayer, TacticalPlayer
from mcts.evaluators import NeuralEvaluator, UniformEvaluator
from mcts.mcts import MCTS
from model.policy_value_net import PolicyValueNet
from utils.seeding import set_global_seed


def load_player(
    ckpt,
    device,
    sims,
    use_schedule=False,
    schedule=None,
    stochastic=False,
    root_eps=0.0,
    tau0=0.0,
    tau1=0.0,
    name="MCTS",
    value_scale=1.0,
):
    """
    Load a player from checkpoint with optional scheduler and stochastic evaluation.

    Args:
        ckpt: Path to checkpoint file
        device: Device to load model on
        sims: Number of MCTS simulations
        use_schedule: Whether to use c_puct scheduler
        schedule: Schedule dict with c0, lambda_, c_min
        stochastic: Whether to enable stochastic evaluation
        root_eps: Dirichlet epsilon at root (ply 0)
        tau0: Temperature at ply 0
        tau1: Temperature at ply 1
        name: Player name
        value_scale: Multiplier on the network's value inside the search (1.0 = unchanged)
    """
    # Build PolicyValueNet, load model_state_dict, eval()
    model = PolicyValueNet(board_size=8).to(device)

    # Load checkpoint with error handling
    try:
        sd = torch.load(ckpt, map_location=device)["model_state_dict"]
    except Exception as e:
        raise RuntimeError(f"Failed to load checkpoint {ckpt}: {e}") from e

    model.load_state_dict(sd)
    model.eval()

    # Construct NeuralEvaluator, then MCTS
    evaluator = NeuralEvaluator(model, device, value_scale=value_scale)
    mcts = MCTS(
        evaluator_fn=evaluator,
        c_puct=1.5,  # base constant; schedule may override per depth
        n_simulations=sims,
        use_rave=False,
        c_puct_schedule=(schedule if use_schedule else {"enabled": False}),
    )

    # Log effective c_puct values for the first 4 depths
    print(f"--- c_puct schedule for {name} ---")
    for d in range(4):
        print(f"depth {d}: {mcts._effective_c_puct(d)}")
    print("--------------------")

    # Wrap with MCTSPlayer (deterministic by default for arena)
    player = MCTSPlayer(
        mcts,
        temperature=0.0,
        add_dirichlet_noise=False,
        dirichlet_alpha_mode=DirichletAlphaMode.AUTO,
        dirichlet_epsilon=0.0,
        name=name,
    )

    # If stochastic=True, store arena-specific parameters on the player object
    if stochastic:
        player.set_arena_params(root_eps, tau0, tau1)

    return player


# Fixed opponents that need no checkpoint. Any trained model can be measured against them, so
# its strength has a reference point outside the chain of models it was trained from.
ANCHORS = ("random", "tactical", "search")


def build_anchor(kind, sims, name=None):
    """A checkpoint-free player.

    random   - uniformly random legal moves
    tactical - wins if it can, blocks an immediate loss, otherwise random
    search   - the same MCTS and budget as a model player, with no network behind it
               (uniform priors, value 0): what search alone achieves
    """
    if kind == "random":
        return RandomPlayer(0)
    if kind == "tactical":
        return TacticalPlayer(name=name or "Tactical")
    if kind == "search":
        mcts = MCTS(
            evaluator_fn=UniformEvaluator(),
            c_puct=1.5,
            n_simulations=sims,
            use_rave=False,
            c_puct_schedule={"enabled": False},
        )
        return MCTSPlayer(mcts, temperature=0.0, add_dirichlet_noise=False, name=name or "Search")
    raise ValueError(f"Unknown anchor {kind!r}; expected one of {ANCHORS}")


def build_player(spec, device, sims, name, **load_kwargs):
    """A player from ``spec``: an anchor name (see ANCHORS) or a checkpoint path."""
    if spec in ANCHORS:
        return build_anchor(spec, sims, name=name)
    return load_player(spec, device, sims, name=name, **load_kwargs)


def candidate_score(winner, candidate_color):
    """1 for a candidate win, 0.5 for a draw, 0 for a loss. ``winner`` is 0, 1 or 2."""
    if winner == 0:
        return 0.5
    return 1.0 if winner == candidate_color else 0.0


def bootstrap_ci(pair_scores, n_boot=10_000, seed=0, level=0.95):
    """Percentile bootstrap interval for the mean pair score, resampling whole pairs.

    The two games of a pair share an opening, so the pair is the independent unit; resampling
    single games would understate the spread. Collapses to zero width when every pair has
    the same score, which is why the conservative interval below is reported alongside it.
    """
    scores = np.asarray(pair_scores, dtype=np.float64)
    if scores.size == 0:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, scores.size, size=(n_boot, scores.size))
    means = scores[idx].mean(axis=1)
    tail = (1.0 - level) / 2.0
    return (float(np.quantile(means, tail)), float(np.quantile(means, 1.0 - tail)))


def play_match(candidate, baseline, openings, stochastic=False):
    """Play every opening twice, once with each colour assignment, and score the candidate.

    Returns a dict with the score (draws count half), the conservative 95% interval over
    pairs, win/loss/draw counts and the per-pair scores. ``openings`` may contain ``None``
    for a game from the empty board.
    """
    pair_scores = []
    wins = losses = draws = 0
    for opening in openings:
        w_a = play_one(candidate, baseline, opening=opening, stochastic=stochastic)
        w_b = play_one(baseline, candidate, opening=opening, stochastic=stochastic)
        for winner, color in ((w_a, 1), (w_b, 2)):
            if winner == 0:
                draws += 1
            elif winner == color:
                wins += 1
            else:
                losses += 1
        pair_scores.append((candidate_score(w_a, 1) + candidate_score(w_b, 2)) / 2.0)

    n_pairs = len(pair_scores)
    score = float(np.mean(pair_scores)) if pair_scores else float("nan")
    lo, hi = wilson_ci(score, max(1, n_pairs))
    return dict(
        score=score,
        score_ci95_lo=float(lo),
        score_ci95_hi=float(hi),
        pairs=n_pairs,
        wins=wins,
        losses=losses,
        draws=draws,
        pair_scores=pair_scores,
    )


def _dedupe_move_lists(move_lists):
    """Return the indices of the first occurrence of each byte-identical move sequence.

    play_one's stochastic eval only randomizes plies 0-1 (root Dirichlet noise + a small
    temperature); every ply after that runs at temperature=0, i.e. deterministic MCTS argmax.
    Since MCTS given a fixed board + fixed weights + fixed simulation count is a deterministic
    function, once two games land on the same ply-0/1 outcome their entire remainder is
    identical, and they are not independent trials for statistical purposes even though they
    came from separate play_one() calls with separately-seeded root noise.
    """
    seen = set()
    reps = []
    for i, moves in enumerate(move_lists):
        key = tuple(moves)
        if key not in seen:
            seen.add(key)
            reps.append(i)
    return reps


def wilson_ci(p, n, z=1.96):
    denom = 1 + (z * z) / n
    center = (p + (z * z) / (2 * n)) / denom
    half = z * np.sqrt((p * (1 - p) / n) + (z * z) / (4 * n * n)) / denom
    # The interval always contains p and lies in [0, 1]; at p = 0 or 1 the exact bound is p
    # itself and floating-point rounding can land a hair on the wrong side of it.
    lo = max(0.0, min(center - half, p))
    hi = min(1.0, max(center + half, p))
    return (lo, hi)


def _normalize_opening(op):
    out = []
    for mv in op:
        if isinstance(mv, (list, tuple)) and len(mv) == 2:
            r, c = int(mv[0]), int(mv[1])
        elif isinstance(mv, dict) and "r" in mv and "c" in mv:
            r, c = int(mv["r"]), int(mv["c"])
        else:
            raise ValueError(f"Bad opening move format: {mv}")
        out.append((r, c))
    return out


def _sync_trees(p_black, p_white, move):
    """Advance each player's search tree past ``move``; players without a tree are skipped."""
    for player in (p_black, p_white):
        mcts = getattr(player, "mcts", None)
        if mcts is not None and hasattr(mcts, "update_with_move"):
            mcts.update_with_move(move)


def play_one(p_black, p_white, opening=None, stochastic=False, *, history=None):
    """
    Play a single game between p_black and p_white with optional opening and stochastic eval.

    Args:
        p_black: Black player (an MCTSPlayer or one of the anchor players)
        p_white: White player (same)
        opening: Optional list of (row, col) moves to apply before starting
        stochastic: If True, apply stochastic evaluation (temperature and root noise)
        history: If a list is passed, every move actually played (opening moves included) is
            appended to it as a ``(row, col)`` tuple, in order. The full game is replayable from
            an empty board using this list alone. Default ``None`` records nothing.

    Returns:
        Winner: 1 (black wins), 2 (white wins), or 0 (draw)
    """
    board = GomokuBoard()

    # Reset players & roots
    for p in (p_black, p_white):
        if hasattr(p, "reset"):
            p.reset()
        if hasattr(p, "mcts") and hasattr(p.mcts, "reset_root"):
            p.mcts.reset_root()

    # Make sure temps are clean at game start
    # (Don't persist stochastic temps across games)
    for p in (p_black, p_white):
        if hasattr(p, "set_temperature"):
            p.set_temperature(0.0)

    # Apply opening (list of (r,c)), alternating players
    if opening:
        opening = _normalize_opening(opening)
        for r, c in opening:
            board.apply_move(r, c)
            if history is not None:
                history.append((r, c))
            _sync_trees(p_black, p_white, (r, c))

    move_no = 0
    while not board.is_terminal():
        p = p_black if board.current_player == 1 else p_white

        # Stochastic eval: small τ in first plies and root-only Dirichlet one time
        root_noise = False
        saved_noise_settings = {}

        if stochastic:
            if move_no == 0:
                if hasattr(p, "set_temperature"):
                    p.set_temperature(getattr(p, "_arena_tau0", 0.0))
                root_noise = True
                # Temporarily enable Dirichlet noise for this one move. MCTSPlayer reads
                # dirichlet_epsilon_root on its own first move and dirichlet_epsilon after,
                # so both are set: setting only the latter left the player's default root
                # epsilon (0.30) in effect instead of the requested one.
                root_eps = getattr(p, "_arena_root_eps", 0.0)
                if root_eps > 0.0 and hasattr(p, "add_dirichlet_noise"):
                    for field in (
                        "add_dirichlet_noise",
                        "dirichlet_epsilon",
                        "dirichlet_epsilon_root",
                    ):
                        saved_noise_settings[field] = getattr(p, field)
                    p.add_dirichlet_noise = True
                    p.dirichlet_epsilon = root_eps
                    p.dirichlet_epsilon_root = root_eps
            elif move_no == 1:
                if hasattr(p, "set_temperature"):
                    p.set_temperature(getattr(p, "_arena_tau1", 0.0))
            else:
                if hasattr(p, "set_temperature"):
                    p.set_temperature(0.0)

        action = p.get_action(
            board,
            return_probs=False,
            root_noise=root_noise,
        )

        # Restore the player's own noise settings after that move
        for field, value in saved_noise_settings.items():
            setattr(p, field, value)

        if not isinstance(action, tuple):
            action = board.index_to_move(action)

        board.apply_move(*action)
        if history is not None:
            history.append((int(action[0]), int(action[1])))

        _sync_trees(p_black, p_white, action)

        move_no += 1

    w = board.get_winner()  # 1=Black, 2=White, None=draw
    return w if w is not None else 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cycle", type=int, default=-1, help="Experiment cycle id for logging")
    ap.add_argument(
        "--baseline",
        required=True,
        help=f"Checkpoint path, or one of the fixed anchors: {', '.join(ANCHORS)}",
    )
    ap.add_argument(
        "--candidate",
        required=True,
        help=f"Checkpoint path, or one of the fixed anchors: {', '.join(ANCHORS)}",
    )
    ap.add_argument(
        "--openings",
        type=int,
        default=100,
        help="Number of distinct openings to play, each once per colour assignment "
        "(so 2x this many games). Openings are generated and sampled from --seed. "
        "0 starts every game from the empty board, where deterministic players only "
        "ever produce one game per colour - use --games and --stochastic_eval then.",
    )
    ap.add_argument(
        "--opening_plies", type=int, default=2, help="Stones placed by each generated opening"
    )
    ap.add_argument(
        "--games",
        type=int,
        default=200,
        help="Number of games when no openings are used (must be even for paired matches)",
    )
    ap.add_argument("--sims", type=int, default=800)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=str, default="checkpoints/arena/arena_result.json")
    ap.add_argument("--csv", type=str, default="checkpoints/arena/arena_log.csv")
    ap.add_argument("--schedule_c0", type=float, default=2.5)
    ap.add_argument("--schedule_lambda", type=float, default=0.30)
    ap.add_argument("--schedule_cmin", type=float, default=1.0)
    ap.add_argument(
        "--baseline_schedule",
        action="store_true",
        help="If set, baseline uses the c_puct schedule. Off by default.",
    )
    ap.add_argument(
        "--candidate_schedule",
        action="store_true",
        help="If set, candidate uses the c_puct schedule. Off by default - both sides get "
        "the same search-time configuration unless you deliberately ask for an asymmetric "
        "test, so a win reflects the trained weights, not one side getting extra "
        "exploration bonus during search that the other didn't.",
    )
    ap.add_argument(
        "--stochastic_eval",
        action="store_true",
        default=False,
        help="Enable stochastic evaluation with Dirichlet noise and temperature",
    )
    ap.add_argument(
        "--eval_root_eps",
        type=float,
        default=0.12,
        help="Dirichlet epsilon at root (ply 0)",
    )
    ap.add_argument("--eval_tau0", type=float, default=0.08, help="Temperature at ply 0")
    ap.add_argument("--eval_tau1", type=float, default=0.05, help="Temperature at ply 1")
    ap.add_argument(
        "--candidate_value_scale",
        type=float,
        default=1.0,
        help="Multiply the candidate network's value by this inside its search. Off (1.0) by "
        "default. With the same checkpoint on both sides, this tests whether trusting the "
        "value head less (below 1) or more (above 1) makes the same network play better.",
    )
    ap.add_argument(
        "--baseline_value_scale", type=float, default=1.0, help="Same, for the baseline"
    )
    ap.add_argument(
        "--opening_set",
        type=str,
        default=None,
        help="Path to JSON/JSONL file with opening positions (used instead of --openings)",
    )
    args = ap.parse_args()

    # Validate that games is even for paired matches
    if args.games % 2 != 0:
        raise ValueError(f"--games must be even (got {args.games})")

    # Determinism: seed all random sources
    set_global_seed(args.seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    schedule = dict(
        enabled=True,
        c0=args.schedule_c0,
        lambda_=args.schedule_lambda,
        c_min=args.schedule_cmin,
    )

    # Load opening set if provided
    openings = None
    if args.opening_set:
        with open(args.opening_set) as f:
            content = f.read()
            # Try JSON first, then JSONL
            try:
                openings = json.loads(content)
            except json.JSONDecodeError:
                openings = [
                    json.loads(line) for line in content.strip().split("\n") if line.strip()
                ]
        print(f"Loaded {len(openings)} openings from {args.opening_set}")

        # Shuffle opening set with local RNG seeded from --seed for reproducibility
        opening_rng = random.Random(args.seed)
        opening_rng.shuffle(openings)
        print(f"Shuffled openings using seed {args.seed}")
    elif args.openings > 0:
        openings = sample_openings(args.openings, seed=args.seed, plies=args.opening_plies)
        print(
            f"Generated {len(openings)} distinct {args.opening_plies}-ply openings "
            f"from seed {args.seed}"
        )
    elif not args.stochastic_eval:
        print(
            "WARNING: no openings and no --stochastic_eval. Deterministic players will play "
            "the same game every time, so this run has at most 2 distinct games."
        )

    # Build four players: both sides get the same c_puct schedule setting by default
    # (both off), so a win reflects the trained weights, not an asymmetric search-time bonus.
    # Either side may be a fixed anchor instead of a checkpoint; anchors ignore these options.
    def make(spec, use_schedule, name, value_scale):
        if spec in ANCHORS:
            return build_player(spec, device, args.sims, name)
        return build_player(
            spec,
            device,
            args.sims,
            name,
            use_schedule=use_schedule,
            schedule=schedule if use_schedule else None,
            stochastic=args.stochastic_eval,
            root_eps=args.eval_root_eps,
            tau0=args.eval_tau0,
            tau1=args.eval_tau1,
            value_scale=value_scale,
        )

    base_black = make(args.baseline, args.baseline_schedule, "Baseline", args.baseline_value_scale)
    base_white = make(args.baseline, args.baseline_schedule, "Baseline", args.baseline_value_scale)
    cand_black = make(
        args.candidate, args.candidate_schedule, "Candidate", args.candidate_value_scale
    )
    cand_white = make(
        args.candidate, args.candidate_schedule, "Candidate", args.candidate_value_scale
    )

    # Track detailed per-color outcomes
    cand_black_wins = 0
    cand_white_wins = 0
    base_black_wins = 0
    base_white_wins = 0
    draws = 0
    t0 = time.time()

    # Determine pairs: either openings or dummy pairs for standard games
    if openings:
        # Each opening is played twice (color-swapped)
        pairs = openings
        desc_prefix = "Opening"
    else:
        # Standard paired games without openings
        pairs = [None] * (args.games // 2)
        desc_prefix = "Pair"

    # Play paired games. Each game's move sequence is recorded (cheap: it's just a list of
    # (row, col) tuples) so trajectory independence can be checked afterward - see
    # _dedupe_move_lists().
    moves_a, winners_a, moves_b, winners_b = [], [], [], []
    for opening in tqdm(pairs, desc=f"Playing {len(pairs)} {desc_prefix.lower()} pairs"):
        # Game A: Candidate as black vs Baseline as white
        hist_a: list = []
        w_a = play_one(
            cand_black,
            base_white,
            opening=opening,
            stochastic=args.stochastic_eval,
            history=hist_a,
        )
        moves_a.append(hist_a)
        winners_a.append(w_a)
        if w_a == 1:
            cand_black_wins += 1
        elif w_a == 2:
            base_white_wins += 1
        else:
            draws += 1

        # Game B: Baseline as black vs Candidate as white (same opening, color-swapped)
        hist_b: list = []
        w_b = play_one(
            base_black,
            cand_white,
            opening=opening,
            stochastic=args.stochastic_eval,
            history=hist_b,
        )
        moves_b.append(hist_b)
        winners_b.append(w_b)
        if w_b == 1:
            base_black_wins += 1
        elif w_b == 2:
            cand_white_wins += 1
        else:
            draws += 1

    # Trajectory independence check: collapse to one representative per byte-identical move
    # sequence within each color role, then recompute win/loss/draw and Wilson CI over just
    # those representatives. Repeated games sharing a ply-0/1 outcome are the same trial played
    # back, not independent evidence, so this is the honest effective sample size.
    reps_a = _dedupe_move_lists(moves_a)
    reps_b = _dedupe_move_lists(moves_b)
    u_cand_wins = sum(1 for i in reps_a if winners_a[i] == 1) + sum(
        1 for i in reps_b if winners_b[i] == 2
    )
    u_base_wins = sum(1 for i in reps_a if winners_a[i] == 2) + sum(
        1 for i in reps_b if winners_b[i] == 1
    )
    u_draws = sum(1 for i in reps_a if winners_a[i] == 0) + sum(
        1 for i in reps_b if winners_b[i] == 0
    )
    u_decisive = u_cand_wins + u_base_wins
    u_wr = u_cand_wins / max(1, u_decisive)
    u_lo, u_hi = wilson_ci(u_wr, max(1, u_decisive))

    # Score with draws counted as half a point, and its uncertainty taken over pairs: the two
    # games of a pair share an opening, so the pair - not the game - is the independent unit.
    pair_scores = [
        (candidate_score(w_a, 1) + candidate_score(w_b, 2)) / 2.0
        for w_a, w_b in zip(winners_a, winners_b, strict=True)
    ]
    n_pairs = len(pair_scores)
    score = float(np.mean(pair_scores)) if pair_scores else float("nan")
    boot_lo, boot_hi = bootstrap_ci(pair_scores, seed=args.seed)
    # Conservative interval: a pair score lies in [0, 1], so its variance is at most that of
    # a coin with the same mean. Unlike the bootstrap it stays honest at 0% and 100%.
    cons_lo, cons_hi = wilson_ci(score, max(1, n_pairs))
    if cons_lo > 0.5:
        verdict = "candidate stronger"
    elif cons_hi < 0.5:
        verdict = "baseline stronger"
    else:
        verdict = "not separated"

    game_records = []
    for i, opening in enumerate(pairs):
        opening_moves = [list(m) for m in _normalize_opening(opening)] if opening else []
        for color, moves, winner in ((1, moves_a[i], winners_a[i]), (2, moves_b[i], winners_b[i])):
            game_records.append(
                dict(
                    pair=i,
                    opening=opening_moves,
                    candidate_color=color,
                    winner=int(winner),
                    moves=[list(m) for m in moves],
                )
            )

    # Aggregate from candidate perspective
    wins = cand_black_wins + cand_white_wins
    losses = base_black_wins + base_white_wins
    total_games = wins + losses + draws

    # Compute decisive games and winrate
    n_decisive = wins + losses
    wr = wins / max(1, n_decisive)
    lo, hi = wilson_ci(wr, max(1, n_decisive))

    # Build comprehensive output with all required fields
    out = dict(
        # Game statistics
        games=total_games,
        decisive=n_decisive,
        wins=wins,
        losses=losses,
        draws=draws,
        winrate_decisive=wr,
        wilson95_lo=lo,
        wilson95_hi=hi,
        # Headline result: draws count half, uncertainty over pairs
        score=score,
        pairs=n_pairs,
        score_ci95_lo=cons_lo,
        score_ci95_hi=cons_hi,
        score_bootstrap95_lo=boot_lo,
        score_bootstrap95_hi=boot_hi,
        verdict=verdict,
        # Per-color breakdown
        cand_black_wins=cand_black_wins,
        cand_white_wins=cand_white_wins,
        base_black_wins=base_black_wins,
        base_white_wins=base_white_wins,
        # MCTS configuration
        sims=args.sims,
        schedule=schedule,
        seed=args.seed,
        # Model paths
        baseline=args.baseline,
        candidate=args.candidate,
        # Schedule flags
        baseline_schedule=args.baseline_schedule,
        candidate_schedule=args.candidate_schedule,
        baseline_value_scale=args.baseline_value_scale,
        candidate_value_scale=args.candidate_value_scale,
        # Stochastic evaluation settings
        stochastic_eval=args.stochastic_eval,
        eval_root_eps=args.eval_root_eps if args.stochastic_eval else None,
        eval_tau0=args.eval_tau0 if args.stochastic_eval else None,
        eval_tau1=args.eval_tau1 if args.stochastic_eval else None,
        # Opening set info
        opening_set=args.opening_set,
        opening_count=len(openings) if openings else None,
        # Timing
        elapsed_sec=time.time() - t0,
        # Trajectory independence check (not part of the stable CSV schema - see
        # _dedupe_move_lists() docstring for why this matters)
        unique_trajectories_cand_black=len(reps_a),
        unique_trajectories_cand_white=len(reps_b),
        unique_decisive=u_decisive,
        unique_wins=u_cand_wins,
        unique_losses=u_base_wins,
        unique_draws=u_draws,
        unique_winrate_decisive=u_wr,
        unique_wilson95_lo=u_lo,
        unique_wilson95_hi=u_hi,
        # Every game, replayable from its move list (not part of the CSV either)
        opening_plies=args.opening_plies if (openings and not args.opening_set) else None,
        game_records=game_records,
    )

    # Save JSON result
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)

    # Log results to CSV with fixed fieldnames
    log_path = args.csv
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    write_header = not os.path.exists(log_path)

    # Fixed fieldnames that match all output dict keys
    # This ensures future runs won't fail due to missing fields
    fieldnames = [
        "cycle",
        "games",
        "decisive",
        "wins",
        "losses",
        "draws",
        "winrate_decisive",
        "wilson95_lo",
        "wilson95_hi",
        "cand_black_wins",
        "cand_white_wins",
        "base_black_wins",
        "base_white_wins",
        "sims",
        "schedule",
        "seed",
        "baseline",
        "candidate",
        "baseline_schedule",
        "candidate_schedule",
        "stochastic_eval",
        "eval_root_eps",
        "eval_tau0",
        "eval_tau1",
        "opening_set",
        "opening_count",
        "elapsed_sec",
    ]

    with open(log_path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        if write_header:
            w.writeheader()
        row = {**out, "cycle": getattr(args, "cycle", -1)}
        w.writerow(row)

    # ========================================================================
    # ACCEPTANCE CHECKS & SUMMARY
    # ========================================================================

    print("\n" + "=" * 80)
    print("ARENA EVALUATION SUMMARY")
    print("=" * 80)

    # Assertion: games must be even (paired requirement)
    assert total_games % 2 == 0, f"Games must be even for paired evaluation (got {total_games})"
    print(f"✓ Paired games requirement satisfied: {total_games} total games ({len(pairs)} pairs)")

    print("\n" + "-" * 80)
    print("GAME RESULTS")
    print("-" * 80)
    print(f"  Total games:     {total_games}")
    print(f"  Decisive games:  {n_decisive}")
    print(f"  Draws:           {draws}")
    print(f"  Candidate wins:  {wins}")
    print(f"  Baseline wins:   {losses}")
    print(f"  Winrate (decisive): {wr:.4f} ({wr * 100:.2f}%)")
    print(f"  Wilson 95% CI:   [{lo:.4f}, {hi:.4f}]  (decisive games only, games as trials)")

    print("\n" + "-" * 80)
    print("SCORE (draws count half; this is the number to cite)")
    print("-" * 80)
    print(f"  Candidate score:        {score:.4f} over {n_pairs} colour-reversed pairs")
    print(f"  95% interval (pairs):   [{cons_lo:.4f}, {cons_hi:.4f}]  conservative")
    print(f"  95% bootstrap (pairs):  [{boot_lo:.4f}, {boot_hi:.4f}]")
    print(f"  Verdict:                {verdict}")

    print("\n" + "-" * 80)
    print("TRAJECTORY INDEPENDENCE CHECK")
    print("-" * 80)
    n_unique = len(reps_a) + len(reps_b)
    print(
        f"  {n_unique}/{total_games} games are genuinely distinct move sequences"
        f" ({len(reps_a)}/{len(pairs)} as cand-black, {len(reps_b)}/{len(pairs)} as cand-white)."
    )
    if args.stochastic_eval and n_unique < total_games:
        print(
            "  Stochastic eval only randomizes plies 0-1; MCTS is deterministic after, so games"
            " sharing that early outcome are byte-identical thereafter and are NOT independent"
            " trials for CI purposes, even though each came from its own play_one() call."
        )
    print(f"  Effective decisive trials: {u_decisive} (vs. {n_decisive} nominal)")
    print(f"  Winrate over unique trajectories: {u_wr:.4f} ({u_wr * 100:.2f}%)")
    print(f"  Effective Wilson 95% CI:          [{u_lo:.4f}, {u_hi:.4f}]")
    print("  (Compare against the nominal CI above - a much wider effective CI means the")
    print("   nominal one is overstating precision; use the effective one when citing this.)")

    print("\n" + "-" * 80)
    print("PER-COLOR BREAKDOWN")
    print("-" * 80)
    print(f"  Candidate as Black: {cand_black_wins} wins")
    print(f"  Candidate as White: {cand_white_wins} wins")
    print(f"  Baseline as Black:  {base_black_wins} wins")
    print(f"  Baseline as White:  {base_white_wins} wins")

    # Color balance check
    cand_total = cand_black_wins + cand_white_wins
    base_total = base_black_wins + base_white_wins
    print(f"\n  Total: Candidate {cand_total} | Baseline {base_total} | Draws {draws}")

    # Per-color winrates for candidate
    games_per_color = len(pairs)
    if games_per_color > 0:
        cand_black_wr = cand_black_wins / games_per_color
        cand_white_wr = cand_white_wins / games_per_color
        print(f"  Candidate Black WR: {cand_black_wr:.4f} ({cand_black_wr * 100:.2f}%)")
        print(f"  Candidate White WR: {cand_white_wr:.4f} ({cand_white_wr * 100:.2f}%)")

    print("\n" + "-" * 80)
    print("CONFIGURATION")
    print("-" * 80)
    print(f"  Baseline:        {args.baseline}")
    print(f"  Candidate:       {args.candidate}")
    print(f"  Simulations:     {args.sims}")
    print(f"  Seed:            {args.seed}")
    print(
        f"  Schedule (c0, λ, cmin): ({args.schedule_c0}, {args.schedule_lambda}, "
        f"{args.schedule_cmin})"
    )
    print(f"  Baseline uses schedule: {args.baseline_schedule}")
    print(f"  Candidate uses schedule: {args.candidate_schedule}")

    if args.stochastic_eval:
        print("\n  Stochastic Evaluation: ENABLED")
        print(f"    Root epsilon (ply 0): {args.eval_root_eps}")
        print(f"    Temperature (ply 0):  {args.eval_tau0}")
        print(f"    Temperature (ply 1):  {args.eval_tau1}")
    else:
        print("\n  Stochastic Evaluation: DISABLED (deterministic)")

    if args.opening_set:
        print(f"\n  Opening set:     {args.opening_set}")
        print(f"  Openings loaded: {len(openings) if openings is not None else 0}")
    elif openings:
        print(f"\n  Openings:        {len(openings)} generated, {args.opening_plies} plies each")
    else:
        print("\n  Opening set:     None (playing from empty board)")

    print("\n" + "-" * 80)
    print("OUTPUT")
    print("-" * 80)
    print(f"  JSON result: {args.out}")
    print(f"  CSV log:     {args.csv}")
    print(f"  Elapsed:     {out['elapsed_sec']:.2f} seconds")

    print("\n" + "=" * 80)
    print("ARENA EVALUATION COMPLETE")
    print("=" * 80)

    # Print JSON summary to stdout (per-game records are in the file, not echoed here)
    print("\nJSON Summary:")
    print(json.dumps({k: v for k, v in out.items() if k != "game_records"}, indent=2))


if __name__ == "__main__":
    main()
