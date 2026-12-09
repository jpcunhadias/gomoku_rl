import json
import logging
import multiprocessing
import os
import random
import sys
import time
from collections import deque
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch
from tqdm import tqdm, trange

from game import encoder
from game.gomoku import GomokuBoard
from game.player import DirichletAlphaMode, MCTSPlayer
from mcts.evaluators import NeuralEvaluator
from mcts.mcts import MCTS
from model.policy_value_net import PolicyValueNet
from train.augmentation import augment_data
from train.canonicalize import canonicalize_state, minhash_symmetries
from train.distributions import entropy_over_legal, kl_over_legal
from train.diversity_manager import DiversityManager
from train.replay_buffer import ReplayBuffer
from train.sample_logger import SampleLogger
from train.schema import SampleV2
from utils.paths import cycle_paths, save_config, save_json, save_meta

# Configure logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")


class SelfPlayRunner:
    """Orchestrates self-play games between two agents."""

    def __init__(
        self,
        player1,
        player2,
        buffer: ReplayBuffer,
        augment_fn: Callable[
            [list[tuple[torch.Tensor, torch.Tensor, float]]],
            list[tuple[torch.Tensor, torch.Tensor, float]],
        ]
        | None = None,
        verbose: bool = False,
        diversity_manager: DiversityManager | None = None,
        config: SimpleNamespace | None = None,
        logger_path: str | None = None,
        first_game_index: int = 0,
    ) -> None:
        self.player1 = player1
        self.player2 = player2
        self.buffer = buffer
        self.augment_fn = augment_fn
        self.verbose = verbose
        self.logger = SampleLogger(logger_path or "checkpoints/selfplay/selfplay_v2.jsonl")
        self.div_manager = diversity_manager
        self.config = config
        self.recent_open5_keys = deque(maxlen=200)
        # Every stored sample is tagged with the game it came from, as (cycle, game index),
        # so training can hold out whole games.
        self.cycle = int(getattr(config, "cycle", 0)) if config is not None else 0
        self.next_game_index = first_game_index

        # Counters for opening variety strategies
        self.games_played_in_batch = 0
        self.opening_restarts = 0
        self.uniform_root_used = 0
        self.opening_guard_disabled = False

        if self.config is not None:
            self.tau_cutoff_plies = getattr(config, "tau_cutoff_plies", 12)
            self.phase_cutoffs = getattr(config, "phase_cutoffs", {"early": 12, "mid": 28})
            self.sim_budget = getattr(config, "sim_budget", {"early": 300, "mid": 200, "late": 120})

    def play_game(self) -> int:
        """Play a single self-play game and store the resulting data."""
        self.games_played_in_batch += 1

        # Determine if this game should use uniform root initially
        sp_uniform_root_p = getattr(self.config, "sp_uniform_root_p", 0.1)
        is_uniform_root_game_initial = random.random() < sp_uniform_root_p
        if is_uniform_root_game_initial:
            self.uniform_root_used += 1

        force_uniform_root = is_uniform_root_game_initial
        opening_memory_hit = 0

        # The restartable game loop
        while True:
            board = GomokuBoard()
            game_data = []
            recs_this_game = []
            move_number = 0
            early_entropies = []
            open5_key = None
            tau_cutoff = self.tau_cutoff_plies

            if hasattr(self.player1, "reset"):
                self.player1.reset()
            if hasattr(self.player2, "reset"):
                self.player2.reset()

            if hasattr(self.player1.mcts, "reset_root"):
                self.player1.mcts.reset_root()
            if hasattr(self.player2.mcts, "reset_root"):
                self.player2.mcts.reset_root()

            # The move loop
            while not board.is_terminal():
                current_player = self.player1 if move_number % 2 == 0 else self.player2

                state_tensor = encoder.board_to_tensor(board, board.current_player)

                # Set τ schedule by move
                if hasattr(current_player, "set_temperature"):
                    current_player.set_temperature(self._tau_for_move(move_number))

                budget = self._sims_for_move(move_number)
                if hasattr(current_player.mcts, "set_simulation_budget"):
                    current_player.mcts.set_simulation_budget(budget)
                else:
                    current_player.mcts.n_simulations = budget

                if move_number < self.tau_cutoff_plies:
                    logging.info(
                        f"[τ dbg] ply={move_number} "
                        f"τ={getattr(current_player, 'temperature', None)}"
                    )

                # Root noise on every move, as in AlphaZero. Whether any is actually added is
                # still up to the player's add_dirichlet_noise flag.
                root_noise = True
                # MCTSPlayer picks its epsilon from its *own* move counter, so each player's
                # first move (plies 0 and 1) uses dirichlet_epsilon_root. Remember which one
                # applies here so the per-move log records the value actually used.
                first_move_of_player = getattr(current_player, "move_number", 0) == 0

                if move_number == 0 and force_uniform_root:
                    original_temp = current_player.temperature
                    original_eps_root = current_player.dirichlet_epsilon_root

                    current_player.set_temperature(1.5)
                    current_player.dirichlet_epsilon_root = 0.8

                    action, visit_probs = current_player.get_action(
                        board, return_probs=True, root_noise=root_noise
                    )

                    current_player.set_temperature(original_temp)
                    current_player.dirichlet_epsilon_root = original_eps_root
                else:
                    action, visit_probs = current_player.get_action(
                        board, return_probs=True, root_noise=root_noise
                    )

                board_size = board.board_size
                pi_arr = np.zeros((board_size, board_size), dtype=np.float32)
                for move, prob in self._policy_target(current_player, visit_probs).items():
                    r, c = move if isinstance(move, tuple) else board.index_to_move(move)
                    pi_arr[r, c] = prob
                pi = torch.from_numpy(pi_arr)

                legal_mask = torch.zeros(board_size, board_size, dtype=torch.bool)
                for r, c in board.get_legal_moves():
                    legal_mask[r, c] = True

                with torch.no_grad():
                    logits, _ = current_player.mcts.evaluator_fn.model(
                        state_tensor.unsqueeze(0).to(current_player.mcts.evaluator_fn.device)
                    )
                    net_pi = (
                        torch.softmax(logits.view(-1), dim=0).view(board_size, board_size).cpu()
                    )

                h_mcts = entropy_over_legal(pi, legal_mask)
                h_net = entropy_over_legal(net_pi, legal_mask)
                kl_nm = kl_over_legal(net_pi, pi, legal_mask)

                state_canon = canonicalize_state(state_tensor)
                canon_hash = minhash_symmetries(state_canon)

                alpha_eff = None
                eps_eff = 0.0
                if getattr(current_player, "add_dirichlet_noise", False) and root_noise:
                    alpha_eff = current_player.get_dirichlet_alpha(board)
                    # Log the actual epsilon used (root epsilon at move 0, else regular)
                    eps_eff = (
                        current_player.dirichlet_epsilon_root
                        if first_move_of_player
                        else current_player.dirichlet_epsilon
                    )

                root_cs = getattr(current_player.mcts, "last_depth_cs", [])
                rec = SampleV2(
                    state=state_tensor,
                    pi_mcts=pi,
                    v_scalar=0.0,
                    legal_mask=legal_mask,
                    move_number=move_number,
                    sims=getattr(current_player.mcts, "n_simulations", -1),
                    tau=getattr(current_player, "temperature", 1.0),
                    c_puct=float(root_cs[0])
                    if root_cs
                    else getattr(current_player.mcts, "c_puct", 1.5),
                    dirichlet_alpha=alpha_eff if alpha_eff is not None else 0.0,
                    dirichlet_eps=eps_eff,
                    entropy_pi_mcts=h_mcts,
                    entropy_pi_net=h_net,
                    kl_net_mcts=kl_nm,
                    symmetry_id=0,
                    canon_hash=canon_hash,
                )
                recs_this_game.append(rec)

                player_sign = 1 if move_number % 2 == 0 else -1
                game_data.append((state_tensor, pi, player_sign))

                if not isinstance(action, tuple):
                    action = board.index_to_move(action)
                board.apply_move(*action)

                self.player1.mcts.update_with_move(action)
                self.player2.mcts.update_with_move(action)

                if move_number < tau_cutoff:
                    early_entropies.append(float(h_mcts))

                if move_number < tau_cutoff:
                    topk = torch.topk(pi.view(-1), k=min(5, pi.numel())).values.sum().item()
                    stats = current_player.mcts.root_visit_stats() or {}
                    sched = getattr(current_player.mcts, "last_depth_cs", [])
                    root_c = (
                        f"{sched[0]:.2f}"
                        if sched and len(sched) > 0
                        else f"{current_player.mcts.c_puct:.2f}"
                    )
                    msg = (
                        f"[dbg] ply={move_number} "
                        f"τ={getattr(current_player, 'temperature', None)} "
                        f"c_root={root_c} "
                        f"Hmcts={float(h_mcts):.3f} "
                        f"top5_mass={topk:.3f}"
                    )
                    if stats:
                        msg += (
                            f" | visits n={stats.get('n_children', 0)} "
                            f"min={stats.get('min', 0)} max={stats.get('max', 0)} "
                            f"mean={stats.get('mean', 0):.1f}"
                        )
                    if sched:
                        vals = [f"{c:.2f}" for c in sched[:3]]
                        print(
                            f"[c_puct sched] ply={move_number} "
                            + " ".join(f"c@d{i}={val}" for i, val in enumerate(vals))
                        )
                    print(msg)

                if move_number == 4:
                    state_after5 = encoder.board_to_tensor(board, board.current_player)
                    state_canon5 = canonicalize_state(state_after5)
                    open5_key = minhash_symmetries(state_canon5)
                    is_repeat = open5_key in self.recent_open5_keys

                    sp_block_opening_repeats = getattr(
                        self.config, "sp_block_opening_repeats", True
                    )
                    if (
                        sp_block_opening_repeats
                        and not self.opening_guard_disabled
                        and is_repeat
                        and not force_uniform_root
                    ):
                        self.opening_restarts += 1
                        opening_memory_hit = 1
                        if (
                            self.games_played_in_batch > 10
                            and (self.opening_restarts / self.games_played_in_batch) > 0.2
                        ):
                            self.opening_guard_disabled = True
                        force_uniform_root = True
                        break

                if self.verbose:
                    board.render()
                move_number += 1

            if force_uniform_root and opening_memory_hit == 1:
                opening_memory_hit = 0
                continue

            winner = board.get_winner()
            winner = -1 if winner == 2 else (0 if winner is None else 1)

            if open5_key is not None:
                self.recent_open5_keys.append(open5_key)

            summary = {
                "type": "game_summary",
                "early_entropy_mcts_median": (
                    float(np.median(early_entropies)) if early_entropies else None
                ),
                "open5_key": open5_key,
                "moves": move_number,
            }
            self.logger.write(summary)

            final_data = []
            for (state_tensor, pi_tensor, player_sign), rec in zip(
                game_data, recs_this_game, strict=True
            ):
                z = 0.0 if winner == 0 else (1.0 if winner == player_sign else -1.0)
                final_data.append((state_tensor, pi_tensor, z))
                rec.v_scalar = z

            samples = final_data
            metas = [
                (i, int(rec.move_number), float(rec.v_scalar))
                for i, rec in enumerate(recs_this_game)
            ]

            if self.div_manager is not None:
                accepted, accepted_metas = self.div_manager.admit_batch(samples, metas)
                accepted_ids = {i for (i, _move_no, _z) in accepted_metas}
            else:
                accepted = samples
                accepted_ids = set(range(len(recs_this_game)))

            for i, rec in enumerate(recs_this_game):
                rec.admitted = 1 if i in accepted_ids else 0
                if i == 0:
                    rec.uniform_root_applied = 1 if is_uniform_root_game_initial else 0
                    rec.opening_memory_hit = opening_memory_hit
                rec.open5_key = open5_key
                self.logger.write(rec.__dict__)

            if self.augment_fn:
                accepted = self.augment_fn(accepted)

            self.buffer.add(accepted, game_id=(self.cycle, self.next_game_index))
            self.next_game_index += 1
            return len(accepted)

    @staticmethod
    def _policy_target(player, sampling_probs: dict) -> dict:
        """Training target for the policy head: the root visit distribution, untempered.

        ``sampling_probs`` is what the move was drawn from, i.e. visit counts raised to
        1/tau. Storing that as the target made it a function of the sampling temperature,
        and exactly one-hot wherever tau was 0. The target should be the search's own
        visit distribution; temperature only decides how the move is picked from it.
        """
        counts = getattr(player.mcts, "last_root_visit_counts", None) or {}
        total = sum(counts.values())
        if total <= 0:
            return sampling_probs
        return {move: n / total for move, n in counts.items()}

    def _phase_for_move(self, move_number: int) -> str:
        # Use config.phase_cutoffs if available; fall back to simple bands
        pc = getattr(self, "phase_cutoffs", {"early": 12, "mid": 28})
        if move_number < pc["early"]:
            return "early"
        elif move_number < pc["mid"]:
            return "mid"
        return "late"

    def _tau_for_move(self, move_number: int) -> float:
        """Return temperature for the given move number.

        Uses per-ply temperatures from tau_early_plies if available,
        otherwise falls back to tau_early for moves < tau_cutoff_plies.
        """
        cutoff = self.tau_cutoff_plies

        # Check for per-ply temperature mapping
        tau_early_plies = getattr(self.config, "tau_early_plies", None) if self.config else None

        if tau_early_plies:
            # Handle both int and str keys (JSON serialization converts int keys to str)
            if move_number in tau_early_plies:
                return float(tau_early_plies[move_number])
            elif str(move_number) in tau_early_plies:
                return float(tau_early_plies[str(move_number)])

        # Fallback to original behavior
        if move_number < cutoff:
            tau_early = getattr(self.config, "tau_early", 0.5) if self.config else 0.5
            return tau_early

        return 0.0

    def _sims_for_move(self, move_number: int) -> int:
        budget = getattr(self, "sim_budget", {"early": 300, "mid": 200, "late": 120})
        return int(budget[self._phase_for_move(move_number)])


def initialize_model(device: str, checkpoint_path: str | None = None) -> PolicyValueNet:
    model = PolicyValueNet(board_size=8).to(device)
    model._init_weights()
    if checkpoint_path and os.path.exists(checkpoint_path):
        logging.info(f"Loading model from checkpoint: {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])
    else:
        logging.info(
            "No checkpoint found or checkpoint loading skipped. Initialized new PolicyValueNet."
        )
    return model


def create_players(
    evaluator: NeuralEvaluator,
    n_simulations: int,
    config: SimpleNamespace,
) -> tuple[MCTSPlayer, MCTSPlayer]:
    """Create two MCTS players using parameters from config."""
    player_kwargs = {
        "temperature": config.temperature,
        "add_dirichlet_noise": config.add_dirichlet_noise,
        "dirichlet_alpha_mode": (
            DirichletAlphaMode.AUTO
            if getattr(config, "dirichlet_alpha_mode", "auto") == "auto"
            else DirichletAlphaMode.FIXED
        ),
        "dirichlet_alpha_fixed": getattr(config, "dirichlet_alpha_fixed", 0.15),
        "dirichlet_epsilon": getattr(config, "dirichlet_epsilon", 0.25),
        "dirichlet_epsilon_root": getattr(config, "dirichlet_epsilon_root", 0.30),
        "dirichlet_alpha_min": getattr(config, "dirichlet_alpha_min", 0.02),
        "dirichlet_alpha_max": getattr(config, "dirichlet_alpha_max", 0.50),
        "dirichlet_concentration": getattr(config, "dirichlet_concentration", 10.0),
    }

    mcts_kwargs = {
        "evaluator_fn": evaluator,
        "c_puct": config.c_puct,
        "n_simulations": n_simulations,
        "use_rave": config.use_rave,
        "c_puct_schedule": {"enabled": False},
    }

    player1 = MCTSPlayer(MCTS(**mcts_kwargs), **player_kwargs)
    player2 = MCTSPlayer(MCTS(**mcts_kwargs), **player_kwargs)

    return player1, player2


def build_diversity_manager(config: Any) -> DiversityManager | None:
    """Admission control for self-play samples. Off unless the config asks for it.

    The default targets give every draw bucket a quota of zero, so with the manager on,
    drawn games contribute nothing and the value head never sees z = 0. With it off every
    position of every game is stored, which is the reference behaviour.
    """
    if not getattr(config, "use_diversity_manager", False):
        return None
    return DiversityManager(DiversityManager.default_targets(window_size=config.replay_buffer_size))


def insertion_augment_fn(config: Any):
    """Augmentation applied once when a game is stored. Off unless the config asks for it.

    Positions are stored as played, and the trainer applies a fresh random board symmetry
    every time it draws one. Transforming at storage fixed each position in a single
    orientation for the whole of training.
    """
    return augment_data if getattr(config, "augment_at_insertion", False) else None


def next_game_index(buffer: ReplayBuffer, cycle: int) -> int:
    """First unused game index for ``cycle``, so re-running self-play into an existing
    buffer continues the numbering instead of reusing ids."""
    used = [
        gid[1]
        for gid in buffer.get_game_ids()
        if isinstance(gid, tuple) and len(gid) == 2 and gid[0] == cycle
    ]
    return max(used) + 1 if used else 0


# ---------------------------------------------------------------------------
# Parallel self-play
#
# Games are independent of one another, so they can be played by several processes at once.
# The games are cut into chunks; each chunk gets its own random seed, derived from the
# config seed, the cycle and the chunk's position, and is played start to finish by one
# worker. Which worker plays which chunk does not matter, so the result depends on the seed
# and the chunk size but NOT on how many workers there are: 2 workers and 12 workers produce
# the same buffer, only sooner. It is a different set of games from a single-process run
# with the same seed, which draws all its randomness from one stream.
#
# One thread per worker on purpose. With one position per network call, extra threads inside
# a process buy very little, so a core is better spent on another game.
# ---------------------------------------------------------------------------
_WORKER: dict[str, Any] = {}


def _selfplay_worker_init(config_dict: dict, state_dict: dict) -> None:
    """Runs once in each worker process: build the model and keep it for every chunk.

    The weights come from the parent, not from a file or a fresh initialisation, so every
    worker searches with exactly the same network - including on a cold start, where each
    process would otherwise draw its own random one.
    """
    torch.set_num_threads(1)
    logging.disable(logging.CRITICAL)  # the per-move debug lines of every worker at once
    sys.stdout = open(os.devnull, "w")  # play_game prints per-move debug lines as well
    config = SimpleNamespace(**config_dict)
    model = PolicyValueNet(board_size=8)
    model.load_state_dict(state_dict)
    _WORKER["config"] = config
    _WORKER["evaluator"] = NeuralEvaluator(model, "cpu")


def _selfplay_chunk(task: tuple) -> tuple:
    """Play one chunk of games and hand back its samples, game ids and counters."""
    chunk_index, first_game_index, n_games, seed, shard_path = task
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)

    config = _WORKER["config"]
    player1, player2 = create_players(
        _WORKER["evaluator"], n_simulations=config.self_play_num_simulations, config=config
    )
    buffer = ReplayBuffer(max_size=10**9)
    runner = SelfPlayRunner(
        player1=player1,
        player2=player2,
        buffer=buffer,
        augment_fn=insertion_augment_fn(config),
        verbose=False,
        diversity_manager=None,
        config=config,
        logger_path=shard_path,
        first_game_index=first_game_index,
    )
    for _ in range(n_games):
        runner.play_game()
    counters = dict(
        uniform_root_used=runner.uniform_root_used,
        opening_restarts=runner.opening_restarts,
        opening_guard_disabled=int(runner.opening_guard_disabled),
    )
    return chunk_index, buffer.buffer, buffer.get_game_ids(), counters


def plan_chunks(n_games: int, chunk_games: int, first_game_index: int, seed: int, cycle: int):
    """(first game index, number of games, seed) for each chunk, in order.

    The seed of a chunk depends on where its games sit in the cycle, so playing more games
    into an existing buffer later continues with fresh seeds instead of repeating the first.
    """
    chunk_games = max(1, int(chunk_games))
    starts = range(first_game_index, first_game_index + n_games, chunk_games)
    plan = []
    for start in starts:
        size = min(chunk_games, first_game_index + n_games - start)
        chunk_seed = int(
            np.random.SeedSequence([int(seed), int(cycle), start]).generate_state(1)[0]
        )
        plan.append((start, size, chunk_seed))
    return plan


def play_games_in_parallel(
    config: Any,
    state_dict: dict,
    buffer: ReplayBuffer,
    n_games: int,
    first_game_index: int,
    log_path: str,
    workers: int,
) -> dict:
    """Play ``n_games`` across ``workers`` processes and add them to ``buffer`` in game order.

    ``state_dict`` is the network every worker plays with.

    Per-move records are written by each chunk to its own file and appended to ``log_path``
    in game order at the end. Returns the opening-variety counters summed over chunks.
    """
    if getattr(config, "use_diversity_manager", False):
        raise ValueError(
            "use_diversity_manager cannot be combined with self_play_workers > 1: its quotas "
            "are filled in the order games arrive, which separate workers do not share."
        )
    cycle = int(getattr(config, "cycle", 0))
    plan = plan_chunks(
        n_games,
        getattr(config, "self_play_chunk_games", 10),
        first_game_index,
        getattr(config, "seed", 0),
        cycle,
    )
    tasks = [
        (index, start, size, seed, f"{log_path}.chunk{index:05d}")
        for index, (start, size, seed) in enumerate(plan)
    ]

    # Spawned children read these when they import torch, before any pool code runs.
    thread_env = {"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    saved_env = {key: os.environ.get(key) for key in thread_env}
    os.environ.update(thread_env)
    results: dict[int, tuple] = {}
    try:
        context = multiprocessing.get_context("spawn")
        with context.Pool(
            processes=min(workers, len(tasks)),
            initializer=_selfplay_worker_init,
            initargs=(vars(config), {k: v.detach().cpu() for k, v in state_dict.items()}),
        ) as pool:
            progress = tqdm(total=n_games, desc=f"Self-play games ({workers} workers)")
            for chunk_index, samples, game_ids, counters in pool.imap_unordered(
                _selfplay_chunk, tasks
            ):
                results[chunk_index] = (samples, game_ids, counters)
                progress.update(tasks[chunk_index][2])
            progress.close()
    finally:
        for key, value in saved_env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value

    totals = dict(uniform_root_used=0, opening_restarts=0, opening_guard_disabled=0)
    with open(log_path, "a") as log:
        for index in range(len(tasks)):
            samples, game_ids, counters = results[index]
            buffer.add(samples, game_ids=game_ids)
            for key in totals:
                totals[key] += counters[key]
            shard = tasks[index][4]
            if os.path.exists(shard):
                with open(shard) as f:
                    log.write(f.read())
                os.remove(shard)
    return totals


def run_selfplay_pipeline(
    config: Any, load_checkpoint: bool = False
) -> tuple[PolicyValueNet, ReplayBuffer]:
    """Run a full self-play pipeline."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    logging.info(f"Using device: {device}")

    cycle = int(getattr(config, "cycle", 1))
    paths = cycle_paths(cycle)
    prev_paths = cycle_paths(cycle - 1)

    # Ensure c_puct_schedule is disabled in saved config (self-play never uses it)
    config.c_puct_schedule = {"enabled": False}

    save_config(config, paths["config"])
    t0 = time.time()

    ckpt = None
    if os.path.exists(paths["model_last"]):
        ckpt = str(paths["model_last"])
    elif os.path.exists(prev_paths["model_last"]):
        ckpt = str(prev_paths["model_last"])
    elif os.path.exists(prev_paths["model_best"]):
        ckpt = str(prev_paths["model_best"])

    model = initialize_model(device, ckpt)

    evaluator = NeuralEvaluator(model, device)
    player1, player2 = create_players(
        evaluator, n_simulations=config.self_play_num_simulations, config=config
    )

    buf_path = str(paths["buffer"])
    if os.path.exists(buf_path):
        logging.info(f"Loading existing replay buffer from {buf_path}")
        buffer = ReplayBuffer.load(buf_path)
    else:
        logging.info("No existing buffer found. Checking for previous cycle buffer.")
        prev_buf_path = str(prev_paths["buffer"])
        if os.path.exists(prev_buf_path):
            logging.info(f"Seeding new buffer from previous cycle buffer: {prev_buf_path}")
            prev = ReplayBuffer.load(prev_buf_path)

            # Seed with 25% of the buffer capacity from the tail of the previous buffer
            seed_fraction = 0.25
            seed_count = int(config.replay_buffer_size * seed_fraction)
            tail_n = min(seed_count, len(prev))

            buffer = ReplayBuffer(max_size=config.replay_buffer_size)
            buffer.add(prev.buffer[-tail_n:], game_ids=prev.get_game_ids()[-tail_n:])

            # Shuffle the newly seeded buffer
            logging.info(f"Shuffling buffer with {len(buffer)} seeded samples.")
            buffer.shuffle()

            # Log metadata about the seeding process
            meta_path = paths["meta"]
            if os.path.exists(meta_path):
                with open(meta_path) as f:
                    meta = json.load(f)
            else:
                meta = {}

            meta.update(
                {
                    "seeded_from_cycle": cycle - 1,
                    "seed_count": tail_n,
                    "seed_fraction": tail_n / config.replay_buffer_size,
                    "seed_selection": "tail_uniform",
                }
            )
            save_json(meta, meta_path)

        else:
            logging.info("No previous cycle buffer found. Initializing new ReplayBuffer.")
            buffer = ReplayBuffer(max_size=config.replay_buffer_size)

    diversity_manager = build_diversity_manager(config)

    workers = int(getattr(config, "self_play_workers", 1))
    if workers > 1:
        # Several processes, one thread each. See "Parallel self-play" above.
        logging.info(f"Playing {config.num_self_play_games} games with {workers} workers.")
        variety = play_games_in_parallel(
            config,
            model.state_dict(),
            buffer,
            n_games=config.num_self_play_games,
            first_game_index=next_game_index(buffer, cycle),
            log_path=str(paths["sp_log"]),
            workers=workers,
        )
        variety["opening_memory_size"] = None  # each chunk keeps its own, none survives
    else:
        runner = SelfPlayRunner(
            player1=player1,
            player2=player2,
            buffer=buffer,
            augment_fn=insertion_augment_fn(config),
            verbose=False,
            diversity_manager=diversity_manager,
            config=config,
            logger_path=str(paths["sp_log"]),
            first_game_index=next_game_index(buffer, cycle),
        )
        for _i in trange(config.num_self_play_games, desc="Self-play games"):
            runner.play_game()
        variety = dict(
            uniform_root_used=runner.uniform_root_used,
            opening_restarts=runner.opening_restarts,
            opening_guard_disabled=int(runner.opening_guard_disabled),
            opening_memory_size=len(runner.recent_open5_keys),
        )
    logging.info(f"Buffer filled with {len(buffer)} samples.")
    t1 = time.time()
    logging.info(f"Self-play of {config.num_self_play_games} games took {t1 - t0:.1f}s")

    if diversity_manager is not None:
        counts = diversity_manager.snapshot_counts()
        logging.info(f"Diversity manager snapshot counts: {counts}")

    buffer.save(str(paths["buffer"]))
    logging.info(f"[cycle] Replay buffer snapshot → {paths['buffer']}")

    # --- Save concise per-cycle summary ---
    sp_summary = {
        "games": config.num_self_play_games,
        "sim_budget": getattr(config, "sim_budget", None),
        "phase_cutoffs": getattr(config, "phase_cutoffs", None),
        "tau": dict(
            tau_cutoff_plies=getattr(config, "tau_cutoff_plies", None),
            tau_early=getattr(config, "tau_early", None),
        ),
        "dirichlet": dict(
            enabled=getattr(config, "add_dirichlet_noise", False),
            epsilon=getattr(config, "dirichlet_epsilon", None),
            alpha_mode=getattr(config, "dirichlet_alpha_mode", None),
            conc=getattr(config, "dirichlet_concentration", None),
            a_min=getattr(config, "dirichlet_alpha_min", None),
            a_max=getattr(config, "dirichlet_alpha_max", None),
        ),
        "c_puct_schedule": getattr(config, "c_puct_schedule", {"enabled": False}),
        "workers": workers,
        "chunk_games": getattr(config, "self_play_chunk_games", 10) if workers > 1 else None,
        "opening_variety": dict(
            uniform_root_used=variety["uniform_root_used"],
            opening_restarts=variety["opening_restarts"],
            opening_memory_size=variety["opening_memory_size"],
            uniform_root_p=getattr(config, "sp_uniform_root_p", 0.1),
            opening_guard_disabled_due_to_high_restart_rate=variety["opening_guard_disabled"],
        ),
    }

    with open(paths["sp_summary"], "w") as f:
        json.dump(sp_summary, f, indent=2)
    logging.info(f"[cycle] Self-play summary → {paths['sp_summary']}")

    # --- Save meta record ---
    meta = save_meta(
        cycle=cycle,
        seed=getattr(config, "seed", 42),
        notes="self-play run",
        extra={"elapsed_sec": time.time() - t0},
    )
    with open(paths["meta"], "w") as f:
        json.dump(meta, f, indent=2)
    logging.info(f"[cycle] Meta → {paths['meta']}")

    return model, buffer
