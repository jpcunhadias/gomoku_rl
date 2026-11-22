from types import SimpleNamespace


def get_config() -> SimpleNamespace:
    """
    Reference configuration: plain AlphaZero self-play, nothing project-specific on top.

    This is the default for every cycle. It exists so there is one known-standard baseline
    to regenerate models from and to compare any later variation against; the phaseC_* and
    sweep_* configs are kept as the record of earlier runs, not as starting points.

    What "plain" means here, and where each choice comes from:
    - Policy targets are the untempered root visit distribution (done in
      train/self_play.py, not a setting).
    - Root Dirichlet noise on every move with epsilon 0.25 (AlphaZero's value). Both
      epsilon fields are set to the same number, so the per-player "first move" distinction
      in MCTSPlayer has no effect.
    - Dirichlet alpha about 10 / (number of legal moves), AlphaZero's scaling rule: 0.16 on
      the empty 8x8 board, rising as the board fills.
    - Moves sampled from visit counts (tau = 1) for the first 8 plies, greedy after. The
      cutoff is a starting value for this board, not a tuned one.
    - A constant simulation budget per move. 400 keeps self-play cost close to the earlier
      phased budget; it is not a tuned value either.
    - Every position of every game is stored, draws included, and batches are sampled
      uniformly (no DiversityManager, no stratified sampler).

    Training is sized to the data rather than to a fixed step count: a bounded number of
    passes over the training positions, a random board symmetry on every draw, weight decay
    on the whole network, and early stopping on games held out of training. Batch size and
    learning rate are carried over from phaseC_c2.
    """
    return SimpleNamespace(
        # --- General ---
        seed=12345,
        cycle=1,  # placeholder; the actual cycle id always comes from --cycle / CYCLE=
        # --- Self-play ---
        num_self_play_games=200,
        self_play_num_simulations=400,
        replay_buffer_size=30000,
        use_diversity_manager=False,
        # Processes playing self-play games side by side, one thread each. 1 keeps everything
        # in a single process. Above 1 the games are played in chunks with their own seeds,
        # so the result depends on the seed and the chunk size but not on the worker count.
        self_play_workers=1,
        self_play_chunk_games=10,
        sp_uniform_root_p=0.0,
        sp_block_opening_repeats=False,
        # --- Search ---
        c_puct=1.5,
        use_rave=False,
        sim_budget={"early": 400, "mid": 400, "late": 400},
        phase_cutoffs={"early": 12, "mid": 28},
        # --- Move-sampling temperature (not the policy target) ---
        temperature=1.0,  # overridden per move by the schedule below
        tau_early=1.0,
        tau_cutoff_plies=8,
        # --- Root noise ---
        add_dirichlet_noise=True,
        dirichlet_epsilon_root=0.25,
        dirichlet_epsilon=0.25,
        dirichlet_alpha_mode="auto",
        dirichlet_alpha_fixed=0.15,  # only used if dirichlet_alpha_mode is "fixed"
        dirichlet_concentration=10.0,
        dirichlet_alpha_min=0.03,
        dirichlet_alpha_max=0.5,
        # --- Training ---
        batch_size=128,
        learning_rate=1e-3,
        weight_decay=1e-4,  # AdamW, on all conv/linear weights
        # Length is set in passes over the training positions, not in steps, so it scales
        # with the buffer. train_passes is an upper bound; early stopping on held-out games
        # usually ends training sooner. These are starting values - see
        # scripts/calibrate_training_length.py for measuring the right ones.
        train_passes=6.0,
        eval_every_passes=0.5,
        early_stop_patience=3,  # intervals without a held-out improvement
        restore_best_at_end=True,  # "last" = the best checkpoint, not the final weights
        holdout_frac=0.1,  # share of games held out
        augment_symmetries=True,  # random board symmetry on every draw
        use_stratified_sampler=False,
        report_sampler_mix=False,
        # --- In-training evaluation vs. the rollout baseline ---
        # Kept out of reach (eval_every far above the number of intervals): it is slow, and
        # strength is measured in the arena against fixed anchors instead (make anchors).
        eval_every=10_000,
        target_win_rate=0.9,
        eval_num_games=20,
        eval_num_simulations=400,
        c_puct_pure=2.0,
    )
