import os
import time

import torch

from cli.utils import get_config_and_override
from model.policy_value_net import PolicyValueNet
from train.replay_buffer import ReplayBuffer
from train.train_loop import AlphaZeroTrainer, build_optimizer
from utils.paths import cycle_paths, hash_config, save_config, save_json, save_meta
from utils.seeding import set_global_seed


def main() -> None:
    cfg, overrides, args = get_config_and_override(
        description="Run the training loop with optional hyperparameter overrides."
    )

    # Set the global seed for reproducibility
    set_global_seed(cfg.seed)

    # --- Hashing and metadata saving ---
    config_hash = hash_config(cfg)
    cfg.config_hash = config_hash
    print(f"[Config] Final config hash: {config_hash}")

    paths = cycle_paths(args.cycle)

    print("Starting AlphaZero training loop")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    # --- persist config & meta stub up-front
    save_config(cfg, paths["config"])
    meta = save_meta(
        cycle=args.cycle,
        seed=getattr(cfg, "seed", 42),
        notes="train loop start",
        extra={"config_hash": config_hash, "overrides": overrides},
    )
    save_json(meta, paths["meta"])

    # === Initialize model & optimizer ===
    model = PolicyValueNet(board_size=8)
    model._init_weights()
    model.to(device)

    optimizer = build_optimizer(model, cfg)

    # === Load buffer (cycle-aware) ===
    buffer_path = str(paths["buffer"])
    if os.path.exists(buffer_path):
        replay_buffer = ReplayBuffer.load(buffer_path)
        print(f"Loaded buffer with {len(replay_buffer)} samples from {buffer_path}")
    else:
        raise FileNotFoundError(f"No replay buffer at {buffer_path}")

    # choose resume checkpoint (check current cycle first, then previous cycle)
    resume_path = None
    prev_paths = cycle_paths(args.cycle - 1) if args.cycle > 1 else None

    # Check current cycle models first
    if os.path.exists(paths["model_last"]):
        resume_path = paths["model_last"]
    elif os.path.exists(paths["model_best"]):
        resume_path = paths["model_best"]
    # Fall back to previous cycle models (for rebooted cycles)
    elif prev_paths and os.path.exists(prev_paths["model_last"]):
        resume_path = prev_paths["model_last"]
        print(f"[Note] No Cycle {args.cycle} model found, loading from previous cycle")
    elif prev_paths and os.path.exists(prev_paths["model_best"]):
        resume_path = prev_paths["model_best"]
        print(f"[Note] No Cycle {args.cycle} model found, loading from previous cycle")
    else:
        print("[Note] No checkpoint found, starting training from scratch")

    if resume_path:
        print(f"Loading checkpoint from: {resume_path}")
        checkpoint = torch.load(resume_path, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])
        if "optimizer_state_dict" in checkpoint:
            try:
                optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
            except ValueError as e:
                # A checkpoint from before the optimizer changed has different parameter
                # groups. The weights are what matter; the optimizer starts fresh.
                print(f"[Note] Optimizer state not restored ({e}); starting it fresh")

    # === Train ===
    # Checkpoint selection always starts fresh: a "best" loss carried over from another
    # cycle was measured on a different buffer and is not comparable to this one's.
    t0 = time.time()
    trainer = AlphaZeroTrainer(
        model,
        optimizer,
        replay_buffer,
        cfg,
        config_hash,
        device,
        save_paths=paths,
    )
    best_epoch, best_val = trainer.train(debug=True)
    t1 = time.time()

    # --- tiny summary + meta update
    tiny_summary = {
        "cycle": args.cycle,
        "best_epoch": best_epoch,
        "best_selection_loss": best_val,
        "best_passes": best_epoch * trainer.passes_per_epoch if best_epoch else None,
        "holdout_kind": trainer.holdout_kind,
        "history": trainer.history,
        "elapsed_sec": t1 - t0,
        "model_best": str(paths["model_best"]),
        "model_last": str(paths["model_last"]),
        "buffer": str(paths["buffer"]),
        "config_hash": config_hash,
    }
    save_json(tiny_summary, paths["diag_smoke"])  # reuse diag_smoke for the summary

    meta_end = save_meta(
        cycle=args.cycle,
        seed=getattr(cfg, "seed", 42),
        notes="train loop end",
        extra={
            "elapsed_sec": t1 - t0,
            "config_hash": config_hash,
            "overrides": overrides,
        },
    )
    save_json(meta_end, paths["meta"])


if __name__ == "__main__":
    main()
