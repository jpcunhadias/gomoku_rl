from cli.utils import get_config_and_override
from train.self_play import run_selfplay_pipeline
from utils.paths import cycle_paths, save_config
from utils.seeding import set_global_seed


def main() -> None:
    """Run a single self-play pipeline for a specific cycle."""
    cfg, _, args = get_config_and_override(
        description="Run a self-play pipeline for a specific cycle."
    )

    print(f"[Self-Play] Starting run for cycle {args.cycle}")

    set_global_seed(cfg.seed)

    # Save the resolved config
    paths = cycle_paths(args.cycle)
    save_config(cfg, paths["config"])

    print(
        "[SP config]",
        "tau_early=",
        getattr(cfg, "tau_early", None),
        "tau_cutoff_plies=",
        getattr(cfg, "tau_cutoff_plies", None),
        "tau_early_plies=",
        getattr(cfg, "tau_early_plies", None),
        "dirichlet_epsilon_root=",
        getattr(cfg, "dirichlet_epsilon_root", None),
        "dirichlet_epsilon=",
        getattr(cfg, "dirichlet_epsilon", None),
        "use_diversity_manager=",
        getattr(cfg, "use_diversity_manager", False),
        "uniform_root_p=",
        getattr(cfg, "sp_uniform_root_p", None),
        "block_opening_repeats=",
        getattr(cfg, "sp_block_opening_repeats", None),
    )

    run_selfplay_pipeline(
        config=cfg,
        load_checkpoint=True,  # Always load the latest policy
    )

    print(f"[Self-Play] Cycle {args.cycle} finished.")


if __name__ == "__main__":
    main()
