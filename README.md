# Gomoku RL

AlphaZero-style self-play reinforcement learning for 8×8 Gomoku (five-in-a-row): MCTS search
guided by a dual-head (policy + value) ResNet, trained through cycle-based self-play, with a
parameter-sweep methodology and calibration/evaluation tooling built around it.

## Status

This is a research project, not a finished package, and it is paused until the winter break
(the remaining work needs the GPU server). For what's actually been done,
found, and is still open — read **[`docs/README.md`](docs/README.md) first**, before this file
or the code. It is kept up to date; this README is not the place for project status.

## Results

**Superseded (2026-11-21):** the numbers below were produced while MCTS selection used the wrong
value sign, so they do not measure playing strength. The bug is fixed and the models need
regenerating; see [`docs/current/PROJECT_REVIEW_2026-11-21.md`](docs/current/PROJECT_REVIEW_2026-11-21.md).

Cycle 2 never lost to Cycle 1: 199 wins, 0 losses, 1 draw over 200 arena games at 800
simulations per move. Exploration noise only randomizes the first two plies, so those games
reduce to a handful of distinct trajectories; read this as the direction of the result, not a
precise win rate. Auditing my own arena found two confounds (only the candidate got the c_puct
schedule bonus, and an earlier run was fully deterministic); fixing them reversed 3 of the 4
parameter-sweep conclusions. Details: [`docs/README.md`](docs/README.md) and
[`docs/current/SWEEP_TAU_DIRICHLET.md`](docs/current/SWEEP_TAU_DIRICHLET.md).

## Requirements

- [`uv`](https://docs.astral.sh/uv/) — this project is managed with `uv`, not raw `pip`/`venv`
- Python 3.12 or 3.13 (pinned via `.python-version`; `uv` fetches it automatically)
- A CUDA-capable GPU for real training runs — see "Where training runs" below

## Setup

```bash
git clone https://github.com/jpcunhadias/gomoku_rl.git
cd gomoku_rl
uv sync   # pins the Python version, creates .venv, installs all dependencies
```

No `requirements.txt` or manually-activated `venv` — every command below runs through
`uv run ...` (or `make ...`, which already does this), so the right interpreter and dependencies
are always used without activating anything by hand.

## Where training runs

Self-play and training run on a home server over SSH (`home-lan` on the LAN, `home-vpn` over
Tailscale), not on a laptop. A laptop checkout is for editing code, running the test suite
(`make test`), and reading/writing docs. Before running anything real, confirm the server's
checkout is on the same branch and has run `uv sync` too.

## Project structure

```
gomoku_rl/
├── cli/              # Entry points: self-play, train, eval, human play
├── game/             # Board representation, rules, state encoding
├── mcts/             # Monte Carlo Tree Search (search, tree node, evaluators)
├── model/            # PolicyValueNet (ResNet backbone, policy + value heads)
├── train/            # Self-play runner, training loop, replay buffer, config loading
├── configs/          # One file per training config (see "Configuration files" below)
├── scripts/          # arena.py, held-out calibration check, buffer/exploration analysis
├── debug/            # Per-checkpoint diagnostics: value/policy head, MCTS target entropy
├── utils/            # Cycle-aware path resolution, seeding
├── tests/            # pytest suite
├── docs/             # Project status, changelog, investigation write-ups (start here)
└── checkpoints/      # Models, buffers, arena results (gitignored, server-only)
```

## Usage

The project runs as a cycle-based workflow through `make`. `make help` lists everything; the
core loop for a cycle `N`:

```bash
make self-play CYCLE=N [CONFIG=<name>]     # generate self-play games into a buffer
make train CYCLE=N [CONFIG=<name>]         # train on that buffer
make calibrate CYCLE=N                     # optional: how many training passes the buffer supports
make debug CYCLE=N                         # value/policy head checks + held-out calibration
make anchors CYCLE=N                       # the model vs. fixed opponents (random, tactical, search)
make arena CANDIDATE_CYCLE=N BASELINE_CYCLE=M   # compare two cycles' trained models
```

`CONFIG` defaults to `az_reference` for every cycle; pass it explicitly to run anything else.
Override any field of the selected config at the command line (a flag the config does not have
is an error, not ignored):

```bash
make train CYCLE=2 ARGS="--learning_rate 0.0005"
make self-play CYCLE=2 ARGS="--num_self_play_games 300"
make arena CANDIDATE_CYCLE=2 BASELINE_CYCLE=1 ARGS="--openings 150 --sims 800"
```

### How training length is set

A cycle has few independent value labels (one outcome per game), so a network shown the same
games often enough memorises them. Training is therefore sized to the data, not to a step count:

- `train_passes` bounds how many times each training position is drawn on average, whatever
  the buffer size, so two runs with different amounts of data reuse it equally.
- A share of the **games** (not positions) is held out. After every half pass the trainer
  prints held-out policy and value loss next to the same metric on training data; their
  difference is the generalisation gap.
- Training stops when the held-out loss has not improved for a few intervals, and the saved
  `_last` checkpoint is the best one, not the final weights.
- Every drawn position gets a random board symmetry (all eight), and weight decay applies to
  the whole network.

`make calibrate CYCLE=N` measures what a buffer supports: it trains a throwaway model for many
passes with early stopping off and records the held-out curve plus the score against the
anchors at several pass counts. Use it to choose `train_passes` rather than guessing.

### How evaluation works

Two deterministic players starting from the empty board produce one game per colour however
often it is replayed, so `make arena` and `make anchors` start each pair of games from a
different generated two-stone opening and play it once with each colour assignment. The games
are distinct by construction and an opening's built-in advantage cancels inside its pair.

The number to cite is the **score**: wins plus half the draws, over all games, with a 95%
interval computed over opening pairs (the pair is the independent unit, not the game). A run
ends with a verdict — `candidate stronger`, `baseline stronger` or `not separated` — depending
on whether that interval excludes 50%. Every game's move list is saved in the result JSON.

`make anchors` plays a model against three opponents that need no checkpoint: `random`,
`tactical` (wins if it can, blocks an immediate loss, otherwise random) and `search` (the same
MCTS and simulation budget with no network). Beating `search` is what shows the network adds
anything to search alone; these also give every cycle a reference point outside its own
lineage. Both targets evaluate a cycle's `_last` checkpoint — the one the next cycle's
self-play continues from — unless `CKPT=best` is passed.

## Configuration files

Each file in `configs/` is a self-contained training config (a `get_config()` returning a
`SimpleNamespace`) — self-play parameters, training hyperparameters, and MCTS/exploration
settings (`c_puct`, move-sampling temperature, Dirichlet noise).

- `az_reference.py` — plain AlphaZero self-play with nothing project-specific on top; the
  default, and the baseline any variation should be compared against.
- `phaseC_c1.py`, `phaseC_c2.py`, `sweep_*.py` — the configs behind the earlier (superseded)
  cycles and the tau/Dirichlet sweep, kept as a record. Several of their fields are no longer
  read, and their documented behaviour predates the fixes described in `docs/README.md`.

New variations should follow the one-file-per-config, one-change-from-the-reference pattern.

## Code quality

```bash
make lint        # ruff check
make lint-fix     # ruff check --fix
make format       # ruff format
make all          # lint-fix + format
```

## Testing

```bash
make test                          # or: uv run pytest
uv run pytest tests/test_mcts.py   # a single file
uv run pytest --cov=.              # with coverage
```

## Checkpoints and artifacts

Server-only, gitignored:

- `checkpoints/models/c1_cycle{N}_{best,last}.pth`
- `checkpoints/buffers/replay_c1_cycle{N}.pkl`
- `checkpoints/arena/arena_c{X}_vs_c{Y}.json`, `arena_c{X}_vs_{random,tactical,search}.json`
- `logs/` — training logs and JSONL game records

## License

MIT — see [`LICENSE`](LICENSE).
