# Gomoku RL

AlphaZero-style self-play reinforcement learning for 8×8 Gomoku (five-in-a-row): MCTS search
guided by a dual-head (policy + value) ResNet, trained through cycle-based self-play, with a
parameter-sweep methodology and calibration/evaluation tooling built around it.

## Status

**Start with [`docs/REPORT.md`](docs/REPORT.md)**: a short report of the whole project, from the
corrected agent to the demo page and the scored explanations.

This is a research project, not a finished package. For what's actually been done,
found, and is still open — read **[`docs/README.md`](docs/README.md) first**, before this file
or the code. It is kept up to date; this README is not the place for project status.

## Results

After a full audit and correction of the pipeline (2026-11-21), a from-scratch run of 3 seeds
x 8 cycles x 400 self-play games at 400 simulations per move gives:

- **Each cycle beats the one before it, in every seed.** In a round robin of all cycles the
  later one is clearly stronger in 27 of 28 pairings per seed and never weaker. The final
  models never lose to their first cycle, to a one-ply tactical bot, or to the same search
  without a network.
- **One rating scale for all 24 models** (random player 0, search without a network 89,
  tactical bot 246): the final models rate 1496, 1784 and 1737. Seeds differ: two are level
  and one is 250 to 300 points behind.
- **The value head learns to read positions from about the fourth cycle**, and is
  overconfident.

Matches start from distinct generated openings, each played once per colour, and are scored
with draws counting half and an interval over opening pairs. Details:
[`docs/current/BASELINE_RUN.md`](docs/current/BASELINE_RUN.md).

Numbers recorded before the audit (for example "Cycle 2 beat Cycle 1 199-0-1") do not measure
playing strength: the search had the value sign the wrong way round, among other defects. The
audit, its evidence and the fixes are in
[`docs/archive/PROJECT_REVIEW_2026-11-21.md`](docs/archive/PROJECT_REVIEW_2026-11-21.md).

## Demo

A page that shows what the agent's move is made of: the network's first guess (blue) next to
where its search actually went (orange), the line it expects, its value estimate over the
game, and the same position seen by an early, a middle and the final checkpoint. You can play
against it, step through a saved game, or let it play itself.

![The demo page: the network's first guess misses a win that the search finds](docs/img/demo.png)

```bash
make demo   # or: uv run --group demo streamlit run demo/app.py
```

It runs from a fresh clone with the three checkpoints kept in `demo/weights/` (one seed at
cycles 1, 4 and 8, weights only). A full set in `checkpoints/models/`, or in the folder named
by `GOMOKU_DEMO_MODELS`, is used instead when present. What each part shows and where its
numbers come from:
[`docs/current/EXPLAIN_DEMO.md`](docs/current/EXPLAIN_DEMO.md).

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
├── demo/             # The page that shows how the agent picks a move (make demo)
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

### Running self-play on several cores

Self-play is where nearly all the time goes, and games are independent of one another:

```bash
make self-play CYCLE=1 ARGS="--self_play_workers 12"
```

plays the games in that many processes, one thread each. The games are cut into chunks of
`self_play_chunk_games` (10), each with its own seed, so the buffer depends on the seed and
the chunk size but not on the number of workers: 2 workers and 12 produce the same games. It
is a different set of games from a single-process run with the same seed. One thread per
worker is deliberate - the search sends the network one position at a time, so a second
thread buys little (a GPU buys nothing) and a core is better spent on another game. On a
10-core laptop, 48 games took 179 s in one process, 57 s with 4 workers and 34 s with 8.

`scripts/run_matches.sh` does the same for evaluation: it plays a list of arena matches as
single-threaded processes side by side.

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
make test                          # or: uv run --group demo pytest
uv run pytest tests/test_mcts.py   # a single file
uv run pytest --cov=.              # with coverage
```

Plain `uv run pytest` works too; it skips the one test file that runs the demo page, because
Streamlit is only installed with the `demo` dependency group.

## Checkpoints and artifacts

Server-only, gitignored:

- `checkpoints/models/c1_cycle{N}_{best,last}.pth`
- `checkpoints/buffers/replay_c1_cycle{N}.pkl`
- `checkpoints/arena/arena_c{X}_vs_c{Y}.json`, `arena_c{X}_vs_{random,tactical,search}.json`
- `logs/` — training logs and JSONL game records

In the repository: `demo/weights/`, three weights-only checkpoints (1.6 MB each) for the demo page.

## License

MIT — see [`LICENSE`](LICENSE).
