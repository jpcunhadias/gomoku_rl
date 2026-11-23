# Gomoku RL

An AlphaZero-style agent for 8×8 Gomoku (five in a row), and a page that explains how it
chooses its moves, with the explanations checked against the rules of the game.

![The demo page: the network's first guess misses a win that the search finds](docs/img/demo.png)

The agent is a residual network with a policy and a value head, guiding a Monte Carlo tree
search, trained only by playing against itself. The demo shows, for any position, the
network's first guess, where the search went, the line it expects and the value it gives,
next to what a forced-win solver says is certainly true about the position. Heatmap
explanations of the network are shown with their measured reliability.

The full write-up is [`docs/REPORT.md`](docs/REPORT.md).

## Results

- Three training runs of eight cycles (400 self-play games per cycle, 400 simulations per
  move). Each cycle beats or matches the one before it, and all 24 checkpoints are rated on
  one scale: the final models reach 1496, 1784 and 1737, where random play is 0 and a bot
  that only takes wins and blocks losses is 246.
- A solver for wins forced by a chain of fours settles about 4 positions in 10 in real games,
  and gives an answer key: the stones each threat is built from.
- Scored against that key, five attribution methods agree with the rules far better than
  chance on the trained network (AUROC 0.91 to 0.95, against 0.78 for ranking stones by
  distance to the move). On a network after one training cycle they fall below that distance
  ranking while still describing the network correctly.

## Getting started

Needs [uv](https://docs.astral.sh/uv/); it installs the right Python (3.12 or 3.13) itself.

```bash
git clone https://github.com/jpcunhadias/gomoku_rl.git
cd gomoku_rl
uv sync
make demo        # opens the page at http://localhost:8501
```

The demo runs from a fresh clone with three checkpoints shipped in `demo/weights/` (one
training run at cycles 1, 4 and 8, weights only). A full set of checkpoints in
`checkpoints/models/`, or in the folder named by `GOMOKU_DEMO_MODELS`, is used instead when
present.

## Commands

Everything runs through `make` (`make help` lists it all). Training works in cycles: each
cycle plays self-play games with the previous cycle's model, then trains on them.

| Command | What it does |
|---|---|
| `make self-play CYCLE=N` | Self-play games for cycle N, into `checkpoints/buffers/` |
| `make train CYCLE=N` | Train on that buffer, into `checkpoints/models/` |
| `make calibrate CYCLE=N` | How many training passes the buffer supports (held-out curve and anchor scores) |
| `make anchors CYCLE=N` | The cycle's model against three fixed opponents: random, tactical, search without a network |
| `make arena CANDIDATE_CYCLE=N BASELINE_CYCLE=M` | Two cycles against each other from 100 generated openings, each played once per colour |
| `make debug CYCLE=N` | Value and policy head checks on a cycle |
| `make demo` | The explanation page |
| `make test` | The test suite, including the page's own test |
| `make lint`, `make format` | ruff |

The configuration is `configs/az_reference.py` (plain AlphaZero self-play) unless `CONFIG=`
names another file in `configs/`. Any of its fields can be overridden, and a field the config
does not have stops the run:

```bash
make train CYCLE=2 ARGS="--learning_rate 0.0005"
make self-play CYCLE=2 ARGS="--num_self_play_games 400 --self_play_workers 8"
make arena CANDIDATE_CYCLE=2 BASELINE_CYCLE=1 ARGS="--openings 150"
```

`--self_play_workers N` plays the games in N processes, one thread each. The games depend on
the seed and the chunk size (`self_play_chunk_games`), not on the number of workers. A run of
48 games took 179 s in one process and 34 s with 8 on a 10-core laptop; a GPU does not help,
because the search evaluates one position at a time.

How training length is set, how matches are scored and how the baseline was run:
[`docs/agent.md`](docs/agent.md).

## Repository layout

```
game/        board, rules, input encoding, generated openings, the forced-win solver
mcts/        tree search and evaluators
model/       the policy-value network
train/       self-play, replay buffer, training loop, value-head measures
cli/         entry points used by the Makefile
configs/     training configurations (az_reference.py is the default)
scripts/     arena, calibration, match runs and summaries, attribution evaluation
explain/     attribution methods and their metrics
demo/        the explanation page, its example positions and shipped weights
debug/       diagnostics and the probes behind the audit
tests/       pytest suite
docs/        write-ups (below)
```

Checkpoints, replay buffers, match results and logs go under `checkpoints/` and `logs/`,
which are not tracked.

## Documentation

| Document | Contents |
|---|---|
| [`docs/REPORT.md`](docs/REPORT.md) | The project as a whole: question, agent, demo, solver, attribution study, limits |
| [`docs/agent.md`](docs/agent.md) | Training pipeline, evaluation protocol, baseline results and ratings |
| [`docs/demo.md`](docs/demo.md) | What the page shows, the solver, the example positions |
| [`docs/attribution.md`](docs/attribution.md) | The attribution study: methods, metrics, results |
| [`docs/future-work.md`](docs/future-work.md) | Possible extensions, with sources |
| [`docs/CHANGELOG.md`](docs/CHANGELOG.md) | What changed, by date |
| [`docs/history/audit-2026-11.md`](docs/history/audit-2026-11.md) | The November 2026 audit of the original pipeline |

Results recorded before that audit (cycles 1 and 2 of the original pipeline, the
temperature and noise sweep, the first attribution pass) were measured with a search that
chose the opponent's best moves and are not reported here. Their write-ups are at the git tag
`pre-audit-docs`.

## License

MIT, see [`LICENSE`](LICENSE).
