# The agent: training, evaluation and baseline results

## How it works

- **Network** (`model/policy_value_net.py`): 5 residual blocks of 64 channels. Input planes:
  the mover's stones, the opponent's stones, a constant plane. A policy head over the 64
  squares and a value head in [-1, 1].
- **Search** (`mcts/`): PUCT tree search, exploration constant 1.5, the tree kept between
  moves. A child's value is stored from the side to move there, so selection negates it.
- **Self-play** (`train/self_play.py`): 400 simulations per move. Root Dirichlet noise on every
  move (epsilon 0.25, alpha about 10 / legal moves). Moves sampled from the visit counts for
  the first 8 plies, then the most visited. Every position is stored, draws included, with the
  untempered visit distribution as the policy target and the game result as the value target.
- **Training** (`train/train_loop.py`): AdamW, learning rate 1e-3, batch 128, weight decay on
  the whole network, a random board symmetry (of 8) on every draw.

All of this is `configs/az_reference.py`, the default for every cycle.

## Training length

A cycle has one value label per game, so a network shown the same few hundred games often
enough memorises them. Training is therefore sized to the data:

- `train_passes` (6) caps how many times each position is drawn on average.
- 10% of the **games** are held out. Every half pass the trainer reports held-out policy and
  value loss next to the same loss on training data.
- Training stops after 3 half passes without a held-out improvement, and the saved `_last`
  checkpoint is the best one rather than the final weights.

`make calibrate CYCLE=N` trains a throwaway model on a cycle's buffer with early stopping off
and records the held-out curve and anchor scores at several pass counts. Local runs with it
found that a few hundred cold-start games give the value head almost nothing that transfers
to new games (held-out value loss never dropped below predicting zero), while the policy head
kept improving. The limit is the number of games, not the number of passes, which is why the
baseline uses 400 games per cycle.

## Evaluation

**Matches** (`scripts/arena.py`, `make arena`). Two deterministic players from the empty board
would replay one game per colour forever, so each match starts from generated two-stone
openings, distinct up to the board's symmetries, and plays each one once with each colour.
The score is wins plus half the draws, with a 95% interval over opening pairs (the pair is the
independent unit). A match ends with a verdict: candidate stronger, baseline stronger, or not
separated. Every game's moves are saved in the result file.

**Anchors** (`make anchors`). Three opponents that need no checkpoint: `random`; `tactical`,
which wins if it can, blocks an immediate loss, and otherwise plays at random; and `search`,
the same tree search and budget with no network. Beating `search` shows the network adds
something to search alone.

**Ratings** (`scripts/summarise_matches.py`). A Bradley-Terry fit over all matches at once,
reported on an Elo-style scale with the random player at 0. 400 points is about ten-to-one
odds.

**Value head** (`train/value_metrics.py`, `scripts/value_report.py`). Black wins most decisive
self-play games, so "picks the winner" is matched by always backing Black. Two measures that
knowing the colour cannot satisfy are used instead, both on the next cycle's games, which the
model generated but never trained on:

- concordance: how often the head gives the higher value to the better-ending of two positions
  with the same colour to move (0.5 is chance);
- skill: the share of the colour-only predictor's squared error that the head removes (0 is no
  better than knowing the colour).

## Baseline run

Three seeds, eight cycles each, 400 games per cycle at 400 simulations: 3,200 games per seed,
CPU only, about 10 hours per seed on the home server. Cycle numbers 101–108, 201–208 and
301–308. After each cycle `scripts/run_baseline_seed.sh` plays the anchors (30 opening pairs)
and the previous cycle (50 pairs).

### Each cycle against the one before it

| Cycle | Seed 1 | Seed 2 | Seed 3 |
|---|---|---|---|
| 2 vs 1 | 0.94 [0.84, 0.98] | 0.94 [0.84, 0.98] | 0.90 [0.79, 0.96] |
| 3 vs 2 | 0.77 [0.64, 0.86] | 0.94 [0.84, 0.98] | 0.82 [0.69, 0.90] |
| 4 vs 3 | 0.56 [0.43, 0.69] | 0.96 [0.87, 0.99] | 0.81 [0.68, 0.89] |
| 5 vs 4 | 0.81 [0.68, 0.89] | 0.72 [0.59, 0.83] | 0.80 [0.67, 0.89] |
| 6 vs 5 | 0.83 [0.70, 0.91] | 0.68 [0.54, 0.79] | 0.73 [0.60, 0.84] |
| 7 vs 6 | 0.93 [0.82, 0.97] | 0.63 [0.49, 0.75] | 0.60 [0.46, 0.72] |
| 8 vs 7 | 0.73 [0.60, 0.84] | 0.72 [0.59, 0.83] | 0.71 [0.58, 0.82] |
| 8 vs 1 | 1.00 [0.93, 1.00] | 1.00 [0.93, 1.00] | 1.00 [0.93, 1.00] |

Three of the 21 (seed 1 4 vs 3, seeds 2 and 3 7 vs 6) are not separated from 0.5; the rest
are clear wins. The anchors are beaten outright from the second or third cycle on.

Games first get shorter as the models learn to win quickly (about 33 plies at cycle 1, 12–14
at cycle 4), then in seeds 2 and 3 longer again with many draws: 41 and 43 of 100 games drawn
between cycles 8 and 7. Under perfect play the game is a draw, so this is what improvement
should look like. Seed 1 had not reached that stage by cycle 8.

### Ratings

Every pair of cycles within a seed and the three final models played each other: 159
matches, 13,320 games in all.

| Cycle | Seed 1 | Seed 2 | Seed 3 |
|---|---|---|---|
| 1 | 350 | 348 | 410 |
| 2 | 636 | 691 | 710 |
| 3 | 777 | 990 | 929 |
| 4 | 807 | 1285 | 1140 |
| 5 | 993 | 1412 | 1360 |
| 6 | 1191 | 1521 | 1517 |
| 7 | 1429 | 1610 | 1576 |
| 8 | 1496 | 1784 | 1737 |

Search without a network rates 89 and the tactical bot 246; intervals are about ±40 points.
Within each seed the later cycle is clearly stronger in 27 of 28 pairings and never weaker,
with no circular results. Strength was still rising at cycle 8.

Seeds 2 and 3 end level (0.56 [0.46, 0.65] head to head). Seed 1 loses heavily to both
(0.09 and 0.17) and ends 250–300 points behind; it fell back at cycle 4 and never caught up.
Cross-seed gaps rest on three matches and the anchors, so they are rougher than the
within-seed ones.

### Value head

| Games of cycle | Concordance (seeds 1 / 2 / 3) | Skill over colour |
|---|---|---|
| 2 | 0.66 / 0.42 / 0.52 | 0.08 / −0.22 / −0.12 |
| 3 | 0.62 / 0.58 / 0.55 | −0.07 / −0.09 / −0.07 |
| 4 | 0.78 / 0.74 / 0.75 | 0.12 / −0.04 / 0.17 |
| 5 | 0.67 / 0.74 / 0.69 | −0.25 / 0.14 / 0.07 |
| 6 | 0.68 / 0.73 / 0.77 | −0.07 / 0.09 / 0.18 |
| 7 | 0.70 / 0.75 / 0.75 | 0.12 / 0.11 / 0.12 |
| 8 | 0.79 / 0.79 / 0.75 | 0.14 / 0.15 / 0.17 |

Intervals are about ±0.04 on concordance and ±0.07 on skill. The head orders positions at
chance for the first cycles and correctly about three times in four from cycle 4 on. Skill
stays small: the head ranks much better than it calibrates, and it is overconfident.

Scaling the value inside the search (`--candidate_value_scale`) makes no difference for seeds
2 and 3. For seed 1 trusting it less helps slightly (0.60 at half scale), worth about 70
rating points, far short of its 250–300 point deficit.

### Why seed 1 is weaker

Checked against the forced-win solver (`game/threats.py`), on the same 150 positions where the
opponent has a forced win with fours coming, the final models stop it 84 (seed 1), 143 (seed
2) and 128 (seed 3) times. Starting their own forced wins they are close: 136, 149 and 147. In
their own games seed 1 failed to stop such a threat in 31% of cases, against 5% and 10%. The
order matches the ratings and fits seed 1's games ending quickly instead of in long draws. It
does not show why that one run learned defence later.

(`debug/review_probes/tactics_by_stage_probe.py --models 108,208,308 --kinds defend,forced_win`
and `debug/review_probes/match_tactics_probe.py`.)

## Limits

- One configuration; how strength depends on the search budget was not tested (self-play and
  evaluation both use 400 simulations).
- Strength is relative: against the agent's own earlier versions and three weak anchors.
- The first cycle starts from a random network, so its value targets carry little signal.
- Early stopping holds out 10% of a buffer that also contains positions carried over from the
  previous cycle.

## Reproducing

`scripts/run_baseline_seed.sh SEED BASE N_CYCLES GAMES RUN_DIR` runs one seed end to end;
`scripts/run_matches.sh PAIRINGS_FILE RUN_DIR [JOBS]` plays a list of matches side by side,
one thread each; `scripts/summarise_matches.py RESULTS_DIR...` prints the tables and ratings;
`scripts/value_report.py --cycles 102-108` the value-head table.
